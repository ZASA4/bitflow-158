#include "bitflow/speculative.hpp"

#include <algorithm>
#include <vector>

namespace bitflow {

StatusCode speculative_generate(const TernaryTransformer& model,
                                const std::vector<uint32_t>& prompt,
                                std::size_t max_new_tokens,
                                std::size_t draft_layers,
                                std::size_t gamma,
                                BackendKind backend,
                                std::vector<uint32_t>& out_tokens,
                                SpeculativeStats* stats) {
  const auto& cfg = model.config();
  if (prompt.empty() || gamma == 0) return StatusCode::kInvalidArg;
  if (prompt.size() + max_new_tokens > cfg.max_seq_len) {
    return StatusCode::kOutOfRange;
  }

  const std::size_t use_draft =
      std::max<std::size_t>(1u, std::min<std::size_t>(draft_layers, cfg.n_layers));

  PagedKvCache target_kv(cfg.n_layers, cfg.n_kv_heads, cfg.dim / cfg.n_heads);
  PagedKvCache draft_kv(cfg.n_layers, cfg.n_kv_heads, cfg.dim / cfg.n_heads);
  target_kv.create_sequence(1);
  draft_kv.create_sequence(2);

  SpeculativeStats local_stats;
  local_stats.baseline_forwards = prompt.size() + max_new_tokens - 1;
  out_tokens.clear();
  out_tokens.reserve(max_new_tokens);
  Xoshiro256 rng(0);
  std::vector<int32_t> batch_logits;
  std::vector<int32_t> draft_logits;

  // Batched prefill reads every target weight matrix ONCE for the whole prompt.
  StatusCode st = model.forward_batch(
      prompt.data(), prompt.size(), 0, 1, target_kv, backend, cfg.n_layers,
      batch_logits);
  if (st != StatusCode::kOk) return st;
  ++local_stats.target_forwards;
  st = model.forward_batch(prompt.data(), prompt.size(), 0, 2, draft_kv,
                           backend, use_draft, draft_logits);
  if (st != StatusCode::kOk) return st;

  if (max_new_tokens > 0) {
    const std::size_t last_off = (prompt.size() - 1) * cfg.vocab_size;
    std::vector<int32_t> first_logits(
        batch_logits.begin() + static_cast<std::ptrdiff_t>(last_off),
        batch_logits.end());
    out_tokens.push_back(TernaryTransformer::select_token(first_logits, true, rng));
  }

  std::size_t cur_gamma = std::max<std::size_t>(2u, std::min<std::size_t>(gamma, 8u));
  std::vector<uint32_t> proposed, verify_inputs;
  proposed.reserve(8u);
  verify_inputs.reserve(8u);
  std::vector<int32_t> single_logits(cfg.vocab_size);

  while (out_tokens.size() < max_new_tokens) {
    const std::size_t remaining = max_new_tokens - out_tokens.size();
    const std::size_t k = std::min(cur_gamma, remaining);
    const std::size_t base_pos = prompt.size() + out_tokens.size() - 1;

    // 1) Zero-allocation fast early-exit draft tokens.
    proposed.clear();
    verify_inputs.clear();
    uint32_t cur_tok = out_tokens.back();
    const std::size_t draft_base_len = draft_kv.seq_length(2);
    const BackendKind draft_backend =
        ((backend == BackendKind::kMultiThread || backend == BackendKind::kAuto) &&
         cfg.dim <= 1024u)
            ? BackendKind::kNeonI2sSdot
            : backend;
    for (std::size_t i = 0; i < k; ++i) {
      verify_inputs.push_back(cur_tok);
      st = model.forward_token(cur_tok, static_cast<uint32_t>(base_pos + i),
                               2, draft_kv, draft_backend, use_draft, draft_logits);
      if (st != StatusCode::kOk) return st;
      cur_tok = TernaryTransformer::select_token(draft_logits, true, rng);
      proposed.push_back(cur_tok);
    }
    local_stats.draft_tokens_proposed += proposed.size();

    // 2) Verify ALL k draft tokens in ONE single-pass SDOT Batched GEMM call.
    st = model.forward_batch(verify_inputs.data(), verify_inputs.size(),
                             static_cast<uint32_t>(base_pos), 1, target_kv,
                             backend, cfg.n_layers, batch_logits);
    if (st != StatusCode::kOk) return st;
    ++local_stats.target_forwards;

    std::size_t accepted = 0;
    uint32_t corrected_tok = 0;
    bool mismatch = false;
    for (std::size_t i = 0; i < proposed.size(); ++i) {
      const std::size_t off = i * cfg.vocab_size;
      std::copy(batch_logits.begin() + static_cast<std::ptrdiff_t>(off),
                batch_logits.begin() + static_cast<std::ptrdiff_t>(off + cfg.vocab_size),
                single_logits.begin());
      const uint32_t target_tok =
          TernaryTransformer::select_token(single_logits, true, rng);
      if (target_tok == proposed[i]) {
        out_tokens.push_back(target_tok);
        ++accepted;
      } else {
        corrected_tok = target_tok;
        mismatch = true;
        break;
      }
    }
    local_stats.draft_tokens_accepted += accepted;

    if (mismatch) {
      out_tokens.push_back(corrected_tok);
      target_kv.truncate_sequence(1, base_pos + accepted + 1);
      draft_kv.truncate_sequence(2, draft_base_len + accepted);
    }

    // Adaptive draft horizon in [2..8] based on running acceptance ratio.
    if (accepted == proposed.size()) {
      cur_gamma = std::min<std::size_t>(8u, cur_gamma + 1u);
    } else if (accepted * 2u < proposed.size()) {
      cur_gamma = std::max<std::size_t>(2u, cur_gamma - 1u);
    }
  }

  if (local_stats.draft_tokens_proposed > 0) {
    local_stats.acceptance_rate =
        static_cast<double>(local_stats.draft_tokens_accepted) /
        static_cast<double>(local_stats.draft_tokens_proposed);
  }
  if (stats) *stats = local_stats;
  return StatusCode::kOk;
}

}  // namespace bitflow
