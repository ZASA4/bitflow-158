#include "bitflow/speculative.hpp"

#include <algorithm>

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
  Xoshiro256 rng(0);
  std::vector<int32_t> logits;
  std::vector<int32_t> draft_logits;

  // Prefill both target and draft caches on prompt.
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    StatusCode st = model.forward_token(
        prompt[i], static_cast<uint32_t>(i), 1, target_kv, backend,
        cfg.n_layers, logits);
    if (st != StatusCode::kOk) return st;
    ++local_stats.target_forwards;
    st = model.forward_token(prompt[i], static_cast<uint32_t>(i), 2, draft_kv,
                             backend, use_draft, draft_logits);
    if (st != StatusCode::kOk) return st;
  }

  // First token is directly emitted from exact target prefill logits.
  if (max_new_tokens > 0) {
    out_tokens.push_back(TernaryTransformer::select_token(logits, true, rng));
  }

  while (out_tokens.size() < max_new_tokens) {
    const std::size_t remaining = max_new_tokens - out_tokens.size();
    const std::size_t k = std::min(gamma, remaining);
    const std::size_t base_pos = prompt.size() + out_tokens.size() - 1;

    // 1) Propose up to k draft tokens using early-exit layers.
    std::vector<uint32_t> proposed;
    proposed.reserve(k);
    uint32_t cur_tok = out_tokens.back();
    const std::size_t draft_base_len = draft_kv.seq_length(2);
    for (std::size_t i = 0; i < k; ++i) {
      const StatusCode st = model.forward_token(
          cur_tok, static_cast<uint32_t>(base_pos + i), 2, draft_kv, backend,
          use_draft, draft_logits);
      if (st != StatusCode::kOk) return st;
      cur_tok = TernaryTransformer::select_token(draft_logits, true, rng);
      proposed.push_back(cur_tok);
    }
    local_stats.draft_tokens_proposed += proposed.size();

    // 2) Verify draft tokens against exact full-layer target logits.
    std::size_t accepted = 0;
    uint32_t verify_in = out_tokens.back();
    uint32_t corrected_tok = 0;
    bool mismatch = false;
    for (std::size_t i = 0; i < proposed.size(); ++i) {
      const StatusCode st = model.forward_token(
          verify_in, static_cast<uint32_t>(base_pos + i), 1, target_kv, backend,
          cfg.n_layers, logits);
      if (st != StatusCode::kOk) return st;
      ++local_stats.target_forwards;
      const uint32_t target_tok =
          TernaryTransformer::select_token(logits, true, rng);
      if (target_tok == proposed[i]) {
        out_tokens.push_back(target_tok);
        verify_in = target_tok;
        ++accepted;
      } else {
        corrected_tok = target_tok;
        mismatch = true;
        break;
      }
    }
    local_stats.draft_tokens_accepted += accepted;

    if (mismatch) {
      // Exact target correction emitted; roll back draft KV to match target.
      out_tokens.push_back(corrected_tok);
      draft_kv.truncate_sequence(2, draft_base_len + accepted);
      // Re-sync draft cache on the accepted prefix + correction? Keep draft
      // cache exact by truncating to draft_base_len and replaying only mismatch
      // boundary if needed. Here target_kv already consumed base_pos+accepted,
      // so draft_kv stays at draft_base_len + accepted (one step behind
      // out_tokens.back(), ready to advance next loop).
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
