#include "bitflow/transformer.hpp"
#include "bitflow/flash_attn.hpp"
#include "bitflow/gemm_batched.hpp"
#include "bitflow/ops.hpp"
#include "bitflow/superaccum.hpp"

#include <algorithm>
#include <limits>

namespace bitflow {

namespace {

inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
  if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
  return static_cast<int32_t>(v);
}

}  // namespace

StatusCode TernaryTransformer::forward_batch_slots(
    const uint32_t* tokens, const uint32_t* positions, const uint64_t* seq_ids,
    std::size_t batch, PagedKvCache& kv, BackendKind backend,
    std::size_t active_layers, std::vector<int32_t>& out_logits_batch) const {
  if (batch == 0) return StatusCode::kOk;
  if (!tokens || !positions || !seq_ids) return StatusCode::kInvalidArg;
  for (std::size_t b = 0; b < batch; ++b) {
    if (positions[b] >= cfg_.max_seq_len) return StatusCode::kOutOfRange;
    if (tokens[b] >= cfg_.vocab_size) return StatusCode::kOutOfRange;
  }

  const std::size_t dim = cfg_.dim;
  const std::size_t hidden = cfg_.hidden_dim;
  const std::size_t head_dim = dim / cfg_.n_heads;
  const std::size_t kv_dim = cfg_.n_kv_heads * head_dim;
  const std::size_t use_layers = std::min<std::size_t>(active_layers, layers_.size());
  ThreadPool* tp = (backend == BackendKind::kMultiThread) ? pool_.get() : nullptr;

  scratch_.ensure(dim, hidden, kv_dim, head_dim, cfg_.vocab_size);
  std::vector<int32_t> x_batch(batch * dim, 0);
  for (std::size_t b = 0; b < batch; ++b) {
    const std::size_t off = static_cast<std::size_t>(tokens[b]) * dim;
    for (std::size_t i = 0; i < dim; ++i) x_batch[b * dim + i] = token_emb_[off + i];
  }

  std::vector<int8_t> xi(batch * std::max(dim, hidden));
  std::vector<int32_t> scales(batch);
  std::vector<int64_t> acc(batch * std::max({dim, hidden, static_cast<std::size_t>(cfg_.vocab_size)}));

  auto proj_batch = [&](const std::vector<uint8_t>& wt16, std::size_t rows,
                        std::size_t cols, const std::vector<int32_t>& in_b,
                        std::vector<int32_t>& out_b) -> StatusCode {
    for (std::size_t b = 0; b < batch; ++b) {
      const StatusCode st = quantize_q16_to_i8(
          in_b.data() + b * cols, cols, xi.data() + b * cols, scales[b]);
      if (st != StatusCode::kOk) return st;
    }
    const StatusCode st = gemm_tile16_batched(
        wt16.data(), wt16.size(), rows, cols, xi.data(), batch, acc.data(),
        batch * rows, tp, batch_arenas_);
    if (st != StatusCode::kOk) return st;
    out_b.resize(batch * rows);
    for (std::size_t b = 0; b < batch; ++b) {
      const int64_t sc = scales[b];
      for (std::size_t r = 0; r < rows; ++r) {
        out_b[b * rows + r] = clamp_i32((acc[b * rows + r] * sc) / 127);
      }
    }
    return StatusCode::kOk;
  };

  std::vector<int32_t> norm_x(batch * dim), q_b, k_b, v_b, attn_b(batch * dim), o_b;
  std::vector<int32_t> ffn_in(batch * dim), g_b, u_b, mid_b(batch * hidden), down_b;

  for (std::size_t l = 0; l < use_layers; ++l) {
    const auto& lw = layers_[l];
    const int64_t res_shift = (l == 0) ? 0 : 7;
    for (std::size_t b = 0; b < batch; ++b) {
      rmsnorm_q16(x_batch.data() + b * dim, lw.rms_attn.data(), dim, 65,
                  norm_x.data() + b * dim);
    }
    StatusCode st = StatusCode::kOk;
    if ((st = proj_batch(lw.wq_t16, dim, dim, norm_x, q_b)) != StatusCode::kOk ||
        (st = proj_batch(lw.wk_t16, kv_dim, dim, norm_x, k_b)) != StatusCode::kOk ||
        (st = proj_batch(lw.wv_t16, kv_dim, dim, norm_x, v_b)) != StatusCode::kOk) {
      return st;
    }

    for (std::size_t b = 0; b < batch; ++b) {
      const uint32_t pos = positions[b];
      int32_t* q = q_b.data() + b * dim;
      int32_t* k = k_b.data() + b * kv_dim;
      int32_t* v = v_b.data() + b * kv_dim;
      for (std::size_t h = 0; h < cfg_.n_heads; ++h) apply_rope_q16(q + h * head_dim, head_dim, pos);
      for (std::size_t h = 0; h < cfg_.n_kv_heads; ++h) apply_rope_q16(k + h * head_dim, head_dim, pos);
      if ((st = kv.append_kv_at(seq_ids[b], l, pos, k, v)) != StatusCode::kOk) return st;
    }
    for (std::size_t b = 0; b < batch; ++b) {
      if ((st = flash_attention_gqa_q16(
               q_b.data() + b * dim, seq_ids[b], l, positions[b], cfg_.n_heads,
               cfg_.n_kv_heads, head_dim, kv, attn_b.data() + b * dim,
               scratch_.pk.data(), scratch_.pv.data(),
               scratch_.acc_attn.data())) != StatusCode::kOk) {
        return st;
      }
    }

    if ((st = proj_batch(lw.wo_t16, dim, dim, attn_b, o_b)) != StatusCode::kOk) return st;
    for (std::size_t i = 0; i < batch * dim; ++i) {
      x_batch[i] = clamp_i32(static_cast<int64_t>(x_batch[i]) + (static_cast<int64_t>(o_b[i]) >> res_shift));
    }

    for (std::size_t b = 0; b < batch; ++b) {
      rmsnorm_q16(x_batch.data() + b * dim, lw.rms_ffn.data(), dim, 65,
                  ffn_in.data() + b * dim);
    }
    if ((st = proj_batch(lw.w_gate_t16, hidden, dim, ffn_in, g_b)) != StatusCode::kOk ||
        (st = proj_batch(lw.w_up_t16, hidden, dim, ffn_in, u_b)) != StatusCode::kOk) {
      return st;
    }
    for (std::size_t i = 0; i < batch * hidden; ++i) {
      mid_b[i] = clamp_i32((static_cast<int64_t>(silu_q16(g_b[i])) * u_b[i]) >> kQ16Shift);
    }
    if ((st = proj_batch(lw.w_down_t16, dim, hidden, mid_b, down_b)) != StatusCode::kOk) return st;
    for (std::size_t i = 0; i < batch * dim; ++i) {
      x_batch[i] = clamp_i32(static_cast<int64_t>(x_batch[i]) + (static_cast<int64_t>(down_b[i]) >> res_shift));
    }
  }

  for (std::size_t b = 0; b < batch; ++b) {
    rmsnorm_q16(x_batch.data() + b * dim, rms_final_.data(), dim, 65,
                norm_x.data() + b * dim);
  }
  return proj_batch(lm_head_t16_, cfg_.vocab_size, dim, norm_x, out_logits_batch);
}

StatusCode TernaryTransformer::forward_batch(
    const uint32_t* tokens, std::size_t batch, uint32_t start_pos,
    uint64_t seq_id, PagedKvCache& kv, BackendKind backend,
    std::size_t active_layers, std::vector<int32_t>& out_logits_batch) const {
  if (batch == 0) return StatusCode::kOk;
  if (start_pos + batch > cfg_.max_seq_len) return StatusCode::kOutOfRange;
  std::vector<uint32_t> positions(batch);
  std::vector<uint64_t> seq_ids(batch, seq_id);
  for (std::size_t b = 0; b < batch; ++b) {
    positions[b] = start_pos + static_cast<uint32_t>(b);
  }
  return forward_batch_slots(tokens, positions.data(), seq_ids.data(), batch,
                             kv, backend, active_layers, out_logits_batch);
}

}  // namespace bitflow
