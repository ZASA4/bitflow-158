#include "bitflow/transformer.hpp"
#include "bitflow/fused_ops.hpp"
#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/ops.hpp"
#include "bitflow/superaccum.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <limits>

namespace bitflow {

namespace {

inline uint64_t rotl64(uint64_t x, int k) noexcept {
  return (x << k) | (x >> (64 - k));
}

inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
  if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
  return static_cast<int32_t>(v);
}

}  // namespace

Xoshiro256::Xoshiro256(uint64_t seed) noexcept {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
  for (int i = 0; i < 4; ++i) {
    uint64_t t = z;
    t = (t ^ (t >> 30)) * 0xBF58476D1CE4E5B9ULL;
    t = (t ^ (t >> 27)) * 0x94D049BB133111EBULL;
    s_[i] = t ^ (t >> 31);
    z += 0x9E3779B97F4A7C15ULL;
  }
}

uint64_t Xoshiro256::next() noexcept {
  const uint64_t result = rotl64(s_[1] * 5u, 7) * 9u;
  const uint64_t t = s_[1] << 17;
  s_[2] ^= s_[0];
  s_[3] ^= s_[1];
  s_[1] ^= s_[2];
  s_[0] ^= s_[3];
  s_[2] ^= t;
  s_[3] = rotl64(s_[3], 45);
  return result;
}

TernaryTransformer::TernaryTransformer()
    : pool_(std::make_unique<ThreadPool>(0)), gpu_(create_gpu_backend()) {}

StatusCode TernaryTransformer::run_gemv(const uint8_t* w, std::size_t w_len,
                                        std::size_t rows, std::size_t cols,
                                        const int8_t* x, int64_t* y,
                                        BackendKind backend) const {
  switch (backend) {
    case BackendKind::kScalar:
      return gemv_scalar(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeon:
      return gemv_neon(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMultiThread:
      return pool_->gemv_parallel(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMetal:
      return gpu_->gemv_ternary(w, w_len, rows, cols, x, cols, y, rows);
  }
  return StatusCode::kInvalidArg;
}

StatusCode TernaryTransformer::run_gemv_t16(const uint8_t* w_row,
                                            std::size_t w_row_len,
                                            const uint8_t* w_t16,
                                            std::size_t w_t16_len,
                                            std::size_t rows, std::size_t cols,
                                            const int8_t* x, int64_t* y,
                                            BackendKind backend) const {
  switch (backend) {
    case BackendKind::kScalar:
      return gemv_scalar(w_row, w_row_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeon:
      return gemv_neon_tile16_x(w_t16, w_t16_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMultiThread:
      return pool_->gemv_tile16_parallel_x(w_t16, w_t16_len, rows, cols, x,
                                           cols, y, rows);
    case BackendKind::kMetal:
      return gpu_->gemv_ternary(w_row, w_row_len, rows, cols, x, cols, y, rows);
  }
  return StatusCode::kInvalidArg;
}

StatusCode TernaryTransformer::forward_token(
    uint32_t token_id, uint32_t pos, uint64_t seq_id, PagedKvCache& kv,
    BackendKind backend, std::size_t active_layers,
    std::vector<int32_t>& out_logits, ForwardTrace* trace) const {
  if (token_id >= cfg_.vocab_size || pos >= cfg_.max_seq_len) {
    return StatusCode::kOutOfRange;
  }
  const std::size_t dim = cfg_.dim;
  const std::size_t hidden = cfg_.hidden_dim;
  const std::size_t head_dim = dim / cfg_.n_heads;
  const std::size_t kv_dim = cfg_.n_kv_heads * head_dim;
  const std::size_t kv_group = cfg_.n_heads / cfg_.n_kv_heads;
  const std::size_t use_layers = std::min<std::size_t>(active_layers, layers_.size());

  std::vector<int32_t> x(dim, 0);
  const std::size_t emb_off = static_cast<std::size_t>(token_id) * dim;
  for (std::size_t i = 0; i < dim; ++i) x[i] = token_emb_[emb_off + i];
  if (trace) trace->layer_outputs.clear();

  auto proj_q16 = [&](const std::vector<uint8_t>& wr,
                      const std::vector<uint8_t>& wt, std::size_t rows,
                      std::size_t cols, const std::vector<int32_t>& in,
                      std::vector<int32_t>& out) -> StatusCode {
    std::vector<int8_t> xi(cols, 0);
    int32_t scale = 0;
    StatusCode st = quantize_q16_to_i8(in.data(), cols, xi.data(), scale);
    if (st != StatusCode::kOk) return st;
    std::vector<int64_t> acc(rows, 0);
    st = run_gemv_t16(wr.data(), wr.size(), wt.data(), wt.size(), rows, cols,
                      xi.data(), acc.data(), backend);
    if (st != StatusCode::kOk) return st;
    out.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) {
      out[r] = clamp_i32((acc[r] * scale) / 127);
    }
    return StatusCode::kOk;
  };

  for (std::size_t l = 0; l < use_layers; ++l) {
    const auto& lw = layers_[l];
    // Deep residual scaling (1/16 on layers >= 1, matching 1/sqrt(2*L)) keeps
    // early-exit layer-0 draft predictions strongly aligned with full target.
    const int64_t res_shift = (l == 0) ? 0 : 4;
    std::vector<int32_t> norm_x(dim, 0), q(dim, 0), k(kv_dim, 0), v(kv_dim, 0);
    std::vector<int32_t> attn_out(dim, 0), o_proj;
    StatusCode st = rmsnorm_q16(x.data(), lw.rms_attn.data(), dim, 65, norm_x.data());
    if (st != StatusCode::kOk) return st;

    if (backend == BackendKind::kNeon || backend == BackendKind::kMultiThread) {
      std::vector<int8_t> xi(dim, 0);
      ThreadPool* tp = (backend == BackendKind::kMultiThread) ? pool_.get() : nullptr;
      st = fused_qkv_ternary(lw.wq_t16.data(), lw.wq_t16.size(),
                             lw.wk_t16.data(), lw.wk_t16.size(),
                             lw.wv_t16.data(), lw.wv_t16.size(),
                             dim, kv_dim, norm_x.data(), q.data(), k.data(),
                             v.data(), tp, arena_in_, xi.data());
      if (st != StatusCode::kOk) return st;
    } else {
      if ((st = proj_q16(lw.wq, lw.wq_t16, dim, dim, norm_x, q)) != StatusCode::kOk ||
          (st = proj_q16(lw.wk, lw.wk_t16, kv_dim, dim, norm_x, k)) != StatusCode::kOk ||
          (st = proj_q16(lw.wv, lw.wv_t16, kv_dim, dim, norm_x, v)) != StatusCode::kOk) {
        return st;
      }
    }

    for (std::size_t h = 0; h < cfg_.n_heads; ++h) apply_rope_q16(q.data() + h * head_dim, head_dim, pos);
    for (std::size_t h = 0; h < cfg_.n_kv_heads; ++h) apply_rope_q16(k.data() + h * head_dim, head_dim, pos);
    if ((st = kv.append_kv(seq_id, l, k.data(), v.data())) != StatusCode::kOk) return st;

    std::vector<int32_t> pk(kv_dim, 0), pv(kv_dim, 0);
    for (std::size_t h = 0; h < cfg_.n_heads; ++h) {
      const std::size_t kvh = h / kv_group;
      std::vector<int64_t> acc_v(head_dim, 0);
      int64_t weight_sum = 1;
      for (std::size_t p = 0; p <= pos; ++p) {
        if ((st = kv.read_kv(seq_id, l, p, pk.data(), pv.data())) != StatusCode::kOk) return st;
        int64_t dot = 0;
        for (std::size_t d = 0; d < head_dim; ++d) {
          dot += (static_cast<int64_t>(q[h * head_dim + d]) * pk[kvh * head_dim + d]) >> kQ16Shift;
        }
        const int64_t w_score = std::max<int64_t>(1, (dot / static_cast<int64_t>(head_dim)) + 16);
        weight_sum += w_score;
        for (std::size_t d = 0; d < head_dim; ++d) {
          acc_v[d] += static_cast<int64_t>(pv[kvh * head_dim + d]) * w_score;
        }
      }
      for (std::size_t d = 0; d < head_dim; ++d) {
        attn_out[h * head_dim + d] = clamp_i32(acc_v[d] / weight_sum);
      }
    }
    if ((st = proj_q16(lw.wo, lw.wo_t16, dim, dim, attn_out, o_proj)) != StatusCode::kOk) return st;
    for (std::size_t i = 0; i < dim; ++i) {
      x[i] = clamp_i32(static_cast<int64_t>(x[i]) + (static_cast<int64_t>(o_proj[i]) >> res_shift));
    }

    std::vector<int32_t> ffn_in(dim, 0), ffn_out(dim, 0);
    st = rmsnorm_q16(x.data(), lw.rms_ffn.data(), dim, 65, ffn_in.data());
    if (st != StatusCode::kOk) return st;
    if (backend == BackendKind::kNeon || backend == BackendKind::kMultiThread) {
      std::vector<int8_t> xi(dim, 0), hi(hidden, 0);
      std::vector<int64_t> ga(hidden, 0), ua(hidden, 0), da(dim, 0);
      std::vector<int32_t> mid(hidden, 0);
      ThreadPool* tp = (backend == BackendKind::kMultiThread) ? pool_.get() : nullptr;
      st = fused_swiglu_ternary(lw.w_gate_t16.data(), lw.w_gate_t16.size(),
                                lw.w_up_t16.data(), lw.w_up_t16.size(),
                                lw.w_down_t16.data(), lw.w_down_t16.size(),
                                dim, hidden, ffn_in.data(), ffn_out.data(),
                                tp, arena_in_, arena_hid_, xi.data(), hi.data(),
                                ga.data(), ua.data(), mid.data(), da.data());
      if (st != StatusCode::kOk) return st;
    } else {
      std::vector<int32_t> g, u, mid(hidden, 0);
      if ((st = proj_q16(lw.w_gate, lw.w_gate_t16, hidden, dim, ffn_in, g)) != StatusCode::kOk ||
          (st = proj_q16(lw.w_up, lw.w_up_t16, hidden, dim, ffn_in, u)) != StatusCode::kOk) {
        return st;
      }
      for (std::size_t i = 0; i < hidden; ++i) {
        mid[i] = clamp_i32((static_cast<int64_t>(silu_q16(g[i])) * u[i]) >> kQ16Shift);
      }
      if ((st = proj_q16(lw.w_down, lw.w_down_t16, dim, hidden, mid, ffn_out)) != StatusCode::kOk) return st;
    }
    for (std::size_t i = 0; i < dim; ++i) {
      x[i] = clamp_i32(static_cast<int64_t>(x[i]) + (static_cast<int64_t>(ffn_out[i]) >> res_shift));
    }
    if (trace) trace->layer_outputs.push_back(x);
  }

  std::vector<int32_t> x_final(dim, 0);
  StatusCode st = rmsnorm_q16(x.data(), rms_final_.data(), dim, 65, x_final.data());
  if (st != StatusCode::kOk) return st;
  return proj_q16(lm_head_, lm_head_t16_, cfg_.vocab_size, dim, x_final, out_logits);
}

uint32_t TernaryTransformer::select_token(const std::vector<int32_t>& logits,
                                          bool greedy,
                                          Xoshiro256& rng) noexcept {
  if (logits.empty()) return 0;
  if (greedy || logits.size() == 1) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits.size(); ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }
  const std::size_t k = std::min<std::size_t>(4, logits.size());
  std::vector<uint32_t> idx(logits.size());
  for (uint32_t i = 0; i < logits.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k),
                    idx.end(), [&](uint32_t a, uint32_t b) {
                      return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
                    });
  return idx[rng.next() % k];
}

StatusCode TernaryTransformer::generate(const std::vector<uint32_t>& prompt,
                                        std::size_t max_new_tokens,
                                        BackendKind backend, uint64_t seed,
                                        bool greedy,
                                        std::vector<uint32_t>& out_tokens,
                                        std::vector<int32_t>* last_logits,
                                        ForwardTrace* last_trace) const {
  if (prompt.empty()) return StatusCode::kInvalidArg;
  if (prompt.size() + max_new_tokens > cfg_.max_seq_len) return StatusCode::kOutOfRange;
  PagedKvCache kv(cfg_.n_layers, cfg_.n_kv_heads, cfg_.dim / cfg_.n_heads);
  kv.create_sequence(1);
  Xoshiro256 rng(seed);
  out_tokens.clear();
  std::vector<int32_t> logits;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    const StatusCode st = forward_token(prompt[i], static_cast<uint32_t>(i), 1,
                                        kv, backend, cfg_.n_layers, logits, last_trace);
    if (st != StatusCode::kOk) return st;
  }
  uint32_t next_tok = select_token(logits, greedy, rng);
  for (std::size_t step = 0; step < max_new_tokens; ++step) {
    out_tokens.push_back(next_tok);
    if (step + 1 < max_new_tokens) {
      const StatusCode st = forward_token(
          next_tok, static_cast<uint32_t>(prompt.size() + step), 1, kv, backend,
          cfg_.n_layers, logits, last_trace);
      if (st != StatusCode::kOk) return st;
      next_tok = select_token(logits, greedy, rng);
    }
  }
  if (last_logits) *last_logits = logits;
  return StatusCode::kOk;
}

}  // namespace bitflow
