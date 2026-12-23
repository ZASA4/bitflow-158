#include "bitflow/transformer.hpp"
#include "bitflow/flash_attn.hpp"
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
inline uint64_t rotl64(uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }
inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
  if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
  return static_cast<int32_t>(v);
}
inline BackendKind resolve_backend(BackendKind b, bool metal_ok, std::size_t dim) noexcept {
  if (b != BackendKind::kAuto) return b;
  return (metal_ok && dim >= 1024u) ? BackendKind::kMetalGraph : BackendKind::kNeonI2sSdot;
}
}  // namespace

Xoshiro256::Xoshiro256(uint64_t seed) noexcept {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
  for (int i = 0; i < 4; ++i) {
    uint64_t t = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    t = (t ^ (t >> 27)) * 0x94D049BB133111EBULL;
    s_[i] = t ^ (t >> 31);
    z += 0x9E3779B97F4A7C15ULL;
  }
}

uint64_t Xoshiro256::next() noexcept {
  const uint64_t result = rotl64(s_[1] * 5u, 7) * 9u;
  const uint64_t t = s_[1] << 17;
  s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
  s_[2] ^= t; s_[3] = rotl64(s_[3], 45);
  return result;
}

TernaryTransformer::TernaryTransformer()
    : pool_(std::make_unique<ThreadPool>(0)), gpu_(create_gpu_backend()) {}

StatusCode TernaryTransformer::run_gemv(const uint8_t* w, std::size_t w_len,
                                        std::size_t rows, std::size_t cols,
                                        const int8_t* x, int64_t* y,
                                        BackendKind backend) const {
  switch (resolve_backend(backend, metal_available(), cols)) {
    case BackendKind::kScalar: return gemv_scalar(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeon: return gemv_neon(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMultiThread: return pool_->gemv_parallel(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMetal:
    case BackendKind::kMetalGraph: return gpu_->gemv_ternary(w, w_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeonI2sSdot: {
      I2sMatrix im;
      if (const StatusCode st = build_i2s_matrix(w, rows, cols, im); st != StatusCode::kOk) return st;
      return gemv_i2s_sdot(im, x, cols, y, rows);
    }
    case BackendKind::kAuto: break;
  }
  return StatusCode::kInvalidArg;
}

StatusCode TernaryTransformer::run_gemv_t16(const uint8_t* w_row, std::size_t w_row_len,
                                            const uint8_t* w_t16, std::size_t w_t16_len,
                                            std::size_t rows, std::size_t cols,
                                            const int8_t* x, int64_t* y,
                                            BackendKind backend) const {
  switch (resolve_backend(backend, metal_available(), cols)) {
    case BackendKind::kScalar: return gemv_scalar(w_row, w_row_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeon: return gemv_neon_tile16_x(w_t16, w_t16_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMultiThread: return pool_->gemv_tile16_parallel_x(w_t16, w_t16_len, rows, cols, x, cols, y, rows);
    case BackendKind::kMetal:
    case BackendKind::kMetalGraph: return gpu_->gemv_ternary(w_row, w_row_len, rows, cols, x, cols, y, rows);
    case BackendKind::kNeonI2sSdot: {
      I2sMatrix im;
      if (const StatusCode st = build_i2s_matrix(w_row, rows, cols, im); st != StatusCode::kOk) return st;
      return gemv_i2s_sdot(im, x, cols, y, rows);
    }
    case BackendKind::kAuto: break;
  }
  return StatusCode::kInvalidArg;
}

StatusCode TernaryTransformer::forward_token(
    uint32_t token_id, uint32_t pos, uint64_t seq_id, PagedKvCache& kv,
    BackendKind backend, std::size_t active_layers,
    std::vector<int32_t>& out_logits, ForwardTrace* trace) const {
  if (token_id >= cfg_.vocab_size || pos >= cfg_.max_seq_len) return StatusCode::kOutOfRange;
  const std::size_t dim = cfg_.dim, hidden = cfg_.hidden_dim;
  const std::size_t head_dim = dim / cfg_.n_heads, kv_dim = cfg_.n_kv_heads * head_dim;
  const std::size_t use_layers = std::min<std::size_t>(active_layers, layers_.size());
  const BackendKind bk = resolve_backend(backend, metal_available(), dim);
  if (bk == BackendKind::kNeonI2sSdot) ensure_i2s_caches();
  if (bk == BackendKind::kMetalGraph) ensure_metal_registered();

  scratch_.ensure(dim, hidden, kv_dim, head_dim, cfg_.vocab_size);
  auto& s = scratch_;
  const std::size_t emb_off = static_cast<std::size_t>(token_id) * dim;
  for (std::size_t i = 0; i < dim; ++i) s.x[i] = token_emb_[emb_off + i];
  if (trace) trace->layer_outputs.clear();

  auto proj_i2s = [&](const I2sMatrix& im, std::size_t rows, std::size_t cols,
                      const int32_t* in, int32_t* out) -> StatusCode {
    int32_t sc = 0;
    if (auto st = quantize_q16_to_i8(in, cols, s.xi.data(), sc); st != StatusCode::kOk) return st;
    const StatusCode st = (rows * cols >= 1048576u)
                              ? gemv_i2s_mt(im, s.xi.data(), cols, s.acc_proj.data(), rows, *pool_)
                              : gemv_i2s_sdot(im, s.xi.data(), cols, s.acc_proj.data(), rows);
    if (st != StatusCode::kOk) return st;
    for (std::size_t r = 0; r < rows; ++r) out[r] = clamp_i32((s.acc_proj[r] * sc) / 127);
    return StatusCode::kOk;
  };
  auto proj_q16 = [&](const std::vector<uint8_t>& wr, const std::vector<uint8_t>& wt,
                      const I2sMatrix& im, uint64_t gh, std::size_t rows, std::size_t cols,
                      const int32_t* in, int32_t* out) -> StatusCode {
    if (bk == BackendKind::kNeonI2sSdot) return proj_i2s(im, rows, cols, in, out);
    int32_t sc = 0;
    if (auto st = quantize_q16_to_i8(in, cols, s.xi.data(), sc); st != StatusCode::kOk) return st;
    StatusCode st = (bk == BackendKind::kMetalGraph)
                        ? gpu_->gemv_tile16_registered(gh, wt.data(), wt.size(), rows, cols, s.xi.data(), cols, s.acc_proj.data(), rows, 1)
                        : run_gemv_t16(wr.data(), wr.size(), wt.data(), wt.size(), rows, cols, s.xi.data(), s.acc_proj.data(), bk);
    if (st != StatusCode::kOk) return st;
    for (std::size_t r = 0; r < rows; ++r) out[r] = clamp_i32((s.acc_proj[r] * sc) / 127);
    return StatusCode::kOk;
  };

  ThreadPool* tp = (bk == BackendKind::kMultiThread) ? pool_.get() : nullptr;
  for (std::size_t l = 0; l < use_layers; ++l) {
    const auto& lw = layers_[l];
    const int64_t res_shift = (l == 0) ? 0 : 7;
    StatusCode st = rmsnorm_q16(s.x.data(), lw.rms_attn.data(), dim, 65, s.norm_x.data());
    if (st != StatusCode::kOk) return st;

    if (bk == BackendKind::kNeon || bk == BackendKind::kMultiThread) {
      st = fused_qkv_ternary(lw.wq_t16.data(), lw.wq_t16.size(), lw.wk_t16.data(), lw.wk_t16.size(),
                             lw.wv_t16.data(), lw.wv_t16.size(), dim, kv_dim, s.norm_x.data(),
                             s.q.data(), s.k.data(), s.v.data(), tp, arena_in_, s.xi.data());
      if (st != StatusCode::kOk) return st;
    } else if (bk == BackendKind::kMetalGraph) {
      int32_t sc = 0;
      if ((st = quantize_q16_to_i8(s.norm_x.data(), dim, s.xi.data(), sc)) != StatusCode::kOk) return st;
      s.da.resize(dim); s.ga.resize(std::max(hidden, kv_dim)); s.ua.resize(std::max(hidden, kv_dim));
      const GpuProjectionOp ops[3] = {
          {lw.wq_gh, lw.wq_t16.data(), lw.wq_t16.size(), dim, dim, s.da.data(), dim},
          {lw.wk_gh, lw.wk_t16.data(), lw.wk_t16.size(), kv_dim, dim, s.ga.data(), kv_dim},
          {lw.wv_gh, lw.wv_t16.data(), lw.wv_t16.size(), kv_dim, dim, s.ua.data(), kv_dim}};
      if ((st = gpu_->gemv_graph_execute(s.xi.data(), dim, ops, 3)) != StatusCode::kOk) return st;
      for (std::size_t r = 0; r < dim; ++r) s.q[r] = clamp_i32((s.da[r] * sc) / 127);
      for (std::size_t r = 0; r < kv_dim; ++r) {
        s.k[r] = clamp_i32((s.ga[r] * sc) / 127);
        s.v[r] = clamp_i32((s.ua[r] * sc) / 127);
      }
    } else {
      if ((st = proj_q16(lw.wq, lw.wq_t16, lw.wq_i2s, lw.wq_gh, dim, dim, s.norm_x.data(), s.q.data())) != StatusCode::kOk ||
          (st = proj_q16(lw.wk, lw.wk_t16, lw.wk_i2s, lw.wk_gh, kv_dim, dim, s.norm_x.data(), s.k.data())) != StatusCode::kOk ||
          (st = proj_q16(lw.wv, lw.wv_t16, lw.wv_i2s, lw.wv_gh, kv_dim, dim, s.norm_x.data(), s.v.data())) != StatusCode::kOk) return st;
    }

    for (std::size_t h = 0; h < cfg_.n_heads; ++h) apply_rope_q16(s.q.data() + h * head_dim, head_dim, pos);
    for (std::size_t h = 0; h < cfg_.n_kv_heads; ++h) apply_rope_q16(s.k.data() + h * head_dim, head_dim, pos);
    if ((st = kv.append_kv_at(seq_id, l, pos, s.k.data(), s.v.data())) != StatusCode::kOk) return st;
    if ((st = flash_attention_gqa_q16(s.q.data(), seq_id, l, pos, cfg_.n_heads, cfg_.n_kv_heads, head_dim, kv, s.attn_out.data(), s.pk.data(), s.pv.data(), s.acc_attn.data())) != StatusCode::kOk) return st;
    if ((st = proj_q16(lw.wo, lw.wo_t16, lw.wo_i2s, lw.wo_gh, dim, dim, s.attn_out.data(), s.o_proj.data())) != StatusCode::kOk) return st;
    for (std::size_t i = 0; i < dim; ++i) s.x[i] = clamp_i32(static_cast<int64_t>(s.x[i]) + (static_cast<int64_t>(s.o_proj[i]) >> res_shift));

    if ((st = rmsnorm_q16(s.x.data(), lw.rms_ffn.data(), dim, 65, s.ffn_in.data())) != StatusCode::kOk) return st;
    if (bk == BackendKind::kNeon || bk == BackendKind::kMultiThread) {
      st = fused_swiglu_ternary(lw.w_gate_t16.data(), lw.w_gate_t16.size(), lw.w_up_t16.data(), lw.w_up_t16.size(),
                                lw.w_down_t16.data(), lw.w_down_t16.size(), dim, hidden, s.ffn_in.data(), s.ffn_out.data(),
                                tp, arena_in_, arena_hid_, s.xi.data(), s.hi.data(), s.ga.data(), s.ua.data(), s.mid.data(), s.da.data());
      if (st != StatusCode::kOk) return st;
    } else if (bk == BackendKind::kMetalGraph) {
      int32_t sc = 0;
      if ((st = quantize_q16_to_i8(s.ffn_in.data(), dim, s.xi.data(), sc)) != StatusCode::kOk) return st;
      const GpuProjectionOp ops[2] = {
          {lw.w_gate_gh, lw.w_gate_t16.data(), lw.w_gate_t16.size(), hidden, dim, s.ga.data(), hidden},
          {lw.w_up_gh, lw.w_up_t16.data(), lw.w_up_t16.size(), hidden, dim, s.ua.data(), hidden}};
      if ((st = gpu_->gemv_graph_execute(s.xi.data(), dim, ops, 2)) != StatusCode::kOk) return st;
      for (std::size_t i = 0; i < hidden; ++i) {
        s.g_buf[i] = clamp_i32((s.ga[i] * sc) / 127);
        s.u_buf[i] = clamp_i32((s.ua[i] * sc) / 127);
        s.mid[i] = clamp_i32((static_cast<int64_t>(silu_q16(s.g_buf[i])) * s.u_buf[i]) >> kQ16Shift);
      }
      if ((st = proj_q16(lw.w_down, lw.w_down_t16, lw.w_down_i2s, lw.w_down_gh, dim, hidden, s.mid.data(), s.ffn_out.data())) != StatusCode::kOk) return st;
    } else {
      if ((st = proj_q16(lw.w_gate, lw.w_gate_t16, lw.w_gate_i2s, lw.w_gate_gh, hidden, dim, s.ffn_in.data(), s.g_buf.data())) != StatusCode::kOk ||
          (st = proj_q16(lw.w_up, lw.w_up_t16, lw.w_up_i2s, lw.w_up_gh, hidden, dim, s.ffn_in.data(), s.u_buf.data())) != StatusCode::kOk) return st;
      for (std::size_t i = 0; i < hidden; ++i) s.mid[i] = clamp_i32((static_cast<int64_t>(silu_q16(s.g_buf[i])) * s.u_buf[i]) >> kQ16Shift);
      if ((st = proj_q16(lw.w_down, lw.w_down_t16, lw.w_down_i2s, lw.w_down_gh, dim, hidden, s.mid.data(), s.ffn_out.data())) != StatusCode::kOk) return st;
    }
    for (std::size_t i = 0; i < dim; ++i) s.x[i] = clamp_i32(static_cast<int64_t>(s.x[i]) + (static_cast<int64_t>(s.ffn_out[i]) >> res_shift));
    if (trace) trace->layer_outputs.push_back(s.x);
  }

  if (auto st = rmsnorm_q16(s.x.data(), rms_final_.data(), dim, 65, s.x_final.data()); st != StatusCode::kOk) return st;
  out_logits.resize(cfg_.vocab_size);
  return proj_q16(lm_head_, lm_head_t16_, lm_head_i2s_, lm_head_gh_, cfg_.vocab_size, dim, s.x_final.data(), out_logits.data());
}

uint32_t TernaryTransformer::select_token(const std::vector<int32_t>& logits, bool greedy, Xoshiro256& rng) noexcept {
  if (logits.empty()) return 0;
  if (greedy || logits.size() == 1) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[best]) best = i;
    return best;
  }
  const std::size_t k = std::min<std::size_t>(4, logits.size());
  std::vector<uint32_t> idx(logits.size());
  for (uint32_t i = 0; i < logits.size(); ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                    [&](uint32_t a, uint32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
  return idx[rng.next() % k];
}

StatusCode TernaryTransformer::generate(const std::vector<uint32_t>& prompt, std::size_t max_new_tokens,
                                        BackendKind backend, uint64_t seed, bool greedy,
                                        std::vector<uint32_t>& out_tokens, std::vector<int32_t>* last_logits,
                                        ForwardTrace* last_trace, RadixKvCache* radix) const {
  if (prompt.empty()) return StatusCode::kInvalidArg;
  if (prompt.size() + max_new_tokens > cfg_.max_seq_len) return StatusCode::kOutOfRange;
  PagedKvCache kv(cfg_.n_layers, cfg_.n_kv_heads, cfg_.dim / cfg_.n_heads);
  kv.create_sequence(1);
  RadixMatch rmatch;
  std::size_t start_i = 0;
  if (radix && prompt.size() > kKvPageSize) {
    radix->match_prefix(prompt, rmatch);
    const std::size_t max_pg = (prompt.size() - 1u) / kKvPageSize;
    const std::size_t use_pg = std::min(max_pg, rmatch.page_groups.size());
    if (use_pg > 0) {
      std::vector<std::vector<std::shared_ptr<KvPageQ8>>> att(
          rmatch.page_groups.begin(), rmatch.page_groups.begin() + static_cast<std::ptrdiff_t>(use_pg));
      if (kv.attach_shared_prefix_pages(1, att) == StatusCode::kOk) start_i = use_pg * kKvPageSize;
    }
  }
  Xoshiro256 rng(seed);
  out_tokens.clear();
  std::vector<int32_t> logits;
  for (std::size_t i = start_i; i < prompt.size(); ++i) {
    if (auto st = forward_token(prompt[i], static_cast<uint32_t>(i), 1, kv, backend, cfg_.n_layers, logits, last_trace); st != StatusCode::kOk) {
      if (radix) radix->release_match(rmatch);
      return st;
    }
  }
  if (radix && prompt.size() >= kKvPageSize) radix->cache_from_sequence(kv, 1, prompt);
  if (radix) radix->release_match(rmatch);
  uint32_t next_tok = select_token(logits, greedy, rng);
  for (std::size_t step = 0; step < max_new_tokens; ++step) {
    out_tokens.push_back(next_tok);
    if (step + 1 < max_new_tokens) {
      if (auto st = forward_token(next_tok, static_cast<uint32_t>(prompt.size() + step), 1, kv, backend, cfg_.n_layers, logits, last_trace); st != StatusCode::kOk) return st;
      next_tok = select_token(logits, greedy, rng);
    }
  }
  if (last_logits) *last_logits = logits;
  return StatusCode::kOk;
}

}  // namespace bitflow
