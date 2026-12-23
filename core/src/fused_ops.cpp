#include "bitflow/fused_ops.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/ops.hpp"
#include "bitflow/superaccum.hpp"
#include "bitflow/trit5.hpp"

#include <limits>
#include <vector>

namespace bitflow {

namespace {

inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) {
    return std::numeric_limits<int32_t>::max();
  }
  if (v < std::numeric_limits<int32_t>::min()) {
    return std::numeric_limits<int32_t>::min();
  }
  return static_cast<int32_t>(v);
}

inline StatusCode build_arena_fast(LutArena& arena, const int8_t* x,
                                   std::size_t cols) noexcept {
  arena.ensure_capacity(packed_row_bytes(cols));
#if defined(__aarch64__) || defined(__arm64__)
  return arena.build_split_only(x, cols);
#else
  return arena.build_lut243_only(x, cols);
#endif
}

inline StatusCode run_tile16(const uint8_t* w, std::size_t w_len,
                             std::size_t rows, std::size_t cols,
                             const LutArena& arena, int64_t* y,
                             ThreadPool* pool) {
  if (pool && pool->num_threads() > 1 && rows >= 64) {
    return pool->gemv_tile16_parallel(w, w_len, rows, cols, arena, y, rows);
  }
  return gemv_neon_tile16(w, w_len, rows, cols, arena, y, rows);
}

}  // namespace

StatusCode fused_qkv_ternary(const uint8_t* wq_t16, std::size_t wq_len,
                             const uint8_t* wk_t16, std::size_t wk_len,
                             const uint8_t* wv_t16, std::size_t wv_len,
                             std::size_t dim, std::size_t kv_dim,
                             const int32_t* x_q16, int32_t* q_out,
                             int32_t* k_out, int32_t* v_out,
                             ThreadPool* pool, LutArena& arena,
                             int8_t* x_i8_scratch) {
  if (!wq_t16 || !wk_t16 || !wv_t16 || !x_q16 || !q_out || !k_out || !v_out ||
      !x_i8_scratch) {
    return StatusCode::kInvalidArg;
  }
  int32_t scale = 0;
  StatusCode st = quantize_q16_to_i8(x_q16, dim, x_i8_scratch, scale);
  if (st != StatusCode::kOk) return st;
  st = build_arena_fast(arena, x_i8_scratch, dim);
  if (st != StatusCode::kOk) return st;

  std::vector<int64_t> q_acc(dim, 0), k_acc(kv_dim, 0), v_acc(kv_dim, 0);
  if ((st = run_tile16(wq_t16, wq_len, dim, dim, arena, q_acc.data(), pool)) !=
          StatusCode::kOk ||
      (st = run_tile16(wk_t16, wk_len, kv_dim, dim, arena, k_acc.data(), pool)) !=
          StatusCode::kOk ||
      (st = run_tile16(wv_t16, wv_len, kv_dim, dim, arena, v_acc.data(), pool)) !=
          StatusCode::kOk) {
    return st;
  }
  for (std::size_t i = 0; i < dim; ++i) {
    q_out[i] = clamp_i32((q_acc[i] * scale) / 127);
  }
  for (std::size_t i = 0; i < kv_dim; ++i) {
    k_out[i] = clamp_i32((k_acc[i] * scale) / 127);
    v_out[i] = clamp_i32((v_acc[i] * scale) / 127);
  }
  return StatusCode::kOk;
}

StatusCode fused_swiglu_ternary(const uint8_t* wg_t16, std::size_t wg_len,
                                const uint8_t* wu_t16, std::size_t wu_len,
                                const uint8_t* wd_t16, std::size_t wd_len,
                                std::size_t dim, std::size_t hidden_dim,
                                const int32_t* x_q16, int32_t* out_q16,
                                ThreadPool* pool, LutArena& arena_in,
                                LutArena& arena_hid, int8_t* x_i8_scratch,
                                int8_t* h_i8_scratch, int64_t* gate_acc,
                                int64_t* up_acc, int32_t* mid_q16,
                                int64_t* down_acc) {
  if (!wg_t16 || !wu_t16 || !wd_t16 || !x_q16 || !out_q16 || !x_i8_scratch ||
      !h_i8_scratch || !gate_acc || !up_acc || !mid_q16 || !down_acc) {
    return StatusCode::kInvalidArg;
  }

  int32_t x_scale = 0;
  StatusCode st = quantize_q16_to_i8(x_q16, dim, x_i8_scratch, x_scale);
  if (st != StatusCode::kOk) return st;
  st = build_arena_fast(arena_in, x_i8_scratch, dim);
  if (st != StatusCode::kOk) return st;

  if ((st = run_tile16(wg_t16, wg_len, hidden_dim, dim, arena_in, gate_acc,
                       pool)) != StatusCode::kOk ||
      (st = run_tile16(wu_t16, wu_len, hidden_dim, dim, arena_in, up_acc,
                       pool)) != StatusCode::kOk) {
    return st;
  }

  for (std::size_t i = 0; i < hidden_dim; ++i) {
    const int32_t g = clamp_i32((gate_acc[i] * x_scale) / 127);
    const int32_t u = clamp_i32((up_acc[i] * x_scale) / 127);
    mid_q16[i] = clamp_i32((static_cast<int64_t>(silu_q16(g)) * u) >> kQ16Shift);
  }

  int32_t m_scale = 0;
  st = quantize_q16_to_i8(mid_q16, hidden_dim, h_i8_scratch, m_scale);
  if (st != StatusCode::kOk) return st;
  st = build_arena_fast(arena_hid, h_i8_scratch, hidden_dim);
  if (st != StatusCode::kOk) return st;

  st = run_tile16(wd_t16, wd_len, dim, hidden_dim, arena_hid, down_acc, pool);
  if (st != StatusCode::kOk) return st;
  for (std::size_t i = 0; i < dim; ++i) {
    out_q16[i] = clamp_i32((down_acc[i] * m_scale) / 127);
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
