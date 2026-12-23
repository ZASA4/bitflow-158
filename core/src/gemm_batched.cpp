#include "bitflow/gemm_batched.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

#if defined(__ARM_FEATURE_DOTPROD)
alignas(16) constexpr int8_t kLutT0[16] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0};
alignas(16) constexpr int8_t kLutT1[16] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
alignas(16) constexpr int8_t kLutT2[32] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0};
alignas(16) constexpr int8_t kLutT3[32] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0};

inline void zip4x4_s8(int8x16_t t0, int8x16_t t1, int8x16_t t2, int8x16_t t3,
                      int8x16_t& w0, int8x16_t& w1, int8x16_t& w2, int8x16_t& w3) noexcept {
  const int8x16_t z01_lo = vzip1q_s8(t0, t1), z01_hi = vzip2q_s8(t0, t1);
  const int8x16_t z23_lo = vzip1q_s8(t2, t3), z23_hi = vzip2q_s8(t2, t3);
  w0 = vreinterpretq_s8_s16(vzip1q_s16(vreinterpretq_s16_s8(z01_lo), vreinterpretq_s16_s8(z23_lo)));
  w1 = vreinterpretq_s8_s16(vzip2q_s16(vreinterpretq_s16_s8(z01_lo), vreinterpretq_s16_s8(z23_lo)));
  w2 = vreinterpretq_s8_s16(vzip1q_s16(vreinterpretq_s16_s8(z01_hi), vreinterpretq_s16_s8(z23_hi)));
  w3 = vreinterpretq_s8_s16(vzip2q_s16(vreinterpretq_s16_s8(z01_hi), vreinterpretq_s16_s8(z23_hi)));
}

inline void decode_trit5_to_4x4(uint8x16_t w, uint8x16_t c57, uint8x16_t c9, int8x16_t l0, int8x16_t l1,
                                const int8x16x2_t& l2, const int8x16x2_t& l3, int8x16_t& w0,
                                int8x16_t& w1, int8x16_t& w2, int8x16_t& w3, int8x16_t& t4) noexcept {
  const uint8x16_t p_lo = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(w), vget_low_u8(c57)));
  const uint8x16_t p_hi = vreinterpretq_u8_u16(vmull_high_u8(w, c57));
  const uint8x16_t q = vshrq_n_u8(vuzp2q_u8(p_lo, p_hi), 1);
  const uint8x16_t r = vmlsq_u8(w, q, c9);
  t4 = vsubq_s8(vreinterpretq_s8_u8(vcltq_u8(q, vdupq_n_u8(9u))),
                vreinterpretq_s8_u8(vcgeq_u8(q, vdupq_n_u8(18u))));
  zip4x4_s8(vqtbl1q_s8(l0, r), vqtbl1q_s8(l1, r), vqtbl2q_s8(l2, q), vqtbl2q_s8(l3, q), w0, w1, w2, w3);
}

inline void sdot_8row_b8(int8x16_t wa, int8x16_t wb, const int32_t* xp,
                         int32x4_t a0[8], int32x4_t a1[8]) noexcept {
  const int8x16_t x0 = vreinterpretq_s8_s32(vld1q_s32(xp + 0));
  const int8x16_t x1 = vreinterpretq_s8_s32(vld1q_s32(xp + 4));
  a0[0] = vdotq_laneq_s32(a0[0], wa, x0, 0); a1[0] = vdotq_laneq_s32(a1[0], wb, x0, 0);
  a0[1] = vdotq_laneq_s32(a0[1], wa, x0, 1); a1[1] = vdotq_laneq_s32(a1[1], wb, x0, 1);
  a0[2] = vdotq_laneq_s32(a0[2], wa, x0, 2); a1[2] = vdotq_laneq_s32(a1[2], wb, x0, 2);
  a0[3] = vdotq_laneq_s32(a0[3], wa, x0, 3); a1[3] = vdotq_laneq_s32(a1[3], wb, x0, 3);
  a0[4] = vdotq_laneq_s32(a0[4], wa, x1, 0); a1[4] = vdotq_laneq_s32(a1[4], wb, x1, 0);
  a0[5] = vdotq_laneq_s32(a0[5], wa, x1, 1); a1[5] = vdotq_laneq_s32(a1[5], wb, x1, 1);
  a0[6] = vdotq_laneq_s32(a0[6], wa, x1, 2); a1[6] = vdotq_laneq_s32(a1[6], wb, x1, 2);
  a0[7] = vdotq_laneq_s32(a0[7], wa, x1, 3); a1[7] = vdotq_laneq_s32(a1[7], wb, x1, 3);
}

inline void sdot_8row_bs(int8x16_t wa, int8x16_t wb, const int32_t* xp,
                         std::size_t bs, int32x4_t a0[8], int32x4_t a1[8]) noexcept {
  for (std::size_t bi = 0; bi < bs; ++bi) {
    const int8x16_t xv = vreinterpretq_s8_s32(vdupq_n_s32(xp[bi]));
    a0[bi] = vdotq_s32(a0[bi], wa, xv); a1[bi] = vdotq_s32(a1[bi], wb, xv);
  }
}

// Single-pass trit5 decode into L1D-hot 4-group micro-block, then SDOT B=8
// across rows 0..7 (16 regs) and rows 8..15 (16 regs) with ZERO register spills!
StatusCode exec_tile_sdot_b8(const uint8_t* tile_ptr, std::size_t k_groups,
                             std::size_t rows, std::size_t r_base,
                             std::size_t valid, const int32_t* x03,
                             const int32_t* x4, std::size_t batch,
                             int64_t* c_out) noexcept {
  const uint8x16_t c57 = vdupq_n_u8(57u), c9 = vdupq_n_u8(9u);
  const int8x16_t l0 = vld1q_s8(kLutT0), l1 = vld1q_s8(kLutT1);
  const int8x16x2_t l2 = {{vld1q_s8(kLutT2), vld1q_s8(kLutT2 + 16)}};
  const int8x16x2_t l3 = {{vld1q_s8(kLutT3), vld1q_s8(kLutT3 + 16)}};
  uint8x16_t max_seen = vdupq_n_u8(0u);
  const std::size_t n_g4 = (k_groups + 3u) >> 2;
  constexpr std::size_t kBlkG = 64u;
  alignas(16) int8_t lo_w[kBlkG * 2u][16], hi_w[kBlkG * 2u][16];
  alignas(16) int8_t lo_u[(kBlkG >> 2) * 2u][16], hi_u[(kBlkG >> 2) * 2u][16];

  for (std::size_t b0 = 0; b0 < batch; b0 += 8u) {
    const std::size_t bs = std::min<std::size_t>(8u, batch - b0);
    int32x4_t a0[8], a1[8];
    int64_t s_lo[8][8] = {}, s_hi[8][8] = {};
    for (std::size_t g0 = 0; g0 < k_groups; g0 += kBlkG) {
      const std::size_t gn = std::min(kBlkG, k_groups - g0), gq = (gn + 3u) >> 2;
      for (std::size_t q = 0; q < gq; ++q) {
        int8x16_t t4v[4] = {vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0), vdupq_n_s8(0)};
        for (std::size_t s = 0; s < 4u && q * 4u + s < gn; ++s) {
          const std::size_t idx = q * 4u + s;
          if ((idx & 3u) == 0u) __builtin_prefetch(tile_ptr + (g0 + idx + 16) * kTileRows, 0, 0);
          const uint8x16_t w = vld1q_u8(tile_ptr + (g0 + idx) * kTileRows);
          max_seen = vmaxq_u8(max_seen, w);
          int8x16_t w0, w1, w2, w3;
          decode_trit5_to_4x4(w, c57, c9, l0, l1, l2, l3, w0, w1, w2, w3, t4v[s]);
          vst1q_s8(lo_w[idx * 2u + 0], w0); vst1q_s8(lo_w[idx * 2u + 1], w1);
          vst1q_s8(hi_w[idx * 2u + 0], w2); vst1q_s8(hi_w[idx * 2u + 1], w3);
        }
        int8x16_t u0, u1, u2, u3;
        zip4x4_s8(t4v[0], t4v[1], t4v[2], t4v[3], u0, u1, u2, u3);
        vst1q_s8(lo_u[q * 2u + 0], u0); vst1q_s8(lo_u[q * 2u + 1], u1);
        vst1q_s8(hi_u[q * 2u + 0], u2); vst1q_s8(hi_u[q * 2u + 1], u3);
      }
      auto sweep_half = [&](const int8_t (*hw)[16], const int8_t (*hu)[16], int64_t out[8][8]) {
        for (std::size_t bi = 0; bi < 8u; ++bi) a0[bi] = a1[bi] = vdupq_n_s32(0);
        if (bs == 8u) {
          for (std::size_t i = 0; i < gn; ++i)
            sdot_8row_b8(vld1q_s8(hw[i * 2u]), vld1q_s8(hw[i * 2u + 1]), x03 + (g0 + i) * batch + b0, a0, a1);
          for (std::size_t q = 0; q < gq; ++q)
            sdot_8row_b8(vld1q_s8(hu[q * 2u]), vld1q_s8(hu[q * 2u + 1]), x4 + std::min((g0 >> 2) + q, n_g4 - 1u) * batch + b0, a0, a1);
        } else {
          for (std::size_t i = 0; i < gn; ++i)
            sdot_8row_bs(vld1q_s8(hw[i * 2u]), vld1q_s8(hw[i * 2u + 1]), x03 + (g0 + i) * batch + b0, bs, a0, a1);
          for (std::size_t q = 0; q < gq; ++q)
            sdot_8row_bs(vld1q_s8(hu[q * 2u]), vld1q_s8(hu[q * 2u + 1]), x4 + std::min((g0 >> 2) + q, n_g4 - 1u) * batch + b0, bs, a0, a1);
        }
        for (std::size_t bi = 0; bi < bs; ++bi) {
          int32_t t[8]; vst1q_s32(t, a0[bi]); vst1q_s32(t + 4, a1[bi]);
          for (int k = 0; k < 8; ++k) out[bi][k] += static_cast<int64_t>(t[k]);
        }
      };
      sweep_half(lo_w, lo_u, s_lo);
      sweep_half(hi_w, hi_u, s_hi);
    }
    for (std::size_t bi = 0; bi < bs; ++bi) {
      int64_t* dst = c_out + (b0 + bi) * rows + r_base;
      for (std::size_t k = 0; k < 8u && k < valid; ++k) dst[k] = s_lo[bi][k];
      for (std::size_t k = 0; k < 8u && 8u + k < valid; ++k) dst[8u + k] = s_hi[bi][k];
    }
  }
  return (vmaxvq_u8(max_seen) >= kTrit5States) ? StatusCode::kInvalidEncoding : StatusCode::kOk;
}
#endif

}  // namespace

StatusCode gemm_tile16_batched_luts(const uint8_t* tile16, std::size_t tile_len,
                                    std::size_t rows, std::size_t cols,
                                    const LutArena* luts, std::size_t batch,
                                    int64_t* c_out, std::size_t c_len,
                                    ThreadPool* pool) {
  if (batch == 0 || rows == 0 || cols == 0) {
    if (batch > 0 && rows > 0 && c_out && c_len >= batch * rows) {
      std::fill(c_out, c_out + batch * rows, int64_t{0});
    }
    return StatusCode::kOk;
  }
  if (!tile16 || !luts || !c_out) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols), nt = tile16_row_tiles(rows);
  std::size_t tk = 0, need_w = 0, need_c = 0;
  if (!checked_mul_sz(nt, kg, tk) || !checked_mul_sz(tk, kTileRows, need_w) ||
      !checked_mul_sz(batch, rows, need_c)) return StatusCode::kOverflow;
  if (tile_len < need_w || c_len < need_c) return StatusCode::kOutOfRange;

  auto run_range = [&](std::size_t tb, std::size_t te) -> StatusCode {
    for (std::size_t t = tb; t < te; ++t) {
      const uint8_t* tp = tile16 + t * kg * kTileRows;
      const std::size_t rb = t * kTileRows;
      const std::size_t valid = (rows - rb < kTileRows) ? (rows - rb) : kTileRows;
      for (std::size_t b = 0; b < batch; ++b)
        std::fill(c_out + b * rows + rb, c_out + b * rows + rb + valid, int64_t{0});
      for (std::size_t g = 0; g < kg; ++g) {
        const uint8_t* slice = tp + g * kTileRows;
        for (std::size_t lane = 0; lane < kTileRows; ++lane) {
          const uint8_t code = slice[lane];
          if (!is_valid_trit5_byte(code)) return StatusCode::kInvalidEncoding;
          if (lane < valid) {
            for (std::size_t b = 0; b < batch; ++b)
              c_out[b * rows + rb + lane] += static_cast<int64_t>(luts[b].lut243_data()[g].v[code]);
          }
        }
      }
    }
    return StatusCode::kOk;
  };
  if (!pool || pool->num_threads() <= 1 || nt <= 1) return run_range(0, nt);
  std::atomic<uint32_t> ferr{0};
  pool->parallel_for_dynamic(nt, 2u, [&](std::size_t tb, std::size_t te) {
    const StatusCode st = run_range(tb, te);
    if (st != StatusCode::kOk) {
      uint32_t exp = 0;
      ferr.compare_exchange_strong(exp, static_cast<uint32_t>(st), std::memory_order_acq_rel);
    }
  });
  return static_cast<StatusCode>(ferr.load(std::memory_order_acquire));
}

StatusCode gemm_tile16_batched(const uint8_t* tile16, std::size_t tile_len,
                               std::size_t rows, std::size_t cols,
                               const int8_t* x_batch, std::size_t batch,
                               int64_t* c_out, std::size_t c_len,
                               ThreadPool* pool,
                               std::vector<LutArena>& arenas) {
  if (batch == 0 || rows == 0 || cols == 0) {
    return gemm_tile16_batched_luts(tile16, tile_len, rows, cols, nullptr,
                                    batch, c_out, c_len, pool);
  }
  if (!tile16 || !x_batch || !c_out) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols), nt = tile16_row_tiles(rows);
  std::size_t tk = 0, need_w = 0, need_c = 0;
  if (!checked_mul_sz(nt, kg, tk) || !checked_mul_sz(tk, kTileRows, need_w) ||
      !checked_mul_sz(batch, rows, need_c)) return StatusCode::kOverflow;
  if (tile_len < need_w || c_len < need_c) return StatusCode::kOutOfRange;

#if defined(__ARM_FEATURE_DOTPROD)
  (void)arenas;
  const std::size_t n_g4 = (kg + 3u) >> 2;
  thread_local std::vector<int32_t> x03, x4;
  if (x03.size() < kg * batch) x03.resize(kg * batch);
  if (x4.size() < n_g4 * batch) x4.resize(n_g4 * batch);
  int32_t* x03_p = x03.data();
  int32_t* x4_p = x4.data();
  for (std::size_t g = 0; g < kg; ++g) {
    const std::size_t c0 = g * 5u;
    for (std::size_t b = 0; b < batch; ++b) {
      int8_t v[4] = {0, 0, 0, 0};
      const int8_t* xb = x_batch + b * cols;
      for (std::size_t k = 0; k < 4u && c0 + k < cols; ++k) v[k] = xb[c0 + k];
      std::memcpy(&x03_p[g * batch + b], v, 4u);
    }
  }
  for (std::size_t g4 = 0; g4 < n_g4; ++g4) {
    for (std::size_t b = 0; b < batch; ++b) {
      int8_t v[4] = {0, 0, 0, 0};
      const int8_t* xb = x_batch + b * cols;
      for (std::size_t s = 0; s < 4u; ++s) {
        const std::size_t col = (g4 * 4u + s) * 5u + 4u;
        if (col < cols) v[s] = xb[col];
      }
      std::memcpy(&x4_p[g4 * batch + b], v, 4u);
    }
  }
  auto run_sdot = [&](std::size_t tb, std::size_t te) -> StatusCode {
    for (std::size_t t = tb; t < te; ++t) {
      const std::size_t rb = t * kTileRows;
      const std::size_t valid = (rows - rb < kTileRows) ? (rows - rb) : kTileRows;
      const StatusCode st = exec_tile_sdot_b8(tile16 + t * kg * kTileRows, kg, rows,
                                              rb, valid, x03_p, x4_p, batch, c_out);
      if (st != StatusCode::kOk) return st;
    }
    return StatusCode::kOk;
  };
  if (!pool || pool->num_threads() <= 1 || nt <= 1) return run_sdot(0, nt);
  std::atomic<uint32_t> ferr{0};
  const std::size_t chunk = (nt >= pool->num_threads() * 8u) ? 4u : 2u;
  pool->parallel_for_dynamic(nt, chunk, [&](std::size_t tb, std::size_t te) {
    const StatusCode st = run_sdot(tb, te);
    if (st != StatusCode::kOk) {
      uint32_t exp = 0;
      ferr.compare_exchange_strong(exp, static_cast<uint32_t>(st), std::memory_order_acq_rel);
    }
  });
  return static_cast<StatusCode>(ferr.load(std::memory_order_acquire));
#else
  if (arenas.size() < batch) arenas.resize(batch);
  for (std::size_t b = 0; b < batch; ++b) {
    arenas[b].ensure_capacity(kg);
    const StatusCode st = arenas[b].build_lut243_only(x_batch + b * cols, cols);
    if (st != StatusCode::kOk) return st;
  }
  return gemm_tile16_batched_luts(tile16, tile_len, rows, cols, arenas.data(),
                                  batch, c_out, c_len, pool);
#endif
}

}  // namespace bitflow
