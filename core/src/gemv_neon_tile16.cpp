#include "bitflow/gemv_neon.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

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

#if defined(__aarch64__) || defined(__arm64__)
// Exact two's-complement deferred-carry accumulation over kFlushG = 42 groups:
//   sum27(q) = lo27 + 256*hi27, lo27 in [0,255], hi27 in [-2,1]
//   sum9(r)  = lo9  + 256*hi9,  lo9  in [0,255], hi9  in [-1,0]
// Over 42 groups:
//   acc_lo in [0, 42*510 = 21420] <= 65535 (uint16x8_t, zero overflow)
//   acc_hi in [42*-3 = -126, 42*1 = 42]    (int8x16_t, zero overflow!)
struct TileAcc {
  uint16x8_t lo0, lo1;
  int8x16_t hi;
  inline void zero() noexcept {
    lo0 = vdupq_n_u16(0);
    lo1 = vdupq_n_u16(0);
    hi = vdupq_n_s8(0);
  }
};

inline void neon_qr(uint8x16_t w, uint8x16_t c57, uint8x16_t c9,
                    uint8x16_t& q, uint8x16_t& r) noexcept {
  const uint8x16_t p_lo = vreinterpretq_u8_u16(
      vmull_u8(vget_low_u8(w), vget_low_u8(c57)));
  const uint8x16_t p_hi = vreinterpretq_u8_u16(vmull_high_u8(w, c57));
  q = vshrq_n_u8(vuzp2q_u8(p_lo, p_hi), 1);
  r = vmlsq_u8(w, q, c9);
}

inline void neon_acc_qr(uint8x16_t q, uint8x16_t r,
                        const uint8x16x2_t& t_lo27, const uint8x16x2_t& t_hi27,
                        uint8x16_t t_lo9, uint8x16_t t_hi9,
                        TileAcc& a) noexcept {
  const uint8x16_t l27 = vqtbl2q_u8(t_lo27, q);
  const int8x16_t h27 = vreinterpretq_s8_u8(vqtbl2q_u8(t_hi27, q));
  const uint8x16_t l9 = vqtbl1q_u8(t_lo9, r);
  const int8x16_t h9 = vreinterpretq_s8_u8(vqtbl1q_u8(t_hi9, r));
  a.lo0 = vaddw_u8(a.lo0, vget_low_u8(l27));
  a.lo1 = vaddw_high_u8(a.lo1, l27);
  a.lo0 = vaddw_u8(a.lo0, vget_low_u8(l9));
  a.lo1 = vaddw_high_u8(a.lo1, l9);
  a.hi = vaddq_s8(a.hi, vaddq_s8(h27, h9));
}

inline void load_lut_regs(const LutGroupSplit& lut, uint8x16x2_t& t_lo27,
                          uint8x16x2_t& t_hi27, uint8x16_t& t_lo9,
                          uint8x16_t& t_hi9) noexcept {
  t_lo27 = {{vld1q_u8(lut.lo27), vld1q_u8(lut.lo27 + 16)}};
  t_hi27 = {{vld1q_u8(lut.hi27), vld1q_u8(lut.hi27 + 16)}};
  t_lo9 = vld1q_u8(lut.lo9);
  t_hi9 = vld1q_u8(lut.hi9);
}

inline void flush_add_y_neon(const TileAcc& a, std::size_t rows,
                             std::size_t tile_idx, int64_t* y) noexcept {
  const int16x8_t h0 = vmovl_s8(vget_low_s8(a.hi));
  const int16x8_t h1 = vmovl_s8(vget_high_s8(a.hi));
  const int32x4_t v0 = vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a.lo0))),
                                 vshll_n_s16(vget_low_s16(h0), 8));
  const int32x4_t v1 = vaddq_s32(vreinterpretq_s32_u32(vmovl_high_u16(a.lo0)),
                                 vshll_high_n_s16(h0, 8));
  const int32x4_t v2 = vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a.lo1))),
                                 vshll_n_s16(vget_low_s16(h1), 8));
  const int32x4_t v3 = vaddq_s32(vreinterpretq_s32_u32(vmovl_high_u16(a.lo1)),
                                 vshll_high_n_s16(h1, 8));
  const std::size_t rb = tile_idx * kTileRows;
  if (rows - rb >= kTileRows) {
    int64_t* p = y + rb;
    vst1q_s64(p + 0, vaddw_s32(vld1q_s64(p + 0), vget_low_s32(v0))); vst1q_s64(p + 2, vaddw_high_s32(vld1q_s64(p + 2), v0));
    vst1q_s64(p + 4, vaddw_s32(vld1q_s64(p + 4), vget_low_s32(v1))); vst1q_s64(p + 6, vaddw_high_s32(vld1q_s64(p + 6), v1));
    vst1q_s64(p + 8, vaddw_s32(vld1q_s64(p + 8), vget_low_s32(v2))); vst1q_s64(p + 10, vaddw_high_s32(vld1q_s64(p + 10), v2));
    vst1q_s64(p + 12, vaddw_s32(vld1q_s64(p + 12), vget_low_s32(v3))); vst1q_s64(p + 14, vaddw_high_s32(vld1q_s64(p + 14), v3));
  } else {
    int32_t tmp[kTileRows];
    vst1q_s32(tmp + 0, v0); vst1q_s32(tmp + 4, v1);
    vst1q_s32(tmp + 8, v2); vst1q_s32(tmp + 12, v3);
    const std::size_t valid = rows - rb;
    for (std::size_t lane = 0; lane < valid; ++lane) {
      y[rb + lane] += static_cast<int64_t>(tmp[lane]);
    }
  }
}
#endif

}  // namespace

StatusCode gemv_neon_tile16_range(const uint8_t* tile16, std::size_t k_groups,
                                  std::size_t rows, std::size_t tile_begin,
                                  std::size_t tile_end, const LutArena& arena,
                                  int64_t* y) noexcept {
  if (tile_begin >= tile_end) return StatusCode::kOk;
  if (!tile16 || !y) return StatusCode::kInvalidArg;
  if (arena.k_groups() < k_groups) return StatusCode::kOutOfRange;

  const std::size_t r0 = tile_begin * kTileRows;
  const std::size_t r1 =
      (tile_end * kTileRows < rows) ? (tile_end * kTileRows) : rows;
  for (std::size_t r = r0; r < r1; ++r) y[r] = 0;

#if defined(__aarch64__) || defined(__arm64__)
  constexpr std::size_t kFlushG = 42u;
  const LutGroupSplit* luts = arena.split_data();
  const uint8x16_t c57 = vdupq_n_u8(57u), c9 = vdupq_n_u8(9u);
  const std::size_t tile_stride = k_groups * kTileRows;
  uint8x16_t max_seen = vdupq_n_u8(0u);
  std::size_t t = tile_begin;

  // Quad-tile (64-row) loop with 4x LUT register reuse and zero stack stalls.
  for (; t + 4 <= tile_end; t += 4) {
    const uint8_t* ta = tile16 + (t + 0) * tile_stride;
    const uint8_t* tb = ta + tile_stride;
    const uint8_t* tc = tb + tile_stride;
    const uint8_t* td = tc + tile_stride;
    for (std::size_t g0 = 0; g0 < k_groups; g0 += kFlushG) {
      const std::size_t g1 =
          (k_groups - g0 < kFlushG) ? k_groups : (g0 + kFlushG);
      TileAcc a, b, c, d;
      a.zero(); b.zero(); c.zero(); d.zero();
      for (std::size_t g = g0; g < g1; ++g) {
        if ((g & 3u) == 0u) {
          __builtin_prefetch(ta + (g + 16) * kTileRows, 0, 1); __builtin_prefetch(tb + (g + 16) * kTileRows, 0, 1);
          __builtin_prefetch(tc + (g + 16) * kTileRows, 0, 1); __builtin_prefetch(td + (g + 16) * kTileRows, 0, 1);
        }
        uint8x16x2_t tl, th;
        uint8x16_t t9l, t9h;
        load_lut_regs(luts[g], tl, th, t9l, t9h);
        const std::size_t off = g * kTileRows;
        const uint8x16_t wa = vld1q_u8(ta + off), wb = vld1q_u8(tb + off);
        const uint8x16_t wc = vld1q_u8(tc + off), wd = vld1q_u8(td + off);
        max_seen = vmaxq_u8(max_seen, vmaxq_u8(vmaxq_u8(wa, wb), vmaxq_u8(wc, wd)));
        uint8x16_t qa, ra, qb, rb;
        neon_qr(wa, c57, c9, qa, ra);
        neon_qr(wb, c57, c9, qb, rb);
        neon_acc_qr(qa, ra, tl, th, t9l, t9h, a);
        neon_acc_qr(qb, rb, tl, th, t9l, t9h, b);
        neon_qr(wc, c57, c9, qa, ra);
        neon_qr(wd, c57, c9, qb, rb);
        neon_acc_qr(qa, ra, tl, th, t9l, t9h, c);
        neon_acc_qr(qb, rb, tl, th, t9l, t9h, d);
      }
      flush_add_y_neon(a, rows, t + 0, y);
      flush_add_y_neon(b, rows, t + 1, y);
      flush_add_y_neon(c, rows, t + 2, y);
      flush_add_y_neon(d, rows, t + 3, y);
    }
  }

  for (; t + 2 <= tile_end; t += 2) {
    const uint8_t* ta = tile16 + t * tile_stride;
    const uint8_t* tb = ta + tile_stride;
    for (std::size_t g0 = 0; g0 < k_groups; g0 += kFlushG) {
      const std::size_t g1 =
          (k_groups - g0 < kFlushG) ? k_groups : (g0 + kFlushG);
      TileAcc a, b;
      a.zero(); b.zero();
      for (std::size_t g = g0; g < g1; ++g) {
        uint8x16x2_t tl, th;
        uint8x16_t t9l, t9h;
        load_lut_regs(luts[g], tl, th, t9l, t9h);
        const std::size_t off = g * kTileRows;
        const uint8x16_t wa = vld1q_u8(ta + off), wb = vld1q_u8(tb + off);
        max_seen = vmaxq_u8(max_seen, vmaxq_u8(wa, wb));
        uint8x16_t qa, ra, qb, rb;
        neon_qr(wa, c57, c9, qa, ra);
        neon_qr(wb, c57, c9, qb, rb);
        neon_acc_qr(qa, ra, tl, th, t9l, t9h, a);
        neon_acc_qr(qb, rb, tl, th, t9l, t9h, b);
      }
      flush_add_y_neon(a, rows, t + 0, y);
      flush_add_y_neon(b, rows, t + 1, y);
    }
  }

  for (; t < tile_end; ++t) {
    const uint8_t* tp = tile16 + t * tile_stride;
    for (std::size_t g0 = 0; g0 < k_groups; g0 += kFlushG) {
      const std::size_t g1 =
          (k_groups - g0 < kFlushG) ? k_groups : (g0 + kFlushG);
      TileAcc a;
      a.zero();
      for (std::size_t g = g0; g < g1; ++g) {
        uint8x16x2_t tl, th;
        uint8x16_t t9l, t9h;
        load_lut_regs(luts[g], tl, th, t9l, t9h);
        const uint8x16_t w = vld1q_u8(tp + g * kTileRows);
        max_seen = vmaxq_u8(max_seen, w);
        uint8x16_t q, r;
        neon_qr(w, c57, c9, q, r);
        neon_acc_qr(q, r, tl, th, t9l, t9h, a);
      }
      flush_add_y_neon(a, rows, t, y);
    }
  }
  if (vmaxvq_u8(max_seen) >= kTrit5States) return StatusCode::kInvalidEncoding;
#else
  const Lut243Group* luts = arena.lut243_data();
  for (std::size_t t = tile_begin; t < tile_end; ++t) {
    const uint8_t* tp = tile16 + t * k_groups * kTileRows;
    const std::size_t rb = t * kTileRows;
    const std::size_t valid = (rows - rb < kTileRows) ? (rows - rb) : kTileRows;
    for (std::size_t g = 0; g < k_groups; ++g) {
      const uint8_t* slice = tp + g * kTileRows;
      const int16_t* tbl = luts[g].v;
      for (std::size_t lane = 0; lane < kTileRows; ++lane) {
        const uint8_t code = slice[lane];
        if (!is_valid_trit5_byte(code)) return StatusCode::kInvalidEncoding;
        if (lane < valid) y[rb + lane] += static_cast<int64_t>(tbl[code]);
      }
    }
  }
#endif
  return StatusCode::kOk;
}

StatusCode gemv_neon_tile16(const uint8_t* tile16, std::size_t tile_len,
                            std::size_t rows, std::size_t cols,
                            const LutArena& arena, int64_t* y,
                            std::size_t y_len) noexcept {
  if (rows == 0 || cols == 0) {
    if (rows > 0 && y && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
    return StatusCode::kOk;
  }
  if (!tile16 || !y) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  const std::size_t nt = tile16_row_tiles(rows);
  std::size_t need = 0, tk = 0;
  if (!checked_mul_sz(nt, kg, tk) || !checked_mul_sz(tk, kTileRows, need)) {
    return StatusCode::kOverflow;
  }
  if (tile_len < need || y_len < rows) return StatusCode::kOutOfRange;
  return gemv_neon_tile16_range(tile16, kg, rows, 0, nt, arena, y);
}

StatusCode gemv_neon_tile16_x(const uint8_t* tile16, std::size_t tile_len,
                              std::size_t rows, std::size_t cols,
                              const int8_t* x, std::size_t x_len, int64_t* y,
                              std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    if (rows > 0 && y && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
    return StatusCode::kOk;
  }
  if (!x || x_len < cols) return StatusCode::kInvalidArg;
  thread_local LutArena tls_arena;
  tls_arena.ensure_capacity(packed_row_bytes(cols));
#if defined(__aarch64__) || defined(__arm64__)
  StatusCode st = tls_arena.build_split_only(x, cols);
#else
  StatusCode st = tls_arena.build_lut243_only(x, cols);
#endif
  if (st != StatusCode::kOk) return st;
  return gemv_neon_tile16(tile16, tile_len, rows, cols, tls_arena, y, y_len);
}

}  // namespace bitflow
