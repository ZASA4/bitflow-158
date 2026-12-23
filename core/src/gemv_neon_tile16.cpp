#include "bitflow/gemv_neon.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

#if defined(__aarch64__) || defined(__arm64__)
// Exact hardware-LUT accumulation of one 16-row x 5-trit slice (16 bytes)
// into 4 int32x4_t accumulators (lanes 0..15).
inline void neon_accum_slice(const uint8_t* slice, const LutGroupSplit& lut,
                             int32x4_t& a0, int32x4_t& a1, int32x4_t& a2,
                             int32x4_t& a3, uint8x16_t& max_seen) noexcept {
  const uint8x16_t b = vld1q_u8(slice);
  max_seen = vmaxq_u8(max_seen, b);

  // Division-free Base-3 split for all b in [0, 242]:
  //   q = (uint16_t(b) * 57) >> 9 == b / 9  in [0, 26]
  //   r = b - 9 * q               == b % 9  in [0, 8]
  const uint8x16_t c57 = vdupq_n_u8(57u);
  const uint16x8_t p_lo = vmull_u8(vget_low_u8(b), vget_low_u8(c57));
  const uint16x8_t p_hi = vmull_high_u8(b, c57);
  const uint8x16_t q = vshrq_n_u8(
      vcombine_u8(vshrn_n_u16(p_lo, 8), vshrn_n_u16(p_hi, 8)), 1);
  const uint8x16_t r = vmlsq_u8(b, q, vdupq_n_u8(9u));

  // Hardware register LUT lookups (27-entry split via vqtbl2q_u8, 9-entry via vqtbl1q_u8).
  const uint8x16x2_t tbl_lo27 = {
      {vld1q_u8(lut.lo27), vld1q_u8(lut.lo27 + 16)}};
  const uint8x16x2_t tbl_hi27 = {
      {vld1q_u8(lut.hi27), vld1q_u8(lut.hi27 + 16)}};
  const uint8x16_t tbl_lo9 = vld1q_u8(lut.lo9);
  const uint8x16_t tbl_hi9 = vld1q_u8(lut.hi9);

  const uint8x16_t lo27 = vqtbl2q_u8(tbl_lo27, q);
  const uint8x16_t hi27 = vqtbl2q_u8(tbl_hi27, q);
  const uint8x16_t lo9 = vqtbl1q_u8(tbl_lo9, r);
  const uint8x16_t hi9 = vqtbl1q_u8(tbl_hi9, r);

  // Reconstruct little-endian signed int16 vectors via single-cycle ZIP.
  const int16x8_t s27_lo = vreinterpretq_s16_u8(vzip1q_u8(lo27, hi27));
  const int16x8_t s27_hi = vreinterpretq_s16_u8(vzip2q_u8(lo27, hi27));
  const int16x8_t s9_lo = vreinterpretq_s16_u8(vzip1q_u8(lo9, hi9));
  const int16x8_t s9_hi = vreinterpretq_s16_u8(vzip2q_u8(lo9, hi9));

  const int16x8_t sum_lo = vaddq_s16(s27_lo, s9_lo);
  const int16x8_t sum_hi = vaddq_s16(s27_hi, s9_hi);

  a0 = vaddw_s16(a0, vget_low_s16(sum_lo));
  a1 = vaddw_high_s16(a1, sum_lo);
  a2 = vaddw_s16(a2, vget_low_s16(sum_hi));
  a3 = vaddw_high_s16(a3, sum_hi);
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

  // Flush int32 accumulators into exact int64 every kFlushGroups to make
  // int32 overflow impossible for arbitrarily large K (max 640 * 65536 << 2^31).
  constexpr std::size_t kFlushGroups = 65536u;

#if defined(__aarch64__) || defined(__arm64__)
  const LutGroupSplit* luts = arena.split_data();
  for (std::size_t t = tile_begin; t < tile_end; ++t) {
    const uint8_t* tile_ptr = tile16 + t * k_groups * kTileRows;
    int64_t super[kTileRows] = {};
    uint8x16_t max_seen = vdupq_n_u8(0u);

    std::size_t g = 0;
    while (g < k_groups) {
      const std::size_t chunk_end =
          (k_groups - g < kFlushGroups) ? k_groups : (g + kFlushGroups);
      int32x4_t a0 = vdupq_n_s32(0);
      int32x4_t a1 = vdupq_n_s32(0);
      int32x4_t a2 = vdupq_n_s32(0);
      int32x4_t a3 = vdupq_n_s32(0);

      for (; g + 4 <= chunk_end; g += 4) {
        __builtin_prefetch(tile_ptr + (g + 16) * kTileRows, 0, 1);
        neon_accum_slice(tile_ptr + (g + 0) * kTileRows, luts[g + 0], a0, a1,
                         a2, a3, max_seen);
        neon_accum_slice(tile_ptr + (g + 1) * kTileRows, luts[g + 1], a0, a1,
                         a2, a3, max_seen);
        neon_accum_slice(tile_ptr + (g + 2) * kTileRows, luts[g + 2], a0, a1,
                         a2, a3, max_seen);
        neon_accum_slice(tile_ptr + (g + 3) * kTileRows, luts[g + 3], a0, a1,
                         a2, a3, max_seen);
      }
      for (; g < chunk_end; ++g) {
        neon_accum_slice(tile_ptr + g * kTileRows, luts[g], a0, a1, a2, a3,
                         max_seen);
      }

      int32_t tmp[kTileRows];
      vst1q_s32(tmp + 0, a0);
      vst1q_s32(tmp + 4, a1);
      vst1q_s32(tmp + 8, a2);
      vst1q_s32(tmp + 12, a3);
      for (std::size_t lane = 0; lane < kTileRows; ++lane) {
        super[lane] += static_cast<int64_t>(tmp[lane]);
      }
    }

    if (vmaxvq_u8(max_seen) >= kTrit5States) {
      return StatusCode::kInvalidEncoding;
    }

    const std::size_t r_base = t * kTileRows;
    const std::size_t valid =
        (rows - r_base < kTileRows) ? (rows - r_base) : kTileRows;
    for (std::size_t lane = 0; lane < valid; ++lane) {
      y[r_base + lane] = super[lane];
    }
  }
#else
  (void)kFlushGroups;
  const Lut243Group* luts = arena.lut243_data();
  for (std::size_t t = tile_begin; t < tile_end; ++t) {
    const uint8_t* tile_ptr = tile16 + t * k_groups * kTileRows;
    int64_t super[kTileRows] = {};
    for (std::size_t g = 0; g < k_groups; ++g) {
      const uint8_t* slice = tile_ptr + g * kTileRows;
      const int16_t* tbl = luts[g].v;
      for (std::size_t lane = 0; lane < kTileRows; ++lane) {
        const uint8_t code = slice[lane];
        if (!is_valid_trit5_byte(code)) return StatusCode::kInvalidEncoding;
        super[lane] += static_cast<int64_t>(tbl[code]);
      }
    }
    const std::size_t r_base = t * kTileRows;
    const std::size_t valid =
        (rows - r_base < kTileRows) ? (rows - r_base) : kTileRows;
    for (std::size_t lane = 0; lane < valid; ++lane) {
      y[r_base + lane] = super[lane];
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
  const std::size_t k_groups = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t need = 0;
  std::size_t tk = 0;
  if (!checked_mul_sz(n_tiles, k_groups, tk) ||
      !checked_mul_sz(tk, kTileRows, need)) {
    return StatusCode::kOverflow;
  }
  if (tile_len < need || y_len < rows) return StatusCode::kOutOfRange;
  return gemv_neon_tile16_range(tile16, k_groups, rows, 0, n_tiles, arena, y);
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
