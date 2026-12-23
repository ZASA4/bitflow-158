#include "bitflow/gemv_neon.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/trit5.hpp"

#include <array>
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
  if (a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

inline int64_t trit_apply(int32_t w, int32_t x) noexcept {
  const int32_t pos = -(w == 1);
  const int32_t neg = -(w == -1);
  return static_cast<int64_t>((x & pos) - (x & neg));
}

#if defined(__aarch64__) || defined(__arm64__)
// Builds a 16-entry signed LUT for a given trit lane index (0..4).
// Maps d in {0, 1, 2} -> trit in {-1, 0, +1}, using 16-byte vqtbl1q_s8.
constexpr std::array<int8_t, 16> kBase3ToTritLut = {
    -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1};

// Division-by-3 / mod-3 LUT tables for 0..15 nibbles aren't sufficient alone;
// decode 16 trit5 bytes into 5 vectors of 16 trits using vqtbl1q_s8 over
// precomputed base-3 digit tables split into high/low 16-byte halves.
inline int8x16_t neon_mod3_lut(uint8x16_t v) noexcept {
  const int8x16_t lut = vld1q_s8(kBase3ToTritLut.data());
  // Since 16 == 1 (mod 3), v == q1 + r1 (mod 3).
  // After first fold: range [0, 30]. After second fold: range [0, 16].
  // After third fold: range [0, 15], direct single vqtbl1q_s8 lookup!
  const uint8x16_t s1 = vaddq_u8(vshrq_n_u8(v, 4), vandq_u8(v, vdupq_n_u8(0x0F)));
  const uint8x16_t s2 = vaddq_u8(vshrq_n_u8(s1, 4), vandq_u8(s1, vdupq_n_u8(0x0F)));
  const uint8x16_t s3 = vaddq_u8(vshrq_n_u8(s2, 4), vandq_u8(s2, vdupq_n_u8(0x0F)));
  return vqtbl1q_s8(lut, s3);
}

// Exact integer division by 3 for uint8_t in [0, 242]:
// q = (v * 86) >> 8 has max error 0 on [0, 242] using 16-bit lane shift.
// Better: zero-multiply shift-add:
// 1/3 ≈ 1/4 + 1/16 + 1/64 + 1/256.
// For v in [0, 242], (v + (v>>2) + (v>>4) + (v>>6)) is exact? Check via LUT:
// Use vqtbl1q_s8 to map remainder in [0, 15] -> floor(x/3) directly.
inline uint8x16_t neon_div3(uint8x16_t v) noexcept {
  // Exact floor(v / 3) for all uint8_t in [0, 242]:
  // (v * 171) >> 9 decomposed purely into shifts and adds (zero multiply ops).
  // Wait: check 171 = 128 + 32 + 8 + 2 + 1 -> max 242 * 171 = 41382 < 65535.
  // Actually for v = 242: 242*171 = 41382, 41382 >> 9 = 80 (exact).
  // For v = 3: 3*171 = 513, 513 >> 9 = 1 (exact).
  const uint16x8_t vl = vmovl_u8(vget_low_u8(v));
  const uint16x8_t vh = vmovl_u8(vget_high_u8(v));
  auto div3_u16 = [](uint16x8_t x) -> uint16x8_t {
    uint16x8_t sum = x;
    sum = vaddq_u16(sum, vshlq_n_u16(x, 1));
    sum = vaddq_u16(sum, vshlq_n_u16(x, 3));
    sum = vaddq_u16(sum, vshlq_n_u16(x, 5));
    sum = vaddq_u16(sum, vshlq_n_u16(x, 7));
    return vshrq_n_u16(sum, 9);
  };
  return vcombine_u8(vmovn_u16(div3_u16(vl)), vmovn_u16(div3_u16(vh)));
}

inline int64_t neon_lane_dot_masked(int8x16_t w, int8x16_t x) noexcept {
  // Branchless multiplier-free ternary product:
  // pos_mask = (w == 1), neg_mask = (w == -1)
  const uint8x16_t pos = vceqq_s8(w, vdupq_n_s8(1));
  const uint8x16_t neg = vceqq_s8(w, vdupq_n_s8(-1));
  const int8x16_t xp = vandq_s8(x, vreinterpretq_s8_u8(pos));
  const int8x16_t xn = vandq_s8(x, vreinterpretq_s8_u8(neg));
  // Widen to int16 BEFORE subtraction to prevent -(-128) overflow!
  const int16x8_t d_lo = vsubl_s8(vget_low_s8(xp), vget_low_s8(xn));
  const int16x8_t d_hi = vsubl_s8(vget_high_s8(xp), vget_high_s8(xn));
  const int32x4_t s32_lo = vpaddlq_s16(d_lo);
  const int32x4_t s32_hi = vpaddlq_s16(d_hi);
  const int64x2_t s64_lo = vpaddlq_s32(s32_lo);
  const int64x2_t s64_hi = vpadalq_s32(s64_lo, s32_hi);
  return vaddvq_s64(s64_hi);
}
#endif

}  // namespace

StatusCode gemv_neon_row(const uint8_t* row_ptr, std::size_t rbytes,
                         std::size_t cols, const int8_t* x,
                         int64_t& out) noexcept {
  int64_t acc = 0;
  std::size_t b = 0;

#if defined(__aarch64__) || defined(__arm64__)
  constexpr std::size_t kChunk = 16;
  const std::size_t full_bytes = cols / kTritsPerByte;
  const uint8x16_t limit = vdupq_n_u8(kTrit5States);
  std::array<int8_t, kChunk> x0{}, x1{}, x2{}, x3{}, x4{};

  while (b + kChunk <= full_bytes) {
    const uint8x16_t raw = vld1q_u8(row_ptr + b);
    const uint8x16_t bad = vcgeq_u8(raw, limit);
    if (vmaxvq_u8(bad) != 0u) {
      return StatusCode::kInvalidEncoding;
    }

    // Gather strided-by-5 activations for each of the 5 trit lanes.
    const std::size_t base_col = b * kTritsPerByte;
    for (std::size_t i = 0; i < kChunk; ++i) {
      const int8_t* xp = x + base_col + i * kTritsPerByte;
      x0[i] = xp[0];
      x1[i] = xp[1];
      x2[i] = xp[2];
      x3[i] = xp[3];
      x4[i] = xp[4];
    }

    uint8x16_t cur = raw;
    const int8x16_t w0 = neon_mod3_lut(cur);
    cur = neon_div3(cur);
    const int8x16_t w1 = neon_mod3_lut(cur);
    cur = neon_div3(cur);
    const int8x16_t w2 = neon_mod3_lut(cur);
    cur = neon_div3(cur);
    const int8x16_t w3 = neon_mod3_lut(cur);
    cur = neon_div3(cur);
    const int8x16_t w4 = neon_mod3_lut(cur);

    acc += neon_lane_dot_masked(w0, vld1q_s8(x0.data()));
    acc += neon_lane_dot_masked(w1, vld1q_s8(x1.data()));
    acc += neon_lane_dot_masked(w2, vld1q_s8(x2.data()));
    acc += neon_lane_dot_masked(w3, vld1q_s8(x3.data()));
    acc += neon_lane_dot_masked(w4, vld1q_s8(x4.data()));
    b += kChunk;
  }
#endif

  for (; b < rbytes; ++b) {
    const uint8_t code = row_ptr[b];
    if (!is_valid_trit5_byte(code)) {
      return StatusCode::kInvalidEncoding;
    }
    const auto& t = kTrit5DecodeLut[code];
    const std::size_t base = b * kTritsPerByte;
    const std::size_t rem = cols - base;
    if (rem >= kTritsPerByte) {
      acc += trit_apply(t[0], x[base + 0]);
      acc += trit_apply(t[1], x[base + 1]);
      acc += trit_apply(t[2], x[base + 2]);
      acc += trit_apply(t[3], x[base + 3]);
      acc += trit_apply(t[4], x[base + 4]);
    } else {
      for (std::size_t k = 0; k < rem; ++k) {
        acc += trit_apply(t[k], x[base + k]);
      }
    }
  }

  out = acc;
  return StatusCode::kOk;
}

StatusCode gemv_neon(const uint8_t* w_packed, std::size_t w_len,
                     std::size_t rows, std::size_t cols, const int8_t* x,
                     std::size_t x_len, int64_t* y,
                     std::size_t y_len) noexcept {
  if (rows == 0 || cols == 0) {
    if (rows > 0 && y != nullptr && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) {
        y[r] = 0;
      }
    }
    return StatusCode::kOk;
  }
  if (w_packed == nullptr || x == nullptr || y == nullptr) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t rbytes = packed_row_bytes(cols);
  std::size_t need_w = 0;
  if (!checked_mul_sz(rows, rbytes, need_w)) {
    return StatusCode::kOverflow;
  }
  if (w_len < need_w || x_len < cols || y_len < rows) {
    return StatusCode::kOutOfRange;
  }
  for (std::size_t r = 0; r < rows; ++r) {
    const StatusCode st =
        gemv_neon_row(w_packed + r * rbytes, rbytes, cols, x, y[r]);
    if (st != StatusCode::kOk) {
      return st;
    }
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
