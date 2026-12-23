#include "bitflow/tmac_lut.hpp"

#include <algorithm>
#include <cstring>

namespace bitflow {

namespace {

inline void fill_split_group(int32_t x0, int32_t x1, int32_t x2, int32_t x3,
                             int32_t x4, LutGroupSplit& out) noexcept {
  const int32_t s0[3] = {-x0, 0, x0};
  const int32_t s1[3] = {-x1, 0, x1};
  int idx = 0;
  for (int t1 = 0; t1 < 3; ++t1) {
    for (int t0 = 0; t0 < 3; ++t0) {
      const uint16_t val =
          static_cast<uint16_t>(static_cast<int16_t>(s0[t0] + s1[t1]));
      out.lo9[idx] = static_cast<uint8_t>(val & 0xFFu);
      out.hi9[idx] = static_cast<uint8_t>((val >> 8) & 0xFFu);
      ++idx;
    }
  }
  for (; idx < 16; ++idx) {
    out.lo9[idx] = 0;
    out.hi9[idx] = 0;
  }

  const int32_t s2[3] = {-x2, 0, x2};
  const int32_t s3[3] = {-x3, 0, x3};
  const int32_t s4[3] = {-x4, 0, x4};
  idx = 0;
  for (int t4 = 0; t4 < 3; ++t4) {
    for (int t3 = 0; t3 < 3; ++t3) {
      const int32_t sum34 = s3[t3] + s4[t4];
      for (int t2 = 0; t2 < 3; ++t2) {
        const uint16_t val =
            static_cast<uint16_t>(static_cast<int16_t>(s2[t2] + sum34));
        out.lo27[idx] = static_cast<uint8_t>(val & 0xFFu);
        out.hi27[idx] = static_cast<uint8_t>((val >> 8) & 0xFFu);
        ++idx;
      }
    }
  }
  for (; idx < 32; ++idx) {
    out.lo27[idx] = 0;
    out.hi27[idx] = 0;
  }
}

inline void fill_lut243_group(int32_t x0, int32_t x1, int32_t x2, int32_t x3,
                              int32_t x4, Lut243Group& out) noexcept {
  const int32_t s0[3] = {-x0, 0, x0};
  const int32_t s1[3] = {-x1, 0, x1};
  const int32_t s2[3] = {-x2, 0, x2};
  const int32_t s3[3] = {-x3, 0, x3};
  const int32_t s4[3] = {-x4, 0, x4};
  int b = 0;
  for (int t4 = 0; t4 < 3; ++t4) {
    for (int t3 = 0; t3 < 3; ++t3) {
      const int32_t a34 = s3[t3] + s4[t4];
      for (int t2 = 0; t2 < 3; ++t2) {
        const int32_t a234 = s2[t2] + a34;
        for (int t1 = 0; t1 < 3; ++t1) {
          const int32_t a1234 = s1[t1] + a234;
          out.v[b++] = static_cast<int16_t>(a1234 + s0[0]);
          out.v[b++] = static_cast<int16_t>(a1234 + s0[1]);
          out.v[b++] = static_cast<int16_t>(a1234 + s0[2]);
        }
      }
    }
  }
}

}  // namespace

void LutArena::ensure_capacity(std::size_t k_groups) {
  if (split_.size() < k_groups) split_.resize(k_groups);
  if (lut243_.size() < k_groups) lut243_.resize(k_groups);
  k_groups_ = k_groups;
}

StatusCode LutArena::build_split_range(const int8_t* x, std::size_t cols,
                                       std::size_t g_begin,
                                       std::size_t g_end) noexcept {
  if (g_begin >= g_end) return StatusCode::kOk;
  if (!x) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  if (split_.size() < kg || g_end > kg) return StatusCode::kOutOfRange;
  const std::size_t full = cols / kTritsPerByte;
  const std::size_t full_end = std::min(g_end, full);
  for (std::size_t g = g_begin; g < full_end; ++g) {
    const int8_t* xp = x + g * kTritsPerByte;
    fill_split_group(xp[0], xp[1], xp[2], xp[3], xp[4], split_[g]);
  }
  if (g_end > full && full >= g_begin) {
    int32_t tail[5] = {0, 0, 0, 0, 0};
    const std::size_t base = full * kTritsPerByte;
    for (std::size_t i = 0; base + i < cols; ++i) tail[i] = x[base + i];
    fill_split_group(tail[0], tail[1], tail[2], tail[3], tail[4], split_[full]);
  }
  return StatusCode::kOk;
}

StatusCode LutArena::build_lut243_range(const int8_t* x, std::size_t cols,
                                        std::size_t g_begin,
                                        std::size_t g_end) noexcept {
  if (g_begin >= g_end) return StatusCode::kOk;
  if (!x) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  if (lut243_.size() < kg || g_end > kg) return StatusCode::kOutOfRange;
  const std::size_t full = cols / kTritsPerByte;
  const std::size_t full_end = std::min(g_end, full);
  for (std::size_t g = g_begin; g < full_end; ++g) {
    const int8_t* xp = x + g * kTritsPerByte;
    fill_lut243_group(xp[0], xp[1], xp[2], xp[3], xp[4], lut243_[g]);
  }
  if (g_end > full && full >= g_begin) {
    int32_t tail[5] = {0, 0, 0, 0, 0};
    const std::size_t base = full * kTritsPerByte;
    for (std::size_t i = 0; base + i < cols; ++i) tail[i] = x[base + i];
    fill_lut243_group(tail[0], tail[1], tail[2], tail[3], tail[4], lut243_[full]);
  }
  return StatusCode::kOk;
}

StatusCode LutArena::build_split_only(const int8_t* x,
                                      std::size_t cols) noexcept {
  if (cols == 0) {
    k_groups_ = 0;
    return StatusCode::kOk;
  }
  const std::size_t kg = packed_row_bytes(cols);
  k_groups_ = kg;
  return build_split_range(x, cols, 0, kg);
}

StatusCode LutArena::build_lut243_only(const int8_t* x,
                                       std::size_t cols) noexcept {
  if (cols == 0) {
    k_groups_ = 0;
    return StatusCode::kOk;
  }
  const std::size_t kg = packed_row_bytes(cols);
  k_groups_ = kg;
  return build_lut243_range(x, cols, 0, kg);
}

StatusCode LutArena::build_both(const int8_t* x, std::size_t cols) noexcept {
  const StatusCode s1 = build_split_only(x, cols);
  if (s1 != StatusCode::kOk) return s1;
  return build_lut243_only(x, cols);
}

}  // namespace bitflow
