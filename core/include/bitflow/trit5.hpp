#pragma once

#include "bitflow/status.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace bitflow {

inline constexpr std::size_t kTritsPerByte = 5;
inline constexpr uint8_t kTrit5States = 243;  // 3^5 = 243 <= 256
inline constexpr double kBitsPerWeight = 1.60;
inline constexpr double kShannonEfficiencyPct = 99.06;

constexpr std::array<std::array<int8_t, kTritsPerByte>, kTrit5States>
build_trit5_decode_lut() noexcept {
  std::array<std::array<int8_t, kTritsPerByte>, kTrit5States> lut{};
  for (uint32_t b = 0; b < kTrit5States; ++b) {
    uint32_t v = b;
    for (std::size_t i = 0; i < kTritsPerByte; ++i) {
      lut[b][i] = static_cast<int8_t>(static_cast<int32_t>(v % 3u) - 1);
      v /= 3u;
    }
  }
  return lut;
}

inline constexpr std::array<std::array<int8_t, kTritsPerByte>, kTrit5States>
    kTrit5DecodeLut = build_trit5_decode_lut();

constexpr std::size_t packed_row_bytes(std::size_t cols) noexcept {
  return (cols + kTritsPerByte - 1u) / kTritsPerByte;
}

constexpr bool is_valid_trit5_byte(uint8_t b) noexcept {
  return b < kTrit5States;
}

constexpr StatusCode encode_trit5(const int8_t trits[kTritsPerByte],
                                  uint8_t& out) noexcept {
  uint32_t acc = 0;
  uint32_t pow3 = 1;
  for (std::size_t i = 0; i < kTritsPerByte; ++i) {
    const int8_t t = trits[i];
    if (t < -1 || t > 1) {
      return StatusCode::kInvalidArg;
    }
    acc += static_cast<uint32_t>(t + 1) * pow3;
    pow3 *= 3u;
  }
  out = static_cast<uint8_t>(acc);
  return StatusCode::kOk;
}

constexpr StatusCode decode_trit5(uint8_t b,
                                  int8_t out[kTritsPerByte]) noexcept {
  if (!is_valid_trit5_byte(b)) {
    return StatusCode::kInvalidEncoding;
  }
  const auto& row = kTrit5DecodeLut[b];
  for (std::size_t i = 0; i < kTritsPerByte; ++i) {
    out[i] = row[i];
  }
  return StatusCode::kOk;
}

StatusCode validate_trit5_buffer(const uint8_t* data, std::size_t len) noexcept;

StatusCode pack_matrix_trit5(const int8_t* trits, std::size_t rows,
                             std::size_t cols, uint8_t* out,
                             std::size_t out_len) noexcept;

StatusCode unpack_matrix_trit5(const uint8_t* packed, std::size_t packed_len,
                               std::size_t rows, std::size_t cols,
                               int8_t* out, std::size_t out_len) noexcept;

}  // namespace bitflow
