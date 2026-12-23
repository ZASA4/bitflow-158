#include "bitflow/trit5.hpp"

#include <limits>

namespace bitflow {

namespace {

bool checked_mul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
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

}  // namespace

StatusCode validate_trit5_buffer(const uint8_t* data,
                                 std::size_t len) noexcept {
  if (len > 0 && data == nullptr) {
    return StatusCode::kInvalidArg;
  }
  for (std::size_t i = 0; i < len; ++i) {
    if (!is_valid_trit5_byte(data[i])) {
      return StatusCode::kInvalidEncoding;
    }
  }
  return StatusCode::kOk;
}

StatusCode pack_matrix_trit5(const int8_t* trits, std::size_t rows,
                             std::size_t cols, uint8_t* out,
                             std::size_t out_len) noexcept {
  if (rows == 0 || cols == 0) {
    return StatusCode::kOk;
  }
  if (trits == nullptr || out == nullptr) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t row_bytes = packed_row_bytes(cols);
  std::size_t need_out = 0;
  if (!checked_mul(rows, row_bytes, need_out)) {
    return StatusCode::kOverflow;
  }
  if (out_len < need_out) {
    return StatusCode::kOutOfRange;
  }

  for (std::size_t r = 0; r < rows; ++r) {
    const int8_t* src = trits + r * cols;
    uint8_t* dst = out + r * row_bytes;
    for (std::size_t b = 0; b < row_bytes; ++b) {
      int8_t lane[kTritsPerByte] = {0, 0, 0, 0, 0};
      const std::size_t base = b * kTritsPerByte;
      for (std::size_t k = 0; k < kTritsPerByte && base + k < cols; ++k) {
        lane[k] = src[base + k];
      }
      uint8_t encoded = 0;
      const StatusCode st = encode_trit5(lane, encoded);
      if (st != StatusCode::kOk) {
        return st;
      }
      dst[b] = encoded;
    }
  }
  return StatusCode::kOk;
}

StatusCode unpack_matrix_trit5(const uint8_t* packed, std::size_t packed_len,
                               std::size_t rows, std::size_t cols,
                               int8_t* out, std::size_t out_len) noexcept {
  if (rows == 0 || cols == 0) {
    return StatusCode::kOk;
  }
  if (packed == nullptr || out == nullptr) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t row_bytes = packed_row_bytes(cols);
  std::size_t need_in = 0;
  std::size_t need_out = 0;
  if (!checked_mul(rows, row_bytes, need_in) ||
      !checked_mul(rows, cols, need_out)) {
    return StatusCode::kOverflow;
  }
  if (packed_len < need_in || out_len < need_out) {
    return StatusCode::kOutOfRange;
  }

  for (std::size_t r = 0; r < rows; ++r) {
    const uint8_t* src = packed + r * row_bytes;
    int8_t* dst = out + r * cols;
    for (std::size_t b = 0; b < row_bytes; ++b) {
      int8_t lane[kTritsPerByte]{};
      const StatusCode st = decode_trit5(src[b], lane);
      if (st != StatusCode::kOk) {
        return st;
      }
      const std::size_t base = b * kTritsPerByte;
      for (std::size_t k = 0; k < kTritsPerByte && base + k < cols; ++k) {
        dst[base + k] = lane[k];
      }
    }
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
