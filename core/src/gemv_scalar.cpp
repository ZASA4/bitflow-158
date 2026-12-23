#include "bitflow/gemv.hpp"
#include "bitflow/trit5.hpp"

#include <limits>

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

}  // namespace

StatusCode gemv_scalar(const uint8_t* w_packed, std::size_t w_len,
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
    const uint8_t* row_ptr = w_packed + r * rbytes;
    int64_t acc = 0;
    for (std::size_t b = 0; b < rbytes; ++b) {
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
    y[r] = acc;
  }
  return StatusCode::kOk;
}

StatusCode gemm_scalar(const uint8_t* w_packed, std::size_t w_len,
                       std::size_t rows, std::size_t cols, const int8_t* x_batch,
                       std::size_t batch, std::size_t x_len, int64_t* c_out,
                       std::size_t c_len) noexcept {
  if (batch == 0 || rows == 0) {
    return StatusCode::kOk;
  }
  if (cols > 0 && x_batch == nullptr) {
    return StatusCode::kInvalidArg;
  }
  if (c_out == nullptr) {
    return StatusCode::kInvalidArg;
  }
  std::size_t need_x = 0;
  std::size_t need_c = 0;
  if (!checked_mul_sz(batch, cols, need_x) ||
      !checked_mul_sz(batch, rows, need_c)) {
    return StatusCode::kOverflow;
  }
  if (x_len < need_x || c_len < need_c) {
    return StatusCode::kOutOfRange;
  }
  for (std::size_t b = 0; b < batch; ++b) {
    const int8_t* x_row = (cols > 0) ? (x_batch + b * cols) : nullptr;
    const StatusCode st =
        gemv_scalar(w_packed, w_len, rows, cols, x_row, cols, c_out + b * rows,
                    rows);
    if (st != StatusCode::kOk) {
      return st;
    }
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
