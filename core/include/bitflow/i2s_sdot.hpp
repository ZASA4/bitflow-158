#pragma once

#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

// Register-native 2-bit two's-complement ternary format (00=0, 01=+1, 11=-1).
// Each 16-byte block stores 64 trits in strided-16 planar lane order so ARMv8.4
// SDOT loads 4x16 contiguous activations with zero register permutation:
//   byte[i] bits [1:0] -> col base + i
//   byte[i] bits [3:2] -> col base + 16 + i
//   byte[i] bits [5:4] -> col base + 32 + i
//   byte[i] bits [7:6] -> col base + 48 + i
inline constexpr std::size_t kI2sBlockCols = 64;
inline constexpr std::size_t kI2sBlockBytes = 16;

constexpr std::size_t i2s_row_bytes(std::size_t cols) noexcept {
  return ((cols + kI2sBlockCols - 1u) / kI2sBlockCols) * kI2sBlockBytes;
}

struct I2sMatrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t row_bytes = 0;
  std::vector<uint8_t> data;
};

// Exact bijection transcoder from a single packed trit5 row into strided-16 I2S.
// Rejects any illegal trit5 code >= 243. Padding columns >= cols are zeroed.
StatusCode trit5_to_i2s_tile(const uint8_t* trit5_row, std::size_t cols,
                             uint8_t* i2s_row_out) noexcept;

// Builds a full cache-line-padded I2S runtime matrix from row-major trit5.
StatusCode build_i2s_matrix(const uint8_t* trit5_packed, std::size_t rows,
                            std::size_t cols, I2sMatrix& out);

// Single-threaded register-native I2S-SDOT GEMV (exact int64 parity vs trit5).
StatusCode gemv_i2s_sdot(const I2sMatrix& mat, const int8_t* x,
                         std::size_t x_len, int64_t* y, std::size_t y_len);

// Multi-core dynamic work-stealing I2S-SDOT GEMV (exact int64 parity vs trit5).
StatusCode gemv_i2s_mt(const I2sMatrix& mat, const int8_t* x, std::size_t x_len,
                       int64_t* y, std::size_t y_len, ThreadPool& pool);

}  // namespace bitflow
