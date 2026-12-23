#pragma once

#include "bitflow/status.hpp"
#include "bitflow/tmac_lut.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Legacy row-major trit5 GEMV (kept for API compatibility & parity checks).
StatusCode gemv_neon(const uint8_t* w_packed, std::size_t w_len,
                     std::size_t rows, std::size_t cols, const int8_t* x,
                     std::size_t x_len, int64_t* y,
                     std::size_t y_len) noexcept;

// Computes a single row dot product for thread-pool compatibility.
StatusCode gemv_neon_row(const uint8_t* row_ptr, std::size_t rbytes,
                         std::size_t cols, const int8_t* x,
                         int64_t& out) noexcept;

// High-throughput TILE16 ARM64 NEON hardware register-LUT kernel
// using vqtbl2q_u8/vqtbl1q_u8 + division-free (b * 57) >> 9 decomposition.
// On non-ARM64 platforms executes unrolled lut243 TILE16 kernel with 0-bit parity.
StatusCode gemv_neon_tile16_range(const uint8_t* tile16, std::size_t k_groups,
                                  std::size_t rows, std::size_t tile_begin,
                                  std::size_t tile_end, const LutArena& arena,
                                  int64_t* y) noexcept;

StatusCode gemv_neon_tile16(const uint8_t* tile16, std::size_t tile_len,
                            std::size_t rows, std::size_t cols,
                            const LutArena& arena, int64_t* y,
                            std::size_t y_len) noexcept;

StatusCode gemv_neon_tile16_x(const uint8_t* tile16, std::size_t tile_len,
                              std::size_t rows, std::size_t cols,
                              const int8_t* x, std::size_t x_len, int64_t* y,
                              std::size_t y_len);

}  // namespace bitflow
