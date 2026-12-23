#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// ARM64 NEON hardware LUT ternary GEMV kernel using vqtbl1q_s8.
// On non-ARM64 platforms, executes deterministic portable integer fallback
// with strict 0-bit parity to gemv_scalar.
StatusCode gemv_neon(const uint8_t* w_packed, std::size_t w_len,
                     std::size_t rows, std::size_t cols, const int8_t* x,
                     std::size_t x_len, int64_t* y,
                     std::size_t y_len) noexcept;

// Computes a single row dot product for thread-pool reuse.
StatusCode gemv_neon_row(const uint8_t* row_ptr, std::size_t rbytes,
                         std::size_t cols, const int8_t* x,
                         int64_t& out) noexcept;

}  // namespace bitflow
