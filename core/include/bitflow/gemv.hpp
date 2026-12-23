#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Multiplier-free branchless ternary GEMV:
// y[r] = sum_{c=0..cols-1} decode_trit5(W[r,c]) * x[c] accumulated in int64.
// Strictly zero multiplications and zero floating-point operations.
StatusCode gemv_scalar(const uint8_t* w_packed, std::size_t w_len,
                       std::size_t rows, std::size_t cols, const int8_t* x,
                       std::size_t x_len, int64_t* y,
                       std::size_t y_len) noexcept;

// Deterministic batched ternary GEMM:
// C[b, r] = sum_{c=0..cols-1} decode_trit5(W[r,c]) * X[b, c].
// Delegates per batch row to identical accumulation order as gemv_scalar.
StatusCode gemm_scalar(const uint8_t* w_packed, std::size_t w_len,
                       std::size_t rows, std::size_t cols, const int8_t* x_batch,
                       std::size_t batch, std::size_t x_len, int64_t* c_out,
                       std::size_t c_len) noexcept;

}  // namespace bitflow
