#pragma once

#include "bitflow/status.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Exact deterministic integer floor(sqrt(x)) with zero libm drift.
uint64_t isqrt64(uint64_t x) noexcept;

// Deterministic Q16.16 RMSNorm using exact isqrt64 (zero float/libm ops).
// weight_q16 may be nullptr (treated as all 1.0 in Q16.16).
StatusCode rmsnorm_q16(const int32_t* x_q16, const int32_t* weight_q16,
                       std::size_t n, int32_t eps_q16,
                       int32_t* out_q16) noexcept;

// Deterministic pure-integer Q16.16 sine/cosine over phase angle in Q16.16
// radians. Guarantees bit-identical outputs across macOS and Linux.
void sincos_q16(int32_t angle_q16, int32_t& out_sin_q16,
                int32_t& out_cos_q16) noexcept;

// Applies deterministic Q16.16 RoPE rotation in-place to pairs (2i, 2i+1).
StatusCode apply_rope_q16(int32_t* vec_q16, std::size_t head_dim,
                          uint32_t position, int32_t base_inv_freq_q16 = 655) noexcept;

// Deterministic piecewise-linear SiLU approximation in Q16.16.
int32_t silu_q16(int32_t x_q16) noexcept;

// Deterministic ternary SwiGLU projection block:
// out[i] = silu_q16(gate_i) * up_i >> 16, followed by W_down projection.
StatusCode swiglu_ternary_q16(const uint8_t* w_gate, std::size_t w_gate_len,
                              const uint8_t* w_up, std::size_t w_up_len,
                              const uint8_t* w_down, std::size_t w_down_len,
                              std::size_t dim, std::size_t hidden_dim,
                              const int32_t* x_q16, BackendKind backend,
                              int32_t* out_q16) noexcept;

}  // namespace bitflow
