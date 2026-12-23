#pragma once

#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tmac_lut.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Fused QKV ternary projection: quantizes x and builds activation LUT ONCE,
// then computes Q, K, V projections over TILE16 weights in a single pass.
StatusCode fused_qkv_ternary(const uint8_t* wq_t16, std::size_t wq_len,
                             const uint8_t* wk_t16, std::size_t wk_len,
                             const uint8_t* wv_t16, std::size_t wv_len,
                             std::size_t dim, std::size_t kv_dim,
                             const int32_t* x_q16, int32_t* q_out,
                             int32_t* k_out, int32_t* v_out,
                             ThreadPool* pool, LutArena& arena,
                             int8_t* x_i8_scratch);

// Fused SwiGLU ternary block: builds input activation LUT ONCE, computes
// gate + up projections, applies exact fixed-point Q16.16 SiLU gating in L1,
// quantizes gated hidden vector, and projects through W_down.
StatusCode fused_swiglu_ternary(const uint8_t* wg_t16, std::size_t wg_len,
                                const uint8_t* wu_t16, std::size_t wu_len,
                                const uint8_t* wd_t16, std::size_t wd_len,
                                std::size_t dim, std::size_t hidden_dim,
                                const int32_t* x_q16, int32_t* out_q16,
                                ThreadPool* pool, LutArena& arena_in,
                                LutArena& arena_hid, int8_t* x_i8_scratch,
                                int8_t* h_i8_scratch, int64_t* gate_acc,
                                int64_t* up_acc, int32_t* mid_q16,
                                int64_t* down_acc);

}  // namespace bitflow
