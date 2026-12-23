#pragma once

#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tmac_lut.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

// Single-pass register-tiled Batched Ternary GEMM over TILE16 weights:
//   Y[b * rows + r] = sum_{c=0..cols-1} decode_trit5(W[r,c]) * X[b * cols + c]
// Loads each TILE16 weight slice ONCE, decodes (q, r) ONCE in NEON registers,
// and reuses those index vectors across up to 4/8 token LUTs simultaneously
// using zero-spill deferred-carry TileAcc registers and dynamic P/E-core
// work-stealing. 100% 0-bit deterministic (memcmp == 0 vs per-token scalar).
StatusCode gemm_tile16_batched(const uint8_t* tile16, std::size_t tile_len,
                               std::size_t rows, std::size_t cols,
                               const int8_t* x_batch, std::size_t batch,
                               int64_t* c_out, std::size_t c_len,
                               ThreadPool* pool,
                               std::vector<LutArena>& arenas);

StatusCode gemm_tile16_batched_luts(const uint8_t* tile16, std::size_t tile_len,
                                    std::size_t rows, std::size_t cols,
                                    const LutArena* luts, std::size_t batch,
                                    int64_t* c_out, std::size_t c_len,
                                    ThreadPool* pool);

}  // namespace bitflow
