#pragma once

#include "bitflow/kv_cache.hpp"
#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Exact deterministic fixed-point 2^(-x) in Q16.16 for x >= 0 (x in Q16.16).
// Uses a 64-entry precomputed fractional LUT + exact integer right-shift.
// Zero libm/std::exp calls -> 100% bit-exact across macOS ARM64 & Linux x86_64.
uint32_t exp2_neg_q16(int64_t diff_q16) noexcept;

// Zero-allocation tiled Online Flash-Attention for GQA directly over
// PagedKvCache in deterministic Q16.16 integer arithmetic.
// Scratch memory is strictly O(head_dim + kv_dim), independent of seq_len
// (supports seq_len up to 32,768+ tokens with ZERO O(N) score buffers).
// Optional caller scratch buffers (k_buf[kv_dim], v_buf[kv_dim], acc[head_dim])
// eliminate every heap allocation in hot decode loops.
StatusCode flash_attention_gqa_q16(
    const int32_t* q_q16, uint64_t seq_id, std::size_t layer, std::size_t pos,
    std::size_t n_heads, std::size_t n_kv_heads, std::size_t head_dim,
    const PagedKvCache& kv, int32_t* out_q16,
    int32_t* scratch_k = nullptr, int32_t* scratch_v = nullptr,
    int64_t* scratch_acc = nullptr) noexcept;

// Causal batched GQA Online Flash-Attention guaranteed 0-bit identical to
// calling flash_attention_gqa_q16() sequentially for each position.
StatusCode flash_attention_gqa_batch_q16(
    const int32_t* q_batch_q16, std::size_t batch, uint64_t seq_id,
    std::size_t layer, std::size_t start_pos, std::size_t n_heads,
    std::size_t n_kv_heads, std::size_t head_dim, const PagedKvCache& kv,
    int32_t* out_batch_q16, int32_t* scratch_k = nullptr,
    int32_t* scratch_v = nullptr, int64_t* scratch_acc = nullptr) noexcept;

}  // namespace bitflow
