#include "bitflow/gemm_batched.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <atomic>
#include <limits>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

#if defined(__aarch64__) || defined(__arm64__)
inline void neon_accum_from_qr(uint8x16_t q, uint8x16_t r,
                               const LutGroupSplit& lut, int32x4_t& a0,
                               int32x4_t& a1, int32x4_t& a2,
                               int32x4_t& a3) noexcept {
  const uint8x16x2_t tbl_lo27 = {
      {vld1q_u8(lut.lo27), vld1q_u8(lut.lo27 + 16)}};
  const uint8x16x2_t tbl_hi27 = {
      {vld1q_u8(lut.hi27), vld1q_u8(lut.hi27 + 16)}};
  const uint8x16_t lo27 = vqtbl2q_u8(tbl_lo27, q);
  const uint8x16_t hi27 = vqtbl2q_u8(tbl_hi27, q);
  const uint8x16_t lo9 = vqtbl1q_u8(vld1q_u8(lut.lo9), r);
  const uint8x16_t hi9 = vqtbl1q_u8(vld1q_u8(lut.hi9), r);

  const int16x8_t sum_lo =
      vaddq_s16(vreinterpretq_s16_u8(vzip1q_u8(lo27, hi27)),
                vreinterpretq_s16_u8(vzip1q_u8(lo9, hi9)));
  const int16x8_t sum_hi =
      vaddq_s16(vreinterpretq_s16_u8(vzip2q_u8(lo27, hi27)),
                vreinterpretq_s16_u8(vzip2q_u8(lo9, hi9)));

  a0 = vaddw_s16(a0, vget_low_s16(sum_lo));
  a1 = vaddw_high_s16(a1, sum_lo);
  a2 = vaddw_s16(a2, vget_low_s16(sum_hi));
  a3 = vaddw_high_s16(a3, sum_hi);
}
#endif

StatusCode exec_batch_tiles(const uint8_t* tile16, std::size_t k_groups,
                            std::size_t rows, std::size_t tile_begin,
                            std::size_t tile_end, const LutArena* luts,
                            std::size_t batch, int64_t* c_out) noexcept {
  constexpr std::size_t kMaxChunkB = 8u;
  constexpr std::size_t kFlushGroups = 65536u;

  for (std::size_t t = tile_begin; t < tile_end; ++t) {
    const uint8_t* tile_ptr = tile16 + t * k_groups * kTileRows;
    const std::size_t r_base = t * kTileRows;
    const std::size_t valid =
        (rows - r_base < kTileRows) ? (rows - r_base) : kTileRows;

    for (std::size_t b0 = 0; b0 < batch; b0 += kMaxChunkB) {
      const std::size_t bs = std::min(kMaxChunkB, batch - b0);
      int64_t super[kMaxChunkB][kTileRows] = {};

#if defined(__aarch64__) || defined(__arm64__)
      uint8x16_t max_seen = vdupq_n_u8(0u);
      const uint8x16_t c57 = vdupq_n_u8(57u);
      const uint8x16_t c9 = vdupq_n_u8(9u);

      std::size_t g = 0;
      while (g < k_groups) {
        const std::size_t chunk_end =
            std::min(k_groups, g + kFlushGroups);
        int32x4_t a0[kMaxChunkB], a1[kMaxChunkB], a2[kMaxChunkB], a3[kMaxChunkB];
        for (std::size_t bi = 0; bi < bs; ++bi) {
          a0[bi] = vdupq_n_s32(0);
          a1[bi] = vdupq_n_s32(0);
          a2[bi] = vdupq_n_s32(0);
          a3[bi] = vdupq_n_s32(0);
        }

        for (; g < chunk_end; ++g) {
          if ((g & 3u) == 0u) {
            __builtin_prefetch(tile_ptr + (g + 16) * kTileRows, 0, 1);
          }
          // Load and decompose each TILE16 weight slice EXACTLY ONCE
          // across all bs batch tokens!
          const uint8x16_t w = vld1q_u8(tile_ptr + g * kTileRows);
          max_seen = vmaxq_u8(max_seen, w);
          const uint16x8_t p_lo = vmull_u8(vget_low_u8(w), vget_low_u8(c57));
          const uint16x8_t p_hi = vmull_high_u8(w, c57);
          const uint8x16_t q = vshrq_n_u8(
              vcombine_u8(vshrn_n_u16(p_lo, 8), vshrn_n_u16(p_hi, 8)), 1);
          const uint8x16_t r = vmlsq_u8(w, q, c9);

          for (std::size_t bi = 0; bi < bs; ++bi) {
            neon_accum_from_qr(q, r, luts[b0 + bi].split_data()[g], a0[bi],
                               a1[bi], a2[bi], a3[bi]);
          }
        }

        for (std::size_t bi = 0; bi < bs; ++bi) {
          int32_t tmp[kTileRows];
          vst1q_s32(tmp + 0, a0[bi]);
          vst1q_s32(tmp + 4, a1[bi]);
          vst1q_s32(tmp + 8, a2[bi]);
          vst1q_s32(tmp + 12, a3[bi]);
          for (std::size_t lane = 0; lane < valid; ++lane) {
            super[bi][lane] += static_cast<int64_t>(tmp[lane]);
          }
        }
      }
      if (vmaxvq_u8(max_seen) >= kTrit5States) {
        return StatusCode::kInvalidEncoding;
      }
#else
      (void)kFlushGroups;
      for (std::size_t g = 0; g < k_groups; ++g) {
        const uint8_t* slice = tile_ptr + g * kTileRows;
        for (std::size_t lane = 0; lane < kTileRows; ++lane) {
          const uint8_t code = slice[lane];
          if (!is_valid_trit5_byte(code)) return StatusCode::kInvalidEncoding;
          if (lane < valid) {
            for (std::size_t bi = 0; bi < bs; ++bi) {
              super[bi][lane] +=
                  static_cast<int64_t>(luts[b0 + bi].lut243_data()[g].v[code]);
            }
          }
        }
      }
#endif
      for (std::size_t bi = 0; bi < bs; ++bi) {
        int64_t* dst = c_out + (b0 + bi) * rows + r_base;
        for (std::size_t lane = 0; lane < valid; ++lane) {
          dst[lane] = super[bi][lane];
        }
      }
    }
  }
  return StatusCode::kOk;
}

}  // namespace

StatusCode gemm_tile16_batched_luts(const uint8_t* tile16, std::size_t tile_len,
                                    std::size_t rows, std::size_t cols,
                                    const LutArena* luts, std::size_t batch,
                                    int64_t* c_out, std::size_t c_len,
                                    ThreadPool* pool) {
  if (batch == 0 || rows == 0 || cols == 0) {
    if (batch > 0 && rows > 0 && c_out && c_len >= batch * rows) {
      std::fill(c_out, c_out + batch * rows, int64_t{0});
    }
    return StatusCode::kOk;
  }
  if (!tile16 || !luts || !c_out) return StatusCode::kInvalidArg;

  const std::size_t k_groups = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t tk = 0, need_w = 0, need_c = 0;
  if (!checked_mul_sz(n_tiles, k_groups, tk) ||
      !checked_mul_sz(tk, kTileRows, need_w) ||
      !checked_mul_sz(batch, rows, need_c)) {
    return StatusCode::kOverflow;
  }
  if (tile_len < need_w || c_len < need_c) return StatusCode::kOutOfRange;

  if (!pool || pool->num_threads() <= 1 || n_tiles <= 1) {
    return exec_batch_tiles(tile16, k_groups, rows, 0, n_tiles, luts, batch,
                            c_out);
  }

  std::atomic<uint32_t> first_err{static_cast<uint32_t>(StatusCode::kOk)};
  pool->parallel_for_rows(n_tiles, [&](std::size_t tb, std::size_t te) {
    const StatusCode st =
        exec_batch_tiles(tile16, k_groups, rows, tb, te, luts, batch, c_out);
    if (st != StatusCode::kOk) {
      uint32_t exp = static_cast<uint32_t>(StatusCode::kOk);
      first_err.compare_exchange_strong(exp, static_cast<uint32_t>(st),
                                        std::memory_order_acq_rel);
    }
  });
  return static_cast<StatusCode>(first_err.load(std::memory_order_acquire));
}

StatusCode gemm_tile16_batched(const uint8_t* tile16, std::size_t tile_len,
                               std::size_t rows, std::size_t cols,
                               const int8_t* x_batch, std::size_t batch,
                               int64_t* c_out, std::size_t c_len,
                               ThreadPool* pool,
                               std::vector<LutArena>& arenas) {
  if (batch == 0 || rows == 0 || cols == 0) {
    return gemm_tile16_batched_luts(tile16, tile_len, rows, cols, nullptr,
                                    batch, c_out, c_len, pool);
  }
  if (!x_batch) return StatusCode::kInvalidArg;
  if (arenas.size() < batch) arenas.resize(batch);
  const std::size_t k_groups = packed_row_bytes(cols);
  for (std::size_t b = 0; b < batch; ++b) {
    arenas[b].ensure_capacity(k_groups);
#if defined(__aarch64__) || defined(__arm64__)
    const StatusCode st = arenas[b].build_split_only(x_batch + b * cols, cols);
#else
    const StatusCode st = arenas[b].build_lut243_only(x_batch + b * cols, cols);
#endif
    if (st != StatusCode::kOk) return st;
  }
  return gemm_tile16_batched_luts(tile16, tile_len, rows, cols, arenas.data(),
                                  batch, c_out, c_len, pool);
}

}  // namespace bitflow
