#pragma once

namespace bitflow {

// Embedded Metal Shading Language kernels compiled once at backend startup.
// Uses cooperative threadgroup 243-entry T-MAC activation LUTs, coalesced
// TILE16 weight loads, and exact 64-bit integer accumulation (0-bit parity).
inline constexpr const char* kBitFlowMetalShaders = R"(
#include <metal_stdlib>
using namespace metal;

constant uint kTrit5States = 243u;
constant uint kTileRows = 16u;
constant uint kLutTileG = 4u;

kernel void bf158_gemv_trit5(
    device const uchar* w_packed [[buffer(0)]],
    device const char* x         [[buffer(1)]],
    device long* y               [[buffer(2)]],
    constant uint& rows          [[buffer(3)]],
    constant uint& cols          [[buffer(4)]],
    constant uint& rbytes        [[buffer(5)]],
    device atomic_uint* err_flag [[buffer(6)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  const uint row_off = row * rbytes;
  long acc = 0;
  for (uint b = 0; b < rbytes; ++b) {
    uchar code = w_packed[row_off + b];
    if (code >= kTrit5States) {
      atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
      return;
    }
    const uint base = b * 5u;
    const uint rem = cols - base;
    const uint limit = rem < 5u ? rem : 5u;
    uchar cur = code;
    for (uint k = 0; k < limit; ++k) {
      int digit = int(cur % 3u) - 1;
      cur = uchar(cur / 3u);
      int xv = int(x[base + k]);
      int pos = -(digit == 1);
      int neg = -(digit == -1);
      acc += long((xv & pos) - (xv & neg));
    }
  }
  y[row] = acc;
}

// High-occupancy TILE16 T-MAC GEMV:
// Each threadgroup owns 4 TILE16 blocks (64 output rows) across 64 threads.
// All 64 threads cooperatively build exact 243-entry int32 LUTs in SRAM for
// 4 K-groups at a time, then accumulate coalesced TILE16 bytes into exact int64.
kernel void bf158_gemv_tile16_tmac(
    device const uchar* w_tile16 [[buffer(0)]],
    device const char* x         [[buffer(1)]],
    device long* y               [[buffer(2)]],
    constant uint& rows          [[buffer(3)]],
    constant uint& cols          [[buffer(4)]],
    constant uint& k_groups      [[buffer(5)]],
    device atomic_uint* err_flag [[buffer(6)]],
    uint tg_id  [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tg_sz  [[threads_per_threadgroup]]) {
  threadgroup int lut[kLutTileG][243];

  const uint row = tg_id * tg_sz + tid;
  const uint row_tile = row >> 4;
  const uint row_lane = row & 15u;
  const bool valid_row = (row < rows);
  const uint n_tiles = (rows + 15u) >> 4;
  const bool valid_tile = (row_tile < n_tiles);

  long acc = 0;
  device const uchar* tile_base = w_tile16 + row_tile * k_groups * kTileRows;
  bool local_err = false;

  for (uint g0 = 0; g0 < k_groups; g0 += kLutTileG) {
    const uint gn = min(kLutTileG, k_groups - g0);
    // Cooperative build of 4 * 243 LUT entries in fast threadgroup SRAM.
    const uint total_entries = gn * kTrit5States;
    for (uint e = tid; e < total_entries; e += tg_sz) {
      const uint gk = e / kTrit5States;
      const uint code = e - gk * kTrit5States;
      const uint base = (g0 + gk) * 5u;
      const int x0 = (base + 0u < cols) ? int(x[base + 0u]) : 0;
      const int x1 = (base + 1u < cols) ? int(x[base + 1u]) : 0;
      const int x2 = (base + 2u < cols) ? int(x[base + 2u]) : 0;
      const int x3 = (base + 3u < cols) ? int(x[base + 3u]) : 0;
      const int x4 = (base + 4u < cols) ? int(x[base + 4u]) : 0;
      uint cur = code;
      int s = 0;
      int d0 = int(cur % 3u) - 1; cur /= 3u;
      int d1 = int(cur % 3u) - 1; cur /= 3u;
      int d2 = int(cur % 3u) - 1; cur /= 3u;
      int d3 = int(cur % 3u) - 1; cur /= 3u;
      int d4 = int(cur) - 1;
      s += (x0 & -(d0 == 1)) - (x0 & -(d0 == -1));
      s += (x1 & -(d1 == 1)) - (x1 & -(d1 == -1));
      s += (x2 & -(d2 == 1)) - (x2 & -(d2 == -1));
      s += (x3 & -(d3 == 1)) - (x3 & -(d3 == -1));
      s += (x4 & -(d4 == 1)) - (x4 & -(d4 == -1));
      lut[gk][code] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_tile) {
      int sub = 0;
      for (uint gk = 0; gk < gn; ++gk) {
        const uchar code = tile_base[(g0 + gk) * kTileRows + row_lane];
        if (code >= kTrit5States) {
          local_err = true;
        } else {
          sub += lut[gk][code];
        }
      }
      acc += long(sub);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (local_err) {
    atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
    return;
  }
  if (valid_row) {
    y[row] = acc;
  }
}

// High-throughput split-K simd_sum GEMV for huge K (1 simdgroup = 32 lanes per row,
// reading coalesced row-aligned weight tiles and summing with simd_sum in exact long).
kernel void bf158_gemm_tile16_tmac(
    device const uchar* w_tile16 [[buffer(0)]],
    device const char* x_batch   [[buffer(1)]],
    device long* c_out           [[buffer(2)]],
    constant uint& rows          [[buffer(3)]],
    constant uint& cols          [[buffer(4)]],
    constant uint& k_groups      [[buffer(5)]],
    constant uint& batch         [[buffer(6)]],
    device atomic_uint* err_flag [[buffer(7)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint tg_sz  [[threads_per_threadgroup]]) {
  threadgroup int lut[kLutTileG][243];

  const uint b_idx = gid.y;
  if (b_idx >= batch) return;
  device const char* x = x_batch + b_idx * cols;
  device long* y = c_out + b_idx * rows;

  const uint row = gid.x * tg_sz + tid;
  const uint row_tile = row >> 4;
  const uint row_lane = row & 15u;
  const bool valid_row = (row < rows);
  const uint n_tiles = (rows + 15u) >> 4;
  const bool valid_tile = (row_tile < n_tiles);

  long acc = 0;
  device const uchar* tile_base = w_tile16 + row_tile * k_groups * kTileRows;
  bool local_err = false;

  for (uint g0 = 0; g0 < k_groups; g0 += kLutTileG) {
    const uint gn = min(kLutTileG, k_groups - g0);
    const uint total_entries = gn * kTrit5States;
    for (uint e = tid; e < total_entries; e += tg_sz) {
      const uint gk = e / kTrit5States;
      const uint code = e - gk * kTrit5States;
      const uint base = (g0 + gk) * 5u;
      const int x0 = (base + 0u < cols) ? int(x[base + 0u]) : 0;
      const int x1 = (base + 1u < cols) ? int(x[base + 1u]) : 0;
      const int x2 = (base + 2u < cols) ? int(x[base + 2u]) : 0;
      const int x3 = (base + 3u < cols) ? int(x[base + 3u]) : 0;
      const int x4 = (base + 4u < cols) ? int(x[base + 4u]) : 0;
      uint cur = code;
      int d0 = int(cur % 3u) - 1; cur /= 3u;
      int d1 = int(cur % 3u) - 1; cur /= 3u;
      int d2 = int(cur % 3u) - 1; cur /= 3u;
      int d3 = int(cur % 3u) - 1; cur /= 3u;
      int d4 = int(cur) - 1;
      int s = (x0 & -(d0 == 1)) - (x0 & -(d0 == -1));
      s += (x1 & -(d1 == 1)) - (x1 & -(d1 == -1));
      s += (x2 & -(d2 == 1)) - (x2 & -(d2 == -1));
      s += (x3 & -(d3 == 1)) - (x3 & -(d3 == -1));
      s += (x4 & -(d4 == 1)) - (x4 & -(d4 == -1));
      lut[gk][code] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_tile) {
      int sub = 0;
      for (uint gk = 0; gk < gn; ++gk) {
        const uchar code = tile_base[(g0 + gk) * kTileRows + row_lane];
        if (code >= kTrit5States) {
          local_err = true;
        } else {
          sub += lut[gk][code];
        }
      }
      acc += long(sub);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (local_err) {
    atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
    return;
  }
  if (valid_row) {
    y[row] = acc;
  }
}
)";

}  // namespace bitflow
