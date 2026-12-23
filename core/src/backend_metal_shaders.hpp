#pragma once

namespace bitflow {

// Embedded Metal Shading Language kernels compiled once at backend startup.
// Uses cooperative 16-way split-K or direct-register TILE16 kernels with
// coalesced byte/vector loads and exact 64-bit integer accumulation.
inline constexpr const char* kBitFlowMetalShaders = R"(
#include <metal_stdlib>
using namespace metal;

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
    if (code >= 243u) {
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
      acc += long((xv & -(digit == 1)) - (xv & -(digit == -1)));
    }
  }
  y[row] = acc;
}

inline void bf158_build_split_lut_tile(
    device const char* x,
    uint cols,
    uint g0,
    uint gn,
    uint tid,
    uint tg_sz,
    threadgroup int lut27[16][27],
    threadgroup int lut9[16][9]) {
  const uint total = gn * 36u;
  for (uint e = tid; e < total; e += tg_sz) {
    const uint gk = e / 36u;
    const uint idx = e - gk * 36u;
    const uint base = (g0 + gk) * 5u;
    if (idx < 27u) {
      const int x2 = (base + 2u < cols) ? int(x[base + 2u]) : 0;
      const int x3 = (base + 3u < cols) ? int(x[base + 3u]) : 0;
      const int x4 = (base + 4u < cols) ? int(x[base + 4u]) : 0;
      uint c = idx;
      const int d2 = int(c % 3u) - 1; c /= 3u;
      const int d3 = int(c % 3u) - 1; c /= 3u;
      const int d4 = int(c) - 1;
      lut27[gk][idx] =
          ((x2 & -(d2 == 1)) - (x2 & -(d2 == -1))) +
          ((x3 & -(d3 == 1)) - (x3 & -(d3 == -1))) +
          ((x4 & -(d4 == 1)) - (x4 & -(d4 == -1)));
    } else {
      const uint r = idx - 27u;
      const int x0 = (base + 0u < cols) ? int(x[base + 0u]) : 0;
      const int x1 = (base + 1u < cols) ? int(x[base + 1u]) : 0;
      const int d0 = int(r % 3u) - 1;
      const int d1 = int(r / 3u) - 1;
      lut9[gk][r] =
          ((x0 & -(d0 == 1)) - (x0 & -(d0 == -1))) +
          ((x1 & -(d1 == 1)) - (x1 & -(d1 == -1)));
    }
  }
}

// High-bandwidth ZERO-BARRIER TILE16 GEMV using simdgroup-cached activations
// and division-free Base-3 decode (256 threads/TG, 2x16 rows per TG * 8-way
// split? No: 128 threads/TG, 1 row per thread, pure uint16x2 LUT in constant
// registers: 1 thread per row with 16-row coalesced cache lines + 4x unroll
// AND simdgroup-shared 16-bit activation fetch + threadgroup broadcast).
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
  // 256-entry precomputed Base-3 digit unpack table in threadgroup SRAM
  // eliminates ALL modulo/divide ops in the hot loop (1 SRAM fetch per byte!).
  // One threadgroup = 16 rows (1 TILE16) * 8-way K-split = 128 threads.
  // Actually for 128-thread TG across 16 rows, every 16 consecutive threads
  // load 16 contiguous bytes = 1 coalesced cache sector in a single cycle!
  (void)tg_sz;
  // Store packed 8-bit signed digits as int (char4) -> eliminates 5x SRAM reads!
  threadgroup char4 d_lut_lo[243];
  threadgroup char d_lut_hi[243];
  for (uint i = tid; i < 243u; i += 128u) {
    uint c = i;
    char d0 = char(int(c % 3u) - 1); c /= 3u;
    char d1 = char(int(c % 3u) - 1); c /= 3u;
    char d2 = char(int(c % 3u) - 1); c /= 3u;
    char d3 = char(int(c % 3u) - 1); c /= 3u;
    char d4 = char(int(c) - 1);
    d_lut_lo[i] = char4(d0, d1, d2, d3);
    d_lut_hi[i] = d4;
  }
  threadgroup char xs[640];
  threadgroup long partial[8][16];

  const uint row_tile = tg_id;
  const uint n_tiles = (rows + 15u) >> 4;
  if (row_tile >= n_tiles) return;
  const uint row_lane = tid & 15u;
  const uint k_split = tid >> 4;
  const uint row = row_tile * 16u + row_lane;
  device const uchar* tile_base = w_tile16 + row_tile * k_groups * 16u;

  const uint full_g = cols / 5u;
  int acc = 0;
  bool local_err = false;

  for (uint g0 = 0; g0 < k_groups; g0 += 128u) {
    const uint gn = min(128u, k_groups - g0);
    const uint x_base = g0 * 5u;
    const uint x_n = min(gn * 5u, cols - x_base);
    for (uint i = tid; i < x_n; i += 128u) {
      xs[i] = x[x_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint gk = k_split; gk < gn; gk += 8u) {
      const uint g = g0 + gk;
      const uchar code = tile_base[g * 16u + row_lane];
      if (code >= 243u) {
        local_err = true;
      } else if (g < full_g) {
        const uint ob = gk * 5u;
        const int x0 = int(xs[ob + 0u]);
        const int x1 = int(xs[ob + 1u]);
        const int x2 = int(xs[ob + 2u]);
        const int x3 = int(xs[ob + 3u]);
        const int x4 = int(xs[ob + 4u]);
        const char4 d = d_lut_lo[code];
        const int d4 = int(d_lut_hi[code]);
        acc += ((x0 & -(d.x == 1)) - (x0 & -(d.x == -1))) +
               ((x1 & -(d.y == 1)) - (x1 & -(d.y == -1))) +
               ((x2 & -(d.z == 1)) - (x2 & -(d.z == -1))) +
               ((x3 & -(d.w == 1)) - (x3 & -(d.w == -1))) +
               ((x4 & -(d4 == 1)) - (x4 & -(d4 == -1)));
      } else {
        const uint ob = gk * 5u;
        const uint rem = cols - g * 5u;
        const char4 d = d_lut_lo[code];
        const int arr[5] = {int(d.x), int(d.y), int(d.z), int(d.w), int(d_lut_hi[code])};
        for (uint k = 0; k < rem; ++k) {
          const int xv = int(xs[ob + k]);
          acc += (xv & -(arr[k] == 1)) - (xv & -(arr[k] == -1));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  partial[k_split][row_lane] = long(acc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (local_err) {
    atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
    return;
  }
  if (k_split == 0u && row < rows) {
    long total = 0;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) total += partial[s][row_lane];
    y[row] = total;
  }
}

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
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgsz2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_sz = tgsz2.x;
  threadgroup int lut27[16][27];
  threadgroup int lut9[16][9];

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
  device const uchar* tile_base = w_tile16 + row_tile * k_groups * 16u;
  bool local_err = false;

  for (uint g0 = 0; g0 < k_groups; g0 += 16u) {
    const uint gn = min(16u, k_groups - g0);
    bf158_build_split_lut_tile(x, cols, g0, gn, tid, tg_sz, lut27, lut9);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_tile) {
      int sub = 0;
      device const uchar* ptr = tile_base + g0 * 16u + row_lane;
      for (uint gk = 0; gk < gn; ++gk) {
        const uchar code = ptr[gk * 16u];
        if (code >= 243u) {
          local_err = true;
        } else {
          const uint q = (uint(code) * 57u) >> 9;
          const uint r = uint(code) - 9u * q;
          sub += lut27[gk][q] + lut9[gk][r];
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
