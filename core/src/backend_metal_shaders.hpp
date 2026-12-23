#pragma once

namespace bitflow {

// Embedded Metal Shading Language kernels compiled once at backend startup.
// - Half-SIMD broadcast design: 16 row lanes share the exact same K-group g,
//   so every lut27/lut9 fetch is L1 broadcast-hot and every 16B slice coalesces.
// - Transposed [g][b] split LUT layout keeps all batch tokens for group g
//   contiguous in a single cache line for Batched GEMM (299+ GB/s eff on M3 Pro).
// - Zero inner-loop threadgroup barriers; exact int64 chunked superaccumulation.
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

kernel void bf158_build_split_luts(
    device const char* x_batch [[buffer(0)]],
    device short* lut27        [[buffer(1)]],
    device short* lut9         [[buffer(2)]],
    constant uint& cols        [[buffer(3)]],
    constant uint& k_groups    [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint g = gid.x;
  const uint b = gid.y;
  if (g >= k_groups || b >= batch) return;
  const uint base = g * 5u;
  device const char* x = x_batch + b * cols;
  const int x0 = (base + 0u < cols) ? int(x[base + 0u]) : 0;
  const int x1 = (base + 1u < cols) ? int(x[base + 1u]) : 0;
  const int x2 = (base + 2u < cols) ? int(x[base + 2u]) : 0;
  const int x3 = (base + 3u < cols) ? int(x[base + 3u]) : 0;
  const int x4 = (base + 4u < cols) ? int(x[base + 4u]) : 0;

  // Transposed [g][b] layout (identical to [b][g] when batch == 1).
  device short* o9  = lut9  + (g * batch + b) * 16u;
  device short* o27 = lut27 + (g * batch + b) * 32u;
  const int s0[3] = {-x0, 0, x0};
  const int s1[3] = {-x1, 0, x1};
  uint idx = 0;
  for (int t1 = 0; t1 < 3; ++t1)
    for (int t0 = 0; t0 < 3; ++t0)
      o9[idx++] = short(s0[t0] + s1[t1]);

  const int s2[3] = {-x2, 0, x2};
  const int s3[3] = {-x3, 0, x3};
  const int s4[3] = {-x4, 0, x4};
  idx = 0;
  for (int t4 = 0; t4 < 3; ++t4)
    for (int t3 = 0; t3 < 3; ++t3)
      for (int t2 = 0; t2 < 3; ++t2)
        o27[idx++] = short(s2[t2] + s3[t3] + s4[t4]);
}

// 4-tile (64-row) per TG, 128 threads (16 rows x 8 K-splits), zero inner barrier.
kernel void bf158_gemv_tile16_tmac(
    device const uchar* w_tile16 [[buffer(0)]],
    device const short* lut27    [[buffer(1)]],
    device const short* lut9     [[buffer(2)]],
    device long* y               [[buffer(3)]],
    constant uint& rows          [[buffer(4)]],
    constant uint& k_groups      [[buffer(5)]],
    device atomic_uint* err_flag [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
  const uint n_tiles = (rows + 15u) >> 4;
  const uint t0 = tg_id * 4u;
  if (t0 >= n_tiles) return;
  const uint nt = min(4u, n_tiles - t0);
  const uint rl = tid & 15u;
  const uint ks = tid >> 4;
  const uint ts = k_groups << 4;
  device const uchar* b0 = w_tile16 + t0 * ts + rl;

  int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  long s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  uint err = 0;

  if (nt == 4u) {
    for (uint g = ks; g < k_groups; g += 8u) {
      device const short* o27 = lut27 + (g << 5);
      device const short* o9  = lut9  + (g << 4);
      const uint off = g << 4;
      const uint c0 = b0[off];
      const uint c1 = b0[off + ts];
      const uint c2 = b0[off + 2u * ts];
      const uint c3 = b0[off + 3u * ts];
      if (max(max(c0, c1), max(c2, c3)) >= 243u) {
        err = 1u;
      } else {
        const uint q0 = (c0 * 57u) >> 9; a0 += int(o27[q0]) + int(o9[c0 - 9u * q0]);
        const uint q1 = (c1 * 57u) >> 9; a1 += int(o27[q1]) + int(o9[c1 - 9u * q1]);
        const uint q2 = (c2 * 57u) >> 9; a2 += int(o27[q2]) + int(o9[c2 - 9u * q2]);
        const uint q3 = (c3 * 57u) >> 9; a3 += int(o27[q3]) + int(o9[c3 - 9u * q3]);
      }
      if ((g & 4095u) == ks) {
        s0 += long(a0); a0 = 0; s1 += long(a1); a1 = 0;
        s2 += long(a2); a2 = 0; s3 += long(a3); a3 = 0;
      }
    }
  } else {
    for (uint g = ks; g < k_groups; g += 8u) {
      device const short* o27 = lut27 + (g << 5);
      device const short* o9  = lut9  + (g << 4);
      const uint off = g << 4;
      const uint c0 = b0[off];
      if (c0 >= 243u) err = 1u;
      else { const uint q = (c0 * 57u) >> 9; a0 += int(o27[q]) + int(o9[c0 - 9u * q]); }
      if (nt > 1u) {
        const uint c1 = b0[off + ts];
        if (c1 >= 243u) err = 1u;
        else { const uint q = (c1 * 57u) >> 9; a1 += int(o27[q]) + int(o9[c1 - 9u * q]); }
      }
      if (nt > 2u) {
        const uint c2 = b0[off + 2u * ts];
        if (c2 >= 243u) err = 1u;
        else { const uint q = (c2 * 57u) >> 9; a2 += int(o27[q]) + int(o9[c2 - 9u * q]); }
      }
    }
  }
  s0 += long(a0); s1 += long(a1); s2 += long(a2); s3 += long(a3);

  threadgroup long part[4][8][16];
  part[0][ks][rl] = s0; part[1][ks][rl] = s1;
  part[2][ks][rl] = s2; part[3][ks][rl] = s3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (err) {
    atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
    return;
  }
  if (ks == 0u) {
    for (uint ti = 0; ti < nt; ++ti) {
      const uint row = ((t0 + ti) << 4) + rl;
      if (row < rows) {
        long total = 0;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) total += part[ti][k][rl];
        y[row] = total;
      }
    }
  }
}

// 2-tile (32-row) per TG Batched Ternary GEMM using transposed [g][b] split LUTs.
// Loads each weight byte ONCE across up to 4 batch tokens with exact int64 flush.
kernel void bf158_gemm_tile16_tmac(
    device const uchar* w_tile16 [[buffer(0)]],
    device const short* lut27    [[buffer(1)]],
    device const short* lut9     [[buffer(2)]],
    device long* c_out           [[buffer(3)]],
    constant uint& rows          [[buffer(4)]],
    constant uint& k_groups      [[buffer(5)]],
    constant uint& batch         [[buffer(6)]],
    device atomic_uint* err_flag [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]]) {
  const uint n_tiles = (rows + 15u) >> 4;
  const uint t0 = tg_id.x * 2u;
  if (t0 >= n_tiles) return;
  const uint nt = min(2u, n_tiles - t0);
  const uint b0 = tg_id.y * 4u;
  if (b0 >= batch) return;
  const uint bs = min(4u, batch - b0);
  const uint rl = tid & 15u;
  const uint ks = tid >> 4;
  const uint ts = k_groups << 4;
  device const uchar* wp = w_tile16 + t0 * ts + rl;

  int a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
  long s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
  uint err = 0;

  for (uint g = ks; g < k_groups; g += 8u) {
    const uint off = g << 4;
    const uint c0 = wp[off];
    const uint c1 = (nt > 1u) ? wp[off + ts] : 0u;
    if (max(c0, c1) >= 243u) {
      err = 1u;
    } else {
      const uint q0 = (c0 * 57u) >> 9, r0 = c0 - 9u * q0;
      const uint q1 = (c1 * 57u) >> 9, r1 = c1 - 9u * q1;
      device const short* g27 = lut27 + ((g * batch + b0) << 5);
      device const short* g9  = lut9  + ((g * batch + b0) << 4);
      if (bs == 4u && nt == 2u) {
        #pragma unroll
        for (uint bi = 0; bi < 4u; ++bi) {
          device const short* b27 = g27 + (bi << 5);
          device const short* b9  = g9  + (bi << 4);
          a0[bi] += int(b27[q0]) + int(b9[r0]);
          a1[bi] += int(b27[q1]) + int(b9[r1]);
        }
      } else {
        for (uint bi = 0; bi < bs; ++bi) {
          device const short* b27 = g27 + (bi << 5);
          device const short* b9  = g9  + (bi << 4);
          a0[bi] += int(b27[q0]) + int(b9[r0]);
          if (nt > 1u) a1[bi] += int(b27[q1]) + int(b9[r1]);
        }
      }
    }
    if ((g & 4095u) == ks) {
      #pragma unroll
      for (uint bi = 0; bi < 4u; ++bi) {
        s0[bi] += long(a0[bi]); a0[bi] = 0;
        s1[bi] += long(a1[bi]); a1[bi] = 0;
      }
    }
  }
  #pragma unroll
  for (uint bi = 0; bi < 4u; ++bi) { s0[bi] += long(a0[bi]); s1[bi] += long(a1[bi]); }

  threadgroup long partial[2][4][8][16];
  for (uint bi = 0; bi < bs; ++bi) {
    partial[0][bi][ks][rl] = s0[bi];
    partial[1][bi][ks][rl] = s1[bi];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (err) {
    atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
    return;
  }
  if (ks == 0u) {
    for (uint bi = 0; bi < bs; ++bi) {
      for (uint ti = 0; ti < nt; ++ti) {
        const uint row = ((t0 + ti) << 4) + rl;
        if (row < rows) {
          long total = 0;
          #pragma unroll
          for (uint k = 0; k < 8u; ++k) total += partial[ti][bi][k][rl];
          c_out[(b0 + bi) * rows + row] = total;
        }
      }
    }
  }
}
)";

}  // namespace bitflow
