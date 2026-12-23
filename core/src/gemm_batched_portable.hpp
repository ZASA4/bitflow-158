#pragma once

#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow::gemm_detail {

// Fast portable split-LUT batched kernel (36 stores/K-group vs 243, single
// trit5 div9 decode shared across all B tokens -> fast on x86_64 Linux CI).
inline StatusCode gemm_tile16_portable_split(
    const uint8_t* tile16, std::size_t rows, std::size_t cols, std::size_t kg,
    std::size_t nt, const int8_t* x_batch, std::size_t batch, int64_t* c_out,
    ThreadPool* pool) {
  thread_local std::vector<int16_t> sp27, sp9;
  const std::size_t s27_sz = kg * batch * 32u, s9_sz = kg * batch * 16u;
  if (sp27.size() < s27_sz) sp27.resize(s27_sz);
  if (sp9.size() < s9_sz) sp9.resize(s9_sz);
  for (std::size_t g = 0; g < kg; ++g) {
    const std::size_t base = g * 5u;
    for (std::size_t b = 0; b < batch; ++b) {
      const int8_t* xb = x_batch + b * cols;
      const int x0 = (base + 0u < cols) ? xb[base + 0u] : 0;
      const int x1 = (base + 1u < cols) ? xb[base + 1u] : 0;
      const int x2 = (base + 2u < cols) ? xb[base + 2u] : 0;
      const int x3 = (base + 3u < cols) ? xb[base + 3u] : 0;
      const int x4 = (base + 4u < cols) ? xb[base + 4u] : 0;
      int16_t* o9 = sp9.data() + (g * batch + b) * 16u;
      int16_t* o27 = sp27.data() + (g * batch + b) * 32u;
      const int s0[3] = {-x0, 0, x0}, s1[3] = {-x1, 0, x1};
      for (int t1 = 0, i = 0; t1 < 3; ++t1)
        for (int t0 = 0; t0 < 3; ++t0) o9[i++] = static_cast<int16_t>(s0[t0] + s1[t1]);
      const int s2[3] = {-x2, 0, x2}, s3[3] = {-x3, 0, x3}, s4[3] = {-x4, 0, x4};
      for (int t4 = 0, i = 0; t4 < 3; ++t4)
        for (int t3 = 0; t3 < 3; ++t3)
          for (int t2 = 0; t2 < 3; ++t2)
            o27[i++] = static_cast<int16_t>(s2[t2] + s3[t3] + s4[t4]);
    }
  }
  auto run_port = [&](std::size_t tb, std::size_t te) -> StatusCode {
    for (std::size_t t = tb; t < te; ++t) {
      const uint8_t* tp = tile16 + t * kg * kTileRows;
      const std::size_t rb = t * kTileRows;
      const std::size_t valid = (rows - rb < kTileRows) ? (rows - rb) : kTileRows;
      for (std::size_t b = 0; b < batch; ++b)
        std::fill(c_out + b * rows + rb, c_out + b * rows + rb + valid, int64_t{0});
      for (std::size_t g = 0; g < kg; ++g) {
        const uint8_t* sl = tp + g * kTileRows;
        const int16_t* g27 = sp27.data() + g * batch * 32u;
        const int16_t* g9 = sp9.data() + g * batch * 16u;
        for (std::size_t l = 0; l < kTileRows; ++l) {
          const uint8_t c = sl[l];
          if (!is_valid_trit5_byte(c)) return StatusCode::kInvalidEncoding;
          if (l < valid) {
            const uint32_t q = (static_cast<uint32_t>(c) * 57u) >> 9;
            const uint32_t r = static_cast<uint32_t>(c) - 9u * q;
            for (std::size_t b = 0; b < batch; ++b)
              c_out[b * rows + rb + l] += static_cast<int64_t>(g27[b * 32u + q]) + g9[b * 16u + r];
          }
        }
      }
    }
    return StatusCode::kOk;
  };
  if (!pool || pool->num_threads() <= 1 || nt <= 1) return run_port(0, nt);
  std::atomic<uint32_t> ferr{0};
  pool->parallel_for_dynamic(nt, 2u, [&](std::size_t tb, std::size_t te) {
    if (const StatusCode st = run_port(tb, te); st != StatusCode::kOk) {
      uint32_t exp = 0;
      ferr.compare_exchange_strong(exp, static_cast<uint32_t>(st), std::memory_order_acq_rel);
    }
  });
  return static_cast<StatusCode>(ferr.load(std::memory_order_acquire));
}

}  // namespace bitflow::gemm_detail
