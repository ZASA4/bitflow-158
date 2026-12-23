#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace bitflow {

// Single projection node inside a multi-dispatch GPU compute graph.
struct GpuProjectionOp {
  uint64_t handle = 0;
  const uint8_t* tile16_fallback = nullptr;
  std::size_t tile_len = 0;
  std::size_t rows = 0;
  std::size_t cols = 0;
  int64_t* y_out = nullptr;
  std::size_t y_len = 0;
};

// Unified GPU compute backend interface.
// Apple Silicon builds provide persistent unified-memory Metal compute shaders
// with coalesced uint4 loads, split T-MAC LUTs, simd_sum reductions, and
// single-command-buffer multi-projection compute graphs.
class GpuBackend {
 public:
  virtual ~GpuBackend() = default;

  virtual bool is_available() const noexcept = 0;
  virtual std::string device_name() const = 0;

  virtual StatusCode gemv_ternary(const uint8_t* w_packed, std::size_t w_len,
                                  std::size_t rows, std::size_t cols,
                                  const int8_t* x, std::size_t x_len,
                                  int64_t* y, std::size_t y_len) = 0;

  virtual uint64_t register_tile16_weights(const uint8_t* tile16,
                                           std::size_t len) {
    (void)tile16;
    (void)len;
    return 0;
  }
  virtual void unregister_weights(uint64_t handle) { (void)handle; }

  virtual StatusCode gemv_tile16_registered(uint64_t handle,
                                            const uint8_t* tile16_fallback,
                                            std::size_t tile_len,
                                            std::size_t rows, std::size_t cols,
                                            const int8_t* x, std::size_t x_len,
                                            int64_t* y, std::size_t y_len,
                                            std::size_t repeat_iters = 1) = 0;

  // Encodes a shared split-LUT build + all projection dispatches into a SINGLE
  // command buffer / encoder with zero intermediate CPU-GPU sync stalls.
  virtual StatusCode gemv_graph_execute(const int8_t* x, std::size_t x_len,
                                        const GpuProjectionOp* ops,
                                        std::size_t num_ops) = 0;

  // Single-command-buffer Batched Ternary GEMM (Y[B x M] = W[M x K] * X[B x K]).
  virtual StatusCode gemm_tile16_registered(uint64_t handle,
                                            const uint8_t* tile16_fallback,
                                            std::size_t tile_len,
                                            std::size_t rows, std::size_t cols,
                                            const int8_t* x_batch,
                                            std::size_t batch, int64_t* c_out,
                                            std::size_t c_len,
                                            std::size_t repeat_iters = 1) = 0;
};

std::unique_ptr<GpuBackend> create_gpu_backend();

}  // namespace bitflow
