#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace bitflow {

// Unified GPU compute backend interface.
// Apple Silicon builds provide Metal MSL runtime-compiled kernels;
// portable builds provide deterministic CPU fallback reporting unavailable.
class GpuBackend {
 public:
  virtual ~GpuBackend() = default;

  virtual bool is_available() const noexcept = 0;
  virtual std::string device_name() const = 0;

  virtual StatusCode gemv_ternary(const uint8_t* w_packed, std::size_t w_len,
                                  std::size_t rows, std::size_t cols,
                                  const int8_t* x, std::size_t x_len,
                                  int64_t* y, std::size_t y_len) = 0;
};

std::unique_ptr<GpuBackend> create_gpu_backend();

}  // namespace bitflow
