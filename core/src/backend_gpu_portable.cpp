#include "bitflow/gemv.hpp"
#include "bitflow/gpu_backend.hpp"

#include <memory>
#include <string>

namespace bitflow {

namespace {

class PortableGpuBackend final : public GpuBackend {
 public:
  bool is_available() const noexcept override { return false; }
  std::string device_name() const override { return "portable_cpu_fallback"; }

  StatusCode gemv_ternary(const uint8_t* w_packed, std::size_t w_len,
                          std::size_t rows, std::size_t cols, const int8_t* x,
                          std::size_t x_len, int64_t* y,
                          std::size_t y_len) override {
    return gemv_scalar(w_packed, w_len, rows, cols, x, x_len, y, y_len);
  }
};

}  // namespace

std::unique_ptr<GpuBackend> create_gpu_backend() {
  return std::make_unique<PortableGpuBackend>();
}

}  // namespace bitflow
