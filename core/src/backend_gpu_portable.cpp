#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"

#include <memory>
#include <string>
#include <vector>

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

  StatusCode gemv_tile16_registered(uint64_t, const uint8_t* tile16_fallback,
                                    std::size_t tile_len, std::size_t rows,
                                    std::size_t cols, const int8_t* x,
                                    std::size_t x_len, int64_t* y,
                                    std::size_t y_len,
                                    std::size_t repeat_iters) override {
    for (std::size_t i = 0; i < (repeat_iters > 0 ? repeat_iters : 1u); ++i) {
      const StatusCode st = gemv_neon_tile16_x(tile16_fallback, tile_len, rows,
                                               cols, x, x_len, y, y_len);
      if (st != StatusCode::kOk) return st;
    }
    return StatusCode::kOk;
  }

  StatusCode gemm_tile16_registered(uint64_t, const uint8_t* tile16_fallback,
                                    std::size_t tile_len, std::size_t rows,
                                    std::size_t cols, const int8_t* x_batch,
                                    std::size_t batch, int64_t* c_out,
                                    std::size_t c_len) override {
    std::vector<LutArena> arenas;
    return gemm_tile16_batched(tile16_fallback, tile_len, rows, cols, x_batch,
                               batch, c_out, c_len, nullptr, arenas);
  }
};

}  // namespace

std::unique_ptr<GpuBackend> create_gpu_backend() {
  return std::make_unique<PortableGpuBackend>();
}

}  // namespace bitflow
