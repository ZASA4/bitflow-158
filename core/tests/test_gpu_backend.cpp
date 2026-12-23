#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(gpu_backend_zero_bit_parity_large_shapes) {
  auto gpu = bitflow::create_gpu_backend();
  BF_CHECK(gpu != nullptr);
  BF_CHECK(!gpu->device_name().empty());

  std::mt19937 rng(0x6D657461u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-128, 127);

  const std::array<std::pair<std::size_t, std::size_t>, 2> shapes = {{
      {1024, 1024},
      {2048, 512},
  }};

  for (const auto& [rows, cols] : shapes) {
    std::vector<int8_t> w_raw(rows * cols);
    std::vector<int8_t> x(cols);
    for (auto& v : w_raw) v = static_cast<int8_t>(w_dist(rng));
    for (auto& v : x) v = static_cast<int8_t>(x_dist(rng));

    std::vector<uint8_t> w_packed(rows * bitflow::packed_row_bytes(cols));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_matrix_trit5(
                    w_raw.data(), rows, cols, w_packed.data(),
                    w_packed.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    std::vector<int64_t> y_scalar(rows, 0);
    std::vector<int64_t> y_neon(rows, 0);
    std::vector<int64_t> y_gpu(rows, 0);

    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_scalar.data(), y_scalar.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_neon.data(), y_neon.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(gpu->gemv_ternary(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_gpu.data(), y_gpu.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_neon.data(),
                            rows * sizeof(int64_t)),
                0);
    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_gpu.data(),
                            rows * sizeof(int64_t)),
                0);
  }
}

BF_TEST(gpu_backend_rejects_illegal_trit5) {
  auto gpu = bitflow::create_gpu_backend();
  std::vector<uint8_t> w = {12, 250};
  std::vector<int8_t> x(10, 3);
  std::vector<int64_t> y(1, 0);
  const auto st = gpu->gemv_ternary(w.data(), w.size(), 1, 10, x.data(),
                                    x.size(), y.data(), y.size());
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
