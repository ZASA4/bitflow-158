#include "bitflow/gemv.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

BF_TEST(gemv_scalar_matches_reference_shapes) {
  std::mt19937 rng(0x4E4D5631u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-128, 127);

  const std::array<std::pair<std::size_t, std::size_t>, 4> shapes = {{
      {1, 1}, {7, 13}, {64, 256}, {256, 1024},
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

    std::vector<int64_t> y(rows, 0);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y.data(), y.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    for (std::size_t r = 0; r < rows; ++r) {
      int64_t ref = 0;
      for (std::size_t c = 0; c < cols; ++c) {
        ref += static_cast<int64_t>(w_raw[r * cols + c]) *
               static_cast<int64_t>(x[c]);
      }
      BF_CHECK_EQ(y[r], ref);
    }
  }
}

BF_TEST(gemv_scalar_rejects_malformed_trit5) {
  std::vector<uint8_t> w = {0, 243};
  std::vector<int8_t> x(10, 1);
  std::vector<int64_t> y(1, 0);
  const auto st =
      bitflow::gemv_scalar(w.data(), w.size(), 1, 10, x.data(), x.size(),
                           y.data(), y.size());
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}

BF_TEST(gemm_scalar_batch_exact) {
  const std::size_t rows = 16;
  const std::size_t cols = 37;
  const std::size_t batch = 4;
  std::mt19937 rng(0x9E339E33u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-127, 127);

  std::vector<int8_t> w_raw(rows * cols);
  std::vector<int8_t> x_batch(batch * cols);
  for (auto& v : w_raw) v = static_cast<int8_t>(w_dist(rng));
  for (auto& v : x_batch) v = static_cast<int8_t>(x_dist(rng));

  std::vector<uint8_t> w_packed(rows * bitflow::packed_row_bytes(cols));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_matrix_trit5(
                  w_raw.data(), rows, cols, w_packed.data(), w_packed.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  std::vector<int64_t> c_out(batch * rows, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemm_scalar(
                  w_packed.data(), w_packed.size(), rows, cols, x_batch.data(),
                  batch, x_batch.size(), c_out.data(), c_out.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  for (std::size_t b = 0; b < batch; ++b) {
    for (std::size_t r = 0; r < rows; ++r) {
      int64_t ref = 0;
      for (std::size_t c = 0; c < cols; ++c) {
        ref += static_cast<int64_t>(w_raw[r * cols + c]) *
               static_cast<int64_t>(x_batch[b * cols + c]);
      }
      BF_CHECK_EQ(c_out[b * rows + r], ref);
    }
  }
}
