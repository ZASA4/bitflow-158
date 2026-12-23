#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>
#include <vector>

BF_TEST(gemv_neon_zero_bit_parity_50_shapes) {
  std::mt19937 rng(0xA4641058u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-128, 127);
  std::uniform_int_distribution<std::size_t> row_dist(1, 37);
  std::uniform_int_distribution<std::size_t> col_dist(1, 333);

  for (int i = 0; i < 55; ++i) {
    const std::size_t rows = (i == 0) ? 1 : (i == 1 ? 8 : row_dist(rng));
    const std::size_t cols =
        (i == 0) ? 80 : (i == 1 ? 256 : (i == 2 ? 512 : col_dist(rng)));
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

    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_scalar.data(), y_scalar.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_neon.data(), y_neon.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_neon.data(),
                            rows * sizeof(int64_t)),
                0);
  }
}

BF_TEST(gemv_neon_rejects_illegal_byte_in_vector_lane) {
  const std::size_t cols = 160;
  std::vector<uint8_t> w(bitflow::packed_row_bytes(cols), 0);
  w[15] = 244;
  std::vector<int8_t> x(cols, 1);
  std::vector<int64_t> y(1, 0);
  const auto st =
      bitflow::gemv_neon(w.data(), w.size(), 1, cols, x.data(), x.size(),
                         y.data(), y.size());
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
