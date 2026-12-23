#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>
#include <vector>

BF_TEST(gemv_neon_zero_bit_parity_50_shapes) {
  std::mt19937 rng(0xA4641058u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-128, 127);
  std::uniform_int_distribution<std::size_t> row_dist(1, 73);
  std::uniform_int_distribution<std::size_t> col_dist(1, 521);

  for (int i = 0; i < 105; ++i) {
    const std::size_t rows =
        (i == 0) ? 1 : (i == 1 ? 16 : (i == 2 ? 17 : row_dist(rng)));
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

    bitflow::Tile16Matrix tmat;
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::build_tile16_matrix(
                    w_packed.data(), rows, cols, tmat)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    std::vector<int64_t> y_scalar(rows, 0);
    std::vector<int64_t> y_neon(rows, 0);
    std::vector<int64_t> y_tile16(rows, 0);

    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_scalar.data(), y_scalar.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_neon.data(), y_neon.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon_tile16_x(
                    tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    x.size(), y_tile16.data(), y_tile16.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_neon.data(),
                            rows * sizeof(int64_t)),
                0);
    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_tile16.data(),
                            rows * sizeof(int64_t)),
                0);
  }
}

BF_TEST(gemv_neon_tile16_large_prime_and_4096) {
  std::mt19937 rng(0x4096158u);
  const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
      {257, 1021}, {96, 313}, {1024, 1024}, {4096, 256}, {4096, 11008},
  };
  for (const auto& [rows, cols] : shapes) {
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> w_packed(rows * kg);
    for (auto& v : w_packed) v = static_cast<uint8_t>(rng() % 243u);
    std::vector<int8_t> x(cols);
    for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);

    bitflow::Tile16Matrix tmat;
    bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);

    std::vector<int64_t> y_s(rows, 0), y_t(rows, 0);
    bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols, x.data(),
                         x.size(), y_s.data(), y_s.size());
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon_tile16_x(
                    tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    x.size(), y_t.data(), y_t.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(std::memcmp(y_s.data(), y_t.data(), rows * sizeof(int64_t)), 0);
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

  std::vector<uint8_t> t16(bitflow::tile16_byte_size(1, cols),
                           bitflow::kTrit5ZeroByte);
  t16[3 * 16 + 7] = 250;
  const auto st2 =
      bitflow::gemv_neon_tile16_x(t16.data(), t16.size(), 1, cols, x.data(),
                                  x.size(), y.data(), y.size());
  BF_CHECK_EQ(static_cast<uint32_t>(st2),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
