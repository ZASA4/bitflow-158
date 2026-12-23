#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/i2s_sdot.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>
#include <utility>
#include <vector>

BF_TEST(i2s_sdot_zero_bit_parity_100_shapes) {
  std::mt19937 rng(0x1255D07u);
  bitflow::ThreadPool pool(0);

  // 105 odd, prime, edge, and LLM-scale matrix geometries.
  std::vector<std::pair<std::size_t, std::size_t>> shapes = {
      {1, 1}, {1, 5}, {1, 63}, {1, 64}, {1, 65}, {3, 17}, {4, 64},
      {5, 19}, {7, 127}, {8, 128}, {13, 131}, {16, 256}, {17, 257},
      {31, 509}, {32, 512}, {63, 1021}, {64, 1024}, {127, 2047},
      {256, 4096}, {512, 1024}, {1024, 2048}, {1024, 4096},
  };
  while (shapes.size() < 105u) {
    const std::size_t r = 1u + (rng() % 130u);
    const std::size_t c = 1u + (rng() % 520u);
    shapes.emplace_back(r, c);
  }

  for (const auto& [rows, cols] : shapes) {
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> wp(rows * kg);
    for (auto& v : wp) v = static_cast<uint8_t>(rng() % 243u);
    std::vector<int8_t> x(cols);
    for (std::size_t i = 0; i < cols; ++i) {
      x[i] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
    }
    if (cols >= 2u) {
      x[0] = -128;
      x[cols - 1] = 127;
    }

    bitflow::Tile16Matrix tm;
    BF_CHECK_EQ(static_cast<uint32_t>(
                    bitflow::build_tile16_matrix(wp.data(), rows, cols, tm)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    bitflow::I2sMatrix im;
    BF_CHECK_EQ(static_cast<uint32_t>(
                    bitflow::build_i2s_matrix(wp.data(), rows, cols, im)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    std::vector<int64_t> y_s(rows, 0), y_n(rows, 0), y_i1(rows, 0), y_im(rows, 0);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    wp.data(), wp.size(), rows, cols, x.data(), x.size(),
                    y_s.data(), y_s.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon_tile16_x(
                    tm.data.data(), tm.data.size(), rows, cols, x.data(),
                    x.size(), y_n.data(), y_n.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_i2s_sdot(
                    im, x.data(), x.size(), y_i1.data(), y_i1.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_i2s_mt(
                    im, x.data(), x.size(), y_im.data(), y_im.size(), pool)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    BF_CHECK_EQ(std::memcmp(y_s.data(), y_n.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_s.data(), y_i1.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_s.data(), y_im.data(), rows * sizeof(int64_t)), 0);
  }
}

BF_TEST(i2s_sdot_rejects_illegal_trit5) {
  std::vector<uint8_t> bad = {0, 243};
  bitflow::I2sMatrix im;
  const auto st = bitflow::build_i2s_matrix(bad.data(), 1, 10, im);
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
