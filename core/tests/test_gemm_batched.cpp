#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(gemm_batched_zero_bit_parity_all_batches) {
  std::mt19937 rng(0xBA7C8158u);
  const std::array<std::pair<std::size_t, std::size_t>, 4> shapes = {{
      {1, 13}, {17, 67}, {128, 256}, {257, 513},
  }};
  const std::array<std::size_t, 9> batches = {1, 2, 3, 4, 5, 7, 8, 12, 16};

  bitflow::ThreadPool pool(4);
  std::vector<bitflow::LutArena> arenas;

  for (const auto& [rows, cols] : shapes) {
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> w_packed(rows * kg);
    for (auto& v : w_packed) v = static_cast<uint8_t>(rng() % 243u);
    bitflow::Tile16Matrix tmat;
    bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);

    for (std::size_t batch : batches) {
      std::vector<int8_t> xb(batch * cols);
      for (auto& v : xb) {
        v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
      }

      std::vector<int64_t> c_ref(batch * rows, 0);
      for (std::size_t b = 0; b < batch; ++b) {
        bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols,
                             xb.data() + b * cols, cols,
                             c_ref.data() + b * rows, rows);
      }

      std::vector<int64_t> c_bat(batch * rows, 0);
      BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemm_tile16_batched(
                      tmat.data.data(), tmat.data.size(), rows, cols, xb.data(),
                      batch, c_bat.data(), c_bat.size(), &pool, arenas)),
                  static_cast<uint32_t>(bitflow::StatusCode::kOk));
      BF_CHECK_EQ(std::memcmp(c_ref.data(), c_bat.data(),
                              c_ref.size() * sizeof(int64_t)),
                  0);
    }
  }
}

BF_TEST(gemm_batched_rejects_illegal_trit5) {
  const std::size_t rows = 16, cols = 40;
  std::vector<uint8_t> t16(bitflow::tile16_byte_size(rows, cols),
                           bitflow::kTrit5ZeroByte);
  t16[33] = 249;
  std::vector<int8_t> xb(4 * cols, 2);
  std::vector<int64_t> out(4 * rows, 0);
  std::vector<bitflow::LutArena> arenas;
  const auto st = bitflow::gemm_tile16_batched(
      t16.data(), t16.size(), rows, cols, xb.data(), 4, out.data(), out.size(),
      nullptr, arenas);
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
