#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

BF_TEST(tile_layout_div9_exact_all_243) {
  for (uint32_t b = 0; b < 243u; ++b) {
    const uint8_t u = static_cast<uint8_t>(b);
    const uint8_t q = bitflow::div9_trit5(u);
    const uint8_t r = bitflow::mod9_trit5(u);
    BF_CHECK_EQ(static_cast<uint32_t>(q), b / 9u);
    BF_CHECK_EQ(static_cast<uint32_t>(r), b % 9u);
    BF_CHECK(q <= 26u);
    BF_CHECK(r <= 8u);
    BF_CHECK_EQ(static_cast<uint32_t>(9u * q + r), b);
  }
  int8_t zero_trits[5]{};
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::decode_trit5(bitflow::kTrit5ZeroByte, zero_trits)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  for (int i = 0; i < 5; ++i) {
    BF_CHECK_EQ(static_cast<int>(zero_trits[i]), 0);
  }
}

BF_TEST(tile_layout_roundtrip_and_reject_illegal) {
  std::mt19937 rng(0x711E16u);
  const std::array<std::pair<std::size_t, std::size_t>, 7> shapes = {{
      {1, 1}, {1, 5}, {7, 13}, {16, 20}, {17, 23}, {63, 129}, {257, 513},
  }};
  for (const auto& [rows, cols] : shapes) {
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> src(rows * kg);
    for (auto& v : src) v = static_cast<uint8_t>(rng() % 243u);

    std::vector<uint8_t> tile(bitflow::tile16_byte_size(rows, cols), 0);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_trit5_to_tile16(
                    src.data(), src.size(), rows, cols, tile.data(),
                    tile.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::validate_tile16_buffer(
                    tile.data(), tile.size(), rows, cols)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    std::vector<uint8_t> dst(rows * kg, 255);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::unpack_tile16_to_trit5(
                    tile.data(), tile.size(), rows, cols, dst.data(),
                    dst.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK(src == dst);
  }

  for (uint32_t bad = 243u; bad <= 255u; ++bad) {
    uint8_t b = static_cast<uint8_t>(bad);
    uint8_t out[16]{};
    BF_CHECK_EQ(static_cast<uint32_t>(
                    bitflow::pack_trit5_to_tile16(&b, 1, 1, 5, out, 16)),
                static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
    out[0] = b;
    for (int i = 1; i < 16; ++i) out[i] = bitflow::kTrit5ZeroByte;
    BF_CHECK_EQ(static_cast<uint32_t>(
                    bitflow::validate_tile16_buffer(out, 16, 1, 5)),
                static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
  }
}
