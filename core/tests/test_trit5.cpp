#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

BF_TEST(trit5_exhaustive_bijection_243) {
  for (uint32_t b = 0; b < 243u; ++b) {
    int8_t decoded[5]{};
    const auto st_dec =
        bitflow::decode_trit5(static_cast<uint8_t>(b), decoded);
    BF_CHECK_EQ(static_cast<uint32_t>(st_dec),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    for (int i = 0; i < 5; ++i) {
      BF_CHECK(decoded[i] >= -1 && decoded[i] <= 1);
    }
    uint8_t reencoded = 255;
    const auto st_enc = bitflow::encode_trit5(decoded, reencoded);
    BF_CHECK_EQ(static_cast<uint32_t>(st_enc),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(reencoded), b);
  }
}

BF_TEST(trit5_reject_illegal_bytes) {
  int8_t decoded[5]{};
  for (uint32_t b = 243u; b <= 255u; ++b) {
    const auto st = bitflow::decode_trit5(static_cast<uint8_t>(b), decoded);
    BF_CHECK_EQ(static_cast<uint32_t>(st),
                static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
    const uint8_t single = static_cast<uint8_t>(b);
    BF_CHECK_EQ(
        static_cast<uint32_t>(bitflow::validate_trit5_buffer(&single, 1)),
        static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
  }
  const int8_t bad[5] = {0, 2, 0, 0, 0};
  uint8_t out = 0;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::encode_trit5(bad, out)),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidArg));
}

BF_TEST(trit5_matrix_roundtrip_random) {
  std::mt19937 rng(0xB17F1058u);
  std::uniform_int_distribution<int> dist(-1, 1);
  const std::array<std::pair<std::size_t, std::size_t>, 6> shapes = {{
      {1, 1}, {1, 5}, {3, 7}, {13, 19}, {32, 128}, {64, 257},
  }};

  for (const auto& [rows, cols] : shapes) {
    std::vector<int8_t> src(rows * cols);
    for (auto& v : src) {
      v = static_cast<int8_t>(dist(rng));
    }
    const std::size_t rbytes = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> packed(rows * rbytes);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_matrix_trit5(
                    src.data(), rows, cols, packed.data(), packed.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::validate_trit5_buffer(
                    packed.data(), packed.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    std::vector<int8_t> dst(rows * cols, 9);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::unpack_matrix_trit5(
                    packed.data(), packed.size(), rows, cols, dst.data(),
                    dst.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK(src == dst);
  }
}
