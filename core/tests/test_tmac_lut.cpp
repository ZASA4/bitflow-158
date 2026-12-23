#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/tmac_lut.hpp"

#include <array>
#include <cstdint>
#include <vector>

BF_TEST(tmac_lut_exact_all_243_extreme_int8) {
  const std::array<std::array<int8_t, 5>, 4> inputs = {{
      {-128, -128, -128, -128, -128},
      {127, 127, 127, 127, 127},
      {-128, 127, -128, 127, -128},
      {13, -42, 7, 99, -111},
  }};

  bitflow::LutArena arena;
  arena.ensure_capacity(1);
  for (const auto& x : inputs) {
    BF_CHECK_EQ(static_cast<uint32_t>(arena.build_both(x.data(), x.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    const auto& sp = arena.split_data()[0];
    const auto& full = arena.lut243_data()[0];

    for (uint32_t b = 0; b < 243u; ++b) {
      int8_t t[5]{};
      bitflow::decode_trit5(static_cast<uint8_t>(b), t);
      int32_t ref = 0;
      for (int j = 0; j < 5; ++j) {
        ref += static_cast<int32_t>(t[j]) * static_cast<int32_t>(x[j]);
      }

      const uint8_t q = bitflow::div9_trit5(static_cast<uint8_t>(b));
      const uint8_t r = bitflow::mod9_trit5(static_cast<uint8_t>(b));
      const int16_t s27 = static_cast<int16_t>(
          static_cast<uint16_t>(sp.lo27[q]) |
          (static_cast<uint16_t>(sp.hi27[q]) << 8));
      const int16_t s9 = static_cast<int16_t>(
          static_cast<uint16_t>(sp.lo9[r]) |
          (static_cast<uint16_t>(sp.hi9[r]) << 8));

      BF_CHECK_EQ(static_cast<int32_t>(full.v[b]), ref);
      BF_CHECK_EQ(static_cast<int32_t>(s27) + static_cast<int32_t>(s9), ref);
    }
  }
}

BF_TEST(tmac_lut_partial_tail_zero_padded) {
  const std::vector<int8_t> x = {-128, 127, 33, -7, 19, 100, -50};
  bitflow::LutArena arena;
  arena.ensure_capacity(bitflow::packed_row_bytes(x.size()));
  BF_CHECK_EQ(static_cast<uint32_t>(arena.build_both(x.data(), x.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  const auto& tail = arena.lut243_data()[1];
  for (uint32_t b = 0; b < 243u; ++b) {
    int8_t t[5]{};
    bitflow::decode_trit5(static_cast<uint8_t>(b), t);
    const int32_t ref = t[0] * 100 + t[1] * (-50);
    BF_CHECK_EQ(static_cast<int32_t>(tail.v[b]), ref);
  }
}
