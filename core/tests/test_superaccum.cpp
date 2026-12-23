#include "bitflow/superaccum.hpp"
#include "bitflow/test_harness.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

BF_TEST(superaccum_round_even_exact) {
  BF_CHECK_EQ(bitflow::div_round_even_i64(5, 2), 2LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(7, 2), 4LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(-5, 2), -2LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(-7, 2), -4LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(3, 2), 2LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(1, 2), 0LL);
  BF_CHECK_EQ(bitflow::div_round_even_i64(-1, 2), 0LL);
}

BF_TEST(superaccum_permutation_invariance) {
  std::mt19937 rng(0x158CAFEu);
  std::uniform_int_distribution<int64_t> dist(-128, 127);
  std::vector<int64_t> vals(2048);
  for (auto& v : vals) {
    v = dist(rng);
  }

  bitflow::SuperAccumulator ref;
  for (int64_t v : vals) {
    ref.add(v);
  }
  BF_CHECK(!ref.overflowed());

  for (int trial = 0; trial < 32; ++trial) {
    std::shuffle(vals.begin(), vals.end(), rng);
    bitflow::SuperAccumulator acc;
    for (int64_t v : vals) {
      acc.add(v);
    }
    BF_CHECK(!acc.overflowed());
    BF_CHECK_EQ(acc.value(), ref.value());
  }
}

BF_TEST(superaccum_extreme_int8_no_overflow) {
  bitflow::SuperAccumulator acc;
  for (int i = 0; i < 1000000; ++i) {
    acc.add(std::numeric_limits<int8_t>::min());
  }
  BF_CHECK(!acc.overflowed());
  BF_CHECK_EQ(acc.value(), -128000000LL);

  bitflow::SuperAccumulator ovf;
  ovf.add(std::numeric_limits<int64_t>::max());
  ovf.add(1);
  BF_CHECK(ovf.overflowed());
}

BF_TEST(superaccum_quantize_q16_roundtrip) {
  const std::vector<int32_t> x = {0, bitflow::kQ16One, -bitflow::kQ16One,
                                  bitflow::kQ16One / 2, -bitflow::kQ16One / 4};
  std::vector<int8_t> q(x.size(), 0);
  int32_t scale = 0;
  const auto st =
      bitflow::quantize_q16_to_i8(x.data(), x.size(), q.data(), scale);
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(scale, bitflow::kQ16One);
  BF_CHECK_EQ(static_cast<int>(q[0]), 0);
  BF_CHECK_EQ(static_cast<int>(q[1]), 127);
  BF_CHECK_EQ(static_cast<int>(q[2]), -127);
  BF_CHECK_EQ(static_cast<int>(q[3]), 64);
  BF_CHECK_EQ(static_cast<int>(q[4]), -32);
}
