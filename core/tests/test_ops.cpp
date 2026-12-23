#include "bitflow/crc32c.hpp"
#include "bitflow/ops.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(ops_isqrt64_exact) {
  BF_CHECK_EQ(bitflow::isqrt64(0), 0ULL);
  BF_CHECK_EQ(bitflow::isqrt64(1), 1ULL);
  BF_CHECK_EQ(bitflow::isqrt64(15), 3ULL);
  BF_CHECK_EQ(bitflow::isqrt64(16), 4ULL);
  BF_CHECK_EQ(bitflow::isqrt64(1000000000000ULL), 1000000ULL);
}

BF_TEST(ops_rmsnorm_q16_stable_and_deterministic) {
  const std::vector<int32_t> x = {bitflow::kQ16One, -bitflow::kQ16One,
                                  bitflow::kQ16One, -bitflow::kQ16One};
  std::vector<int32_t> y1(4, 0), y2(4, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::rmsnorm_q16(x.data(), nullptr, 4, 65, y1.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::rmsnorm_q16(x.data(), nullptr, 4, 65, y2.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(y1.data(), y2.data(), 4 * sizeof(int32_t)), 0);
  // Output magnitude should be very close to 1.0 in Q16.16 (65536).
  BF_CHECK(std::abs(y1[0] - bitflow::kQ16One) < 100);
  BF_CHECK_EQ(y1[0], -y1[1]);
}

BF_TEST(ops_rope_q16_preserves_norm_approx) {
  std::vector<int32_t> v = {bitflow::kQ16One, 0, 0, bitflow::kQ16One};
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::apply_rope_q16(v.data(), 4, 7)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  int64_t n0 = static_cast<int64_t>(v[0]) * v[0] +
               static_cast<int64_t>(v[1]) * v[1];
  int64_t ref = static_cast<int64_t>(bitflow::kQ16One) * bitflow::kQ16One;
  // Pure-integer Bhaskara sin/cos keeps norm within 0.5%.
  BF_CHECK(n0 > ref * 99 / 100 && n0 < ref * 101 / 100);
}

BF_TEST(ops_swiglu_ternary_scalar_neon_parity) {
  const std::size_t dim = 32;
  const std::size_t hidden = 48;
  std::mt19937 rng(0x5A1610u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  auto make_w = [&](std::size_t r, std::size_t c) {
    std::vector<int8_t> raw(r * c);
    for (auto& v : raw) v = static_cast<int8_t>(w_dist(rng));
    std::vector<uint8_t> p(r * bitflow::packed_row_bytes(c));
    bitflow::pack_matrix_trit5(raw.data(), r, c, p.data(), p.size());
    return p;
  };
  auto wg = make_w(hidden, dim);
  auto wu = make_w(hidden, dim);
  auto wd = make_w(dim, hidden);
  std::vector<int32_t> x(dim, bitflow::kQ16One / 2);
  std::vector<int32_t> ys(dim, 0), yn(dim, 0);

  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::swiglu_ternary_q16(
                  wg.data(), wg.size(), wu.data(), wu.size(), wd.data(),
                  wd.size(), dim, hidden, x.data(), bitflow::BackendKind::kScalar,
                  ys.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::swiglu_ternary_q16(
                  wg.data(), wg.size(), wu.data(), wu.size(), wd.data(),
                  wd.size(), dim, hidden, x.data(), bitflow::BackendKind::kNeon,
                  yn.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(ys.data(), yn.data(), dim * sizeof(int32_t)), 0);
  const uint32_t h = bitflow::crc32c(
      reinterpret_cast<const uint8_t*>(ys.data()), dim * sizeof(int32_t));
  BF_CHECK(h != 0u);
}
