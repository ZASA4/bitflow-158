#include "bitflow/gemv.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <atomic>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(thread_pool_zero_bit_parity_1_2_4_8) {
  const std::size_t rows = 257;
  const std::size_t cols = 513;
  std::mt19937 rng(0x74687264u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-128, 127);

  std::vector<int8_t> w_raw(rows * cols);
  std::vector<int8_t> x(cols);
  for (auto& v : w_raw) v = static_cast<int8_t>(w_dist(rng));
  for (auto& v : x) v = static_cast<int8_t>(x_dist(rng));

  std::vector<uint8_t> w_packed(rows * bitflow::packed_row_bytes(cols));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_matrix_trit5(
                  w_raw.data(), rows, cols, w_packed.data(), w_packed.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  std::vector<int64_t> y_ref(rows, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                  w_packed.data(), w_packed.size(), rows, cols, x.data(),
                  x.size(), y_ref.data(), y_ref.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  const std::array<std::size_t, 4> counts = {1, 2, 4, 8};
  for (std::size_t n : counts) {
    bitflow::ThreadPool pool(n);
    std::vector<int64_t> y(rows, 0);
    BF_CHECK_EQ(static_cast<uint32_t>(pool.gemv_parallel(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y.data(), y.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(std::memcmp(y_ref.data(), y.data(), rows * sizeof(int64_t)), 0);
  }
}

BF_TEST(thread_pool_work_stealing_stress) {
  bitflow::ThreadPool pool(4);
  std::atomic<int64_t> sum{0};
  const int64_t n = 400;
  for (int64_t i = 1; i <= n; ++i) {
    pool.submit([&sum, i]() { sum.fetch_add(i, std::memory_order_relaxed); });
  }
  pool.wait_all();
  BF_CHECK_EQ(sum.load(std::memory_order_acquire), n * (n + 1) / 2);
}
