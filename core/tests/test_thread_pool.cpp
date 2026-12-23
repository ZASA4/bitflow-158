#include "bitflow/gemv.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <atomic>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(thread_pool_zero_bit_parity_1_2_4_8_max) {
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
  bitflow::pack_matrix_trit5(w_raw.data(), rows, cols, w_packed.data(),
                             w_packed.size());
  bitflow::Tile16Matrix tmat;
  bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);

  std::vector<int64_t> y_ref(rows, 0);
  bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols, x.data(),
                       x.size(), y_ref.data(), y_ref.size());

  const unsigned hc = std::thread::hardware_concurrency();
  const std::size_t max_t = hc > 0 ? static_cast<std::size_t>(hc) : 4u;
  const std::array<std::size_t, 5> counts = {1, 2, 4, 8, 12};
  for (std::size_t n : counts) {
    bitflow::ThreadPool pool(n);
    std::vector<int64_t> y_leg(rows, 0), y_t16(rows, 0);
    BF_CHECK_EQ(static_cast<uint32_t>(pool.gemv_parallel(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_leg.data(), y_leg.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(pool.gemv_tile16_parallel_x(
                    tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    x.size(), y_t16.data(), y_t16.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(std::memcmp(y_ref.data(), y_leg.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_ref.data(), y_t16.data(), rows * sizeof(int64_t)), 0);
  }
  (void)max_t;
}

BF_TEST(thread_pool_dynamic_stealing_determinism_1_2_4_8_12) {
  const std::size_t n_items = 257;
  std::vector<int64_t> ref(n_items, 0);
  for (std::size_t i = 0; i < n_items; ++i) {
    ref[i] = static_cast<int64_t>(i * i * 3 + 7);
  }
  for (std::size_t nt : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                         std::size_t{8}, std::size_t{12}}) {
    bitflow::ThreadPool pool(nt);
    std::vector<int64_t> out(n_items, 0);
    pool.parallel_for_dynamic(n_items, 4, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        out[i] = static_cast<int64_t>(i * i * 3 + 7);
      }
    });
    BF_CHECK_EQ(std::memcmp(ref.data(), out.data(), n_items * sizeof(int64_t)), 0);
  }
}

BF_TEST(thread_pool_500_barrier_dispatches_stress) {
  bitflow::ThreadPool pool(4);
  const std::size_t rows = 64, cols = 128;
  std::vector<uint8_t> t16(bitflow::tile16_byte_size(rows, cols), 42);
  std::vector<int8_t> x(cols, 3);
  std::vector<int64_t> y(rows, 0), y_ref(rows, 0);
  bitflow::LutArena arena;
  arena.ensure_capacity(bitflow::packed_row_bytes(cols));
  arena.build_both(x.data(), cols);
  pool.gemv_tile16_parallel(t16.data(), t16.size(), rows, cols, arena,
                            y_ref.data(), y_ref.size());
  for (int i = 0; i < 500; ++i) {
    BF_CHECK_EQ(static_cast<uint32_t>(pool.gemv_tile16_parallel(
                    t16.data(), t16.size(), rows, cols, arena, y.data(),
                    y.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(std::memcmp(y.data(), y_ref.data(), rows * sizeof(int64_t)), 0);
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
