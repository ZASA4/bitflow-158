#include "bitflow/kv_cache.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/types.hpp"

#include <atomic>
#include <thread>
#include <vector>

BF_TEST(kv_cache_zero_copy_fork_and_cow_isolation) {
  bitflow::PagedKvCache cache(2, 2, 4);
  BF_CHECK_EQ(static_cast<uint32_t>(cache.create_sequence(1)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  std::vector<int32_t> k(8, bitflow::kQ16One);
  std::vector<int32_t> v(8, bitflow::kQ16One / 2);
  for (int t = 0; t < 18; ++t) {
    k[0] = (t + 1) * bitflow::kQ16One / 8;
    v[0] = -(t + 1) * bitflow::kQ16One / 8;
    BF_CHECK_EQ(
        static_cast<uint32_t>(cache.append_kv(1, 0, k.data(), v.data())),
        static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(
        static_cast<uint32_t>(cache.append_kv(1, 1, k.data(), v.data())),
        static_cast<uint32_t>(bitflow::StatusCode::kOk));
  }
  BF_CHECK_EQ(cache.seq_length(1), 18u);

  const auto before_fork = cache.stats();
  BF_CHECK_EQ(static_cast<uint32_t>(cache.fork_sequence(1, 2)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  const auto after_fork = cache.stats();
  BF_CHECK_EQ(after_fork.zero_copy_bytes_copied, 0u);
  BF_CHECK_EQ(after_fork.allocated_pages, before_fork.allocated_pages);
  BF_CHECK_EQ(cache.seq_length(2), 18u);

  // Append distinct token on forked sequence 2 -> triggers CoW on last page.
  std::vector<int32_t> k2(8, -bitflow::kQ16One);
  std::vector<int32_t> v2(8, bitflow::kQ16One);
  BF_CHECK_EQ(
      static_cast<uint32_t>(cache.append_kv(2, 0, k2.data(), v2.data())),
      static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(
      static_cast<uint32_t>(cache.append_kv(2, 1, k2.data(), v2.data())),
      static_cast<uint32_t>(bitflow::StatusCode::kOk));

  BF_CHECK(cache.stats().cow_copies >= 2u);
  BF_CHECK_EQ(cache.seq_length(1), 18u);
  BF_CHECK_EQ(cache.seq_length(2), 19u);

  // Truncate & reclaim everything cleanly (0 leaks under ASan).
  BF_CHECK_EQ(static_cast<uint32_t>(cache.truncate_sequence(2, 5)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(cache.seq_length(2), 5u);
  BF_CHECK_EQ(static_cast<uint32_t>(cache.destroy_sequence(1)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(cache.destroy_sequence(2)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(cache.stats().allocated_pages, 0u);
}

BF_TEST(kv_cache_concurrent_read_isolation) {
  bitflow::PagedKvCache cache(1, 1, 8);
  cache.create_sequence(10);
  std::vector<int32_t> k(8, bitflow::kQ16One);
  std::vector<int32_t> v(8, -bitflow::kQ16One);
  for (int i = 0; i < 8; ++i) {
    cache.append_kv(10, 0, k.data(), v.data());
  }
  cache.fork_sequence(10, 20);

  std::atomic<int> ok_count{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&, t]() {
      const uint64_t sid = (t % 2 == 0) ? 10u : 20u;
      std::vector<int32_t> rk(8, 0), rv(8, 0);
      for (int p = 0; p < 8; ++p) {
        if (cache.read_kv(sid, 0, static_cast<std::size_t>(p), rk.data(),
                          rv.data()) == bitflow::StatusCode::kOk) {
          ok_count.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : readers) th.join();
  BF_CHECK_EQ(ok_count.load(std::memory_order_acquire), 32);
}
