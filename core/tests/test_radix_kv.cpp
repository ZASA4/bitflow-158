#include "bitflow/kv_cache.hpp"
#include "bitflow/radix_kv.hpp"
#include "bitflow/test_harness.hpp"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace {

void fill_seq(bitflow::PagedKvCache& kv, uint64_t seq_id, std::size_t n_layers,
              std::size_t kv_dim, std::size_t n_tokens, int32_t seed) {
  kv.create_sequence(seq_id);
  std::vector<int32_t> k(kv_dim), v(kv_dim);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    for (std::size_t l = 0; l < n_layers; ++l) {
      for (std::size_t i = 0; i < kv_dim; ++i) {
        k[i] = static_cast<int32_t>((seed + t * 17 + l * 31 + i) * 512);
        v[i] = static_cast<int32_t>((seed - t * 13 + l * 29 + i) * 512);
      }
      BF_CHECK_EQ(static_cast<uint32_t>(kv.append_kv(seq_id, l, k.data(), v.data())),
                  static_cast<uint32_t>(bitflow::StatusCode::kOk));
    }
  }
}

}  // namespace

BF_TEST(radix_kv_prefix_sharing_and_cow_isolation) {
  constexpr std::size_t kLayers = 2, kKvHeads = 2, kHeadDim = 8;
  const std::size_t kv_dim = kKvHeads * kHeadDim;
  bitflow::PagedKvCache kv(kLayers, kKvHeads, kHeadDim);
  bitflow::RadixKvCache radix(16);

  std::vector<uint32_t> p1(48), p2(48);
  for (std::size_t i = 0; i < 48; ++i) {
    p1[i] = static_cast<uint32_t>(100 + i);
    p2[i] = (i < 32) ? p1[i] : static_cast<uint32_t>(900 + i);
  }
  fill_seq(kv, 1, kLayers, kv_dim, 48, 7);
  BF_CHECK_EQ(radix.cache_from_sequence(kv, 1, p1), std::size_t{3});

  // Session 2 shares 32 tokens (2 pages) with ZERO bytes copied.
  bitflow::RadixMatch match;
  radix.match_prefix(p2, match);
  BF_CHECK_EQ(match.matched_tokens, std::size_t{32});
  BF_CHECK_EQ(radix.stats().zero_copy_bytes, std::size_t{0});

  kv.create_sequence(2);
  BF_CHECK_EQ(static_cast<uint32_t>(kv.attach_shared_prefix_pages(2, match.page_groups)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(kv.seq_length(2), std::size_t{32});

  // Verify shared KV reads match session 1 identically.
  std::vector<int32_t> k1(kv_dim), v1(kv_dim), k2(kv_dim), v2(kv_dim);
  for (std::size_t pos : {std::size_t{0}, std::size_t{15}, std::size_t{31}}) {
    kv.read_kv(1, 0, pos, k1.data(), v1.data());
    kv.read_kv(2, 0, pos, k2.data(), v2.data());
    BF_CHECK_EQ(std::memcmp(k1.data(), k2.data(), kv_dim * sizeof(int32_t)), 0);
    BF_CHECK_EQ(std::memcmp(v1.data(), v2.data(), kv_dim * sizeof(int32_t)), 0);
  }

  // CoW divergence on session 2 must NOT corrupt session 1 or radix pages.
  std::vector<int32_t> k_mut(kv_dim, 65536), v_mut(kv_dim, -65536);
  BF_CHECK_EQ(static_cast<uint32_t>(kv.append_kv_at(2, 0, 5, k_mut.data(), v_mut.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  kv.read_kv(1, 0, 5, k1.data(), v1.data());
  kv.read_kv(2, 0, 5, k2.data(), v2.data());
  BF_CHECK(std::memcmp(k1.data(), k2.data(), kv_dim * sizeof(int32_t)) != 0);
  radix.release_match(match);
  BF_CHECK_EQ(radix.stats().pinned_nodes, std::size_t{0});
}

BF_TEST(radix_kv_lru_eviction_respects_pins) {
  bitflow::PagedKvCache kv(1, 1, 8);
  bitflow::RadixKvCache radix(2);
  std::vector<uint32_t> a(16, 1), b(16, 2), c(16, 3);
  fill_seq(kv, 1, 1, 8, 16, 1);
  fill_seq(kv, 2, 1, 8, 16, 2);
  fill_seq(kv, 3, 1, 8, 16, 3);
  radix.cache_from_sequence(kv, 1, a);
  radix.cache_from_sequence(kv, 2, b);

  // Pin 'a' so LRU eviction must evict 'b' instead of 'a'.
  bitflow::RadixMatch ma;
  radix.match_prefix(a, ma);
  BF_CHECK_EQ(ma.matched_tokens, std::size_t{16});
  BF_CHECK_EQ(radix.cache_from_sequence(kv, 3, c), std::size_t{1});
  const auto st = radix.stats();
  BF_CHECK_EQ(st.cached_page_groups, std::size_t{2});
  BF_CHECK(st.evictions >= 1u);

  bitflow::RadixMatch mb;
  radix.match_prefix(b, mb);
  BF_CHECK_EQ(mb.matched_tokens, std::size_t{0});
  radix.release_match(ma);
}

BF_TEST(radix_kv_tsan_concurrent_readers) {
  bitflow::PagedKvCache kv(2, 2, 4);
  bitflow::RadixKvCache radix(8);
  std::vector<uint32_t> prompt(32);
  for (std::size_t i = 0; i < 32; ++i) prompt[i] = static_cast<uint32_t>(i + 1);
  fill_seq(kv, 1, 2, 8, 32, 11);
  radix.cache_from_sequence(kv, 1, prompt);

  std::atomic<int> hits{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < 200; ++i) {
        bitflow::RadixMatch m;
        radix.match_prefix(prompt, m);
        if (m.matched_tokens == 32) hits.fetch_add(1, std::memory_order_relaxed);
        radix.release_match(m);
      }
    });
  }
  for (auto& th : threads) th.join();
  BF_CHECK_EQ(hits.load(), 800);
}
