#include "bitflow/flash_attn.hpp"
#include "bitflow/superaccum.hpp"
#include "bitflow/test_harness.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

BF_TEST(flash_attn_exp2_monotonic_and_bounded) {
  uint32_t prev = bitflow::exp2_neg_q16(0);
  BF_CHECK_EQ(prev, 65536u);
  for (int64_t x = 1; x <= 20 * 65536; x += 1024) {
    const uint32_t cur = bitflow::exp2_neg_q16(x);
    BF_CHECK(cur <= prev);
    BF_CHECK(cur <= 65536u);
    prev = cur;
  }
  BF_CHECK_EQ(bitflow::exp2_neg_q16(16 * 65536), 0u);
  BF_CHECK_EQ(bitflow::exp2_neg_q16(-50000), 65536u);
}

BF_TEST(flash_attn_gqa_batch_exact_parity_and_extreme_logits) {
  constexpr std::size_t kHeads = 4, kKvHeads = 2, kHd = 8, kBatch = 8;
  constexpr std::size_t kDim = kHeads * kHd, kKvDim = kKvHeads * kHd;
  bitflow::PagedKvCache kv(1, kKvHeads, kHd);
  kv.create_sequence(1);

  std::mt19937 rng(0xF1A58A77u);
  std::vector<int32_t> k_vec(kKvDim), v_vec(kKvDim);
  for (std::size_t p = 0; p < kBatch; ++p) {
    for (auto& x : k_vec) x = static_cast<int32_t>(static_cast<int>(rng() % 200000) - 100000);
    for (auto& x : v_vec) x = static_cast<int32_t>(static_cast<int>(rng() % 200000) - 100000);
    BF_CHECK_EQ(static_cast<uint32_t>(kv.append_kv(1, 0, k_vec.data(), v_vec.data())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
  }
  std::vector<int32_t> q_batch(kBatch * kDim);
  for (auto& x : q_batch) x = static_cast<int32_t>(static_cast<int>(rng() % 200000) - 100000);

  std::vector<int32_t> out_seq(kBatch * kDim, 0), out_bat(kBatch * kDim, 0);
  for (std::size_t b = 0; b < kBatch; ++b) {
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::flash_attention_gqa_q16(
                    q_batch.data() + b * kDim, 1, 0, b, kHeads, kKvHeads, kHd,
                    kv, out_seq.data() + b * kDim)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
  }
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::flash_attention_gqa_batch_q16(
                  q_batch.data(), kBatch, 1, 0, 0, kHeads, kKvHeads, kHd, kv,
                  out_bat.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(out_seq.data(), out_bat.data(), out_seq.size() * sizeof(int32_t)), 0);

  // Extreme Q logits must never overflow or produce garbage.
  std::vector<int32_t> q_ext(kDim, 100000000);
  std::vector<int32_t> out_ext(kDim, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::flash_attention_gqa_q16(
                  q_ext.data(), 1, 0, kBatch - 1, kHeads, kKvHeads, kHd, kv,
                  out_ext.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  for (int32_t v : out_ext) BF_CHECK(v > -200000 && v < 200000);
}

BF_TEST(flash_attn_long_context_4096_o1_scratch) {
  constexpr std::size_t kHeads = 2, kKvHeads = 1, kHd = 8;
  constexpr std::size_t kDim = kHeads * kHd, kKvDim = kKvHeads * kHd;
  bitflow::PagedKvCache kv(1, kKvHeads, kHd);
  kv.create_sequence(7);
  std::vector<int32_t> k(kKvDim, bitflow::kQ16One / 2);
  std::vector<int32_t> v(kKvDim, bitflow::kQ16One);
  for (std::size_t p = 0; p < 4096; ++p) {
    kv.append_kv(7, 0, k.data(), v.data());
  }
  std::vector<int32_t> q(kDim, bitflow::kQ16One / 2), out(kDim, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::flash_attention_gqa_q16(
                  q.data(), 7, 0, 4095, kHeads, kKvHeads, kHd, kv, out.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  for (int32_t val : out) {
    BF_CHECK(val >= bitflow::kQ16One - 4096 && val <= bitflow::kQ16One + 4096);
  }
}
