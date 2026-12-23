#include "bitflow/attestation.hpp"
#include "bitflow/scheduler.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/transformer.hpp"

#include <cstring>
#include <thread>
#include <unordered_map>
#include <vector>

BF_TEST(continuous_batch_8_requests_bit_exact_parity) {
  bitflow::ModelConfig cfg{64, 32, 64, 2, 4, 2, 128};
  bitflow::TernaryTransformer model;
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::TernaryTransformer::create_synthetic(cfg, 0x5C4ED1u, model)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  bitflow::ContinuousBatchScheduler sched(model, 16, 64);
  std::unordered_map<uint64_t, std::vector<uint32_t>> expected;

  // 8 concurrent requests with varying prompt lengths (including shared prefix >= 16)
  // and varying max_new_tokens.
  for (uint64_t r = 0; r < 8; ++r) {
    const std::size_t plen = (r < 4) ? (20u + static_cast<std::size_t>(r * 2u))
                                     : (3u + static_cast<std::size_t>(r));
    const std::size_t mnew = 4u + static_cast<std::size_t>(r % 5u);
    std::vector<uint32_t> prompt(plen);
    for (std::size_t i = 0; i < plen; ++i) {
      prompt[i] = (r < 4 && i < 16u) ? static_cast<uint32_t>(i + 1u)
                                     : static_cast<uint32_t>((r * 7u + i * 3u) % cfg.vocab_size);
    }
    std::vector<uint32_t> seq_out;
    BF_CHECK_EQ(static_cast<uint32_t>(model.generate(
                    prompt, mnew, bitflow::BackendKind::kScalar, 100u + r, true, seq_out)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    expected.emplace(r, std::move(seq_out));

    bitflow::ScheduledRequest sr;
    sr.request_id = r;
    sr.prompt = prompt;
    sr.max_new_tokens = mnew;
    sr.seed = 100u + r;
    sr.greedy = true;
    sr.backend = bitflow::BackendKind::kMultiThread;
    sched.submit(std::move(sr));
  }

  const auto results = sched.run_until_empty();
  BF_CHECK_EQ(results.size(), std::size_t{8});
  for (const auto& res : results) {
    BF_CHECK_EQ(static_cast<uint32_t>(res.status),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    const auto& exp = expected.at(res.request_id);
    BF_CHECK_EQ(res.tokens.size(), exp.size());
    BF_CHECK_EQ(std::memcmp(res.tokens.data(), exp.data(),
                            exp.size() * sizeof(uint32_t)),
                0);
    BF_CHECK_EQ(static_cast<uint32_t>(
                    bitflow::verify_certificate(res.certificate, sched.pubkey_bytes())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
  }
  const auto st = sched.stats();
  BF_CHECK_EQ(st.peak_batch_size, std::size_t{8});
  BF_CHECK_EQ(st.completed_requests, std::size_t{8});

  // Second wave with identical 16-token prefix must hit RadixKvCache.
  bitflow::ScheduledRequest hit_req;
  hit_req.request_id = 99;
  hit_req.prompt.resize(20);
  for (std::size_t i = 0; i < 20; ++i) {
    hit_req.prompt[i] = (i < 16u) ? static_cast<uint32_t>(i + 1u) : 42u;
  }
  hit_req.max_new_tokens = 3;
  hit_req.greedy = true;
  sched.submit(hit_req);
  const auto r2 = sched.run_until_empty();
  BF_CHECK_EQ(r2.size(), std::size_t{1});
  BF_CHECK_EQ(r2[0].prefix_cached_tokens, std::size_t{16});
}

BF_TEST(continuous_batch_tsan_concurrent_submit) {
  bitflow::ModelConfig cfg{32, 16, 32, 1, 2, 1, 64};
  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(cfg, 0x7754u, model);
  bitflow::ContinuousBatchScheduler sched(model, 8, 32);

  std::vector<std::thread> producers;
  for (int t = 0; t < 4; ++t) {
    producers.emplace_back([&, t]() {
      for (int i = 0; i < 4; ++i) {
        bitflow::ScheduledRequest sr;
        sr.request_id = static_cast<uint64_t>(t * 10 + i);
        sr.prompt = {1u, 2u, static_cast<uint32_t>((t + i) % 16 + 1)};
        sr.max_new_tokens = 2;
        sr.greedy = true;
        sched.submit(std::move(sr));
      }
    });
  }
  for (auto& th : producers) th.join();
  const auto res = sched.run_until_empty();
  BF_CHECK_EQ(res.size(), std::size_t{16});
}
