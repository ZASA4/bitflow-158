#pragma once

#include "bitflow/attestation.hpp"
#include "bitflow/radix_kv.hpp"
#include "bitflow/status.hpp"
#include "bitflow/transformer.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace bitflow {

struct ScheduledRequest {
  uint64_t request_id = 0;
  std::vector<uint32_t> prompt;
  std::size_t max_new_tokens = 16;
  uint64_t seed = 0;
  bool greedy = true;
  BackendKind backend = BackendKind::kMultiThread;
  std::function<void(uint64_t, uint32_t)> on_token;
};

struct ScheduledResult {
  uint64_t request_id = 0;
  std::vector<uint32_t> tokens;
  InferenceCertificate certificate;
  std::size_t prefix_cached_tokens = 0;
  StatusCode status = StatusCode::kOk;
};

struct SchedulerStats {
  std::size_t completed_requests = 0;
  std::size_t active_batch_size = 0;
  std::size_t peak_batch_size = 0;
  std::size_t total_iterations = 0;
  std::size_t total_tokens_generated = 0;
  RadixKvStats radix;
};

// Iteration-level Continuous Batching Engine mixing prefill and decode tokens
// across up to max_batch concurrent requests in ONE forward_batch_slots GEMM pass.
class ContinuousBatchScheduler {
 public:
  ContinuousBatchScheduler(const TernaryTransformer& model,
                           std::size_t max_batch = 16,
                           std::size_t radix_budget = 256,
                           const uint8_t* signing_seed = nullptr);

  void submit(ScheduledRequest req);
  std::size_t step_once();
  std::vector<ScheduledResult> run_until_empty();

  std::string pubkey_hex() const;
  const uint8_t* pubkey_bytes() const noexcept { return pubkey_; }
  SchedulerStats stats() const;

 private:
  struct RequestSlot {
    ScheduledRequest req;
    uint64_t seq_id = 0;
    Xoshiro256 rng{0};
    std::size_t pos = 0;
    uint32_t cur_token = 0;
    std::size_t prefix_cached_tokens = 0;
    RadixMatch radix_match;
    std::vector<uint32_t> generated;
    std::vector<int32_t> last_logits;
  };

  void admit_pending();
  void finalize_slot(RequestSlot& slot, StatusCode st);

  const TernaryTransformer& model_;
  std::size_t max_batch_;
  PagedKvCache kv_;
  RadixKvCache radix_;
  Sha256Digest model_hash_{};
  Sha256Digest hw_hash_{};
  uint8_t seed_[32]{};
  uint8_t pubkey_[32]{};
  uint8_t priv_expanded_[64]{};

  mutable std::mutex mu_;
  std::mutex exec_mu_;
  uint64_t next_seq_id_ = 1;
  std::deque<ScheduledRequest> pending_;
  std::vector<RequestSlot> active_;
  std::vector<ScheduledResult> completed_;
  std::size_t completed_count_ = 0;
  std::size_t peak_batch_ = 0;
  std::size_t total_iters_ = 0;
  std::size_t total_tokens_ = 0;
};

}  // namespace bitflow
