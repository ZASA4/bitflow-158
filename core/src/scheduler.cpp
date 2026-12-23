#include "bitflow/scheduler.hpp"
#include "bitflow/ed25519.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace bitflow {

namespace {

uint64_t unix_now_s() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

}  // namespace

ContinuousBatchScheduler::ContinuousBatchScheduler(
    const TernaryTransformer& model, std::size_t max_batch,
    std::size_t radix_budget, const uint8_t* signing_seed)
    : model_(model),
      max_batch_(std::max<std::size_t>(1u, std::min<std::size_t>(max_batch, 64u))),
      kv_(model.config().n_layers, model.config().n_kv_heads,
          model.config().dim / model.config().n_heads),
      radix_(radix_budget) {
  model_hash_ = compute_model_hash(model_);
  const auto caps = detect_hardware_caps();
  hw_hash_ = Sha256::hash(caps.arch + ":" + model_.metal_device() + ":" +
                          std::to_string(caps.cpu_threads));
  if (signing_seed) {
    std::memcpy(seed_, signing_seed, 32);
  } else {
    const Sha256Digest sd = Sha256::hash(
        reinterpret_cast<const uint8_t*>(model_hash_.data()), model_hash_.size());
    std::memcpy(seed_, sd.data(), 32);
  }
  ed25519_keypair_from_seed(seed_, pubkey_, priv_expanded_);
}

std::string ContinuousBatchScheduler::pubkey_hex() const {
  return bytes_to_hex(pubkey_, 32);
}

void ContinuousBatchScheduler::submit(ScheduledRequest req) {
  std::lock_guard<std::mutex> lk(mu_);
  pending_.push_back(std::move(req));
}

void ContinuousBatchScheduler::admit_pending() {
  while (true) {
    ScheduledRequest req;
    uint64_t seq_id = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (pending_.empty() || active_.size() >= max_batch_) break;
      req = std::move(pending_.front());
      pending_.pop_front();
      seq_id = next_seq_id_++;
    }
    if (req.prompt.empty() ||
        req.prompt.size() + req.max_new_tokens > model_.config().max_seq_len) {
      ScheduledResult res;
      res.request_id = req.request_id;
      res.status = req.prompt.empty() ? StatusCode::kInvalidArg : StatusCode::kOutOfRange;
      std::lock_guard<std::mutex> lk(mu_);
      completed_.push_back(std::move(res));
      ++completed_count_;
      continue;
    }

    RequestSlot slot;
    slot.rng = Xoshiro256(req.seed);
    slot.seq_id = seq_id;
    slot.req = std::move(req);
    kv_.create_sequence(slot.seq_id);

    // Keep at least the final prompt token uncached so logits for token 0 are produced.
    const std::size_t max_usable_pages = (slot.req.prompt.size() - 1u) / kKvPageSize;
    if (max_usable_pages > 0) {
      radix_.match_prefix(slot.req.prompt, slot.radix_match);
      const std::size_t use_pages =
          std::min(max_usable_pages, slot.radix_match.page_groups.size());
      if (use_pages > 0) {
        std::vector<std::vector<std::shared_ptr<KvPageQ8>>> attach(
            slot.radix_match.page_groups.begin(),
            slot.radix_match.page_groups.begin() + static_cast<std::ptrdiff_t>(use_pages));
        if (kv_.attach_shared_prefix_pages(slot.seq_id, attach) == StatusCode::kOk) {
          slot.prefix_cached_tokens = use_pages * kKvPageSize;
          slot.pos = slot.prefix_cached_tokens;
        }
      }
    }
    slot.cur_token = slot.req.prompt[slot.pos];
    if (slot.req.max_new_tokens == 0) {
      finalize_slot(slot, StatusCode::kOk);
      continue;
    }
    std::lock_guard<std::mutex> lk(mu_);
    active_.push_back(std::move(slot));
    if (active_.size() > peak_batch_) peak_batch_ = active_.size();
  }
}

void ContinuousBatchScheduler::finalize_slot(RequestSlot& slot, StatusCode st) {
  if (st == StatusCode::kOk && slot.req.prompt.size() >= kKvPageSize) {
    radix_.cache_from_sequence(kv_, slot.seq_id, slot.req.prompt);
  }
  radix_.release_match(slot.radix_match);
  kv_.destroy_sequence(slot.seq_id);

  ScheduledResult res;
  res.request_id = slot.req.request_id;
  res.tokens = std::move(slot.generated);
  res.prefix_cached_tokens = slot.prefix_cached_tokens;
  res.status = st;

  if (st == StatusCode::kOk) {
    MerkleReceipt mr;
    mr.model_hash = model_hash_;
    mr.input_tokens_hash = Sha256::hash(
        reinterpret_cast<const uint8_t*>(slot.req.prompt.data()),
        slot.req.prompt.size() * sizeof(uint32_t));
    mr.output_logits_hash = Sha256::hash(
        reinterpret_cast<const uint8_t*>(slot.last_logits.data()),
        slot.last_logits.size() * sizeof(int32_t));
    mr.merkle_root = compute_merkle_root(
        {mr.model_hash, mr.input_tokens_hash, mr.output_logits_hash});
    const Sha256Digest out_tok_hash = Sha256::hash(
        reinterpret_cast<const uint8_t*>(res.tokens.data()),
        res.tokens.size() * sizeof(uint32_t));
    res.certificate = sign_certificate(mr, mr.input_tokens_hash, out_tok_hash,
                                       hw_hash_, unix_now_s(), seed_, pubkey_);
  }

  std::lock_guard<std::mutex> lk(mu_);
  total_tokens_ += res.tokens.size();
  completed_.push_back(std::move(res));
  ++completed_count_;
}

std::size_t ContinuousBatchScheduler::step_once() {
  std::lock_guard<std::mutex> elk(exec_mu_);
  admit_pending();
  if (active_.empty()) return 0;

  const std::size_t batch = active_.size();
  std::vector<uint32_t> tokens(batch), positions(batch);
  std::vector<uint64_t> seq_ids(batch);
  for (std::size_t b = 0; b < batch; ++b) {
    tokens[b] = active_[b].cur_token;
    positions[b] = static_cast<uint32_t>(active_[b].pos);
    seq_ids[b] = active_[b].seq_id;
  }

  std::vector<int32_t> logits_batch;
  const BackendKind bk = active_[0].req.backend;
  const StatusCode st = model_.forward_batch_slots(
      tokens.data(), positions.data(), seq_ids.data(), batch, kv_, bk,
      model_.config().n_layers, logits_batch);

  const std::size_t vocab = model_.config().vocab_size;
  std::vector<RequestSlot> survivors;
  survivors.reserve(batch);

  for (std::size_t b = 0; b < batch; ++b) {
    RequestSlot& slot = active_[b];
    if (st != StatusCode::kOk) {
      finalize_slot(slot, st);
      continue;
    }
    const bool in_prefill = (slot.pos + 1u < slot.req.prompt.size());
    ++slot.pos;
    if (in_prefill) {
      slot.cur_token = slot.req.prompt[slot.pos];
      survivors.push_back(std::move(slot));
    } else {
      slot.last_logits.assign(logits_batch.begin() + static_cast<std::ptrdiff_t>(b * vocab),
                              logits_batch.begin() + static_cast<std::ptrdiff_t>((b + 1u) * vocab));
      const uint32_t next_tok =
          TernaryTransformer::select_token(slot.last_logits, slot.req.greedy, slot.rng);
      slot.generated.push_back(next_tok);
      if (slot.req.on_token) slot.req.on_token(slot.req.request_id, next_tok);
      slot.cur_token = next_tok;
      if (slot.generated.size() >= slot.req.max_new_tokens) {
        finalize_slot(slot, StatusCode::kOk);
      } else {
        survivors.push_back(std::move(slot));
      }
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  active_ = std::move(survivors);
  ++total_iters_;
  return batch;
}

std::vector<ScheduledResult> ContinuousBatchScheduler::run_until_empty() {
  while (true) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (pending_.empty() && active_.empty()) break;
    }
    step_once();
  }
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<ScheduledResult> out;
  out.swap(completed_);
  return out;
}

SchedulerStats ContinuousBatchScheduler::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return SchedulerStats{completed_count_, active_.size(), peak_batch_,
                        total_iters_, total_tokens_, radix_.stats()};
}

}  // namespace bitflow
