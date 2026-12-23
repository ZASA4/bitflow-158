#pragma once

#include "bitflow/bf158_format.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/kv_cache.hpp"
#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bitflow {

struct ModelConfig {
  uint32_t vocab_size = 64;
  uint32_t dim = 32;
  uint32_t hidden_dim = 64;
  uint32_t n_layers = 2;
  uint32_t n_heads = 4;
  uint32_t n_kv_heads = 2;
  uint32_t max_seq_len = 128;
};

struct LayerWeights {
  std::vector<int32_t> rms_attn;   // [dim]
  std::vector<int32_t> rms_ffn;    // [dim]
  std::vector<uint8_t> wq;         // [dim, dim]
  std::vector<uint8_t> wk;         // [kv_dim, dim]
  std::vector<uint8_t> wv;         // [kv_dim, dim]
  std::vector<uint8_t> wo;         // [dim, dim]
  std::vector<uint8_t> w_gate;     // [hidden_dim, dim]
  std::vector<uint8_t> w_up;       // [hidden_dim, dim]
  std::vector<uint8_t> w_down;     // [dim, hidden_dim]
};

// Deterministic xoshiro256** PRNG for reproducible seeded sampling.
class Xoshiro256 {
 public:
  explicit Xoshiro256(uint64_t seed) noexcept;
  uint64_t next() noexcept;

 private:
  uint64_t s_[4];
};

// Callback receiving per-layer output activation buffer (for Merkle receipts).
struct ForwardTrace {
  std::vector<std::vector<int32_t>> layer_outputs;
};

class TernaryTransformer {
 public:
  TernaryTransformer();

  static StatusCode create_synthetic(const ModelConfig& cfg, uint64_t seed,
                                     TernaryTransformer& out);
  StatusCode save_bf158(const std::string& path) const;
  static StatusCode load_bf158(const std::string& path,
                               TernaryTransformer& out);

  const ModelConfig& config() const noexcept { return cfg_; }
  std::vector<LayerWeights>& mutable_layers() noexcept { return layers_; }
  const std::vector<LayerWeights>& layers() const noexcept { return layers_; }
  const std::vector<uint8_t>& lm_head() const noexcept { return lm_head_; }
  const std::vector<int32_t>& token_emb() const noexcept { return token_emb_; }
  const std::vector<int32_t>& rms_final() const noexcept { return rms_final_; }
  std::vector<uint8_t>& mutable_lm_head() noexcept { return lm_head_; }

  bool metal_available() const noexcept {
    return gpu_ && gpu_->is_available();
  }
  std::string metal_device() const {
    return gpu_ ? gpu_->device_name() : "none";
  }

  StatusCode run_gemv(const uint8_t* w, std::size_t w_len, std::size_t rows,
                      std::size_t cols, const int8_t* x, int64_t* y,
                      BackendKind backend) const;

  // Single-token forward pass through [0, active_layers) layers into logits.
  StatusCode forward_token(uint32_t token_id, uint32_t pos, uint64_t seq_id,
                           PagedKvCache& kv, BackendKind backend,
                           std::size_t active_layers,
                           std::vector<int32_t>& out_logits,
                           ForwardTrace* trace = nullptr) const;

  // Full deterministic autoregressive generation.
  StatusCode generate(const std::vector<uint32_t>& prompt,
                      std::size_t max_new_tokens, BackendKind backend,
                      uint64_t seed, bool greedy,
                      std::vector<uint32_t>& out_tokens,
                      std::vector<int32_t>* last_logits = nullptr,
                      ForwardTrace* last_trace = nullptr) const;

  static uint32_t select_token(const std::vector<int32_t>& logits, bool greedy,
                               Xoshiro256& rng) noexcept;

  // Canonical SHA-256 commitment over all model parameters.
  std::string model_fingerprint_bytes_seed() const;

 private:
  ModelConfig cfg_;
  std::vector<int32_t> token_emb_;  // [vocab_size * dim]
  std::vector<int32_t> rms_final_;  // [dim]
  std::vector<uint8_t> lm_head_;    // [vocab_size, dim]
  std::vector<LayerWeights> layers_;
  mutable std::unique_ptr<ThreadPool> pool_;
  mutable std::unique_ptr<GpuBackend> gpu_;
};

}  // namespace bitflow
