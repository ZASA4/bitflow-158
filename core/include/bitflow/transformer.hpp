#pragma once

#include "bitflow/bf158_format.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/kv_cache.hpp"
#include "bitflow/status.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/tmac_lut.hpp"
#include "bitflow/types.hpp"

#include <algorithm>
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
  std::vector<int32_t> rms_attn, rms_ffn;
  std::vector<uint8_t> wq, wk, wv, wo;
  std::vector<uint8_t> w_gate, w_up, w_down;
  std::vector<uint8_t> wq_t16, wk_t16, wv_t16, wo_t16;
  std::vector<uint8_t> w_gate_t16, w_up_t16, w_down_t16;
};

class Xoshiro256 {
 public:
  explicit Xoshiro256(uint64_t seed) noexcept;
  uint64_t next() noexcept;

 private:
  uint64_t s_[4];
};

struct ForwardTrace {
  std::vector<std::vector<int32_t>> layer_outputs;
};

// Reusable zero-allocation scratchpad for single-token decode loops.
struct ForwardScratch {
  std::vector<int32_t> x, norm_x, q, k, v, attn_out, o_proj;
  std::vector<int32_t> ffn_in, ffn_out, mid, g_buf, u_buf, x_final;
  std::vector<int32_t> pk, pv;
  std::vector<int64_t> acc_attn, ga, ua, da, acc_proj;
  std::vector<int8_t> xi, hi;
  void ensure(std::size_t dim, std::size_t hidden, std::size_t kv_dim,
              std::size_t head_dim, std::size_t vocab) {
    const std::size_t max_c = std::max({dim, hidden, vocab});
    if (x.size() < dim) {
      x.resize(dim); norm_x.resize(dim); q.resize(dim);
      attn_out.resize(dim); o_proj.resize(dim);
      ffn_in.resize(dim); ffn_out.resize(dim);
      x_final.resize(dim); da.resize(dim);
    }
    if (k.size() < kv_dim) { k.resize(kv_dim); v.resize(kv_dim); pk.resize(kv_dim); pv.resize(kv_dim); }
    if (acc_attn.size() < head_dim) acc_attn.resize(head_dim);
    if (mid.size() < hidden) {
      mid.resize(hidden); g_buf.resize(hidden); u_buf.resize(hidden);
      ga.resize(hidden); ua.resize(hidden); hi.resize(hidden);
    }
    if (xi.size() < max_c) { xi.resize(max_c); acc_proj.resize(max_c); }
  }
};

class TernaryTransformer {
 public:
  TernaryTransformer();

  static StatusCode create_synthetic(const ModelConfig& cfg, uint64_t seed,
                                     TernaryTransformer& out);
  StatusCode save_bf158(const std::string& path) const;
  static StatusCode load_bf158(const std::string& path,
                               TernaryTransformer& out,
                               bool verify_payload_eager = true);

  void rebuild_tile16_caches();

  const ModelConfig& config() const noexcept { return cfg_; }
  std::vector<LayerWeights>& mutable_layers() noexcept { return layers_; }
  const std::vector<LayerWeights>& layers() const noexcept { return layers_; }
  const std::vector<uint8_t>& lm_head() const noexcept { return lm_head_; }
  const std::vector<uint8_t>& lm_head_t16() const noexcept { return lm_head_t16_; }
  const std::vector<int32_t>& token_emb() const noexcept { return token_emb_; }
  const std::vector<int32_t>& rms_final() const noexcept { return rms_final_; }
  std::vector<uint8_t>& mutable_lm_head() noexcept { return lm_head_; }
  std::vector<uint8_t>& mutable_lm_head_t16() noexcept { return lm_head_t16_; }

  bool metal_available() const noexcept { return gpu_ && gpu_->is_available(); }
  std::string metal_device() const { return gpu_ ? gpu_->device_name() : "none"; }

  StatusCode run_gemv(const uint8_t* w, std::size_t w_len, std::size_t rows,
                      std::size_t cols, const int8_t* x, int64_t* y,
                      BackendKind backend) const;

  StatusCode run_gemv_t16(const uint8_t* w_row, std::size_t w_row_len,
                          const uint8_t* w_t16, std::size_t w_t16_len,
                          std::size_t rows, std::size_t cols, const int8_t* x,
                          int64_t* y, BackendKind backend) const;

  StatusCode forward_token(uint32_t token_id, uint32_t pos, uint64_t seq_id,
                           PagedKvCache& kv, BackendKind backend,
                           std::size_t active_layers,
                           std::vector<int32_t>& out_logits,
                           ForwardTrace* trace = nullptr) const;

  StatusCode forward_batch(const uint32_t* tokens, std::size_t batch,
                           uint32_t start_pos, uint64_t seq_id,
                           PagedKvCache& kv, BackendKind backend,
                           std::size_t active_layers,
                           std::vector<int32_t>& out_logits_batch) const;

  // Packs B tokens from independent (seq_id, pos) slots into a single
  // Batched GEMM pass (used by ContinuousBatchScheduler).
  StatusCode forward_batch_slots(const uint32_t* tokens,
                                 const uint32_t* positions,
                                 const uint64_t* seq_ids, std::size_t batch,
                                 PagedKvCache& kv, BackendKind backend,
                                 std::size_t active_layers,
                                 std::vector<int32_t>& out_logits_batch) const;

  StatusCode generate(const std::vector<uint32_t>& prompt,
                      std::size_t max_new_tokens, BackendKind backend,
                      uint64_t seed, bool greedy,
                      std::vector<uint32_t>& out_tokens,
                      std::vector<int32_t>* last_logits = nullptr,
                      ForwardTrace* last_trace = nullptr) const;

  static uint32_t select_token(const std::vector<int32_t>& logits, bool greedy,
                               Xoshiro256& rng) noexcept;

 private:
  ModelConfig cfg_;
  std::vector<int32_t> token_emb_;
  std::vector<int32_t> rms_final_;
  std::vector<uint8_t> lm_head_;
  std::vector<uint8_t> lm_head_t16_;
  std::vector<LayerWeights> layers_;
  mutable std::unique_ptr<ThreadPool> pool_;
  mutable std::unique_ptr<GpuBackend> gpu_;
  mutable LutArena arena_in_;
  mutable LutArena arena_hid_;
  mutable std::vector<LutArena> batch_arenas_;
  mutable ForwardScratch scratch_;
};

}  // namespace bitflow
