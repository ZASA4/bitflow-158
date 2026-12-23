#include "bitflow/transformer.hpp"

namespace bitflow {

TernaryTransformer::~TernaryTransformer() { release_metal_handles(); }

void TernaryTransformer::ensure_i2s_caches() const {
  std::lock_guard<std::mutex> lk(cache_mu_);
  if (i2s_ready_) return;
  const std::size_t head_dim = cfg_.dim / cfg_.n_heads;
  const std::size_t kv_dim = cfg_.n_kv_heads * head_dim;
  build_i2s_matrix(lm_head_.data(), cfg_.vocab_size, cfg_.dim, lm_head_i2s_);
  for (auto& lw : layers_) {
    build_i2s_matrix(lw.wq.data(), cfg_.dim, cfg_.dim, lw.wq_i2s);
    build_i2s_matrix(lw.wk.data(), kv_dim, cfg_.dim, lw.wk_i2s);
    build_i2s_matrix(lw.wv.data(), kv_dim, cfg_.dim, lw.wv_i2s);
    build_i2s_matrix(lw.wo.data(), cfg_.dim, cfg_.dim, lw.wo_i2s);
    build_i2s_matrix(lw.w_gate.data(), cfg_.hidden_dim, cfg_.dim, lw.w_gate_i2s);
    build_i2s_matrix(lw.w_up.data(), cfg_.hidden_dim, cfg_.dim, lw.w_up_i2s);
    build_i2s_matrix(lw.w_down.data(), cfg_.dim, cfg_.hidden_dim, lw.w_down_i2s);
  }
  i2s_ready_ = true;
}

void TernaryTransformer::ensure_metal_registered() const {
  std::lock_guard<std::mutex> lk(cache_mu_);
  if (metal_ready_ || !gpu_ || !gpu_->is_available()) return;
  lm_head_gh_ = gpu_->register_tile16_weights(lm_head_t16_.data(), lm_head_t16_.size());
  for (auto& lw : layers_) {
    lw.wq_gh = gpu_->register_tile16_weights(lw.wq_t16.data(), lw.wq_t16.size());
    lw.wk_gh = gpu_->register_tile16_weights(lw.wk_t16.data(), lw.wk_t16.size());
    lw.wv_gh = gpu_->register_tile16_weights(lw.wv_t16.data(), lw.wv_t16.size());
    lw.wo_gh = gpu_->register_tile16_weights(lw.wo_t16.data(), lw.wo_t16.size());
    lw.w_gate_gh = gpu_->register_tile16_weights(lw.w_gate_t16.data(), lw.w_gate_t16.size());
    lw.w_up_gh = gpu_->register_tile16_weights(lw.w_up_t16.data(), lw.w_up_t16.size());
    lw.w_down_gh = gpu_->register_tile16_weights(lw.w_down_t16.data(), lw.w_down_t16.size());
  }
  metal_ready_ = true;
}

void TernaryTransformer::release_metal_handles() const {
  std::lock_guard<std::mutex> lk(cache_mu_);
  if (!gpu_) return;
  auto free_h = [&](uint64_t& h) {
    if (h != 0) { gpu_->unregister_weights(h); h = 0; }
  };
  free_h(lm_head_gh_);
  for (auto& lw : layers_) {
    free_h(lw.wq_gh); free_h(lw.wk_gh); free_h(lw.wv_gh); free_h(lw.wo_gh);
    free_h(lw.w_gate_gh); free_h(lw.w_up_gh); free_h(lw.w_down_gh);
  }
  metal_ready_ = false;
}

}  // namespace bitflow
