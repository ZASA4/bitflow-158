#include "bitflow/c_api.h"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/transformer.hpp"
#include "bitflow/ttt_adapter.hpp"
#include "bitflow/types.hpp"

#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

struct bf158_handle {
  bitflow::TernaryTransformer model;
  bitflow::TernaryTttAdapter ttt;
  bool ttt_ready = false;
};

namespace {

int32_t copy_cstr(const std::string& src, char* dst, size_t cap) noexcept {
  if (!dst || cap == 0) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
  if (src.size() + 1 > cap) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
  }
  std::memcpy(dst, src.data(), src.size());
  dst[src.size()] = '\0';
  return static_cast<int32_t>(bitflow::StatusCode::kOk);
}

int32_t ensure_ttt_init(bf158_handle* h) {
  if (h->ttt_ready) return static_cast<int32_t>(bitflow::StatusCode::kOk);
  const auto& cfg = h->model.config();
  const auto& w = h->model.lm_head();
  bitflow::TttConfig tc;
  tc.hysteresis_threshold = 4;
  tc.max_drift = 1;
  tc.step_size = 4;
  const auto st = h->ttt.init(w.data(), cfg.vocab_size, cfg.dim, tc);
  if (st == bitflow::StatusCode::kOk) h->ttt_ready = true;
  return static_cast<int32_t>(st);
}

}  // namespace

extern "C" {

int32_t bf158_create_synth_model(const bf158_model_cfg_t* cfg, uint64_t seed,
                                 bf158_handle_t** out_handle) {
  try {
    if (!cfg || !out_handle) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    bitflow::ModelConfig mc;
    mc.vocab_size = cfg->vocab_size;
    mc.dim = cfg->dim;
    mc.hidden_dim = cfg->hidden_dim;
    mc.n_layers = cfg->n_layers;
    mc.n_heads = cfg->n_heads;
    mc.n_kv_heads = cfg->n_kv_heads;
    mc.max_seq_len = cfg->max_seq_len;
    auto h = std::make_unique<bf158_handle>();
    const auto st = bitflow::TernaryTransformer::create_synthetic(mc, seed, h->model);
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    *out_handle = h.release();
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_load_model(const char* path, bf158_handle_t** out_handle) {
  try {
    if (!path || !out_handle) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    auto h = std::make_unique<bf158_handle>();
    const auto st = bitflow::TernaryTransformer::load_bf158(path, h->model);
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    *out_handle = h.release();
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kIoError);
  }
}

void bf158_destroy_model(bf158_handle_t* handle) {
  delete handle;
}

int32_t bf158_save_model(bf158_handle_t* handle, const char* path) {
  try {
    if (!handle || !path) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    return static_cast<int32_t>(handle->model.save_bf158(path));
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kIoError);
  }
}

int32_t bf158_generate(bf158_handle_t* handle, const uint32_t* prompt,
                       size_t prompt_len, size_t max_new_tokens,
                       uint32_t backend, uint64_t seed, int32_t greedy,
                       uint32_t* out_tokens, size_t out_tokens_cap,
                       size_t* out_tokens_len, char* receipt_json_out,
                       size_t receipt_json_cap) {
  try {
    if (!handle || !prompt || prompt_len == 0 || backend > 3u) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    if (max_new_tokens > 0 && (!out_tokens || out_tokens_cap < max_new_tokens)) {
      return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
    }
    std::vector<uint32_t> p(prompt, prompt + prompt_len);
    std::vector<uint32_t> gen;
    std::vector<int32_t> logits;
    bitflow::ForwardTrace trace;
    const auto st = handle->model.generate(
        p, max_new_tokens, static_cast<bitflow::BackendKind>(backend), seed,
        greedy != 0, gen, &logits, &trace);
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);

    if (out_tokens && !gen.empty()) {
      std::memcpy(out_tokens, gen.data(), gen.size() * sizeof(uint32_t));
    }
    if (out_tokens_len) *out_tokens_len = gen.size();
    if (receipt_json_out && receipt_json_cap > 0) {
      const auto receipt =
          bitflow::build_receipt(handle->model, p, trace, logits);
      return copy_cstr(receipt.to_json(), receipt_json_out, receipt_json_cap);
    }
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_ttt_adapt(bf158_handle_t* handle, const int8_t* x, size_t x_len,
                        const int64_t* target_y, size_t y_len,
                        int64_t* out_pre_loss, int64_t* out_post_loss,
                        int32_t* out_max_drift) {
  try {
    if (!handle || !x || !target_y) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    const int32_t init_rc = ensure_ttt_init(handle);
    if (init_rc != 0) return init_rc;

    bitflow::TttStepMetrics m;
    const auto st = handle->ttt.step(x, x_len, target_y, y_len, m);
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    handle->model.mutable_lm_head() = handle->ttt.active_packed();
    if (out_pre_loss) *out_pre_loss = m.pre_loss;
    if (out_post_loss) *out_post_loss = m.post_loss;
    if (out_max_drift) *out_max_drift = m.max_abs_drift;
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_ttt_rollback(bf158_handle_t* handle) {
  try {
    if (!handle) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    if (!handle->ttt_ready) return static_cast<int32_t>(bitflow::StatusCode::kOk);
    const auto st = handle->ttt.rollback();
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    handle->model.mutable_lm_head() = handle->ttt.active_packed();
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_verify_receipt(const char* receipt_json) {
  try {
    if (!receipt_json) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    bitflow::MerkleReceipt r;
    const auto pst = bitflow::parse_receipt_json(receipt_json, r);
    if (pst != bitflow::StatusCode::kOk) return static_cast<int32_t>(pst);
    return static_cast<int32_t>(bitflow::verify_receipt(r));
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
  }
}

int32_t bf158_hw_caps_json(bf158_handle_t* handle, char* out_json,
                           size_t out_cap) {
  try {
    auto caps = bitflow::detect_hardware_caps();
    if (handle) {
      caps.metal_available = handle->model.metal_available();
      caps.metal_device = handle->model.metal_device();
    }
    std::ostringstream oss;
    oss << "{\"arch\":\"" << caps.arch
        << "\",\"neon_enabled\":" << (caps.neon_enabled ? "true" : "false")
        << ",\"crc32_hw_enabled\":" << (caps.crc32_hw_enabled ? "true" : "false")
        << ",\"metal_available\":" << (caps.metal_available ? "true" : "false")
        << ",\"metal_device\":\"" << caps.metal_device
        << "\",\"cpu_threads\":" << caps.cpu_threads << "}";
    return copy_cstr(oss.str(), out_json, out_cap);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_model_hash_hex(bf158_handle_t* handle, char* out_hex,
                             size_t out_cap) {
  try {
    if (!handle) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    const auto d = bitflow::compute_model_hash(handle->model);
    return copy_cstr(bitflow::Sha256::to_hex(d), out_hex, out_cap);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

}  // extern "C"
