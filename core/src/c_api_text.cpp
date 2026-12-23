#include "bitflow/c_api.h"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/speculative.hpp"
#include "bitflow/tokenizer.hpp"
#include "bitflow/transformer.hpp"

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

struct bf158_handle_view {
  bitflow::TernaryTransformer model;
};

namespace {

int32_t copy_cstr_text(const std::string& src, char* dst, size_t cap) noexcept {
  if (!dst || cap == 0) {
    return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
  }
  if (src.size() + 1 > cap) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
  }
  std::memcpy(dst, src.data(), src.size());
  dst[src.size()] = '\0';
  return static_cast<int32_t>(bitflow::StatusCode::kOk);
}

}  // namespace

extern "C" {

int32_t bf158_encode_text(const char* utf8_text, uint32_t* out_tokens,
                          size_t out_cap, size_t* out_len) {
  try {
    if (!utf8_text || !out_len) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    bitflow::ByteBpeTokenizer tok;
    const auto ids = tok.encode(std::string(utf8_text), false, false);
    *out_len = ids.size();
    if (out_tokens) {
      if (out_cap < ids.size()) {
        return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
      }
      if (!ids.empty()) {
        std::memcpy(out_tokens, ids.data(), ids.size() * sizeof(uint32_t));
      }
    }
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_decode_tokens(const uint32_t* tokens, size_t tokens_len,
                            char* out_utf8, size_t out_cap, size_t* out_len) {
  try {
    if (!out_len || (tokens_len > 0 && !tokens)) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    std::vector<uint32_t> ids;
    if (tokens_len > 0) ids.assign(tokens, tokens + tokens_len);
    bitflow::ByteBpeTokenizer tok;
    const std::string s = tok.decode(ids, true);
    *out_len = s.size();
    if (out_utf8) {
      if (out_cap < s.size() + 1) {
        return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
      }
      if (!s.empty()) std::memcpy(out_utf8, s.data(), s.size());
      out_utf8[s.size()] = '\0';
    }
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_generate_text(bf158_handle_t* handle, const char* prompt_utf8,
                            size_t max_new_tokens, uint32_t backend,
                            int32_t use_speculative, uint64_t seed,
                            uint32_t* out_tokens, size_t out_tokens_cap,
                            size_t* out_tokens_len, double* out_tok_per_sec,
                            char* receipt_json_out, size_t receipt_json_cap) {
  try {
    if (!handle || !prompt_utf8 || backend > 3u) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    auto* hv = reinterpret_cast<bf158_handle_view*>(handle);
    const uint32_t vocab = hv->model.config().vocab_size;
    bitflow::ByteBpeTokenizer tok;
    auto ids = tok.encode(std::string(prompt_utf8), false, false);
    if (ids.empty()) ids.push_back(1u);
    if (ids.size() > 64u) ids.resize(64u);
    for (auto& id : ids) id = (id % (vocab - 1u)) + 1u;

    std::vector<uint32_t> gen;
    std::vector<int32_t> logits;
    bitflow::ForwardTrace trace;
    const auto t0 = std::chrono::steady_clock::now();
    bitflow::StatusCode st = bitflow::StatusCode::kOk;
    if (use_speculative != 0) {
      st = bitflow::speculative_generate(
          hv->model, ids, max_new_tokens, 1, 5,
          static_cast<bitflow::BackendKind>(backend), gen, nullptr);
      if (st == bitflow::StatusCode::kOk && receipt_json_out && receipt_json_cap > 0) {
        bitflow::PagedKvCache kv(hv->model.config().n_layers,
                                 hv->model.config().n_kv_heads,
                                 hv->model.config().dim / hv->model.config().n_heads);
        kv.create_sequence(1);
        hv->model.forward_token(ids.back(), 0, 1, kv,
                                static_cast<bitflow::BackendKind>(backend),
                                hv->model.config().n_layers, logits, &trace);
      }
    } else {
      st = hv->model.generate(ids, max_new_tokens,
                              static_cast<bitflow::BackendKind>(backend), seed,
                              true, gen, &logits, &trace);
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    if (out_tok_per_sec) {
      *out_tok_per_sec = (secs > 0.0) ? (static_cast<double>(gen.size()) / secs) : 0.0;
    }
    if (max_new_tokens > 0 && (!out_tokens || out_tokens_cap < gen.size())) {
      return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
    }
    if (out_tokens && !gen.empty()) {
      std::memcpy(out_tokens, gen.data(), gen.size() * sizeof(uint32_t));
    }
    if (out_tokens_len) *out_tokens_len = gen.size();
    if (receipt_json_out && receipt_json_cap > 0) {
      const auto receipt = bitflow::build_receipt(hv->model, ids, trace, logits);
      return copy_cstr_text(receipt.to_json(), receipt_json_out, receipt_json_cap);
    }
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

}  // extern "C"
