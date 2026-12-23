#include "bitflow/attestation.hpp"
#include "bitflow/c_api.h"
#include "bitflow/ed25519.hpp"
#include "bitflow/gguf_import.hpp"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/scheduler.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/tokenizer.hpp"
#include "bitflow/transformer.hpp"
#include "bitflow/types.hpp"

#include <chrono>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

struct bf158_handle_p4 {
  bitflow::TernaryTransformer model;
};

namespace {

int32_t copy_cstr_p4(const std::string& src, char* dst, size_t cap) noexcept {
  if (!dst || cap == 0) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
  if (src.size() + 1 > cap) return static_cast<int32_t>(bitflow::StatusCode::kOutOfRange);
  std::memcpy(dst, src.data(), src.size());
  dst[src.size()] = '\0';
  return static_cast<int32_t>(bitflow::StatusCode::kOk);
}

void derive_handle_keypair(const bitflow::TernaryTransformer& model,
                           uint8_t seed[32], uint8_t pub[32],
                           uint8_t priv[64]) {
  const auto mh = bitflow::compute_model_hash(model);
  std::memcpy(seed, mh.data(), 32);
  bitflow::ed25519_keypair_from_seed(seed, pub, priv);
}

uint64_t now_unix_s() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

}  // namespace

extern "C" {

int32_t bf158_convert_gguf(const char* in_path, const char* out_path,
                           uint64_t* out_tensors, uint64_t* out_bytes_written) {
  try {
    if (!in_path || !out_path) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    bitflow::GgufImportStats stats;
    const auto st = bitflow::convert_gguf_to_bf158(in_path, out_path, &stats);
    if (st != bitflow::StatusCode::kOk) return static_cast<int32_t>(st);
    if (out_tensors) *out_tensors = static_cast<uint64_t>(stats.tensors_converted);
    if (out_bytes_written) *out_bytes_written = static_cast<uint64_t>(stats.bytes_written);
    return static_cast<int32_t>(bitflow::StatusCode::kOk);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kIoError);
  }
}

int32_t bf158_attestation_pubkey_hex(bf158_handle_t* handle, char* out_hex,
                                     size_t out_cap) {
  try {
    if (!handle) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    auto* hp = reinterpret_cast<bf158_handle_p4*>(handle);
    uint8_t seed[32], pub[32], priv[64];
    derive_handle_keypair(hp->model, seed, pub, priv);
    return copy_cstr_p4(bitflow::bytes_to_hex(pub, 32), out_hex, out_cap);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_sign_receipt(bf158_handle_t* handle, const char* receipt_json,
                           char* out_cert_json, size_t out_cap) {
  try {
    if (!handle || !receipt_json || !out_cert_json || out_cap == 0) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    auto* hp = reinterpret_cast<bf158_handle_p4*>(handle);
    bitflow::MerkleReceipt mr;
    if (const auto pst = bitflow::parse_receipt_json(receipt_json, mr);
        pst != bitflow::StatusCode::kOk) {
      return static_cast<int32_t>(pst);
    }
    uint8_t seed[32], pub[32], priv[64];
    derive_handle_keypair(hp->model, seed, pub, priv);
    const auto caps = bitflow::detect_hardware_caps();
    const auto hw_hash = bitflow::Sha256::hash(
        caps.arch + ":" + hp->model.metal_device() + ":" +
        std::to_string(caps.cpu_threads));
    const auto cert = bitflow::sign_certificate(
        mr, mr.input_tokens_hash, mr.output_logits_hash, hw_hash, now_unix_s(),
        seed, pub);
    return copy_cstr_p4(cert.to_json(), out_cert_json, out_cap);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

int32_t bf158_verify_attestation(const char* cert_json, const char* pubkey_hex) {
  try {
    if (!cert_json || !pubkey_hex) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    uint8_t pub[32];
    if (!bitflow::hex_to_bytes(std::string(pubkey_hex), pub, 32)) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    bitflow::InferenceCertificate cert;
    if (const auto pst = bitflow::parse_certificate_json(cert_json, cert);
        pst != bitflow::StatusCode::kOk) {
      return static_cast<int32_t>(pst);
    }
    return static_cast<int32_t>(bitflow::verify_certificate(cert, pub));
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
  }
}

int32_t bf158_batch_generate(bf158_handle_t* handle,
                             const char* const* prompts_utf8,
                             size_t num_prompts, size_t max_new_tokens,
                             uint32_t backend, uint64_t seed,
                             char* out_json, size_t out_cap) {
  try {
    if (!handle || !prompts_utf8 || num_prompts == 0 || backend > 6u ||
        !out_json || out_cap == 0) {
      return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
    }
    auto* hp = reinterpret_cast<bf158_handle_p4*>(handle);
    const uint32_t vocab = hp->model.config().vocab_size;
    bitflow::ByteBpeTokenizer tok;
    bitflow::ContinuousBatchScheduler sched(hp->model, 16, 128);
    for (size_t i = 0; i < num_prompts; ++i) {
      if (!prompts_utf8[i]) return static_cast<int32_t>(bitflow::StatusCode::kInvalidArg);
      auto ids = tok.encode(std::string(prompts_utf8[i]), false, false);
      if (ids.empty()) ids.push_back(1u);
      if (ids.size() > 64u) ids.resize(64u);
      for (auto& id : ids) id = (id % (vocab - 1u)) + 1u;
      bitflow::ScheduledRequest sr;
      sr.request_id = static_cast<uint64_t>(i);
      sr.prompt = std::move(ids);
      sr.max_new_tokens = max_new_tokens;
      sr.seed = seed + static_cast<uint64_t>(i);
      sr.greedy = true;
      sr.backend = static_cast<bitflow::BackendKind>(backend);
      sched.submit(std::move(sr));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto results = sched.run_until_empty();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto st = sched.stats();
    const double tok_s = (secs > 0.0) ? (static_cast<double>(st.total_tokens_generated) / secs) : 0.0;

    std::ostringstream oss;
    oss << "{\"pubkey_hex\":\"" << sched.pubkey_hex()
        << "\",\"peak_batch_size\":" << st.peak_batch_size
        << ",\"tokens_per_sec\":" << tok_s
        << ",\"radix_hits\":" << st.radix.hits
        << ",\"radix_misses\":" << st.radix.misses
        << ",\"results\":[";
    for (size_t i = 0; i < results.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"request_id\":" << results[i].request_id
          << ",\"status\":" << static_cast<int32_t>(results[i].status)
          << ",\"prefix_cached_tokens\":" << results[i].prefix_cached_tokens
          << ",\"tokens\":[";
      for (size_t k = 0; k < results[i].tokens.size(); ++k) {
        if (k > 0) oss << ",";
        oss << results[i].tokens[k];
      }
      oss << "],\"attestation\":" << results[i].certificate.to_json() << "}";
    }
    oss << "]}";
    return copy_cstr_p4(oss.str(), out_json, out_cap);
  } catch (...) {
    return static_cast<int32_t>(bitflow::StatusCode::kOutOfMemory);
  }
}

}  // extern "C"
