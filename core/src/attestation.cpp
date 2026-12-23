#include "bitflow/attestation.hpp"
#include "bitflow/ed25519.hpp"

#include <cctype>
#include <sstream>

namespace bitflow {

namespace {

std::string extract_str(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  std::size_t p = json.find(needle);
  if (p == std::string::npos) return "";
  p = json.find(':', p + needle.size());
  if (p == std::string::npos) return "";
  const std::size_t q1 = json.find('"', p + 1);
  if (q1 == std::string::npos) return "";
  const std::size_t q2 = json.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return json.substr(q1 + 1, q2 - q1 - 1);
}

bool extract_u64(const std::string& json, const std::string& key, uint64_t& out) {
  const std::string needle = "\"" + key + "\"";
  std::size_t p = json.find(needle);
  if (p == std::string::npos) return false;
  p = json.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
  if (p >= json.size() || !std::isdigit(static_cast<unsigned char>(json[p]))) return false;
  uint64_t val = 0;
  while (p < json.size() && std::isdigit(static_cast<unsigned char>(json[p]))) {
    const uint64_t d = static_cast<uint64_t>(json[p++] - '0');
    if (val > (UINT64_MAX - d) / 10u) return false;
    val = val * 10u + d;
  }
  out = val;
  return true;
}

}  // namespace

std::string InferenceCertificate::canonical_payload() const {
  std::ostringstream oss;
  oss << "BF158-CERT-V1|"
      << Sha256::to_hex(receipt.merkle_root) << "|"
      << Sha256::to_hex(model_sha256) << "|"
      << Sha256::to_hex(prompt_sha256) << "|"
      << Sha256::to_hex(output_sha256) << "|"
      << Sha256::to_hex(hardware_caps_hash) << "|"
      << timestamp_unix_s;
  return oss.str();
}

std::string InferenceCertificate::to_json() const {
  std::ostringstream oss;
  oss << "{\"version\":\"bf158-cert-v1\""
      << ",\"model_sha256\":\"" << Sha256::to_hex(model_sha256) << "\""
      << ",\"prompt_sha256\":\"" << Sha256::to_hex(prompt_sha256) << "\""
      << ",\"output_sha256\":\"" << Sha256::to_hex(output_sha256) << "\""
      << ",\"hardware_caps_hash\":\"" << Sha256::to_hex(hardware_caps_hash) << "\""
      << ",\"timestamp_unix_s\":" << timestamp_unix_s
      << ",\"pubkey_hex\":\"" << pubkey_hex << "\""
      << ",\"signature_hex\":\"" << signature_hex << "\""
      << ",\"merkle_receipt\":" << receipt.to_json() << "}";
  return oss.str();
}

InferenceCertificate sign_certificate(
    const MerkleReceipt& receipt, const Sha256Digest& prompt_sha256,
    const Sha256Digest& output_sha256, const Sha256Digest& hw_caps_hash,
    uint64_t timestamp_unix_s, const uint8_t seed[32],
    const uint8_t pubkey[32]) {
  InferenceCertificate cert;
  cert.receipt = receipt;
  cert.model_sha256 = receipt.model_hash;
  cert.prompt_sha256 = prompt_sha256;
  cert.output_sha256 = output_sha256;
  cert.hardware_caps_hash = hw_caps_hash;
  cert.timestamp_unix_s = timestamp_unix_s;
  cert.pubkey_hex = bytes_to_hex(pubkey, 32);
  const std::string payload = cert.canonical_payload();
  uint8_t sig[64];
  ed25519_sign(reinterpret_cast<const uint8_t*>(payload.data()), payload.size(),
               seed, pubkey, sig);
  cert.signature_hex = bytes_to_hex(sig, 64);
  return cert;
}

StatusCode verify_certificate(const InferenceCertificate& cert,
                              const uint8_t pubkey[32]) noexcept {
  if (!pubkey) return StatusCode::kInvalidArg;
  if (verify_receipt(cert.receipt) != StatusCode::kOk) {
    return StatusCode::kTamperDetected;
  }
  if (cert.model_sha256 != cert.receipt.model_hash) {
    return StatusCode::kTamperDetected;
  }
  uint8_t cert_pub[32], sig[64];
  if (!hex_to_bytes(cert.pubkey_hex, cert_pub, 32) ||
      !hex_to_bytes(cert.signature_hex, sig, 64)) {
    return StatusCode::kInvalidArg;
  }
  if (ct_memcmp(cert_pub, pubkey, 32) != 0) {
    return StatusCode::kTamperDetected;
  }
  const std::string payload = cert.canonical_payload();
  return ed25519_verify(reinterpret_cast<const uint8_t*>(payload.data()),
                        payload.size(), pubkey, sig)
             ? StatusCode::kOk
             : StatusCode::kTamperDetected;
}

StatusCode parse_certificate_json(const std::string& json,
                                  InferenceCertificate& out) {
  const std::string ms = extract_str(json, "model_sha256");
  const std::string ps = extract_str(json, "prompt_sha256");
  const std::string os = extract_str(json, "output_sha256");
  const std::string hs = extract_str(json, "hardware_caps_hash");
  out.pubkey_hex = extract_str(json, "pubkey_hex");
  out.signature_hex = extract_str(json, "signature_hex");
  if (!Sha256::from_hex(ms, out.model_sha256) ||
      !Sha256::from_hex(ps, out.prompt_sha256) ||
      !Sha256::from_hex(os, out.output_sha256) ||
      !Sha256::from_hex(hs, out.hardware_caps_hash) ||
      !extract_u64(json, "timestamp_unix_s", out.timestamp_unix_s) ||
      out.pubkey_hex.size() != 64u || out.signature_hex.size() != 128u) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t rp = json.find("\"merkle_receipt\"");
  if (rp == std::string::npos) return StatusCode::kInvalidArg;
  const std::size_t brace = json.find('{', rp);
  if (brace == std::string::npos) return StatusCode::kInvalidArg;
  return parse_receipt_json(json.substr(brace), out.receipt);
}

}  // namespace bitflow
