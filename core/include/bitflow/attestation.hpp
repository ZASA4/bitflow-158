#pragma once

#include "bitflow/merkle_receipt.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/status.hpp"

#include <cstdint>
#include <string>

namespace bitflow {

// Non-repudiable Ed25519-signed inference attestation certificate.
struct InferenceCertificate {
  MerkleReceipt receipt;
  Sha256Digest model_sha256{};
  Sha256Digest prompt_sha256{};
  Sha256Digest output_sha256{};
  Sha256Digest hardware_caps_hash{};
  uint64_t timestamp_unix_s = 0;
  std::string pubkey_hex;
  std::string signature_hex;

  std::string canonical_payload() const;
  std::string to_json() const;
};

InferenceCertificate sign_certificate(
    const MerkleReceipt& receipt, const Sha256Digest& prompt_sha256,
    const Sha256Digest& output_sha256, const Sha256Digest& hw_caps_hash,
    uint64_t timestamp_unix_s, const uint8_t seed[32],
    const uint8_t pubkey[32]);

StatusCode verify_certificate(const InferenceCertificate& cert,
                              const uint8_t pubkey[32]) noexcept;

StatusCode parse_certificate_json(const std::string& json,
                                  InferenceCertificate& out);

}  // namespace bitflow
