#pragma once

#include "bitflow/sha256.hpp"
#include "bitflow/status.hpp"
#include "bitflow/transformer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bitflow {

// Cryptographic Merkle commitment over a single deterministic inference run.
struct MerkleReceipt {
  Sha256Digest model_hash{};
  Sha256Digest input_tokens_hash{};
  std::vector<Sha256Digest> layer_hashes;
  Sha256Digest output_logits_hash{};
  Sha256Digest merkle_root{};

  std::string to_json() const;
};

Sha256Digest compute_model_hash(const TernaryTransformer& model);

Sha256Digest compute_merkle_root(const std::vector<Sha256Digest>& leaves);

MerkleReceipt build_receipt(const TernaryTransformer& model,
                            const std::vector<uint32_t>& input_tokens,
                            const ForwardTrace& trace,
                            const std::vector<int32_t>& output_logits);

StatusCode verify_receipt(const MerkleReceipt& receipt) noexcept;

// Serializes / parses compact JSON receipt for C ABI and HTTP verification.
StatusCode parse_receipt_json(const std::string& json, MerkleReceipt& out);

}  // namespace bitflow
