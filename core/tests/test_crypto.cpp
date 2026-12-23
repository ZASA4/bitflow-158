#include "bitflow/merkle_receipt.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/transformer.hpp"

#include <random>
#include <string>
#include <vector>

BF_TEST(sha256_nist_official_vectors) {
  BF_CHECK_EQ(bitflow::Sha256::to_hex(bitflow::Sha256::hash("")),
              std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
  BF_CHECK_EQ(bitflow::Sha256::to_hex(bitflow::Sha256::hash("abc")),
              std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
  BF_CHECK_EQ(bitflow::Sha256::to_hex(bitflow::Sha256::hash(
                  "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
              std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
  // 1 MiB repeated 'a' (NIST FIPS 180-4 long message vector).
  const std::string million_a(1000000u, 'a');
  BF_CHECK_EQ(bitflow::Sha256::to_hex(bitflow::Sha256::hash(million_a)),
              std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
}

BF_TEST(merkle_receipt_200_single_bit_tamper_trials) {
  bitflow::ModelConfig cfg;
  cfg.vocab_size = 24;
  cfg.dim = 16;
  cfg.hidden_dim = 32;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(cfg, 0xC4970158u, model);

  const std::vector<uint32_t> prompt = {2, 7, 11};
  std::vector<uint32_t> tokens;
  std::vector<int32_t> logits;
  bitflow::ForwardTrace trace;
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(
                  prompt, 4, bitflow::BackendKind::kNeon, 99, true, tokens,
                  &logits, &trace)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  const auto receipt = bitflow::build_receipt(model, prompt, trace, logits);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::verify_receipt(receipt)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // JSON roundtrip check.
  bitflow::MerkleReceipt parsed;
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::parse_receipt_json(receipt.to_json(), parsed)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::verify_receipt(parsed)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // 500 single-bit tamper trials must achieve 100% detection.
  std::mt19937 rng(0xBADB175u);
  int detected = 0;
  for (int t = 0; t < 500; ++t) {
    auto mutant = receipt;
    const uint8_t bit = static_cast<uint8_t>(1u << (rng() % 8u));
    const std::size_t idx = rng() % 32u;
    switch (t % 5) {
      case 0: mutant.model_hash[idx] ^= bit; break;
      case 1: mutant.input_tokens_hash[idx] ^= bit; break;
      case 2: mutant.layer_hashes[t % mutant.layer_hashes.size()][idx] ^= bit; break;
      case 3: mutant.output_logits_hash[idx] ^= bit; break;
      case 4: mutant.merkle_root[idx] ^= bit; break;
    }
    if (bitflow::verify_receipt(mutant) == bitflow::StatusCode::kTamperDetected) {
      ++detected;
    }
  }
  BF_CHECK_EQ(detected, 500);
}
