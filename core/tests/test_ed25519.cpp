#include "bitflow/attestation.hpp"
#include "bitflow/ed25519.hpp"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/sha512.hpp"
#include "bitflow/test_harness.hpp"

#include <cstring>
#include <string>
#include <vector>

BF_TEST(sha512_nist_fips_180_4_vectors) {
  const auto d_empty = bitflow::Sha512::hash(nullptr, 0);
  BF_CHECK_EQ(
      bitflow::Sha512::to_hex(d_empty),
      std::string("cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
                  "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"));

  const char* abc = "abc";
  const auto d_abc =
      bitflow::Sha512::hash(reinterpret_cast<const uint8_t*>(abc), 3);
  BF_CHECK_EQ(
      bitflow::Sha512::to_hex(d_abc),
      std::string("ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
                  "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"));
}

BF_TEST(ed25519_rfc8032_section_7_1_vectors) {
  struct Vec {
    const char* seed_hex;
    const char* pub_hex;
    const char* msg_hex;
    const char* sig_hex;
  };
  // Official RFC 8032 Section 7.1 TEST 1, TEST 2, TEST 3.
  const Vec vecs[] = {
      {"9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
       "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
       "",
       "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
       "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"},
      {"4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
       "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
       "72",
       "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
       "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"},
      {"c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
       "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
       "af82",
       "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
       "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"},
  };
  for (const auto& v : vecs) {
    uint8_t seed[32], exp_pub[32], pub[32], priv[64], exp_sig[64], sig[64];
    BF_CHECK(bitflow::hex_to_bytes(v.seed_hex, seed, 32));
    BF_CHECK(bitflow::hex_to_bytes(v.pub_hex, exp_pub, 32));
    BF_CHECK(bitflow::hex_to_bytes(v.sig_hex, exp_sig, 64));
    std::vector<uint8_t> msg(std::strlen(v.msg_hex) / 2u);
    if (!msg.empty()) BF_CHECK(bitflow::hex_to_bytes(v.msg_hex, msg.data(), msg.size()));
    bitflow::ed25519_keypair_from_seed(seed, pub, priv);
    BF_CHECK_EQ(bitflow::ct_memcmp(pub, exp_pub, 32), 0);
    bitflow::ed25519_sign(msg.data(), msg.size(), seed, pub, sig);
    BF_CHECK_EQ(bitflow::ct_memcmp(sig, exp_sig, 64), 0);
    BF_CHECK(bitflow::ed25519_verify(msg.data(), msg.size(), pub, sig));
  }
}

BF_TEST(ed25519_500_tamper_trials_and_certificate_roundtrip) {
  uint8_t seed[32], pub[32], priv[64];
  for (std::size_t i = 0; i < 32; ++i) seed[i] = static_cast<uint8_t>(i * 7u + 3u);
  bitflow::ed25519_keypair_from_seed(seed, pub, priv);

  bitflow::MerkleReceipt mr;
  mr.model_hash = bitflow::Sha256::hash("model");
  mr.input_tokens_hash = bitflow::Sha256::hash("prompt");
  mr.layer_hashes.push_back(bitflow::Sha256::hash("layer0"));
  mr.output_logits_hash = bitflow::Sha256::hash("logits");
  mr.merkle_root = bitflow::compute_merkle_root(
      {mr.model_hash, mr.input_tokens_hash, mr.layer_hashes[0], mr.output_logits_hash});

  const auto cert = bitflow::sign_certificate(
      mr, mr.input_tokens_hash, mr.output_logits_hash,
      bitflow::Sha256::hash("hw"), 1700000000ULL, seed, pub);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::verify_certificate(cert, pub)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  const std::string json = cert.to_json();
  bitflow::InferenceCertificate parsed;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::parse_certificate_json(json, parsed)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::verify_certificate(parsed, pub)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // 500 single-bit tamper trials across signature, pubkey, and Merkle root.
  const std::string payload = cert.canonical_payload();
  uint8_t base_sig[64];
  BF_CHECK(bitflow::hex_to_bytes(cert.signature_hex, base_sig, 64));
  int rejected = 0;
  for (int t = 0; t < 500; ++t) {
    if (t < 256) {
      uint8_t s[64];
      std::memcpy(s, base_sig, 64);
      s[t / 8] ^= static_cast<uint8_t>(1u << (t % 8));
      if (!bitflow::ed25519_verify(reinterpret_cast<const uint8_t*>(payload.data()),
                                   payload.size(), pub, s)) ++rejected;
    } else if (t < 400) {
      uint8_t p[32];
      std::memcpy(p, pub, 32);
      const int bit = t - 256;
      p[bit / 8] ^= static_cast<uint8_t>(1u << (bit % 8));
      if (!bitflow::ed25519_verify(reinterpret_cast<const uint8_t*>(payload.data()),
                                   payload.size(), p, base_sig)) ++rejected;
    } else {
      auto bad = cert;
      bad.receipt.merkle_root[(t - 400) % 32] ^= 0x01u;
      if (bitflow::verify_certificate(bad, pub) != bitflow::StatusCode::kOk) ++rejected;
    }
  }
  BF_CHECK_EQ(rejected, 500);
}
