#include "bitflow/test_harness.hpp"
#include "bitflow/transformer.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

BF_TEST(transformer_all_backends_bit_exact_and_mmap_roundtrip) {
  bitflow::ModelConfig cfg;
  cfg.vocab_size = 32;
  cfg.dim = 16;
  cfg.hidden_dim = 32;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.max_seq_len = 64;

  bitflow::TernaryTransformer model;
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::TernaryTransformer::create_synthetic(cfg, 0x158BEEFu, model)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  const std::vector<uint32_t> prompt = {1, 5, 12, 3};
  std::vector<uint32_t> ref_tokens;
  std::vector<int32_t> ref_logits;
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(
                  prompt, 8, bitflow::BackendKind::kScalar, 42, true,
                  ref_tokens, &ref_logits)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(ref_tokens.size(), 8u);

  const std::array<bitflow::BackendKind, 6> backends = {
      bitflow::BackendKind::kNeon,
      bitflow::BackendKind::kMultiThread,
      bitflow::BackendKind::kMetal,
      bitflow::BackendKind::kNeonI2sSdot,
      bitflow::BackendKind::kMetalGraph,
      bitflow::BackendKind::kAuto,
  };
  for (auto b : backends) {
    std::vector<uint32_t> tok;
    std::vector<int32_t> logits;
    BF_CHECK_EQ(static_cast<uint32_t>(
                    model.generate(prompt, 8, b, 42, true, tok, &logits)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK(tok == ref_tokens);
    BF_CHECK_EQ(std::memcmp(ref_logits.data(), logits.data(),
                            ref_logits.size() * sizeof(int32_t)),
                0);
  }

  // Radix prefix hit inside generate() must match uncached generation bit-for-bit.
  bitflow::RadixKvCache radix(16);
  std::vector<uint32_t> long_prompt(24);
  for (std::size_t i = 0; i < 24; ++i) long_prompt[i] = static_cast<uint32_t>((i * 3u + 1u) % cfg.vocab_size);
  std::vector<uint32_t> r_ref, r_hit;
  std::vector<int32_t> l_ref, l_hit;
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(long_prompt, 6, bitflow::BackendKind::kScalar, 7, true, r_ref, &l_ref)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(long_prompt, 6, bitflow::BackendKind::kNeonI2sSdot, 7, true, r_hit, &l_hit, nullptr, &radix)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(long_prompt, 6, bitflow::BackendKind::kMetalGraph, 7, true, r_hit, &l_hit, nullptr, &radix)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(r_hit == r_ref);
  BF_CHECK_EQ(std::memcmp(l_ref.data(), l_hit.data(), l_ref.size() * sizeof(int32_t)), 0);
  BF_CHECK(radix.stats().hits >= 1u);

  // Batched forward pass must match sequential forward_token bit-for-bit.
  bitflow::PagedKvCache kv_seq(cfg.n_layers, cfg.n_kv_heads, cfg.dim / cfg.n_heads);
  bitflow::PagedKvCache kv_bat(cfg.n_layers, cfg.n_kv_heads, cfg.dim / cfg.n_heads);
  kv_seq.create_sequence(1);
  kv_bat.create_sequence(2);
  std::vector<int32_t> seq_all(prompt.size() * cfg.vocab_size, 0);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    std::vector<int32_t> l;
    BF_CHECK_EQ(static_cast<uint32_t>(model.forward_token(
                    prompt[i], static_cast<uint32_t>(i), 1, kv_seq,
                    bitflow::BackendKind::kScalar, cfg.n_layers, l)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    std::memcpy(seq_all.data() + i * cfg.vocab_size, l.data(),
                cfg.vocab_size * sizeof(int32_t));
  }
  std::vector<int32_t> bat_all;
  BF_CHECK_EQ(static_cast<uint32_t>(model.forward_batch(
                  prompt.data(), prompt.size(), 0, 2, kv_bat,
                  bitflow::BackendKind::kMultiThread, cfg.n_layers, bat_all)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(seq_all.data(), bat_all.data(),
                          seq_all.size() * sizeof(int32_t)),
              0);

  // Save to .bf158, mmap reload, verify identical output.
  const std::string path = "/tmp/bf158_transformer_test.bf158";
  BF_CHECK_EQ(static_cast<uint32_t>(model.save_bf158(path)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  bitflow::TernaryTransformer reloaded;
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::TernaryTransformer::load_bf158(path, reloaded)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  std::vector<uint32_t> rel_tok;
  std::vector<int32_t> rel_logits;
  BF_CHECK_EQ(static_cast<uint32_t>(reloaded.generate(
                  prompt, 8, bitflow::BackendKind::kNeon, 42, true, rel_tok,
                  &rel_logits)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(rel_tok == ref_tokens);
  BF_CHECK_EQ(std::memcmp(ref_logits.data(), rel_logits.data(),
                          ref_logits.size() * sizeof(int32_t)),
              0);
  std::remove(path.c_str());
}
