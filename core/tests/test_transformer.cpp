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

  const std::array<bitflow::BackendKind, 3> backends = {
      bitflow::BackendKind::kNeon,
      bitflow::BackendKind::kMultiThread,
      bitflow::BackendKind::kMetal,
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
