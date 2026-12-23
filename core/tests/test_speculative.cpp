#include "bitflow/speculative.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/transformer.hpp"

#include <vector>

BF_TEST(speculative_exact_match_with_autoregressive) {
  bitflow::ModelConfig cfg;
  cfg.vocab_size = 32;
  cfg.dim = 16;
  cfg.hidden_dim = 32;
  cfg.n_layers = 3;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.max_seq_len = 64;

  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(cfg, 0x59EC158u, model);

  const std::vector<uint32_t> prompt = {1, 4, 9, 16};
  std::vector<uint32_t> ref_tokens;
  BF_CHECK_EQ(static_cast<uint32_t>(model.generate(
                  prompt, 12, bitflow::BackendKind::kNeon, 0, true, ref_tokens)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  std::vector<uint32_t> spec_tokens;
  bitflow::SpeculativeStats stats;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::speculative_generate(
                  model, prompt, 12, 1, 3, bitflow::BackendKind::kNeon,
                  spec_tokens, &stats)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(spec_tokens == ref_tokens);
  BF_CHECK(stats.draft_tokens_proposed > 0u);
}

BF_TEST(speculative_self_draft_full_acceptance) {
  bitflow::ModelConfig cfg;
  cfg.vocab_size = 24;
  cfg.dim = 16;
  cfg.hidden_dim = 32;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.max_seq_len = 64;

  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(cfg, 0x59EC222u, model);

  const std::vector<uint32_t> prompt = {2, 3, 5};
  std::vector<uint32_t> ref_tokens, spec_tokens;
  bitflow::SpeculativeStats stats;
  model.generate(prompt, 10, bitflow::BackendKind::kScalar, 0, true, ref_tokens);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::speculative_generate(
                  model, prompt, 10, cfg.n_layers, 3,
                  bitflow::BackendKind::kScalar, spec_tokens, &stats)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(spec_tokens == ref_tokens);
  BF_CHECK_EQ(stats.draft_tokens_accepted, stats.draft_tokens_proposed);
}
