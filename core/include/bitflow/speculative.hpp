#pragma once

#include "bitflow/status.hpp"
#include "bitflow/transformer.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

struct SpeculativeStats {
  std::size_t draft_tokens_proposed = 0;
  std::size_t draft_tokens_accepted = 0;
  std::size_t target_forwards = 0;
  std::size_t baseline_forwards = 0;
  double acceptance_rate = 0.0;
};

// Exact lossless early-exit speculative self-verification decoder.
// Drafts tokens using draft_layers < n_layers and verifies every token
// against full target logits, rolling back the paged KV-cache on mismatch.
// Guarantees 100% token-for-token identity with greedy target decode.
StatusCode speculative_generate(const TernaryTransformer& model,
                                const std::vector<uint32_t>& prompt,
                                std::size_t max_new_tokens,
                                std::size_t draft_layers,
                                std::size_t gamma,
                                BackendKind backend,
                                std::vector<uint32_t>& out_tokens,
                                SpeculativeStats* stats = nullptr);

}  // namespace bitflow
