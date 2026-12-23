#pragma once

#include "bitflow/kv_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bitflow {

struct RadixKvStats {
  std::size_t hits = 0;
  std::size_t misses = 0;
  std::size_t evictions = 0;
  std::size_t cached_page_groups = 0;
  std::size_t zero_copy_bytes = 0;
  std::size_t pinned_nodes = 0;
};

struct RadixMatch {
  std::size_t matched_tokens = 0;
  std::vector<uint64_t> node_hashes;
  // [page_group_idx][layer_idx] -> shared physical KvPageQ8 (0 bytes copied).
  std::vector<std::vector<std::shared_ptr<KvPageQ8>>> page_groups;
};

// Thread-safe block-granular Radix Prefix-Tree KV-Cache sitting atop Q8_0
// PagedKvCache pages with O(1) hash lookup, 0-byte sharing, and LRU leaf eviction.
class RadixKvCache {
 public:
  explicit RadixKvCache(std::size_t max_page_groups = 256);

  // Computes chained deterministic 64-bit page hash for kKvPageSize tokens.
  static uint64_t hash_page(uint64_t parent_hash,
                            const uint32_t* tokens) noexcept;

  // Matches longest cached prefix of full kKvPageSize blocks and pins them.
  void match_prefix(const std::vector<uint32_t>& tokens, RadixMatch& out);

  // Releases pins held by a previous match_prefix call.
  void release_match(const RadixMatch& match);

  // Inserts full kKvPageSize page groups into the radix tree under budget.
  std::size_t insert_prefix(
      const std::vector<uint32_t>& tokens,
      const std::vector<std::vector<std::shared_ptr<KvPageQ8>>>& page_groups);

  // Extracts completed full prefix pages from a PagedKvCache sequence and inserts.
  std::size_t cache_from_sequence(const PagedKvCache& kv, uint64_t seq_id,
                                  const std::vector<uint32_t>& tokens);

  RadixKvStats stats() const;
  std::size_t capacity() const noexcept { return max_page_groups_; }

 private:
  struct Node {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    std::array<uint32_t, kKvPageSize> tokens{};
    std::vector<std::shared_ptr<KvPageQ8>> pages;
    uint32_t pin_count = 0;
    std::unordered_map<uint64_t, uint64_t> children;
    std::list<uint64_t>::iterator lru_it;
  };

  void touch_lru(Node& node);
  bool evict_one_leaf();

  std::size_t max_page_groups_;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, uint64_t> root_children_;
  std::unordered_map<uint64_t, Node> nodes_;
  // Front = most recently used, Back = least recently used.
  std::list<uint64_t> lru_;
  std::size_t hits_ = 0;
  std::size_t misses_ = 0;
  std::size_t evictions_ = 0;
  std::size_t zero_copy_bytes_ = 0;
};

}  // namespace bitflow
