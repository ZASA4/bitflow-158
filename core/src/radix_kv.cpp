#include "bitflow/radix_kv.hpp"

#include <algorithm>
#include <cstring>

namespace bitflow {

namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

bool tokens_equal(const std::array<uint32_t, kKvPageSize>& a,
                  const uint32_t* b) noexcept {
  return std::memcmp(a.data(), b, kKvPageSize * sizeof(uint32_t)) == 0;
}

}  // namespace

RadixKvCache::RadixKvCache(std::size_t max_page_groups)
    : max_page_groups_(std::max<std::size_t>(1u, max_page_groups)) {}

uint64_t RadixKvCache::hash_page(uint64_t parent_hash,
                                 const uint32_t* tokens) noexcept {
  uint64_t h = splitmix64(parent_hash ^ 0xBF158C4C1E7ULL);
  for (std::size_t i = 0; i < kKvPageSize; ++i) {
    h = splitmix64(h ^ (static_cast<uint64_t>(tokens[i]) + (i << 32)));
  }
  return h == 0 ? 1u : h;
}

void RadixKvCache::touch_lru(Node& node) {
  lru_.splice(lru_.begin(), lru_, node.lru_it);
}

bool RadixKvCache::evict_one_leaf() {
  for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
    auto nit = nodes_.find(*it);
    if (nit == nodes_.end()) continue;
    Node& cand = nit->second;
    if (cand.pin_count > 0 || !cand.children.empty()) continue;
    const uint64_t victim_hash = cand.hash;
    const uint64_t parent_hash = cand.parent_hash;
    if (parent_hash == 0) {
      root_children_.erase(victim_hash);
    } else {
      auto pit = nodes_.find(parent_hash);
      if (pit != nodes_.end()) pit->second.children.erase(victim_hash);
    }
    lru_.erase(cand.lru_it);
    nodes_.erase(nit);
    ++evictions_;
    return true;
  }
  return false;
}

void RadixKvCache::match_prefix(const std::vector<uint32_t>& tokens,
                                RadixMatch& out) {
  out = RadixMatch{};
  const std::size_t n_blocks = tokens.size() / kKvPageSize;
  if (n_blocks == 0) return;

  std::lock_guard<std::mutex> lk(mu_);
  uint64_t parent = 0;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const uint32_t* blk = tokens.data() + b * kKvPageSize;
    const uint64_t h = hash_page(parent, blk);
    const auto& child_map = (parent == 0) ? root_children_ : nodes_.at(parent).children;
    auto cit = child_map.find(h);
    if (cit == child_map.end()) break;
    auto nit = nodes_.find(cit->second);
    if (nit == nodes_.end() || !tokens_equal(nit->second.tokens, blk)) break;
    Node& node = nit->second;
    ++node.pin_count;
    touch_lru(node);
    out.node_hashes.push_back(node.hash);
    out.page_groups.push_back(node.pages);
    parent = node.hash;
  }
  out.matched_tokens = out.page_groups.size() * kKvPageSize;
  if (out.matched_tokens > 0) {
    ++hits_;
  } else {
    ++misses_;
  }
}

void RadixKvCache::release_match(const RadixMatch& match) {
  if (match.node_hashes.empty()) return;
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = match.node_hashes.rbegin(); it != match.node_hashes.rend(); ++it) {
    auto nit = nodes_.find(*it);
    if (nit != nodes_.end()) {
      if (nit->second.pin_count > 0) --nit->second.pin_count;
      touch_lru(nit->second);
    }
  }
}

std::size_t RadixKvCache::insert_prefix(
    const std::vector<uint32_t>& tokens,
    const std::vector<std::vector<std::shared_ptr<KvPageQ8>>>& page_groups) {
  const std::size_t n_blocks =
      std::min(tokens.size() / kKvPageSize, page_groups.size());
  if (n_blocks == 0) return 0;

  std::lock_guard<std::mutex> lk(mu_);
  std::size_t inserted = 0;
  uint64_t parent = 0;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const uint32_t* blk = tokens.data() + b * kKvPageSize;
    const uint64_t h = hash_page(parent, blk);
    auto& child_map = (parent == 0) ? root_children_ : nodes_.at(parent).children;
    auto cit = child_map.find(h);
    if (cit != child_map.end()) {
      auto nit = nodes_.find(cit->second);
      if (nit == nodes_.end() || !tokens_equal(nit->second.tokens, blk)) break;
      touch_lru(nit->second);
      parent = nit->second.hash;
      continue;
    }
    if (nodes_.size() >= max_page_groups_ && !evict_one_leaf()) break;

    Node node;
    node.hash = h;
    node.parent_hash = parent;
    std::memcpy(node.tokens.data(), blk, kKvPageSize * sizeof(uint32_t));
    node.pages = page_groups[b];
    lru_.push_front(h);
    node.lru_it = lru_.begin();
    // Re-lookup parent map after possible eviction (only unpinned leaves evicted).
    if (parent == 0) {
      root_children_.emplace(h, h);
    } else {
      auto pit = nodes_.find(parent);
      if (pit == nodes_.end()) {
        lru_.pop_front();
        break;
      }
      pit->second.children.emplace(h, h);
    }
    nodes_.emplace(h, std::move(node));
    parent = h;
    ++inserted;
  }
  return inserted;
}

std::size_t RadixKvCache::cache_from_sequence(
    const PagedKvCache& kv, uint64_t seq_id,
    const std::vector<uint32_t>& tokens) {
  const std::size_t n_blocks =
      std::min(tokens.size() / kKvPageSize, kv.seq_length(seq_id) / kKvPageSize);
  if (n_blocks == 0) return 0;
  std::vector<std::vector<std::shared_ptr<KvPageQ8>>> groups;
  groups.reserve(n_blocks);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    std::vector<std::shared_ptr<KvPageQ8>> layers;
    if (kv.extract_page_group(seq_id, b, layers) != StatusCode::kOk) break;
    groups.push_back(std::move(layers));
  }
  return insert_prefix(tokens, groups);
}

RadixKvStats RadixKvCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::size_t pinned = 0;
  for (const auto& kv : nodes_) {
    if (kv.second.pin_count > 0) ++pinned;
  }
  return RadixKvStats{hits_, misses_, evictions_, nodes_.size(),
                      zero_copy_bytes_, pinned};
}

}  // namespace bitflow
