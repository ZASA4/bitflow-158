#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bitflow {

inline constexpr std::size_t kKvPageSize = 16;

struct KvPageQ8 {
  std::size_t kv_dim = 0;
  // Packed Q8 keys/values for kKvPageSize tokens + per-token Q16.16 scales.
  std::vector<int8_t> k_data;
  std::vector<int8_t> v_data;
  std::vector<int32_t> k_scale;
  std::vector<int32_t> v_scale;
  uint32_t ref_count = 1;
};

struct KvCacheStats {
  std::size_t active_sequences = 0;
  std::size_t allocated_pages = 0;
  std::size_t cow_copies = 0;
  std::size_t fork_count = 0;
  std::size_t zero_copy_bytes_copied = 0;
};

// Thread-safe paged GQA KV-cache with O(1) zero-copy prefix forking,
// copy-on-write on mutation, and exact truncate rollback.
class PagedKvCache {
 public:
  PagedKvCache(std::size_t n_layers, std::size_t n_kv_heads,
               std::size_t head_dim);

  StatusCode create_sequence(uint64_t seq_id);
  StatusCode fork_sequence(uint64_t src_seq_id, uint64_t dst_seq_id);
  StatusCode destroy_sequence(uint64_t seq_id);
  StatusCode truncate_sequence(uint64_t seq_id, std::size_t new_len);

  StatusCode append_kv(uint64_t seq_id, std::size_t layer,
                       const int32_t* k_q16, const int32_t* v_q16);
  StatusCode append_kv_at(uint64_t seq_id, std::size_t layer, std::size_t pos,
                          const int32_t* k_q16, const int32_t* v_q16);
  StatusCode read_kv(uint64_t seq_id, std::size_t layer, std::size_t pos,
                     int32_t* k_q16, int32_t* v_q16) const;

  // Zero-copy shared prefix integration with RadixKvCache.
  StatusCode extract_page_group(
      uint64_t seq_id, std::size_t page_idx,
      std::vector<std::shared_ptr<KvPageQ8>>& out_layers) const;
  StatusCode attach_shared_prefix_pages(
      uint64_t seq_id,
      const std::vector<std::vector<std::shared_ptr<KvPageQ8>>>& page_groups);

  std::size_t seq_length(uint64_t seq_id) const;
  std::size_t kv_dim() const noexcept { return kv_dim_; }
  KvCacheStats stats() const;

 private:
  struct SeqState {
    std::size_t len = 0;
    // [layer][logical_page_idx] -> physical shared page pointer.
    std::vector<std::vector<std::shared_ptr<KvPageQ8>>> layers;
  };

  std::shared_ptr<KvPageQ8> make_page() const;
  std::shared_ptr<KvPageQ8> clone_page(const KvPageQ8& src) const;
  void release_page(std::shared_ptr<KvPageQ8>& page);

  std::size_t n_layers_;
  std::size_t kv_dim_;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, SeqState> seqs_;
  std::size_t allocated_pages_ = 0;
  std::size_t cow_copies_ = 0;
  std::size_t fork_count_ = 0;
  std::size_t zero_copy_bytes_copied_ = 0;
};

}  // namespace bitflow
