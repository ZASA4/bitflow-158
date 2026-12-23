#include "bitflow/kv_cache.hpp"
#include "bitflow/superaccum.hpp"

#include <cstring>

namespace bitflow {

PagedKvCache::PagedKvCache(std::size_t n_layers, std::size_t n_kv_heads,
                           std::size_t head_dim)
    : n_layers_(n_layers), kv_dim_(n_kv_heads * head_dim) {}

std::shared_ptr<KvPageQ8> PagedKvCache::make_page() const {
  auto p = std::make_shared<KvPageQ8>();
  p->kv_dim = kv_dim_;
  p->k_data.assign(kKvPageSize * kv_dim_, 0);
  p->v_data.assign(kKvPageSize * kv_dim_, 0);
  p->k_scale.assign(kKvPageSize, 0);
  p->v_scale.assign(kKvPageSize, 0);
  p->ref_count = 1;
  return p;
}

std::shared_ptr<KvPageQ8> PagedKvCache::clone_page(const KvPageQ8& src) const {
  auto p = std::make_shared<KvPageQ8>();
  p->kv_dim = src.kv_dim;
  p->k_data = src.k_data;
  p->v_data = src.v_data;
  p->k_scale = src.k_scale;
  p->v_scale = src.v_scale;
  p->ref_count = 1;
  return p;
}

void PagedKvCache::release_page(std::shared_ptr<KvPageQ8>& page) {
  if (!page) return;
  if (page->ref_count > 1) {
    --page->ref_count;
  } else {
    if (allocated_pages_ > 0) --allocated_pages_;
  }
  page.reset();
}

StatusCode PagedKvCache::create_sequence(uint64_t seq_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (seqs_.find(seq_id) != seqs_.end()) {
    return StatusCode::kInvalidArg;
  }
  SeqState st;
  st.len = 0;
  st.layers.resize(n_layers_);
  seqs_.emplace(seq_id, std::move(st));
  return StatusCode::kOk;
}

StatusCode PagedKvCache::fork_sequence(uint64_t src_seq_id,
                                       uint64_t dst_seq_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(src_seq_id);
  if (it == seqs_.end() || seqs_.find(dst_seq_id) != seqs_.end()) {
    return StatusCode::kInvalidArg;
  }
  // O(1) per-page refcount bump: zero KV payload bytes copied.
  SeqState dst;
  dst.len = it->second.len;
  dst.layers = it->second.layers;
  for (auto& layer_pages : dst.layers) {
    for (auto& pg : layer_pages) {
      if (pg) ++pg->ref_count;
    }
  }
  seqs_.emplace(dst_seq_id, std::move(dst));
  ++fork_count_;
  return StatusCode::kOk;
}

StatusCode PagedKvCache::destroy_sequence(uint64_t seq_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    return StatusCode::kOutOfRange;
  }
  for (auto& layer_pages : it->second.layers) {
    for (auto& pg : layer_pages) {
      release_page(pg);
    }
  }
  seqs_.erase(it);
  return StatusCode::kOk;
}

StatusCode PagedKvCache::truncate_sequence(uint64_t seq_id,
                                           std::size_t new_len) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    return StatusCode::kOutOfRange;
  }
  if (new_len >= it->second.len) {
    return StatusCode::kOk;
  }
  it->second.len = new_len;
  const std::size_t keep_pages =
      (new_len + kKvPageSize - 1u) / kKvPageSize;
  for (auto& layer_pages : it->second.layers) {
    while (layer_pages.size() > keep_pages) {
      release_page(layer_pages.back());
      layer_pages.pop_back();
    }
  }
  return StatusCode::kOk;
}

StatusCode PagedKvCache::append_kv(uint64_t seq_id, std::size_t layer,
                                   const int32_t* k_q16, const int32_t* v_q16) {
  if (!k_q16 || !v_q16) return StatusCode::kInvalidArg;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end() || layer >= n_layers_) return StatusCode::kOutOfRange;
  auto& layer_pages = it->second.layers[layer];
  const std::size_t pos = it->second.len;
  const std::size_t page_idx = pos / kKvPageSize;
  const std::size_t slot = pos % kKvPageSize;

  while (layer_pages.size() <= page_idx) {
    layer_pages.push_back(make_page());
    ++allocated_pages_;
  }
  if (layer_pages[page_idx]->ref_count > 1 || layer_pages[page_idx].use_count() > 1) {
    auto cloned = clone_page(*layer_pages[page_idx]);
    if (layer_pages[page_idx]->ref_count > 1) --layer_pages[page_idx]->ref_count;
    layer_pages[page_idx] = std::move(cloned);
    ++allocated_pages_;
    ++cow_copies_;
  }

  auto& page = *layer_pages[page_idx];
  StatusCode st = quantize_q16_to_i8(
      k_q16, kv_dim_, page.k_data.data() + slot * kv_dim_, page.k_scale[slot]);
  if (st != StatusCode::kOk) return st;
  st = quantize_q16_to_i8(
      v_q16, kv_dim_, page.v_data.data() + slot * kv_dim_, page.v_scale[slot]);
  if (st != StatusCode::kOk) return st;
  if (layer + 1 == n_layers_) ++it->second.len;
  return StatusCode::kOk;
}

StatusCode PagedKvCache::append_kv_at(uint64_t seq_id, std::size_t layer,
                                      std::size_t pos, const int32_t* k_q16,
                                      const int32_t* v_q16) {
  if (!k_q16 || !v_q16) return StatusCode::kInvalidArg;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end() || layer >= n_layers_) return StatusCode::kOutOfRange;
  auto& layer_pages = it->second.layers[layer];
  const std::size_t page_idx = pos / kKvPageSize;
  const std::size_t slot = pos % kKvPageSize;
  while (layer_pages.size() <= page_idx) {
    layer_pages.push_back(make_page());
    ++allocated_pages_;
  }
  if (layer_pages[page_idx]->ref_count > 1 || layer_pages[page_idx].use_count() > 1) {
    auto cloned = clone_page(*layer_pages[page_idx]);
    if (layer_pages[page_idx]->ref_count > 1) --layer_pages[page_idx]->ref_count;
    layer_pages[page_idx] = std::move(cloned);
    ++allocated_pages_;
    ++cow_copies_;
  }
  auto& page = *layer_pages[page_idx];
  StatusCode st = quantize_q16_to_i8(
      k_q16, kv_dim_, page.k_data.data() + slot * kv_dim_, page.k_scale[slot]);
  if (st != StatusCode::kOk) return st;
  st = quantize_q16_to_i8(
      v_q16, kv_dim_, page.v_data.data() + slot * kv_dim_, page.v_scale[slot]);
  if (st != StatusCode::kOk) return st;
  if (pos + 1 > it->second.len) it->second.len = pos + 1;
  return StatusCode::kOk;
}

StatusCode PagedKvCache::read_kv(uint64_t seq_id, std::size_t layer,
                                 std::size_t pos, int32_t* k_q16,
                                 int32_t* v_q16) const {
  if (!k_q16 || !v_q16) {
    return StatusCode::kInvalidArg;
  }
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end() || layer >= n_layers_) {
    return StatusCode::kOutOfRange;
  }
  const auto& layer_pages = it->second.layers[layer];
  const std::size_t page_idx = pos / kKvPageSize;
  const std::size_t slot = pos % kKvPageSize;
  if (page_idx >= layer_pages.size() || !layer_pages[page_idx]) {
    return StatusCode::kOutOfRange;
  }
  const auto& page = *layer_pages[page_idx];
  const int8_t* k_src = page.k_data.data() + slot * kv_dim_;
  const int8_t* v_src = page.v_data.data() + slot * kv_dim_;
  const int64_t ks = page.k_scale[slot];
  const int64_t vs = page.v_scale[slot];
  for (std::size_t i = 0; i < kv_dim_; ++i) {
    k_q16[i] = static_cast<int32_t>((static_cast<int64_t>(k_src[i]) * ks) / 127);
    v_q16[i] = static_cast<int32_t>((static_cast<int64_t>(v_src[i]) * vs) / 127);
  }
  return StatusCode::kOk;
}

StatusCode PagedKvCache::extract_page_group(
    uint64_t seq_id, std::size_t page_idx,
    std::vector<std::shared_ptr<KvPageQ8>>& out_layers) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return StatusCode::kOutOfRange;
  out_layers.assign(n_layers_, nullptr);
  for (std::size_t l = 0; l < n_layers_; ++l) {
    const auto& lp = it->second.layers[l];
    if (page_idx >= lp.size() || !lp[page_idx]) return StatusCode::kOutOfRange;
    out_layers[l] = lp[page_idx];
  }
  return StatusCode::kOk;
}

StatusCode PagedKvCache::attach_shared_prefix_pages(
    uint64_t seq_id,
    const std::vector<std::vector<std::shared_ptr<KvPageQ8>>>& page_groups) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return StatusCode::kOutOfRange;
  if (it->second.len != 0) return StatusCode::kInvalidArg;
  for (const auto& grp : page_groups) {
    if (grp.size() != n_layers_) return StatusCode::kInvalidArg;
    for (std::size_t l = 0; l < n_layers_; ++l) {
      if (!grp[l]) return StatusCode::kInvalidArg;
      it->second.layers[l].push_back(grp[l]);
    }
  }
  it->second.len = page_groups.size() * kKvPageSize;
  return StatusCode::kOk;
}

std::size_t PagedKvCache::seq_length(uint64_t seq_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = seqs_.find(seq_id);
  return (it == seqs_.end()) ? 0 : it->second.len;
}

KvCacheStats PagedKvCache::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return KvCacheStats{
      seqs_.size(),
      allocated_pages_,
      cow_copies_,
      fork_count_,
      zero_copy_bytes_copied_,
  };
}

}  // namespace bitflow
