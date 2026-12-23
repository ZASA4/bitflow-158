#include "bitflow/transformer.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>

namespace bitflow {

namespace {

void push_q16_tensor(std::vector<Bf158WriteTensor>& list,
                     const std::string& name, uint32_t rows, uint32_t cols,
                     const std::vector<int32_t>& src) {
  std::vector<uint8_t> raw(src.size() * sizeof(int32_t));
  std::memcpy(raw.data(), src.data(), raw.size());
  list.push_back({name, TensorDtype::kQ16, rows, cols, std::move(raw),
                  TensorLayout::kRowMajor});
}

std::vector<uint8_t> make_synth_trit5(std::mt19937_64& rng, std::size_t rows,
                                      std::size_t cols) {
  std::vector<int8_t> raw(rows * cols);
  for (auto& v : raw) {
    v = static_cast<int8_t>(static_cast<int>(rng() % 3u) - 1);
  }
  std::vector<uint8_t> packed(rows * packed_row_bytes(cols));
  pack_matrix_trit5(raw.data(), rows, cols, packed.data(), packed.size());
  return packed;
}

std::vector<uint8_t> to_t16(const std::vector<uint8_t>& row, std::size_t rows,
                            std::size_t cols) {
  std::vector<uint8_t> dst(tile16_byte_size(rows, cols), kTrit5ZeroByte);
  pack_trit5_to_tile16(row.data(), row.size(), rows, cols, dst.data(),
                       dst.size());
  return dst;
}

bool read_q16_view(const Bf158TensorView* view, std::vector<int32_t>& dst) {
  if (!view || view->dtype != TensorDtype::kQ16) return false;
  const std::size_t n = static_cast<std::size_t>(view->rows) * view->cols;
  dst.resize(n);
  std::memcpy(dst.data(), view->data, n * sizeof(int32_t));
  return true;
}

bool read_trit5_view(const Bf158TensorView* view, std::vector<uint8_t>& dst) {
  if (!view || view->dtype != TensorDtype::kTrit5) return false;
  dst.assign(view->data, view->data + view->data_bytes);
  return true;
}

}  // namespace

void TernaryTransformer::rebuild_tile16_caches() {
  release_metal_handles();
  { std::lock_guard<std::mutex> lk(cache_mu_); i2s_ready_ = false; }
  const std::size_t head_dim = cfg_.dim / cfg_.n_heads;
  const std::size_t kv_dim = cfg_.n_kv_heads * head_dim;
  lm_head_t16_ = to_t16(lm_head_, cfg_.vocab_size, cfg_.dim);
  for (auto& lw : layers_) {
    lw.wq_t16 = to_t16(lw.wq, cfg_.dim, cfg_.dim);
    lw.wk_t16 = to_t16(lw.wk, kv_dim, cfg_.dim);
    lw.wv_t16 = to_t16(lw.wv, kv_dim, cfg_.dim);
    lw.wo_t16 = to_t16(lw.wo, cfg_.dim, cfg_.dim);
    lw.w_gate_t16 = to_t16(lw.w_gate, cfg_.hidden_dim, cfg_.dim);
    lw.w_up_t16 = to_t16(lw.w_up, cfg_.hidden_dim, cfg_.dim);
    lw.w_down_t16 = to_t16(lw.w_down, cfg_.dim, cfg_.hidden_dim);
  }
}

StatusCode TernaryTransformer::create_synthetic(const ModelConfig& cfg,
                                                uint64_t seed,
                                                TernaryTransformer& out) {
  if (cfg.vocab_size == 0 || cfg.dim == 0 || cfg.hidden_dim == 0 ||
      cfg.n_layers == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 ||
      (cfg.dim % cfg.n_heads) != 0 || (cfg.n_heads % cfg.n_kv_heads) != 0 ||
      ((cfg.dim / cfg.n_heads) % 2u) != 0) {
    return StatusCode::kInvalidArg;
  }

  out.cfg_ = cfg;
  std::mt19937_64 rng(seed);
  const std::size_t head_dim = cfg.dim / cfg.n_heads;
  const std::size_t kv_dim = cfg.n_kv_heads * head_dim;

  out.token_emb_.resize(static_cast<std::size_t>(cfg.vocab_size) * cfg.dim);
  for (auto& v : out.token_emb_) {
    const int32_t r = static_cast<int32_t>(rng() % 2001u) - 1000;
    v = (r * kQ16One) / 1000;
  }
  out.rms_final_.assign(cfg.dim, kQ16One);
  out.lm_head_ = make_synth_trit5(rng, cfg.vocab_size, cfg.dim);

  out.layers_.resize(cfg.n_layers);
  for (uint32_t l = 0; l < cfg.n_layers; ++l) {
    auto& lw = out.layers_[l];
    lw.rms_attn.assign(cfg.dim, kQ16One);
    lw.rms_ffn.assign(cfg.dim, kQ16One);
    lw.wq = make_synth_trit5(rng, cfg.dim, cfg.dim);
    lw.wk = make_synth_trit5(rng, kv_dim, cfg.dim);
    lw.wv = make_synth_trit5(rng, kv_dim, cfg.dim);
    lw.wo = make_synth_trit5(rng, cfg.dim, cfg.dim);
    lw.w_gate = make_synth_trit5(rng, cfg.hidden_dim, cfg.dim);
    lw.w_up = make_synth_trit5(rng, cfg.hidden_dim, cfg.dim);
    lw.w_down = make_synth_trit5(rng, cfg.dim, cfg.hidden_dim);
  }
  out.rebuild_tile16_caches();
  return StatusCode::kOk;
}

StatusCode TernaryTransformer::save_bf158(const std::string& path) const {
  const std::size_t head_dim = cfg_.dim / cfg_.n_heads;
  const std::size_t kv_dim = cfg_.n_kv_heads * head_dim;
  std::vector<Bf158WriteTensor> tensors;

  const std::vector<int32_t> meta = {
      static_cast<int32_t>(cfg_.vocab_size),
      static_cast<int32_t>(cfg_.dim),
      static_cast<int32_t>(cfg_.hidden_dim),
      static_cast<int32_t>(cfg_.n_layers),
      static_cast<int32_t>(cfg_.n_heads),
      static_cast<int32_t>(cfg_.n_kv_heads),
      static_cast<int32_t>(cfg_.max_seq_len),
  };
  push_q16_tensor(tensors, "meta.cfg", 1, static_cast<uint32_t>(meta.size()), meta);
  push_q16_tensor(tensors, "tok.emb", cfg_.vocab_size, cfg_.dim, token_emb_);
  push_q16_tensor(tensors, "rms.final", 1, cfg_.dim, rms_final_);
  tensors.push_back({"lm.head", TensorDtype::kTrit5, cfg_.vocab_size, cfg_.dim,
                     lm_head_, TensorLayout::kRowMajor});

  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    const std::string p = "l" + std::to_string(l) + ".";
    const auto& lw = layers_[l];
    push_q16_tensor(tensors, p + "rms_a", 1, cfg_.dim, lw.rms_attn);
    push_q16_tensor(tensors, p + "rms_f", 1, cfg_.dim, lw.rms_ffn);
    tensors.push_back({p + "wq", TensorDtype::kTrit5, cfg_.dim, cfg_.dim, lw.wq, TensorLayout::kRowMajor});
    tensors.push_back({p + "wk", TensorDtype::kTrit5, static_cast<uint32_t>(kv_dim), cfg_.dim, lw.wk, TensorLayout::kRowMajor});
    tensors.push_back({p + "wv", TensorDtype::kTrit5, static_cast<uint32_t>(kv_dim), cfg_.dim, lw.wv, TensorLayout::kRowMajor});
    tensors.push_back({p + "wo", TensorDtype::kTrit5, cfg_.dim, cfg_.dim, lw.wo, TensorLayout::kRowMajor});
    tensors.push_back({p + "wg", TensorDtype::kTrit5, cfg_.hidden_dim, cfg_.dim, lw.w_gate, TensorLayout::kRowMajor});
    tensors.push_back({p + "wu", TensorDtype::kTrit5, cfg_.hidden_dim, cfg_.dim, lw.w_up, TensorLayout::kRowMajor});
    tensors.push_back({p + "wd", TensorDtype::kTrit5, cfg_.dim, cfg_.hidden_dim, lw.w_down, TensorLayout::kRowMajor});
  }
  return bf158_write_file(path, 0x1u, tensors);
}

StatusCode TernaryTransformer::load_bf158(const std::string& path,
                                          TernaryTransformer& out,
                                          bool verify_payload_eager) {
  Bf158MmapFile mm;
  const StatusCode st = mm.open(path, verify_payload_eager);
  if (st != StatusCode::kOk) return st;

  std::vector<int32_t> meta;
  if (!read_q16_view(mm.find_tensor("meta.cfg"), meta) || meta.size() < 7) {
    return StatusCode::kCorruptFormat;
  }
  ModelConfig cfg;
  cfg.vocab_size = static_cast<uint32_t>(meta[0]);
  cfg.dim = static_cast<uint32_t>(meta[1]);
  cfg.hidden_dim = static_cast<uint32_t>(meta[2]);
  cfg.n_layers = static_cast<uint32_t>(meta[3]);
  cfg.n_heads = static_cast<uint32_t>(meta[4]);
  cfg.n_kv_heads = static_cast<uint32_t>(meta[5]);
  cfg.max_seq_len = static_cast<uint32_t>(meta[6]);
  if (cfg.dim == 0 || cfg.n_layers == 0 || cfg.n_heads == 0 ||
      cfg.n_kv_heads == 0 || (cfg.dim % cfg.n_heads) != 0) {
    return StatusCode::kCorruptFormat;
  }

  out.cfg_ = cfg;
  if (!read_q16_view(mm.find_tensor("tok.emb"), out.token_emb_) ||
      !read_q16_view(mm.find_tensor("rms.final"), out.rms_final_) ||
      !read_trit5_view(mm.find_tensor("lm.head"), out.lm_head_)) {
    return StatusCode::kCorruptFormat;
  }
  out.layers_.resize(cfg.n_layers);
  for (uint32_t l = 0; l < cfg.n_layers; ++l) {
    const std::string p = "l" + std::to_string(l) + ".";
    auto& lw = out.layers_[l];
    if (!read_q16_view(mm.find_tensor(p + "rms_a"), lw.rms_attn) ||
        !read_q16_view(mm.find_tensor(p + "rms_f"), lw.rms_ffn) ||
        !read_trit5_view(mm.find_tensor(p + "wq"), lw.wq) ||
        !read_trit5_view(mm.find_tensor(p + "wk"), lw.wk) ||
        !read_trit5_view(mm.find_tensor(p + "wv"), lw.wv) ||
        !read_trit5_view(mm.find_tensor(p + "wo"), lw.wo) ||
        !read_trit5_view(mm.find_tensor(p + "wg"), lw.w_gate) ||
        !read_trit5_view(mm.find_tensor(p + "wu"), lw.w_up) ||
        !read_trit5_view(mm.find_tensor(p + "wd"), lw.w_down)) {
      return StatusCode::kCorruptFormat;
    }
  }
  out.rebuild_tile16_caches();
  return StatusCode::kOk;
}

}  // namespace bitflow
