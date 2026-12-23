#include "bitflow/gguf_import.hpp"
#include "bitflow/bf158_format.hpp"
#include "bitflow/safetensors_import.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace bitflow {

namespace {

constexpr uint32_t kGgufVersion3 = 3u;
constexpr uint64_t kMaxTensors = 65536ull, kMaxKvEntries = 65536ull;
constexpr uint64_t kMaxStrLen = 1024ull * 1024ull, kMaxArrLen = 1024ull * 1024ull;
constexpr std::size_t kChunkBudgetBytes = 16u * 1024u * 1024u;
constexpr uint32_t kGgmlF32 = 0u, kGgmlF16 = 1u, kGgmlQ8_0 = 8u;

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}
uint16_t rd_u16(const uint8_t* p) noexcept { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }
uint32_t rd_u32(const uint8_t* p) noexcept {
  return uint32_t{p[0]} | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}
uint64_t rd_u64(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= uint64_t{p[i]} << (i * 8);
  return v;
}

struct Reader {
  std::istream* is = nullptr;
  const uint8_t* buf = nullptr;
  std::size_t len = 0;
  uint64_t pos = 0;

  bool read(void* dst, std::size_t n) {
    if (n > len || pos > len - n) return false;
    if (buf) std::memcpy(dst, buf + pos, n);
    else {
      is->seekg(static_cast<std::streamoff>(pos));
      if (!is->read(static_cast<char*>(dst), static_cast<std::streamsize>(n))) return false;
    }
    pos += n;
    return true;
  }
  bool read_u32(uint32_t& v) { uint8_t b[4]; if (!read(b, 4)) return false; v = rd_u32(b); return true; }
  bool read_u64(uint64_t& v) { uint8_t b[8]; if (!read(b, 8)) return false; v = rd_u64(b); return true; }
  bool read_str(std::string& s) {
    uint64_t n = 0;
    if (!read_u64(n) || n > kMaxStrLen || n > len - pos) return false;
    s.resize(static_cast<std::size_t>(n));
    return n == 0 || read(s.data(), static_cast<std::size_t>(n));
  }
  bool skip_n(uint64_t n) { if (n > len - pos) return false; pos += n; return true; }
  bool skip_val(uint32_t vt, uint32_t& align_out, bool want_u32, int depth = 0) {
    if (depth > 4) return false;
    if (vt == 0 || vt == 1 || vt == 7) return skip_n(1);
    if (vt == 2 || vt == 3) return skip_n(2);
    if (vt == 4 || vt == 5 || vt == 6) return (want_u32 && vt == 4) ? read_u32(align_out) : skip_n(4);
    if (vt == 10 || vt == 11 || vt == 12) return skip_n(8);
    if (vt == 8) { std::string tmp; return read_str(tmp); }
    if (vt == 9) {
      uint32_t et = 0; uint64_t cnt = 0;
      if (!read_u32(et) || !read_u64(cnt) || cnt > kMaxArrLen) return false;
      if (et == 0 || et == 1 || et == 7) return skip_n(cnt);
      if (et == 2 || et == 3) return skip_n(cnt * 2u);
      if (et == 4 || et == 5 || et == 6) return skip_n(cnt * 4u);
      if (et == 10 || et == 11 || et == 12) return skip_n(cnt * 8u);
      uint32_t unused = 0;
      for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et, unused, false, depth + 1)) return false;
      return true;
    }
    return false;
  }
};

struct GgufTensorInfo {
  std::string name;
  uint64_t rows = 1, cols = 0, rel_offset = 0, byte_size = 0;
  uint32_t ggml_type = 0;
};

bool tensor_row_bytes(uint32_t gt, uint64_t cols, uint64_t& out) noexcept {
  if (gt == kGgmlF32) return checked_mul_u64(cols, 4u, out);
  if (gt == kGgmlF16) return checked_mul_u64(cols, 2u, out);
  if (gt == kGgmlQ8_0) return (cols > 0 && (cols % 32u) == 0u) && checked_mul_u64(cols / 32u, 34u, out);
  return false;
}

StatusCode decode_row_to_f32(uint32_t gt, const uint8_t* raw, std::size_t cols, float* dst) noexcept {
  if (gt == kGgmlF32) {
    for (std::size_t c = 0; c < cols; ++c) {
      const uint32_t u = rd_u32(raw + c * 4u);
      std::memcpy(&dst[c], &u, 4u);
      if (!std::isfinite(dst[c])) return StatusCode::kInvalidArg;
    }
    return StatusCode::kOk;
  }
  if (gt == kGgmlF16) {
    for (std::size_t c = 0; c < cols; ++c)
      if (decode_fp16_to_f32(rd_u16(raw + c * 2u), dst[c]) != StatusCode::kOk) return StatusCode::kInvalidArg;
    return StatusCode::kOk;
  }
  if (gt == kGgmlQ8_0) {
    for (std::size_t b = 0; b < cols / 32u; ++b) {
      const uint8_t* blk = raw + b * 34u;
      float sc = 0.0f;
      if (decode_fp16_to_f32(rd_u16(blk), sc) != StatusCode::kOk) return StatusCode::kInvalidArg;
      for (std::size_t k = 0; k < 32u; ++k) dst[b * 32u + k] = sc * static_cast<float>(static_cast<int8_t>(blk[2u + k]));
    }
    return StatusCode::kOk;
  }
  return StatusCode::kInvalidArg;
}

StatusCode convert_stream(Reader& rd, std::vector<uint8_t>& out_bytes, GgufImportStats* stats) {
  uint8_t magic[4]; uint32_t version = 0; uint64_t n_tensors = 0, n_kv = 0;
  if (!rd.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
      !rd.read_u32(version) || version != kGgufVersion3 ||
      !rd.read_u64(n_tensors) || !rd.read_u64(n_kv) ||
      n_tensors == 0 || n_tensors > kMaxTensors || n_kv > kMaxKvEntries) {
    return StatusCode::kCorruptFormat;
  }

  uint32_t alignment = 32u;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key; uint32_t vtype = 0, av = 0;
    if (!rd.read_str(key) || !rd.read_u32(vtype)) return StatusCode::kCorruptFormat;
    const bool is_align = (key == "general.alignment");
    if (!rd.skip_val(vtype, av, is_align)) return StatusCode::kCorruptFormat;
    if (is_align) {
      if (av == 0 || av > 4096u || (av & (av - 1u)) != 0u) return StatusCode::kCorruptFormat;
      alignment = av;
    }
  }

  std::vector<GgufTensorInfo> infos;
  infos.reserve(static_cast<std::size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo ti; uint32_t ndims = 0; uint64_t d0 = 0, d1 = 1, rb = 0;
    if (!rd.read_str(ti.name) || ti.name.empty() || ti.name.size() >= 32u ||
        !rd.read_u32(ndims) || ndims == 0 || ndims > 2u ||
        !rd.read_u64(d0) || d0 == 0 || d0 > std::numeric_limits<uint32_t>::max()) return StatusCode::kCorruptFormat;
    if (ndims == 2u && (!rd.read_u64(d1) || d1 == 0 || d1 > std::numeric_limits<uint32_t>::max()))
      return StatusCode::kCorruptFormat;
    ti.cols = d0; ti.rows = (ndims == 2u) ? d1 : 1u;
    if (!rd.read_u32(ti.ggml_type) || !rd.read_u64(ti.rel_offset) ||
        !tensor_row_bytes(ti.ggml_type, ti.cols, rb) || !checked_mul_u64(rb, ti.rows, ti.byte_size))
      return StatusCode::kCorruptFormat;
    infos.push_back(std::move(ti));
  }

  const uint64_t data_base = (rd.pos + alignment - 1u) & ~(uint64_t{alignment} - 1u);
  if (data_base > rd.len) return StatusCode::kCorruptFormat;
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (const auto& ti : infos) {
    if (ti.rel_offset > rd.len - data_base || ti.byte_size > rd.len - data_base - ti.rel_offset)
      return StatusCode::kCorruptFormat;
    spans.emplace_back(ti.rel_offset, ti.rel_offset + ti.byte_size);
  }
  std::sort(spans.begin(), spans.end());
  for (std::size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].second) return StatusCode::kCorruptFormat;

  std::vector<Bf158WriteTensor> bf_tensors;
  std::vector<uint8_t> raw_chunk;
  std::vector<float> f32_chunk;
  double max_mse = 0.0;

  for (const auto& ti : infos) {
    uint64_t rb = 0; tensor_row_bytes(ti.ggml_type, ti.cols, rb);
    const std::size_t cols = static_cast<std::size_t>(ti.cols), rows = static_cast<std::size_t>(ti.rows);
    const std::size_t max_rows = std::max<std::size_t>(1u, kChunkBudgetBytes / std::max<std::size_t>(1u, cols * 4u));
    raw_chunk.resize(std::min(rows, max_rows) * static_cast<std::size_t>(rb));
    f32_chunk.resize(std::min(rows, max_rows) * cols);

    double abs_sum = 0.0;
    for (std::size_t r0 = 0; r0 < rows; r0 += max_rows) {
      const std::size_t rn = std::min(max_rows, rows - r0);
      rd.pos = data_base + ti.rel_offset + r0 * rb;
      if (!rd.read(raw_chunk.data(), rn * static_cast<std::size_t>(rb))) return StatusCode::kIoError;
      for (std::size_t r = 0; r < rn; ++r)
        if (decode_row_to_f32(ti.ggml_type, raw_chunk.data() + r * static_cast<std::size_t>(rb), cols, f32_chunk.data() + r * cols) != StatusCode::kOk)
          return StatusCode::kInvalidArg;
      for (std::size_t i = 0; i < rn * cols; ++i) abs_sum += std::fabs(static_cast<double>(f32_chunk[i]));
    }
    const double gamma = abs_sum / static_cast<double>(rows * cols);
    const double inv_g = (gamma > 0.0) ? (1.0 / gamma) : 0.0;

    const std::size_t p_rb = packed_row_bytes(cols);
    std::vector<uint8_t> packed(rows * p_rb, 0);
    std::vector<int8_t> trow(cols);
    double err_sum = 0.0;
    for (std::size_t r0 = 0; r0 < rows; r0 += max_rows) {
      const std::size_t rn = std::min(max_rows, rows - r0);
      rd.pos = data_base + ti.rel_offset + r0 * rb;
      if (!rd.read(raw_chunk.data(), rn * static_cast<std::size_t>(rb))) return StatusCode::kIoError;
      for (std::size_t r = 0; r < rn; ++r) {
        float* fp = f32_chunk.data() + r * cols;
        decode_row_to_f32(ti.ggml_type, raw_chunk.data() + r * static_cast<std::size_t>(rb), cols, fp);
        for (std::size_t c = 0; c < cols; ++c) {
          const double q = (gamma > 0.0) ? std::max(-1.0, std::min(1.0, std::round(static_cast<double>(fp[c]) * inv_g))) : 0.0;
          trow[c] = static_cast<int8_t>(q);
          const double d = static_cast<double>(fp[c]) - q * gamma;
          err_sum += d * d;
        }
        pack_matrix_trit5(trow.data(), 1u, cols, packed.data() + (r0 + r) * p_rb, p_rb);
      }
    }
    max_mse = std::max(max_mse, err_sum / static_cast<double>(rows * cols));
    Tile16Matrix tm;
    if (const StatusCode tst = build_tile16_matrix(packed.data(), rows, cols, tm); tst != StatusCode::kOk) return tst;
    bf_tensors.push_back({ti.name, TensorDtype::kTrit5, static_cast<uint32_t>(rows),
                          static_cast<uint32_t>(cols), std::move(tm.data), TensorLayout::kTile16});
  }

  if (const StatusCode sst = bf158_serialize(1u, bf_tensors, out_bytes); sst != StatusCode::kOk) return sst;
  if (stats) {
    *stats = {static_cast<std::size_t>(n_kv), bf_tensors.size(), rd.len, out_bytes.size(),
              max_mse, Sha256::to_hex(Sha256::hash(out_bytes.data(), out_bytes.size()))};
  }
  return StatusCode::kOk;
}

}  // namespace

StatusCode convert_gguf_buffer_to_bf158(const uint8_t* data, std::size_t size,
                                        std::vector<uint8_t>& out_bytes, GgufImportStats* stats) {
  if (!data || size < 24u) return StatusCode::kCorruptFormat;
  Reader rd{nullptr, data, size, 0};
  return convert_stream(rd, out_bytes, stats);
}

StatusCode convert_gguf_to_bf158(const std::string& in_path, const std::string& out_path, GgufImportStats* stats) {
  std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return StatusCode::kIoError;
  const std::streamsize sz = ifs.tellg();
  if (sz < 24) return StatusCode::kCorruptFormat;
  ifs.seekg(0);
  Reader rd{&ifs, nullptr, static_cast<std::size_t>(sz), 0};
  std::vector<uint8_t> out_bytes;
  if (const StatusCode st = convert_stream(rd, out_bytes, stats); st != StatusCode::kOk) return st;
  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return StatusCode::kIoError;
  ofs.write(reinterpret_cast<const char*>(out_bytes.data()), static_cast<std::streamsize>(out_bytes.size()));
  return ofs.good() ? StatusCode::kOk : StatusCode::kIoError;
}

}  // namespace bitflow
