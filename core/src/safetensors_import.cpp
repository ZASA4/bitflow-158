#include "bitflow/safetensors_import.hpp"
#include "bitflow/bf158_format.hpp"
#include "bitflow/sha256.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"
#include "safetensors_json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>

namespace bitflow {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
constexpr std::size_t kChunkBudgetBytes = 16u * 1024u * 1024u;

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t read_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t read_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

StatusCode decode_elems(const std::string& dtype, const uint8_t* raw,
                        std::size_t count, float* f32) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    if (dtype == "F32") {
      const uint32_t u = read_u32_le(raw + i * 4u);
      std::memcpy(&f32[i], &u, 4u);
      if (!std::isfinite(f32[i])) return StatusCode::kInvalidArg;
    } else if (dtype == "F16") {
      if (decode_fp16_to_f32(read_u16_le(raw + i * 2u), f32[i]) != StatusCode::kOk)
        return StatusCode::kInvalidArg;
    } else {
      if (decode_bf16_to_f32(read_u16_le(raw + i * 2u), f32[i]) != StatusCode::kOk)
        return StatusCode::kInvalidArg;
    }
  }
  return StatusCode::kOk;
}

template <typename ReadFn>
StatusCode convert_streaming(std::size_t total_size, const std::string& hdr,
                             std::size_t payload_off, ReadFn&& read_at,
                             std::vector<uint8_t>& out_bytes,
                             SafeTensorsImportStats* stats) {
  const std::size_t payload_sz = total_size - payload_off;
  std::vector<st_detail::ParsedTensor> parsed;
  if (!st_detail::parse_header(hdr, parsed)) return StatusCode::kCorruptFormat;

  std::vector<std::pair<uint64_t, uint64_t>> spans;
  std::vector<Bf158WriteTensor> bf_tensors;
  std::vector<uint8_t> raw_chunk;
  std::vector<float> f32_chunk;
  double max_mse = 0.0;

  for (const auto& pt : parsed) {
    if (pt.name.empty() || pt.name.size() >= 32u || pt.begin > pt.end || pt.end > payload_sz)
      return StatusCode::kCorruptFormat;
    const uint64_t elem_b = (pt.dtype == "F32") ? 4u : ((pt.dtype == "F16" || pt.dtype == "BF16") ? 2u : 0u);
    if (elem_b == 0u || pt.shape.empty() || pt.shape.size() > 2u) return StatusCode::kInvalidArg;
    const uint64_t rows_u = (pt.shape.size() == 1u) ? 1u : pt.shape[0];
    const uint64_t cols_u = (pt.shape.size() == 1u) ? pt.shape[0] : pt.shape[1];
    uint64_t elems = 0, expect_b = 0;
    if (rows_u == 0 || cols_u == 0 || rows_u > std::numeric_limits<uint32_t>::max() ||
        cols_u > std::numeric_limits<uint32_t>::max() || !checked_mul_u64(rows_u, cols_u, elems) ||
        !checked_mul_u64(elems, elem_b, expect_b) || expect_b != pt.end - pt.begin) {
      return StatusCode::kCorruptFormat;
    }
    spans.emplace_back(pt.begin, pt.end);

    const std::size_t rows = static_cast<std::size_t>(rows_u);
    const std::size_t cols = static_cast<std::size_t>(cols_u);
    const std::size_t row_b = cols * static_cast<std::size_t>(elem_b);
    const std::size_t max_rows = std::max<std::size_t>(1u, kChunkBudgetBytes / std::max<std::size_t>(1u, cols * 4u));
    raw_chunk.resize(std::min(rows, max_rows) * row_b);
    f32_chunk.resize(std::min(rows, max_rows) * cols);

    double abs_sum = 0.0;
    for (std::size_t r0 = 0; r0 < rows; r0 += max_rows) {
      const std::size_t rn = std::min(max_rows, rows - r0);
      if (!read_at(payload_off + static_cast<std::size_t>(pt.begin) + r0 * row_b, raw_chunk.data(), rn * row_b))
        return StatusCode::kIoError;
      if (decode_elems(pt.dtype, raw_chunk.data(), rn * cols, f32_chunk.data()) != StatusCode::kOk)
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
      if (!read_at(payload_off + static_cast<std::size_t>(pt.begin) + r0 * row_b, raw_chunk.data(), rn * row_b))
        return StatusCode::kIoError;
      decode_elems(pt.dtype, raw_chunk.data(), rn * cols, f32_chunk.data());
      for (std::size_t r = 0; r < rn; ++r) {
        const float* fp = f32_chunk.data() + r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
          const double q = (gamma > 0.0) ? std::max(-1.0, std::min(1.0, std::round(static_cast<double>(fp[c]) * inv_g))) : 0.0;
          trow[c] = static_cast<int8_t>(q);
          const double diff = static_cast<double>(fp[c]) - q * gamma;
          err_sum += diff * diff;
        }
        pack_matrix_trit5(trow.data(), 1u, cols, packed.data() + (r0 + r) * p_rb, p_rb);
      }
    }
    max_mse = std::max(max_mse, err_sum / static_cast<double>(rows * cols));
    Tile16Matrix tm;
    const StatusCode tst = build_tile16_matrix(packed.data(), rows, cols, tm);
    if (tst != StatusCode::kOk) return tst;
    bf_tensors.push_back({pt.name, TensorDtype::kTrit5, static_cast<uint32_t>(rows),
                          static_cast<uint32_t>(cols), std::move(tm.data), TensorLayout::kTile16});
  }
  std::sort(spans.begin(), spans.end());
  for (std::size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].second) return StatusCode::kCorruptFormat;
  const StatusCode sst = bf158_serialize(1u, bf_tensors, out_bytes);
  if (sst != StatusCode::kOk) return sst;
  if (stats) {
    *stats = {bf_tensors.size(), total_size, out_bytes.size(), max_mse,
              Sha256::to_hex(Sha256::hash(out_bytes.data(), out_bytes.size()))};
  }
  return StatusCode::kOk;
}

}  // namespace

StatusCode decode_fp16_to_f32(uint16_t bits, float& out) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
  uint32_t exp = (bits >> 10) & 0x1Fu, mant = bits & 0x03FFu, fbits = 0;
  if (exp == 0x1Fu) return StatusCode::kInvalidArg;
  if (exp == 0u) {
    if (mant == 0u) fbits = sign;
    else { exp = 1u; while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; } fbits = sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13); }
  } else fbits = sign | ((exp + 112u) << 23) | (mant << 13);
  std::memcpy(&out, &fbits, 4u);
  return StatusCode::kOk;
}

StatusCode decode_bf16_to_f32(uint16_t bits, float& out) noexcept {
  const uint32_t fbits = static_cast<uint32_t>(bits) << 16;
  std::memcpy(&out, &fbits, 4u);
  return std::isfinite(out) ? StatusCode::kOk : StatusCode::kInvalidArg;
}

StatusCode quantize_absmean_ternary(const float* src, std::size_t rows, std::size_t cols,
                                    std::vector<int8_t>& out_trits, float& out_scale, double& out_mse) {
  if (!src || rows == 0 || cols == 0) return StatusCode::kInvalidArg;
  const std::size_t n = rows * cols;
  double abs_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(src[i])) return StatusCode::kInvalidArg;
    abs_sum += std::fabs(static_cast<double>(src[i]));
  }
  const double gamma = abs_sum / static_cast<double>(n);
  out_scale = static_cast<float>(gamma);
  out_trits.assign(n, 0);
  if (gamma == 0.0) { out_mse = 0.0; return StatusCode::kOk; }
  const double inv_g = 1.0 / gamma;
  double err_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double q = std::max(-1.0, std::min(1.0, std::round(static_cast<double>(src[i]) * inv_g)));
    out_trits[i] = static_cast<int8_t>(q);
    const double diff = static_cast<double>(src[i]) - q * gamma;
    err_sum += diff * diff;
  }
  out_mse = err_sum / static_cast<double>(n);
  return StatusCode::kOk;
}

StatusCode convert_safetensors_buffer_to_bf158(const uint8_t* data, std::size_t size,
                                               std::vector<uint8_t>& out_bytes,
                                               SafeTensorsImportStats* stats) {
  if (!data || size < 8u) return StatusCode::kCorruptFormat;
  const uint64_t hlen = read_u64_le(data);
  if (hlen == 0u || hlen > kMaxHeaderBytes || hlen > size - 8u) return StatusCode::kCorruptFormat;
  std::string hdr(reinterpret_cast<const char*>(data + 8u), static_cast<std::size_t>(hlen));
  return convert_streaming(size, hdr, 8u + static_cast<std::size_t>(hlen),
                           [data](std::size_t off, uint8_t* dst, std::size_t n) {
                             std::memcpy(dst, data + off, n);
                             return true;
                           },
                           out_bytes, stats);
}

StatusCode convert_safetensors_to_bf158(const std::string& in_path, const std::string& out_path,
                                        SafeTensorsImportStats* stats) {
  std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return StatusCode::kIoError;
  const std::streamsize sz = ifs.tellg();
  if (sz < 8) return StatusCode::kCorruptFormat;
  uint8_t hlen_b[8];
  ifs.seekg(0);
  if (!ifs.read(reinterpret_cast<char*>(hlen_b), 8)) return StatusCode::kIoError;
  const uint64_t hlen = read_u64_le(hlen_b);
  if (hlen == 0u || hlen > kMaxHeaderBytes || hlen > static_cast<uint64_t>(sz) - 8u)
    return StatusCode::kCorruptFormat;
  std::string hdr(static_cast<std::size_t>(hlen), '\0');
  if (!ifs.read(hdr.data(), static_cast<std::streamsize>(hlen))) return StatusCode::kIoError;
  std::vector<uint8_t> out_bytes;
  const StatusCode st = convert_streaming(
      static_cast<std::size_t>(sz), hdr, 8u + static_cast<std::size_t>(hlen),
      [&ifs](std::size_t off, uint8_t* dst, std::size_t n) {
        ifs.seekg(static_cast<std::streamoff>(off));
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
      },
      out_bytes, stats);
  if (st != StatusCode::kOk) return st;
  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return StatusCode::kIoError;
  ofs.write(reinterpret_cast<const char*>(out_bytes.data()), static_cast<std::streamsize>(out_bytes.size()));
  return ofs.good() ? StatusCode::kOk : StatusCode::kIoError;
}

}  // namespace bitflow
