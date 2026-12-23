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

}  // namespace

StatusCode decode_fp16_to_f32(uint16_t bits, float& out) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
  uint32_t exp = (bits >> 10) & 0x1Fu;
  uint32_t mant = bits & 0x03FFu;
  uint32_t fbits = 0;
  if (exp == 0x1Fu) return StatusCode::kInvalidArg;
  if (exp == 0u) {
    if (mant == 0u) {
      fbits = sign;
    } else {
      exp = 1u;
      while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
      fbits = sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13);
    }
  } else {
    fbits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  std::memcpy(&out, &fbits, 4u);
  return StatusCode::kOk;
}

StatusCode decode_bf16_to_f32(uint16_t bits, float& out) noexcept {
  const uint32_t fbits = static_cast<uint32_t>(bits) << 16;
  std::memcpy(&out, &fbits, 4u);
  return std::isfinite(out) ? StatusCode::kOk : StatusCode::kInvalidArg;
}

StatusCode quantize_absmean_ternary(const float* src, std::size_t rows,
                                    std::size_t cols,
                                    std::vector<int8_t>& out_trits,
                                    float& out_scale, double& out_mse) {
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

StatusCode convert_safetensors_buffer_to_bf158(
    const uint8_t* data, std::size_t size, std::vector<uint8_t>& out_bytes,
    SafeTensorsImportStats* stats) {
  if (!data || size < 8u) return StatusCode::kCorruptFormat;
  const uint64_t hlen = read_u64_le(data);
  if (hlen == 0u || hlen > kMaxHeaderBytes || hlen > size - 8u) return StatusCode::kCorruptFormat;
  const std::size_t payload_off = 8u + static_cast<std::size_t>(hlen);
  const std::size_t payload_sz = size - payload_off;
  std::vector<st_detail::ParsedTensor> parsed;
  if (!st_detail::parse_header(
          std::string_view(reinterpret_cast<const char*>(data + 8u), static_cast<std::size_t>(hlen)),
          parsed)) {
    return StatusCode::kCorruptFormat;
  }
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  std::vector<Bf158WriteTensor> bf_tensors;
  double max_mse = 0.0;
  for (const auto& pt : parsed) {
    if (pt.name.empty() || pt.name.size() >= 32u || pt.begin > pt.end || pt.end > payload_sz)
      return StatusCode::kCorruptFormat;
    const uint64_t elem_b = (pt.dtype == "F32") ? 4u : ((pt.dtype == "F16" || pt.dtype == "BF16") ? 2u : 0u);
    if (elem_b == 0u || pt.shape.empty() || pt.shape.size() > 2u) return StatusCode::kInvalidArg;
    const uint64_t rows = (pt.shape.size() == 1u) ? 1u : pt.shape[0];
    const uint64_t cols = (pt.shape.size() == 1u) ? pt.shape[0] : pt.shape[1];
    uint64_t elems = 0, expect_b = 0;
    if (rows == 0 || cols == 0 || rows > std::numeric_limits<uint32_t>::max() ||
        cols > std::numeric_limits<uint32_t>::max() || !checked_mul_u64(rows, cols, elems) ||
        !checked_mul_u64(elems, elem_b, expect_b) || expect_b != pt.end - pt.begin) {
      return StatusCode::kCorruptFormat;
    }
    spans.emplace_back(pt.begin, pt.end);
    const uint8_t* raw = data + payload_off + static_cast<std::size_t>(pt.begin);
    std::vector<float> f32(static_cast<std::size_t>(elems));
    for (std::size_t i = 0; i < f32.size(); ++i) {
      if (pt.dtype == "F32") {
        const uint32_t u = read_u32_le(raw + i * 4u);
        std::memcpy(&f32[i], &u, 4u);
        if (!std::isfinite(f32[i])) return StatusCode::kInvalidArg;
      } else if (pt.dtype == "F16") {
        if (decode_fp16_to_f32(read_u16_le(raw + i * 2u), f32[i]) != StatusCode::kOk)
          return StatusCode::kInvalidArg;
      } else {
        if (decode_bf16_to_f32(read_u16_le(raw + i * 2u), f32[i]) != StatusCode::kOk)
          return StatusCode::kInvalidArg;
      }
    }
    std::vector<int8_t> trits;
    float scale = 0.0f;
    double mse = 0.0;
    StatusCode st = quantize_absmean_ternary(
        f32.data(), static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), trits, scale, mse);
    if (st != StatusCode::kOk) return st;
    max_mse = std::max(max_mse, mse);
    std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * packed_row_bytes(static_cast<std::size_t>(cols)));
    if ((st = pack_matrix_trit5(trits.data(), static_cast<std::size_t>(rows),
                                static_cast<std::size_t>(cols), packed.data(), packed.size())) != StatusCode::kOk)
      return st;
    Tile16Matrix tm;
    if ((st = build_tile16_matrix(packed.data(), static_cast<std::size_t>(rows),
                                  static_cast<std::size_t>(cols), tm)) != StatusCode::kOk)
      return st;
    bf_tensors.push_back({pt.name, TensorDtype::kTrit5, static_cast<uint32_t>(rows),
                          static_cast<uint32_t>(cols), std::move(tm.data), TensorLayout::kTile16});
  }
  std::sort(spans.begin(), spans.end());
  for (std::size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].second) return StatusCode::kCorruptFormat;
  const StatusCode sst = bf158_serialize(1u, bf_tensors, out_bytes);
  if (sst != StatusCode::kOk) return sst;
  if (stats) {
    *stats = {bf_tensors.size(), size, out_bytes.size(), max_mse,
              Sha256::to_hex(Sha256::hash(out_bytes.data(), out_bytes.size()))};
  }
  return StatusCode::kOk;
}

StatusCode convert_safetensors_to_bf158(const std::string& in_path,
                                      const std::string& out_path,
                                      SafeTensorsImportStats* stats) {
  std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return StatusCode::kIoError;
  const std::streamsize sz = ifs.tellg();
  if (sz < 8) return StatusCode::kCorruptFormat;
  std::vector<uint8_t> raw(static_cast<std::size_t>(sz));
  ifs.seekg(0);
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) return StatusCode::kIoError;
  std::vector<uint8_t> out_bytes;
  const StatusCode st = convert_safetensors_buffer_to_bf158(raw.data(), raw.size(), out_bytes, stats);
  if (st != StatusCode::kOk) return st;
  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return StatusCode::kIoError;
  ofs.write(reinterpret_cast<const char*>(out_bytes.data()), static_cast<std::streamsize>(out_bytes.size()));
  return ofs.good() ? StatusCode::kOk : StatusCode::kIoError;
}

}  // namespace bitflow
