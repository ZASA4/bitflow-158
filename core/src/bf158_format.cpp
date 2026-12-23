#include "bitflow/bf158_format.hpp"
#include "bitflow/crc32c.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <fstream>
#include <limits>

namespace bitflow {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return ((v + a - 1u) / a) * a;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}

uint32_t compute_header_crc(const Bf158Header& h) noexcept {
  Bf158Header copy = h;
  copy.header_crc32c = 0;
  return crc32c(reinterpret_cast<const uint8_t*>(&copy), sizeof(Bf158Header));
}

}  // namespace

StatusCode bf158_serialize(uint32_t arch_flags,
                           const std::vector<Bf158WriteTensor>& tensors,
                           std::vector<uint8_t>& out_bytes) {
  if (tensors.size() > kBf158MaxTensors) return StatusCode::kOutOfRange;
  const std::size_t table_bytes = tensors.size() * sizeof(Bf158TensorDesc);
  const std::size_t payload_off =
      align_up(sizeof(Bf158Header) + table_bytes, kCacheLine);

  std::vector<Bf158TensorDesc> descs(tensors.size());
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (t.name.empty() || t.name.size() >= sizeof(descs[i].name)) {
      return StatusCode::kInvalidArg;
    }
    if (t.dtype == TensorDtype::kTrit5) {
      const uint64_t expected =
          (t.layout == TensorLayout::kTile16)
              ? static_cast<uint64_t>(tile16_byte_size(t.rows, t.cols))
              : static_cast<uint64_t>(t.rows) * packed_row_bytes(t.cols);
      if (t.data.size() != expected) return StatusCode::kInvalidArg;
      if (validate_trit5_buffer(t.data.data(), t.data.size()) !=
          StatusCode::kOk) {
        return StatusCode::kInvalidEncoding;
      }
    } else if (t.dtype == TensorDtype::kQ16) {
      const uint64_t expected =
          static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols) * 4u;
      if (t.data.size() != expected) return StatusCode::kInvalidArg;
    } else {
      return StatusCode::kInvalidArg;
    }

    Bf158TensorDesc d{};
    std::memcpy(d.name, t.name.data(), t.name.size());
    d.dtype = static_cast<uint32_t>(t.dtype);
    d.rows = t.rows;
    d.cols = t.cols;
    d.layout = static_cast<uint32_t>(t.layout);
    d.data_offset = cursor;
    d.data_bytes = t.data.size();
    descs[i] = d;
    cursor = align_up(cursor + t.data.size(), kCacheLine);
  }

  out_bytes.assign(payload_off + cursor, 0);
  if (table_bytes > 0) {
    std::memcpy(out_bytes.data() + sizeof(Bf158Header), descs.data(),
                table_bytes);
  }
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (!tensors[i].data.empty()) {
      std::memcpy(out_bytes.data() + payload_off + descs[i].data_offset,
                  tensors[i].data.data(), tensors[i].data.size());
    }
  }

  Bf158Header hdr{};
  std::memcpy(hdr.magic, kBf158Magic, sizeof(kBf158Magic));
  hdr.version = kBf158Version;
  hdr.arch_flags = arch_flags;
  hdr.tensor_count = static_cast<uint32_t>(tensors.size());
  hdr.payload_offset = payload_off;
  hdr.payload_size = cursor;
  uint32_t pcrc = 0;
  if (table_bytes > 0) {
    pcrc = crc32c_update(pcrc, out_bytes.data() + sizeof(Bf158Header),
                         table_bytes);
  }
  if (cursor > 0) {
    pcrc = crc32c_update(pcrc, out_bytes.data() + payload_off, cursor);
  }
  hdr.payload_crc32c = pcrc;
  hdr.header_crc32c = compute_header_crc(hdr);
  std::memcpy(out_bytes.data(), &hdr, sizeof(Bf158Header));
  return StatusCode::kOk;
}

StatusCode bf158_write_file(const std::string& path, uint32_t arch_flags,
                            const std::vector<Bf158WriteTensor>& tensors) {
  std::vector<uint8_t> bytes;
  const StatusCode st = bf158_serialize(arch_flags, tensors, bytes);
  if (st != StatusCode::kOk) return st;
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return StatusCode::kIoError;
  ofs.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  return ofs.good() ? StatusCode::kOk : StatusCode::kIoError;
}

StatusCode bf158_verify_payload_buffer(
    const uint8_t* data, std::size_t size,
    const std::vector<Bf158TensorView>& tensors) noexcept {
  if (!data || size < sizeof(Bf158Header)) return StatusCode::kCorruptFormat;
  Bf158Header hdr{};
  std::memcpy(&hdr, data, sizeof(Bf158Header));
  const uint64_t table_bytes =
      static_cast<uint64_t>(hdr.tensor_count) * sizeof(Bf158TensorDesc);
  uint32_t actual_pcrc = 0;
  if (table_bytes > 0) {
    actual_pcrc = crc32c_update(actual_pcrc, data + sizeof(Bf158Header),
                                static_cast<std::size_t>(table_bytes));
  }
  if (hdr.payload_size > 0) {
    actual_pcrc = crc32c_update(actual_pcrc, data + hdr.payload_offset,
                                static_cast<std::size_t>(hdr.payload_size));
  }
  if (actual_pcrc != hdr.payload_crc32c) return StatusCode::kChecksumMismatch;
  for (const auto& v : tensors) {
    if (v.dtype == TensorDtype::kTrit5) {
      if (validate_trit5_buffer(v.data, v.data_bytes) != StatusCode::kOk) {
        return StatusCode::kInvalidEncoding;
      }
    }
  }
  return StatusCode::kOk;
}

StatusCode bf158_validate_buffer(const uint8_t* data, std::size_t size,
                                 uint32_t& out_arch_flags,
                                 std::vector<Bf158TensorView>& out_tensors,
                                 bool verify_payload_eager) {
  out_tensors.clear();
  if (!data || size < sizeof(Bf158Header)) return StatusCode::kCorruptFormat;
  Bf158Header hdr{};
  std::memcpy(&hdr, data, sizeof(Bf158Header));
  if (std::memcmp(hdr.magic, kBf158Magic, sizeof(kBf158Magic)) != 0 ||
      hdr.version != kBf158Version || hdr.tensor_count > kBf158MaxTensors) {
    return StatusCode::kCorruptFormat;
  }
  if (compute_header_crc(hdr) != hdr.header_crc32c) {
    return StatusCode::kChecksumMismatch;
  }
  if ((hdr.payload_offset % kCacheLine) != 0) return StatusCode::kCorruptFormat;

  uint64_t table_bytes = 0, min_payload_off = 0, total_end = 0;
  if (!checked_mul_u64(hdr.tensor_count, sizeof(Bf158TensorDesc), table_bytes) ||
      !checked_add_u64(sizeof(Bf158Header), table_bytes, min_payload_off) ||
      !checked_add_u64(hdr.payload_offset, hdr.payload_size, total_end)) {
    return StatusCode::kOverflow;
  }
  if (hdr.payload_offset < min_payload_off || total_end > size) {
    return StatusCode::kCorruptFormat;
  }

  out_tensors.reserve(hdr.tensor_count);
  for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
    Bf158TensorDesc d{};
    std::memcpy(&d, data + sizeof(Bf158Header) + i * sizeof(Bf158TensorDesc),
                sizeof(Bf158TensorDesc));
    if (d.name[0] == '\0' || d.name[sizeof(d.name) - 1] != '\0' ||
        (d.data_offset % kCacheLine) != 0 || d.layout > 1u) {
      return StatusCode::kCorruptFormat;
    }
    uint64_t end_rel = 0;
    if (!checked_add_u64(d.data_offset, d.data_bytes, end_rel) ||
        end_rel > hdr.payload_size) {
      return StatusCode::kOutOfRange;
    }
    const auto dtype = static_cast<TensorDtype>(d.dtype);
    const auto layout = static_cast<TensorLayout>(d.layout);
    if (dtype == TensorDtype::kTrit5) {
      uint64_t expect = 0;
      if (layout == TensorLayout::kTile16) {
        uint64_t tk = 0;
        if (!checked_mul_u64(tile16_row_tiles(d.rows), packed_row_bytes(d.cols), tk) ||
            !checked_mul_u64(tk, kTileRows, expect)) {
          return StatusCode::kOverflow;
        }
      } else if (!checked_mul_u64(d.rows, packed_row_bytes(d.cols), expect)) {
        return StatusCode::kOverflow;
      }
      if (d.data_bytes != expect) return StatusCode::kCorruptFormat;
    } else if (dtype == TensorDtype::kQ16) {
      uint64_t elems = 0, expect = 0;
      if (!checked_mul_u64(d.rows, d.cols, elems) ||
          !checked_mul_u64(elems, 4u, expect) || d.data_bytes != expect) {
        return StatusCode::kCorruptFormat;
      }
    } else {
      return StatusCode::kCorruptFormat;
    }
    out_tensors.push_back({d.name, dtype, d.rows, d.cols,
                           data + hdr.payload_offset + d.data_offset,
                           static_cast<std::size_t>(d.data_bytes), layout});
  }

  if (verify_payload_eager) {
    const StatusCode pst =
        bf158_verify_payload_buffer(data, size, out_tensors);
    if (pst != StatusCode::kOk) return pst;
  }
  out_arch_flags = hdr.arch_flags;
  return StatusCode::kOk;
}

}  // namespace bitflow
