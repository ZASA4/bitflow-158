#include "bitflow/bf158_format.hpp"
#include "bitflow/safetensors_import.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_fp16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = u & 0x007FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) |
                               static_cast<uint16_t>(mant >> 13));
}

std::vector<uint8_t> build_test_safetensors() {
  const std::vector<float> f32 = {-1.0f, 0.0f, 1.0f, -0.9f, 0.1f, 0.95f,
                                  -1.1f, 0.02f, 1.05f, 0.0f, -1.0f, 1.0f};
  const std::vector<uint16_t> fp16 = {
      f32_to_fp16(-2.0f), f32_to_fp16(0.0f), f32_to_fp16(2.0f),
      f32_to_fp16(1.9f),  f32_to_fp16(-1.8f), f32_to_fp16(0.05f)};
  const std::vector<uint16_t> bf16 = {
      f32_to_bf16(3.0f), f32_to_bf16(-3.0f), f32_to_bf16(0.0f),
      f32_to_bf16(-2.9f), f32_to_bf16(2.8f), f32_to_bf16(0.0f)};

  std::vector<uint8_t> payload;
  const auto append = [&](const void* p, std::size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    payload.insert(payload.end(), b, b + n);
  };
  const std::size_t o0 = payload.size();
  append(f32.data(), f32.size() * 4);
  const std::size_t o1 = payload.size();
  append(fp16.data(), fp16.size() * 2);
  const std::size_t o2 = payload.size();
  append(bf16.data(), bf16.size() * 2);
  const std::size_t o3 = payload.size();

  const std::string hdr =
      "{\"__metadata__\":{\"src\":\"unit\"},"
      "\"w_f32\":{\"dtype\":\"F32\",\"shape\":[3,4],\"data_offsets\":[" +
      std::to_string(o0) + "," + std::to_string(o1) + "]},"
      "\"w_f16\":{\"dtype\":\"F16\",\"shape\":[2,3],\"data_offsets\":[" +
      std::to_string(o1) + "," + std::to_string(o2) + "]},"
      "\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[" +
      std::to_string(o2) + "," + std::to_string(o3) + "]}}";

  std::vector<uint8_t> file(8 + hdr.size() + payload.size());
  const uint64_t hlen = hdr.size();
  for (int i = 0; i < 8; ++i) file[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
  std::memcpy(file.data() + 8, hdr.data(), hdr.size());
  std::memcpy(file.data() + 8 + hdr.size(), payload.data(), payload.size());
  return file;
}

}  // namespace

BF_TEST(safetensors_import_f32_f16_bf16_roundtrip_and_absmean) {
  const std::string st_path = "/tmp/bf158_test_in.safetensors";
  const std::string bf_path = "/tmp/bf158_test_out.bf158";
  const auto st_bytes = build_test_safetensors();
  {
    std::ofstream ofs(st_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(st_bytes.data()),
              static_cast<std::streamsize>(st_bytes.size()));
  }
  bitflow::SafeTensorsImportStats stats;
  BF_CHECK_EQ(static_cast<uint32_t>(
                  bitflow::convert_safetensors_to_bf158(st_path, bf_path, &stats)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(stats.tensors_converted, std::size_t{3});
  BF_CHECK(stats.max_mse > 0.0 && stats.max_mse < 1.0);
  BF_CHECK_EQ(stats.sha256_hex.size(), std::size_t{64});

  bitflow::Bf158MmapFile mm;
  BF_CHECK_EQ(static_cast<uint32_t>(mm.open(bf_path, false)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(mm.verify_full_integrity()),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  const auto* tv = mm.find_tensor("w_f32");
  BF_CHECK(tv != nullptr);
  BF_CHECK_EQ(static_cast<uint32_t>(tv->layout),
              static_cast<uint32_t>(bitflow::TensorLayout::kTile16));

  // Verify exact unpacked ternary values for w_f32.
  std::vector<uint8_t> row_major(3 * bitflow::packed_row_bytes(4));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::unpack_tile16_to_trit5(
                  tv->data, tv->data_bytes, 3, 4, row_major.data(),
                  row_major.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  const std::vector<int8_t> expected = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0, -1, 1};
  std::vector<int8_t> actual(12, 0);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::unpack_matrix_trit5(
                  row_major.data(), row_major.size(), 3, 4, actual.data(),
                  actual.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(expected.data(), actual.data(), 12), 0);

  mm.close();
  std::remove(st_path.c_str());
  std::remove(bf_path.c_str());
}

BF_TEST(safetensors_import_fuzz_200_corrupted_inputs) {
  const auto valid = build_test_safetensors();
  std::vector<uint8_t> out;
  std::mt19937 rng(0x5AF37345u);
  int rejected = 0;
  for (int i = 0; i < 200; ++i) {
    auto bad = valid;
    if (i < 40) {
      bad.resize(rng() % 40u);
    } else if (i < 80) {
      // Corrupt header length to huge overflow value.
      bad[0] = 0xFF; bad[1] = 0xFF; bad[7] = 0x7F;
    } else {
      // Flip random bytes inside structural tensor descriptors/offsets (past __metadata__).
      const std::size_t pos = 45u + (rng() % 140u);
      bad[pos] ^= static_cast<uint8_t>(1u << (rng() % 8u));
    }
    if (bitflow::convert_safetensors_buffer_to_bf158(bad.data(), bad.size(), out) !=
        bitflow::StatusCode::kOk) {
      ++rejected;
    }
  }
  BF_CHECK(rejected >= 175);
}
