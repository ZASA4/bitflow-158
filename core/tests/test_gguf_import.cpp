#include "bitflow/bf158_format.hpp"
#include "bitflow/gguf_import.hpp"
#include "bitflow/test_harness.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void put_u16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFFu));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
  put_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void put_f32(std::vector<uint8_t>& b, float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  put_u32(b, u);
}

std::vector<uint8_t> build_valid_gguf() {
  std::vector<uint8_t> buf;
  buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
  put_u32(buf, 3u);  // GGUF v3
  put_u64(buf, 3u);  // 3 tensors: F32, F16, Q8_0
  put_u64(buf, 1u);  // 1 KV entry: general.alignment = 32
  put_str(buf, "general.alignment");
  put_u32(buf, 4u);  // UINT32
  put_u32(buf, 32u);

  const uint64_t f32_sz = 16u * 32u * 4u;
  const uint64_t f16_sz = 16u * 32u * 2u;
  const uint64_t q8_sz = 16u * 1u * 34u;
  const uint64_t off0 = 0u;
  const uint64_t off1 = (f32_sz + 31u) & ~31ull;
  const uint64_t off2 = (off1 + f16_sz + 31u) & ~31ull;

  // Tensor 0: F32 [32 x 16]
  put_str(buf, "w_f32"); put_u32(buf, 2u); put_u64(buf, 32u); put_u64(buf, 16u);
  put_u32(buf, 0u); put_u64(buf, off0);
  // Tensor 1: F16 [32 x 16]
  put_str(buf, "w_f16"); put_u32(buf, 2u); put_u64(buf, 32u); put_u64(buf, 16u);
  put_u32(buf, 1u); put_u64(buf, off1);
  // Tensor 2: Q8_0 [32 x 16]
  put_str(buf, "w_q8"); put_u32(buf, 2u); put_u64(buf, 32u); put_u64(buf, 16u);
  put_u32(buf, 8u); put_u64(buf, off2);

  while ((buf.size() & 31u) != 0u) buf.push_back(0u);
  const std::size_t data_base = buf.size();
  buf.resize(data_base + static_cast<std::size_t>(off2 + q8_sz), 0u);

  // Fill F32 with {-1, 0, +1}
  std::vector<uint8_t> tmp;
  for (std::size_t i = 0; i < 16u * 32u; ++i) {
    put_f32(tmp, static_cast<float>(static_cast<int>(i % 3u) - 1));
  }
  std::memcpy(buf.data() + data_base + off0, tmp.data(), tmp.size());

  // Fill F16 with {+1.0 (0x3C00), 0.0 (0x0000), -1.0 (0xBC00)}
  tmp.clear();
  const uint16_t fp16_vals[3] = {0x3C00u, 0x0000u, 0xBC00u};
  for (std::size_t i = 0; i < 16u * 32u; ++i) put_u16(tmp, fp16_vals[i % 3u]);
  std::memcpy(buf.data() + data_base + off1, tmp.data(), tmp.size());

  // Fill Q8_0 (scale = 1.0 FP16 = 0x3C00, 32 int8 weights)
  tmp.clear();
  for (std::size_t r = 0; r < 16u; ++r) {
    put_u16(tmp, 0x3C00u);
    for (std::size_t c = 0; c < 32u; ++c) {
      tmp.push_back(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((r + c) % 3u) - 1)));
    }
  }
  std::memcpy(buf.data() + data_base + off2, tmp.data(), tmp.size());
  return buf;
}

}  // namespace

BF_TEST(gguf_v3_convert_f32_f16_q8_0_and_mmap) {
  const auto gguf = build_valid_gguf();
  const std::string gpath = "/tmp/bf158_test.gguf";
  const std::string bpath = "/tmp/bf158_test_gguf.bf158";
  {
    std::FILE* f = std::fopen(gpath.c_str(), "wb");
    BF_CHECK(f != nullptr);
    std::fwrite(gguf.data(), 1, gguf.size(), f);
    std::fclose(f);
  }
  bitflow::GgufImportStats stats;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::convert_gguf_to_bf158(gpath, bpath, &stats)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(stats.tensors_converted, std::size_t{3});
  BF_CHECK_EQ(stats.kv_entries_parsed, std::size_t{1});
  // For uniform {-1, 0, +1}, exact AbsMean gamma = 2/3 => MSE = (2/3)*(1/3)^2 = 0.0741.
  BF_CHECK(stats.max_mse < 0.08);

  bitflow::Bf158MmapFile mf;
  BF_CHECK_EQ(static_cast<uint32_t>(mf.open(bpath, true)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  bitflow::Sha256Digest dg{};
  BF_CHECK_EQ(static_cast<uint32_t>(mf.verify_full_integrity(&dg)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(mf.tensors().size(), std::size_t{3});
  std::remove(gpath.c_str());
  std::remove(bpath.c_str());
}

BF_TEST(gguf_v3_fuzz_300_hostile_inputs) {
  const auto base = build_valid_gguf();
  std::mt19937 rng(0x666F7A7Au);
  int rejected = 0;
  for (int i = 0; i < 300; ++i) {
    std::vector<uint8_t> bad;
    if (i < 100) {
      bad.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(rng() % 120u));
    } else if (i < 200) {
      bad = base;
      // Target structural header fields (magic, version, tensor_count, kv_count).
      const std::size_t off = rng() % 24u;
      if (off < bad.size()) bad[off] ^= static_cast<uint8_t>(1u + (rng() % 255u));
    } else {
      bad.resize(16u + (rng() % 256u));
      for (auto& b : bad) b = static_cast<uint8_t>(rng() & 0xFFu);
    }
    std::vector<uint8_t> out;
    if (bitflow::convert_gguf_buffer_to_bf158(bad.data(), bad.size(), out) !=
        bitflow::StatusCode::kOk) {
      ++rejected;
    }
  }
  BF_CHECK(rejected >= 290);
}
