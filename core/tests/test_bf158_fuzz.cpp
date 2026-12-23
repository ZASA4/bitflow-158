#include "bitflow/bf158_format.hpp"
#include "bitflow/crc32c.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

BF_TEST(crc32c_standard_check_vector) {
  const char* msg = "123456789";
  const uint32_t c =
      bitflow::crc32c(reinterpret_cast<const uint8_t*>(msg), std::strlen(msg));
  BF_CHECK_EQ(c, 0xE3069283u);
}

BF_TEST(bf158_write_mmap_roundtrip) {
  const std::string path = "/tmp/bf158_roundtrip_test.bf158";
  std::vector<int8_t> raw_w(16 * 35, 0);
  for (std::size_t i = 0; i < raw_w.size(); ++i) {
    raw_w[i] = static_cast<int8_t>(static_cast<int>(i % 3) - 1);
  }
  std::vector<uint8_t> packed_w(16 * bitflow::packed_row_bytes(35));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::pack_matrix_trit5(
                  raw_w.data(), 16, 35, packed_w.data(), packed_w.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  std::vector<bitflow::Bf158WriteTensor> tensors = {
      {"layer0.wq", bitflow::TensorDtype::kTrit5, 16, 35, packed_w},
      {"layer0.norm", bitflow::TensorDtype::kQ16, 1, 16,
       std::vector<uint8_t>(16 * 4, 0x01)},
  };

  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_write_file(path, 0x7u, tensors)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  bitflow::Bf158MmapFile mmap_file;
  BF_CHECK_EQ(static_cast<uint32_t>(mmap_file.open(path)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(mmap_file.is_open());
  BF_CHECK_EQ(mmap_file.arch_flags(), 0x7u);
  BF_CHECK_EQ(mmap_file.tensors().size(), 2u);
  const auto* wq = mmap_file.find_tensor("layer0.wq");
  BF_CHECK(wq != nullptr);
  BF_CHECK_EQ(wq->data_bytes, packed_w.size());
  BF_CHECK_EQ(std::memcmp(wq->data, packed_w.data(), packed_w.size()), 0);
  mmap_file.close();
  std::remove(path.c_str());
}

BF_TEST(bf158_hostile_fuzzer_550_cases) {
  std::vector<uint8_t> good_w(8 * bitflow::packed_row_bytes(20), 42);
  std::vector<bitflow::Bf158WriteTensor> tensors = {
      {"w0", bitflow::TensorDtype::kTrit5, 8, 20, good_w},
  };
  std::vector<uint8_t> valid;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_serialize(1u, tensors, valid)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  uint32_t arch = 0;
  std::vector<bitflow::Bf158TensorView> views;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_validate_buffer(
                  valid.data(), valid.size(), arch, views)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // 1) All truncations.
  for (std::size_t len = 0; len < valid.size(); ++len) {
    const auto st = bitflow::bf158_validate_buffer(valid.data(), len, arch, views);
    BF_CHECK(st != bitflow::StatusCode::kOk);
  }

  // 2) Single-bit flips across every byte of the serialized image.
  std::mt19937 rng(0xF022F022u);
  int rejected = 0;
  const int trials = 350;
  for (int t = 0; t < trials; ++t) {
    auto mutant = valid;
    const std::size_t pos = rng() % mutant.size();
    const uint8_t bit = static_cast<uint8_t>(1u << (rng() % 8u));
    mutant[pos] ^= bit;
    const auto st =
        bitflow::bf158_validate_buffer(mutant.data(), mutant.size(), arch, views);
    // Padding bytes inside alignment gaps are outside payload_crc only if unused,
    // wait: payload_size includes alignment gaps so CRC catches every bit flip!
    if (st != bitflow::StatusCode::kOk) {
      ++rejected;
    }
  }
  BF_CHECK_EQ(rejected, trials);

  // 3) Illegal trit5 byte injected with recomputed CRCs.
  {
    auto bad = valid;
    bitflow::Bf158Header hdr{};
    std::memcpy(&hdr, bad.data(), sizeof(hdr));
    bad[hdr.payload_offset] = 245;
    const std::size_t tbytes =
        static_cast<std::size_t>(hdr.tensor_count) * sizeof(bitflow::Bf158TensorDesc);
    uint32_t pcrc = 0;
    if (tbytes > 0) {
      pcrc = bitflow::crc32c_update(pcrc, bad.data() + sizeof(hdr), tbytes);
    }
    pcrc = bitflow::crc32c_update(pcrc, bad.data() + hdr.payload_offset,
                                  hdr.payload_size);
    hdr.payload_crc32c = pcrc;
    hdr.header_crc32c = 0;
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    hdr.header_crc32c = bitflow::crc32c(bad.data(), sizeof(hdr));
    std::memcpy(bad.data(), &hdr, sizeof(hdr));
    const auto st =
        bitflow::bf158_validate_buffer(bad.data(), bad.size(), arch, views);
    BF_CHECK_EQ(static_cast<uint32_t>(st),
                static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
  }
}
