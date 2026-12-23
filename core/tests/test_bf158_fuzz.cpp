#include "bitflow/bf158_format.hpp"
#include "bitflow/crc32c.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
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

BF_TEST(bf158_write_mmap_roundtrip_and_tile16_lazy) {
  const std::string path = "/tmp/bf158_roundtrip_test.bf158";
  std::vector<int8_t> raw_w(17 * 35, 0);
  for (std::size_t i = 0; i < raw_w.size(); ++i) {
    raw_w[i] = static_cast<int8_t>(static_cast<int>(i % 3) - 1);
  }
  std::vector<uint8_t> packed_w(17 * bitflow::packed_row_bytes(35));
  bitflow::pack_matrix_trit5(raw_w.data(), 17, 35, packed_w.data(),
                             packed_w.size());
  bitflow::Tile16Matrix tmat;
  bitflow::build_tile16_matrix(packed_w.data(), 17, 35, tmat);

  std::vector<bitflow::Bf158WriteTensor> tensors = {
      {"layer0.wq", bitflow::TensorDtype::kTrit5, 17, 35, packed_w,
       bitflow::TensorLayout::kRowMajor},
      {"layer0.wq_t16", bitflow::TensorDtype::kTrit5, 17, 35, tmat.data,
       bitflow::TensorLayout::kTile16},
      {"layer0.norm", bitflow::TensorDtype::kQ16, 1, 16,
       std::vector<uint8_t>(16 * 4, 0x01), bitflow::TensorLayout::kRowMajor},
  };

  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_write_file(path, 0x7u, tensors)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // Lazy open -> instant header/desc check, then explicit streaming verify.
  bitflow::Bf158MmapFile mmap_file;
  BF_CHECK_EQ(static_cast<uint32_t>(mmap_file.open(path, false)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK(mmap_file.is_open());
  BF_CHECK(!mmap_file.payload_verified());
  BF_CHECK_EQ(static_cast<uint32_t>(mmap_file.verify_payload()),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  bitflow::Sha256Digest digest{};
  BF_CHECK_EQ(static_cast<uint32_t>(mmap_file.verify_full_integrity(&digest)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  bool any_nz = false;
  for (uint8_t b : digest) any_nz |= (b != 0u);
  BF_CHECK(any_nz);
  const auto* wt = mmap_file.find_tensor("layer0.wq_t16");
  BF_CHECK(wt != nullptr);
  BF_CHECK_EQ(static_cast<uint32_t>(wt->layout),
              static_cast<uint32_t>(bitflow::TensorLayout::kTile16));
  BF_CHECK_EQ(std::memcmp(wt->data, tmat.data.data(), tmat.data.size()), 0);
  mmap_file.close();
  std::remove(path.c_str());
}

BF_TEST(bf158_hostile_fuzzer_1000_cases) {
  std::vector<uint8_t> good_w(16 * bitflow::packed_row_bytes(25), 42);
  bitflow::Tile16Matrix tmat;
  bitflow::build_tile16_matrix(good_w.data(), 16, 25, tmat);
  std::vector<bitflow::Bf158WriteTensor> tensors = {
      {"w0", bitflow::TensorDtype::kTrit5, 16, 25, tmat.data,
       bitflow::TensorLayout::kTile16},
  };
  std::vector<uint8_t> valid;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_serialize(1u, tensors, valid)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  uint32_t arch = 0;
  std::vector<bitflow::Bf158TensorView> views;
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::bf158_validate_buffer(
                  valid.data(), valid.size(), arch, views, true)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // All truncations.
  for (std::size_t len = 0; len < valid.size(); ++len) {
    BF_CHECK(bitflow::bf158_validate_buffer(valid.data(), len, arch, views) !=
             bitflow::StatusCode::kOk);
  }

  // 1,000 random single-bit flips must be rejected 100%.
  std::mt19937 rng(0xF0221000u);
  int rejected = 0;
  for (int t = 0; t < 1000; ++t) {
    auto mutant = valid;
    const std::size_t pos = rng() % mutant.size();
    mutant[pos] ^= static_cast<uint8_t>(1u << (rng() % 8u));
    if (bitflow::bf158_validate_buffer(mutant.data(), mutant.size(), arch,
                                       views, true) != bitflow::StatusCode::kOk) {
      ++rejected;
    }
  }
  BF_CHECK_EQ(rejected, 1000);
}
