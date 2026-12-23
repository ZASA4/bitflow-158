#include "bitflow/crc32c.hpp"

#include <array>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace bitflow {

#if !(defined(__aarch64__) && defined(__ARM_FEATURE_CRC32))
namespace {

constexpr std::array<uint32_t, 256> build_crc32c_table() noexcept {
  std::array<uint32_t, 256> tbl{};
  constexpr uint32_t kPoly = 0x82F63B78u;
  for (uint32_t i = 0; i < 256u; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) ? ((c >> 1) ^ kPoly) : (c >> 1);
    }
    tbl[i] = c;
  }
  return tbl;
}

inline constexpr std::array<uint32_t, 256> kCrc32cTable = build_crc32c_table();

}  // namespace
#endif

uint32_t crc32c_update(uint32_t seed, const uint8_t* data,
                       std::size_t len) noexcept {
  if (len == 0 || data == nullptr) {
    return seed;
  }
  uint32_t c = ~seed;
  std::size_t i = 0;

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
  while (i + 8 <= len) {
    uint64_t word = 0;
    for (int k = 0; k < 8; ++k) {
      word |= static_cast<uint64_t>(data[i + static_cast<std::size_t>(k)])
              << (8 * k);
    }
    c = __crc32cd(c, word);
    i += 8;
  }
  while (i < len) {
    c = __crc32cb(c, data[i]);
    ++i;
  }
#else
  for (; i < len; ++i) {
    c = kCrc32cTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  }
#endif

  return ~c;
}

}  // namespace bitflow
