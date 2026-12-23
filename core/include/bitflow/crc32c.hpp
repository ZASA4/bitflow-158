#pragma once

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Deterministic Castagnoli CRC32C checksum (uses ARM64 hardware intrinsic
// when __ARM_FEATURE_CRC32 is enabled, portable table fallback otherwise).
uint32_t crc32c_update(uint32_t seed, const uint8_t* data,
                       std::size_t len) noexcept;

inline uint32_t crc32c(const uint8_t* data, std::size_t len) noexcept {
  return crc32c_update(0u, data, len);
}

}  // namespace bitflow
