#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bitflow {

using Sha512Digest = std::array<uint8_t, 64>;

// Zero-dependency FIPS 180-4 SHA-512 implementation.
class Sha512 {
 public:
  Sha512() noexcept;
  void update(const uint8_t* data, std::size_t len) noexcept;
  void update(const std::string& str) noexcept;
  Sha512Digest finalize() noexcept;

  static Sha512Digest hash(const uint8_t* data, std::size_t len) noexcept;
  static std::string to_hex(const Sha512Digest& d);

 private:
  void compress(const uint8_t block[128]) noexcept;

  uint64_t state_[8];
  uint8_t buffer_[128];
  std::size_t buf_len_ = 0;
  unsigned __int128 total_bits_ = 0;
};

}  // namespace bitflow
