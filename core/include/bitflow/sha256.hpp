#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bitflow {

using Sha256Digest = std::array<uint8_t, 32>;

// Zero-dependency FIPS 180-4 SHA-256 implementation.
class Sha256 {
 public:
  Sha256() noexcept;
  void update(const uint8_t* data, std::size_t len) noexcept;
  void update(const std::string& str) noexcept;
  Sha256Digest finalize() noexcept;

  static Sha256Digest hash(const uint8_t* data, std::size_t len) noexcept;
  static Sha256Digest hash(const std::string& str) noexcept;
  static std::string to_hex(const Sha256Digest& d);
  static bool from_hex(const std::string& hex, Sha256Digest& out) noexcept;

 private:
  void compress(const uint8_t block[64]) noexcept;

  uint32_t state_[8];
  uint8_t buffer_[64];
  std::size_t buf_len_ = 0;
  uint64_t total_bits_ = 0;
};

}  // namespace bitflow
