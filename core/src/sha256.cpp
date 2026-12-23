#include "bitflow/sha256.hpp"

#include <algorithm>
#include <array>
#include <cstring>

#if defined(__ARM_FEATURE_SHA2)
#include <arm_neon.h>
#endif

namespace bitflow {

namespace {

inline constexpr std::array<uint32_t, 64> kRoundK = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#if !defined(__ARM_FEATURE_SHA2)
inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}
#endif

inline int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

}  // namespace

Sha256::Sha256() noexcept {
  state_[0] = 0x6a09e667u;
  state_[1] = 0xbb67ae85u;
  state_[2] = 0x3c6ef372u;
  state_[3] = 0xa54ff53au;
  state_[4] = 0x510e527fu;
  state_[5] = 0x9b05688cu;
  state_[6] = 0x1f83d9abu;
  state_[7] = 0x5be0cd19u;
}

void Sha256::compress(const uint8_t block[64]) noexcept {
#if defined(__ARM_FEATURE_SHA2)
  uint32x4_t abcd = vld1q_u32(state_ + 0);
  uint32x4_t efgh = vld1q_u32(state_ + 4);
  const uint32x4_t abcd_save = abcd;
  const uint32x4_t efgh_save = efgh;

  uint32x4_t msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 0)));
  uint32x4_t msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16)));
  uint32x4_t msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32)));
  uint32x4_t msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48)));

  auto round4 = [&](uint32x4_t m, std::size_t k_off) {
    const uint32x4_t wk = vaddq_u32(m, vld1q_u32(kRoundK.data() + k_off));
    const uint32x4_t tmp = abcd;
    abcd = vsha256hq_u32(abcd, efgh, wk);
    efgh = vsha256h2q_u32(efgh, tmp, wk);
  };

  round4(msg0, 0);
  round4(msg1, 4);
  round4(msg2, 8);
  round4(msg3, 12);

  msg0 = vsha256su1q_u32(vsha256su0q_u32(msg0, msg1), msg2, msg3);
  round4(msg0, 16);
  msg1 = vsha256su1q_u32(vsha256su0q_u32(msg1, msg2), msg3, msg0);
  round4(msg1, 20);
  msg2 = vsha256su1q_u32(vsha256su0q_u32(msg2, msg3), msg0, msg1);
  round4(msg2, 24);
  msg3 = vsha256su1q_u32(vsha256su0q_u32(msg3, msg0), msg1, msg2);
  round4(msg3, 28);

  msg0 = vsha256su1q_u32(vsha256su0q_u32(msg0, msg1), msg2, msg3);
  round4(msg0, 32);
  msg1 = vsha256su1q_u32(vsha256su0q_u32(msg1, msg2), msg3, msg0);
  round4(msg1, 36);
  msg2 = vsha256su1q_u32(vsha256su0q_u32(msg2, msg3), msg0, msg1);
  round4(msg2, 40);
  msg3 = vsha256su1q_u32(vsha256su0q_u32(msg3, msg0), msg1, msg2);
  round4(msg3, 44);

  msg0 = vsha256su1q_u32(vsha256su0q_u32(msg0, msg1), msg2, msg3);
  round4(msg0, 48);
  msg1 = vsha256su1q_u32(vsha256su0q_u32(msg1, msg2), msg3, msg0);
  round4(msg1, 52);
  msg2 = vsha256su1q_u32(vsha256su0q_u32(msg2, msg3), msg0, msg1);
  round4(msg2, 56);
  msg3 = vsha256su1q_u32(vsha256su0q_u32(msg3, msg0), msg1, msg2);
  round4(msg3, 60);

  vst1q_u32(state_ + 0, vaddq_u32(abcd, abcd_save));
  vst1q_u32(state_ + 4, vaddq_u32(efgh, efgh_save));
#else
  uint32_t w[64];
  for (std::size_t i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (std::size_t i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
  uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
  for (std::size_t i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + S1 + ch + kRoundK[i] + w[i];
    const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
  state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
#endif
}

void Sha256::update(const uint8_t* data, std::size_t len) noexcept {
  if (!data || len == 0) return;
  total_bits_ += static_cast<uint64_t>(len) * 8u;
  std::size_t off = 0;
  if (buf_len_ > 0) {
    const std::size_t take = std::min<std::size_t>(64 - buf_len_, len);
    std::memcpy(buffer_ + buf_len_, data, take);
    buf_len_ += take;
    off += take;
    if (buf_len_ == 64) { compress(buffer_); buf_len_ = 0; }
  }
  while (off + 64 <= len) {
    compress(data + off);
    off += 64;
  }
  if (off < len) {
    buf_len_ = len - off;
    std::memcpy(buffer_, data + off, buf_len_);
  }
}

void Sha256::update(const std::string& str) noexcept {
  update(reinterpret_cast<const uint8_t*>(str.data()), str.size());
}

Sha256Digest Sha256::finalize() noexcept {
  buffer_[buf_len_++] = 0x80u;
  if (buf_len_ > 56) {
    std::memset(buffer_ + buf_len_, 0, 64 - buf_len_);
    compress(buffer_);
    buf_len_ = 0;
  }
  std::memset(buffer_ + buf_len_, 0, 56 - buf_len_);
  for (int i = 0; i < 8; ++i) {
    buffer_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - 8 * i)) & 0xFFu);
  }
  compress(buffer_);
  Sha256Digest out{};
  for (std::size_t i = 0; i < 8; ++i) {
    out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
    out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
    out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
    out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
  }
  return out;
}

Sha256Digest Sha256::hash(const uint8_t* data, std::size_t len) noexcept {
  Sha256 ctx;
  ctx.update(data, len);
  return ctx.finalize();
}

Sha256Digest Sha256::hash(const std::string& str) noexcept {
  return hash(reinterpret_cast<const uint8_t*>(str.data()), str.size());
}

std::string Sha256::to_hex(const Sha256Digest& d) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (std::size_t i = 0; i < 32; ++i) {
    out[i * 2] = kHex[(d[i] >> 4) & 0x0Fu];
    out[i * 2 + 1] = kHex[d[i] & 0x0Fu];
  }
  return out;
}

bool Sha256::from_hex(const std::string& hex, Sha256Digest& out) noexcept {
  if (hex.size() != 64) return false;
  for (std::size_t i = 0; i < 32; ++i) {
    const int hi = hex_nibble(hex[i * 2]);
    const int lo = hex_nibble(hex[i * 2 + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

}  // namespace bitflow
