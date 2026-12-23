#include "bitflow/sha512.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace bitflow {

namespace {

inline constexpr std::array<uint64_t, 80> kK = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL,
    0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL,
    0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL,
    0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL,
    0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL, 0x2de92c6f592b0275ULL,
    0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL,
    0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL,
    0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL,
    0x92722c851482353bULL, 0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL,
    0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL,
    0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL,
    0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL,
    0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL,
    0xc67178f2e372532bULL, 0xca273eceea26619cULL, 0xd186b8c721c0c207ULL,
    0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL,
    0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL,
    0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};

inline uint64_t rotr(uint64_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (64u - n));
}

inline uint64_t load_be64(const uint8_t* p) noexcept {
  return (uint64_t{p[0]} << 56) | (uint64_t{p[1]} << 48) |
         (uint64_t{p[2]} << 40) | (uint64_t{p[3]} << 32) |
         (uint64_t{p[4]} << 24) | (uint64_t{p[5]} << 16) |
         (uint64_t{p[6]} << 8) | uint64_t{p[7]};
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
  for (int i = 7; i >= 0; --i) {
    p[i] = static_cast<uint8_t>(v & 0xFFu);
    v >>= 8;
  }
}

}  // namespace

Sha512::Sha512() noexcept {
  state_[0] = 0x6a09e667f3bcc908ULL;
  state_[1] = 0xbb67ae8584caa73bULL;
  state_[2] = 0x3c6ef372fe94f82bULL;
  state_[3] = 0xa54ff53a5f1d36f1ULL;
  state_[4] = 0x510e527fade682d1ULL;
  state_[5] = 0x9b05688c2b3e6c1fULL;
  state_[6] = 0x1f83d9abfb41bd6bULL;
  state_[7] = 0x5be0cd19137e2179ULL;
  std::memset(buffer_, 0, sizeof(buffer_));
}

void Sha512::compress(const uint8_t block[128]) noexcept {
  uint64_t w[80];
  for (std::size_t i = 0; i < 16u; ++i) w[i] = load_be64(block + i * 8u);
  for (std::size_t i = 16u; i < 80u; ++i) {
    const uint64_t s0 = rotr(w[i - 15u], 1) ^ rotr(w[i - 15u], 8) ^ (w[i - 15u] >> 7);
    const uint64_t s1 = rotr(w[i - 2u], 19) ^ rotr(w[i - 2u], 61) ^ (w[i - 2u] >> 6);
    w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
  }
  uint64_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
  uint64_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
  for (std::size_t i = 0; i < 80u; ++i) {
    const uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
    const uint64_t ch = (e & f) ^ ((~e) & g);
    const uint64_t t1 = h + S1 + ch + kK[i] + w[i];
    const uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
    const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint64_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
  state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha512::update(const uint8_t* data, std::size_t len) noexcept {
  if (!data || len == 0) return;
  total_bits_ += static_cast<unsigned __int128>(len) * 8u;
  std::size_t off = 0;
  if (buf_len_ > 0) {
    const std::size_t take = std::min(128u - buf_len_, len);
    std::memcpy(buffer_ + buf_len_, data, take);
    buf_len_ += take;
    off += take;
    if (buf_len_ == 128u) { compress(buffer_); buf_len_ = 0; }
  }
  while (off + 128u <= len) {
    compress(data + off);
    off += 128u;
  }
  if (off < len) {
    buf_len_ = len - off;
    std::memcpy(buffer_, data + off, buf_len_);
  }
}

void Sha512::update(const std::string& str) noexcept {
  update(reinterpret_cast<const uint8_t*>(str.data()), str.size());
}

Sha512Digest Sha512::finalize() noexcept {
  buffer_[buf_len_++] = 0x80u;
  if (buf_len_ > 112u) {
    std::memset(buffer_ + buf_len_, 0, 128u - buf_len_);
    compress(buffer_);
    buf_len_ = 0;
  }
  std::memset(buffer_ + buf_len_, 0, 112u - buf_len_);
  store_be64(buffer_ + 112u, static_cast<uint64_t>(total_bits_ >> 64));
  store_be64(buffer_ + 120u, static_cast<uint64_t>(total_bits_));
  compress(buffer_);
  Sha512Digest out{};
  for (std::size_t i = 0; i < 8u; ++i) store_be64(out.data() + i * 8u, state_[i]);
  return out;
}

Sha512Digest Sha512::hash(const uint8_t* data, std::size_t len) noexcept {
  Sha512 s;
  s.update(data, len);
  return s.finalize();
}

std::string Sha512::to_hex(const Sha512Digest& d) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(128u, '0');
  for (std::size_t i = 0; i < 64u; ++i) {
    out[i * 2u] = kHex[(d[i] >> 4) & 0x0Fu];
    out[i * 2u + 1u] = kHex[d[i] & 0x0Fu];
  }
  return out;
}

}  // namespace bitflow
