#include "bitflow/ed25519.hpp"
#include "bitflow/sha512.hpp"

#include <cstring>

namespace bitflow {

int ct_memcmp(const uint8_t* a, const uint8_t* b, std::size_t n) noexcept {
  uint8_t diff = 0;
  for (std::size_t i = 0; i < n; ++i) {
    diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  }
  return static_cast<int>(diff);
}

std::string bytes_to_hex(const uint8_t* data, std::size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(len * 2u, '0');
  for (std::size_t i = 0; i < len; ++i) {
    out[i * 2u] = kHex[(data[i] >> 4) & 0x0Fu];
    out[i * 2u + 1u] = kHex[data[i] & 0x0Fu];
  }
  return out;
}

bool hex_to_bytes(const std::string& hex, uint8_t* out,
                  std::size_t expected_len) noexcept {
  if (!out || hex.size() != expected_len * 2u) return false;
  auto nib = [](char c) noexcept -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i < expected_len; ++i) {
    const int hi = nib(hex[i * 2u]);
    const int lo = nib(hex[i * 2u + 1u]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

void ed25519_keypair_from_seed(const uint8_t seed[32], uint8_t pub[32],
                               uint8_t priv_expanded[64]) noexcept {
  const Sha512Digest h = Sha512::hash(seed, 32);
  std::memcpy(priv_expanded, h.data(), 64);
  priv_expanded[0] &= 248u;
  priv_expanded[31] &= 127u;
  priv_expanded[31] |= 64u;
  const auto a_pt = ed_detail::ge_scalarmult_base(priv_expanded);
  ed_detail::ge_tobytes(pub, a_pt);
}

void ed25519_sign(const uint8_t* msg, std::size_t len, const uint8_t seed[32],
                  const uint8_t pub[32], uint8_t sig[64]) noexcept {
  uint8_t priv[64];
  const Sha512Digest h = Sha512::hash(seed, 32);
  std::memcpy(priv, h.data(), 64);
  priv[0] &= 248u;
  priv[31] &= 127u;
  priv[31] |= 64u;

  // r = SHA-512(prefix || msg) mod L
  Sha512 sr;
  sr.update(priv + 32, 32);
  if (msg && len > 0) sr.update(msg, len);
  const Sha512Digest r_hash = sr.finalize();
  uint8_t r[32];
  ed_detail::sc_reduce(r, r_hash.data());

  // R = r * B
  const auto r_pt = ed_detail::ge_scalarmult_base(r);
  ed_detail::ge_tobytes(sig, r_pt);

  // k = SHA-512(R || A || msg) mod L
  Sha512 sk;
  sk.update(sig, 32);
  sk.update(pub, 32);
  if (msg && len > 0) sk.update(msg, len);
  const Sha512Digest k_hash = sk.finalize();
  uint8_t k[32];
  ed_detail::sc_reduce(k, k_hash.data());

  // S = (k * a + r) mod L
  ed_detail::sc_muladd(sig + 32, k, priv, r);
}

bool ed25519_verify(const uint8_t* msg, std::size_t len, const uint8_t pub[32],
                    const uint8_t sig[64]) noexcept {
  if (!pub || !sig) return false;
  // RFC 8032 §5.1.7: reject non-canonical S >= L.
  if (!ed_detail::sc_is_canonical(sig + 32)) return false;

  // Decode public key A and signature commitment R strictly.
  ed_detail::GeExt a_pt, r_pt;
  if (!ed_detail::ge_frombytes(a_pt, pub)) return false;
  if (!ed_detail::ge_frombytes(r_pt, sig)) return false;

  // k = SHA-512(R || A || msg) mod L
  Sha512 sk;
  sk.update(sig, 32);
  sk.update(pub, 32);
  if (msg && len > 0) sk.update(msg, len);
  const Sha512Digest k_hash = sk.finalize();
  uint8_t k[32];
  ed_detail::sc_reduce(k, k_hash.data());

  // Verify [S]B == R + [k]A
  const auto lhs = ed_detail::ge_scalarmult_base(sig + 32);
  const auto rhs = ed_detail::ge_add(r_pt, ed_detail::ge_scalarmult(a_pt, k));
  uint8_t lhs_b[32], rhs_b[32];
  ed_detail::ge_tobytes(lhs_b, lhs);
  ed_detail::ge_tobytes(rhs_b, rhs);
  return ct_memcmp(lhs_b, rhs_b, 32) == 0;
}

}  // namespace bitflow
