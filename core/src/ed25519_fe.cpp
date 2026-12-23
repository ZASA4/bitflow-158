#include "bitflow/ed25519.hpp"

#include <cstring>

namespace bitflow::ed_detail {

namespace {

using u128 = unsigned __int128;
constexpr uint64_t kMask51 = (uint64_t{1} << 51) - 1u;

constexpr uint64_t kL[4] = {
    0x5812631a5cf5d3edULL, 0x14def9dea2f79cd6ULL,
    0x0000000000000000ULL, 0x1000000000000000ULL};

void fe_carry(Fe& h) noexcept {
  for (int i = 0; i < 4; ++i) {
    const uint64_t c = h.v[i] >> 51;
    h.v[i] &= kMask51;
    h.v[i + 1] += c;
  }
  const uint64_t c = h.v[4] >> 51;
  h.v[4] &= kMask51;
  h.v[0] += c * 19u;
  const uint64_t c0 = h.v[0] >> 51;
  h.v[0] &= kMask51;
  h.v[1] += c0;
}

Fe fe_pow2(const Fe& base, const uint8_t exp[32]) noexcept {
  Fe res = fe_one();
  for (int i = 255; i >= 0; --i) {
    res = fe_sq(res);
    if ((exp[i / 8] >> (i % 8)) & 1u) res = fe_mul(res, base);
  }
  return res;
}

void sub_l_if_ge(uint64_t w[5]) noexcept {
  uint64_t borrow = 0, tmp[5];
  for (int i = 0; i < 4; ++i) {
    const u128 sub = u128{kL[i]} + borrow;
    tmp[i] = w[i] - static_cast<uint64_t>(sub);
    borrow = (w[i] < sub) ? 1u : 0u;
  }
  tmp[4] = w[4] - borrow;
  if (w[4] >= borrow) {
    for (int i = 0; i < 5; ++i) w[i] = tmp[i];
  }
}

void reduce_512_mod_l(uint8_t out[32], const uint8_t in[64]) noexcept {
  uint64_t r[5] = {};
  for (int bit = 511; bit >= 0; --bit) {
    uint64_t carry = (in[bit / 8] >> (bit % 8)) & 1u;
    for (int i = 0; i < 5; ++i) {
      const uint64_t next_c = r[i] >> 63;
      r[i] = (r[i] << 1) | carry;
      carry = next_c;
    }
    uint64_t b = 0, t[5];
    for (int i = 0; i < 4; ++i) {
      const u128 sub = u128{kL[i]} + b;
      t[i] = r[i] - static_cast<uint64_t>(sub);
      b = (r[i] < sub) ? 1u : 0u;
    }
    t[4] = r[4] - b;
    const uint64_t mask = uint64_t{0} - ((r[4] >= b) ? 1u : 0u);
    for (int i = 0; i < 5; ++i) r[i] = (r[i] & ~mask) | (t[i] & mask);
  }
  sub_l_if_ge(r);
  for (int i = 0; i < 32; ++i) out[i] = static_cast<uint8_t>((r[i / 8] >> ((i % 8) * 8)) & 0xFFu);
}

}  // namespace

Fe fe_zero() noexcept { return {{0, 0, 0, 0, 0}}; }
Fe fe_one() noexcept { return {{1, 0, 0, 0, 0}}; }
Fe fe_from_u64(uint64_t x) noexcept { return {{x & kMask51, x >> 51, 0, 0, 0}}; }

Fe fe_add(const Fe& a, const Fe& b) noexcept {
  Fe h;
  for (int i = 0; i < 5; ++i) h.v[i] = a.v[i] + b.v[i];
  fe_carry(h);
  return h;
}

Fe fe_sub(const Fe& a, const Fe& b) noexcept {
  constexpr uint64_t k2P0 = 2u * kMask51 - 36u;
  constexpr uint64_t k2PN = 2u * kMask51;
  Fe h;
  h.v[0] = a.v[0] + k2P0 - b.v[0];
  for (int i = 1; i < 5; ++i) h.v[i] = a.v[i] + k2PN - b.v[i];
  fe_carry(h);
  return h;
}

Fe fe_neg(const Fe& a) noexcept { return fe_sub(fe_zero(), a); }

Fe fe_mul(const Fe& a, const Fe& b) noexcept {
  u128 t[5] = {};
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      const int k = i + j;
      const u128 prod = u128{a.v[i]} * u128{b.v[j]};
      if (k < 5) t[k] += prod;
      else t[k - 5] += prod * 19u;
    }
  }
  Fe h;
  u128 c = 0;
  for (int i = 0; i < 5; ++i) {
    const u128 sum = t[i] + c;
    h.v[i] = static_cast<uint64_t>(sum) & kMask51;
    c = sum >> 51;
  }
  const u128 wrap = u128{h.v[0]} + c * 19u;
  h.v[0] = static_cast<uint64_t>(wrap) & kMask51;
  h.v[1] += static_cast<uint64_t>(wrap >> 51);
  fe_carry(h);
  return h;
}

Fe fe_sq(const Fe& a) noexcept { return fe_mul(a, a); }

Fe fe_inv(const Fe& a) noexcept {
  uint8_t exp[32];
  std::memset(exp, 0xFF, 31);
  exp[0] = 0xEBu;
  exp[31] = 0x7Fu;
  return fe_pow2(a, exp);
}

Fe fe_pow_p_minus_5_over_8(const Fe& z) noexcept {
  uint8_t exp[32];
  std::memset(exp, 0xFF, 31);
  exp[0] = 0xFDu;
  exp[31] = 0x0Fu;
  return fe_pow2(z, exp);
}

Fe fe_sqrt_m1() noexcept {
  uint8_t exp[32];
  std::memset(exp, 0xFF, 31);
  exp[0] = 0xFBu;
  exp[31] = 0x1Fu;
  return fe_pow2(fe_from_u64(2u), exp);
}

void fe_tobytes(uint8_t out[32], const Fe& a) noexcept {
  Fe h = a;
  fe_carry(h);
  fe_carry(h);
  uint64_t q = (h.v[0] + 19u) >> 51;
  q = (h.v[1] + q) >> 51;
  q = (h.v[2] + q) >> 51;
  q = (h.v[3] + q) >> 51;
  q = (h.v[4] + q) >> 51;
  h.v[0] += 19u * q;
  uint64_t c = h.v[0] >> 51; h.v[0] &= kMask51;
  h.v[1] += c; c = h.v[1] >> 51; h.v[1] &= kMask51;
  h.v[2] += c; c = h.v[2] >> 51; h.v[2] &= kMask51;
  h.v[3] += c; c = h.v[3] >> 51; h.v[3] &= kMask51;
  h.v[4] += c; h.v[4] &= kMask51;
  std::memset(out, 0, 32);
  for (int i = 0; i < 255; ++i) {
    const uint64_t bit = (h.v[i / 51] >> (i % 51)) & 1u;
    out[i / 8] |= static_cast<uint8_t>(bit << (i % 8));
  }
}

bool fe_frombytes_canonical(Fe& out, const uint8_t in[32]) noexcept {
  if ((in[31] & 0x80u) != 0u) return false;
  bool all_ff = (in[31] == 0x7Fu);
  for (int i = 1; i < 31 && all_ff; ++i) all_ff = (in[i] == 0xFFu);
  if (all_ff && in[0] >= 0xEDu) return false;
  out = fe_zero();
  for (int i = 0; i < 255; ++i) {
    const uint64_t bit = (in[i / 8] >> (i % 8)) & 1u;
    out.v[i / 51] |= bit << (i % 51);
  }
  return true;
}

bool fe_is_zero(const Fe& a) noexcept {
  uint8_t b[32], z[32] = {};
  fe_tobytes(b, a);
  return ct_memcmp(b, z, 32) == 0;
}

bool fe_is_neg(const Fe& a) noexcept {
  uint8_t b[32];
  fe_tobytes(b, a);
  return (b[0] & 1u) != 0u;
}

bool sc_is_canonical(const uint8_t s[32]) noexcept {
  uint64_t w[4] = {};
  for (int i = 0; i < 32; ++i) w[i / 8] |= uint64_t{s[i]} << ((i % 8) * 8);
  for (int i = 3; i >= 0; --i) {
    if (w[i] < kL[i]) return true;
    if (w[i] > kL[i]) return false;
  }
  return false;
}

void sc_reduce(uint8_t out[32], const uint8_t in[64]) noexcept {
  reduce_512_mod_l(out, in);
}

void sc_muladd(uint8_t out[32], const uint8_t a[32], const uint8_t b[32],
               const uint8_t c[32]) noexcept {
  uint64_t aw[4] = {}, bw[4] = {}, cw[4] = {}, prod[8] = {};
  for (int i = 0; i < 32; ++i) {
    aw[i / 8] |= uint64_t{a[i]} << ((i % 8) * 8);
    bw[i / 8] |= uint64_t{b[i]} << ((i % 8) * 8);
    cw[i / 8] |= uint64_t{c[i]} << ((i % 8) * 8);
  }
  for (int i = 0; i < 4; ++i) {
    u128 carry = 0;
    for (int j = 0; j < 4; ++j) {
      const u128 cur = u128{prod[i + j]} + u128{aw[i]} * u128{bw[j]} + carry;
      prod[i + j] = static_cast<uint64_t>(cur);
      carry = cur >> 64;
    }
    prod[i + 4] += static_cast<uint64_t>(carry);
  }
  u128 carry = 0;
  for (int i = 0; i < 4; ++i) {
    const u128 cur = u128{prod[i]} + cw[i] + carry;
    prod[i] = static_cast<uint64_t>(cur);
    carry = cur >> 64;
  }
  for (int i = 4; i < 8 && carry; ++i) {
    const u128 cur = u128{prod[i]} + carry;
    prod[i] = static_cast<uint64_t>(cur);
    carry = cur >> 64;
  }
  uint8_t buf[64];
  for (int i = 0; i < 64; ++i) buf[i] = static_cast<uint8_t>((prod[i / 8] >> ((i % 8) * 8)) & 0xFFu);
  reduce_512_mod_l(out, buf);
}

}  // namespace bitflow::ed_detail
