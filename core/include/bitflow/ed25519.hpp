#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bitflow {

// Constant-time byte comparison (returns 0 iff equal, non-zero otherwise).
int ct_memcmp(const uint8_t* a, const uint8_t* b, std::size_t n) noexcept;

// Internal GF(2^255 - 19) field element (5x51-bit limbs) & extended Edwards point.
namespace ed_detail {

struct Fe { uint64_t v[5]; };
struct GeExt { Fe x, y, z, t; };

Fe fe_zero() noexcept;
Fe fe_one() noexcept;
Fe fe_from_u64(uint64_t x) noexcept;
Fe fe_add(const Fe& a, const Fe& b) noexcept;
Fe fe_sub(const Fe& a, const Fe& b) noexcept;
Fe fe_neg(const Fe& a) noexcept;
Fe fe_mul(const Fe& a, const Fe& b) noexcept;
Fe fe_sq(const Fe& a) noexcept;
Fe fe_inv(const Fe& a) noexcept;
Fe fe_pow_p_minus_5_over_8(const Fe& z) noexcept;
Fe fe_sqrt_m1() noexcept;
void fe_tobytes(uint8_t out[32], const Fe& a) noexcept;
bool fe_frombytes_canonical(Fe& out, const uint8_t in[32]) noexcept;
bool fe_is_zero(const Fe& a) noexcept;
bool fe_is_neg(const Fe& a) noexcept;

GeExt ge_identity() noexcept;
GeExt ge_add(const GeExt& p, const GeExt& q) noexcept;
GeExt ge_double(const GeExt& p) noexcept;
GeExt ge_scalarmult_base(const uint8_t s[32]) noexcept;
GeExt ge_scalarmult(const GeExt& p, const uint8_t s[32]) noexcept;
void ge_tobytes(uint8_t out[32], const GeExt& p) noexcept;
bool ge_frombytes(GeExt& out, const uint8_t in[32]) noexcept;

// RFC 8032 scalar arithmetic mod L = 2^252 + 27742317777372353535851937790883648493.
bool sc_is_canonical(const uint8_t s[32]) noexcept;
void sc_reduce(uint8_t out[32], const uint8_t in[64]) noexcept;
void sc_muladd(uint8_t out[32], const uint8_t a[32], const uint8_t b[32],
               const uint8_t c[32]) noexcept;

}  // namespace ed_detail

// Zero-dependency RFC 8032 Ed25519 API.
void ed25519_keypair_from_seed(const uint8_t seed[32], uint8_t pub[32],
                               uint8_t priv_expanded[64]) noexcept;

void ed25519_sign(const uint8_t* msg, std::size_t len, const uint8_t seed[32],
                  const uint8_t pub[32], uint8_t sig[64]) noexcept;

bool ed25519_verify(const uint8_t* msg, std::size_t len, const uint8_t pub[32],
                    const uint8_t sig[64]) noexcept;

std::string bytes_to_hex(const uint8_t* data, std::size_t len);
bool hex_to_bytes(const std::string& hex, uint8_t* out, std::size_t expected_len) noexcept;

}  // namespace bitflow
