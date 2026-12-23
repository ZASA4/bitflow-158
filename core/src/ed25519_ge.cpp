#include "bitflow/ed25519.hpp"

#include <cstring>

namespace bitflow::ed_detail {

namespace {

struct CurveParams {
  Fe d;
  Fe d2;
  Fe sqrt_m1;
  GeExt base;
};

const CurveParams& params() noexcept {
  static const CurveParams cp = []() {
    CurveParams p{};
    p.d = fe_mul(fe_neg(fe_from_u64(121665u)), fe_inv(fe_from_u64(121666u)));
    p.d2 = fe_add(p.d, p.d);
    p.sqrt_m1 = fe_sqrt_m1();
    const Fe by = fe_mul(fe_from_u64(4u), fe_inv(fe_from_u64(5u)));
    uint8_t enc[32];
    fe_tobytes(enc, by);
    enc[31] &= 0x7Fu;
    const Fe y2 = fe_sq(by);
    const Fe u = fe_sub(y2, fe_one());
    const Fe v = fe_add(fe_mul(p.d, y2), fe_one());
    const Fe v3 = fe_mul(fe_sq(v), v);
    const Fe v7 = fe_mul(fe_sq(v3), v);
    Fe x = fe_mul(fe_mul(u, v3), fe_pow_p_minus_5_over_8(fe_mul(u, v7)));
    uint8_t vx2[32], ub[32];
    fe_tobytes(ub, u);
    fe_tobytes(vx2, fe_mul(v, fe_sq(x)));
    if (ct_memcmp(vx2, ub, 32) != 0) x = fe_mul(x, p.sqrt_m1);
    if (fe_is_neg(x)) x = fe_neg(x);
    p.base = {x, by, fe_one(), fe_mul(x, by)};
    return p;
  }();
  return cp;
}

void ge_cswap(GeExt& a, GeExt& b, uint64_t swap) noexcept {
  const uint64_t mask = uint64_t{0} - swap;
  auto swap_fe = [mask](Fe& x, Fe& y) {
    for (int i = 0; i < 5; ++i) {
      const uint64_t t = mask & (x.v[i] ^ y.v[i]);
      x.v[i] ^= t;
      y.v[i] ^= t;
    }
  };
  swap_fe(a.x, b.x); swap_fe(a.y, b.y); swap_fe(a.z, b.z); swap_fe(a.t, b.t);
}

}  // namespace

GeExt ge_identity() noexcept { return {fe_zero(), fe_one(), fe_one(), fe_zero()}; }

GeExt ge_add(const GeExt& p, const GeExt& q) noexcept {
  const Fe a = fe_mul(fe_sub(p.y, p.x), fe_sub(q.y, q.x));
  const Fe b = fe_mul(fe_add(p.y, p.x), fe_add(q.y, q.x));
  const Fe c = fe_mul(fe_mul(p.t, params().d2), q.t);
  const Fe d = fe_mul(fe_add(p.z, p.z), q.z);
  const Fe e = fe_sub(b, a), f = fe_sub(d, c), g = fe_add(d, c), h = fe_add(b, a);
  return {fe_mul(e, f), fe_mul(g, h), fe_mul(f, g), fe_mul(e, h)};
}

GeExt ge_double(const GeExt& p) noexcept { return ge_add(p, p); }

GeExt ge_scalarmult(const GeExt& p, const uint8_t s[32]) noexcept {
  GeExt r0 = ge_identity();
  GeExt r1 = p;
  for (int i = 255; i >= 0; --i) {
    const uint64_t bit = (s[i / 8] >> (i % 8)) & 1u;
    ge_cswap(r0, r1, bit);
    r1 = ge_add(r0, r1);
    r0 = ge_double(r0);
    ge_cswap(r0, r1, bit);
  }
  return r0;
}

GeExt ge_scalarmult_base(const uint8_t s[32]) noexcept {
  return ge_scalarmult(params().base, s);
}

void ge_tobytes(uint8_t out[32], const GeExt& p) noexcept {
  const Fe inv_z = fe_inv(p.z);
  const Fe x = fe_mul(p.x, inv_z), y = fe_mul(p.y, inv_z);
  fe_tobytes(out, y);
  if (fe_is_neg(x)) out[31] |= 0x80u;
}

bool ge_frombytes(GeExt& out, const uint8_t in[32]) noexcept {
  uint8_t yb[32];
  std::memcpy(yb, in, 32);
  const bool sign = (yb[31] & 0x80u) != 0u;
  yb[31] &= 0x7Fu;
  Fe y;
  if (!fe_frombytes_canonical(y, yb)) return false;
  const Fe y2 = fe_sq(y);
  const Fe u = fe_sub(y2, fe_one());
  const Fe v = fe_add(fe_mul(params().d, y2), fe_one());
  const Fe v3 = fe_mul(fe_sq(v), v);
  const Fe v7 = fe_mul(fe_sq(v3), v);
  Fe x = fe_mul(fe_mul(u, v3), fe_pow_p_minus_5_over_8(fe_mul(u, v7)));
  uint8_t vx2[32], ub[32];
  fe_tobytes(ub, u);
  fe_tobytes(vx2, fe_mul(v, fe_sq(x)));
  if (ct_memcmp(vx2, ub, 32) != 0) {
    x = fe_mul(x, params().sqrt_m1);
    fe_tobytes(vx2, fe_mul(v, fe_sq(x)));
    if (ct_memcmp(vx2, ub, 32) != 0) return false;
  }
  if (fe_is_zero(x) && sign) return false;
  if (fe_is_neg(x) != sign) x = fe_neg(x);
  out = {x, y, fe_one(), fe_mul(x, y)};
  return true;
}

}  // namespace bitflow::ed_detail
