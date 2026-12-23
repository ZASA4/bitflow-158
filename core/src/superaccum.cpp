#include "bitflow/superaccum.hpp"

#include <limits>

namespace bitflow {

bool checked_add_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  return !__builtin_add_overflow(a, b, &out);
}

bool checked_sub_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  return !__builtin_sub_overflow(a, b, &out);
}

bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  return !__builtin_mul_overflow(a, b, &out);
}

int64_t div_round_even_i64(int64_t num, int64_t den) noexcept {
  if (den <= 0) {
    return 0;
  }
  const bool neg = (num < 0);
  const uint64_t anum =
      neg ? (static_cast<uint64_t>(-(num + 1)) + 1u)
          : static_cast<uint64_t>(num);
  const uint64_t uden = static_cast<uint64_t>(den);
  uint64_t q = anum / uden;
  const uint64_t r = anum % uden;
  const uint64_t twice_r = r * 2u;
  if (twice_r > uden || (twice_r == uden && (q & 1u) != 0u)) {
    ++q;
  }
  if (neg) {
    if (q == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u) {
      return std::numeric_limits<int64_t>::min();
    }
    return -static_cast<int64_t>(q);
  }
  return static_cast<int64_t>(q);
}

StatusCode quantize_q16_to_i8(const int32_t* x_q16, std::size_t n,
                              int8_t* out_i8, int32_t& out_scale_q16) noexcept {
  if (n == 0) {
    out_scale_q16 = 0;
    return StatusCode::kOk;
  }
  if (x_q16 == nullptr || out_i8 == nullptr) {
    return StatusCode::kInvalidArg;
  }

  uint32_t max_abs = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int64_t v = static_cast<int64_t>(x_q16[i]);
    const uint32_t a = static_cast<uint32_t>(v < 0 ? -v : v);
    if (a > max_abs) {
      max_abs = a;
    }
  }

  if (max_abs == 0) {
    out_scale_q16 = 0;
    for (std::size_t i = 0; i < n; ++i) {
      out_i8[i] = 0;
    }
    return StatusCode::kOk;
  }

  if (max_abs > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return StatusCode::kOverflow;
  }
  out_scale_q16 = static_cast<int32_t>(max_abs);
  const int64_t den = static_cast<int64_t>(max_abs);

  for (std::size_t i = 0; i < n; ++i) {
    const int64_t scaled = static_cast<int64_t>(x_q16[i]) * 127LL;
    int64_t q = div_round_even_i64(scaled, den);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out_i8[i] = static_cast<int8_t>(q);
  }
  return StatusCode::kOk;
}

StatusCode SuperAccumulator::epilogue_q16(int32_t scale_q16, int32_t shift,
                                          int32_t& out) const noexcept {
  if (overflow_ || shift < 0 || shift > 40) {
    return overflow_ ? StatusCode::kOverflow : StatusCode::kInvalidArg;
  }
  int64_t prod = 0;
  if (!checked_mul_i64(value_, static_cast<int64_t>(scale_q16), prod)) {
    return StatusCode::kOverflow;
  }
  const int64_t den = (shift == 0) ? 1LL : (1LL << shift);
  const int64_t rounded = div_round_even_i64(prod, den);
  if (rounded > std::numeric_limits<int32_t>::max()) {
    out = std::numeric_limits<int32_t>::max();
  } else if (rounded < std::numeric_limits<int32_t>::min()) {
    out = std::numeric_limits<int32_t>::min();
  } else {
    out = static_cast<int32_t>(rounded);
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
