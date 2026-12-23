#include "bitflow/ops.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/superaccum.hpp"
#include "bitflow/trit5.hpp"

#include <limits>
#include <vector>

namespace bitflow {

namespace {

// 2*pi in Q16.16 = round(2 * 3.141592653589793 * 65536) = 411775
inline constexpr int64_t kTwoPiQ16 = 411775;
inline constexpr int64_t kPiQ16 = 205887;
inline constexpr int64_t kHalfPiQ16 = 102944;

inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) {
    return std::numeric_limits<int32_t>::max();
  }
  if (v < std::numeric_limits<int32_t>::min()) {
    return std::numeric_limits<int32_t>::min();
  }
  return static_cast<int32_t>(v);
}

// Bhaskara I rational sine approximation in pure 64-bit integer arithmetic
// for x in [0, pi] (Q16.16): sin(x) ~= 16*x*(pi-x) / (5*pi^2 - 4*x*(pi-x)).
int32_t sin_half_period_q16(int64_t x) noexcept {
  const int64_t p = x * (kPiQ16 - x);  // Q32.32
  const int64_t num = (16LL * p);
  const int64_t den = (5LL * kPiQ16 * kPiQ16) - (4LL * p);
  if (den <= 0) return 0;
  // Scale numerator by kQ16One before dividing; max num <= 16*(pi/2)^2 < 2e11.
  // Use 128-bit intermediate to avoid any possibility of overflow.
  __int128 scaled = static_cast<__int128>(num) * static_cast<__int128>(kQ16One);
  __int128 q = scaled / static_cast<__int128>(den);
  return clamp_i32(static_cast<int64_t>(q));
}

}  // namespace

uint64_t isqrt64(uint64_t x) noexcept {
  uint64_t res = 0;
  uint64_t bit = uint64_t{1} << 62;
  while (bit > x) {
    bit >>= 2;
  }
  while (bit != 0) {
    if (x >= res + bit) {
      x -= res + bit;
      res = (res >> 1) + bit;
    } else {
      res >>= 1;
    }
    bit >>= 2;
  }
  return res;
}

StatusCode rmsnorm_q16(const int32_t* x_q16, const int32_t* weight_q16,
                       std::size_t n, int32_t eps_q16,
                       int32_t* out_q16) noexcept {
  if (n == 0) return StatusCode::kOk;
  if (x_q16 == nullptr || out_q16 == nullptr || eps_q16 < 0) {
    return StatusCode::kInvalidArg;
  }

  // Accumulate sum(x_i^2) in __int128 to eliminate overflow for any int32 input.
  unsigned __int128 sum_sq = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int64_t v = static_cast<int64_t>(x_q16[i]);
    const uint64_t av =
        static_cast<uint64_t>(v < 0 ? -v : v);
    sum_sq += static_cast<unsigned __int128>(av) *
              static_cast<unsigned __int128>(av);
  }
  const unsigned __int128 mean_sq = sum_sq / static_cast<unsigned __int128>(n);
  // mean_sq is in Q32.32; eps_q16 is in Q16.16 so lift eps to Q32.32.
  const unsigned __int128 eps_sq =
      static_cast<unsigned __int128>(eps_q16) *
      static_cast<unsigned __int128>(kQ16One);
  unsigned __int128 total_q32 = mean_sq + eps_sq;
  uint64_t rms_q16 = 0;
  if (total_q32 > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) {
    rms_q16 = isqrt64(static_cast<uint64_t>(total_q32 >> 16)) << 8;
  } else {
    rms_q16 = isqrt64(static_cast<uint64_t>(total_q32));
  }
  if (rms_q16 == 0) rms_q16 = 1;

  for (std::size_t i = 0; i < n; ++i) {
    const __int128 num =
        static_cast<__int128>(x_q16[i]) * static_cast<__int128>(kQ16One);
    int64_t norm = static_cast<int64_t>(num / static_cast<__int128>(rms_q16));
    if (weight_q16 != nullptr) {
      norm = (norm * static_cast<int64_t>(weight_q16[i])) >> kQ16Shift;
    }
    out_q16[i] = clamp_i32(norm);
  }
  return StatusCode::kOk;
}

void sincos_q16(int32_t angle_q16, int32_t& out_sin_q16,
                int32_t& out_cos_q16) noexcept {
  int64_t a = static_cast<int64_t>(angle_q16) % kTwoPiQ16;
  if (a < 0) a += kTwoPiQ16;

  if (a <= kPiQ16) {
    out_sin_q16 = sin_half_period_q16(a);
  } else {
    out_sin_q16 = -sin_half_period_q16(a - kPiQ16);
  }

  int64_t b = a + kHalfPiQ16;
  if (b >= kTwoPiQ16) b -= kTwoPiQ16;
  if (b <= kPiQ16) {
    out_cos_q16 = sin_half_period_q16(b);
  } else {
    out_cos_q16 = -sin_half_period_q16(b - kPiQ16);
  }
}

StatusCode apply_rope_q16(int32_t* vec_q16, std::size_t head_dim,
                          uint32_t position, int32_t base_inv_freq_q16) noexcept {
  if (head_dim == 0) return StatusCode::kOk;
  if (vec_q16 == nullptr || (head_dim % 2u) != 0) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t pairs = head_dim / 2u;
  int64_t freq = base_inv_freq_q16;
  for (std::size_t i = 0; i < pairs; ++i) {
    const int64_t angle = (freq * static_cast<int64_t>(position)) % kTwoPiQ16;
    int32_t s = 0;
    int32_t c = 0;
    sincos_q16(static_cast<int32_t>(angle), s, c);
    const int64_t x0 = vec_q16[2u * i];
    const int64_t x1 = vec_q16[2u * i + 1u];
    const int64_t y0 = (x0 * c - x1 * s) >> kQ16Shift;
    const int64_t y1 = (x0 * s + x1 * c) >> kQ16Shift;
    vec_q16[2u * i] = clamp_i32(y0);
    vec_q16[2u * i + 1u] = clamp_i32(y1);
    freq = std::max<int64_t>(1, (freq * 48) / 64);
  }
  return StatusCode::kOk;
}

int32_t silu_q16(int32_t x_q16) noexcept {
  // Deterministic piecewise-linear sigmoid(x) on [-4, +4] in Q16.16:
  // sig(x) = 0 for x <= -4, 1 for x >= 4, else 0.5 + x/8.
  constexpr int64_t kFour = 4LL * kQ16One;
  const int64_t x = x_q16;
  int64_t sig = 0;
  if (x <= -kFour) {
    sig = 0;
  } else if (x >= kFour) {
    sig = kQ16One;
  } else {
    sig = (kQ16One / 2) + (x / 8);
  }
  return clamp_i32((x * sig) >> kQ16Shift);
}

StatusCode swiglu_ternary_q16(const uint8_t* w_gate, std::size_t w_gate_len,
                              const uint8_t* w_up, std::size_t w_up_len,
                              const uint8_t* w_down, std::size_t w_down_len,
                              std::size_t dim, std::size_t hidden_dim,
                              const int32_t* x_q16, BackendKind backend,
                              int32_t* out_q16) noexcept {
  if (dim == 0 || hidden_dim == 0) return StatusCode::kOk;
  if (!w_gate || !w_up || !w_down || !x_q16 || !out_q16) {
    return StatusCode::kInvalidArg;
  }

  std::vector<int8_t> x_i8(dim, 0);
  int32_t x_scale = 0;
  StatusCode st = quantize_q16_to_i8(x_q16, dim, x_i8.data(), x_scale);
  if (st != StatusCode::kOk) return st;

  std::vector<int64_t> gate_acc(hidden_dim, 0);
  std::vector<int64_t> up_acc(hidden_dim, 0);
  auto run_gemv = [&](const uint8_t* w, std::size_t wl, std::size_t r,
                      std::size_t c, const int8_t* x, int64_t* y) {
    if (backend == BackendKind::kNeon) {
      return gemv_neon(w, wl, r, c, x, c, y, r);
    }
    return gemv_scalar(w, wl, r, c, x, c, y, r);
  };
  st = run_gemv(w_gate, w_gate_len, hidden_dim, dim, x_i8.data(),
                gate_acc.data());
  if (st != StatusCode::kOk) return st;
  st = run_gemv(w_up, w_up_len, hidden_dim, dim, x_i8.data(), up_acc.data());
  if (st != StatusCode::kOk) return st;

  std::vector<int32_t> mid_q16(hidden_dim, 0);
  for (std::size_t i = 0; i < hidden_dim; ++i) {
    const int64_t g = (gate_acc[i] * x_scale) / 127;
    const int64_t u = (up_acc[i] * x_scale) / 127;
    const int32_t sg = silu_q16(clamp_i32(g));
    mid_q16[i] = clamp_i32((static_cast<int64_t>(sg) * u) >> kQ16Shift);
  }

  std::vector<int8_t> m_i8(hidden_dim, 0);
  int32_t m_scale = 0;
  st = quantize_q16_to_i8(mid_q16.data(), hidden_dim, m_i8.data(), m_scale);
  if (st != StatusCode::kOk) return st;

  std::vector<int64_t> down_acc(dim, 0);
  st = run_gemv(w_down, w_down_len, dim, hidden_dim, m_i8.data(),
                down_acc.data());
  if (st != StatusCode::kOk) return st;
  for (std::size_t i = 0; i < dim; ++i) {
    out_q16[i] = clamp_i32((down_acc[i] * m_scale) / 127);
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
