#pragma once

#include "bitflow/status.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>

namespace bitflow {

// Pure-integer round-to-nearest-even division for positive denominator.
int64_t div_round_even_i64(int64_t num, int64_t den) noexcept;

// Checked int64 addition/subtraction returning false on overflow.
bool checked_add_i64(int64_t a, int64_t b, int64_t& out) noexcept;
bool checked_sub_i64(int64_t a, int64_t b, int64_t& out) noexcept;
bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept;

// Deterministic Q16.16 absmax quantization to symmetric int8 [-127, 127].
// Returns the Q16.16 scale (such that x_q16 ~= q * scale_q16 / 127).
StatusCode quantize_q16_to_i8(const int32_t* x_q16, std::size_t n,
                              int8_t* out_i8, int32_t& out_scale_q16) noexcept;

// Exact integer Kulisch-style superaccumulator.
class SuperAccumulator {
 public:
  constexpr SuperAccumulator() noexcept : value_(0), overflow_(false) {}

  void reset() noexcept {
    value_ = 0;
    overflow_ = false;
  }

  void add(int64_t delta) noexcept {
    int64_t next = 0;
    if (!checked_add_i64(value_, delta, next)) {
      overflow_ = true;
      return;
    }
    value_ = next;
  }

  void sub(int64_t delta) noexcept {
    int64_t next = 0;
    if (!checked_sub_i64(value_, delta, next)) {
      overflow_ = true;
      return;
    }
    value_ = next;
  }

  int64_t value() const noexcept { return value_; }
  bool overflowed() const noexcept { return overflow_; }

  // Deterministic shift-scale epilogue: out = round_even(value * scale_q16 / 2^16).
  StatusCode epilogue_q16(int32_t scale_q16, int32_t shift,
                          int32_t& out) const noexcept;

 private:
  int64_t value_;
  bool overflow_;
};

}  // namespace bitflow
