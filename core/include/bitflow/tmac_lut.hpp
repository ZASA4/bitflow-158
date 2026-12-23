#pragma once

#include "bitflow/status.hpp"
#include "bitflow/trit5.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

// Split-byte NEON hardware LUT per 5-trit group g covering x[5g .. 5g+4].
// For a trit5 byte b in [0, 242]:
//   q = div9_trit5(b) = (b * 57) >> 9   in [0, 26] (encodes trits t2, t3, t4)
//   r = b - 9 * q                        in [0, 8]  (encodes trits t0, t1)
// Exact two's-complement split for all int8 activations [-128, 127]:
//   sum27(q) = uint8(lo27[q]) + 256 * int8(hi27[q])  in [-384, 381]
//   sum9(r)  = uint8(lo9[r])  + 256 * int8(hi9[r])   in [-256, 254]
struct alignas(32) LutGroupSplit {
  uint8_t lo27[32];
  uint8_t hi27[32];
  uint8_t lo9[16];
  uint8_t hi9[16];
};
static_assert(sizeof(LutGroupSplit) == 96, "LutGroupSplit must be 96 bytes");

struct alignas(16) Lut243Group {
  int16_t v[243];
};

// Reusable zero-allocation scratchpad holding both split NEON LUTs and
// full 243-entry T-MAC LUTs, with range builders for parallel construction.
class LutArena {
 public:
  void ensure_capacity(std::size_t k_groups);

  StatusCode build_split_range(const int8_t* x, std::size_t cols,
                               std::size_t g_begin,
                               std::size_t g_end) noexcept;
  StatusCode build_lut243_range(const int8_t* x, std::size_t cols,
                                std::size_t g_begin,
                                std::size_t g_end) noexcept;

  StatusCode build_split_only(const int8_t* x, std::size_t cols) noexcept;
  StatusCode build_lut243_only(const int8_t* x, std::size_t cols) noexcept;
  StatusCode build_both(const int8_t* x, std::size_t cols) noexcept;

  std::size_t k_groups() const noexcept { return k_groups_; }
  const LutGroupSplit* split_data() const noexcept { return split_.data(); }
  const Lut243Group* lut243_data() const noexcept { return lut243_.data(); }

 private:
  std::size_t k_groups_ = 0;
  std::vector<LutGroupSplit> split_;
  std::vector<Lut243Group> lut243_;
};

}  // namespace bitflow
