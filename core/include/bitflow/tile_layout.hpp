#pragma once

#include "bitflow/status.hpp"
#include "bitflow/trit5.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

// 121 = 1*1 + 1*3 + 1*9 + 1*27 + 1*81 -> encodes all-zero trits (0,0,0,0,0).
inline constexpr uint8_t kTrit5ZeroByte = 121u;
inline constexpr std::size_t kTileRows = 16u;

// Exact division-free Base-3 decomposition for all valid trit5 bytes [0, 242]:
//   q = (b * 57) >> 9 == b / 9   in [0, 26]
//   r = b - 9 * q     == b % 9   in [0, 8]
constexpr uint8_t div9_trit5(uint8_t b) noexcept {
  return static_cast<uint8_t>((static_cast<uint16_t>(b) * 57u) >> 9);
}

constexpr uint8_t mod9_trit5(uint8_t b) noexcept {
  return static_cast<uint8_t>(b - 9u * div9_trit5(b));
}

constexpr std::size_t tile16_row_tiles(std::size_t rows) noexcept {
  return (rows + kTileRows - 1u) / kTileRows;
}

constexpr std::size_t tile16_byte_size(std::size_t rows,
                                       std::size_t cols) noexcept {
  return tile16_row_tiles(rows) * packed_row_bytes(cols) * kTileRows;
}

// Cache-line aligned TILE16 interleaved trit5 weight container.
// Layout: data[(tile * k_groups + g) * 16 + lane] holds row (tile*16+lane),
// group g (covering columns [5*g .. 5*g+4]). Trailing rows padded with 121.
struct Tile16Matrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t k_groups = 0;
  std::size_t row_tiles = 0;
  std::vector<uint8_t> data;
};

StatusCode pack_trit5_to_tile16(const uint8_t* src_packed, std::size_t src_len,
                                std::size_t rows, std::size_t cols,
                                uint8_t* dst, std::size_t dst_len) noexcept;

StatusCode unpack_tile16_to_trit5(const uint8_t* src_tile16,
                                  std::size_t src_len, std::size_t rows,
                                  std::size_t cols, uint8_t* dst,
                                  std::size_t dst_len) noexcept;

StatusCode validate_tile16_buffer(const uint8_t* data, std::size_t len,
                                  std::size_t rows, std::size_t cols) noexcept;

StatusCode build_tile16_matrix(const uint8_t* src_packed, std::size_t rows,
                               std::size_t cols, Tile16Matrix& out);

}  // namespace bitflow
