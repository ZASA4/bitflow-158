#include "bitflow/tile_layout.hpp"

#include <cstring>
#include <limits>

namespace bitflow {

namespace {

bool checked_mul3(std::size_t a, std::size_t b, std::size_t c,
                  std::size_t& out) noexcept {
  if (a == 0 || b == 0 || c == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  const std::size_t ab = a * b;
  if (ab > std::numeric_limits<std::size_t>::max() / c) return false;
  out = ab * c;
  return true;
}

}  // namespace

StatusCode pack_trit5_to_tile16(const uint8_t* src_packed, std::size_t src_len,
                                std::size_t rows, std::size_t cols,
                                uint8_t* dst, std::size_t dst_len) noexcept {
  if (rows == 0 || cols == 0) return StatusCode::kOk;
  if (!src_packed || !dst) return StatusCode::kInvalidArg;

  const std::size_t k_groups = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t need_src = 0;
  std::size_t need_dst = 0;
  if (!checked_mul3(rows, k_groups, 1u, need_src) ||
      !checked_mul3(n_tiles, k_groups, kTileRows, need_dst)) {
    return StatusCode::kOverflow;
  }
  if (src_len < need_src || dst_len < need_dst) {
    return StatusCode::kOutOfRange;
  }

  for (std::size_t t = 0; t < n_tiles; ++t) {
    const std::size_t r_base = t * kTileRows;
    const std::size_t valid_rows =
        (rows - r_base < kTileRows) ? (rows - r_base) : kTileRows;
    uint8_t* tile_ptr = dst + t * k_groups * kTileRows;

    if (valid_rows == kTileRows) {
      for (std::size_t g = 0; g < k_groups; ++g) {
        uint8_t* slice = tile_ptr + g * kTileRows;
        for (std::size_t lane = 0; lane < kTileRows; ++lane) {
          const uint8_t b = src_packed[(r_base + lane) * k_groups + g];
          if (!is_valid_trit5_byte(b)) return StatusCode::kInvalidEncoding;
          slice[lane] = b;
        }
      }
    } else {
      for (std::size_t g = 0; g < k_groups; ++g) {
        uint8_t* slice = tile_ptr + g * kTileRows;
        for (std::size_t lane = 0; lane < valid_rows; ++lane) {
          const uint8_t b = src_packed[(r_base + lane) * k_groups + g];
          if (!is_valid_trit5_byte(b)) return StatusCode::kInvalidEncoding;
          slice[lane] = b;
        }
        for (std::size_t lane = valid_rows; lane < kTileRows; ++lane) {
          slice[lane] = kTrit5ZeroByte;
        }
      }
    }
  }
  return StatusCode::kOk;
}

StatusCode unpack_tile16_to_trit5(const uint8_t* src_tile16,
                                  std::size_t src_len, std::size_t rows,
                                  std::size_t cols, uint8_t* dst,
                                  std::size_t dst_len) noexcept {
  if (rows == 0 || cols == 0) return StatusCode::kOk;
  if (!src_tile16 || !dst) return StatusCode::kInvalidArg;

  const std::size_t k_groups = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t need_src = 0;
  std::size_t need_dst = 0;
  if (!checked_mul3(n_tiles, k_groups, kTileRows, need_src) ||
      !checked_mul3(rows, k_groups, 1u, need_dst)) {
    return StatusCode::kOverflow;
  }
  if (src_len < need_src || dst_len < need_dst) {
    return StatusCode::kOutOfRange;
  }

  for (std::size_t t = 0; t < n_tiles; ++t) {
    const std::size_t r_base = t * kTileRows;
    const std::size_t valid_rows =
        (rows - r_base < kTileRows) ? (rows - r_base) : kTileRows;
    const uint8_t* tile_ptr = src_tile16 + t * k_groups * kTileRows;
    for (std::size_t g = 0; g < k_groups; ++g) {
      const uint8_t* slice = tile_ptr + g * kTileRows;
      for (std::size_t lane = 0; lane < kTileRows; ++lane) {
        const uint8_t b = slice[lane];
        if (!is_valid_trit5_byte(b)) return StatusCode::kInvalidEncoding;
        if (lane < valid_rows) {
          dst[(r_base + lane) * k_groups + g] = b;
        }
      }
    }
  }
  return StatusCode::kOk;
}

StatusCode validate_tile16_buffer(const uint8_t* data, std::size_t len,
                                  std::size_t rows, std::size_t cols) noexcept {
  if (rows == 0 || cols == 0) return StatusCode::kOk;
  if (!data) return StatusCode::kInvalidArg;
  const std::size_t k_groups = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t need = 0;
  if (!checked_mul3(n_tiles, k_groups, kTileRows, need)) {
    return StatusCode::kOverflow;
  }
  if (len < need) return StatusCode::kOutOfRange;
  return validate_trit5_buffer(data, need);
}

StatusCode build_tile16_matrix(const uint8_t* src_packed, std::size_t rows,
                               std::size_t cols, Tile16Matrix& out) {
  out.rows = rows;
  out.cols = cols;
  out.k_groups = packed_row_bytes(cols);
  out.row_tiles = tile16_row_tiles(rows);
  out.data.assign(out.row_tiles * out.k_groups * kTileRows, kTrit5ZeroByte);
  return pack_trit5_to_tile16(src_packed, rows * out.k_groups, rows, cols,
                              out.data.data(), out.data.size());
}

}  // namespace bitflow
