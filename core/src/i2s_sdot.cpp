#include "bitflow/i2s_sdot.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace bitflow {

namespace {

constexpr std::size_t kFlushBlocks = 256u;  // 16384 trits; max abs << INT32_MAX

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

inline uint8_t encode_trit_i2s(int8_t t) noexcept {
  return static_cast<uint8_t>(static_cast<uint8_t>(t) & 0x03u);
}

void exec_i2s_rows(const I2sMatrix& mat, std::size_t r_begin, std::size_t r_end,
                   const int8_t* x_aligned, std::size_t n_blocks,
                   int64_t* y) noexcept {
  const std::size_t rb = mat.row_bytes;
  const uint8_t* base_w = mat.data.data();

#if defined(__ARM_FEATURE_DOTPROD)
  std::size_t r = r_begin;
  for (; r + 4u <= r_end; r += 4u) {
    const uint8_t* w0 = base_w + (r + 0u) * rb;
    const uint8_t* w1 = base_w + (r + 1u) * rb;
    const uint8_t* w2 = base_w + (r + 2u) * rb;
    const uint8_t* w3 = base_w + (r + 3u) * rb;
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

    for (std::size_t b0 = 0; b0 < n_blocks; b0 += kFlushBlocks) {
      const std::size_t bend = std::min(n_blocks, b0 + kFlushBlocks);
      int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
      int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
      for (std::size_t b = b0; b < bend; ++b) {
        const int8_t* xp = x_aligned + b * kI2sBlockCols;
        const std::size_t off = b * kI2sBlockBytes;
        const int8x16_t x0 = vld1q_s8(xp + 0);
        const int8x16_t x1 = vld1q_s8(xp + 16);
        const int8x16_t x2 = vld1q_s8(xp + 32);
        const int8x16_t x3 = vld1q_s8(xp + 48);

        const int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(w0 + off));
        const int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(w1 + off));
        const int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(w2 + off));
        const int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(w3 + off));

        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 6), 6), x0);
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 4), 6), x1);
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 2), 6), x2);
        a0 = vdotq_s32(a0, vshrq_n_s8(v0, 6), x3);

        a1 = vdotq_s32(a1, vshrq_n_s8(vshlq_n_s8(v1, 6), 6), x0);
        a1 = vdotq_s32(a1, vshrq_n_s8(vshlq_n_s8(v1, 4), 6), x1);
        a1 = vdotq_s32(a1, vshrq_n_s8(vshlq_n_s8(v1, 2), 6), x2);
        a1 = vdotq_s32(a1, vshrq_n_s8(v1, 6), x3);

        a2 = vdotq_s32(a2, vshrq_n_s8(vshlq_n_s8(v2, 6), 6), x0);
        a2 = vdotq_s32(a2, vshrq_n_s8(vshlq_n_s8(v2, 4), 6), x1);
        a2 = vdotq_s32(a2, vshrq_n_s8(vshlq_n_s8(v2, 2), 6), x2);
        a2 = vdotq_s32(a2, vshrq_n_s8(v2, 6), x3);

        a3 = vdotq_s32(a3, vshrq_n_s8(vshlq_n_s8(v3, 6), 6), x0);
        a3 = vdotq_s32(a3, vshrq_n_s8(vshlq_n_s8(v3, 4), 6), x1);
        a3 = vdotq_s32(a3, vshrq_n_s8(vshlq_n_s8(v3, 2), 6), x2);
        a3 = vdotq_s32(a3, vshrq_n_s8(v3, 6), x3);
      }
      s0 += static_cast<int64_t>(vaddvq_s32(a0));
      s1 += static_cast<int64_t>(vaddvq_s32(a1));
      s2 += static_cast<int64_t>(vaddvq_s32(a2));
      s3 += static_cast<int64_t>(vaddvq_s32(a3));
    }
    y[r + 0u] = s0;
    y[r + 1u] = s1;
    y[r + 2u] = s2;
    y[r + 3u] = s3;
  }

  for (; r < r_end; ++r) {
    const uint8_t* w0 = base_w + r * rb;
    int64_t s0 = 0;
    for (std::size_t b0 = 0; b0 < n_blocks; b0 += kFlushBlocks) {
      const std::size_t bend = std::min(n_blocks, b0 + kFlushBlocks);
      int32x4_t a0 = vdupq_n_s32(0);
      for (std::size_t b = b0; b < bend; ++b) {
        const int8_t* xp = x_aligned + b * kI2sBlockCols;
        const int8x16_t v0 =
            vld1q_s8(reinterpret_cast<const int8_t*>(w0 + b * kI2sBlockBytes));
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 6), 6), vld1q_s8(xp + 0));
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 4), 6), vld1q_s8(xp + 16));
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(v0, 2), 6), vld1q_s8(xp + 32));
        a0 = vdotq_s32(a0, vshrq_n_s8(v0, 6), vld1q_s8(xp + 48));
      }
      s0 += static_cast<int64_t>(vaddvq_s32(a0));
    }
    y[r] = s0;
  }
#else
  for (std::size_t r = r_begin; r < r_end; ++r) {
    const uint8_t* w = base_w + r * rb;
    int64_t sum = 0;
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const uint8_t* wb = w + b * kI2sBlockBytes;
      const int8_t* xp = x_aligned + b * kI2sBlockCols;
      int32_t acc = 0;
      for (std::size_t i = 0; i < kI2sBlockBytes; ++i) {
        const int8_t byte = static_cast<int8_t>(wb[i]);
        const int32_t t0 = static_cast<int8_t>(byte << 6) >> 6;
        const int32_t t1 = static_cast<int8_t>(byte << 4) >> 6;
        const int32_t t2 = static_cast<int8_t>(byte << 2) >> 6;
        const int32_t t3 = byte >> 6;
        acc += t0 * xp[i] + t1 * xp[i + 16u] + t2 * xp[i + 32u] +
               t3 * xp[i + 48u];
      }
      sum += static_cast<int64_t>(acc);
    }
    y[r] = sum;
  }
#endif
}

const int8_t* prepare_x_padded(const int8_t* x, std::size_t cols,
                               std::size_t n_blocks,
                               std::vector<int8_t>& scratch) {
  const std::size_t padded_cols = n_blocks * kI2sBlockCols;
  if (padded_cols == cols) return x;
  if (scratch.size() < padded_cols) scratch.resize(padded_cols);
  std::memcpy(scratch.data(), x, cols);
  std::memset(scratch.data() + cols, 0, padded_cols - cols);
  return scratch.data();
}

}  // namespace

StatusCode trit5_to_i2s_tile(const uint8_t* trit5_row, std::size_t cols,
                             uint8_t* i2s_row_out) noexcept {
  if (cols == 0) return StatusCode::kOk;
  if (!trit5_row || !i2s_row_out) return StatusCode::kInvalidArg;
  const std::size_t out_bytes = i2s_row_bytes(cols);
  std::memset(i2s_row_out, 0, out_bytes);
  const std::size_t kg = packed_row_bytes(cols);
  for (std::size_t g = 0; g < kg; ++g) {
    const uint8_t code = trit5_row[g];
    if (!is_valid_trit5_byte(code)) return StatusCode::kInvalidEncoding;
    const auto& trits = kTrit5DecodeLut[code];
    const std::size_t base_col = g * kTritsPerByte;
    for (std::size_t k = 0; k < kTritsPerByte && base_col + k < cols; ++k) {
      const std::size_t col = base_col + k;
      const std::size_t blk = col / kI2sBlockCols;
      const std::size_t rem = col % kI2sBlockCols;
      const std::size_t lane = rem & 15u;
      const std::size_t shift = (rem >> 4) * 2u;
      i2s_row_out[blk * kI2sBlockBytes + lane] |=
          static_cast<uint8_t>(encode_trit_i2s(trits[k]) << shift);
    }
  }
  return StatusCode::kOk;
}

StatusCode build_i2s_matrix(const uint8_t* trit5_packed, std::size_t rows,
                            std::size_t cols, I2sMatrix& out) {
  out = I2sMatrix{};
  out.rows = rows;
  out.cols = cols;
  out.row_bytes = i2s_row_bytes(cols);
  if (rows == 0 || cols == 0) return StatusCode::kOk;
  if (!trit5_packed) return StatusCode::kInvalidArg;
  std::size_t total = 0;
  if (!checked_mul_sz(rows, out.row_bytes, total)) return StatusCode::kOverflow;
  out.data.assign(total, 0u);
  const std::size_t kg = packed_row_bytes(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    const StatusCode st = trit5_to_i2s_tile(trit5_packed + r * kg, cols,
                                            out.data.data() + r * out.row_bytes);
    if (st != StatusCode::kOk) {
      out = I2sMatrix{};
      return st;
    }
  }
  return StatusCode::kOk;
}

StatusCode gemv_i2s_sdot(const I2sMatrix& mat, const int8_t* x,
                         std::size_t x_len, int64_t* y, std::size_t y_len) {
  if (mat.rows == 0 || mat.cols == 0) {
    if (mat.rows > 0 && y && y_len >= mat.rows) {
      std::memset(y, 0, mat.rows * sizeof(int64_t));
    }
    return StatusCode::kOk;
  }
  if (!x || !y) return StatusCode::kInvalidArg;
  if (x_len < mat.cols || y_len < mat.rows) return StatusCode::kOutOfRange;
  const std::size_t n_blocks = mat.row_bytes / kI2sBlockBytes;
  if (mat.data.size() < mat.rows * mat.row_bytes) return StatusCode::kOutOfRange;
  thread_local std::vector<int8_t> x_scratch;
  const int8_t* xp = prepare_x_padded(x, mat.cols, n_blocks, x_scratch);
  exec_i2s_rows(mat, 0, mat.rows, xp, n_blocks, y);
  return StatusCode::kOk;
}

StatusCode gemv_i2s_mt(const I2sMatrix& mat, const int8_t* x, std::size_t x_len,
                       int64_t* y, std::size_t y_len, ThreadPool& pool) {
  if (mat.rows == 0 || mat.cols == 0) {
    if (mat.rows > 0 && y && y_len >= mat.rows) {
      std::memset(y, 0, mat.rows * sizeof(int64_t));
    }
    return StatusCode::kOk;
  }
  if (!x || !y) return StatusCode::kInvalidArg;
  if (x_len < mat.cols || y_len < mat.rows) return StatusCode::kOutOfRange;
  const std::size_t n_blocks = mat.row_bytes / kI2sBlockBytes;
  if (mat.data.size() < mat.rows * mat.row_bytes) return StatusCode::kOutOfRange;
  thread_local std::vector<int8_t> x_scratch;
  const int8_t* xp = prepare_x_padded(x, mat.cols, n_blocks, x_scratch);
  if (pool.num_threads() <= 1 || mat.rows <= 32u) {
    exec_i2s_rows(mat, 0, mat.rows, xp, n_blocks, y);
    return StatusCode::kOk;
  }
  const std::size_t chunk =
      std::max<std::size_t>(16u, (mat.rows / (pool.num_threads() * 4u)) & ~std::size_t{3u});
  pool.parallel_for_dynamic(mat.rows, chunk, [&](std::size_t rb, std::size_t re) {
    exec_i2s_rows(mat, rb, re, xp, n_blocks, y);
  });
  return StatusCode::kOk;
}

}  // namespace bitflow
