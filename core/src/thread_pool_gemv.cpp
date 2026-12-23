#include "bitflow/thread_pool.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <limits>

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

struct LutBuildCtx {
  LutArena* arena;
  const int8_t* x;
  std::size_t cols;
  std::size_t kg;
  std::atomic<uint32_t> first_err{static_cast<uint32_t>(StatusCode::kOk)};
};

void exec_lut_build(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<LutBuildCtx*>(raw);
  const std::size_t parts = std::min(nthreads, ctx->kg);
  if (tid >= parts) return;
  const std::size_t chunk = ctx->kg / parts, rem = ctx->kg % parts;
  const std::size_t begin = tid * chunk + std::min(tid, rem);
  const std::size_t end = begin + chunk + (tid < rem ? 1u : 0u);
#if defined(__aarch64__) || defined(__arm64__)
  const StatusCode st =
      ctx->arena->build_split_range(ctx->x, ctx->cols, begin, end);
#else
  const StatusCode st =
      ctx->arena->build_lut243_range(ctx->x, ctx->cols, begin, end);
#endif
  if (st != StatusCode::kOk) {
    uint32_t exp = static_cast<uint32_t>(StatusCode::kOk);
    ctx->first_err.compare_exchange_strong(exp, static_cast<uint32_t>(st),
                                           std::memory_order_acq_rel);
  }
}

struct Tile16Ctx {
  const uint8_t* tile16;
  std::size_t k_groups, rows, n_tiles, chunk_tiles;
  const LutArena* arena;
  int64_t* y;
  alignas(64) std::atomic<std::size_t> next_tile{0};
  alignas(64) std::atomic<uint32_t> first_err{
      static_cast<uint32_t>(StatusCode::kOk)};
};

void exec_tile16_gemv(void* raw, std::size_t, std::size_t) {
  auto* ctx = static_cast<Tile16Ctx*>(raw);
  while (true) {
    const std::size_t begin =
        ctx->next_tile.fetch_add(ctx->chunk_tiles, std::memory_order_relaxed);
    if (begin >= ctx->n_tiles) break;
    const std::size_t end = std::min(begin + ctx->chunk_tiles, ctx->n_tiles);
    const StatusCode st = gemv_neon_tile16_range(
        ctx->tile16, ctx->k_groups, ctx->rows, begin, end, *ctx->arena, ctx->y);
    if (st != StatusCode::kOk) {
      uint32_t exp = static_cast<uint32_t>(StatusCode::kOk);
      ctx->first_err.compare_exchange_strong(exp, static_cast<uint32_t>(st),
                                             std::memory_order_acq_rel);
      return;
    }
  }
}

struct LegacyGemvCtx {
  const uint8_t* w_packed;
  std::size_t rbytes, rows, cols;
  const int8_t* x;
  int64_t* y;
  alignas(64) std::atomic<std::size_t> next_row{0};
  alignas(64) std::atomic<uint32_t> first_err{
      static_cast<uint32_t>(StatusCode::kOk)};
};

void exec_legacy_gemv(void* raw, std::size_t, std::size_t) {
  auto* ctx = static_cast<LegacyGemvCtx*>(raw);
  constexpr std::size_t kRowChunk = 16u;
  while (true) {
    const std::size_t begin =
        ctx->next_row.fetch_add(kRowChunk, std::memory_order_relaxed);
    if (begin >= ctx->rows) break;
    const std::size_t end = std::min(begin + kRowChunk, ctx->rows);
    for (std::size_t r = begin; r < end; ++r) {
      int64_t val = 0;
      const StatusCode st = gemv_neon_row(ctx->w_packed + r * ctx->rbytes,
                                          ctx->rbytes, ctx->cols, ctx->x, val);
      if (st != StatusCode::kOk) {
        uint32_t exp = static_cast<uint32_t>(StatusCode::kOk);
        ctx->first_err.compare_exchange_strong(exp, static_cast<uint32_t>(st),
                                               std::memory_order_acq_rel);
        return;
      }
      ctx->y[r] = val;
    }
  }
}

}  // namespace

StatusCode ThreadPool::build_lut_parallel(LutArena& arena, const int8_t* x,
                                          std::size_t cols) {
  if (cols == 0) { arena.ensure_capacity(0); return StatusCode::kOk; }
  if (!x) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  arena.ensure_capacity(kg);
  if (worker_count_ <= 1 || kg < 256u) {
#if defined(__aarch64__) || defined(__arm64__)
    return arena.build_split_only(x, cols);
#else
    return arena.build_lut243_only(x, cols);
#endif
  }
  LutBuildCtx ctx{&arena, x, cols, kg};
  run_barrier(&exec_lut_build, &ctx);
  return static_cast<StatusCode>(ctx.first_err.load(std::memory_order_acquire));
}

void ThreadPool::gemv_zero_out(std::size_t rows, int64_t* y,
                               std::size_t y_len) noexcept {
  if (rows > 0 && y && y_len >= rows) {
    for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
  }
}

StatusCode ThreadPool::gemv_parallel(const uint8_t* w_packed, std::size_t w_len,
                                     std::size_t rows, std::size_t cols,
                                     const int8_t* x, std::size_t x_len,
                                     int64_t* y, std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    gemv_zero_out(rows, y, y_len);
    return StatusCode::kOk;
  }
  if (!w_packed || !x || !y) return StatusCode::kInvalidArg;
  const std::size_t rbytes = packed_row_bytes(cols);
  std::size_t need_w = 0;
  if (!checked_mul_sz(rows, rbytes, need_w)) return StatusCode::kOverflow;
  if (w_len < need_w || x_len < cols || y_len < rows) {
    return StatusCode::kOutOfRange;
  }
  LegacyGemvCtx ctx{w_packed, rbytes, rows, cols, x, y};
  run_barrier(&exec_legacy_gemv, &ctx);
  return static_cast<StatusCode>(ctx.first_err.load(std::memory_order_acquire));
}

StatusCode ThreadPool::gemv_tile16_parallel(const uint8_t* tile16,
                                            std::size_t tile_len,
                                            std::size_t rows, std::size_t cols,
                                            const LutArena& arena, int64_t* y,
                                            std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    gemv_zero_out(rows, y, y_len);
    return StatusCode::kOk;
  }
  if (!tile16 || !y) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t tk = 0, need = 0;
  if (!checked_mul_sz(n_tiles, kg, tk) || !checked_mul_sz(tk, kTileRows, need)) {
    return StatusCode::kOverflow;
  }
  if (tile_len < need || y_len < rows) return StatusCode::kOutOfRange;
  // Claim 4-tile (64-row) quad-tile macro-blocks on large matrices to keep
  // M3 Pro P-cores saturated while eliminating E-core tail stragglers.
  const std::size_t chunk_tiles =
      std::max<std::size_t>(1u, std::min<std::size_t>(4u, n_tiles / (worker_count_ * 4u)));
  Tile16Ctx ctx{tile16, kg, rows, n_tiles, chunk_tiles, &arena, y};
  run_barrier(&exec_tile16_gemv, &ctx);
  return static_cast<StatusCode>(ctx.first_err.load(std::memory_order_acquire));
}

StatusCode ThreadPool::gemv_tile16_parallel_x(const uint8_t* tile16,
                                              std::size_t tile_len,
                                              std::size_t rows,
                                              std::size_t cols, const int8_t* x,
                                              std::size_t x_len, int64_t* y,
                                              std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    gemv_zero_out(rows, y, y_len);
    return StatusCode::kOk;
  }
  if (!x || x_len < cols) return StatusCode::kInvalidArg;
  thread_local LutArena tls_arena;
  const StatusCode st = build_lut_parallel(tls_arena, x, cols);
  if (st != StatusCode::kOk) return st;
  return gemv_tile16_parallel(tile16, tile_len, rows, cols, tls_arena, y, y_len);
}

}  // namespace bitflow
