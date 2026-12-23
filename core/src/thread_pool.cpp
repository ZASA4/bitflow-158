#include "bitflow/thread_pool.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <limits>

namespace bitflow {

namespace {

constexpr int kSpinIters = 128;

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

inline void spin_pause() noexcept {
#if defined(__aarch64__) || defined(__arm64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
  asm volatile("pause" ::: "memory");
#endif
}

struct RowRangeCtx {
  std::size_t total;
  const std::function<void(std::size_t, std::size_t)>* fn;
};

void exec_row_range(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<RowRangeCtx*>(raw);
  const std::size_t total = ctx->total;
  const std::size_t parts = std::min(nthreads, total);
  if (tid >= parts) return;
  const std::size_t chunk = total / parts;
  const std::size_t rem = total % parts;
  const std::size_t begin = tid * chunk + std::min(tid, rem);
  const std::size_t end = begin + chunk + (tid < rem ? 1u : 0u);
  (*ctx->fn)(begin, end);
}

struct Tile16Ctx {
  const uint8_t* tile16;
  std::size_t k_groups;
  std::size_t rows;
  std::size_t n_tiles;
  const LutArena* arena;
  int64_t* y;
  std::atomic<uint32_t> first_err{static_cast<uint32_t>(StatusCode::kOk)};
};

void exec_tile16_gemv(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<Tile16Ctx*>(raw);
  const std::size_t parts = std::min(nthreads, ctx->n_tiles);
  if (tid >= parts) return;
  const std::size_t chunk = ctx->n_tiles / parts;
  const std::size_t rem = ctx->n_tiles % parts;
  const std::size_t begin = tid * chunk + std::min(tid, rem);
  const std::size_t end = begin + chunk + (tid < rem ? 1u : 0u);
  const StatusCode st = gemv_neon_tile16_range(
      ctx->tile16, ctx->k_groups, ctx->rows, begin, end, *ctx->arena, ctx->y);
  if (st != StatusCode::kOk) {
    uint32_t expected = static_cast<uint32_t>(StatusCode::kOk);
    ctx->first_err.compare_exchange_strong(expected, static_cast<uint32_t>(st),
                                           std::memory_order_acq_rel);
  }
}

struct LegacyGemvCtx {
  const uint8_t* w_packed;
  std::size_t rbytes, rows, cols;
  const int8_t* x;
  int64_t* y;
  std::atomic<uint32_t> first_err{static_cast<uint32_t>(StatusCode::kOk)};
};

void exec_legacy_gemv(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<LegacyGemvCtx*>(raw);
  const std::size_t parts = std::min(nthreads, ctx->rows);
  if (tid >= parts) return;
  const std::size_t chunk = ctx->rows / parts;
  const std::size_t rem = ctx->rows % parts;
  const std::size_t begin = tid * chunk + std::min(tid, rem);
  const std::size_t end = begin + chunk + (tid < rem ? 1u : 0u);
  for (std::size_t r = begin; r < end; ++r) {
    int64_t val = 0;
    const StatusCode st = gemv_neon_row(ctx->w_packed + r * ctx->rbytes,
                                        ctx->rbytes, ctx->cols, ctx->x, val);
    if (st != StatusCode::kOk) {
      uint32_t expected = static_cast<uint32_t>(StatusCode::kOk);
      ctx->first_err.compare_exchange_strong(expected, static_cast<uint32_t>(st),
                                             std::memory_order_acq_rel);
      return;
    }
    ctx->y[r] = val;
  }
}

struct SubmittedCtx {
  const std::vector<std::function<void()>>* tasks;
};

void exec_submitted(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<SubmittedCtx*>(raw);
  const std::size_t n = ctx->tasks->size();
  for (std::size_t i = tid; i < n; i += nthreads) {
    (*ctx->tasks)[i]();
  }
}

}  // namespace

ThreadPool::ThreadPool(std::size_t num_threads) {
  if (num_threads == 0) {
    const unsigned hc = std::thread::hardware_concurrency();
    num_threads = hc > 0 ? static_cast<std::size_t>(hc) : 1u;
  }
  worker_count_ = std::max<std::size_t>(1u, num_threads);
  // Workers are indices [1 .. worker_count_-1]; calling thread executes index 0.
  slots_.reserve(worker_count_);
  for (std::size_t i = 0; i < worker_count_; ++i) {
    slots_.push_back(std::make_unique<WorkerSlot>());
  }
  if (worker_count_ > 1) {
    workers_.reserve(worker_count_ - 1);
    for (std::size_t tid = 1; tid < worker_count_; ++tid) {
      workers_.emplace_back([this, tid]() { worker_loop(tid); });
    }
  }
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_release);
  work_epoch_.fetch_add(1, std::memory_order_release);
  work_epoch_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
}

void ThreadPool::worker_loop(std::size_t tid) {
  uint64_t seen = 0;
  while (true) {
    uint64_t cur = work_epoch_.load(std::memory_order_acquire);
    if (cur == seen) {
      for (int s = 0; s < kSpinIters; ++s) {
        spin_pause();
        cur = work_epoch_.load(std::memory_order_acquire);
        if (cur != seen) break;
      }
    }
    while (cur == seen) {
      work_epoch_.wait(seen, std::memory_order_acquire);
      cur = work_epoch_.load(std::memory_order_acquire);
    }
    if (stop_.load(std::memory_order_acquire)) return;
    seen = cur;
    PartitionFn fn = current_fn_;
    void* ctx = current_ctx_;
    if (fn) fn(ctx, tid, worker_count_);
    slots_[tid]->done_epoch.store(seen, std::memory_order_release);
    slots_[tid]->done_epoch.notify_one();
  }
}

void ThreadPool::run_barrier(PartitionFn fn, void* ctx) {
  if (worker_count_ == 1) {
    fn(ctx, 0, 1);
    return;
  }
  std::lock_guard<std::mutex> dlk(dispatch_mu_);
  current_fn_ = fn;
  current_ctx_ = ctx;
  const uint64_t next = work_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  work_epoch_.notify_all();

  fn(ctx, 0, worker_count_);

  for (std::size_t tid = 1; tid < worker_count_; ++tid) {
    auto& done = slots_[tid]->done_epoch;
    if (done.load(std::memory_order_acquire) < next) {
      for (int s = 0; s < kSpinIters; ++s) {
        spin_pause();
        if (done.load(std::memory_order_acquire) >= next) break;
      }
    }
    uint64_t d = done.load(std::memory_order_acquire);
    while (d < next) {
      done.wait(d, std::memory_order_acquire);
      d = done.load(std::memory_order_acquire);
    }
  }
}

void ThreadPool::parallel_for_rows(
    std::size_t total_items,
    const std::function<void(std::size_t, std::size_t)>& fn) {
  if (total_items == 0) return;
  RowRangeCtx ctx{total_items, &fn};
  run_barrier(&exec_row_range, &ctx);
}

void ThreadPool::submit(std::function<void()> task) {
  std::lock_guard<std::mutex> lk(submit_mu_);
  submitted_.push_back(std::move(task));
}

void ThreadPool::wait_all() {
  std::vector<std::function<void()>> batch;
  {
    std::lock_guard<std::mutex> lk(submit_mu_);
    batch.swap(submitted_);
  }
  if (batch.empty()) return;
  SubmittedCtx ctx{&batch};
  run_barrier(&exec_submitted, &ctx);
}

StatusCode ThreadPool::gemv_parallel(const uint8_t* w_packed,
                                     std::size_t w_len, std::size_t rows,
                                     std::size_t cols, const int8_t* x,
                                     std::size_t x_len, int64_t* y,
                                     std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    if (rows > 0 && y && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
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
    if (rows > 0 && y && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
    return StatusCode::kOk;
  }
  if (!tile16 || !y) return StatusCode::kInvalidArg;
  const std::size_t kg = packed_row_bytes(cols);
  const std::size_t n_tiles = tile16_row_tiles(rows);
  std::size_t tk = 0, need = 0;
  if (!checked_mul_sz(n_tiles, kg, tk) ||
      !checked_mul_sz(tk, kTileRows, need)) {
    return StatusCode::kOverflow;
  }
  if (tile_len < need || y_len < rows) return StatusCode::kOutOfRange;
  Tile16Ctx ctx{tile16, kg, rows, n_tiles, &arena, y};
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
    if (rows > 0 && y && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
    return StatusCode::kOk;
  }
  if (!x || x_len < cols) return StatusCode::kInvalidArg;
  thread_local LutArena tls_arena;
  tls_arena.ensure_capacity(packed_row_bytes(cols));
#if defined(__aarch64__) || defined(__arm64__)
  const StatusCode st = tls_arena.build_split_only(x, cols);
#else
  const StatusCode st = tls_arena.build_lut243_only(x, cols);
#endif
  if (st != StatusCode::kOk) return st;
  return gemv_tile16_parallel(tile16, tile_len, rows, cols, tls_arena, y, y_len);
}

}  // namespace bitflow
