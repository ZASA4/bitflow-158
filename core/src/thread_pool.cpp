#include "bitflow/thread_pool.hpp"

#include <algorithm>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace bitflow {

namespace {

constexpr int kSpinIters = 512;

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
  const std::size_t parts = std::min(nthreads, ctx->total);
  if (tid >= parts) return;
  const std::size_t chunk = ctx->total / parts, rem = ctx->total % parts;
  const std::size_t begin = tid * chunk + std::min(tid, rem);
  const std::size_t end = begin + chunk + (tid < rem ? 1u : 0u);
  (*ctx->fn)(begin, end);
}

struct DynRangeCtx {
  std::size_t total;
  std::size_t chunk;
  const std::function<void(std::size_t, std::size_t)>* fn;
  alignas(64) std::atomic<std::size_t> next{0};
};

void exec_dyn_range(void* raw, std::size_t, std::size_t) {
  auto* ctx = static_cast<DynRangeCtx*>(raw);
  while (true) {
    const std::size_t begin =
        ctx->next.fetch_add(ctx->chunk, std::memory_order_relaxed);
    if (begin >= ctx->total) break;
    const std::size_t end = std::min(begin + ctx->chunk, ctx->total);
    (*ctx->fn)(begin, end);
  }
}

struct SubmittedCtx {
  const std::vector<std::function<void()>>* tasks;
};

void exec_submitted(void* raw, std::size_t tid, std::size_t nthreads) {
  auto* ctx = static_cast<SubmittedCtx*>(raw);
  for (std::size_t i = tid; i < ctx->tasks->size(); i += nthreads) {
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
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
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
    if (current_fn_) current_fn_(current_ctx_, tid, worker_count_);
    slots_[tid]->done_epoch.store(seen, std::memory_order_release);
    slots_[tid]->done_epoch.notify_one();
  }
}

void ThreadPool::run_barrier(PartitionFn fn, void* ctx) {
  if (worker_count_ == 1) { fn(ctx, 0, 1); return; }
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
    for (uint64_t d = done.load(std::memory_order_acquire); d < next;
         d = done.load(std::memory_order_acquire)) {
      done.wait(d, std::memory_order_acquire);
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

void ThreadPool::parallel_for_dynamic(
    std::size_t total_items, std::size_t chunk_size,
    const std::function<void(std::size_t, std::size_t)>& fn) {
  if (total_items == 0) return;
  DynRangeCtx ctx{total_items, std::max<std::size_t>(1u, chunk_size), &fn};
  run_barrier(&exec_dyn_range, &ctx);
}

void ThreadPool::submit(std::function<void()> task) {
  std::lock_guard<std::mutex> lk(submit_mu_);
  submitted_.push_back(std::move(task));
}

void ThreadPool::wait_all() {
  std::vector<std::function<void()>> batch;
  { std::lock_guard<std::mutex> lk(submit_mu_); batch.swap(submitted_); }
  if (batch.empty()) return;
  SubmittedCtx ctx{&batch};
  run_barrier(&exec_submitted, &ctx);
}

}  // namespace bitflow
