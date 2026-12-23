#include "bitflow/thread_pool.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <limits>

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

}  // namespace

ThreadPool::ThreadPool(std::size_t num_threads) {
  if (num_threads == 0) {
    const unsigned hc = std::thread::hardware_concurrency();
    num_threads = hc > 0 ? static_cast<std::size_t>(hc) : 1u;
  }
  worker_count_ = std::max<std::size_t>(1u, num_threads);
  queues_.reserve(worker_count_);
  for (std::size_t i = 0; i < worker_count_; ++i) {
    queues_.push_back(std::make_unique<WorkerQueue>());
  }
  if (worker_count_ > 1) {
    workers_.reserve(worker_count_);
    for (std::size_t i = 0; i < worker_count_; ++i) {
      workers_.emplace_back([this, i]() { worker_loop(i); });
    }
  }
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(wake_mu_);
    wake_cv_.notify_all();
  }
  for (auto& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
}

bool ThreadPool::pop_task(std::size_t worker_id, std::function<void()>& out) {
  {
    std::lock_guard<std::mutex> lk(queues_[worker_id]->mu);
    if (!queues_[worker_id]->tasks.empty()) {
      out = std::move(queues_[worker_id]->tasks.front());
      queues_[worker_id]->tasks.pop_front();
      return true;
    }
  }
  // Steal from sibling queues starting at next neighbor.
  for (std::size_t offset = 1; offset < worker_count_; ++offset) {
    const std::size_t victim = (worker_id + offset) % worker_count_;
    std::lock_guard<std::mutex> lk(queues_[victim]->mu);
    if (!queues_[victim]->tasks.empty()) {
      out = std::move(queues_[victim]->tasks.back());
      queues_[victim]->tasks.pop_back();
      return true;
    }
  }
  return false;
}

void ThreadPool::worker_loop(std::size_t worker_id) {
  while (true) {
    std::function<void()> task;
    if (pop_task(worker_id, task)) {
      task();
      if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(done_mu_);
        done_cv_.notify_all();
      }
      continue;
    }
    std::unique_lock<std::mutex> lk(wake_mu_);
    if (stop_.load(std::memory_order_acquire)) {
      return;
    }
    wake_cv_.wait(lk, [this]() {
      return stop_.load(std::memory_order_acquire) ||
             pending_.load(std::memory_order_acquire) > 0;
    });
  }
}

void ThreadPool::submit(std::function<void()> task) {
  if (worker_count_ == 1) {
    task();
    return;
  }
  pending_.fetch_add(1, std::memory_order_release);
  const std::size_t idx =
      next_queue_.fetch_add(1, std::memory_order_relaxed) % worker_count_;
  {
    std::lock_guard<std::mutex> lk(queues_[idx]->mu);
    queues_[idx]->tasks.push_back(std::move(task));
  }
  std::lock_guard<std::mutex> lk(wake_mu_);
  wake_cv_.notify_one();
}

void ThreadPool::wait_all() {
  if (worker_count_ == 1) {
    return;
  }
  std::unique_lock<std::mutex> lk(done_mu_);
  done_cv_.wait(
      lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
}

void ThreadPool::parallel_for_rows(
    std::size_t total_rows,
    const std::function<void(std::size_t, std::size_t)>& fn) {
  if (total_rows == 0) {
    return;
  }
  if (worker_count_ == 1 || total_rows == 1) {
    fn(0, total_rows);
    return;
  }
  const std::size_t parts = std::min(worker_count_, total_rows);
  const std::size_t chunk = total_rows / parts;
  const std::size_t rem = total_rows % parts;
  std::size_t start = 0;
  for (std::size_t p = 0; p < parts; ++p) {
    const std::size_t len = chunk + (p < rem ? 1u : 0u);
    const std::size_t end = start + len;
    submit([&fn, start, end]() { fn(start, end); });
    start = end;
  }
  wait_all();
}

StatusCode ThreadPool::gemv_parallel(const uint8_t* w_packed,
                                     std::size_t w_len, std::size_t rows,
                                     std::size_t cols, const int8_t* x,
                                     std::size_t x_len, int64_t* y,
                                     std::size_t y_len) {
  if (rows == 0 || cols == 0) {
    if (rows > 0 && y != nullptr && y_len >= rows) {
      for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
    }
    return StatusCode::kOk;
  }
  if (w_packed == nullptr || x == nullptr || y == nullptr) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t rbytes = packed_row_bytes(cols);
  std::size_t need_w = 0;
  if (!checked_mul_sz(rows, rbytes, need_w)) {
    return StatusCode::kOverflow;
  }
  if (w_len < need_w || x_len < cols || y_len < rows) {
    return StatusCode::kOutOfRange;
  }

  std::atomic<uint32_t> first_err{static_cast<uint32_t>(StatusCode::kOk)};
  parallel_for_rows(rows, [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r) {
      int64_t val = 0;
      const StatusCode st =
          gemv_neon_row(w_packed + r * rbytes, rbytes, cols, x, val);
      if (st != StatusCode::kOk) {
        uint32_t expected = static_cast<uint32_t>(StatusCode::kOk);
        first_err.compare_exchange_strong(expected, static_cast<uint32_t>(st),
                                          std::memory_order_acq_rel);
        return;
      }
      y[r] = val;
    }
  });
  return static_cast<StatusCode>(first_err.load(std::memory_order_acquire));
}

}  // namespace bitflow
