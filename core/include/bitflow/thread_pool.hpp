#pragma once

#include "bitflow/status.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace bitflow {

// Deterministic C++20 work-stealing thread pool with static row partitioning
// for GEMV/GEMM so accumulation order is invariant across thread counts.
class ThreadPool {
 public:
  explicit ThreadPool(std::size_t num_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  std::size_t num_threads() const noexcept { return worker_count_; }

  // Dispatches [0, total_rows) across deterministic static partitions.
  void parallel_for_rows(
      std::size_t total_rows,
      const std::function<void(std::size_t row_begin, std::size_t row_end)>& fn);

  // Submits an arbitrary task into worker queues for concurrent work-stealing.
  void submit(std::function<void()> task);
  void wait_all();

  // Parallel deterministic ternary GEMV matching gemv_scalar bit-for-bit.
  StatusCode gemv_parallel(const uint8_t* w_packed, std::size_t w_len,
                           std::size_t rows, std::size_t cols, const int8_t* x,
                           std::size_t x_len, int64_t* y,
                           std::size_t y_len);

 private:
  struct WorkerQueue {
    std::mutex mu;
    std::deque<std::function<void()>> tasks;
  };

  void worker_loop(std::size_t worker_id);
  bool pop_task(std::size_t worker_id, std::function<void()>& out);

  std::size_t worker_count_;
  std::vector<std::unique_ptr<WorkerQueue>> queues_;
  std::vector<std::thread> workers_;

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::atomic<bool> stop_{false};
  std::atomic<std::size_t> pending_{0};
  std::atomic<std::size_t> next_queue_{0};
};

}  // namespace bitflow
