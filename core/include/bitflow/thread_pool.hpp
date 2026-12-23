#pragma once

#include "bitflow/status.hpp"
#include "bitflow/tmac_lut.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace bitflow {

// Zero-allocation persistent thread pool with cache-line padded C++20 atomic
// epoch barriers and lock-free dynamic work-stealing for heterogeneous
// P-core / E-core Apple Silicon balancing (100% 0-bit deterministic).
class ThreadPool {
 public:
  explicit ThreadPool(std::size_t num_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  std::size_t num_threads() const noexcept { return worker_count_; }

  // Dispatches [0, total_items) across deterministic static partitions.
  void parallel_for_rows(
      std::size_t total_items,
      const std::function<void(std::size_t begin, std::size_t end)>& fn);

  // Lock-free dynamic chunk claiming across heterogeneous P/E cores using
  // cache-line isolated atomic fetch_add(chunk_size, memory_order_relaxed).
  void parallel_for_dynamic(
      std::size_t total_items, std::size_t chunk_size,
      const std::function<void(std::size_t begin, std::size_t end)>& fn);

  // Parallelizes LutArena construction over the same lock-free epoch barrier.
  StatusCode build_lut_parallel(LutArena& arena, const int8_t* x,
                                std::size_t cols);

  // Submits an arbitrary task and waits cleanly (TSan verified).
  void submit(std::function<void()> task);
  void wait_all();

  StatusCode gemv_parallel(const uint8_t* w_packed, std::size_t w_len,
                           std::size_t rows, std::size_t cols, const int8_t* x,
                           std::size_t x_len, int64_t* y,
                           std::size_t y_len);

  StatusCode gemv_tile16_parallel(const uint8_t* tile16, std::size_t tile_len,
                                  std::size_t rows, std::size_t cols,
                                  const LutArena& arena, int64_t* y,
                                  std::size_t y_len);

  StatusCode gemv_tile16_parallel_x(const uint8_t* tile16,
                                    std::size_t tile_len, std::size_t rows,
                                    std::size_t cols, const int8_t* x,
                                    std::size_t x_len, int64_t* y,
                                    std::size_t y_len);

 private:
  struct alignas(64) WorkerSlot {
    std::atomic<uint64_t> done_epoch{0};
    char pad[56];
  };

  static void gemv_zero_out(std::size_t rows, int64_t* y,
                            std::size_t y_len) noexcept;
  using PartitionFn = void (*)(void* ctx, std::size_t tid, std::size_t nthreads);
  void run_barrier(PartitionFn fn, void* ctx);
  void worker_loop(std::size_t tid);

  std::size_t worker_count_;
  std::vector<std::unique_ptr<WorkerSlot>> slots_;
  std::vector<std::thread> workers_;

  alignas(64) std::atomic<uint64_t> work_epoch_{0};
  alignas(64) std::atomic<bool> stop_{false};
  PartitionFn current_fn_ = nullptr;
  void* current_ctx_ = nullptr;

  std::mutex submit_mu_;
  std::vector<std::function<void()>> submitted_;
  std::mutex dispatch_mu_;
};

}  // namespace bitflow
