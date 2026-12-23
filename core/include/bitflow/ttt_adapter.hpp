#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bitflow {

struct TttConfig {
  int16_t hysteresis_threshold = 8;
  int16_t max_drift = 1;           // Strict L-infinity bound |w_t - w_0| <= 1
  int16_t latent_clamp = 64;
  int32_t step_size = 4;
};

struct TttStepMetrics {
  int64_t pre_loss = 0;
  int64_t post_loss = 0;
  int32_t max_abs_drift = 0;
  std::size_t weights_flipped = 0;
};

// Multiplier-free online Test-Time Training adapter over a ternary matrix
// with int16 latent shadow accumulators, hysteresis deadzone, L-infinity
// Lyapunov drift clamping, and O(1) atomic snapshot/rollback.
class TernaryTttAdapter {
 public:
  TernaryTttAdapter() = default;

  StatusCode init(const uint8_t* w_packed, std::size_t rows, std::size_t cols,
                  const TttConfig& cfg = {});

  // Performs one bounded multiplier-free adaptation step toward target y.
  StatusCode step(const int8_t* x, std::size_t x_len, const int64_t* target_y,
                  std::size_t y_len, TttStepMetrics& out_metrics);

  // Atomically swaps back the exact initial trit5 snapshot in O(1) via
  // buffer index flip and clears latent deltas.
  StatusCode rollback() noexcept;

  // Commits current active weights into a fresh packed copy.
  const std::vector<uint8_t>& active_packed() const noexcept {
    return packed_buf_[active_slot_];
  }
  const std::vector<uint8_t>& snapshot_packed() const noexcept {
    return packed_buf_[snapshot_slot_];
  }
  int32_t current_max_drift() const noexcept;
  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }

 private:
  StatusCode repack_active();

  TttConfig cfg_;
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  std::vector<int8_t> w0_;
  std::vector<int8_t> w_active_;
  std::vector<int16_t> latent_;
  // Dual-buffer packed representation enabling O(1) rollback slot swap.
  std::vector<uint8_t> packed_buf_[2];
  std::size_t snapshot_slot_ = 0;
  std::size_t active_slot_ = 1;
  bool initialized_ = false;
};

}  // namespace bitflow
