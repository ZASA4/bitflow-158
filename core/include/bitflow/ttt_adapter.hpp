#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace bitflow {

struct TttConfig {
  int16_t hysteresis_threshold = 8;
  int16_t max_drift = 1;
  int16_t latent_clamp = 64;
  int32_t step_size = 4;
};

struct TttStepMetrics {
  int64_t pre_loss = 0;
  int64_t post_loss = 0;
  int32_t max_abs_drift = 0;
  std::size_t weights_flipped = 0;
};

// Multiplier-free online Test-Time Training adapter over ternary weights
// using int16 latent shadow accumulators, hysteresis deadzone, L-infinity
// Lyapunov drift clamping, and sparse undo-log rollback (memcmp == 0).
class TernaryTttAdapter {
 public:
  TernaryTttAdapter() = default;

  StatusCode init(const uint8_t* w_packed, std::size_t rows, std::size_t cols,
                  const TttConfig& cfg = {});

  StatusCode step(const int8_t* x, std::size_t x_len, const int64_t* target_y,
                  std::size_t y_len, TttStepMetrics& out_metrics);

  // Restores ONLY modified packed trit5 bytes via sparse undo log.
  StatusCode rollback() noexcept;

  const std::vector<uint8_t>& active_packed() const noexcept { return active_packed_; }
  const std::vector<uint8_t>& snapshot_packed() const noexcept { return snapshot_packed_; }
  std::size_t undo_log_size() const noexcept { return undo_log_.size(); }
  int32_t current_max_drift() const noexcept;
  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }

 private:
  void patch_packed_byte(std::size_t byte_idx, uint8_t new_val);
  void repack_row(std::size_t row);

  TttConfig cfg_;
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  std::size_t rbytes_ = 0;
  std::vector<int8_t> w0_;
  std::vector<int8_t> w_active_;
  std::vector<int16_t> latent_;
  std::vector<uint8_t> snapshot_packed_;
  std::vector<uint8_t> active_packed_;
  std::vector<uint8_t> dirty_bytes_;
  std::vector<std::pair<std::size_t, uint8_t>> undo_log_;
  std::vector<std::size_t> dirty_weights_;
  std::vector<uint8_t> dirty_w_flags_;
  std::vector<std::size_t> touched_latent_;
  std::vector<uint8_t> touched_l_flags_;
  std::vector<int64_t> pred_scratch_;
  bool initialized_ = false;
};

}  // namespace bitflow
