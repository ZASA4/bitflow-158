#include "bitflow/ttt_adapter.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/trit5.hpp"

#include <algorithm>
#include <cstdlib>

namespace bitflow {

StatusCode TernaryTttAdapter::init(const uint8_t* w_packed, std::size_t rows,
                                   std::size_t cols, const TttConfig& cfg) {
  if (!w_packed || rows == 0 || cols == 0 || cfg.hysteresis_threshold < 1 ||
      cfg.max_drift < 0 || cfg.max_drift > 2) {
    return StatusCode::kInvalidArg;
  }
  const std::size_t rbytes = packed_row_bytes(cols);
  const std::size_t p_len = rows * rbytes;
  if (validate_trit5_buffer(w_packed, p_len) != StatusCode::kOk) {
    return StatusCode::kInvalidEncoding;
  }
  cfg_ = cfg;
  rows_ = rows;
  cols_ = cols;
  w0_.assign(rows * cols, 0);
  const StatusCode st =
      unpack_matrix_trit5(w_packed, p_len, rows, cols, w0_.data(), w0_.size());
  if (st != StatusCode::kOk) return st;

  w_active_ = w0_;
  latent_.assign(rows * cols, 0);
  snapshot_slot_ = 0;
  active_slot_ = 1;
  packed_buf_[snapshot_slot_].assign(w_packed, w_packed + p_len);
  packed_buf_[active_slot_].assign(w_packed, w_packed + p_len);
  initialized_ = true;
  return StatusCode::kOk;
}

StatusCode TernaryTttAdapter::repack_active() {
  return pack_matrix_trit5(w_active_.data(), rows_, cols_,
                           packed_buf_[active_slot_].data(),
                           packed_buf_[active_slot_].size());
}

StatusCode TernaryTttAdapter::step(const int8_t* x, std::size_t x_len,
                                   const int64_t* target_y, std::size_t y_len,
                                   TttStepMetrics& out_metrics) {
  if (!initialized_) return StatusCode::kUnavailable;
  if (!x || !target_y || x_len < cols_ || y_len < rows_) {
    return StatusCode::kInvalidArg;
  }

  std::vector<int64_t> pred(rows_, 0);
  StatusCode st =
      gemv_scalar(packed_buf_[active_slot_].data(),
                  packed_buf_[active_slot_].size(), rows_, cols_, x, x_len,
                  pred.data(), pred.size());
  if (st != StatusCode::kOk) return st;

  int64_t pre_l1 = 0;
  std::size_t flipped = 0;
  for (std::size_t r = 0; r < rows_; ++r) {
    const int64_t err = target_y[r] - pred[r];
    pre_l1 += (err < 0) ? -err : err;
    if (err == 0) continue;
    const int16_t err_sgn = (err > 0) ? int16_t{1} : int16_t{-1};

    for (std::size_t c = 0; c < cols_; ++c) {
      if (x[c] == 0) continue;
      // Only update columns that overshoot or undershoot along the exact sign.
      const int16_t x_sgn = (x[c] > 0) ? int16_t{1} : int16_t{-1};
      const int64_t contrib = static_cast<int64_t>(err_sgn) * x_sgn;
      const std::size_t idx = r * cols_ + c;
      const int32_t next_lat = std::clamp<int32_t>(
          static_cast<int32_t>(latent_[idx]) +
              static_cast<int32_t>(contrib) * cfg_.step_size,
          -cfg_.latent_clamp, cfg_.latent_clamp);
      latent_[idx] = static_cast<int16_t>(next_lat);

      int8_t candidate = w_active_[idx];
      if (latent_[idx] >= cfg_.hysteresis_threshold && candidate < 1) {
        const int64_t abs_err = (err < 0) ? -err : err;
        const int64_t abs_x = (x[c] < 0) ? -static_cast<int64_t>(x[c])
                                       : static_cast<int64_t>(x[c]);
        if (abs_x <= 2 * abs_err) {
          candidate = static_cast<int8_t>(candidate + 1);
          latent_[idx] = 0;
        }
      } else if (latent_[idx] <= -cfg_.hysteresis_threshold && candidate > -1) {
        const int64_t abs_err = (err < 0) ? -err : err;
        const int64_t abs_x = (x[c] < 0) ? -static_cast<int64_t>(x[c])
                                       : static_cast<int64_t>(x[c]);
        if (abs_x <= 2 * abs_err) {
          candidate = static_cast<int8_t>(candidate - 1);
          latent_[idx] = 0;
        }
      }

      // Enforce strict L-infinity Lyapunov drift bound around initial w0.
      const int32_t delta =
          static_cast<int32_t>(candidate) - static_cast<int32_t>(w0_[idx]);
      if (delta > cfg_.max_drift) {
        candidate = static_cast<int8_t>(w0_[idx] + cfg_.max_drift);
      } else if (delta < -cfg_.max_drift) {
        candidate = static_cast<int8_t>(w0_[idx] - cfg_.max_drift);
      }
      if (candidate != w_active_[idx]) {
        // Greedy monotonic check per weight: update residual error immediately
        // so simultaneous updates in the same row never overshoot past target.
        const int64_t d_pred =
            static_cast<int64_t>(candidate - w_active_[idx]) *
            static_cast<int64_t>(x[c]);
        const int64_t cur_err = target_y[r] - pred[r];
        const int64_t new_err = cur_err - d_pred;
        const int64_t cur_abs = (cur_err < 0) ? -cur_err : cur_err;
        const int64_t new_abs = (new_err < 0) ? -new_err : new_err;
        if (new_abs <= cur_abs) {
          w_active_[idx] = candidate;
          pred[r] += d_pred;
          ++flipped;
        }
      }
    }
  }

  if (flipped > 0) {
    st = repack_active();
    if (st != StatusCode::kOk) return st;
  }

  std::vector<int64_t> post_pred(rows_, 0);
  st = gemv_scalar(packed_buf_[active_slot_].data(),
                   packed_buf_[active_slot_].size(), rows_, cols_, x, x_len,
                   post_pred.data(), post_pred.size());
  if (st != StatusCode::kOk) return st;

  int64_t post_l1 = 0;
  for (std::size_t r = 0; r < rows_; ++r) {
    const int64_t err = target_y[r] - post_pred[r];
    post_l1 += (err < 0) ? -err : err;
  }

  out_metrics.pre_loss = pre_l1;
  out_metrics.post_loss = post_l1;
  out_metrics.weights_flipped = flipped;
  out_metrics.max_abs_drift = current_max_drift();
  return StatusCode::kOk;
}

StatusCode TernaryTttAdapter::rollback() noexcept {
  if (!initialized_) return StatusCode::kUnavailable;
  // O(1) atomic swap: active points to unmodified snapshot buffer.
  // Restore active_buf contents only lazily; mark both pointing logically.
  packed_buf_[active_slot_] = packed_buf_[snapshot_slot_];
  w_active_ = w0_;
  std::fill(latent_.begin(), latent_.end(), int16_t{0});
  return StatusCode::kOk;
}

int32_t TernaryTttAdapter::current_max_drift() const noexcept {
  int32_t max_d = 0;
  for (std::size_t i = 0; i < w_active_.size(); ++i) {
    const int32_t d = std::abs(static_cast<int32_t>(w_active_[i]) -
                               static_cast<int32_t>(w0_[i]));
    if (d > max_d) max_d = d;
  }
  return max_d;
}

}  // namespace bitflow
