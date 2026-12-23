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
  rbytes_ = packed_row_bytes(cols);
  const std::size_t p_len = rows * rbytes_;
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
  snapshot_packed_.assign(w_packed, w_packed + p_len);
  active_packed_.assign(w_packed, w_packed + p_len);
  dirty_bytes_.assign(p_len, 0);
  dirty_w_flags_.assign(rows * cols, 0);
  touched_l_flags_.assign(rows * cols, 0);
  undo_log_.clear();
  dirty_weights_.clear();
  touched_latent_.clear();
  pred_scratch_.assign(rows, 0);
  initialized_ = true;
  return StatusCode::kOk;
}

void TernaryTttAdapter::patch_packed_byte(std::size_t byte_idx,
                                          uint8_t new_val) {
  if (active_packed_[byte_idx] == new_val) return;
  if (!dirty_bytes_[byte_idx]) {
    dirty_bytes_[byte_idx] = 1;
    undo_log_.emplace_back(byte_idx, active_packed_[byte_idx]);
  }
  active_packed_[byte_idx] = new_val;
}

void TernaryTttAdapter::repack_row(std::size_t r) {
  const int8_t* src = w_active_.data() + r * cols_;
  const std::size_t row_off = r * rbytes_;
  for (std::size_t b = 0; b < rbytes_; ++b) {
    int8_t lane[kTritsPerByte] = {0, 0, 0, 0, 0};
    const std::size_t base = b * kTritsPerByte;
    for (std::size_t k = 0; k < kTritsPerByte && base + k < cols_; ++k) {
      lane[k] = src[base + k];
    }
    uint8_t encoded = 0;
    encode_trit5(lane, encoded);
    patch_packed_byte(row_off + b, encoded);
  }
}

StatusCode TernaryTttAdapter::step(const int8_t* x, std::size_t x_len,
                                   const int64_t* target_y, std::size_t y_len,
                                   TttStepMetrics& out_metrics) {
  if (!initialized_) return StatusCode::kUnavailable;
  if (!x || !target_y || x_len < cols_ || y_len < rows_) {
    return StatusCode::kInvalidArg;
  }

  StatusCode st =
      gemv_scalar(active_packed_.data(), active_packed_.size(), rows_, cols_, x,
                  x_len, pred_scratch_.data(), pred_scratch_.size());
  if (st != StatusCode::kOk) return st;

  int64_t pre_l1 = 0;
  int64_t post_l1 = 0;
  std::size_t flipped = 0;

  for (std::size_t r = 0; r < rows_; ++r) {
    const int64_t err0 = target_y[r] - pred_scratch_[r];
    pre_l1 += (err0 < 0) ? -err0 : err0;
    if (err0 == 0) continue;

    bool row_dirty = false;
    const int16_t err_sgn = (err0 > 0) ? int16_t{1} : int16_t{-1};
    for (std::size_t c = 0; c < cols_; ++c) {
      if (x[c] == 0) continue;
      const int16_t x_sgn = (x[c] > 0) ? int16_t{1} : int16_t{-1};
      const std::size_t idx = r * cols_ + c;
      if (!touched_l_flags_[idx]) {
        touched_l_flags_[idx] = 1;
        touched_latent_.push_back(idx);
      }
      const int32_t next_lat = std::clamp<int32_t>(
          static_cast<int32_t>(latent_[idx]) +
              static_cast<int32_t>(err_sgn * x_sgn) * cfg_.step_size,
          -cfg_.latent_clamp, cfg_.latent_clamp);
      latent_[idx] = static_cast<int16_t>(next_lat);

      int8_t candidate = w_active_[idx];
      const int64_t cur_err = target_y[r] - pred_scratch_[r];
      const int64_t abs_err = (cur_err < 0) ? -cur_err : cur_err;
      const int64_t abs_x = (x[c] < 0) ? -static_cast<int64_t>(x[c])
                                     : static_cast<int64_t>(x[c]);

      if (latent_[idx] >= cfg_.hysteresis_threshold && candidate < 1 &&
          abs_x <= 2 * abs_err) {
        candidate = static_cast<int8_t>(candidate + 1);
        latent_[idx] = 0;
      } else if (latent_[idx] <= -cfg_.hysteresis_threshold && candidate > -1 &&
                 abs_x <= 2 * abs_err) {
        candidate = static_cast<int8_t>(candidate - 1);
        latent_[idx] = 0;
      }

      const int32_t delta =
          static_cast<int32_t>(candidate) - static_cast<int32_t>(w0_[idx]);
      if (delta > cfg_.max_drift) candidate = static_cast<int8_t>(w0_[idx] + cfg_.max_drift);
      if (delta < -cfg_.max_drift) candidate = static_cast<int8_t>(w0_[idx] - cfg_.max_drift);

      if (candidate != w_active_[idx]) {
        const int64_t d_pred =
            static_cast<int64_t>(candidate - w_active_[idx]) *
            static_cast<int64_t>(x[c]);
        const int64_t new_err = cur_err - d_pred;
        const int64_t new_abs = (new_err < 0) ? -new_err : new_err;
        if (new_abs <= abs_err) {
          if (!dirty_w_flags_[idx]) {
            dirty_w_flags_[idx] = 1;
            dirty_weights_.push_back(idx);
          }
          w_active_[idx] = candidate;
          pred_scratch_[r] += d_pred;
          row_dirty = true;
          ++flipped;
        }
      }
    }
    if (row_dirty) repack_row(r);
    const int64_t final_err = target_y[r] - pred_scratch_[r];
    post_l1 += (final_err < 0) ? -final_err : final_err;
  }

  out_metrics.pre_loss = pre_l1;
  out_metrics.post_loss = post_l1;
  out_metrics.weights_flipped = flipped;
  out_metrics.max_abs_drift = current_max_drift();
  return StatusCode::kOk;
}

StatusCode TernaryTttAdapter::rollback() noexcept {
  if (!initialized_) return StatusCode::kUnavailable;
  for (const auto& [byte_idx, orig] : undo_log_) {
    active_packed_[byte_idx] = orig;
    dirty_bytes_[byte_idx] = 0;
  }
  undo_log_.clear();
  for (std::size_t idx : dirty_weights_) {
    w_active_[idx] = w0_[idx];
    dirty_w_flags_[idx] = 0;
  }
  dirty_weights_.clear();
  for (std::size_t idx : touched_latent_) {
    latent_[idx] = 0;
    touched_l_flags_[idx] = 0;
  }
  touched_latent_.clear();
  return StatusCode::kOk;
}

int32_t TernaryTttAdapter::current_max_drift() const noexcept {
  int32_t max_d = 0;
  for (std::size_t idx : dirty_weights_) {
    const int32_t d = std::abs(static_cast<int32_t>(w_active_[idx]) -
                               static_cast<int32_t>(w0_[idx]));
    if (d > max_d) max_d = d;
  }
  return max_d;
}

}  // namespace bitflow
