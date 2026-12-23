#include "bitflow/gemv.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/trit5.hpp"
#include "bitflow/ttt_adapter.hpp"

#include <cstring>
#include <random>
#include <vector>

BF_TEST(ttt_adaptation_bounded_drift_and_exact_rollback) {
  const std::size_t rows = 16;
  const std::size_t cols = 32;
  std::mt19937 rng(0x7777158u);
  std::uniform_int_distribution<int> w_dist(-1, 1);
  std::uniform_int_distribution<int> x_dist(-16, 16);

  std::vector<int8_t> w0(rows * cols), w_target(rows * cols);
  for (std::size_t i = 0; i < w0.size(); ++i) {
    w0[i] = static_cast<int8_t>(w_dist(rng));
    w_target[i] = static_cast<int8_t>(w_dist(rng));
  }
  std::vector<uint8_t> w0_p(rows * bitflow::packed_row_bytes(cols));
  std::vector<uint8_t> wt_p(rows * bitflow::packed_row_bytes(cols));
  bitflow::pack_matrix_trit5(w0.data(), rows, cols, w0_p.data(), w0_p.size());
  bitflow::pack_matrix_trit5(w_target.data(), rows, cols, wt_p.data(), wt_p.size());

  std::vector<int8_t> x(cols);
  for (auto& v : x) v = static_cast<int8_t>(x_dist(rng));
  std::vector<int64_t> target_y(rows, 0);
  bitflow::gemv_scalar(wt_p.data(), wt_p.size(), rows, cols, x.data(), x.size(),
                       target_y.data(), target_y.size());

  bitflow::TttConfig cfg;
  cfg.hysteresis_threshold = 4;
  cfg.max_drift = 1;
  cfg.step_size = 4;
  bitflow::TernaryTttAdapter adapter;
  BF_CHECK_EQ(static_cast<uint32_t>(adapter.init(w0_p.data(), rows, cols, cfg)),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  int64_t first_loss = -1;
  int64_t last_loss = -1;
  for (int s = 0; s < 1000; ++s) {
    bitflow::TttStepMetrics m;
    BF_CHECK_EQ(static_cast<uint32_t>(adapter.step(
                    x.data(), x.size(), target_y.data(), target_y.size(), m)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    if (s == 0) first_loss = m.pre_loss;
    last_loss = m.post_loss;
    BF_CHECK(m.max_abs_drift <= cfg.max_drift);
  }
  BF_CHECK(last_loss < first_loss);
  BF_CHECK(adapter.current_max_drift() <= cfg.max_drift);

  // Exact bit-level rollback proof.
  BF_CHECK_EQ(static_cast<uint32_t>(adapter.rollback()),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(adapter.current_max_drift(), 0);
  BF_CHECK_EQ(std::memcmp(adapter.active_packed().data(), w0_p.data(), w0_p.size()), 0);
}
