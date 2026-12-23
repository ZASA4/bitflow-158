#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>
#include <vector>

BF_TEST(differential_fuzz_1000_cpu_cross_backend) {
  std::mt19937 rng(0xD1FF1000u);
  bitflow::ThreadPool pool(4);
  std::vector<bitflow::LutArena> arenas;
  bitflow::LutArena single_arena;

  for (int trial = 0; trial < 1000; ++trial) {
    const std::size_t rows = 1u + (rng() % 513u);
    const std::size_t cols = 1u + (rng() % 517u);
    const std::size_t batch = (trial % 10 == 0) ? (1u + (rng() % 8u)) : 1u;
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    const int density_mode = trial % 3;  // 0=uniform, 1=sparse, 2=dense

    std::vector<int8_t> w_raw(rows * cols);
    for (auto& w : w_raw) {
      const uint32_t r = rng() % 100u;
      if (density_mode == 1) {
        w = (r < 80u) ? 0 : ((r < 90u) ? 1 : -1);
      } else if (density_mode == 2) {
        w = (r < 50u) ? 1 : -1;
      } else {
        w = static_cast<int8_t>(static_cast<int>(r % 3u) - 1);
      }
    }

    std::vector<uint8_t> w_packed(rows * kg);
    bitflow::pack_matrix_trit5(w_raw.data(), rows, cols, w_packed.data(),
                               w_packed.size());
    bitflow::Tile16Matrix tmat;
    bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);

    std::vector<int8_t> xb(batch * cols);
    for (auto& v : xb) {
      v = (trial % 7 == 0)
              ? ((rng() & 1u) ? int8_t{127} : int8_t{-128})
              : static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
    }

    // Scalar oracle for batch[0].
    std::vector<int64_t> y_scalar(rows, 0), y_neon(rows, 0), y_mt(rows, 0);
    bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols, xb.data(),
                         cols, y_scalar.data(), rows);

    single_arena.ensure_capacity(kg);
#if defined(__aarch64__) || defined(__arm64__)
    single_arena.build_split_only(xb.data(), cols);
#else
    single_arena.build_lut243_only(xb.data(), cols);
#endif
    bitflow::gemv_neon_tile16(tmat.data.data(), tmat.data.size(), rows, cols,
                              single_arena, y_neon.data(), rows);
    pool.gemv_tile16_parallel(tmat.data.data(), tmat.data.size(), rows, cols,
                              single_arena, y_mt.data(), rows);

    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_neon.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_mt.data(), rows * sizeof(int64_t)), 0);

    if (batch > 1) {
      std::vector<int64_t> c_bat(batch * rows, 0);
      bitflow::gemm_tile16_batched(tmat.data.data(), tmat.data.size(), rows,
                                   cols, xb.data(), batch, c_bat.data(),
                                   c_bat.size(), &pool, arenas);
      BF_CHECK_EQ(std::memcmp(y_scalar.data(), c_bat.data(),
                              rows * sizeof(int64_t)),
                  0);
      std::vector<int64_t> y_last(rows, 0);
      bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols,
                           xb.data() + (batch - 1) * cols, cols, y_last.data(),
                           rows);
      BF_CHECK_EQ(std::memcmp(y_last.data(), c_bat.data() + (batch - 1) * rows,
                              rows * sizeof(int64_t)),
                  0);
    }
  }
}

BF_TEST(differential_fuzz_50_gpu_cross_backend) {
  auto gpu = bitflow::create_gpu_backend();
  std::mt19937 rng(0x69DF0050u);
  for (int trial = 0; trial < 50; ++trial) {
    const std::size_t rows = 1u + (rng() % 513u);
    const std::size_t cols = 1u + (rng() % 1027u);
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> w_packed(rows * kg);
    for (auto& v : w_packed) v = static_cast<uint8_t>(rng() % 243u);
    bitflow::Tile16Matrix tmat;
    bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);
    std::vector<int8_t> x(cols);
    for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);

    std::vector<int64_t> y_ref(rows, 0), y_gpu(rows, 0);
    bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols, x.data(),
                         cols, y_ref.data(), rows);
    const uint64_t h =
        gpu->register_tile16_weights(tmat.data.data(), tmat.data.size());
    BF_CHECK_EQ(static_cast<uint32_t>(gpu->gemv_tile16_registered(
                    h, tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    cols, y_gpu.data(), rows, 1)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    gpu->unregister_weights(h);
    BF_CHECK_EQ(std::memcmp(y_ref.data(), y_gpu.data(), rows * sizeof(int64_t)), 0);
  }
}
