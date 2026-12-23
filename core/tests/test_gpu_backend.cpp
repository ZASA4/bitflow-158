#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <array>
#include <cstring>
#include <random>
#include <vector>

BF_TEST(gpu_backend_zero_bit_parity_large_shapes) {
  auto gpu = bitflow::create_gpu_backend();
  BF_CHECK(gpu != nullptr);
  BF_CHECK(!gpu->device_name().empty());

  std::mt19937 rng(0x6D657461u);
  const std::array<std::pair<std::size_t, std::size_t>, 5> shapes = {{
      {1024, 1024},
      {2048, 512},
      {4096, 4096},
      {4096, 11008},
      {257, 513},
  }};

  for (const auto& [rows, cols] : shapes) {
    const std::size_t kg = bitflow::packed_row_bytes(cols);
    std::vector<uint8_t> w_packed(rows * kg);
    for (auto& v : w_packed) v = static_cast<uint8_t>(rng() % 243u);
    std::vector<int8_t> x(cols);
    for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);

    bitflow::Tile16Matrix tmat;
    bitflow::build_tile16_matrix(w_packed.data(), rows, cols, tmat);

    std::vector<int64_t> y_scalar(rows, 0), y_neon(rows, 0), y_gpu(rows, 0),
        y_t16(rows, 0);
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_scalar(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_scalar.data(), y_scalar.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(bitflow::gemv_neon_tile16_x(
                    tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    x.size(), y_neon.data(), y_neon.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));
    BF_CHECK_EQ(static_cast<uint32_t>(gpu->gemv_ternary(
                    w_packed.data(), w_packed.size(), rows, cols, x.data(),
                    x.size(), y_gpu.data(), y_gpu.size())),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    const uint64_t h =
        gpu->register_tile16_weights(tmat.data.data(), tmat.data.size());
    BF_CHECK_EQ(static_cast<uint32_t>(gpu->gemv_tile16_registered(
                    h, tmat.data.data(), tmat.data.size(), rows, cols, x.data(),
                    x.size(), y_t16.data(), y_t16.size(), 1)),
                static_cast<uint32_t>(bitflow::StatusCode::kOk));

    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_neon.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_gpu.data(), rows * sizeof(int64_t)), 0);
    BF_CHECK_EQ(std::memcmp(y_scalar.data(), y_t16.data(), rows * sizeof(int64_t)), 0);

    // Batched GEMM parity across B = 1, 4, 8, 16.
    for (std::size_t batch : {std::size_t{1}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
      std::vector<int8_t> xb(batch * cols);
      for (auto& v : xb) v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
      std::vector<int64_t> c_ref(batch * rows, 0), c_gpu(batch * rows, 0);
      for (std::size_t b = 0; b < batch; ++b) {
        bitflow::gemv_scalar(w_packed.data(), w_packed.size(), rows, cols,
                             xb.data() + b * cols, cols, c_ref.data() + b * rows,
                             rows);
      }
      BF_CHECK_EQ(static_cast<uint32_t>(gpu->gemm_tile16_registered(
                      h, tmat.data.data(), tmat.data.size(), rows, cols, xb.data(),
                      batch, c_gpu.data(), c_gpu.size(), 1)),
                  static_cast<uint32_t>(bitflow::StatusCode::kOk));
      BF_CHECK_EQ(std::memcmp(c_ref.data(), c_gpu.data(), c_ref.size() * sizeof(int64_t)), 0);
    }
    gpu->unregister_weights(h);
  }
}

BF_TEST(gpu_backend_graph_multi_projection_parity) {
  auto gpu = bitflow::create_gpu_backend();
  std::mt19937 rng(0x67726170u);
  constexpr std::size_t kCols = 1024;
  const std::array<std::size_t, 3> out_rows = {1024, 512, 257};
  const std::size_t kg = bitflow::packed_row_bytes(kCols);
  std::vector<int8_t> x(kCols);
  for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);

  std::vector<std::vector<uint8_t>> wps(3);
  std::vector<bitflow::Tile16Matrix> tms(3);
  std::vector<std::vector<int64_t>> refs(3), outs(3);
  std::vector<uint64_t> handles(3, 0);
  std::vector<bitflow::GpuProjectionOp> ops(3);

  for (std::size_t i = 0; i < 3; ++i) {
    wps[i].resize(out_rows[i] * kg);
    for (auto& v : wps[i]) v = static_cast<uint8_t>(rng() % 243u);
    bitflow::build_tile16_matrix(wps[i].data(), out_rows[i], kCols, tms[i]);
    refs[i].assign(out_rows[i], 0);
    outs[i].assign(out_rows[i], 0);
    bitflow::gemv_scalar(wps[i].data(), wps[i].size(), out_rows[i], kCols,
                         x.data(), x.size(), refs[i].data(), refs[i].size());
    handles[i] = gpu->register_tile16_weights(tms[i].data.data(), tms[i].data.size());
    ops[i] = {handles[i], tms[i].data.data(), tms[i].data.size(),
              out_rows[i], kCols, outs[i].data(), outs[i].size()};
  }

  BF_CHECK_EQ(static_cast<uint32_t>(
                  gpu->gemv_graph_execute(x.data(), x.size(), ops.data(), ops.size())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  for (std::size_t i = 0; i < 3; ++i) {
    BF_CHECK_EQ(std::memcmp(refs[i].data(), outs[i].data(), out_rows[i] * sizeof(int64_t)), 0);
    gpu->unregister_weights(handles[i]);
  }
}

BF_TEST(gpu_backend_rejects_illegal_trit5) {
  auto gpu = bitflow::create_gpu_backend();
  std::vector<uint8_t> w = {12, 250};
  std::vector<int8_t> x(10, 3);
  std::vector<int64_t> y(1, 0);
  const auto st = gpu->gemv_ternary(w.data(), w.size(), 1, 10, x.data(),
                                    x.size(), y.data(), y.size());
  BF_CHECK_EQ(static_cast<uint32_t>(st),
              static_cast<uint32_t>(bitflow::StatusCode::kInvalidEncoding));
}
