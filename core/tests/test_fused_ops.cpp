#include "bitflow/fused_ops.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/ops.hpp"
#include "bitflow/superaccum.hpp"
#include "bitflow/test_harness.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <random>
#include <vector>

BF_TEST(fused_qkv_and_swiglu_exact_parity) {
  const std::size_t dim = 64, kv_dim = 32, hidden = 128;
  std::mt19937 rng(0xF05ED158u);
  auto mk = [&](std::size_t r, std::size_t c) {
    std::vector<uint8_t> p(r * bitflow::packed_row_bytes(c));
    for (auto& v : p) v = static_cast<uint8_t>(rng() % 243u);
    return p;
  };
  auto wq = mk(dim, dim), wk = mk(kv_dim, dim), wv = mk(kv_dim, dim);
  auto wg = mk(hidden, dim), wu = mk(hidden, dim), wd = mk(dim, hidden);

  bitflow::Tile16Matrix tq, tk, tv, tg, tu, td;
  bitflow::build_tile16_matrix(wq.data(), dim, dim, tq);
  bitflow::build_tile16_matrix(wk.data(), kv_dim, dim, tk);
  bitflow::build_tile16_matrix(wv.data(), kv_dim, dim, tv);
  bitflow::build_tile16_matrix(wg.data(), hidden, dim, tg);
  bitflow::build_tile16_matrix(wu.data(), hidden, dim, tu);
  bitflow::build_tile16_matrix(wd.data(), dim, hidden, td);

  std::vector<int32_t> x(dim);
  for (auto& v : x) v = static_cast<int32_t>(static_cast<int>(rng() % 65535u) - 32768);

  bitflow::ThreadPool pool(4);
  bitflow::LutArena a_in, a_hid;
  std::vector<int8_t> xi(dim), hi(hidden);
  std::vector<int32_t> fq(dim), fk(kv_dim), fv(kv_dim);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::fused_qkv_ternary(
                  tq.data.data(), tq.data.size(), tk.data.data(), tk.data.size(),
                  tv.data.data(), tv.data.size(), dim, kv_dim, x.data(),
                  fq.data(), fk.data(), fv.data(), &pool, a_in, xi.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));

  // Sequential reference QKV.
  int32_t scale = 0;
  bitflow::quantize_q16_to_i8(x.data(), dim, xi.data(), scale);
  std::vector<int64_t> qa(dim), ka(kv_dim), va(kv_dim);
  bitflow::gemv_scalar(wq.data(), wq.size(), dim, dim, xi.data(), dim, qa.data(), dim);
  bitflow::gemv_scalar(wk.data(), wk.size(), kv_dim, dim, xi.data(), dim, ka.data(), kv_dim);
  bitflow::gemv_scalar(wv.data(), wv.size(), kv_dim, dim, xi.data(), dim, va.data(), kv_dim);
  for (std::size_t i = 0; i < dim; ++i) BF_CHECK_EQ(fq[i], static_cast<int32_t>((qa[i] * scale) / 127));
  for (std::size_t i = 0; i < kv_dim; ++i) {
    BF_CHECK_EQ(fk[i], static_cast<int32_t>((ka[i] * scale) / 127));
    BF_CHECK_EQ(fv[i], static_cast<int32_t>((va[i] * scale) / 127));
  }

  // Fused SwiGLU parity vs unfused swiglu_ternary_q16.
  std::vector<int32_t> f_out(dim), ref_out(dim), mid(hidden);
  std::vector<int64_t> ga(hidden), ua(hidden), da(dim);
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::fused_swiglu_ternary(
                  tg.data.data(), tg.data.size(), tu.data.data(), tu.data.size(),
                  td.data.data(), td.data.size(), dim, hidden, x.data(),
                  f_out.data(), &pool, a_in, a_hid, xi.data(), hi.data(),
                  ga.data(), ua.data(), mid.data(), da.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(static_cast<uint32_t>(bitflow::swiglu_ternary_q16(
                  wg.data(), wg.size(), wu.data(), wu.size(), wd.data(), wd.size(),
                  dim, hidden, x.data(), bitflow::BackendKind::kScalar,
                  ref_out.data())),
              static_cast<uint32_t>(bitflow::StatusCode::kOk));
  BF_CHECK_EQ(std::memcmp(f_out.data(), ref_out.data(), dim * sizeof(int32_t)), 0);
}
