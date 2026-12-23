#include "bitflow/bf158_format.hpp"
#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/kv_cache.hpp"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/speculative.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/tile_layout.hpp"
#include "bitflow/tmac_lut.hpp"
#include "bitflow/transformer.hpp"
#include "bitflow/trit5.hpp"
#include "bitflow/ttt_adapter.hpp"
#include "bitflow/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
double elapsed_us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
double median_val(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
int count_hamming(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  if (a.size() != b.size()) return -1;
  int diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (uint64_t x = static_cast<uint64_t>(a[i]) ^ static_cast<uint64_t>(b[i]);
         x != 0; x >>= 1) {
      diff += static_cast<int>(x & 1u);
    }
  }
  return diff;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string out_path = (argc > 1) ? argv[1] : "benchmarks/latest.json";
  auto caps = bitflow::detect_hardware_caps();
  auto gpu = bitflow::create_gpu_backend();
  caps.metal_available = gpu->is_available();
  caps.metal_device = gpu->device_name();

  // 1) LLM-scale 4096 x 11008 matrix exceeding L2 cache.
  constexpr std::size_t kRows = 4096, kCols = 11008, kBatch = 8, kGpuRep = 20;
  constexpr int kScIt = 2, kFastIt = 10, kRuns = 3;
  std::mt19937 rng(0xBE4C158u);
  const std::size_t kg = bitflow::packed_row_bytes(kCols);
  std::vector<uint8_t> w_packed(kRows * kg);
  for (auto& v : w_packed) v = static_cast<uint8_t>(rng() % 243u);
  std::vector<int8_t> x(kCols);
  for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);

  bitflow::Tile16Matrix tmat;
  bitflow::build_tile16_matrix(w_packed.data(), kRows, kCols, tmat);
  const double total_bytes = static_cast<double>(tmat.data.size() + x.size());

  bitflow::LutArena arena;
  arena.ensure_capacity(kg);
#if defined(__aarch64__) || defined(__arm64__)
  arena.build_split_only(x.data(), kCols);
#else
  arena.build_lut243_only(x.data(), kCols);
#endif

  std::vector<int64_t> ys(kRows, 0), yn(kRows, 0), ym(kRows, 0), yg(kRows, 0);
  volatile int64_t sink = 0;

  auto t0 = Clock::now();
  for (int i = 0; i < kScIt; ++i) {
    bitflow::gemv_scalar(w_packed.data(), w_packed.size(), kRows, kCols,
                         x.data(), x.size(), ys.data(), ys.size());
    sink ^= ys[i];
  }
  const double scalar_s = elapsed_s(t0, Clock::now()) / kScIt;
  const double scalar_gbs = static_cast<double>(w_packed.size() + x.size()) / (scalar_s * 1e9);

  bitflow::gemv_neon_tile16(tmat.data.data(), tmat.data.size(), kRows, kCols, arena, yn.data(), kRows);
  std::vector<double> nt, mt, gt;
  for (int r = 0; r < kRuns; ++r) {
    t0 = Clock::now();
    for (int i = 0; i < kFastIt; ++i) {
      bitflow::gemv_neon_tile16(tmat.data.data(), tmat.data.size(), kRows, kCols, arena, yn.data(), kRows);
      sink ^= yn[i];
    }
    nt.push_back(elapsed_s(t0, Clock::now()) / kFastIt);
  }
  const double neon_gbs = total_bytes / (median_val(nt) * 1e9);

  bitflow::ThreadPool pool(caps.cpu_threads);
  pool.gemv_tile16_parallel(tmat.data.data(), tmat.data.size(), kRows, kCols, arena, ym.data(), kRows);
  for (int r = 0; r < kRuns; ++r) {
    t0 = Clock::now();
    for (int i = 0; i < kFastIt; ++i) {
      pool.gemv_tile16_parallel(tmat.data.data(), tmat.data.size(), kRows, kCols, arena, ym.data(), kRows);
      sink ^= ym[i];
    }
    mt.push_back(elapsed_s(t0, Clock::now()) / kFastIt);
  }
  const double mt_gbs = total_bytes / (median_val(mt) * 1e9);

  const uint64_t gh = gpu->register_tile16_weights(tmat.data.data(), tmat.data.size());
  gpu->gemv_tile16_registered(gh, tmat.data.data(), tmat.data.size(), kRows, kCols, x.data(), kCols, yg.data(), kRows, 1);
  for (int r = 0; r < kRuns; ++r) {
    t0 = Clock::now();
    gpu->gemv_tile16_registered(gh, tmat.data.data(), tmat.data.size(), kRows, kCols, x.data(), kCols, yg.data(), kRows, kGpuRep);
    sink ^= yg[r];
    gt.push_back(elapsed_s(t0, Clock::now()) / static_cast<double>(kGpuRep));
  }
  gpu->unregister_weights(gh);
  const double metal_gbs = total_bytes / (median_val(gt) * 1e9);

  std::vector<int8_t> xb(kBatch * kCols);
  for (auto& v : xb) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
  std::vector<int64_t> cb(kBatch * kRows, 0);
  std::vector<bitflow::LutArena> ba;
  bitflow::gemm_tile16_batched(tmat.data.data(), tmat.data.size(), kRows, kCols, xb.data(), kBatch, cb.data(), cb.size(), &pool, ba);
  t0 = Clock::now();
  bitflow::gemm_tile16_batched(tmat.data.data(), tmat.data.size(), kRows, kCols, xb.data(), kBatch, cb.data(), cb.size(), &pool, ba);
  const double bat_eff_gbs = (total_bytes * kBatch) / (elapsed_s(t0, Clock::now()) * 1e9);

  const int hdiff = count_hamming(ys, yn) + count_hamming(ys, ym) + count_hamming(ys, yg);
  (void)sink;

  // 2) Lazy mmap cold load & KV zero-copy fork (12-layer transformer).
  bitflow::ModelConfig spec_cfg{64, 512, 1024, 12, 8, 4, 128};
  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(spec_cfg, 0x158CAFEu, model);
  const std::string mpath = "/tmp/bf158_bench_model.bf158";
  model.save_bf158(mpath);
  bitflow::Bf158MmapFile mm;
  t0 = Clock::now();
  mm.open(mpath, false);
  const double mmap_us = elapsed_us(t0, Clock::now());
  mm.close();
  std::remove(mpath.c_str());

  bitflow::PagedKvCache kv(2, 2, 8);
  kv.create_sequence(1);
  std::vector<int32_t> kvec(16, bitflow::kQ16One);
  for (int i = 0; i < 32; ++i) {
    kv.append_kv(1, 0, kvec.data(), kvec.data());
    kv.append_kv(1, 1, kvec.data(), kvec.data());
  }
  kv.fork_sequence(1, 2);
  const std::size_t kv_fork_bytes = kv.stats().zero_copy_bytes_copied;

  // 3) 5,000-step TTT bounded drift + sparse undo-log rollback.
  std::vector<uint8_t> tw0(16 * bitflow::packed_row_bytes(32)), twt(16 * bitflow::packed_row_bytes(32));
  for (auto& v : tw0) v = static_cast<uint8_t>(rng() % 243u);
  for (auto& v : twt) v = static_cast<uint8_t>(rng() % 243u);
  std::vector<int8_t> tx(32, 5);
  std::vector<int64_t> ty(16, 0);
  bitflow::gemv_scalar(twt.data(), twt.size(), 16, 32, tx.data(), 32, ty.data(), 16);
  bitflow::TernaryTttAdapter ad;
  ad.init(tw0.data(), 16, 32, {4, 1, 64, 4});
  bool ttt_ok = true;
  t0 = Clock::now();
  for (int s = 0; s < 5000; ++s) {
    bitflow::TttStepMetrics m;
    ad.step(tx.data(), 32, ty.data(), 16, m);
    if (m.max_abs_drift > 1) ttt_ok = false;
  }
  const double ttt_us = elapsed_us(t0, Clock::now()) / 5000.0;
  ad.rollback();
  const bool ttt_rb = std::memcmp(ad.active_packed().data(), tw0.data(), tw0.size()) == 0;

  // 4) Merkle verify + 500 tamper trials + batched speculative decode.
  const std::vector<uint32_t> prompt = {1, 5, 9, 13};
  constexpr std::size_t kGen = 32;
  std::vector<uint32_t> gen_toks, spec_toks;
  std::vector<int32_t> logits;
  bitflow::ForwardTrace trace;
  t0 = Clock::now();
  model.generate(prompt, kGen, bitflow::BackendKind::kMultiThread, 42, true, gen_toks, &logits, &trace);
  const double ar_s = elapsed_s(t0, Clock::now());
  const auto receipt = bitflow::build_receipt(model, prompt, trace, logits);
  t0 = Clock::now();
  for (int i = 0; i < 200; ++i) {
    volatile auto rc = bitflow::verify_receipt(receipt);
    (void)rc;
  }
  const double merkle_us = elapsed_us(t0, Clock::now()) / 200.0;
  int detected = 0;
  for (int i = 0; i < 500; ++i) {
    auto mu = receipt;
    mu.merkle_root[static_cast<std::size_t>(i) % 32u] ^= static_cast<uint8_t>(1u << (i % 8));
    if (bitflow::verify_receipt(mu) == bitflow::StatusCode::kTamperDetected) ++detected;
  }

  bitflow::SpeculativeStats sstats;
  t0 = Clock::now();
  bitflow::speculative_generate(model, prompt, kGen, 1, 8, bitflow::BackendKind::kMultiThread, spec_toks, &sstats);
  const double spec_s = elapsed_s(t0, Clock::now());
  const bool spec_exact = (spec_toks == gen_toks);

  std::ofstream ofs(out_path, std::ios::trunc);
  if (!ofs.is_open()) return 1;
  ofs << std::fixed << std::setprecision(4)
      << "{\n"
      << "  \"shannon_efficiency_pct\": " << bitflow::kShannonEfficiencyPct << ",\n"
      << "  \"bits_per_weight\": " << bitflow::kBitsPerWeight << ",\n"
      << "  \"scalar_gemv_gbs\": " << scalar_gbs << ",\n"
      << "  \"neon_gemv_gbs\": " << neon_gbs << ",\n"
      << "  \"mt_gemv_gbs\": " << mt_gbs << ",\n"
      << "  \"metal_gemv_gbs\": " << metal_gbs << ",\n"
      << "  \"neon_vs_scalar_speedup_x\": " << (neon_gbs / scalar_gbs) << ",\n"
      << "  \"mt_vs_scalar_speedup_x\": " << (mt_gbs / scalar_gbs) << ",\n"
      << "  \"metal_vs_scalar_speedup_x\": " << (metal_gbs / scalar_gbs) << ",\n"
      << "  \"batched_gemm_b8_effective_gbs\": " << bat_eff_gbs << ",\n"
      << "  \"cross_backend_hamming_diff\": " << hdiff << ",\n"
      << "  \"bit_exact_verified\": " << (hdiff == 0 ? "true" : "false") << ",\n"
      << "  \"mmap_cold_load_us\": " << mmap_us << ",\n"
      << "  \"kv_fork_zero_copy_bytes\": " << kv_fork_bytes << ",\n"
      << "  \"ttt_step_us\": " << ttt_us << ",\n"
      << "  \"ttt_5k_steps_bounded\": " << (ttt_ok ? "true" : "false") << ",\n"
      << "  \"ttt_rollback_exact\": " << (ttt_rb ? "true" : "false") << ",\n"
      << "  \"merkle_verify_us\": " << merkle_us << ",\n"
      << "  \"merkle_tamper_detection_rate\": " << (static_cast<double>(detected) / 500.0) << ",\n"
      << "  \"speculative_speedup_x\": " << (ar_s / spec_s) << ",\n"
      << "  \"speculative_exact_match\": " << (spec_exact ? "true" : "false") << ",\n"
      << "  \"autoregressive_tok_s\": " << (static_cast<double>(kGen) / ar_s) << ",\n"
      << "  \"speculative_tok_s\": " << (static_cast<double>(kGen) / spec_s) << ",\n"
      << "  \"hw_arch\": \"" << caps.arch << "\",\n"
      << "  \"neon_enabled\": " << (caps.neon_enabled ? "true" : "false") << ",\n"
      << "  \"metal_available\": " << (caps.metal_available ? "true" : "false") << ",\n"
      << "  \"metal_device\": \"" << caps.metal_device << "\",\n"
      << "  \"cpu_threads\": " << caps.cpu_threads << "\n"
      << "}\n";
  return 0;
}
