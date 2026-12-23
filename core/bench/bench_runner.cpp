#include "bitflow/bf158_format.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/kv_cache.hpp"
#include "bitflow/merkle_receipt.hpp"
#include "bitflow/speculative.hpp"
#include "bitflow/thread_pool.hpp"
#include "bitflow/transformer.hpp"
#include "bitflow/trit5.hpp"
#include "bitflow/ttt_adapter.hpp"
#include "bitflow/types.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

int count_hamming_diff(const std::vector<int64_t>& a,
                       const std::vector<int64_t>& b) {
  if (a.size() != b.size()) return -1;
  int diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    uint64_t x = static_cast<uint64_t>(a[i]) ^ static_cast<uint64_t>(b[i]);
    while (x != 0) {
      diff += static_cast<int>(x & 1u);
      x >>= 1;
    }
  }
  return diff;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string out_path =
      (argc > 1) ? std::string(argv[1]) : std::string("benchmarks/latest.json");

  auto caps = bitflow::detect_hardware_caps();
  auto gpu = bitflow::create_gpu_backend();
  caps.metal_available = gpu->is_available();
  caps.metal_device = gpu->device_name();

  // 1) GEMV throughput & 0-bit cross-backend parity across 2048x1024 matrix.
  constexpr std::size_t kRows = 2048;
  constexpr std::size_t kCols = 1024;
  constexpr int kIters = 10;
  std::mt19937 rng(0xBE4C158u);
  std::vector<int8_t> w_raw(kRows * kCols);
  std::vector<int8_t> x(kCols);
  for (auto& v : w_raw) v = static_cast<int8_t>(static_cast<int>(rng() % 3u) - 1);
  for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);

  const std::size_t rbytes = bitflow::packed_row_bytes(kCols);
  std::vector<uint8_t> w_packed(kRows * rbytes);
  bitflow::pack_matrix_trit5(w_raw.data(), kRows, kCols, w_packed.data(),
                             w_packed.size());
  const double total_bytes = static_cast<double>(w_packed.size() + x.size());

  std::vector<int64_t> y_scalar(kRows, 0), y_neon(kRows, 0), y_mt(kRows, 0),
      y_metal(kRows, 0);

  auto t0 = Clock::now();
  for (int i = 0; i < kIters; ++i) {
    bitflow::gemv_scalar(w_packed.data(), w_packed.size(), kRows, kCols,
                         x.data(), x.size(), y_scalar.data(), y_scalar.size());
  }
  const double scalar_s = std::chrono::duration<double>(Clock::now() - t0).count();
  const double scalar_gbs = (total_bytes * kIters) / (scalar_s * 1e9);

  t0 = Clock::now();
  for (int i = 0; i < kIters; ++i) {
    bitflow::gemv_neon(w_packed.data(), w_packed.size(), kRows, kCols, x.data(),
                       x.size(), y_neon.data(), y_neon.size());
  }
  const double neon_s = std::chrono::duration<double>(Clock::now() - t0).count();
  const double neon_gbs = (total_bytes * kIters) / (neon_s * 1e9);

  bitflow::ThreadPool pool(caps.cpu_threads);
  t0 = Clock::now();
  for (int i = 0; i < kIters; ++i) {
    pool.gemv_parallel(w_packed.data(), w_packed.size(), kRows, kCols, x.data(),
                       x.size(), y_mt.data(), y_mt.size());
  }
  const double mt_s = std::chrono::duration<double>(Clock::now() - t0).count();
  const double mt_gbs = (total_bytes * kIters) / (mt_s * 1e9);

  // Warmup Metal once then measure steady-state unified-memory dispatch.
  gpu->gemv_ternary(w_packed.data(), w_packed.size(), kRows, kCols, x.data(),
                    x.size(), y_metal.data(), y_metal.size());
  t0 = Clock::now();
  for (int i = 0; i < kIters; ++i) {
    gpu->gemv_ternary(w_packed.data(), w_packed.size(), kRows, kCols, x.data(),
                      x.size(), y_metal.data(), y_metal.size());
  }
  const double metal_s = std::chrono::duration<double>(Clock::now() - t0).count();
  const double metal_gbs = (total_bytes * kIters) / (metal_s * 1e9);

  const int hdiff = count_hamming_diff(y_scalar, y_neon) +
                    count_hamming_diff(y_scalar, y_mt) +
                    count_hamming_diff(y_scalar, y_metal);
  const bool bit_exact = (hdiff == 0);

  // 2) Cold mmap load latency.
  bitflow::ModelConfig cfg{64, 32, 64, 3, 4, 2, 128};
  bitflow::TernaryTransformer model;
  bitflow::TernaryTransformer::create_synthetic(cfg, 0x158CAFEu, model);
  const std::string model_path = "/tmp/bf158_bench_model.bf158";
  model.save_bf158(model_path);
  bitflow::Bf158MmapFile mmap_file;
  t0 = Clock::now();
  mmap_file.open(model_path);
  const double mmap_cold_us = elapsed_us(t0, Clock::now());
  mmap_file.close();
  std::remove(model_path.c_str());

  // 3) KV-cache zero-copy prefix fork telemetry.
  bitflow::PagedKvCache kv(2, 2, 8);
  kv.create_sequence(1);
  std::vector<int32_t> kvec(16, bitflow::kQ16One);
  for (int i = 0; i < 32; ++i) {
    kv.append_kv(1, 0, kvec.data(), kvec.data());
    kv.append_kv(1, 1, kvec.data(), kvec.data());
  }
  kv.fork_sequence(1, 2);
  const std::size_t kv_fork_bytes = kv.stats().zero_copy_bytes_copied;

  // 4) TTT bounded drift (1,000 steps) + rollback exactness.
  constexpr std::size_t tRows = 16, tCols = 32;
  std::vector<int8_t> tw0(tRows * tCols), twt(tRows * tCols), tx(tCols);
  for (auto& v : tw0) v = static_cast<int8_t>(static_cast<int>(rng() % 3u) - 1);
  for (auto& v : twt) v = static_cast<int8_t>(static_cast<int>(rng() % 3u) - 1);
  for (auto& v : tx) v = static_cast<int8_t>(static_cast<int>(rng() % 31u) - 15);
  std::vector<uint8_t> tw0_p(tRows * bitflow::packed_row_bytes(tCols));
  std::vector<uint8_t> twt_p(tRows * bitflow::packed_row_bytes(tCols));
  bitflow::pack_matrix_trit5(tw0.data(), tRows, tCols, tw0_p.data(), tw0_p.size());
  bitflow::pack_matrix_trit5(twt.data(), tRows, tCols, twt_p.data(), twt_p.size());
  std::vector<int64_t> ty(tRows, 0);
  bitflow::gemv_scalar(twt_p.data(), twt_p.size(), tRows, tCols, tx.data(),
                       tx.size(), ty.data(), ty.size());
  bitflow::TernaryTttAdapter adapter;
  bitflow::TttConfig tcfg{4, 1, 64, 4};
  adapter.init(tw0_p.data(), tRows, tCols, tcfg);
  bool ttt_bounded = true;
  t0 = Clock::now();
  for (int s = 0; s < 1000; ++s) {
    bitflow::TttStepMetrics m;
    adapter.step(tx.data(), tx.size(), ty.data(), ty.size(), m);
    if (m.max_abs_drift > tcfg.max_drift) ttt_bounded = false;
  }
  const double ttt_step_us = elapsed_us(t0, Clock::now()) / 1000.0;
  adapter.rollback();
  const bool ttt_rb_exact =
      std::memcmp(adapter.active_packed().data(), tw0_p.data(), tw0_p.size()) == 0;

  // 5) Merkle verify latency + single-bit tamper detection rate.
  const std::vector<uint32_t> prompt = {1, 5, 9, 13};
  std::vector<uint32_t> gen_toks, spec_toks;
  std::vector<int32_t> logits;
  bitflow::ForwardTrace trace;
  t0 = Clock::now();
  model.generate(prompt, 12, bitflow::BackendKind::kNeon, 42, true, gen_toks,
                 &logits, &trace);
  const double ar_us = elapsed_us(t0, Clock::now());
  const auto receipt = bitflow::build_receipt(model, prompt, trace, logits);
  t0 = Clock::now();
  for (int i = 0; i < 200; ++i) {
    volatile auto rc = bitflow::verify_receipt(receipt);
    (void)rc;
  }
  const double merkle_verify_us = elapsed_us(t0, Clock::now()) / 200.0;

  int detected = 0;
  constexpr int kTamperTrials = 200;
  for (int i = 0; i < kTamperTrials; ++i) {
    auto mutant = receipt;
    mutant.merkle_root[static_cast<std::size_t>(i) % 32u] ^=
        static_cast<uint8_t>(1u << (i % 8));
    if (bitflow::verify_receipt(mutant) == bitflow::StatusCode::kTamperDetected) {
      ++detected;
    }
  }
  const double tamper_rate =
      static_cast<double>(detected) / static_cast<double>(kTamperTrials);

  // 6) Speculative self-verification decode exact match + measured speedup.
  bitflow::SpeculativeStats sstats;
  t0 = Clock::now();
  bitflow::speculative_generate(model, prompt, 12, 1, 3,
                                bitflow::BackendKind::kNeon, spec_toks,
                                &sstats);
  const double spec_us = elapsed_us(t0, Clock::now());
  const bool spec_exact = (spec_toks == gen_toks);
  const double spec_speedup = (spec_us > 0.0) ? (ar_us / spec_us) : 1.0;

  std::ofstream ofs(out_path, std::ios::trunc);
  if (!ofs.is_open()) {
    std::cerr << "Failed to open " << out_path << "\n";
    return 1;
  }
  ofs << std::fixed << std::setprecision(4)
      << "{\n"
      << "  \"shannon_efficiency_pct\": " << bitflow::kShannonEfficiencyPct << ",\n"
      << "  \"bits_per_weight\": " << bitflow::kBitsPerWeight << ",\n"
      << "  \"scalar_gemv_gbs\": " << scalar_gbs << ",\n"
      << "  \"mt_gemv_gbs\": " << mt_gbs << ",\n"
      << "  \"neon_gemv_gbs\": " << neon_gbs << ",\n"
      << "  \"metal_gemv_gbs\": " << metal_gbs << ",\n"
      << "  \"cross_backend_hamming_diff\": " << hdiff << ",\n"
      << "  \"bit_exact_verified\": " << (bit_exact ? "true" : "false") << ",\n"
      << "  \"mmap_cold_load_us\": " << mmap_cold_us << ",\n"
      << "  \"kv_fork_zero_copy_bytes\": " << kv_fork_bytes << ",\n"
      << "  \"ttt_step_us\": " << ttt_step_us << ",\n"
      << "  \"ttt_1k_steps_bounded\": " << (ttt_bounded ? "true" : "false") << ",\n"
      << "  \"ttt_rollback_exact\": " << (ttt_rb_exact ? "true" : "false") << ",\n"
      << "  \"merkle_verify_us\": " << merkle_verify_us << ",\n"
      << "  \"merkle_tamper_detection_rate\": " << tamper_rate << ",\n"
      << "  \"speculative_speedup_x\": " << spec_speedup << ",\n"
      << "  \"speculative_exact_match\": " << (spec_exact ? "true" : "false") << ",\n"
      << "  \"hw_arch\": \"" << caps.arch << "\",\n"
      << "  \"neon_enabled\": " << (caps.neon_enabled ? "true" : "false") << ",\n"
      << "  \"metal_available\": " << (caps.metal_available ? "true" : "false") << ",\n"
      << "  \"metal_device\": \"" << caps.metal_device << "\",\n"
      << "  \"cpu_threads\": " << caps.cpu_threads << "\n"
      << "}\n";
  return 0;
}
