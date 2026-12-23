#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bitflow {

struct SafeTensorsImportStats {
  std::size_t tensors_converted = 0;
  std::size_t bytes_read = 0;
  std::size_t bytes_written = 0;
  double max_mse = 0.0;
  std::string sha256_hex;
};

// Exact IEEE-754 bit decoders (no external deps, zero UB).
StatusCode decode_fp16_to_f32(uint16_t bits, float& out) noexcept;
StatusCode decode_bf16_to_f32(uint16_t bits, float& out) noexcept;

// Exact BitNet b1.58 AbsMean ternary quantizer:
//   gamma = (1 / (rows * cols)) * sum(|W_ij|)
//   Q_ij  = clip(round(W_ij / gamma), -1, +1) in {-1, 0, +1}
StatusCode quantize_absmean_ternary(const float* src, std::size_t rows,
                                    std::size_t cols,
                                    std::vector<int8_t>& out_trits,
                                    float& out_scale, double& out_mse);

// Zero-dep binary .safetensors (FP32 / FP16 / BF16) -> 64B-aligned TILE16
// .bf158 converter with strict JSON/offset/overflow bounds checking.
StatusCode convert_safetensors_buffer_to_bf158(
    const uint8_t* data, std::size_t size, std::vector<uint8_t>& out_bytes,
    SafeTensorsImportStats* stats = nullptr);

StatusCode convert_safetensors_to_bf158(const std::string& in_path,
                                      const std::string& out_path,
                                      SafeTensorsImportStats* stats = nullptr);

}  // namespace bitflow
