#pragma once

#include "bitflow/status.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bitflow {

struct GgufImportStats {
  std::size_t kv_entries_parsed = 0;
  std::size_t tensors_converted = 0;
  std::size_t bytes_read = 0;
  std::size_t bytes_written = 0;
  double max_mse = 0.0;
  std::string sha256_hex;
};

// Streaming chunked GGUF v3 (F32 / F16 / Q8_0) -> 64B-aligned TILE16 trit5
// .bf158 converter with bounded <= 16 MB scratch RAM and strict fuzz hardening.
StatusCode convert_gguf_buffer_to_bf158(const uint8_t* data, std::size_t size,
                                        std::vector<uint8_t>& out_bytes,
                                        GgufImportStats* stats = nullptr);

StatusCode convert_gguf_to_bf158(const std::string& in_path,
                                 const std::string& out_path,
                                 GgufImportStats* stats = nullptr);

}  // namespace bitflow
