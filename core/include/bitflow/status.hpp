#pragma once

#include <cstdint>

namespace bitflow {

enum class StatusCode : uint32_t {
  kOk = 0,
  kInvalidArg = 1,
  kInvalidEncoding = 2,
  kOutOfRange = 3,
  kOverflow = 4,
  kIoError = 5,
  kCorruptFormat = 6,
  kChecksumMismatch = 7,
  kOutOfMemory = 8,
  kUnavailable = 9,
  kTamperDetected = 10,
};

constexpr const char* status_to_string(StatusCode code) noexcept {
  switch (code) {
    case StatusCode::kOk: return "ok";
    case StatusCode::kInvalidArg: return "invalid_arg";
    case StatusCode::kInvalidEncoding: return "invalid_encoding";
    case StatusCode::kOutOfRange: return "out_of_range";
    case StatusCode::kOverflow: return "overflow";
    case StatusCode::kIoError: return "io_error";
    case StatusCode::kCorruptFormat: return "corrupt_format";
    case StatusCode::kChecksumMismatch: return "checksum_mismatch";
    case StatusCode::kOutOfMemory: return "out_of_memory";
    case StatusCode::kUnavailable: return "unavailable";
    case StatusCode::kTamperDetected: return "tamper_detected";
  }
  return "unknown";
}

}  // namespace bitflow
