#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>

namespace bitflow {

inline constexpr std::size_t kCacheLine = 64;
inline constexpr uint32_t kVersionMajor = 1;
inline constexpr uint32_t kVersionMinor = 0;
inline constexpr uint32_t kVersionPatch = 0;
inline constexpr int32_t kQ16Shift = 16;
inline constexpr int32_t kQ16One = 1 << kQ16Shift;

enum class BackendKind : uint32_t {
  kScalar = 0,
  kNeon = 1,
  kMultiThread = 2,
  kMetal = 3,
  kNeonI2sSdot = 4,
  kMetalGraph = 5,
  kAuto = 6,
};

constexpr const char* backend_to_string(BackendKind b) noexcept {
  switch (b) {
    case BackendKind::kScalar: return "scalar";
    case BackendKind::kNeon: return "neon";
    case BackendKind::kMultiThread: return "mt";
    case BackendKind::kMetal: return "metal";
    case BackendKind::kNeonI2sSdot: return "i2s_sdot";
    case BackendKind::kMetalGraph: return "metal_graph";
    case BackendKind::kAuto: return "auto";
  }
  return "unknown";
}

struct HardwareCaps {
  std::string arch;
  bool neon_enabled = false;
  bool crc32_hw_enabled = false;
  bool metal_available = false;
  std::string metal_device = "none";
  uint32_t cpu_threads = 1;
};

inline HardwareCaps detect_hardware_caps() {
  HardwareCaps caps;
#if defined(__aarch64__) || defined(__arm64__)
  caps.arch = "arm64";
  caps.neon_enabled = true;
#elif defined(__x86_64__) || defined(_M_X64)
  caps.arch = "x86_64";
  caps.neon_enabled = false;
#else
  caps.arch = "portable";
  caps.neon_enabled = false;
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
  caps.crc32_hw_enabled = true;
#else
  caps.crc32_hw_enabled = false;
#endif

  const unsigned n = std::thread::hardware_concurrency();
  caps.cpu_threads = n > 0 ? static_cast<uint32_t>(n) : 1u;
  return caps;
}

}  // namespace bitflow
