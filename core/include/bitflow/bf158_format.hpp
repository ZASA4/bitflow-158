#pragma once

#include "bitflow/status.hpp"
#include "bitflow/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bitflow {

inline constexpr uint8_t kBf158Magic[8] = {'B', 'F', '1', '5', '8', '\0', '\1', '\0'};
inline constexpr uint32_t kBf158Version = 1u;
inline constexpr uint32_t kBf158MaxTensors = 4096u;

enum class TensorDtype : uint32_t {
  kTrit5 = 1,
  kQ16 = 2,
};

struct alignas(kCacheLine) Bf158Header {
  uint8_t magic[8];
  uint32_t version;
  uint32_t arch_flags;
  uint32_t tensor_count;
  uint32_t header_crc32c;
  uint64_t payload_offset;
  uint64_t payload_size;
  uint32_t payload_crc32c;
  uint32_t reserved;
  uint8_t pad[16];
};
static_assert(sizeof(Bf158Header) == 64, "Bf158Header must be 64 bytes");

struct alignas(kCacheLine) Bf158TensorDesc {
  char name[32];
  uint32_t dtype;
  uint32_t rows;
  uint32_t cols;
  uint32_t reserved;
  uint64_t data_offset;
  uint64_t data_bytes;
};
static_assert(sizeof(Bf158TensorDesc) == 64, "Bf158TensorDesc must be 64 bytes");

struct Bf158WriteTensor {
  std::string name;
  TensorDtype dtype = TensorDtype::kTrit5;
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<uint8_t> data;
};

struct Bf158TensorView {
  std::string name;
  TensorDtype dtype = TensorDtype::kTrit5;
  uint32_t rows = 0;
  uint32_t cols = 0;
  const uint8_t* data = nullptr;
  std::size_t data_bytes = 0;
};

StatusCode bf158_write_file(const std::string& path, uint32_t arch_flags,
                            const std::vector<Bf158WriteTensor>& tensors);

StatusCode bf158_serialize(uint32_t arch_flags,
                           const std::vector<Bf158WriteTensor>& tensors,
                           std::vector<uint8_t>& out_bytes);

class Bf158MmapFile {
 public:
  Bf158MmapFile() = default;
  ~Bf158MmapFile();

  Bf158MmapFile(const Bf158MmapFile&) = delete;
  Bf158MmapFile& operator=(const Bf158MmapFile&) = delete;
  Bf158MmapFile(Bf158MmapFile&& other) noexcept;
  Bf158MmapFile& operator=(Bf158MmapFile&& other) noexcept;

  StatusCode open(const std::string& path);
  void close() noexcept;

  bool is_open() const noexcept { return base_ != nullptr; }
  const uint8_t* raw_bytes() const noexcept { return base_; }
  std::size_t file_size() const noexcept { return size_; }
  uint32_t arch_flags() const noexcept { return arch_flags_; }
  const std::vector<Bf158TensorView>& tensors() const noexcept {
    return tensors_;
  }
  const Bf158TensorView* find_tensor(const std::string& name) const noexcept;

 private:
  uint8_t* base_ = nullptr;
  std::size_t size_ = 0;
  int fd_ = -1;
  uint32_t arch_flags_ = 0;
  std::vector<Bf158TensorView> tensors_;
};

// Pure in-memory validator used by both mmap loader and hostile fuzzer.
StatusCode bf158_validate_buffer(const uint8_t* data, std::size_t size,
                                 uint32_t& out_arch_flags,
                                 std::vector<Bf158TensorView>& out_tensors);

}  // namespace bitflow
