#include "bitflow/bf158_format.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bitflow {

Bf158MmapFile::~Bf158MmapFile() { close(); }

Bf158MmapFile::Bf158MmapFile(Bf158MmapFile&& other) noexcept
    : base_(other.base_),
      size_(other.size_),
      fd_(other.fd_),
      arch_flags_(other.arch_flags_),
      payload_verified_(other.payload_verified_),
      tensors_(std::move(other.tensors_)) {
  other.base_ = nullptr;
  other.size_ = 0;
  other.fd_ = -1;
  other.payload_verified_ = false;
}

Bf158MmapFile& Bf158MmapFile::operator=(Bf158MmapFile&& other) noexcept {
  if (this != &other) {
    close();
    base_ = other.base_;
    size_ = other.size_;
    fd_ = other.fd_;
    arch_flags_ = other.arch_flags_;
    payload_verified_ = other.payload_verified_;
    tensors_ = std::move(other.tensors_);
    other.base_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
    other.payload_verified_ = false;
  }
  return *this;
}

void Bf158MmapFile::close() noexcept {
  tensors_.clear();
  if (base_ != nullptr && size_ > 0) {
    ::munmap(base_, size_);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
  base_ = nullptr;
  size_ = 0;
  fd_ = -1;
  arch_flags_ = 0;
  payload_verified_ = false;
}

StatusCode Bf158MmapFile::open(const std::string& path,
                               bool verify_payload_eager) {
  close();
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) return StatusCode::kIoError;
  struct stat st{};
  if (::fstat(fd_, &st) != 0 ||
      st.st_size < static_cast<off_t>(sizeof(Bf158Header))) {
    close();
    return StatusCode::kCorruptFormat;
  }
  size_ = static_cast<std::size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapped == MAP_FAILED) {
    close();
    return StatusCode::kIoError;
  }
  base_ = static_cast<uint8_t*>(mapped);
  const StatusCode vst = bf158_validate_buffer(
      base_, size_, arch_flags_, tensors_, verify_payload_eager);
  if (vst != StatusCode::kOk) {
    close();
    return vst;
  }
  payload_verified_ = verify_payload_eager;
  return StatusCode::kOk;
}

StatusCode Bf158MmapFile::verify_payload() const noexcept {
  if (!base_) return StatusCode::kUnavailable;
  return bf158_verify_payload_buffer(base_, size_, tensors_);
}

StatusCode Bf158MmapFile::verify_full_integrity(
    Sha256Digest* out_digest) const noexcept {
  if (!base_) return StatusCode::kUnavailable;
  const StatusCode st = bf158_verify_payload_buffer(base_, size_, tensors_);
  if (st != StatusCode::kOk) return st;
  if (out_digest) *out_digest = Sha256::hash(base_, size_);
  return StatusCode::kOk;
}

const Bf158TensorView* Bf158MmapFile::find_tensor(
    const std::string& name) const noexcept {
  for (const auto& t : tensors_) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

}  // namespace bitflow
