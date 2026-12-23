#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bitflow/gemv.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/trit5.hpp"

#include <limits>
#include <memory>
#include <mutex>
#include <string>

namespace bitflow {

namespace {

constexpr const char* kMetalKernelSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void bf158_gemv_trit5(
    device const uchar* w_packed [[buffer(0)]],
    device const char* x         [[buffer(1)]],
    device long* y               [[buffer(2)]],
    constant uint& rows          [[buffer(3)]],
    constant uint& cols          [[buffer(4)]],
    constant uint& rbytes        [[buffer(5)]],
    device atomic_uint* err_flag [[buffer(6)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  const uint row_off = row * rbytes;
  long acc = 0;
  for (uint b = 0; b < rbytes; ++b) {
    uchar code = w_packed[row_off + b];
    if (code >= 243u) {
      atomic_store_explicit(err_flag, 1u, memory_order_relaxed);
      return;
    }
    const uint base = b * 5u;
    const uint rem = cols - base;
    const uint limit = rem < 5u ? rem : 5u;
    uchar cur = code;
    for (uint k = 0; k < limit; ++k) {
      int digit = int(cur % 3u) - 1;
      cur = uchar(cur / 3u);
      int xv = int(x[base + k]);
      int pos = -(digit == 1);
      int neg = -(digit == -1);
      acc += long((xv & pos) - (xv & neg));
    }
  }
  y[row] = acc;
}
)";

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

class MetalGpuBackend final : public GpuBackend {
 public:
  MetalGpuBackend() {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    // Skip Metal driver initialization under TSan to prevent false positives
    // inside closed-source system frameworks.
    available_ = false;
    device_name_ = "metal_disabled_under_tsan";
    return;
#endif
#endif
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (device_ == nil) {
        return;
      }
      queue_ = [device_ newCommandQueue];
      if (queue_ == nil) {
        return;
      }
      NSError* err = nil;
      NSString* src = [NSString stringWithUTF8String:kMetalKernelSource];
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      id<MTLLibrary> lib = [device_ newLibraryWithSource:src
                                                 options:opts
                                                   error:&err];
      if (lib == nil || err != nil) {
        return;
      }
      id<MTLFunction> fn = [lib newFunctionWithName:@"bf158_gemv_trit5"];
      if (fn == nil) {
        return;
      }
      pipeline_ = [device_ newComputePipelineStateWithFunction:fn error:&err];
      if (pipeline_ == nil || err != nil) {
        return;
      }
      const char* cname = [[device_ name] UTF8String];
      device_name_ = (cname != nullptr) ? std::string(cname) : "apple_metal";
      available_ = true;
    }
  }

  bool is_available() const noexcept override { return available_; }
  std::string device_name() const override { return device_name_; }

  StatusCode gemv_ternary(const uint8_t* w_packed, std::size_t w_len,
                          std::size_t rows, std::size_t cols, const int8_t* x,
                          std::size_t x_len, int64_t* y,
                          std::size_t y_len) override {
    if (rows == 0 || cols == 0) {
      if (rows > 0 && y != nullptr && y_len >= rows) {
        for (std::size_t r = 0; r < rows; ++r) y[r] = 0;
      }
      return StatusCode::kOk;
    }
    if (w_packed == nullptr || x == nullptr || y == nullptr) {
      return StatusCode::kInvalidArg;
    }
    const std::size_t rbytes = packed_row_bytes(cols);
    std::size_t need_w = 0;
    if (!checked_mul_sz(rows, rbytes, need_w)) {
      return StatusCode::kOverflow;
    }
    if (w_len < need_w || x_len < cols || y_len < rows) {
      return StatusCode::kOutOfRange;
    }
    if (!available_) {
      return gemv_scalar(w_packed, w_len, rows, cols, x, x_len, y, y_len);
    }

    std::lock_guard<std::mutex> lk(mu_);
    @autoreleasepool {
      const uint32_t u_rows = static_cast<uint32_t>(rows);
      const uint32_t u_cols = static_cast<uint32_t>(cols);
      const uint32_t u_rbytes = static_cast<uint32_t>(rbytes);
      uint32_t zero_err = 0;

      id<MTLBuffer> buf_w =
          [device_ newBufferWithBytes:w_packed
                               length:need_w
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_x =
          [device_ newBufferWithBytes:x
                               length:cols
                              options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_y =
          [device_ newBufferWithLength:rows * sizeof(int64_t)
                               options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_err =
          [device_ newBufferWithBytes:&zero_err
                               length:sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
      if (!buf_w || !buf_x || !buf_y || !buf_err) {
        return StatusCode::kOutOfMemory;
      }

      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pipeline_];
      [enc setBuffer:buf_w offset:0 atIndex:0];
      [enc setBuffer:buf_x offset:0 atIndex:1];
      [enc setBuffer:buf_y offset:0 atIndex:2];
      [enc setBytes:&u_rows length:sizeof(uint32_t) atIndex:3];
      [enc setBytes:&u_cols length:sizeof(uint32_t) atIndex:4];
      [enc setBytes:&u_rbytes length:sizeof(uint32_t) atIndex:5];
      [enc setBuffer:buf_err offset:0 atIndex:6];

      const NSUInteger tg_max = pipeline_.maxTotalThreadsPerThreadgroup;
      const NSUInteger tg_size = (tg_max < 256u) ? tg_max : 256u;
      const MTLSize grid = MTLSizeMake(rows, 1, 1);
      const MTLSize tg = MTLSizeMake(rows < tg_size ? rows : tg_size, 1, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];

      const uint32_t err_val =
          *static_cast<const uint32_t*>([buf_err contents]);
      if (err_val != 0u) {
        return StatusCode::kInvalidEncoding;
      }
      const int64_t* gpu_y = static_cast<const int64_t*>([buf_y contents]);
      for (std::size_t r = 0; r < rows; ++r) {
        y[r] = gpu_y[r];
      }
      return StatusCode::kOk;
    }
  }

 private:
  bool available_ = false;
  std::string device_name_ = "none";
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> pipeline_ = nil;
  std::mutex mu_;
};

}  // namespace

std::unique_ptr<GpuBackend> create_gpu_backend() {
  return std::make_unique<MetalGpuBackend>();
}

}  // namespace bitflow
