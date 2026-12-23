#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend_metal_shaders.hpp"
#include "bitflow/gemm_batched.hpp"
#include "bitflow/gemv.hpp"
#include "bitflow/gemv_neon.hpp"
#include "bitflow/gpu_backend.hpp"
#include "bitflow/trit5.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace bitflow {

namespace {

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > std::numeric_limits<std::size_t>::max() / b) return false;
  out = a * b;
  return true;
}

class MetalGpuBackend final : public GpuBackend {
 public:
  MetalGpuBackend() {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    device_name_ = "metal_disabled_under_tsan";
    return;
#endif
#endif
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) return;
      queue_ = [device_ newCommandQueue];
      if (!queue_) return;
      NSError* err = nil;
      NSString* src = [NSString stringWithUTF8String:kBitFlowMetalShaders];
      id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:[[MTLCompileOptions alloc] init] error:&err];
      if (!lib || err) return;
      p_legacy_ = [device_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bf158_gemv_trit5"] error:&err];
      p_lut_ = [device_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bf158_build_split_luts"] error:&err];
      p_tile16_ = [device_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bf158_gemv_tile16_tmac"] error:&err];
      p_gemm_ = [device_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bf158_gemm_tile16_tmac"] error:&err];
      if (!p_legacy_ || !p_lut_ || !p_tile16_ || !p_gemm_ || err) return;
      const char* cname = [[device_ name] UTF8String];
      device_name_ = cname ? std::string(cname) : "apple_metal";
      available_ = true;
    }
  }

  bool is_available() const noexcept override { return available_; }
  std::string device_name() const override { return device_name_; }

  uint64_t register_tile16_weights(const uint8_t* tile16, std::size_t len) override {
    if (!available_ || !tile16 || len == 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    @autoreleasepool {
      id<MTLBuffer> buf = [device_ newBufferWithBytes:tile16 length:len options:MTLResourceStorageModeShared];
      if (!buf) return 0;
      const uint64_t h = next_handle_++;
      reg_buffers_.emplace(h, buf);
      return h;
    }
  }

  void unregister_weights(uint64_t handle) override {
    if (handle == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    reg_buffers_.erase(handle);
  }

  StatusCode gemv_ternary(const uint8_t* w_packed, std::size_t w_len, std::size_t rows,
                          std::size_t cols, const int8_t* x, std::size_t x_len,
                          int64_t* y, std::size_t y_len) override {
    if (rows == 0 || cols == 0) {
      if (rows > 0 && y && y_len >= rows) std::memset(y, 0, rows * sizeof(int64_t));
      return StatusCode::kOk;
    }
    const std::size_t rb = packed_row_bytes(cols);
    std::size_t need_w = 0;
    if (!w_packed || !x || !y) return StatusCode::kInvalidArg;
    if (!checked_mul_sz(rows, rb, need_w)) return StatusCode::kOverflow;
    if (w_len < need_w || x_len < cols || y_len < rows) return StatusCode::kOutOfRange;
    if (!available_) return gemv_scalar(w_packed, w_len, rows, cols, x, x_len, y, y_len);
    std::lock_guard<std::mutex> lk(mu_);
    @autoreleasepool {
      ensure_scratch(cols, rows * sizeof(int64_t), 0, 0);
      id<MTLBuffer> bw = [device_ newBufferWithBytes:w_packed length:need_w options:MTLResourceStorageModeShared];
      if (!bw || !sx_ || !sy_ || !serr_) return StatusCode::kOutOfMemory;
      std::memcpy([sx_ contents], x, cols);
      *static_cast<uint32_t*>([serr_ contents]) = 0u;
      const uint32_t ur = static_cast<uint32_t>(rows), uc = static_cast<uint32_t>(cols), ug = static_cast<uint32_t>(rb);
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:p_legacy_];
      [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:sx_ offset:0 atIndex:1];
      [enc setBuffer:sy_ offset:0 atIndex:2]; [enc setBytes:&ur length:4 atIndex:3];
      [enc setBytes:&uc length:4 atIndex:4]; [enc setBytes:&ug length:4 atIndex:5];
      [enc setBuffer:serr_ offset:0 atIndex:6];
      [enc dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake((rows < 256u) ? rows : 256u, 1, 1)];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (*static_cast<const uint32_t*>([serr_ contents]) != 0u) return StatusCode::kInvalidEncoding;
      std::memcpy(y, [sy_ contents], rows * sizeof(int64_t));
      return StatusCode::kOk;
    }
  }

  StatusCode gemv_tile16_registered(uint64_t handle, const uint8_t* fb, std::size_t flen,
                                    std::size_t rows, std::size_t cols, const int8_t* x,
                                    std::size_t x_len, int64_t* y, std::size_t y_len,
                                    std::size_t repeat_iters) override {
    if (repeat_iters <= 1u) { GpuProjectionOp op{handle, fb, flen, rows, cols, y, y_len}; return gemv_graph_execute(x, x_len, &op, 1u); }
    if (rows == 0 || cols == 0) return StatusCode::kOk;
    if (!x || !y || x_len < cols || y_len < rows) return StatusCode::kInvalidArg;
    if (!available_) return fallback_gemv(fb, flen, rows, cols, x, x_len, y, y_len, repeat_iters);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = reg_buffers_.find(handle);
    if (it == reg_buffers_.end()) return fallback_gemv(fb, flen, rows, cols, x, x_len, y, y_len, repeat_iters);
    @autoreleasepool {
      const std::size_t kg = packed_row_bytes(cols);
      ensure_scratch(cols, rows * sizeof(int64_t), kg * 32u * sizeof(int16_t), kg * 16u * sizeof(int16_t));
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      encode_split_luts(enc, x, cols, kg, 1u);
      const uint32_t ur = static_cast<uint32_t>(rows), ug = static_cast<uint32_t>(kg);
      [enc setComputePipelineState:p_tile16_];
      [enc setBuffer:it->second offset:0 atIndex:0]; [enc setBuffer:sl27_ offset:0 atIndex:1];
      [enc setBuffer:sl9_ offset:0 atIndex:2]; [enc setBuffer:sy_ offset:0 atIndex:3];
      [enc setBytes:&ur length:4 atIndex:4]; [enc setBytes:&ug length:4 atIndex:5];
      [enc setBuffer:serr_ offset:0 atIndex:6];
      const NSUInteger ntgs = (((rows + 15u) >> 4) + 3u) >> 2;
      for (std::size_t i = 0; i < repeat_iters; ++i) [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (*static_cast<const uint32_t*>([serr_ contents]) != 0u) return StatusCode::kInvalidEncoding;
      std::memcpy(y, [sy_ contents], rows * sizeof(int64_t));
      return StatusCode::kOk;
    }
  }
  StatusCode gemv_graph_execute(const int8_t* x, std::size_t x_len, const GpuProjectionOp* ops, std::size_t num_ops) override {
    if (num_ops == 0) return StatusCode::kOk;
    if (!x || !ops) return StatusCode::kInvalidArg;
    const std::size_t cols = ops[0].cols;
    if (cols == 0) return StatusCode::kOk;
    if (x_len < cols) return StatusCode::kOutOfRange;
    std::size_t total_rows = 0;
    for (std::size_t i = 0; i < num_ops; ++i) { if (ops[i].cols != cols || !ops[i].y_out || ops[i].y_len < ops[i].rows) return StatusCode::kInvalidArg; total_rows += ops[i].rows; }
    if (total_rows == 0) return StatusCode::kOk;
    if (!available_) return fallback_graph(x, x_len, ops, num_ops);
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<id<MTLBuffer>> wbufs(num_ops, nil);
    for (std::size_t i = 0; i < num_ops; ++i) { auto it = reg_buffers_.find(ops[i].handle); if (it == reg_buffers_.end()) return fallback_graph(x, x_len, ops, num_ops); wbufs[i] = it->second; }
    @autoreleasepool {
      const std::size_t kg = packed_row_bytes(cols);
      ensure_scratch(cols, total_rows * sizeof(int64_t), kg * 32u * sizeof(int16_t), kg * 16u * sizeof(int16_t));
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      encode_split_luts(enc, x, cols, kg, 1u);
      const uint32_t ug = static_cast<uint32_t>(kg);
      [enc setComputePipelineState:p_tile16_];
      [enc setBuffer:sl27_ offset:0 atIndex:1]; [enc setBuffer:sl9_ offset:0 atIndex:2];
      [enc setBytes:&ug length:4 atIndex:5]; [enc setBuffer:serr_ offset:0 atIndex:6];
      std::size_t y_off = 0;
      for (std::size_t i = 0; i < num_ops; ++i) {
        if (ops[i].rows == 0) continue;
        const uint32_t ur = static_cast<uint32_t>(ops[i].rows);
        [enc setBuffer:wbufs[i] offset:0 atIndex:0]; [enc setBuffer:sy_ offset:y_off * sizeof(int64_t) atIndex:3]; [enc setBytes:&ur length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((((ops[i].rows + 15u) >> 4) + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
        y_off += ops[i].rows;
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (*static_cast<const uint32_t*>([serr_ contents]) != 0u) return StatusCode::kInvalidEncoding;
      const int64_t* base_y = static_cast<const int64_t*>([sy_ contents]);
      y_off = 0;
      for (std::size_t i = 0; i < num_ops; ++i) { if (ops[i].rows > 0) std::memcpy(ops[i].y_out, base_y + y_off, ops[i].rows * sizeof(int64_t)); y_off += ops[i].rows; }
      return StatusCode::kOk;
    }
  }

  StatusCode gemm_tile16_registered(uint64_t handle, const uint8_t* fb, std::size_t flen,
                                    std::size_t rows, std::size_t cols, const int8_t* xb,
                                    std::size_t batch, int64_t* c_out, std::size_t c_len,
                                    std::size_t repeat_iters) override {
    if (batch == 0 || rows == 0 || cols == 0) return StatusCode::kOk;
    if (!xb || !c_out || c_len < batch * rows) return StatusCode::kInvalidArg;
    if (!available_) return fallback_gemm(fb, flen, rows, cols, xb, batch, c_out, c_len);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = reg_buffers_.find(handle);
    if (it == reg_buffers_.end()) return fallback_gemm(fb, flen, rows, cols, xb, batch, c_out, c_len);
    @autoreleasepool {
      const std::size_t kg = packed_row_bytes(cols), ybytes = batch * rows * sizeof(int64_t);
      ensure_scratch(batch * cols, ybytes, batch * kg * 32u * sizeof(int16_t), batch * kg * 16u * sizeof(int16_t));
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      encode_split_luts(enc, xb, cols, kg, batch);
      const uint32_t ur = static_cast<uint32_t>(rows), ug = static_cast<uint32_t>(kg), ub = static_cast<uint32_t>(batch);
      [enc setComputePipelineState:p_gemm_];
      [enc setBuffer:it->second offset:0 atIndex:0]; [enc setBuffer:sl27_ offset:0 atIndex:1];
      [enc setBuffer:sl9_ offset:0 atIndex:2]; [enc setBuffer:sy_ offset:0 atIndex:3];
      [enc setBytes:&ur length:4 atIndex:4]; [enc setBytes:&ug length:4 atIndex:5];
      [enc setBytes:&ub length:4 atIndex:6]; [enc setBuffer:serr_ offset:0 atIndex:7];
      const NSUInteger ntgs = (((rows + 15u) >> 4) + 1u) >> 1, bg = (batch + 3u) >> 2;
      for (std::size_t i = 0; i < (repeat_iters > 0 ? repeat_iters : 1u); ++i)
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, bg, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (*static_cast<const uint32_t*>([serr_ contents]) != 0u) return StatusCode::kInvalidEncoding;
      std::memcpy(c_out, [sy_ contents], ybytes);
      return StatusCode::kOk;
    }
  }

 private:
  void encode_split_luts(id<MTLComputeCommandEncoder> enc, const int8_t* x, std::size_t cols,
                         std::size_t kg, std::size_t batch) {
    std::memcpy([sx_ contents], x, batch * cols);
    *static_cast<uint32_t*>([serr_ contents]) = 0u;
    const uint32_t uc = static_cast<uint32_t>(cols), ug = static_cast<uint32_t>(kg), ub = static_cast<uint32_t>(batch);
    [enc setComputePipelineState:p_lut_];
    [enc setBuffer:sx_ offset:0 atIndex:0]; [enc setBuffer:sl27_ offset:0 atIndex:1];
    [enc setBuffer:sl9_ offset:0 atIndex:2]; [enc setBytes:&uc length:4 atIndex:3];
    [enc setBytes:&ug length:4 atIndex:4]; [enc setBytes:&ub length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(kg, batch, 1) threadsPerThreadgroup:MTLSizeMake((kg < 64u) ? kg : 64u, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  static StatusCode fallback_gemv(const uint8_t* fb, std::size_t flen, std::size_t rows, std::size_t cols,
                                  const int8_t* x, std::size_t x_len, int64_t* y, std::size_t y_len, std::size_t rep) {
    for (std::size_t i = 0; i < (rep > 0 ? rep : 1u); ++i)
      if (auto st = gemv_neon_tile16_x(fb, flen, rows, cols, x, x_len, y, y_len); st != StatusCode::kOk) return st;
    return StatusCode::kOk;
  }
  static StatusCode fallback_graph(const int8_t* x, std::size_t x_len, const GpuProjectionOp* ops, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
      if (auto st = gemv_neon_tile16_x(ops[i].tile16_fallback, ops[i].tile_len, ops[i].rows, ops[i].cols, x, x_len, ops[i].y_out, ops[i].y_len); st != StatusCode::kOk) return st;
    return StatusCode::kOk;
  }
  static StatusCode fallback_gemm(const uint8_t* fb, std::size_t flen, std::size_t rows, std::size_t cols,
                                  const int8_t* xb, std::size_t batch, int64_t* c_out, std::size_t c_len) {
    std::vector<LutArena> a;
    return gemm_tile16_batched(fb, flen, rows, cols, xb, batch, c_out, c_len, nullptr, a);
  }
  void ensure_scratch(std::size_t xbytes, std::size_t ybytes, std::size_t l27b, std::size_t l9b) {
    if (!sx_ || sx_cap_ < xbytes) { sx_cap_ = xbytes; sx_ = [device_ newBufferWithLength:xbytes options:MTLResourceStorageModeShared]; }
    if (!sy_ || sy_cap_ < ybytes) { sy_cap_ = ybytes; sy_ = [device_ newBufferWithLength:ybytes options:MTLResourceStorageModeShared]; }
    if (l27b > 0 && (!sl27_ || sl27_cap_ < l27b)) { sl27_cap_ = l27b; sl27_ = [device_ newBufferWithLength:l27b options:MTLResourceStorageModeShared]; }
    if (l9b > 0 && (!sl9_ || sl9_cap_ < l9b)) { sl9_cap_ = l9b; sl9_ = [device_ newBufferWithLength:l9b options:MTLResourceStorageModeShared]; }
    if (!serr_) serr_ = [device_ newBufferWithLength:4 options:MTLResourceStorageModeShared];
  }

  bool available_ = false;
  std::string device_name_ = "none";
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> p_legacy_ = nil, p_lut_ = nil, p_tile16_ = nil, p_gemm_ = nil;
  id<MTLBuffer> sx_ = nil, sy_ = nil, sl27_ = nil, sl9_ = nil, serr_ = nil;
  std::size_t sx_cap_ = 0, sy_cap_ = 0, sl27_cap_ = 0, sl9_cap_ = 0;
  uint64_t next_handle_ = 1;
  std::unordered_map<uint64_t, id<MTLBuffer>> reg_buffers_;
  std::mutex mu_;
};

}  // namespace

std::unique_ptr<GpuBackend> create_gpu_backend() { return std::make_unique<MetalGpuBackend>(); }

}  // namespace bitflow
