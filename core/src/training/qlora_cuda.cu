// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// CUDA implementation of the QLoRA packed-weight context. The frozen weight
// bytes live in VRAM; each GEMM streams row chunks through a single fp16
// scratch buffer and runs cuBLAS FP16 Tensor Core GEMM (FP32 accumulate).

#include "qlora_cuda.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#include <sonicboom/quant/quantized_matmul_cuda.h>

#include "../nn/cuda_stream.h"

namespace sonicboom::training::qlora_detail {
namespace {

constexpr size_t kScratchBytes = size_t(32) * 1024 * 1024;  // one fp16 weight scratch

struct WeightEntry {
  const void* host = nullptr;
  size_t bytes = 0;
  void* dev = nullptr;
  uint64_t rows = 0;
  uint64_t cols = 0;
};

bool supported_type(quant::QuantType t) {
  switch (t) {
    case quant::QuantType::Q3_K:
    case quant::QuantType::Q4_K:
    case quant::QuantType::Q5_K:
    case quant::QuantType::Q6_K:
    case quant::QuantType::Q5_0:
    case quant::QuantType::Q8_0:
    case quant::QuantType::Q4_0:
    case quant::QuantType::IQ3_XXS:
    case quant::QuantType::IQ3_S:
    case quant::QuantType::IQ2_S:
      return true;
    case quant::QuantType::IQ4_NL:
      return false;
  }
  return false;
}

__global__ void cast_f32_f16_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void cast_f32_f16_scaled_kernel(const float* __restrict__ src,
                                           __half* __restrict__ dst, size_t n,
                                           float inv_scale) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i] * inv_scale);
}

bool ensure_buf(void** ptr, size_t& cap, size_t bytes, std::string& err,
                const char* what) {
  if (bytes <= cap) return true;
  if (*ptr) {
    if (cudaFree(*ptr) != cudaSuccess) {
      err = std::string("cudaFree failed for ") + what;
      *ptr = nullptr;
      cap = 0;
      return false;
    }
    *ptr = nullptr;
    cap = 0;
  }
  if (cudaMalloc(ptr, bytes) != cudaSuccess) {
    err = std::string("cudaMalloc failed for ") + what;
    *ptr = nullptr;
    return false;
  }
  cap = bytes;
  return true;
}

}  // namespace

struct Device {
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  std::vector<WeightEntry> weights;

  void* scratch = nullptr;
  size_t scratch_cap = 0;

  void* x_f32 = nullptr;
  size_t x_f32_cap = 0;
  void* x_f16 = nullptr;
  size_t x_f16_cap = 0;
  void* y_chunk = nullptr;
  size_t y_chunk_cap = 0;
  void* dy_chunk = nullptr;
  size_t dy_chunk_cap = 0;
  void* dy_f16 = nullptr;
  size_t dy_f16_cap = 0;
  void* dx_dev = nullptr;
  size_t dx_dev_cap = 0;

  int64_t peak_used = 0;
  int64_t total = 0;

  void sample() {
    if (stream) cudaStreamSynchronize(stream);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      total = static_cast<int64_t>(total_b);
      const int64_t used = static_cast<int64_t>(total_b - free_b);
      if (used > peak_used) peak_used = used;
    }
  }

  void reset() {
    for (auto& w : weights) {
      if (w.dev) cudaFree(w.dev);
      w.dev = nullptr;
    }
    weights.clear();
    auto free_one = [](void*& p, size_t& cap) {
      if (p) cudaFree(p);
      p = nullptr;
      cap = 0;
    };
    free_one(scratch, scratch_cap);
    free_one(x_f32, x_f32_cap);
    free_one(x_f16, x_f16_cap);
    free_one(y_chunk, y_chunk_cap);
    free_one(dy_chunk, dy_chunk_cap);
    free_one(dy_f16, dy_f16_cap);
    free_one(dx_dev, dx_dev_cap);
    if (handle) cublasDestroy(handle);
    handle = nullptr;
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
  }
};

Device* create_device(std::string& err) {
  if (!quant::cuda::available()) {
    err = "CUDA device is not available";
    return nullptr;
  }
  auto* dev = new Device();
  if (cudaStreamCreateWithFlags(&dev->stream, cudaStreamNonBlocking) !=
      cudaSuccess) {
    err = "cudaStreamCreate failed";
    delete dev;
    return nullptr;
  }
  if (cublasCreate(&dev->handle) != CUBLAS_STATUS_SUCCESS) {
    err = "cublasCreate failed";
    dev->reset();
    delete dev;
    return nullptr;
  }
  cublasSetStream(dev->handle, dev->stream);
  if (cudaMalloc(&dev->scratch, kScratchBytes) != cudaSuccess) {
    err = "cudaMalloc failed for the QLoRA fp16 weight scratch";
    dev->reset();
    delete dev;
    return nullptr;
  }
  dev->scratch_cap = kScratchBytes;
  dev->sample();
  return dev;
}

void destroy_device(Device* dev) {
  if (!dev) return;
  dev->reset();
  delete dev;
}

bool upload_weight(Device& dev, const quant::QuantizedTensor& W,
                   std::string& err) {
  if (!W.valid() || W.dims().size() != 2) {
    err = "invalid quantized weight";
    return false;
  }
  if (!supported_type(W.type())) {
    err = std::string("unsupported quantized type for QLoRA: ") +
          (quant::quant_type_info(W.type()) ? quant::quant_type_info(W.type())->name
                                            : "unknown");
    return false;
  }
  const void* host = W.data().data();
  const size_t bytes = static_cast<size_t>(W.byte_size());
  if (!host || bytes == 0) {
    err = "empty quantized weight";
    return false;
  }
  for (const auto& w : dev.weights) {
    if (w.host == host && w.bytes == bytes) return true;
  }
  void* d = nullptr;
  if (cudaMalloc(&d, bytes) != cudaSuccess) {
    err = "cudaMalloc failed for a packed base weight";
    return false;
  }
  sonicboom::cuda::StreamScope scope(dev.stream);
  if (cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, dev.stream) !=
      cudaSuccess) {
    cudaFree(d);
    err = "cudaMemcpy H2D failed for a packed base weight";
    return false;
  }
  if (cudaStreamSynchronize(dev.stream) != cudaSuccess) {
    cudaFree(d);
    err = "CUDA stream synchronize failed after weight upload";
    return false;
  }
  WeightEntry e;
  e.host = host;
  e.bytes = bytes;
  e.dev = d;
  e.rows = W.dims()[1];
  e.cols = W.dims()[0];
  dev.weights.push_back(e);
  dev.sample();
  return true;
}

namespace {

const WeightEntry* find_weight(const Device& dev, const quant::QuantizedTensor& W,
                               std::string& err) {
  const void* host = W.data().data();
  const size_t bytes = static_cast<size_t>(W.byte_size());
  for (const auto& w : dev.weights) {
    if (w.host == host && w.bytes == bytes) return &w;
  }
  err = "quantized base weight was not uploaded to the QLoRA device context";
  return nullptr;
}

}  // namespace

bool linear_forward(Device& dev, const quant::QuantizedTensor& W,
                    const float* X, uint64_t T, float* Y, std::string& err) {
  if (!X || !Y || T == 0) {
    err = "linear_forward: empty activation";
    return false;
  }
  const WeightEntry* we = find_weight(dev, W, err);
  if (!we) return false;
  const uint64_t rows = we->rows;
  const uint64_t cols = we->cols;
  if (cols == 0 || rows == 0) {
    err = "linear_forward: empty weight";
    return false;
  }
  const uint64_t chunk_rows = std::max<uint64_t>(
      1, std::min<uint64_t>(rows, dev.scratch_cap / (cols * sizeof(__half))));
  const size_t x_f32_bytes = size_t(T) * cols * sizeof(float);
  const size_t x_f16_bytes = size_t(T) * cols * sizeof(__half);
  const size_t y_bytes = size_t(T) * chunk_rows * sizeof(float);
  if (!ensure_buf(&dev.x_f32, dev.x_f32_cap, x_f32_bytes, err, "X f32") ||
      !ensure_buf(&dev.x_f16, dev.x_f16_cap, x_f16_bytes, err, "X f16") ||
      !ensure_buf(&dev.y_chunk, dev.y_chunk_cap, y_bytes, err, "Y chunk"))
    return false;

  sonicboom::cuda::StreamScope scope(dev.stream);
  if (cudaMemcpyAsync(dev.x_f32, X, x_f32_bytes, cudaMemcpyHostToDevice,
                      dev.stream) != cudaSuccess) {
    err = "linear_forward: X upload failed";
    return false;
  }
  const size_t n_x = size_t(T) * cols;
  const int tpb = 256;
  const int blocks = int((n_x + tpb - 1) / tpb);
  cast_f32_f16_kernel<<<blocks, tpb, 0, dev.stream>>>(
      static_cast<const float*>(dev.x_f32),
      static_cast<__half*>(dev.x_f16), n_x);
  if (cudaGetLastError() != cudaSuccess) {
    err = "linear_forward: cast kernel launch failed";
    return false;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (uint64_t r0 = 0; r0 < rows; r0 += chunk_rows) {
    const uint64_t n = std::min<uint64_t>(chunk_rows, rows - r0);
    if (!quant::cuda::dequant_to_f16_device(W, we->dev, dev.scratch, r0, n)) {
      err = "linear_forward: dequantize row chunk failed";
      return false;
    }
    const cublasStatus_t st = cublasGemmEx(
        dev.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(n), int(T), int(cols),
        &alpha, dev.scratch, CUDA_R_16F, int(cols), dev.x_f16, CUDA_R_16F,
        int(cols), &beta, dev.y_chunk, CUDA_R_32F, int(n),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      err = "linear_forward: cublasGemmEx failed";
      return false;
    }
    const cudaError_t ce = cudaMemcpy2DAsync(
        Y + r0, size_t(rows) * sizeof(float), dev.y_chunk,
        size_t(n) * sizeof(float), size_t(n) * sizeof(float), size_t(T),
        cudaMemcpyDeviceToHost, dev.stream);
    if (ce != cudaSuccess) {
      err = "linear_forward: Y download failed";
      return false;
    }
  }
  if (cudaStreamSynchronize(dev.stream) != cudaSuccess) {
    err = "linear_forward: stream synchronize failed";
    return false;
  }
  dev.sample();
  return true;
}

bool linear_backward(Device& dev, const quant::QuantizedTensor& W,
                     const float* dY, uint64_t T, float* dX, std::string& err) {
  if (!dY || !dX || T == 0) {
    err = "linear_backward: empty activation";
    return false;
  }
  const WeightEntry* we = find_weight(dev, W, err);
  if (!we) return false;
  const uint64_t rows = we->rows;
  const uint64_t cols = we->cols;
  if (cols == 0 || rows == 0) {
    err = "linear_backward: empty weight";
    return false;
  }
  const uint64_t chunk_rows = std::max<uint64_t>(
      1, std::min<uint64_t>(rows, dev.scratch_cap / (cols * sizeof(__half))));
  const size_t dx_bytes = size_t(T) * cols * sizeof(float);
  const size_t dy_bytes = size_t(T) * chunk_rows * sizeof(float);
  const size_t dy_f16_bytes = size_t(T) * chunk_rows * sizeof(__half);
  // Keep scaled dY inside the fp16 range; the GEMM result is rescaled on the
  // host after download, so large gradients never overflow the tensor-core
  // operand format.
  float dy_max = 0.0f;
  const size_t dy_total = size_t(T) * rows;
  for (size_t i = 0; i < dy_total; ++i) {
    const float a = std::fabs(dY[i]);
    if (a > dy_max) dy_max = a;
  }
  const float dy_scale = dy_max > 60000.0f ? dy_max / 30000.0f : 1.0f;
  const float dy_inv_scale = 1.0f / dy_scale;
  if (!ensure_buf(&dev.dx_dev, dev.dx_dev_cap, dx_bytes, err, "dX") ||
      !ensure_buf(&dev.dy_chunk, dev.dy_chunk_cap, dy_bytes, err, "dY chunk") ||
      !ensure_buf(&dev.dy_f16, dev.dy_f16_cap, dy_f16_bytes, err, "dY f16"))
    return false;

  sonicboom::cuda::StreamScope scope(dev.stream);
  const float alpha = 1.0f;
  for (uint64_t r0 = 0; r0 < rows; r0 += chunk_rows) {
    const uint64_t n = std::min<uint64_t>(chunk_rows, rows - r0);
    if (!quant::cuda::dequant_to_f16_device(W, we->dev, dev.scratch, r0, n)) {
      err = "linear_backward: dequantize row chunk failed";
      return false;
    }
    const cudaError_t ce = cudaMemcpy2DAsync(
        dev.dy_chunk, size_t(n) * sizeof(float),
        dY + r0, size_t(rows) * sizeof(float), size_t(n) * sizeof(float),
        size_t(T), cudaMemcpyHostToDevice, dev.stream);
    if (ce != cudaSuccess) {
      err = "linear_backward: dY upload failed";
      return false;
    }
    const size_t n_dy = size_t(T) * n;
    const int tpb = 256;
    const int blocks = int((n_dy + tpb - 1) / tpb);
    cast_f32_f16_scaled_kernel<<<blocks, tpb, 0, dev.stream>>>(
        static_cast<const float*>(dev.dy_chunk),
        static_cast<__half*>(dev.dy_f16), n_dy, dy_inv_scale);
    if (cudaGetLastError() != cudaSuccess) {
      err = "linear_backward: dY cast kernel launch failed";
      return false;
    }
    const float beta = r0 == 0 ? 0.0f : 1.0f;
    cublasSetStream(dev.handle, dev.stream);
    const cublasStatus_t st = cublasGemmEx(
        dev.handle, CUBLAS_OP_N, CUBLAS_OP_N, int(cols), int(T), int(n),
        &alpha, dev.scratch, CUDA_R_16F, int(cols), dev.dy_f16, CUDA_R_16F,
        int(n), &beta, dev.dx_dev, CUDA_R_32F, int(cols),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      err = "linear_backward: cublasGemmEx failed";
      return false;
    }
  }
  if (cudaMemcpyAsync(dX, dev.dx_dev, dx_bytes, cudaMemcpyDeviceToHost,
                      dev.stream) != cudaSuccess) {
    err = "linear_backward: dX download failed";
    return false;
  }
  if (cudaStreamSynchronize(dev.stream) != cudaSuccess) {
    err = "linear_backward: stream synchronize failed";
    return false;
  }
  if (dy_scale != 1.0f) {
    const size_t n_dx = size_t(T) * cols;
    for (size_t i = 0; i < n_dx; ++i) dX[i] *= dy_scale;
  }
  dev.sample();
  return true;
}

void sample_peak(Device& dev) { dev.sample(); }
int64_t peak_bytes(const Device& dev) { return dev.peak_used; }
int64_t total_bytes(const Device& dev) { return dev.total; }

}  // namespace sonicboom::training::qlora_detail
