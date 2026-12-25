// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// CUDA kernels for the Layer 1 built-in dense binary elementwise operators
// (aten::add.Tensor, aten::sub.Tensor, aten::mul.Tensor). Contiguous same-shape
// inputs run on the GPU; the host adapter stages broadcast shapes through
// cudaMemcpy to reuse the scalar reference loop.

#include "ops_aten_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace nt::detail {
namespace {

template <typename T>
__device__ double cuda_load(const void* p, int64_t i);

template <typename T>
__device__ void cuda_store(void* p, int64_t i, double v);

#define BOOM_CUDA_CVT_INT(T)                                                  \
  template <>                                                                 \
  __device__ inline double cuda_load<T>(const void* p, int64_t i) {           \
    return static_cast<double>(static_cast<const T*>(p)[i]);                  \
  }                                                                           \
  template <>                                                                 \
  __device__ inline void cuda_store<T>(void* p, int64_t i, double v) {        \
    static_cast<T*>(p)[i] = static_cast<T>(v);                                \
  }

BOOM_CUDA_CVT_INT(uint8_t)
BOOM_CUDA_CVT_INT(int8_t)
BOOM_CUDA_CVT_INT(int16_t)
BOOM_CUDA_CVT_INT(int32_t)
BOOM_CUDA_CVT_INT(int64_t)
#undef BOOM_CUDA_CVT_INT

template <>
__device__ inline double cuda_load<float>(const void* p, int64_t i) {
  return static_cast<double>(static_cast<const float*>(p)[i]);
}
template <>
__device__ inline void cuda_store<float>(void* p, int64_t i, double v) {
  static_cast<float*>(p)[i] = static_cast<float>(v);
}

template <>
__device__ inline double cuda_load<double>(const void* p, int64_t i) {
  return static_cast<const double*>(p)[i];
}
template <>
__device__ inline void cuda_store<double>(void* p, int64_t i, double v) {
  static_cast<double*>(p)[i] = v;
}

template <>
__device__ inline double cuda_load<__half>(const void* p, int64_t i) {
  return static_cast<double>(__half2float(static_cast<const __half*>(p)[i]));
}
template <>
__device__ inline void cuda_store<__half>(void* p, int64_t i, double v) {
  static_cast<__half*>(p)[i] = __float2half_rn(static_cast<float>(v));
}

template <>
__device__ inline double cuda_load<__nv_bfloat16>(const void* p, int64_t i) {
  return static_cast<double>(
      __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]));
}
template <>
__device__ inline void cuda_store<__nv_bfloat16>(void* p, int64_t i,
                                                 double v) {
  static_cast<__nv_bfloat16*>(p)[i] =
      __float2bfloat16_rn(static_cast<float>(v));
}

template <>
__device__ inline double cuda_load<bool>(const void* p, int64_t i) {
  return static_cast<const uint8_t*>(p)[i] != 0 ? 1.0 : 0.0;
}
template <>
__device__ inline void cuda_store<bool>(void* p, int64_t i, double v) {
  static_cast<uint8_t*>(p)[i] = v != 0.0 ? 1 : 0;
}

template <typename T>
__global__ void binary_kernel(int op, int64_t n, double alpha, const void* a,
                              const void* b, void* out) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double av = cuda_load<T>(a, i);
  const double bv = cuda_load<T>(b, i);
  double v = 0.0;
  if (op == 0) {
    v = av + alpha * bv;
  } else if (op == 1) {
    v = av - alpha * bv;
  } else {
    v = av * bv;
  }
  cuda_store<T>(out, i, v);
}

template <typename T>
cudaError_t launch(int op, int64_t n, double alpha, const void* a, const void* b,
                   void* out) {
  constexpr int kThreads = 256;
  const int64_t blocks = (n + kThreads - 1) / kThreads;
  binary_kernel<T><<<static_cast<unsigned int>(blocks), kThreads, 0, 0>>>(
      op, n, alpha, a, b, out);
  return cudaGetLastError();
}

} // namespace

int cuda_dense_binary(int op, int64_t n, ScalarType dtype, double alpha,
                      const void* a, const void* b, void* out) {
  if (n <= 0) return 0;
  cudaError_t err = cudaErrorInvalidValue;
  switch (dtype) {
    case ScalarType::Byte:
      err = launch<uint8_t>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Char:
      err = launch<int8_t>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Short:
      err = launch<int16_t>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Int:
      err = launch<int32_t>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Long:
      err = launch<int64_t>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Half:
      err = launch<__half>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Float:
      err = launch<float>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Double:
      err = launch<double>(op, n, alpha, a, b, out);
      break;
    case ScalarType::Bool:
      err = launch<bool>(op, n, alpha, a, b, out);
      break;
    case ScalarType::BFloat16:
      err = launch<__nv_bfloat16>(op, n, alpha, a, b, out);
      break;
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(err);
}

} // namespace nt::detail
