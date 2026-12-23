// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// CUDA kernels for the native XLM-R encoder. Compiled only when
// SONICBOOM_USE_CUDA is ON. Reduction trees use a fixed shared-memory shape
// so repeated runs are bit-identical for a fixed batch.

#include "xlmr_kernels.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sonicboom::xlmr::detail {
namespace {

template <typename T>
__device__ __forceinline__ float wload(const void* p, int64_t i);
template <>
__device__ __forceinline__ float wload<float>(const void* p, int64_t i) {
  return static_cast<const float*>(p)[i];
}
template <>
__device__ __forceinline__ float wload<__half>(const void* p, int64_t i) {
  return __half2float(static_cast<const __half*>(p)[i]);
}
template <>
__device__ __forceinline__ float wload<__nv_bfloat16>(const void* p,
                                                      int64_t i) {
  return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
}

template <typename T>
__device__ __forceinline__ T low_from_float(float v);
template <>
__device__ __forceinline__ __half low_from_float<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 low_from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__global__ void positions_kernel(const uint8_t* mask, int B, int S, int pad_id,
                                 int32_t* pos) {
  const int b = blockIdx.x;
  if (b >= B) return;
  if (threadIdx.x != 0) return;
  int running = 0;
  for (int s = 0; s < S; ++s) {
    const int idx = b * S + s;
    if (mask[idx]) {
      pos[idx] = running + 2;
      ++running;
    } else {
      pos[idx] = pad_id;
    }
  }
}

template <typename T>
__global__ void embed_kernel(const int32_t* ids, const int32_t* pos,
                             const void* word, const void* posw,
                             const void* typew, int H, float* out) {
  const int row = blockIdx.x;
  const int id = ids[row];
  const int p = pos[row];
  const int64_t wbase = static_cast<int64_t>(id) * H;
  const int64_t pbase = static_cast<int64_t>(p) * H;
  float* o = out + static_cast<int64_t>(row) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    o[d] = wload<T>(word, wbase + d) + wload<T>(posw, pbase + d) +
           wload<T>(typew, d);
  }
}

template <typename T>
__global__ void layernorm_kernel(const float* x, const void* g, const void* b,
                                 int dim, float eps, float* y) {
  __shared__ float s[256];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xr = x + static_cast<int64_t>(row) * dim;
  float* yr = y + static_cast<int64_t>(row) * dim;
  float acc = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) acc += xr[i];
  s[tid] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  const float mean = s[0] / static_cast<float>(dim);
  float vacc = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    vacc += d * d;
  }
  __syncthreads();
  s[tid] = vacc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(s[0] / static_cast<float>(dim) + eps);
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = (xr[i] - mean) * inv;
    yr[i] = v * wload<T>(g, i) + wload<T>(b, i);
  }
}

__global__ void gelu_kernel(float* x, int64_t n) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
  }
}

__global__ void add_kernel(float* x, const float* y, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    x[i] += y[i];
  }
}

template <typename T>
__global__ void add_bias_kernel(float* y, const void* bias, int M, int N) {
  const int64_t total = static_cast<int64_t>(M) * N;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int col = static_cast<int>(i % N);
    y[i] += wload<T>(bias, col);
  }
}

template <typename T>
__global__ void cast_low_kernel(const float* x, void* out, int64_t n) {
  T* o = static_cast<T*>(out);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    o[i] = low_from_float<T>(x[i]);
  }
}

__global__ void attn_scores_kernel(const float* q, const float* k,
                                   const uint8_t* mask, int B, int S, int H,
                                   int heads, int Dh, float scale,
                                   float* scores) {
  const int64_t total =
      static_cast<int64_t>(B) * heads * S * S;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int j = static_cast<int>(idx % S);
    int64_t t = idx / S;
    const int i = static_cast<int>(t % S);
    t /= S;
    const int h = static_cast<int>(t % heads);
    const int b = static_cast<int>(t / heads);
    if (!mask[static_cast<int64_t>(b) * S + j]) {
      scores[idx] = -INFINITY;
      continue;
    }
    const float* qi = q + (static_cast<int64_t>(b) * S + i) * H + h * Dh;
    const float* kj = k + (static_cast<int64_t>(b) * S + j) * H + h * Dh;
    float dot = 0.0f;
    for (int d = 0; d < Dh; ++d) dot += qi[d] * kj[d];
    scores[idx] = dot * scale;
  }
}

__global__ void attn_softmax_kernel(float* scores, int rows, int S) {
  __shared__ float s[256];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  float* r = scores + static_cast<int64_t>(row) * S;
  float mx = -INFINITY;
  for (int j = tid; j < S; j += blockDim.x) {
    if (r[j] > mx) mx = r[j];
  }
  s[tid] = mx;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] = fmaxf(s[tid], s[tid + stride]);
    __syncthreads();
  }
  mx = s[0];
  float sum = 0.0f;
  for (int j = tid; j < S; j += blockDim.x) {
    const float v = r[j];
    const float e = (v == -INFINITY) ? 0.0f : expf(v - mx);
    sum += e;
  }
  __syncthreads();
  s[tid] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  const float inv = s[0] > 0.0f ? 1.0f / s[0] : 0.0f;
  for (int j = tid; j < S; j += blockDim.x) {
    const float v = r[j];
    r[j] = (v == -INFINITY) ? 0.0f : expf(v - mx) * inv;
  }
}

__global__ void attn_pv_kernel(const float* probs, const float* v, int B,
                               int S, int H, int heads, int Dh, float* out) {
  const int64_t total = static_cast<int64_t>(B) * S * H;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % Dh);
    int64_t t = idx / Dh;
    const int h = static_cast<int>(t % heads);
    t /= heads;
    const int i = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    float acc = 0.0f;
    const int64_t prow =
        ((static_cast<int64_t>(b) * heads + h) * S + i) * S;
    for (int j = 0; j < S; ++j) {
      const float p = probs[prow + j];
      const float vv = v[(static_cast<int64_t>(b) * S + j) * H + h * Dh + d];
      acc += p * vv;
    }
    out[idx] = acc;
  }
}

__global__ void pool_kernel(const float* hidden, int S, int H, float* pooled) {
  const int b = blockIdx.x;
  const int64_t src = static_cast<int64_t>(b) * S * H;
  const int64_t dst = static_cast<int64_t>(b) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    pooled[dst + d] = hidden[src + d];
  }
}

int check_cuda() { return static_cast<int>(cudaGetLastError()); }

template <typename T>
int linear_typed(cublasHandle_t handle, const float* x, const void* w,
                 const void* bias, void* scratch_low, int M, int K, int N,
                 float* y) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if constexpr (std::is_same_v<T, float>) {
    const cublasStatus_t st = cublasSgemm(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        static_cast<const float*>(w), K, x, K, &beta, y, N);
    if (st != CUBLAS_STATUS_SUCCESS) return 9000 + static_cast<int>(st);
  } else {
    const int64_t elems = static_cast<int64_t>(M) * K;
    const int blocks = static_cast<int>((elems + 255) / 256);
    cast_low_kernel<T><<<blocks, 256>>>(x, scratch_low, elems);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return static_cast<int>(ce);
    const cudaDataType_t ab_type =
        std::is_same_v<T, __half> ? CUDA_R_16F : CUDA_R_16BF;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, ab_type, K,
        scratch_low, ab_type, K, &beta, y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return 9000 + static_cast<int>(st);
  }
  const int64_t total = static_cast<int64_t>(M) * N;
  add_bias_kernel<T><<<static_cast<int>((total + 255) / 256), 256>>>(y, bias, M, N);
  return check_cuda();
}

}  // namespace

int k_positions(const uint8_t* mask, int B, int S, int pad_id, int32_t* pos) {
  positions_kernel<<<B, 1>>>(mask, B, S, pad_id, pos);
  return check_cuda();
}

int k_embed(int dtype, const int32_t* ids, const int32_t* pos, const void* word,
            const void* posw, const void* typew, int B, int S, int H,
            float* out) {
  const int rows = B * S;
  switch (dtype) {
    case kDtypeF32:
      embed_kernel<float><<<rows, 256>>>(ids, pos, word, posw, typew, H, out);
      break;
    case kDtypeF16:
      embed_kernel<__half><<<rows, 256>>>(ids, pos, word, posw, typew, H, out);
      break;
    case kDtypeBF16:
      embed_kernel<__nv_bfloat16><<<rows, 256>>>(ids, pos, word, posw, typew, H,
                                                 out);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int k_layernorm(int dtype, const float* x, const void* g, const void* b,
                int rows, int dim, float eps, float* y) {
  switch (dtype) {
    case kDtypeF32:
      layernorm_kernel<float><<<rows, 256>>>(x, g, b, dim, eps, y);
      break;
    case kDtypeF16:
      layernorm_kernel<__half><<<rows, 256>>>(x, g, b, dim, eps, y);
      break;
    case kDtypeBF16:
      layernorm_kernel<__nv_bfloat16><<<rows, 256>>>(x, g, b, dim, eps, y);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int k_gelu(float* x, int64_t n) {
  const int blocks = static_cast<int>((n + 255) / 256);
  gelu_kernel<<<blocks, 256>>>(x, n);
  return check_cuda();
}

int k_add(float* x, const float* y, int64_t n) {
  const int blocks = static_cast<int>((n + 255) / 256);
  add_kernel<<<blocks, 256>>>(x, y, n);
  return check_cuda();
}

int k_linear(void* handle, int dtype, const float* x, const void* w,
             const void* bias, void* scratch_low, int M, int K, int N,
             float* y) {
  auto h = static_cast<cublasHandle_t>(handle);
  switch (dtype) {
    case kDtypeF32:
      return linear_typed<float>(h, x, w, bias, scratch_low, M, K, N, y);
    case kDtypeF16:
      return linear_typed<__half>(h, x, w, bias, scratch_low, M, K, N, y);
    case kDtypeBF16:
      return linear_typed<__nv_bfloat16>(h, x, w, bias, scratch_low, M, K, N, y);
    default:
      return -1;
  }
}

int k_attention(const float* q, const float* k, const float* v,
                const uint8_t* mask, int B, int S, int heads, int Dh,
                float* scores, float* out) {
  const int H = heads * Dh;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  const int64_t total_scores =
      static_cast<int64_t>(B) * heads * S * S;
  const int64_t score_blocks = (total_scores + 255) / 256;
  attn_scores_kernel<<<static_cast<int>(score_blocks), 256>>>(
      q, k, mask, B, S, H, heads, Dh, scale, scores);
  int err = check_cuda();
  if (err != 0) return err;
  const int rows = B * heads * S;
  attn_softmax_kernel<<<rows, 256>>>(scores, rows, S);
  err = check_cuda();
  if (err != 0) return err;
  const int64_t total_out = static_cast<int64_t>(B) * S * H;
  const int64_t out_blocks = (total_out + 255) / 256;
  attn_pv_kernel<<<static_cast<int>(out_blocks), 256>>>(scores, v, B, S, H,
                                                        heads, Dh, out);
  return check_cuda();
}

int k_pool(const float* hidden, int B, int S, int H, float* pooled) {
  pool_kernel<<<B, 256>>>(hidden, S, H, pooled);
  return check_cuda();
}

}  // namespace sonicboom::xlmr::detail
