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

// Device kernels for XLM-R LoRA training backward passes (F32). Compiled by
// nvcc only when SONICBOOM_USE_CUDA is ON.

#include "classify_train_kernels.h"

#ifdef SONICBOOM_USE_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sonicboom::classify::detail {
namespace {

int blocks_for(int64_t n) {
  const int64_t b = (n + 255) / 256;
  return static_cast<int>(std::min<int64_t>(b > 0 ? b : 1, 65535));
}

int check_cuda() { return static_cast<int>(cudaGetLastError()); }

template <typename T>
__device__ __forceinline__ T lp_from_float(float v);
template <>
__device__ __forceinline__ float lp_from_float<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __half lp_from_float<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 lp_from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ float lp_to_float(T v);
template <>
__device__ __forceinline__ float lp_to_float<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float lp_to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float lp_to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__global__ void cast_f32_to_lp_kernel(void* dst, const float* src, int64_t n) {
  T* o = static_cast<T*>(dst);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    o[i] = lp_from_float<T>(src[i]);
  }
}

__global__ void add_bias_kernel(float* y, const float* bias, int64_t M,
                                int64_t N) {
  const int64_t total = M * N;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    y[i] += bias[i % N];
  }
}

template <typename T>
__global__ void transpose_bsh_to_bhsd_lp_kernel(void* dst, const float* src,
                                                int src_stride, int src_offset,
                                                const float* bias, int B, int S,
                                                int heads, int Dh) {
  const int H = heads * Dh;
  const int64_t total = static_cast<int64_t>(B) * S * H;
  T* out = static_cast<T*>(dst);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % Dh);
    int64_t t = idx / Dh;
    const int s = static_cast<int>(t % S);
    t /= S;
    const int h = static_cast<int>(t % heads);
    const int b = static_cast<int>(t / heads);
    const int col = h * Dh + d;
    const int64_t src_idx = (static_cast<int64_t>(b) * S + s) *
                                src_stride +
                            src_offset + col;
    float v = src[src_idx];
    if (bias != nullptr) v += bias[col];
    out[idx] = lp_from_float<T>(v);
  }
}

__global__ void transpose_bhsd_to_bsh_f32_kernel(float* dst, const float* src,
                                                 int B, int S, int heads,
                                                 int Dh) {
  const int H = heads * Dh;
  const int64_t total = static_cast<int64_t>(B) * S * H;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % H);
    const int h = d / Dh;
    const int dd = d % Dh;
    const int64_t t = idx / H;
    const int s = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    const int64_t src_idx =
        ((static_cast<int64_t>(b) * heads + h) * S + s) * Dh + dd;
    dst[idx] = src[src_idx];
  }
}

template <typename T>
__global__ void transpose_bhsd_to_bsh_f32_pack_lp_kernel(
    float* dst, void* dst_lp, int pack_stride, int pack_offset,
    const float* src, int B, int S, int heads, int Dh) {
  const int H = heads * Dh;
  const int64_t total = static_cast<int64_t>(B) * S * H;
  T* pack = static_cast<T*>(dst_lp);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % H);
    const int h = d / Dh;
    const int dd = d % Dh;
    const int64_t t = idx / H;
    const int s = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    const int64_t src_idx =
        ((static_cast<int64_t>(b) * heads + h) * S + s) * Dh + dd;
    const float v = src[src_idx];
    dst[idx] = v;
    pack[(static_cast<int64_t>(b) * S + s) * pack_stride + pack_offset + d] =
        lp_from_float<T>(v);
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

template <typename T>
__global__ void mask_softmax_f32_to_lp_kernel(void* probs,
                                              const float* scores,
                                              const uint8_t* mask, int B,
                                              int heads, int S) {
  const int warps = blockDim.x >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * warps + warp;
  const int rows = B * heads * S;
  if (row >= rows) return;
  const int b = row / (heads * S);
  const float* sr = scores + static_cast<int64_t>(row) * S;
  const uint8_t* mrow = mask + static_cast<int64_t>(b) * S;
  float mx = -INFINITY;
  for (int j = lane; j < S; j += 32) {
    const float v = mrow[j] ? sr[j] : -INFINITY;
    mx = fmaxf(mx, v);
  }
  mx = warp_max(mx);
  float sum = 0.0f;
  for (int j = lane; j < S; j += 32) {
    const float v = mrow[j] ? sr[j] : -INFINITY;
    if (v != -INFINITY) sum += expf(v - mx);
  }
  sum = warp_sum(sum);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  T* pr = static_cast<T*>(probs) + static_cast<int64_t>(row) * S;
  for (int j = lane; j < S; j += 32) {
    const float v = mrow[j] ? sr[j] : -INFINITY;
    pr[j] = lp_from_float<T>(v == -INFINITY ? 0.0f : expf(v - mx) * inv);
  }
}

template <typename T>
__global__ void softmax_bwd_to_lp_kernel(void* ds, const void* probs,
                                         const float* dp, int B, int heads,
                                         int S, float scale) {
  const int warps = blockDim.x >> 5;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * warps + warp;
  const int rows = B * heads * S;
  if (row >= rows) return;
  const T* pr = static_cast<const T*>(probs) + static_cast<int64_t>(row) * S;
  const float* dpr = dp + static_cast<int64_t>(row) * S;
  T* dsr = static_cast<T*>(ds) + static_cast<int64_t>(row) * S;
  float rs = 0.0f;
  for (int j = lane; j < S; j += 32) {
    rs += lp_to_float<T>(pr[j]) * dpr[j];
  }
  rs = warp_sum(rs);
  for (int j = lane; j < S; j += 32) {
    const float p = lp_to_float<T>(pr[j]);
    const float v = p == 0.0f ? 0.0f : p * (dpr[j] - rs) * scale;
    dsr[j] = lp_from_float<T>(v);
  }
}

__global__ void copy_kernel(float* dst, const float* src, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void zero_kernel(float* dst, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = 0.0f;
  }
}

__global__ void add_scaled_kernel(float* dst, const float* src, float scale,
                                  int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] += scale * src[i];
  }
}

__global__ void add2_kernel(float* dst, const float* a, const float* b,
                            int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = a[i] + b[i];
  }
}

__global__ void add2_bias_kernel(float* dst, const float* a, const float* b,
                                 const float* bias, int64_t M, int64_t N) {
  const int64_t total = M * N;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = a[i] + b[i] + bias[i % N];
  }
}

template <typename T>
__global__ void gelu_to_lp_kernel(void* dst, const float* pre, int64_t n) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  T* o = static_cast<T*>(dst);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = pre[i];
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    o[i] = lp_from_float<T>(g);
  }
}

template <typename T>
__global__ void bias_gelu_to_lp_kernel(float* pre, const float* bias, void* dst,
                                       int64_t M, int64_t N) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  const int64_t total = M * N;
  T* o = static_cast<T*>(dst);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = pre[i] + bias[i % N];
    pre[i] = v;
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    o[i] = lp_from_float<T>(g);
  }
}

__global__ void copy_scaled_kernel(float* dst, const float* src, float scale,
                                   int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = scale * src[i];
  }
}

__global__ void gelu_bwd_kernel(float* dx, const float* dy, const float* pre,
                                int64_t n) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float x = pre[i];
    const float cdf = 0.5f * (1.0f + erff(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * expf(-0.5f * x * x);
    dx[i] = dy[i] * (cdf + x * pdf);
  }
}

__global__ void layernorm_bwd_kernel(const float* dy, const float* x,
                                     const float* g, int dim, float eps,
                                     float* dx) {
  __shared__ float s1[256];
  __shared__ float s2[256];
  const int row = blockIdx.x;
  if (row >= gridDim.x) return;
  const int tid = threadIdx.x;
  const float* xr = x + static_cast<int64_t>(row) * dim;
  const float* dyr = dy + static_cast<int64_t>(row) * dim;
  float* dxr = dx + static_cast<int64_t>(row) * dim;
  float acc = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) acc += xr[i];
  s1[tid] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s1[tid] += s1[tid + stride];
    __syncthreads();
  }
  const float mean = s1[0] / static_cast<float>(dim);
  float var = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    var += d * d;
  }
  __syncthreads();
  s1[tid] = var;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s1[tid] += s1[tid + stride];
    __syncthreads();
  }
  const float inv =
      1.0f / sqrtf(s1[0] / static_cast<float>(dim) + eps);
  float sa = 0.0f;
  float sax = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float xhat = (xr[i] - mean) * inv;
    const float a = dyr[i] * g[i];
    sa += a;
    sax += a * xhat;
  }
  __syncthreads();
  s1[tid] = sa;
  s2[tid] = sax;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s1[tid] += s1[tid + stride];
      s2[tid] += s2[tid + stride];
    }
    __syncthreads();
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float sum_a = s1[0];
  const float sum_ax = s2[0];
  for (int i = tid; i < dim; i += blockDim.x) {
    const float xhat = (xr[i] - mean) * inv;
    const float a = dyr[i] * g[i];
    dxr[i] = inv * (a - sum_a * inv_dim - xhat * sum_ax * inv_dim);
  }
}

}  // namespace

int ct_copy(float* dst, const float* src, int64_t n) {
  if (n <= 0) return 0;
  copy_kernel<<<blocks_for(n), 256>>>(dst, src, n);
  return check_cuda();
}

int ct_zero(float* dst, int64_t n) {
  if (n <= 0) return 0;
  zero_kernel<<<blocks_for(n), 256>>>(dst, n);
  return check_cuda();
}

int ct_add_scaled(float* dst, const float* src, float scale, int64_t n) {
  if (n <= 0) return 0;
  add_scaled_kernel<<<blocks_for(n), 256>>>(dst, src, scale, n);
  return check_cuda();
}

int ct_copy_scaled(float* dst, const float* src, float scale, int64_t n) {
  if (n <= 0) return 0;
  copy_scaled_kernel<<<blocks_for(n), 256>>>(dst, src, scale, n);
  return check_cuda();
}

int ct_add2(float* dst, const float* a, const float* b, int64_t n) {
  if (n <= 0) return 0;
  add2_kernel<<<blocks_for(n), 256>>>(dst, a, b, n);
  return check_cuda();
}

int ct_add2_bias(float* dst, const float* a, const float* b, const float* bias,
                 int64_t M, int64_t N) {
  if (M <= 0 || N <= 0) return 0;
  add2_bias_kernel<<<blocks_for(M * N), 256>>>(dst, a, b, bias, M, N);
  return check_cuda();
}

int ct_gelu_to_lp(void* dst, const float* pre, int64_t n, int dtype) {
  if (n <= 0) return 0;
  switch (dtype) {
    case 0:
      gelu_to_lp_kernel<float><<<blocks_for(n), 256>>>(dst, pre, n);
      break;
    case 1:
      gelu_to_lp_kernel<__half><<<blocks_for(n), 256>>>(dst, pre, n);
      break;
    case 2:
      gelu_to_lp_kernel<__nv_bfloat16><<<blocks_for(n), 256>>>(dst, pre, n);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_bias_gelu_to_lp(float* pre, const float* bias, void* dst, int64_t M,
                       int64_t N, int dtype) {
  if (M <= 0 || N <= 0) return 0;
  const int blocks = blocks_for(M * N);
  switch (dtype) {
    case 0:
      bias_gelu_to_lp_kernel<float>
          <<<blocks, 256>>>(pre, bias, dst, M, N);
      break;
    case 1:
      bias_gelu_to_lp_kernel<__half>
          <<<blocks, 256>>>(pre, bias, dst, M, N);
      break;
    case 2:
      bias_gelu_to_lp_kernel<__nv_bfloat16>
          <<<blocks, 256>>>(pre, bias, dst, M, N);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_cast_f32_to_lp(void* dst, const float* src, int64_t n, int dtype) {
  if (n <= 0) return 0;
  switch (dtype) {
    case 0:
      cast_f32_to_lp_kernel<float><<<blocks_for(n), 256>>>(dst, src, n);
      break;
    case 1:
      cast_f32_to_lp_kernel<__half><<<blocks_for(n), 256>>>(dst, src, n);
      break;
    case 2:
      cast_f32_to_lp_kernel<__nv_bfloat16><<<blocks_for(n), 256>>>(dst, src,
                                                                  n);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_add_bias(float* y, const float* bias, int64_t M, int64_t N) {
  if (M <= 0 || N <= 0) return 0;
  add_bias_kernel<<<blocks_for(M * N), 256>>>(y, bias, M, N);
  return check_cuda();
}

int ct_gelu_bwd(float* dx, const float* dy, const float* pre, int64_t n) {
  if (n <= 0) return 0;
  gelu_bwd_kernel<<<blocks_for(n), 256>>>(dx, dy, pre, n);
  return check_cuda();
}

int ct_layernorm_bwd(const float* dy, const float* x, const float* g,
                     int rows, int dim, float eps, float* dx) {
  if (rows <= 0 || dim <= 0) return 0;
  layernorm_bwd_kernel<<<rows, 256>>>(dy, x, g, dim, eps, dx);
  return check_cuda();
}

int ct_transpose_bsh_to_bhsd_lp_strided(void* dst, const float* src,
                                        int src_stride, int src_offset,
                                        const float* bias, int B, int S,
                                        int heads, int Dh, int dtype) {
  const int64_t n = static_cast<int64_t>(B) * S * heads * Dh;
  if (n <= 0) return 0;
  const int blocks = blocks_for(n);
  switch (dtype) {
    case 0:
      transpose_bsh_to_bhsd_lp_kernel<float>
          <<<blocks, 256>>>(dst, src, src_stride, src_offset, bias, B, S, heads,
                            Dh);
      break;
    case 1:
      transpose_bsh_to_bhsd_lp_kernel<__half>
          <<<blocks, 256>>>(dst, src, src_stride, src_offset, bias, B, S, heads,
                            Dh);
      break;
    case 2:
      transpose_bsh_to_bhsd_lp_kernel<__nv_bfloat16>
          <<<blocks, 256>>>(dst, src, src_stride, src_offset, bias, B, S, heads,
                            Dh);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_transpose_bsh_to_bhsd_lp_bias(void* dst, const float* src,
                                     const float* bias, int B, int S, int heads,
                                     int Dh, int dtype) {
  return ct_transpose_bsh_to_bhsd_lp_strided(dst, src, heads * Dh, 0, bias, B,
                                             S, heads, Dh, dtype);
}

int ct_transpose_bsh_to_bhsd_lp(void* dst, const float* src, int B, int S,
                                int heads, int Dh, int dtype) {
  return ct_transpose_bsh_to_bhsd_lp_bias(dst, src, nullptr, B, S, heads, Dh,
                                          dtype);
}

int ct_transpose_bhsd_to_bsh_f32_pack_lp(float* dst, void* dst_lp,
                                         int pack_stride, int pack_offset,
                                         const float* src, int B, int S,
                                         int heads, int Dh, int dtype) {
  const int64_t n = static_cast<int64_t>(B) * S * heads * Dh;
  if (n <= 0) return 0;
  const int blocks = blocks_for(n);
  switch (dtype) {
    case 0:
      transpose_bhsd_to_bsh_f32_pack_lp_kernel<float>
          <<<blocks, 256>>>(dst, dst_lp, pack_stride, pack_offset, src, B, S,
                            heads, Dh);
      break;
    case 1:
      transpose_bhsd_to_bsh_f32_pack_lp_kernel<__half>
          <<<blocks, 256>>>(dst, dst_lp, pack_stride, pack_offset, src, B, S,
                            heads, Dh);
      break;
    case 2:
      transpose_bhsd_to_bsh_f32_pack_lp_kernel<__nv_bfloat16>
          <<<blocks, 256>>>(dst, dst_lp, pack_stride, pack_offset, src, B, S,
                            heads, Dh);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_transpose_bhsd_to_bsh_f32(float* dst, const float* src, int B, int S,
                                 int heads, int Dh) {
  const int64_t n = static_cast<int64_t>(B) * S * heads * Dh;
  if (n <= 0) return 0;
  transpose_bhsd_to_bsh_f32_kernel<<<blocks_for(n), 256>>>(dst, src, B, S,
                                                           heads, Dh);
  return check_cuda();
}

int ct_mask_softmax_f32_to_lp(void* probs, const float* scores,
                              const uint8_t* mask, int B, int heads, int S,
                              int dtype) {
  const int rows = B * heads * S;
  if (rows <= 0) return 0;
  const int blocks = (rows + 7) / 8;
  switch (dtype) {
    case 0:
      mask_softmax_f32_to_lp_kernel<float>
          <<<blocks, 256>>>(probs, scores, mask, B, heads, S);
      break;
    case 1:
      mask_softmax_f32_to_lp_kernel<__half>
          <<<blocks, 256>>>(probs, scores, mask, B, heads, S);
      break;
    case 2:
      mask_softmax_f32_to_lp_kernel<__nv_bfloat16>
          <<<blocks, 256>>>(probs, scores, mask, B, heads, S);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

int ct_softmax_bwd_to_lp(void* ds, const void* probs, const float* dp, int B,
                         int heads, int S, float scale, int dtype) {
  const int rows = B * heads * S;
  if (rows <= 0) return 0;
  const int blocks = (rows + 7) / 8;
  switch (dtype) {
    case 0:
      softmax_bwd_to_lp_kernel<float>
          <<<blocks, 256>>>(ds, probs, dp, B, heads, S, scale);
      break;
    case 1:
      softmax_bwd_to_lp_kernel<__half>
          <<<blocks, 256>>>(ds, probs, dp, B, heads, S, scale);
      break;
    case 2:
      softmax_bwd_to_lp_kernel<__nv_bfloat16>
          <<<blocks, 256>>>(ds, probs, dp, B, heads, S, scale);
      break;
    default:
      return -1;
  }
  return check_cuda();
}

__global__ void scatter_cls_grad_kernel(float* dout, const float* dpooled,
                                        int B, int S, int H) {
  const int64_t total = static_cast<int64_t>(B) * S * H;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % H);
    const int64_t t = idx / H;
    const int s = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    dout[idx] = (s == 0) ? dpooled[static_cast<int64_t>(b) * H + d] : 0.0f;
  }
}

__global__ void lora_sumsq_kernel(const float* grads, int64_t n, double inv,
                                  double* partial) {
  __shared__ double sh[256];
  const int tid = threadIdx.x;
  double s = 0.0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
       i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float g =
        static_cast<float>(static_cast<double>(grads[i]) * inv);
    s += static_cast<double>(g) * static_cast<double>(g);
  }
  sh[tid] = s;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = sh[0];
}

__global__ void reduce_partials_kernel(const double* partial, int n,
                                       double* out) {
  __shared__ double sh[256];
  const int tid = threadIdx.x;
  sh[tid] = (tid < n) ? partial[tid] : 0.0;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[0] = sh[0];
}

__global__ void adamw_lora_kernel(float* params, const float* grads,
                                  float* m_buf, float* v_buf, int64_t* steps,
                                  int64_t slice_elems, int n_slices,
                                  double inv, double clip_scale, double lr,
                                  double weight_decay) {
  const int si = blockIdx.x;
  if (si >= n_slices) return;
  const int tid = threadIdx.x;
  __shared__ int any_flag;
  __shared__ float s_bc1;
  __shared__ float s_bc2;
  const int64_t base = static_cast<int64_t>(si) * slice_elems;
  if (tid == 0) any_flag = 0;
  __syncthreads();
  const float inv_f = static_cast<float>(inv);
  const float clip_f = static_cast<float>(clip_scale);
  int local_any = 0;
  for (int64_t i = tid; i < slice_elems; i += blockDim.x) {
    const float g = grads[base + i] * inv_f * clip_f;
    if (g != 0.0f) {
      local_any = 1;
      break;
    }
  }
  if (local_any) atomicExch(&any_flag, 1);
  __syncthreads();
  if (!any_flag) return;
  if (tid == 0) {
    steps[si] += 1;
    const double t = static_cast<double>(steps[si]);
    constexpr double b1 = 0.9;
    constexpr double b2 = 0.999;
    s_bc1 = static_cast<float>(1.0 - pow(b1, t));
    s_bc2 = static_cast<float>(1.0 - pow(b2, t));
  }
  __syncthreads();
  const float bc1 = s_bc1;
  const float bc2 = s_bc2;
  const float b1 = 0.9f;
  const float b2 = 0.999f;
  const float eps = 1e-8f;
  const float lr_f = static_cast<float>(lr);
  const float wd_f = static_cast<float>(weight_decay);
  for (int64_t i = tid; i < slice_elems; i += blockDim.x) {
    const int64_t idx = base + i;
    const float g = grads[idx] * inv_f * clip_f;
    const float m = b1 * m_buf[idx] + (1.0f - b1) * g;
    const float v = b2 * v_buf[idx] + (1.0f - b2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;
    const float mhat = m / bc1;
    const float vhat = v / bc2;
    const float p = params[idx];
    const float upd = mhat / (sqrtf(vhat) + eps);
    params[idx] = p - lr_f * (upd + wd_f * p);
  }
}

int ct_scatter_cls_grad(float* dout, const float* dpooled, int B, int S,
                        int H) {
  if (B <= 0 || S <= 0 || H <= 0) return 0;
  const int64_t n = static_cast<int64_t>(B) * S * H;
  scatter_cls_grad_kernel<<<blocks_for(n), 256>>>(dout, dpooled, B, S, H);
  return check_cuda();
}

int ct_lora_sumsq(const float* grads, int64_t n, double inv, double* partial,
                  double* out, int blocks) {
  if (blocks <= 0 || blocks > 128) return -1;
  if (n <= 0) {
    return -1;
  }
  lora_sumsq_kernel<<<blocks, 256>>>(grads, n, inv, partial);
  reduce_partials_kernel<<<1, 256>>>(partial, blocks, out);
  return check_cuda();
}

int ct_adamw_lora(float* params, const float* grads, float* m, float* v,
                  int64_t* steps, int64_t slice_elems, int n_slices,
                  double inv, double clip_scale, double lr,
                  double weight_decay) {
  if (slice_elems <= 0 || n_slices <= 0) return -1;
  adamw_lora_kernel<<<n_slices, 256>>>(
      params, grads, m, v, steps, slice_elems, n_slices, inv, clip_scale, lr,
      weight_decay);
  return check_cuda();
}

}  // namespace sonicboom::classify::detail

#endif  // SONICBOOM_USE_CUDA
