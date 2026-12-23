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

__global__ void attn_bwd_dp_kernel(float* dp, const float* d_attn,
                                   const float* v, const float* probs, int B,
                                   int S, int H, int heads, int Dh) {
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
    const float p = probs[idx];
    if (p == 0.0f) {
      dp[idx] = 0.0f;
      continue;
    }
    const float* doi = d_attn + (static_cast<int64_t>(b) * S + i) * H + h * Dh;
    const float* vj = v + (static_cast<int64_t>(b) * S + j) * H + h * Dh;
    float dot = 0.0f;
    for (int d = 0; d < Dh; ++d) dot += doi[d] * vj[d];
    dp[idx] = dot;
  }
}

__global__ void attn_bwd_rowsum_kernel(float* row_sum, const float* dp,
                                       const float* probs, int B, int heads,
                                       int S) {
  __shared__ float s[256];
  const int row = blockIdx.x;
  const int total_rows = B * heads * S;
  if (row >= total_rows) return;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(row) * S;
  float acc = 0.0f;
  for (int j = tid; j < S; j += blockDim.x) {
    acc += probs[base + j] * dp[base + j];
  }
  s[tid] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) row_sum[row] = s[0];
}

__global__ void attn_bwd_dq_kernel(float* dq, const float* dp,
                                   const float* row_sum, const float* probs,
                                   const float* k, int B, int S, int H,
                                   int heads, int Dh) {
  const int64_t total = static_cast<int64_t>(B) * S * H;
  const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % Dh);
    int64_t t = idx / Dh;
    const int h = static_cast<int>(t % heads);
    t /= heads;
    const int i = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    const int64_t row =
        (static_cast<int64_t>(b) * heads + h) * S + i;
    const int64_t base = row * S;
    const float rs = row_sum[row];
    double acc = 0.0;
    for (int j = 0; j < S; ++j) {
      const float p = probs[base + j];
      if (p == 0.0f) continue;
      const float ds = p * (dp[base + j] - rs);
      acc += static_cast<double>(ds) *
             static_cast<double>(
                 k[(static_cast<int64_t>(b) * S + j) * H + h * Dh + d]);
    }
    dq[idx] = static_cast<float>(static_cast<double>(scale) * acc);
  }
}

__global__ void attn_bwd_dkv_kernel(float* dk, float* dv, const float* dp,
                                    const float* row_sum, const float* probs,
                                    const float* q, const float* d_attn, int B,
                                    int S, int H, int heads, int Dh) {
  const int64_t total = static_cast<int64_t>(B) * S * H;
  const float scale = 1.0f / sqrtf(static_cast<float>(Dh));
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int d = static_cast<int>(idx % Dh);
    int64_t t = idx / Dh;
    const int h = static_cast<int>(t % heads);
    t /= heads;
    const int j = static_cast<int>(t % S);
    const int b = static_cast<int>(t / S);
    double acc_k = 0.0;
    double acc_v = 0.0;
    const int64_t bh_base = (static_cast<int64_t>(b) * heads + h) * S;
    for (int i = 0; i < S; ++i) {
      const int64_t row = bh_base + i;
      const int64_t pidx = row * S + j;
      const float p = probs[pidx];
      if (p == 0.0f) continue;
      const float ds = p * (dp[pidx] - row_sum[row]);
      const int64_t qoff = (static_cast<int64_t>(b) * S + i) * H + h * Dh + d;
      acc_k += static_cast<double>(ds) * static_cast<double>(q[qoff]);
      acc_v += static_cast<double>(p) * static_cast<double>(d_attn[qoff]);
    }
    const int64_t out_off =
        (static_cast<int64_t>(b) * S + j) * H + h * Dh + d;
    dk[out_off] = static_cast<float>(static_cast<double>(scale) * acc_k);
    dv[out_off] = static_cast<float>(acc_v);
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

int ct_attn_bwd_dp(float* dp, const float* d_attn, const float* v,
                   const float* probs, int B, int S, int H, int heads,
                   int Dh) {
  const int64_t n = static_cast<int64_t>(B) * heads * S * S;
  if (n <= 0) return 0;
  attn_bwd_dp_kernel<<<blocks_for(n), 256>>>(dp, d_attn, v, probs, B, S, H,
                                             heads, Dh);
  return check_cuda();
}

int ct_attn_bwd_rowsum(float* row_sum, const float* dp, const float* probs,
                       int B, int heads, int S) {
  const int rows = B * heads * S;
  if (rows <= 0) return 0;
  attn_bwd_rowsum_kernel<<<rows, 256>>>(row_sum, dp, probs, B, heads, S);
  return check_cuda();
}

int ct_attn_bwd_dq(float* dq, const float* dp, const float* row_sum,
                   const float* probs, const float* k, int B, int S, int H,
                   int heads, int Dh) {
  const int64_t n = static_cast<int64_t>(B) * S * H;
  if (n <= 0) return 0;
  attn_bwd_dq_kernel<<<blocks_for(n), 256>>>(dq, dp, row_sum, probs, k, B, S,
                                             H, heads, Dh);
  return check_cuda();
}

int ct_attn_bwd_dkv(float* dk, float* dv, const float* dp,
                    const float* row_sum, const float* probs, const float* q,
                    const float* d_attn, int B, int S, int H, int heads,
                    int Dh) {
  const int64_t n = static_cast<int64_t>(B) * S * H;
  if (n <= 0) return 0;
  attn_bwd_dkv_kernel<<<blocks_for(n), 256>>>(dk, dv, dp, row_sum, probs, q,
                                              d_attn, B, S, H, heads, Dh);
  return check_cuda();
}

}  // namespace sonicboom::classify::detail

#endif  // SONICBOOM_USE_CUDA
