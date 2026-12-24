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

#include <sonicboom/quant/quantized_tensor.h>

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

// ---- quantized embedding lookup (formulas mirror dequant.cpp) ----

__device__ __forceinline__ uint16_t q_ld_u16(const uint8_t* p) {
  return static_cast<uint16_t>(
      static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

__device__ __forceinline__ float q_half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  return __uint_as_float(bits);
}

__device__ __forceinline__ void q_get_scale_min_k4(int j, const uint8_t* scales,
                                                   uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = scales[j] & 63;
    m = scales[j + 4] & 63;
  } else {
    d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
  }
}

__device__ __forceinline__ float q4_K_value(const uint8_t* blk, int l) {
  const float d = q_half_to_float(q_ld_u16(blk + 0));
  const float dmin = q_half_to_float(q_ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* q = blk + 16;
  const int j = l >> 6;
  const int r = l & 63;
  const bool low = r < 32;
  const int l2 = r & 31;
  const uint8_t qb = q[j * 32 + l2];
  uint8_t sc = 0, mi = 0;
  q_get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const float d1 = d * static_cast<float>(sc);
  const float m1 = dmin * static_cast<float>(mi);
  const int v = low ? static_cast<int>(qb & 0xF)
                    : static_cast<int>(qb >> 4);
  return d1 * static_cast<float>(v) - m1;
}

__device__ __forceinline__ float q5_K_value(const uint8_t* blk, int l) {
  const float d = q_half_to_float(q_ld_u16(blk + 0));
  const float dmin = q_half_to_float(q_ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* ql = blk + 48;
  const int j = l >> 6;
  const int r = l & 63;
  const bool low = r < 32;
  const int l2 = r & 31;
  uint8_t sc = 0, mi = 0;
  q_get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const float d1 = d * static_cast<float>(sc);
  const float m1 = dmin * static_cast<float>(mi);
  const uint8_t qlb = ql[j * 32 + l2];
  int v = low ? static_cast<int>(qlb & 0xF)
              : static_cast<int>(qlb >> 4);
  const int bit = (j << 1) + (low ? 0 : 1);
  if ((qh[l2] >> bit) & 1) v += 16;
  return d1 * static_cast<float>(v) - m1;
}

__device__ __forceinline__ float q6_K_value(const uint8_t* blk, int l) {
  const uint8_t* ql = blk;
  const uint8_t* qh = blk + 128;
  const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
  const float d = q_half_to_float(q_ld_u16(blk + 208));
  const int n = l >> 7;
  const int r = l & 127;
  const int group = r >> 5;
  const int lane = r & 31;
  const int qlo = (n << 6) + ((group & 1) ? 32 : 0) + lane;
  const uint8_t qbyte = ql[qlo];
  const bool low = group < 2;
  const int qv = (low ? static_cast<int>(qbyte & 0x0F)
                      : static_cast<int>(qbyte >> 4)) |
                 (((static_cast<int>(qh[(n << 5) + lane]) >> (2 * group)) & 3)
                  << 4);
  return d * static_cast<float>(scales[n * 8 + group * 2 + (lane >> 4)]) *
         static_cast<float>(qv - 32);
}

__device__ __forceinline__ float q5_0_value(const uint8_t* blk, int l) {
  const float d = q_half_to_float(q_ld_u16(blk + 0));
  const uint32_t xh = static_cast<uint32_t>(blk[2]) |
                      (static_cast<uint32_t>(blk[3]) << 8) |
                      (static_cast<uint32_t>(blk[4]) << 16) |
                      (static_cast<uint32_t>(blk[5]) << 24);
  const uint8_t qs = blk[6 + (l & 15)];
  const int nib = (l < 16) ? static_cast<int>(qs & 0x0F)
                           : static_cast<int>(qs >> 4);
  const int q = nib | (static_cast<int>((xh >> l) & 1u) << 4);
  return d * static_cast<float>(q - 16);
}

__device__ __forceinline__ float q8_0_value(const uint8_t* blk, int l) {
  const float d = q_half_to_float(q_ld_u16(blk + 0));
  const int8_t q = static_cast<int8_t>(blk[2 + l]);
  return d * static_cast<float>(q);
}

__device__ __forceinline__ float q4_0_value(const uint8_t* blk, int l) {
  const float d = q_half_to_float(q_ld_u16(blk + 0));
  const uint8_t qs = blk[2 + (l & 15)];
  const int nib = (l < 16) ? static_cast<int>(qs & 0x0F)
                           : static_cast<int>(qs >> 4);
  return d * static_cast<float>(nib - 8);
}

__device__ __forceinline__ float q_word_value(int qtype, const uint8_t* blk,
                                              int l) {
  switch (qtype) {
    case static_cast<int>(sonicboom::quant::QuantType::Q4_K):
      return q4_K_value(blk, l);
    case static_cast<int>(sonicboom::quant::QuantType::Q5_K):
      return q5_K_value(blk, l);
    case static_cast<int>(sonicboom::quant::QuantType::Q6_K):
      return q6_K_value(blk, l);
    case static_cast<int>(sonicboom::quant::QuantType::Q5_0):
      return q5_0_value(blk, l);
    case static_cast<int>(sonicboom::quant::QuantType::Q8_0):
      return q8_0_value(blk, l);
    case static_cast<int>(sonicboom::quant::QuantType::Q4_0):
      return q4_0_value(blk, l);
    default:
      return 0.0f;
  }
}

__global__ void embed_quant_kernel(const int32_t* ids, const int32_t* pos,
                                   const uint8_t* word, int qtype, int block_size,
                                   int bytes_per_block, int blocks_per_row,
                                   const float* posw, const float* typew, int H,
                                   int rows, float* out) {
  const int row = blockIdx.x;
  const int id = ids[row];
  if (id < 0 || id >= rows) return;
  const int p = pos[row];
  const uint8_t* wrow = word +
                        static_cast<size_t>(id) * blocks_per_row *
                            static_cast<size_t>(bytes_per_block);
  const float* pw = posw + static_cast<int64_t>(p) * H;
  float* o = out + static_cast<int64_t>(row) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const int b = d / block_size;
    const int l = d - b * block_size;
    const uint8_t* blk = wrow + static_cast<size_t>(b) * bytes_per_block;
    const float wv = q_word_value(qtype, blk, l);
    o[d] = (wv + pw[d]) + typew[d];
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

int k_embed_quant(const int32_t* ids, const int32_t* pos, const void* word_q,
                  int qtype, const void* posw, const void* typew, int B, int S,
                  int H, int cols, int rows, float* out) {
  if (!ids || !pos || !word_q || !posw || !typew || !out || B <= 0 || S <= 0 ||
      H <= 0 || cols != H || rows <= 0) {
    return -1;
  }
  int block_size = 0;
  int bytes_per_block = 0;
  switch (static_cast<sonicboom::quant::QuantType>(qtype)) {
    case sonicboom::quant::QuantType::Q4_K:
      block_size = 256;
      bytes_per_block = 144;
      break;
    case sonicboom::quant::QuantType::Q5_K:
      block_size = 256;
      bytes_per_block = 176;
      break;
    case sonicboom::quant::QuantType::Q6_K:
      block_size = 256;
      bytes_per_block = 210;
      break;
    case sonicboom::quant::QuantType::Q5_0:
      block_size = 32;
      bytes_per_block = 22;
      break;
    case sonicboom::quant::QuantType::Q8_0:
      block_size = 32;
      bytes_per_block = 34;
      break;
    case sonicboom::quant::QuantType::Q4_0:
      block_size = 32;
      bytes_per_block = 18;
      break;
    default:
      return -1;
  }
  if (H % block_size != 0) return -1;
  const int rows_total = B * S;
  const int blocks_per_row = H / block_size;
  embed_quant_kernel<<<rows_total, 256>>>(
      ids, pos, static_cast<const uint8_t*>(word_q), qtype, block_size,
      bytes_per_block, blocks_per_row, static_cast<const float*>(posw),
      static_cast<const float*>(typew), H, rows, out);
  return check_cuda();
}

int k_add_bias_f32(float* y, const float* bias, int M, int N) {
  if (!y || !bias || M < 0 || N < 0) return -1;
  const int64_t total = static_cast<int64_t>(M) * N;
  if (total == 0) return 0;
  const int blocks = static_cast<int>((total + 255) / 256);
  add_bias_kernel<float><<<blocks, 256>>>(y, bias, M, N);
  return check_cuda();
}

}  // namespace sonicboom::xlmr::detail
