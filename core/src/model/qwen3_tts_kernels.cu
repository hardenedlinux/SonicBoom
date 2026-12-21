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

// CUDA kernels for Qwen3-TTS (talker BF16 LM, code predictor, 12 Hz
// speech-tokenizer decoder F32).

#include "qwen3_tts_kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <string>

namespace sonicboom::qwen3tts::cuda {
namespace {

std::string g_last_error;
cublasHandle_t g_handle = nullptr;
float* g_scratch = nullptr;
size_t g_scratch_elems = 0;

bool check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  const char* msg = cudaGetErrorString(e);
  g_last_error = std::string(what) + ": " + (msg ? msg : "unknown");
  return false;
}

bool check_cublas(cublasStatus_t s, const char* what) {
  if (s == CUBLAS_STATUS_SUCCESS) return true;
  g_last_error = std::string(what) + ": cublas status " +
                 std::to_string(static_cast<int>(s));
  return false;
}

bool check_launch(const char* what) {
  return check(cudaGetLastError(), what);
}

bool ensure_handle() {
  if (g_handle) return true;
  return check_cublas(cublasCreate(&g_handle), "cublasCreate");
}

bool ensure_scratch(size_t elems) {
  if (g_scratch_elems >= elems && g_scratch) return true;
  if (g_scratch) {
    cudaFree(g_scratch);
    g_scratch = nullptr;
    g_scratch_elems = 0;
  }
  void* p = nullptr;
  if (!check(cudaMalloc(&p, elems * sizeof(float)), "cudaMalloc scratch"))
    return false;
  g_scratch = static_cast<float*>(p);
  g_scratch_elems = elems;
  return true;
}

__host__ __device__ inline uint16_t f_to_bf_bits(float f) {
#ifdef __CUDA_ARCH__
  uint32_t bits = __float_as_uint(f);
#else
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
#endif
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x40u);
  }
  uint32_t r = bits + 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

__host__ __device__ inline float bf_bits_to_f(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ inline uint16_t d_bf(float f) { return f_to_bf_bits(f); }
__device__ inline float d_bf_f(uint16_t b) { return bf_bits_to_f(b); }

// ------------------------------------------------------------- BF16 kernels

__global__ void k_convert_bias_bf16(const float* tmp, const uint16_t* bias,
                                    uint16_t* out, long long n, int N,
                                    int has_bias) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = tmp[i];
    if (has_bias) v += d_bf_f(bias[i % N]);
    out[i] = d_bf(v);
  }
}

__global__ void k_add_bias_bf16_f32(float* C, const uint16_t* bias,
                                     long long n, int N) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    C[i] += d_bf_f(bias[i % N]);
  }
}

__global__ void k_rmsnorm_bf16(const uint16_t* x, const uint16_t* w,
                               uint16_t* out, int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t* xr = x + (size_t)row * dim;
  float s = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = d_bf_f(xr[i]);
    s += v * v;
  }
  __shared__ float red[32];
  for (int off = 16; off > 0; off >>= 1)
    s += __shfl_down_sync(0xffffffffu, s, off);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) red[warp] = s;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  float total = 0.0f;
  if (warp == 0) {
    float v = (lane < nwarps) ? red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  total = red[0];
  const float scale = rsqrtf(total / (float)dim + eps);
  uint16_t* orow = out + (size_t)row * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = d_bf_f(xr[i]) * scale;
    uint16_t h = d_bf(v);
    orow[i] = d_bf(d_bf_f(h) * d_bf_f(w[i]));
  }
}

__global__ void k_add_bf16_inplace(uint16_t* a, const uint16_t* b,
                                   long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    a[i] = d_bf(d_bf_f(a[i]) + d_bf_f(b[i]));
  }
}

__global__ void k_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out,
                           long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    out[i] = d_bf(d_bf_f(a[i]) + d_bf_f(b[i]));
  }
}

__global__ void k_silu_bf16(const uint16_t* x, uint16_t* out, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = d_bf_f(x[i]);
    float sil = v / (1.0f + expf(-v));
    out[i] = d_bf(sil);
  }
}

__global__ void k_swiglu_bf16(const uint16_t* gate, const uint16_t* up,
                              uint16_t* out, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float g = d_bf_f(gate[i]);
    float sil = g / (1.0f + expf(-g));
    uint16_t h = d_bf(sil);
    out[i] = d_bf(d_bf_f(h) * d_bf_f(up[i]));
  }
}

__global__ void k_embedding_bf16(const uint16_t* table, const int32_t* ids,
                                 uint16_t* out, long long n, int dim) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long row = i / dim;
    const int col = (int)(i % dim);
    const int id = ids[row];
    out[i] = table[(size_t)id * dim + col];
  }
}

__global__ void k_rope_bf16(uint16_t* x, int tokens, int heads, int head_dim,
                            int pos_start, float theta) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;  // 0 .. head_dim/2 - 1
  const int half = head_dim / 2;
  if (i >= half) return;
  const int pos = pos_start + t;
  const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
  const float angle = (float)pos * inv;
  const float co = d_bf_f(d_bf(cosf(angle)));
  const float si = d_bf_f(d_bf(sinf(angle)));
  uint16_t* p = x + (((size_t)t * heads + h) * head_dim);
  const float xa = d_bf_f(p[i]);
  const float xb = d_bf_f(p[i + half]);
  const float mi1 = d_bf_f(d_bf(xa * co));
  const float mi2 = d_bf_f(d_bf(-xb * si));
  const float mj1 = d_bf_f(d_bf(xb * co));
  const float mj2 = d_bf_f(d_bf(xa * si));
  p[i] = d_bf(mi1 + mi2);
  p[i + half] = d_bf(mj1 + mj2);
}

__global__ void k_kv_store_bf16(uint16_t* kc, uint16_t* vc, const uint16_t* k,
                                const uint16_t* v, int tokens, int kv_heads,
                                int head_dim, int past) {
  const long long total = (long long)tokens * kv_heads * head_dim;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * (long long)blockDim.x) {
    const int d = (int)(i % head_dim);
    long long q = i / head_dim;
    const int h = (int)(q % kv_heads);
    const int t = (int)(q / kv_heads);
    const size_t dst = (((size_t)(past + t) * kv_heads + h) * head_dim) + d;
    kc[dst] = k[i];
    vc[dst] = v[i];
  }
}

__global__ void k_attention_bf16(const uint16_t* q, const uint16_t* kc,
                                 const uint16_t* vc, uint16_t* out, int tokens,
                                 int q_heads, int kv_heads, int head_dim,
                                 int past, float scale) {
  const int lane = threadIdx.x;  // warp = 32
  const int blk = blockIdx.x;
  const int head = blk % q_heads;
  const int t = blk / q_heads;
  const int group = q_heads / kv_heads;
  const int kvh = head / group;
  extern __shared__ uint16_t smem[];  // kv_len scores
  const int allowed = past + t;
  const int chunks = (head_dim + 31) / 32;
  float qv[8];
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    qv[m] = d < head_dim ? d_bf_f(q[((size_t)t * q_heads + head) * head_dim + d])
                         : 0.0f;
  }
  for (int j = 0; j <= allowed; ++j) {
    const uint16_t* krow = kc + ((size_t)j * kv_heads + kvh) * head_dim;
    float dot = 0.0f;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) dot += qv[m] * d_bf_f(krow[d]);
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float full = __shfl_sync(0xffffffffu, dot, 0);
    if (lane == 0) {
      const float sb = d_bf_f(d_bf(full));
      smem[j] = d_bf(sb * scale);
    }
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = 0; j <= allowed; ++j) {
    float v = d_bf_f(smem[j]);
    if (v > maxv) maxv = v;
  }
  float denom = 0.0f;
  for (int j = 0; j <= allowed; ++j)
    denom += expf(d_bf_f(smem[j]) - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = 0; j <= allowed; ++j) {
    const float pv = expf(d_bf_f(smem[j]) - maxv) / denom;
    const float pb = d_bf_f(d_bf(pv));
    const uint16_t* vrow = vc + ((size_t)j * kv_heads + kvh) * head_dim;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) acc[m] += pb * d_bf_f(vrow[d]);
    }
  }
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    if (d < head_dim)
      out[((size_t)t * q_heads + head) * head_dim + d] = d_bf(acc[m]);
  }
}

__global__ void k_codec_sum_bf16(CodecTables tables, const int32_t* codes,
                                 const uint16_t* trail, uint16_t* out,
                                 int dim) {
  for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < dim;
       d += gridDim.x * blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const int c = codes[i];
      acc += d_bf_f(tables.t[i][(size_t)c * dim + d]);
    }
    uint16_t h = d_bf(acc);
    if (trail) h = d_bf(d_bf_f(h) + d_bf_f(trail[d]));
    out[d] = h;
  }
}

// ------------------------------------------------------------- F32 kernels

__global__ void k_rmsnorm_f32(const float* x, const float* w, float* out,
                              int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xr = x + (size_t)row * dim;
  float s = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) s += xr[i] * xr[i];
  __shared__ float red[32];
  for (int off = 16; off > 0; off >>= 1)
    s += __shfl_down_sync(0xffffffffu, s, off);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) red[warp] = s;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  if (warp == 0) {
    float v = (lane < nwarps) ? red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float scale = rsqrtf(red[0] / (float)dim + eps);
  float* orow = out + (size_t)row * dim;
  for (int i = tid; i < dim; i += blockDim.x)
    orow[i] = w[i] * (xr[i] * scale);
}

__global__ void k_layernorm_f32(const float* x, const float* w, const float* b,
                                float* out, int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xr = x + (size_t)row * dim;
  float s = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) s += xr[i];
  __shared__ float red[64];
  for (int off = 16; off > 0; off >>= 1)
    s += __shfl_down_sync(0xffffffffu, s, off);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) red[warp] = s;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  if (warp == 0) {
    float v = (lane < nwarps) ? red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float mean = red[0] / (float)dim;
  float vs = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float d = xr[i] - mean;
    vs += d * d;
  }
  __syncthreads();
  for (int off = 16; off > 0; off >>= 1)
    vs += __shfl_down_sync(0xffffffffu, vs, off);
  if (lane == 0) red[32 + warp] = vs;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? red[32 + lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[32] = v;
  }
  __syncthreads();
  const float var = red[32] / (float)dim;
  const float inv = rsqrtf(var + eps);
  float* orow = out + (size_t)row * dim;
  for (int i = tid; i < dim; i += blockDim.x)
    orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_rope_f32(float* x, int tokens, int heads, int head_dim,
                           int pos_start, float theta) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  const int half = head_dim / 2;
  if (i >= half) return;
  const int pos = pos_start + t;
  const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
  const float angle = (float)pos * inv;
  const float co = cosf(angle);
  const float si = sinf(angle);
  float* p = x + (((size_t)t * heads + h) * head_dim);
  const float xa = p[i];
  const float xb = p[i + half];
  p[i] = xa * co - xb * si;
  p[i + half] = xb * co + xa * si;
}

__global__ void k_attention_f32(const float* q, const float* k, const float* v,
                                float* out, int tokens, int heads, int head_dim,
                                float scale, int window) {
  const int lane = threadIdx.x;
  const int blk = blockIdx.x;
  const int head = blk % heads;
  const int t = blk / heads;
  extern __shared__ float smem_f32[];  // scores for [start, t]
  const int start = window > 0 ? (t - window + 1 > 0 ? t - window + 1 : 0) : 0;
  const int allowed = t;
  const int chunks = (head_dim + 31) / 32;
  float qv[8];
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    qv[m] = d < head_dim ? q[((size_t)t * heads + head) * head_dim + d] : 0.0f;
  }
  for (int j = start; j <= allowed; ++j) {
    const float* krow = k + ((size_t)j * heads + head) * head_dim;
    float dot = 0.0f;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) dot += qv[m] * krow[d];
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float full = __shfl_sync(0xffffffffu, dot, 0);
    if (lane == 0) smem_f32[j - start] = full * scale;
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = start; j <= allowed; ++j)
    if (smem_f32[j - start] > maxv) maxv = smem_f32[j - start];
  float denom = 0.0f;
  for (int j = start; j <= allowed; ++j)
    denom += expf(smem_f32[j - start] - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = start; j <= allowed; ++j) {
    const float p = expf(smem_f32[j - start] - maxv) / denom;
    const float* vrow = v + ((size_t)j * heads + head) * head_dim;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) acc[m] += p * vrow[d];
    }
  }
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    if (d < head_dim)
      out[((size_t)t * heads + head) * head_dim + d] = acc[m];
  }
}

__global__ void k_swiglu_f32(const float* gate, const float* up, float* out,
                             long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

__global__ void k_gelu_f32(const float* x, float* out, long long n) {
  const float kInvSqrt2 = 0.70710678118654752440f;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = x[i];
    out[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
  }
}

__global__ void k_snake_f32(const float* x, const float* alpha,
                            const float* beta, float* out, long long T,
                            long long C) {
  const long long n = T * C;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long c = i % C;
    const float v = x[i];
    const float s = sinf(v * alpha[c]);
    out[i] = v + (1.0f / (beta[c] + 1e-9f)) * (s * s);
  }
}

__global__ void k_add_f32(const float* a, const float* b, float* out,
                          long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    out[i] = a[i] + b[i];
  }
}

__global__ void k_add_f32_inplace(float* a, const float* b, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    a[i] += b[i];
  }
}

__global__ void k_scale_add_f32(const float* residual, const float* x,
                                const float* scale, float* out, long long T,
                                long long C) {
  const long long n = T * C;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long c = i % C;
    out[i] = residual[i] + scale[c] * x[i];
  }
}

__global__ void k_add_bias_rows_f32(float* C, const float* bias, long long n,
                                    long long N, long long ldc) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long row = i / N;
    const long long col = i % N;
    C[row * ldc + col] += bias[col];
  }
}

__global__ void k_clamp_f32(float* x, long long n, float lo, float hi) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = x[i];
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    x[i] = v;
  }
}

__global__ void k_conv_im2col_f32(const float* x, float* col, long long t0,
                                  long long band, long long T, long long Cin,
                                  long long K, long long dil) {
  const long long n = band * K * Cin;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long m = i / (K * Cin);
    const long long r = i % (K * Cin);
    const long long kk = r / Cin;
    const long long ic = r % Cin;
    const long long src = t0 + m + (kk - (K - 1)) * dil;
    col[i] = (src >= 0 && src < T) ? x[src * Cin + ic] : 0.0f;
  }
}

__global__ void k_conv_depthwise_f32(const float* x, const float* w,
                                     const float* bias, float* out, long long T,
                                     long long C, long long K) {
  const long long n = T * C;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long t = i / C;
    const long long c = i % C;
    float acc = bias[c];
    const float* wc = w + c * K;
    for (long long k = 0; k < K; ++k) {
      const long long src = t + k - (K - 1);
      if (src >= 0) acc += x[src * C + c] * wc[k];
    }
    out[i] = acc;
  }
}

__global__ void k_transconv_prepare_f32(const float* x, float* a, long long q0,
                                        long long band, long long T,
                                        long long Cin, long long M) {
  const long long n = band * M * Cin;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const long long row = i / (M * Cin);
    const long long r = i % (M * Cin);
    const long long m = r / Cin;
    const long long ic = r % Cin;
    const long long src = q0 + row - m;
    a[i] = (src >= 0 && src < T) ? x[src * Cin + ic] : 0.0f;
  }
}

__global__ void k_quantizer_sum_f32(const float* codebooks,
                                    const int32_t* codes, float* sum_first,
                                    float* sum_rest, int T) {
  const long long n = (long long)T * 256;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    const int t = (int)(i / 256);
    const int d = (int)(i % 256);
    const int c0 = codes[t];
    sum_first[i] = codebooks[((size_t)c0) * 256 + d];
    float acc = 0.0f;
    for (int q = 1; q < 16; ++q) {
      const int c = codes[(size_t)q * T + t];
      acc += codebooks[(((size_t)q * 2048 + c) * 256) + d];
    }
    sum_rest[i] = acc;
  }
}

inline unsigned grid_for(long long n, int block) {
  long long g = (n + block - 1) / block;
  if (g < 1) g = 1;
  return (unsigned)(g > 65535 ? 65535 : g);
}

}  // namespace

bool device_available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

const char* last_error() { return g_last_error.c_str(); }

size_t device_total_bytes() {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return total_b;
}

size_t device_used_bytes() {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return total_b - free_b;
}

void* device_alloc(size_t bytes) {
  void* p = nullptr;
  if (!check(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc")) return nullptr;
  return p;
}

void device_free(void* p) {
  if (p) cudaFree(p);
}

bool upload(void* dev, const void* host, size_t bytes) {
  if (!bytes) return true;
  return check(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");
}

bool download(void* host, const void* dev, size_t bytes) {
  if (!bytes) return true;
  return check(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H");
}

bool zero_dev(void* dev, size_t bytes) {
  if (!bytes) return true;
  return check(cudaMemset(dev, 0, bytes), "cudaMemset");
}

bool copy_dev(void* dst, const void* src, size_t bytes) {
  if (!bytes) return true;
  return check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice),
               "cudaMemcpy D2D");
}

bool sync() { return check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

void host_f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = f_to_bf_bits(src[i]);
}
void host_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = bf_bits_to_f(src[i]);
}

bool gemm_bf16(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
               void* C, int M, int K, int N, bool out_f32) {
  if (!ensure_handle()) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const bool need_tmp = (!out_f32 && bias != nullptr);
  float* fout = nullptr;
  if (out_f32) {
    fout = static_cast<float*>(C);
  } else if (need_tmp) {
    if (!ensure_scratch((size_t)M * N)) return false;
    fout = g_scratch;
  }
  cudaDataType_t ctype = fout ? CUDA_R_32F : CUDA_R_16BF;
  void* cptr = fout ? static_cast<void*>(fout) : C;
  cublasStatus_t st = cublasGemmEx(
      g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_16BF, K,
      A, CUDA_R_16BF, K, &beta, cptr, ctype, N, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (!check_cublas(st, "cublasGemmEx bf16")) return false;
  if (out_f32) {
    if (bias) {
      const long long n = (long long)M * N;
      k_add_bias_bf16_f32<<<grid_for(n, 256), 256>>>(fout, bias, n, N);
      if (!check_launch("k_add_bias_bf16_f32")) return false;
    }
  } else if (bias) {
    const long long n = (long long)M * N;
    k_convert_bias_bf16<<<grid_for(n, 256), 256>>>(
        fout, bias, static_cast<uint16_t*>(C), n, N, 1);
    if (!check_launch("k_convert_bias_bf16")) return false;
  }
  return true;
}

bool gemm_f32(const float* A, const float* W, const float* bias, float* C,
              int M, int K, int N) {
  if (!ensure_handle()) return false;
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st =
      cublasSgemm(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, A,
                  K, &beta, C, N);
  if (!check_cublas(st, "cublasSgemm")) return false;
  if (bias) {
    const long long n = (long long)M * N;
    k_add_bias_rows_f32<<<grid_for(n, 256), 256>>>(C, bias, n, N, N);
    if (!check_launch("k_add_bias_rows_f32")) return false;
  }
  return true;
}

bool gemm_f32_ldc(const float* A, const float* W, float* C, int M, int K,
                  int N, int ldc) {
  if (!ensure_handle()) return false;
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st =
      cublasSgemm(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, A,
                  K, &beta, C, ldc);
  return check_cublas(st, "cublasSgemm ldc");
}

bool rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                  int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_bf16<<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_bf16");
}

bool add_bf16_inplace(uint16_t* a, const uint16_t* b, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_add_bf16_inplace<<<grid_for(nn, 256), 256>>>(a, b, nn);
  return check_launch("k_add_bf16_inplace");
}

bool add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_add_bf16<<<grid_for(nn, 256), 256>>>(a, b, out, nn);
  return check_launch("k_add_bf16");
}

bool silu_bf16(const uint16_t* x, uint16_t* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_silu_bf16<<<grid_for(nn, 256), 256>>>(x, out, nn);
  return check_launch("k_silu_bf16");
}

bool swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                 size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_swiglu_bf16<<<grid_for(nn, 256), 256>>>(gate, up, out, nn);
  return check_launch("k_swiglu_bf16");
}

bool embedding_gather_bf16(const uint16_t* table, const int32_t* ids_dev,
                           uint16_t* out, int n, int dim) {
  if (n <= 0) return true;
  const long long total = (long long)n * dim;
  k_embedding_bf16<<<grid_for(total, 256), 256>>>(table, ids_dev, out, total,
                                                  dim);
  return check_launch("k_embedding_bf16");
}

bool rope_bf16_inplace(uint16_t* x, int tokens, int heads, int head_dim,
                       int pos_start, float theta) {
  if (tokens <= 0) return true;
  dim3 grid(heads, tokens);
  k_rope_bf16<<<grid, head_dim / 2>>>(x, tokens, heads, head_dim, pos_start,
                                      theta);
  return check_launch("k_rope_bf16");
}

bool kv_store_bf16(uint16_t* k_cache, uint16_t* v_cache, const uint16_t* k,
                   const uint16_t* v, int tokens, int kv_heads, int head_dim,
                   int past, int cap) {
  if (past + tokens > cap) {
    g_last_error = "kv_store_bf16: cache overflow";
    return false;
  }
  if (tokens <= 0) return true;
  const long long total = (long long)tokens * kv_heads * head_dim;
  k_kv_store_bf16<<<grid_for(total, 256), 256>>>(k_cache, v_cache, k, v, tokens,
                                                 kv_heads, head_dim, past);
  return check_launch("k_kv_store_bf16");
}

bool attention_bf16(const uint16_t* q, const uint16_t* k_cache,
                    const uint16_t* v_cache, uint16_t* out, int tokens,
                    int q_heads, int kv_heads, int head_dim, int past,
                    float scale) {
  if (tokens <= 0) return true;
  const int kv_len = past + tokens;
  const size_t smem = (size_t)kv_len * sizeof(uint16_t);
  k_attention_bf16<<<tokens * q_heads, 32, smem>>>(
      q, k_cache, v_cache, out, tokens, q_heads, kv_heads, head_dim, past,
      scale);
  return check_launch("k_attention_bf16");
}

bool codec_sum_bf16(CodecTables tables, const int32_t* codes,
                    const uint16_t* trail, uint16_t* out, int dim) {
  if (dim <= 0) return true;
  const int block = 256;
  const int grid = (dim + block - 1) / block;
  k_codec_sum_bf16<<<grid, block>>>(tables, codes, trail, out, dim);
  return check_launch("k_codec_sum_bf16");
}

bool rmsnorm_f32(const float* x, const float* w, float* out, int rows,
                 int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_f32<<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_f32");
}

bool layernorm_f32(const float* x, const float* w, const float* b, float* out,
                   int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_layernorm_f32<<<rows, 128>>>(x, w, b, out, dim, eps);
  return check_launch("k_layernorm_f32");
}

bool rope_f32_inplace(float* x, int tokens, int heads, int head_dim,
                      int pos_start, float theta) {
  if (tokens <= 0) return true;
  dim3 grid(heads, tokens);
  k_rope_f32<<<grid, head_dim / 2>>>(x, tokens, heads, head_dim, pos_start,
                                     theta);
  return check_launch("k_rope_f32");
}

bool attention_f32(const float* q, const float* k, const float* v, float* out,
                   int tokens, int heads, int head_dim, float scale,
                   int window) {
  if (tokens <= 0) return true;
  int max_keys = window > 0 ? (tokens < window ? tokens : window) : tokens;
  if (max_keys < 1) max_keys = 1;
  const size_t smem = (size_t)max_keys * sizeof(float);
  k_attention_f32<<<tokens * heads, 32, smem>>>(q, k, v, out, tokens, heads,
                                                head_dim, scale, window);
  return check_launch("k_attention_f32");
}

bool swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_swiglu_f32<<<grid_for(nn, 256), 256>>>(gate, up, out, nn);
  return check_launch("k_swiglu_f32");
}

bool gelu_f32(const float* x, float* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_gelu_f32<<<grid_for(nn, 256), 256>>>(x, out, nn);
  return check_launch("k_gelu_f32");
}

bool snake_f32(const float* x, const float* alpha, const float* beta,
               float* out, int64_t T, int64_t C) {
  const long long n = (long long)(T * C);
  if (!n) return true;
  k_snake_f32<<<grid_for(n, 256), 256>>>(x, alpha, beta, out, T, C);
  return check_launch("k_snake_f32");
}

bool add_f32(const float* a, const float* b, float* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_add_f32<<<grid_for(nn, 256), 256>>>(a, b, out, nn);
  return check_launch("k_add_f32");
}

bool add_f32_inplace(float* a, const float* b, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_add_f32_inplace<<<grid_for(nn, 256), 256>>>(a, b, nn);
  return check_launch("k_add_f32_inplace");
}

bool scale_add_f32(const float* residual, const float* x, const float* scale,
                   float* out, int64_t T, int64_t C) {
  const long long n = (long long)(T * C);
  if (!n) return true;
  k_scale_add_f32<<<grid_for(n, 256), 256>>>(residual, x, scale, out, T, C);
  return check_launch("k_scale_add_f32");
}

bool add_bias_f32_rows(float* C, const float* bias, int64_t rows, int64_t N,
                       int64_t ldc) {
  const long long n = (long long)(rows * N);
  if (!n) return true;
  k_add_bias_rows_f32<<<grid_for(n, 256), 256>>>(C, bias, n, N, ldc);
  return check_launch("k_add_bias_rows_f32");
}

bool clamp_f32(float* x, size_t n, float lo, float hi) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_clamp_f32<<<grid_for(nn, 256), 256>>>(x, nn, lo, hi);
  return check_launch("k_clamp_f32");
}

bool conv_im2col_f32(const float* x, float* col, int64_t t0, int64_t band,
                     int64_t T, int64_t Cin, int64_t K, int64_t dil) {
  const long long n = (long long)(band * K * Cin);
  if (!n) return true;
  k_conv_im2col_f32<<<grid_for(n, 256), 256>>>(x, col, t0, band, T, Cin, K,
                                               dil);
  return check_launch("k_conv_im2col_f32");
}

bool conv_depthwise_f32(const float* x, const float* w, const float* bias,
                        float* out, int64_t T, int64_t C, int64_t K) {
  const long long n = (long long)(T * C);
  if (!n) return true;
  k_conv_depthwise_f32<<<grid_for(n, 256), 256>>>(x, w, bias, out, T, C, K);
  return check_launch("k_conv_depthwise_f32");
}

bool transconv_prepare_f32(const float* x, float* a, int64_t q0, int64_t band,
                           int64_t T, int64_t Cin, int64_t M) {
  const long long n = (long long)(band * M * Cin);
  if (!n) return true;
  k_transconv_prepare_f32<<<grid_for(n, 256), 256>>>(x, a, q0, band, T, Cin,
                                                     M);
  return check_launch("k_transconv_prepare_f32");
}

bool quantizer_sum_f32(const float* codebooks, const int32_t* codes_dev,
                       float* sum_first, float* sum_rest, int T) {
  const long long n = (long long)T * 256;
  if (!n) return true;
  k_quantizer_sum_f32<<<grid_for(n, 256), 256>>>(codebooks, codes_dev,
                                                 sum_first, sum_rest, T);
  return check_launch("k_quantizer_sum_f32");
}

}  // namespace sonicboom::qwen3tts::cuda
