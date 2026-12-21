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

// CUDA kernels for Ming-3.0-TTS (Qwen2-0.5B LLM, DiT/aggregator, decoder and
// cuFFT ISTFT head).

#include "ming_tts_kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstring>
#include <string>

namespace sonicboom::mingtts::cuda {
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

bool check_cufft(cufftResult s, const char* what) {
  if (s == CUFFT_SUCCESS) return true;
  g_last_error = std::string(what) + ": cufft status " +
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
                                    uint16_t* out, long long n, int N) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = tmp[i];
    if (bias) v += d_bf_f(bias[i % N]);
    out[i] = d_bf(v);
  }
}

template <int MODE>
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
  if (warp == 0) {
    float v = (lane < nwarps) ? red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float scale = rsqrtf(red[0] / (float)dim + eps);
  uint16_t* orow = out + (size_t)row * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    float v = d_bf_f(xr[i]) * scale;
    if (MODE == 0) {
      // Qwen2RMSNorm: h = bf(v); out = bf(h * w)
      uint16_t h = d_bf(v);
      orow[i] = d_bf(d_bf_f(h) * d_bf_f(w[i]));
    } else {
      // F.rms_norm -> F32, then BF16 once: bf((x*scale) * w)
      float t = __fmul_rn(d_bf_f(xr[i]), scale);
      orow[i] = d_bf(__fmul_rn(t, d_bf_f(w[i])));
    }
  }
}

__global__ void k_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w,
                                      uint16_t* out, int dim, float eps) {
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
  uint16_t* orow = out + (size_t)row * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    float t = __fmul_rn(xr[i], scale);
    orow[i] = d_bf(__fmul_rn(t, d_bf_f(w[i])));
  }
}

__global__ void k_rmsnorm_f32_to_f32(const float* x, const uint16_t* w,
                                     float* out, int dim, float eps) {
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
  for (int i = tid; i < dim; i += blockDim.x) {
    float t = __fmul_rn(xr[i], scale);
    orow[i] = __fmul_rn(t, d_bf_f(w[i]));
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

__global__ void k_gelu_tanh_bf16(const uint16_t* x, uint16_t* out,
                                 long long n) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x) {
    float v = d_bf_f(x[i]);
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    float t = tanhf(inner);
    out[i] = d_bf(0.5f * v * (1.0f + t));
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

__global__ void k_cast_bf16_to_f32(const uint16_t* x, float* out,
                                   long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x)
    out[i] = d_bf_f(x[i]);
}

__global__ void k_cast_f32_to_bf16(const float* x, uint16_t* out,
                                   long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x)
    out[i] = d_bf(x[i]);
}

__global__ void k_add_f32_bf16_inplace(float* a, const uint16_t* b,
                                       long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * (long long)blockDim.x)
    a[i] = a[i] + d_bf_f(b[i]);
}

// --------------------------------------------------------------- rotary

__global__ void k_rope_llm_bf16(uint16_t* x, int tokens, int heads,
                                int head_dim, int pos_start, float theta) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  const int half = head_dim / 2;
  if (i >= half) return;
  const int pos = pos_start + t;
  // The reference runtime stores Qwen2 rotary inv_freq in BF16 (model cast to
  // bfloat16) and promotes it to F32 inside forward, so mirror that round.
  const float inv = d_bf_f(d_bf(1.0f / powf(theta, (float)(2 * i) / (float)head_dim)));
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

__global__ void k_rope_decoder_f32_to_bf16(uint16_t* x, int tokens, int heads,
                                           int head_dim, int pos_start,
                                           float theta) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  const int half = head_dim / 2;
  if (i >= half) return;
  const int pos = pos_start + t;
  const float inv = d_bf_f(d_bf(1.0f / powf(theta, (float)(2 * i) / (float)head_dim)));
  const float angle = (float)pos * inv;
  const float co = cosf(angle);
  const float si = sinf(angle);
  uint16_t* p = x + (((size_t)t * heads + h) * head_dim);
  const float xa = d_bf_f(p[i]);
  const float xb = d_bf_f(p[i + half]);
  const float e = __fadd_rn(__fmul_rn(xa, co), __fmul_rn(-xb, si));
  const float o = __fadd_rn(__fmul_rn(xb, co), __fmul_rn(xa, si));
  p[i] = d_bf(e);
  p[i + half] = d_bf(o);
}

__global__ void k_rope_dit_bf16(uint16_t* x, const uint16_t* inv_freq,
                                int tokens, int heads, int head_dim,
                                int pos_start) {
  const int t = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int half = head_dim / 2;
  const int total = heads * half;
  if (tid >= total) return;
  const int h = tid / half;
  const int i = tid % half;
  // x_transformers runtime casts int positions to BF16 (exact for the small
  // DiT/aggregator sequences) and multiplies by BF16 inv_freq.
  const uint16_t pos_bf = d_bf((float)(pos_start + t));
  const float tval = d_bf_f(pos_bf);
  const float freq = d_bf_f(d_bf(tval * d_bf_f(inv_freq[i])));
  const uint16_t co_bf = d_bf(cosf(freq));
  const uint16_t si_bf = d_bf(sinf(freq));
  const float co = d_bf_f(co_bf);
  const float si = d_bf_f(si_bf);
  uint16_t* p = x + (((size_t)b * tokens + t) * heads + h) * head_dim;
  const size_t off = (size_t)2 * i;
  const float x0 = d_bf_f(p[off]);
  const float x1 = d_bf_f(p[off + 1]);
  // (x*cos) + (rotate_half(x)*sin), every op rounded to BF16.
  const uint16_t a0 = d_bf(x0 * co);
  const uint16_t b0 = d_bf(-x1 * si);
  const uint16_t a1 = d_bf(x1 * co);
  const uint16_t b1 = d_bf(x0 * si);
  p[off] = d_bf(d_bf_f(a0) + d_bf_f(b0));
  p[off + 1] = d_bf(d_bf_f(a1) + d_bf_f(b1));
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

// --------------------------------------------------------------- attention

__global__ void k_attention_llm_bf16(const uint16_t* q, const uint16_t* kc,
                                     const uint16_t* vc, uint16_t* out,
                                     int tokens, int q_heads, int kv_heads,
                                     int head_dim, int past, float scale) {
  const int lane = threadIdx.x;
  const int blk = blockIdx.x;
  const int head = blk % q_heads;
  const int t = blk / q_heads;
  const int group = q_heads / kv_heads;
  const int kvh = head / group;
  extern __shared__ float scores[];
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
    if (lane == 0) scores[j] = full * scale;
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = 0; j <= allowed; ++j)
    if (scores[j] > maxv) maxv = scores[j];
  float denom = 0.0f;
  for (int j = 0; j <= allowed; ++j) denom += expf(scores[j] - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = 0; j <= allowed; ++j) {
    const float pv = expf(scores[j] - maxv) / denom;
    const uint16_t* vrow = vc + ((size_t)j * kv_heads + kvh) * head_dim;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) acc[m] += pv * d_bf_f(vrow[d]);
    }
  }
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    if (d < head_dim)
      out[((size_t)t * q_heads + head) * head_dim + d] = d_bf(acc[m]);
  }
}

__global__ void k_attention_decoder_sliding_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int tokens, int q_heads, int kv_heads, int head_dim, float scale,
    int window) {
  const int lane = threadIdx.x;
  const int blk = blockIdx.x;
  const int head = blk % q_heads;
  const int t = blk / q_heads;
  const int group = q_heads / kv_heads;
  const int kvh = head / group;
  extern __shared__ float scores[];
  const int start = (t - window + 1 > 0) ? (t - window + 1) : 0;
  const int count = t - start + 1;
  const int chunks = (head_dim + 31) / 32;
  float qv[8];
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    qv[m] = d < head_dim ? d_bf_f(q[((size_t)t * q_heads + head) * head_dim + d])
                         : 0.0f;
  }
  for (int j = start; j <= t; ++j) {
    const uint16_t* krow = k + ((size_t)j * kv_heads + kvh) * head_dim;
    float dot = 0.0f;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) dot += qv[m] * d_bf_f(krow[d]);
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float full = __shfl_sync(0xffffffffu, dot, 0);
    if (lane == 0) scores[j - start] = full * scale;
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = 0; j < count; ++j)
    if (scores[j] > maxv) maxv = scores[j];
  float denom = 0.0f;
  for (int j = 0; j < count; ++j) denom += expf(scores[j] - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = start; j <= t; ++j) {
    const float pv = expf(scores[j - start] - maxv) / denom;
    const uint16_t* vrow = v + ((size_t)j * kv_heads + kvh) * head_dim;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) acc[m] += pv * d_bf_f(vrow[d]);
    }
  }
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    if (d < head_dim)
      out[((size_t)t * q_heads + head) * head_dim + d] = d_bf(acc[m]);
  }
}

__global__ void k_attention_dit_bf16(const uint16_t* q, const uint16_t* k,
                                     const uint16_t* v, uint16_t* out,
                                     int batch, int tokens, int heads,
                                     int head_dim, float scale) {
  const int lane = threadIdx.x;
  const int blk = blockIdx.x;
  const int head = blk % heads;
  const int rest = blk / heads;
  const int t = rest % tokens;
  const int b = rest / tokens;
  extern __shared__ float scores[];
  const int chunks = (head_dim + 31) / 32;
  float qv[8];
  const size_t qoff = (((size_t)b * tokens + t) * heads + head) * head_dim;
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    qv[m] = d < head_dim ? d_bf_f(q[qoff + d]) : 0.0f;
  }
  for (int j = 0; j < tokens; ++j) {
    const size_t koff = (((size_t)b * tokens + j) * heads + head) * head_dim;
    float dot = 0.0f;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) dot += qv[m] * d_bf_f(k[koff + d]);
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float full = __shfl_sync(0xffffffffu, dot, 0);
    if (lane == 0) scores[j] = full * scale;
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = 0; j < tokens; ++j)
    if (scores[j] > maxv) maxv = scores[j];
  float denom = 0.0f;
  for (int j = 0; j < tokens; ++j) denom += expf(scores[j] - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = 0; j < tokens; ++j) {
    const float pv = expf(scores[j] - maxv) / denom;
    const size_t voff = (((size_t)b * tokens + j) * heads + head) * head_dim;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) acc[m] += pv * d_bf_f(v[voff + d]);
    }
  }
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    if (d < head_dim) out[qoff + d] = d_bf(acc[m]);
  }
}

__global__ void k_cfg_euler_update_bf16(const uint16_t* pred_null, uint16_t* y,
                                        int dim, float dt, float cfg_scale) {
  const int i = threadIdx.x;
  if (i >= dim) return;
  const float pred = d_bf_f(pred_null[i]);
  const float nullp = d_bf_f(pred_null[dim + i]);
  const float d = d_bf_f(d_bf(pred - nullp));
  const float dcfg = d_bf_f(d_bf(d * cfg_scale));
  const float fn = d_bf_f(d_bf(pred + dcfg));
  const float prod = d_bf_f(d_bf(fn * dt));
  y[i] = d_bf(d_bf_f(y[i]) + prod);
}

// --------------------------------------------------------------- decoder

__global__ void k_upsample4_linear_f32(const uint16_t* x, float* out,
                                       int in_tokens, int channels) {
  const long long total = (long long)in_tokens * 4 * channels;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       idx < total; idx += gridDim.x * (long long)blockDim.x) {
    const int c = (int)(idx % channels);
    const long long j = idx / channels;
    float real = ((float)j + 0.5f) * 0.25f - 0.5f;
    const float maxpos = (float)(in_tokens - 1);
    if (real < 0.0f) real = 0.0f;
    if (real > maxpos) real = maxpos;
    int l = (int)floorf(real);
    int r = (l + 1 < in_tokens) ? (l + 1) : (in_tokens - 1);
    if (l >= in_tokens) l = in_tokens - 1;
    const float lam = real - (float)l;
    const float x0 = d_bf_f(x[(size_t)l * channels + c]);
    const float x1 = d_bf_f(x[(size_t)r * channels + c]);
    out[idx] = __fadd_rn(__fmul_rn(1.0f - lam, x0), __fmul_rn(lam, x1));
  }
}

// head_out [frames, 3530] -> complex spectrum [frames][1765].
__global__ void k_head_spectrum(const uint16_t* head_out, cufftComplex* spec,
                                int frames) {
  const long long total = (long long)frames * 1765;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       idx < total; idx += gridDim.x * (long long)blockDim.x) {
    const int frame = (int)(idx / 1765);
    const int bin = (int)(idx % 1765);
    const uint16_t* row = head_out + (size_t)frame * 3530;
    float mag = expf(d_bf_f(row[bin]));
    if (mag > 100.0f) mag = 100.0f;
    const float p = d_bf_f(row[1765 + bin]);
    const float co = d_bf_f(d_bf(cosf(p)));
    const float si = d_bf_f(d_bf(sinf(p)));
    spec[idx].x = __fmul_rn(mag, co);
    spec[idx].y = __fmul_rn(mag, si);
  }
}

// Fold cuFFT C2R output [frames][3528] with the BF16 Hann window, normalize
// by the squared-window envelope, slice pad..: out_len = frames*hop.
__global__ void k_istft_fold(const float* ifft, const uint16_t* window_bf16,
                             int frames, float* out) {
  constexpr int kWin = 3528;
  constexpr int kHop = 882;
  constexpr int kPad = 1323;
  const long long out_len = (long long)frames * kHop;
  const float invn = 1.0f / (float)kWin;
  for (long long o = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       o < out_len; o += gridDim.x * (long long)blockDim.x) {
    const long long i = o + kPad;
    long long t0 = (i - (kWin - 1) + kHop - 1) / kHop;
    if (t0 < 0) t0 = 0;
    long long t1 = i / kHop;
    if (t1 >= frames) t1 = frames - 1;
    float y = 0.0f;
    float env = 0.0f;
    for (long long t = t0; t <= t1; ++t) {
      const long long s = i - t * kHop;
      if (s < 0 || s >= kWin) continue;
      const float w = d_bf_f(window_bf16[s]);
      float v = __fmul_rn(ifft[t * kWin + s], invn);
      y += __fmul_rn(v, w);
      env += __fmul_rn(w, w);
    }
    out[o] = env > 0.0f ? (y / env) : 0.0f;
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
               uint16_t* C, int M, int K, int N) {
  if (!ensure_handle()) return false;
  const float alpha = 1.0f, beta = 0.0f;
  if (bias) {
    if (!ensure_scratch((size_t)M * N)) return false;
    cublasStatus_t st = cublasGemmEx(
        g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K, &beta, g_scratch, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (!check_cublas(st, "cublasGemmEx bf16")) return false;
    const long long n = (long long)M * N;
    k_convert_bias_bf16<<<grid_for(n, 256), 256>>>(g_scratch, bias, C, n, N);
    return check_launch("k_convert_bias_bf16");
  }
  cublasStatus_t st = cublasGemmEx(
      g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_16BF, K,
      A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return check_cublas(st, "cublasGemmEx bf16 nobias");
}

bool rmsnorm_bf16_qwen2(const uint16_t* x, const uint16_t* w, uint16_t* out,
                        int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_bf16<0><<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_bf16_qwen2");
}

bool rmsnorm_bf16_single(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_bf16<1><<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_bf16_single");
}

bool rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_f32_to_bf16<<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_f32_to_bf16");
}

bool rmsnorm_f32_to_f32(const float* x, const uint16_t* w, float* out,
                        int rows, int dim, float eps) {
  if (rows <= 0) return true;
  k_rmsnorm_f32_to_f32<<<rows, 128>>>(x, w, out, dim, eps);
  return check_launch("k_rmsnorm_f32_to_f32");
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

bool gelu_tanh_bf16(const uint16_t* x, uint16_t* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_gelu_tanh_bf16<<<grid_for(nn, 256), 256>>>(x, out, nn);
  return check_launch("k_gelu_tanh_bf16");
}

bool embedding_gather_bf16(const uint16_t* table, const int32_t* ids_dev,
                           uint16_t* out, int n, int dim) {
  if (n <= 0) return true;
  const long long total = (long long)n * dim;
  k_embedding_bf16<<<grid_for(total, 256), 256>>>(table, ids_dev, out, total,
                                                  dim);
  return check_launch("k_embedding_bf16");
}

bool cast_bf16_to_f32(const uint16_t* x, float* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_cast_bf16_to_f32<<<grid_for(nn, 256), 256>>>(x, out, nn);
  return check_launch("k_cast_bf16_to_f32");
}

bool cast_f32_to_bf16(const float* x, uint16_t* out, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_cast_f32_to_bf16<<<grid_for(nn, 256), 256>>>(x, out, nn);
  return check_launch("k_cast_f32_to_bf16");
}

bool add_f32_bf16_inplace(float* a, const uint16_t* b, size_t n) {
  if (!n) return true;
  const long long nn = (long long)n;
  k_add_f32_bf16_inplace<<<grid_for(nn, 256), 256>>>(a, b, nn);
  return check_launch("k_add_f32_bf16_inplace");
}

bool rope_llm_bf16_inplace(uint16_t* x, int tokens, int heads, int head_dim,
                           int pos_start, float theta) {
  if (tokens <= 0) return true;
  dim3 grid(heads, tokens);
  k_rope_llm_bf16<<<grid, head_dim / 2>>>(x, tokens, heads, head_dim, pos_start,
                                          theta);
  return check_launch("k_rope_llm_bf16");
}

bool rope_decoder_f32_to_bf16(uint16_t* x, int tokens, int heads, int head_dim,
                              int pos_start, float theta) {
  if (tokens <= 0) return true;
  dim3 grid(heads, tokens);
  k_rope_decoder_f32_to_bf16<<<grid, head_dim / 2>>>(
      x, tokens, heads, head_dim, pos_start, theta);
  return check_launch("k_rope_decoder_f32_to_bf16");
}

bool rope_dit_bf16_inplace(uint16_t* x, const uint16_t* inv_freq, int batch,
                           int tokens, int heads, int head_dim, int pos_start) {
  if (tokens <= 0 || batch <= 0) return true;
  const int pairs = heads * (head_dim / 2);
  const int block = pairs <= 1024 ? ((pairs + 31) / 32) * 32 : 1024;
  dim3 grid(1, tokens, batch);
  k_rope_dit_bf16<<<grid, block>>>(x, inv_freq, tokens, heads, head_dim,
                                   pos_start);
  return check_launch("k_rope_dit_bf16");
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

bool attention_llm_bf16(const uint16_t* q, const uint16_t* k_cache,
                        const uint16_t* v_cache, uint16_t* out, int tokens,
                        int q_heads, int kv_heads, int head_dim, int past,
                        float scale) {
  if (tokens <= 0) return true;
  const int kv_len = past + tokens;
  const size_t smem = (size_t)kv_len * sizeof(float);
  k_attention_llm_bf16<<<tokens * q_heads, 32, smem>>>(
      q, k_cache, v_cache, out, tokens, q_heads, kv_heads, head_dim, past,
      scale);
  return check_launch("k_attention_llm_bf16");
}

bool attention_decoder_sliding_bf16(const uint16_t* q, const uint16_t* k,
                                    const uint16_t* v, uint16_t* out,
                                    int tokens, int q_heads, int kv_heads,
                                    int head_dim, float scale, int window) {
  if (tokens <= 0) return true;
  const int smem_count = window < tokens ? window : tokens;
  const size_t smem = (size_t)(smem_count > 0 ? smem_count : 1) * sizeof(float);
  k_attention_decoder_sliding_bf16<<<tokens * q_heads, 32, smem>>>(
      q, k, v, out, tokens, q_heads, kv_heads, head_dim, scale, window);
  return check_launch("k_attention_decoder_sliding_bf16");
}

bool attention_dit_bf16(const uint16_t* q, const uint16_t* k,
                        const uint16_t* v, uint16_t* out, int batch,
                        int tokens, int heads, int head_dim, float scale) {
  if (tokens <= 0 || batch <= 0) return true;
  const size_t smem = (size_t)tokens * sizeof(float);
  k_attention_dit_bf16<<<batch * tokens * heads, 32, smem>>>(
      q, k, v, out, batch, tokens, heads, head_dim, scale);
  return check_launch("k_attention_dit_bf16");
}

bool cfg_euler_update_bf16(const uint16_t* pred_null, uint16_t* y, int dim,
                           float dt, float cfg_scale) {
  k_cfg_euler_update_bf16<<<1, (dim + 31) / 32 * 32>>>(pred_null, y, dim, dt,
                                                      cfg_scale);
  return check_launch("k_cfg_euler_update_bf16");
}

bool upsample4_linear_f32(const uint16_t* x, float* out, int in_tokens,
                          int channels) {
  if (in_tokens <= 0 || channels <= 0) return true;
  const long long total = (long long)in_tokens * 4 * channels;
  k_upsample4_linear_f32<<<grid_for(total, 256), 256>>>(x, out, in_tokens,
                                                        channels);
  return check_launch("k_upsample4_linear_f32");
}

bool head_istft_f32(const uint16_t* head_out, const uint16_t* window_bf16,
                    int frames, int window_len, float* out_waveform) {
  constexpr int kWin = 3528;
  constexpr int kHop = 882;
  if (frames <= 0) return true;
  if (window_len != kWin) {
    g_last_error = "head_istft_f32: unexpected window length";
    return false;
  }
  cufftComplex* spec = nullptr;
  float* ifft = nullptr;
  if (!check(cudaMalloc(&spec, (size_t)frames * 1765 * sizeof(cufftComplex)),
             "cudaMalloc istft spec"))
    return false;
  if (!check(cudaMalloc(&ifft, (size_t)frames * kWin * sizeof(float)),
             "cudaMalloc istft ifft")) {
    cudaFree(spec);
    return false;
  }
  const long long ns = (long long)frames * 1765;
  k_head_spectrum<<<grid_for(ns, 256), 256>>>(head_out, spec, frames);
  if (!check_launch("k_head_spectrum")) {
    cudaFree(spec);
    cudaFree(ifft);
    return false;
  }
  cufftHandle plan = 0;
  int n[1] = {kWin};
  int inembed[1] = {1765};
  int onembed[1] = {kWin};
  cufftResult cr = cufftPlanMany(&plan, 1, n, inembed, 1, 1765, onembed, 1,
                                 kWin, CUFFT_C2R, frames);
  if (!check_cufft(cr, "cufftPlanMany C2R")) {
    cudaFree(spec);
    cudaFree(ifft);
    return false;
  }
  cr = cufftExecC2R(plan, spec, ifft);
  if (!check_cufft(cr, "cufftExecC2R")) {
    cufftDestroy(plan);
    cudaFree(spec);
    cudaFree(ifft);
    return false;
  }
  const long long out_len = (long long)frames * kHop;
  k_istft_fold<<<grid_for(out_len, 256), 256>>>(ifft, window_bf16, frames,
                                                out_waveform);
  const bool ok = check_launch("k_istft_fold");
  cufftDestroy(plan);
  cudaFree(spec);
  cudaFree(ifft);
  return ok;
}

}  // namespace sonicboom::mingtts::cuda
