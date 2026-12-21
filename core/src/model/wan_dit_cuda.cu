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

// Wan2.2 DiT kernels (nvcc, C++20). The host orchestration lives in
// wan_dit_cuda.cpp; this TU only launches kernels and wraps the CUDA API so
// that no C++23 header reaches nvcc. Every kernel is fixed-order (no atomics,
// no cross-block reduction): output bits depend only on the input bits.

#include "wan_dit_kernels.h"

#include "../nn/cuda_resident.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdlib>
#include <cstring>

namespace sonicboom::wan::cuda_dit {
namespace {

constexpr int kThreads = 256;
constexpr float kGeluCoeff = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluCubic = 0.044715f;

// Sum a per-thread double across the 256-thread block in fixed order. `s`
// must have 8 doubles of shared memory; every thread calls this in lockstep.
__device__ __forceinline__ double block_sum_d(double v, double* s) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0) s[warp] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    double total = 0.0;
    for (int i = 0; i < 8; ++i) total += s[i];
    s[0] = total;
  }
  __syncthreads();
  const double r = s[0];
  __syncthreads();
  return r;
}

// y[r][i] = rms_norm(x[r])[i] * w[i] (full-dim weight), one block per row.
__global__ void rms_norm_kernel(const float* __restrict__ x,
                                const float* __restrict__ w, float eps,
                                float* __restrict__ y, int dim) {
  __shared__ double s[8];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = x + (long)r * dim;
  float* dst = y + (long)r * dim;
  double ss = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) ss += (double)row[i] * row[i];
  ss = block_sum_d(ss, s);
  const float inv =
      (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
  for (int i = tid; i < dim; i += blockDim.x) dst[i] = row[i] * inv * w[i];
}

// Fused full-dim RMSNorm + interleaved 3D RoPE on one token row. Each head's
// head_dim floats are head_dim/2 complex pairs (consecutive dims) rotated in
// double precision, matching the reference's complex128 multiply.
__global__ void rms_norm_rope_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     const float* __restrict__ rcos,
                                     const float* __restrict__ rsin, float eps,
                                     float* __restrict__ y, int heads,
                                     int hd, long period) {
  __shared__ double s[8];
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int dim = heads * hd;
  const int half = hd >> 1;
  const float* row = x + (long)tok * dim;
  float* dst = y + (long)tok * dim;
  double ss = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) ss += (double)row[i] * row[i];
  ss = block_sum_d(ss, s);
  const float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
  const long rtok = period > 0 ? (long)tok % period : (long)tok;
  const float* rc = rcos + rtok * half;
  const float* rs = rsin + rtok * half;
  const int pairs = heads * half;
  for (int idx = tid; idx < pairs; idx += blockDim.x) {
    const int head = idx / half;
    const int j = idx - head * half;
    const int base = head * hd + 2 * j;
    const float n0 = row[base] * inv * w[base];
    const float n1 = row[base + 1] * inv * w[base + 1];
    const double c = (double)rc[j];
    const double sn = (double)rs[j];
    dst[base] = (float)((double)n0 * c - (double)n1 * sn);
    dst[base + 1] = (float)((double)n0 * sn + (double)n1 * c);
  }
}

// Non-affine LayerNorm * (1 + scale_g) + shift_g. shift/scale are [groups,
// dim]; rows < split use group 0, the rest group 1 when groups == 2.
__global__ void ln_modulate_kernel(const float* __restrict__ x,
                                   const float* __restrict__ shift,
                                   const float* __restrict__ scale, float eps,
                                   float* __restrict__ y, int dim, int groups,
                                   long split, long period) {
  __shared__ double s[8];
  const long r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = x + r * dim;
  float* dst = y + r * dim;
  double sum = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) sum += (double)row[i];
  const double mean = block_sum_d(sum, s) / (double)dim;
  double var = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) {
    const double d = (double)row[i] - mean;
    var += d * d;
  }
  var = block_sum_d(var, s) / (double)dim;
  const double inv = 1.0 / sqrt(var + (double)eps);
  const long rr = period > 0 ? r % period : r;
  const long grp = (rr < split) ? 0 : (groups > 1 ? 1 : 0);
  const float* sh = shift + grp * dim;
  const float* sc = scale + grp * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float n = (float)(((double)row[i] - mean) * inv);
    dst[i] = n * (1.0f + sc[i]) + sh[i];
  }
}

// Affine LayerNorm: y = ((x - mean) * inv) * w + b.
__global__ void ln_affine_kernel(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b, float eps,
                                 float* __restrict__ y, int dim) {
  __shared__ double s[8];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = x + (long)r * dim;
  float* dst = y + (long)r * dim;
  double sum = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) sum += (double)row[i];
  const double mean = block_sum_d(sum, s) / (double)dim;
  double var = 0.0;
  for (int i = tid; i < dim; i += blockDim.x) {
    const double d = (double)row[i] - mean;
    var += d * d;
  }
  var = block_sum_d(var, s) / (double)dim;
  const double inv = 1.0 / sqrt(var + (double)eps);
  for (int i = tid; i < dim; i += blockDim.x) {
    const double v = ((double)row[i] - mean) * inv * (double)w[i] + (double)b[i];
    dst[i] = (float)v;
  }
}

// Non-causal attention over q_rows queries and kv_rows keys, same tiled
// online-softmax schedule as the MOSS DiT kernel. One block per (64-query
// tile, head): 8 warps, each owning 8 queries; within a key tile each lane
// owns one key and computes its full dot product, scores are exchanged through
// shared memory for the PV accumulation where each lane owns head_dim/32
// output slots.
constexpr int WAN_BK = 32;
constexpr int WAN_WQ = 8;
constexpr int WAN_TQ = 64;

template <int ACC>
__global__ void sdpa_kernel(const float* __restrict__ q,
                            const float* __restrict__ k,
                            const float* __restrict__ v, long q_rows,
                            long kv_rows, int n_heads, int head_dim,
                            float scale, float* __restrict__ out) {
  const long batch_idx = blockIdx.z;
  q += batch_idx * q_rows * n_heads * head_dim;
  k += batch_idx * kv_rows * n_heads * head_dim;
  v += batch_idx * kv_rows * n_heads * head_dim;
  out += batch_idx * q_rows * n_heads * head_dim;
  extern __shared__ float s_sh[];
  float* sK = s_sh;                              // [head_dim][WAN_BK + 1]
  float* sV = sK + head_dim * (WAN_BK + 1);      // [WAN_BK][head_dim]
  float* sP = sV + WAN_BK * head_dim;            // [8][WAN_BK]
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.y;
  const long q0 = (long)blockIdx.x * WAN_TQ;

  long qidx[WAN_WQ];
  float m[WAN_WQ], l[WAN_WQ];
  float acc[WAN_WQ][ACC];
  #pragma unroll
  for (int i = 0; i < WAN_WQ; ++i) {
    qidx[i] = q0 + warp * WAN_WQ + i;
    m[i] = -1e30f;
    l[i] = 0.0f;
    #pragma unroll
    for (int d = 0; d < ACC; ++d) acc[i][d] = 0.0f;
  }
  float* pbuf = sP + warp * WAN_BK;

  for (long j0 = 0; j0 < kv_rows; j0 += WAN_BK) {
    for (int idx = threadIdx.x; idx < WAN_BK * head_dim;
         idx += blockDim.x) {
      const int jj = idx / head_dim;
      const int d = idx - jj * head_dim;
      const long j = j0 + jj;
      float kv = 0.0f, vv = 0.0f;
      if (j < kv_rows) {
        const long src = (j * n_heads + h) * head_dim + d;
        kv = k[src];
        vv = v[src];
      }
      sK[d * (WAN_BK + 1) + jj] = kv;
      sV[idx] = vv;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < WAN_WQ; ++i) {
      if (qidx[i] >= q_rows) continue;
      const float* qrow = q + (qidx[i] * n_heads + h) * head_dim;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      int d = 0;
      for (; d + 3 < head_dim; d += 4) {
        a0 += qrow[d] * sK[(d + 0) * (WAN_BK + 1) + lane];
        a1 += qrow[d + 1] * sK[(d + 1) * (WAN_BK + 1) + lane];
        a2 += qrow[d + 2] * sK[(d + 2) * (WAN_BK + 1) + lane];
        a3 += qrow[d + 3] * sK[(d + 3) * (WAN_BK + 1) + lane];
      }
      for (; d < head_dim; ++d)
        a0 += qrow[d] * sK[d * (WAN_BK + 1) + lane];
      float s = (a0 + a1) + (a2 + a3);
      s = (j0 + lane < kv_rows) ? s * scale : -1e30f;

      float tile_max = s;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffffu, tile_max, o));
      tile_max = __shfl_sync(0xffffffffu, tile_max, 0);
      const float m_new = fmaxf(m[i], tile_max);
      const float rescale = expf(m[i] - m_new);
      float p = (tile_max == -1e30f) ? 0.0f : expf(s - m_new);
      float psum = p;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        psum += __shfl_down_sync(0xffffffffu, psum, o);
      psum = __shfl_sync(0xffffffffu, psum, 0);
      l[i] = l[i] * rescale + psum;
      m[i] = m_new;
      #pragma unroll
      for (int di = 0; di < ACC; ++di) acc[i][di] *= rescale;
      pbuf[lane] = p;
      __syncwarp();
      #pragma unroll
      for (int di = 0; di < ACC; ++di) {
        const int dd = lane + di * 32;
        float a = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < WAN_BK; ++jj)
          a += pbuf[jj] * sV[jj * head_dim + dd];
        acc[i][di] += a;
      }
      __syncwarp();
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < WAN_WQ; ++i) {
    if (qidx[i] >= q_rows) continue;
    float* orow = out + (qidx[i] * n_heads + h) * head_dim;
    const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
    #pragma unroll
    for (int di = 0; di < ACC; ++di) orow[lane + di * 32] = acc[i][di] * inv;
  }
}

// y = x + add * gate_g; gate is [groups, dim], rows < split use group 0.
__global__ void gated_add_kernel(const float* __restrict__ x,
                                 const float* __restrict__ add,
                                 const float* __restrict__ gate,
                                 float* __restrict__ y, int dim, long total,
                                 int groups, long split, long period) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long row = i / dim;
  const int c = (int)(i - row * dim);
  const long rr = period > 0 ? row % period : row;
  const long grp = (rr < split) ? 0 : (groups > 1 ? 1 : 0);
  y[i] = x[i] + add[i] * gate[grp * dim + c];
}

__global__ void add_kernel(const float* __restrict__ a,
                           const float* __restrict__ b, float* __restrict__ y,
                           long total) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  y[i] = a[i] + b[i];
}

__global__ void gelu_tanh_kernel(const float* __restrict__ x,
                                 float* __restrict__ y, long total) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float v = x[i];
  y[i] = 0.5f * v *
         (1.0f + tanhf(kGeluCoeff * (v + kGeluCubic * v * v * v)));
}

__global__ void bias_add_kernel(float* __restrict__ y,
                               const float* __restrict__ bias, int width,
                               long total) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = (int)(i % width);
  y[i] += bias[c];
}

__global__ void patchify_kernel(const float* __restrict__ hidden,
                                float* __restrict__ patches, int channels,
                                long f, long h, long w, int pt, int ph,
                                int pw, long out_stride) {
  const long kern = (long)channels * pt * ph * pw;
  const long hp = h / ph, wp = w / pw;
  const long tokens = f * hp * wp;
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * out_stride) return;
  const long tok = i / out_stride;
  const int col = (int)(i - tok * out_stride);
  if (col >= kern) {
    patches[i] = 0.0f;
    return;
  }
  const int qw = col % pw;
  int t = col / pw;
  const int qh = t % ph;
  t /= ph;
  const int qt = t % pt;
  const int c = t / pt;
  const long pwi = tok % wp;
  long t2 = tok / wp;
  const long phi = t2 % hp;
  const long fi = t2 / hp;
  (void)qt;
  const long src =
      ((long)c * f + fi) * h * w + (phi * ph + qh) * w + (pwi * pw + qw);
  patches[i] = hidden[src];
}

__global__ void unpatchify_kernel(const float* __restrict__ head,
                                  float* __restrict__ out, int out_dim,
                                  long f, long h, long w, int pt, int ph,
                                  int pw) {
  const long hp = h / ph, wp = w / pw;
  const long head_out = (long)out_dim * pt * ph * pw;
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)out_dim * f * h * w) return;
  const long wi = i % w;
  long t = i / w;
  const long hi = t % h;
  t /= h;
  const long fi = t % f;
  const int c = (int)(t / f);
  const long phi = hi / ph;
  const int qh = (int)(hi % ph);
  const long pwi = wi / pw;
  const int qw = (int)(wi % pw);
  const long tok = (fi * hp + phi) * wp + pwi;
  const long col = (long)(qh * pw + qw) * out_dim + c;
  out[i] = head[tok * head_out + col];
}

__global__ void unpatchify_range_kernel(const float* __restrict__ head,
                                        float* __restrict__ out, int out_dim,
                                        long f, long h, long w, int pt,
                                        int ph, int pw, long tok_start,
                                        long tok_count) {
  const long hp = h / ph, wp = w / pw;
  const long head_out = (long)out_dim * pt * ph * pw;
  const long total = tok_count * head_out;
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long loc = i / head_out;
  const long col = i - loc * head_out;
  const long qhw = col / out_dim;
  const int c = (int)(col - qhw * out_dim);
  const long qh = qhw / pw;
  const int qw = (int)(qhw - qh * pw);
  const long tok = tok_start + loc;
  const long pwi = tok % wp;
  long t = tok / wp;
  const long phi = t % hp;
  const long fi = t / hp;
  const long wi = pwi * pw + qw;
  const long hi = phi * ph + qh;
  const long dst = ((long)c * f + fi) * h * w + hi * w + wi;
  out[dst] = head[loc * head_out + col];
}

// Generic tiled C[M,N] = alpha * (A[M,K] @ B[N,K]^T) with A f32, B fp16.
// B is row-major [N,K] (LoRA down or up in its stored layout); C is row-major
// [M,N]. Block 64x64, 256 threads (16x16), each thread holds a 4x4 tile.
__global__ void lora_gemm_f32_f16_kernel(const float* __restrict__ A,
                                         const __half* __restrict__ B,
                                         float* __restrict__ C, int M, int N,
                                         int K, float alpha, int accumulate) {
  constexpr int BM = 64, BN = 64, BK = 16;
  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BN][BK + 1];
  const int tid = int(threadIdx.x);
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int row0 = int(blockIdx.y) * BM;
  const int col0 = int(blockIdx.x) * BN;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int idx = tid; idx < BM * BK; idx += 256) {
      const int m = idx / BK;
      const int k = idx % BK;
      const int gm = row0 + m;
      const int gk = k0 + k;
      sA[m][k] = (gm < M && gk < K)
                     ? A[(size_t(gm) * size_t(K)) + size_t(gk)]
                     : 0.0f;
    }
    for (int idx = tid; idx < BN * BK; idx += 256) {
      const int n = idx / BK;
      const int k = idx % BK;
      const int gn = col0 + n;
      const int gk = k0 + k;
      sB[n][k] = (gn < N && gk < K)
                     ? __half2float(B[(size_t(gn) * size_t(K)) + size_t(gk)])
                     : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] = fmaf(sA[ty + i * 16][kk], sB[tx + j * 16][kk], acc[i][j]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int gm = row0 + ty + i * 16;
    if (gm >= M) continue;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int gn = col0 + tx + j * 16;
      if (gn >= N) continue;
      float* dst = C + size_t(gm) * size_t(N) + size_t(gn);
      if (accumulate)
        *dst = fmaf(alpha, acc[i][j], *dst);
      else
        *dst = alpha * acc[i][j];
    }
  }
}

inline unsigned grid_for(long total, int threads = kThreads) {
  return (unsigned)((total + threads - 1) / threads);
}

}  // namespace

// --- entry points ----------------------------------------------------------

bool device_available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void* device_alloc(size_t bytes) {
  void* p = nullptr;
  return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
}
void device_free(void* p) {
  if (p != nullptr) cudaFree(p);
}
bool upload(void* dev, const void* host, size_t bytes) {
  return cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}
bool download(void* host, const void* dev, size_t bytes) {
  return cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}
bool copy_d2d(void* dst, const void* src, size_t bytes) {
  return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
}
bool upload_async(void* dev, const void* pinned_host, size_t bytes,
                  void* stream) {
  return cudaMemcpyAsync(dev, pinned_host, bytes, cudaMemcpyHostToDevice,
                         static_cast<cudaStream_t>(stream)) == cudaSuccess;
}
void* pinned_alloc(size_t bytes) {
  void* p = nullptr;
  return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p
                                                                      : nullptr;
}
void pinned_free(void* p) {
  if (p != nullptr) cudaFreeHost(p);
}
void* stream_create() {
  cudaStream_t s = nullptr;
  return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess
             ? static_cast<void*>(s)
             : nullptr;
}
void stream_destroy(void* stream) {
  if (stream != nullptr) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}
bool stream_sync(void* stream) {
  return cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess;
}
void* event_create() {
  cudaEvent_t e = nullptr;
  return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess
             ? static_cast<void*>(e)
             : nullptr;
}
void event_destroy(void* ev) {
  if (ev != nullptr) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
}
bool event_record(void* ev, void* stream) {
  return cudaEventRecord(static_cast<cudaEvent_t>(ev),
                         static_cast<cudaStream_t>(stream)) == cudaSuccess;
}
bool stream_wait_event(void* stream, void* ev) {
  return cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),
                             static_cast<cudaEvent_t>(ev), 0) == cudaSuccess;
}
bool event_sync(void* ev) {
  return cudaEventSynchronize(static_cast<cudaEvent_t>(ev)) == cudaSuccess;
}
bool device_sync() { return cudaDeviceSynchronize() == cudaSuccess; }
const char* last_error() {
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? "" : cudaGetErrorString(e);
}

bool rms_norm(const float* x, const float* w, float eps, float* y, int dim,
              long rows) {
  if (rows <= 0) return true;
  rms_norm_kernel<<<(unsigned)rows, kThreads>>>(x, w, eps, y, dim);
  return cudaGetLastError() == cudaSuccess;
}

bool rms_norm_rope(const float* x, const float* w, const float* rcos,
                   const float* rsin, float eps, float* y, int heads,
                   int head_dim, long tokens, long period) {
  if (tokens <= 0) return true;
  if (head_dim % 2 != 0 || heads <= 0) return false;
  rms_norm_rope_kernel<<<(unsigned)tokens, kThreads>>>(x, w, rcos, rsin, eps,
                                                       y, heads, head_dim,
                                                       period);
  return cudaGetLastError() == cudaSuccess;
}

bool ln_modulate(const float* x, const float* shift, const float* scale,
                 float eps, float* y, int dim, long rows, int groups,
                 long split, long period) {
  if (rows <= 0) return true;
  ln_modulate_kernel<<<(unsigned)rows, kThreads>>>(x, shift, scale, eps, y,
                                                   dim, groups, split, period);
  return cudaGetLastError() == cudaSuccess;
}

bool ln_affine(const float* x, const float* w, const float* b, float eps,
               float* y, int dim, long rows) {
  if (rows <= 0) return true;
  ln_affine_kernel<<<(unsigned)rows, kThreads>>>(x, w, b, eps, y, dim);
  return cudaGetLastError() == cudaSuccess;
}

// SONICBOOM_WAN_ATTN selects the non-causal attention kernel: "fattn"
// (default) routes head_dim 128 through the tensor-core boom_fattn_full
// kernel; "own" keeps the scalar reference kernel.
bool attn_use_fattn() {
  const char* env = std::getenv("SONICBOOM_WAN_ATTN");
  return env == nullptr || std::strcmp(env, "own") != 0;
}

bool sdpa(const float* q, const float* k, const float* v, long q_rows,
          long kv_rows, int heads, int head_dim, float scale, float* out,
          int batch) {
  if (q_rows <= 0) return true;
  if (head_dim % 32 != 0 || head_dim > 32 * 8 || kv_rows <= 0) return false;
  if (heads <= 0 || batch <= 0) return false;
  if (head_dim == 128 && attn_use_fattn()) {
    return sonicboom::nn::cuda::boom_fattn_full_f32_dev(
        q, k, v, q_rows, kv_rows, heads, head_dim, scale, out, batch);
  }
  const int acc = head_dim / 32;
  const unsigned smem = unsigned(head_dim * (WAN_BK + 1) + WAN_BK * head_dim +
                                 WAN_WQ * WAN_BK) * 4u;
  const dim3 grid(unsigned((q_rows + WAN_TQ - 1) / WAN_TQ), unsigned(heads),
                  unsigned(batch));
  switch (acc) {
    case 1: sdpa_kernel<1><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 2: sdpa_kernel<2><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 3: sdpa_kernel<3><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 4: sdpa_kernel<4><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 5: sdpa_kernel<5><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 6: sdpa_kernel<6><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    case 7: sdpa_kernel<7><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
    default: sdpa_kernel<8><<<grid, 256, smem>>>(q, k, v, q_rows, kv_rows, heads, head_dim, scale, out); break;
  }
  return cudaGetLastError() == cudaSuccess;
}

bool gated_add(const float* x, const float* add, const float* gate, float* y,
               int dim, long rows, int groups, long split, long period) {
  const long total = rows * (long)dim;
  if (total <= 0) return true;
  gated_add_kernel<<<grid_for(total), kThreads>>>(x, add, gate, y, dim, total,
                                                  groups, split, period);
  return cudaGetLastError() == cudaSuccess;
}

bool add(const float* a, const float* b, float* y, long total) {
  if (total <= 0) return true;
  add_kernel<<<grid_for(total), kThreads>>>(a, b, y, total);
  return cudaGetLastError() == cudaSuccess;
}

bool gelu_tanh(const float* x, float* y, long total) {
  if (total <= 0) return true;
  gelu_tanh_kernel<<<grid_for(total), kThreads>>>(x, y, total);
  return cudaGetLastError() == cudaSuccess;
}

bool bias_add(float* y, const float* bias, int width, long rows) {
  const long total = rows * (long)width;
  if (total <= 0) return true;
  if (width <= 0) return false;
  bias_add_kernel<<<grid_for(total), kThreads>>>(y, bias, width, total);
  return cudaGetLastError() == cudaSuccess;
}

bool patchify_strided(const float* hidden, float* patches, int channels,
                      long f, long h, long w, int pt, int ph, int pw,
                      long out_stride) {
  if (channels <= 0 || f <= 0 || h <= 0 || w <= 0 || pt <= 0 || ph <= 0 ||
      pw <= 0 || out_stride < (long)channels * pt * ph * pw)
    return false;
  if (h % ph != 0 || w % pw != 0) return false;
  const long tokens = f * (h / ph) * (w / pw);
  patchify_kernel<<<grid_for(tokens * out_stride), kThreads>>>(
      hidden, patches, channels, f, h, w, pt, ph, pw, out_stride);
  return cudaGetLastError() == cudaSuccess;
}

bool patchify(const float* hidden, float* patches, int channels, long f,
              long h, long w, int pt, int ph, int pw) {
  if (channels <= 0 || pt <= 0 || ph <= 0 || pw <= 0) return false;
  return patchify_strided(hidden, patches, channels, f, h, w, pt, ph, pw,
                          (long)channels * pt * ph * pw);
}

bool unpatchify(const float* head, float* out, int out_dim, long f, long h,
                long w, int pt, int ph, int pw) {
  if (out_dim <= 0 || f <= 0 || h <= 0 || w <= 0 || pt <= 0 || ph <= 0 ||
      pw <= 0)
    return false;
  if (h % ph != 0 || w % pw != 0) return false;
  const long total = (long)out_dim * f * h * w;
  unpatchify_kernel<<<grid_for(total), kThreads>>>(head, out, out_dim, f, h,
                                                   w, pt, ph, pw);
  return cudaGetLastError() == cudaSuccess;
}

bool unpatchify_range(const float* head, float* out, int out_dim, long f,
                      long h, long w, int pt, int ph, int pw, long tok_start,
                      long tok_count) {
  if (out_dim <= 0 || f <= 0 || h <= 0 || w <= 0 || pt <= 0 || ph <= 0 ||
      pw <= 0 || tok_start < 0 || tok_count < 0)
    return false;
  const long tokens = f * (h / ph) * (w / pw);
  if (tok_start + tok_count > tokens) return false;
  if (h % ph != 0 || w % pw != 0) return false;
  if (tok_count == 0) return true;
  const long total = tok_count * (long)pt * ph * pw * out_dim;
  unpatchify_range_kernel<<<grid_for(total), kThreads>>>(
      head, out, out_dim, f, h, w, pt, ph, pw, tok_start, tok_count);
  return cudaGetLastError() == cudaSuccess;
}

bool lora_down_f16(const float* x, const uint16_t* down_f16, float* t,
                   long rows, int cols, int rank) {
  if (rows < 0 || cols <= 0 || rank <= 0) return false;
  if (rows == 0) return true;
  if (rows > long(INT_MAX) || !x || !down_f16 || !t) return false;
  const dim3 grid(unsigned((rank + 63) / 64), unsigned((rows + 63) / 64));
  lora_gemm_f32_f16_kernel<<<grid, 256>>>(
      x, reinterpret_cast<const __half*>(down_f16), t, int(rows), rank, cols,
      1.0f, 0);
  return cudaGetLastError() == cudaSuccess;
}

bool lora_up_add_f16(const float* t, const uint16_t* up_f16, float* y,
                     long rows, int out_rows, int rank, float scale) {
  if (rows < 0 || out_rows <= 0 || rank <= 0) return false;
  if (rows == 0) return true;
  if (rows > long(INT_MAX) || !t || !up_f16 || !y) return false;
  const dim3 grid(unsigned((out_rows + 63) / 64),
                  unsigned((rows + 63) / 64));
  lora_gemm_f32_f16_kernel<<<grid, 256>>>(
      t, reinterpret_cast<const __half*>(up_f16), y, int(rows), out_rows, rank,
      scale, 1);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace sonicboom::wan::cuda_dit
