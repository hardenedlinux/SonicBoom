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

// Native MMAudio Foley backend — CUDA kernels and stage orchestration.
// Token-major activations [T, C] throughout. All stages use cuBLAS SGEMM
// (deterministic fixed shapes) and explicit sequential reductions; no atomics
// and no non-deterministic reductions.

#include "mmaudio_kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::mm {

namespace {

constexpr int kHidden = 896;
constexpr int kHeads = 14;
constexpr int kHeadDim = 64;
constexpr int kTextSeq = 77;

#define CUDA_TRY(x)                                                       \
  do {                                                                    \
    cudaError_t _e = (x);                                                 \
    if (_e != cudaSuccess) {                                              \
      throw std::runtime_error(std::string("cuda: ") +                    \
                               cudaGetErrorString(_e));                   \
    }                                                                     \
  } while (0)

#define CUBLAS_TRY(x)                                                     \
  do {                                                                    \
    cublasStatus_t _s = (x);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                    \
      throw std::runtime_error("cublas failure");                         \
    }                                                                     \
  } while (0)

struct Block {
  float* p = nullptr;
  size_t cap = 0;
  bool used = false;
};

struct Buf {
  GpuEngineImpl* e = nullptr;
  int idx = -1;
  float* p = nullptr;
  size_t n = 0;
  Buf() = default;
  Buf(Buf&& o) noexcept : e(o.e), idx(o.idx), p(o.p), n(o.n) {
    o.e = nullptr;
    o.idx = -1;
    o.p = nullptr;
    o.n = 0;
  }
  Buf& operator=(Buf&& o) noexcept {
    if (this != &o) {
      release();
      e = o.e;
      idx = o.idx;
      p = o.p;
      n = o.n;
      o.e = nullptr;
      o.idx = -1;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  ~Buf() { release(); }
  void release();
};

}  // namespace

struct GpuEngineImpl {
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  std::unordered_map<std::string, float*> weights;
  size_t weight_bytes = 0;
  std::vector<Block> blocks;
  size_t block_bytes = 0;
  size_t resident = 0;
  size_t peak_resident = 0;

  // MMAudio prepared conditioning
  bool mm_prepared = false;
  int latent_len = 0;
  int clip_len = 0;
  int sync_len = 0;
  std::vector<Buf> cond;  // cond[0]=cond, cond[1]=empty: six buffers each

  void note_resident() {
    if (resident > peak_resident) peak_resident = resident;
  }

  Buf alloc(size_t n) {
    Buf b;
    b.e = this;
    b.n = n;
    if (n == 0) return b;
    int best = -1;
    size_t best_cap = SIZE_MAX;
    for (int i = 0; i < (int)blocks.size(); ++i) {
      if (!blocks[i].used && blocks[i].cap >= n && blocks[i].cap < best_cap) {
        best = i;
        best_cap = blocks[i].cap;
      }
    }
    if (best < 0) {
      float* p = nullptr;
      size_t cap = std::max<size_t>(n, 64);
      CUDA_TRY(cudaMalloc(&p, cap * sizeof(float)));
      blocks.push_back(Block{p, cap, true});
      best = (int)blocks.size() - 1;
      block_bytes += cap * sizeof(float);
      resident += cap * sizeof(float);
      note_resident();
    } else {
      blocks[best].used = true;
    }
    b.idx = best;
    b.p = blocks[best].p;
    return b;
  }

  void release(int idx, size_t) {
    if (idx >= 0 && idx < (int)blocks.size()) blocks[idx].used = false;
  }

  float* W(const std::string& name) const {
    auto it = weights.find(name);
    if (it == weights.end()) {
      throw std::runtime_error("missing weight: " + name);
    }
    return it->second;
  }
  float* W(const char* name) const { return W(std::string(name)); }

  void clear_weights() {
    for (auto& kv : weights) cudaFree(kv.second);
    weights.clear();
    resident -= weight_bytes;
    weight_bytes = 0;
  }

  void release_cond() {
    cond.clear();
    mm_prepared = false;
  }

  void clear_all() {
    release_cond();
    clear_weights();
    for (auto& b : blocks) cudaFree(b.p);
    blocks.clear();
    resident -= block_bytes;
    block_bytes = 0;
  }
};

void Buf::release() {
  if (e && idx >= 0) {
    e->release(idx, n);
    e = nullptr;
    idx = -1;
    p = nullptr;
    n = 0;
  }
}

namespace {

// ---------------------------------------------------------------------------
// Basic kernels
// ---------------------------------------------------------------------------

__global__ void k_add_bias(float* y, const float* b, int L, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= L * N) return;
  y[idx] += b[idx % N];
}

__global__ void k_add_inplace(float* y, const float* x, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] += x[idx];
}

__global__ void k_add_out(float* out, const float* a, const float* b, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void k_scale(float* y, float a, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] *= a;
}

__global__ void k_clamp(float* x, int n, float lo, float hi) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = fminf(hi, fmaxf(lo, x[idx]));
}

__global__ void k_axpby(float* out, const float* a, const float* b, float alpha,
                        float beta, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = alpha * a[idx] + beta * b[idx];
}

__global__ void k_mp_sum(float* out, const float* a, const float* h, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = (0.7f * a[idx] + 0.3f * h[idx]) / 0.761577310586f;
}

// mode: 0 silu, 1 selu, 2 quick_gelu, 3 gelu erf, 4 mp_silu
__global__ void k_act(float* x, int n, int mode) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = x[idx];
  if (mode == 0) {
    x[idx] = v / (1.0f + expf(-v));
  } else if (mode == 1) {
    const float alpha = 1.6732632423543772f;
    const float scale = 1.0507009873554805f;
    x[idx] = v > 0.0f ? scale * v : scale * alpha * (expf(v) - 1.0f);
  } else if (mode == 2) {
    x[idx] = v / (1.0f + expf(-1.702f * v));
  } else if (mode == 3) {
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  } else {
    x[idx] = (v / (1.0f + expf(-v))) / 0.596f;
  }
}

__global__ void k_silu_mul_out(float* out, const float* a, const float* b,
                               int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = a[idx];
  out[idx] = (v / (1.0f + expf(-v))) * b[idx];
}

__global__ void k_l2norm_rows(float* x, int rows, int cols, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  float* row = x + (size_t)r * cols;
  __shared__ float s[256];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float v = row[i];
    sum += v * v;
  }
  s[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  float inv = rsqrtf(s[0] + eps * eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
}

__global__ void k_layernorm(const float* x, const float* w, const float* b,
                            int rows, int dim, float eps, int affine,
                            float* y) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * dim;
  float* yr = y + (size_t)r * dim;
  __shared__ float s[256];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
  s[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  float mean = s[0] / (float)dim;
  __syncthreads();
  float var = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float d = xr[i] - mean;
    var += d * d;
  }
  s[threadIdx.x] = var;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  float inv = rsqrtf(s[0] / (float)dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (xr[i] - mean) * inv;
    if (affine) v = v * w[i] + b[i];
    yr[i] = v;
  }
}

// VAE channel normalization over C at each token: norm = eps + ||x||*sqrt(1/C)
__global__ void k_vae_channel_norm(const float* x, int T, int C, float* y) {
  int t = blockIdx.x;
  if (t >= T) return;
  const float* xr = x + (size_t)t * C;
  float* yr = y + (size_t)t * C;
  __shared__ float s[256];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float v = xr[i];
    sum += v * v;
  }
  s[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  float norm = 1e-4f + sqrtf(s[0]) * rsqrtf((float)C);
  for (int i = threadIdx.x; i < C; i += blockDim.x) yr[i] = xr[i] / norm;
}

__global__ void k_modulate(const float* x, const float* shift,
                           const float* scale, int T, int D, float* y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * D) return;
  int d = idx % D;
  y[idx] = x[idx] * (1.0f + scale[d]) + shift[d];
}

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

void gemm_nt(GpuEngineImpl& E, float* Y, const float* X, const float* Wm,
             int L, int K, int N, float alpha = 1.0f, float beta = 0.0f) {
  if (L == 0 || K == 0 || N == 0) return;
  CUBLAS_TRY(cublasSgemm(E.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, L, K, &alpha,
                         Wm, K, X, K, &beta, Y, N));
}

void gemm_nn(GpuEngineImpl& E, float* C, const float* A, const float* B,
             int M, int K, int N, float alpha = 1.0f, float beta = 0.0f) {
  if (M == 0 || K == 0 || N == 0) return;
  CUBLAS_TRY(cublasSgemm(E.cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                         B, N, A, K, &beta, C, N));
}

Buf linear(GpuEngineImpl& E, const float* x, int L, int in_dim,
           const float* w, const float* bias, int out_dim) {
  Buf y = E.alloc((size_t)L * out_dim);
  gemm_nt(E, y.p, x, w, L, in_dim, out_dim);
  if (bias) {
    int n = L * out_dim;
    k_add_bias<<<(n + 255) / 256, 256, 0, E.stream>>>(y.p, bias, L, out_dim);
  }
  return y;
}

__global__ void k_im2col1d(const float* x, int T, int C, int K, int pad,
                           int dil, int stride, int Tout, float* col) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)Tout * C * K;
  if (idx >= total) return;
  int t = (int)(idx / ((long long)C * K));
  int rem = (int)(idx % ((long long)C * K));
  int ci = rem / K;
  int k = rem % K;
  int ti = t * stride + k * dil - pad;
  float v = 0.0f;
  if (ti >= 0 && ti < T) v = x[(size_t)ti * C + ci];
  col[idx] = v;
}

Buf conv1d(GpuEngineImpl& E, const float* x, int T, int Cin,
           const float* w, const float* bias, int Cout, int K, int pad,
           int dil = 1, int stride = 1) {
  int Tout = (T + 2 * pad - dil * (K - 1) - 1) / stride + 1;
  Buf col = E.alloc((size_t)Tout * Cin * K);
  long long total = (long long)Tout * Cin * K;
  k_im2col1d<<<(int)((total + 255) / 256), 256, 0, E.stream>>>(
      x, T, Cin, K, pad, dil, stride, Tout, col.p);
  Buf y = E.alloc((size_t)Tout * Cout);
  gemm_nt(E, y.p, col.p, w, Tout, Cin * K, Cout);
  if (bias) {
    int n = Tout * Cout;
    k_add_bias<<<(n + 255) / 256, 256, 0, E.stream>>>(y.p, bias, Tout, Cout);
  }
  return y;
}

__global__ void k_convtrans_col(const float* x, int T, int Cin, int K,
                                int stride, int pad, int Tout, float* col) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)Tout * Cin * K;
  if (idx >= total) return;
  int tout = (int)(idx / ((long long)Cin * K));
  int rem = (int)(idx % ((long long)Cin * K));
  int ic = rem / K;
  int k = rem % K;
  int num = tout + pad - k;
  float v = 0.0f;
  if (num >= 0 && num % stride == 0) {
    int tin = num / stride;
    if (tin >= 0 && tin < T) v = x[(size_t)tin * Cin + ic];
  }
  col[idx] = v;
}

// wperm is [Cout, Cin*K] (permuted at upload).
Buf conv_transpose1d(GpuEngineImpl& E, const float* x, int T, int Cin,
                     const float* wperm, const float* bias, int Cout, int K,
                     int stride, int pad) {
  int Tout = (T - 1) * stride - 2 * pad + K;
  Buf col = E.alloc((size_t)Tout * Cin * K);
  long long total = (long long)Tout * Cin * K;
  k_convtrans_col<<<(int)((total + 255) / 256), 256, 0, E.stream>>>(
      x, T, Cin, K, stride, pad, Tout, col.p);
  Buf y = E.alloc((size_t)Tout * Cout);
  gemm_nt(E, y.p, col.p, wperm, Tout, Cin * K, Cout);
  if (bias) {
    int n = Tout * Cout;
    k_add_bias<<<(n + 255) / 256, 256, 0, E.stream>>>(y.p, bias, Tout, Cout);
  }
  return y;
}

__global__ void k_resample_nearest(const float* x, int Lin, int Lout, int C,
                                   float* y) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)Lout * C;
  if (idx >= total) return;
  int i = (int)(idx / C);
  int c = (int)(idx % C);
  int src = (int)floor(((double)i + 0.5) * (double)Lin / (double)Lout);
  if (src >= Lin) src = Lin - 1;
  y[idx] = x[(size_t)src * C + c];
}

Buf resample_nearest(GpuEngineImpl& E, const float* x, int Lin, int Lout,
                     int C) {
  Buf y = E.alloc((size_t)Lout * C);
  long long total = (long long)Lout * C;
  k_resample_nearest<<<(int)((total + 255) / 256), 256, 0, E.stream>>>(
      x, Lin, Lout, C, y.p);
  return y;
}

// Extract contiguous Q/K/V thirds from qkv [L, 3*D] into head-major
// Q,K,V [heads, L, hd].
__global__ void k_extract_thirds(const float* qkv, int L, int D, int heads,
                                 int hd, float* Q, float* K, float* V) {
  long long total = (long long)heads * L * hd;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = (int)(idx % hd);
  int t = (int)((idx / hd) % L);
  int h = (int)(idx / ((long long)hd * L));
  int col = h * hd + d;
  const float* row = qkv + (size_t)t * (3 * D);
  Q[idx] = row[col];
  K[idx] = row[D + col];
  V[idx] = row[2 * D + col];
}

__global__ void k_merge_heads(const float* O, int L, int heads, int hd,
                              float* out) {
  long long total = (long long)L * heads * hd;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = (int)(idx % hd);
  int h = (int)((idx / hd) % heads);
  int t = (int)(idx / ((long long)hd * heads));
  out[idx] = O[((size_t)h * L + t) * hd + d];
}

void extract_thirds(GpuEngineImpl& E, const float* qkv, int L, int D,
                    int heads, int hd, Buf& Q, Buf& K, Buf& V) {
  long long total = (long long)heads * L * hd;
  k_extract_thirds<<<(int)((total + 255) / 256), 256, 0, E.stream>>>(
      qkv, L, D, heads, hd, Q.p, K.p, V.p);
}

// Softmax over rows [H*Lq, Lk]. causal masks j > i (row local index i).
__global__ void k_softmax_rows(float* s, int Lq, int Lk, int causal) {
  int r = blockIdx.x;
  int i_local = r % Lq;
  float* row = s + (size_t)r * Lk;
  __shared__ float sh[256];
  float m = -INFINITY;
  for (int j = threadIdx.x; j < Lk; j += blockDim.x) {
    if (causal && j > i_local) continue;
    m = fmaxf(m, row[j]);
  }
  sh[threadIdx.x] = m;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + off]);
    __syncthreads();
  }
  m = sh[0];
  float sum = 0.0f;
  for (int j = threadIdx.x; j < Lk; j += blockDim.x) {
    if (causal && j > i_local) {
      row[j] = 0.0f;
      continue;
    }
    float e = expf(row[j] - m);
    row[j] = e;
    sum += e;
  }
  sh[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
    __syncthreads();
  }
  float inv = 1.0f / sh[0];
  for (int j = threadIdx.x; j < Lk; j += blockDim.x) {
    if (!(causal && j > i_local)) row[j] *= inv;
  }
}

void attention_cublas(GpuEngineImpl& E, const float* Q, const float* K,
                      const float* V, float* O, int heads, int Lq, int Lk,
                      int hd, float scale, bool causal) {
  Buf scores = E.alloc((size_t)heads * Lq * Lk);
  for (int h = 0; h < heads; ++h) {
    gemm_nt(E, scores.p + (size_t)h * Lq * Lk,
            Q + (size_t)h * Lq * hd, K + (size_t)h * Lk * hd, Lq, hd, Lk,
            scale, 0.0f);
  }
  k_softmax_rows<<<heads * Lq, 256, 0, E.stream>>>(scores.p, Lq, Lk,
                                                    causal ? 1 : 0);
  for (int h = 0; h < heads; ++h) {
    gemm_nn(E, O + (size_t)h * Lq * hd, scores.p + (size_t)h * Lq * Lk,
            V + (size_t)h * Lk * hd, Lq, Lk, hd);
  }
}

// ---------------------------------------------------------------------------
// CLIP text + visual encoders
// ---------------------------------------------------------------------------

__global__ void k_clip_embed(const int64_t* ids, const float* table,
                             const float* pos, float* out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kTextSeq * 1024;
  if (idx >= total) return;
  int t = idx / 1024;
  int c = idx % 1024;
  int64_t id = ids[t];
  out[idx] = table[(size_t)id * 1024 + c] + pos[idx];
}

// Build im2col patches for CLIP ViT 384x384 (27x27 grid, 14x14 patch).
__global__ void k_clip_patch_col(const float* img, int frame, float* col) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = 27LL * 27 * 3 * 14 * 14;
  if (idx >= total) return;
  int patch = (int)(idx / (3 * 14 * 14));
  int rem = (int)(idx % (3 * 14 * 14));
  int c = rem / (14 * 14);
  int rem2 = rem % (14 * 14);
  int kh = rem2 / 14;
  int kw = rem2 % 14;
  int ph = patch / 27;
  int pw = patch % 27;
  int y = ph * 14 + kh;
  int x = pw * 14 + kw;
  const float* base = img + ((size_t)frame * 384 * 384) * 3;
  col[idx] = base[((size_t)y * 384 + x) * 3 + c];
}

__global__ void k_clip_visual_init(const float* patches, const float* cls,
                                   const float* pos, float* tokens) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = 730 * 1280;
  if (idx >= total) return;
  int t = idx / 1280;
  int c = idx % 1280;
  if (t == 0) {
    tokens[idx] = cls[c] + pos[c];
  } else {
    tokens[idx] = patches[(size_t)(t - 1) * 1280 + c] +
                  pos[(size_t)t * 1280 + c];
  }
}

bool clip_text_impl(GpuEngineImpl& E, const int64_t* token_ids,
                    float* out_feat) {
  int64_t* d_ids = nullptr;
  CUDA_TRY(cudaMalloc(&d_ids, kTextSeq * sizeof(int64_t)));
  struct FreeIds {
    int64_t* p;
    ~FreeIds() { cudaFree(p); }
  } free_ids{d_ids};
  CUDA_TRY(cudaMemcpy(d_ids, token_ids, kTextSeq * sizeof(int64_t),
                      cudaMemcpyHostToDevice));
  Buf x = E.alloc(kTextSeq * 1024);
  k_clip_embed<<<(kTextSeq * 1024 + 255) / 256, 256, 0, E.stream>>>(
      d_ids, E.W("token_embedding.weight"), E.W("positional_embedding"), x.p);
  for (int b = 0; b < 24; ++b) {
    std::string p = "transformer.resblocks." + std::to_string(b) + ".";
    Buf ln1 = E.alloc(kTextSeq * 1024);
    k_layernorm<<<kTextSeq, 256, 0, E.stream>>>(
        x.p, E.W(p + "ln_1.weight"), E.W(p + "ln_1.bias"), kTextSeq, 1024,
        1e-5f, 1, ln1.p);
    Buf qkv = linear(E, ln1.p, kTextSeq, 1024, E.W(p + "attn.in_proj_weight"),
                     E.W(p + "attn.in_proj_bias"), 3072);
    Buf Q = E.alloc(16 * kTextSeq * 64);
    Buf K = E.alloc(16 * kTextSeq * 64);
    Buf V = E.alloc(16 * kTextSeq * 64);
    extract_thirds(E, qkv.p, kTextSeq, 1024, 16, 64, Q, K, V);
    Buf O = E.alloc(16 * kTextSeq * 64);
    attention_cublas(E, Q.p, K.p, V.p, O.p, 16, kTextSeq, kTextSeq, 64,
                     0.125f, true);
    Buf merged = E.alloc(kTextSeq * 1024);
    k_merge_heads<<<(kTextSeq * 1024 + 255) / 256, 256, 0, E.stream>>>(
        O.p, kTextSeq, 16, 64, merged.p);
    Buf proj = linear(E, merged.p, kTextSeq, 1024,
                      E.W(p + "attn.out_proj.weight"),
                      E.W(p + "attn.out_proj.bias"), 1024);
    k_add_inplace<<<(kTextSeq * 1024 + 255) / 256, 256, 0, E.stream>>>(
        x.p, proj.p, kTextSeq * 1024);
    Buf ln2 = E.alloc(kTextSeq * 1024);
    k_layernorm<<<kTextSeq, 256, 0, E.stream>>>(
        x.p, E.W(p + "ln_2.weight"), E.W(p + "ln_2.bias"), kTextSeq, 1024,
        1e-5f, 1, ln2.p);
    Buf fc1 = linear(E, ln2.p, kTextSeq, 1024, E.W(p + "mlp.c_fc.weight"),
                     E.W(p + "mlp.c_fc.bias"), 4096);
    k_act<<<(kTextSeq * 4096 + 255) / 256, 256, 0, E.stream>>>(
        fc1.p, kTextSeq * 4096, 2);
    Buf fc2 = linear(E, fc1.p, kTextSeq, 4096, E.W(p + "mlp.c_proj.weight"),
                     E.W(p + "mlp.c_proj.bias"), 1024);
    k_add_inplace<<<(kTextSeq * 1024 + 255) / 256, 256, 0, E.stream>>>(
        x.p, fc2.p, kTextSeq * 1024);
  }
  Buf y = E.alloc(kTextSeq * 1024);
  k_layernorm<<<kTextSeq, 256, 0, E.stream>>>(
      x.p, E.W("ln_final.weight"), E.W("ln_final.bias"), kTextSeq, 1024, 1e-5f,
      1, y.p);
  k_l2norm_rows<<<kTextSeq, 256, 0, E.stream>>>(y.p, kTextSeq, 1024, 1e-12f);
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(out_feat, y.p, kTextSeq * 1024 * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

bool clip_video_impl(GpuEngineImpl& E, const float* frames_nhwc,
                     int num_frames, float* out) {
  Buf outdev = E.alloc((size_t)num_frames * 1024);
  for (int f = 0; f < num_frames; ++f) {
    Buf col = E.alloc((size_t)729 * 3 * 14 * 14);
    long long ctot = 729LL * 3 * 14 * 14;
    k_clip_patch_col<<<(int)((ctot + 255) / 256), 256, 0, E.stream>>>(
        frames_nhwc, f, col.p);
    Buf patches = E.alloc((size_t)729 * 1280);
    gemm_nt(E, patches.p, col.p, E.W("visual.conv1.weight"), 729, 3 * 14 * 14,
            1280);
    Buf x = E.alloc((size_t)730 * 1280);
    k_clip_visual_init<<<(730 * 1280 + 255) / 256, 256, 0, E.stream>>>(
        patches.p, E.W("visual.class_embedding"),
        E.W("visual.positional_embedding"), x.p);
    Buf pre = E.alloc((size_t)730 * 1280);
    k_layernorm<<<730, 256, 0, E.stream>>>(
        x.p, E.W("visual.ln_pre.weight"), E.W("visual.ln_pre.bias"), 730, 1280,
        1e-5f, 1, pre.p);
    x = std::move(pre);
    for (int b = 0; b < 32; ++b) {
      std::string p = "visual.transformer.resblocks." + std::to_string(b) + ".";
      Buf ln1 = E.alloc((size_t)730 * 1280);
      k_layernorm<<<730, 256, 0, E.stream>>>(
          x.p, E.W(p + "ln_1.weight"), E.W(p + "ln_1.bias"), 730, 1280, 1e-5f,
          1, ln1.p);
      Buf qkv = linear(E, ln1.p, 730, 1280, E.W(p + "attn.in_proj_weight"),
                       E.W(p + "attn.in_proj_bias"), 3840);
      Buf Q = E.alloc((size_t)16 * 730 * 80);
      Buf K = E.alloc((size_t)16 * 730 * 80);
      Buf V = E.alloc((size_t)16 * 730 * 80);
      extract_thirds(E, qkv.p, 730, 1280, 16, 80, Q, K, V);
      Buf O = E.alloc((size_t)16 * 730 * 80);
      attention_cublas(E, Q.p, K.p, V.p, O.p, 16, 730, 730, 80,
                       1.0f / sqrtf(80.0f), false);
      Buf merged = E.alloc((size_t)730 * 1280);
      k_merge_heads<<<(730 * 1280 + 255) / 256, 256, 0, E.stream>>>(
          O.p, 730, 16, 80, merged.p);
      Buf proj = linear(E, merged.p, 730, 1280,
                        E.W(p + "attn.out_proj.weight"),
                        E.W(p + "attn.out_proj.bias"), 1280);
      k_add_inplace<<<(730 * 1280 + 255) / 256, 256, 0, E.stream>>>(
          x.p, proj.p, 730 * 1280);
      Buf ln2 = E.alloc((size_t)730 * 1280);
      k_layernorm<<<730, 256, 0, E.stream>>>(
          x.p, E.W(p + "ln_2.weight"), E.W(p + "ln_2.bias"), 730, 1280, 1e-5f,
          1, ln2.p);
      Buf fc1 = linear(E, ln2.p, 730, 1280, E.W(p + "mlp.c_fc.weight"),
                       E.W(p + "mlp.c_fc.bias"), 5120);
      k_act<<<(730 * 5120 + 255) / 256, 256, 0, E.stream>>>(fc1.p, 730 * 5120,
                                                           2);
      Buf fc2 = linear(E, fc1.p, 730, 5120, E.W(p + "mlp.c_proj.weight"),
                       E.W(p + "mlp.c_proj.bias"), 1280);
      k_add_inplace<<<(730 * 1280 + 255) / 256, 256, 0, E.stream>>>(
          x.p, fc2.p, 730 * 1280);
    }
    Buf post = E.alloc((size_t)730 * 1280);
    k_layernorm<<<730, 256, 0, E.stream>>>(
        x.p, E.W("visual.ln_post.weight"), E.W("visual.ln_post.bias"), 730,
        1280, 1e-5f, 1, post.p);
    // pooled token 0 @ visual.proj (checkpoint [1280,1024])
    Buf feat = E.alloc(1024);
    gemm_nn(E, feat.p, post.p, E.W("visual.proj"), 1, 1280, 1024);
    k_l2norm_rows<<<1, 256, 0, E.stream>>>(feat.p, 1, 1024, 1e-12f);
    CUDA_TRY(cudaMemcpy(outdev.p + (size_t)f * 1024, feat.p, 1024 * sizeof(float),
                        cudaMemcpyDeviceToDevice));
  }
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(out, outdev.p, (size_t)num_frames * 1024 * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

// ---------------------------------------------------------------------------
// Synchformer visual feature extractor
// ---------------------------------------------------------------------------

// 3D patch convolution gather: frames NHWC [nframes,224,224,3] -> col [1568,1536]
__global__ void k_sync_patch_col3d(const float* frames, int seg_start,
                                   float* col) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = 1568LL * 3 * 2 * 16 * 16;
  if (idx >= total) return;
  int tok = (int)(idx / (3 * 2 * 16 * 16));
  int rem = (int)(idx % (3 * 2 * 16 * 16));
  int c = rem / (2 * 16 * 16);
  int rem2 = rem % (2 * 16 * 16);
  int kt = rem2 / (16 * 16);
  int rem3 = rem2 % (16 * 16);
  int kh = rem3 / 16;
  int kw = rem3 % 16;
  int t = tok / 196;
  int patch = tok % 196;
  int h = patch / 14;
  int w = patch % 14;
  int frame_idx = seg_start + t * 2 + kt;
  int y = h * 16 + kh;
  int x = w * 16 + kw;
  col[idx] = frames[(((size_t)frame_idx * 224 + y) * 224 + x) * 3 + c];
}

__global__ void k_sync_init(const float* patches, const float* cls,
                            const float* pos, const float* temp, float* tokens) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = 1569 * 768;
  if (idx >= total) return;
  int tok = idx / 768;
  int c = idx % 768;
  if (tok == 0) {
    tokens[idx] = cls[c] + pos[c];
  } else {
    int i = tok - 1;
    int t = i / 196;
    int p = i % 196;
    tokens[idx] = patches[(size_t)i * 768 + c] +
                  pos[(size_t)(1 + p) * 768 + c] +
                  temp[(size_t)t * 768 + c];
  }
}

__device__ inline float warp_sum_bcast(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return __shfl_sync(0xffffffffu, v, 0);
}

// DividedAttention for Synchformer: qkv [1569, 2304] (Q/K/V contiguous thirds,
// 12 heads x 64), out [1569, 768] head concat. `mode` 0 = time (groups=196,
// members=8), 1 = space (groups=8, members=196).
__global__ void k_sync_divided_attn(const float* qkv, int mode, float* out) {
  const int L = 1569;
  const int H = 12;
  const int hd = 64;
  int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x & 31;
  if (warp_global >= H * L) return;
  int h = warp_global / L;
  int tok = warp_global % L;
  int d0 = lane * 2;
  int d1 = d0 + 1;
  const int QOFF = 0, KOFF = 768, VOFF = 1536;
  int n_members = (mode == 0) ? 8 : 196;
  int n_keys = 1 + n_members;
  bool is_cls = (tok == 0);
  int group = 0;
  if (!is_cls) {
    int i = tok - 1;
    if (mode == 0) {
      group = i % 196;  // patch position g
    } else {
      group = i / 196;  // frame f
    }
  }
  auto key_tok = [&](int k) -> int {
    if (is_cls) return k;
    if (k == 0) return 0;
    int m = k - 1;
    if (mode == 0) return 1 + m * 196 + group;  // frame m, patch group
    return 1 + group * 196 + m;                 // frame group, patch m
  };
  int nk = is_cls ? L : n_keys;
  const float* qrow = qkv + (size_t)tok * 2304 + QOFF + h * hd;
  float q0 = qrow[d0];
  float q1 = qrow[d1];
  float maxv = -INFINITY;
  for (int k = 0; k < nk; ++k) {
    int kt = key_tok(k);
    const float* krow = qkv + (size_t)kt * 2304 + KOFF + h * hd;
    float dot = q0 * krow[d0] + q1 * krow[d1];
    dot = warp_sum_bcast(dot) * 0.125f;
    maxv = fmaxf(maxv, dot);
  }
  float sum = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int k = 0; k < nk; ++k) {
    int kt = key_tok(k);
    const float* krow = qkv + (size_t)kt * 2304 + KOFF + h * hd;
    const float* vrow = qkv + (size_t)kt * 2304 + VOFF + h * hd;
    float dot = q0 * krow[d0] + q1 * krow[d1];
    dot = warp_sum_bcast(dot) * 0.125f;
    float w = expf(dot - maxv);
    sum += w;
    acc0 += w * vrow[d0];
    acc1 += w * vrow[d1];
  }
  float inv = 1.0f / sum;
  out[(size_t)tok * 768 + h * hd + d0] = acc0 * inv;
  out[(size_t)tok * 768 + h * hd + d1] = acc1 * inv;
}

__global__ void k_sync_strip_copy(const float* x, int L, int D, float* y) {
  size_t total = (size_t)L * D;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if ((size_t)idx >= total) return;
  y[idx] = x[idx];
}

__global__ void k_sync_spatial_prepend(const float* tokens, const float* cls,
                                       float* seq) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 197 * 768) return;
  int t = idx / 768;
  int c = idx % 768;
  seq[idx] = (t == 0) ? cls[c] : tokens[(size_t)(t - 1) * 768 + c];
}

bool sync_impl(GpuEngineImpl& E, const float* frames_nhwc, int num_frames,
               int num_segments, float* out) {
  if (num_frames < 16 || num_segments < 1) {
    throw std::runtime_error("sync input too short");
  }
  if ((num_frames - 16) / 8 + 1 < num_segments) {
    throw std::runtime_error("sync segment count exceeds available frames");
  }
  Buf outdev = E.alloc((size_t)num_segments * 8 * 768);
  for (int s = 0; s < num_segments; ++s) {
    int seg_start = s * 8;
    Buf col = E.alloc((size_t)1568 * 1536);
    long long ctot = 1568LL * 1536;
    k_sync_patch_col3d<<<(int)((ctot + 255) / 256), 256, 0, E.stream>>>(
        frames_nhwc, seg_start, col.p);
    Buf patches = E.alloc((size_t)1568 * 768);
    gemm_nt(E, patches.p, col.p, E.W("patch_embed_3d.proj.weight"), 1568, 1536,
            768);
    {
      int n = 1568 * 768;
      k_add_bias<<<(n + 255) / 256, 256, 0, E.stream>>>(
          patches.p, E.W("patch_embed_3d.proj.bias"), 1568, 768);
    }
    Buf x = E.alloc((size_t)1569 * 768);
    k_sync_init<<<(1569 * 768 + 255) / 256, 256, 0, E.stream>>>(
        patches.p, E.W("cls_token"), E.W("pos_embed"), E.W("temp_embed"), x.p);

    for (int b = 0; b < 12; ++b) {
      std::string p = "blocks." + std::to_string(b) + ".";
      // time attention
      Buf ln3 = E.alloc((size_t)1569 * 768);
      k_layernorm<<<1569, 256, 0, E.stream>>>(
          x.p, E.W(p + "norm3.weight"), E.W(p + "norm3.bias"), 1569, 768, 1e-6f,
          1, ln3.p);
      Buf tqkv = linear(E, ln3.p, 1569, 768, E.W(p + "timeattn.qkv.weight"),
                        E.W(p + "timeattn.qkv.bias"), 2304);
      Buf tattn = E.alloc((size_t)1569 * 768);
      k_sync_divided_attn<<<(12 * 1569 + 3) / 4, 128, 0, E.stream>>>(
          tqkv.p, 0, tattn.p);
      Buf tproj = linear(E, tattn.p, 1569, 768, E.W(p + "timeattn.proj.weight"),
                         E.W(p + "timeattn.proj.bias"), 768);
      Buf tres = E.alloc((size_t)1569 * 768);
      k_add_out<<<(1569 * 768 + 255) / 256, 256, 0, E.stream>>>(
          tres.p, x.p, tproj.p, 1569 * 768);

      // space attention
      Buf ln1 = E.alloc((size_t)1569 * 768);
      k_layernorm<<<1569, 256, 0, E.stream>>>(
          tres.p, E.W(p + "norm1.weight"), E.W(p + "norm1.bias"), 1569, 768,
          1e-6f, 1, ln1.p);
      Buf sqkv = linear(E, ln1.p, 1569, 768, E.W(p + "attn.qkv.weight"),
                        E.W(p + "attn.qkv.bias"), 2304);
      Buf sattn = E.alloc((size_t)1569 * 768);
      k_sync_divided_attn<<<(12 * 1569 + 3) / 4, 128, 0, E.stream>>>(
          sqkv.p, 1, sattn.p);
      Buf sproj = linear(E, sattn.p, 1569, 768, E.W(p + "attn.proj.weight"),
                         E.W(p + "attn.proj.bias"), 768);
      Buf sres = E.alloc((size_t)1569 * 768);
      k_add_out<<<(1569 * 768 + 255) / 256, 256, 0, E.stream>>>(
          sres.p, tres.p, sproj.p, 1569 * 768);

      // mlp
      Buf ln2 = E.alloc((size_t)1569 * 768);
      k_layernorm<<<1569, 256, 0, E.stream>>>(
          sres.p, E.W(p + "norm2.weight"), E.W(p + "norm2.bias"), 1569, 768,
          1e-6f, 1, ln2.p);
      Buf fc1 = linear(E, ln2.p, 1569, 768, E.W(p + "mlp.fc1.weight"),
                       E.W(p + "mlp.fc1.bias"), 3072);
      k_act<<<(1569 * 3072 + 255) / 256, 256, 0, E.stream>>>(fc1.p,
                                                             1569 * 3072, 3);
      Buf fc2 = linear(E, fc1.p, 1569, 3072, E.W(p + "mlp.fc2.weight"),
                       E.W(p + "mlp.fc2.bias"), 768);
      Buf xnew = E.alloc((size_t)1569 * 768);
      k_add_out<<<(1569 * 768 + 255) / 256, 256, 0, E.stream>>>(
          xnew.p, sres.p, fc2.p, 1569 * 768);
      x = std::move(xnew);
    }
    // strip cls and final norm
    Buf strip = E.alloc((size_t)1568 * 768);
    k_sync_strip_copy<<<(1568 * 768 + 255) / 256, 256, 0, E.stream>>>(
        x.p + 768, 1568, 768, strip.p);
    Buf normed = E.alloc((size_t)1568 * 768);
    k_layernorm<<<1568, 256, 0, E.stream>>>(
        strip.p, E.W("norm.weight"), E.W("norm.bias"), 1568, 768, 1e-6f, 1,
        normed.p);
    // spatial attention aggregation per frame (8 frames x 196 tokens)
    for (int t = 0; t < 8; ++t) {
      Buf seq = E.alloc((size_t)197 * 768);
      k_sync_spatial_prepend<<<(197 * 768 + 255) / 256, 256, 0, E.stream>>>(
          normed.p + (size_t)t * 196 * 768, E.W("spatial_attn_agg.cls_token"),
          seq.p);
      Buf ln1 = E.alloc((size_t)197 * 768);
      k_layernorm<<<197, 256, 0, E.stream>>>(
          seq.p, E.W("spatial_attn_agg.norm1.weight"),
          E.W("spatial_attn_agg.norm1.bias"), 197, 768, 1e-6f, 1, ln1.p);
      Buf qkv = linear(E, ln1.p, 197, 768,
                       E.W("spatial_attn_agg.self_attn.in_proj_weight"),
                       E.W("spatial_attn_agg.self_attn.in_proj_bias"), 2304);
      Buf Q = E.alloc((size_t)12 * 197 * 64);
      Buf K = E.alloc((size_t)12 * 197 * 64);
      Buf V = E.alloc((size_t)12 * 197 * 64);
      extract_thirds(E, qkv.p, 197, 768, 12, 64, Q, K, V);
      Buf O = E.alloc((size_t)12 * 197 * 64);
      attention_cublas(E, Q.p, K.p, V.p, O.p, 12, 197, 197, 64, 0.125f, false);
      Buf merged = E.alloc((size_t)197 * 768);
      k_merge_heads<<<(197 * 768 + 255) / 256, 256, 0, E.stream>>>(
          O.p, 197, 12, 64, merged.p);
      Buf proj = linear(E, merged.p, 197, 768,
                        E.W("spatial_attn_agg.self_attn.out_proj.weight"),
                        E.W("spatial_attn_agg.self_attn.out_proj.bias"), 768);
      Buf r1 = E.alloc((size_t)197 * 768);
      k_add_out<<<(197 * 768 + 255) / 256, 256, 0, E.stream>>>(
          r1.p, seq.p, proj.p, 197 * 768);
      Buf ln2 = E.alloc((size_t)197 * 768);
      k_layernorm<<<197, 256, 0, E.stream>>>(
          r1.p, E.W("spatial_attn_agg.norm2.weight"),
          E.W("spatial_attn_agg.norm2.bias"), 197, 768, 1e-6f, 1, ln2.p);
      Buf fc1 = linear(E, ln2.p, 197, 768,
                       E.W("spatial_attn_agg.linear1.weight"),
                       E.W("spatial_attn_agg.linear1.bias"), 3072);
      k_act<<<(197 * 3072 + 255) / 256, 256, 0, E.stream>>>(fc1.p, 197 * 3072,
                                                            3);
      Buf fc2 = linear(E, fc1.p, 197, 3072,
                       E.W("spatial_attn_agg.linear2.weight"),
                       E.W("spatial_attn_agg.linear2.bias"), 768);
      Buf r2 = E.alloc((size_t)197 * 768);
      k_add_out<<<(197 * 768 + 255) / 256, 256, 0, E.stream>>>(
          r2.p, r1.p, fc2.p, 197 * 768);
      CUDA_TRY(cudaMemcpy(outdev.p + (size_t)(s * 8 + t) * 768, r2.p,
                          768 * sizeof(float), cudaMemcpyDeviceToDevice));
    }
  }
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(out, outdev.p,
                      (size_t)num_segments * 8 * 768 * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

// ---------------------------------------------------------------------------
// VAE decoder (44 kHz, EDM2 MPConv/MPConv1D folded weights on host)
// ---------------------------------------------------------------------------

__global__ void k_copy(const float* x, int n, float* y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] = x[idx];
}

__global__ void k_vae_extract_qkv(const float* qkv, int T, int C, float* q,
                                  float* k, float* v) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)T * C;
  if (idx >= total) return;
  size_t t = (size_t)(idx / C);
  int c = (int)(idx % C);
  const float* row = qkv + t * (size_t)(3 * C);
  q[idx] = row[3 * c];
  k[idx] = row[3 * c + 1];
  v[idx] = row[3 * c + 2];
}

Buf vae_resnet(GpuEngineImpl& E, const float* x, int T, int Cin, int Cout,
               const std::string& p) {
  Buf norm = E.alloc((size_t)T * Cin);
  k_vae_channel_norm<<<T, 256, 0, E.stream>>>(x, T, Cin, norm.p);
  Buf h = E.alloc((size_t)T * Cin);
  {
    long long n = (long long)T * Cin;
    k_copy<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(norm.p, (int)n, h.p);
  }
  {
    long long n = (long long)T * Cin;
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(h.p, (int)n, 4);
  }
  Buf c1 = conv1d(E, h.p, T, Cin, E.W(p + ".conv1.weight"), nullptr, Cout, 3, 1);
  {
    long long n = (long long)T * Cout;
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(c1.p, (int)n, 4);
  }
  Buf c2 =
      conv1d(E, c1.p, T, Cout, E.W(p + ".conv2.weight"), nullptr, Cout, 3, 1);
  Buf shortcut;
  const float* xs = norm.p;
  if (Cin != Cout) {
    shortcut = conv1d(E, norm.p, T, Cin, E.W(p + ".nin_shortcut.weight"),
                      nullptr, Cout, 1, 0);
    xs = shortcut.p;
  }
  Buf out = E.alloc((size_t)T * Cout);
  {
    long long n = (long long)T * Cout;
    k_mp_sum<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(out.p, xs, c2.p,
                                                           (int)n);
  }
  return out;
}

Buf vae_attn(GpuEngineImpl& E, const float* x, int T, int C,
             const std::string& p) {
  Buf qkv =
      conv1d(E, x, T, C, E.W(p + ".qkv.weight"), nullptr, 3 * C, 1, 0);
  Buf q = E.alloc((size_t)T * C);
  Buf k = E.alloc((size_t)T * C);
  Buf v = E.alloc((size_t)T * C);
  {
    long long n = (long long)T * C;
    k_vae_extract_qkv<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        qkv.p, T, C, q.p, k.p, v.p);
  }
  k_vae_channel_norm<<<T, 256, 0, E.stream>>>(q.p, T, C, q.p);
  k_vae_channel_norm<<<T, 256, 0, E.stream>>>(k.p, T, C, k.p);
  k_vae_channel_norm<<<T, 256, 0, E.stream>>>(v.p, T, C, v.p);
  Buf o = E.alloc((size_t)T * C);
  attention_cublas(E, q.p, k.p, v.p, o.p, 1, T, T, C, 1.0f / sqrtf((float)C),
                   false);
  Buf proj =
      conv1d(E, o.p, T, C, E.W(p + ".proj_out.weight"), nullptr, C, 1, 0);
  Buf out = E.alloc((size_t)T * C);
  {
    long long n = (long long)T * C;
    k_mp_sum<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(out.p, x, proj.p,
                                                           (int)n);
  }
  return out;
}

bool vae_decode_impl(GpuEngineImpl& E, const float* latent_host,
                     int num_latents, float* spec_host) {
  if (num_latents <= 0) throw std::runtime_error("invalid latent length");
  int N = num_latents;
  Buf lat = E.alloc((size_t)N * 40);
  CUDA_TRY(cudaMemcpy(lat.p, latent_host, (size_t)N * 40 * sizeof(float),
                      cudaMemcpyHostToDevice));
  int T = N;
  Buf h = conv1d(E, lat.p, T, 40, E.W("decoder.conv_in.weight"), nullptr, 2048,
                 3, 1);
  h = vae_resnet(E, h.p, T, 2048, 2048, "decoder.mid.block_1");
  h = vae_attn(E, h.p, T, 2048, "decoder.mid.attn_1");
  h = vae_resnet(E, h.p, T, 2048, 2048, "decoder.mid.block_2");
  {
    long long n = (long long)T * 2048;
    k_clamp<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(h.p, (int)n, -256.0f,
                                                          256.0f);
  }
  const int stage_ch[3] = {512, 1024, 2048};
  int cin = 2048;
  for (int lvl = 2; lvl >= 0; --lvl) {
    int cout = stage_ch[lvl];
    for (int b = 0; b < 3; ++b) {
      std::string p = "decoder.up." + std::to_string(lvl) + ".block." +
                      std::to_string(b);
      h = vae_resnet(E, h.p, T, cin, cout, p);
      cin = cout;
      long long n = (long long)T * cout;
      k_clamp<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(h.p, (int)n,
                                                            -256.0f, 256.0f);
    }
    if (lvl == 1) {
      Buf up = resample_nearest(E, h.p, T, 2 * T, 1024);
      T *= 2;
      h = conv1d(E, up.p, T, 1024, E.W("decoder.up.1.upsample.conv.weight"),
                 nullptr, 1024, 3, 1);
      cin = 1024;
    }
  }
  {
    long long n = (long long)T * 512;
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(h.p, (int)n, 4);
  }
  Buf out = conv1d(E, h.p, T, 512, E.W("decoder.conv_out.weight"), nullptr, 128,
                   3, 1);
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(spec_host, out.p, (size_t)T * 128 * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

// ---------------------------------------------------------------------------
// BigVGAN v2 vocoder (alias-free SnakeBeta AMPBlock1)
// ---------------------------------------------------------------------------

__global__ void k_bg_up(const float* x, int T, int C, const float* filt,
                        float* y) {
  long long total = (long long)(2 * T) * C;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int j = (int)(idx / C);
  int c = (int)(idx % C);
  int p = j + 15;
  float acc = 0.0f;
  for (int k = 0; k < 12; ++k) {
    int num = p - k;
    if ((num & 1) == 0) {
      int m = num / 2;
      int xi = m - 5;
      if (xi < 0) xi = 0;
      if (xi >= T) xi = T - 1;
      acc += x[(size_t)xi * C + c] * filt[k];
    }
  }
  y[idx] = 2.0f * acc;
}

__global__ void k_bg_down(const float* x, int T, int C, const float* filt,
                          float* y) {
  int Lout = (T - 1) / 2 + 1;
  long long total = (long long)Lout * C;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int j = (int)(idx / C);
  int c = (int)(idx % C);
  float acc = 0.0f;
  for (int k = 0; k < 12; ++k) {
    int m = 2 * j + k - 5;
    if (m < 0) m = 0;
    if (m >= T) m = T - 1;
    acc += x[(size_t)m * C + c] * filt[k];
  }
  y[idx] = acc;
}

__global__ void k_bg_snake(const float* x, int T, int C,
                           const float* alpha_log, const float* beta_log,
                           float* y) {
  long long total = (long long)T * C;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = (int)(idx % C);
  float v = x[idx];
  float a = expf(alpha_log[c]);
  float b = expf(beta_log[c]);
  float s = sinf(v * a);
  y[idx] = v + (s * s) / (b + 1e-9f);
}

Buf bg_act1d(GpuEngineImpl& E, const float* x, int T, int C,
             const std::string& p) {
  long long total2 = (long long)2 * T * C;
  Buf up = E.alloc((size_t)total2);
  k_bg_up<<<(int)((total2 + 255) / 256), 256, 0, E.stream>>>(
      x, T, C, E.W(p + ".upsample.filter"), up.p);
  Buf act = E.alloc((size_t)total2);
  k_bg_snake<<<(int)((total2 + 255) / 256), 256, 0, E.stream>>>(
      up.p, 2 * T, C, E.W(p + ".act.alpha"), E.W(p + ".act.beta"), act.p);
  long long total1 = (long long)T * C;
  Buf down = E.alloc((size_t)total1);
  k_bg_down<<<(int)((total1 + 255) / 256), 256, 0, E.stream>>>(
      act.p, 2 * T, C, E.W(p + ".downsample.lowpass.filter"), down.p);
  return down;
}

Buf bg_ampblock(GpuEngineImpl& E, const float* x_in, int T, int C, int k,
                int block_idx) {
  static const int dil[3] = {1, 3, 5};
  Buf x = E.alloc((size_t)T * C);
  {
    long long n = (long long)T * C;
    k_copy<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(x_in, (int)n, x.p);
  }
  std::string base = "generator.resblocks." + std::to_string(block_idx);
  for (int r = 0; r < 3; ++r) {
    {
      Buf a1 = bg_act1d(E, x.p, T, C,
                        base + ".activations." + std::to_string(2 * r));
      int d = dil[r];
      int pad = (k * d - d) / 2;
      Buf c1 = conv1d(E, a1.p, T, C,
                      E.W(base + ".convs1." + std::to_string(r) + ".weight"),
                      E.W(base + ".convs1." + std::to_string(r) + ".bias"), C,
                      k, pad, d);
      Buf a2 = bg_act1d(E, c1.p, T, C,
                        base + ".activations." + std::to_string(2 * r + 1));
      int pad2 = (k - 1) / 2;
      Buf c2 = conv1d(E, a2.p, T, C,
                      E.W(base + ".convs2." + std::to_string(r) + ".weight"),
                      E.W(base + ".convs2." + std::to_string(r) + ".bias"), C,
                      k, pad2, 1);
      long long n = (long long)T * C;
      k_add_inplace<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
          c2.p, x.p, (int)n);
      x = std::move(c2);
    }
  }
  return x;
}

bool bigvgan_vocode_impl(GpuEngineImpl& E, const float* spec_host,
                         int num_frames, float* audio_host) {
  if (num_frames <= 0) throw std::runtime_error("invalid spectrogram length");
  const int rates[6] = {8, 4, 2, 2, 2, 2};
  const int kernels[6] = {16, 8, 4, 4, 4, 4};
  const int stage_ch[6] = {768, 384, 192, 96, 48, 24};
  const int rk[3] = {3, 7, 11};
  Buf x = E.alloc((size_t)num_frames * 128);
  CUDA_TRY(cudaMemcpy(x.p, spec_host,
                      (size_t)num_frames * 128 * sizeof(float),
                      cudaMemcpyHostToDevice));
  int curT = num_frames;
  Buf h = conv1d(E, x.p, curT, 128, E.W("generator.conv_pre.weight"),
                 E.W("generator.conv_pre.bias"), 1536, 7, 3);
  int cin = 1536;
  for (int i = 0; i < 6; ++i) {
    int u = rates[i];
    int K = kernels[i];
    int pad = (K - u) / 2;
    int cout = stage_ch[i];
    std::string upname = "generator.ups." + std::to_string(i) + ".0.";
    Buf up = conv_transpose1d(E, h.p, curT, cin,
                              E.W(upname + "weight"), E.W(upname + "bias"),
                              cout, K, u, pad);
    curT = (curT - 1) * u - 2 * pad + K;
    Buf xs;
    for (int j = 0; j < 3; ++j) {
      Buf r = bg_ampblock(E, up.p, curT, cout, rk[j], i * 3 + j);
      if (j == 0) {
        xs = std::move(r);
      } else {
        long long n = (long long)curT * cout;
        k_add_inplace<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
            xs.p, r.p, (int)n);
      }
    }
    {
      long long n = (long long)curT * cout;
      k_scale<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(xs.p, 1.0f / 3.0f,
                                                            (int)n);
    }
    h = std::move(xs);
    cin = cout;
  }
  Buf post = bg_act1d(E, h.p, curT, 24, "generator.activation_post");
  Buf out = conv1d(E, post.p, curT, 24, E.W("generator.conv_post.weight"),
                   nullptr, 1, 7, 3);
  k_clamp<<<(curT + 255) / 256, 256, 0, E.stream>>>(out.p, curT, -1.0f, 1.0f);
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(audio_host, out.p, (size_t)curT * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

// ---------------------------------------------------------------------------
// MMAudio flow-matching DiT (medium_44k, v1 architecture)
// ---------------------------------------------------------------------------

__global__ void k_repeat_rows(const float* src, int D, int rows, float* dst) {
  long long total = (long long)rows * D;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = src[(int)(idx % D)];
}

__global__ void k_sync_add_pos(float* x, int rows, int D, const float* pos) {
  long long total = (long long)rows * D;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int t = (int)(idx / D);
  int c = (int)(idx % D);
  x[idx] += pos[(size_t)(t % 8) * D + c];
}

__global__ void k_col_mean(const float* x, int rows, int cols, float* dst) {
  int c = blockIdx.x;
  if (c >= cols) return;
  __shared__ float s[256];
  float acc = 0.0f;
  for (int r = threadIdx.x; r < rows; r += blockDim.x)
    acc += x[(size_t)r * cols + c];
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) dst[c] = s[0] / (float)rows;
}

__global__ void k_add_row_bcast(float* out, const float* src, const float* row,
                                int rows, int D) {
  long long total = (long long)rows * D;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  out[idx] = src[idx] + row[idx % D];
}

__global__ void k_modulate_rows(const float* x, const float* shift,
                                const float* scale, int T, int D, int stride,
                                float* y) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)T * D;
  if (idx >= total) return;
  int t = (int)(idx / D);
  int d = (int)(idx % D);
  y[idx] = x[idx] * (1.0f + scale[(size_t)t * stride + d]) +
           shift[(size_t)t * stride + d];
}

__global__ void k_mul_rows_stride(float* y, const float* g, int rows, int D,
                                  int stride) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)rows * D;
  if (idx >= total) return;
  int t = (int)(idx / D);
  int d = (int)(idx % D);
  y[idx] *= g[(size_t)t * stride + d];
}

__global__ void k_mul_bcast_cols(float* y, const float* g, int rows, int D) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)rows * D;
  if (idx >= total) return;
  y[idx] *= g[idx % D];
}

Buf conv_mlp(GpuEngineImpl& E, const float* x, int T, int D, int H, int K,
             int pad, const std::string& prefix) {
  Buf a = conv1d(E, x, T, D, E.W(prefix + ".w1.weight"), nullptr, H, K, pad);
  Buf b = conv1d(E, x, T, D, E.W(prefix + ".w3.weight"), nullptr, H, K, pad);
  Buf m = E.alloc((size_t)T * H);
  long long n = (long long)T * H;
  k_silu_mul_out<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(m.p, a.p, b.p,
                                                               (int)n);
  return conv1d(E, m.p, T, H, E.W(prefix + ".w2.weight"), nullptr, D, K, pad);
}

Buf mlp2d(GpuEngineImpl& E, const float* x, int T, int D, int H,
          const std::string& prefix) {
  Buf a = linear(E, x, T, D, E.W(prefix + ".w1.weight"), nullptr, H);
  Buf b = linear(E, x, T, D, E.W(prefix + ".w3.weight"), nullptr, H);
  Buf m = E.alloc((size_t)T * H);
  long long n = (long long)T * H;
  k_silu_mul_out<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(m.p, a.p, b.p,
                                                               (int)n);
  return linear(E, m.p, T, H, E.W(prefix + ".w2.weight"), nullptr, D);
}

__global__ void k_extract_interleaved(const float* qkv, int L, float* Q,
                                      float* K, float* V) {
  long long total = (long long)kHeads * L * kHeadDim;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = (int)(idx % kHeadDim);
  int t = (int)((idx / kHeadDim) % L);
  int h = (int)(idx / ((long long)kHeadDim * L));
  const float* base = qkv + (size_t)t * (3 * kHidden) +
                      (size_t)(h * kHeadDim + d) * 3;
  Q[idx] = base[0];
  K[idx] = base[1];
  V[idx] = base[2];
}

__global__ void k_rmsnorm_heads(float* x, int rows, int cols, const float* w,
                                float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  __shared__ float s[64];
  float* xr = x + (size_t)r * cols;
  float v = (threadIdx.x < cols) ? xr[threadIdx.x] : 0.0f;
  s[threadIdx.x] = v * v;
  __syncthreads();
  for (int off = 32; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x < cols) {
    float inv = rsqrtf(s[0] / (float)cols + eps);
    xr[threadIdx.x] = v * inv * w[threadIdx.x];
  }
}

__global__ void k_rope_apply(float* x, int heads, int L, int hd, float scaling) {
  int pairs = hd / 2;
  long long total = (long long)heads * L * pairs;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int p = (int)(idx % pairs);
  int t = (int)((idx / pairs) % L);
  int h = (int)(idx / ((long long)pairs * L));
  float inv = 1.0f / powf(10000.0f, (2.0f * (float)p) / (float)hd);
  float ang = (float)t * (inv * scaling);
  float c = cosf(ang);
  float s = sinf(ang);
  float* base = x + ((size_t)h * L + t) * hd;
  float x0 = base[2 * p];
  float x1 = base[2 * p + 1];
  base[2 * p] = c * x0 - s * x1;
  base[2 * p + 1] = s * x0 + c * x1;
}

__global__ void k_joint_concat(const float* a, const float* b, const float* c,
                               int heads, int N1, int N2, int N3, int hd,
                               float* out) {
  int N = N1 + N2 + N3;
  long long total = (long long)heads * N * hd;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = (int)(idx % hd);
  int tok = (int)((idx / hd) % N);
  int h = (int)(idx / ((long long)hd * N));
  float v;
  if (tok < N1) {
    v = a[((size_t)h * N1 + tok) * hd + d];
  } else if (tok < N1 + N2) {
    v = b[((size_t)h * N2 + (tok - N1)) * hd + d];
  } else {
    v = c[((size_t)h * N3 + (tok - N1 - N2)) * hd + d];
  }
  out[idx] = v;
}

__global__ void k_joint_extract(const float* O, int heads, int Ntot, int offset,
                                int L, int hd, float* out) {
  long long total = (long long)L * heads * hd;
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = (int)(idx % hd);
  int h = (int)((idx / hd) % heads);
  int t = (int)(idx / ((long long)hd * heads));
  out[idx] = O[((size_t)h * Ntot + offset + t) * hd + d];
}

void build_conditions(GpuEngineImpl& E, const float* clip_host,
                      const float* sync_host, const float* text_host,
                      int latent_len, int clip_len, int sync_len,
                      std::vector<Buf>& out) {
  Buf clip_in = E.alloc((size_t)clip_len * 1024);
  if (clip_host) {
    CUDA_TRY(cudaMemcpy(clip_in.p, clip_host,
                        (size_t)clip_len * 1024 * sizeof(float),
                        cudaMemcpyHostToDevice));
  } else {
    long long n = (long long)clip_len * 1024;
    k_repeat_rows<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        E.W("empty_clip_feat"), 1024, clip_len, clip_in.p);
  }
  Buf sync_in = E.alloc((size_t)sync_len * 768);
  if (sync_host) {
    CUDA_TRY(cudaMemcpy(sync_in.p, sync_host,
                        (size_t)sync_len * 768 * sizeof(float),
                        cudaMemcpyHostToDevice));
  } else {
    long long n = (long long)sync_len * 768;
    k_repeat_rows<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        E.W("empty_sync_feat"), 768, sync_len, sync_in.p);
  }
  {
    long long n = (long long)sync_len * 768;
    k_sync_add_pos<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        sync_in.p, sync_len, 768, E.W("sync_pos_emb"));
  }
  Buf text_in = E.alloc((size_t)77 * 1024);
  if (text_host) {
    CUDA_TRY(cudaMemcpy(text_in.p, text_host, (size_t)77 * 1024 * sizeof(float),
                        cudaMemcpyHostToDevice));
  } else {
    CUDA_TRY(cudaMemcpy(text_in.p, E.W("empty_string_feat"),
                        (size_t)77 * 1024 * sizeof(float),
                        cudaMemcpyDeviceToDevice));
  }
  Buf clip_lin = linear(E, clip_in.p, clip_len, 1024,
                        E.W("clip_input_proj.0.weight"),
                        E.W("clip_input_proj.0.bias"), 896);
  Buf clip_f = conv_mlp(E, clip_lin.p, clip_len, 896, 2560, 3, 1,
                        "clip_input_proj.1");
  Buf sync_c = conv1d(E, sync_in.p, sync_len, 768,
                      E.W("sync_input_proj.0.weight"),
                      E.W("sync_input_proj.0.bias"), 896, 7, 3);
  {
    long long n = (long long)sync_len * 896;
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(sync_c.p, (int)n, 1);
  }
  Buf sync_p = conv_mlp(E, sync_c.p, sync_len, 896, 2560, 3, 1,
                        "sync_input_proj.2");
  Buf sync_f = resample_nearest(E, sync_p.p, sync_len, latent_len, 896);
  Buf text_lin = linear(E, text_in.p, 77, 1024,
                        E.W("text_input_proj.0.weight"),
                        E.W("text_input_proj.0.bias"), 896);
  Buf text_f = mlp2d(E, text_lin.p, 77, 896, 2560, "text_input_proj.1");

  Buf clip_mean = E.alloc(896);
  k_col_mean<<<896, 256, 0, E.stream>>>(clip_f.p, clip_len, 896, clip_mean.p);
  Buf text_mean = E.alloc(896);
  k_col_mean<<<896, 256, 0, E.stream>>>(text_f.p, 77, 896, text_mean.p);
  Buf clip_f_c = linear(E, clip_mean.p, 1, 896, E.W("clip_cond_proj.weight"),
                        E.W("clip_cond_proj.bias"), 896);
  Buf text_f_c = linear(E, text_mean.p, 1, 896, E.W("text_cond_proj.weight"),
                        E.W("text_cond_proj.bias"), 896);

  out.clear();
  out.reserve(5);
  out.push_back(std::move(clip_f));
  out.push_back(std::move(sync_f));
  out.push_back(std::move(text_f));
  out.push_back(std::move(clip_f_c));
  out.push_back(std::move(text_f_c));
}

struct SelfQKV {
  Buf q;
  Buf k;
  Buf v;
};

SelfQKV self_attn_pre(GpuEngineImpl& E, const float* x_mod, int L,
                      const std::string& prefix, float rope_scale) {
  Buf qkv = linear(E, x_mod, L, 896, E.W(prefix + ".attn.qkv.weight"),
                   E.W(prefix + ".attn.qkv.bias"), 2688);
  Buf q = E.alloc((size_t)kHeads * L * kHeadDim);
  Buf k = E.alloc((size_t)kHeads * L * kHeadDim);
  Buf v = E.alloc((size_t)kHeads * L * kHeadDim);
  long long total = (long long)kHeads * L * kHeadDim;
  k_extract_interleaved<<<(int)((total + 255) / 256), 256, 0, E.stream>>>(
      qkv.p, L, q.p, k.p, v.p);
  const float rms_eps = 1.1920929e-7f;
  int rows = kHeads * L;
  k_rmsnorm_heads<<<rows, 64, 0, E.stream>>>(
      q.p, rows, kHeadDim, E.W(prefix + ".attn.q_norm.weight"), rms_eps);
  k_rmsnorm_heads<<<rows, 64, 0, E.stream>>>(
      k.p, rows, kHeadDim, E.W(prefix + ".attn.k_norm.weight"), rms_eps);
  if (rope_scale >= 0.0f) {
    long long pairs_total = (long long)kHeads * L * (kHeadDim / 2);
    k_rope_apply<<<(int)((pairs_total + 255) / 256), 256, 0, E.stream>>>(
        q.p, kHeads, L, kHeadDim, rope_scale);
    k_rope_apply<<<(int)((pairs_total + 255) / 256), 256, 0, E.stream>>>(
        k.p, kHeads, L, kHeadDim, rope_scale);
  }
  return SelfQKV{std::move(q), std::move(k), std::move(v)};
}

Buf norm_modulate(GpuEngineImpl& E, const float* x, int L, const Buf& mod,
                  int mod_rows, int stride, int shift_off, int scale_off) {
  Buf ln = E.alloc((size_t)L * 896);
  k_layernorm<<<L, 256, 0, E.stream>>>(x, nullptr, nullptr, L, 896, 1e-5f, 0,
                                       ln.p);
  Buf y = E.alloc((size_t)L * 896);
  long long n = (long long)L * 896;
  if (mod_rows == 1) {
    k_modulate<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ln.p, mod.p + shift_off, mod.p + scale_off, L, 896, y.p);
  } else {
    k_modulate_rows<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ln.p, mod.p + shift_off, mod.p + scale_off, L, 896, stride, y.p);
  }
  return y;
}

Buf stream_post_full(GpuEngineImpl& E, const float* x_orig,
                     const float* attn_out, int L, const std::string& prefix,
                     bool text_linear, const Buf& mod, int mod_rows,
                     int stride) {
  Buf lin;
  if (text_linear) {
    lin = linear(E, attn_out, L, 896, E.W(prefix + ".linear1.weight"),
                 E.W(prefix + ".linear1.bias"), 896);
  } else {
    lin = conv1d(E, attn_out, L, 896, E.W(prefix + ".linear1.weight"),
                 E.W(prefix + ".linear1.bias"), 896, 3, 1);
  }
  long long n = (long long)L * 896;
  if (mod_rows == 1) {
    k_mul_bcast_cols<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        lin.p, mod.p + 2 * 896, L, 896);
  } else {
    k_mul_rows_stride<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        lin.p, mod.p + 2 * 896, L, 896, stride);
  }
  Buf x = E.alloc((size_t)L * 896);
  k_copy<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(x_orig, (int)n, x.p);
  k_add_inplace<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(x.p, lin.p,
                                                              (int)n);

  Buf ln = E.alloc((size_t)L * 896);
  k_layernorm<<<L, 256, 0, E.stream>>>(x.p, nullptr, nullptr, L, 896, 1e-5f, 0,
                                       ln.p);
  Buf r = E.alloc((size_t)L * 896);
  if (mod_rows == 1) {
    k_modulate<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ln.p, mod.p + 3 * 896, mod.p + 4 * 896, L, 896, r.p);
  } else {
    k_modulate_rows<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ln.p, mod.p + 3 * 896, mod.p + 4 * 896, L, 896, stride, r.p);
  }
  Buf ffn;
  if (text_linear) {
    ffn = mlp2d(E, r.p, L, 896, 2560, prefix + ".ffn");
  } else {
    ffn = conv_mlp(E, r.p, L, 896, 2560, 3, 1, prefix + ".ffn");
  }
  if (mod_rows == 1) {
    k_mul_bcast_cols<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ffn.p, mod.p + 5 * 896, L, 896);
  } else {
    k_mul_rows_stride<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        ffn.p, mod.p + 5 * 896, L, 896, stride);
  }
  k_add_inplace<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(x.p, ffn.p,
                                                              (int)n);
  return x;
}

Buf flow_once(GpuEngineImpl& E, const float* latent_in, float t, int which) {
  int N = E.latent_len;
  int clip_len = E.clip_len;
  int base = which * 5;
  const float* clip_f = E.cond[base + 0].p;
  const float* sync_f = E.cond[base + 1].p;
  const float* text_f = E.cond[base + 2].p;
  const float* clip_f_c = E.cond[base + 3].p;
  const float* text_f_c = E.cond[base + 4].p;

  Buf aproj = conv1d(E, latent_in, N, 40, E.W("audio_input_proj.0.weight"),
                     E.W("audio_input_proj.0.bias"), 896, 7, 3);
  {
    long long n = (long long)N * 896;
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(aproj.p, (int)n, 1);
  }
  Buf latent = conv_mlp(E, aproj.p, N, 896, 2560, 7, 3, "audio_input_proj.2");

  Buf csum = E.alloc(896);
  k_add_out<<<(896 + 255) / 256, 256, 0, E.stream>>>(csum.p, clip_f_c, text_f_c,
                                                     896);
  Buf global_c = mlp2d(E, csum.p, 1, 896, 2560, "global_cond_mlp");
  {
    std::vector<float> tf(256);
    for (int j = 0; j < 128; ++j) {
      double freq = 1.0 / std::pow(10000.0, (2.0 * j) / 256.0);
      double arg = (double)t * freq;
      tf[j] = (float)std::cos(arg);
      tf[128 + j] = (float)std::sin(arg);
    }
    Buf tfreq = E.alloc(256);
    CUDA_TRY(cudaMemcpy(tfreq.p, tf.data(), 256 * sizeof(float),
                        cudaMemcpyHostToDevice));
    Buf temb1 = linear(E, tfreq.p, 1, 256, E.W("t_embed.mlp.0.weight"),
                       E.W("t_embed.mlp.0.bias"), 896);
    k_act<<<(896 + 255) / 256, 256, 0, E.stream>>>(temb1.p, 896, 0);
    Buf temb = linear(E, temb1.p, 1, 896, E.W("t_embed.mlp.2.weight"),
                      E.W("t_embed.mlp.2.bias"), 896);
    k_add_inplace<<<(896 + 255) / 256, 256, 0, E.stream>>>(global_c.p, temb.p,
                                                           896);
  }
  Buf silu_global = E.alloc(896);
  k_copy<<<(896 + 255) / 256, 256, 0, E.stream>>>(global_c.p, 896,
                                                  silu_global.p);
  k_act<<<(896 + 255) / 256, 256, 0, E.stream>>>(silu_global.p, 896, 0);
  Buf extended = E.alloc((size_t)N * 896);
  {
    long long n = (long long)N * 896;
    k_add_row_bcast<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        extended.p, sync_f, global_c.p, N, 896);
  }
  Buf silu_ext = E.alloc((size_t)N * 896);
  {
    long long n = (long long)N * 896;
    k_copy<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(extended.p, (int)n,
                                                         silu_ext.p);
    k_act<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(silu_ext.p, (int)n, 0);
  }

  Buf clip = E.alloc((size_t)clip_len * 896);
  CUDA_TRY(cudaMemcpy(clip.p, clip_f, (size_t)clip_len * 896 * sizeof(float),
                      cudaMemcpyDeviceToDevice));
  Buf text = E.alloc((size_t)77 * 896);
  CUDA_TRY(cudaMemcpy(text.p, text_f, (size_t)77 * 896 * sizeof(float),
                      cudaMemcpyDeviceToDevice));

  // Joint blocks 0..3 (block 3 has pre_only clip/text attention)
  for (int b = 0; b < 4; ++b) {
    bool pre_only = (b == 3);
    std::string pre = "joint_blocks." + std::to_string(b);
    int mod_dim = pre_only ? 1792 : 5376;
    Buf mod_lat =
        linear(E, silu_ext.p, N, 896,
               E.W(pre + ".latent_block.adaLN_modulation.1.weight"),
               E.W(pre + ".latent_block.adaLN_modulation.1.bias"), 5376);
    Buf mod_clip =
        linear(E, silu_global.p, 1, 896,
               E.W(pre + ".clip_block.adaLN_modulation.1.weight"),
               E.W(pre + ".clip_block.adaLN_modulation.1.bias"), mod_dim);
    Buf mod_text =
        linear(E, silu_global.p, 1, 896,
               E.W(pre + ".text_block.adaLN_modulation.1.weight"),
               E.W(pre + ".text_block.adaLN_modulation.1.bias"), mod_dim);

    Buf lat_xmod = norm_modulate(E, latent.p, N, mod_lat, N, 5376, 0, 896);
    SelfQKV lq = self_attn_pre(E, lat_xmod.p, N, pre + ".latent_block", 1.0f);
    Buf clip_xmod =
        norm_modulate(E, clip.p, clip_len, mod_clip, 1, 0, 0, 896);
    float clip_scale = (float)E.latent_len / (float)E.clip_len;
    SelfQKV cq = self_attn_pre(E, clip_xmod.p, clip_len, pre + ".clip_block",
                               clip_scale);
    Buf text_xmod = norm_modulate(E, text.p, 77, mod_text, 1, 0, 0, 896);
    SelfQKV tq =
        self_attn_pre(E, text_xmod.p, 77, pre + ".text_block", -1.0f);

    int Ntot = N + clip_len + 77;
    Buf JQ = E.alloc((size_t)kHeads * Ntot * kHeadDim);
    Buf JK = E.alloc((size_t)kHeads * Ntot * kHeadDim);
    Buf JV = E.alloc((size_t)kHeads * Ntot * kHeadDim);
    long long jn = (long long)kHeads * Ntot * kHeadDim;
    int jgrid = (int)((jn + 255) / 256);
    k_joint_concat<<<jgrid, 256, 0, E.stream>>>(lq.q.p, cq.q.p, tq.q.p, kHeads,
                                                N, clip_len, 77, kHeadDim,
                                                JQ.p);
    k_joint_concat<<<jgrid, 256, 0, E.stream>>>(lq.k.p, cq.k.p, tq.k.p, kHeads,
                                                N, clip_len, 77, kHeadDim,
                                                JK.p);
    k_joint_concat<<<jgrid, 256, 0, E.stream>>>(lq.v.p, cq.v.p, tq.v.p, kHeads,
                                                N, clip_len, 77, kHeadDim,
                                                JV.p);
    Buf JO = E.alloc((size_t)kHeads * Ntot * kHeadDim);
    attention_cublas(E, JQ.p, JK.p, JV.p, JO.p, kHeads, Ntot, Ntot, kHeadDim,
                     0.125f, false);
    Buf l_attn = E.alloc((size_t)N * 896);
    {
      long long n = (long long)N * 896;
      k_joint_extract<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
          JO.p, kHeads, Ntot, 0, N, kHeadDim, l_attn.p);
    }
    Buf c_attn = E.alloc((size_t)clip_len * 896);
    {
      long long n = (long long)clip_len * 896;
      k_joint_extract<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
          JO.p, kHeads, Ntot, N, clip_len, kHeadDim, c_attn.p);
    }
    Buf t_attn = E.alloc((size_t)77 * 896);
    {
      long long n = (long long)77 * 896;
      k_joint_extract<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
          JO.p, kHeads, Ntot, N + clip_len, 77, kHeadDim, t_attn.p);
    }
    latent = stream_post_full(E, latent.p, l_attn.p, N, pre + ".latent_block",
                              false, mod_lat, N, 5376);
    if (!pre_only) {
      clip = stream_post_full(E, clip.p, c_attn.p, clip_len,
                              pre + ".clip_block", false, mod_clip, 1, 0);
      text = stream_post_full(E, text.p, t_attn.p, 77, pre + ".text_block",
                              true, mod_text, 1, 0);
    }
  }

  // Fused blocks 0..7
  for (int b = 0; b < 8; ++b) {
    std::string pre = "fused_blocks." + std::to_string(b);
    Buf mod = linear(E, silu_ext.p, N, 896,
                     E.W(pre + ".adaLN_modulation.1.weight"),
                     E.W(pre + ".adaLN_modulation.1.bias"), 5376);
    Buf xmod = norm_modulate(E, latent.p, N, mod, N, 5376, 0, 896);
    SelfQKV q = self_attn_pre(E, xmod.p, N, pre, 1.0f);
    Buf O = E.alloc((size_t)kHeads * N * kHeadDim);
    attention_cublas(E, q.q.p, q.k.p, q.v.p, O.p, kHeads, N, N, kHeadDim,
                     0.125f, false);
    Buf attn_out = E.alloc((size_t)N * 896);
    long long n = (long long)N * 896;
    k_merge_heads<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
        O.p, N, kHeads, kHeadDim, attn_out.p);
    latent = stream_post_full(E, latent.p, attn_out.p, N, pre, false, mod, N,
                              5376);
  }

  // Final layer (uses global_c, matching upstream note #55)
  Buf modf = linear(E, silu_global.p, 1, 896,
                    E.W("final_layer.adaLN_modulation.1.weight"),
                    E.W("final_layer.adaLN_modulation.1.bias"), 1792);
  Buf ln = E.alloc((size_t)N * 896);
  k_layernorm<<<N, 256, 0, E.stream>>>(latent.p, nullptr, nullptr, N, 896,
                                       1e-5f, 0, ln.p);
  Buf modlat = E.alloc((size_t)N * 896);
  long long n = (long long)N * 896;
  k_modulate<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(
      ln.p, modf.p, modf.p + 896, N, 896, modlat.p);
  Buf flow = conv1d(E, modlat.p, N, 896, E.W("final_layer.conv.weight"),
                    E.W("final_layer.conv.bias"), 40, 7, 3);
  return flow;
}

bool mmaudio_prepare_impl(GpuEngineImpl& E, int latent_len, int clip_len,
                          int sync_len, const float* clip_feat,
                          const float* sync_feat, const float* text_feat,
                          const float* neg_text_feat) {
  if (latent_len <= 0 || clip_len <= 0 || sync_len <= 0)
    throw std::runtime_error("invalid conditioning lengths");
  E.release_cond();
  E.latent_len = latent_len;
  E.clip_len = clip_len;
  E.sync_len = sync_len;
  std::vector<Buf> c0;
  build_conditions(E, clip_feat, sync_feat, text_feat, latent_len, clip_len,
                   sync_len, c0);
  std::vector<Buf> c1;
  build_conditions(E, nullptr, nullptr, neg_text_feat, latent_len, clip_len,
                   sync_len, c1);
  E.cond.reserve(10);
  for (auto& b : c0) E.cond.push_back(std::move(b));
  for (auto& b : c1) E.cond.push_back(std::move(b));
  E.mm_prepared = true;
  return true;
}

bool mmaudio_flow_impl(GpuEngineImpl& E, const float* latent_host, float t,
                       float cfg, float* flow_host) {
  if (!E.mm_prepared) throw std::runtime_error("conditions not prepared");
  int N = E.latent_len;
  size_t n = (size_t)N * 40;
  Buf lat = E.alloc(n);
  CUDA_TRY(cudaMemcpy(lat.p, latent_host, n * sizeof(float),
                      cudaMemcpyHostToDevice));
  Buf f0 = flow_once(E, lat.p, t, 0);
  if (cfg < 1.0f) {
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaMemcpy(flow_host, f0.p, n * sizeof(float),
                        cudaMemcpyDeviceToHost));
    return true;
  }
  Buf f1 = flow_once(E, lat.p, t, 1);
  Buf out = E.alloc(n);
  k_axpby<<<(int)((n + 255) / 256), 256, 0, E.stream>>>(out.p, f0.p, f1.p, cfg,
                                                        1.0f - cfg, (int)n);
  CUDA_TRY(cudaDeviceSynchronize());
  CUDA_TRY(cudaMemcpy(flow_host, out.p, n * sizeof(float),
                      cudaMemcpyDeviceToHost));
  return true;
}

}  // namespace
}  // namespace sonicboom::mm

// ==== PUBLIC ====

namespace sonicboom::mm {

bool mmaudio_cuda_probe() noexcept {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

GpuEngine::GpuEngine(std::unique_ptr<GpuEngineImpl> impl)
    : impl_(std::move(impl)) {}

GpuEngine::~GpuEngine() {
  if (impl_) {
    impl_->clear_all();
    if (impl_->cublas) cublasDestroy(impl_->cublas);
  }
}

std::unique_ptr<GpuEngine> GpuEngine::create(std::string* err) {
  auto impl = std::make_unique<GpuEngineImpl>();
  cublasStatus_t st = cublasCreate(&impl->cublas);
  if (st != CUBLAS_STATUS_SUCCESS) {
    if (err) *err = "cublasCreate failed";
    return nullptr;
  }
  return std::unique_ptr<GpuEngine>(new GpuEngine(std::move(impl)));
}

bool GpuEngine::upload(const std::vector<GpuWeight>& weights, std::string* err) {
  try {
    impl_->clear_all();
    for (const auto& w : weights) {
      if (w.numel == 0) continue;
      float* d = nullptr;
      CUDA_TRY(cudaMalloc(&d, w.numel * sizeof(float)));
      CUDA_TRY(cudaMemcpy(d, w.data, w.numel * sizeof(float),
                          cudaMemcpyHostToDevice));
      auto it = impl_->weights.find(w.name);
      if (it != impl_->weights.end()) {
        cudaFree(it->second);
        impl_->weight_bytes -= w.numel * sizeof(float);
        impl_->resident -= w.numel * sizeof(float);
        it->second = d;
      } else {
        impl_->weights.emplace(w.name, d);
      }
      impl_->weight_bytes += w.numel * sizeof(float);
      impl_->resident += w.numel * sizeof(float);
      impl_->note_resident();
    }
    CUDA_TRY(cudaDeviceSynchronize());
    return true;
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    impl_->clear_all();
    return false;
  }
}

void GpuEngine::clear_all() {
  if (impl_) impl_->clear_all();
}

size_t GpuEngine::peak_device_bytes() const {
  return impl_ ? impl_->peak_resident : 0;
}

#define MM_WRAP(expr)                                    \
  do {                                                   \
    try {                                                \
      expr;                                              \
      return true;                                       \
    } catch (const std::exception& ex) {                 \
      if (err) *err = ex.what();                         \
      return false;                                      \
    }                                                    \
  } while (0)

bool GpuEngine::clip_text_encode(const int64_t* token_ids, float* out_feat,
                                 std::string* err) {
  MM_WRAP(clip_text_impl(*impl_, token_ids, out_feat));
}

bool GpuEngine::clip_video_encode(const float* frames_nhwc, int num_frames,
                                  float* out, std::string* err) {
  MM_WRAP(clip_video_impl(*impl_, frames_nhwc, num_frames, out));
}

bool GpuEngine::sync_encode(const float* frames_nhwc, int num_frames,
                            int num_segments, float* out, std::string* err) {
  MM_WRAP(sync_impl(*impl_, frames_nhwc, num_frames, num_segments, out));
}

bool GpuEngine::mmaudio_prepare(int latent_len, int clip_len, int sync_len,
                                const float* clip_feat, const float* sync_feat,
                                const float* text_feat,
                                const float* neg_text_feat, std::string* err) {
  MM_WRAP(mmaudio_prepare_impl(*impl_, latent_len, clip_len, sync_len,
                               clip_feat, sync_feat, text_feat, neg_text_feat));
}

bool GpuEngine::mmaudio_flow(const float* latent, float t, float cfg,
                             float* flow, std::string* err) {
  MM_WRAP(mmaudio_flow_impl(*impl_, latent, t, cfg, flow));
}

bool GpuEngine::vae_decode(const float* latent, int num_latents, float* spec,
                           std::string* err) {
  MM_WRAP(vae_decode_impl(*impl_, latent, num_latents, spec));
}

bool GpuEngine::bigvgan_vocode(const float* spec, int num_frames, float* audio,
                               std::string* err) {
  MM_WRAP(bigvgan_vocode_impl(*impl_, spec, num_frames, audio));
}

#undef MM_WRAP
}  // namespace sonicboom::mm
