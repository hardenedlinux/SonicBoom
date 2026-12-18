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

// The Qwen4 (qwen4exp) operator-family kernels (nn/cuda_qwen4.h): the
// hyper-connection stream helpers, the PLE in-memory n-gram layer, and the
// QSA indexer + selected attention. Every step mirrors the CPU reference in
// core/src/planner/sonic_backend.cpp with explicit round-to-nearest float
// operations and the device ReduceMode for the norms and dot products, so a
// row's result does not depend on the launch shape.

#include <sonicboom/nn/cuda_qwen4.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cuda_stream.h"
#include "reduce_sum.cuh"
#include "../planner/reduce_mode.h"
#include "../quant/cuda_resident.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

namespace sonicboom::nn::cuda {

namespace {

constexpr int kBlock = 256;
constexpr float kMaxSharedBytes = 96 * 1024;  // sm_86's opt-in dynamic limit

using sonicboom::compiler::ReduceMode;

// --- weight upload cache ----------------------------------------------------

struct DeviceWeight {
  void* ptr = nullptr;
  size_t bytes = 0;
};

std::mutex g_mutex;
std::map<std::pair<const void*, size_t>, DeviceWeight> g_weights;

// Upload `w` once, cached by (data pointer, byte size), like the f32 weight
// path in cuda_elementwise.cu / cuda_gdn.cu. Returns nullptr on a device
// failure.
const float* upload_f32(std::span<const float> w) {
  if (w.empty()) return nullptr;
  const std::pair<const void*, size_t> key{w.data(),
                                           w.size() * sizeof(float)};
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_weights.find(key);
  if (it != g_weights.end()) return static_cast<const float*>(it->second.ptr);
  void* dptr = nullptr;
  if (cudaMalloc(&dptr, key.second) != cudaSuccess) return nullptr;
  if (cudaMemcpy(dptr, w.data(), key.second, cudaMemcpyHostToDevice) !=
      cudaSuccess) {
    cudaFree(dptr);
    return nullptr;
  }
  g_weights.emplace(key, DeviceWeight{dptr, key.second});
  return static_cast<const float*>(dptr);
}

// --- reduction helpers ------------------------------------------------------

// acc + x*y in the mode's accumulator (the product is rounded to float first
// except in F64, where the exact double product is accumulated).
template <typename R>
__device__ __forceinline__ typename R::acc_t acc_add_prod(
    typename R::acc_t a, float x, float y) {
  if constexpr (std::is_same_v<R, SumF64>) {
    return __dadd_rn(a, __dmul_rn(double(x), double(y)));
  } else if constexpr (std::is_same_v<R, SumDf32>) {
    return df32_add_float(a, __fmul_rn(x, y));
  } else {
    return __fadd_rn(a, __fmul_rn(x, y));
  }
}

template <typename R>
__device__ __forceinline__ float acc_to_float(typename R::acc_t a) {
  if constexpr (std::is_same_v<R, SumF64>)
    return float(a);
  else if constexpr (std::is_same_v<R, SumDf32>)
    return df32_value(a);
  else
    return a;
}

// The same tree as block_sum_sq (strided thread partials, shuffle-down warp
// tree, shared warp partials, warp-0 tree); the result is valid on lane 0 of
// warp 0.
template <typename R>
__device__ __forceinline__ typename R::acc_t block_reduce_acc(
    typename R::acc_t s, typename R::part_t (&wp)[32]) {
  for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) wp[warp] = R::to_part(s);
  __syncthreads();
  if (warp == 0) {
    const int nwarps = (blockDim.x + 31) >> 5;
    s = (lane < nwarps) ? R::from_part(wp[lane]) : R::zero();
    for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
  }
  return s;
}

// --- hyper-connections ------------------------------------------------------

__global__ void hc_init_kernel(const float* __restrict__ x,
                               float* __restrict__ out, int rows, int dim,
                               int streams) {
  const int rs = blockIdx.x;
  const int r = rs / streams;
  if (r >= rows) return;
  const float* xr = x + size_t(r) * dim;
  float* o = out + size_t(rs) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i];
}

template <typename R>
__global__ void hc_group_norm_kernel(const float* __restrict__ x,
                                     const float* __restrict__ weight,
                                     float eps, float* __restrict__ y,
                                     int streams, int dim) {
  const int rs = blockIdx.x;
  const int s = rs % streams;
  const float* xs = x + size_t(rs) * dim;
  const float* ws = weight + size_t(s) * dim;
  float* ys = y + size_t(rs) * dim;
  __shared__ typename R::part_t wp[32];
  __shared__ float inv_s;
  const typename R::acc_t t = block_sum_sq<R>(xs, dim, wp);
  if (threadIdx.x == 0) inv_s = 1.0f / sqrtf(R::mean_to_float(t, dim) + eps);
  __syncthreads();
  const float iv = inv_s;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    ys[i] = xs[i] * iv * ws[i];
}

__global__ void hc_mix_reduce_kernel(const float* __restrict__ x,
                                     const float* __restrict__ sig,
                                     float* __restrict__ y, int total, int dim,
                                     int streams, float alpha) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = idx / dim;
  const int i = idx - r * dim;
  const size_t row = size_t(r) * (size_t(streams) * dim) + i;
  float acc = __fmul_rn(x[row], sig[row]);
  for (int s = 1; s < streams; ++s) {
    const size_t o = row + size_t(s) * dim;
    acc = __fadd_rn(acc, __fmul_rn(x[o], sig[o]));
  }
  y[idx] = __fmul_rn(acc, alpha);
}

__global__ void hc_combine_kernel(const float* __restrict__ x,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ inject,
                                  float* __restrict__ y, int total, int dim,
                                  int streams, float alpha) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hc_dim = streams * dim;
  const int r = idx / hc_dim;
  const int c = idx - r * hc_dim;
  const int s = c / dim;
  const int i = c - s * dim;
  const float scaled = __fmul_rn(inject[size_t(r) * streams + s], alpha);
  const float sig = 1.0f / (1.0f + expf(-scaled));
  const float w = __fmul_rn(sig, 2.0f);
  y[idx] = __fadd_rn(x[idx], __fmul_rn(block_out[size_t(r) * dim + i], w));
}

template <typename R>
__global__ void hc_combine_norm_kernel(const float* __restrict__ x,
                                       const float* __restrict__ block_out,
                                       const float* __restrict__ inject,
                                       const float* __restrict__ weight,
                                       float eps, float* __restrict__ y,
                                       float* __restrict__ xn, int streams,
                                       int dim, float alpha) {
  const int rs = blockIdx.x;
  const int s = rs % streams;
  const int r = rs / streams;
  extern __shared__ float sm[];
  __shared__ typename R::part_t wp[32];
  __shared__ float inv_s;
  const float* xr = x + size_t(rs) * dim;
  const float* br = block_out + size_t(r) * dim;
  const float* ws = weight + size_t(s) * dim;
  float* yr = y + size_t(rs) * dim;
  float* xnr = xn + size_t(rs) * dim;
  const float scaled = __fmul_rn(inject[size_t(r) * streams + s], alpha);
  const float sig = 1.0f / (1.0f + expf(-scaled));
  const float w = __fmul_rn(sig, 2.0f);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = __fadd_rn(xr[i], __fmul_rn(br[i], w));
    yr[i] = v;
    sm[i] = v;
  }
  __syncthreads();
  const typename R::acc_t t = block_sum_sq<R>(sm, dim, wp);
  if (threadIdx.x == 0) inv_s = 1.0f / sqrtf(R::mean_to_float(t, dim) + eps);
  __syncthreads();
  const float iv = inv_s;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    xnr[i] = sm[i] * iv * ws[i];
}

__global__ void hc_sigmoid_reduce_kernel(const float* __restrict__ x,
                                         const float* __restrict__ gate,
                                         float* __restrict__ y, int total,
                                         int dim, int streams, float alpha) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = idx / dim;
  const int i = idx - r * dim;
  const size_t row = size_t(r) * (size_t(streams) * dim) + i;
  float acc = __fmul_rn(x[row], 1.0f / (1.0f + expf(-gate[row])));
  for (int s = 1; s < streams; ++s) {
    const size_t o = row + size_t(s) * dim;
    acc = __fadd_rn(acc,
                    __fmul_rn(x[o], 1.0f / (1.0f + expf(-gate[o]))));
  }
  y[idx] = __fmul_rn(acc, alpha);
}

// One warp per 32-value q8_1 block, the geometry of q8_1::quantize_q8_1.
__global__ void hc_scale_silu_quant_kernel(
    const float* __restrict__ x, float alpha,
    ::sonicboom::quant::cuda::BlockQ8_1* __restrict__ yq, int nblocks) {
  const int ib = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (ib >= nblocks) return;
  const int lane = threadIdx.x & 31;
  const float t = __fmul_rn(x[size_t(ib) * 32 + lane], alpha);
  const float v = t / (1.0f + expf(-t));
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  if (lane == 0) yq[ib].d = d;
  yq[ib].qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
}

// --- MTP tower --------------------------------------------------------------

// One block per (row, stream): copy the row's normalized embedding into the
// front dim and the stream's normalized hidden into the back dim of the
// projection input.
__global__ void mtp_concat_kernel(const float* __restrict__ e_norm,
                                  const float* __restrict__ h_norm,
                                  float* __restrict__ xcat, int rows, int dim,
                                  int streams) {
  const int rs = blockIdx.x;
  const int r = rs / streams;
  if (r >= rows) return;
  const float* e = e_norm + size_t(r) * dim;
  const float* h = h_norm + size_t(rs) * dim;
  float* out = xcat + size_t(rs) * 2 * dim;
  for (int i = threadIdx.x; i < 2 * dim; i += blockDim.x)
    out[i] = i < dim ? e[i] : h[i - dim];
}

// --- PLE --------------------------------------------------------------------

template <typename R>
__global__ void ple_norm_gate_kernel(
    const float* __restrict__ key, const float* __restrict__ hidden,
    const float* __restrict__ value, const float* __restrict__ key_norm,
    const float* __restrict__ query_norm, const float* __restrict__ conv_norm,
    float eps, float inv_sqrt_d, float* __restrict__ sigma,
    float* __restrict__ normalized, int streams, int dim) {
  const int rs = blockIdx.x;
  const int s = rs % streams;
  const int r = rs / streams;
  const int tid = threadIdx.x;
  const float* ks = key + size_t(rs) * dim;
  const float* hs = hidden + size_t(rs) * dim;
  const float* vs = value + size_t(r) * dim;
  const float* knw = key_norm + size_t(s) * dim;
  const float* qnw = query_norm + size_t(s) * dim;
  const float* cnw = conv_norm + size_t(s) * dim;
  float* ns = normalized + size_t(rs) * dim;
  __shared__ typename R::part_t wpk[32];
  __shared__ typename R::part_t wph[32];
  __shared__ typename R::part_t wpd[32];
  __shared__ typename R::part_t wpc[32];
  __shared__ float inv_k;
  __shared__ float inv_q;
  __shared__ float sig_s;
  const typename R::acc_t tk = block_sum_sq<R>(ks, dim, wpk);
  if (tid == 0) inv_k = 1.0f / sqrtf(R::mean_to_float(tk, dim) + eps);
  const typename R::acc_t tq = block_sum_sq<R>(hs, dim, wph);
  if (tid == 0) inv_q = 1.0f / sqrtf(R::mean_to_float(tq, dim) + eps);
  __syncthreads();
  const float ik = inv_k;
  const float iq = inv_q;
  typename R::acc_t dot = R::zero();
  for (int i = tid; i < dim; i += blockDim.x) {
    const float kn = ks[i] * ik * knw[i];
    const float qn = hs[i] * iq * qnw[i];
    dot = acc_add_prod<R>(dot, kn, qn);
  }
  dot = block_reduce_acc<R>(dot, wpd);
  if (tid == 0) {
    const float sv = __fmul_rn(acc_to_float<R>(dot), inv_sqrt_d);
    const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
    const float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
    const float gate_in = __fmul_rn(sgn, mag);
    const float sig = 1.0f / (1.0f + expf(-gate_in));
    sig_s = sig;
    sigma[rs] = sig;
  }
  __syncthreads();
  const float sig = sig_s;
  for (int i = tid; i < dim; i += blockDim.x)
    ns[i] = __fmul_rn(vs[i], sig);
  __syncthreads();
  const typename R::acc_t tc = block_sum_sq<R>(ns, dim, wpc);
  if (tid == 0) inv_k = 1.0f / sqrtf(R::mean_to_float(tc, dim) + eps);
  __syncthreads();
  const float ic = inv_k;
  for (int i = tid; i < dim; i += blockDim.x)
    ns[i] = ns[i] * ic * cnw[i];
}

__global__ void ple_conv_out_kernel(
    const float* __restrict__ hidden, const float* __restrict__ value,
    const float* __restrict__ sigma, const float* __restrict__ normalized,
    const float* __restrict__ hist, const float* __restrict__ conv_w,
    float* __restrict__ out, int rows, int dim, int streams, int kernel,
    int dilation) {
  const int hc_dim = streams * dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hc_dim) return;
  const int s = c / dim;
  const int i = c - s * dim;
  const int hist_rows = (kernel - 1) * dilation;
  const float* cw = conv_w + size_t(c) * kernel;
  for (int r = 0; r < rows; ++r) {
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
      const int back = (kernel - 1 - k) * dilation;
      const int prow = hist_rows + r - back;
      const float xv =
          prow < hist_rows
              ? hist[size_t(prow) * hc_dim + c]
              : normalized[size_t(prow - hist_rows) * hc_dim + c];
      const float term = __fmul_rn(cw[k], xv);
      acc = k == 0 ? term : __fadd_rn(acc, term);
    }
    const float conv =
        __fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc)));
    const float gated =
        __fmul_rn(value[size_t(r) * dim + i], sigma[size_t(r) * streams + s]);
    out[size_t(r) * hc_dim + c] =
        __fadd_rn(hidden[size_t(r) * hc_dim + c], __fadd_rn(gated, conv));
  }
}

__global__ void ple_hist_update_kernel(float* __restrict__ hist,
                                       const float* __restrict__ normalized,
                                       int rows, int hist_rows, int hc_dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hc_dim) return;
  for (int t = 0; t < hist_rows; ++t) {
    const int src = rows + t;
    hist[size_t(t) * hc_dim + c] =
        src >= hist_rows ? normalized[size_t(src - hist_rows) * hc_dim + c]
                         : hist[size_t(src) * hc_dim + c];
  }
}

// --- QSA --------------------------------------------------------------------

template <typename R>
__global__ void qsa_pool_update_kernel(
    const float* __restrict__ k_raw, float* __restrict__ raw,
    float* __restrict__ pooled, const float* __restrict__ k_norm, float eps,
    uint64_t start, int rows, int key_len, int pool, float rope_base,
    int rot_dims) {
  extern __shared__ float sbuf[];
  __shared__ typename R::part_t wp[32];
  __shared__ float inv_s;
  const int tid = threadIdx.x;
  const float inv_pool = __fdiv_rn(1.0f, float(pool));
  const int dims = rot_dims ? rot_dims : key_len;
  const int half = dims >> 1;
  const float log_base = logf(rope_base);
  for (int r = 0; r < rows; ++r) {
    const uint64_t p = start + uint64_t(r);
    const int slot = int(p % uint64_t(pool));
    const float* krow = k_raw + size_t(r) * key_len;
    float* raws = raw + size_t(slot) * key_len;
    for (int i = tid; i < key_len; i += blockDim.x) raws[i] = krow[i];
    __syncthreads();
    if (slot != pool - 1) continue;
    for (int i = tid; i < key_len; i += blockDim.x) {
      float acc = raws[i];
      for (int s = 1; s < pool; ++s)
        acc = __fadd_rn(acc, raws[size_t(s) * key_len + i]);
      sbuf[i] = __fmul_rn(acc, inv_pool);
    }
    __syncthreads();
    const typename R::acc_t t = block_sum_sq<R>(sbuf, key_len, wp);
    if (tid == 0) inv_s = 1.0f / sqrtf(R::mean_to_float(t, key_len) + eps);
    __syncthreads();
    const float iv = inv_s;
    for (int i = tid; i < key_len; i += blockDim.x)
      sbuf[i] = sbuf[i] * iv * k_norm[i];
    __syncthreads();
    const uint64_t gp = p / uint64_t(pool);
    const float posf = float(gp * uint64_t(pool));
    for (int j = tid; j < half; j += blockDim.x) {
      const float theta = posf * expf(-2.0f * float(j) / float(dims) * log_base);
      const float c = cosf(theta);
      const float s = sinf(theta);
      const float x0 = sbuf[j];
      const float x1 = sbuf[j + half];
      sbuf[j] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
      sbuf[j + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
    }
    __syncthreads();
    float* prow = pooled + size_t(gp) * key_len;
    for (int i = tid; i < key_len; i += blockDim.x) prow[i] = sbuf[i];
    __syncthreads();
  }
}

__device__ __forceinline__ bool qsa_better(float sa, int ga, float sb,
                                           int gb) {
  return sa > sb || (sa == sb && ga < gb);
}

__global__ void qsa_select_kernel(const float* __restrict__ q_roped,
                                  const float* __restrict__ pooled,
                                  float* __restrict__ key_scores,
                                  int* __restrict__ key_ids,
                                  int* __restrict__ sel_pools,
                                  int* __restrict__ n_sel_top, uint64_t start,
                                  int idx_heads, int key_len, int pool,
                                  int top_k, int max_pools, int max_sel,
                                  int pad, float score_scale) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const uint64_t p = start + uint64_t(r);
  const uint64_t q1 = (p + 1) / uint64_t(pool);
  const uint64_t nv =
      q1 < uint64_t(max_pools) ? q1 : uint64_t(max_pools);
  const uint64_t cap = uint64_t(top_k) / uint64_t(pool);
  const uint64_t n_top = nv < cap ? nv : cap;
  int* row_sel = sel_pools + size_t(r) * max_sel;
  if (n_top == 0) {
    if (tid == 0) n_sel_top[r] = 0;
    return;
  }
  if (n_top >= nv) {
    for (uint64_t i = tid; i < nv; i += blockDim.x) row_sel[i] = int(i);
    if (tid == 0) n_sel_top[r] = int(nv);
    return;
  }
  float* sc = key_scores + size_t(r) * pad;
  int* id = key_ids + size_t(r) * pad;
  const float* q = q_roped + size_t(r) * idx_heads * key_len;
  for (uint64_t g = tid; g < uint64_t(pad); g += blockDim.x) {
    if (g < nv) {
      const float* pk = pooled + g * uint64_t(key_len);
      float score = 0.0f;
      for (int hh = 0; hh < idx_heads; ++hh) {
        const float* qv = q + size_t(hh) * key_len;
        double acc = 0.0;
        for (int i = 0; i < key_len; ++i)
          acc = __dadd_rn(acc, __dmul_rn(double(qv[i]), double(pk[i])));
        const float a = float(acc);
        score = __fadd_rn(score, __fmul_rn(a > 0.0f ? a : 0.0f, score_scale));
      }
      sc[g] = score;
      id[g] = int(g);
    } else {
      sc[g] = -1.0f;
      id[g] = 0x7fffffff;
    }
  }
  __syncthreads();
  // Bitonic sort: (score descending, id ascending) into sc[0..n_top).
  for (int k = 2; k <= pad; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < pad; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const float sa = sc[i];
          const float sb = sc[ixj];
          const int ga = id[i];
          const int gb = id[ixj];
          const bool asc = (i & k) == 0;
          const bool swap =
              asc ? qsa_better(sb, gb, sa, ga) : qsa_better(sa, ga, sb, gb);
          if (swap) {
            sc[i] = sb;
            sc[ixj] = sa;
            id[i] = gb;
            id[ixj] = ga;
          }
        }
      }
      __syncthreads();
    }
  }
  // The selected pool ids, sorted ascending (the sentinel entries carry the
  // largest id and sort to the tail).
  for (int i = tid; i < pad; i += blockDim.x) {
    const int idv = i < int(n_top) ? id[i] : 0x7fffffff;
    sc[i] = i < int(n_top) ? float(idv) : INFINITY;
    id[i] = idv;
  }
  __syncthreads();
  for (int k = 2; k <= pad; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < pad; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const float sa = sc[i];
          const float sb = sc[ixj];
          const bool asc = (i & k) == 0;
          if (asc ? (sb < sa) : (sa < sb)) {
            sc[i] = sb;
            sc[ixj] = sa;
            const int t = id[i];
            id[i] = id[ixj];
            id[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < int(n_top); i += blockDim.x) row_sel[i] = id[i];
  if (tid == 0) n_sel_top[r] = int(n_top);
}

template <int MODE>
__device__ __forceinline__ float kv_load(const void* base, uint64_t row, int d,
                                         int head_dim) {
  if constexpr (MODE == 0) {
    return static_cast<const float*>(base)[row * uint64_t(head_dim) +
                                           uint64_t(d)];
  } else if constexpr (MODE == 1) {
    return __half2float(static_cast<const __half*>(base)[row * uint64_t(head_dim) +
                                                         uint64_t(d)]);
  } else {
    const int8_t* rp =
        static_cast<const int8_t*>(base) + row * uint64_t(head_dim + 4);
    return float(rp[d]) * *reinterpret_cast<const float*>(rp + head_dim);
  }
}

__device__ __forceinline__ uint64_t qsa_cell_row(const int* row_sel, int j,
                                                 int n_sel, int pool,
                                                 uint64_t gcur, uint64_t n_slots,
                                                 int n_heads_kv,
                                                 uint64_t kv_h) {
  uint64_t cell;
  if (j < n_sel) {
    const int g = row_sel[j / pool];
    cell = uint64_t(g) * uint64_t(pool) + uint64_t(j % pool);
  } else {
    cell = gcur * uint64_t(pool) + uint64_t(j - n_sel);
  }
  return (cell % n_slots) * uint64_t(n_heads_kv) + kv_h;
}

template <int MODE>
__global__ void qsa_attention_kernel(
    const float* __restrict__ q_in, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const int* __restrict__ sel_pools,
    const int* __restrict__ n_sel_top, float* __restrict__ out, uint64_t start,
    int n_heads_q, int n_heads_kv, int pool, int max_sel, int max_cells,
    uint64_t n_slots, int head_dim, float attn_scale) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hq = blockIdx.y * 4 + warp;
  if (hq >= n_heads_q) return;
  const uint64_t p = start + uint64_t(r);
  const int n_top = n_sel_top[r];
  const uint64_t gcur = p / uint64_t(pool);
  const int n_tail = int((p + 1) % uint64_t(pool));
  const int n_sel = n_top * pool;
  const int n_cells = n_sel + n_tail;
  const int hkv = n_heads_q / n_heads_kv;
  const uint64_t kv_h = uint64_t(hq / hkv);
  const float* qrow = q_in + (size_t(r) * n_heads_q + hq) * head_dim;
  float* orow = out + (size_t(r) * n_heads_q + hq) * head_dim;
  const int nk = head_dim >> 5;
  float qv[16];
  for (int k = 0; k < nk; ++k) qv[k] = qrow[lane + 32 * k];
  if (n_cells <= 0) {
    for (int k = 0; k < nk; ++k) orow[lane + 32 * k] = 0.0f;
    return;
  }
  if (n_cells > max_cells) return;
  extern __shared__ float qsa_smem[];
  float* sc = qsa_smem + warp * max_cells;
  const int* row_sel = sel_pools + size_t(r) * max_sel;
  for (int j = 0; j < n_cells; ++j) {
    const uint64_t row = qsa_cell_row(row_sel, j, n_sel, pool, gcur, n_slots,
                                      n_heads_kv, kv_h);
    float dot = 0.0f;
    for (int k = 0; k < nk; ++k)
      dot = __fadd_rn(dot, __fmul_rn(qv[k], kv_load<MODE>(k_cache, row,
                                                          lane + 32 * k,
                                                          head_dim)));
    for (int o = 16; o > 0; o >>= 1)
      dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, o));
    if (lane == 0) sc[j] = __fmul_rn(dot, attn_scale);
    __syncwarp();
  }
  float lmax = -INFINITY;
  for (int j = lane; j < n_cells; j += 32) lmax = fmaxf(lmax, sc[j]);
  for (int o = 16; o > 0; o >>= 1)
    lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, o));
  lmax = __shfl_sync(0xffffffffu, lmax, 0);
  float lsum = 0.0f;
  for (int j = lane; j < n_cells; j += 32)
    lsum = __fadd_rn(lsum, expf(__fsub_rn(sc[j], lmax)));
  for (int o = 16; o > 0; o >>= 1)
    lsum = __fadd_rn(lsum, __shfl_down_sync(0xffffffffu, lsum, o));
  const float inv = __shfl_sync(0xffffffffu, __fdiv_rn(1.0f, lsum), 0);
  float ov[16];
  for (int k = 0; k < nk; ++k) ov[k] = 0.0f;
  for (int j = 0; j < n_cells; ++j) {
    const float prob = __fmul_rn(expf(__fsub_rn(sc[j], lmax)), inv);
    const uint64_t row = qsa_cell_row(row_sel, j, n_sel, pool, gcur, n_slots,
                                      n_heads_kv, kv_h);
    for (int k = 0; k < nk; ++k)
      ov[k] = __fadd_rn(ov[k], __fmul_rn(prob, kv_load<MODE>(v_cache, row,
                                                             lane + 32 * k,
                                                             head_dim)));
  }
  for (int k = 0; k < nk; ++k) orow[lane + 32 * k] = ov[k];
}

// --- launchers --------------------------------------------------------------

template <typename R>
void launch_hc_group_norm_r(const float* x, const float* w, float eps, float* y,
                            int rows, int streams, int dim,
                            cudaStream_t stream) {
  hc_group_norm_kernel<R><<<unsigned(rows * streams), kBlock, 0, stream>>>(
      x, w, eps, y, streams, dim);
}

bool launch_hc_group_norm(const float* x, const float* w, float eps, float* y,
                          int rows, int streams, int dim, cudaStream_t stream) {
  switch (::sonicboom::planner::device_reduce_mode()) {
    case ReduceMode::Df32:
      launch_hc_group_norm_r<SumDf32>(x, w, eps, y, rows, streams, dim, stream);
      break;
    case ReduceMode::F32:
      launch_hc_group_norm_r<SumF32>(x, w, eps, y, rows, streams, dim, stream);
      break;
    case ReduceMode::F64:
    default:
      launch_hc_group_norm_r<SumF64>(x, w, eps, y, rows, streams, dim, stream);
      break;
  }
  return cudaGetLastError() == cudaSuccess;
}

template <typename R>
void launch_hc_combine_norm_r(const float* x, const float* block_out,
                              const float* inject, const float* w, float eps,
                              float* y, float* xn, int rows, int streams,
                              int dim, float alpha, size_t smem,
                              cudaStream_t stream) {
  hc_combine_norm_kernel<R>
      <<<unsigned(rows * streams), kBlock, smem, stream>>>(
          x, block_out, inject, w, eps, y, xn, streams, dim, alpha);
}

bool launch_hc_combine_norm(const float* x, const float* block_out,
                            const float* inject, const float* w, float eps,
                            float* y, float* xn, int rows, int streams,
                            int dim, float alpha, size_t smem,
                            cudaStream_t stream) {
  switch (::sonicboom::planner::device_reduce_mode()) {
    case ReduceMode::Df32:
      launch_hc_combine_norm_r<SumDf32>(x, block_out, inject, w, eps, y, xn,
                                        rows, streams, dim, alpha, smem,
                                        stream);
      break;
    case ReduceMode::F32:
      launch_hc_combine_norm_r<SumF32>(x, block_out, inject, w, eps, y, xn,
                                       rows, streams, dim, alpha, smem,
                                       stream);
      break;
    case ReduceMode::F64:
    default:
      launch_hc_combine_norm_r<SumF64>(x, block_out, inject, w, eps, y, xn,
                                       rows, streams, dim, alpha, smem,
                                       stream);
      break;
  }
  return cudaGetLastError() == cudaSuccess;
}

template <typename R>
void launch_ple_norm_gate_r(const float* key, const float* hidden,
                            const float* value, const float* kn,
                            const float* qn, const float* cn, float eps,
                            float inv_sqrt_d, float* sigma, float* normalized,
                            int rows, int streams, int dim,
                            cudaStream_t stream) {
  ple_norm_gate_kernel<R><<<unsigned(rows * streams), kBlock, 0, stream>>>(
      key, hidden, value, kn, qn, cn, eps, inv_sqrt_d, sigma, normalized,
      streams, dim);
}

bool launch_ple_norm_gate(const float* key, const float* hidden,
                          const float* value, const float* kn, const float* qn,
                          const float* cn, float eps, float inv_sqrt_d,
                          float* sigma, float* normalized, int rows,
                          int streams, int dim, cudaStream_t stream) {
  switch (::sonicboom::planner::device_reduce_mode()) {
    case ReduceMode::Df32:
      launch_ple_norm_gate_r<SumDf32>(key, hidden, value, kn, qn, cn, eps,
                                      inv_sqrt_d, sigma, normalized, rows,
                                      streams, dim, stream);
      break;
    case ReduceMode::F32:
      launch_ple_norm_gate_r<SumF32>(key, hidden, value, kn, qn, cn, eps,
                                     inv_sqrt_d, sigma, normalized, rows,
                                     streams, dim, stream);
      break;
    case ReduceMode::F64:
    default:
      launch_ple_norm_gate_r<SumF64>(key, hidden, value, kn, qn, cn, eps,
                                     inv_sqrt_d, sigma, normalized, rows,
                                     streams, dim, stream);
      break;
  }
  return cudaGetLastError() == cudaSuccess;
}

template <typename R>
void launch_qsa_pool_update_r(const float* k_raw, float* raw, float* pooled,
                              const float* k_norm, float eps, uint64_t start,
                              int rows, int key_len, int pool, float rope_base,
                              int rot_dims, size_t smem, cudaStream_t stream) {
  qsa_pool_update_kernel<R><<<1, kBlock, smem, stream>>>(
      k_raw, raw, pooled, k_norm, eps, start, rows, key_len, pool, rope_base,
      rot_dims);
}

bool launch_qsa_pool_update(const float* k_raw, float* raw, float* pooled,
                            const float* k_norm, float eps, uint64_t start,
                            int rows, int key_len, int pool, float rope_base,
                            int rot_dims, size_t smem, cudaStream_t stream) {
  switch (::sonicboom::planner::device_reduce_mode()) {
    case ReduceMode::Df32:
      launch_qsa_pool_update_r<SumDf32>(k_raw, raw, pooled, k_norm, eps, start,
                                        rows, key_len, pool, rope_base, rot_dims,
                                        smem, stream);
      break;
    case ReduceMode::F32:
      launch_qsa_pool_update_r<SumF32>(k_raw, raw, pooled, k_norm, eps, start,
                                       rows, key_len, pool, rope_base, rot_dims,
                                       smem, stream);
      break;
    case ReduceMode::F64:
    default:
      launch_qsa_pool_update_r<SumF64>(k_raw, raw, pooled, k_norm, eps, start,
                                       rows, key_len, pool, rope_base, rot_dims,
                                       smem, stream);
      break;
  }
  return cudaGetLastError() == cudaSuccess;
}

template <int MODE>
bool launch_qsa_attention_mode(const float* q_in, const void* k_cache,
                               const void* v_cache, const int* sel_pools,
                               const int* n_sel_top, float* out, uint64_t start,
                               int rows, int n_heads_q, int n_heads_kv,
                               int pool, int max_sel, int max_cells,
                               uint64_t n_slots, int head_dim, float attn_scale,
                               size_t smem, cudaStream_t stream) {
  if (smem > 48 * 1024) {
    if (cudaFuncSetAttribute(qsa_attention_kernel<MODE>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(smem)) != cudaSuccess)
      return false;
  }
  const dim3 grid(unsigned(rows), unsigned((n_heads_q + 3) / 4));
  qsa_attention_kernel<MODE><<<grid, 128, smem, stream>>>(
      q_in, k_cache, v_cache, sel_pools, n_sel_top, out, start, n_heads_q,
      n_heads_kv, pool, max_sel, max_cells, n_slots, head_dim, attn_scale);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

// --- public entry points ----------------------------------------------------

bool hc_init_dev(const float* x, float* out, int rows, int dim, int streams) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  const uint64_t nblocks = uint64_t(rows) * uint64_t(streams);
  if (nblocks > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !out) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  hc_init_kernel<<<unsigned(nblocks), kBlock, 0, stream>>>(x, out, rows, dim,
                                                           streams);
  return cudaGetLastError() == cudaSuccess;
}

bool hc_group_norm_dev(std::span<const float> weight, const float* x,
                       float eps, float* y, int rows, int streams, int dim) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  if (weight.size() < size_t(streams) * size_t(dim)) return false;
  if (uint64_t(rows) * uint64_t(streams) > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !y) return false;
  const float* w = upload_f32(weight.first(size_t(streams) * size_t(dim)));
  if (!w) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  return launch_hc_group_norm(x, w, eps, y, rows, streams, dim, stream);
}

bool hc_mix_reduce_dev(const float* x, const float* sig, float* y, int rows,
                       int dim, int streams, float alpha) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  const uint64_t total = uint64_t(rows) * uint64_t(dim);
  if (total > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !sig || !y) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((total + kBlock - 1) / kBlock);
  hc_mix_reduce_kernel<<<grid, kBlock, 0, stream>>>(x, sig, y, int(total), dim,
                                                    streams, alpha);
  return cudaGetLastError() == cudaSuccess;
}

bool hc_combine_dev(const float* x, const float* block_out,
                    const float* inject, float* y, int rows, int dim,
                    int streams, float alpha) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  const uint64_t total =
      uint64_t(rows) * uint64_t(streams) * uint64_t(dim);
  if (total > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !block_out || !inject || !y) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((total + kBlock - 1) / kBlock);
  hc_combine_kernel<<<grid, kBlock, 0, stream>>>(x, block_out, inject, y,
                                                 int(total), dim, streams,
                                                 alpha);
  return cudaGetLastError() == cudaSuccess;
}

bool hc_combine_norm_dev(std::span<const float> weight, const float* x,
                         const float* block_out, const float* inject, float eps,
                         float* y, float* xn, int rows, int dim, int streams,
                         float alpha) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  if (weight.size() < size_t(streams) * size_t(dim)) return false;
  const size_t smem = size_t(dim) * sizeof(float);
  if (smem > size_t(48) * 1024) return false;
  if (uint64_t(rows) * uint64_t(streams) > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !block_out || !inject || !y || !xn) return false;
  const float* w = upload_f32(weight.first(size_t(streams) * size_t(dim)));
  if (!w) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  return launch_hc_combine_norm(x, block_out, inject, w, eps, y, xn, rows,
                                streams, dim, alpha, smem, stream);
}

bool hc_sigmoid_reduce_dev(const float* x, const float* gate, float* y,
                           int rows, int dim, int streams, float alpha) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  const uint64_t total = uint64_t(rows) * uint64_t(dim);
  if (total > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!x || !gate || !y) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((total + kBlock - 1) / kBlock);
  hc_sigmoid_reduce_kernel<<<grid, kBlock, 0, stream>>>(x, gate, y, int(total),
                                                        dim, streams, alpha);
  return cudaGetLastError() == cudaSuccess;
}

bool hc_scale_silu_quant_dev(const float* x, float alpha, void* yq,
                             int nblocks) {
  if (nblocks < 0) return false;
  if (nblocks == 0) return true;
  if (!x || !yq) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((nblocks + 7) / 8);
  hc_scale_silu_quant_kernel<<<grid, kBlock, 0, stream>>>(
      x, alpha, static_cast<::sonicboom::quant::cuda::BlockQ8_1*>(yq),
      nblocks);
  return cudaGetLastError() == cudaSuccess;
}

bool mtp_concat_dev(const float* e_norm, const float* h_norm, float* xcat,
                    int rows, int dim, int streams) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  if (uint64_t(rows) * uint64_t(streams) > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!e_norm || !h_norm || !xcat) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned(uint64_t(rows) * uint64_t(streams));
  mtp_concat_kernel<<<grid, kBlock, 0, stream>>>(e_norm, h_norm, xcat, rows,
                                                 dim, streams);
  return cudaGetLastError() == cudaSuccess;
}

bool ple_norm_gate_dev(const float* key, const float* hidden, const float* value,
                       std::span<const float> key_norm,
                       std::span<const float> query_norm,
                       std::span<const float> conv_norm, float eps,
                       float inv_sqrt_d, float* sigma, float* normalized,
                       int rows, int dim, int streams) {
  if (rows < 0 || dim <= 0 || streams <= 0) return false;
  const size_t n = size_t(streams) * size_t(dim);
  if (key_norm.size() < n || query_norm.size() < n || conv_norm.size() < n)
    return false;
  if (uint64_t(rows) * uint64_t(streams) > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!key || !hidden || !value || !sigma || !normalized) return false;
  const float* kn = upload_f32(key_norm.first(n));
  const float* qn = upload_f32(query_norm.first(n));
  const float* cn = upload_f32(conv_norm.first(n));
  if (!kn || !qn || !cn) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  return launch_ple_norm_gate(key, hidden, value, kn, qn, cn, eps, inv_sqrt_d,
                              sigma, normalized, rows, streams, dim, stream);
}

bool ple_conv_out_dev(const float* hidden, const float* value,
                      const float* sigma, const float* normalized,
                      const float* hist, std::span<const float> conv_w,
                      float* out, int rows, int dim, int streams, int kernel,
                      int dilation) {
  if (rows < 0 || dim <= 0 || streams <= 0 || kernel <= 0 || dilation <= 0)
    return false;
  const uint64_t hc_dim = uint64_t(streams) * uint64_t(dim);
  if (hc_dim > 0x7fffffffULL) return false;
  const uint64_t wlen = uint64_t(kernel) * hc_dim;
  if (conv_w.size() < wlen) return false;
  const uint64_t hr = uint64_t(kernel - 1) * uint64_t(dilation);
  if (hr > 0x7fffffffULL) return false;
  if (rows == 0) return true;
  if (!hidden || !value || !sigma || !normalized || !out) return false;
  if (hr > 0 && !hist) return false;
  const float* cw = upload_f32(conv_w.first(wlen));
  if (!cw) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((hc_dim + kBlock - 1) / kBlock);
  ple_conv_out_kernel<<<grid, kBlock, 0, stream>>>(
      hidden, value, sigma, normalized, hist, cw, out, rows, dim, streams,
      kernel, dilation);
  return cudaGetLastError() == cudaSuccess;
}

bool ple_hist_update_dev(float* hist, const float* normalized, int rows,
                         int hist_rows, int hc_dim) {
  if (rows < 0 || hist_rows < 0 || hc_dim <= 0) return false;
  if (hc_dim > 0x7fffffff) return false;
  if (rows == 0 || hist_rows == 0) return true;
  if (!hist || !normalized) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const unsigned grid = unsigned((uint64_t(hc_dim) + kBlock - 1) / kBlock);
  ple_hist_update_kernel<<<grid, kBlock, 0, stream>>>(hist, normalized, rows,
                                                      hist_rows, hc_dim);
  return cudaGetLastError() == cudaSuccess;
}

bool qsa_pool_update_dev(const float* k_raw, float* raw, float* pooled,
                         std::span<const float> k_norm, float eps,
                         uint64_t start, int rows, int key_len, int pool,
                         int max_pools, float rope_base, int rot_dims) {
  if (rows < 0 || key_len <= 0 || pool <= 0 || max_pools <= 0 ||
      rope_base <= 0.0f || rot_dims < 0 || rot_dims > key_len)
    return false;
  const int dims = rot_dims ? rot_dims : key_len;
  if ((dims & 1) != 0) return false;
  if (k_norm.size() < size_t(key_len)) return false;
  const size_t smem = size_t(key_len) * sizeof(float);
  if (smem > size_t(kMaxSharedBytes)) return false;
  if (rows > 0) {
    if (start > UINT64_MAX - uint64_t(rows)) return false;
    if ((start + uint64_t(rows) - 1) / uint64_t(pool) >=
        uint64_t(max_pools))
      return false;
  }
  if (rows == 0) return true;
  if (!k_raw || !raw || !pooled) return false;
  const float* kn = upload_f32(k_norm.first(size_t(key_len)));
  if (!kn) return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  return launch_qsa_pool_update(k_raw, raw, pooled, kn, eps, start, rows,
                                key_len, pool, rope_base, rot_dims, smem,
                                stream);
}

bool qsa_select_dev(const float* q_roped, const float* pooled,
                    float* key_scores, int* key_ids, int* sel_pools,
                    int* n_sel_top, uint64_t start, int rows, int idx_heads,
                    int key_len, int pool, int top_k, int max_pools,
                    int nv_max, int max_sel, int pad) {
  if (rows < 0 || idx_heads <= 0 || key_len <= 0 || pool <= 0 || top_k <= 0 ||
      max_pools <= 0 || nv_max < 0 || max_sel <= 0)
    return false;
  if (pad <= 0 || (pad & (pad - 1)) != 0 || pad < nv_max) return false;
  if (rows > 0 && start > UINT64_MAX - uint64_t(rows)) return false;
  if (rows == 0) return true;
  if (!q_roped || !pooled || !sel_pools || !n_sel_top) return false;
  const float score_scale = 1.0f / sqrtf(float(key_len));
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  qsa_select_kernel<<<unsigned(rows), kBlock, 0, stream>>>(
      q_roped, pooled, key_scores, key_ids, sel_pools, n_sel_top, start,
      idx_heads, key_len, pool, top_k, max_pools, max_sel, pad, score_scale);
  return cudaGetLastError() == cudaSuccess;
}

bool qsa_attention_dev(const float* q_in, const void* k_cache,
                       const void* v_cache, bool kv_f16, bool kv_q8,
                       int head_dim, const int* sel_pools,
                       const int* n_sel_top, float* out, uint64_t start,
                       int rows, int n_heads_q, int n_heads_kv, int pool,
                       int max_sel, int max_cells, uint64_t n_slots,
                       float attn_scale) {
  if (rows < 0 || head_dim <= 0 || (head_dim & 31) != 0 || head_dim > 512 ||
      n_heads_q <= 0 || n_heads_kv <= 0 || n_heads_q % n_heads_kv != 0 ||
      pool <= 0 || max_sel <= 0 || max_cells <= 0 || n_slots == 0)
    return false;
  if (kv_f16 && kv_q8) return false;
  if (uint64_t(max_sel) * uint64_t(pool) + uint64_t(pool) >
      uint64_t(max_cells))
    return false;
  const size_t smem = size_t(4) * size_t(max_cells) * sizeof(float);
  if (smem > size_t(kMaxSharedBytes)) return false;
  if (rows == 0) return true;
  if (!q_in || !k_cache || !v_cache || !sel_pools || !n_sel_top || !out)
    return false;
  const cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const int mode = kv_q8 ? 2 : (kv_f16 ? 1 : 0);
  switch (mode) {
    case 1:
      return launch_qsa_attention_mode<1>(
          q_in, k_cache, v_cache, sel_pools, n_sel_top, out, start, rows,
          n_heads_q, n_heads_kv, pool, max_sel, max_cells, n_slots, head_dim,
          attn_scale, smem, stream);
    case 2:
      return launch_qsa_attention_mode<2>(
          q_in, k_cache, v_cache, sel_pools, n_sel_top, out, start, rows,
          n_heads_q, n_heads_kv, pool, max_sel, max_cells, n_slots, head_dim,
          attn_scale, smem, stream);
    default:
      return launch_qsa_attention_mode<0>(
          q_in, k_cache, v_cache, sel_pools, n_sel_top, out, start, rows,
          n_heads_q, n_heads_kv, pool, max_sel, max_cells, n_slots, head_dim,
          attn_scale, smem, stream);
  }
}

}  // namespace sonicboom::nn::cuda
