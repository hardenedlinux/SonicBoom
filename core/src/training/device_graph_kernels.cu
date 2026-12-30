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

// CUDA kernels of the training graph executor.
//
// The graphs are small (a ≤4-layer transformer over a 32-token sequence in the
// R6 milestone), so the training kernels are straightforward correctness-first
// kernels: one thread per output element, float accumulation where a reduction
// is involved, and no tiling. The hot fused adjoints are not here — they are
// the training module's own kernels (backward_internal.h), which this executor
// calls directly.
//
// Forward-mode kernels carry validated model data (the `.def` device graph) and
// follow these determinism rules. Every forward kernel this file launches obeys
// all five.
//
//   R1. No atomics, no split-K, no split reduction. Each output element has
//       exactly one owner: within a block, one thread's slot of the reduction,
//       or the single block that computes it.
//   R2. Fixed lane mapping L. The mapping of elements to lanes is a
//       compile-time constant (L = blockDim.x = kThreads, 256) or otherwise
//       independent of the tensor's T; lane i accumulates the elements
//       i, i+L, i+2L, ... in ascending index order. The combine is a fixed
//       shuffle/tree over fixed slots, never an order that depends on the row
//       length. Padding therefore contributes exact zeros and does not move any
//       other element's partial sum.
//   R3. A tensor-core contraction consumes K strictly in ascending order from
//       k=0 with a fixed k-step size (m16n8k8 steps k in 8s), so the
//       accumulation order is a function of K alone.
//   R4. Every mask and zeroing stays in place. A masked frame keeps its
//       -1e9 score, and a padded row is still reduced over the full bucket
//       width; the masked terms are exact zeros.
//   R5. No library call with a heuristic algorithm choice (cuBLAS, cuDNN) on
//       the Flow/HiFT path. Kernels are selected by the graph, not by a
//       vendor heuristic.
//
// Numerics profile: SONICBOOM_FIDELITY=strict selects plain FP32 FMA (no TF32)
// under the same rules; the default profile uses TF32 tensor-core GEMMs. The
// reduction kernels below are FP32 in both profiles (R1/R2 fix their order).
//
// Every buffer argument is a device pointer carried as the opaque uint64_t the
// training module already uses (training_internal.h), so no CUDA type leaves
// this translation unit.

#include "device_graph_kernels.h"

#include "../nn/cuda_resident.h"
#include "det_reduce.cuh"
#include "attn_flash.cuh"
#include "conv_tf32.cuh"
#include "gemm_tf32.cuh"
#include "../nn/cuda_stream.h"
#include <sonicboom/planner/device_glue.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace sonicboom::training::detail {

namespace dglue = sonicboom::planner::device_glue;

namespace {

inline cudaStream_t cur_stream() { return ::sonicboom::cuda::boom_current_stream(); }

template <typename T>
inline T* ptr(std::uint64_t h) { return reinterpret_cast<T*>(h); }

constexpr int kThreads = 256;
constexpr int kMaxRank = 8;

// The small per-node shape/stride arrays travel by value as kernel arguments
// (copied into the launch's parameter space), not as host pointers: a kernel
// cannot dereference host memory.
struct LayoutRef {
  std::int64_t dims[kMaxRank];
  std::int64_t strides_a[kMaxRank];
  std::int64_t strides_b[kMaxRank];
  std::int64_t rank;
  std::uint64_t mask;
};

LayoutRef make_layout(const std::int64_t* dims, const std::int64_t* a,
                      const std::int64_t* b, std::int64_t rank,
                      std::uint64_t mask = 0) {
  LayoutRef l{};
  l.rank = rank;
  l.mask = mask;
  for (std::int64_t i = 0; i < rank && i < kMaxRank; ++i) {
    l.dims[i] = dims[i];
    l.strides_a[i] = a != nullptr ? a[i] : 0;
    l.strides_b[i] = b != nullptr ? b[i] : 0;
  }
  return l;
}

inline int grid_for(std::int64_t n) {
  const std::int64_t blocks = (n + kThreads - 1) / kThreads;
  return static_cast<int>(blocks > 65535 ? 65535 : (blocks < 1 ? 1 : blocks));
}

template <typename Op>
__device__ inline double block_reduce(double v, double* sh, Op op) {
  const int tid = threadIdx.x;
  sh[tid] = v;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (tid < off)
      sh[tid] = op(sh[tid], sh[tid + off]);
    __syncthreads();
  }
  return sh[0];
}

struct AddOp {
  __device__ double operator()(double a, double b) const { return a + b; }
};
struct MaxOp {
  __device__ double operator()(double a, double b) const { return fmax(a, b); }
};
// --- forward kernels --------------------------------------------------------

__global__ void index_select_kernel(float* __restrict__ out,
                                    const float* __restrict__ table,
                                    const int32_t* __restrict__ ids,
                                    std::int64_t rows, std::int64_t dim) {
  const std::int64_t total = rows * dim;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / dim;
    const std::int64_t c = i % dim;
    out[i] = table[static_cast<std::int64_t>(ids[r]) * dim + c];
  }
}

__global__ void matmul_kernel(float* __restrict__ c,
                              const float* __restrict__ a,
                              const float* __restrict__ b, std::int64_t m,
                              std::int64_t k, std::int64_t n) {
  const std::int64_t total = m * n;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / n;
    const std::int64_t col = i % n;
    double s = 0.0;
    det_mma_k_ascending<1>(k, [&](std::int64_t j) {
      s += static_cast<double>(a[r * k + j]) *
           static_cast<double>(b[j * n + col]);
    });
    c[i] = static_cast<float>(s);
  }
}

// The reference matmul with B held in its storage dtype (a frozen weight bound
// as bf16). Widening is exact, so the double-accumulated sum is bit for bit
// the float32-weight product -- the storage dtype changes the bytes read, not
// the arithmetic.
__global__ void matmul_bf16_kernel(float* __restrict__ c,
                                   const float* __restrict__ a,
                                   const __nv_bfloat16* __restrict__ b,
                                   std::int64_t m, std::int64_t k,
                                   std::int64_t n) {
  const std::int64_t total = m * n;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / n;
    const std::int64_t col = i % n;
    double s = 0.0;
    det_mma_k_ascending<1>(k, [&](std::int64_t j) {
      s += static_cast<double>(a[r * k + j]) *
           static_cast<double>(__bfloat162float(b[j * n + col]));
    });
    c[i] = static_cast<float>(s);
  }
}

// c[m, n] = a[m, k] @ b[n, k]^T, the LM-head projection with the embedding
// table stored row-major [n, k]. Double accumulation in ascending k (the
// strict reference order); BF16B widens a frozen bf16 table exactly.
template <bool BF16B = false>
__global__ void matmul_nt_kernel(float* __restrict__ c,
                                 const float* __restrict__ a,
                                 const void* __restrict__ b, std::int64_t m,
                                 std::int64_t k, std::int64_t n) {
  const float* __restrict__ b_f32 =
      BF16B ? nullptr : static_cast<const float*>(b);
  const __nv_bfloat16* __restrict__ b_bf16 =
      BF16B ? static_cast<const __nv_bfloat16*>(b) : nullptr;
  const std::int64_t total = m * n;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / n;
    const std::int64_t col = i % n;
    double s = 0.0;
    det_mma_k_ascending<1>(k, [&](std::int64_t j) {
      const double bv =
          BF16B ? static_cast<double>(__bfloat162float(b_bf16[col * k + j]))
                : static_cast<double>(b_f32[col * k + j]);
      s += static_cast<double>(a[r * k + j]) * bv;
    });
    c[i] = static_cast<float>(s);
  }
}

// One block per row of a chunk: the row's NLL goes to `row_loss`; a target
// outside [0, cols) (including the -100 ignore convention) contributes zero
// and is excluded from the mean's denominator.
__global__ void lm_ce_row_kernel(const float* __restrict__ logits,
                                 const int32_t* __restrict__ targets,
                                 float* __restrict__ row_loss,
                                 std::int64_t cols) {
  __shared__ double sh_max[kThreads];
  __shared__ double sh_sum[kThreads];
  const std::int64_t r = blockIdx.x;
  const float* x = logits + r * cols;
  const int32_t t = targets[r];
  if (t < 0 || t >= cols) {
    if (threadIdx.x == 0) row_loss[r] = 0.0f;
    return;
  }
  double m = -INFINITY;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    m = fmax(m, static_cast<double>(x[c]));
  m = block_reduce(m, sh_max, MaxOp{});
  __syncthreads();
  double s = 0.0;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    s += exp(static_cast<double>(x[c]) - m);
  const double sum = block_reduce(s, sh_sum, AddOp{});
  if (threadIdx.x == 0)
    row_loss[r] = static_cast<float>(m + log(sum) - static_cast<double>(x[t]));
}

__global__ void lm_ce_count_kernel(const int32_t* __restrict__ targets,
                                   int32_t* __restrict__ out,
                                   std::int64_t rows, std::int64_t cols) {
  __shared__ double sh[kThreads];
  double c = 0.0;
  for (std::int64_t r = threadIdx.x; r < rows; r += blockDim.x) {
    const int32_t t = targets[r];
    c += (t >= 0 && t < cols) ? 1.0 : 0.0;
  }
  const double valid = block_reduce(c, sh, AddOp{});
  if (threadIdx.x == 0) out[0] = static_cast<int32_t>(valid);
}

__global__ void lm_ce_mean_kernel(const float* __restrict__ row_loss,
                                  const int32_t* __restrict__ targets,
                                  float* __restrict__ loss, std::int64_t rows,
                                  std::int64_t cols) {
  __shared__ double sh[kThreads];
  __shared__ double sh_count[kThreads];
  double s = 0.0;
  double count = 0.0;
  for (std::int64_t r = threadIdx.x; r < rows; r += blockDim.x) {
    s += static_cast<double>(row_loss[r]);
    const int32_t t = targets[r];
    count += (t >= 0 && t < cols) ? 1.0 : 0.0;
  }
  const double total = block_reduce(s, sh, AddOp{});
  const double valid = block_reduce(count, sh_count, AddOp{});
  if (threadIdx.x == 0) {
    const double denom = valid > 0.0 ? valid : 1.0;
    loss[0] = static_cast<float>(total / denom);
  }
}

// In-place CE backward for one chunk: logits[r, c] becomes
// (softmax(logits)[r, c] - onehot(target)) * seed / max(valid, 1).
__global__ void lm_ce_bwd_kernel(float* __restrict__ logits,
                                 const int32_t* __restrict__ targets,
                                 const int32_t* __restrict__ valid_count,
                                 const float* __restrict__ seed,
                                 std::int64_t cols) {
  __shared__ double sh_max[kThreads];
  __shared__ double sh_sum[kThreads];
  const std::int64_t r = blockIdx.x;
  float* x = logits + r * cols;
  const int32_t t = targets[r];
  if (t < 0 || t >= cols) {
    for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x) x[c] = 0.0f;
    return;
  }
  double m = -INFINITY;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    m = fmax(m, static_cast<double>(x[c]));
  m = block_reduce(m, sh_max, MaxOp{});
  __syncthreads();
  double s = 0.0;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    s += exp(static_cast<double>(x[c]) - m);
  const double sum = block_reduce(s, sh_sum, AddOp{});
  __syncthreads();
  const int32_t valid = *valid_count;
  const double scale = static_cast<double>(*seed) /
                       static_cast<double>(valid > 0 ? valid : 1);
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    double p = exp(static_cast<double>(x[c]) - m) / sum;
    if (c == t) p -= 1.0;
    x[c] = static_cast<float>(p * scale);
  }
}

__global__ void bmm_kernel(float* __restrict__ c, const float* __restrict__ a,
                           const float* __restrict__ b, std::int64_t batch,
                           std::int64_t m, std::int64_t k, std::int64_t n) {
  const std::int64_t per = m * n;
  const std::int64_t total = batch * per;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t bi = i / per;
    const std::int64_t r = (i % per) / n;
    const std::int64_t col = i % n;
    const float* ab = a + bi * m * k;
    const float* bb = b + bi * k * n;
    double s = 0.0;
    det_mma_k_ascending<1>(k, [&](std::int64_t j) {
      s += static_cast<double>(ab[r * k + j]) *
           static_cast<double>(bb[j * n + col]);
    });
    c[i] = static_cast<float>(s);
  }
}

// --- forward-mode GEMM/BMM --------------------------------------------------
//
// A forward-mode graph (an inference estimator, or a traced forward written by
// a binding) has to be fast and its valid output bytes have to be independent
// of how the sequence is padded to a larger bucket. The naive kernels above
// satisfy the second property but run at a few percent of peak (one thread per
// output, double accumulation). These tiled kernels keep the property with f32
// accumulation in a strictly ascending k order — the tile boundaries and the
// row count never enter the sum — and are used only from a Forward-mode graph:
// the training kernels and their goldens are untouched.
constexpr int kGemmBM = 128;
constexpr int kGemmBN = 128;
constexpr int kGemmBK = 16;
constexpr int kGemmTM = 8;
constexpr int kGemmTN = 8;

// BF16B loads B (a frozen weight bound in its storage dtype) from bfloat16
// global memory and widens it in the staging copy; the widened values are
// exactly the float32 the store's conversion would produce, so the f32 FMA
// order and the result are unchanged.
template <bool TA, bool TB, bool BF16B = false>
__device__ __forceinline__ void gemm_tile_body(
    float* __restrict__ c, const float* __restrict__ a,
    const void* __restrict__ b, const float* __restrict__ bias,
    std::int64_t m, std::int64_t k, std::int64_t n, float alpha, float beta,
    int bias_full) {
  const float* __restrict__ b_f32 =
      BF16B ? nullptr : static_cast<const float*>(b);
  const __nv_bfloat16* __restrict__ b_bf16 =
      BF16B ? static_cast<const __nv_bfloat16*>(b) : nullptr;
  __shared__ float as[kGemmBM * kGemmBK];
  __shared__ float bs[kGemmBK * kGemmBN];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.y) * kGemmBM;
  const std::int64_t col0 = static_cast<std::int64_t>(blockIdx.x) * kGemmBN;
  float acc[kGemmTM][kGemmTN];
#pragma unroll
  for (int i = 0; i < kGemmTM; ++i)
#pragma unroll
    for (int j = 0; j < kGemmTN; ++j) acc[i][j] = 0.0f;
  det_mma_k_ascending<kGemmBK>(k, [&](std::int64_t k0) {
    for (int idx = threadIdx.x; idx < kGemmBM * kGemmBK; idx += blockDim.x) {
      const int r = idx / kGemmBK;
      const int kk = idx % kGemmBK;
      const std::int64_t gr = row0 + r;
      const std::int64_t gk = k0 + kk;
      float v = 0.0f;
      if (gr < m && gk < k) v = TA ? a[gk * m + gr] : a[gr * k + gk];
      as[idx] = v;
    }
    for (int idx = threadIdx.x; idx < kGemmBK * kGemmBN; idx += blockDim.x) {
      const int kk = idx / kGemmBN;
      const int cc = idx % kGemmBN;
      const std::int64_t gk = k0 + kk;
      const std::int64_t gc = col0 + cc;
      float v = 0.0f;
      if (gk < k && gc < n) {
        if constexpr (BF16B)
          v = __bfloat162float(TB ? b_bf16[gc * k + gk] : b_bf16[gk * n + gc]);
        else
          v = TB ? b_f32[gc * k + gk] : b_f32[gk * n + gc];
      }
      bs[idx] = v;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kGemmBK; ++kk) {
      float ar[kGemmTM];
      float br[kGemmTN];
#pragma unroll
      for (int i = 0; i < kGemmTM; ++i) ar[i] = as[(ty * kGemmTM + i) * kGemmBK + kk];
#pragma unroll
      for (int j = 0; j < kGemmTN; ++j) br[j] = bs[kk * kGemmBN + tx * kGemmTN + j];
#pragma unroll
      for (int i = 0; i < kGemmTM; ++i)
#pragma unroll
        for (int j = 0; j < kGemmTN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  });
#pragma unroll
  for (int i = 0; i < kGemmTM; ++i) {
    const std::int64_t gr = row0 + ty * kGemmTM + i;
    if (gr >= m) continue;
#pragma unroll
    for (int j = 0; j < kGemmTN; ++j) {
      const std::int64_t gc = col0 + tx * kGemmTN + j;
      if (gc >= n) continue;
      float v = alpha * acc[i][j];
      if (bias != nullptr)
        v += beta * (bias_full != 0 ? bias[gr * n + gc] : bias[gc]);
      c[gr * n + gc] = v;
    }
  }
}

template <bool TA, bool TB, bool BF16B = false>
__global__ void gemm_tiled_kernel(float* __restrict__ c,
                                  const float* __restrict__ a,
                                  const void* __restrict__ b,
                                  const float* __restrict__ bias,
                                  std::int64_t m, std::int64_t k, std::int64_t n,
                                  float alpha, float beta, int bias_full) {
  gemm_tile_body<TA, TB, BF16B>(c, a, b, bias, m, k, n, alpha, beta, bias_full);
}

template <bool TB>
__global__ void bmm_tiled_kernel(float* __restrict__ c,
                                 const float* __restrict__ a,
                                 const float* __restrict__ b, std::int64_t m,
                                 std::int64_t k, std::int64_t n) {
  const std::int64_t z = blockIdx.z;
  gemm_tile_body<false, TB>(c + z * m * n, a + z * m * k,
                            b + z * (TB ? n * k : k * n), nullptr, m, k, n,
                            1.0f, 0.0f, 0);
}

__global__ void embedding_kernel(float* __restrict__ out,
                                 const int32_t* __restrict__ ids,
                                 const float* __restrict__ table,
                                 std::int64_t rows, std::int64_t dim) {
  const std::int64_t total = rows * dim;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / dim;
    const std::int64_t col = i % dim;
    out[i] = table[static_cast<std::int64_t>(ids[r]) * dim + col];
  }
}

__global__ void embedding_bf16_kernel(float* __restrict__ out,
                                      const int32_t* __restrict__ ids,
                                      const __nv_bfloat16* __restrict__ table,
                                      std::int64_t rows, std::int64_t dim) {
  const std::int64_t total = rows * dim;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += stride) {
    const std::int64_t r = i / dim;
    const std::int64_t col = i % dim;
    out[i] =
        __bfloat162float(table[static_cast<std::int64_t>(ids[r]) * dim + col]);
  }
}

// out[o] = in[sum_d unravel(o, dims)[d] * strides_a[d]], where strides_a[d] is
// the source stride of output axis d (0 on an axis the source broadcasts).
__global__ void permute_kernel(float* __restrict__ out,
                               const float* __restrict__ in, LayoutRef l,
                               std::int64_t out_numel) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += stride) {
    std::int64_t rem = o;
    std::int64_t off = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      off += idx * l.strides_a[d];
    }
    out[o] = in[off];
  }
}

__global__ void softmax_kernel(float* __restrict__ out,
                               const float* __restrict__ in, std::int64_t cols) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const float* x = in + r * cols;
  float* y = out + r * cols;

  const float m =
      det_lane_max<kThreads>(sh, cols, [&](std::int64_t c) { return x[c]; });
  __syncthreads();

  const float sum = det_lane_reduce<kThreads>(
      sh, cols, [&](std::int64_t c) { return expf(x[c] - m); });

  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    y[c] = expf(x[c] - m) / sum;
}

__global__ void rms_norm_kernel(float* __restrict__ out,
                                const float* __restrict__ x,
                                const float* __restrict__ w,
                                std::int64_t dim, float eps) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const float* xr = x + r * dim;
  float* yr = out + r * dim;

  const float ss = det_lane_reduce<kThreads>(
      sh, dim, [&](std::int64_t d) { return xr[d] * xr[d]; });
  const float rinv = 1.0f / sqrtf(ss / static_cast<float>(dim) + eps);
  for (std::int64_t d = threadIdx.x; d < dim; d += blockDim.x)
    yr[d] = xr[d] * rinv * w[d];
}

__global__ void silu_mul_kernel(float* __restrict__ out,
                                const float* __restrict__ g,
                                const float* __restrict__ u,
                                std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    const float gi = g[i];
    const float sig = 1.0f / (1.0f + expf(-gi));
    out[i] = gi * sig * u[i];
  }
}

__global__ void relu_kernel(float* __restrict__ out,
                            const float* __restrict__ in, std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    // The same expression as the CPU interpreter's relu_kernel, so the two
    // paths agree bit for bit (a negative zero becomes +0).
    out[i] = in[i] > 0.0f ? in[i] : 0.0f;
  }
}

__global__ void ce_row_kernel(const float* __restrict__ logits,
                              const int32_t* __restrict__ targets,
                              float* __restrict__ row_loss, std::int64_t cols) {
  __shared__ double sh_max[kThreads];
  __shared__ double sh_sum[kThreads];
  const std::int64_t r = blockIdx.x;
  const float* x = logits + r * cols;

  double m = -INFINITY;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    m = fmax(m, static_cast<double>(x[c]));
  m = block_reduce(m, sh_max, MaxOp{});
  __syncthreads();

  double s = 0.0;
  for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    s += exp(static_cast<double>(x[c]) - m);
  const double sum = block_reduce(s, sh_sum, AddOp{});

  if (threadIdx.x == 0) {
    const std::int32_t t = targets[r];
    // A negative target is the ignore_index (-100) convention: the row has no
    // label, contributes no loss, and is left out of the mean's denominator.
    row_loss[r] = t < 0 ? 0.0f
                        : static_cast<float>(m + log(sum) -
                                             static_cast<double>(x[t]));
  }
}

// The mean over the labelled rows. row_loss already holds 0 for an ignored
// row, so the sum is unchanged; the denominator is the valid count (at least
// one, so an all-ignored batch yields 0 rather than a division by zero).
// With every row labelled the denominator is `rows` and the result is
// bit-identical to the unweighted mean.
__global__ void ce_mean_kernel(const float* __restrict__ row_loss,
                               const int32_t* __restrict__ targets,
                               float* __restrict__ loss, std::int64_t rows) {
  __shared__ double sh[kThreads];
  __shared__ double sh_count[kThreads];
  double s = 0.0;
  double count = 0.0;
  for (std::int64_t r = threadIdx.x; r < rows; r += blockDim.x) {
    s += static_cast<double>(row_loss[r]);
    count += targets[r] >= 0 ? 1.0 : 0.0;
  }
  const double total = block_reduce(s, sh, AddOp{});
  const double valid = block_reduce(count, sh_count, AddOp{});
  if (threadIdx.x == 0) {
    const double denom = valid > 0.0 ? valid : 1.0;
    loss[0] = static_cast<float>(total / denom);
  }
}

template <bool kMul>
__global__ void ewise_bcast_kernel(float* __restrict__ out,
                                   const float* __restrict__ a,
                                   const float* __restrict__ b, LayoutRef l,
                                   std::int64_t out_numel) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += stride) {
    std::int64_t rem = o;
    std::int64_t oa = 0;
    std::int64_t ob = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      oa += idx * l.strides_a[d];
      ob += idx * l.strides_b[d];
    }
    out[o] = kMul ? a[oa] * b[ob] : a[oa] + b[ob];
  }
}

// One thread per output element: walks the reduced subspace in input order.
__global__ void reduce_sum_kernel(float* __restrict__ out,
                                  const float* __restrict__ in, LayoutRef l,
                                  std::int64_t out_numel) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += stride) {
    std::int64_t idx[kMaxRank];
    std::int64_t red[kMaxRank];
    std::int64_t nred = 0;
    std::int64_t rem = o;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      if ((l.mask >> d) & 1u) {
        idx[d] = 0;
        red[nred++] = d;
      } else {
        idx[d] = rem % l.dims[d];
        rem /= l.dims[d];
      }
    }
    std::int64_t red_total = 1;
    for (std::int64_t k = 0; k < nred; ++k)
      red_total *= l.dims[red[k]];

    double s = 0.0;
    det_mma_k_ascending<1>(red_total, [&](std::int64_t t) {
      std::int64_t tt = t;
      for (std::int64_t k = 0; k < nred; ++k) {
        idx[red[k]] = tt % l.dims[red[k]];
        tt /= l.dims[red[k]];
      }
      std::int64_t off = 0;
      for (std::int64_t d = 0; d < l.rank; ++d)
        off += idx[d] * l.strides_a[d];
      s += static_cast<double>(in[off]);
    });
    out[o] = static_cast<float>(s);
  }
}

__global__ void adamw_kernel(float* __restrict__ p_out, float* __restrict__ m1_out,
                             float* __restrict__ m2_out,
                             const float* __restrict__ p,
                             const float* __restrict__ g,
                             const float* __restrict__ m1,
                             const float* __restrict__ m2,
                             const int32_t* __restrict__ step, std::int64_t n,
                             const float* __restrict__ lr_dev, double lr,
                             double beta1, double beta2, double eps,
                             double weight_decay) {
  // lr_dev, when non-null, is the lr-input form: the rate is read on the
  // device and the host scalar is unused.
  const double rate =
      lr_dev ? static_cast<double>(lr_dev[0]) : lr;
  const double t = static_cast<double>(step[0]);
  const double bc1 = 1.0 / (1.0 - std::pow(beta1, t));
  const double bc2 = 1.0 / (1.0 - std::pow(beta2, t));
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    const double gi = static_cast<double>(g[i]);
    const double mi = beta1 * static_cast<double>(m1[i]) + (1.0 - beta1) * gi;
    const double vi =
        beta2 * static_cast<double>(m2[i]) + (1.0 - beta2) * gi * gi;
    m1_out[i] = static_cast<float>(mi);
    m2_out[i] = static_cast<float>(vi);
    const double mh = mi * bc1;
    const double vh = vi * bc2;
    const double update = rate * (mh / (std::sqrt(vh) + eps) +
                                  weight_decay * static_cast<double>(p[i]));
    p_out[i] = static_cast<float>(static_cast<double>(p[i]) - update);
  }
}

// sum(x^2): one pass over the tensor, a block reduction in double, then one
// atomic per block into the caller's double accumulator.
__global__ void sumsq_kernel(const float* __restrict__ x, std::int64_t n,
                             double* __restrict__ acc) {
  __shared__ double sh[kThreads];
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  double s = 0.0;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    const double v = static_cast<double>(x[i]);
    s += v * v;
  }
  s = block_reduce(s, sh, AddOp{});
  if (threadIdx.x == 0) atomicAdd(acc, s);
}

// --- packed-parameter optimizer ---------------------------------------------

// The squared L2 norm of the packed accumulator region scaled by INV (the
// macro-batch mean gradient, exactly what the traced optimizer clips): one
// deterministic lane reduction over the whole array, so the clipping
// decision below sees the same value on every run of the same macro-batch.
__global__ void packed_norm_kernel(const float* __restrict__ g,
                                   std::int64_t n, float inv,
                                   float* __restrict__ sumsq) {
  __shared__ float sh[kThreads];
  const float s = det_lane_reduce<kThreads>(sh, n, [&](std::int64_t i) {
    const float v = g[i] * inv;
    return v * v;
  });
  if (threadIdx.x == 0) *sumsq = s;
}

// The clip decision: one thread, the per-tensor clip_grad_norm formula
// (the norm and the division in double).
__global__ void packed_scale_kernel(const float* __restrict__ sumsq,
                                    float max_norm,
                                    float* __restrict__ scale) {
  const double norm = std::sqrt(static_cast<double>(sumsq[0]));
  const double m = static_cast<double>(max_norm);
  *scale = norm > m ? static_cast<float>(m / (norm + 1e-6)) : 1.0f;
}

// One AdamW pass over the packed parameter, accumulator, gradient and moment
// arrays: the per-element arithmetic of adamw_kernel with INV folded into the
// gradient and the clip scale applied exactly as scale_copy_kernel applies
// it. The accumulator is zeroed in the same pass, so the next macro-batch
// starts from zero without a second sweep.
__global__ void packed_adamw_kernel(float* __restrict__ p,
                                    float* __restrict__ g,
                                    float* __restrict__ m1,
                                    float* __restrict__ m2, std::int64_t n,
                                    std::int32_t step, double rate, float inv,
                                    double beta1, double beta2, double eps,
                                    double weight_decay,
                                    const float* __restrict__ scale) {
  const double t = static_cast<double>(step);
  const double bc1 = 1.0 / (1.0 - std::pow(beta1, t));
  const double bc2 = 1.0 / (1.0 - std::pow(beta2, t));
  const float sc = *scale;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    const float gs = g[i] * inv;
    const float gc =
        sc == 1.0f
            ? gs
            : static_cast<float>(static_cast<double>(gs) *
                                 static_cast<double>(sc));
    const double gi = static_cast<double>(gc);
    const double mi = beta1 * static_cast<double>(m1[i]) + (1.0 - beta1) * gi;
    const double vi =
        beta2 * static_cast<double>(m2[i]) + (1.0 - beta2) * gi * gi;
    m1[i] = static_cast<float>(mi);
    m2[i] = static_cast<float>(vi);
    const double mh = mi * bc1;
    const double vh = vi * bc2;
    const double update = rate * (mh / (std::sqrt(vh) + eps) +
                                  weight_decay * static_cast<double>(p[i]));
    p[i] = static_cast<float>(static_cast<double>(p[i]) - update);
    g[i] = 0.0f;
  }
}

__global__ void scale_copy_kernel(float* __restrict__ out,
                                  const float* __restrict__ in,
                                  std::int64_t n, double scale) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += stride) {
    // scale == 1.0 is the no-clip case: copy so the values stay bit-exact.
    out[i] = scale == 1.0 ? in[i]
                          : static_cast<float>(static_cast<double>(in[i]) * scale);
  }
}

// --- forward-mode primitive kernels (round 25) ------------------------------

__global__ void conv1d_kernel(float* __restrict__ out,
                              const float* __restrict__ x,
                              const float* __restrict__ w,
                              const float* __restrict__ bias, std::int64_t B,
                              std::int64_t C, std::int64_t L, std::int64_t O,
                              std::int64_t K, std::int64_t Lout,
                              std::int64_t stride, std::int64_t padding,
                              std::int64_t dilation, std::int64_t groups) {
  const std::int64_t total = B * O * Lout;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t cpg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t l = i % Lout;
    const std::int64_t o = (i / Lout) % O;
    const std::int64_t b = i / (Lout * O);
    const std::int64_t c0 = (o / opg) * cpg;
    float acc = 0.0f;
    det_mma_k_ascending<1>(cpg, [&](std::int64_t c) {
      const float* xr = x + (b * C + c0 + c) * L;
      const float* wr = w + (o * cpg + c) * K;
      det_mma_k_ascending<1>(K, [&](std::int64_t k) {
        const std::int64_t pos = l * stride - padding + k * dilation;
        if (pos >= 0 && pos < L)
          acc = fmaf(xr[pos], wr[k], acc);
      });
    });
    if (bias != nullptr) acc += bias[o];
    out[i] = acc;
  }
}

// Kahan-compensated direct conv1d: the same output-per-thread geometry and
// ascending (channel, tap) order as conv1d_kernel, with each product added
// through a compensation term. One accumulator per output element (R1/R2).
__global__ void conv1d_kahan_kernel(float* __restrict__ out,
                                    const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    const float* __restrict__ bias,
                                    std::int64_t B, std::int64_t C,
                                    std::int64_t L, std::int64_t O,
                                    std::int64_t K, std::int64_t Lout,
                                    std::int64_t stride, std::int64_t padding,
                                    std::int64_t dilation,
                                    std::int64_t groups) {
  const std::int64_t total = B * O * Lout;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t cpg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t l = i % Lout;
    const std::int64_t o = (i / Lout) % O;
    const std::int64_t b = i / (Lout * O);
    const std::int64_t c0 = (o / opg) * cpg;
    float acc = 0.0f;
    float comp = 0.0f;
    det_mma_k_ascending<1>(cpg, [&](std::int64_t c) {
      const float* xr = x + (b * C + c0 + c) * L;
      const float* wr = w + (o * cpg + c) * K;
      det_mma_k_ascending<1>(K, [&](std::int64_t k) {
        const std::int64_t pos = l * stride - padding + k * dilation;
        if (pos >= 0 && pos < L) {
          const float y = xr[pos] * wr[k] - comp;
          const float t = acc + y;
          comp = (t - acc) - y;
          acc = t;
        }
      });
    });
    if (bias != nullptr) acc += bias[o];
    out[i] = acc;
  }
}

// Grouped 2-D convolution, NCHW layout. One thread per output element and a
// fixed ascending (channel, kh, kw) accumulation order (R1/R2/R3).
__global__ void conv2d_kernel(float* __restrict__ out,
                              const float* __restrict__ x,
                              const float* __restrict__ w,
                              const float* __restrict__ bias, std::int64_t B,
                              std::int64_t C, std::int64_t H,
                              std::int64_t W, std::int64_t O,
                              std::int64_t kH, std::int64_t kW,
                              std::int64_t Hout, std::int64_t Wout,
                              std::int64_t sH, std::int64_t sW,
                              std::int64_t pH, std::int64_t pW,
                              std::int64_t dH, std::int64_t dW,
                              std::int64_t groups) {
  const std::int64_t total = B * O * Hout * Wout;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t cpg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t ow = i % Wout;
    const std::int64_t oh = (i / Wout) % Hout;
    const std::int64_t o = (i / (Wout * Hout)) % O;
    const std::int64_t b = i / (Wout * Hout * O);
    const std::int64_t c0 = (o / opg) * cpg;
    float acc = 0.0f;
    det_mma_k_ascending<1>(cpg, [&](std::int64_t c) {
      const float* xr = x + ((b * C + c0 + c) * H) * W;
      const float* wr = w + ((o * cpg + c) * kH) * kW;
      det_mma_k_ascending<1>(kH, [&](std::int64_t kh) {
        const std::int64_t ih = oh * sH - pH + kh * dH;
        if (ih < 0 || ih >= H) return;
        det_mma_k_ascending<1>(kW, [&](std::int64_t kw) {
          const std::int64_t iw = ow * sW - pW + kw * dW;
          if (iw < 0 || iw >= W) return;
          acc = fmaf(xr[ih * W + iw], wr[kh * kW + kw], acc);
        });
      });
    });
    if (bias != nullptr) acc += bias[o];
    out[i] = acc;
  }
}

// Grouped transposed 2-D convolution, NCHW layout, dilation 1. Output-gather
// with a fixed ascending (channel, kh, kw) accumulation order.
__global__ void conv_transpose2d_kernel(float* __restrict__ out,
                                        const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        const float* __restrict__ bias,
                                        std::int64_t B, std::int64_t C,
                                        std::int64_t H, std::int64_t W,
                                        std::int64_t O, std::int64_t kH,
                                        std::int64_t kW, std::int64_t Hout,
                                        std::int64_t Wout, std::int64_t sH,
                                        std::int64_t sW, std::int64_t pH,
                                        std::int64_t pW,
                                        std::int64_t groups) {
  const std::int64_t total = B * O * Hout * Wout;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t ipg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t ow = i % Wout;
    const std::int64_t oh = (i / Wout) % Hout;
    const std::int64_t oc = (i / (Wout * Hout)) % O;
    const std::int64_t b = i / (Wout * Hout * O);
    const std::int64_t g = oc / opg;
    const std::int64_t ocg = oc % opg;
    float acc = 0.0f;
    det_mma_k_ascending<1>(ipg, [&](std::int64_t icl) {
      const std::int64_t ic = g * ipg + icl;
      const float* xr = x + ((b * C + ic) * H) * W;
      const float* wr = w + ((ic * opg + ocg) * kH) * kW;
      det_mma_k_ascending<1>(kH, [&](std::int64_t kh) {
        const std::int64_t t = oh + pH - kh;
        if (t < 0 || t % sH != 0) return;
        const std::int64_t ih = t / sH;
        if (ih >= H) return;
        det_mma_k_ascending<1>(kW, [&](std::int64_t kw) {
          const std::int64_t u = ow + pW - kw;
          if (u < 0 || u % sW != 0) return;
          const std::int64_t iw = u / sW;
          if (iw >= W) return;
          acc = fmaf(xr[ih * W + iw], wr[kh * kW + kw], acc);
        });
      });
    });
    if (bias != nullptr) acc += bias[oc];
    out[i] = acc;
  }
}

struct PadRef {
  std::int64_t out_dims[kMaxRank];
  std::int64_t in_dims[kMaxRank];
  std::int64_t in_strides[kMaxRank];
  std::int64_t begins[kMaxRank];
  std::int64_t rank;
};

__global__ void pad_kernel(float* __restrict__ out, const float* __restrict__ in,
                           PadRef p, std::int64_t out_numel, float value) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t src = 0;
    bool inside = true;
    for (std::int64_t d = p.rank - 1; d >= 0; --d) {
      const std::int64_t c = rem % p.out_dims[d];
      rem /= p.out_dims[d];
      const std::int64_t s = c - p.begins[d];
      if (s < 0 || s >= p.in_dims[d]) {
        inside = false;
        break;
      }
      src += s * p.in_strides[d];
    }
    out[o] = inside ? in[src] : value;
  }
}

struct RepeatRef {
  std::int64_t out_dims[kMaxRank];
  std::int64_t in_strides[kMaxRank];
  std::int64_t rank;
  std::int64_t axis;
  std::int64_t repeats;
};

__global__ void repeat_interleave_kernel(float* __restrict__ out,
                                         const float* __restrict__ in,
                                         RepeatRef r, std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t src = 0;
    for (std::int64_t d = r.rank - 1; d >= 0; --d) {
      std::int64_t c = rem % r.out_dims[d];
      rem /= r.out_dims[d];
      if (d == r.axis) c /= r.repeats;
      src += c * r.in_strides[d];
    }
    out[o] = in[src];
  }
}

struct ConcatRef {
  std::int64_t in_dims[kMaxRank];
  std::int64_t out_strides[kMaxRank];
  std::int64_t rank;
  std::int64_t axis;
  std::int64_t axis_offset;
};

__global__ void concat_part_kernel(float* __restrict__ out,
                                   const float* __restrict__ in, ConcatRef r,
                                   std::int64_t in_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < in_numel; i += step) {
    std::int64_t rem = i;
    std::int64_t dst = 0;
    for (std::int64_t d = r.rank - 1; d >= 0; --d) {
      const std::int64_t c = rem % r.in_dims[d];
      rem /= r.in_dims[d];
      const std::int64_t oc = d == r.axis ? c + r.axis_offset : c;
      dst += oc * r.out_strides[d];
    }
    out[dst] = in[i];
  }
}

__global__ void layer_norm_kernel(float* __restrict__ out,
                                  const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  const float* __restrict__ b,
                                  std::int64_t dim, float eps) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const float* xr = x + r * dim;
  float* yr = out + r * dim;

  const float mean = det_lane_reduce<kThreads>(
                         sh, dim, [&](std::int64_t d) { return xr[d]; }) /
                     static_cast<float>(dim);
  __syncthreads(); // every thread has read sh[0] before the second reduction

  const float var = det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
                      const float t = xr[d] - mean;
                      return t * t;
                    }) / static_cast<float>(dim);
  const float inv = 1.0f / sqrtf(var + eps);

  for (std::int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float y = (xr[d] - mean) * inv;
    if (w != nullptr) y *= w[d];
    if (b != nullptr) y += b[d];
    yr[d] = y;
  }
}

__global__ void l2_normalize_kernel(float* __restrict__ out,
                                    const float* __restrict__ in,
                                    std::int64_t numel, std::int64_t dim,
                                    std::int64_t inner, float eps) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < numel; i += step) {
    const std::int64_t slot = (i / inner) % dim;
    const std::int64_t base = i - slot * inner;
    float ss = 0.0f;
    det_mma_k_ascending<1>(dim, [&](std::int64_t k) {
      const float v = in[base + k * inner];
      ss += v * v;
    });
    const float denom = fmaxf(sqrtf(ss), eps);
    out[i] = in[i] / denom;
  }
}

__device__ float unary_dev(int kind, float v) {
  switch (kind) {
  case 0: // Sin
    return sinf(v);
  case 1: // Cos
    return cosf(v);
  case 2: // Tanh
    return tanhf(v);
  case 3: // Exp
    return expf(v);
  case 4: // Sqrt
    return sqrtf(v);
  case 5: { // Mish
    const float sp = v > 20.0f ? v : log1pf(expf(v));
    return v * tanhf(sp);
  }
  case 6: // GeluExact
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
  case 7: // GeluTanh
    return 0.5f * v *
           (1.0f +
            tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  case 8: // Sigmoid
    return 1.0f / (1.0f + expf(-v));
  case 9: // Silu
    return v / (1.0f + expf(-v));
  case 10: // Elu (alpha = 1)
    return v > 0.0f ? v : expm1f(v);
  default:
    return v;
  }
}

__global__ void unary_kernel(float* __restrict__ out,
                             const float* __restrict__ in, std::int64_t n,
                             int kind) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += step)
    out[i] = unary_dev(kind, in[i]);
}

// --- round 32: semantic-neutral glue regions --------------------------------
//
// The fused regions FuseDeviceGluePass builds on a traced device graph. Each
// kernel evaluates the reference op sequence in the same order as the separate
// ops, with explicit non-contracting f32 arithmetic, so a fused graph is
// deterministic and matches the unfused graph's value to the last bit for the
// add/norm forms.
constexpr int kGlueMaxOperands = dglue::kMaxOperands;
constexpr int kGlueMaxInstructions = dglue::kMaxInstructions;

struct ChainArgs {
  const float* inputs[kGlueMaxOperands];
  std::int64_t strides[kGlueMaxOperands][kMaxRank];
  std::uint64_t dense_mask;
  std::int64_t dims[kMaxRank];
  std::int32_t program[kGlueMaxInstructions * 3];
  std::int32_t rank;
  std::int32_t n_inputs;
  std::int32_t n_instr;
};

__device__ __forceinline__ float glue_bcast_sum(
    const float* __restrict__ a, const float* __restrict__ b, LayoutRef l,
    std::int64_t o) {
  std::int64_t rem = o;
  std::int64_t oa = 0;
  std::int64_t ob = 0;
  for (std::int64_t d = l.rank - 1; d >= 0; --d) {
    const std::int64_t dim = l.dims[d];
    const std::int64_t idx = rem % dim;
    rem /= dim;
    oa += idx * l.strides_a[d];
    ob += idx * l.strides_b[d];
  }
  return a[oa] + b[ob];
}

template <bool Dense>
__device__ __forceinline__ float glue_sum_at(const float* __restrict__ a,
                                             const float* __restrict__ b,
                                             LayoutRef l, std::int64_t o) {
  if constexpr (Dense) return a[o] + b[o];
  else return glue_bcast_sum(a, b, l, o);
}

template <bool Dense>
__global__ void add_rms_norm_kernel(float* __restrict__ out,
                                    float* __restrict__ sum_out,
                                    const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    const float* __restrict__ w, LayoutRef l,
                                    std::int64_t dim, float eps) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const std::int64_t base = r * dim;
  float* yr = out + base;
  const float ss = det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
    const float v = glue_sum_at<Dense>(a, b, l, base + d);
    return v * v;
  });
  const float rinv = 1.0f / sqrtf(ss / static_cast<float>(dim) + eps);
  for (std::int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = glue_sum_at<Dense>(a, b, l, base + d);
    if (sum_out != nullptr) sum_out[base + d] = v;
    yr[d] = v * rinv * w[d];
  }
}

template <bool Dense>
__global__ void add_layer_norm_kernel(float* __restrict__ out,
                                      float* __restrict__ sum_out,
                                      const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      const float* __restrict__ w,
                                      const float* __restrict__ bias,
                                      LayoutRef l, std::int64_t dim,
                                      float eps) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const std::int64_t base = r * dim;
  float* yr = out + base;
  const float mean =
      det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
        return glue_sum_at<Dense>(a, b, l, base + d);
      }) /
      static_cast<float>(dim);
  __syncthreads();
  const float var =
      det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
        const float t = glue_sum_at<Dense>(a, b, l, base + d) - mean;
        return t * t;
      }) /
      static_cast<float>(dim);
  const float inv = 1.0f / sqrtf(var + eps);
  for (std::int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = glue_sum_at<Dense>(a, b, l, base + d);
    if (sum_out != nullptr) sum_out[base + d] = v;
    float y = (v - mean) * inv;
    if (w != nullptr) y *= w[d];
    if (bias != nullptr) y += bias[d];
    yr[d] = y;
  }
}

struct GlueArgs {
  const float* inputs[kGlueMaxOperands];
  std::int64_t strides[kGlueMaxOperands][kMaxRank];
  std::uint64_t dense_mask;
  std::int64_t dims[kMaxRank];
  std::int32_t rank;
};

__device__ __forceinline__ float glue_input_value(const GlueArgs &g,
                                                  int idx, std::int64_t o) {
  const float *p = g.inputs[idx];
  if (g.dense_mask & (std::uint64_t{1} << idx)) return p[o];
  std::int64_t off = 0;
  std::int64_t rem = o;
  for (int d = g.rank - 1; d >= 0; --d) {
    const std::int64_t dim = g.dims[d];
    const std::int64_t i = rem % dim;
    rem /= dim;
    off += i * g.strides[idx][d];
  }
  return p[off];
}

// CosyVoice3 HiFT Snake: y = x + sin(x * a)^2 * ai (Round 34 Part 3b).
__global__ void snake_kernel(float *__restrict__ out, GlueArgs g,
                             std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    const float x = glue_input_value(g, 0, o);
    const float a = glue_input_value(g, 1, o);
    const float ai = glue_input_value(g, 2, o);
    const float t = __fmul_rn(x, a);
    const float sn = sinf(t);
    const float ss = __fmul_rn(sn, sn);
    const float m = __fmul_rn(ss, ai);
    out[o] = __fadd_rn(x, m);
  }
}

// CosyVoice3 Flow: add + non-affine LayerNorm + AdaLN modulate (Round 34).
//   sum = a + b
//   n   = layer_norm(sum, axis, epsilon)
//   y   = (n * (scale + one)) + shift
template <bool DenseAB>
__global__ void add_layer_norm_modulate_kernel(float *__restrict__ out,
                                               float *__restrict__ sum_out,
                                               GlueArgs g, std::int64_t dim,
                                               float eps) {
  __shared__ float sh[kThreads];
  const std::int64_t r = blockIdx.x;
  const std::int64_t base = r * dim;
  auto sum_at = [&](std::int64_t o) -> float {
    if constexpr (DenseAB)
      return g.inputs[0][o] + g.inputs[1][o];
    else
      return glue_input_value(g, 0, o) + glue_input_value(g, 1, o);
  };
  const float mean =
      det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
        return sum_at(base + d);
      }) /
      static_cast<float>(dim);
  __syncthreads();
  const float var =
      det_lane_reduce<kThreads>(sh, dim, [&](std::int64_t d) {
        const float t = sum_at(base + d) - mean;
        return t * t;
      }) /
      static_cast<float>(dim);
  const float inv = 1.0f / sqrtf(var + eps);
  for (std::int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const std::int64_t o = base + d;
    const float v = sum_at(o);
    if (sum_out != nullptr) sum_out[o] = v;
    const float nrm = (v - mean) * inv;
    const float sp =
        __fadd_rn(glue_input_value(g, 2, o), glue_input_value(g, 3, o));
    const float prod = __fmul_rn(nrm, sp);
    out[o] = __fadd_rn(prod, glue_input_value(g, 4, o));
  }
}

__device__ __forceinline__ float chain_leaf_value(const ChainArgs &c,
                                                  int idx, std::int64_t o) {
  const float *p = c.inputs[idx];
  if (c.dense_mask & (std::uint64_t{1} << idx)) return p[o];
  std::int64_t off = 0;
  std::int64_t rem = o;
  for (int d = c.rank - 1; d >= 0; --d) {
    const std::int64_t dim = c.dims[d];
    const std::int64_t i = rem % dim;
    rem /= dim;
    off += i * c.strides[idx][d];
  }
  return p[off];
}

template <int kCap>
__device__ __forceinline__ float chain_instruction_value(const float *vals,
                                                         int idx) {
  float r = vals[0];
#pragma unroll
  for (int i = 1; i < kCap; ++i)
    if (i == idx) r = vals[i];
  return r;
}

template <int kCap>
__global__ void elementwise_chain_kernel(float *__restrict__ out, ChainArgs c,
                                         std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    float vals[kCap] = {};
#pragma unroll
    for (int pc = 0; pc < kCap; ++pc) {
      if (pc >= c.n_instr) continue;
      const std::int32_t op = c.program[pc * 3];
      const std::int32_t lr = c.program[pc * 3 + 1];
      const std::int32_t rr = c.program[pc * 3 + 2];
      auto refval = [&](std::int32_t ref) -> float {
        if (ref >= 0) return chain_leaf_value(c, ref, o);
        return chain_instruction_value<kCap>(vals, -ref - 1);
      };
      const float lv = refval(lr);
      float v = lv;
      if (op == dglue::kOpAdd) {
        const float rv = refval(rr);
        v = __fadd_rn(lv, rv);
      } else if (op == dglue::kOpMul) {
        const float rv = refval(rr);
        v = __fmul_rn(lv, rv);
      } else if (op == dglue::kOpSub) {
        const float rv = refval(rr);
        v = __fsub_rn(lv, rv);
      } else if (op == dglue::kOpDiv) {
        const float rv = refval(rr);
        v = __fdiv_rn(lv, rv);
      } else if (op == dglue::kOpRelu) {
        v = lv > 0.0f ? lv : 0.0f;
      } else {
        v = unary_dev(op - dglue::kOpSin, lv);
      }
      vals[pc] = v;
    }
    out[o] = chain_instruction_value<kCap>(vals, c.n_instr - 1);
  }
}

// --- round 26: HiFT primitives ----------------------------------------------

__global__ void cumsum_kernel(float* __restrict__ out,
                              const float* __restrict__ in,
                              std::int64_t outer, std::int64_t dim,
                              std::int64_t inner, std::int64_t total) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t c = i % inner;
    const std::int64_t d = (i / inner) % dim;
    const std::int64_t o = i / (inner * dim);
    const std::int64_t base = o * dim * inner + c;
    float acc = 0.0f;
    det_mma_k_ascending<1>(d + 1, [&](std::int64_t j) {
      acc += in[base + j * inner];
    });
    out[i] = acc;
  }
}

__global__ void greater_bcast_kernel(float* __restrict__ out,
                                     const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     LayoutRef l, std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t oa = 0;
    std::int64_t ob = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      oa += idx * l.strides_a[d];
      ob += idx * l.strides_b[d];
    }
    out[o] = a[oa] > b[ob] ? 1.0f : 0.0f;
  }
}

__global__ void sub_bcast_kernel(float* __restrict__ out,
                                 const float* __restrict__ a,
                                 const float* __restrict__ b,
                                 LayoutRef l, std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t oa = 0;
    std::int64_t ob = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      oa += idx * l.strides_a[d];
      ob += idx * l.strides_b[d];
    }
    out[o] = a[oa] - b[ob];
  }
}

__global__ void div_bcast_kernel(float* __restrict__ out,
                                 const float* __restrict__ a,
                                 const float* __restrict__ b,
                                 LayoutRef l, std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t oa = 0;
    std::int64_t ob = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      oa += idx * l.strides_a[d];
      ob += idx * l.strides_b[d];
    }
    out[o] = a[oa] / b[ob];
  }
}

__global__ void remainder_bcast_kernel(float* __restrict__ out,
                                       const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       LayoutRef l, std::int64_t out_numel) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       o < out_numel; o += step) {
    std::int64_t rem = o;
    std::int64_t oa = 0;
    std::int64_t ob = 0;
    for (std::int64_t d = l.rank - 1; d >= 0; --d) {
      const std::int64_t dim = l.dims[d];
      const std::int64_t idx = rem % dim;
      rem /= dim;
      oa += idx * l.strides_a[d];
      ob += idx * l.strides_b[d];
    }
    // torch.remainder: the result carries the divisor's sign.
    float r = fmodf(a[oa], b[ob]);
    if (r != 0.0f && ((r < 0.0f) != (b[ob] < 0.0f))) r += b[ob];
    out[o] = r;
  }
}

__global__ void clamp_kernel(float* __restrict__ out,
                             const float* __restrict__ in, std::int64_t n,
                             float lo, float hi) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < n; i += step) {
    float v = in[i];
    if (v < lo) v = lo;
    else if (v > hi) v = hi;
    out[i] = v;
  }
}

__global__ void stft_kernel(float* __restrict__ out,
                            const float* __restrict__ x,
                            const float* __restrict__ basis,
                            std::int64_t B, std::int64_t L,
                            std::int64_t n_fft, std::int64_t hop,
                            std::int64_t frames, std::int64_t rows) {
  const std::int64_t total = B * rows * frames;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t centre = n_fft / 2;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t t = i % frames;
    const std::int64_t r = (i / frames) % rows;
    const std::int64_t b = i / (frames * rows);
    const float* xr = x + b * L;
    const float* br = basis + r * n_fft;
    float acc = 0.0f;
    det_mma_k_ascending<1>(n_fft, [&](std::int64_t n) {
      // torch.stft centre mode: reflect padding by n_fft/2 on both ends.
      std::int64_t pos = t * hop + n - centre;
      if (pos < 0) pos = -pos;
      else if (pos >= L) pos = 2 * (L - 1) - pos;
      acc = fmaf(xr[pos], br[n], acc);
    });
    out[i] = acc;
  }
}

__global__ void overlap_add_kernel(float* __restrict__ out,
                                   const float* __restrict__ frames,
                                   const float* __restrict__ window,
                                   std::int64_t B, std::int64_t TT,
                                   std::int64_t n, std::int64_t hop,
                                   std::int64_t out_len) {
  const std::int64_t total = B * out_len;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t centre = n / 2;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t t = i % out_len;
    const std::int64_t b = i / out_len;
    const float* fr = frames + b * TT * n;
    // Full-length OLA position; torch.istft trims n_fft/2 from each end.
    const std::int64_t u = t + centre;
    float acc = 0.0f;
    float env = 0.0f;
    det_overlap_add(TT, hop, u, n, [&](std::int64_t f, std::int64_t m) {
      const float wn = window[m];
      acc += wn * fr[f * n + m];
      env += wn * wn;
    });
    out[i] = env > 0.0f ? acc / env : 0.0f;
  }
}

// --- tiled 2-D convolution and M=1 bf16 GEMV helpers ------------------------

// M=1 NT GEMV with frozen bf16 B: c[0, n] = alpha * a[0, k] @ b[n, k]^T
// + beta * bias[n]. One warp per output row; each lane reads 8 bf16 weights
// (one 16-byte uint4) and the matching 8 f32 activations per step, widens
// the bf16 halves exactly and accumulates with fmaf; the warp reduces with a
// fixed shuffle tree (deterministic, no atomics). The decode path's M=1
// projections would otherwise launch a mostly idle tiled-GEMM grid.
__global__ void gemv_m1_bf16_kernel(float* __restrict__ c,
                                    const float* __restrict__ a,
                                    const __nv_bfloat16* __restrict__ b,
                                    const float* __restrict__ bias,
                                    std::int64_t k, std::int64_t n,
                                    float alpha, float beta) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * 8 + warp;
  if (row >= n) return;
  const __nv_bfloat16* brow = b + row * k;
  float acc = 0.0f;
  if (((reinterpret_cast<std::uintptr_t>(a) & 15) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(brow) & 15) == 0) &&
      ((k & 7) == 0)) {
    const uint4* br = reinterpret_cast<const uint4*>(brow);
    const float4* av = reinterpret_cast<const float4*>(a);
    const std::int64_t k8 = k >> 3;
    for (std::int64_t i = lane; i < k8; i += 32) {
      const uint4 w4 = br[i];
      const float4 a0 = av[2 * i];
      const float4 a1 = av[2 * i + 1];
      const unsigned words[4] = {w4.x, w4.y, w4.z, w4.w};
      float wf[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wf[2 * j] = __uint_as_float(words[j] << 16);
        wf[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
      }
      acc = fmaf(a0.x, wf[0], acc);
      acc = fmaf(a0.y, wf[1], acc);
      acc = fmaf(a0.z, wf[2], acc);
      acc = fmaf(a0.w, wf[3], acc);
      acc = fmaf(a1.x, wf[4], acc);
      acc = fmaf(a1.y, wf[5], acc);
      acc = fmaf(a1.z, wf[6], acc);
      acc = fmaf(a1.w, wf[7], acc);
    }
  } else {
    for (std::int64_t i = lane; i < k; i += 32)
      acc = fmaf(a[i], __bfloat162float(brow[i]), acc);
  }
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {
    float v = alpha * acc;
    if (bias != nullptr) v += beta * bias[row];
    c[row] = v;
  }
}

// One im2col tile: col[K, n_tile] with K = C*kH*kW and n_tile = th*tw covering
// output box [h0, h0+th) x [w0, w0+tw); out-of-range taps are zero-filled.
__global__ void im2col_2d_kernel(float* __restrict__ col,
                                 const float* __restrict__ x,
                                 std::int64_t C, std::int64_t H,
                                 std::int64_t W, std::int64_t kH,
                                 std::int64_t kW, std::int64_t h0,
                                 std::int64_t th, std::int64_t w0,
                                 std::int64_t tw, std::int64_t sH,
                                 std::int64_t sW, std::int64_t pH,
                                 std::int64_t pW, std::int64_t dH,
                                 std::int64_t dW, std::int64_t n_tile) {
  const std::int64_t K = C * kH * kW;
  const std::int64_t total = K * n_tile;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t nidx = i % n_tile;
    const std::int64_t kidx = i / n_tile;
    const std::int64_t kw = kidx % kW;
    const std::int64_t kh = (kidx / kW) % kH;
    const std::int64_t c = kidx / (kH * kW);
    const std::int64_t ow = w0 + (nidx % tw);
    const std::int64_t oh = h0 + (nidx / tw);
    const std::int64_t ih = oh * sH - pH + kh * dH;
    const std::int64_t iw = ow * sW - pW + kw * dW;
    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
      v = x[(c * H + ih) * W + iw];
    col[i] = v;
  }
}

// Copy the GEMM output tile [O, th*tw] back into the NCHW output box and add
// the per-channel bias.
__global__ void scatter_conv2d_tile_kernel(
    float* __restrict__ out, const float* __restrict__ tile,
    const float* __restrict__ bias, std::int64_t O, std::int64_t Hout,
    std::int64_t Wout, std::int64_t h0, std::int64_t th, std::int64_t w0,
    std::int64_t tw) {
  const std::int64_t n_tile = th * tw;
  const std::int64_t total = O * n_tile;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t nidx = i % n_tile;
    const std::int64_t o = i / n_tile;
    const std::int64_t oh = h0 + nidx / tw;
    const std::int64_t ow = w0 + nidx % tw;
    float v = tile[i];
    if (bias != nullptr) v += bias[o];
    out[(o * Hout + oh) * Wout + ow] = v;
  }
}

__global__ void add_channel_bias_nchw_kernel(float* __restrict__ out,
                                             const float* __restrict__ bias,
                                             std::int64_t B, std::int64_t O,
                                             std::int64_t HW) {
  const std::int64_t total = B * O * HW;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t o = (i / HW) % O;
    out[i] += bias[o];
  }
}

// Gather an input patch [C, n_ih * n_iw] (NCHW rows ih0.., cols iw0..) into a
// contiguous matrix for the transposed-convolution GEMM.
__global__ void gather_patch_2d_kernel(float* __restrict__ dst,
                                       const float* __restrict__ src,
                                       std::int64_t C, std::int64_t H,
                                       std::int64_t W, std::int64_t ih0,
                                       std::int64_t iw0, std::int64_t n_ih,
                                       std::int64_t n_iw) {
  const std::int64_t n_in = n_ih * n_iw;
  const std::int64_t total = C * n_in;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t p = i % n_in;
    const std::int64_t c = i / n_in;
    const std::int64_t rh = p / n_iw;
    const std::int64_t rw = p % n_iw;
    dst[i] = src[(c * H + ih0 + rh) * W + iw0 + rw];
  }
}

// Gather-based col2im over one disjoint output band [oh0, oh1) x [ow0, ow1):
// each thread owns one output element and sums the valid (kh, kw) taps in
// ascending order (zero atomics, deterministic). The expanded columns cover
// exactly the input rectangle [ih_lo, ih_hi] x [iw_lo, iw_hi]; an empty
// rectangle (ih_hi < ih_lo) contributes only the bias.
__global__ void col2im_tile_kernel(float* __restrict__ out,
                                   const float* __restrict__ col,
                                   const float* __restrict__ bias,
                                   std::int64_t O, std::int64_t Hout,
                                   std::int64_t Wout, std::int64_t oh0,
                                   std::int64_t oh1, std::int64_t ow0,
                                   std::int64_t ow1, std::int64_t ih_lo,
                                   std::int64_t ih_hi, std::int64_t iw_lo,
                                   std::int64_t iw_hi, std::int64_t n_iw,
                                   std::int64_t n_in, std::int64_t kH,
                                   std::int64_t kW, std::int64_t sH,
                                   std::int64_t sW, std::int64_t pH,
                                   std::int64_t pW) {
  const std::int64_t bh = oh1 - oh0;
  const std::int64_t bw = ow1 - ow0;
  const std::int64_t total = O * bh * bw;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       i < total; i += step) {
    const std::int64_t ow = ow0 + (i % bw);
    const std::int64_t oh = oh0 + ((i / bw) % bh);
    const std::int64_t oc = i / (bh * bw);
    float acc = 0.0f;
    for (std::int64_t kh = 0; kh < kH; ++kh) {
      const std::int64_t t = oh + pH - kh;
      if (t < 0 || t % sH != 0) continue;
      const std::int64_t ih = t / sH;
      if (ih < ih_lo || ih > ih_hi) continue;
      for (std::int64_t kw = 0; kw < kW; ++kw) {
        const std::int64_t u = ow + pW - kw;
        if (u < 0 || u % sW != 0) continue;
        const std::int64_t iw = u / sW;
        if (iw < iw_lo || iw > iw_hi) continue;
        acc += col[(oc * kH * kW + kh * kW + kw) * n_in +
                   (ih - ih_lo) * n_iw + (iw - iw_lo)];
      }
    }
    if (bias != nullptr) acc += bias[oc];
    out[(oc * Hout + oh) * Wout + ow] = acc;
  }
}

bool ok() { return cudaGetLastError() == cudaSuccess; }

} // namespace

// --- buffers ----------------------------------------------------------------

DevBuf dev_alloc(std::uint64_t bytes) {
  void* p = nullptr;
  if (bytes == 0) bytes = 1;
  const cudaError_t e = cudaMalloc(&p, bytes);
  if (e != cudaSuccess) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr,
                 "dev_alloc: %llu bytes failed: %s (free %zu of %zu)\n",
                 static_cast<unsigned long long>(bytes),
                 cudaGetErrorString(e), free_b, total_b);
    cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<DevBuf>(p);
}

void dev_free(DevBuf buf) {
  if (buf != 0) cudaFree(reinterpret_cast<void*>(buf));
}

bool dev_upload(DevBuf dst, const void* src, std::uint64_t bytes) {
  if (bytes == 0) return true;
  if (dst == 0 || src == nullptr) return false;
  return cudaMemcpyAsync(reinterpret_cast<void*>(dst), src, bytes,
                         cudaMemcpyHostToDevice,
                         cur_stream()) == cudaSuccess;
}

bool dev_download(DevBuf src, void* dst, std::uint64_t bytes) {
  if (bytes == 0) return true;
  if (src == 0 || dst == nullptr) return false;
  return cudaMemcpyAsync(dst, reinterpret_cast<const void*>(src), bytes,
                         cudaMemcpyDeviceToHost, cur_stream()) == cudaSuccess;
}

bool dev_zero(DevBuf dst, std::uint64_t bytes) {
  if (bytes == 0) return true;
  if (dst == 0) return false;
  return cudaMemsetAsync(reinterpret_cast<void*>(dst), 0, bytes,
                         cur_stream()) == cudaSuccess;
}

bool dev_copy(DevBuf dst, DevBuf src, std::int64_t n) {
  if (n < 0) return false;
  if (n == 0) return true;
  return cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                         reinterpret_cast<const void*>(src),
                         static_cast<std::size_t>(n) * sizeof(float),
                         cudaMemcpyDeviceToDevice, cur_stream()) == cudaSuccess;
}

bool dev_sync() { return cudaStreamSynchronize(cur_stream()) == cudaSuccess; }

bool dev_memory_info(std::uint64_t* free_bytes, std::uint64_t* total_bytes) {
  if (free_bytes == nullptr || total_bytes == nullptr) return false;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
  *free_bytes = free_b;
  *total_bytes = total_b;
  return true;
}

std::uint64_t dev_stream_create() {
  cudaStream_t s = nullptr;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
    return 0;
  return reinterpret_cast<std::uint64_t>(s);
}

void dev_stream_destroy(std::uint64_t stream) {
  if (stream != 0)
    cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
}

std::uint64_t dev_stream_push(std::uint64_t stream) {
  auto& cur = ::sonicboom::cuda::boom_current_stream();
  const std::uint64_t previous = reinterpret_cast<std::uint64_t>(cur);
  cur = reinterpret_cast<cudaStream_t>(stream);
  return previous;
}

void dev_stream_pop(std::uint64_t previous) {
  ::sonicboom::cuda::boom_current_stream() =
      reinterpret_cast<cudaStream_t>(previous);
}

std::uint64_t dev_stream_current() {
  return reinterpret_cast<std::uint64_t>(cur_stream());
}

bool dev_capture_begin() {
  if (cudaStreamBeginCapture(cur_stream(), cudaStreamCaptureModeThreadLocal) !=
      cudaSuccess)
    return false;
  // Kernels that stage scratch through the device pool take the shortcut the
  // planner's own capture scope takes: no host wait, no allocation.
  ::sonicboom::cuda::boom_capturing() = true;
  return true;
}

bool dev_capture_end(void** exec_out) {
  ::sonicboom::cuda::boom_capturing() = false;
  if (exec_out == nullptr) return false;
  *exec_out = nullptr;
  cudaGraph_t graph = nullptr;
  if (cudaStreamEndCapture(cur_stream(), &graph) != cudaSuccess) return false;
  if (graph == nullptr) return false;
  cudaGraphExec_t exec = nullptr;
  const cudaError_t st = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  cudaGraphDestroy(graph);
  if (st != cudaSuccess) return false;
  *exec_out = reinterpret_cast<void*>(exec);
  return true;
}

bool dev_graph_launch(void* exec) {
  if (exec == nullptr) return false;
  return cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec),
                         cur_stream()) == cudaSuccess;
}

void dev_graph_free(void* exec) {
  if (exec != nullptr)
    cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

// --- forward ----------------------------------------------------------------

bool graph_index_select(DevBuf out, DevBuf table, DevBuf ids, std::int64_t rows,
                        std::int64_t dim, bool table_bf16) {
  if (rows <= 0 || dim <= 0) return rows == 0 || dim == 0;
  if (table_bf16)
    embedding_bf16_kernel<<<grid_for(rows * dim), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), ptr<const int32_t>(ids),
        ptr<const __nv_bfloat16>(table), rows, dim);
  else
    index_select_kernel<<<grid_for(rows * dim), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), ptr<const float>(table), ptr<const int32_t>(ids), rows,
        dim);
  return ok();
}

bool graph_matmul(DevBuf c, DevBuf a, DevBuf b, std::int64_t m,
                  std::int64_t k, std::int64_t n, bool b_bf16) {
  if (m <= 0 || k <= 0 || n <= 0) return false;
  if (b_bf16)
    matmul_bf16_kernel<<<grid_for(m * n), kThreads, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const __nv_bfloat16>(b), m, k,
        n);
  else
    matmul_kernel<<<grid_for(m * n), kThreads, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const float>(b), m, k, n);
  return ok();
}

bool graph_matmul_nt(DevBuf c, DevBuf a, DevBuf b, std::int64_t m,
                     std::int64_t k, std::int64_t n, bool b_bf16) {
  if (m <= 0 || k <= 0 || n <= 0) return false;
  if (b_bf16)
    matmul_nt_kernel<true><<<grid_for(m * n), kThreads, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const void>(b), m, k, n);
  else
    matmul_nt_kernel<false><<<grid_for(m * n), kThreads, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const void>(b), m, k, n);
  return ok();
}

bool graph_bmm(DevBuf c, DevBuf a, DevBuf b, std::int64_t batch,
               std::int64_t m, std::int64_t k, std::int64_t n) {
  if (batch <= 0 || m <= 0 || k <= 0 || n <= 0) return false;
  bmm_kernel<<<grid_for(batch * m * n), kThreads, 0, cur_stream()>>>(
      ptr<float>(c), ptr<const float>(a), ptr<const float>(b), batch, m, k, n);
  return ok();
}

namespace {
dim3 gemm_grid(std::int64_t m, std::int64_t n) {
  return dim3(static_cast<unsigned>((n + kGemmBN - 1) / kGemmBN),
              static_cast<unsigned>((m + kGemmBM - 1) / kGemmBM), 1);
}

template <bool TA, bool TB, bool BF16B = false>
bool launch_gemm(DevBuf c, DevBuf a, DevBuf b, DevBuf bias, std::int64_t m,
                 std::int64_t k, std::int64_t n, float alpha, float beta,
                 int bias_full) {
  if (m <= 0 || k <= 0 || n <= 0) return false;
  gemm_tiled_kernel<TA, TB, BF16B><<<gemm_grid(m, n), 256, 0, cur_stream()>>>(
      ptr<float>(c), ptr<const float>(a), ptr<const void>(b),
      bias == 0 ? nullptr : ptr<const float>(bias), m, k, n, alpha, beta,
      bias_full);
  return ok();
}
}  // namespace


// --- Gated DeltaNet (Qwen3.5) training kernels (Round 32) --------------------
//
// Forward: one block per value head, thread j owns state column j of the
// [key_dim, value_dim] state; the state lives in dynamic shared memory and no
// block synchronization is needed because each thread touches only its own
// column. Backward recomputes the forward trajectory chunk by chunk from
// checkpoints stored in caller scratch, then walks each chunk backwards.
// Reductions across the value dimension use a fixed warp-shuffle tree and a
// fixed warp-order combine in shared memory (no atomics), so repeated runs
// produce identical results.

constexpr std::int64_t kGdnChunk = 16;
constexpr int kGdnMaxWarps = 32;

__device__ __forceinline__ double gdn_sigmoid_dev(double z) {
  return 1.0 / (1.0 + exp(-z));
}
__device__ __forceinline__ double gdn_softplus_dev(double z) {
  return z > 20.0 ? z : log1p(exp(z));
}

// Reduce nv (<=3) per-thread values across the whole block. The two parity
// slots alternate so one __syncthreads per call suffices: a call writes the
// other parity's slot and syncs before any thread reads it, and the next call
// cannot overwrite a slot until every thread has passed that sync.
__device__ __forceinline__ void gdn_block_reduce(float* vals, int nv,
                                                  float* red, int& parity,
                                                  int nwarps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base = (parity & 1) * 3 * kGdnMaxWarps;
  for (int v = 0; v < nv; ++v) {
    float x = vals[v];
    x += __shfl_down_sync(0xffffffffu, x, 16);
    x += __shfl_down_sync(0xffffffffu, x, 8);
    x += __shfl_down_sync(0xffffffffu, x, 4);
    x += __shfl_down_sync(0xffffffffu, x, 2);
    x += __shfl_down_sync(0xffffffffu, x, 1);
    if (lane == 0) red[base + v * kGdnMaxWarps + warp] = x;
  }
  __syncthreads();
  for (int v = 0; v < nv; ++v) {
    float sum = 0.0f;
    for (int w = 0; w < nwarps; ++w) sum += red[base + v * kGdnMaxWarps + w];
    vals[v] = sum;
  }
  parity ^= 1;
}

__global__ void gdn_recurrence_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ v, const float* __restrict__ beta_raw,
    const float* __restrict__ a_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ o, std::int64_t T,
    std::int64_t hk, std::int64_t hv, std::int64_t dk, std::int64_t dvals,
    double scale) {
  extern __shared__ float sh[];
  const std::int64_t h = blockIdx.x;
  const std::int64_t j = threadIdx.x;
  if (j >= dvals) return;
  const std::int64_t repeat = hv / hk;
  const std::int64_t kh = h / repeat;
  const std::int64_t kh_off = kh * dk;
  const std::int64_t h_off = h * dvals;
  for (std::int64_t i = 0; i < dk; ++i) sh[i * dvals + j] = 0.0f;
  const double alog = exp(static_cast<double>(a_log[h]));
  const double dtb = static_cast<double>(dt_bias[h]);
  for (std::int64_t t = 0; t < T; ++t) {
    const double beta =
        gdn_sigmoid_dev(static_cast<double>(beta_raw[t * hv + h]));
    const double z = static_cast<double>(a_raw[t * hv + h]) + dtb;
    const double decay = exp(-alog * gdn_softplus_dev(z));
    const float* qrow = qn + (t * hk * dk + kh_off);
    const float* krow = kn + (t * hk * dk + kh_off);
    double kv = 0.0;
    for (std::int64_t i = 0; i < dk; ++i) {
      const double sd =
          static_cast<double>(sh[i * dvals + j]) * decay;
      sh[i * dvals + j] = static_cast<float>(sd);
      kv += sd * static_cast<double>(krow[i]);
    }
    const double vj =
        static_cast<double>(v[t * hv * dvals + h_off + j]);
    const double delta = (vj - kv) * beta;
    double acc = 0.0;
    for (std::int64_t i = 0; i < dk; ++i) {
      const double sn = static_cast<double>(sh[i * dvals + j]) +
                        static_cast<double>(krow[i]) * delta;
      sh[i * dvals + j] = static_cast<float>(sn);
      acc += sn * static_cast<double>(qrow[i]) * scale;
    }
    o[t * hv * dvals + h_off + j] = static_cast<float>(acc);
  }
}

__global__ void gdn_recurrence_bwd_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ v, const float* __restrict__ beta_raw,
    const float* __restrict__ a_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const float* __restrict__ dO,
    float* __restrict__ dqn, float* __restrict__ dkn,
    float* __restrict__ dv_out, float* __restrict__ dbeta_out,
    float* __restrict__ da_out, float* __restrict__ scratch, std::int64_t T,
    std::int64_t hk, std::int64_t hv, std::int64_t dk, std::int64_t dvals,
    double scale) {
  extern __shared__ float sh[];
  __shared__ float red[2 * 3 * kGdnMaxWarps];
  const std::int64_t h = blockIdx.x;
  const std::int64_t j = threadIdx.x;
  const bool active = j < dvals;
  const int nwarps = static_cast<int>((blockDim.x + 31) >> 5);
  int parity = 0;
  const std::int64_t repeat = hv / hk;
  const std::int64_t kh = h / repeat;
  const std::int64_t kh_off = kh * dk;
  const std::int64_t h_off = h * dvals;
  const std::int64_t sd = dk * dvals;
  const std::int64_t nchunks = (T + kGdnChunk - 1) / kGdnChunk;
  const std::int64_t carry_elems = hv * sd;
  const std::int64_t ws_elems = hv * kGdnChunk * sd;
  float* head_carry = scratch + h * sd;
  float* head_ws = scratch + carry_elems + h * kGdnChunk * sd;
  float* head_ckpt = scratch + carry_elems + ws_elems + h * nchunks * sd;
  const double alog = exp(static_cast<double>(a_log[h]));
  const double dtb = static_cast<double>(dt_bias[h]);
  if (active) {
    for (std::int64_t i = 0; i < dk; ++i) {
      sh[i * dvals + j] = 0.0f;
      head_carry[i * dvals + j] = 0.0f;
    }
  }
  // Phase 1: forward sweep, checkpointing each chunk's starting state.
  for (std::int64_t c = 0; c < nchunks; ++c) {
    const std::int64_t t0 = c * kGdnChunk;
    const std::int64_t len = (T - t0) < kGdnChunk ? (T - t0) : kGdnChunk;
    if (active) {
      for (std::int64_t i = 0; i < dk; ++i)
        head_ckpt[c * sd + i * dvals + j] = sh[i * dvals + j];
      for (std::int64_t r = 0; r < len; ++r) {
        const std::int64_t t = t0 + r;
        const double beta =
            gdn_sigmoid_dev(static_cast<double>(beta_raw[t * hv + h]));
        const double z = static_cast<double>(a_raw[t * hv + h]) + dtb;
        const double decay = exp(-alog * gdn_softplus_dev(z));
        const float* krow = kn + (t * hk * dk + kh_off);
        double kv = 0.0;
        for (std::int64_t i = 0; i < dk; ++i) {
          const double s = static_cast<double>(sh[i * dvals + j]) * decay;
          sh[i * dvals + j] = static_cast<float>(s);
          kv += s * static_cast<double>(krow[i]);
        }
        const double vj =
            static_cast<double>(v[t * hv * dvals + h_off + j]);
        const double delta = (vj - kv) * beta;
        for (std::int64_t i = 0; i < dk; ++i) {
          const double s = static_cast<double>(sh[i * dvals + j]) +
                           static_cast<double>(krow[i]) * delta;
          sh[i * dvals + j] = static_cast<float>(s);
        }
      }
    }
  }
  // Phase 2: chunks in reverse.
  for (std::int64_t c = nchunks - 1; c >= 0; --c) {
    const std::int64_t t0 = c * kGdnChunk;
    const std::int64_t len = (T - t0) < kGdnChunk ? (T - t0) : kGdnChunk;
    if (active) {
      for (std::int64_t i = 0; i < dk; ++i)
        sh[i * dvals + j] = head_ckpt[c * sd + i * dvals + j];
      for (std::int64_t r = 0; r < len; ++r) {
        const std::int64_t t = t0 + r;
        for (std::int64_t i = 0; i < dk; ++i)
          head_ws[r * sd + i * dvals + j] = sh[i * dvals + j];
        const double beta =
            gdn_sigmoid_dev(static_cast<double>(beta_raw[t * hv + h]));
        const double z = static_cast<double>(a_raw[t * hv + h]) + dtb;
        const double decay = exp(-alog * gdn_softplus_dev(z));
        const float* krow = kn + (t * hk * dk + kh_off);
        double kv = 0.0;
        for (std::int64_t i = 0; i < dk; ++i) {
          const double s = static_cast<double>(sh[i * dvals + j]) * decay;
          sh[i * dvals + j] = static_cast<float>(s);
          kv += s * static_cast<double>(krow[i]);
        }
        const double vj =
            static_cast<double>(v[t * hv * dvals + h_off + j]);
        const double delta = (vj - kv) * beta;
        for (std::int64_t i = 0; i < dk; ++i) {
          const double s = static_cast<double>(sh[i * dvals + j]) +
                           static_cast<double>(krow[i]) * delta;
          sh[i * dvals + j] = static_cast<float>(s);
        }
      }
    }
    for (std::int64_t r = len - 1; r >= 0; --r) {
      const std::int64_t t = t0 + r;
      if (active) {
        for (std::int64_t i = 0; i < dk; ++i)
          sh[i * dvals + j] = head_ws[r * sd + i * dvals + j];
      }
      const double beta =
          gdn_sigmoid_dev(static_cast<double>(beta_raw[t * hv + h]));
      const double z = static_cast<double>(a_raw[t * hv + h]) + dtb;
      const double sigz = gdn_sigmoid_dev(z);
      const double decay = exp(-alog * gdn_softplus_dev(z));
      const float* qrow = qn + (t * hk * dk + kh_off);
      const float* krow = kn + (t * hk * dk + kh_off);
      double vj = 0.0;
      double do_j = 0.0;
      if (active) {
        vj = static_cast<double>(v[t * hv * dvals + h_off + j]);
        do_j = static_cast<double>(dO[t * hv * dvals + h_off + j]);
      }
      // kv and delta for this step.
      double kv = 0.0;
      if (active) {
        for (std::int64_t i = 0; i < dk; ++i) {
          const double s_d =
              static_cast<double>(sh[i * dvals + j]) * decay;
          kv += s_d * static_cast<double>(krow[i]);
        }
      }
      const double delta = active ? (vj - kv) * beta : 0.0;
      // Pass A: qn gradient, first half of kn gradient, delta gradient.
      double ddelta = 0.0;
      for (std::int64_t i = 0; i < dk; ++i) {
        float vals[2] = {0.0f, 0.0f};
        double dsn = 0.0;
        if (active) {
          const double sp = static_cast<double>(sh[i * dvals + j]);
          const double s_d = sp * decay;
          const double kn_i = static_cast<double>(krow[i]);
          const double s_new = s_d + kn_i * delta;
          const double qeff = static_cast<double>(qrow[i]) * scale;
          dsn = static_cast<double>(head_carry[i * dvals + j]) + qeff * do_j;
          vals[0] = static_cast<float>(s_new * do_j);
          vals[1] = static_cast<float>(dsn * delta);
          ddelta += dsn * kn_i;
        }
        gdn_block_reduce(vals, 2, red, parity, nwarps);
        if (j == 0) {
          dqn[(t * hk + kh) * dk + i] =
              static_cast<float>(scale * static_cast<double>(vals[0]));
          dkn[(t * hk + kh) * dk + i] = vals[1];
        }
      }
      double d_kv = 0.0;
      float vb = 0.0f;
      if (active) {
        dv_out[t * hv * dvals + h_off + j] =
            static_cast<float>(beta * ddelta);
        d_kv = -beta * ddelta;
        vb = static_cast<float>(ddelta * (vj - kv));
      }
      gdn_block_reduce(&vb, 1, red, parity, nwarps);
      if (j == 0) {
        dbeta_out[t * hv + h] =
            static_cast<float>(static_cast<double>(vb) * beta * (1.0 - beta));
      }
      // Pass B: second half of kn gradient, carry update, decay gradient.
      double d_decay_acc = 0.0;
      for (std::int64_t i = 0; i < dk; ++i) {
        float vals[1] = {0.0f};
        if (active) {
          const double sp = static_cast<double>(sh[i * dvals + j]);
          const double s_d = sp * decay;
          const double kn_i = static_cast<double>(krow[i]);
          const double qeff = static_cast<double>(qrow[i]) * scale;
          const double dsn =
              static_cast<double>(head_carry[i * dvals + j]) + qeff * do_j;
          const double dsd = dsn + kn_i * d_kv;
          head_carry[i * dvals + j] = static_cast<float>(dsd * decay);
          vals[0] = static_cast<float>(s_d * d_kv);
          d_decay_acc += dsd * sp;
        }
        gdn_block_reduce(vals, 1, red, parity, nwarps);
        if (j == 0) dkn[(t * hk + kh) * dk + i] += vals[0];
      }
      float vd = static_cast<float>(d_decay_acc);
      gdn_block_reduce(&vd, 1, red, parity, nwarps);
      if (j == 0) {
        da_out[t * hv + h] = static_cast<float>(
            -alog * sigz * static_cast<double>(vd) * decay);
      }
    }
  }
}

static int gdn_max_dyn_smem = 0;

static void gdn_shared_init() {
  int optin = 0;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             0) != cudaSuccess ||
      optin <= 0)
    optin = 48 * 1024;
  int maxdyn = optin > 2048 ? optin - 1024 : optin;
  const bool okf =
      cudaFuncSetAttribute(gdn_recurrence_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           maxdyn) == cudaSuccess;
  const bool okb =
      cudaFuncSetAttribute(gdn_recurrence_bwd_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           maxdyn) == cudaSuccess;
  gdn_max_dyn_smem = (okf && okb) ? maxdyn : 48 * 1024;
}

// conv1d_bwd: one thread per dx element; double accumulation, fixed order.
__global__ void conv1d_bwd_kernel(const float* __restrict__ w,
                                  const float* __restrict__ dY,
                                  float* __restrict__ dX, std::int64_t B,
                                  std::int64_t C, std::int64_t L,
                                  std::int64_t O, std::int64_t K,
                                  std::int64_t Lout, std::int64_t stride,
                                  std::int64_t padding, std::int64_t dilation,
                                  std::int64_t cpg, std::int64_t og) {
  const std::int64_t total = B * C * L;
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const std::int64_t l = idx % L;
    const std::int64_t c = (idx / L) % C;
    const std::int64_t b = idx / (L * C);
    const std::int64_t g = c / cpg;
    const std::int64_t cin = c - g * cpg;
    double sum = 0.0;
    for (std::int64_t o = g * og; o < (g + 1) * og; ++o) {
      const float* wp = w + (o * cpg + cin) * K;
      const float* gyp = dY + (b * O + o) * Lout;
      for (std::int64_t k = 0; k < K; ++k) {
        const std::int64_t num = l + padding - k * dilation;
        if (num < 0 || (num % stride) != 0) continue;
        const std::int64_t j = num / stride;
        if (j < 0 || j >= Lout) continue;
        sum += static_cast<double>(gyp[j]) * static_cast<double>(wp[k]);
      }
    }
    dX[(b * C + c) * L + l] = static_cast<float>(sum);
  }
}

// l2norm_bwd: one warp per vector; fixed shuffle tree over 32 lanes.
__global__ void l2norm_bwd_kernel(const float* __restrict__ x,
                                  const float* __restrict__ dY,
                                  float* __restrict__ dX, std::int64_t nvec,
                                  std::int64_t dim, std::int64_t inner,
                                  float eps) {
  const int lane = threadIdx.x & 31;
  const int warps_per_block = (blockDim.x >> 5);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.x) * warps_per_block +
      (threadIdx.x >> 5);
  const std::int64_t stride_warps =
      static_cast<std::int64_t>(gridDim.x) * warps_per_block;
  const double deps = eps > 0.0f ? static_cast<double>(eps) : 0.0;
  for (std::int64_t v = warp_id; v < nvec; v += stride_warps) {
    const std::int64_t o = v / inner;
    const std::int64_t i = v - o * inner;
    const std::int64_t base = o * dim * inner + i;
    double ss = 0.0;
    for (std::int64_t k = lane; k < dim; k += 32) {
      const double xv = static_cast<double>(x[base + k * inner]);
      ss += xv * xv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const double nrm = sqrt(ss);
    const bool above = nrm > deps && nrm > 0.0;
    double dot = 0.0;
    if (above) {
      for (std::int64_t k = lane; k < dim; k += 32) {
        const double xv = static_cast<double>(x[base + k * inner]);
        const double gv = static_cast<double>(dY[base + k * inner]);
        dot += gv * (xv / nrm);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      dot = __shfl_sync(0xffffffffu, dot, 0);
    }
    for (std::int64_t k = lane; k < dim; k += 32) {
      const double gv = static_cast<double>(dY[base + k * inner]);
      double dxv;
      if (above) {
        const double xv = static_cast<double>(x[base + k * inner]);
        const double y = xv / nrm;
        dxv = (gv - y * dot) / nrm;
      } else {
        const double inv = deps > 0.0 ? 1.0 / deps : 0.0;
        dxv = gv * inv;
      }
      dX[base + k * inner] = static_cast<float>(dxv);
    }
  }
}

namespace {
// The tiled convolution paths stage an im2col / input patch and the GEMM
// output through one cached device buffer (64 MiB cap). It is allocated once
// (graph_forward_init, or lazily outside a stream capture) and reused across
// launches; the address stays stable, so a captured graph replays onto the
// same buffer. The device graphs execute one node at a time on one stream, so
// a single scratch buffer per process suffices.
constexpr std::int64_t kConvScratchElems = (64 * 1024 * 1024) / 4;

DevBuf conv_scratch_buf() {
  static std::atomic<DevBuf> buf{0};
  DevBuf b = buf.load(std::memory_order_acquire);
  if (b != 0) return b;
  if (::sonicboom::cuda::boom_capturing()) return 0;
  const DevBuf nb =
      dev_alloc(static_cast<std::uint64_t>(kConvScratchElems) * sizeof(float));
  if (nb != 0) buf.store(nb, std::memory_order_release);
  return nb;
}

// Floor and ceiling division for a possibly negative numerator and a
// positive denominator (band geometry in the transposed convolution).
std::int64_t floor_div(std::int64_t a, std::int64_t b) {
  return a >= 0 ? a / b : -((-a + b - 1) / b);
}
std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
  return a >= 0 ? (a + b - 1) / b : -((-a) / b);
}
}  // namespace

void graph_forward_init() {
  tf32::init_gemm_tiles();
  tf32::init_conv_tiles();
  tf32::init_attn_tiles();
  gdn_shared_init();
  (void)conv_scratch_buf();
}

bool graph_gemm(DevBuf c, DevBuf a, DevBuf b, DevBuf bias, std::int64_t m,
                std::int64_t k, std::int64_t n, bool trans_a, bool trans_b,
                float alpha, float beta, bool bias_full, bool use_tf32,
                bool b_bf16) {
  // M=1 NT GEMV against a frozen bf16 B: one warp per output row avoids the
  // mostly idle tiled-GEMM grid on the decode path.
  if (m == 1 && !trans_a && trans_b && b_bf16 && k > 0 && n > 0 &&
      n <= std::numeric_limits<int>::max()) {
    const unsigned grid = static_cast<unsigned>((n + 7) / 8);
    gemv_m1_bf16_kernel<<<grid, 256, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const __nv_bfloat16>(b),
        bias == 0 ? nullptr : ptr<const float>(bias), k, n, alpha, beta);
    return ok();
  }
  const int bf = bias_full ? 1 : 0;
  // The TF32 tile stages each operand in its canonical orientation: A as
  // M x K, B as N x K, reading a transposed operand K-major. A row-major
  // operand is copied in 4-float groups along K, and a transposed one in
  // 4-float groups along M (A) or N (B), so the extent that runs in copy
  // groups must be a multiple of 4 for every group to lie wholly inside the
  // row; the shapes the graphs produce all qualify. Any launch the
  // tensor-core tile rejects still runs on the FP32 tile.
  const bool tf32_groups = (trans_a ? m % 4 == 0 : k % 4 == 0) &&
                           (trans_b ? k % 4 == 0 : n % 4 == 0);
  const bool tf32_shape = use_tf32 && tf32_groups && m > 0 && n > 0 && k > 0 &&
                          m <= std::numeric_limits<int>::max() &&
                          k <= std::numeric_limits<int>::max() &&
                          n <= std::numeric_limits<int>::max();
  if (tf32_shape) {
    float* cc = ptr<float>(c);
    const float* aa = ptr<const float>(a);
    const void* bb = ptr<const void>(b);
    const float* bp = bias == 0 ? nullptr : ptr<const float>(bias);
    const int mi = static_cast<int>(m), ki = static_cast<int>(k),
              ni = static_cast<int>(n);
    const bool ok =
        b_bf16
            ? (!trans_a && trans_b
                   ? tf32::launch_default<false, true, true>(
                         cc, aa, bb, bp, mi, ki, ni, alpha, beta, bf,
                         cur_stream())
                   : !trans_a
                         ? tf32::launch_default<false, false, true>(
                               cc, aa, bb, bp, mi, ki, ni, alpha, beta, bf,
                               cur_stream())
                         : !trans_b
                               ? tf32::launch_default<true, false, true>(
                                     cc, aa, bb, bp, mi, ki, ni, alpha, beta,
                                     bf, cur_stream())
                               : tf32::launch_default<true, true, true>(
                                     cc, aa, bb, bp, mi, ki, ni, alpha, beta,
                                     bf, cur_stream()))
            : (!trans_a && trans_b
                   ? tf32::launch_default<false, true>(cc, aa, bb, bp, mi,
                                                       ki, ni, alpha, beta, bf,
                                                       cur_stream())
                   : !trans_a
                         ? tf32::launch_default<false, false>(
                               cc, aa, bb, bp, mi, ki, ni, alpha, beta, bf,
                               cur_stream())
                         : !trans_b
                               ? tf32::launch_default<true, false>(
                                     cc, aa, bb, bp, mi, ki, ni, alpha, beta,
                                     bf, cur_stream())
                               : tf32::launch_default<true, true>(
                                     cc, aa, bb, bp, mi, ki, ni, alpha, beta,
                                     bf, cur_stream()));
    if (ok) return true;
  }
  if (b_bf16) {
    if (trans_a && trans_b)
      return launch_gemm<true, true, true>(c, a, b, bias, m, k, n, alpha, beta,
                                           bf);
    if (trans_a)
      return launch_gemm<true, false, true>(c, a, b, bias, m, k, n, alpha,
                                            beta, bf);
    if (trans_b)
      return launch_gemm<false, true, true>(c, a, b, bias, m, k, n, alpha,
                                            beta, bf);
    return launch_gemm<false, false, true>(c, a, b, bias, m, k, n, alpha, beta,
                                           bf);
  }
  if (trans_a && trans_b)
    return launch_gemm<true, true>(c, a, b, bias, m, k, n, alpha, beta, bf);
  if (trans_a)
    return launch_gemm<true, false>(c, a, b, bias, m, k, n, alpha, beta, bf);
  if (trans_b)
    return launch_gemm<false, true>(c, a, b, bias, m, k, n, alpha, beta, bf);
  return launch_gemm<false, false>(c, a, b, bias, m, k, n, alpha, beta, bf);
}

bool graph_gemm_sibling(int sibling_count, DevBuf c0, DevBuf c1, DevBuf c2,
                        DevBuf a, DevBuf b0, DevBuf b1, DevBuf b2,
                        DevBuf bias0, DevBuf bias1, DevBuf bias2,
                        std::int64_t m, std::int64_t k, std::int64_t n0,
                        std::int64_t n1, std::int64_t n2, float alpha,
                        float beta, int bias_full0, int bias_full1,
                        int bias_full2, bool use_tf32) {
  if (!use_tf32 || sibling_count < 2 || sibling_count > 3) return false;
  if (m <= 0 || k <= 0 || n0 <= 0 || n1 <= 0) return false;
  if (sibling_count == 3 && n2 <= 0) return false;
  // The tile copies A and each B row in 4-float groups along K.
  if (k % 4 != 0) return false;
  constexpr std::int64_t kMax = std::numeric_limits<int>::max();
  if (m > kMax || k > kMax || n0 > kMax || n1 > kMax || n2 > kMax)
    return false;
  auto fptr = [](DevBuf b) { return b == 0 ? nullptr : ptr<const float>(b); };
  return tf32::launch_sibling_nt_default(
      ptr<float>(c0), ptr<float>(c1), ptr<float>(c2), ptr<const float>(a),
      fptr(b0), fptr(b1), fptr(b2), fptr(bias0), fptr(bias1), fptr(bias2),
      static_cast<int>(m), static_cast<int>(k), static_cast<int>(n0),
      static_cast<int>(n1), static_cast<int>(n2), alpha, beta, bias_full0,
      bias_full1, bias_full2, cur_stream());
}

bool graph_bmm_f32(DevBuf c, DevBuf a, DevBuf b, std::int64_t batch,
                   std::int64_t m, std::int64_t k, std::int64_t n,
                   bool trans_b) {
  if (batch <= 0 || m <= 0 || k <= 0 || n <= 0) return false;
  const dim3 grid(gemm_grid(m, n).x, gemm_grid(m, n).y,
                  static_cast<unsigned>(batch));
  if (trans_b)
    bmm_tiled_kernel<true><<<grid, 256, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const float>(b), m, k, n);
  else
    bmm_tiled_kernel<false><<<grid, 256, 0, cur_stream()>>>(
        ptr<float>(c), ptr<const float>(a), ptr<const float>(b), m, k, n);
  return ok();
}

bool graph_embedding(DevBuf out, DevBuf ids, DevBuf table, std::int64_t rows,
                     std::int64_t dim, bool table_bf16) {
  if (rows <= 0 || dim <= 0) return rows == 0 || dim == 0;
  if (table_bf16)
    embedding_bf16_kernel<<<grid_for(rows * dim), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), ptr<const int32_t>(ids),
        ptr<const __nv_bfloat16>(table), rows, dim);
  else
    embedding_kernel<<<grid_for(rows * dim), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), ptr<const int32_t>(ids), ptr<const float>(table), rows,
        dim);
  return ok();
}

bool graph_permute(DevBuf out, DevBuf in, const std::int64_t* src_strides,
                   std::int64_t rank, std::int64_t out_numel,
                   const std::int64_t* out_dims) {
  if (rank < 0 || rank > kMaxRank || out_numel < 0) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, src_strides, nullptr, rank);
  permute_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), l, out_numel);
  return ok();
}

bool graph_softmax(DevBuf out, DevBuf in, std::int64_t rows,
                   std::int64_t cols) {
  if (rows <= 0 || cols <= 0) return false;
  softmax_kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), cols);
  return ok();
}

bool graph_rms_norm(DevBuf out, DevBuf x, DevBuf w, std::int64_t rows,
                    std::int64_t dim, float eps) {
  if (rows <= 0 || dim <= 0) return false;
  rms_norm_kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x), ptr<const float>(w), dim, eps);
  return ok();
}

bool graph_rope_inplace(DevBuf x, std::int64_t rows, std::int64_t heads,
                        std::int64_t head_dim, std::uint64_t pos0,
                        float theta_base, float freq_scale,
                        std::int64_t rot_dims) {
  if (rows <= 0 || heads <= 0 || head_dim <= 0) return false;
  if (rot_dims < 0 || rot_dims > head_dim || (rot_dims != 0 && rot_dims % 2))
    return false;
  return ::sonicboom::nn::cuda::rope_neox_heads_batched_dev(
      ptr<float>(x), static_cast<int>(head_dim), static_cast<int>(heads),
      static_cast<int>(rows), pos0, theta_base, freq_scale, {},
      static_cast<std::uint64_t>(rot_dims));
}

bool graph_silu_mul(DevBuf out, DevBuf g, DevBuf u, std::int64_t n) {
  if (n < 0) return false;
  if (n == 0) return true;
  silu_mul_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(g), ptr<const float>(u), n);
  return ok();
}

bool graph_relu(DevBuf out, DevBuf in, std::int64_t n) {
  if (n < 0) return false;
  if (n == 0) return true;
  relu_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), n);
  return ok();
}

bool graph_cross_entropy(DevBuf loss, DevBuf logits, DevBuf targets,
                         std::int64_t rows, std::int64_t cols, DevBuf scratch) {
  if (rows <= 0 || cols <= 0) return false;
  if (scratch == 0) return false;
  ce_row_kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<const float>(logits), ptr<const int32_t>(targets), ptr<float>(scratch),
      cols);
  ce_mean_kernel<<<1, kThreads, 0, cur_stream()>>>(
      ptr<const float>(scratch), ptr<const int32_t>(targets), ptr<float>(loss),
      rows);
  return ok();
}

bool graph_lm_head_loss(DevBuf loss, DevBuf hidden, DevBuf emb, DevBuf targets,
                        std::int64_t rows, std::int64_t hidden_dim,
                        std::int64_t vocab, std::int64_t chunk_t,
                        DevBuf scratch, std::uint64_t row_loss_off,
                        std::uint64_t logits_off, bool use_tf32,
                        bool emb_bf16) {
  if (rows <= 0 || hidden_dim <= 0 || vocab <= 0 || loss == 0 ||
      hidden == 0 || emb == 0 || targets == 0 || scratch == 0)
    return false;
  if (chunk_t < 1) chunk_t = 1;
  const std::uint64_t logits_buf = scratch + logits_off;
  const std::uint64_t row_loss_buf = scratch + row_loss_off;
  for (std::int64_t r0 = 0; r0 < rows; r0 += chunk_t) {
    const std::int64_t rc = std::min(chunk_t, rows - r0);
    const DevBuf h_chunk =
        hidden + static_cast<std::uint64_t>(r0) * hidden_dim * sizeof(float);
    const DevBuf t_chunk =
        targets + static_cast<std::uint64_t>(r0) * sizeof(std::int32_t);
    const DevBuf rl_chunk =
        row_loss_buf + static_cast<std::uint64_t>(r0) * sizeof(float);
    const bool gemm_ok =
        use_tf32
            ? graph_gemm(logits_buf, h_chunk, emb, 0, rc, hidden_dim, vocab,
                         /*trans_a=*/false, /*trans_b=*/true, 1.0f, 0.0f,
                         false, true, emb_bf16)
            : graph_matmul_nt(logits_buf, h_chunk, emb, rc, hidden_dim, vocab,
                              emb_bf16);
    if (!gemm_ok) return false;
    lm_ce_row_kernel<<<static_cast<unsigned>(rc), kThreads, 0, cur_stream()>>>(
        ptr<const float>(logits_buf), ptr<const int32_t>(t_chunk),
        ptr<float>(rl_chunk), vocab);
    if (!ok()) return false;
  }
  lm_ce_mean_kernel<<<1, kThreads, 0, cur_stream()>>>(
      ptr<const float>(row_loss_buf), ptr<const int32_t>(targets),
      ptr<float>(loss), rows, vocab);
  return ok();
}

bool graph_lm_head_loss_bwd(DevBuf d_hidden, DevBuf hidden, DevBuf emb,
                            DevBuf targets, DevBuf seed, std::int64_t rows,
                            std::int64_t hidden_dim, std::int64_t vocab,
                            std::int64_t chunk_t, DevBuf scratch,
                            std::uint64_t logits_off, bool use_tf32,
                            bool emb_bf16) {
  if (rows <= 0 || hidden_dim <= 0 || vocab <= 0 || d_hidden == 0 ||
      hidden == 0 || emb == 0 || targets == 0 || seed == 0 || scratch == 0)
    return false;
  if (chunk_t < 1) chunk_t = 1;
  const DevBuf valid_dev = scratch;
  lm_ce_count_kernel<<<1, kThreads, 0, cur_stream()>>>(
      ptr<const int32_t>(targets), ptr<int32_t>(valid_dev), rows, vocab);
  const std::uint64_t logits_buf = scratch + logits_off;
  for (std::int64_t r0 = 0; r0 < rows; r0 += chunk_t) {
    const std::int64_t rc = std::min(chunk_t, rows - r0);
    const DevBuf h_chunk =
        hidden + static_cast<std::uint64_t>(r0) * hidden_dim * sizeof(float);
    const DevBuf t_chunk =
        targets + static_cast<std::uint64_t>(r0) * sizeof(std::int32_t);
    const DevBuf dh_chunk =
        d_hidden + static_cast<std::uint64_t>(r0) * hidden_dim * sizeof(float);
    const bool gemm_ok =
        use_tf32
            ? graph_gemm(logits_buf, h_chunk, emb, 0, rc, hidden_dim, vocab,
                         false, true, 1.0f, 0.0f, false, true, emb_bf16)
            : graph_matmul_nt(logits_buf, h_chunk, emb, rc, hidden_dim, vocab,
                              emb_bf16);
    if (!gemm_ok) return false;
    lm_ce_bwd_kernel<<<static_cast<unsigned>(rc), kThreads, 0, cur_stream()>>>(
        ptr<float>(logits_buf), ptr<const int32_t>(t_chunk),
        ptr<const int32_t>(valid_dev), ptr<const float>(seed), vocab);
    if (!ok()) return false;
    const bool ok2 =
        use_tf32
            ? graph_gemm(dh_chunk, logits_buf, emb, 0, rc, vocab, hidden_dim,
                         false, false, 1.0f, 0.0f, false, true, emb_bf16)
            : graph_matmul(dh_chunk, logits_buf, emb, rc, vocab, hidden_dim,
                           emb_bf16);
    if (!ok2) return false;
  }
  return true;
}

bool graph_add(DevBuf out, DevBuf a, DevBuf b, const std::int64_t* a_strides,
               const std::int64_t* b_strides, const std::int64_t* out_dims,
               std::int64_t rank, std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  ewise_bcast_kernel<false>
      <<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
          ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
          out_numel);
  return ok();
}

bool graph_mul(DevBuf out, DevBuf a, DevBuf b, const std::int64_t* a_strides,
               const std::int64_t* b_strides, const std::int64_t* out_dims,
               std::int64_t rank, std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  ewise_bcast_kernel<true>
      <<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
          ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
          out_numel);
  return ok();
}

bool graph_greater(DevBuf out, DevBuf a, DevBuf b,
                   const std::int64_t* a_strides,
                   const std::int64_t* b_strides,
                   const std::int64_t* out_dims, std::int64_t rank,
                   std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  greater_bcast_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
      out_numel);
  return ok();
}

bool graph_sub(DevBuf out, DevBuf a, DevBuf b,
               const std::int64_t* a_strides,
               const std::int64_t* b_strides,
               const std::int64_t* out_dims, std::int64_t rank,
               std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  sub_bcast_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
      out_numel);
  return ok();
}

bool graph_div(DevBuf out, DevBuf a, DevBuf b,
               const std::int64_t* a_strides,
               const std::int64_t* b_strides,
               const std::int64_t* out_dims, std::int64_t rank,
               std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  div_bcast_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
      out_numel);
  return ok();
}

bool graph_remainder(DevBuf out, DevBuf a, DevBuf b,
                     const std::int64_t* a_strides,
                     const std::int64_t* b_strides,
                     const std::int64_t* out_dims, std::int64_t rank,
                     std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  remainder_bcast_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(a), ptr<const float>(b), l,
      out_numel);
  return ok();
}

bool graph_clamp(DevBuf out, DevBuf in, std::int64_t n, float lo, float hi) {
  if (n < 0) return false;
  if (n == 0) return true;
  clamp_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), n, lo, hi);
  return ok();
}

bool graph_cumsum(DevBuf out, DevBuf in, std::int64_t outer, std::int64_t dim,
                  std::int64_t inner) {
  if (outer <= 0 || dim <= 0 || inner <= 0) return false;
  const std::int64_t total = outer * dim * inner;
  cumsum_kernel<<<grid_for(total), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), outer, dim, inner, total);
  return ok();
}

bool graph_stft(DevBuf out, DevBuf x, DevBuf basis, std::int64_t B,
                std::int64_t L, std::int64_t n_fft, std::int64_t hop,
                std::int64_t frames) {
  if (B <= 0 || L <= 0 || n_fft < 2 || hop <= 0 || frames <= 0) return false;
  if (n_fft % 2 != 0) return false;
  const std::int64_t rows = n_fft + 2;
  stft_kernel<<<grid_for(B * rows * frames), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x), ptr<const float>(basis), B, L,
      n_fft, hop, frames, rows);
  return ok();
}

bool graph_overlap_add(DevBuf out, DevBuf frames, DevBuf window,
                       std::int64_t B, std::int64_t TT, std::int64_t n,
                       std::int64_t hop, std::int64_t out_len) {
  if (B <= 0 || TT <= 0 || n < 2 || hop <= 0 || out_len <= 0) return false;
  overlap_add_kernel<<<grid_for(B * out_len), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(frames), ptr<const float>(window), B,
      TT, n, hop, out_len);
  return ok();
}

bool graph_reduce_sum(DevBuf out, DevBuf in, const std::int64_t* in_dims,
                      const std::int64_t* in_strides,
                      const std::int64_t* out_dims, std::int64_t rank,
                      std::uint64_t axes_mask, std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  const LayoutRef l =
      make_layout(in_dims, in_strides, nullptr, rank, axes_mask);
  reduce_sum_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), l, out_numel);
  return ok();
}

bool graph_adamw_step(DevBuf param_out, DevBuf m1_out, DevBuf m2_out,
                      DevBuf param, DevBuf grad, DevBuf m1, DevBuf m2,
                      std::int64_t n, DevBuf step, float lr, float beta1,
                      float beta2, float eps, float weight_decay) {
  if (n <= 0) return false;
  adamw_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(param_out), ptr<float>(m1_out), ptr<float>(m2_out),
      ptr<const float>(param), ptr<const float>(grad), ptr<const float>(m1),
      ptr<const float>(m2), ptr<const int32_t>(step), n, nullptr,
      static_cast<double>(lr), static_cast<double>(beta1),
      static_cast<double>(beta2), static_cast<double>(eps),
      static_cast<double>(weight_decay));
  return ok();
}

bool graph_adamw_step_lr(DevBuf param_out, DevBuf m1_out, DevBuf m2_out,
                         DevBuf param, DevBuf grad, DevBuf m1, DevBuf m2,
                         std::int64_t n, DevBuf step, DevBuf lr,
                         float beta1, float beta2, float eps,
                         float weight_decay) {
  if (n <= 0) return false;
  adamw_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(param_out), ptr<float>(m1_out), ptr<float>(m2_out),
      ptr<const float>(param), ptr<const float>(grad), ptr<const float>(m1),
      ptr<const float>(m2), ptr<const int32_t>(step), n,
      ptr<const float>(lr), 0.0, static_cast<double>(beta1),
      static_cast<double>(beta2), static_cast<double>(eps),
      static_cast<double>(weight_decay));
  return ok();
}

// The whole optimizer update over contiguous parameter groups: the norm, the
// clip decision and one elementwise AdamW pass. SCRATCH is at least two
// floats (the squared norm and the scale) and is reused across steps.
bool packed_adamw(DevBuf p, DevBuf g, DevBuf m1, DevBuf m2, std::int64_t n,
                  std::int32_t step, float lr, float beta1, float beta2,
                  float eps, float weight_decay, float inv, float max_norm,
                  DevBuf scratch, float* grad_norm_out) {
  if (n <= 0 || p == 0 || g == 0 || m1 == 0 || m2 == 0 || scratch == 0)
    return false;
  const DevBuf sumsq = scratch;
  const DevBuf scale = scratch + sizeof(float);
  packed_norm_kernel<<<1, kThreads, 0, cur_stream()>>>(
      ptr<const float>(g), n, inv, ptr<float>(sumsq));
  packed_scale_kernel<<<1, 1, 0, cur_stream()>>>(
      ptr<const float>(sumsq), max_norm, ptr<float>(scale));
  packed_adamw_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(p), ptr<float>(g), ptr<float>(m1), ptr<float>(m2), n, step,
      static_cast<double>(lr), inv, static_cast<double>(beta1),
      static_cast<double>(beta2), static_cast<double>(eps),
      static_cast<double>(weight_decay), ptr<const float>(scale));
  if (!ok()) return false;
  if (grad_norm_out) {
    if (!dev_sync() || !dev_download(sumsq, grad_norm_out, sizeof(float)))
      return false;
    *grad_norm_out = std::sqrt(*grad_norm_out);
  }
  return true;
}

bool graph_sumsq_acc(DevBuf acc, DevBuf x, std::int64_t n) {
  if (n <= 0) return true; // an empty gradient adds nothing
  sumsq_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<const float>(x), n, ptr<double>(acc));
  return ok();
}

bool graph_scale_copy(DevBuf out, DevBuf in, std::int64_t n, double scale) {
  if (n <= 0) return true;
  scale_copy_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), n, scale);
  return ok();
}

// --- forward-mode primitives (round 25) -------------------------------------

bool graph_conv1d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias, std::int64_t B,
                  std::int64_t C, std::int64_t L, std::int64_t O,
                  std::int64_t K, std::int64_t Lout, std::int64_t stride,
                  std::int64_t padding, std::int64_t dilation,
                  std::int64_t groups, bool use_tf32, bool compensated) {
  if (B <= 0 || C <= 0 || L <= 0 || O <= 0 || K <= 0 || Lout <= 0) return false;
  if (stride <= 0 || padding < 0 || dilation <= 0 || groups <= 0) return false;
  if (C % groups != 0 || O % groups != 0) return false;
  if (compensated) {
    conv1d_kahan_kernel<<<grid_for(B * O * Lout), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), ptr<const float>(x), ptr<const float>(w),
        bias != 0 ? ptr<const float>(bias) : nullptr, B, C, L, O, K, Lout,
        stride, padding, dilation, groups);
    return ok();
  }
  // int-range guard for the implicit-GEMM geometry (the direct kernel below
  // takes int64 and has no such limit).
  constexpr std::int64_t kIntMax = std::numeric_limits<int>::max();
  if (use_tf32 && B <= kIntMax && C <= kIntMax && L <= kIntMax &&
      O <= kIntMax && K <= kIntMax && Lout <= kIntMax && stride <= kIntMax &&
      padding <= kIntMax && dilation <= kIntMax && groups <= kIntMax &&
      tf32::launch_conv1d(
          ptr<float>(out), ptr<const float>(x), ptr<const float>(w),
          bias != 0 ? ptr<const float>(bias) : nullptr, static_cast<int>(B),
          static_cast<int>(C), static_cast<int>(L), static_cast<int>(O),
          static_cast<int>(K), static_cast<int>(Lout),
          static_cast<int>(stride), static_cast<int>(padding),
          static_cast<int>(dilation), static_cast<int>(groups), cur_stream()))
    return true;
  conv1d_kernel<<<grid_for(B * O * Lout), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x), ptr<const float>(w),
      bias != 0 ? ptr<const float>(bias) : nullptr, B, C, L, O, K, Lout,
      stride, padding, dilation, groups);
  return ok();
}

bool graph_conv2d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias, std::int64_t B,
                  std::int64_t C, std::int64_t H, std::int64_t W,
                  std::int64_t O, std::int64_t kH, std::int64_t kW,
                  std::int64_t Hout, std::int64_t Wout, std::int64_t sH,
                  std::int64_t sW, std::int64_t pH, std::int64_t pW,
                  std::int64_t dH, std::int64_t dW, std::int64_t groups,
                  bool use_tf32) {
  if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || O <= 0 || kH <= 0 || kW <= 0 ||
      Hout <= 0 || Wout <= 0)
    return false;
  if (sH <= 0 || sW <= 0 || pH < 0 || pW < 0 || dH <= 0 || dW <= 0 ||
      groups <= 0)
    return false;
  if (C % groups != 0 || O % groups != 0) return false;
  if (use_tf32 && groups == 1) {
    const float* bb = bias != 0 ? ptr<const float>(bias) : nullptr;
    const float* xb = ptr<const float>(x);
    float* ob = ptr<float>(out);
    // 1x1, stride 1, no padding: a per-batch GEMM on the NCHW planes, with
    // no im2col staging at all.
    if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0) {
      const std::int64_t HW = H * W;
      for (std::int64_t b = 0; b < B; ++b) {
        const DevBuf ob_b =
            out + static_cast<DevBuf>(b * O * HW) * sizeof(float);
        const DevBuf xb_b =
            x + static_cast<DevBuf>(b * C * HW) * sizeof(float);
        if (!graph_gemm(ob_b, w, xb_b, 0, O, C, HW, /*trans_a=*/false,
                        /*trans_b=*/false, 1.0f, 0.0f, false, use_tf32,
                        false))
          return false;
      }
      if (bb != nullptr) {
        add_channel_bias_nchw_kernel<<<grid_for(B * O * HW), kThreads, 0,
                                       cur_stream()>>>(ob, bb, B, O, HW);
        return ok();
      }
      return true;
    }
    // General ungrouped 2-D convolution through tiled im2col + graph_gemm.
    // The tile (rows x cols) keeps the col buffer plus the GEMM output within
    // the 64 MiB scratch cap; a single wide output row is split across
    // columns. Ordering of the tile loops is fixed, so the result is
    // deterministic.
    const std::int64_t K = C * kH * kW;
    if (K <= 65536 && K + O <= kConvScratchElems) {
      DevBuf scratch = conv_scratch_buf();
      if (scratch != 0) {
        const std::int64_t n_max = kConvScratchElems / (K + O);
        const std::int64_t tw =
            std::max<std::int64_t>(1, std::min(Wout, n_max));
        const std::int64_t th =
            std::max<std::int64_t>(1, std::min(Hout, n_max / tw));
        float* col = ptr<float>(scratch);
        float* tile = col + K * th * tw;
        for (std::int64_t b = 0; b < B; ++b) {
          const float* x_b = xb + b * C * H * W;
          float* out_b = ob + b * O * Hout * Wout;
          for (std::int64_t h0 = 0; h0 < Hout; h0 += th) {
            const std::int64_t hh = std::min(th, Hout - h0);
            for (std::int64_t w0 = 0; w0 < Wout; w0 += tw) {
              const std::int64_t ww = std::min(tw, Wout - w0);
              const std::int64_t n_tile = hh * ww;
              im2col_2d_kernel<<<grid_for(K * n_tile), kThreads, 0,
                                  cur_stream()>>>(
                  col, x_b, C, H, W, kH, kW, h0, hh, w0, ww, sH, sW, pH, pW,
                  dH, dW, n_tile);
              if (!ok() ||
                  !graph_gemm(reinterpret_cast<DevBuf>(tile), w,
                              reinterpret_cast<DevBuf>(col), 0, O, K, n_tile,
                              /*trans_a=*/false, /*trans_b=*/false, 1.0f,
                              0.0f, false, use_tf32, false))
                return false;
              scatter_conv2d_tile_kernel<<<grid_for(O * n_tile), kThreads, 0,
                                           cur_stream()>>>(
                  out_b, tile, bb, O, Hout, Wout, h0, hh, w0, ww);
              if (!ok()) return false;
            }
          }
        }
        return true;
      }
    }
  }
  conv2d_kernel<<<grid_for(B * O * Hout * Wout), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x), ptr<const float>(w),
      bias != 0 ? ptr<const float>(bias) : nullptr, B, C, H, W, O, kH, kW,
      Hout, Wout, sH, sW, pH, pW, dH, dW, groups);
  return ok();
}

bool graph_conv_transpose2d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias,
                            std::int64_t B, std::int64_t C, std::int64_t H,
                            std::int64_t W, std::int64_t O, std::int64_t kH,
                            std::int64_t kW, std::int64_t Hout,
                            std::int64_t Wout, std::int64_t sH,
                            std::int64_t sW, std::int64_t pH,
                            std::int64_t pW, std::int64_t groups,
                            bool use_tf32) {
  if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || O <= 0 || kH <= 0 || kW <= 0 ||
      Hout <= 0 || Wout <= 0)
    return false;
  if (sH <= 0 || sW <= 0 || pH < 0 || pW < 0 || groups <= 0) return false;
  if (C % groups != 0 || O % groups != 0) return false;
  if (use_tf32 && groups == 1) {
    // The weight is [C, O, kH, kW] row-major, i.e. [C, K] with
    // K = O*kH*kW, so a trans_a GEMM computes col = W^T * x_tile with no
    // repacking. Output bands are disjoint and gathered tap-by-tap in
    // ascending (kh, kw) order: zero atomics, deterministic.
    const std::int64_t K = O * kH * kW;
    const std::int64_t min_ih =
        std::min(H, (kH + sH - 1) / sH);
    const std::int64_t min_iw =
        std::min(W, (kW + sW - 1) / sW);
    if (K <= 65536 && K + C <= kConvScratchElems) {
      const std::int64_t n_in_max = kConvScratchElems / (K + C);
      if (min_ih * min_iw <= n_in_max) {
        DevBuf scratch = conv_scratch_buf();
        if (scratch != 0) {
          std::int64_t ih_budget = std::min(
              H, std::max(min_ih, n_in_max / std::max<std::int64_t>(1, min_iw)));
          const std::int64_t iw_budget =
              std::min(W, n_in_max / ih_budget);
          float* x_tile = ptr<float>(scratch);
          float* col = x_tile + C * n_in_max;
          const float* bb = bias != 0 ? ptr<const float>(bias) : nullptr;
          const float* xb = ptr<const float>(x);
          float* ob = ptr<float>(out);
          for (std::int64_t b = 0; b < B; ++b) {
            const float* x_b = xb + b * C * H * W;
            float* out_b = ob + b * O * Hout * Wout;
            for (std::int64_t oh0 = 0; oh0 < Hout;) {
              const std::int64_t ih_lo_raw =
                  ceil_div(oh0 + pH - (kH - 1), sH);
              std::int64_t oh1 = (ih_lo_raw + ih_budget) * sH - pH;
              if (oh1 <= oh0) oh1 = oh0 + 1;
              if (oh1 > Hout) oh1 = Hout;
              const std::int64_t ih_lo = std::max<std::int64_t>(0, ih_lo_raw);
              const std::int64_t ih_hi_raw =
                  floor_div((oh1 - 1) + pH, sH);
              const std::int64_t ih_hi = std::min(H - 1, ih_hi_raw);
              const std::int64_t n_ih =
                  ih_hi >= ih_lo ? ih_hi - ih_lo + 1 : 0;
              for (std::int64_t ow0 = 0; ow0 < Wout;) {
                const std::int64_t iw_lo_raw =
                    ceil_div(ow0 + pW - (kW - 1), sW);
                std::int64_t ow1 = (iw_lo_raw + iw_budget) * sW - pW;
                if (ow1 <= ow0) ow1 = ow0 + 1;
                if (ow1 > Wout) ow1 = Wout;
                const std::int64_t iw_lo =
                    std::max<std::int64_t>(0, iw_lo_raw);
                const std::int64_t iw_hi_raw =
                    floor_div((ow1 - 1) + pW, sW);
                const std::int64_t iw_hi = std::min(W - 1, iw_hi_raw);
                const std::int64_t n_iw =
                    iw_hi >= iw_lo ? iw_hi - iw_lo + 1 : 0;
                const std::int64_t n_in = n_ih * n_iw;
                if (n_in > 0) {
                  gather_patch_2d_kernel<<<grid_for(C * n_in), kThreads, 0,
                                           cur_stream()>>>(
                      x_tile, x_b, C, H, W, ih_lo, iw_lo, n_ih, n_iw);
                  if (!ok() ||
                      !graph_gemm(reinterpret_cast<DevBuf>(col), w,
                                  reinterpret_cast<DevBuf>(x_tile), 0, K, C,
                                  n_in, /*trans_a=*/true, /*trans_b=*/false,
                                  1.0f, 0.0f, false, use_tf32, false))
                    return false;
                }
                col2im_tile_kernel<<<grid_for(O * (oh1 - oh0) * (ow1 - ow0)),
                                     kThreads, 0, cur_stream()>>>(
                    out_b, col, bb, O, Hout, Wout, oh0, oh1, ow0, ow1, ih_lo,
                    n_ih > 0 ? ih_hi : -1, iw_lo, n_iw > 0 ? iw_hi : -1, n_iw,
                    n_in, kH, kW, sH, sW, pH, pW);
                if (!ok()) return false;
                ow0 = ow1;
              }
              oh0 = oh1;
            }
          }
          return true;
        }
      }
    }
  }
  conv_transpose2d_kernel<<<grid_for(B * O * Hout * Wout), kThreads, 0,
                            cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x), ptr<const float>(w),
      bias != 0 ? ptr<const float>(bias) : nullptr, B, C, H, W, O, kH, kW,
      Hout, Wout, sH, sW, pH, pW, groups);
  return ok();
}

bool graph_attention(DevBuf out, DevBuf q, DevBuf k, DevBuf v, DevBuf mask,
                     DevBuf scale, std::int64_t batch_heads, std::int64_t seq,
                     std::int64_t head_dim, bool use_tf32) {
  constexpr std::int64_t kIntMax = std::numeric_limits<int>::max();
  if (batch_heads <= 0 || seq <= 0 || batch_heads > kIntMax ||
      seq > kIntMax)
    return false;
  return tf32::launch_attention(ptr<float>(out), ptr<const float>(q),
                                ptr<const float>(k), ptr<const float>(v),
                                ptr<const float>(mask),
                                ptr<const float>(scale),
                                static_cast<int>(batch_heads),
                                static_cast<int>(seq),
                                static_cast<int>(head_dim), use_tf32,
                                cur_stream());
}

bool graph_pad(DevBuf out, DevBuf in, const std::int64_t* out_dims,
               const std::int64_t* in_dims, const std::int64_t* begins,
               std::int64_t rank, std::int64_t out_numel, float value) {
  if (rank < 0 || rank > kMaxRank || out_numel < 0) return false;
  if (out_numel == 0) return true;
  PadRef p{};
  p.rank = rank;
  std::int64_t stride = 1;
  for (std::int64_t d = rank - 1; d >= 0; --d) {
    p.out_dims[d] = out_dims[d];
    p.in_dims[d] = in_dims[d];
    p.in_strides[d] = stride;
    p.begins[d] = begins[d];
    stride *= in_dims[d];
  }
  pad_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), p, out_numel, value);
  return ok();
}

bool graph_repeat_interleave(DevBuf out, DevBuf in,
                             const std::int64_t* out_dims,
                             const std::int64_t* in_dims, std::int64_t rank,
                             std::int64_t axis, std::int64_t repeats,
                             std::int64_t out_numel) {
  if (rank <= 0 || rank > kMaxRank || out_numel < 0 || axis < 0 ||
      axis >= rank || repeats <= 0)
    return false;
  if (out_numel == 0) return true;
  RepeatRef r{};
  r.rank = rank;
  r.axis = axis;
  r.repeats = repeats;
  std::int64_t stride = 1;
  for (std::int64_t d = rank - 1; d >= 0; --d) {
    r.out_dims[d] = out_dims[d];
    r.in_strides[d] = stride;
    stride *= in_dims[d];
  }
  repeat_interleave_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), r, out_numel);
  return ok();
}

bool graph_slice_copy(DevBuf out, DevBuf in, const std::int64_t* out_dims,
                      const std::int64_t* src_strides,
                      const std::int64_t* starts, std::int64_t rank,
                      std::int64_t out_numel) {
  if (rank <= 0 || rank > kMaxRank || out_numel < 0) return false;
  if (out_numel == 0) return true;
  std::int64_t pad = 0;
  for (std::int64_t d = 0; d < rank; ++d) pad += starts[d] * src_strides[d];
  const LayoutRef l = make_layout(out_dims, src_strides, nullptr, rank);
  permute_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in) + pad, l, out_numel);
  return ok();
}

bool graph_concat_part(DevBuf out, DevBuf in, const std::int64_t* in_dims,
                       const std::int64_t* out_dims, std::int64_t rank,
                       std::int64_t axis, std::int64_t axis_offset,
                       std::int64_t in_numel) {
  if (rank <= 0 || rank > kMaxRank || in_numel < 0 || axis < 0 || axis >= rank)
    return false;
  if (in_numel == 0) return true;
  ConcatRef r{};
  r.rank = rank;
  r.axis = axis;
  r.axis_offset = axis_offset;
  std::int64_t stride = 1;
  for (std::int64_t d = rank - 1; d >= 0; --d) {
    r.in_dims[d] = in_dims[d];
    r.out_strides[d] = stride;
    stride *= out_dims[d];
  }
  concat_part_kernel<<<grid_for(in_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), r, in_numel);
  return ok();
}

bool graph_layer_norm(DevBuf out, DevBuf x, DevBuf w, DevBuf b,
                      std::int64_t rows, std::int64_t dim, float eps) {
  if (rows <= 0 || dim <= 0) return false;
  layer_norm_kernel<<<static_cast<unsigned>(rows), kThreads, 0,
                      cur_stream()>>>(
      ptr<float>(out), ptr<const float>(x),
      w != 0 ? ptr<const float>(w) : nullptr,
      b != 0 ? ptr<const float>(b) : nullptr, dim, eps);
  return ok();
}

static bool dense_strides(const std::int64_t* dims,
                          const std::int64_t* strides, std::int64_t rank) {
  std::int64_t expected = 1;
  for (std::int64_t d = rank - 1; d >= 0; --d) {
    if (strides[d] != expected) return false;
    expected *= dims[d];
  }
  return true;
}

bool graph_add_rms_norm(DevBuf out, DevBuf sum_out, DevBuf a, DevBuf b,
                        DevBuf w, const std::int64_t* a_strides,
                        const std::int64_t* b_strides,
                        const std::int64_t* out_dims, std::int64_t rank,
                        std::int64_t rows, std::int64_t dim, float eps) {
  if (rows <= 0 || dim <= 0 || rank < 0 || rank > kMaxRank) return false;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  const bool dense = dense_strides(out_dims, a_strides, rank) &&
                     dense_strides(out_dims, b_strides, rank);
  auto kernel = dense ? add_rms_norm_kernel<true> : add_rms_norm_kernel<false>;
  kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), sum_out != 0 ? ptr<float>(sum_out) : nullptr,
      ptr<const float>(a), ptr<const float>(b), ptr<const float>(w), l, dim,
      eps);
  return ok();
}

bool graph_add_layer_norm(DevBuf out, DevBuf sum_out, DevBuf a, DevBuf b,
                          DevBuf w, DevBuf bias,
                          const std::int64_t* a_strides,
                          const std::int64_t* b_strides,
                          const std::int64_t* out_dims, std::int64_t rank,
                          std::int64_t rows, std::int64_t dim, float eps) {
  if (rows <= 0 || dim <= 0 || rank < 0 || rank > kMaxRank) return false;
  const LayoutRef l = make_layout(out_dims, a_strides, b_strides, rank);
  const bool dense = dense_strides(out_dims, a_strides, rank) &&
                     dense_strides(out_dims, b_strides, rank);
  auto kernel =
      dense ? add_layer_norm_kernel<true> : add_layer_norm_kernel<false>;
  kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), sum_out != 0 ? ptr<float>(sum_out) : nullptr,
      ptr<const float>(a), ptr<const float>(b),
      w != 0 ? ptr<const float>(w) : nullptr,
      bias != 0 ? ptr<const float>(bias) : nullptr, l, dim, eps);
  return ok();
}

bool graph_elementwise_chain(DevBuf out, const DevBuf* inputs,
                             std::int64_t n_inputs,
                             const std::int64_t* strides,
                             const std::int64_t* out_dims, std::int64_t rank,
                             const std::int32_t* program, std::int64_t n_instr,
                             std::int64_t out_numel) {
  if (out_numel < 0 || n_inputs <= 0 || n_inputs > kGlueMaxOperands)
    return false;
  if (rank < 0 || rank > kMaxRank) return false;
  if (n_instr <= 0 || n_instr > kGlueMaxInstructions) return false;
  if (out_numel == 0) return true;
  ChainArgs c{};
  for (std::int64_t i = 0; i < n_inputs; ++i) {
    c.inputs[i] = ptr<const float>(inputs[i]);
    for (std::int64_t d = 0; d < rank; ++d)
      c.strides[i][d] = strides[i * rank + d];
    if (dense_strides(out_dims, strides + i * rank, rank))
      c.dense_mask |= std::uint64_t{1} << i;
  }
  for (std::int64_t d = 0; d < rank; ++d) c.dims[d] = out_dims[d];
  for (std::int64_t k = 0; k < n_instr * 3; ++k) c.program[k] = program[k];
  c.rank = static_cast<std::int32_t>(rank);
  c.n_inputs = static_cast<std::int32_t>(n_inputs);
  c.n_instr = static_cast<std::int32_t>(n_instr);
  const auto launch = [&](auto kernel) {
    kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
        ptr<float>(out), c, out_numel);
  };
  if (n_instr <= 2) launch(elementwise_chain_kernel<2>);
  else if (n_instr <= 4) launch(elementwise_chain_kernel<4>);
  else if (n_instr <= 8) launch(elementwise_chain_kernel<8>);
  else launch(elementwise_chain_kernel<16>);
  return ok();
}

bool graph_snake(DevBuf out, const DevBuf* inputs,
                 const std::int64_t* strides, const std::int64_t* out_dims,
                 std::int64_t rank, std::int64_t out_numel) {
  if (out_numel < 0 || rank < 0 || rank > kMaxRank) return false;
  if (out_numel == 0) return true;
  GlueArgs g{};
  for (int i = 0; i < 3; ++i) {
    g.inputs[i] = ptr<const float>(inputs[i]);
    for (std::int64_t d = 0; d < rank; ++d)
      g.strides[i][d] = strides[i * rank + d];
    if (dense_strides(out_dims, strides + i * rank, rank))
      g.dense_mask |= std::uint64_t{1} << i;
  }
  for (std::int64_t d = 0; d < rank; ++d) g.dims[d] = out_dims[d];
  g.rank = static_cast<std::int32_t>(rank);
  snake_kernel<<<grid_for(out_numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), g, out_numel);
  return ok();
}

bool graph_add_layer_norm_modulate(DevBuf out, DevBuf sum_out,
                                   const DevBuf* inputs,
                                   const std::int64_t* strides,
                                   const std::int64_t* out_dims,
                                   std::int64_t rank, std::int64_t rows,
                                   std::int64_t dim, float eps) {
  if (rows <= 0 || dim <= 0 || rank < 0 || rank > kMaxRank) return false;
  GlueArgs g{};
  for (int i = 0; i < 5; ++i) {
    g.inputs[i] = ptr<const float>(inputs[i]);
    for (std::int64_t d = 0; d < rank; ++d)
      g.strides[i][d] = strides[i * rank + d];
    if (dense_strides(out_dims, strides + i * rank, rank))
      g.dense_mask |= std::uint64_t{1} << i;
  }
  for (std::int64_t d = 0; d < rank; ++d) g.dims[d] = out_dims[d];
  g.rank = static_cast<std::int32_t>(rank);
  const bool dense_ab = dense_strides(out_dims, strides, rank) &&
                        dense_strides(out_dims, strides + rank, rank);
  auto kernel = dense_ab ? add_layer_norm_modulate_kernel<true>
                         : add_layer_norm_modulate_kernel<false>;
  kernel<<<static_cast<unsigned>(rows), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), sum_out != 0 ? ptr<float>(sum_out) : nullptr, g, dim,
      eps);
  return ok();
}

bool graph_l2_normalize(DevBuf out, DevBuf in, std::int64_t numel,
                        std::int64_t dim, std::int64_t inner, float eps) {
  if (numel < 0 || dim <= 0 || inner <= 0) return false;
  if (numel == 0) return true;
  l2_normalize_kernel<<<grid_for(numel), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), numel, dim, inner, eps);
  return ok();
}


bool graph_conv1d_bwd(DevBuf dX, DevBuf x, DevBuf w, DevBuf dY,
                      std::int64_t B, std::int64_t C, std::int64_t L,
                      std::int64_t O, std::int64_t K, std::int64_t Lout,
                      std::int64_t stride, std::int64_t padding,
                      std::int64_t dilation, std::int64_t groups) {
  (void)x;
  if (B <= 0 || C <= 0 || L <= 0 || O <= 0 || K <= 0 || Lout <= 0 ||
      stride <= 0 || padding < 0 || dilation <= 0)
    return false;
  if (groups <= 0) groups = 1;
  if (C % groups || O % groups) return false;
  const std::int64_t cpg = C / groups;
  const std::int64_t og = O / groups;
  conv1d_bwd_kernel<<<grid_for(B * C * L), kThreads, 0, cur_stream()>>>(
      ptr<const float>(w), ptr<const float>(dY), ptr<float>(dX), B, C, L, O, K,
      Lout, stride, padding, dilation, cpg, og);
  return ok();
}

bool graph_l2norm_bwd(DevBuf dX, DevBuf x, DevBuf dY, std::int64_t outer,
                      std::int64_t dim, std::int64_t inner, float eps) {
  if (outer <= 0 || dim <= 0 || inner <= 0) return false;
  const std::int64_t nvec = outer * inner;
  l2norm_bwd_kernel<<<grid_for(nvec), kThreads, 0, cur_stream()>>>(
      ptr<const float>(x), ptr<const float>(dY), ptr<float>(dX), nvec, dim,
      inner, eps);
  return ok();
}

bool graph_gdn_recurrence(DevBuf o, DevBuf qn, DevBuf kn, DevBuf v,
                          DevBuf beta_raw, DevBuf a_raw, DevBuf a_log,
                          DevBuf dt_bias, std::int64_t T,
                          std::int64_t key_heads, std::int64_t value_heads,
                          std::int64_t key_dim, std::int64_t value_dim) {
  if (T <= 0 || key_heads <= 0 || value_heads <= 0 || key_dim <= 0 ||
      value_dim <= 0 || value_heads % key_heads != 0)
    return false;
  if (gdn_max_dyn_smem == 0) gdn_shared_init();
  const std::uint64_t smem =
      static_cast<std::uint64_t>(key_dim * value_dim) * sizeof(float);
  if (smem > static_cast<std::uint64_t>(gdn_max_dyn_smem)) return false;
  unsigned threads = static_cast<unsigned>(
      ((value_dim > 32 ? value_dim : 32) + 31) / 32 * 32);
  if (threads > 1024) return false;
  const double scale = 1.0 / std::sqrt(static_cast<double>(key_dim));
  gdn_recurrence_kernel<<<static_cast<unsigned>(value_heads), threads, smem,
                          cur_stream()>>>(
      ptr<const float>(qn), ptr<const float>(kn), ptr<const float>(v),
      ptr<const float>(beta_raw), ptr<const float>(a_raw),
      ptr<const float>(a_log), ptr<const float>(dt_bias), ptr<float>(o), T,
      key_heads, value_heads, key_dim, value_dim, scale);
  return ok();
}

bool graph_gdn_recurrence_bwd(DevBuf dqn, DevBuf dkn, DevBuf dv,
                              DevBuf dbeta_raw, DevBuf da_raw, DevBuf qn,
                              DevBuf kn, DevBuf v, DevBuf beta_raw,
                              DevBuf a_raw, DevBuf a_log, DevBuf dt_bias,
                              DevBuf dO, std::int64_t T,
                              std::int64_t key_heads,
                              std::int64_t value_heads, std::int64_t key_dim,
                              std::int64_t value_dim, DevBuf scratch) {
  if (T <= 0 || key_heads <= 0 || value_heads <= 0 || key_dim <= 0 ||
      value_dim <= 0 || key_heads != value_heads || scratch == 0)
    return false;
  if (gdn_max_dyn_smem == 0) gdn_shared_init();
  const std::uint64_t smem =
      static_cast<std::uint64_t>(key_dim * value_dim) * sizeof(float);
  if (smem > static_cast<std::uint64_t>(gdn_max_dyn_smem)) return false;
  unsigned threads = static_cast<unsigned>(
      ((value_dim > 32 ? value_dim : 32) + 31) / 32 * 32);
  if (threads > 1024) return false;
  const double scale = 1.0 / std::sqrt(static_cast<double>(key_dim));
  gdn_recurrence_bwd_kernel<<<static_cast<unsigned>(value_heads), threads,
                              smem, cur_stream()>>>(
      ptr<const float>(qn), ptr<const float>(kn), ptr<const float>(v),
      ptr<const float>(beta_raw), ptr<const float>(a_raw),
      ptr<const float>(a_log), ptr<const float>(dt_bias),
      ptr<const float>(dO), ptr<float>(dqn), ptr<float>(dkn),
      ptr<float>(dv), ptr<float>(dbeta_raw), ptr<float>(da_raw),
      ptr<float>(scratch), T, key_heads, value_heads, key_dim, value_dim,
      scale);
  return ok();
}

bool graph_unary(DevBuf out, DevBuf in, std::int64_t n, UnaryKind kind) {
  const int k = static_cast<int>(kind);
  if (n < 0 || k < 0 || k > static_cast<int>(UnaryKind::Elu)) return false;
  if (n == 0) return true;
  unary_kernel<<<grid_for(n), kThreads, 0, cur_stream()>>>(
      ptr<float>(out), ptr<const float>(in), n, k);
  return ok();
}

} // namespace sonicboom::training::detail
