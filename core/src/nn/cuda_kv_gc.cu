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

// CUDA kernels for generational KV cache GC (gkvgc): observation-ring
// recording, old-generation importance scoring, and in-place row compaction.
// Kept in its own small translation unit so builds stay incremental.

#include <sonicboom/nn/cuda_kv_gc.h>

#include "cuda_stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sonicboom::nn::cuda {
namespace {

constexpr int kThreads = 256;

__global__ void kv_gc_record_q_rows_kernel(float* obs_q, const float* q,
                                           const uint64_t* pos_start,
                                           uint32_t rows, uint32_t obs_window,
                                           uint32_t row_elems) {
  const uint64_t start = *pos_start;
  const uint64_t total = static_cast<uint64_t>(rows) * row_elems;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    const uint32_t r = static_cast<uint32_t>(i / row_elems);
    const uint32_t c = static_cast<uint32_t>(i - static_cast<uint64_t>(r) * row_elems);
    const uint64_t slot = (start + r) % obs_window;
    obs_q[slot * row_elems + c] = q[i];
  }
}

__device__ __forceinline__ float block_sum(float v, float* red) {
  const int tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  return red[0];
}

__device__ __forceinline__ float block_max(float v, float* red) {
  const int tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  for (int off = kThreads / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  return red[0];
}

// One block per (observation, query-head) row. `k_dtype`: 0=F32, 1=F16, 2=Q8.
template <int kDtype>
__global__ void kv_gc_score_old_kernel(const float* obs_q,
                                       const char* k_cache, uint64_t kv_len,
                                       uint64_t n_sink, uint64_t n_young,
                                       uint32_t n_obs, uint32_t n_heads_q,
                                       uint32_t n_heads_kv, uint32_t head_dim,
                                       float scale, float* logits,
                                       float* partial) {
  const uint32_t total_rows = n_obs * n_heads_q;
  const uint32_t row = blockIdx.x;
  if (row >= total_rows) return;
  const uint32_t w = row / n_heads_q;
  const uint32_t hq = row - w * n_heads_q;
  const uint32_t group = n_heads_q >= n_heads_kv ? (n_heads_q / n_heads_kv) : 1;
  uint32_t hkv = hq / group;
  if (hkv >= n_heads_kv) hkv = n_heads_kv - 1;

  const uint64_t old_len = kv_len - n_sink - n_young;
  const uint64_t nd = head_dim;
  const uint64_t head_row_bytes =
      kDtype == 0 ? nd * sizeof(float)
                  : (kDtype == 1 ? nd * sizeof(uint16_t) : nd + sizeof(float));
  const uint64_t slot_bytes = head_row_bytes * n_heads_kv;

  const float* qrow =
      obs_q + (static_cast<uint64_t>(w) * n_heads_q + hq) * head_dim;
  const int tid = threadIdx.x;
  __shared__ float red[kThreads];

  // Pass 1: logits for all live keys, block max.
  float local_max = -INFINITY;
  for (uint64_t s = tid; s < kv_len; s += kThreads) {
    const char* kr =
        k_cache + s * slot_bytes + static_cast<uint64_t>(hkv) * head_row_bytes;
    float dot = 0.0f;
    if constexpr (kDtype == 0) {
      const float* kf = reinterpret_cast<const float*>(kr);
#pragma unroll 4
      for (uint32_t d = 0; d < head_dim; ++d) dot += qrow[d] * kf[d];
    } else if constexpr (kDtype == 1) {
      const __half* kh = reinterpret_cast<const __half*>(kr);
#pragma unroll 4
      for (uint32_t d = 0; d < head_dim; ++d)
        dot += qrow[d] * __half2float(kh[d]);
    } else {
      const int8_t* kq = reinterpret_cast<const int8_t*>(kr);
      for (uint32_t d = 0; d < head_dim; ++d)
        dot += qrow[d] * static_cast<float>(kq[d]);
      const float kscale = *reinterpret_cast<const float*>(kr + head_dim);
      dot *= kscale;
    }
    const float logit = dot * scale;
    logits[static_cast<uint64_t>(row) * kv_len + s] = logit;
    local_max = fmaxf(local_max, logit);
  }
  const float max_logit = block_max(local_max, red);

  // Pass 2: softmax denominator.
  float local_sum = 0.0f;
  for (uint64_t s = tid; s < kv_len; s += kThreads) {
    const float e = expf(logits[static_cast<uint64_t>(row) * kv_len + s] -
                         max_logit);
    local_sum += e;
  }
  const float denom = block_sum(local_sum, red);
  const float inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;

  // Pass 3: write per-observation probabilities for the old generation.
  for (uint64_t s = n_sink + tid; s < kv_len - n_young; s += kThreads) {
    const float e =
        expf(logits[static_cast<uint64_t>(row) * kv_len + s] - max_logit);
    partial[static_cast<uint64_t>(row) * old_len + (s - n_sink)] =
        e * inv_denom;
  }
}

__global__ void kv_gc_reduce_scores_kernel(const float* partial,
                                           float* old_scores,
                                           uint32_t total_rows,
                                           uint32_t old_len) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= old_len) return;
  float sum = 0.0f;
  for (uint32_t r = 0; r < total_rows; ++r)
    sum += partial[static_cast<uint64_t>(r) * old_len + i];
  old_scores[i] = sum;
}

__global__ void kv_gc_gather_vec_kernel(char* dst, const char* src,
                                        const uint32_t* keep, uint64_t nvec,
                                        uint64_t row_bytes) {
  const uint64_t r = blockIdx.x;
  const uint64_t v =
      static_cast<uint64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (v >= nvec) return;
  uint4* d = reinterpret_cast<uint4*>(dst + r * row_bytes);
  const uint4* s =
      reinterpret_cast<const uint4*>(src +
                                     static_cast<uint64_t>(keep[r]) * row_bytes);
  d[v] = s[v];
}

__global__ void kv_gc_gather_byte_kernel(char* dst, const char* src,
                                         const uint32_t* keep, uint64_t nbytes,
                                         uint64_t row_bytes) {
  const uint64_t r = blockIdx.x;
  const uint64_t b =
      static_cast<uint64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (b >= nbytes) return;
  dst[r * row_bytes + b] =
      src[static_cast<uint64_t>(keep[r]) * row_bytes + b];
}

inline bool check_launch(cudaStream_t stream) noexcept {
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool kv_gc_record_q_rows_dev(float* obs_q, const float* q,
                             const uint64_t* pos_start, uint32_t rows,
                             uint32_t obs_window, uint32_t row_elems,
                             void* stream) {
  if (rows == 0 || obs_window == 0 || row_elems == 0) return true;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint64_t total = static_cast<uint64_t>(rows) * row_elems;
  uint64_t blocks = (total + kThreads - 1) / kThreads;
  if (blocks > 4096) blocks = 4096;
  if (blocks == 0) blocks = 1;
  kv_gc_record_q_rows_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, s>>>(
      obs_q, q, pos_start, rows, obs_window, row_elems);
  return check_launch(s);
}

bool kv_gc_record_q_dev(float* obs_q, const float* q, const uint64_t* pos,
                        uint32_t obs_window, uint32_t row_elems, void* stream) {
  return kv_gc_record_q_rows_dev(obs_q, q, pos, 1, obs_window, row_elems,
                                 stream);
}

bool kv_gc_score_old_dev(const float* obs_q, const void* k_cache,
                         planner::KvDtype dtype, uint64_t kv_len,
                         uint64_t n_slots, uint64_t n_sink, uint64_t n_young,
                         uint32_t n_obs, uint32_t n_heads_q,
                         uint32_t n_heads_kv, uint32_t head_dim, float scale,
                         float* old_scores, float* partial_scratch,
                         void* stream) {
  (void)n_slots;
  if (kv_len <= n_sink + n_young) return false;
  const uint64_t old_len64 = kv_len - n_sink - n_young;
  if (old_len64 > UINT32_MAX) return false;
  const uint32_t old_len = static_cast<uint32_t>(old_len64);
  const uint32_t total_rows = n_obs * n_heads_q;
  if (total_rows == 0) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(old_scores, 0, old_len * sizeof(float), s) !=
        cudaSuccess)
      return false;
    return check_launch(s);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  float* logits = partial_scratch;
  float* partial = partial_scratch + static_cast<uint64_t>(total_rows) * kv_len;
  const char* kc = static_cast<const char*>(k_cache);
  switch (dtype) {
    case planner::KvDtype::F32:
      kv_gc_score_old_kernel<0><<<total_rows, kThreads, 0, s>>>(
          obs_q, kc, kv_len, n_sink, n_young, n_obs, n_heads_q, n_heads_kv,
          head_dim, scale, logits, partial);
      break;
    case planner::KvDtype::F16:
      kv_gc_score_old_kernel<1><<<total_rows, kThreads, 0, s>>>(
          obs_q, kc, kv_len, n_sink, n_young, n_obs, n_heads_q, n_heads_kv,
          head_dim, scale, logits, partial);
      break;
    case planner::KvDtype::Q8:
      kv_gc_score_old_kernel<2><<<total_rows, kThreads, 0, s>>>(
          obs_q, kc, kv_len, n_sink, n_young, n_obs, n_heads_q, n_heads_kv,
          head_dim, scale, logits, partial);
      break;
    default:
      return false;
  }
  if (!check_launch(s)) return false;
  const uint32_t blocks = (old_len + kThreads - 1) / kThreads;
  kv_gc_reduce_scores_kernel<<<blocks, kThreads, 0, s>>>(
      partial, old_scores, total_rows, old_len);
  return check_launch(s);
}

bool kv_gc_compact_rows_dev(void* buf, void* scratch,
                            const uint32_t* keep_map, uint64_t new_len,
                            uint64_t row_bytes, void* stream) {
  if (new_len == 0 || row_bytes == 0) return true;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  char* dst = static_cast<char*>(scratch);
  const char* src = static_cast<const char*>(buf);
  const uintptr_t a_buf = reinterpret_cast<uintptr_t>(buf);
  const uintptr_t a_scr = reinterpret_cast<uintptr_t>(scratch);
  const bool vec = (row_bytes % 16 == 0) && (a_buf % 16 == 0) &&
                   (a_scr % 16 == 0);
  if (vec) {
    const uint64_t nvec = row_bytes / 16;
    const uint64_t yblocks = (nvec + kThreads - 1) / kThreads;
    dim3 grid(static_cast<unsigned>(new_len), static_cast<unsigned>(yblocks));
    kv_gc_gather_vec_kernel<<<grid, kThreads, 0, s>>>(dst, src, keep_map, nvec,
                                                      row_bytes);
  } else {
    const uint64_t yblocks = (row_bytes + kThreads - 1) / kThreads;
    dim3 grid(static_cast<unsigned>(new_len), static_cast<unsigned>(yblocks));
    kv_gc_gather_byte_kernel<<<grid, kThreads, 0, s>>>(dst, src, keep_map,
                                                       row_bytes, row_bytes);
  }
  if (!check_launch(s)) return false;
  if (cudaMemcpyAsync(buf, scratch, new_len * row_bytes,
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess)
    return false;
  return check_launch(s);
}

}  // namespace sonicboom::nn::cuda
