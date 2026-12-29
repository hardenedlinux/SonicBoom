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

// Device kernel for the Flow-Matching music DiT: bidirectional multi-head
// attention over a window of up to 768 latent frames. One block of 32 lanes
// per (token, head); scores are reduced with warp shuffles and softmax walks
// all keys in ascending order.

#include "music_dit_kernels.h"

#include <cuda_runtime.h>

#include <cstdio>

namespace sonicboom::music::dit::cuda {
namespace {

const char* g_last_error = "";

bool check(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return true;
  static char buf[256];
  std::snprintf(buf, sizeof(buf), "%s: %s", what, cudaGetErrorString(err));
  g_last_error = buf;
  return false;
}

__global__ void k_music_attn_bidir_f32(const float* __restrict__ q,
                                       const float* __restrict__ k,
                                       const float* __restrict__ v,
                                       float* __restrict__ out, int tokens,
                                       int heads, int head_dim, float scale) {
  const int lane = threadIdx.x;
  const int blk = blockIdx.x;
  const int head = blk % heads;
  const int t = blk / heads;
  extern __shared__ float smem_f32[];  // scores [tokens]
  const int chunks = (head_dim + 31) / 32;
  float qv[8];
  for (int m = 0; m < chunks; ++m) {
    const int d = lane + 32 * m;
    qv[m] = d < head_dim ? q[((size_t)t * heads + head) * head_dim + d] : 0.0f;
  }
  for (int j = 0; j < tokens; ++j) {
    const float* krow = k + ((size_t)j * heads + head) * head_dim;
    float dot = 0.0f;
    for (int m = 0; m < chunks; ++m) {
      const int d = lane + 32 * m;
      if (d < head_dim) dot += qv[m] * krow[d];
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float full = __shfl_sync(0xffffffffu, dot, 0);
    if (lane == 0) smem_f32[j] = full * scale;
  }
  __syncwarp();
  float maxv = -INFINITY;
  for (int j = 0; j < tokens; ++j)
    if (smem_f32[j] > maxv) maxv = smem_f32[j];
  float denom = 0.0f;
  for (int j = 0; j < tokens; ++j) denom += expf(smem_f32[j] - maxv);
  float acc[8];
  for (int m = 0; m < chunks; ++m) acc[m] = 0.0f;
  for (int j = 0; j < tokens; ++j) {
    const float p = expf(smem_f32[j] - maxv) / denom;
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

}  // namespace

const char* last_error() { return g_last_error; }

bool attention_bidir_f32(const float* q, const float* k, const float* v,
                         float* out, int tokens, int heads, int head_dim,
                         float scale) {
  if (tokens <= 0) return true;
  if (head_dim <= 0 || head_dim > 256) {
    g_last_error = "music dit attention: head_dim out of range";
    return false;
  }
  const size_t smem = (size_t)tokens * sizeof(float);
  k_music_attn_bidir_f32<<<tokens * heads, 32, smem>>>(
      q, k, v, out, tokens, heads, head_dim, scale);
  return check(cudaGetLastError(), "k_music_attn_bidir_f32");
}

}  // namespace sonicboom::music::dit::cuda
