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

// Looped Transformer CUDA attention kernel: causal MHA over a persistent KV
// cache [past + tokens, heads, head_dim]. One warp per (token, head); each lane
// owns head_dim/32 query dimensions; streaming softmax in ascending key order.

#include "looped_transformer_kernels.h"

#include <cuda_runtime.h>

namespace sonicboom::model::cuda {
namespace {

constexpr int kMaxDimsPerLane = 16;  // head_dim up to 512

__global__ void k_looped_attention_f32(const float* __restrict__ q,
                                       const float* __restrict__ k,
                                       const float* __restrict__ v,
                                       float* __restrict__ out, int tokens,
                                       int heads, int head_dim, int past,
                                       float scale) {
  const int lane = threadIdx.x;  // warp of 32
  const int h = blockIdx.x % heads;
  const int t = blockIdx.x / heads;
  if (t >= tokens) return;
  const float* qh = q + ((size_t)t * heads + h) * head_dim;
  float qv[kMaxDimsPerLane];
  float acc[kMaxDimsPerLane];
  int nd = 0;
  for (int d = lane; d < head_dim; d += 32) {
    qv[nd] = qh[d];
    acc[nd] = 0.0f;
    ++nd;
  }
  const int allowed = past + t;
  float m = 0.0f;
  float l = 0.0f;
  for (int j = 0; j <= allowed; ++j) {
    const float* kh = k + ((size_t)j * heads + h) * head_dim;
    float dot = 0.0f;
    int idx = 0;
    for (int d = lane; d < head_dim; d += 32) {
      dot += qv[idx] * kh[d];
      ++idx;
    }
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float sc = dot * scale;
    const float* vh = v + ((size_t)j * heads + h) * head_dim;
    if (j == 0) {
      m = sc;
      l = 1.0f;
      idx = 0;
      for (int d = lane; d < head_dim; d += 32) {
        acc[idx] = vh[d];
        ++idx;
      }
      continue;
    }
    const float new_m = sc > m ? sc : m;
    const float a = expf(m - new_m);
    const float b = expf(sc - new_m);
    l = l * a + b;
    idx = 0;
    for (int d = lane; d < head_dim; d += 32) {
      acc[idx] = acc[idx] * a + b * vh[d];
      ++idx;
    }
    m = new_m;
  }
  const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  float* oh = out + ((size_t)t * heads + h) * head_dim;
  int idx = 0;
  for (int d = lane; d < head_dim; d += 32) {
    oh[d] = acc[idx] * inv_l;
    ++idx;
  }
}

}  // namespace

bool launch_looped_attention_f32(const float* q, const float* k,
                                 const float* v, float* out, uint32_t tokens,
                                 uint32_t heads, uint32_t head_dim,
                                 uint32_t past, float scale) {
  if (tokens == 0 || heads == 0 || head_dim == 0) return true;
  if (head_dim > static_cast<uint32_t>(kMaxDimsPerLane * 32)) return false;
  const uint32_t blocks = tokens * heads;
  if (blocks == 0) return true;
  k_looped_attention_f32<<<blocks, 32>>>(q, k, v, out,
                                         static_cast<int>(tokens),
                                         static_cast<int>(heads),
                                         static_cast<int>(head_dim),
                                         static_cast<int>(past), scale);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace sonicboom::model::cuda
