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

// The four named reduction templates of the `.def` device-graph path.
//
// Every reduction a forward-mode kernel performs is one of these helpers. The
// kernel supplies the per-element body; the helper owns the loop, the lane
// count, the key-block size and the K step. Each carries a `det-proof:` tag
// naming the theorem (in sonicboom-private/proofs) that padding the input at
// the end with zeros (or the neutral element of the combine) leaves the
// operation sequence of every real output unchanged. `tools/det-check`
// enforces that no reduction loop, warp shuffle, atomic or split reduction
// exists outside these helpers, and that every tag resolves to a theorem.
//
// R2 (fixed lane mapping): det_lane_reduce / det_lane_max
// R3 (ascending fixed-step K): det_mma_k_ascending
// online softmax over fixed key blocks: det_online_softmax_blocks
// deterministic overlap-add: det_overlap_add
//
// The helpers are arithmetic-neutral extractions: the operations, their order
// and their rounding are exactly those of the loops they replace.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace sonicboom::training::detail {

// Block-wide sum over the fixed lane map L: lane i accumulates the elements
// i, i+L, i+2L, ... in ascending order, then the partials combine in a tree
// over fixed slots. Appending zeros changes no lane's real partial and adds
// exact zeros to the tree, so every real output is unchanged.
// det-proof: laneReduce_pad
template <int kLanes, typename Body>
__device__ __forceinline__ float det_lane_reduce(float* sh, std::int64_t n,
                                                 Body body) {
  static_assert(kLanes > 0 && (kLanes & (kLanes - 1)) == 0,
                "lane count is a power-of-two compile-time constant");
  float v = 0.0f;
  for (std::int64_t i = threadIdx.x; i < n; i += kLanes) v += body(i);
  sh[threadIdx.x] = v;
  __syncthreads();
  for (int off = kLanes / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
    __syncthreads();
  }
  return sh[0];
}

// Block-wide max over the same lane map, seeded with -inf: appending -inf
// leaves every lane's real partial and the tree combine unchanged.
// det-proof: laneMax_pad
template <int kLanes, typename Body>
__device__ __forceinline__ float det_lane_max(float* sh, std::int64_t n,
                                              Body body) {
  static_assert(kLanes > 0 && (kLanes & (kLanes - 1)) == 0,
                "lane count is a power-of-two compile-time constant");
  float v = -INFINITY;
  for (std::int64_t i = threadIdx.x; i < n; i += kLanes)
    v = fmaxf(v, body(i));
  sh[threadIdx.x] = v;
  __syncthreads();
  for (int off = kLanes / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off)
      sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + off]);
    __syncthreads();
  }
  return sh[0];
}

// Ascending fixed-step contraction over [0, kEnd): step k0 = 0, kStep, 2*kStep,
// ... The body consumes one step; kStep is a compile-time constant. Padding
// K with zeros appends zero-product steps, which leave every accumulator
// unchanged, and the chunk order is the flat ascending order.
// det-proof: mmaK_pad
template <int kStep, typename Body>
__device__ __forceinline__ void det_mma_k_ascending(std::int64_t kEnd,
                                                    Body body) {
  static_assert(kStep > 0, "K step is a positive compile-time constant");
  for (std::int64_t k0 = 0; k0 < kEnd; k0 += kStep) body(k0);
}

// Online-softmax sweep over the key axis in fixed kBK-key blocks, ascending
// from the first key. A padded block stages zero K/V and receives an additive
// -inf mask, so its running max/sum/output update is the identity.
// det-proof: onlineSoftmax_pad
template <int kBK, typename Body>
__device__ __forceinline__ void det_online_softmax_blocks(int seq, Body body) {
  static_assert(kBK > 0, "key-block size is a positive compile-time constant");
  const int kblocks = (seq + kBK - 1) / kBK;
  for (int kb = 0; kb < kblocks; ++kb) body(kb, kb * kBK);
}

// Overlap-add over the frame axis with the two sided guard: a frame whose
// first sample sits to the right of u (m < 0) ends the sweep, because every
// later frame sits further right; a frame that starts inside the window
// (0 <= m < n) contributes. Appending zero frames therefore cannot reach an
// output whose u lies before the first appended frame's start.
// det-proof: overlapAdd_guard
template <typename Body>
__device__ __forceinline__ void det_overlap_add(std::int64_t frames,
                                                std::int64_t hop,
                                                std::int64_t u, std::int64_t n,
                                                Body body) {
  for (std::int64_t f = 0; f < frames; ++f) {
    const std::int64_t m = u - f * hop;
    if (m < 0) break;  // later frames sit further right
    if (m < n) body(f, m);
  }
}

}  // namespace sonicboom::training::detail
