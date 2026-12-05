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

// Fused masked self-attention for the forward-mode device graph.
//
//   out[h, t, :] = softmax_k(scale * q[h, t, :] . k[h, k, :] + mask[k]) . v[h, k, :]
//
// One block owns kBM query rows of one head; four warps each own 16 of them.
// The key axis is swept in fixed kBK-key blocks with an online softmax (running
// row max, running row sum, rescaled output accumulator), so no T x T score,
// shift or probability tensor is ever written: the only intermediates are the
// current key block's Q/K/V tiles and the warp's probability tile in shared
// memory.
//
// The two contractions are mma.sync m16n8k8 (TF32 operands, FP32 accumulate)
// in the default fidelity profile and plain FP32 FMA (ascending k) under
// SONICBOOM_FIDELITY=strict. Both share the block decomposition, the lane
// mapping and the online-softmax order, so the profiles differ only in the
// operand rounding of the contractions.
//
// Determinism (the rules are stated in full in device_graph_kernels.cu):
//
//   R1  Each output element is owned by one lane's accumulator; never an
//       atomically combined or split reduction.
//   R2  The lane map is fixed (lane = gid*4 + tig; row gid / gid+8 and column
//       2*tig / 2*tig+1 within each 16x8 tile) and the row max/sum reduce with
//       a fixed XOR tree over the four lanes of a row group. Nothing reads T.
//   R3  Both contractions consume their reduction axis strictly ascending in
//       fixed steps (d ascending from 0 for Q.K^T, key ascending from the
//       block's first key for P.V).
//   R4  Out-of-range query rows stage as zero and are not stored; out-of-range
//       keys stage zero-filled and receive an additive -inf mask, so every
//       masked contribution is an exact zero.
//   R5  Nothing here is selected by a vendor heuristic.
//
// Shared layout: Q, K and V tiles are 64x64 float32 with a 68-float row
// stride (the pad removes the 8-way bank conflict of the fragment loads); each
// warp's probability tile is the same shape. 68 KiB per block, requested as
// dynamic shared memory (configure() opts in once at graph compile, before any
// capture).

#pragma once

#include "gemm_tf32.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace sonicboom::training::detail::tf32 {

constexpr int kAttnD = 64;   // head width this kernel supports
constexpr int kAttnBM = 64;  // query rows per block
constexpr int kAttnBK = 64;  // keys per online-softmax block
constexpr int kAttnStride = kAttnD + 4;
constexpr int kAttnWarps = 4;

// Floats per shared region, in the order Q, K, V, then one P per warp.
constexpr int kAttnQFloats = kAttnBM * kAttnStride;
constexpr int kAttnKFloats = kAttnBK * kAttnStride;
constexpr int kAttnVFloats = kAttnBK * kAttnStride;
constexpr int kAttnPFloats = kAttnWarps * 16 * kAttnStride;
constexpr int kAttnSmemBytes =
    (kAttnQFloats + kAttnKFloats + kAttnVFloats + kAttnPFloats) * sizeof(float);

// Stage one row tile of `rows` rows and 64 columns from `src` into `dst`
// (stride kAttnStride). Rows at or past `limit` copy zero bytes, which
// cp.async turns into an exact zero fill.
__device__ __forceinline__ void attn_stage_rows(float* dst, const float* src,
                                                int row0, int rows, int limit) {
  constexpr int kChunks = kAttnD / 4;  // 16-byte copies per row
  for (int idx = threadIdx.x; idx < rows * kChunks;
       idx += kAttnWarps * 32) {
    const int r = idx / kChunks;
    const int cc = (idx % kChunks) * 4;
    const int gr = row0 + r;
    const bool ok = gr < limit;
    cp_async16(dst + r * kAttnStride + cc,
               ok ? src + static_cast<std::size_t>(gr) * kAttnD + cc : src,
               ok ? 16 : 0);
  }
}

template <bool kTF32>
__global__ __launch_bounds__(kAttnWarps * 32) void attn_kernel(
    float* __restrict__ out, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ mask, const float* __restrict__ scale_buf,
    int seq) {
  constexpr int kD = kAttnD;
  constexpr int kBK = kAttnBK;
  constexpr int kNJ = kBK / 8;

  extern __shared__ float smem[];
  float* qs = smem;
  float* ks = qs + kAttnQFloats;
  float* vs = ks + kAttnKFloats;
  float* ps = vs + kAttnVFloats;

  const int hb = static_cast<int>(blockIdx.y);  // flattened (batch, head)
  const int q0 = static_cast<int>(blockIdx.x) * kAttnBM;
  const std::size_t base = static_cast<std::size_t>(hb) * seq * kD;
  const float* qh = q + base;
  const float* kh = k + base;
  const float* vh = v + base;
  float* oh = out + base;

  const float scale = scale_buf[0];

  attn_stage_rows(qs, qh, q0, kAttnBM, seq);
  cp_commit();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;  // row within the m16 / key within the n8
  const int tig = lane & 3;   // column within k8
  const int wm = warp * 16;   // this warp's first query row in the block
  float* pw = ps + warp * 16 * kAttnStride;

  // Online-softmax state: rows wm+gid and wm+gid+8 of the block.
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;

  float acc[kNJ][4];
#pragma unroll
  for (int j = 0; j < kNJ; ++j)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[j][r] = 0.0f;

  const int kblocks = (seq + kBK - 1) / kBK;
  for (int kb = 0; kb < kblocks; ++kb) {
    const int k0 = kb * kBK;
    // The previous block's P.V read V; do not overwrite it until every warp
    // has finished. (The first block has nothing to wait for.)
    if (kb != 0) __syncthreads();
    attn_stage_rows(ks, kh, k0, kBK, seq);
    attn_stage_rows(vs, vh, k0, kBK, seq);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    // --- scores: 16 query rows x 64 keys, this warp's tile ---
    float sc[kNJ][4];

    if constexpr (kTF32) {
      std::uint32_t af[4];
#pragma unroll
      for (int j = 0; j < kNJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) sc[j][r] = 0.0f;
#pragma unroll
      for (int kk = 0; kk < kD; kk += 8) {
        const int r0 = wm + gid;
        af[0] = to_tf32(qs[r0 * kAttnStride + kk + tig]);
        af[1] = to_tf32(qs[(r0 + 8) * kAttnStride + kk + tig]);
        af[2] = to_tf32(qs[r0 * kAttnStride + kk + tig + 4]);
        af[3] = to_tf32(qs[(r0 + 8) * kAttnStride + kk + tig + 4]);
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
          const int rk = j * 8 + gid;
          const std::uint32_t b0 = to_tf32(ks[rk * kAttnStride + kk + tig]);
          const std::uint32_t b1 =
              to_tf32(ks[rk * kAttnStride + kk + tig + 4]);
          mma_m16n8k8(sc[j][0], sc[j][1], sc[j][2], sc[j][3], af[0], af[1],
                      af[2], af[3], b0, b1);
        }
      }
    } else {
      // One ascending FP32 dot per owned element, same ownership as the mma
      // fragment above.
      const int r0 = wm + gid;
#pragma unroll
      for (int j = 0; j < kNJ; ++j) {
        const int c0 = j * 8 + 2 * tig;
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
#pragma unroll
        for (int d = 0; d < kD; ++d) {
          const float a0 = qs[r0 * kAttnStride + d];
          const float a1 = qs[(r0 + 8) * kAttnStride + d];
          const float b0 = ks[c0 * kAttnStride + d];
          const float b1 = ks[(c0 + 1) * kAttnStride + d];
          s00 += a0 * b0;
          s01 += a0 * b1;
          s10 += a1 * b0;
          s11 += a1 * b1;
        }
        sc[j][0] = s00;
        sc[j][1] = s01;
        sc[j][2] = s10;
        sc[j][3] = s11;
      }
    }

    // --- scale, mask, online softmax ---
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < kNJ; ++j) {
      const int c0 = k0 + j * 8 + 2 * tig;
      const float m_a = c0 < seq ? mask[c0] : -INFINITY;
      const float m_b = c0 + 1 < seq ? mask[c0 + 1] : -INFINITY;
      sc[j][0] = sc[j][0] * scale + m_a;
      sc[j][1] = sc[j][1] * scale + m_b;
      sc[j][2] = sc[j][2] * scale + m_a;
      sc[j][3] = sc[j][3] * scale + m_b;
      mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
      mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float nm0 = fmaxf(m0, mx0);
    const float nm1 = fmaxf(m1, mx1);
    const float rf0 = nm0 == -INFINITY ? 0.0f : expf(m0 - nm0);
    const float rf1 = nm1 == -INFINITY ? 0.0f : expf(m1 - nm1);

    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < kNJ; ++j) {
      const int c0 = j * 8 + 2 * tig;
      const float p0 = sc[j][0] == -INFINITY ? 0.0f : expf(sc[j][0] - nm0);
      const float p1 = sc[j][1] == -INFINITY ? 0.0f : expf(sc[j][1] - nm0);
      const float p2 = sc[j][2] == -INFINITY ? 0.0f : expf(sc[j][2] - nm1);
      const float p3 = sc[j][3] == -INFINITY ? 0.0f : expf(sc[j][3] - nm1);
      sum0 += p0 + p1;
      sum1 += p2 + p3;
      pw[gid * kAttnStride + c0] = p0;
      pw[gid * kAttnStride + c0 + 1] = p1;
      pw[(gid + 8) * kAttnStride + c0] = p2;
      pw[(gid + 8) * kAttnStride + c0 + 1] = p3;
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l0 = l0 * rf0 + sum0;
    l1 = l1 * rf1 + sum1;
    m0 = nm0;
    m1 = nm1;
    __syncwarp();

    // --- P . V: 16 query rows x 64 values, keys ascending ---
    if constexpr (kTF32) {
#pragma unroll
      for (int j = 0; j < kNJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          acc[j][r] *= (r >= 2 ? rf1 : rf0);
#pragma unroll
      for (int kk = 0; kk < kBK; kk += 8) {
        std::uint32_t af[4];
        af[0] = to_tf32(pw[gid * kAttnStride + kk + tig]);
        af[1] = to_tf32(pw[(gid + 8) * kAttnStride + kk + tig]);
        af[2] = to_tf32(pw[gid * kAttnStride + kk + tig + 4]);
        af[3] = to_tf32(pw[(gid + 8) * kAttnStride + kk + tig + 4]);
#pragma unroll
        for (int j = 0; j < kNJ; ++j) {
          // B[n = output column][k = key] = V[key][n].
          const std::uint32_t b0 =
              to_tf32(vs[(kk + tig) * kAttnStride + j * 8 + gid]);
          const std::uint32_t b1 =
              to_tf32(vs[(kk + tig + 4) * kAttnStride + j * 8 + gid]);
          mma_m16n8k8(acc[j][0], acc[j][1], acc[j][2], acc[j][3], af[0],
                      af[1], af[2], af[3], b0, b1);
        }
      }
    } else {
      const int r0 = gid;
#pragma unroll
      for (int j = 0; j < kNJ; ++j) {
        const int c0 = j * 8 + 2 * tig;
        float a00 = acc[j][0] * rf0, a01 = acc[j][1] * rf0;
        float a10 = acc[j][2] * rf1, a11 = acc[j][3] * rf1;
#pragma unroll
        for (int kk = 0; kk < kBK; ++kk) {
          const float b0 = vs[kk * kAttnStride + c0];
          const float b1 = vs[kk * kAttnStride + c0 + 1];
          a00 += pw[r0 * kAttnStride + kk] * b0;
          a01 += pw[r0 * kAttnStride + kk] * b1;
          a10 += pw[(r0 + 8) * kAttnStride + kk] * b0;
          a11 += pw[(r0 + 8) * kAttnStride + kk] * b1;
        }
        acc[j][0] = a00;
        acc[j][1] = a01;
        acc[j][2] = a10;
        acc[j][3] = a11;
      }
    }
  }

  // --- store: out = acc / l, rows past the sequence are dropped ---
  const float invs[2] = {l0 > 0.0f ? 1.0f / l0 : 0.0f,
                         l1 > 0.0f ? 1.0f / l1 : 0.0f};
  const int rows[2] = {q0 + wm + gid, q0 + wm + gid + 8};
#pragma unroll
  for (int j = 0; j < kNJ; ++j) {
    const int cols[2] = {j * 8 + 2 * tig, j * 8 + 2 * tig + 1};
#pragma unroll
    for (int qx = 0; qx < 2; ++qx) {
      if (rows[qx] >= seq) continue;
      float* dst = oh + static_cast<std::size_t>(rows[qx]) * kD;
      dst[cols[0]] = acc[j][qx * 2] * invs[qx];
      dst[cols[1]] = acc[j][qx * 2 + 1] * invs[qx];
    }
  }
}

template <bool kTF32>
inline bool configure_attn() {
  static const bool ok = [] {
    if (kAttnSmemBytes <= 48 * 1024) return true;
    return cudaFuncSetAttribute(
               attn_kernel<kTF32>,
               cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmemBytes) ==
           cudaSuccess;
  }();
  return ok;
}

inline void init_attn_tiles() {
  (void)configure_attn<true>();
  (void)configure_attn<false>();
}

// out[h, t, :] = softmax_k(scale * q.k + mask[k]) . v for h in [0, batch*heads).
inline bool launch_attention(float* out, const float* q, const float* k,
                             const float* v, const float* mask,
                             const float* scale, int batch_heads, int seq,
                             int d, bool use_tf32, cudaStream_t stream) {
  if (d != kAttnD || batch_heads <= 0 || seq <= 0) return false;
  // grid.y carries the flattened (batch, head) index; one launch covers the
  // whole attention.
  const dim3 grid((seq + kAttnBM - 1) / kAttnBM,
                  static_cast<unsigned>(batch_heads), 1);
  if (use_tf32) {
    if (!configure_attn<true>()) return false;
    attn_kernel<true><<<grid, kAttnWarps * 32, kAttnSmemBytes, stream>>>(
        out, q, k, v, mask, scale, seq);
  } else {
    if (!configure_attn<false>()) return false;
    attn_kernel<false><<<grid, kAttnWarps * 32, kAttnSmemBytes, stream>>>(
        out, q, k, v, mask, scale, seq);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace sonicboom::training::detail::tf32
