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
//
// ---------------------------------------------------------------------------
// Derived from ggml (llama.cpp), MIT-licensed. The q8_1 mmvq kernels below
// (quantize_q8_1, vec_dot_q3/q4/q5/q6_K_q8_1, vec_dot_iq3_xxs/iq3_s/iq2_s_q8_1,
// gemv_q3/q4/q5/q6_K_q8_1, gemv_iq3_xxs/iq3_s/iq2_s_q8_1, unpack_ksigns,
// get_int_b2, get_int_b4, and the block_q8_1 layout) are ported from the
// following upstream sources:
//
//   ggml/src/ggml-cuda/vecdotq.cuh  — vec_dot_q3/q4/q5/q6_K_q8_1, unpack_ksigns,
//                                     vec_dot_iq3_xxs/iq3_s/iq2_s_q8_1
//   ggml/src/ggml-cuda/mmvq.cu      — mul_mat_vec_q3/q4/q5/q6_K_q8_1 (warp gemv)
//   ggml/src/ggml-cuda/quantize.cu  — quantize_q8_1
//   ggml/src/ggml-common.h          — iq2s_grid, iq3xxs_grid, iq3s_grid tables
//                                     (via ggml_derived/iq_tables_device.cuh)
//
// Upstream commit: llama.cpp 43fe9c64281ef735046adc025e9e7559a1f659a5
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// SonicBoom's own additions (the ld_u16 / half_to_float helpers below, the fp32
// `d` in block_q8_1 in place of ggml's packed half2, and the launch glue that
// stays in cuda_quant_matmul.cu) are GPL-3.0-or-later as above.
// ---------------------------------------------------------------------------

#pragma once

#include <cuda_runtime.h>
#include <sm_32_intrinsics.h>  // __vsub4
#include <sm_61_intrinsics.h>  // __dp4a

#include <cstdint>

#include "ggml_derived/iq_tables_device.cuh"

namespace sonicboom::quant::cuda::q8_1 {

// --- self-contained device helpers (SonicBoom's own, not ggml-derived) -----

__device__ inline uint16_t ld_u16(const uint8_t* p) {
  // Every block layout read through this helper has an even stride and even
  // field offsets, and tensor bases are at least 256-byte aligned, so a
  // native 16-bit load is aligned (one instruction instead of two byte loads
  // and a shift).
  return *reinterpret_cast<const uint16_t*>(p);
}

// Alignment-agnostic 32-bit load. The legacy block layouts put their quant
// arrays at a 2-byte offset (q8_0) or a 6-byte offset (q5_0), so a plain
// reinterpret_cast<const int*> would be misaligned.
__device__ inline uint32_t ld_u32(const uint8_t* p) {
  return uint32_t(ld_u16(p)) | (uint32_t(ld_u16(p + 2)) << 16);
}

// IEEE 754 binary16 -> binary32. The PTX cvt.f32.f16 conversion is exact
// for every finite, zero, subnormal and infinite half (checked exhaustively
// against the software decoder over all 65536 inputs); it only canonicalizes
// NaN payloads, which are NaN either way. One instruction inside the mmvq
// block loops instead of the branchy software expansion.
__device__ inline float half_to_float(uint16_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

// --- q8_1 (int8-activation) mmvq: llama.cpp's dp4a path --------------------

constexpr int QK_K = 256;
constexpr int QK8_1 = 32;
constexpr int QI8_1 = QK8_1 / 4;                    // 8 int32 groups per block
constexpr int QR3_K = 4, QI3_K = QK_K / (4 * QR3_K);  // 4, 16
constexpr int QR4_K = 2;                              // 8x32-elem blocks/row
constexpr int QR5_K = 2;                              // 8x32-elem blocks/row
constexpr int QR6_K = 2;
constexpr int QI6_K = QK_K / (4 * QR6_K);

struct block_q8_1 {
  float d;        // amax / 127 (kept fp32; llama.cpp packs d+s into a half2)
  int8_t qs[32];  // quants
};

__device__ __forceinline__ int get_int_b2(const void* x, int i) {
  const uint16_t* x16 = static_cast<const uint16_t*>(x);
  return int(x16[2 * i]) | (int(x16[2 * i + 1]) << 16);
}
__device__ __forceinline__ int get_int_b4(const void* x, int i) {
  return static_cast<const int*>(x)[i];
}
// unpack_ksigns: a 7-bit sign selector whose 8th sign is encoded as the
// popcount parity (llama.cpp vecdotq.cuh).
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
  const uint32_t p = __popc(v) & 1;
  const uint32_t s = v ^ (p << 7);
  return s * 0x01010101u;
}

// Threads per launch block for quantize_q8_1 (multiple of the warp size).
inline constexpr int kQuantizeBlockThreads = 256;
inline constexpr int kQuantizeWarpsPerBlock = kQuantizeBlockThreads / 32;

// One WARP per 32-element block: lane `k` loads x[block*32 + k], a butterfly
// shuffle reduces the block amax, and each lane quantizes its own element.
// Same amax/127 quantization as llama.cpp's quantize_q8_1 (a warp reduction —
// max is order-independent, so this is bit-identical to the serial scan it
// replaces). The parallelism is per *element* rather than per block, which is
// what makes a decode row (896 elements = 28 blocks, one wave of work at the
// old one-thread-per-block mapping) short instead of latency-bound.
__global__ void quantize_q8_1(const float* __restrict__ x,
                              block_q8_1* __restrict__ y, int nblocks) {
  const int ib = blockIdx.x * kQuantizeWarpsPerBlock + (threadIdx.x >> 5);
  if (ib >= nblocks) return;
  const int lane = threadIdx.x & 31;
  const float xi = x[(size_t)ib * 32 + lane];
  float amax = fabsf(xi);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  if (lane == 0) y[ib].d = d;
  y[ib].qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(xi / d));
}

// Launch geometry for the warp-per-block mapping above.
inline int quantize_q8_1_grid(int nblocks) {
  return (nblocks + kQuantizeWarpsPerBlock - 1) / kQuantizeWarpsPerBlock;
}

// --- dot products (ported from llama.cpp vecdotq.cuh) ----------------------

__device__ __forceinline__ float vec_dot_q3_K_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb, int iqs) {
  // wb: hmask[32]@0, qs(2-bit)[64]@32, scales(6-bit)[12]@96, d(half)@108.
  const uint8_t* qs = wb + 32;
  const uint8_t* hmask = wb;
  const uint8_t* scales = wb + 96;
  const float d = half_to_float(ld_u16(wb + 108));

  const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));      // 4*(iqs/8)
  // scale_offset == iqs - iqs%8 + (iqs%8)/4, but expressed without the div/mod:
  // {0..3}->0, {4..7}->1, {8..11}->8, {12..15}->9.
  const int scale_offset = (iqs & 8) | ((iqs >> 2) & 1);

  // Cooperative 6-bit scale unpack (SonicBoom-owned, beyond the llama.cpp port):
  // the 16 lanes of a super-block group each need 4 of the block's 16 scales,
  // so the stock per-lane unpack recomputes every scale 4x. Here each lane
  // unpacks *one* scale — scale[iqs] — and the 4 it actually needs are gathered
  // from its group via __shfl. Bit-identical to the stock unpack (same integer
  // sc values, same dot accumulation order); it only removes redundant ALU work
  // from the instruction/compute-bound Q3_K kernel.
  const int lane = threadIdx.x;                            // 0..31
  const int group_base = (lane >> 4) << 4;                 // 0 or 16
  const int my_sc = ((scales[iqs & 7] >> (4 * (iqs >> 3))) & 0xF)
                  | (((scales[8 + (iqs & 3)] >> (2 * (iqs >> 2))) & 3) << 4);
  // The gather stays inside the 16-lane group, so the mask must too: on the
  // `b += 2` loops an odd blocks_per_row leaves only one half-warp with a
  // block to process, and a full-warp mask would wait on exited lanes.
  const unsigned gm = 0xffffu << group_base;
  int sc[QR3_K];
  #pragma unroll
  for (int i = 0; i < QR3_K; ++i)
    sc[i] = __shfl_sync(gm, my_sc, group_base + scale_offset + 2 * i);

  const int vl = get_int_b2(qs, iqs);
  const int vh = ~get_int_b2(hmask, iqs % (QI3_K / 2)) >> bq8_offset;

  int u[QR3_K];
  float d8[QR3_K];
  #pragma unroll
  for (int i = 0; i < QR3_K; ++i) {
    u[i] = get_int_b4(yb[bq8_offset + i].qs, iqs % QI8_1);
    d8[i] = yb[bq8_offset + i].d;
  }

  float sumf = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR3_K; ++i) {
    const int vil = (vl >> (2 * i)) & 0x03030303;
    const int vih = ((vh >> i) << 2) & 0x04040404;
    const int vi = __vsub4(vil, vih);
    sumf += d8[i] * (__dp4a(vi, u[i], 0) * (sc[i] - 32));
  }
  return d * sumf;
}

__device__ __forceinline__ float vec_dot_q4_K_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb, int iqs) {
  // wb: d@0, dmin@2, scales[12]@4, qs(nibble)[128]@16.
  const uint8_t* scales = wb + 4;
  const uint8_t* qs = wb + 16;
  const float d = half_to_float(ld_u16(wb + 0));
  const float dmin = half_to_float(ld_u16(wb + 2));

  int v[2];
  int u[2 * QR4_K];
  float d8[QR4_K];

  const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
  const int* q4 = reinterpret_cast<const int*>(qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  v[0] = q4[0];
  v[1] = q4[4];

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = sc16[jm + 0];
  const uint32_t s2 = sc16[jm + 2];
  const uint32_t s4 = sc16[jm + 4];
  const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
  const uint8_t* m = sc + 2;

  #pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const block_q8_1* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i + 0], 0));
    const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i + 0], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb, int iqs) {
  // wb: d@0, dmin@2, scales[12]@4, qh[32]@16, ql(nibble)[128]@48.
  const uint8_t* scales = wb + 4;
  const uint8_t* qh = wb + 16;
  const uint8_t* ql = wb + 48;
  const float d = half_to_float(ld_u16(wb + 0));
  const float dmin = half_to_float(ld_u16(wb + 2));

  int vl[2], vh[2];
  int u[2 * QR5_K];
  float d8[QR5_K];

  const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
  const int* ql32 = reinterpret_cast<const int*>(ql + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  const int* qh32 = reinterpret_cast<const int*>(qh + 4 * ((iqs / 2) % 4));
  vl[0] = ql32[0];
  vl[1] = ql32[4];
  vh[0] = qh32[0] >> bq8_offset;
  vh[1] = qh32[4] >> bq8_offset;

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = sc16[jm + 0];
  const uint32_t s2 = sc16[jm + 2];
  const uint32_t s4 = sc16[jm + 4];
  const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
  const uint8_t* m = sc + 2;

  #pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const block_q8_1* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
    const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
    const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
    const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
    const int v0i = vl0i | vh0i;
    const int v1i = vl1i | vh1i;
    const int dot1 = __dp4a(v0i, u[2 * i + 0], __dp4a(v1i, u[2 * i + 1], 0));
    const int dot2 = __dp4a(0x01010101, u[2 * i + 0], __dp4a(0x01010101, u[2 * i + 1], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb, int iqs) {
  const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) +
                        (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                           (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  const int vl = get_int_b2(wb, iqs);
  const int vh = get_int_b2(wb + 128,
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
  const int8_t* scales = reinterpret_cast<const int8_t*>(wb + 192) + scale_offset;
  const float d = half_to_float(ld_u16(wb + 208));
  int u[QR6_K];
  float d8[QR6_K];
  #pragma unroll
  for (int i = 0; i < QR6_K; ++i) {
    u[i] = get_int_b4(yb[bq8_offset + 2 * i].qs, iqs % QI8_1);
    d8[i] = yb[bq8_offset + 2 * i].d;
  }
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR6_K; ++i) {
    const int ql = (vl >> (4 * i)) & 0x0F0F0F0F;
    const int qh = ((vh >> (4 * i)) << 4) & 0x30303030;
    const int q = __vsubss4(ql | qh, 0x20202020);
    sum += d8[i] * (__dp4a(q, u[i], 0) * scales[4 * i]);
  }
  return d * sum;
}

// --- IQ q8_1 dots (ported from llama.cpp vecdotq.cuh) ----------------------
//
// Each IQ kernel pair (VDR = 2, QI = 16) covers 8 groups of 8 elements per
// block; the caller passes the even slice index iqs = 2 * (lane & 7) and
// indexes the activation block iqs/2. Block layouts (ggml-common.h):
//   iq2_s   82 bytes: d@0, qs[64]@2 (16 quant + 16 sign bytes), qh[8]@66,
//                     scales[8]@74
//   iq3_xxs 98 bytes: d@0, qs[96]@2 (64 grid bytes + 32 scale/sign bytes)
//   iq3_s  110 bytes: d@0, qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const uint8_t* wb,
                                                    const block_q8_1* yb,
                                                    int iqs) {
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* scales = wb + 74;

  const int qs_packed = get_int_b2(qs, iqs / 2);
  const uint8_t* qs_p = reinterpret_cast<const uint8_t*>(&qs_packed);
  const int qh_i = qh[iqs / 2];
  const int signs_packed_32 = get_int_b2(qs, 256 / 32 + iqs / 2);
  const uint8_t* signs_packed_8 =
      reinterpret_cast<const uint8_t*>(&signs_packed_32);

  const uint8_t sc = scales[iqs / 2];
  const int ls0 = sc & 0x0F;
  const int ls1 = sc >> 4;
  // One activation block per lane: hoist its pointer, scale and 8 word loads.
  const block_q8_1* yblk = yb + (iqs >> 1);
  const int* uq = reinterpret_cast<const int*>(yblk->qs);

  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint64_t g = ggml_derived::iq2s_grid[qs_p[l0 / 2] |
                                              ((qh_i << (8 - l0)) & 0x300)];
    const int grid_l = int(uint32_t(g));
    const int grid_h = int(uint32_t(g >> 32));
    const uint8_t sb = signs_packed_8[l0 / 2];
    const int signs0 =
        __vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21), 0x00000000);
    const int signs1 =
        __vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17), 0x00000000);
    const int gl = __vsub4(grid_l ^ signs0, signs0);
    const int gh = __vsub4(grid_h ^ signs1, signs1);
    const int u0 = uq[l0 + 0];
    const int u1 = uq[l0 + 1];
    if (l0 < 4) {
      sumi0 = __dp4a(gl, u0, sumi0);
      sumi0 = __dp4a(gh, u1, sumi0);
    } else {
      sumi1 = __dp4a(gl, u0, sumi1);
      sumi1 = __dp4a(gh, u1, sumi1);
    }
  }
  const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
  const float d = half_to_float(ld_u16(wb)) * yblk->d;
  return d * float(sumi);
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const uint8_t* wb,
                                                      const block_q8_1* yb,
                                                      int iqs) {
  const uint8_t* qs = wb + 2;
  const int2 q3_packed = make_int2(get_int_b2(qs, iqs), get_int_b2(qs, iqs + 1));
  const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
  const uint32_t aux32 = uint32_t(get_int_b2(qs, 256 / 16 + iqs / 2));
  const block_q8_1* yblk = yb + (iqs >> 1);
  const int* uq = reinterpret_cast<const int*>(yblk->qs);

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int2 grid_pos = make_int2(ggml_derived::iq3xxs_grid[q3[l0 + 0]],
                                    ggml_derived::iq3xxs_grid[q3[l0 + 1]]);
    const uint32_t signs = unpack_ksigns(uint8_t(aux32 >> (7 * l0 / 2)));
    const int signs0 = __vcmpne4(int(signs & 0x08040201u), 0);
    const int gl = __vsub4(grid_pos.x ^ signs0, signs0);
    const int u0 = uq[l0 + 0];
    const int signs1 = __vcmpne4(int(signs & 0x80402010u), 0);
    const int gh = __vsub4(grid_pos.y ^ signs1, signs1);
    const int u1 = uq[l0 + 1];
    sumi = __dp4a(gl, u0, sumi);
    sumi = __dp4a(gh, u1, sumi);
  }
  const int ls = int(aux32 >> 28);
  sumi = (ls * sumi + sumi / 2) / 2;
  const float d = half_to_float(ld_u16(wb)) * yblk->d;
  return d * float(sumi);
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const uint8_t* wb,
                                                    const block_q8_1* yb,
                                                    int iqs) {
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* signs = wb + 74;
  const uint8_t* scales = wb + 106;

  const int2 qs_packed =
      make_int2(get_int_b2(qs, iqs + 0), get_int_b2(qs, iqs + 1));
  const uint8_t* qs_p = reinterpret_cast<const uint8_t*>(&qs_packed);
  const int qh_i = qh[iqs / 2];
  const int signs_packed_32 = get_int_b2(signs, iqs / 2);
  const uint8_t* signs_packed_8 =
      reinterpret_cast<const uint8_t*>(&signs_packed_32);
  const block_q8_1* yblk = yb + (iqs >> 1);
  const int* uq = reinterpret_cast<const int*>(yblk->qs);

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const int2 grid_pos = make_int2(
        ggml_derived::iq3s_grid[qs_p[l0 + 0] | ((qh_i << (8 - l0)) & 0x100)],
        ggml_derived::iq3s_grid[qs_p[l0 + 1] | ((qh_i << (7 - l0)) & 0x100)]);
    const uint8_t sb = signs_packed_8[l0 / 2];
    const int signs0 =
        __vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21), 0x00000000);
    const int signs1 =
        __vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17), 0x00000000);
    const int gl = __vsub4(grid_pos.x ^ signs0, signs0);
    const int gh = __vsub4(grid_pos.y ^ signs1, signs1);
    const int u0 = uq[l0 + 0];
    const int u1 = uq[l0 + 1];
    sumi = __dp4a(gl, u0, sumi);
    sumi = __dp4a(gh, u1, sumi);
  }
  sumi *= 1 + 2 * ((scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
  const float d = half_to_float(ld_u16(wb)) * yblk->d;
  return d * float(sumi);
}

// --- legacy 32-element blocks (Q5_0 / Q8_0) --------------------------------
//
// A legacy block is exactly one q8_1 activation block wide, so these dots take
// no `iqs` slice index: each call consumes the whole 32-element block pair
// (the K-quant dots above each cover one 16-element slice of a 256-element
// super-block instead). Both dots are integer dp4a products of the aligned
// 4-byte groups, scaled by the two block scales.
//
// q5_0 stores weight elements 0..15 in the low nibbles of qs[16] and 16..31 in
// the high nibbles; bit j of the little-endian 4-byte qh word is element j's
// 5th bit. As in ggml the 5-bit field is biased: value = 5bit - 16, so the
// correction -16 * sum(q8) is folded in through the same sum-of-quants dp4a
// trick that vec_dot_q4_K_q8_1 uses for its -dmin term.
//
// Layouts: q5_0 = {fp16 d; uint8 qh[4]; uint8 qs[16]}, q8_0 = {fp16 d; int8 qs[32]}.

__device__ __forceinline__ float vec_dot_q8_0_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb) {
  int sumi = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    sumi = __dp4a(int(ld_u32(wb + 2 + 4 * i)), get_int_b4(yb->qs, i), sumi);
  return half_to_float(ld_u16(wb)) * yb->d * float(sumi);
}

__device__ __forceinline__ float vec_dot_q5_0_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb) {
  const uint32_t xh = ld_u32(wb + 2);  // 5th bits of elements 0..31
  int sumi = 0, sumu = 0;
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t nib = ld_u32(wb + 6 + 4 * g);
    // Low nibbles -> elements 4g..4g+3; 5th bits are xh bits 4g..4g+3.
    const uint32_t lo = xh >> (4 * g);
    int vi = int(nib & 0x0F0F0F0Fu);
    vi |= int((lo << 4) & 0x00000010u);
    vi |= int((lo << 11) & 0x00001000u);
    vi |= int((lo << 18) & 0x00100000u);
    vi |= int((lo << 25) & 0x10000000u);
    // High nibbles -> elements 16+4g..19+4g; 5th bits are the next four.
    const uint32_t hi = xh >> (4 * g + 16);
    int wi = int((nib >> 4) & 0x0F0F0F0Fu);
    wi |= int((hi << 4) & 0x00000010u);
    wi |= int((hi << 11) & 0x00001000u);
    wi |= int((hi << 18) & 0x00100000u);
    wi |= int((hi << 25) & 0x10000000u);

    const int u0 = get_int_b4(yb->qs, g);      // elements 4g..4g+3
    const int u1 = get_int_b4(yb->qs, 4 + g);  // elements 16+4g..19+4g
    sumi = __dp4a(vi, u0, sumi);
    sumi = __dp4a(wi, u1, sumi);
    sumu = __dp4a(0x01010101, u0, sumu);
    sumu = __dp4a(0x01010101, u1, sumu);
  }
  return half_to_float(ld_u16(wb)) * yb->d * float(sumi - 16 * sumu);
}

// q4_0: 4-bit unsigned nibbles biased by -8 (low nibble elements 0..15, high
// nibble 16..31), scaled by the fp16 delta. The -8 bias is folded in through
// the q8 sum, as in q5_0.
__device__ __forceinline__ float vec_dot_q4_0_q8_1(const uint8_t* wb,
                                                   const block_q8_1* yb) {
  int sumi = 0;
  int sumw = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = ld_u32(wb + 2 + 4 * i);
    const int lo = int(x & 0x0F0F0F0Fu);
    const int hi = int((x >> 4) & 0x0F0F0F0Fu);
    const int qlo = get_int_b4(yb->qs, i);      // elements 4i..4i+3
    const int qhi = get_int_b4(yb->qs, 4 + i);  // elements 16+4i..19+4i
    sumi = __dp4a(lo, qlo, sumi);
    sumi = __dp4a(hi, qhi, sumi);
    sumw = __dp4a(0x01010101, qlo, sumw);
    sumw = __dp4a(0x01010101, qhi, sumw);
  }
  return half_to_float(ld_u16(wb)) * yb->d * float(sumi - 8 * sumw);
}

// --- warp-per-row mmvq kernels ---------------------------------------------
//
// Each kernel takes two optional [num_rows] epilogue operands (nullptr => plain
// gemv): `bias` is a bound weight (host span, uploaded once) and `add` is a
// device activation (the residual of an `Add(proj, residual)`). Both are added to
// the row's fully reduced f32 sum, `bias` first and then `add`, which is exactly
// what a following add_bias kernel and then an elementwise add would compute from
// the stored output, so the fused and unfused orders are bit-identical. Every
// warp-per-row kernel below, Q6_K included, carries the epilogue.

__global__ void gemv_q3_K_q8_1(const uint8_t* __restrict__ w,
                               const block_q8_1* __restrict__ y,
                               float* __restrict__ dst, int blocks_per_row,
                               int num_rows, const float* __restrict__ bias,
                               const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = lane & 15;   // QI3_K=16 slices
  const int ib = lane >> 4;    // 2 blocks per warp
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q3_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

__global__ void gemv_q4_K_q8_1(const uint8_t* __restrict__ w,
                               const block_q8_1* __restrict__ y,
                               float* __restrict__ dst, int blocks_per_row,
                               int num_rows, const float* __restrict__ bias,
                               const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);  // QI4_K=32, vdr=2 -> iqs even 0..30
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 144;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q4_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

__global__ void gemv_q5_K_q8_1(const uint8_t* __restrict__ w,
                               const block_q8_1* __restrict__ y,
                               float* __restrict__ dst, int blocks_per_row,
                               int num_rows, const float* __restrict__ bias,
                               const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);  // QI5_K=32, vdr=2 -> iqs even 0..30
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 176;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q5_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

__global__ void gemv_q6_K_q8_1(const uint8_t* __restrict__ w,
                               const block_q8_1* __restrict__ y,
                               float* __restrict__ dst, int blocks_per_row,
                               int num_rows, const float* __restrict__ bias,
                               const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = lane;  // Q6_K MMVQ uses VDR_Q6_K_Q8_1_MMVQ = 1.
  float sum = 0.0f;
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 210;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q6_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

// IQ warp-per-row mmvq: VDR = 2, QI = 16 -> lane l owns slices
// iqs = 2 * (l & 7), block b = (l >> 3), b += 4 (4 blocks per warp step).
#define SONICBOOM_DEFINE_IQ_MMVQ(suffix, blkbytes, dot)                         \
  __global__ void gemv_##suffix##_q8_1(const uint8_t* __restrict__ w,           \
                                       const block_q8_1* __restrict__ y,        \
                                       float* __restrict__ dst,                 \
                                       int blocks_per_row, int num_rows,        \
                                       const float* __restrict__ bias,          \
                                       const float* __restrict__ add) {         \
    const int lane = threadIdx.x;                                               \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                      \
    if (row >= num_rows) return;                                                \
    const int iqs = 2 * (lane & 7);                                             \
    const int ib = lane >> 3;                                                   \
    float sum = 0.0f;                                                           \
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + ib) * blkbytes;     \
    const block_q8_1* yb = y + (size_t)ib * (QK_K / QK8_1);                     \
    for (int b = ib; b < blocks_per_row;                                          \
         b += 4, wb += (size_t)4 * blkbytes, yb += (size_t)4 * (QK_K / QK8_1)) \
      sum += dot(wb, yb, iqs);                                                  \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                          \
        sum += __shfl_down_sync(0xffffffffu, sum, o);                           \
    if (lane == 0) {                                                            \
      float v = sum;                                                            \
      if (bias) v += bias[row];                                                 \
      if (add) v += add[row];                                                   \
      dst[row] = v;                                                             \
    }                                                                           \
  }                                                                             \
  template <int T>                                                              \
  __global__ void gemv_##suffix##_q8_1_batched(                                 \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,          \
      float* __restrict__ dst, int blocks_per_row, int num_rows, int n,         \
      const float* __restrict__ bias, const float* __restrict__ add) {          \
    const int lane = threadIdx.x;                                               \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                      \
    if (row >= num_rows) return;                                                \
    const int iqs = 2 * (lane & 7);                                             \
    const int ib = lane >> 3;                                                   \
    const size_t yrow = (size_t)blocks_per_row * (QK_K / QK8_1);                \
    for (int p0 = 0; p0 < n; p0 += T) {                                         \
      const int nt = (n - p0 < T) ? (n - p0) : T;                               \
      float sum[T];                                                             \
      _Pragma("unroll") for (int t = 0; t < T; ++t) sum[t] = 0.0f;              \
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + ib) * blkbytes;   \
      const block_q8_1* yb0 = y + (size_t)p0 * yrow + (size_t)ib * (QK_K / QK8_1); \
      for (int b = ib; b < blocks_per_row;                                      \
           b += 4, wb += (size_t)4 * blkbytes,                                  \
           yb0 += (size_t)4 * (QK_K / QK8_1)) {                                 \
        _Pragma("unroll") for (int t = 0; t < T; ++t) {                         \
          if (t < nt) {                                                         \
            const block_q8_1* yb = yb0 + (size_t)t * yrow;                      \
            sum[t] += dot(wb, yb, iqs);                                         \
          }                                                                     \
        }                                                                       \
      }                                                                         \
      _Pragma("unroll") for (int t = 0; t < T; ++t) {                           \
        if (t < nt) {                                                           \
          float s = sum[t];                                                     \
          _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                    \
              s += __shfl_down_sync(0xffffffffu, s, o);                         \
          if (lane == 0) {                                                      \
            float v = s;                                                        \
            if (bias) v += bias[row];                                           \
            if (add) v += add[(size_t)(p0 + t) * num_rows + row];               \
            dst[(size_t)(p0 + t) * num_rows + row] = v;                         \
          }                                                                     \
        }                                                                       \
      }                                                                         \
    }                                                                           \
  }                                                                             \
  template <int T, int WP = 1>                                                  \
  __device__ __forceinline__ void gemv_##suffix##_q8_1_row_reuse(               \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,          \
      float* __restrict__ dst, int blocks_per_row, int num_rows, int n,         \
      const float* __restrict__ bias, const float* __restrict__ add, int row,   \
      int lane, int wsub) {                                                     \
    static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");       \
    constexpr int TL = (T + WP - 1) / WP;                                       \
    const int iqs = 2 * (lane & 7);                                             \
    const int ib = lane >> 3;                                                   \
    const size_t yrow = (size_t)blocks_per_row * (QK_K / QK8_1);                \
    for (int p0 = 0; p0 < n; p0 += T) {                                         \
      const int nt = (n - p0 < T) ? (n - p0) : T;                               \
      float sum[TL];                                                            \
      _Pragma("unroll") for (int t = 0; t < TL; ++t) sum[t] = 0.0f;             \
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + ib) * blkbytes;   \
      const block_q8_1* yb0 = y + (size_t)p0 * yrow + (size_t)ib * (QK_K / QK8_1); \
      for (int b = ib; b < blocks_per_row;                                      \
           b += 4, wb += (size_t)4 * blkbytes,                                  \
           yb0 += (size_t)4 * (QK_K / QK8_1)) {                                 \
        _Pragma("unroll") for (int t = 0; t < TL; ++t) {                        \
          const int po = t * WP + wsub;                                         \
          if (po < nt) {                                                        \
            const block_q8_1* yb = yb0 + (size_t)po * yrow;                     \
            sum[t] += dot(wb, yb, iqs);                                         \
          }                                                                     \
        }                                                                       \
      }                                                                         \
      _Pragma("unroll") for (int t = 0; t < TL; ++t) {                          \
        const int po = t * WP + wsub;                                           \
        if (po < nt) {                                                          \
          float s = sum[t];                                                     \
          _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                    \
              s += __shfl_down_sync(0xffffffffu, s, o);                         \
          if (lane == 0) {                                                      \
            float v = s;                                                        \
            if (bias) v += bias[row];                                           \
            if (add) v += add[(size_t)(p0 + po) * num_rows + row];              \
            dst[(size_t)(p0 + po) * num_rows + row] = v;                        \
          }                                                                     \
        }                                                                       \
      }                                                                         \
    }                                                                           \
  }                                                                             \
  template <int T, int WP = 1>                                                  \
  __global__ void gemv_##suffix##_q8_1_batched_reuse(                           \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,          \
      float* __restrict__ dst, int blocks_per_row, int num_rows, int n,         \
      const float* __restrict__ bias, const float* __restrict__ add) {          \
    const int lane = threadIdx.x;                                               \
    const int wsub = threadIdx.y % WP;                                          \
    const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;                   \
    if (row >= num_rows) return;                                                \
    gemv_##suffix##_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows,  \
                                          n, bias, add, row, lane, wsub);       \
  }

SONICBOOM_DEFINE_IQ_MMVQ(iq3_xxs, 98, vec_dot_iq3_xxs_q8_1)
SONICBOOM_DEFINE_IQ_MMVQ(iq3_s, 110, vec_dot_iq3_s_q8_1)
SONICBOOM_DEFINE_IQ_MMVQ(iq2_s, 82, vec_dot_iq2_s_q8_1)
#undef SONICBOOM_DEFINE_IQ_MMVQ

// Legacy mmvq. Because one weight block is one q8_1 block, a lane can simply
// consume whole blocks (stride 32 lanes) instead of a fixed 16-element slice of
// a 256-element super-block; the activation index is then the flat block index
// `b`, with the tile offset folded in for the batched form.
//
// `bias` is an optional [num_rows] epilogue operand (nullptr => plain gemv).
// It replaces a following add_bias kernel: the bias is added once to the row's
// fully reduced f32 sum, exactly as add_bias adds it to the stored gemv output,
// so the two orders are bit-identical.

#define SONICBOOM_DEFINE_LEGACY_MMVQ(suffix, blkbytes, dot)                       \
  __global__ void gemv_##suffix##_q8_1(const uint8_t* __restrict__ w,             \
                                       const block_q8_1* __restrict__ y,          \
                                       float* __restrict__ dst, int blocks_per_row, \
                                       int num_rows,                              \
                                       const float* __restrict__ bias,           \
                                       const float* __restrict__ add) {           \
    const int lane = threadIdx.x;                                                 \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                        \
    if (row >= num_rows) return;                                                  \
    float sum = 0.0f;                                                             \
    for (int b = lane; b < blocks_per_row; b += 32) {                             \
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * blkbytes;      \
      sum += dot(wb, y + b);                                                      \
    }                                                                             \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                            \
        sum += __shfl_down_sync(0xffffffffu, sum, o);                             \
    if (lane == 0) {                                                              \
      float v = sum;                                                              \
      if (bias) v += bias[row];                                                   \
      if (add) v += add[row];                                                     \
      dst[row] = v;                                                               \
    }                                                                             \
  }                                                                               \
  template <int T>                                                                \
  __global__ void gemv_##suffix##_q8_1_batched(                                   \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,            \
      float* __restrict__ dst, int blocks_per_row, int num_rows, int n,           \
      const float* __restrict__ bias, const float* __restrict__ add) {            \
    const int lane = threadIdx.x;                                                 \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                        \
    if (row >= num_rows) return;                                                  \
    for (int p0 = 0; p0 < n; p0 += T) {                                           \
      const int nt = (n - p0 < T) ? (n - p0) : T;                                 \
      float sum[T];                                                               \
      _Pragma("unroll") for (int t = 0; t < T; ++t) sum[t] = 0.0f;                \
      for (int b = lane; b < blocks_per_row; b += 32) {                           \
        const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * blkbytes;    \
        _Pragma("unroll") for (int t = 0; t < T; ++t)                             \
            if (t < nt) sum[t] += dot(                                            \
                wb, y + (size_t)(p0 + t) * blocks_per_row + b);                   \
      }                                                                           \
      _Pragma("unroll") for (int t = 0; t < T; ++t) {                             \
        if (t < nt) {                                                             \
          float s = sum[t];                                                       \
          _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                      \
              s += __shfl_down_sync(0xffffffffu, s, o);                           \
          if (lane == 0) {                                                        \
            float v = s;                                                          \
            if (bias) v += bias[row];                                             \
            if (add) v += add[(size_t)(p0 + t) * num_rows + row];                 \
            dst[(size_t)(p0 + t) * num_rows + row] = v;                           \
          }                                                                       \
        }                                                                         \
      }                                                                           \
    }                                                                             \
  }

SONICBOOM_DEFINE_LEGACY_MMVQ(q5_0, 22, vec_dot_q5_0_q8_1)
SONICBOOM_DEFINE_LEGACY_MMVQ(q8_0, 34, vec_dot_q8_0_q8_1)
SONICBOOM_DEFINE_LEGACY_MMVQ(q4_0, 18, vec_dot_q4_0_q8_1)
#undef SONICBOOM_DEFINE_LEGACY_MMVQ

// --- sibling launches ------------------------------------------------------
//
// Two or three legacy projections that read the same q8_1 activation — the
// q/k/v trio of one attention (Qwen's v is Q8_0 while q/k are Q5_0), the
// gate/up pair of one FFN — run as one launch: the members' rows are laid end
// to end over one grid, and each warp computes its row exactly as the
// standalone kernel would (same lane-to-block walk, same 32-lane shuffle tree,
// the same optional bias epilogue), so every output value is bit-identical to
// the separate launches. The point is the launch itself: at decode shapes these
// projections are small enough that the ramp/tail dominates their memory time
// (nsys: 181 GB/s at 4864 rows, 132 GB/s at 896 against 203 GB/s at 48640 for
// the same kernel), and one launch over the union pays it once.
//
// The mixed types are dispatched per row: the slot's type is row-uniform, so
// the branch outside the block walk leaves each row's loop exactly the
// specialized kernel's. `blocks_per_row` is the q8_1 activation block count
// (cols/32) for every slot; the K-quant branches derive their 256-element
// super-block count from it.
enum : int {
  kSlotQ5_0 = 0,
  kSlotQ8_0 = 1,
  kSlotQ3_K = 2,
  kSlotQ4_K = 3,
  kSlotQ5_K = 4,
  kSlotQ6_K = 5,
  kSlotIQ3_XXS = 6,
  kSlotIQ3_S = 7,
  kSlotIQ2_S = 8,
};

struct legacy_slot {
  const uint8_t* w;
  const float* bias;  // optional [rows], added after the reduced sum
  float* dst;
  int rows;
  int type;  // kSlotQ5_0 / kSlotQ8_0 / kSlotQ3_K / kSlotQ4_K / kSlotQ5_K / kSlotQ6_K
};

__global__ void gemv_legacy_siblings_q8_1(legacy_slot s0, legacy_slot s1,
                                          legacy_slot s2,
                                          const block_q8_1* __restrict__ y,
                                          int blocks_per_row) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= s0.rows + s1.rows + s2.rows) return;
  legacy_slot s = s0;
  int r = row;
  if (row >= s0.rows) {
    s = s1;
    r -= s0.rows;
  }
  if (row >= s0.rows + s1.rows) {
    s = s2;
    r -= s1.rows;
  }
  // K-quants walk 256-element super-blocks; one activation super-block is
  // QK_K/QK8_1 = 8 q8_1 blocks.
  const int kbpr = blocks_per_row / (QK_K / QK8_1);
  float sum = 0.0f;
  switch (s.type) {
    case kSlotQ8_0:
      for (int b = lane; b < blocks_per_row; b += 32) {
        const uint8_t* wb = s.w + ((size_t)r * blocks_per_row + b) * 34;
        sum += vec_dot_q8_0_q8_1(wb, y + b);
      }
      break;
    case kSlotQ5_0:
      for (int b = lane; b < blocks_per_row; b += 32) {
        const uint8_t* wb = s.w + ((size_t)r * blocks_per_row + b) * 22;
        sum += vec_dot_q5_0_q8_1(wb, y + b);
      }
      break;
    case kSlotQ3_K: {
      const int iqs = lane & 15;  // QI3_K=16 slices
      for (int b = lane >> 4; b < kbpr; b += 2) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 110;
        sum += vec_dot_q3_K_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
    case kSlotQ4_K: {
      const int iqs = 2 * (lane & 15);  // QI4_K=32, vdr=2 -> iqs even 0..30
      for (int b = lane >> 4; b < kbpr; b += 2) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 144;
        sum += vec_dot_q4_K_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
    case kSlotQ5_K: {
      const int iqs = 2 * (lane & 15);  // QI5_K=32, vdr=2 -> iqs even 0..30
      for (int b = lane >> 4; b < kbpr; b += 2) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 176;
        sum += vec_dot_q5_K_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
    case kSlotQ6_K:
      // The standalone Q6_K MMVQ uses one 16-element slice per lane over every
      // super-block (VDR_Q6_K_Q8_1_MMVQ = 1).
      for (int b = 0; b < kbpr; ++b) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 210;
        sum += vec_dot_q6_K_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), lane);
      }
      break;
    case kSlotIQ3_XXS: {
      const int iqs = 2 * (lane & 7);
      for (int b = lane >> 3; b < kbpr; b += 4) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 98;
        sum += vec_dot_iq3_xxs_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
    case kSlotIQ3_S: {
      const int iqs = 2 * (lane & 7);
      for (int b = lane >> 3; b < kbpr; b += 4) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 110;
        sum += vec_dot_iq3_s_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
    case kSlotIQ2_S: {
      const int iqs = 2 * (lane & 7);
      for (int b = lane >> 3; b < kbpr; b += 4) {
        const uint8_t* wb = s.w + ((size_t)r * kbpr + b) * 82;
        sum += vec_dot_iq2_s_q8_1(wb, y + (size_t)b * (QK_K / QK8_1), iqs);
      }
      break;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (s.bias) v += s.bias[r];
    s.dst[r] = v;
  }
}

// --- batched warp-per-row mmvq (prefill) ------------------------------------
//
// Y[row, pos] = sum_b vec_dot(W[row,b], Xq[pos,b]) for pos in [0, n).
// Same one-warp-per-row decomposition as the single-column kernels, but the
// weight block W[row,b] is read *once* and reused across a tile of T positions
// (T register accumulators), so the weight's DRAM traffic is amortized over the
// batch instead of re-read once per column. `y` is the q8_1 activation laid out
// position-major: [pos * blocks_per_row + b] * (QK_K / QK8_1) blocks. `dst` is
// [n, num_rows] position-major (matches the [n, rows] prefill layout).

constexpr int GEMV_BATCH_T = 8;

template <int T>
__global__ void gemv_q3_K_q8_1_batched(const uint8_t* __restrict__ w,
                                       const block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row, int num_rows, int n,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = lane & 15;   // QI3_K=16 slices
  const int ib = lane >> 4;    // 2 blocks per warp
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + t) * blocks_per_row + b) * (QK_K / QK8_1);
          sum[t] += vec_dot_q3_K_q8_1(wb, yb, iqs);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + t) * num_rows + row];
          dst[(size_t)(p0 + t) * num_rows + row] = v;
        }
      }
    }
  }
}

template <int T>
__global__ void gemv_q4_K_q8_1_batched(const uint8_t* __restrict__ w,
                                       const block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row, int num_rows, int n,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);  // QI4_K=32, vdr=2 -> iqs even 0..30
  const int ib = lane >> 4;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 144;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + t) * blocks_per_row + b) * (QK_K / QK8_1);
          sum[t] += vec_dot_q4_K_q8_1(wb, yb, iqs);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + t) * num_rows + row];
          dst[(size_t)(p0 + t) * num_rows + row] = v;
        }
      }
    }
  }
}

template <int T>
__global__ void gemv_q5_K_q8_1_batched(const uint8_t* __restrict__ w,
                                       const block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row, int num_rows, int n,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);  // QI5_K=32, vdr=2 -> iqs even 0..30
  const int ib = lane >> 4;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 176;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + t) * blocks_per_row + b) * (QK_K / QK8_1);
          sum[t] += vec_dot_q5_K_q8_1(wb, yb, iqs);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + t) * num_rows + row];
          dst[(size_t)(p0 + t) * num_rows + row] = v;
        }
      }
    }
  }
}

// --- batched warp-per-row mmvq, weight-side unpack hoisted -------------------
//
// The kernels above call vec_dot_* once per position, and every call rebuilds
// the weight-side operands: the 6-bit scale unpack (four __shfl per lane), the
// dequantized int8 groups, the block/offset indices. None of that depends on
// the position, so a T-position tile pays it T times. Measured on Gemma 4 E4B
// Q3_K_M at n = 8 (RTX 3050): ffn_gate (10240 rows, 2560 cols) takes 0.50 ms,
// while its int8 dot work (209.7 M MACs) is ~0.02 ms at the device's dp4a
// rate — the repeated unpack dominates, not DRAM (the weight block is already
// loaded once). The same run shows the batched kernel only 1.24x faster than
// the per-position serial gemv, so the "weight read once" reuse in the loop
// above was never captured as a throughput win.
//
// These kernels keep the identical lane decomposition and split each vec_dot
// into the weight-side unpack (once per `b`) and the position-side dot (once per
// position). The per-position expression, its integer grouping and its float
// order are unchanged — same dp4a tree, same `d8 * (dot * scale)`, same
// `d * sumf` — so every output is bit-identical to the single-column gemv on
// that position, which is the verify step's B3 invariance requirement.
// WP is the number of warps that cooperate on one output row: the block keeps
// its 8 warps, but they now cover 8/WP rows instead of 8. Warp wsub handles the
// positions p with p % WP == wsub, every warp still walks all weight blocks
// (repeating the weight-side unpack), and each warp reduces and writes only its
// own positions. WP = 1 is the original kernel: same row mapping, same position
// order, same code path.
template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q3_K_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  const int iqs = lane & 15;
  const int ib = lane >> 4;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
      // --- weight side: the block half of vec_dot_q3_K_q8_1, once ---
      const uint8_t* qs = wb + 32;
      const uint8_t* hmask = wb;
      const uint8_t* scales = wb + 96;
      const float d = half_to_float(ld_u16(wb + 108));
      const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
      const int scale_offset = (iqs & 8) | ((iqs >> 2) & 1);
      const int group_base = (lane >> 4) << 4;
      const int my_sc = ((scales[iqs & 7] >> (4 * (iqs >> 3))) & 0xF)
                      | (((scales[8 + (iqs & 3)] >> (2 * (iqs >> 2))) & 3) << 4);
      // Group-local mask, as in vec_dot_q3_K_q8_1: odd blocks_per_row leaves
      // one half-warp without a block on the last `b += 2` iteration.
      const unsigned gm = 0xffffu << group_base;
      int sc[QR3_K];
      #pragma unroll
      for (int i = 0; i < QR3_K; ++i)
        sc[i] = __shfl_sync(gm, my_sc, group_base + scale_offset + 2 * i);
      const int vl = get_int_b2(qs, iqs);
      const int vh = ~get_int_b2(hmask, iqs % (QI3_K / 2)) >> bq8_offset;
      int vi[QR3_K];
      #pragma unroll
      for (int i = 0; i < QR3_K; ++i) {
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        vi[i] = __vsub4(vil, vih);
      }
      // --- position side: exactly vec_dot_q3_K_q8_1's sum ---
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + po) * blocks_per_row + b) * (QK_K / QK8_1);
          int u[QR3_K];
          float d8[QR3_K];
          #pragma unroll
          for (int i = 0; i < QR3_K; ++i) {
            u[i] = get_int_b4(yb[bq8_offset + i].qs, iqs % QI8_1);
            d8[i] = yb[bq8_offset + i].d;
          }
          float sumf = 0.0f;
          #pragma unroll
          for (int i = 0; i < QR3_K; ++i)
            sumf += d8[i] * (__dp4a(vi[i], u[i], 0) * (sc[i] - 32));
          sum[t] += d * sumf;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q3_K_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q3_K_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q4_K_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 144;
      // --- weight side: the block half of vec_dot_q4_K_q8_1, once ---
      const uint8_t* scales = wb + 4;
      const uint8_t* qs = wb + 16;
      const float d = half_to_float(ld_u16(wb + 0));
      const float dmin = half_to_float(ld_u16(wb + 2));
      const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
      const int* q4 =
          reinterpret_cast<const int*>(qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
      const int v0 = q4[0];
      const int v1 = q4[4];
      const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
      const int j = bq8_offset / 2;
      const int jm = j & 1;
      const uint32_t s0 = sc16[jm + 0];
      const uint32_t s2 = sc16[jm + 2];
      const uint32_t s4 = sc16[jm + 4];
      const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
      uint16_t aux[2];
      aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                          ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
      aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                          ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
      const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(aux);
      int sc[QR4_K], m[QR4_K], v0i[QR4_K], v1i[QR4_K];
      #pragma unroll
      for (int i = 0; i < QR4_K; ++i) {
        sc[i] = sc8[i];
        m[i] = sc8[2 + i];
        v0i[i] = (v0 >> (4 * i)) & 0x0F0F0F0F;
        v1i[i] = (v1 >> (4 * i)) & 0x0F0F0F0F;
      }
      const int slot = (iqs / 2) % 4;
      // --- position side: exactly vec_dot_q4_K_q8_1's sums ---
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + po) * blocks_per_row + b) * (QK_K / QK8_1);
          int u[2 * QR4_K];
          float d8[QR4_K];
          #pragma unroll
          for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = yb + bq8_offset + i;
            d8[i] = bq8i->d;
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + slot;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
          }
          float sumf_d = 0.0f, sumf_m = 0.0f;
          #pragma unroll
          for (int i = 0; i < QR4_K; ++i) {
            const int dot1 = __dp4a(v1i[i], u[2 * i + 1],
                                    __dp4a(v0i[i], u[2 * i + 0], 0));
            const int dot2 = __dp4a(0x01010101, u[2 * i + 1],
                                    __dp4a(0x01010101, u[2 * i + 0], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (dot2 * m[i]);
          }
          sum[t] += d * sumf_d - dmin * sumf_m;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q4_K_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q4_K_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q5_K_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 176;
      // --- weight side: the block half of vec_dot_q5_K_q8_1, once ---
      const uint8_t* scales = wb + 4;
      const uint8_t* qh = wb + 16;
      const uint8_t* ql = wb + 48;
      const float d = half_to_float(ld_u16(wb + 0));
      const float dmin = half_to_float(ld_u16(wb + 2));
      const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
      const int* ql32 =
          reinterpret_cast<const int*>(ql + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
      const int* qh32 = reinterpret_cast<const int*>(qh + 4 * ((iqs / 2) % 4));
      const int vl0 = ql32[0];
      const int vl1 = ql32[4];
      const int vh0 = qh32[0] >> bq8_offset;
      const int vh1 = qh32[4] >> bq8_offset;
      const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
      const int j = bq8_offset / 2;
      const int jm = j & 1;
      const uint32_t s0 = sc16[jm + 0];
      const uint32_t s2 = sc16[jm + 2];
      const uint32_t s4 = sc16[jm + 4];
      const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
      uint16_t aux[2];
      aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                          ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
      aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                          ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
      const uint8_t* sc8 = reinterpret_cast<const uint8_t*>(aux);
      int sc[QR5_K], m[QR5_K], v0i[QR5_K], v1i[QR5_K];
      #pragma unroll
      for (int i = 0; i < QR5_K; ++i) {
        sc[i] = sc8[i];
        m[i] = sc8[2 + i];
        const int vl0i = (vl0 >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl1 >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh0 >> i) << 4) & 0x10101010;
        const int vh1i = ((vh1 >> i) << 4) & 0x10101010;
        v0i[i] = vl0i | vh0i;
        v1i[i] = vl1i | vh1i;
      }
      const int slot = (iqs / 2) % 4;
      // --- position side: exactly vec_dot_q5_K_q8_1's sums ---
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + po) * blocks_per_row + b) * (QK_K / QK8_1);
          int u[2 * QR5_K];
          float d8[QR5_K];
          #pragma unroll
          for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = yb + bq8_offset + i;
            d8[i] = bq8i->d;
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + slot;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
          }
          float sumf_d = 0.0f, sumf_m = 0.0f;
          #pragma unroll
          for (int i = 0; i < QR5_K; ++i) {
            const int dot1 = __dp4a(v0i[i], u[2 * i + 0],
                                    __dp4a(v1i[i], u[2 * i + 1], 0));
            const int dot2 = __dp4a(0x01010101, u[2 * i + 0],
                                    __dp4a(0x01010101, u[2 * i + 1], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (dot2 * m[i]);
          }
          sum[t] += d * sumf_d - dmin * sumf_m;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q5_K_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q5_K_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

template <int T>
__global__ void gemv_q6_K_q8_1_batched(const uint8_t* __restrict__ w,
                                       const block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row, int num_rows, int n,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = lane;  // Q6_K MMVQ uses VDR_Q6_K_Q8_1_MMVQ = 1.
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 210;
      #pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < nt) {
          const block_q8_1* yb = y + ((size_t)(p0 + t) * blocks_per_row + b) * (QK_K / QK8_1);
          sum[t] += vec_dot_q6_K_q8_1(wb, yb, iqs);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + t) * num_rows + row];
          dst[(size_t)(p0 + t) * num_rows + row] = v;
        }
      }
    }
  }
}

// Q6_K with the weight side hoisted. Same split as the K-quant reuse kernels:
// the per-lane operands (vl/vh-derived quads, scales, block scale) are built
// once per weight block, and the position side keeps vec_dot_q6_K_q8_1's exact
// expression `d8[i] * (dp4a(q[i], u[i]) * scales[4*i])` and float order.
template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q6_K_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  const int iqs = lane;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 210;
      // --- weight side: the block half of vec_dot_q6_K_q8_1, once ---
      const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) +
                             (iqs % (QI6_K / 2)) / (QI6_K / 4);
      const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                               (iqs % (QI6_K / 2)) / (QI6_K / 8);
      const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
      const int vl = get_int_b2(wb, iqs);
      const int vh = get_int_b2(wb + 128,
          (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
      const int8_t* scales =
          reinterpret_cast<const int8_t*>(wb + 192) + scale_offset;
      const float d = half_to_float(ld_u16(wb + 208));
      int q[QR6_K];
      int sc[QR6_K];
      #pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        const int ql = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int qh = ((vh >> (4 * i)) << 4) & 0x30303030;
        q[i] = __vsubss4(ql | qh, 0x20202020);
        sc[i] = scales[4 * i];
      }
      // --- position side: exactly vec_dot_q6_K_q8_1's sum ---
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb =
              y + ((size_t)(p0 + po) * blocks_per_row + b) * (QK_K / QK8_1);
          int u[QR6_K];
          float d8[QR6_K];
          #pragma unroll
          for (int i = 0; i < QR6_K; ++i) {
            u[i] = get_int_b4(yb[bq8_offset + 2 * i].qs, iqs % QI8_1);
            d8[i] = yb[bq8_offset + 2 * i].d;
          }
          float s = 0.0f;
          #pragma unroll
          for (int i = 0; i < QR6_K; ++i)
            s += d8[i] * (__dp4a(q[i], u[i], 0) * sc[i]);
          sum[t] += d * s;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q6_K_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q6_K_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

// Legacy Q5_0 / Q8_0 with the weight side hoisted. A legacy block is one q8_1
// block, so each lane owns the whole block and its unpacked operands (the
// per-group 4-byte words) are position-independent; the position side keeps the
// vec_dot expression verbatim.
template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q8_0_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 34;
      const float d = half_to_float(ld_u16(wb));
      int wv[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) wv[i] = int(ld_u32(wb + 2 + 4 * i));
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb = y + (size_t)(p0 + po) * blocks_per_row + b;
          int sumi = 0;
          #pragma unroll
          for (int i = 0; i < 8; ++i)
            sumi = __dp4a(wv[i], get_int_b4(yb->qs, i), sumi);
          sum[t] += d * yb->d * float(sumi);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q8_0_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q8_0_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

template <int T, int WP = 1>
__device__ __forceinline__ void gemv_q5_0_q8_1_row_reuse(const uint8_t* __restrict__ w,
                                             const block_q8_1* __restrict__ y,
                                             float* __restrict__ dst,
                                             int blocks_per_row, int num_rows,
                                             int n,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ add,
    int row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  constexpr int TL = (T + WP - 1) / WP;
  for (int p0 = 0; p0 < n; p0 += T) {
    const int nt = (n - p0 < T) ? (n - p0) : T;
    float sum[TL];
    #pragma unroll
    for (int t = 0; t < TL; ++t) sum[t] = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 22;
      const uint32_t xh = ld_u32(wb + 2);
      const float d = half_to_float(ld_u16(wb));
      int vi[4], wi[4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t nib = ld_u32(wb + 6 + 4 * g);
        const uint32_t lo = xh >> (4 * g);
        vi[g] = int(nib & 0x0F0F0F0Fu);
        vi[g] |= int((lo << 4) & 0x00000010u);
        vi[g] |= int((lo << 11) & 0x00001000u);
        vi[g] |= int((lo << 18) & 0x00100000u);
        vi[g] |= int((lo << 25) & 0x10000000u);
        const uint32_t hi = xh >> (4 * g + 16);
        wi[g] = int((nib >> 4) & 0x0F0F0F0Fu);
        wi[g] |= int((hi << 4) & 0x00000010u);
        wi[g] |= int((hi << 11) & 0x00001000u);
        wi[g] |= int((hi << 18) & 0x00100000u);
        wi[g] |= int((hi << 25) & 0x10000000u);
      }
      #pragma unroll
      for (int t = 0; t < TL; ++t) {
        const int po = t * WP + wsub;
        if (po < nt) {
          const block_q8_1* yb = y + (size_t)(p0 + po) * blocks_per_row + b;
          int sumi = 0, sumu = 0;
          #pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int u0 = get_int_b4(yb->qs, g);
            const int u1 = get_int_b4(yb->qs, 4 + g);
            sumi = __dp4a(vi[g], u0, sumi);
            sumi = __dp4a(wi[g], u1, sumi);
            sumu = __dp4a(0x01010101, u0, sumu);
            sumu = __dp4a(0x01010101, u1, sumu);
          }
          sum[t] += d * yb->d * float(sumi - 16 * sumu);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TL; ++t) {
      const int po = t * WP + wsub;
      if (po < nt) {
        float s = sum[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) {
          float v = s;
          if (bias) v += bias[row];
          if (add) v += add[(size_t)(p0 + po) * num_rows + row];
          dst[(size_t)(p0 + po) * num_rows + row] = v;
        }
      }
    }
  }
}

// Launch form of the row kernel: the block-to-row map the verify gemv uses
// (WP warps per row, 8/WP rows per block).
template <int T, int WP = 1>
__global__ void gemv_q5_0_q8_1_batched_reuse(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int blocks_per_row, int num_rows, int n,
    const float* __restrict__ bias, const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int wsub = threadIdx.y % WP;
  const int row = blockIdx.y * (8 / WP) + threadIdx.y / WP;
  if (row >= num_rows) return;
  gemv_q5_0_q8_1_row_reuse<T, WP>(w, y, dst, blocks_per_row, num_rows, n,
                                   bias, add, row, lane, wsub);
}

// Multi-position sibling launch with the weight side hoisted: the verify
// step's q/k/v trio and gate/up pair as one launch. The members' rows are laid
// end to end over the grid; each row then runs exactly the per-type row kernel
// above (same weight-side unpack, per-position expression, shuffle tree and
// bias epilogue), so every (row, position) value is bit-identical to that
// member's own batched launch. `blocks_per_row` is in 32-element q8_1 blocks;
// K-quant rows convert to their 256-element super-block count.
template <int T>
__global__ void gemv_legacy_siblings_batched_q8_1(
    legacy_slot s0, legacy_slot s1, legacy_slot s2,
    const block_q8_1* __restrict__ y, int blocks_per_row, int n) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= s0.rows + s1.rows + s2.rows) return;
  legacy_slot s = s0;
  int r = row;
  if (row >= s0.rows) {
    s = s1;
    r -= s0.rows;
  }
  if (row >= s0.rows + s1.rows) {
    s = s2;
    r -= s1.rows;
  }
  const int kbpr = blocks_per_row / (QK_K / QK8_1);
  switch (s.type) {
    case kSlotQ8_0:
      gemv_q8_0_q8_1_row_reuse<T, 1>(s.w, y, s.dst, blocks_per_row, s.rows, n,
                                     s.bias, nullptr, r, lane, 0);
      break;
    case kSlotQ5_0:
      gemv_q5_0_q8_1_row_reuse<T, 1>(s.w, y, s.dst, blocks_per_row, s.rows, n,
                                     s.bias, nullptr, r, lane, 0);
      break;
    case kSlotQ3_K:
      gemv_q3_K_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                     nullptr, r, lane, 0);
      break;
    case kSlotQ4_K:
      gemv_q4_K_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                     nullptr, r, lane, 0);
      break;
    case kSlotQ5_K:
      gemv_q5_K_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                     nullptr, r, lane, 0);
      break;
    case kSlotQ6_K:
      gemv_q6_K_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                     nullptr, r, lane, 0);
      break;
    case kSlotIQ3_XXS:
      gemv_iq3_xxs_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                        nullptr, r, lane, 0);
      break;
    case kSlotIQ3_S:
      gemv_iq3_s_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                      nullptr, r, lane, 0);
      break;
    case kSlotIQ2_S:
      gemv_iq2_s_q8_1_row_reuse<T, 1>(s.w, y, s.dst, kbpr, s.rows, n, s.bias,
                                      nullptr, r, lane, 0);
      break;
  }
}

// --- n == 1 decode gemv with WP warps per row (block split) ------------------
//
// WP in {1, 2, 4} warps of one block cooperate on an output row: warp wsub
// walks the weight blocks b with b % WP == wsub (the lane-to-block walk of the
// single-warp kernel restricted to that subset), each warp reduces its partial
// over its 32 lanes, and the WP warp partials are summed in the fixed order
// 0 .. WP-1 after a shared-memory barrier. WP = 1 is the original kernel and is
// bit-identical; WP > 1 changes the reduction order deterministically. The
// batched WP kernels run the same per-position partial and the same fixed-order
// combine for every position, so position p of a verify batch is bit-identical
// to the n == 1 decode result of the same row (spec-identity).

template <int WP>
__device__ __forceinline__ float gemv_q3_K_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = lane & 15;
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib + 2 * wsub; b < blocks_per_row; b += 2 * WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q3_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q4_K_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib + 2 * wsub; b < blocks_per_row; b += 2 * WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 144;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q4_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q5_K_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib + 2 * wsub; b < blocks_per_row; b += 2 * WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 176;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q5_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q6_K_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = lane;
  float sum = 0.0f;
  for (int b = wsub; b < blocks_per_row; b += WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 210;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q6_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q8_0_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  float sum = 0.0f;
  for (int b = lane + 32 * wsub; b < blocks_per_row; b += 32 * WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 34;
    sum += vec_dot_q8_0_q8_1(wb, y + b);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q5_0_q8_1_partial_wp(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,
    int row, int blocks_per_row, int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  float sum = 0.0f;
  for (int b = lane + 32 * wsub; b < blocks_per_row; b += 32 * WP) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 22;
    sum += vec_dot_q5_0_q8_1(wb, y + b);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

#define SONICBOOM_DEFINE_IQ_PARTIAL_WP(suffix, blkbytes, dot)                  \
  template <int WP>                                                            \
  __device__ __forceinline__ float gemv_##suffix##_q8_1_partial_wp(            \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,         \
      int row, int blocks_per_row, int lane, int wsub) {                       \
    static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");      \
    const int iqs = 2 * (lane & 7);                                            \
    const int ib = lane >> 3;                                                  \
    float sum = 0.0f;                                                          \
    for (int b = ib + 4 * wsub; b < blocks_per_row; b += 4 * WP) {             \
      const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * blkbytes;   \
      const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);                   \
      sum += dot(wb, yb, iqs);                                                 \
    }                                                                          \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                         \
        sum += __shfl_down_sync(0xffffffffu, sum, o);                          \
    return sum;                                                                \
  }

SONICBOOM_DEFINE_IQ_PARTIAL_WP(iq3_xxs, 98, vec_dot_iq3_xxs_q8_1)
SONICBOOM_DEFINE_IQ_PARTIAL_WP(iq3_s, 110, vec_dot_iq3_s_q8_1)
SONICBOOM_DEFINE_IQ_PARTIAL_WP(iq2_s, 82, vec_dot_iq2_s_q8_1)
#undef SONICBOOM_DEFINE_IQ_PARTIAL_WP

#define SONICBOOM_DEFINE_DECODE_WP_KERNEL(suffix)                              \
  template <int WP>                                                            \
  __global__ void gemv_##suffix##_q8_1_wp(                                     \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,         \
      float* __restrict__ dst, int blocks_per_row, int num_rows,               \
      const float* __restrict__ bias, const float* __restrict__ add) {         \
    const int lane = threadIdx.x;                                              \
    const int warp = threadIdx.y;                                              \
    const int wsub = warp % WP;                                                \
    const int row = blockIdx.y * (8 / WP) + warp / WP;                         \
    __shared__ float part[8];                                                  \
    const bool valid = row < num_rows;                                         \
    float p = 0.0f;                                                            \
    if (valid)                                                                 \
      p = gemv_##suffix##_q8_1_partial_wp<WP>(w, y, row, blocks_per_row, lane,  \
                                               wsub);                          \
    if (lane == 0) part[warp] = p;                                             \
    __syncthreads();                                                           \
    if (valid && lane == 0 && wsub == 0) {                                     \
      float v = 0.0f;                                                          \
      _Pragma("unroll") for (int i = 0; i < WP; ++i) v += part[warp + i];      \
      if (bias) v += bias[row];                                                \
      if (add) v += add[row];                                                  \
      dst[row] = v;                                                            \
    }                                                                          \
  }                                                                            \
  template <int T, int WP>                                                     \
  __global__ void gemv_##suffix##_q8_1_batched_wp(                              \
      const uint8_t* __restrict__ w, const block_q8_1* __restrict__ y,         \
      float* __restrict__ dst, int blocks_per_row, int num_rows, int n,        \
      const float* __restrict__ bias, const float* __restrict__ add) {         \
    const int lane = threadIdx.x;                                              \
    const int warp = threadIdx.y;                                              \
    const int wsub = warp % WP;                                                \
    const int row = blockIdx.y * (8 / WP) + warp / WP;                         \
    __shared__ float part[8];                                                  \
    const bool valid = row < num_rows;                                         \
    const size_t ystride =                                                     \
        (size_t)blocks_per_row * (suffix##_YBLOCKS_PER_WEIGHT_BLOCK);          \
    for (int p = 0; p < n; ++p) {                                              \
      float pr = 0.0f;                                                         \
      if (valid)                                                               \
        pr = gemv_##suffix##_q8_1_partial_wp<WP>(                              \
            w, y + (size_t)p * ystride, row, blocks_per_row, lane, wsub);      \
      if (lane == 0) part[warp] = pr;                                          \
      __syncthreads();                                                         \
      if (valid && lane == 0 && wsub == 0) {                                   \
        float v = 0.0f;                                                        \
        _Pragma("unroll") for (int i = 0; i < WP; ++i) v += part[warp + i];    \
        if (bias) v += bias[row];                                              \
        if (add) v += add[(size_t)p * num_rows + row];                         \
        dst[(size_t)p * num_rows + row] = v;                                   \
      }                                                                        \
      __syncthreads();                                                         \
    }                                                                          \
  }

#define q3_K_YBLOCKS_PER_WEIGHT_BLOCK (QK_K / QK8_1)
#define q4_K_YBLOCKS_PER_WEIGHT_BLOCK (QK_K / QK8_1)
#define q5_K_YBLOCKS_PER_WEIGHT_BLOCK (QK_K / QK8_1)
#define q6_K_YBLOCKS_PER_WEIGHT_BLOCK (QK_K / QK8_1)
#define q8_0_YBLOCKS_PER_WEIGHT_BLOCK 1
#define q5_0_YBLOCKS_PER_WEIGHT_BLOCK 1
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q3_K)
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q4_K)
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q5_K)
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q6_K)
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q8_0)
SONICBOOM_DEFINE_DECODE_WP_KERNEL(q5_0)
#undef q3_K_YBLOCKS_PER_WEIGHT_BLOCK
#undef q4_K_YBLOCKS_PER_WEIGHT_BLOCK
#undef q5_K_YBLOCKS_PER_WEIGHT_BLOCK
#undef q6_K_YBLOCKS_PER_WEIGHT_BLOCK
#undef q8_0_YBLOCKS_PER_WEIGHT_BLOCK
#undef q5_0_YBLOCKS_PER_WEIGHT_BLOCK
#undef SONICBOOM_DEFINE_DECODE_WP_KERNEL

// Sibling decode/batched with WP warps per row. The row maps to one slot
// exactly as in the WP = 1 sibling kernels; each warp walks its block subset of
// that slot's type and the WP partials combine in the fixed order.
template <int WP>
__device__ __forceinline__ float gemv_sibling_partial_wp(
    const legacy_slot& s, int r, const block_q8_1* __restrict__ y,
    int blocks_per_row, int lane, int wsub) {
  const int kbpr = blocks_per_row / (QK_K / QK8_1);
  switch (s.type) {
    case kSlotQ8_0:
      return gemv_q8_0_q8_1_partial_wp<WP>(s.w, y, r, blocks_per_row, lane,
                                           wsub);
    case kSlotQ5_0:
      return gemv_q5_0_q8_1_partial_wp<WP>(s.w, y, r, blocks_per_row, lane,
                                           wsub);
    case kSlotQ3_K:
      return gemv_q3_K_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotQ4_K:
      return gemv_q4_K_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotQ5_K:
      return gemv_q5_K_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotQ6_K:
      return gemv_q6_K_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotIQ3_XXS:
      return gemv_iq3_xxs_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotIQ3_S:
      return gemv_iq3_s_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
    case kSlotIQ2_S:
      return gemv_iq2_s_q8_1_partial_wp<WP>(s.w, y, r, kbpr, lane, wsub);
  }
  return 0.0f;
}

template <int WP>
__global__ void gemv_legacy_siblings_q8_1_wp(
    legacy_slot s0, legacy_slot s1, legacy_slot s2,
    const block_q8_1* __restrict__ y, int blocks_per_row) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int wsub = warp % WP;
  const int row = blockIdx.y * (8 / WP) + warp / WP;
  __shared__ float part[8];
  const int total = s0.rows + s1.rows + s2.rows;
  const bool valid = row < total;
  legacy_slot s = s0;
  int r = row;
  if (valid) {
    if (row >= s0.rows) {
      s = s1;
      r -= s0.rows;
    }
    if (row >= s0.rows + s1.rows) {
      s = s2;
      r -= s1.rows;
    }
  }
  float p = 0.0f;
  if (valid) p = gemv_sibling_partial_wp<WP>(s, r, y, blocks_per_row, lane, wsub);
  if (lane == 0) part[warp] = p;
  __syncthreads();
  if (valid && lane == 0 && wsub == 0) {
    float v = 0.0f;
    #pragma unroll
    for (int i = 0; i < WP; ++i) v += part[warp + i];
    if (s.bias) v += s.bias[r];
    s.dst[r] = v;
  }
}

template <int WP>
__global__ void gemv_legacy_siblings_batched_q8_1_wp(
    legacy_slot s0, legacy_slot s1, legacy_slot s2,
    const block_q8_1* __restrict__ y, int blocks_per_row, int n) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int wsub = warp % WP;
  const int row = blockIdx.y * (8 / WP) + warp / WP;
  __shared__ float part[8];
  const int total = s0.rows + s1.rows + s2.rows;
  const bool valid = row < total;
  legacy_slot s = s0;
  int r = row;
  if (valid) {
    if (row >= s0.rows) {
      s = s1;
      r -= s0.rows;
    }
    if (row >= s0.rows + s1.rows) {
      s = s2;
      r -= s1.rows;
    }
  }
  for (int p = 0; p < n; ++p) {
    float pr = 0.0f;
    if (valid)
      pr = gemv_sibling_partial_wp<WP>(
          s, r, y + (size_t)p * blocks_per_row, blocks_per_row, lane, wsub);
    if (lane == 0) part[warp] = pr;
    __syncthreads();
    if (valid && lane == 0 && wsub == 0) {
      float v = 0.0f;
      #pragma unroll
      for (int i = 0; i < WP; ++i) v += part[warp + i];
      if (s.bias) v += s.bias[r];
      s.dst[(size_t)p * s.rows + r] = v;
    }
    __syncthreads();
  }
}


// --- SoA128 weight layout (load-time repack) --------------------------------
//
// The on-disk GGUF block layout is row-major AoS: one 144-byte (Q4_K) or
// 176-byte (Q5_K) block per 256 values, with d/dmin/scales and the quant bytes
// adjacent. A backend may keep a second device copy in this warp-interleaved
// SoA form, built once at first use (see cuda_quant_matmul.cu), with every
// row stride and plane base 128-byte aligned:
//
//   qs plane    [row][pair][32 lanes * 8 B]: for block 2*p+ib each lane of the
//               half warp gets its two ints (v0 at the reference's
//               qs + 32*g + 4*r, v1 at +16) contiguous as one 64-bit load.
//   meta plane  [row][pair][2 blocks * 16 B]: d, dmin, scales[12] verbatim.
//   qh plane    [row][pair][2 blocks * 32 B] (Q5_K only): qh verbatim.
//
// The kernels below are the reference gemv_q4_K_q8_1 / gemv_q5_K_q8_1 with only
// the weight addresses changed: lane mapping, scale unpacking, dp4a order, and
// the block-pair walk all match, so their output is bit-identical to the
// unpacked kernels for the same launch geometry.
struct Soa128Layout {
  const uint8_t* qs;
  const uint8_t* meta;
  const uint8_t* qh;  // null for Q4_K
  int pairs;
  int blocks_per_row;
  int qs_stride;
  int meta_stride;
  int qh_stride;
};

__device__ __forceinline__ float vec_dot_q4_K_q8_1_soa(
    const uint8_t* __restrict__ qs_lane, const uint8_t* __restrict__ meta,
    const block_q8_1* __restrict__ yb, int iqs) {
  const uint8_t* scales = meta + 4;
  const float d = half_to_float(ld_u16(meta + 0));
  const float dmin = half_to_float(ld_u16(meta + 2));

  int v[2];
  int u[2 * QR4_K];
  float d8[QR4_K];

  const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
  const int2 q4 = *reinterpret_cast<const int2*>(qs_lane);
  v[0] = q4.x;
  v[1] = q4.y;

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = sc16[jm + 0];
  const uint32_t s2 = sc16[jm + 2];
  const uint32_t s4 = sc16[jm + 4];
  const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
  const uint8_t* m = sc + 2;

  #pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const block_q8_1* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i + 0], 0));
    const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i + 0], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1_soa(
    const uint8_t* __restrict__ ql_lane,
    const uint8_t* __restrict__ qh_block,
    const uint8_t* __restrict__ meta, const block_q8_1* __restrict__ yb,
    int iqs) {
  const uint8_t* scales = meta + 4;
  const float d = half_to_float(ld_u16(meta + 0));
  const float dmin = half_to_float(ld_u16(meta + 2));

  int vl[2], vh[2];
  int u[2 * QR5_K];
  float d8[QR5_K];

  const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
  const int2 ql = *reinterpret_cast<const int2*>(ql_lane);
  const int* qh32 = reinterpret_cast<const int*>(qh_block);
  vl[0] = ql.x;
  vl[1] = ql.y;
  vh[0] = qh32[0] >> bq8_offset;
  vh[1] = qh32[4] >> bq8_offset;

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales);
  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = sc16[jm + 0];
  const uint32_t s2 = sc16[jm + 2];
  const uint32_t s4 = sc16[jm + 4];
  const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
  const uint8_t* m = sc + 2;

  #pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const block_q8_1* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  #pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
    const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
    const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
    const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
    const int v0i = vl0i | vh0i;
    const int v1i = vl1i | vh1i;
    const int dot1 = __dp4a(v0i, u[2 * i + 0], __dp4a(v1i, u[2 * i + 1], 0));
    const int dot2 = __dp4a(0x01010101, u[2 * i + 0], __dp4a(0x01010101, u[2 * i + 1], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  return d * sumf_d - dmin * sumf_m;
}

template <int WP>
__device__ __forceinline__ float gemv_q4_K_q8_1_soa128_partial_wp(
    const Soa128Layout& L, const block_q8_1* __restrict__ y, int row,
    int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  const uint8_t* qs_lane = L.qs + (size_t)row * L.qs_stride + lane * 8;
  const uint8_t* meta_blk =
      L.meta + (size_t)row * L.meta_stride + ib * 16;
  float sum = 0.0f;
  for (int p = wsub; p < L.pairs; p += WP) {
    const int b = 2 * p + ib;
    if (b >= L.blocks_per_row) break;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q4_K_q8_1_soa(qs_lane + (size_t)p * 256,
                                 meta_blk + (size_t)p * 32, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

template <int WP>
__device__ __forceinline__ float gemv_q5_K_q8_1_soa128_partial_wp(
    const Soa128Layout& L, const block_q8_1* __restrict__ y, int row,
    int lane, int wsub) {
  static_assert(WP == 1 || WP == 2 || WP == 4, "WP must be 1, 2 or 4");
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  const int r = lane & 3;  // (iqs/2) % 4 == (lane & 15) % 4 == lane & 3
  const uint8_t* ql_lane = L.qs + (size_t)row * L.qs_stride + lane * 8;
  const uint8_t* meta_blk =
      L.meta + (size_t)row * L.meta_stride + ib * 16;
  const uint8_t* qh_blk =
      L.qh + (size_t)row * L.qh_stride + ib * 32 + r * 4;
  float sum = 0.0f;
  for (int p = wsub; p < L.pairs; p += WP) {
    const int b = 2 * p + ib;
    if (b >= L.blocks_per_row) break;
    const block_q8_1* yb = y + (size_t)b * (QK_K / QK8_1);
    sum += vec_dot_q5_K_q8_1_soa(ql_lane + (size_t)p * 256,
                                 qh_blk + (size_t)p * 64,
                                 meta_blk + (size_t)p * 32, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  return sum;
}

__global__ void gemv_q4_K_q8_1_soa128(
    const Soa128Layout L, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int num_rows, const float* __restrict__ bias,
    const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  const uint8_t* qs_lane = L.qs + (size_t)row * L.qs_stride + lane * 8;
  const uint8_t* meta_blk =
      L.meta + (size_t)row * L.meta_stride + ib * 16;
  float sum = 0.0f;
  for (int p = 0; p < L.pairs; ++p) {
    const int b = 2 * p + ib;
    if (b >= L.blocks_per_row) break;
    sum += vec_dot_q4_K_q8_1_soa(qs_lane + (size_t)p * 256,
                                 meta_blk + (size_t)p * 32,
                                 y + (size_t)b * (QK_K / QK8_1), iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

__global__ void gemv_q5_K_q8_1_soa128(
    const Soa128Layout L, const block_q8_1* __restrict__ y,
    float* __restrict__ dst, int num_rows, const float* __restrict__ bias,
    const float* __restrict__ add) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  const int r = lane & 3;
  const uint8_t* ql_lane = L.qs + (size_t)row * L.qs_stride + lane * 8;
  const uint8_t* meta_blk =
      L.meta + (size_t)row * L.meta_stride + ib * 16;
  const uint8_t* qh_blk =
      L.qh + (size_t)row * L.qh_stride + ib * 32 + r * 4;
  float sum = 0.0f;
  for (int p = 0; p < L.pairs; ++p) {
    const int b = 2 * p + ib;
    if (b >= L.blocks_per_row) break;
    sum += vec_dot_q5_K_q8_1_soa(ql_lane + (size_t)p * 256,
                                 qh_blk + (size_t)p * 64,
                                 meta_blk + (size_t)p * 32,
                                 y + (size_t)b * (QK_K / QK8_1), iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    float v = sum;
    if (bias) v += bias[row];
    if (add) v += add[row];
    dst[row] = v;
  }
}

#define SONICBOOM_DEFINE_SOA128_WP_KERNEL(suffix)                              \
  template <int WP>                                                            \
  __global__ void gemv_##suffix##_q8_1_soa128_wp(                              \
      const Soa128Layout L, const block_q8_1* __restrict__ y,                  \
      float* __restrict__ dst, int num_rows, const float* __restrict__ bias,   \
      const float* __restrict__ add) {                                         \
    const int lane = threadIdx.x;                                              \
    const int warp = threadIdx.y;                                              \
    const int wsub = warp % WP;                                                \
    const int row = blockIdx.y * (8 / WP) + warp / WP;                         \
    __shared__ float part[8];                                                  \
    const bool valid = row < num_rows;                                         \
    float p = 0.0f;                                                            \
    if (valid)                                                                 \
      p = gemv_##suffix##_q8_1_soa128_partial_wp<WP>(L, y, row, lane, wsub);   \
    if (lane == 0) part[warp] = p;                                             \
    __syncthreads();                                                           \
    if (valid && lane == 0 && wsub == 0) {                                     \
      float v = 0.0f;                                                          \
      _Pragma("unroll") for (int i = 0; i < WP; ++i) v += part[warp + i];      \
      if (bias) v += bias[row];                                                \
      if (add) v += add[row];                                                  \
      dst[row] = v;                                                            \
    }                                                                          \
  }

SONICBOOM_DEFINE_SOA128_WP_KERNEL(q4_K)
SONICBOOM_DEFINE_SOA128_WP_KERNEL(q5_K)
#undef SONICBOOM_DEFINE_SOA128_WP_KERNEL

} // namespace sonicboom::quant::cuda::q8_1
