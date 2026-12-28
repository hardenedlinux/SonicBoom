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

#include <sonicboom/quant/quantized_matmul_cuda.h>

#include <sonicboom/compiler/CostModel.h>
#include <sonicboom/numerics.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/runtime_features.h>

#include "cuda_resident.h"

#include "../nn/cuda_scratch_epoch.h"
#include "../nn/cuda_stream.h"
#include "../nn/reduce_sum.cuh"
#include "../planner/reduce_mode.h"

#include "../planner/autotune.h"  // per-GPU tuning cache (Step 7)
#include "../planner/glue_jit.h"  // the generated MMQ1 tensor-core kernel
#include "../planner/mlir_autotune.h"  // Q1 tile-config cache (opt-in)
#include "../planner/plan_hook.h"  // BOOM_NOTE_LAUNCH (plan record; no-op when off)
#include "../planner/device_pool.h"  // owner tag on cached device weights

#include "mmvq_q8_1.cuh"
#include "mmq.cuh"
#include "mmq_upstream.h"  // imported ggml MMQ kernels (ggml_derived/mmq_upstream/)

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <sm_32_intrinsics.h>  // __vsub4
#include <sm_61_intrinsics.h>  // __dp4a

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// CUDA dequantize-on-the-fly gemv for Q3_K/Q4_K/Q5_K weights @ f32 activation.
//
// The packed weight lives in device memory (uploaded once, cached). Two kernel
// families share the file and the launcher dispatches on blocks-per-row:
//
//   _coop — cooperative iqs-slice warp-per-row: the 32 lanes cover one row's
//   super-blocks via the iqs-slice mapping (one lane = one 16/32-element slice
//   sharing a scale), so the packed-weight loads coalesce/broadcast within the
//   warp and a __shfl reduction produces the row's dot (no per-block atomicAdd).
//   This wins for large blocks-per-row (ffn_down has 40), where the alternative's
//   per-block atomic fan-in and x working set (bpr × 1 KB) spill L1.
//
//   _base — one thread per super-block with 8-way ILP accumulators. It wins for
//   small blocks-per-row (ffn_gate_up/attn_* have 8-10), where the x slice stays
//   in L1 and the atomic fan-in is only ~10-way.
//
// The dequant arithmetic in both reproduces the scalar reference in
// core/src/quant/dequant.cpp (same reconstruction formulas and block layouts).

namespace sonicboom::quant::cuda {

namespace {

// Current stream for device-resident kernels (see cuda_stream.h).
inline cudaStream_t cur_stream() { return ::sonicboom::cuda::boom_current_stream(); }

// --- device helpers (mirror core/src/quant/dequant.cpp) --------------------

__device__ inline uint16_t ld_u16(const uint8_t* p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

__device__ inline uint32_t ld_u32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

// IEEE 754 binary16 -> binary32 (identical to ggml's GGML_FP16_TO_FP32).
__device__ inline float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = uint32_t(h >> 10) & 0x1Fu;
  uint32_t mant = uint32_t(h) & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  return __uint_as_float(bits);
}

// Unpack the j-th 6-bit (scale, min) pair from a q4_K/q5_K scales block.
__device__ inline void get_scale_min_k4(int j, const uint8_t* scales, uint8_t& d,
                                        uint8_t& m) {
  if (j < 4) {
    d = scales[j] & 63;
    m = scales[j + 4] & 63;
  } else {
    d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
  }
}

__device__ inline float dequant_q6_K_value(const uint8_t* blk, int l) {
  const int n = l >> 7;
  const int r = l & 127;
  const int group = r >> 5;
  const int lane = r & 31;
  const int qlo = (n << 6) + ((group & 1) ? 32 : 0) + lane;
  const uint8_t qbyte = blk[qlo];
  const int low = group < 2;
  const int q = (low ? int(qbyte & 0x0F) : int(qbyte >> 4)) |
                (((blk[128 + (n << 5) + lane] >> (2 * group)) & 3) << 4);
  const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
  const float d = half_to_float(ld_u16(blk + 208));
  return d * scales[n * 8 + group * 2 + (lane >> 4)] * (q - 32);
}

// Legacy 32-element blocks (Stage 2 / Qwen2). Q5_0 is 22 bytes
// {fp16 d; uint8 qh[4]; uint8 qs[16]}; Q8_0 is 34 bytes {fp16 d; int8 qs[32]}.
// Q5_0 element j is ((nibble) | (5th bit << 4)) - 16, where the low nibbles of
// qs carry elements 0..15, the high nibbles carry 16..31, and bit j of the
// little-endian qh word is the 5th bit of element j. This is the same
// arithmetic as dequantize_q5_0/q8_0 in legacy_quants_q5_0_q8_0.h.
__device__ inline float dequant_q5_0_value(const uint8_t* blk, int l) {
  const uint32_t xh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8) |
                      (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
  const int nib = l < 16 ? (blk[6 + l] & 0x0F) : (blk[6 + l - 16] >> 4);
  const int q = nib | (int((xh >> l) & 1u) << 4);
  return half_to_float(ld_u16(blk)) * float(q - 16);
}

__device__ inline float dequant_q8_0_value(const uint8_t* blk, int l) {
  return half_to_float(ld_u16(blk)) *
         float(reinterpret_cast<const int8_t*>(blk + 2)[l]);
}

// Q4_0 is 18 bytes {fp16 d; uint8 qs[16]}: low nibble qs[j] is element j
// (0..15), high nibble is element j+16, offset by -8.
__device__ inline float dequant_q4_0_value(const uint8_t* blk, int l) {
  const int byte = blk[2 + (l & 15)];
  const int nib = (l < 16) ? (byte & 0x0F) : (byte >> 4);
  return half_to_float(ld_u16(blk)) * float(nib - 8);
}

// IQ4_NL is 18 bytes {fp16 d; uint8 qs[16]}: low nibble qs[j] is element j
// (0..15), high nibble element j+16, each indexing the non-linear table.
__device__ inline float dequant_iq4_nl_value(const uint8_t* blk, int l) {
  const int byte = blk[2 + (l & 15)];
  const int nib = (l < 16) ? (byte & 0x0F) : (byte >> 4);
  return half_to_float(ld_u16(blk)) * float(ggml_derived::kvalues_iq4nl[nib]);
}

// IQ block element dequantizers, the scalar reference arithmetic of
// core/src/quant/ggml_derived/iq_quants.h. Layouts:
//   iq2_s   82 B: d@0, qs[64]@2 (32 grid + 32 sign bytes), qh[8]@66,
//                 scales[8]@74
//   iq3_xxs 98 B: d@0, qs[96]@2 (64 grid bytes + 32 scale/sign bytes)
//   iq3_s  110 B: d@0, qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106
__device__ inline float dequant_iq2_s_value(const uint8_t* blk, int l) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* scales = blk + 74;
  const int ib32 = l >> 5;
  const int r = l & 31;
  const int l4 = r >> 3;
  const int e = r & 7;
  const float db = (l4 < 2) ? d * (0.5f + float(scales[ib32] & 0x0F)) * 0.25f
                            : d * (0.5f + float(scales[ib32] >> 4)) * 0.25f;
  const uint8_t qb = qs[4 * ib32 + l4];
  const uint64_t g = ggml_derived::iq2s_grid[qb | ((qh[ib32] << (8 - 2 * l4)) & 0x300)];
  const uint8_t sb = qs[32 + 4 * ib32 + l4];
  const float gv = float((g >> (8 * e)) & 0xffull);
  return db * gv * ((sb & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
}

__device__ inline float dequant_iq3_xxs_value(const uint8_t* blk, int l) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* sas = qs + 64;
  const int ib32 = l >> 5;
  const int r = l & 31;
  const int l4 = r >> 3;
  const int e = r & 7;
  const uint32_t aux32 = ld_u32(sas + 4 * ib32);
  const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
  const uint8_t signs = ggml_derived::ksigns_iq2xs[(aux32 >> (7 * l4)) & 127];
  const uint8_t qb = qs[8 * ib32 + 2 * l4 + (e < 4 ? 0 : 1)];
  const uint32_t g = ggml_derived::iq3xxs_grid[qb];
  const float gv = float((g >> (8 * (e & 3))) & 0xffu);
  return db * gv * ((signs & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
}

__device__ inline float dequant_iq3_s_value(const uint8_t* blk, int l) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* signs = blk + 74;
  const uint8_t* scales = blk + 106;
  const int c = l >> 6;
  const int h = (l >> 5) & 1;
  const int l4 = (l >> 3) & 3;
  const int e = l & 7;
  const float db = (h == 0) ? d * float(1 + 2 * (scales[c] & 0x0F))
                            : d * float(1 + 2 * (scales[c] >> 4));
  const uint8_t qb = qs[16 * c + 8 * h + 2 * l4 + (e < 4 ? 0 : 1)];
  const uint8_t qhv = qh[2 * c + h];
  const int gidx = qb | (int(e < 4 ? ((qhv << (8 - 2 * l4)) & 256)
                                   : ((qhv << (7 - 2 * l4)) & 256)));
  const uint32_t g = ggml_derived::iq3s_grid[gidx];
  const float gv = float((g >> (8 * (e & 3))) & 0xffu);
  const uint8_t sb = signs[8 * c + 4 * h + l4];
  return db * gv * ((sb & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
}

// Unpack the q3_K 12-byte scales block into 16 int8 values.
__device__ inline void unpack_q3_K_scales(const uint8_t* src, int8_t* scales) {
  const uint32_t a0 = ld_u32(src + 0);
  const uint32_t a1 = ld_u32(src + 4);
  const uint32_t tmp = ld_u32(src + 8);
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;
  uint32_t b[4];
  b[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
  b[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
  b[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
  b[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
  memcpy(scales, b, 16);
}

// f32 -> fp16 -> f32 round-trip (matches nn::cuda's half_roundtrip in
// cuda_elementwise.cu; duplicated here because the fused gelu quantize kernel
// lives in this translation unit).
__device__ inline float half_roundtrip(float v) {
  return __half2float(__float2half_rn(v));
}

// ggml's ggml_gelu_f32 (mirrors nn::cuda::gelu_tanh_f32, same constants and
// operation order, so the fused kernel is bit-identical to gelu_fp16_dev).
__device__ inline float gelu_tanh_f32(float x) {
  constexpr float sqrt_2_over_pi = 0.79788456080286535587989211986876f;
  constexpr float gelu_coef_a = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * x * (1.0f + gelu_coef_a * x * x)));
}

// nn::gelu_fp16's clamping + fp16 round-trip, mirroring gelu_fp16_kernel in
// cuda_elementwise.cu (v clamped to [-10,10], fp16-rounded before and after the
// tanh gelu).
__device__ inline float gelu_fp16(float v) {
  if (v <= -10.0f) return 0.0f;
  if (v >= 10.0f) return v;
  return half_roundtrip(gelu_tanh_f32(half_roundtrip(v)));
}

// --- gemv kernels: cooperative (large) + one-thread-per-block (small) -------
//
// Two kernel families:
//
//   _coop — cooperative iqs-slice warp-per-row. Each warp computes one row; the
//   32 lanes cover the row's super-blocks via the iqs-slice mapping (llama.cpp's
//   vec_dot_*_K_q8_K layout), so the packed-weight loads coalesce/broadcast
//   within the warp instead of striding 110/144/176 bytes apart. This removes
//   the L1 sector waste (ncu: L1/TEX ~92-95%, lg_throttle) that limits the
//   one-thread-per-superblock layout, a ~1.6x win on the large FFN shapes.
//
//   _base — one thread per super-block with 8-way ILP accumulators. Fewer total
//   threads but each carries 8 independent FMA chains, which hides the block-load
//   latency for the small attention shapes (few blocks -> few warps, where the
//   _coop warp-per-row layout under-utilizes the GPU).
//
// matvec_f32 / matvec_f32_dev dispatch on total block count (see below).

__global__ void gemv_q3_K_base(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_blocks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_blocks) return;
  const int row = i / blocks_per_row;
  const int b = i % blocks_per_row;
  const uint8_t* blk = w + (size_t)i * 110;
  const uint8_t* hm = blk;
  const uint8_t* q3 = blk + 32;
  const float d = half_to_float(ld_u16(blk + 108));
  int8_t scales[16];
  unpack_q3_K_scales(blk + 96, scales);
  const float* xb = x + (size_t)b * 256;

  float acc[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
  int is = 0;
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const float* xn = xb + n * 128;
    int shift = 0;
    uint8_t m = uint8_t(1u << (n * 4));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* xq = xn + j * 32;
      const float dl = d * float(scales[is] - 32);
      const float dl2 = d * float(scales[is + 1] - 32);
      is += 2;
      const int a = n * 4 + j;
      #pragma unroll
      for (int l = 0; l < 16; ++l) {
        acc[a] += dl * float(int((q3[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)) * xq[l];
        acc[a] += dl2 * float(int((q3[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4)) * xq[16 + l];
      }
      shift += 2;
      m <<= 1;
    }
    q3 += 32;
  }
  float s = acc[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += acc[k];
  atomicAdd(&y[row], s);
}

__global__ void gemv_q4_K_base(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_blocks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_blocks) return;
  const int row = i / blocks_per_row;
  const int b = i % blocks_per_row;
  const uint8_t* blk = w + (size_t)i * 144;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* q = blk + 16;
  const float* xb = x + (size_t)b * 256;

  float acc[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) acc[k] = 0.0f;
  int is = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint8_t sc0, mi0, sc1, mi1;
    get_scale_min_k4(is, scales, sc0, mi0);
    get_scale_min_k4(is + 1, scales, sc1, mi1);
    const float d1 = d * float(sc0);
    const float m1 = dmin * float(mi0);
    const float d2 = d * float(sc1);
    const float m2 = dmin * float(mi1);
    const float* xq = xb + j * 64;
    #pragma unroll
    for (int l = 0; l < 32; ++l)
      acc[j] += (d1 * float(q[l] & 0xF) - m1) * xq[l];
    #pragma unroll
    for (int l = 0; l < 32; ++l)
      acc[j] += (d2 * float(q[l] >> 4) - m2) * xq[32 + l];
    q += 32;
    is += 2;
  }
  float s = acc[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += acc[k];
  atomicAdd(&y[row], s);
}

__global__ void gemv_q5_K_base(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_blocks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_blocks) return;
  const int row = i / blocks_per_row;
  const int b = i % blocks_per_row;
  const uint8_t* blk = w + (size_t)i * 176;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* ql = blk + 48;
  const float* xb = x + (size_t)b * 256;

  float acc[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) acc[k] = 0.0f;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint8_t sc0, mi0, sc1, mi1;
    get_scale_min_k4(is, scales, sc0, mi0);
    get_scale_min_k4(is + 1, scales, sc1, mi1);
    const float d1 = d * float(sc0);
    const float m1 = dmin * float(mi0);
    const float d2 = d * float(sc1);
    const float m2 = dmin * float(mi1);
    const float* xq = xb + j * 64;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
      const int v = int(ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
      acc[j] += (d1 * float(v) - m1) * xq[l];
    }
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
      const int v = int(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
      acc[j] += (d2 * float(v) - m2) * xq[32 + l];
    }
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
  float s = acc[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += acc[k];
  atomicAdd(&y[row], s);
}

__global__ void gemv_q6_K_base(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_blocks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_blocks) return;
  const int row = i / blocks_per_row;
  const int b = i % blocks_per_row;
  const uint8_t* blk = w + (size_t)i * 210;
  const float* xb = x + (size_t)b * 256;
  float sum = 0.0f;
  for (int l = 0; l < 256; ++l) sum += dequant_q6_K_value(blk, l) * xb[l];
  atomicAdd(&y[row], sum);
}

__global__ void gemv_q3_K_coop(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_rows) {
  const int lane = threadIdx.x;   // 0..31
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;    // warp-uniform: all 32 lanes share one row

  const int iqs = lane & 15;      // slice 0..15 within the block
  const int ib = lane >> 4;       // which of the 2 blocks this lane covers (0/1)

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 110;
    const uint8_t* hm = blk;
    const uint8_t* qs = blk + 32;
    const float d = half_to_float(ld_u16(blk + 108));
    int8_t scales[16];
    unpack_q3_K_scales(blk + 96, scales);

    // Slice iqs = 16 elements sharing scale scales[iqs]. The 16 packed q bytes
    // are contiguous; slices iqs & ~1 differ only in the 2-bit shift, so the same
    // bytes are fetched 4-ways across the warp (and the hm bytes 8-ways).
    const float dl = d * float(scales[iqs] - 32);
    const int qsh = ((iqs >> 1) & 3) << 1;
    const int hmm = 1 << (((iqs >> 3) << 2) | ((iqs >> 1) & 3));
    const uint8_t* qq = qs + ((iqs >> 3) << 5) + ((iqs & 1) << 4);
    const uint8_t* hh = hm + ((iqs & 1) << 4);
    const float* xx = x + (size_t)b * 256 + (iqs << 4);

    #pragma unroll
    for (int k = 0; k < 16; k += 4) {
      a0 += dl * float(int((qq[k + 0] >> qsh) & 3) - ((hh[k + 0] & hmm) ? 0 : 4)) * xx[k + 0];
      a1 += dl * float(int((qq[k + 1] >> qsh) & 3) - ((hh[k + 1] & hmm) ? 0 : 4)) * xx[k + 1];
      a2 += dl * float(int((qq[k + 2] >> qsh) & 3) - ((hh[k + 2] & hmm) ? 0 : 4)) * xx[k + 2];
      a3 += dl * float(int((qq[k + 3] >> qsh) & 3) - ((hh[k + 3] & hmm) ? 0 : 4)) * xx[k + 3];
    }
  }

  float sum = (a0 + a1) + (a2 + a3);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) y[row] = sum;
}

__global__ void gemv_q4_K_coop(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;

  const int iqs = lane & 7;       // slice 0..7 (32 elements, one scale/min pair)
  const int ib = lane >> 3;       // 0..3 (4 blocks per warp)

  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 4) {
    const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 144;
    const float d = half_to_float(ld_u16(blk + 0));
    const float dmin = half_to_float(ld_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;

    uint8_t sc, mi;
    get_scale_min_k4(iqs, scales, sc, mi);
    const float dl = d * float(sc);
    const float m = dmin * float(mi);
    const int nib = iqs & 1;
    const uint8_t* qq = q + (iqs >> 1) * 32;
    const float* xx = x + (size_t)b * 256 + (iqs << 5);

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      const uint8_t byte = qq[k];
      const int v = nib ? int(byte >> 4) : int(byte & 0xF);
      acc += (dl * float(v) - m) * xx[k];
    }
    sum += acc;
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) y[row] = sum;
}

__global__ void gemv_q5_K_coop(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;

  const int iqs = lane & 7;       // slice 0..7 (32 elements, one scale/min pair)
  const int ib = lane >> 3;       // 0..3 (4 blocks per warp)

  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 4) {
    const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 176;
    const float d = half_to_float(ld_u16(blk + 0));
    const float dmin = half_to_float(ld_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 48;

    uint8_t sc, mi;
    get_scale_min_k4(iqs, scales, sc, mi);
    const float dl = d * float(sc);
    const float m = dmin * float(mi);
    const int nib = iqs & 1;
    const int qhbit = iqs;
    const uint8_t* qlp = ql + (iqs >> 1) * 32;
    const float* xx = x + (size_t)b * 256 + (iqs << 5);

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      const uint8_t byte = qlp[k];
      const int lo = nib ? int(byte >> 4) : int(byte & 0xF);
      const int v = lo + (((qh[k] >> qhbit) & 1) ? 16 : 0);
      acc += (dl * float(v) - m) * xx[k];
    }
    sum += acc;
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) y[row] = sum;
}


__global__ void gemv_q6_K_coop(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int blocks_per_row, int num_rows) {
  const int lane = threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= num_rows) return;
  const int slice = lane & 15;
  const int first_block = lane >> 4;
  float sum = 0.0f;
  for (int b = first_block; b < blocks_per_row; b += 2) {
    const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 210;
    const float* xb = x + (size_t)b * 256 + slice * 16;
    #pragma unroll
    for (int k = 0; k < 16; ++k)
      sum += dequant_q6_K_value(blk, slice * 16 + k) * xb[k];
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) y[row] = sum;
}

// IQ fp32 gemv kernels (the exact-dequant differential path, used when the
// q8_1 dispatch is disabled). Element arithmetic is dequant_iq*_value.
#define SONICBOOM_DEFINE_IQ_FP32(suffix, blkbytes, value_fn)                    \
  __global__ void gemv_##suffix##_base(const uint8_t* __restrict__ w,           \
                                       const float* __restrict__ x,             \
                                       float* __restrict__ y,                   \
                                       int blocks_per_row, int num_blocks) {    \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                        \
    if (i >= num_blocks) return;                                                \
    const int row = i / blocks_per_row;                                         \
    const int b = i % blocks_per_row;                                           \
    const uint8_t* blk = w + (size_t)i * blkbytes;                              \
    const float* xb = x + (size_t)b * 256;                                      \
    float sum = 0.0f;                                                           \
    for (int l = 0; l < 256; ++l) sum += value_fn(blk, l) * xb[l];              \
    atomicAdd(&y[row], sum);                                                    \
  }                                                                             \
  __global__ void gemv_##suffix##_coop(const uint8_t* __restrict__ w,           \
                                       const float* __restrict__ x,             \
                                       float* __restrict__ y,                   \
                                       int blocks_per_row, int num_rows) {      \
    const int lane = threadIdx.x;                                               \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                      \
    if (row >= num_rows) return;                                                \
    const int slice = lane & 15;                                                \
    const int first_block = lane >> 4;                                          \
    float sum = 0.0f;                                                           \
    for (int b = first_block; b < blocks_per_row; b += 2) {                     \
      const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * blkbytes;   \
      const float* xb = x + (size_t)b * 256 + slice * 16;                       \
      _Pragma("unroll") for (int k = 0; k < 16; ++k)                            \
          sum += value_fn(blk, slice * 16 + k) * xb[k];                         \
    }                                                                           \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                          \
        sum += __shfl_down_sync(0xffffffffu, sum, o);                           \
    if (lane == 0) y[row] = sum;                                                \
  }

SONICBOOM_DEFINE_IQ_FP32(iq3_xxs, 98, dequant_iq3_xxs_value)
SONICBOOM_DEFINE_IQ_FP32(iq3_s, 110, dequant_iq3_s_value)
SONICBOOM_DEFINE_IQ_FP32(iq2_s, 82, dequant_iq2_s_value)
#undef SONICBOOM_DEFINE_IQ_FP32

// --- device weight cache + scratch -----------------------------------------

struct DeviceWeight {
  void* ptr = nullptr;
  size_t bytes = 0;
  uint64_t owner = 0;  // model that first uploaded it (see device_pool.h)
};

struct CacheKey {
  const void* host;
  size_t bytes;
  bool operator==(const CacheKey& o) const { return host == o.host && bytes == o.bytes; }
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const noexcept {
    return std::hash<const void*>{}(k.host) ^ (std::hash<size_t>{}(k.bytes) * 0x9e3779b97f4a7c15ull);
  }
};

std::unordered_map<CacheKey, DeviceWeight, CacheKeyHash> g_cache;
// Device copies repacked into the 128B-aligned warp-interleaved SoA layout
// (Q4_K/Q5_K decode gemv). A null ptr records a refused upload (VRAM headroom
// gate or allocation failure) so the gate is not re-queried per call.
struct Soa128Entry {
  void* ptr = nullptr;
  size_t bytes = 0;
  uint64_t owner = 0;
};
std::unordered_map<CacheKey, Soa128Entry, CacheKeyHash> g_soa_cache;
std::mutex g_cache_mutex;

void* g_dx = nullptr;
size_t g_dx_bytes = 0;
void* g_dy = nullptr;
size_t g_dy_bytes = 0;
void* g_q8 = nullptr;
size_t g_q8_bytes = 0;
void* g_row = nullptr;
size_t g_row_bytes = 0;
void* g_gather = nullptr;
size_t g_gather_bytes = 0;
void* g_gather_out = nullptr;
size_t g_gather_out_bytes = 0;
void* g_tokens = nullptr;
size_t g_tokens_bytes = 0;
// fp16 dequant scratch for the cuBLAS batched matmul (C.1): the dequantized
// weight (row-major [rows, cols]) and the fp16 activation ([n, cols],
// position-major). Reused across layers, sized to the largest weight/activation
// seen.
void* g_wf16 = nullptr;
size_t g_wf16_bytes = 0;
void* g_xf16 = nullptr;
size_t g_xf16_bytes = 0;
// Fixed-width block staging for the standard-profile fp16 matmul (see
// kCublasF16BlockWidth): the zero-padded [128, cols] fp16 tail activation and
// its [128, rows] fp32 result. Reused across layers.
void* g_xf16_tail = nullptr;
size_t g_xf16_tail_bytes = 0;
void* g_ytail = nullptr;
size_t g_ytail_bytes = 0;
// MMQ int8 tensor-core scratch (C.2): the block_q8_1_mmq quantized activation
// [K/128][n] (+ J_max tail over-read). Reused across layers.
void* g_mmq_q8 = nullptr;
size_t g_mmq_q8_bytes = 0;
// Fused rms_norm+quantize (C.4): one float per token, the per-row `inv` factor
// produced by phase A and consumed by phase B of
// rms_norm_quantize_mmq_q8_1_dev. Reused across layers.
void* g_rms_inv = nullptr;
size_t g_rms_inv_bytes = 0;

// Scratch a growth replaced while a capture was live. It cannot be freed then
// (the recorded graph may keep launching against its pointer) and must not be
// dropped either: dropping the pointer leaks the block until the process exits.
// It is parked here and freed by clear_scratch() once no capture is live.
std::vector<std::pair<void*, size_t>> g_retired_scratch;

// Process-wide cuBLAS handle + stream-capture workspace (C.1). The handle is
// created lazily and the workspace is set so cublasGemmEx is stream-capturable
// into the prefill CUDA Graph (B.1). Both live with the process's models: the
// handle and workspace are destroyed by clear_cache() when the last model goes.
std::mutex g_cublas_mutex;
cublasHandle_t g_cublas_handle = nullptr;
void* g_cublas_workspace = nullptr;
constexpr size_t kCublasWorkspaceBytes = 16 * 1024 * 1024;  // ample for fp16 GEMM

// Zero-copy per_layer_token_embd gather (Phase 3.2 B3): the packed tensor is
// pinned + mapped in place (cudaHostRegisterMapped) once, so the gather kernel
// reads the token's row straight out of host memory over PCIe — the per-token
// sync H2D disappears entirely. Single slot: only per_layer_token_embd uses
// this path (token_embd is already device-resident via upload_weight, B2).
struct MappedEmbedding {
  void* dev = nullptr;         // device-visible pointer (cudaHostGetDevicePointer)
  const void* host = nullptr;  // the registered host pointer (== W.data().data())
  size_t bytes = 0;
  uint64_t owner = 0;          // model whose host buffer is pinned
};
MappedEmbedding g_ple_mapped;

// The device pointer of `W`'s packed bytes pinned + mapped in place (one table
// at a time), or nullptr. Registering is not a capturable call, so a caller
// that can run inside a capture relies on pin_mapped_weight having prepared
// the mapping first; a later call with the same table is only a lookup.
const void* mapped_table_dev(const QuantizedTensor& W) {
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  const void* src = W.data().data();
  const size_t bytes = W.byte_size();
  if (g_ple_mapped.host != src || g_ple_mapped.bytes != bytes) {
    if (g_ple_mapped.host)
      cudaHostUnregister(const_cast<void*>(g_ple_mapped.host));
    g_ple_mapped = {};
    void* h = const_cast<void*>(src);
    if (cudaHostRegister(h, bytes, cudaHostRegisterMapped) != cudaSuccess) {
      // Clear the sticky error so an unrelated later cudaGetLastError() (or a
      // kernel launch that checks it) does not report this refusal.
      (void)cudaGetLastError();
      return nullptr;
    }
    void* dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, h, 0) != cudaSuccess) {
      cudaHostUnregister(h);
      (void)cudaGetLastError();
      return nullptr;
    }
    g_ple_mapped = {dev, src, bytes, planner::device::current_owner()};
  }
  return g_ple_mapped.dev;
}

bool g_available_checked = false;
bool g_available = false;

// Grow a device scratch buffer to at least `need` bytes, returning the pointer
// (or nullptr on allocation failure). Reuses the existing buffer when big enough.
void* grow_scratch(void*& buf, size_t& have, size_t need) {
  if (have >= need) return buf;
  const size_t old_have = have;
  void* old = buf;
  sonicboom::cuda::scratch_epoch_bump();
  // A live CUDA graph may have baked this pointer in: retain it rather than
  // freeing memory the graph still launches against (see cuda_scratch_epoch.h).
  if (old && sonicboom::cuda::scratch_may_free()) {
    cudaFree(old);
    old = nullptr;
  }
  buf = nullptr;
  have = 0;
  if (cudaMalloc(&buf, need) != cudaSuccess) {
    std::fprintf(stderr, "[cuda-alloc] scratch %zu bytes failed: %s\n", need,
                 cudaGetErrorString(cudaGetLastError()));
    // Keep the retained buffer usable when the growth failed.
    buf = old;
    have = old ? old_have : 0;
    return nullptr;
  }
  // The growth succeeded, so the old buffer is no longer reachable through the
  // static. Park it for clear_scratch(); when freeing was allowed above it is
  // already gone.
  if (old) g_retired_scratch.emplace_back(old, old_have);
  have = need;
  return buf;
}

// The mmq kernels read whole 256-value K-iterations, so a row whose K is not a
// multiple of 256 over-reads up to 4 legacy blocks (4*34 = 136 bytes) past its
// last block. Those values enter the tail iteration's A tile, so they must be
// finite: that iteration's activation scale is 0, but (C.x * dA) * 0 is still
// NaN when dA is. An over-read into the next row is finite by construction; the
// last row needs this zeroed tail pad (ggml pads weight rows the same way).
constexpr size_t kWeightTailPad = kMmqWeightTailPad;

// Upload W's packed bytes to the device, caching by (data pointer, byte size)
// so repeated calls with the same weight reuse the device copy.
const void* upload_weight(const QuantizedTensor& W) {
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  const void* host = W.data().data();
  const size_t bytes = W.byte_size();
  CacheKey key{host, bytes};
  auto it = g_cache.find(key);
  if (it != g_cache.end()) return it->second.ptr;

  void* dptr = nullptr;
  if (cudaMalloc(&dptr, bytes + kWeightTailPad) != cudaSuccess) {
    std::fprintf(stderr, "[cuda-alloc] weight %zu bytes failed: %s\n",
                 bytes + kWeightTailPad,
                 cudaGetErrorString(cudaGetLastError()));
    return nullptr;
  }
  if (cudaMemset(static_cast<char*>(dptr) + bytes, 0, kWeightTailPad) !=
          cudaSuccess ||
      !planner::device::upload(host, reinterpret_cast<uint64_t>(dptr), bytes)) {
    cudaFree(dptr);
    return nullptr;
  }
  g_cache.emplace(key, DeviceWeight{dptr, bytes, planner::device::current_owner()});
  planner::device::note_external("weights", bytes + kWeightTailPad, true);
  return dptr;
}

// Upload a raw host byte range to the device, cached by (pointer, byte size) via
// the same cache as upload_weight. Used for the f32 norm weights of the fused
// rms_norm+quantize kernel (T3), which are plain f32 vectors, not packed K-quant
// tensors.
const void* upload_bytes(const void* host, size_t bytes) {
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  CacheKey key{host, bytes};
  auto it = g_cache.find(key);
  if (it != g_cache.end()) return it->second.ptr;

  void* dptr = nullptr;
  if (cudaMalloc(&dptr, bytes) != cudaSuccess) {
    std::fprintf(stderr, "[cuda-alloc] bytes %zu failed: %s\n", bytes,
                 cudaGetErrorString(cudaGetLastError()));
    return nullptr;
  }
  if (!planner::device::upload(host, reinterpret_cast<uint64_t>(dptr), bytes)) {
    cudaFree(dptr);
    return nullptr;
  }
  g_cache.emplace(key, DeviceWeight{dptr, bytes, planner::device::current_owner()});
  planner::device::note_external("weights", bytes, true);
  return dptr;
}

// --- 128-byte-aligned SoA weight repack (Q4_K / Q5_K) -----------------------
//
// See mmvq_q8_1.cuh's Soa128Layout for the layout. The persistent GGUF bytes are
// never changed; this builds a second device copy on first decode use. The
// copy replaces the plain upload for that weight (so the VRAM cost is only the
// small plane-alignment padding, a few percent), and it is gated on driver
// headroom: on a tight device (model streaming in an 8 GB card) a weight that
// cannot bring its copy plus a 1 GiB working reserve is left in the packed AoS
// path. SONICBOOM_SOA128=0 disables, =1 forces (A/B and tests), unset/auto runs
// the headroom gate.
namespace {

constexpr uint64_t kSoa128ReserveBytes = 1ull << 30;

enum class Soa128Mode { Auto, Off, On };

Soa128Mode soa128_mode() {
  const char* e = std::getenv("SONICBOOM_SOA128");
  if (!e) return Soa128Mode::Auto;
  const std::string_view v(e);
  if (v == "0") return Soa128Mode::Off;
  if (v == "1") return Soa128Mode::On;
  return Soa128Mode::Auto;
}

uint64_t soa128_align128(uint64_t v) { return (v + 127) & ~uint64_t(127); }

struct Soa128Plan {
  int pairs = 0;
  int blocks_per_row = 0;
  int qs_stride = 0;
  int meta_stride = 0;
  int qh_stride = 0;
  uint64_t meta_off = 0;
  uint64_t qh_off = 0;
  uint64_t total = 0;
};

bool soa128_plan_for(const QuantizedTensor& W, Soa128Plan* p) {
  if (W.type() != QuantType::Q4_K && W.type() != QuantType::Q5_K) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t rows = W.dims()[1];
  const uint64_t cols = W.dims()[0];
  if (rows == 0 || cols == 0 || cols % 256 != 0) return false;
  const uint64_t blocks = cols / 256;
  const uint64_t pairs = (blocks + 1) / 2;
  const uint64_t qs_stride = 256 * pairs;
  const uint64_t meta_stride = soa128_align128(32 * pairs);
  const uint64_t qh_stride =
      W.type() == QuantType::Q5_K ? soa128_align128(64 * pairs) : 0;
  if (rows > uint64_t(INT32_MAX) || qs_stride > uint64_t(INT32_MAX) ||
      meta_stride > uint64_t(INT32_MAX) || qh_stride > uint64_t(INT32_MAX))
    return false;
  // Bounded model sizes: no overflow at these factors, but check anyway.
  if (rows > (uint64_t(1) << 32) || pairs > (uint64_t(1) << 24)) return false;
  const uint64_t qs_total = rows * qs_stride;
  const uint64_t meta_total = rows * meta_stride;
  const uint64_t qh_total = rows * qh_stride;
  p->pairs = int(pairs);
  p->blocks_per_row = int(blocks);
  p->qs_stride = int(qs_stride);
  p->meta_stride = int(meta_stride);
  p->qh_stride = int(qh_stride);
  p->meta_off = qs_total;
  p->qh_off = qs_total + meta_total;
  p->total = qs_total + meta_total + qh_total;
  return p->total > 0;
}

void soa128_repack(const QuantizedTensor& W, const Soa128Plan& p,
                   std::vector<uint8_t>* out) {
  const bool q5 = W.type() == QuantType::Q5_K;
  const size_t blk_bytes = q5 ? 176 : 144;
  const size_t qs_src = q5 ? 48 : 16;
  const uint64_t rows = W.dims()[1];
  const uint64_t blocks = W.dims()[0] / 256;
  const uint8_t* src = reinterpret_cast<const uint8_t*>(W.data().data());
  out->assign(size_t(p.total), 0);
  uint8_t* base = out->data();
  for (uint64_t r = 0; r < rows; ++r) {
    uint8_t* dst_qs = base + r * uint64_t(p.qs_stride);
    uint8_t* dst_meta = base + p.meta_off + r * uint64_t(p.meta_stride);
    uint8_t* dst_qh =
        q5 ? base + p.qh_off + r * uint64_t(p.qh_stride) : nullptr;
    for (uint64_t b = 0; b < blocks; ++b) {
      const uint8_t* sb = src + (r * blocks + b) * blk_bytes;
      const size_t pair = size_t(b >> 1);
      const size_t ib = size_t(b & 1);
      // d, dmin, scales[12] verbatim.
      std::memcpy(dst_meta + pair * 32 + ib * 16, sb, 16);
      // Warp-interleaved qs: each lane of the block's half warp holds the two
      // ints the reference vec_dot loads (qs + 32*g + 4*r and +16 bytes) as one
      // contiguous 8-byte slot.
      for (int t = 0; t < 16; ++t) {
        const int g = t >> 2;
        const int rr = t & 3;
        const int lane = int(ib) * 16 + t;
        uint8_t* dq = dst_qs + pair * 256 + size_t(lane) * 8;
        std::memcpy(dq, sb + qs_src + 32 * g + 4 * rr, 4);
        std::memcpy(dq + 4, sb + qs_src + 32 * g + 16 + 4 * rr, 4);
      }
      if (q5) std::memcpy(dst_qh + pair * 64 + ib * 32, sb + 16, 32);
    }
  }
}

void soa128_fill_layout(const Soa128Plan& p, const void* dptr,
                        q8_1::Soa128Layout* L) {
  const uint8_t* base = static_cast<const uint8_t*>(dptr);
  L->qs = base;
  L->meta = base + p.meta_off;
  L->qh = p.qh_stride ? base + p.qh_off : nullptr;
  L->pairs = p.pairs;
  L->blocks_per_row = p.blocks_per_row;
  L->qs_stride = p.qs_stride;
  L->meta_stride = p.meta_stride;
  L->qh_stride = p.qh_stride;
}

}  // namespace
}  // namespace

// Build (or look up) the SoA128 device copy of W. Returns null when W is not a
// repackable format, the mode is off, the headroom gate refuses, or allocation
// fails (the caller then uses the packed AoS path).
const void* upload_weight_soa128(const QuantizedTensor& W,
                                 q8_1::Soa128Layout* layout) {
  const Soa128Mode mode = soa128_mode();
  if (mode == Soa128Mode::Off) return nullptr;
  Soa128Plan plan;
  if (!soa128_plan_for(W, &plan)) return nullptr;
  const CacheKey key{W.data().data(), W.byte_size()};
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  auto it = g_soa_cache.find(key);
  if (it != g_soa_cache.end()) {
    if (it->second.ptr) {
      soa128_fill_layout(plan, it->second.ptr, layout);
      return it->second.ptr;
    }
    if (mode != Soa128Mode::On) return nullptr;
    g_soa_cache.erase(it);  // forced mode retries an earlier refused upload
  }
  if (mode == Soa128Mode::Auto) {
    uint64_t avail = 0;
    if (!planner::device::free_bytes(&avail) ||
        avail < plan.total + kSoa128ReserveBytes) {
      g_soa_cache.emplace(key, Soa128Entry{});
      return nullptr;
    }
  }
  std::vector<uint8_t> repacked;
  soa128_repack(W, plan, &repacked);
  void* dptr = nullptr;
  if (cudaMalloc(&dptr, size_t(plan.total)) != cudaSuccess) {
    g_soa_cache.emplace(key, Soa128Entry{});
    return nullptr;
  }
  if (!planner::device::upload(repacked.data(), uint64_t(dptr),
                               plan.total)) {
    cudaFree(dptr);
    g_soa_cache.emplace(key, Soa128Entry{});
    return nullptr;
  }
  g_soa_cache.emplace(key,
                      Soa128Entry{dptr, size_t(plan.total),
                                  planner::device::current_owner()});
  planner::device::note_external("weights", plan.total, true);
  soa128_fill_layout(plan, dptr, layout);
  return dptr;
}

bool soa128_weight_active(const QuantizedTensor& W) {
  if (!W.valid()) return false;
  const CacheKey key{W.data().data(), W.byte_size()};
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  auto it = g_soa_cache.find(key);
  return it != g_soa_cache.end() && it->second.ptr != nullptr;
}

namespace {

// --- MMQ1 tensor-core q8_1 weight copy --------------------------------------
//
// The generated int8 tensor-core kernel takes an int8 weight with one f32 scale
// per 32 values, so the packed K-quant weight is converted once: dequantized
// row by row (quant::dequantize_row_f32, the same reference every other
// consumer reproduces), then each 32-value group is quantized to [-127, 127]
// with scale amax/127. The copy is int8 [rows][cols] followed by f32 scales
// [rows][cols/32], uploaded once and cached by (data pointer, byte size).
//
// The conversion is the pass's budgeted cost (SONICBOOM_MMQ_TC_MAX_MB): it runs
// on first dispatch, which — for a captured prefill segment — is the uncaptured
// warm-up run, so no allocation happens inside CUDA Graph capture.
struct TcWeight {
  void* q = nullptr;  // int8 [rows][cols]
  void* s = nullptr;  // f32 [rows][cols/32]
  size_t bytes = 0;
  uint64_t owner = 0;
};

std::unordered_map<CacheKey, TcWeight, CacheKeyHash> g_tc_cache;

TcWeight upload_tc_weight(const QuantizedTensor& W, int rows, int cols) {
  if (rows <= 0 || cols <= 0 || cols % 32 != 0) return {};
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  CacheKey key{W.data().data(), W.byte_size()};
  auto it = g_tc_cache.find(key);
  if (it != g_tc_cache.end()) return it->second;

  const size_t groups = size_t(cols) / 32;
  std::vector<int8_t> qh(size_t(rows) * size_t(cols));
  std::vector<float> sh(size_t(rows) * groups);
  std::vector<float> row_buf(static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    if (!quant::dequantize_row_f32(W, uint64_t(r), row_buf.data(),
                                   uint64_t(cols)))
      return {};
    int8_t* qr = qh.data() + size_t(r) * size_t(cols);
    float* sr = sh.data() + size_t(r) * groups;
    for (size_t b = 0; b < groups; ++b) {
      const float* x = row_buf.data() + b * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
      const float d = amax / 127.0f;
      const float id = d > 0.0f ? 1.0f / d : 0.0f;
      sr[b] = d;
      for (int i = 0; i < 32; ++i) {
        const float v = std::roundf(x[i] * id);
        qr[b * 32 + i] = int8_t(std::fmin(127.0f, std::fmax(-127.0f, v)));
      }
    }
  }

  const size_t qbytes = qh.size();
  const size_t sbytes = sh.size() * sizeof(float);
  void* dq = nullptr;
  if (cudaMalloc(&dq, qbytes + sbytes) != cudaSuccess) {
    std::fprintf(stderr, "[cuda-alloc] tc weight %zu bytes failed: %s\n",
                 qbytes + sbytes, cudaGetErrorString(cudaGetLastError()));
    return {};
  }
  void* ds = static_cast<char*>(dq) + qbytes;
  if (cudaMemcpy(dq, qh.data(), qbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(ds, sh.data(), sbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(dq);
    return {};
  }
  TcWeight w{dq, ds, qbytes + sbytes, planner::device::current_owner()};
  g_tc_cache.emplace(key, w);
  planner::device::note_external("weights", qbytes + sbytes, true);
  return w;
}

// --- temporary profiling (remove after measuring) ---------------------------
long g_prof_calls = 0;
double g_prof_kernel_ms = 0.0;
double g_prof_copy_ms = 0.0;
struct ProfDump {
  ~ProfDump() {
    if (g_prof_calls)
      std::fprintf(stderr,
                   "[cuda-matvec-prof] %ld calls: kernel %.2f ms, copies %.2f ms\n",
                   g_prof_calls, g_prof_kernel_ms, g_prof_copy_ms);
  }
} g_prof_dump;

// --- single-row embedding gather --------------------------------------------
//
// The decode preamble dequantizes token_embd[token] (Q3_K) and
// per_layer_token_embd[token] (Q4_K) to device f32. These are plain
// dequantizations (no dot product), one thread per element. Element i falls in
// super-block b = i >> 8 at intra-block index l = i & 255; the same block
// layout / reconstruction formulas as dequantize_row_f32 (dequant.cpp), so the
// result is bit-identical to the CPU embedding gather.

__global__ void gather_q3_K_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (i >= width) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  const int l = i & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 110;
  const uint8_t* hm = blk;
  const uint8_t* q = blk + 32;
  const float d = half_to_float(ld_u16(blk + 108));
  int8_t scales[16];
  unpack_q3_K_scales(blk + 96, scales);

  const int n = l >> 7;            // 0 or 1 (two 128-element halves)
  const int r = l & 127;           // element within the 128 half
  const int j = r >> 5;            // 32-element group (0..3)
  const int l2 = r & 31;           // element within the 32 group
  const int qv = int((q[n * 32 + l2] >> (j << 1)) & 3);
  const int hmset = (hm[l2] & (1 << (j + (n << 2)))) ? 0 : 4;
  const int sidx = (n << 3) + (j << 1) + (l2 >> 4);  // 8n + 2j + (l2 >= 16)
  out[i] = d * float(scales[sidx] - 32) * float(qv - hmset);
}

__global__ void gather_q4_K_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (i >= width) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  const int l = i & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 144;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* q = blk + 16;

  const int j = l >> 6;            // 64-element group (0..3)
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qb = q[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int v = low ? (qb & 0xF) : (qb >> 4);
  out[i] = d * float(sc) * float(v) - dmin * float(mi);
}

__global__ void gather_q5_K_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (i >= width) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  const int l = i & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 176;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* ql = blk + 48;

  const int j = l >> 6;
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qlb = ql[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int qhbit = (j << 1) + (low ? 0 : 1);  // u1/u2 = 1<<(2j) / 1<<(2j+1)
  const int v = (low ? (qlb & 0xF) : (qlb >> 4)) +
                ((qh[l2] & (1 << qhbit)) ? 16 : 0);
  out[i] = d * float(sc) * float(v) - dmin * float(mi);
}

__global__ void gather_q6_K_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 256) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 210;
  out[i] = dequant_q6_K_value(blk, i & 255);
}

__global__ void gather_q5_0_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 32) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 5;
  out[i] = dequant_q5_0_value(w + ((size_t)row * blocks_per_row + b) * 22, i & 31);
}

__global__ void gather_q8_0_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 32) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 5;
  out[i] = dequant_q8_0_value(w + ((size_t)row * blocks_per_row + b) * 34, i & 31);
}

__global__ void gather_q4_0_row(const uint8_t* __restrict__ w, int64_t row_host,
                                const float* __restrict__ row_dev,
                                float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 32) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 5;
  out[i] = dequant_q4_0_value(w + ((size_t)row * blocks_per_row + b) * 18, i & 31);
}

__global__ void gather_iq3_xxs_row(const uint8_t* __restrict__ w, int64_t row_host,
                                   const float* __restrict__ row_dev,
                                   float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 256) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  out[i] = dequant_iq3_xxs_value(w + ((size_t)row * blocks_per_row + b) * 98, i & 255);
}

__global__ void gather_iq3_s_row(const uint8_t* __restrict__ w, int64_t row_host,
                                 const float* __restrict__ row_dev,
                                 float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 256) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  out[i] = dequant_iq3_s_value(w + ((size_t)row * blocks_per_row + b) * 110, i & 255);
}

__global__ void gather_iq2_s_row(const uint8_t* __restrict__ w, int64_t row_host,
                                 const float* __restrict__ row_dev,
                                 float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 256) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 8;
  out[i] = dequant_iq2_s_value(w + ((size_t)row * blocks_per_row + b) * 82, i & 255);
}

__global__ void gather_iq4_nl_row(const uint8_t* __restrict__ w, int64_t row_host,
                                  const float* __restrict__ row_dev,
                                  float* __restrict__ out, int blocks_per_row) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks_per_row * 32) return;
  const int64_t row = row_dev ? (int64_t)row_dev[0] : row_host;
  const int b = i >> 5;
  out[i] = dequant_iq4_nl_value(w + ((size_t)row * blocks_per_row + b) * 18, i & 31);
}

// Launch the single-row gather kernel for `row` of a device-resident packed
// tensor. `w` points at the packed tensor start on the device. The row is either
// `row_host` (a host value baked into the launch) or, when `row_dev` is non-null,
// read from a device-resident token buffer at kernel time (Phase 3.2 B4: the
// next token id stays on the device). Shared by gather_f32_dev (row 0 of a
// just-uploaded single row) and gather_f32_resident_dev / _mapped_dev.
bool launch_gather_row(const uint8_t* w, int64_t row_host, const float* row_dev,
                       QuantType type, int width, int blocks_per_row, float* out) {
  const int grid = (width + 255) / 256;
  switch (type) {
    case QuantType::Q3_K:
      BOOM_NOTE_LAUNCH(gather_q3_K_row, grid, 256, 0, cur_stream());
      gather_q3_K_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(gather_q4_K_row, grid, 256, 0, cur_stream());
      gather_q4_K_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(gather_q5_K_row, grid, 256, 0, cur_stream());
      gather_q5_K_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q6_K:
      BOOM_NOTE_LAUNCH(gather_q6_K_row, grid, 256, 0, cur_stream());
      gather_q6_K_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q5_0:
      BOOM_NOTE_LAUNCH(gather_q5_0_row, grid, 256, 0, cur_stream());
      gather_q5_0_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q8_0:
      BOOM_NOTE_LAUNCH(gather_q8_0_row, grid, 256, 0, cur_stream());
      gather_q8_0_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH(gather_q4_0_row, grid, 256, 0, cur_stream());
      gather_q4_0_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH(gather_iq3_xxs_row, grid, 256, 0, cur_stream());
      gather_iq3_xxs_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH(gather_iq3_s_row, grid, 256, 0, cur_stream());
      gather_iq3_s_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH(gather_iq2_s_row, grid, 256, 0, cur_stream());
      gather_iq2_s_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    case QuantType::IQ4_NL:
      BOOM_NOTE_LAUNCH(gather_iq4_nl_row, grid, 256, 0, cur_stream());
      gather_iq4_nl_row<<<grid, 256, 0, cur_stream()>>>(w, row_host, row_dev, out, blocks_per_row);
      break;
    default:
      return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

// --- batched embedding gather (prefill) --------------------------------------
//
// The n-token prefill preamble dequantizes token_embd[tokens[c]] and
// per_layer_token_embd[tokens[c]] for c in [0, n) in one launch per weight.
// One thread per (k, c) element: blockIdx.y selects the column c (and thus the
// token), threads across x cover the width. The dequant arithmetic is identical
// to gather_*_K_row, so each column is bit-identical to the n == 1 gather.

__global__ void gather_q3_K_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const int l = k & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 110;
  const uint8_t* hm = blk;
  const uint8_t* q = blk + 32;
  const float d = half_to_float(ld_u16(blk + 108));
  int8_t scales[16];
  unpack_q3_K_scales(blk + 96, scales);

  const int m = l >> 7;
  const int r = l & 127;
  const int j = r >> 5;
  const int l2 = r & 31;
  const int qv = int((q[m * 32 + l2] >> (j << 1)) & 3);
  const int hmset = (hm[l2] & (1 << (j + (m << 2)))) ? 0 : 4;
  const int sidx = (m << 3) + (j << 1) + (l2 >> 4);
  out[(size_t)c * width + k] = d * float(scales[sidx] - 32) * float(qv - hmset);
}

__global__ void gather_q4_K_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const int l = k & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 144;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* q = blk + 16;

  const int j = l >> 6;
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qb = q[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int v = low ? (qb & 0xF) : (qb >> 4);
  out[(size_t)c * width + k] = d * float(sc) * float(v) - dmin * float(mi);
}

__global__ void gather_q5_K_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const int l = k & 255;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 176;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* ql = blk + 48;

  const int j = l >> 6;
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qlb = ql[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int qhbit = (j << 1) + (low ? 0 : 1);
  const int v = (low ? (qlb & 0xF) : (qlb >> 4)) +
                ((qh[l2] & (1 << qhbit)) ? 16 : 0);
  out[(size_t)c * width + k] = d * float(sc) * float(v) - dmin * float(mi);
}

__global__ void gather_q6_K_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 210;
  out[(size_t)c * width + k] = dequant_q6_K_value(blk, k & 255);
}

__global__ void gather_q5_0_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 32;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 5;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 22;
  out[(size_t)c * width + k] = dequant_q5_0_value(blk, k & 31);
}

__global__ void gather_q8_0_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 32;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 5;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 34;
  out[(size_t)c * width + k] = dequant_q8_0_value(blk, k & 31);
}

__global__ void gather_q4_0_batched(const uint8_t* __restrict__ w,
                                    const uint64_t* __restrict__ rows,
                                    float* __restrict__ out, int blocks_per_row,
                                    int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 32;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 5;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 18;
  out[(size_t)c * width + k] = dequant_q4_0_value(blk, k & 31);
}

__global__ void gather_iq3_xxs_batched(const uint8_t* __restrict__ w,
                                       const uint64_t* __restrict__ rows,
                                       float* __restrict__ out, int blocks_per_row,
                                       int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 98;
  out[(size_t)c * width + k] = dequant_iq3_xxs_value(blk, k & 255);
}

__global__ void gather_iq3_s_batched(const uint8_t* __restrict__ w,
                                     const uint64_t* __restrict__ rows,
                                     float* __restrict__ out, int blocks_per_row,
                                     int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 110;
  out[(size_t)c * width + k] = dequant_iq3_s_value(blk, k & 255);
}

__global__ void gather_iq2_s_batched(const uint8_t* __restrict__ w,
                                     const uint64_t* __restrict__ rows,
                                     float* __restrict__ out, int blocks_per_row,
                                     int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 256;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 8;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 82;
  out[(size_t)c * width + k] = dequant_iq2_s_value(blk, k & 255);
}

__global__ void gather_iq4_nl_batched(const uint8_t* __restrict__ w,
                                      const uint64_t* __restrict__ rows,
                                      float* __restrict__ out, int blocks_per_row,
                                      int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = blocks_per_row * 32;
  if (k >= width) return;
  const int c = blockIdx.y;
  if (c >= n) return;
  const int64_t row = (int64_t)rows[c];
  const int b = k >> 5;
  const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * 18;
  out[(size_t)c * width + k] = dequant_iq4_nl_value(blk, k & 31);
}

// Launch the batched gather for n token ids (`rows`, device uint64_t[n]) of a
// device-resident packed tensor `w`. grid.y == n (one column per token),
// grid.x covers the width. Shared by the resident and mapped variants.
bool launch_gather_batched(const uint8_t* w, const uint64_t* rows, QuantType type,
                           int width, int blocks_per_row, int n, float* out) {
  const dim3 grid((width + 255) / 256, n);
  switch (type) {
    case QuantType::Q3_K:
      BOOM_NOTE_LAUNCH(gather_q3_K_batched, grid, 256, 0, cur_stream());
      gather_q3_K_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(gather_q4_K_batched, grid, 256, 0, cur_stream());
      gather_q4_K_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(gather_q5_K_batched, grid, 256, 0, cur_stream());
      gather_q5_K_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q6_K:
      BOOM_NOTE_LAUNCH(gather_q6_K_batched, grid, 256, 0, cur_stream());
      gather_q6_K_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q5_0:
      BOOM_NOTE_LAUNCH(gather_q5_0_batched, grid, 256, 0, cur_stream());
      gather_q5_0_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q8_0:
      BOOM_NOTE_LAUNCH(gather_q8_0_batched, grid, 256, 0, cur_stream());
      gather_q8_0_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH(gather_q4_0_batched, grid, 256, 0, cur_stream());
      gather_q4_0_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH(gather_iq3_xxs_batched, grid, 256, 0, cur_stream());
      gather_iq3_xxs_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH(gather_iq3_s_batched, grid, 256, 0, cur_stream());
      gather_iq3_s_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH(gather_iq2_s_batched, grid, 256, 0, cur_stream());
      gather_iq2_s_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    case QuantType::IQ4_NL:
      BOOM_NOTE_LAUNCH(gather_iq4_nl_batched, grid, 256, 0, cur_stream());
      gather_iq4_nl_batched<<<grid, 256, 0, cur_stream()>>>(w, rows, out, blocks_per_row, n);
      break;
    default:
      return false;
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr,
                 "[gather_batched] launch failed: type=%d n=%d grid=(%u,%u) "
                 "%s\n",
                 int(type), n, grid.x, grid.y, cudaGetErrorString(err));
    return false;
  }
  return true;
}

// --- fp16 dequantization for the cuBLAS batched matmul (C.1) ----------------
//
// Full-tensor dequantize to fp16, one thread per output element. The flat
// element index idx == b * 256 + l (b = super-block, l = element within it)
// maps exactly to the row-major [rows, cols] layout cuBLAS consumes: the packed
// weight is [rows][blocks_per_row] blocks and each block covers 256 contiguous
// columns, so out[r*cols + c] == dequant(block (r*blocks_per_row + c/256),
// element c%256). The per-element arithmetic is identical to gather_*_K_batched
// (and the scalar reference), only the output is rounded to fp16.

__global__ void dequant_q3_K_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  const int l = int(idx & 255);
  const uint8_t* blk = w + b * 110;
  const uint8_t* hm = blk;
  const uint8_t* q = blk + 32;
  const float d = half_to_float(ld_u16(blk + 108));
  int8_t scales[16];
  unpack_q3_K_scales(blk + 96, scales);

  const int m = l >> 7;
  const int r = l & 127;
  const int j = r >> 5;
  const int l2 = r & 31;
  const int qv = int((q[m * 32 + l2] >> (j << 1)) & 3);
  const int hmset = (hm[l2] & (1 << (j + (m << 2)))) ? 0 : 4;
  const int sidx = (m << 3) + (j << 1) + (l2 >> 4);
  out[idx] = __float2half_rn(d * float(scales[sidx] - 32) * float(qv - hmset));
}

__global__ void dequant_q4_K_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  const int l = int(idx & 255);
  const uint8_t* blk = w + b * 144;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* q = blk + 16;

  const int j = l >> 6;
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qb = q[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int v = low ? (qb & 0xF) : (qb >> 4);
  out[idx] = __float2half_rn(d * float(sc) * float(v) - dmin * float(mi));
}

__global__ void dequant_q5_K_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  const int l = int(idx & 255);
  const uint8_t* blk = w + b * 176;
  const float d = half_to_float(ld_u16(blk + 0));
  const float dmin = half_to_float(ld_u16(blk + 2));
  const uint8_t* scales = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* ql = blk + 48;

  const int j = l >> 6;
  const int r = l & 63;
  const int low = (r < 32) ? 1 : 0;
  const int l2 = r & 31;
  const uint8_t qlb = ql[j * 32 + l2];
  uint8_t sc, mi;
  get_scale_min_k4((j << 1) + (low ? 0 : 1), scales, sc, mi);
  const int qhbit = (j << 1) + (low ? 0 : 1);
  const int v = (low ? (qlb & 0xF) : (qlb >> 4)) +
                ((qh[l2] & (1 << qhbit)) ? 16 : 0);
  out[idx] = __float2half_rn(d * float(sc) * float(v) - dmin * float(mi));
}

__global__ void dequant_q6_K_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  out[idx] = __float2half_rn(dequant_q6_K_value(w + b * 210, int(idx & 255)));
}

__global__ void dequant_q5_0_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 5;
  out[idx] = __float2half_rn(dequant_q5_0_value(w + b * 22, int(idx & 31)));
}

__global__ void dequant_q8_0_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 5;
  out[idx] = __float2half_rn(dequant_q8_0_value(w + b * 34, int(idx & 31)));
}

__global__ void dequant_q4_0_f16(const uint8_t* __restrict__ w,
                                 __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 5;
  out[idx] = __float2half_rn(dequant_q4_0_value(w + b * 18, int(idx & 31)));
}

__global__ void dequant_iq3_xxs_f16(const uint8_t* __restrict__ w,
                                    __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  out[idx] = __float2half_rn(dequant_iq3_xxs_value(w + b * 98, int(idx & 255)));
}

__global__ void dequant_iq3_s_f16(const uint8_t* __restrict__ w,
                                  __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  out[idx] = __float2half_rn(dequant_iq3_s_value(w + b * 110, int(idx & 255)));
}

__global__ void dequant_iq2_s_f16(const uint8_t* __restrict__ w,
                                  __half* __restrict__ out, int64_t numel) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t b = idx >> 8;
  out[idx] = __float2half_rn(dequant_iq2_s_value(w + b * 82, int(idx & 255)));
}

// ---------------------------------------------------------------------------
// Fused IQ prefill MMQ: dequantize one 256-value IQ super-block per row into
// shared fp16 and run fp16 tensor-core mma.m16n8k16 (fp32 accumulate).
//
// The cuBLAS fallback for IQ types materializes the whole dequantized fp16
// tensor in global memory once per matmul and then streams it into the GEMM;
// at Qwen4's expert shapes (32-token groups, 512-wide FF) dequant + fp16 GEMM
// dominated pp512. Here a block owns a [32 rows x 32 tokens] output tile and
// walks K in 256-value super-blocks:
//   * weights: each thread dequantizes the 32 values of one (row, ib32=0..7)
//     slice, hoisting the block scale/grid/sign bytes (same arithmetic as
//     dequant_iq*_value, stored as fp16 exactly like dequant_iq*_f16);
//   * activations: each thread converts 32 f32 values of one token to fp16;
//   * 8 warps = 2 m16 tiles x 4 n8 tiles run 16 mma per warp per K block.
// Shared layout [32][264] halves (264 = 256 + 8 pad) is bank-conflict-free for
// the fragment loads (bank = 4*g + t covers 0..31).
constexpr int kIqMmaPad = 264;  // 256 + 8 halves; 132 words => 4*g+t banks

__device__ __forceinline__ uint32_t iq_pack_half2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Dequantize the 32 values l = ib32*32 .. ib32*32+31 of one block into 16
// packed half2 words, in element order. Same arithmetic as dequant_iq*_value.
__device__ inline void iq_dequant32_iq2_s(const uint8_t* blk, int ib32,
                                          uint32_t* out) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* scales = blk + 74;
  const uint8_t sc = scales[ib32];
  const int qhv = qh[ib32];
#pragma unroll
  for (int l4 = 0; l4 < 4; ++l4) {
    const float db = (l4 < 2) ? d * (0.5f + float(sc & 0x0F)) * 0.25f
                              : d * (0.5f + float(sc >> 4)) * 0.25f;
    const uint8_t qb = qs[4 * ib32 + l4];
    const uint64_t g =
        ggml_derived::iq2s_grid[qb | ((qhv << (8 - 2 * l4)) & 0x300)];
    const uint8_t sb = qs[32 + 4 * ib32 + l4];
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) {
      const int e = 2 * e2;
      const float gv0 = float((g >> (8 * e)) & 0xffull);
      const float gv1 = float((g >> (8 * (e + 1))) & 0xffull);
      const float v0 = db * gv0 *
                       ((sb & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
      const float v1 = db * gv1 *
                       ((sb & ggml_derived::kmask_iq2xs[e + 1]) ? -1.f : 1.f);
      out[l4 * 4 + e2] = iq_pack_half2(v0, v1);
    }
  }
}

__device__ inline void iq_dequant32_iq3_xxs(const uint8_t* blk, int ib32,
                                            uint32_t* out) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* sas = qs + 64;
  const uint32_t aux32 = ld_u32(sas + 4 * ib32);
  const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
#pragma unroll
  for (int l4 = 0; l4 < 4; ++l4) {
    const uint8_t signs = ggml_derived::ksigns_iq2xs[(aux32 >> (7 * l4)) & 127];
    const uint32_t g0 =
        ggml_derived::iq3xxs_grid[qs[8 * ib32 + 2 * l4]];
    const uint32_t g1 =
        ggml_derived::iq3xxs_grid[qs[8 * ib32 + 2 * l4 + 1]];
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) {
      const int e = 2 * e2;
      const uint32_t gvbits = (e < 4) ? g0 : g1;
      const int sh = 8 * (e & 3);
      const float gv0 = float((gvbits >> sh) & 0xffu);
      const float gv1 = float((gvbits >> (sh + 8)) & 0xffu);
      const float v0 = db * gv0 *
                       ((signs & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
      const float v1 = db * gv1 *
                       ((signs & ggml_derived::kmask_iq2xs[e + 1]) ? -1.f : 1.f);
      out[l4 * 4 + e2] = iq_pack_half2(v0, v1);
    }
  }
}

__device__ inline void iq_dequant32_iq3_s(const uint8_t* blk, int ib32,
                                          uint32_t* out) {
  const float d = half_to_float(ld_u16(blk));
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* signs = blk + 74;
  const uint8_t* scales = blk + 106;
  const int c = ib32 >> 1;
  const int h = ib32 & 1;
  const float db = (h == 0) ? d * float(1 + 2 * (scales[c] & 0x0F))
                            : d * float(1 + 2 * (scales[c] >> 4));
  const uint8_t qhv = qh[2 * c + h];
#pragma unroll
  for (int l4 = 0; l4 < 4; ++l4) {
    const uint8_t sb = signs[8 * c + 4 * h + l4];
    const int base = 16 * c + 8 * h + 2 * l4;
    const uint32_t g0 = ggml_derived::iq3s_grid
        [qs[base] | ((qhv << (8 - 2 * l4)) & 256)];
    const uint32_t g1 = ggml_derived::iq3s_grid
        [qs[base + 1] | ((qhv << (7 - 2 * l4)) & 256)];
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) {
      const int e = 2 * e2;
      const uint32_t gvbits = (e < 4) ? g0 : g1;
      const int sh = 8 * (e & 3);
      const float gv0 = float((gvbits >> sh) & 0xffu);
      const float gv1 = float((gvbits >> (sh + 8)) & 0xffu);
      const float v0 = db * gv0 *
                       ((sb & ggml_derived::kmask_iq2xs[e]) ? -1.f : 1.f);
      const float v1 = db * gv1 *
                       ((sb & ggml_derived::kmask_iq2xs[e + 1]) ? -1.f : 1.f);
      out[l4 * 4 + e2] = iq_pack_half2(v0, v1);
    }
  }
}

__device__ __forceinline__ void iq_mma_m16n8k16(float c[4], const uint32_t a[4],
                                                const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// QT: 0 = iq2_s (82 B), 1 = iq3_xxs (98 B), 2 = iq3_s (110 B).
template <int QT>
__global__ void __launch_bounds__(256) mul_mat_iq_mma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int rows, int cols, int n) {
  constexpr int kBlk = (QT == 0) ? 82 : (QT == 1 ? 98 : 110);
  __shared__ __align__(16) __half sw[32 * kIqMmaPad];
  __shared__ __align__(16) __half sa[32 * kIqMmaPad];

  const int tid = threadIdx.x;
  const int row_l = tid >> 3;   // 0..31: weight row / token row
  const int seg = tid & 7;      // 0..7: ib32 (32 values) within the 256 block
  const int row = blockIdx.x * 32 + row_l;
  const int kb_n = blockIdx.y;
  const int n0 = kb_n * 32;
  const int nt = (n - n0 < 32) ? (n - n0) : 32;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int m_tile = warp >> 2;  // 0..1 -> 16 rows
  const int n_tile = warp & 3;   // 0..3 -> 8 tokens
  const int g = lane >> 2;
  const int t = lane & 3;
  const int blocks_per_row = cols >> 8;
  const bool row_ok = row < rows;
  const bool tok_ok = (n0 + row_l) < n;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool warp_active = (n_tile * 8) < nt;

  for (int kb = 0; kb < blocks_per_row; ++kb) {
    // --- dequantize this block's weight super-blocks into shared fp16 -------
    uint32_t wpack[16];
    if (row_ok) {
      const uint8_t* blk =
          w + ((size_t)row * blocks_per_row + kb) * kBlk;
      if (QT == 0)
        iq_dequant32_iq2_s(blk, seg, wpack);
      else if (QT == 1)
        iq_dequant32_iq3_xxs(blk, seg, wpack);
      else
        iq_dequant32_iq3_s(blk, seg, wpack);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) wpack[i] = 0u;
    }
    uint2* wdst = reinterpret_cast<uint2*>(sw + row_l * kIqMmaPad + seg * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      wdst[i] = make_uint2(wpack[2 * i], wpack[2 * i + 1]);

    // --- convert this block's activation slice to fp16 in shared -----------
    uint32_t apack[16];
    if (tok_ok) {
      const float4* src = reinterpret_cast<const float4*>(
          x + (size_t)(n0 + row_l) * cols + kb * 256 + seg * 32);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 v = src[i];
        apack[2 * i] = iq_pack_half2(v.x, v.y);
        apack[2 * i + 1] = iq_pack_half2(v.z, v.w);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) apack[i] = 0u;
    }
    uint2* adst = reinterpret_cast<uint2*>(sa + row_l * kIqMmaPad + seg * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      adst[i] = make_uint2(apack[2 * i], apack[2 * i + 1]);

    __syncthreads();

    if (warp_active) {
      const int arow0 = m_tile * 16 + g;
      const int arow1 = arow0 + 8;
      const int brow = n_tile * 8 + g;
      const __half* wp0 = sw + arow0 * kIqMmaPad;
      const __half* wp1 = sw + arow1 * kIqMmaPad;
      const __half* bp = sa + brow * kIqMmaPad;
#pragma unroll
      for (int k = 0; k < 256; k += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
            wp0 + k + 2 * t);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
            wp1 + k + 2 * t);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
            wp0 + k + 2 * t + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
            wp1 + k + 2 * t + 8);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            bp + k + 2 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            bp + k + 2 * t + 8);
        const uint32_t a[4] = {a0, a1, a2, a3};
        const uint32_t b[2] = {b0, b1};
        iq_mma_m16n8k16(acc, a, b);
      }
    }
    __syncthreads();
  }

  if (warp_active) {
    const int r0 = blockIdx.x * 32 + m_tile * 16 + g;
    const int r1 = r0 + 8;
    const int c0 = n0 + n_tile * 8 + 2 * t;
    const int c1 = c0 + 1;
    if (r0 < rows) {
      if (c0 < n) y[(size_t)c0 * rows + r0] = acc[0];
      if (c1 < n) y[(size_t)c1 * rows + r0] = acc[1];
    }
    if (r1 < rows) {
      if (c0 < n) y[(size_t)c0 * rows + r1] = acc[2];
      if (c1 < n) y[(size_t)c1 * rows + r1] = acc[3];
    }
  }
}

bool iq_mma_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SONICBOOM_IQ_MMA");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return enabled;
}

bool matmul_iq_mma_weight_dev(const QuantizedTensor& W, const void* d_w,
                              const float* X, float* Y, int n) {
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (!d_w || !X || !Y || n <= 0 || rows == 0 || cols < 256 || cols % 256 != 0)
    return false;
  if (rows > INT32_MAX || cols > INT32_MAX) return false;
  const dim3 grid(unsigned((rows + 31) / 32), unsigned((n + 31) / 32));
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  const int ri = int(rows), ci = int(cols);
  switch (W.type()) {
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH_TP("mul_mat_iq_mma_kernel", "iq2_s", grid, 256, 0,
                          cur_stream());
      mul_mat_iq_mma_kernel<0><<<grid, 256, 0, cur_stream()>>>(wp, X, Y, ri, ci,
                                                              n);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH_TP("mul_mat_iq_mma_kernel", "iq3_xxs", grid, 256, 0,
                          cur_stream());
      mul_mat_iq_mma_kernel<1><<<grid, 256, 0, cur_stream()>>>(wp, X, Y, ri, ci,
                                                              n);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH_TP("mul_mat_iq_mma_kernel", "iq3_s", grid, 256, 0,
                          cur_stream());
      mul_mat_iq_mma_kernel<2><<<grid, 256, 0, cur_stream()>>>(wp, X, Y, ri, ci,
                                                              n);
      break;
    default:
      return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

bool is_iq_mma_type(QuantType t) {
  return t == QuantType::IQ2_S || t == QuantType::IQ3_XXS ||
         t == QuantType::IQ3_S;
}

// f32 -> fp16 (round-to-nearest), elementwise, for the activation operand.
__global__ void cast_f32_f16(const float* __restrict__ x, __half* __restrict__ y,
                             int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(x[i]);
}

} // namespace

const void* upload_bytes_cached(const void* host, std::size_t bytes) {
  return upload_bytes(host, bytes);
}

bool register_weight_device(const QuantizedTensor& W, const void* dptr) {
  if (!W.valid() || W.dims().size() != 2 || dptr == nullptr) return false;
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  CacheKey key{W.data().data(), W.byte_size()};
  auto it = g_cache.find(key);
  if (it != g_cache.end()) return it->second.ptr == dptr;
  g_cache.emplace(key, DeviceWeight{const_cast<void*>(dptr), W.byte_size(),
                                      planner::device::current_owner()});
  return true;
}

void unregister_weight_device(const QuantizedTensor& W) {
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  auto it = g_cache.find(CacheKey{W.data().data(), W.byte_size()});
  if (it == g_cache.end()) return;
  cudaFree(it->second.ptr);
  planner::device::note_external("weights", it->second.bytes + kWeightTailPad,
                                 false);
  g_cache.erase(it);
}

bool available() noexcept {
  if (!g_available_checked) {
    int n = 0;
    g_available = (cudaGetDeviceCount(&n) == cudaSuccess && n > 0);
    g_available_checked = true;
  }
  return g_available;
}

void clear_cache() {
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  for (auto& kv : g_cache) {
    cudaFree(kv.second.ptr);
    planner::device::note_external("weights",
                                   kv.second.bytes + kWeightTailPad, false);
  }
  g_cache.clear();
  for (auto& kv : g_soa_cache) {
    if (!kv.second.ptr) continue;
    cudaFree(kv.second.ptr);
    planner::device::note_external("weights", kv.second.bytes, false);
  }
  g_soa_cache.clear();
  for (auto& kv : g_tc_cache) {
    cudaFree(kv.second.q);
    planner::device::note_external("weights", kv.second.bytes, false);
  }
  g_tc_cache.clear();
  if (g_ple_mapped.host) cudaHostUnregister(const_cast<void*>(g_ple_mapped.host));
  g_ple_mapped = {};
  // cuBLAS handle + workspace (C.1): destroy so a later lazy create starts fresh.
  {
    std::lock_guard<std::mutex> blk(g_cublas_mutex);
    if (g_cublas_handle) {
      cublasDestroy(g_cublas_handle);
      g_cublas_handle = nullptr;
    }
    if (g_cublas_workspace) {
      cudaFree(g_cublas_workspace);
      g_cublas_workspace = nullptr;
      planner::device::note_external("cublas-workspace", kCublasWorkspaceBytes,
                                     false);
    }
  }
}

void clear_cache_owner(uint64_t owner) {
  if (owner == 0) return;
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  for (auto it = g_cache.begin(); it != g_cache.end();) {
    if (it->second.owner == owner) {
      cudaFree(it->second.ptr);
      planner::device::note_external("weights",
                                     it->second.bytes + kWeightTailPad, false);
      it = g_cache.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = g_soa_cache.begin(); it != g_soa_cache.end();) {
    if (it->second.owner == owner) {
      if (it->second.ptr) {
        cudaFree(it->second.ptr);
        planner::device::note_external("weights", it->second.bytes, false);
      }
      it = g_soa_cache.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = g_tc_cache.begin(); it != g_tc_cache.end();) {
    if (it->second.owner == owner) {
      cudaFree(it->second.q);  // s is inside the same allocation
      planner::device::note_external("weights", it->second.bytes, false);
      it = g_tc_cache.erase(it);
    } else {
      ++it;
    }
  }
  // The pinned host mapping points into the model's (about to be unmapped)
  // weight buffer; it must go with that model, not stay for the next one.
  if (g_ple_mapped.host && g_ple_mapped.owner == owner) {
    cudaHostUnregister(const_cast<void*>(g_ple_mapped.host));
    g_ple_mapped = {};
  }
}

void clear_scratch() {
  // A live capture has baked these pointers into its graph; retain them until
  // no capture exists (the same rule grow_scratch follows).
  if (!sonicboom::cuda::scratch_may_free()) return;
  auto drop = [](void*& p, size_t& have) {
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
  };
  drop(g_dx, g_dx_bytes);
  drop(g_dy, g_dy_bytes);
  drop(g_q8, g_q8_bytes);
  drop(g_row, g_row_bytes);
  drop(g_gather, g_gather_bytes);
  drop(g_gather_out, g_gather_out_bytes);
  drop(g_tokens, g_tokens_bytes);
  drop(g_wf16, g_wf16_bytes);
  drop(g_xf16, g_xf16_bytes);
  drop(g_xf16_tail, g_xf16_tail_bytes);
  drop(g_ytail, g_ytail_bytes);
  drop(g_mmq_q8, g_mmq_q8_bytes);
  drop(g_rms_inv, g_rms_inv_bytes);
  // Scratch a capture forced us to retain while it was live. No capture is
  // live here (the guard at the top), so it goes now.
  for (auto& r : g_retired_scratch) cudaFree(r.first);
  g_retired_scratch.clear();
  mmq_release_scratch();
}

// Blocks-per-row threshold above which the cooperative warp-per-row (_coop)
// kernel is used instead of the one-thread-per-block (_base) kernel.
//
// The one-thread-per-block kernel reads one super-block per thread, so a warp's x
// working set is blocks_per_row × 1 KB and every block in a row atomically
// accumulates into the same y[row]. For the Gemma 4 shapes this is only cheap at
// small blocks_per_row (ffn_gate_up/attn_* have 8-10 blocks/row: ~281 us for the
// 102400-block FFN gate_up), where the x slice fits in L1 and the atomic fan-in is
// ~10-way. ffn_down has 40 blocks/row, where the same kernel spills x out of L1
// and serializes a 40-way atomic fan-in (788 us); there the cooperative kernel,
// which hands a whole row to one warp and reduces with __shfl, wins (496 us).
// The breakpoint sits between those clusters; it is tunable.
constexpr int kCoopMinBlocksPerRow = 20;

// Tunable override for the dispatch breakpoint (0 = all cooperative, a huge value
// = all one-thread-per-block), used to A/B the two kernel families without
// recompiling. Dev-time only; defaults to kCoopMinBlocksPerRow.
int coop_min_blocks_per_row() {
  static int v = [] {
    if (const char* e = std::getenv("SONICBOOM_GEMV_COOP_MIN_BPR")) {
      const int x = std::atoi(e);
      if (x >= 0) return x;
    }
    return kCoopMinBlocksPerRow;
  }();
  return v;
}

// Legacy 32-element gemv (Stage 2). `_base` is one thread per (row, block) with
// atomic accumulation; `_coop` gives each lane whole blocks of one row so every
// row is written exactly once. These are deliberately simple scalar loops rather
// than the dp4a bit-twiddling of the K-quant kernels: the block is only 32
// elements, so there is nothing to amortize, and the arithmetic then matches
// dequantize + multiply element for element.
#define SONICBOOM_DEFINE_LEGACY_GEMV(suffix, blkbytes, dequant)                    \
  __global__ void gemv_##suffix##_base(const uint8_t* __restrict__ w,              \
                                       const float* __restrict__ x,                \
                                       float* __restrict__ y, int blocks_per_row,  \
                                       int num_blocks) {                           \
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                           \
    if (i >= num_blocks) return;                                                   \
    const int row = i / blocks_per_row;                                            \
    const int b = i % blocks_per_row;                                              \
    const uint8_t* blk = w + (size_t)i * blkbytes;                                 \
    const float* xb = x + (size_t)b * 32;                                          \
    float sum = 0.0f;                                                              \
    _Pragma("unroll") for (int l = 0; l < 32; ++l) sum += dequant(blk, l) * xb[l]; \
    atomicAdd(&y[row], sum);                                                       \
  }                                                                                \
  __global__ void gemv_##suffix##_coop(const uint8_t* __restrict__ w,              \
                                       const float* __restrict__ x,                \
                                       float* __restrict__ y, int blocks_per_row,  \
                                       int num_rows) {                             \
    const int lane = threadIdx.x;                                                  \
    const int row = blockIdx.y * blockDim.y + threadIdx.y;                         \
    if (row >= num_rows) return;                                                   \
    float sum = 0.0f;                                                              \
    for (int b = lane; b < blocks_per_row; b += 32) {                              \
      const uint8_t* blk = w + ((size_t)row * blocks_per_row + b) * blkbytes;      \
      const float* xb = x + (size_t)b * 32;                                        \
      _Pragma("unroll") for (int l = 0; l < 32; ++l) sum += dequant(blk, l) * xb[l]; \
    }                                                                              \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                             \
        sum += __shfl_down_sync(0xffffffffu, sum, o);                              \
    if (lane == 0) y[row] = sum;                                                   \
  }

SONICBOOM_DEFINE_LEGACY_GEMV(q5_0, 22, dequant_q5_0_value)
SONICBOOM_DEFINE_LEGACY_GEMV(q8_0, 34, dequant_q8_0_value)
SONICBOOM_DEFINE_LEGACY_GEMV(q4_0, 18, dequant_q4_0_value)
#undef SONICBOOM_DEFINE_LEGACY_GEMV

// Launch the K-quant gemv against device-resident x/y, dispatching on
// blocks-per-row (see above). `_coop` writes each row exactly once (no zero-fill
// needed); `_base` atomically accumulates, so y is zero-filled first.
void launch_gemv(QuantType qt, const uint8_t* wp, const float* xp, float* yp,
                 int blocks_per_row, int num_rows) {
  // Q1: the tuned tile config for this (gemv, shape class, SM). The winner is
  // resolved once per process and memoized. `tile_m` selects the launch width
  // of the one-thread-per-super-block kernel below — the only tile knob the
  // current hand-written kernel exposes; `tile_k` is carried for the generated
  // gemv and does not change this launch yet. Under SONICBOOM_AUTOTUNE=0 (or
  // before the class is resolved) this is the static default (tile_m 256),
  // which is exactly the pre-Q1 launch, so the gate-off path is unchanged.
  const mlir_tune::TileConfig gemv_cfg =
      mlir_tune::gemv_config(blocks_per_row, num_rows);
  const int base_block =
      (gemv_cfg.tile_m == 128 || gemv_cfg.tile_m == 512) ? gemv_cfg.tile_m
                                                         : 256;
  // The IQ types always take the deterministic warp-per-row kernel: the
  // one-thread-per-block base path accumulates with atomics, which would make
  // an IQ differential run non-deterministic. The coop kernel writes each row
  // once with a fixed shuffle-tree reduction.
  const bool iq_type = qt == QuantType::IQ3_XXS || qt == QuantType::IQ3_S ||
                       qt == QuantType::IQ2_S;
  if (iq_type || blocks_per_row >= coop_min_blocks_per_row()) {
    const dim3 block(32, 8);
    const dim3 grid(1, (num_rows + 7) / 8);
    switch (qt) {
      case QuantType::Q3_K:
        BOOM_NOTE_LAUNCH(gemv_q3_K_coop, grid, block, 0, cur_stream());
        gemv_q3_K_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q4_K:
        BOOM_NOTE_LAUNCH(gemv_q4_K_coop, grid, block, 0, cur_stream());
        gemv_q4_K_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q5_K:
        BOOM_NOTE_LAUNCH(gemv_q5_K_coop, grid, block, 0, cur_stream());
        gemv_q5_K_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q6_K:
        BOOM_NOTE_LAUNCH(gemv_q6_K_coop, grid, block, 0, cur_stream());
        gemv_q6_K_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q5_0:
        BOOM_NOTE_LAUNCH(gemv_q5_0_coop, grid, block, 0, cur_stream());
        gemv_q5_0_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q8_0:
        BOOM_NOTE_LAUNCH(gemv_q8_0_coop, grid, block, 0, cur_stream());
        gemv_q8_0_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::Q4_0:
        BOOM_NOTE_LAUNCH(gemv_q4_0_coop, grid, block, 0, cur_stream());
        gemv_q4_0_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::IQ3_XXS:
        BOOM_NOTE_LAUNCH(gemv_iq3_xxs_coop, grid, block, 0, cur_stream());
        gemv_iq3_xxs_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::IQ3_S:
        BOOM_NOTE_LAUNCH(gemv_iq3_s_coop, grid, block, 0, cur_stream());
        gemv_iq3_s_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::IQ2_S:
        BOOM_NOTE_LAUNCH(gemv_iq2_s_coop, grid, block, 0, cur_stream());
        gemv_iq2_s_coop<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_rows);
        break;
      case QuantType::IQ4_NL:
        break;  // no fp32 gemv kernel: iq4_nl is only used as an embedding table
    }
  } else {
    // Zero-fill on the current stream so the base (atomic-accumulate) gemv is
    // capturable into a CUDA graph; the synchronous cudaMemset would otherwise
    // break capture. Ordered before the gemv kernels on the same stream.
    cudaMemsetAsync(yp, 0, (size_t)num_rows * sizeof(float), cur_stream());
    const int num_blocks = num_rows * blocks_per_row;
    const dim3 block(base_block);
    const dim3 grid((num_blocks + base_block - 1) / base_block);
    switch (qt) {
      case QuantType::Q3_K:
        BOOM_NOTE_LAUNCH(gemv_q3_K_base, grid, block, 0, cur_stream());
        gemv_q3_K_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q4_K:
        BOOM_NOTE_LAUNCH(gemv_q4_K_base, grid, block, 0, cur_stream());
        gemv_q4_K_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q5_K:
        BOOM_NOTE_LAUNCH(gemv_q5_K_base, grid, block, 0, cur_stream());
        gemv_q5_K_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q6_K:
        BOOM_NOTE_LAUNCH(gemv_q6_K_base, grid, block, 0, cur_stream());
        gemv_q6_K_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q5_0:
        BOOM_NOTE_LAUNCH(gemv_q5_0_base, grid, block, 0, cur_stream());
        gemv_q5_0_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q8_0:
        BOOM_NOTE_LAUNCH(gemv_q8_0_base, grid, block, 0, cur_stream());
        gemv_q8_0_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::Q4_0:
        BOOM_NOTE_LAUNCH(gemv_q4_0_base, grid, block, 0, cur_stream());
        gemv_q4_0_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::IQ3_XXS:
        BOOM_NOTE_LAUNCH(gemv_iq3_xxs_base, grid, block, 0, cur_stream());
        gemv_iq3_xxs_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::IQ3_S:
        BOOM_NOTE_LAUNCH(gemv_iq3_s_base, grid, block, 0, cur_stream());
        gemv_iq3_s_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::IQ2_S:
        BOOM_NOTE_LAUNCH(gemv_iq2_s_base, grid, block, 0, cur_stream());
        gemv_iq2_s_base<<<grid, block, 0, cur_stream()>>>(wp, xp, yp, blocks_per_row, num_blocks);
        break;
      case QuantType::IQ4_NL:
        break;  // no fp32 gemv kernel
    }
  }
}

// q8_1 mmvq selection. On by default: matvec_f32 / matvec_f32_dev / matmul_f32
// quantize x to q8_1 and run the dp4a warp-per-row kernels. SONICBOOM_GEMV_F32=1
// restores the fp32 base/coop hybrid for differential testing against the CPU
// reference (the fp32 path is the exact dequant arithmetic).
//
// Feature q8_1_dispatch; SONICBOOM_GEMV_F32 remains its live alias, so a
// differential test can set/unset it mid-process to cover both the fp32 and
// q8_1 paths in one binary. It is called once per matvec/matmul (not per
// element), so the lookup cost is negligible.
bool q8_1_enabled() noexcept {
  return runtime::feature_enabled(runtime::Feature::Q8_1Dispatch);
}

// cuBLAS fp16 path for the batched prefill matmul (C.1). On by default; every
// prefill n >= mmq_min_n() that does not take MMQ uses it. SONICBOOM_CUBLAS=0
// disables it and restores the dp4a batched path for A/B measurement. Also
// requires q8_1_enabled() (the fp32 fallback is the CPU-matching differential
// path and must not be routed through fp16 tensor cores).
bool cublas_enabled() noexcept {
  if (std::getenv("SONICBOOM_CUBLAS") == nullptr) return true;
  return std::string_view(std::getenv("SONICBOOM_CUBLAS")) != "0";
}

// One arithmetic per prefill shape class (R1): every prefill n >= mmq_min_n()
// that does not take MMQ takes the blocked fp16 cuBLAS GEMM
// (matmul_f16_cublas_dev with force_blocked), in both numerics profiles; n == 1
// is the q8_1 dp4a matvec. Guarantee (2), prefix-reuse identity, requires that:
// the blocked GEMM's fixed block width plus the real-width tail makes a
// column's result independent of its segment length, so a resumed prefill
// computes the same values as a from-scratch one. Prefill vs decode identity is
// not a guarantee, so n == 1 and n >= 2 may use different arithmetic.
//
// The remaining types that reach the GEMM branch are the ones MMQ rejects (K
// below 256 or not a multiple of 128, or MMQ disabled).

// MMQ int8 tensor-core path (C.2). On by default; SONICBOOM_MMQ=0 disables it
// and restores the cuBLAS fp16 path at n >= mmq_min_n(). Requires
// q8_1_enabled() (the fp32 fallback is the CPU-matching differential path and
// must not be routed through int8 tensor cores).
bool mmq_enabled() noexcept {
  if (std::getenv("SONICBOOM_MMQ") == nullptr) return true;
  return std::string_view(std::getenv("SONICBOOM_MMQ")) != "0";
}

// n (batch) threshold above which the mmq path is used. Tunable via
// SONICBOOM_MMQ_MIN_N for the C.1-vs-C.2 per-n comparison.
//
// Set to 2 (not 32) so the algorithm a prefill position uses does NOT depend on
// the segment size it lands in: mmq's per-column numerics are batch-independent,
// while the dp4a batched gemv (n < threshold) and mmq (n >= threshold) disagree
// numerically. Prefix-cache reuse splits a prompt at an arbitrary non-512-aligned
// position, so the seed prefix's final partial chunk and the full prefill's
// segment covering the same positions can have different sizes; if the small
// chunk fell below the mmq threshold it would take the gemv path and the reused
// KV cache would diverge from a full prefill (n == 1 stays on the single-column
// matvec path, which the decode spine also uses).
constexpr int kMmqMinN = 2;
int mmq_min_n() {
  static int v = [] {
    if (const char* e = std::getenv("SONICBOOM_MMQ_MIN_N")) {
      const int x = std::atoi(e);
      if (x > 0) return x;
    }
    return kMmqMinN;
  }();
  return v;
}

// MMQ J-tile and decomposition autotune (Stage 6, extended by Stage 1 and
// step 9). `select_J` in the ggml-derived mmq.cuh reproduces llama.cpp's
// mmq_x rule (smallest J minimising the column-tile count ceil(n/J)); that
// ignores M, so it can leave a matmul with few row tiles spread over too few
// blocks, and it never measures which tile shape actually keeps the tensor
// cores fed on this GPU. The tuner times the candidate set (mmq_x x
// decomposition, both from upstream's Ampere table) and caches the fastest.
//
// Two knobs with different numerics standing, so two cache keys:
//
//  * The decomposition changes the floating-point summation order (split-K
//    pieces are combined in a fixed order), so batch invariance requires that
//    the same rows be reduced the same way whether they are prefilled in one
//    segment or many (the out-of-tree test_prefix_cache compares 14 cases
//    bitwise). It is
//    keyed by the weight shape class (quant type, M, blocks_per_row) and
//    never by n.
//  * J selects the token-tile width only. Under the tiled decomposition the
//    fixed split-K pieces and the K-reduction order are independent of it, and
//    every candidate writes the same bytes (out-of-tree test_cuda_quant:
//    "mmq tiled J
//    candidates write identical output"). A numerics-neutral knob may
//    therefore be chosen per token-count bucket without weakening batch
//    invariance -- and it must be, because the tile that wins at prefill
//    scale (J=128 at the DiT's 4113 tokens) loses to a narrow one at
//    continuation scale. The bucket is a fixed 2x ladder (mmq_n_bucket), not
//    the live n, so a class has at most kMmqBucketCount tile entries and
//    every call resolves to exactly one. Under stream-k J moves the split
//    geometry and hence the rounding (the test only guarantees closeness, not
//    identity), so it stays class-wide there.
//
// The search runs on the first call for a class outside graph capture (host
// timing is illegal while capturing) and only at a batch large enough to fill
// the device (kMmqDecompProbeN): below that the class keeps the heuristic and
// its policy decomposition without storing anything, so a decode-first session
// cannot pin a decode-scale tile onto a later prefill. Inside a capture the
// cached class entry, or the heuristic + class policy when none exists, is
// used. The class record is written by the first probe; later buckets add
// only their own tile, so entering a new bucket costs one J sweep, not the
// decomposition search again.
//
// The class record also carries the continuation tile, measured at a fixed
// probe shape (kMmqSmallProbeN = 64 columns of the same launch). The split
// exists because a tile wide enough for n=512 wastes most of its columns at
// continuation scale (n=64: 1769 tok/s with the class prefill tile vs 2712
// with upstream's rule; reuse 512+64 78.1 vs 66.1 ms), and a static
// small-batch rule still left 1.8% on that metric against the step-7
// per-call tuning. It is measured at a fixed width, so it is class-wide like
// the decomposition.
//
// A tile or decomposition other than the default replaces it only when it
// wins by more than the switch margin (kMmqTileSwitchMargin /
// kMmqDecompSwitchMargin). The decomposition default keeps the measured 3050
// behaviour (tiled) on this GPU.
// SONICBOOM_MMQ_J=<J> pins a tile width (A/B and the unit test);
// SONICBOOM_MMQ_DECOMP=tiled|stream_k pins the decomposition (the `mmq-decomp`
// ablation group) and limits the search to that decomposition;
// SONICBOOM_FEATURE_DISABLE=autotune turns the search off (ablation group
// `autotune`).
constexpr int kMmqTuneJs[] = {8,  16,  24,  32,  40,  48,  56,  64,
                              72, 80,  88,  96, 104, 112, 120, 128};
constexpr std::size_t kMmqTuneKeyCap = 64;
constexpr int kMmqDecompProbeN = 128;
// The tuner also measures every tile at this fixed continuation width, so the
// class entry carries a small-batch tile derived from a fixed probe shape
// rather than from whichever short batch happens to arrive first.
constexpr int kMmqSmallProbeN = 64;
// Token-count buckets for the numerics-neutral tile: bucket b covers
// [kMmqDecompProbeN << b, kMmqDecompProbeN << (b+1)); the last is open-ended.
// Fixed constants (never derived from a live n), so every n maps to exactly
// one bucket and a class has a bounded number of entries.
constexpr int kMmqBucketCount = 8;

int mmq_n_bucket(int n) {
  int b = 0;
  long long hi = 2LL * kMmqDecompProbeN;
  while (n >= hi && b + 1 < kMmqBucketCount) {
    ++b;
    hi <<= 1;
  }
  return b;
}
constexpr double kMmqDecompSwitchMargin = 0.03;
constexpr double kMmqTileSwitchMargin = 0.03;

int mmq_j_override() {
  const char* e = std::getenv("SONICBOOM_MMQ_J");
  if (e == nullptr) return 0;
  const int x = std::atoi(e);
  for (int J : kMmqTuneJs)
    if (x == J) return x;
  return 0;
}

// SONICBOOM_MMQ_DECOMP: pin the decomposition for A/B ablation. Anything but
// the two exact strings leaves the plan's choice in force.
MmqDecomp mmq_decomp_override() {
  const char* e = std::getenv("SONICBOOM_MMQ_DECOMP");
  if (e == nullptr) return MmqDecomp::Auto;
  if (std::strcmp(e, "tiled") == 0) return MmqDecomp::Tiled;
  if (std::strcmp(e, "stream_k") == 0) return MmqDecomp::StreamK;
  return MmqDecomp::Auto;
}

// Cached SM count. 1 when the query fails, which makes every geometry a pure
// tiling one (ntiles blocks, no fixup): the pre-stream-k behaviour.
int mmq_sm_count() noexcept {
  static const int n = [] {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) !=
        cudaSuccess)
      return 1;
    return v > 0 ? v : 1;
  }();
  return n;
}

// The class policy is tiled. The fixed split-K schedule is correct and
// batch-invariant, but on the target GPU (RTX 3050, sm_86, 20 SMs) it is slower
// at every measured batch size with this runtime's already-wide tiled launch:
// Gemma pp512 1741 vs 1765 tok/s (-1.4%), Qwen pp512 12750 vs 13730 (-7.3%),
// Qwen n=64 10896 vs 10932 (tie), n=128/256 -5.7%/-6.1% (3 runs each, 2026-10-
// 18, measurement script /tmp/d3-s1-decomp-ab.md). The decomposition must be
// chosen from the weight shape only (batch invariance), so there is no
// shape/batch class in which selecting split-K would help a canonical metric.
// This function is the plan's default annotation; the per-GPU tuner
// (mmq_j_select) times stream-k as the alternative candidate for each class
// and may replace this default only on a > 3% win, so on this GPU it keeps
// tiled. Stream-k stays reachable through SONICBOOM_MMQ_DECOMP=stream_k for A/B
// and is exercised by the out-of-tree test_cuda_quant.
MmqDecomp mmq_class_decomp(uint64_t rows, uint64_t cols,
                           QuantType type) noexcept {
  (void)rows;
  (void)cols;
  (void)type;
  return MmqDecomp::Tiled;
}

namespace {

// Auto resolves to the class policy (tiled). Batch size deliberately does not
// enter: the decomposition changes the floating-point summation order, so a
// choice that moved with n would make prefix-cache reuse diverge from a full
// prefill.
template <int Type>
MmqDecomp mmq_resolve_decomp(MmqDecomp requested, int M, int bpr) {
  (void)M;
  (void)bpr;
  if (requested != MmqDecomp::Auto) return requested;
  return MmqDecomp::Tiled;
}

// The shape class: weight shape + quant type. Deliberately no n and no
// requested decomposition -- the class is what makes the stored choice, in
// particular the numerics-bearing decomposition, independent of the batch
// (see the comment block at the top of this tuner).
struct MmqClassKey {
  int type;
  int rows;
  int bpr;
  bool operator==(const MmqClassKey&) const = default;
};

struct MmqClassKeyHash {
  std::size_t operator()(const MmqClassKey& k) const noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    h ^= std::uint64_t(std::uint32_t(k.type)) * 0xC2B2AE3D27D4EB4Full;
    h ^= std::uint64_t(std::uint32_t(k.rows)) * 0x165667B19E3779F9ull;
    h ^= std::uint64_t(std::uint32_t(k.bpr)) * 0x9E3779B185EBCA87ull;
    return std::size_t(h ^ (h >> 29));
  }
};

// A numerics-neutral tile: the same class plus the token-count bucket it was
// measured in. bucket == -1 is the class-wide tile used under stream-k, whose
// J changes the reduction rounding and so must not follow n.
struct MmqTileKey {
  int type;
  int rows;
  int bpr;
  int bucket;
  bool operator==(const MmqTileKey&) const = default;
};

struct MmqTileKeyHash {
  std::size_t operator()(const MmqTileKey& k) const noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    h ^= std::uint64_t(std::uint32_t(k.type)) * 0xC2B2AE3D27D4EB4Full;
    h ^= std::uint64_t(std::uint32_t(k.rows)) * 0x165667B19E3779F9ull;
    h ^= std::uint64_t(std::uint32_t(k.bpr)) * 0x9E3779B185EBCA87ull;
    h ^= std::uint64_t(std::uint32_t(k.bucket)) * 0x27D4EB2F165667C5ull;
    return std::size_t(h ^ (h >> 29));
  }
};

// The tuner's result for a call: the tile J, the decomposition, and the
// continuation J measured at the fixed small probe width (0 when unknown).
struct MmqChoice {
  int j;
  MmqDecomp decomp;
  int j_small = 0;
};

// Class-wide facts: the numerics-bearing decomposition and the fixed-width
// continuation tile.
struct MmqClassChoice {
  MmqDecomp decomp;
  int j_small = 0;
};

std::mutex g_mmq_j_mutex;
std::unordered_map<MmqClassKey, MmqClassChoice, MmqClassKeyHash> g_mmq_class;
std::unordered_map<MmqTileKey, int, MmqTileKeyHash> g_mmq_tile;

// Scratch for the fixed split-K partials (one J*I block per work unit; see
// split_k_scratch_floats). Grown, never shrunk.
void* g_mmq_fixup = nullptr;
size_t g_mmq_fixup_bytes = 0;

template <int Type, int J>
void mmq_launch_one(MmqDecomp decomp, const char* w, const int* y, float* dst,
                    int M, int n, int bpr, cudaStream_t stream) {
  if (decomp == MmqDecomp::StreamK) {
    const int nsm = mmq_sm_count();
    const int parts = mmq::split_k_parts(M, bpr, mmq::qk_of<Type>(), nsm);
    if (parts >= 2) {
      const size_t bytes =
          size_t(mmq::split_k_scratch_floats(M, n, J, parts)) * sizeof(float);
      float* tmp =
          static_cast<float*>(grow_scratch(g_mmq_fixup, g_mmq_fixup_bytes, bytes));
      if (tmp) {
        mmq::launch_mul_mat_q_split_k<Type, J>(w, y, dst, tmp, M, n, bpr, nsm,
                                               parts, stream);
        return;
      }
    }
  }
  mmq::launch_mul_mat_q<Type, J>(w, y, dst, M, n, bpr, stream);
}

template <int Type>
void mmq_launch(int J, MmqDecomp decomp, const char* w, const int* y, float* dst,
                int M, int n, int bpr, cudaStream_t stream) {
  switch (J) {
    case 8:   mmq_launch_one<Type, 8>  (decomp, w, y, dst, M, n, bpr, stream); break;
    case 16:  mmq_launch_one<Type, 16> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 24:  mmq_launch_one<Type, 24> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 32:  mmq_launch_one<Type, 32> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 40:  mmq_launch_one<Type, 40> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 48:  mmq_launch_one<Type, 48> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 56:  mmq_launch_one<Type, 56> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 64:  mmq_launch_one<Type, 64> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 72:  mmq_launch_one<Type, 72> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 80:  mmq_launch_one<Type, 80> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 88:  mmq_launch_one<Type, 88> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 96:  mmq_launch_one<Type, 96> (decomp, w, y, dst, M, n, bpr, stream); break;
    case 104: mmq_launch_one<Type, 104>(decomp, w, y, dst, M, n, bpr, stream); break;
    case 112: mmq_launch_one<Type, 112>(decomp, w, y, dst, M, n, bpr, stream); break;
    case 120: mmq_launch_one<Type, 120>(decomp, w, y, dst, M, n, bpr, stream); break;
    case 128: mmq_launch_one<Type, 128>(decomp, w, y, dst, M, n, bpr, stream); break;
    default:  mmq_launch_one<Type, 128>(decomp, w, y, dst, M, n, bpr, stream); break;
  }
}

// Disk keys. c6: the decomposition and the continuation tile moved to the
// class record and J became a per-bucket tile record, so a c5 entry can serve
// as neither.
std::string mmq_class_disk_key(int type, int M, int bpr) {
  return std::string("c6:t") + std::to_string(type) + "-M" + std::to_string(M) +
         "-bpr" + std::to_string(bpr);
}

std::string mmq_tile_disk_key(int type, int M, int bpr, int bucket) {
  std::string key = mmq_class_disk_key(type, M, bpr);
  key += bucket < 0 ? "-nk" : "-n" + std::to_string(bucket);
  return key;
}

template <int Type>
MmqChoice mmq_j_select(const char* w, const int* y, float* dst, int M, int n,
                       int bpr, MmqDecomp requested, cudaStream_t stream) {
  // The env switch is an ablation override of the plan's class decision; the
  // plan annotation itself is only the default candidate the tuner may
  // replace (by more than kMmqDecompSwitchMargin).
  const MmqDecomp env = mmq_decomp_override();
  const bool decomp_pinned = env != MmqDecomp::Auto;
  const MmqDecomp want = decomp_pinned ? env : requested;

  const int heuristic = mmq::select_J(n);
  const MmqDecomp policy = mmq_resolve_decomp<Type>(want, M, bpr);
  const MmqChoice fallback{heuristic, policy};

  const int forced = mmq_j_override();
  if (forced != 0) return MmqChoice{forced, policy};
  // Canonical numerics: the policy decomposition and upstream's J rule, no
  // tune record read or written.
  if (::sonicboom::tune::canonical()) return fallback;
  // Fixed numerics: the shipped table's answer for (class / n-bucket, arch),
  // with canonical's values as the one fixed fallback when it has none. Never
  // timed, never stored (the offline tuner is the only writer).
  if (::sonicboom::tune::numerics_fixed()) {
    MmqClassChoice cls{policy, 0};
    if (!decomp_pinned) {
      std::map<std::string, int> rec;
      if (::sonicboom::tune::canonical_record(
              "mmq-j", mmq_class_disk_key(Type, M, bpr), rec)) {
        const auto dt = rec.find("decomp");
        if (dt != rec.end() && dt->second >= int(MmqDecomp::Tiled) &&
            dt->second <= int(MmqDecomp::StreamK)) {
          cls.decomp = static_cast<MmqDecomp>(dt->second);
          const auto st = rec.find("j_small");
          cls.j_small = st != rec.end() ? st->second : 0;
        }
      }
    }
    int tile_j = heuristic;
    if (n >= kMmqDecompProbeN) {
      const int bucket =
          cls.decomp == MmqDecomp::StreamK ? -1 : mmq_n_bucket(n);
      std::map<std::string, int> rec;
      if (::sonicboom::tune::canonical_record(
              "mmq-j", mmq_tile_disk_key(Type, M, bpr, bucket), rec)) {
        const auto jt = rec.find("j");
        bool valid_j = false;
        if (jt != rec.end())
          for (int J : kMmqTuneJs) valid_j = valid_j || (J == jt->second);
        if (valid_j) tile_j = jt->second;
      }
    }
    MmqChoice c{n >= kMmqDecompProbeN
                    ? tile_j
                    : (cls.j_small > 0 ? cls.j_small : heuristic)};
    c.decomp = cls.decomp;
    c.j_small = cls.j_small;
    return c;
  }
  if (runtime::feature_disabled(runtime::Feature::Autotune)) return fallback;
  const long long build_fp = ::sonicboom::tune::build_fingerprint_key();

  // The probe-scale tile is applied only at the probe scale and above. Below
  // it, upstream's per-call rule (select_J(n)) applies -- a wide tile computes
  // up to twice the requested columns at continuation scale (measured: reuse
  // 512+64 78.1 ms with the class tile vs 66.1 ms with upstream's, n=64
  // prefill 1769 vs 2712 tok/s). The class keeps its fixed-width continuation
  // tile for that regime. J is numerics-neutral under tiled (the out-of-tree
  // test_cuda_quant:
  // "mmq tiled J candidates write identical output"), which is what lets the
  // probe tile follow the token-count bucket; the decomposition stays
  // class-wide for every n.
  const bool probe_scale = n >= kMmqDecompProbeN;
  const MmqClassKey key{Type, M, bpr};

  // Class-wide facts: the decomposition and the continuation tile.
  bool have_class = false;
  MmqClassChoice cls{policy, 0};
  {
    std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
    if (const auto it = g_mmq_class.find(key); it != g_mmq_class.end()) {
      cls = it->second;
      have_class = true;
    }
  }
  if (!have_class) {
    const std::map<std::string, int> cached = ::sonicboom::tune::lookup(
        "mmq-j", mmq_class_disk_key(Type, M, bpr), build_fp,
        __builtin_FUNCTION());
    const auto dt = cached.find("decomp");
    const auto st = cached.find("j_small");
    if (dt != cached.end() && dt->second >= int(MmqDecomp::Tiled) &&
        dt->second <= int(MmqDecomp::StreamK)) {
      const int j_small = st != cached.end() ? st->second : 0;
      cls = MmqClassChoice{static_cast<MmqDecomp>(dt->second), j_small};
      have_class = true;
      std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
      g_mmq_class.emplace(key, cls);
    }
  }

  // The decomposition a stored tile belongs to. The env pin wins (ablation);
  // otherwise the record's class-wide choice stands.
  const MmqDecomp active = decomp_pinned ? policy : cls.decomp;
  // A tiled tile is numerics-neutral and may follow the bucket; a stream-k
  // tile is not, so it keeps one class-wide entry.
  const int bucket =
      active == MmqDecomp::StreamK ? -1 : mmq_n_bucket(n);

  int tile_j = heuristic;
  bool have_tile = false;
  if (probe_scale) {
    const MmqTileKey tkey{Type, M, bpr, bucket};
    {
      std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
      if (const auto it = g_mmq_tile.find(tkey); it != g_mmq_tile.end()) {
        tile_j = it->second;
        have_tile = true;
      }
    }
    if (!have_tile) {
      const std::map<std::string, int> cached = ::sonicboom::tune::lookup(
          "mmq-j", mmq_tile_disk_key(Type, M, bpr, bucket), build_fp,
          __builtin_FUNCTION());
      const auto jt = cached.find("j");
      if (jt != cached.end()) {
        bool valid_j = false;
        for (int J : kMmqTuneJs) valid_j = valid_j || (J == jt->second);
        if (valid_j) {
          tile_j = jt->second;
          have_tile = true;
          std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
          g_mmq_tile.emplace(tkey, tile_j);
        }
      }
    }
  }

  const auto compose = [&](int j_probe) -> MmqChoice {
    MmqChoice c{probe_scale ? j_probe
                            : (cls.j_small > 0 ? cls.j_small : heuristic)};
    c.decomp = active;
    c.j_small = cls.j_small;
    return c;
  };
  if (have_class && (!probe_scale || have_tile)) return compose(tile_j);
  if (!probe_scale) return compose(heuristic);

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone)
    return compose(heuristic);

  // Do not pin a class from a batch too small to fill the device (handled
  // above by the regime); the class record is stored for every later n.
  if (!have_class) {
    std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
    if (g_mmq_class.size() >= kMmqTuneKeyCap) return fallback;
  }

  // Candidate set: upstream's mmq_x values (every multiple of 8, the whole
  // non-fallback Ampere J set) x the decomposition. The first sweep for a
  // class also times the alternative decomposition (a pinned decomposition
  // times only itself; stream-k that degenerates to one part is the tiled
  // kernel bit for bit, so that duplicate is skipped). A later bucket re-uses
  // the class decomposition and sweeps only its own tile.
  MmqDecomp candidates[2];
  int ncandidates = 0;
  if (have_class) {
    candidates[ncandidates++] = active;
  } else {
    candidates[ncandidates++] = policy;
    if (!decomp_pinned) {
      const MmqDecomp other =
          policy == MmqDecomp::StreamK ? MmqDecomp::Tiled : MmqDecomp::StreamK;
      const bool other_is_kernel =
          other != MmqDecomp::StreamK ||
          mmq::split_k_parts(M, bpr, mmq::qk_of<Type>(), mmq_sm_count()) >= 2;
      if (other_is_kernel) candidates[ncandidates++] = other;
    }
  }

  const bool verbose = std::getenv("SONICBOOM_AUTOTUNE_VERBOSE") != nullptr;
  cudaEvent_t begin{}, end{};
  if (cudaEventCreate(&begin) != cudaSuccess ||
      cudaEventCreate(&end) != cudaSuccess) {
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    return fallback;
  }
  auto time_one = [&](int J, MmqDecomp decomp, int nn) -> float {
    mmq_launch<Type>(J, decomp, w, y, dst, M, nn, bpr, stream);  // warm-up
    if (cudaEventRecord(begin, stream) != cudaSuccess) return -1.0f;
    constexpr int kReps = 2;
    for (int r = 0; r < kReps; ++r)
      mmq_launch<Type>(J, decomp, w, y, dst, M, nn, bpr, stream);
    if (cudaEventRecord(end, stream) != cudaSuccess) return -1.0f;
    if (cudaEventSynchronize(end) != cudaSuccess) {
      (void)cudaGetLastError();
      return -1.0f;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, begin, end) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
      (void)cudaGetLastError();
      return -1.0f;
    }
    return ms;
  };

  if (!have_class)
    tune::trace_event("measure", "mmq-j", mmq_class_disk_key(Type, M, bpr),
                      std::to_string(build_fp), __builtin_FUNCTION());
  tune::trace_event("measure", "mmq-j",
                    mmq_tile_disk_key(Type, M, bpr, bucket),
                    std::to_string(build_fp), __builtin_FUNCTION());

  const int heuristic_small = mmq::select_J(kMmqSmallProbeN);
  int cand_j[2] = {heuristic, heuristic};
  int cand_j_small[2] = {heuristic_small, heuristic_small};
  float cand_ms[2] = {0.0f, 0.0f};
  float cand_ms_small[2] = {0.0f, 0.0f};
  float heur_ms[2] = {0.0f, 0.0f};
  float heur_ms_small[2] = {0.0f, 0.0f};
  bool cand_have[2] = {false, false};
  bool cand_have_small[2] = {false, false};
  bool heur_have[2] = {false, false};
  bool heur_have_small[2] = {false, false};
  for (int c = 0; c < ncandidates; ++c) {
    const MmqDecomp decomp = candidates[c];
    for (int J : kMmqTuneJs) {
      const float ms = time_one(J, decomp, n);
      // The same tile at the fixed continuation width: dst has at least
      // kMmqDecompProbeN columns at this point, so writing
      // kMmqSmallProbeN columns is in bounds and touches only the columns the
      // following real launch would rewrite anyway. It is class-wide, so a
      // later bucket does not measure it again.
      const float ms_small =
          have_class ? -1.0f : time_one(J, decomp, kMmqSmallProbeN);
      if (ms >= 0.0f) {
        if (J == heuristic) {
          heur_ms[c] = ms;
          heur_have[c] = true;
        }
        if (!cand_have[c] || ms < cand_ms[c]) {
          cand_ms[c] = ms;
          cand_j[c] = J;
          cand_have[c] = true;
        }
      }
      if (ms_small >= 0.0f) {
        if (J == heuristic_small) {
          heur_ms_small[c] = ms_small;
          heur_have_small[c] = true;
        }
        if (!cand_have_small[c] || ms_small < cand_ms_small[c]) {
          cand_ms_small[c] = ms_small;
          cand_j_small[c] = J;
          cand_have_small[c] = true;
        }
      }
    }
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  if (!cand_have[0]) return fallback;

  // Per decomposition, the upstream rule at the probe shape is the default and
  // a different tile replaces it only on a clear win. Two reps can resolve a
  // few percent at best, and a narrow, noisy "win" at one n is exactly what
  // would be carried to every other n of the class.
  int chosen_j[2] = {heuristic, heuristic};
  int chosen_j_small[2] = {heuristic_small, heuristic_small};
  float chosen_ms[2] = {0.0f, 0.0f};
  for (int c = 0; c < ncandidates; ++c) {
    if (!cand_have[c]) continue;
    if (heur_have[c] &&
        cand_ms[c] < heur_ms[c] * (1.0f - float(kMmqTileSwitchMargin))) {
      chosen_j[c] = cand_j[c];
      chosen_ms[c] = cand_ms[c];
    } else {
      chosen_j[c] = heuristic;
      chosen_ms[c] = heur_have[c] ? heur_ms[c] : cand_ms[c];
    }
    // No switch margin for the continuation tile: it is measured at exactly
    // the width it is applied to (unlike the prefill tile, whose win has to
    // survive transfer to other n), and the step-7 per-call tuner's margin-free
    // pick is what this reproduces. The 3% margin here cost 0.7% on reuse.
    if (cand_have_small[c]) chosen_j_small[c] = cand_j_small[c];
  }

  int best_c = 0;
  float best_ms = chosen_ms[0];
  for (int c = 1; c < ncandidates; ++c) {
    // The policy decomposition keeps its place unless the alternative wins by
    // more than the switch margin; the 3050 measures tiled faster everywhere,
    // so in practice this only guards against noise flipping the choice (and
    // with it the summation order) between runs.
    if (cand_have[c] &&
        chosen_ms[c] < best_ms * (1.0f - float(kMmqDecompSwitchMargin))) {
      best_c = c;
      best_ms = chosen_ms[c];
    }
  }
  const MmqDecomp chosen_decomp = candidates[best_c];
  const int best_small = have_class
                             ? cls.j_small
                             : (cand_have_small[best_c]
                                    ? chosen_j_small[best_c]
                                    : 0);
  const MmqChoice best{chosen_j[best_c], chosen_decomp, best_small};

  // The class record is written once; the tile record of the bucket this call
  // probed in is written on every sweep.
  const int record_bucket =
      chosen_decomp == MmqDecomp::StreamK ? -1 : mmq_n_bucket(n);
  if (!have_class) {
    ::sonicboom::tune::store(
        "mmq-j", mmq_class_disk_key(Type, M, bpr),
        {{"decomp", int(chosen_decomp)},
         {"j_small", best.j_small},
         {"k", int(build_fp)}},
        build_fp);
    std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
    g_mmq_class.emplace(key, MmqClassChoice{chosen_decomp, best.j_small});
  }
  ::sonicboom::tune::store(
      "mmq-j", mmq_tile_disk_key(Type, M, bpr, record_bucket),
      {{"j", best.j}, {"k", int(build_fp)}}, build_fp);
  {
    std::lock_guard<std::mutex> lk(g_mmq_j_mutex);
    g_mmq_tile.emplace(MmqTileKey{Type, M, bpr, record_bucket}, best.j);
  }
  if (verbose) {
    std::fprintf(stderr,
                 "[autotune] mmq type=%d M=%d bpr=%d (probe n=%d, bucket %d) "
                 "decomp=%s J=%d %.3f ms, small J=%d (heuristic %d/%d); "
                 "%s J=%d %.3f ms, small J=%d\n",
                 Type, M, bpr, n, record_bucket,
                 best.decomp == MmqDecomp::StreamK ? "stream_k" : "tiled",
                 best.j, best_ms, best.j_small, heuristic, heuristic_small,
                 ncandidates > 1
                     ? (candidates[1] == MmqDecomp::StreamK ? "stream_k"
                                                            : "tiled")
                     : "none",
                 chosen_j[1], chosen_ms[1], chosen_j_small[1]);
  }
  return best;
}

}  // namespace

template <int Type>
bool mul_mat_q_tuned(const char* w, const int* y, float* dst, int M, int n,
                     int bpr, MmqDecomp decomp, cudaStream_t stream) {
  const MmqChoice c = mmq_j_select<Type>(w, y, dst, M, n, bpr, decomp, stream);
  mmq_launch<Type>(c.j, c.decomp, w, y, dst, M, n, bpr, stream);
  return true;
}

// Lazily create the process-wide cuBLAS handle and its stream-capture workspace.
// Returns nullptr on failure (the caller falls back to the dp4a batched path).
cublasHandle_t cublas_handle() {
  std::lock_guard<std::mutex> lk(g_cublas_mutex);
  if (!g_cublas_handle) {
    if (cublasCreate(&g_cublas_handle) != CUBLAS_STATUS_SUCCESS) {
      g_cublas_handle = nullptr;
      return nullptr;
    }
    if (cudaMalloc(&g_cublas_workspace, kCublasWorkspaceBytes) == cudaSuccess) {
      cublasSetWorkspace(g_cublas_handle, g_cublas_workspace,
                         kCublasWorkspaceBytes);
      planner::device::note_external("cublas-workspace", kCublasWorkspaceBytes,
                                     true);
    }
  }
  return g_cublas_handle;
}

// Which quant types' gemv kernels carry the optional epilogue operands (`bias`
// and `add`, the latter first, of the warp-per-row mmvq kernels). Types outside
// this set run without an epilogue, so a caller that must add a bias or a
// residual either falls back to a separate elementwise kernel or declines the
// fusion.
// Ablation for the Q6_K epilogue (G1): SONICBOOM_GEMV_Q6K_EPILOGUE=0 reports
// Q6_K unsupported again, so the projection runs the plain gemv followed by
// the separate add_bias/add kernels — the pre-G1 launch sequence. Read once,
// like the other backend switches.
static bool gemv_q6k_epilogue_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SONICBOOM_GEMV_Q6K_EPILOGUE");
    return !(e && std::string_view(e) == "0");
  }();
  return enabled;
}

bool gemv_bias_epilogue_supported(QuantType qt) {
  switch (qt) {
    case QuantType::Q3_K:
    case QuantType::Q4_K:
    case QuantType::Q5_K:
    case QuantType::Q5_0:
    case QuantType::Q8_0:
    case QuantType::Q4_0:
    case QuantType::IQ3_XXS:
    case QuantType::IQ3_S:
    case QuantType::IQ2_S:
      return true;
    case QuantType::Q6_K:
      return gemv_q6k_epilogue_enabled();
    default:
      return false;
  }
}

// The warp-per-row dp4a gemv against a *pre-quantized* q8_1 activation. Shared
// by launch_gemv_q8_1 (quantize + gemv in one call) and gemv_q8_1_dev (the
// quantize-once path, where the activation is already a q8_1 tensor).
// `bias` (a bound weight) and `add` (a device activation: the residual of a
// folded `Add(proj, residual)`) are the optional [num_rows] epilogue operands,
// applied in that order; the caller must pass null for a type where
// gemv_bias_epilogue_supported() is false.
// One q8_1 warp-per-row launch with `warps` rows per block. Each row is
// computed entirely by its own warp (row = blockIdx.y * blockDim.y +
// threadIdx.y, reduction by __shfl_down within that warp), so blockDim.y
// selects only how many rows share a block: the per-row arithmetic, and
// therefore every output byte, is independent of it.
static void launch_gemv_q8_1_rows(QuantType qt, const uint8_t* wp,
                                  const q8_1::block_q8_1* xq, float* yp,
                                  int blocks_per_row, int num_rows,
                                  const float* bias, const float* add,
                                  int warps) {
  const dim3 block(32, warps);
  const dim3 grid(1, (num_rows + warps - 1) / warps);
  switch (qt) {
    case QuantType::Q3_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q3_K_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q3_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q4_K_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q4_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q5_K_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q5_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q6_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q6_K_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q6_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q5_0:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q5_0_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q5_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q8_0:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q8_0_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q8_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q4_0_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_q4_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH(q8_1::gemv_iq3_xxs_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_iq3_xxs_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH(q8_1::gemv_iq3_s_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_iq3_s_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH(q8_1::gemv_iq2_s_q8_1, grid, block, 0, cur_stream());
      q8_1::gemv_iq2_s_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, num_rows, bias, add);
      break;
    case QuantType::IQ4_NL:
      break;  // no q8_1 gemv kernel
  }
}

// Forward declaration: defined below with the verify batched launcher.
void launch_gemv_q8_1_batched(QuantType qt, int wp, const uint8_t* wp_w,
                              const q8_1::block_q8_1* xq, float* yp,
                              int blocks_per_row, int num_rows, int n,
                              const float* bias, const float* add);

// --- decode gemv warps-per-row (WP = 1, 2, 4) --------------------------------
//
// The n == 1 decode gemv uses the same block-split WP geometry as the verify
// block-split kernels in mmvq_q8_1.cuh: WP warps cooperate on one row, each
// walks its block subset, and the WP partials combine in the fixed order
// 0..WP-1. WP = 1 is the untouched reference kernel (bit-identical to the
// canonical table). On a device covered by the canonical table
// (tune::numerics_fixed()) auto keeps WP = 1 without measuring or storing, so
// the canonical numerics stay byte-identical; on an uncovered device the
// tuner times WP in {1, 2, 4} once per (type, rows, cols) at model load and
// stores the pick in decode-gemv-wp.json. The SM-aware gate evaluates a shape
// only when the default 8-warp-per-block grid underfills the device
// (rows / 8 < 4 * SM count) and there are enough weight blocks per row for the
// split to have work (blocks_per_row >= 8).
// SONICBOOM_DECODE_GEMV_WP=auto|1|2|4 overrides the selection (1/2/4 pin the
// split for A/B runs and ignore the tune table).
namespace {

constexpr int kDecodeWpMeasured[] = {1, 2, 4};
constexpr int kDecodeWpTimed = 7;
constexpr int kDecodeWpWarm = 3;

bool decode_gemv_wp_supported(QuantType qt) {
  switch (qt) {
    case QuantType::Q3_K:
    case QuantType::Q4_K:
    case QuantType::Q5_K:
    case QuantType::Q6_K:
    case QuantType::Q5_0:
    case QuantType::Q8_0:
      return true;
    default:
      return false;
  }
}

int decode_gemv_wp_env() {
  static const int v = [] {
    const char* e = std::getenv("SONICBOOM_DECODE_GEMV_WP");
    if (!e || std::string_view(e) == "auto") return 0;
    if (std::string_view(e) == "1") return 1;
    if (std::string_view(e) == "2") return 2;
    if (std::string_view(e) == "4") return 4;
    std::fprintf(stderr,
                 "SONICBOOM_DECODE_GEMV_WP: '%s' is not auto/1/2/4; using "
                 "auto\n",
                 e);
    return 0;
  }();
  return v;
}

bool decode_wp_launchable(int rows, int wp) {
  if (wp == 1) return true;
  return (rows + (8 / wp) - 1) / (8 / wp) <= 65535;
}

std::string decode_wp_type_name(QuantType qt) {
  const QuantTypeInfo* info = quant_type_info(qt);
  return info ? info->name : "unknown";
}

std::string decode_wp_slot_name(int slot) {
  switch (slot) {
    case q8_1::kSlotQ5_0: return "q5_0";
    case q8_1::kSlotQ8_0: return "q8_0";
    case q8_1::kSlotQ3_K: return "q3_K";
    case q8_1::kSlotQ4_K: return "q4_K";
    case q8_1::kSlotQ5_K: return "q5_K";
    case q8_1::kSlotQ6_K: return "q6_K";
    case q8_1::kSlotIQ3_XXS: return "iq3_xxs";
    case q8_1::kSlotIQ3_S: return "iq3_s";
    case q8_1::kSlotIQ2_S: return "iq2_s";
    default: return "unknown";
  }
}

std::string decode_wp_key(QuantType qt, int rows, int cols) {
  return "decode-gemv-wp|" + decode_wp_type_name(qt) + "|" +
         std::to_string(rows) + "x" + std::to_string(cols);
}

std::string decode_wp_group_key(const int* slot_types, const int* rows,
                                int count, int cols) {
  std::string key = "decode-gemv-wp|g:";
  for (int i = 0; i < count; ++i) {
    if (i) key += "+";
    key += decode_wp_slot_name(slot_types[i]);
  }
  key += "|";
  for (int i = 0; i < count; ++i) {
    if (i) key += ",";
    key += std::to_string(rows[i]);
  }
  key += "x" + std::to_string(cols);
  return key;
}

uint64_t decode_wp_fnv(std::string_view s) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 0x100000001b3ull;
  }
  return h;
}

int decode_wp_build_hash(std::string_view build_id) {
  const uint64_t h = decode_wp_fnv(build_id);
  return int(static_cast<uint32_t>(h ^ (h >> 32)));
}

std::mutex g_decode_wp_mutex;
std::map<std::string, int> g_decode_wp;  // key -> chosen WP, per process
std::string g_decode_wp_build_id;

int decode_wp_map_get(const std::string& key, int* wp) {
  std::lock_guard<std::mutex> lk(g_decode_wp_mutex);
  const auto it = g_decode_wp.find(key);
  if (it == g_decode_wp.end()) return 0;
  *wp = it->second;
  return 1;
}

void decode_wp_map_set(const std::string& key, int wp) {
  std::lock_guard<std::mutex> lk(g_decode_wp_mutex);
  g_decode_wp[key] = wp;
}

void decode_wp_adopt_build_id(const char* build_id) {
  if (!build_id || !*build_id) return;
  std::lock_guard<std::mutex> lk(g_decode_wp_mutex);
  if (g_decode_wp_build_id.empty()) g_decode_wp_build_id = build_id;
}

void decode_wp_record_key(const std::string& key, int wp) {
  decode_wp_map_set(key, wp);
  if (tune::enabled() && !g_decode_wp_build_id.empty())
    tune::store("decode-gemv-wp", key,
                {{"wp", wp},
                 {"k", decode_wp_build_hash(g_decode_wp_build_id)}});
}

#define BOOM_LAUNCH_DECODE_WP_KERNEL(suffix)                                    \
  do {                                                                          \
    switch (wp_eff) {                                                           \
      case 4:                                                                   \
        BOOM_NOTE_LAUNCH_TP(                                                    \
            "q8_1::gemv_" #suffix "_q8_1_wp",                                   \
            ::sonicboom::planner::plan_detail::tp_label({{"WP", 4}}), grid,     \
            block, 0, cur_stream());                                            \
        q8_1::gemv_##suffix##_q8_1_wp<4><<<grid, block, 0, cur_stream()>>>(      \
            wp_w, xq, yp, blocks_per_row, num_rows, bias, add);                 \
        break;                                                                  \
      case 2:                                                                   \
        BOOM_NOTE_LAUNCH_TP(                                                    \
            "q8_1::gemv_" #suffix "_q8_1_wp",                                   \
            ::sonicboom::planner::plan_detail::tp_label({{"WP", 2}}), grid,     \
            block, 0, cur_stream());                                            \
        q8_1::gemv_##suffix##_q8_1_wp<2><<<grid, block, 0, cur_stream()>>>(      \
            wp_w, xq, yp, blocks_per_row, num_rows, bias, add);                 \
        break;                                                                  \
      default:                                                                  \
        break;                                                                  \
    }                                                                           \
  } while (0)

// Launch the n == 1 decode gemv with WP warps per row. WP must be 2 or 4 (the
// caller uses the reference kernel for WP = 1); a grid.y overflow falls back to
// the smaller split, then to the reference launch geometry.
static void launch_gemv_q8_1_rows_wp(QuantType qt, int wp, const uint8_t* wp_w,
                                     const q8_1::block_q8_1* xq, float* yp,
                                     int blocks_per_row, int num_rows,
                                     const float* bias, const float* add) {
  int wp_eff = (wp == 2 || wp == 4) ? wp : 1;
  while (wp_eff > 1 && !decode_wp_launchable(num_rows, wp_eff)) wp_eff /= 2;
  if (wp_eff == 1) {
    launch_gemv_q8_1_rows(qt, wp_w, xq, yp, blocks_per_row, num_rows, bias,
                          add, 8);
    return;
  }
  const int rpb = 8 / wp_eff;
  const dim3 block(32, 8);
  const dim3 grid(1, (num_rows + rpb - 1) / rpb);
  switch (qt) {
    case QuantType::Q3_K: BOOM_LAUNCH_DECODE_WP_KERNEL(q3_K); break;
    case QuantType::Q4_K: BOOM_LAUNCH_DECODE_WP_KERNEL(q4_K); break;
    case QuantType::Q5_K: BOOM_LAUNCH_DECODE_WP_KERNEL(q5_K); break;
    case QuantType::Q6_K: BOOM_LAUNCH_DECODE_WP_KERNEL(q6_K); break;
    case QuantType::Q5_0: BOOM_LAUNCH_DECODE_WP_KERNEL(q5_0); break;
    case QuantType::Q8_0: BOOM_LAUNCH_DECODE_WP_KERNEL(q8_0); break;
    default:
      launch_gemv_q8_1_rows(qt, wp_w, xq, yp, blocks_per_row, num_rows, bias,
                            add, 8);
      break;
  }
}
#undef BOOM_LAUNCH_DECODE_WP_KERNEL

#define BOOM_LAUNCH_BATCHED_WP_KERNEL(suffix)                                   \
  do {                                                                          \
    switch (wp_eff) {                                                           \
      case 4:                                                                   \
        BOOM_NOTE_LAUNCH_TP(                                                    \
            "q8_1::gemv_" #suffix "_q8_1_batched_wp",                           \
            ::sonicboom::planner::plan_detail::tp_label(                        \
                {{"T", T}, {"WP", 4}}),                                         \
            grid, block, 0, cur_stream());                                      \
        q8_1::gemv_##suffix##_q8_1_batched_wp<T, 4>                             \
            <<<grid, block, 0, cur_stream()>>>(wp_w, xq, yp, blocks_per_row,    \
                                               num_rows, n, bias, add);         \
        break;                                                                  \
      case 2:                                                                   \
        BOOM_NOTE_LAUNCH_TP(                                                    \
            "q8_1::gemv_" #suffix "_q8_1_batched_wp",                           \
            ::sonicboom::planner::plan_detail::tp_label(                        \
                {{"T", T}, {"WP", 2}}),                                         \
            grid, block, 0, cur_stream());                                      \
        q8_1::gemv_##suffix##_q8_1_batched_wp<T, 2>                             \
            <<<grid, block, 0, cur_stream()>>>(wp_w, xq, yp, blocks_per_row,    \
                                               num_rows, n, bias, add);         \
        break;                                                                  \
      default:                                                                  \
        break;                                                                  \
    }                                                                           \
  } while (0)

// Block-split batched gemv for the verify path when decode chose WP > 1: every
// position runs the same per-position partial arithmetic and fixed-order WP
// combine as the n == 1 decode kernel, so verify row p matches decode bit for
// bit (spec-identity). WP = 1 is handled by the reference launcher.
static void launch_gemv_q8_1_batched_wp(QuantType qt, int wp,
                                        const uint8_t* wp_w,
                                        const q8_1::block_q8_1* xq, float* yp,
                                        int blocks_per_row, int num_rows, int n,
                                        const float* bias = nullptr,
                                        const float* add = nullptr) {
  int wp_eff = (wp == 2 || wp == 4) ? wp : 1;
  while (wp_eff > 1 && !decode_wp_launchable(num_rows, wp_eff)) wp_eff /= 2;
  if (wp_eff == 1) {
    launch_gemv_q8_1_batched(qt, 1, wp_w, xq, yp, blocks_per_row, num_rows, n,
                             bias, add);
    return;
  }
  const int rpb = 8 / wp_eff;
  const dim3 block(32, 8);
  const dim3 grid(1, (num_rows + rpb - 1) / rpb);
  constexpr int T = q8_1::GEMV_BATCH_T;
  switch (qt) {
    case QuantType::Q3_K: BOOM_LAUNCH_BATCHED_WP_KERNEL(q3_K); break;
    case QuantType::Q4_K: BOOM_LAUNCH_BATCHED_WP_KERNEL(q4_K); break;
    case QuantType::Q5_K: BOOM_LAUNCH_BATCHED_WP_KERNEL(q5_K); break;
    case QuantType::Q6_K: BOOM_LAUNCH_BATCHED_WP_KERNEL(q6_K); break;
    case QuantType::Q5_0: BOOM_LAUNCH_BATCHED_WP_KERNEL(q5_0); break;
    case QuantType::Q8_0: BOOM_LAUNCH_BATCHED_WP_KERNEL(q8_0); break;
    default:
      launch_gemv_q8_1_batched(qt, 1, wp_w, xq, yp, blocks_per_row, num_rows,
                               n, bias, add);
      break;
  }
}
#undef BOOM_LAUNCH_BATCHED_WP_KERNEL

struct DecodeWpShape {
  QuantType qt = QuantType::Q4_K;
  int rows = 0;
  int cols = 0;
  int bpr = 0;  // weight blocks per row (cols / block size)
};

struct DecodeWpBuffers {
  void* dw = nullptr;
  void* dxq = nullptr;
  void* dy = nullptr;
};

void decode_wp_free(DecodeWpBuffers& b) {
  if (b.dy) cudaFree(b.dy);
  if (b.dxq) cudaFree(b.dxq);
  if (b.dw) cudaFree(b.dw);
  b = {};
}

bool decode_wp_alloc(const DecodeWpShape& s, DecodeWpBuffers& b) {
  const QuantTypeInfo* info = quant_type_info(s.qt);
  if (!info) return false;
  const size_t wbytes =
      size_t(s.rows) * size_t(s.bpr) * size_t(info->bytes_per_block);
  const size_t abytes = size_t(s.cols / 32) * sizeof(q8_1::block_q8_1);
  const size_t ybytes = size_t(s.rows) * sizeof(float);
  if (!mmq_probe_alloc(&b.dw, wbytes)) return false;
  if (!mmq_probe_alloc(&b.dxq, abytes)) {
    decode_wp_free(b);
    return false;
  }
  if (!mmq_probe_alloc(&b.dy, ybytes)) {
    decode_wp_free(b);
    return false;
  }
  cudaMemset(b.dw, 0, wbytes);
  cudaMemset(b.dxq, 0, abytes);
  return true;
}

double decode_wp_time_shape(const DecodeWpShape& s, int wp,
                            const DecodeWpBuffers& b) {
  const auto* dw = static_cast<const uint8_t*>(b.dw);
  const auto* dxq = static_cast<const q8_1::block_q8_1*>(b.dxq);
  auto* dy = static_cast<float*>(b.dy);
  for (int i = 0; i < kDecodeWpWarm; ++i)
    launch_gemv_q8_1_rows_wp(s.qt, wp, dw, dxq, dy, s.bpr, s.rows, nullptr,
                             nullptr);
  cudaEvent_t begin = nullptr, end = nullptr;
  if (cudaEventCreate(&begin) != cudaSuccess) return 0.0;
  if (cudaEventCreate(&end) != cudaSuccess) {
    cudaEventDestroy(begin);
    return 0.0;
  }
  double times[kDecodeWpTimed];
  for (int i = 0; i < kDecodeWpTimed; ++i) {
    times[i] = 0.0;
    cudaEventRecord(begin, cur_stream());
    launch_gemv_q8_1_rows_wp(s.qt, wp, dw, dxq, dy, s.bpr, s.rows, nullptr,
                             nullptr);
    cudaEventRecord(end, cur_stream());
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    times[i] = double(ms);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  std::sort(times, times + kDecodeWpTimed);
  return times[kDecodeWpTimed / 2];
}

int decode_wp_measure_shape(const DecodeWpShape& s, const DecodeWpBuffers& b) {
  int candidates = 0;
  for (int wp : kDecodeWpMeasured)
    if (decode_wp_launchable(s.rows, wp)) ++candidates;
  if (candidates <= 1) return 1;
  int best = 1;
  double best_ms = 0.0;
  for (int wp : kDecodeWpMeasured) {
    if (!decode_wp_launchable(s.rows, wp)) continue;
    const double ms = tune::jitter_measured_ms(
        decode_wp_time_shape(s, wp, b));
    cudaGetLastError();
    if (ms > 0.0 && (best_ms <= 0.0 || ms < best_ms * 0.98)) {
      best = wp;
      best_ms = ms;
    }
  }
  return best;
}

int decode_wp_resolve_shape(const DecodeWpShape& s, const DecodeWpBuffers& b) {
  const std::string key = decode_wp_key(s.qt, s.rows, s.cols);
  int cached = 1;
  if (decode_wp_map_get(key, &cached)) return cached;
  int chosen = 0;
  if (tune::enabled() && !g_decode_wp_build_id.empty()) {
    const auto rec = tune::lookup("decode-gemv-wp", key,
                                  decode_wp_build_hash(g_decode_wp_build_id),
                                  __builtin_FUNCTION());
    const auto wp_it = rec.find("wp");
    const auto k_it = rec.find("k");
    if (wp_it != rec.end() &&
        (wp_it->second == 1 || wp_it->second == 2 || wp_it->second == 4) &&
        k_it != rec.end() &&
        k_it->second == decode_wp_build_hash(g_decode_wp_build_id))
      chosen = wp_it->second;
  }
  if (chosen == 0) {
    tune::trace_event("measure", "decode-gemv-wp", key,
                      std::to_string(decode_wp_build_hash(g_decode_wp_build_id)),
                      __builtin_FUNCTION());
    chosen = decode_wp_measure_shape(s, b);
    if (chosen == 0) chosen = 1;
    decode_wp_record_key(key, chosen);
    return chosen;
  }
  decode_wp_map_set(key, chosen);
  return chosen;
}

// The decode WP for one projection shape: the pinned env value, otherwise the
// warm-up's pick for an uncovered device, otherwise the reference WP = 1.
int decode_gemv_wp_for(QuantType qt, int rows, int cols) {
  if (!decode_gemv_wp_supported(qt) || rows <= 0 || cols <= 0) return 1;
  const int pinned = decode_gemv_wp_env();
  if (pinned != 0) return pinned;
  if (!tune::enabled() || tune::numerics_fixed()) return 1;
  int wp = 1;
  if (decode_wp_map_get(decode_wp_key(qt, rows, cols), &wp)) return wp;
  // Uncovered shape: the hardware cost model's occupancy-derived split is the
  // deterministic fallback (no timing, no tune-table write).
  const QuantTypeInfo* info = quant_type_info(qt);
  const int block_size = info ? int(info->block_size) : 32;
  ::sonicboom::compiler::CostModelHardware hw;
  hw.sm_count = mmq_sm_count();
  const int modeled =
      ::sonicboom::compiler::CostModel(hw).choose_decode_gemv_wp(
          ::sonicboom::compiler::CostModelShape{rows, cols, 1},
          block_size > 0 ? cols / block_size : 0);
  return decode_wp_launchable(rows, modeled) ? modeled : 1;
}

// The decode WP for a sibling group (2-3 members sharing one activation).
int decode_gemv_wp_group_for(const q8_1::legacy_slot (&slots)[3], int count,
                             int blocks_per_row) {
  const int pinned = decode_gemv_wp_env();
  if (pinned != 0) return pinned;
  if (!tune::enabled() || tune::numerics_fixed()) return 1;
  int types[3] = {0, 0, 0};
  int rows[3] = {0, 0, 0};
  for (int i = 0; i < count; ++i) {
    types[i] = slots[i].type;
    rows[i] = slots[i].rows;
  }
  int wp = 1;
  if (decode_wp_map_get(
          decode_wp_group_key(types, rows, count, blocks_per_row * 32), &wp))
    return wp;
  // Uncovered group: same cost-model fallback as the single projection.
  if (count <= 0 || rows[0] <= 0) return 1;
  ::sonicboom::compiler::CostModelHardware hw;
  hw.sm_count = mmq_sm_count();
  const int modeled =
      ::sonicboom::compiler::CostModel(hw).choose_decode_gemv_wp(
          ::sonicboom::compiler::CostModelShape{rows[0], blocks_per_row * 32, 1},
          blocks_per_row);
  return decode_wp_launchable(rows[0], modeled) ? modeled : 1;
}

std::string decode_wp_model_fingerprint_holder;  // keeps symbols local-safe

}  // namespace

// Standalone decode WP warm-up: measure (or load) the split for every distinct
// projection shape the model carries that fits the SM-aware gate. A no-op on a
// canonical-numerics device, when q8_1 is unavailable, or when the debug pin is
// set. A second model load in the same process only adds its own shapes.
void warm_decode_gemv_wp(const QuantizedTensor* const* weights, size_t count,
                         const char* build_id) {
  if (!available() || !q8_1_enabled() || !weights || count == 0) return;
  if (decode_gemv_wp_env() != 0) return;
  if (!tune::enabled() || tune::numerics_fixed()) return;
  decode_wp_adopt_build_id(build_id);
  const int sms = mmq_sm_count();
  std::vector<DecodeWpShape> shapes;
  for (size_t i = 0; i < count; ++i) {
    const QuantizedTensor* w = weights[i];
    if (!w || !w->valid() || w->dims().size() != 2) continue;
    if (!decode_gemv_wp_supported(w->type())) continue;
    const int cols = int(w->dims()[0]);
    const int rows = int(w->dims()[1]);
    if (rows <= 0 || cols <= 0 || cols % 32 != 0) continue;
    const int bpr = cols / int(w->block_size());
    if (bpr < 8) continue;
    if (rows / 8 >= 4 * sms) continue;
    bool seen = false;
    for (const auto& s : shapes)
      if (s.qt == w->type() && s.rows == rows && s.cols == cols) {
        seen = true;
        break;
      }
    if (!seen) shapes.push_back({w->type(), rows, cols, bpr});
  }
  std::sort(shapes.begin(), shapes.end(),
            [](const DecodeWpShape& a, const DecodeWpShape& b) {
              return int64_t(a.rows) * a.cols > int64_t(b.rows) * b.cols;
            });
  for (const auto& s : shapes) {
    DecodeWpBuffers buf;
    if (!decode_wp_alloc(s, buf)) {
      decode_wp_record_key(decode_wp_key(s.qt, s.rows, s.cols), 1);
      decode_wp_free(buf);
      continue;
    }
    (void)decode_wp_resolve_shape(s, buf);
    decode_wp_free(buf);
  }
}

// --- SonicBoom: row-gathered lm head (grammar steps) ------------------------
// The compact logits of one decode step: compact row r carries the dense lm-head
// row idx[r].  Each kernel repeats its dense warp-per-row kernel's arithmetic
// for a row taken from the table, so every value is the dense row's value bit
// for bit; only which weight row the warp reads and where it writes differ.
namespace {

__global__ void gemv_gather_q3_K_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = lane & 15;
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_q3_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q4_K_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 144;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_q4_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q5_K_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = 2 * (lane & 15);
  const int ib = lane >> 4;
  float sum = 0.0f;
  for (int b = ib; b < blocks_per_row; b += 2) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 176;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_q5_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q6_K_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = lane;
  float sum = 0.0f;
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 210;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_q6_K_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q5_0_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  float sum = 0.0f;
  for (int b = lane; b < blocks_per_row; b += 32) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 22;
    sum += q8_1::vec_dot_q5_0_q8_1(wb, y + b);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q8_0_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  float sum = 0.0f;
  for (int b = lane; b < blocks_per_row; b += 32) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 34;
    sum += q8_1::vec_dot_q8_0_q8_1(wb, y + b);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_q4_0_q8_1(const uint8_t* __restrict__ w,
                                      const q8_1::block_q8_1* __restrict__ y,
                                      float* __restrict__ dst,
                                      int blocks_per_row,
                                      const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  float sum = 0.0f;
  for (int b = lane; b < blocks_per_row; b += 32) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 18;
    sum += q8_1::vec_dot_q4_0_q8_1(wb, y + b);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_iq3_xxs_q8_1(const uint8_t* __restrict__ w,
                                         const q8_1::block_q8_1* __restrict__ y,
                                         float* __restrict__ dst,
                                         int blocks_per_row,
                                         const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = 2 * (lane & 7);
  float sum = 0.0f;
  for (int b = lane >> 3; b < blocks_per_row; b += 4) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 98;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_iq3_xxs_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_iq3_s_q8_1(const uint8_t* __restrict__ w,
                                       const q8_1::block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row,
                                       const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = 2 * (lane & 7);
  float sum = 0.0f;
  for (int b = lane >> 3; b < blocks_per_row; b += 4) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 110;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_iq3_s_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

__global__ void gemv_gather_iq2_s_q8_1(const uint8_t* __restrict__ w,
                                       const q8_1::block_q8_1* __restrict__ y,
                                       float* __restrict__ dst,
                                       int blocks_per_row,
                                       const int* __restrict__ idx, int m) {
  const int lane = threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= m) return;
  const int row = idx[r];
  const int iqs = 2 * (lane & 7);
  float sum = 0.0f;
  for (int b = lane >> 3; b < blocks_per_row; b += 4) {
    const uint8_t* wb = w + ((size_t)row * blocks_per_row + b) * 82;
    const q8_1::block_q8_1* yb = y + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
    sum += q8_1::vec_dot_iq2_s_q8_1(wb, yb, iqs);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[r] = sum;
}

}  // namespace

// The gathered launch: one warp per compact row, block width from the shape
// class's resolved dense width (a width moves the launch geometry only).
static void launch_gemv_gather_rows(QuantType qt, const uint8_t* wp,
                                    const q8_1::block_q8_1* xq,
                                    const int* idx, float* yp,
                                    int blocks_per_row, int m, int warps) {
  const dim3 block(32, warps);
  const dim3 grid(1, (m + warps - 1) / warps);
  switch (qt) {
    case QuantType::Q3_K:
      BOOM_NOTE_LAUNCH(gemv_gather_q3_K_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q3_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(gemv_gather_q4_K_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q4_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(gemv_gather_q5_K_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q5_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q6_K:
      BOOM_NOTE_LAUNCH(gemv_gather_q6_K_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q6_K_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q5_0:
      BOOM_NOTE_LAUNCH(gemv_gather_q5_0_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q5_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q8_0:
      BOOM_NOTE_LAUNCH(gemv_gather_q8_0_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q8_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH(gemv_gather_q4_0_q8_1, grid, block, 0, cur_stream());
      gemv_gather_q4_0_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH(gemv_gather_iq3_xxs_q8_1, grid, block, 0, cur_stream());
      gemv_gather_iq3_xxs_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH(gemv_gather_iq3_s_q8_1, grid, block, 0, cur_stream());
      gemv_gather_iq3_s_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH(gemv_gather_iq2_s_q8_1, grid, block, 0, cur_stream());
      gemv_gather_iq2_s_q8_1<<<grid, block, 0, cur_stream()>>>(
          wp, xq, yp, blocks_per_row, idx, m);
      break;
  }
}

// --- resident expert-pool projection ---------------------------------------
// The same per-row lane walks and shuffle reduction as the dense q8_1 gemv
// kernels, but the weight row is chosen at runtime per (entry, row) through
// the device ids and the resident expert-pool LUT. Every warp's output is the
// dense kernel's value bit for bit; only the address of the weight row and the
// destination differ.
namespace {

struct ResidentWalkQ3_K {
  static constexpr int bytes = 110;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = lane & 15;
    const int ib = lane >> 4;
    float sum = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_q3_K_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkQ4_K {
  static constexpr int bytes = 144;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = 2 * (lane & 15);
    const int ib = lane >> 4;
    float sum = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_q4_K_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkQ5_K {
  static constexpr int bytes = 176;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = 2 * (lane & 15);
    const int ib = lane >> 4;
    float sum = 0.0f;
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_q5_K_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkQ6_K {
  static constexpr int bytes = 210;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = lane;
    float sum = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_q6_K_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkQ5_0 {
  static constexpr int bytes = 22;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    float sum = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      sum += q8_1::vec_dot_q5_0_q8_1(wb, xrow + b);
    }
    return sum;
  }
};

struct ResidentWalkQ8_0 {
  static constexpr int bytes = 34;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    float sum = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      sum += q8_1::vec_dot_q8_0_q8_1(wb, xrow + b);
    }
    return sum;
  }
};

struct ResidentWalkQ4_0 {
  static constexpr int bytes = 18;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    float sum = 0.0f;
    for (int b = lane; b < blocks_per_row; b += 32) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      sum += q8_1::vec_dot_q4_0_q8_1(wb, xrow + b);
    }
    return sum;
  }
};

struct ResidentWalkIQ3_XXS {
  static constexpr int bytes = 98;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = 2 * (lane & 7);
    float sum = 0.0f;
    for (int b = lane >> 3; b < blocks_per_row; b += 4) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_iq3_xxs_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkIQ3_S {
  static constexpr int bytes = 110;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = 2 * (lane & 7);
    float sum = 0.0f;
    for (int b = lane >> 3; b < blocks_per_row; b += 4) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_iq3_s_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

struct ResidentWalkIQ2_S {
  static constexpr int bytes = 82;
  __device__ static float dot(const uint8_t* __restrict__ wrow,
                              const q8_1::block_q8_1* __restrict__ xrow,
                              int blocks_per_row, int lane) {
    const int iqs = 2 * (lane & 7);
    float sum = 0.0f;
    for (int b = lane >> 3; b < blocks_per_row; b += 4) {
      const uint8_t* wb = wrow + (size_t)b * bytes;
      const q8_1::block_q8_1* yb =
          xrow + (size_t)b * (q8_1::QK_K / q8_1::QK8_1);
      sum += q8_1::vec_dot_iq2_s_q8_1(wb, yb, iqs);
    }
    return sum;
  }
};

template <typename Walk>
__global__ void gemv_resident_q8_1_kernel(
    const uint8_t* __restrict__ w, uint64_t slot_stride,
    const int32_t* __restrict__ lut, uint32_t key_base, uint32_t n_experts,
    const int64_t* __restrict__ ids, const q8_1::block_q8_1* __restrict__ xq,
    float* __restrict__ dst, int blocks_per_row, int xq_blocks,
    int out_rows, int xq_row_div, int total) {
  const int lane = threadIdx.x;
  const int t = blockIdx.y * blockDim.y + threadIdx.y;
  if (t >= total) return;
  const int eidx = t / out_rows;
  const int row = t - eidx * out_rows;
  const int64_t e = ids[eidx];
  int32_t slot = -1;
  if (e >= 0 && e < int64_t(n_experts)) slot = lut[key_base + uint32_t(e)];
  if (slot < 0) {
    if (lane == 0) dst[t] = 0.0f;
    return;
  }
  const uint8_t* wslot = w + (size_t)uint32_t(slot) * slot_stride;
  const uint8_t* wrow =
      wslot + (size_t)row * (size_t)blocks_per_row * (size_t)Walk::bytes;
  const q8_1::block_q8_1* xrow =
      xq + (size_t)(eidx / xq_row_div) * (size_t)xq_blocks;
  float sum = Walk::dot(wrow, xrow, blocks_per_row, lane);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) dst[t] = sum;
}

// Token-grouped resident projection: each block handles four output rows (one
// warp per row) of one work item, an expert's slice of up to kResidentGroupTile
// selection entries. The weight row is staged once into the warp's shared
// buffer and reused for every entry in the slice; each entry's dot product is
// the dense gemv's lane walk and summation order, so its output is the same
// value the per-entry resident kernel computes. The work-item loop strides by
// gridDim.y, keeping the grid bounded even when the work table is larger.
template <typename Walk>
__global__ void gemv_resident_grouped_q8_1_kernel(
    const uint8_t* __restrict__ w, uint64_t slot_stride,
    const int32_t* __restrict__ order,
    const ResidentGroupWork* __restrict__ work,
    const int32_t* __restrict__ n_work,
    const q8_1::block_q8_1* __restrict__ xq, float* __restrict__ dst,
    int blocks_per_row, int xq_blocks, int out_rows, int xq_row_div,
    int shared_stride) {
  extern __shared__ uint8_t sh_raw[];
  const int lane = threadIdx.x;
  const int row = int(blockIdx.x) * int(blockDim.y) + int(threadIdx.y);
  if (row >= out_rows) return;
  const int nw = *n_work;
  const int row_bytes = blocks_per_row * Walk::bytes;
  for (int wid = int(blockIdx.y); wid < nw; wid += int(gridDim.y)) {
    const ResidentGroupWork wi = work[wid];
    const int count = wi.count;
    if (count <= 0) continue;
    if (wi.slot < 0) {
      if (lane == 0) {
        for (int t = 0; t < count; ++t) {
          const int entry = order[wi.begin + t];
          dst[(size_t)entry * (size_t)out_rows + (size_t)row] = 0.0f;
        }
      }
      continue;
    }
    const uint8_t* wslot = w + (size_t)uint32_t(wi.slot) * slot_stride;
    const uint8_t* wrow =
        wslot + (size_t)row * (size_t)row_bytes;
    const uint8_t* wuse = wrow;
    if (shared_stride > 0) {
      uint8_t* sh = sh_raw + (size_t)threadIdx.y * (size_t)shared_stride;
      if ((row_bytes & 3) == 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(wrow);
        uint32_t* sp = reinterpret_cast<uint32_t*>(sh);
        const int nwords = row_bytes / 4;
        for (int i = lane; i < nwords; i += 32) sp[i] = src[i];
      } else {
        for (int i = lane; i < row_bytes; i += 32) sh[i] = wrow[i];
      }
      __syncwarp();
      wuse = sh;
    }
    for (int t = 0; t < count; ++t) {
      const int entry = order[wi.begin + t];
      const q8_1::block_q8_1* xrow =
          xq + (size_t)(entry / xq_row_div) * (size_t)xq_blocks;
      float sum = Walk::dot(wuse, xrow, blocks_per_row, lane);
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, o);
      if (lane == 0)
        dst[(size_t)entry * (size_t)out_rows + (size_t)row] = sum;
    }
  }
}

}  // namespace

// tile_m is the block width in threads — Q1's meaning for the fp32 gemv launch
// — so 128 and 512 threads are 4 and 16 rows per block; anything else is the
// pre-Q1 (32, 8).
static int gemv_warps_for(const mlir_tune::TileConfig& cfg) {
  return cfg.tile_m == 128 ? 4 : cfg.tile_m == 512 ? 16 : 8;
}

// gridDim.y caps a launch at 65535 blocks, so a stored narrow block (fewer rows
// per block, more blocks) is unsupported for a very tall output. The wide rows
// buckets only keep the 262144-row logits projection and the 10240-row FFN in
// different classes; they do not remove the cap, so the choice is still
// widened to the narrowest supported block rather than failing the launch.
static int gemv_warps_for_launch(const mlir_tune::TileConfig& cfg,
                                 int num_rows) {
  int warps = gemv_warps_for(cfg);
  while (int64_t(warps) * 65535 < num_rows) warps *= 2;
  return warps;
}

// Q2: resolve this shape class's launch width. The first call for an
// unresolved class (autotune on, cold cache, budget left) times the three
// candidate widths on the live buffers
// through the Q1 runner, which accepts a width only when its output matches the
// 256-thread launch bit for bit, and persists the winner. Skipped inside a CUDA
// graph capture, where the host must not synchronize or launch probes; the
// class stays unresolved and is tuned by the first call outside a capture.
static int resolve_gemv_warps(QuantType qt, const uint8_t* wp,
                              const q8_1::block_q8_1* xq, float* yp,
                              int blocks_per_row, int num_rows,
                              const float* bias, const float* add) {
  const mlir_tune::GemvChoice choice =
      mlir_tune::gemv_choice(blocks_per_row, num_rows);
  if (choice.resolved())
    return gemv_warps_for_launch(choice.cfg, num_rows);

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cur_stream(), &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone)
    return gemv_warps_for_launch(choice.cfg, num_rows);

  // Probe launches are not part of any run: a recorded plan must name the
  // chosen kernel's grid, not the probes' (same rule as the dense and
  // attention tuners). The caller's real launch happens after this returns,
  // with the recorder restored.
  struct RecorderGuard {
    planner::PlanRecorder* saved;
    RecorderGuard() : saved(planner::recorder()) {
      planner::set_thread_recorder(nullptr);
    }
    ~RecorderGuard() { planner::set_thread_recorder(saved); }
  } guard;

  static const mlir_tune::TileConfig kWidths[] = {
      mlir_tune::default_config("gemv"),
      mlir_tune::TileConfig{128, 1, 32, 1, 1},
      mlir_tune::TileConfig{512, 1, 32, 1, 1},
  };
  mlir_tune::AutotuneRunner::Problem p;
  p.candidates.assign(std::begin(kWidths), std::end(kWidths));
  p.compile = [&](const mlir_tune::TileConfig& cfg)
      -> std::optional<mlir_tune::AutotuneRunner::Launch> {
    const int warps = gemv_warps_for(cfg);
    // gridDim.y caps the launch at 65535 blocks: a narrow block (more rows per
    // block) is unsupported for a very tall output, e.g. the 262144-row logits
    // projection. Such a candidate is skipped, not launched and timed as a
    // fast failure.
    if (int64_t(warps) * 65535 < num_rows) return std::nullopt;
    // Each "launch" is a short burst of the same gemv. The runner times one
    // launch per host wait, and a wait costs about as much as the smaller
    // projections; a burst amortizes that floor so the 1-3% width differences
    // are measurable. Every launch in the burst writes the same bytes.
    constexpr int kProbeReps = 16;
    return mlir_tune::AutotuneRunner::Launch([=] {
      for (int i = 0; i < kProbeReps; ++i)
        launch_gemv_q8_1_rows(qt, wp, xq, yp, blocks_per_row, num_rows, bias,
                              add, warps);
    });
  };
  // The runner compares on the host, so the window is a device-to-host copy of
  // this call's own output (every width writes each row exactly once).
  std::vector<float> host_out(static_cast<std::size_t>(num_rows));
  p.output = host_out.data();
  p.output_bytes = host_out.size() * sizeof(float);
  p.sync = [&] {
    // The copy is enqueued behind the candidate on the same stream, so an
    // iteration pays one host wait, not a wait plus a synchronous copy. The
    // copy time is identical for every candidate and cancels in the ranking.
    cudaError_t e = cudaMemcpyAsync(host_out.data(), yp, p.output_bytes,
                                    cudaMemcpyDeviceToHost, cur_stream());
    if (e == cudaSuccess) e = cudaStreamSynchronize(cur_stream());
    if (e != cudaSuccess) {
      std::fprintf(stderr, "[autotune] gemv probe launch: %s\n",
                   cudaGetErrorString(e));
      // Poison the window so the runner's bit-identity check rejects a failed
      // candidate instead of seeing the previous candidate's output, and clear
      // the error so it cannot fail the caller's node.
      std::memset(host_out.data(), 0xFF, p.output_bytes);
      cudaGetLastError();
    }
  };
  // The widths differ by at most a few percent on a class where they differ at
  // all, and the choice is persisted, so the measurement must be stable: 12
  // timed bursts of 16 launches, min. Timing waits on the stream only; the
  // bit-identity copy is the check runs' job, not the timed ones'.
  p.timing_sync = [&] { (void)cudaStreamSynchronize(cur_stream()); };
  p.iters = 12;
  const auto best = mlir_tune::AutotuneRunner::run(p);
  if (!best) return gemv_warps_for_launch(choice.cfg, num_rows);

  // The production width is the reference to beat. A candidate replaces it
  // only when it is faster by more than the probe's resolution: on the
  // memory-bound classes (the 151936-row logits projection, the 4864-row FFN)
  // the three widths are indistinguishable per kernel, and a pick chosen from
  // that noise flips between processes and is persisted that way.
  const mlir_tune::TileConfig production = mlir_tune::default_config("gemv");
  mlir_tune::TileConfig winner = *best;
  // The confirmation re-measurement is part of the same cold budget. When the
  // runner used it up, keep production rather than take a pick the confirmation
  // never reproduced.
  if (!(winner == production) && !mlir_tune::budget_exhausted()) {
    // 100 launches per burst: 16 leaves a few percent of burst-to-burst jitter
    // on the short kernels, which reads as noise and rejects a real win.
    constexpr int kProbeReps = 100;
    auto timed_burst = [&](const mlir_tune::TileConfig &cfg,
                           double &ms) -> bool {
      const int warps = gemv_warps_for(cfg);
      if (int64_t(warps) * 65535 < num_rows) return false;
      if (cudaStreamSynchronize(cur_stream()) != cudaSuccess) return false;
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < kProbeReps; ++r)
        launch_gemv_q8_1_rows(qt, wp, xq, yp, blocks_per_row, num_rows, bias,
                              add, warps);
      if (cudaStreamSynchronize(cur_stream()) != cudaSuccess) return false;
      ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
               .count();
      return cudaGetLastError() == cudaSuccess;
    };
    // The first calls of a process run while the memory clock is still ramping
    // (idle 810 MHz to 6801 MHz on this part), so three untimed bursts bring it
    // to steady state before anything is compared. The five timed pairs then
    // alternate order so a residual drift does not favour whichever side runs
    // second. The min of the five references is the target; their spread is
    // diagnostic.
    constexpr int kRounds = 5;
    double refs[kRounds] = {}, wins[kRounds] = {}, scratch = 0;
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i)
      ok = !mlir_tune::budget_exhausted() && timed_burst(production, scratch);
    for (int i = 0; ok && i < kRounds; ++i) {
      if (mlir_tune::budget_exhausted()) {
        ok = false;  // unconfirmed: production is kept
        break;
      }
      ok = i % 2 == 0
               ? timed_burst(production, refs[i]) && timed_burst(winner, wins[i])
               : timed_burst(winner, wins[i]) && timed_burst(production, refs[i]);
    }
    if (ok) {
      double ref = refs[0], win = wins[0];
      double spread = 0;
      for (int i = 1; i < kRounds; ++i) {
        spread = std::max(spread, std::fabs(refs[i] - refs[0]));
        ref = std::min(ref, refs[i]);
        win = std::min(win, wins[i]);
      }
      // The min of five bursts reproduces to a few tenths of a percent per
      // side across processes on this part, so a pick closer than 0.5% to
      // production is not reproducible and production is kept. The spread is only
      // diagnostic: a large one means a burst was disturbed (a transient
      // slows a burst, it does not speed one up), not that the two sides
      // differ by that much — which is why the min, not the spread, is
      // compared.
      constexpr double kResolution = 0.005;
      if (!(win < ref * (1.0 - kResolution))) winner = production;
      if (std::getenv("SONICBOOM_AUTOTUNE_VERBOSE"))
        std::fprintf(stderr,
                     "[autotune] gemv probe: prod=%.4f ms best=%.4f ms "
                     "spread=%.2f%% -> %s\n",
                     ref * 1e3, win * 1e3, spread / refs[0] * 100.0,
                     winner == production ? "keep production" : "take");
    }
  }

  const bool stored = mlir_tune::gemv_choice_store(blocks_per_row, num_rows,
                                                   winner);
  std::fprintf(stderr, "[autotune] gemv %s: tile_m=%d (%d warps/block)%s\n",
               mlir_tune::gemv_shape_class(blocks_per_row, num_rows).c_str(),
               winner.tile_m, gemv_warps_for_launch(winner, num_rows),
               stored ? "" : " [not persisted]");
  return gemv_warps_for_launch(winner, num_rows);
}

void launch_gemv_q8_1_from_quantized(QuantType qt, const uint8_t* wp,
                                     const q8_1::block_q8_1* xq, float* yp,
                                     int blocks_per_row, int num_rows,
                                     const float* bias = nullptr,
                                     const float* add = nullptr) {
  const QuantTypeInfo* info = quant_type_info(qt);
  const int cols =
      info ? blocks_per_row * int(info->block_size) : blocks_per_row * 32;
  const int decode_wp = decode_gemv_wp_for(qt, num_rows, cols);
  if (decode_wp > 1) {
    launch_gemv_q8_1_rows_wp(qt, decode_wp, wp, xq, yp, blocks_per_row,
                             num_rows, bias, add);
    return;
  }
  const int warps = resolve_gemv_warps(qt, wp, xq, yp, blocks_per_row, num_rows,
                                       bias, add);
  launch_gemv_q8_1_rows(qt, wp, xq, yp, blocks_per_row, num_rows, bias, add,
                        warps);
}

// SoA128 launch helpers mirroring launch_gemv_q8_1_rows / rows_wp: same grid
// and block geometry (and same per-row arithmetic in the kernel), so a row's
// bytes do not depend on whether the weight is AoS or SoA, or on WP.
static void launch_gemv_q8_1_soa128_rows(QuantType qt,
                                         const q8_1::Soa128Layout& L,
                                         const q8_1::block_q8_1* xq,
                                         float* yp, int num_rows,
                                         const float* bias, const float* add,
                                         int warps) {
  const dim3 block(32, warps);
  const dim3 grid(1, (num_rows + warps - 1) / warps);
  switch (qt) {
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q4_K_q8_1_soa128, grid, block, 0,
                       cur_stream());
      q8_1::gemv_q4_K_q8_1_soa128<<<grid, block, 0, cur_stream()>>>(
          L, xq, yp, num_rows, bias, add);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(q8_1::gemv_q5_K_q8_1_soa128, grid, block, 0,
                       cur_stream());
      q8_1::gemv_q5_K_q8_1_soa128<<<grid, block, 0, cur_stream()>>>(
          L, xq, yp, num_rows, bias, add);
      break;
    default:
      break;
  }
}

static void launch_gemv_q8_1_soa128_wp(QuantType qt, int wp,
                                       const q8_1::Soa128Layout& L,
                                       const q8_1::block_q8_1* xq, float* yp,
                                       int num_rows, const float* bias,
                                       const float* add) {
  int wp_eff = (wp == 2 || wp == 4) ? wp : 1;
  while (wp_eff > 1 && !decode_wp_launchable(num_rows, wp_eff)) wp_eff /= 2;
  if (wp_eff == 1) {
    launch_gemv_q8_1_soa128_rows(qt, L, xq, yp, num_rows, bias, add, 8);
    return;
  }
  const int rpb = 8 / wp_eff;
  const dim3 block(32, 8);
  const dim3 grid(1, (num_rows + rpb - 1) / rpb);
  auto launch = [&](auto tag) {
    constexpr int WP = decltype(tag)::value;
    switch (qt) {
      case QuantType::Q4_K:
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_q4_K_q8_1_soa128_wp",
            ::sonicboom::planner::plan_detail::tp_label({{"WP", WP}}), grid,
            block, 0, cur_stream());
        q8_1::gemv_q4_K_q8_1_soa128_wp<WP><<<grid, block, 0, cur_stream()>>>(
            L, xq, yp, num_rows, bias, add);
        break;
      case QuantType::Q5_K:
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_q5_K_q8_1_soa128_wp",
            ::sonicboom::planner::plan_detail::tp_label({{"WP", WP}}), grid,
            block, 0, cur_stream());
        q8_1::gemv_q5_K_q8_1_soa128_wp<WP><<<grid, block, 0, cur_stream()>>>(
            L, xq, yp, num_rows, bias, add);
        break;
      default:
        break;
    }
  };
  if (wp_eff == 4)
    launch(std::integral_constant<int, 4>{});
  else
    launch(std::integral_constant<int, 2>{});
}

// Weight-side-unpack hoisting for the batched verify gemv (V2). The hoisted
// kernels are bit-identical to the per-position vec_dot loop they replace (see
// mmvq_q8_1.cuh); the switch exists only to A/B the launch's instruction count,
// and to leave the previous kernel selectable as the reference.
//
// The hoist only pays once the row tile is wide enough to amortize its extra
// registers. Measured at depth 512, 15-iteration medians, three interleaved
// runs (mean±sd): n=2 (k=1) old 37.23±0.18 ms vs hoisted 39.62±0.10 ms
// (+6.4%), while n=3 (k=2) is 4.7% faster and n=8 (k=7) 23.9% faster. So n=2
// keeps the per-position kernel; k>=2 (n>=3) uses the hoisted one.
bool verify_gemv_reuse_enabled() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_VERIFY_GEMV_REUSE");
    return !(e && std::string_view(e) == "0");
  }();
  return on;
}

// The weight-side hoisting is routed from n = 3, where the shared weight block
// always pays. At n = 2 it only pays on the shapes it was measured on: Q4_K and
// Q6_K projections are 8-18% faster (Qwen2.5-7B ffn_gate/ffn_down), while Q3_K
// and Q5_K lose 3-15% (Gemma 4 E4B) and keep the per-position kernel.
bool verify_gemv_reuse_for(QuantType qt, int n) noexcept {
  return n >= 3 ||
         (n == 2 && (qt == QuantType::Q4_K || qt == QuantType::Q6_K));
}

// The warps-per-row split of the reuse kernels: `wp` warps cooperate on one
// output row, so a block (8 warps, dim3(32, 8) unchanged) covers 8/wp rows and
// the grid's y dimension grows accordingly.
//
// Debug seam: SONICBOOM_VERIFY_GEMV_WP=1|2|4 pins the split and wins over the
// warm-up's choice (the warm-up stores its pick in the tune file). 0 = unset,
// i.e. the warm-up's pick (or 1 when nothing has been measured).
int verify_gemv_wp_override() noexcept {
  static const int wp = [] {
    const char* e = std::getenv("SONICBOOM_VERIFY_GEMV_WP");
    if (e) {
      const int v = std::atoi(e);
      if (v == 1 || v == 2 || v == 4) return v;
    }
    return 0;
  }();
  return wp;
}

#define BOOM_LAUNCH_REUSE_WP(KERNEL)                                             \
  do {                                                                         \
    const int rpb = 8 / wp_eff;                                                \
    const dim3 grid_wp(1, (num_rows + rpb - 1) / rpb);                         \
    switch (wp_eff) {                                                          \
      case 4:                                                                  \
        BOOM_NOTE_LAUNCH_TP(                                                     \
            "q8_1::" #KERNEL "<T,4>",                                          \
            ::sonicboom::planner::plan_detail::tp_label(                       \
                {{"T", T}, {"WP", 4}}),                                        \
            grid_wp, block, 0, cur_stream());                                  \
        q8_1::KERNEL<T, 4><<<grid_wp, block, 0, cur_stream()>>>(               \
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);             \
        break;                                                                 \
      case 2:                                                                  \
        BOOM_NOTE_LAUNCH_TP(                                                     \
            "q8_1::" #KERNEL "<T,2>",                                          \
            ::sonicboom::planner::plan_detail::tp_label(                       \
                {{"T", T}, {"WP", 2}}),                                        \
            grid_wp, block, 0, cur_stream());                                  \
        q8_1::KERNEL<T, 2><<<grid_wp, block, 0, cur_stream()>>>(               \
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);             \
        break;                                                                 \
      default:                                                                 \
        BOOM_NOTE_LAUNCH_TP(                                                     \
            "q8_1::" #KERNEL "<T,1>",                                          \
            ::sonicboom::planner::plan_detail::tp_label(                       \
                {{"T", T}, {"WP", 1}}),                                        \
            grid_wp, block, 0, cur_stream());                                  \
        q8_1::KERNEL<T, 1><<<grid_wp, block, 0, cur_stream()>>>(               \
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);             \
        break;                                                                 \
    }                                                                          \
  } while (0)

// Batched q8_1 gemv against a pre-quantized [n, blocks_per_row] activation (each
// position's blocks contiguous). Warps per output row is `wp` for the reuse
// kernels (1, 2 or 4); each weight block is reused across a tile of T
// positions. dst is [n, num_rows] (position-major).
void launch_gemv_q8_1_batched(QuantType qt, int wp, const uint8_t* wp_w,
                              const q8_1::block_q8_1* xq, float* yp,
                              int blocks_per_row, int num_rows, int n,
                              const float* bias = nullptr,
                              const float* add = nullptr) {
  const dim3 block(32, 8);
  const dim3 grid(1, (num_rows + 7) / 8);
  int wp_eff = (wp == 2 || wp == 4) ? wp : 1;
  // grid.y is capped at 65535; with WP > 1 a block covers 8/WP rows, so a very
  // wide projection (the 262144-row LM head) would overrun it. Fall back to
  // fewer warps per row rather than fail the launch.
  while (wp_eff > 1 && (num_rows + (8 / wp_eff) - 1) / (8 / wp_eff) > 65535)
    wp_eff /= 2;
  constexpr int T = q8_1::GEMV_BATCH_T;
  switch (qt) {
    case QuantType::Q3_K:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q3_K_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q3_K_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q3_K_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q4_K:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q4_K_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q4_K_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q4_K_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q5_K:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q5_K_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q5_K_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q5_K_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q6_K:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q6_K_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q6_K_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q6_K_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q5_0:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q5_0_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q5_0_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q5_0_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q8_0:
      if (verify_gemv_reuse_for(qt, n) && verify_gemv_reuse_enabled()) {
        BOOM_LAUNCH_REUSE_WP(gemv_q8_0_q8_1_batched_reuse);
      } else {
        BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q8_0_q8_1_batched",
                          ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                          grid, block, 0, cur_stream());
        q8_1::gemv_q8_0_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
            wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      }
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH_TP("q8_1::gemv_q4_0_q8_1_batched",
                        ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                        grid, block, 0, cur_stream());
      q8_1::gemv_q4_0_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
          wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH_TP("q8_1::gemv_iq3_xxs_q8_1_batched",
                        ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                        grid, block, 0, cur_stream());
      q8_1::gemv_iq3_xxs_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
          wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH_TP("q8_1::gemv_iq3_s_q8_1_batched",
                        ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                        grid, block, 0, cur_stream());
      q8_1::gemv_iq3_s_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
          wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH_TP("q8_1::gemv_iq2_s_q8_1_batched",
                        ::sonicboom::planner::plan_detail::tp_label({{"T", T}}),
                        grid, block, 0, cur_stream());
      q8_1::gemv_iq2_s_q8_1_batched<T><<<grid, block, 0, cur_stream()>>>(
          wp_w, xq, yp, blocks_per_row, num_rows, n, bias, add);
      break;
  }
}

#undef BOOM_LAUNCH_REUSE_WP

// --- warm-up choice of the verify gemv's warps per row (WP) ------------------
//
// The WP split trades block occupancy for shorter per-row work: with WP = 1 a
// warp walks every weight block of one output row serially; with WP = 2 or 4,
// two or four warps share the row's blocks (each of them re-unpacking the
// weight side) and that block covers 8/WP rows. Which is fastest depends on the
// projection's shape and on how many positions the verify step carries, and it
// is an empirical property of the device, so it is timed once per (quant type,
// rows, cols, n) at model load and cached in the autotune store, next to the
// verify cost curve. The choice never changes arithmetic — every WP is
// bit-identical to WP = 1 (per-position expression, integer grouping and
// reduction tree untouched) — so a wrong pick costs time, not accuracy.
//
// Key: verify-gemv-wp|<type>|n=<n>|<rows>x<cols>; the record also carries the
// build fingerprint as "k", so a rebuild re-measures. The measurement uses
// synthetic zeroed weights and activations (the timing does not depend on the
// values) at the model's own projection shapes.

namespace {

// The row counts a verify step can carry (k + 1 for k = 2..15) that the warm-up
// times. Unmeasured lengths take the pick of the nearest measured length at or
// above them; under budget pressure only the fallback set is measured and every
// other length is filled from it.
constexpr int kVerifyWpAllN[] = {3, 4, 6, 8, 9, 12, 16};
constexpr int kVerifyWpFallbackN[] = {3, 8, 16};
constexpr int kVerifyWpMeasured[] = {1, 2, 4};
constexpr double kVerifyWpBudgetS = 1.0;   // whole warm-up, per model load
constexpr int kVerifyWpTimed = 7;          // timed repetitions per candidate
constexpr int kVerifyWpWarm = 3;

struct VerifyWpShape {
  QuantType qt = QuantType::Q3_K;
  int rows = 0;
  int cols = 0;
  int bpr = 0;  // weight blocks per row (cols / block size)
};

// Every quant type with a reuse kernel is routed to it for n >= 3 (Q3_K,
// Q4_K, Q5_K and, since the weight-side hoisting, Q6_K, Q5_0, Q8_0); n < 3
// keeps the per-position kernel.
bool verify_wp_routed(QuantType qt) {
  switch (qt) {
    case QuantType::Q3_K:
    case QuantType::Q4_K:
    case QuantType::Q5_K:
    case QuantType::Q6_K:
    case QuantType::Q5_0:
    case QuantType::Q8_0:
      return true;
    case QuantType::Q4_0:
    case QuantType::IQ3_XXS:
    case QuantType::IQ3_S:
    case QuantType::IQ2_S:
    case QuantType::IQ4_NL:
      return false;
  }
  return false;
}

int verify_wp_env() noexcept { return verify_gemv_wp_override(); }

// The measured bucket at or above `n`, or the largest measured bucket when `n`
// exceeds it (n <= 16 is the verify envelope, so this is the last resort only).
int verify_wp_bucket(int n) {
  constexpr size_t count = sizeof(kVerifyWpAllN) / sizeof(kVerifyWpAllN[0]);
  for (size_t i = 0; i < count; ++i)
    if (n <= kVerifyWpAllN[i]) return kVerifyWpAllN[i];
  return kVerifyWpAllN[count - 1];
}

std::string verify_wp_type_name(QuantType qt) {
  const QuantTypeInfo* info = quant_type_info(qt);
  return info ? info->name : "unknown";
}

std::string verify_wp_key(QuantType qt, int rows, int cols, int n) {
  return "verify-gemv-wp|" + verify_wp_type_name(qt) + "|n=" +
         std::to_string(n) + "|" + std::to_string(rows) + "x" +
         std::to_string(cols);
}

// The build fingerprint as a record value (FNV-1a over the carrier string).
int verify_wp_build_hash(std::string_view build_id) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : build_id) {
    h ^= c;
    h *= 0x100000001b3ull;
  }
  return int(static_cast<uint32_t>(h ^ (h >> 32)));
}

std::mutex g_verify_wp_mutex;
std::map<std::string, int> g_verify_wp;  // key -> chosen WP, per process
std::string g_verify_wp_build_id;

// Record one split choice for a bucket: the in-process map (the runtime's
// first read) and, when tunable, the build's record.
void verify_wp_record(const VerifyWpShape& s, int n, int wp) {
  const std::string key = verify_wp_key(s.qt, s.rows, s.cols, n);
  {
    std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
    g_verify_wp[key] = wp;
  }
  if (tune::enabled() && !g_verify_wp_build_id.empty())
    tune::store("verify-gemv-wp", key,
                {{"wp", wp}, {"k", verify_wp_build_hash(g_verify_wp_build_id)}});
}

double verify_wp_seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

// One candidate's median of kVerifyWpTimed timed launches (after
// kVerifyWpWarm untimed ones).
double verify_wp_time_ms(QuantType qt, int wp, const uint8_t* dw,
                         const q8_1::block_q8_1* xq, float* dy, int bpr,
                         int rows, int n) {
  for (int i = 0; i < kVerifyWpWarm; ++i)
    launch_gemv_q8_1_batched(qt, wp, dw, xq, dy, bpr, rows, n);
  cudaEvent_t begin = nullptr, end = nullptr;
  if (cudaEventCreate(&begin) != cudaSuccess) return 0.0;
  if (cudaEventCreate(&end) != cudaSuccess) {
    cudaEventDestroy(begin);
    return 0.0;
  }
  double times[kVerifyWpTimed];
  for (int i = 0; i < kVerifyWpTimed; ++i) {
    times[i] = 0.0;
    cudaEventRecord(begin, cur_stream());
    launch_gemv_q8_1_batched(qt, wp, dw, xq, dy, bpr, rows, n);
    cudaEventRecord(end, cur_stream());
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    times[i] = double(ms);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  std::sort(times, times + kVerifyWpTimed);
  return times[kVerifyWpTimed / 2];
}

// The widths the launcher can actually give this row count (the grid.y cap
// folds a wide projection back to one warp per row, so those candidates are
// not distinct choices and are neither timed nor stored).
bool verify_wp_launchable(int rows, int wp) {
  if (wp == 1) return true;
  return (rows + (8 / wp) - 1) / (8 / wp) <= 65535;
}

// One shape's synthetic buffers, allocated once for the widest timed length and
// reused for every (n, candidate): the LM head's weight buffer alone is
// hundreds of MB, and a per-n allocate + memset dominated the warm-up.
struct VerifyWpBuffers {
  void* dw = nullptr;
  void* dxq = nullptr;
  void* dy = nullptr;
};

void verify_wp_free(VerifyWpBuffers& b) {
  if (b.dy) cudaFree(b.dy);
  if (b.dxq) cudaFree(b.dxq);
  if (b.dw) cudaFree(b.dw);
  b = {};
}

bool verify_wp_alloc(const VerifyWpShape& s, VerifyWpBuffers& b) {
  constexpr size_t nbuckets = sizeof(kVerifyWpAllN) / sizeof(kVerifyWpAllN[0]);
  const int widest = kVerifyWpAllN[nbuckets - 1];
  const size_t wbytes = size_t(s.rows) * size_t(s.bpr) *
                        size_t(quant_type_info(s.qt)->bytes_per_block);
  const size_t abytes =
      size_t(widest) * size_t(s.cols / 32) * sizeof(q8_1::block_q8_1);
  const size_t ybytes = size_t(widest) * size_t(s.rows) * sizeof(float);
  if (!mmq_probe_alloc(&b.dw, wbytes)) return false;
  if (!mmq_probe_alloc(&b.dxq, abytes)) {
    verify_wp_free(b);
    return false;
  }
  if (!mmq_probe_alloc(&b.dy, ybytes)) {
    verify_wp_free(b);
    return false;
  }
  cudaMemset(b.dw, 0, wbytes);  // no garbage scale in the arithmetic
  cudaMemset(b.dxq, 0, abytes);
  return true;
}

// Time every candidate at one shape and length; return the fastest (a candidate
// must beat the incumbent by more than 2% to win, so a near-tie keeps the
// smaller WP).
int verify_wp_measure(const VerifyWpShape& s, int n,
                      const VerifyWpBuffers& b) {
  int candidates = 0;
  for (int wp : kVerifyWpMeasured)
    if (verify_wp_launchable(s.rows, wp)) ++candidates;
  if (candidates <= 1) return 1;  // nothing to choose between
  int best = 1;
  double best_ms = 0.0;
  for (int wp : kVerifyWpMeasured) {
    if (!verify_wp_launchable(s.rows, wp)) continue;
    const double ms = tune::jitter_measured_ms(verify_wp_time_ms(
        s.qt, wp, static_cast<const uint8_t*>(b.dw),
        static_cast<const q8_1::block_q8_1*>(b.dxq),
        static_cast<float*>(b.dy), s.bpr, s.rows, n));
    cudaGetLastError();
    if (ms > 0.0 && (best_ms <= 0.0 || ms < best_ms * 0.98)) {
      best = wp;
      best_ms = ms;
    }
  }
  return best;
}

// The pick for one (shape, bucket): the in-process map, then the tune file, then
// a fresh measurement (stored for the next process).
int verify_wp_resolve(const VerifyWpShape& s, int n,
                      const VerifyWpBuffers& b) {
  const std::string key = verify_wp_key(s.qt, s.rows, s.cols, n);
  {
    std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
    const auto it = g_verify_wp.find(key);
    if (it != g_verify_wp.end()) return it->second;
  }
  int chosen = 0;
  if (tune::enabled()) {
    const auto rec = tune::lookup("verify-gemv-wp", key,
                                  verify_wp_build_hash(g_verify_wp_build_id),
                                  __builtin_FUNCTION());
    const auto wp_it = rec.find("wp");
    const auto k_it = rec.find("k");
    if (wp_it != rec.end() &&
        (wp_it->second == 1 || wp_it->second == 2 || wp_it->second == 4) &&
        k_it != rec.end() &&
        k_it->second == verify_wp_build_hash(g_verify_wp_build_id))
      chosen = wp_it->second;
  }
  if (chosen == 0) {
    tune::trace_event("measure", "verify-gemv-wp", key,
                      std::to_string(verify_wp_build_hash(g_verify_wp_build_id)),
                      __builtin_FUNCTION());
    chosen = verify_wp_measure(s, n, b);
    if (chosen == 0) {
      // The probe could not run: the reference split stands, recorded like a
      // measured pick so the resolution does not move with the process.
      verify_wp_record(s, n, 1);
      return 1;
    }
    if (tune::enabled() && !g_verify_wp_build_id.empty())
      tune::store("verify-gemv-wp", key,
                  {{"wp", chosen},
                   {"k", verify_wp_build_hash(g_verify_wp_build_id)}});
  }
  std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
  g_verify_wp[key] = chosen;
  return chosen;
}

} // namespace

int verify_gemv_wp_for(QuantType qt, int rows, int cols, int n) {
  const int pinned = verify_wp_env();
  if (pinned != 0) return pinned;  // A/B seam: no measurement, no lookup
  if (n < 3 || !verify_gemv_reuse_enabled() || !verify_wp_routed(qt) ||
      rows <= 0 || cols <= 0)
    return 1;
  const int bucket = verify_wp_bucket(n);
  const std::string key = verify_wp_key(qt, rows, cols, bucket);
  std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
  const auto it = g_verify_wp.find(key);
  return it != g_verify_wp.end() ? it->second : 1;
}

void warm_verify_gemv_wp(const QuantizedTensor* const* weights, size_t count,
                         const char* build_id) {
  if (!available() || !q8_1_enabled() || !weights || count == 0) return;
  if (verify_wp_env() != 0) return;  // the A/B seam wins over the warm-up
  if (!verify_gemv_reuse_enabled()) return;
  if (build_id) {
    // A shape this process already resolved is a map read in the loops below;
    // a second model load only adds its own shapes.
    std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
    if (g_verify_wp_build_id.empty()) g_verify_wp_build_id = build_id;
  }
  // Distinct projection shapes, largest first: if the budget runs out, the
  // shapes that dominate a verify step are the ones already priced.
  std::vector<VerifyWpShape> shapes;
  for (size_t i = 0; i < count; ++i) {
    const QuantizedTensor* w = weights[i];
    if (!w || !w->valid() || w->dims().size() != 2) continue;
    if (!verify_wp_routed(w->type())) continue;
    const int cols = int(w->dims()[0]);
    const int rows = int(w->dims()[1]);
    const int bpr = cols / int(w->block_size());
    if (cols % 32 != 0 || bpr <= 0) continue;
    bool seen = false;
    for (const auto& s : shapes)
      if (s.qt == w->type() && s.rows == rows && s.cols == cols) {
        seen = true;
        break;
      }
    if (!seen) shapes.push_back({w->type(), rows, cols, bpr});
  }
  std::sort(shapes.begin(), shapes.end(), [](const VerifyWpShape& a,
                                             const VerifyWpShape& b) {
    return int64_t(a.rows) * a.cols > int64_t(b.rows) * b.cols;
  });
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto& s : shapes) {
    VerifyWpBuffers buf;
    if (!verify_wp_alloc(s, buf)) {
      // A shape whose probe buffers do not fit keeps the reference split; the
      // resolution is recorded so no process has to make this choice inside
      // generation.
      verify_wp_free(buf);
      for (int n : kVerifyWpAllN) verify_wp_record(s, n, 1);
      continue;
    }
    // Every shape resolves its fallback buckets: these are the choices a
    // verify step reads, so none may be left to generation time.
    for (int n : kVerifyWpFallbackN) (void)verify_wp_resolve(s, n, buf);
    // The remaining buckets refine the split beyond the fallback set and stay
    // inside the warm-up budget; the fill below propagates the nearest
    // measured pick to any bucket the budget leaves out.
    for (int n : kVerifyWpAllN) {
      bool in_fallback = false;
      for (int f : kVerifyWpFallbackN) in_fallback = in_fallback || f == n;
      if (in_fallback) continue;
      if (verify_wp_seconds_since(t0) > kVerifyWpBudgetS) break;
      (void)verify_wp_resolve(s, n, buf);
    }
    verify_wp_free(buf);
  }
  // Fill the buckets this run did not reach with the pick of the nearest
  // measured bucket at or above them (falling back to the nearest below), so a
  // later lookup is a map read and never a measurement inside generation.
  constexpr size_t nbuckets = sizeof(kVerifyWpAllN) / sizeof(kVerifyWpAllN[0]);
  std::lock_guard<std::mutex> lk(g_verify_wp_mutex);
  for (const auto& s : shapes) {
    int pick[nbuckets] = {};
    int highest = 0;
    for (size_t i = 0; i < nbuckets; ++i) {
      const auto it = g_verify_wp.find(
          verify_wp_key(s.qt, s.rows, s.cols, kVerifyWpAllN[i]));
      if (it != g_verify_wp.end()) pick[i] = it->second;
    }
    for (size_t i = nbuckets; i-- > 0;)
      if (pick[i]) highest = pick[i];
    if (highest == 0) continue;  // nothing measured for this shape
    int above = 0;  // the nearest measured bucket at or above
    for (size_t i = nbuckets; i-- > 0;) {
      if (pick[i]) above = pick[i];
      else if (above) pick[i] = above;
    }
    for (size_t i = 0; i < nbuckets; ++i) {
      const std::string key = verify_wp_key(s.qt, s.rows, s.cols,
                                            kVerifyWpAllN[i]);
      if (g_verify_wp.find(key) != g_verify_wp.end()) continue;
      // No measured bucket at or above this one (above the highest): use the
      // highest measured pick.
      g_verify_wp[key] = pick[i] ? pick[i] : highest;
      if (tune::enabled() && !g_verify_wp_build_id.empty())
        tune::store("verify-gemv-wp", key,
                    {{"wp", g_verify_wp[key]},
                     {"k", verify_wp_build_hash(g_verify_wp_build_id)}});
    }
  }
}

// Quantize x -> q8_1 into `yq` (nblocks blocks, nblocks == n / 32). The
// quantize-once seam: exposed so the CUDA backend can run a planner-inserted
// explicit Quantize node whose output is shared by several gemvs.
bool quantize_q8_1_dev(const float* x, BlockQ8_1* yq, int nblocks) {
  if (!available() || !x || !yq || nblocks <= 0) return false;
  BOOM_NOTE_LAUNCH(q8_1::quantize_q8_1, q8_1::quantize_q8_1_grid(nblocks), q8_1::kQuantizeBlockThreads, 0, cur_stream());
  q8_1::quantize_q8_1<<<q8_1::quantize_q8_1_grid(nblocks), q8_1::kQuantizeBlockThreads, 0, cur_stream()>>>(
      x, reinterpret_cast<q8_1::block_q8_1*>(yq), nblocks);
  return cudaGetLastError() == cudaSuccess;
}

// rms_norm + q8_1 quantize fused (T3): one kernel computes the rms_norm
// sum-of-squares (double, warp-shuffle + shared reduction, matching
// nn::cuda::rms_norm_dev's rms_sum_sq_kernel), derives
// inv = 1/sqrtf(float(sum/n) + eps), then normalizes and quantizes to q8_1 in
// the same pass — the f32 normalized activation is never materialized. The
// normalization + amax/127 quantization is bit-identical to rms_norm_dev
// followed by quantize_q8_1_dev.
//
// The block is fixed at 1024 threads so the sum-of-squares accumulation order
// (thread t reads x[t], x[t+1024], …) is identical to rms_norm_fused_kernel,
// keeping `inv` bit-identical to the unfused path.
//
// Quantization is one warp per 32-element q8_1 block, one lane per element —
// the same mapping as quantize_q8_1. Each lane computes its normalized value
// once (kept in a register and reused by the amax butterfly), so the block
// costs two coalesced 128 B loads instead of 32 strided lines per warp, and no
// thread runs a 32-iteration serial chain.
// `blockIdx.y` is the row of the verify step's multi-position launch; each block
// runs the per-row code unchanged on its own row's slice (n floats in, n/32
// q8_1 blocks out), so every row is bit-identical to the single-row launch.
template <typename R>
__global__ void __launch_bounds__(1024) rms_norm_quantize_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ weight, int n, float eps,
    q8_1::block_q8_1* __restrict__ y) {
  if (blockIdx.y != 0) {
    x += (size_t)blockIdx.y * (size_t)n;
    y += (size_t)blockIdx.y * (size_t)(n / 32);
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ typename R::part_t warp_part[32];
  __shared__ float inv;
  const typename R::acc_t t =
      sonicboom::nn::cuda::block_sum_sq<R>(x, n, warp_part);
  if (tid == 0) inv = 1.0f / sqrtf(R::mean_to_float(t, n) + eps);
  __syncthreads();
  const float iv = inv;
  const int nblocks = n / 32;
  for (int ib = warp; ib < nblocks; ib += blockDim.x >> 5) {
    const size_t base = (size_t)ib * 32;
    const float xv = x[base + lane];
    const float nv = weight ? xv * iv * weight[base + lane] : xv * iv;
    // amax: same fmaxf(fabsf(nv)) fold as the per-thread serial scan, just
    // butterfly-reduced across the lanes of the block's warp.
    float amax = fmaxf(0.0f, fabsf(nv));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    if (lane == 0) y[ib].d = d;
    y[ib].qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(nv / d));
  }
}

bool rms_norm_quantize_q8_1_dev(std::span<const float> weight, const float* x,
                                float eps, BlockQ8_1* yq, int n, int rows) {
  if (!available() || !x || !yq || n <= 0 || (n & 31) != 0 || rows <= 0)
    return false;
  if (!weight.empty() && weight.size() < (size_t)n) return false;
  const float* d_w = nullptr;
  if (!weight.empty()) {
    d_w = static_cast<const float*>(upload_bytes(weight.data(), n * sizeof(float)));
    if (!d_w) return false;
  }
  BOOM_NOTE_LAUNCH(rms_norm_quantize_q8_1_kernel, dim3(1, rows), 1024, 0,
                 cur_stream());
  auto* y = reinterpret_cast<q8_1::block_q8_1*>(yq);
  cudaStream_t st = cur_stream();
  const dim3 grid(1, rows);
  switch (sonicboom::planner::device_reduce_mode()) {
    case sonicboom::compiler::ReduceMode::Df32:
      rms_norm_quantize_q8_1_kernel<sonicboom::nn::cuda::SumDf32>
          <<<grid, 1024, 0, st>>>(x, d_w, n, eps, y);
      break;
    case sonicboom::compiler::ReduceMode::F32:
      rms_norm_quantize_q8_1_kernel<sonicboom::nn::cuda::SumF32>
          <<<grid, 1024, 0, st>>>(x, d_w, n, eps, y);
      break;
    default:
      rms_norm_quantize_q8_1_kernel<sonicboom::nn::cuda::SumF64>
          <<<grid, 1024, 0, st>>>(x, d_w, n, eps, y);
      break;
  }
  return cudaGetLastError() == cudaSuccess;
}

// gelu×up -> q8_1 fused (T5): one thread per 32-element q8_1 block (matching
// quantize_q8_1), computing gelu_fp16(gate) * up and amax/127-quantizing the
// product in one pass — the f32 gelu and fh intermediates are never
// materialized. Bit-identical to gelu_fp16_dev + mul_dev + quantize_q8_1_dev:
// the gelu/mul are pure functions of gate/up, recomputed identically in the
// amax and quantize passes.
// `blockIdx.y` is the row of the verify step's multi-position launch, as in
// rms_norm_quantize_q8_1_kernel.
__global__ void gelu_mul_quantize_q8_1_kernel(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              int n, q8_1::block_q8_1* __restrict__ y) {
  const int ib = blockIdx.x * blockDim.x + threadIdx.x;
  const int nblocks = n / 32;
  if (blockIdx.y != 0) {
    gate += (size_t)blockIdx.y * (size_t)n;
    up += (size_t)blockIdx.y * (size_t)n;
    y += (size_t)blockIdx.y * (size_t)nblocks;
  }
  if (ib >= nblocks) return;
  const float* gb = gate + (size_t)ib * 32;
  const float* ub = up + (size_t)ib * 32;

  float amax = 0.0f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float fh = gelu_fp16(gb[k]) * ub[k];
    amax = fmaxf(amax, fabsf(fh));
  }
  const float d = amax / 127.0f;
  y[ib].d = d;
  #pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float fh = gelu_fp16(gb[k]) * ub[k];
    y[ib].qs[k] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(fh / d));
  }
}

bool gelu_mul_quantize_q8_1_dev(const float* gate, const float* up, BlockQ8_1* yq,
                                int n, int rows) {
  if (!available() || !gate || !up || !yq || n <= 0 || (n & 31) != 0 || rows <= 0)
    return false;
  const dim3 grid((n / 32 + 255) / 256, rows);
  BOOM_NOTE_LAUNCH(gelu_mul_quantize_q8_1_kernel, grid, 256, 0, cur_stream());
  gelu_mul_quantize_q8_1_kernel<<<grid, 256, 0, cur_stream()>>>(
      gate, up, n, reinterpret_cast<q8_1::block_q8_1*>(yq));
  return cudaGetLastError() == cudaSuccess;
}

// silu×up -> q8_1 fused (T5, SwiGLU): the Silu counterpart of
// gelu_mul_quantize_q8_1 — same fusion, same arithmetic, only the activation
// differs. One warp per 32-element q8_1 block, lane per element (the mapping of
// quantize_q8_1), so a row (ff 4864 = 152 blocks) fills the GPU instead of being
// one thread's 32-iteration serial chain. Bit-identical to silu_dev + mul_dev +
// quantize_q8_1_dev: silu and the product are pure functions of gate/up
// recomputed identically, and amax is a max (order-independent), so the same
// `d` and the same quants come out.
__global__ void silu_mul_quantize_q8_1_kernel(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              int nblocks,
                                              q8_1::block_q8_1* __restrict__ y) {
  const int ib = blockIdx.x * q8_1::kQuantizeWarpsPerBlock + (threadIdx.x >> 5);
  if (blockIdx.y != 0) {
    const size_t row = (size_t)blockIdx.y * (size_t)nblocks * 32;
    gate += row;
    up += row;
    y += (size_t)blockIdx.y * (size_t)nblocks;
  }
  if (ib >= nblocks) return;
  const int lane = threadIdx.x & 31;
  const size_t i = (size_t)ib * 32 + lane;
  const float g = gate[i];
  const float v = (g / (1.0f + expf(-g))) * up[i];  // == nn::silu(g) * up
  float amax = fabsf(v);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float d = amax / 127.0f;
  if (lane == 0) y[ib].d = d;
  y[ib].qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
}

bool silu_mul_quantize_q8_1_dev(const float* gate, const float* up, BlockQ8_1* yq,
                                int n, int rows) {
  if (!available() || !gate || !up || !yq || n <= 0 || (n & 31) != 0 || rows <= 0)
    return false;
  const int nblocks = n / 32;
  const dim3 grid(q8_1::quantize_q8_1_grid(nblocks), rows);
  BOOM_NOTE_LAUNCH(silu_mul_quantize_q8_1_kernel, grid, q8_1::kQuantizeBlockThreads, 0, cur_stream());
  silu_mul_quantize_q8_1_kernel<<<grid, q8_1::kQuantizeBlockThreads, 0,
                                  cur_stream()>>>(
      gate, up, nblocks, reinterpret_cast<q8_1::block_q8_1*>(yq));
  return cudaGetLastError() == cudaSuccess;
}

// The K-quant gemv against a pre-quantized q8_1 activation — no internal
// quantize. W is uploaded+cached exactly as matvec_f32_dev. `bias` is the
// optional [rows] projection bias and `add` the optional [rows] residual
// activation, both folded into the gemv epilogue (see
// gemv_bias_epilogue_supported: an unsupported type with a non-empty bias fails
// rather than silently dropping it). `add` is a device activation (the residual
// of `Add(proj, residual)`) already resident in the device pool; the caller
// guarantees the epilogue supports the weight's type before passing it.
bool gemv_q8_1_dev(const QuantizedTensor& W, const BlockQ8_1* xq, float* y,
                   std::span<const float> bias, const float* add) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (!xq || !y) return false;
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const float* d_bias = nullptr;
  if (!bias.empty()) {
    if (bias.size() != rows || !gemv_bias_epilogue_supported(W.type())) return false;
    d_bias = static_cast<const float*>(upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  if (add && !gemv_bias_epilogue_supported(W.type())) return false;

  if (soa128_mode() != Soa128Mode::Off &&
      (W.type() == QuantType::Q4_K || W.type() == QuantType::Q5_K)) {
    q8_1::Soa128Layout layout{};
    const void* d_soa = upload_weight_soa128(W, &layout);
    if (!d_soa) {
      // fall through to the packed AoS upload when the gate refused
    } else {
      const auto* xqp = reinterpret_cast<const q8_1::block_q8_1*>(xq);
      const int decode_wp = decode_gemv_wp_for(W.type(), int(rows), int(cols));
      if (decode_wp > 1) {
        launch_gemv_q8_1_soa128_wp(W.type(), decode_wp, layout, xqp, y,
                                   int(rows), d_bias, add);
      } else {
        const int warps = gemv_warps_for_launch(
            mlir_tune::gemv_choice(int(blocks_per_row), int(rows)).cfg,
            int(rows));
        launch_gemv_q8_1_soa128_rows(W.type(), layout, xqp, y, int(rows),
                                     d_bias, add, warps);
      }
      const cudaError_t se = cudaGetLastError();
      if (se != cudaSuccess)
        std::fprintf(stderr, "[gemv-soa128] rows=%llu bpr=%u: %s\n",
                     (unsigned long long)rows, blocks_per_row,
                     cudaGetErrorString(se));
      return se == cudaSuccess;
    }
  }

  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  launch_gemv_q8_1_from_quantized(
      W.type(), wp, reinterpret_cast<const q8_1::block_q8_1*>(xq), y,
      int(blocks_per_row), int(rows), d_bias, add);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr, "[gemv] rows=%llu bpr=%u: %s\n",
                 (unsigned long long)rows, blocks_per_row,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

// The row-gathered gemv of the lm head: y[r] = W[:, idx[r]] * xq for the m
// compact rows, each row computed by the dense kernel's own lane walk and
// reduction.  `m` is the compact row count; idx is a device [m] table of the
// dense rows.
bool gemv_q8_1_gather_dev(const QuantizedTensor& W, const BlockQ8_1* xq,
                          const int* idx, float* y, int m) {
  if (!available() || !q8_1_enabled()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (!xq || !idx || !y || m <= 0 || uint64_t(m) > rows) return false;
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());
  if (blocks_per_row == 0) return false;

  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  const int warps = gemv_warps_for_launch(
      mlir_tune::gemv_choice(int(blocks_per_row), int(rows)).cfg, m);
  launch_gemv_gather_rows(
      W.type(), static_cast<const uint8_t*>(d_w),
      reinterpret_cast<const q8_1::block_q8_1*>(xq), idx, y,
      int(blocks_per_row), m, warps);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr, "[gemv-gather] rows=%llu m=%d bpr=%u: %s\n",
                 (unsigned long long)rows, m, blocks_per_row,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

bool resident_gemv_q8_1_entries(QuantType qt, const void* base,
                                uint64_t slot_stride, const int32_t* lut,
                                uint32_t key_base, uint32_t n_experts,
                                const int64_t* ids, const BlockQ8_1* xq,
                                float* y, uint64_t entries,
                                uint32_t out_rows, uint32_t cols,
                                uint32_t blocks_per_row, uint32_t xq_row_div) {
  if (!available() || !q8_1_enabled() || !base || !lut || !ids || !xq || !y)
    return false;
  if (entries == 0 || out_rows == 0 || cols == 0 || cols % 32 != 0 ||
      blocks_per_row == 0 || xq_row_div == 0)
    return false;
  const uint64_t total64 = entries * uint64_t(out_rows);
  if (total64 > uint64_t(INT32_MAX)) return false;
  const int total = int(total64);
  const int bpr = int(blocks_per_row);
  const int xq_blocks = int(cols / 32);
  const int out_rows_i = int(out_rows);
  const int xq_div_i = int(xq_row_div);
  const int warps = gemv_warps_for_launch(
      mlir_tune::gemv_choice(bpr, out_rows_i).cfg, total);
  const dim3 block(32, warps);
  const dim3 grid(1, (total + warps - 1) / warps);
  const uint8_t* wp = static_cast<const uint8_t*>(base);
  const auto* xqp = reinterpret_cast<const q8_1::block_q8_1*>(xq);
  cudaStream_t st = cur_stream();
#define BOOM_LAUNCH_RESIDENT(WALK)                                             \
  BOOM_NOTE_LAUNCH(gemv_resident_q8_1_kernel<WALK>, grid, block, 0, st);       \
  gemv_resident_q8_1_kernel<WALK><<<grid, block, 0, st>>>(                     \
      wp, slot_stride, lut, key_base, n_experts, ids, xqp, y, bpr, xq_blocks,  \
      out_rows_i, xq_div_i, total)
  switch (qt) {
    case QuantType::Q3_K: BOOM_LAUNCH_RESIDENT(ResidentWalkQ3_K); break;
    case QuantType::Q4_K: BOOM_LAUNCH_RESIDENT(ResidentWalkQ4_K); break;
    case QuantType::Q5_K: BOOM_LAUNCH_RESIDENT(ResidentWalkQ5_K); break;
    case QuantType::Q6_K: BOOM_LAUNCH_RESIDENT(ResidentWalkQ6_K); break;
    case QuantType::Q5_0: BOOM_LAUNCH_RESIDENT(ResidentWalkQ5_0); break;
    case QuantType::Q8_0: BOOM_LAUNCH_RESIDENT(ResidentWalkQ8_0); break;
    case QuantType::Q4_0: BOOM_LAUNCH_RESIDENT(ResidentWalkQ4_0); break;
    case QuantType::IQ3_XXS: BOOM_LAUNCH_RESIDENT(ResidentWalkIQ3_XXS); break;
    case QuantType::IQ3_S: BOOM_LAUNCH_RESIDENT(ResidentWalkIQ3_S); break;
    case QuantType::IQ2_S: BOOM_LAUNCH_RESIDENT(ResidentWalkIQ2_S); break;
    default: return false;
  }
#undef BOOM_LAUNCH_RESIDENT
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr, "[gemv-resident] qt=%d entries=%llu rows=%u bpr=%u: %s\n",
                 int(qt), (unsigned long long)entries, out_rows, blocks_per_row,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

bool resident_gemv_q8_1_grouped_entries(QuantType qt, const void* base,
                                        uint64_t slot_stride,
                                        const int32_t* order,
                                        const ResidentGroupWork* work,
                                        const int32_t* n_work,
                                        const BlockQ8_1* xq, float* y,
                                        uint32_t max_work, uint32_t out_rows,
                                        uint32_t cols, uint32_t blocks_per_row,
                                        uint32_t xq_row_div) {
  if (!available() || !q8_1_enabled() || !base || !order || !work || !n_work ||
      !xq || !y)
    return false;
  if (max_work == 0 || max_work > 65535u || out_rows == 0 || cols == 0 ||
      cols % 32 != 0 || blocks_per_row == 0 || xq_row_div == 0)
    return false;
  const int bpr = int(blocks_per_row);
  const int xq_blocks = int(cols / 32);
  const int out_rows_i = int(out_rows);
  const int xq_div_i = int(xq_row_div);
  const int tile_rows = 4;
  const dim3 block(32, tile_rows);
  const dim3 grid((out_rows_i + tile_rows - 1) / tile_rows,
                  int(max_work < 256u ? max_work : 256u));
  const uint8_t* wp = static_cast<const uint8_t*>(base);
  const auto* xqp = reinterpret_cast<const q8_1::block_q8_1*>(xq);
  cudaStream_t st = cur_stream();
#define BOOM_LAUNCH_RESIDENT_GROUPED(WALK)                                     \
  do {                                                                         \
    const int row_bytes = bpr * WALK::bytes;                                   \
    const int shared_stride = (row_bytes + 15) & ~15;                          \
    const size_t dyn =                                                         \
        (size_t(tile_rows) * size_t(shared_stride) <= 48u * 1024u)             \
            ? size_t(tile_rows) * size_t(shared_stride)                        \
            : 0u;                                                              \
    const int stride_arg = dyn != 0 ? shared_stride : 0;                       \
    BOOM_NOTE_LAUNCH(gemv_resident_grouped_q8_1_kernel<WALK>, grid, block,     \
                     dyn, st);                                                 \
    gemv_resident_grouped_q8_1_kernel<WALK><<<grid, block, dyn, st>>>(         \
        wp, slot_stride, order, work, n_work, xqp, y, bpr, xq_blocks,          \
        out_rows_i, xq_div_i, stride_arg);                                     \
  } while (0)
  switch (qt) {
    case QuantType::Q3_K: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ3_K); break;
    case QuantType::Q4_K: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ4_K); break;
    case QuantType::Q5_K: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ5_K); break;
    case QuantType::Q6_K: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ6_K); break;
    case QuantType::Q5_0: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ5_0); break;
    case QuantType::Q8_0: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ8_0); break;
    case QuantType::Q4_0: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkQ4_0); break;
    case QuantType::IQ3_XXS: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkIQ3_XXS); break;
    case QuantType::IQ3_S: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkIQ3_S); break;
    case QuantType::IQ2_S: BOOM_LAUNCH_RESIDENT_GROUPED(ResidentWalkIQ2_S); break;
    default: return false;
  }
#undef BOOM_LAUNCH_RESIDENT_GROUPED
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr,
                 "[gemv-resident-grouped] qt=%d rows=%u bpr=%u work=%u: %s\n",
                 int(qt), out_rows, blocks_per_row, max_work,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

// The quant types the merged sibling launch dispatches per row (G2). The
// legacy formats were D1's only members; the K-quants read the same q8_1
// activation and differ only in their per-row lane-to-block walk, so a merged
// launch runs each row exactly as that type's standalone kernel does.
static int sibling_slot_type(QuantType t) {
  switch (t) {
    case QuantType::Q5_0: return q8_1::kSlotQ5_0;
    case QuantType::Q8_0: return q8_1::kSlotQ8_0;
    case QuantType::Q3_K: return q8_1::kSlotQ3_K;
    case QuantType::Q4_K: return q8_1::kSlotQ4_K;
    case QuantType::Q5_K: return q8_1::kSlotQ5_K;
    case QuantType::Q6_K: return q8_1::kSlotQ6_K;
    case QuantType::IQ3_XXS: return q8_1::kSlotIQ3_XXS;
    case QuantType::IQ3_S: return q8_1::kSlotIQ3_S;
    case QuantType::IQ2_S: return q8_1::kSlotIQ2_S;
    case QuantType::IQ4_NL: return -1;
  }
  return -1;
}

// Ablation for the K-quant extension: SONICBOOM_GEMV_SIBLING_KQUANT=0 keeps
// the merged launch to the legacy formats, so a mixed group falls back to its
// members' separate launches — the pre-G2 execution of the same plan. Read
// once, like the other backend switches.
static bool gemv_sibling_kquant_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SONICBOOM_GEMV_SIBLING_KQUANT");
    return !(e && std::string_view(e) == "0");
  }();
  return enabled;
}

// Two or three projections over one q8_1 activation, one launch. The decode
// graph's siblings share their activation row for row, so the merged kernel
// lays the members' rows end to end and every row keeps its own type's
// lane-to-block walk and reduction: bit-identical per row, one ramp/tail for
// the group instead of one each. Members may be any of the supported quant
// types (D1 required all-legacy; G2 adds the K-quants, which is what Gemma's
// q3_K/q3_K/q5_K attention trio needs).
namespace {

// Validate the members of a sibling launch and upload what the kernel needs:
// the merged kernels take 2-3 projections over one activation, each with an
// optional exact-[rows] bias, and lay their rows end to end. Returns false —
// having written no output — for anything else, so the caller falls back to
// the members' separate launches.
bool prepare_sibling_slots(std::span<const GemvSibling> siblings,
                           q8_1::legacy_slot* slots, int* total_rows,
                           int* blocks_per_row) {
  if (siblings.size() < 2 || siblings.size() > 3) return false;
  uint32_t bpr_all = 0;
  for (std::size_t i = 0; i < siblings.size(); ++i) {
    const GemvSibling& s = siblings[i];
    if (!s.weight || !s.y) return false;
    const QuantizedTensor& W = *s.weight;
    if (!W.valid() || W.dims().size() != 2) return false;
    const int slot_type = sibling_slot_type(W.type());
    if (slot_type < 0) return false;
    if (!is_legacy_quant(W.type()) && !gemv_sibling_kquant_enabled())
      return false;
    const uint64_t cols = W.dims()[0];
    const uint64_t rows = W.dims()[1];
    if (rows == 0 || cols % q8_1::QK8_1 != 0) return false;
    // A K-quant row kernel walks 256-element super-blocks; a column count that
    // is not a whole number of them cannot be expressed (and cannot be a valid
    // K-quant weight either, but keep the merged launch from assuming it).
    if (!is_legacy_quant(W.type()) && cols % q8_1::QK_K != 0) return false;
    const uint32_t bpr = uint32_t(cols / q8_1::QK8_1);
    if (bpr == 0) return false;
    if (bpr_all == 0)
      bpr_all = bpr;
    else if (bpr_all != bpr)
      return false;  // not the same activation
    const float* d_bias = nullptr;
    if (!s.bias.empty()) {
      if (s.bias.size() != rows) return false;
      d_bias = static_cast<const float*>(
          upload_bytes(s.bias.data(), rows * sizeof(float)));
      if (!d_bias) return false;
    }
    const void* d_w = upload_weight(W);
    if (!d_w) return false;
    slots[i] = q8_1::legacy_slot{static_cast<const uint8_t*>(d_w), d_bias, s.y,
                                 int(rows), slot_type};
  }
  *total_rows = slots[0].rows + slots[1].rows + slots[2].rows;
  *blocks_per_row = int(bpr_all);
  return true;
}

// Launch the merged sibling kernel over prepared slots with a given decode WP
// split. `batch` false is the decode form (one activation row); true is the
// position-batched verify form, where `xq` is [n, cols/32] q8_1 blocks and
// every member's `y` is [n, rows]. WP = 1 is the untouched reference launch;
// WP > 1 uses the block-split sibling kernels (same fixed-order partial combine
// as the standalone decode WP kernels).
bool launch_sibling_slots_wp(const q8_1::legacy_slot (&slots)[3],
                             int total_rows, int blocks_per_row,
                             const BlockQ8_1* xq, bool batch, int n, int wp) {
  int wp_eff = (wp == 2 || wp == 4) ? wp : 1;
  while (wp_eff > 1 && !decode_wp_launchable(total_rows, wp_eff)) wp_eff /= 2;
  const dim3 block(32, 8);
  if (!batch) {
    if (wp_eff == 1) {
      const dim3 grid(1, (total_rows + 7) / 8);
      BOOM_NOTE_LAUNCH(q8_1::gemv_legacy_siblings_q8_1, grid, block, 0,
                       cur_stream());
      q8_1::gemv_legacy_siblings_q8_1<<<grid, block, 0, cur_stream()>>>(
          slots[0], slots[1], slots[2],
          reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row);
    } else {
      const int rpb = 8 / wp_eff;
      const dim3 grid(1, (total_rows + rpb - 1) / rpb);
      if (wp_eff == 4) {
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_legacy_siblings_q8_1_wp",
            ::sonicboom::planner::plan_detail::tp_label({{"WP", 4}}), grid,
            block, 0, cur_stream());
        q8_1::gemv_legacy_siblings_q8_1_wp<4>
            <<<grid, block, 0, cur_stream()>>>(
                slots[0], slots[1], slots[2],
                reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row);
      } else {
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_legacy_siblings_q8_1_wp",
            ::sonicboom::planner::plan_detail::tp_label({{"WP", 2}}), grid,
            block, 0, cur_stream());
        q8_1::gemv_legacy_siblings_q8_1_wp<2>
            <<<grid, block, 0, cur_stream()>>>(
                slots[0], slots[1], slots[2],
                reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row);
      }
    }
  } else {
    if (wp_eff == 1) {
      const dim3 grid(1, (total_rows + 7) / 8);
      if (grid.y > 65535) return false;  // wide group; keep it split
      BOOM_NOTE_LAUNCH_TP(
          "q8_1::gemv_legacy_siblings_batched",
          ::sonicboom::planner::plan_detail::tp_label(
              {{"T", q8_1::GEMV_BATCH_T}}),
          grid, block, 0, cur_stream());
      q8_1::gemv_legacy_siblings_batched_q8_1<q8_1::GEMV_BATCH_T>
          <<<grid, block, 0, cur_stream()>>>(
              slots[0], slots[1], slots[2],
              reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row,
              n);
    } else {
      const int rpb = 8 / wp_eff;
      const dim3 grid(1, (total_rows + rpb - 1) / rpb);
      if (grid.y > 65535) return false;
      if (wp_eff == 4) {
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_legacy_siblings_batched_wp",
            ::sonicboom::planner::plan_detail::tp_label(
                {{"T", q8_1::GEMV_BATCH_T}, {"WP", 4}}),
            grid, block, 0, cur_stream());
        q8_1::gemv_legacy_siblings_batched_q8_1_wp<4>
            <<<grid, block, 0, cur_stream()>>>(
                slots[0], slots[1], slots[2],
                reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row,
                n);
      } else {
        BOOM_NOTE_LAUNCH_TP(
            "q8_1::gemv_legacy_siblings_batched_wp",
            ::sonicboom::planner::plan_detail::tp_label(
                {{"T", q8_1::GEMV_BATCH_T}, {"WP", 2}}),
            grid, block, 0, cur_stream());
        q8_1::gemv_legacy_siblings_batched_q8_1_wp<2>
            <<<grid, block, 0, cur_stream()>>>(
                slots[0], slots[1], slots[2],
                reinterpret_cast<const q8_1::block_q8_1*>(xq), blocks_per_row,
                n);
      }
    }
  }
  return cudaGetLastError() == cudaSuccess;
}

bool launch_sibling_slots(const q8_1::legacy_slot (&slots)[3], int total_rows,
                          int blocks_per_row, const BlockQ8_1* xq, bool batch,
                          int n) {
  int count = 0;
  for (int i = 0; i < 3; ++i)
    if (slots[i].w) ++count;
  const int wp = decode_gemv_wp_group_for(slots, count, blocks_per_row);
  return launch_sibling_slots_wp(slots, total_rows, blocks_per_row, xq, batch,
                                 n, wp);
}

}  // namespace

// Sibling-group decode WP warm-up: measure (or load) one split per group of
// 2-3 projections that share an activation (q/k/v trio, gate/up pair) at the
// model's own shapes. The group's pick is also copied to the members' standalone
// keys, so a path that falls back to per-member launches uses the same WP and
// stays bit-identical to the merged decode launch. A no-op on a canonical-
// numerics device, when q8_1 is unavailable, or under the env pin.
void warm_decode_gemv_wp_group(const QuantizedTensor* const* weights, int count,
                               const char* build_id) {
  if (!available() || !q8_1_enabled() || !weights || count < 2 || count > 3)
    return;
  if (decode_gemv_wp_env() != 0) return;
  if (!tune::enabled() || tune::numerics_fixed()) return;
  decode_wp_adopt_build_id(build_id);
  const QuantizedTensor* w[3] = {weights[0], weights[1], weights[2]};
  if (!w[0] || !w[0]->valid() || w[0]->dims().size() != 2) return;
  const int64_t cols64 = int64_t(w[0]->dims()[0]);
  if (cols64 <= 0 || cols64 % 32 != 0) return;
  const int cols = int(cols64);
  int types[3] = {0, 0, 0};
  int rows[3] = {0, 0, 0};
  int total_rows = 0;
  int weight_bpr_min = INT32_MAX;
  for (int i = 0; i < count; ++i) {
    if (!w[i] || !w[i]->valid() || w[i]->dims().size() != 2) return;
    if (int64_t(w[i]->dims()[0]) != cols64) return;
    const int64_t r = int64_t(w[i]->dims()[1]);
    if (r <= 0) return;
    const int slot = sibling_slot_type(w[i]->type());
    if (slot < 0) return;
    if (!is_legacy_quant(w[i]->type()) && cols % q8_1::QK_K != 0) return;
    const QuantTypeInfo* info = quant_type_info(w[i]->type());
    if (!info) return;
    const int wbpr = cols / int(info->block_size);
    if (wbpr < 8) return;
    weight_bpr_min = std::min(weight_bpr_min, wbpr);
    types[i] = slot;
    rows[i] = int(r);
    total_rows += int(r);
  }
  if (weight_bpr_min < 8) return;
  const int sms = mmq_sm_count();
  if (total_rows / 8 >= 4 * sms) return;
  const int bpr = cols / 32;
  const std::string key = decode_wp_group_key(types, rows, count, cols);

  int chosen = 0;
  if (decode_wp_map_get(key, &chosen)) {
    // already resolved in this process
  } else {
    if (tune::enabled() && !g_decode_wp_build_id.empty()) {
      const auto rec = tune::lookup("decode-gemv-wp", key,
                                    decode_wp_build_hash(g_decode_wp_build_id),
                                    __builtin_FUNCTION());
      const auto wp_it = rec.find("wp");
      const auto k_it = rec.find("k");
      if (wp_it != rec.end() &&
          (wp_it->second == 1 || wp_it->second == 2 || wp_it->second == 4) &&
          k_it != rec.end() &&
          k_it->second == decode_wp_build_hash(g_decode_wp_build_id))
        chosen = wp_it->second;
    }
    if (chosen == 0) {
      tune::trace_event("measure", "decode-gemv-wp", key,
                        std::to_string(
                            decode_wp_build_hash(g_decode_wp_build_id)),
                        __builtin_FUNCTION());
      // Synthetic zero buffers: one weight buffer per member, one activation
      // row (cols/32 q8_1 blocks), one [total_rows] output.
      void* dw[3] = {nullptr, nullptr, nullptr};
      void* dxq = nullptr;
      float* dy = nullptr;
      bool ok = true;
      const size_t abytes = size_t(bpr) * sizeof(q8_1::block_q8_1);
      const size_t ybytes = size_t(total_rows) * sizeof(float);
      for (int i = 0; i < count && ok; ++i) {
        const QuantTypeInfo* info = quant_type_info(w[i]->type());
        const size_t wbytes = size_t(rows[i]) * size_t(cols / int(info->block_size)) *
                              size_t(info->bytes_per_block);
        if (!mmq_probe_alloc(&dw[i], wbytes)) ok = false;
        else cudaMemset(dw[i], 0, wbytes);
      }
      if (ok && !mmq_probe_alloc(&dxq, abytes)) ok = false;
      if (ok && !mmq_probe_alloc(reinterpret_cast<void**>(&dy), ybytes))
        ok = false;
      if (ok) {
        cudaMemset(dxq, 0, abytes);
        q8_1::legacy_slot slots[3] = {};
        int off = 0;
        for (int i = 0; i < count; ++i) {
          slots[i] = q8_1::legacy_slot{static_cast<const uint8_t*>(dw[i]),
                                       nullptr, dy + off, rows[i], types[i]};
          off += rows[i];
        }
        const auto* xq = static_cast<const q8_1::block_q8_1*>(dxq);
        int best = 1;
        double best_ms = 0.0;
        for (int wp : kDecodeWpMeasured) {
          if (!decode_wp_launchable(total_rows, wp)) continue;
          for (int i = 0; i < kDecodeWpWarm; ++i)
            (void)launch_sibling_slots_wp(
                slots, total_rows, bpr, reinterpret_cast<const BlockQ8_1*>(xq),
                false, 1, wp);
          cudaEvent_t begin = nullptr, end = nullptr;
          if (cudaEventCreate(&begin) != cudaSuccess) break;
          if (cudaEventCreate(&end) != cudaSuccess) {
            cudaEventDestroy(begin);
            break;
          }
          double times[kDecodeWpTimed];
          for (int i = 0; i < kDecodeWpTimed; ++i) {
            times[i] = 0.0;
            cudaEventRecord(begin, cur_stream());
            (void)launch_sibling_slots_wp(
                slots, total_rows, bpr, reinterpret_cast<const BlockQ8_1*>(xq),
                false, 1, wp);
            cudaEventRecord(end, cur_stream());
            cudaEventSynchronize(end);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, begin, end);
            times[i] = double(ms);
          }
          cudaEventDestroy(begin);
          cudaEventDestroy(end);
          std::sort(times, times + kDecodeWpTimed);
          const double ms =
              tune::jitter_measured_ms(times[kDecodeWpTimed / 2]);
          cudaGetLastError();
          if (ms > 0.0 && (best_ms <= 0.0 || ms < best_ms * 0.98)) {
            best = wp;
            best_ms = ms;
          }
        }
        chosen = best;
      }
      if (chosen == 0) chosen = 1;
      for (int i = 0; i < count; ++i)
        if (dw[i]) cudaFree(dw[i]);
      if (dxq) cudaFree(dxq);
      if (dy) cudaFree(dy);
      decode_wp_record_key(key, chosen);
    } else {
      decode_wp_map_set(key, chosen);
    }
  }
  // Keep any per-member fallback launch on the same split as the group.
  for (int i = 0; i < count; ++i) {
    int member_wp = 1;
    const std::string mkey = decode_wp_key(w[i]->type(), rows[i], cols);
    if (!decode_wp_map_get(mkey, &member_wp))
      decode_wp_record_key(mkey, chosen);
  }
}

bool gemv_q8_1_siblings_dev(std::span<const GemvSibling> siblings,
                            const BlockQ8_1* xq) {
  if (!available() || !xq) return false;
  q8_1::legacy_slot slots[3] = {};
  int total_rows = 0, blocks_per_row = 0;
  if (!prepare_sibling_slots(siblings, slots, &total_rows, &blocks_per_row))
    return false;
  return launch_sibling_slots(slots, total_rows, blocks_per_row, xq,
                              /*batch=*/false, 1);
}

// Multi-position form of gemv_q8_1_siblings_dev (the verify step): the same
// merged launch, with each row computing the n positions of the step. Every
// (row, position) value is bit-identical to the single-position merged kernel
// on that position.
bool gemv_q8_1_siblings_batched_dev(std::span<const GemvSibling> siblings,
                                    const BlockQ8_1* xq, int n) {
  if (!available() || !xq || n <= 0) return false;
  q8_1::legacy_slot slots[3] = {};
  int total_rows = 0, blocks_per_row = 0;
  if (!prepare_sibling_slots(siblings, slots, &total_rows, &blocks_per_row))
    return false;
  return launch_sibling_slots(slots, total_rows, blocks_per_row, xq,
                              /*batch=*/true, n);
}

// CLO Level 2: fused gate/up gemv + activation * up + q8_1 quantize.
//
// One block produces one complete 32-element block_q8_1 of the intermediate
// activation directly from the q8_1 input: each of the 8 warps computes 4 rows
// of the gate and the matching 4 rows of the up projection with the same
// per-row lane walk and reduction as the merged sibling gemv at WP = 1 (so the
// values are the same bits the unfused path writes), stores the 32 gate and 32
// up results in shared memory, and warp 0 applies silu(g)*u or gelu_fp16(g)*u,
// reduces the amax across its 32 lanes and writes the q8_1 block (scale and
// quants) with the same arithmetic as silu/gelu_mul_quantize_q8_1_kernel. The
// f32 gate/up intermediates are never materialized, and the three launches of
// the unfused path (sibling gemv, act_mul_quantize) become one.
//
// ACT: 0 = silu (SwiGLU), 1 = gelu_fp16 (GeGLU). `outp` is [npos, rows/32]
// block_q8_1, position-major, matching the q8_1 activation layout; `y` is
// [npos, blocks_per_row]. grid = (rows/32, npos), block = 256.
template <int ACT>
__global__ void fused_gate_up_act_q8_1_kernel(
    q8_1::legacy_slot gate, q8_1::legacy_slot up,
    const q8_1::block_q8_1* __restrict__ y, int blocks_per_row,
    q8_1::block_q8_1* __restrict__ outp, int npos) {
  const int ib = blockIdx.x;
  const int p = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = ib * 32;
  const q8_1::block_q8_1* yp = y + (size_t)p * blocks_per_row;
  __shared__ float sg[32];
  __shared__ float su[32];
  for (int l = warp; l < 32; l += 8) {
    const int r = r0 + l;
    float g = q8_1::gemv_sibling_partial_wp<1>(gate, r, yp, blocks_per_row,
                                               lane, 0);
    float u = q8_1::gemv_sibling_partial_wp<1>(up, r, yp, blocks_per_row,
                                               lane, 0);
    if (lane == 0) {
      if (gate.bias) g += gate.bias[r];
      if (up.bias) u += up.bias[r];
      sg[l] = g;
      su[l] = u;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float g = sg[lane];
    const float u = su[lane];
    const float v = (ACT == 0) ? (g / (1.0f + expf(-g))) * u
                               : gelu_fp16(g) * u;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    q8_1::block_q8_1* ob =
        outp + (size_t)p * (gate.rows / 32) + ib;
    if (lane == 0) ob->d = d;
    ob->qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
  }
}

bool fused_gate_up_act_q8_1_type_supported(QuantType qt) {
  switch (qt) {
    case QuantType::Q3_K:
    case QuantType::Q4_K:
    case QuantType::Q5_K:
    case QuantType::Q6_K:
    case QuantType::Q8_0:
      return true;
    default:
      return false;
  }
}

bool fused_gate_up_act_q8_1_dev(const QuantizedTensor& gate,
                                std::span<const float> gate_bias,
                                const QuantizedTensor& up,
                                std::span<const float> up_bias,
                                const BlockQ8_1* xq, BlockQ8_1* yq, int npos,
                                bool gelu) {
  if (!available() || !q8_1_enabled() || !xq || !yq || npos <= 0) return false;
  if (!gate.valid() || gate.dims().size() != 2) return false;
  if (!up.valid() || up.dims().size() != 2) return false;
  if (!fused_gate_up_act_q8_1_type_supported(gate.type())) return false;
  if (!fused_gate_up_act_q8_1_type_supported(up.type())) return false;
  const uint64_t cols = gate.dims()[0];
  const uint64_t rows = gate.dims()[1];
  if (up.dims()[0] != cols || up.dims()[1] != rows) return false;
  if (cols == 0 || cols % q8_1::QK8_1 != 0) return false;
  if (rows == 0 || rows % 32 != 0 || rows > uint64_t(INT_MAX)) return false;
  // K-quant rows walk 256-element super-blocks.
  const auto kquant = [](QuantType qt) { return qt != QuantType::Q8_0; };
  if ((kquant(gate.type()) || kquant(up.type())) &&
      cols % q8_1::QK_K != 0)
    return false;
  const uint64_t blocks_per_row64 = cols / q8_1::QK8_1;
  if (blocks_per_row64 == 0 || blocks_per_row64 > uint64_t(INT_MAX))
    return false;

  const float* d_gate_bias = nullptr;
  if (!gate_bias.empty()) {
    if (gate_bias.size() != rows) return false;
    d_gate_bias = static_cast<const float*>(
        upload_bytes(gate_bias.data(), rows * sizeof(float)));
    if (!d_gate_bias) return false;
  }
  const float* d_up_bias = nullptr;
  if (!up_bias.empty()) {
    if (up_bias.size() != rows) return false;
    d_up_bias = static_cast<const float*>(
        upload_bytes(up_bias.data(), rows * sizeof(float)));
    if (!d_up_bias) return false;
  }
  const void* d_gate = upload_weight(gate);
  if (!d_gate) return false;
  const void* d_up = upload_weight(up);
  if (!d_up) return false;

  const int gate_type = sibling_slot_type(gate.type());
  const int up_type = sibling_slot_type(up.type());
  if (gate_type < 0 || up_type < 0) return false;
  const q8_1::legacy_slot gs{static_cast<const uint8_t*>(d_gate), d_gate_bias,
                             nullptr, int(rows), gate_type};
  const q8_1::legacy_slot us{static_cast<const uint8_t*>(d_up), d_up_bias,
                             nullptr, int(rows), up_type};
  const int blocks_per_row = int(blocks_per_row64);
  const dim3 grid(int(rows / 32), npos);
  const auto* xqp = reinterpret_cast<const q8_1::block_q8_1*>(xq);
  auto* yqp = reinterpret_cast<q8_1::block_q8_1*>(yq);
  if (gelu) {
    BOOM_NOTE_LAUNCH_TP(
        "fused_gate_up_act_q8_1_kernel",
        ::sonicboom::planner::plan_detail::tp_label({{"ACT", 1}}), grid, 256,
        0, cur_stream());
    fused_gate_up_act_q8_1_kernel<1><<<grid, 256, 0, cur_stream()>>>(
        gs, us, xqp, blocks_per_row, yqp, npos);
  } else {
    BOOM_NOTE_LAUNCH_TP(
        "fused_gate_up_act_q8_1_kernel",
        ::sonicboom::planner::plan_detail::tp_label({{"ACT", 0}}), grid, 256,
        0, cur_stream());
    fused_gate_up_act_q8_1_kernel<0><<<grid, 256, 0, cur_stream()>>>(
        gs, us, xqp, blocks_per_row, yqp, npos);
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr, "[fused-gate-up-act] rows=%llu cols=%llu npos=%d: %s\n",
                 (unsigned long long)rows, (unsigned long long)cols, npos,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

// CLO Level 3: fused projection + residual add + next RMS-norm + q8_1
// quantize in one launch. The graph's decode residual stream is
//   y[row] = proj(row) [+ bias[row]] + residual[row]     (f32, written out)
//   yq      = quantize_q8_1(rms_norm(y, norm_weight, eps))
// so the f32 projection output and the normalized activation are never read
// back by separate launches. The projection rows run the same warp-per-row
// partial/reduction as the q8_1 gemv (WP warps per row as selected for the
// shape), the block completion counter elects the last block to run the norm +
// quantize over the completed y, and the last block's reduction emulates the
// 1024-thread rms_norm_quantize_q8_1_kernel tree in a 256-thread block so the
// output bytes are bit-identical to the unfused sequence (gemv_q8_1_dev +
// rms_norm_quantize_q8_1_dev) at the same WP.

// Emulation of block_sum_sq<R> with a 1024-thread block inside a 256-thread
// block: real warp w emulates virtual warps w + 8*k (k = 0..3), virtual thread
// tid + 256*k. Each virtual thread accumulates the same strided slice in the
// same order and runs the same shuffle-down tree, so the 32 virtual partials
// and the warp-0 final reduction match bit for bit.
template <typename R>
__device__ __forceinline__ typename R::acc_t block_sum_sq_emul_1024(
    const float* __restrict__ x, int n, typename R::part_t (&wp)[32]) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  typename R::acc_t acc[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) acc[k] = R::zero();
  for (int base = tid; base < n; base += 1024) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = base + 256 * k;
      if (idx < n) {
        const float v = x[idx];
        acc[k] = R::add_term(acc[k], __fmul_rn(v, v));
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    typename R::acc_t s = acc[k];
    for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
    if (lane == 0) wp[warp + 8 * k] = R::to_part(s);
  }
  __syncthreads();
  typename R::acc_t s = R::zero();
  if (warp == 0) {
    s = R::from_part(wp[lane]);
    for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
  }
  return s;
}

template <typename R, int WP>
__global__ void __launch_bounds__(256) fused_proj_residual_norm_q8_1_kernel(
    q8_1::legacy_slot w, const float* __restrict__ residual,
    const float* __restrict__ norm_w, int norm_n, float eps,
    const q8_1::block_q8_1* __restrict__ xq, int blocks_per_row,
    float* __restrict__ y, q8_1::block_q8_1* __restrict__ yq, int num_rows,
    int* __restrict__ counter) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wsub = warp % WP;
  const int rpb = 8 / WP;
  const int row = (int)blockIdx.y * rpb + warp / WP;
  __shared__ float part[8];
  const bool valid = row < num_rows;
  float p = 0.0f;
  if (valid)
    p = q8_1::gemv_sibling_partial_wp<WP>(w, row, xq, blocks_per_row, lane,
                                          wsub);
  if (lane == 0) part[warp] = p;
  __syncthreads();
  if (valid && lane == 0 && wsub == 0) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < WP; ++i) v += part[warp + i];
    if (w.bias) v += w.bias[row];
    v += residual[row];
    y[row] = v;
  }
  // Completion counter: every launched block counts once after its y writes
  // are fenced; the block observing the last increment runs the norm and
  // quantize over the now-complete y and resets the counter for the next
  // launch (stream order, no host memset).
  __threadfence();
  __syncthreads();
  __shared__ int is_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counter, 1);
    is_last = (old == (int)gridDim.y - 1) ? 1 : 0;
    if (is_last) *counter = 0;
  }
  __syncthreads();
  if (!is_last) return;

  __shared__ typename R::part_t wp_part[32];
  __shared__ float inv;
  const typename R::acc_t t = block_sum_sq_emul_1024<R>(y, norm_n, wp_part);
  if (threadIdx.x == 0) inv = 1.0f / sqrtf(R::mean_to_float(t, norm_n) + eps);
  __syncthreads();
  const float iv = inv;
  const int nblocks = norm_n / 32;
  for (int ib = warp; ib < nblocks; ib += 8) {
    const size_t base = (size_t)ib * 32;
    const float xv = y[base + lane];
    const float nv = norm_w ? xv * iv * norm_w[base + lane] : xv * iv;
    float amax = fmaxf(0.0f, fabsf(nv));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    if (lane == 0) yq[ib].d = d;
    yq[ib].qs[lane] = (d == 0.0f) ? int8_t(0) : int8_t(roundf(nv / d));
  }
}

bool fused_proj_residual_norm_q8_1_type_supported(QuantType qt) {
  return sibling_slot_type(qt) >= 0 && gemv_bias_epilogue_supported(qt);
}

namespace {
// Device completion counter for the fused epilogue kernel. Allocated once and
// zeroed; the last block resets it at the end of every launch, so captured
// graphs replay without any host-side memset.
int* fused_proj_residual_norm_counter() {
  static int* ctr = []() -> int* {
    int* p = nullptr;
    if (cudaMalloc(&p, sizeof(int)) != cudaSuccess) return nullptr;
    if (cudaMemset(p, 0, sizeof(int)) != cudaSuccess) {
      cudaFree(p);
      return nullptr;
    }
    return p;
  }();
  return ctr;
}

template <typename R>
void launch_fused_epilogue_r(int wp, const q8_1::legacy_slot& s,
                             const float* residual, const float* d_nw,
                             int norm_n, float eps,
                             const q8_1::block_q8_1* xq, int blocks_per_row,
                             float* y, q8_1::block_q8_1* yq, int num_rows,
                             int* counter, dim3 grid) {
  cudaStream_t st = cur_stream();
  switch (wp) {
    case 4:
      BOOM_NOTE_LAUNCH_TP(
          "fused_proj_residual_norm_q8_1_kernel",
          ::sonicboom::planner::plan_detail::tp_label({{"WP", 4}}), grid, 256,
          0, st);
      fused_proj_residual_norm_q8_1_kernel<R, 4><<<grid, 256, 0, st>>>(
          s, residual, d_nw, norm_n, eps, xq, blocks_per_row, y, yq, num_rows,
          counter);
      break;
    case 2:
      BOOM_NOTE_LAUNCH_TP(
          "fused_proj_residual_norm_q8_1_kernel",
          ::sonicboom::planner::plan_detail::tp_label({{"WP", 2}}), grid, 256,
          0, st);
      fused_proj_residual_norm_q8_1_kernel<R, 2><<<grid, 256, 0, st>>>(
          s, residual, d_nw, norm_n, eps, xq, blocks_per_row, y, yq, num_rows,
          counter);
      break;
    default:
      BOOM_NOTE_LAUNCH_TP(
          "fused_proj_residual_norm_q8_1_kernel",
          ::sonicboom::planner::plan_detail::tp_label({{"WP", 1}}), grid, 256,
          0, st);
      fused_proj_residual_norm_q8_1_kernel<R, 1><<<grid, 256, 0, st>>>(
          s, residual, d_nw, norm_n, eps, xq, blocks_per_row, y, yq, num_rows,
          counter);
      break;
  }
}
}  // namespace

bool fused_proj_residual_norm_q8_1_dev(const QuantizedTensor& W,
                                       std::span<const float> bias,
                                       const float* residual,
                                       std::span<const float> norm_weight,
                                       float eps, const BlockQ8_1* xq, float* y,
                                       BlockQ8_1* yq) {
  if (!available() || !xq || !residual || !y || !yq) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const QuantType qt = W.type();
  if (!fused_proj_residual_norm_q8_1_type_supported(qt)) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols == 0 || cols % q8_1::QK8_1 != 0) return false;
  if (rows == 0 || rows % 32 != 0 || rows > uint64_t(INT_MAX)) return false;
  if (qt != QuantType::Q8_0 && cols % q8_1::QK_K != 0) return false;
  if (!norm_weight.empty() && norm_weight.size() < (size_t)rows) return false;
  const uint64_t blocks_per_row64 = cols / q8_1::QK8_1;
  if (blocks_per_row64 == 0 || blocks_per_row64 > uint64_t(INT_MAX))
    return false;

  const float* d_bias = nullptr;
  if (!bias.empty()) {
    if (bias.size() != rows ||
        !gemv_bias_epilogue_supported(qt))
      return false;
    d_bias = static_cast<const float*>(
        upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  const float* d_nw = nullptr;
  if (!norm_weight.empty()) {
    d_nw = static_cast<const float*>(
        upload_bytes(norm_weight.data(), rows * sizeof(float)));
    if (!d_nw) return false;
  }
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  const int type = sibling_slot_type(qt);
  if (type < 0) return false;
  int* counter = fused_proj_residual_norm_counter();
  if (!counter) return false;

  const int blocks_per_row = int(blocks_per_row64);
  const int num_rows = int(rows);
  const q8_1::legacy_slot s{static_cast<const uint8_t*>(d_w), d_bias, nullptr,
                            num_rows, type};
  const auto* xqp = reinterpret_cast<const q8_1::block_q8_1*>(xq);
  auto* yqp = reinterpret_cast<q8_1::block_q8_1*>(yq);

  int wp = decode_gemv_wp_for(qt, num_rows, int(cols));
  if (wp != 2 && wp != 4) wp = 1;
  while (wp > 1 && !decode_wp_launchable(num_rows, wp)) wp /= 2;
  const int rpb = 8 / wp;
  const dim3 grid(1, (num_rows + rpb - 1) / rpb);
  switch (sonicboom::planner::device_reduce_mode()) {
    case sonicboom::compiler::ReduceMode::Df32:
      launch_fused_epilogue_r<sonicboom::nn::cuda::SumDf32>(
          wp, s, residual, d_nw, num_rows, eps, xqp, blocks_per_row, y, yqp,
          num_rows, counter, grid);
      break;
    case sonicboom::compiler::ReduceMode::F32:
      launch_fused_epilogue_r<sonicboom::nn::cuda::SumF32>(
          wp, s, residual, d_nw, num_rows, eps, xqp, blocks_per_row, y, yqp,
          num_rows, counter, grid);
      break;
    default:
      launch_fused_epilogue_r<sonicboom::nn::cuda::SumF64>(
          wp, s, residual, d_nw, num_rows, eps, xqp, blocks_per_row, y, yqp,
          num_rows, counter, grid);
      break;
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    std::fprintf(stderr, "[fused-proj-norm] rows=%llu cols=%llu: %s\n",
                 (unsigned long long)rows, (unsigned long long)cols,
                 cudaGetErrorString(e));
  return e == cudaSuccess;
}

bool gemv_q8_1_batched_dev(const QuantizedTensor& W, const BlockQ8_1* xq,
                           float* y, int n, std::span<const float> bias,
                           const float* add) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (!xq || !y || n <= 0) return false;
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());  // exact
  if (blocks_per_row == 0) return false;
  const float* d_bias = nullptr;
  if (!bias.empty()) {
    if (bias.size() != rows || !gemv_bias_epilogue_supported(W.type()))
      return false;
    d_bias = static_cast<const float*>(
        upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  if (add && !gemv_bias_epilogue_supported(W.type())) return false;
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  const int decode_wp = decode_gemv_wp_for(W.type(), int(rows), int(cols));
  if (decode_wp > 1) {
    launch_gemv_q8_1_batched_wp(
        W.type(), decode_wp, static_cast<const uint8_t*>(d_w),
        reinterpret_cast<const q8_1::block_q8_1*>(xq), y, int(blocks_per_row),
        int(rows), n, d_bias, add);
  } else {
    launch_gemv_q8_1_batched(
        W.type(), verify_gemv_wp_for(W.type(), int(rows), int(cols), n),
        static_cast<const uint8_t*>(d_w),
        reinterpret_cast<const q8_1::block_q8_1*>(xq), y, int(blocks_per_row),
        int(rows), n, d_bias, add);
  }
  return cudaGetLastError() == cudaSuccess;
}

// Multi-row quantized matvec (the verify step's positions, the
// QuantizedMatmul form that carries a plain f32 activation): quantize every
// row to q8_1 with one launch, then the row-invariant batched gemv. Row i is
// bit-identical to matvec_f32_dev on that row — the q8_1 quantize is per-block
// elementwise, and the batched mmvq's per-position arithmetic is the
// single-column gemv's (B2 audit). Declines when the q8_1 path is disabled, so
// the caller keeps its per-row vec_dot gemv.
bool matvec_f32_rows_dev(const QuantizedTensor& W, const float* x, float* y,
                         int n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  if (!x || !y || n <= 0) return false;
  if (!q8_1_enabled()) return false;
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());
  if (blocks_per_row == 0) return false;
  const int nblocks = int(cols / q8_1::QK8_1) * n;
  if (nblocks <= 0) return false;
  q8_1::block_q8_1* d_q8 = static_cast<q8_1::block_q8_1*>(
      grow_scratch(g_q8, g_q8_bytes,
                   (size_t)nblocks * sizeof(q8_1::block_q8_1)));
  if (!d_q8) return false;
  BOOM_NOTE_LAUNCH(q8_1::quantize_q8_1, q8_1::quantize_q8_1_grid(nblocks),
                 q8_1::kQuantizeBlockThreads, 0, cur_stream());
  q8_1::quantize_q8_1<<<q8_1::quantize_q8_1_grid(nblocks),
                        q8_1::kQuantizeBlockThreads, 0, cur_stream()>>>(
      x, d_q8, nblocks);
  const bool ok = gemv_q8_1_batched_dev(
      W, reinterpret_cast<const BlockQ8_1*>(d_q8), y, n);
  return ok;
}

// q8_1 activation blocks consumed per *weight* block. A K-quant weight block
// spans 256 elements, i.e. 8 of the 32-element q8_1 blocks; a legacy Q5_0/Q8_0
// weight block spans exactly 32 elements, i.e. one. The flat activation layout
// is the same either way (cols/32 blocks per position), but the weight-strided
// indexing differs, so every site that has to know must ask this.
inline int q8_1_blocks_per_weight_block(QuantType qt) {
  return is_legacy_quant(qt) ? 1 : (q8_1::QK_K / q8_1::QK8_1);
}

// Quantize x -> q8_1 (int8 + per-32-block scale) into the device scratch, then
// run the warp-per-row dp4a kernels (each row is written once by lane 0, so no
// zero-fill). This mirrors llama.cpp's mul_mat_vec_q path.
bool launch_gemv_q8_1(QuantType qt, const uint8_t* wp, const float* xp, float* yp,
                      int blocks_per_row, int num_rows) {
  const size_t nblocks = (size_t)blocks_per_row * q8_1_blocks_per_weight_block(qt);
  q8_1::block_q8_1* d_q8 = static_cast<q8_1::block_q8_1*>(
      grow_scratch(g_q8, g_q8_bytes, nblocks * sizeof(q8_1::block_q8_1)));
  if (!d_q8) return false;

  BOOM_NOTE_LAUNCH(q8_1::quantize_q8_1, q8_1::quantize_q8_1_grid(nblocks), q8_1::kQuantizeBlockThreads, 0, cur_stream());
  q8_1::quantize_q8_1<<<q8_1::quantize_q8_1_grid(nblocks), q8_1::kQuantizeBlockThreads, 0, cur_stream()>>>(xp, d_q8, int(nblocks));

  launch_gemv_q8_1_from_quantized(qt, wp, d_q8, yp, blocks_per_row, num_rows);
  return cudaGetLastError() == cudaSuccess;
}

bool matvec_f32(const QuantizedTensor& W, std::span<const float> x,
                std::span<float> y) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (x.size() < cols || y.size() < rows) return false;
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = upload_weight(W);
  if (!d_w) return false;

  void* d_x = grow_scratch(g_dx, g_dx_bytes, cols * sizeof(float));
  void* d_y = grow_scratch(g_dy, g_dy_bytes, rows * sizeof(float));
  if (!d_x || !d_y) return false;

  const auto t0 = std::chrono::steady_clock::now();
  if (cudaMemcpy(d_x, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice) !=
      cudaSuccess)
    return false;
  // Dispatch: cooperative warp-per-row for the large FFN weights, one-thread-per-
  // block for the small attention projections (see launch_gemv).
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  const float* xp = static_cast<const float*>(d_x);
  float* yp = static_cast<float*>(d_y);
  const int num_rows = int(rows);
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  if (q8_1_enabled())
    launch_gemv_q8_1(W.type(), wp, xp, yp, int(blocks_per_row), num_rows);
  else
    launch_gemv(W.type(), wp, xp, yp, int(blocks_per_row), num_rows);
  cudaEventRecord(ev1);
  if (cudaGetLastError() != cudaSuccess) return false;

  const bool ok = cudaMemcpy(y.data(), d_y, rows * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess;
  const auto t1 = std::chrono::steady_clock::now();
  cudaEventSynchronize(ev1);
  float kms = 0.0f;
  cudaEventElapsedTime(&kms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  g_prof_kernel_ms += kms;
  g_prof_copy_ms += std::chrono::duration<double, std::milli>(t1 - t0).count() - kms;
  ++g_prof_calls;
  return ok;
}

// Device-resident variant (Phase 6a Option A): same gemv, but x and y are device
// buffers and no host copy happens — the caller keeps the activation resident and
// chains this back-to-back with other device kernels. W is uploaded+cached exactly
// as in matvec_f32.
namespace {

// The gemv over a weight copy that is already on the device. Shared by the
// uploading form (whose cache provides d_w) and the expert pool's slots.
bool matvec_f32_weight_dev(const QuantizedTensor& W, const void* d_w,
                           const float* x, float* y) {
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  const int num_rows = int(rows);
  if (q8_1_enabled())
    return launch_gemv_q8_1(W.type(), wp, x, y, int(blocks_per_row), num_rows);
  launch_gemv(W.type(), wp, x, y, int(blocks_per_row), num_rows);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool matvec_f32_dev(const QuantizedTensor& W, const float* x, float* y) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  if (!x || !y) return false;

  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return matvec_f32_weight_dev(W, d_w, x, y);
}

// The expert pool's form: W's host bytes are never read, and no cache entry is
// created or consulted.
bool matvec_f32_device_weight(const QuantizedTensor& W, const void* d_w,
                              std::span<const float> x, std::span<float> y) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2 || !d_w) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (x.size() < cols || y.size() < rows) return false;

  void* d_x = grow_scratch(g_dx, g_dx_bytes, cols * sizeof(float));
  void* d_y = grow_scratch(g_dy, g_dy_bytes, rows * sizeof(float));
  if (!d_x || !d_y) return false;
  if (cudaMemcpy(d_x, x.data(), cols * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  if (!matvec_f32_weight_dev(W, d_w, static_cast<const float*>(d_x),
                             static_cast<float*>(d_y)))
    return false;
  return cudaMemcpy(y.data(), d_y, rows * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Both operands device-resident: the gemv kernel exactly as above, with no
// staging copies and no synchronisation. Used by the device-side mixture of
// experts, which keeps the activations in place across the whole node.
bool matvec_f32_dev_device_weight(const QuantizedTensor& W, const void* d_w,
                                  const float* x, float* y) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2 || !d_w || !x || !y) return false;
  return matvec_f32_weight_dev(W, d_w, x, y);
}

// Batched (prefill) matmul: Y = W @ X for X [cols, n] (n innermost) and Y
// [rows, n] (n innermost). The q8_1 path transposes X to [n, cols], quantizes
// each position's activation to q8_1 (contiguous blocks), then runs one batched
// warp-per-row kernel that reuses each weight block across a tile of positions —
// so the weight is read once per batch instead of once per column. The per-column
// arithmetic is bit-identical to matvec_f32_dev (same vec_dot + same
// quantize_q8_1), so this matches the CPU matmul_f32 to the same fp32 tolerance
// and keeps prefill/decode quantization consistent. The fp32 fallback
// (SONICBOOM_GEMV_F32=1) keeps the n× gather/gemv/scatter loop. n == 1 falls
// back to the single-column path.
// cuBLAS fp16 batched matmul (C.1): Y = W @ X for X [cols, n] (n innermost),
// Y [rows, n]. Dequantize W's packed blocks to fp16 (row-major [rows, cols])
// into a reusable scratch buffer, convert X to fp16, then one cublasGemmEx
// (fp16 in, fp32 out, CUBLAS_COMPUTE_32F → tensor cores on SM_86). The
// dequantize/convert run once and are amortized over all n columns, and the
// tensor-core GEMM is far cheaper than the dp4a per-column gemv it replaces.
//
// cuBLAS is column-major. With position-major X == row-major [n, cols] (==
// column-major [cols, n]) and W fp16 == row-major [rows, cols] (== column-major
// [cols, rows]), the GEMM writes Y [n, rows] directly with A = W^T (op=T,
// lda=cols), B = X (op=N, ldb=cols), C = Y (m=rows, n=n, ldc=rows):
//   Y[c, r] = sum_k W[r,k] X[c,k].
//
// Fixed column-block width for the standard profile. cuBLAS chooses its kernel
// (and any split-K schedule) from the problem shape, so one GEMM whose n is the
// batch makes every output column's rounding depend on the segment length: the
// same prompt position computed in a 34-token segment and in an 8-token prefix
// segment comes out differently, and a prefix-reuse continuation stops matching
// a full prefill (measured on DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M, whose
// attn_v/ffn_down are Q6_K and take this path: 8 vs 32/64/128/200 columns all
// diverge; strict's 16-step stream survives only because its margins do). Under
// standard every call is therefore shaped (m=rows, n=128, k=cols) — full blocks
// read the position-major activation directly, the tail is zero-padded — exactly
// like the dense path's kDenseCublasWidth blocking. The strict profile keeps the
// historical single GEMM byte for byte, because its goldens predate the profile
// switch. SONICBOOM_CUBLAS_F16_BLOCK=0 restores the single GEMM for A/B.
// Width = the prefill segment extent (kDefaultPrefillChunk, and Gemma's SWA
// ring, both 512). A full segment is then one GEMM at the same n the strict
// profile's single GEMM runs at, so the two agree on every full segment instead
// of differing by cuBLAS's n-dependent reduction order. Measured at 128:
// boom-r5's prefill corpus gate put standard at +0.58% (Qwen) / +1.50%
// (DeepSeek) corpus ppl vs strict, with the difference vanishing at every
// non-tail position once the block width matched the segment.
//
// A short final segment does not pay for the padding: it runs at its real width
// through cuBLASLt with the algorithm cuBLAS chooses for the 512-column block
// (matmul_f16_lt_tail below), so it keeps the same per-column numerics without
// the padded FLOPs. Padding a 64-token prefix-reuse suffix to 512 made that
// suffix 44% slower than strict on Qwen2.5-0.5B (F2 of boom-r5).
constexpr int kCublasF16BlockWidth = 512;

bool cublas_f16_blocking_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SONICBOOM_CUBLAS_F16_BLOCK");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return enabled;
}

// Zero-padded tail block for the blocked fp16 matmul (the fallback when
// cuBLASLt cannot pin the 512-column algorithm), in the position-major layout
// the full blocks read (dst[p*cols + i] = cast(X[(c0+p)*cols + i]) for
// p < chunk_n, zero beyond). Same conversion as cast_f32_f16, so a position in
// a tail block sees the same activation values as in a full block.
__global__ void pad_f16_tail_kernel(const float* __restrict__ x,
                                    __half* __restrict__ dst, int cols, int c0,
                                    int chunk_n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= cols * kCublasF16BlockWidth) return;
  const int p = idx / cols;
  const int i = idx - p * cols;
  dst[idx] =
      (p < chunk_n) ? __float2half_rn(x[(size_t)(c0 + p) * cols + i]) : __half(0.0f);
}

// Drop the padding positions of a [width, rows] result block into the
// position-major output at position offset c0.
__global__ void copyback_f16_tail_kernel(const float* __restrict__ src,
                                         float* __restrict__ dst, int rows,
                                         int c0, int chunk_n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= chunk_n * rows) return;
  const int p = idx / rows;
  const int r = idx - p * rows;
  dst[(size_t)(c0 + p) * rows + r] = src[(size_t)p * rows + r];
}

// ---------------------------------------------------------------------------
// cuBLASLt tail block: a short final segment runs at its real width with the
// algorithm cuBLAS picks for the 512-column block, so its columns keep the full
// block's numerics (batch invariance) without the padded FLOPs. Verified on
// every (m, k) class of the three campaign models: the pinned algorithm gives
// bit-identical columns 0..W-1 against the 512-column GEMM at W = 1, 3, 37, 64,
// 100, 256, 511, and cuBLASLt's 512-column choice equals cublasGemmEx's.
// SONICBOOM_CUBLAS_LT_TAIL=0 restores the zero-padded 512-column tail.
struct TailLtKernel {
  cublasLtMatmulAlgo_t algo{};
  size_t workspace = 0;
};

bool cublas_lt_tail_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SONICBOOM_CUBLAS_LT_TAIL");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return enabled;
}

// Workspace for the pinned tail algorithms (sized to the largest one asked
// for). The algorithms seen so far need none; the buffer exists so a heuristic
// that does ask for one never forces a malloc inside a graph capture.
void* g_lt_ws = nullptr;
size_t g_lt_ws_bytes = 0;

cublasLtHandle_t tail_lt_handle() {
  static cublasLtHandle_t h = nullptr;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (!h && cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
  return h;
}

// The algorithm for (rows, cols) under the 512-column shape, chosen once per
// process. False when cuBLASLt has no candidate or the heuristic would have to
// run inside a graph capture (host work is not capturable); the caller then
// uses the padded block.
bool tail_lt_kernel(cublasLtHandle_t lt, cublasLtMatmulDesc_t op,
                    cublasLtMatrixLayout_t ad, cublasLtMatrixLayout_t bd,
                    cublasLtMatrixLayout_t cd, int rows, int cols,
                    TailLtKernel& out) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, std::optional<TailLtKernel>> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find({rows, cols});
  if (it != cache.end()) {
    if (!it->second) return false;
    out = *it->second;
    return true;
  }
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cur_stream(), &cs) != cudaSuccess ||
      cs != cudaStreamCaptureStatusNone)
    return false;
  std::optional<TailLtKernel> picked;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
  int found = 0;
  if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
    if (cublasLtMatmulAlgoGetHeuristic(lt, op, ad, bd, cd, cd, pref, 1, &heur,
                                       &found) == CUBLAS_STATUS_SUCCESS &&
        found > 0) {
      TailLtKernel k;
      k.algo = heur.algo;
      k.workspace = heur.workspaceSize;
      picked = k;
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  cache.insert({{rows, cols}, picked});
  if (!picked) return false;
  out = *picked;
  return true;
}

// Y[c0 .. c0+chunk_n) = W @ X[c0 .. c0+chunk_n), W fp16 row-major [rows, cols],
// X fp16 position-major [n, cols], Y fp32 position-major [n, rows]. Same GEMM
// as the full block (A = W^T column-major, B = the activation positions), run at
// the tail width with the full block's algorithm.
bool matmul_f16_lt_tail(const __half* wf, const __half* xf, float* y, int rows,
                        int cols, int chunk_n) {
  cublasLtHandle_t lt = tail_lt_handle();
  if (!lt) return false;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t ad = nullptr, bd_full = nullptr, cd_full = nullptr;
  cublasLtMatrixLayout_t bd = nullptr, cd = nullptr;
  bool ok = false;
  TailLtKernel k{};
  const cublasOperation_t tr_a = CUBLAS_OP_T, tr_b = CUBLAS_OP_N;
  if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tr_a,
                                     sizeof(tr_a)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tr_b,
                                     sizeof(tr_b)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&ad, CUDA_R_16F, cols, rows, cols) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&bd_full, CUDA_R_16F, cols,
                                 kCublasF16BlockWidth, cols) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&cd_full, CUDA_R_32F, rows,
                                 kCublasF16BlockWidth, rows) ==
          CUBLAS_STATUS_SUCCESS &&
      tail_lt_kernel(lt, op, ad, bd_full, cd_full, rows, cols, k) &&
      cublasLtMatrixLayoutCreate(&bd, CUDA_R_16F, cols, chunk_n, cols) ==
          CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&cd, CUDA_R_32F, rows, chunk_n, rows) ==
          CUBLAS_STATUS_SUCCESS) {
    void* ws = nullptr;
    if (k.workspace) {
      ws = grow_scratch(g_lt_ws, g_lt_ws_bytes, k.workspace);
      if (!ws) k.workspace = 0;  // run without workspace if it cannot grow
    }
    const float alpha = 1.0f, beta = 0.0f;
    ok = cublasLtMatmul(lt, op, &alpha, wf, ad, xf, bd, &beta, y, cd, y, cd,
                        &k.algo, ws, k.workspace, cur_stream()) ==
         CUBLAS_STATUS_SUCCESS;
  }
  if (bd) cublasLtMatrixLayoutDestroy(bd);
  if (cd) cublasLtMatrixLayoutDestroy(cd);
  if (ad) cublasLtMatrixLayoutDestroy(ad);
  if (bd_full) cublasLtMatrixLayoutDestroy(bd_full);
  if (cd_full) cublasLtMatrixLayoutDestroy(cd_full);
  if (op) cublasLtMatmulDescDestroy(op);
  return ok;
}

namespace {

// The blocked fp16 GEMM over an existing device copy of W's packed bytes.
bool matmul_f16_cublas_weight_dev(const QuantizedTensor& W, const void* d_w,
                                  const float* X, float* Y, int n,
                                  bool force_blocked) {
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];

  // 1. Dequantize W -> fp16 into reusable scratch (row-major [rows, cols]).
  __half* wf = static_cast<__half*>(
      grow_scratch(g_wf16, g_wf16_bytes, rows * cols * sizeof(__half)));
  if (!wf) return false;
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  if (!wp) return false;
  const int64_t numel = int64_t(rows * cols);
  const dim3 dgrid((numel + 255) / 256);
  switch (W.type()) {
    case QuantType::Q3_K:
      BOOM_NOTE_LAUNCH(dequant_q3_K_f16, dgrid, 256, 0, cur_stream());
      dequant_q3_K_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q4_K:
      BOOM_NOTE_LAUNCH(dequant_q4_K_f16, dgrid, 256, 0, cur_stream());
      dequant_q4_K_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q5_K:
      BOOM_NOTE_LAUNCH(dequant_q5_K_f16, dgrid, 256, 0, cur_stream());
      dequant_q5_K_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q6_K:
      BOOM_NOTE_LAUNCH(dequant_q6_K_f16, dgrid, 256, 0, cur_stream());
      dequant_q6_K_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q5_0:
      BOOM_NOTE_LAUNCH(dequant_q5_0_f16, dgrid, 256, 0, cur_stream());
      dequant_q5_0_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q8_0:
      BOOM_NOTE_LAUNCH(dequant_q8_0_f16, dgrid, 256, 0, cur_stream());
      dequant_q8_0_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::Q4_0:
      BOOM_NOTE_LAUNCH(dequant_q4_0_f16, dgrid, 256, 0, cur_stream());
      dequant_q4_0_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::IQ3_XXS:
      BOOM_NOTE_LAUNCH(dequant_iq3_xxs_f16, dgrid, 256, 0, cur_stream());
      dequant_iq3_xxs_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::IQ3_S:
      BOOM_NOTE_LAUNCH(dequant_iq3_s_f16, dgrid, 256, 0, cur_stream());
      dequant_iq3_s_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    case QuantType::IQ2_S:
      BOOM_NOTE_LAUNCH(dequant_iq2_s_f16, dgrid, 256, 0, cur_stream());
      dequant_iq2_s_f16<<<dgrid, 256, 0, cur_stream()>>>(wp, wf, numel);
      break;
    default:
      return false;
  }

  const bool blocked = force_blocked ||
      (numerics_profile() == NumericsProfile::Standard && cublas_f16_blocking_enabled());
  if (!blocked) {
    // 2. Convert X f32 -> fp16 (position-major [n, cols], flat element count).
    __half* xf = static_cast<__half*>(
        grow_scratch(g_xf16, g_xf16_bytes, cols * (size_t)n * sizeof(__half)));
    if (!xf) return false;
    const int64_t xn = int64_t(cols) * n;
    BOOM_NOTE_LAUNCH(cast_f32_f16, (xn + 255) / 256, 256, 0, cur_stream());
    cast_f32_f16<<<(xn + 255) / 256, 256, 0, cur_stream()>>>(X, xf, xn);

    // 3. cuBLAS tensor-core GEMM on the current stream: C = W^T @ X.
    cublasHandle_t h = cublas_handle();
    if (!h) return false;
    cublasSetStream(h, cur_stream());
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), n, int(cols), &alpha, wf,
        CUDA_R_16F, int(cols), xf, CUDA_R_16F, int(cols), &beta, Y, CUDA_R_32F,
        int(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
  }

  // Standard profile: full blocks are (m=rows, n=kCublasF16BlockWidth, k=cols)
  // GEMMs reading the position-major fp16 activation in place. A short final
  // block runs at its real width with the full block's cuBLASLt algorithm, so a
  // position's per-column numerics never depend on which segment it landed in
  // and the block does not pay for zero padding. When cuBLASLt cannot pin the
  // algorithm (or SONICBOOM_CUBLAS_LT_TAIL=0) the tail falls back to a
  // zero-padded fixed-width GEMM and a copyback.
  __half* xf = static_cast<__half*>(
      grow_scratch(g_xf16, g_xf16_bytes, cols * (size_t)n * sizeof(__half)));
  if (!xf) return false;
  const int64_t xn = int64_t(cols) * n;
  BOOM_NOTE_LAUNCH(cast_f32_f16, (xn + 255) / 256, 256, 0, cur_stream());
  cast_f32_f16<<<(xn + 255) / 256, 256, 0, cur_stream()>>>(X, xf, xn);
  cublasHandle_t h = cublas_handle();
  if (!h) return false;
  cublasSetStream(h, cur_stream());
  const float alpha = 1.0f, beta = 0.0f;
  __half* xtail = nullptr;
  float* ytail = nullptr;
  for (int c0 = 0; c0 < n; c0 += kCublasF16BlockWidth) {
    const int chunk_n = std::min(kCublasF16BlockWidth, n - c0);
    const __half* xblock = xf + (size_t)c0 * cols;
    if (chunk_n == kCublasF16BlockWidth) {
      const cublasStatus_t st = cublasGemmEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), kCublasF16BlockWidth,
          int(cols), &alpha, wf, CUDA_R_16F, int(cols), xblock, CUDA_R_16F,
          int(cols), &beta, Y + (size_t)c0 * rows, CUDA_R_32F, int(rows),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return false;
      continue;
    }
    if (cublas_lt_tail_enabled() &&
        matmul_f16_lt_tail(wf, xblock, Y + (size_t)c0 * rows, int(rows),
                           int(cols), chunk_n))
      continue;
    if (!xtail) {
      xtail = static_cast<__half*>(grow_scratch(
          g_xf16_tail, g_xf16_tail_bytes,
          cols * (size_t)kCublasF16BlockWidth * sizeof(__half)));
      ytail = static_cast<float*>(grow_scratch(
          g_ytail, g_ytail_bytes,
          rows * (size_t)kCublasF16BlockWidth * sizeof(float)));
      if (!xtail || !ytail) return false;
    }
    const int total = int(cols) * kCublasF16BlockWidth;
    BOOM_NOTE_LAUNCH(pad_f16_tail_kernel, (total + 255) / 256, 256, 0,
                   cur_stream());
    pad_f16_tail_kernel<<<(total + 255) / 256, 256, 0, cur_stream()>>>(
        X, xtail, int(cols), c0, chunk_n);
    const cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), kCublasF16BlockWidth, int(cols),
        &alpha, wf, CUDA_R_16F, int(cols), xtail, CUDA_R_16F, int(cols), &beta,
        ytail, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    const int total_out = int(chunk_n) * int(rows);
    BOOM_NOTE_LAUNCH(copyback_f16_tail_kernel, (total_out + 255) / 256, 256, 0,
                   cur_stream());
    copyback_f16_tail_kernel<<<(total_out + 255) / 256, 256, 0,
                               cur_stream()>>>(ytail, Y, int(rows), c0,
                                               chunk_n);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool matmul_f16_cublas_dev(const QuantizedTensor& W, const float* X, float* Y,
                           int n, bool force_blocked) {
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return matmul_f16_cublas_weight_dev(W, d_w, X, Y, n, force_blocked);
}

// The MMQ-supported quant formats, as the imported kernel's type enum, or
// nullopt for a type the kernel has no implementation for.
static std::optional<MmqUpType> mmq_up_type_of(QuantType t) {
  switch (t) {
    case QuantType::Q3_K: return MmqUpType::Q3_K;
    case QuantType::Q4_K: return MmqUpType::Q4_K;
    case QuantType::Q5_K: return MmqUpType::Q5_K;
    case QuantType::Q6_K: return MmqUpType::Q6_K;
    case QuantType::Q5_0: return MmqUpType::Q5_0;
    case QuantType::Q8_0: return MmqUpType::Q8_0;
    case QuantType::Q4_0: return MmqUpType::Q4_0;
    case QuantType::IQ3_XXS:
    case QuantType::IQ3_S:
    case QuantType::IQ2_S:
    case QuantType::IQ4_NL:
      return std::nullopt;
  }
  return std::nullopt;
}

// --- per-shape decode/verify kernel family ----------------------------------
//
// The decode (n = 1) and verify (n = k+1 <= 16) steps can run each quantized
// projection either as the q8_1 gemv (one warp per output row, 32-element
// activation blocks) or as the mmq int8 tensor-core matmul (128-element
// activation blocks). Which one is faster is a property of the shape and the
// device, so the two are timed once per (type, rows, cols) at model load, at
// the decode row count and the widest verify row count, and the family with the
// lower total (t(1) + t(8)) is recorded for both alike. Sibling groups — the
// q/k/v trio and the gate/up pair — are timed as the merged launches they run
// as, and every member takes the group's family.
//
// Key: decode-family|<type>|<rows>x<cols> (groups:
// decode-family|<types>|<rows,rows,...>x<cols>); the record carries the family
// (0 gemv, 1 mmq) and the build fingerprint as "k". A record is written once,
// on the run that measured it. SONICBOOM_DECODE_FAMILY=gemv|mmq overrides the
// pick for debugging.
namespace {

constexpr int kDecodeFamilyN = 8;           // widest verify row count timed
constexpr int kDecodeFamilyTimed = 7;       // timed repetitions per candidate
constexpr int kDecodeFamilyWarm = 3;

// 0 none, 1 gemv, 2 mmq.
int decode_family_override() {
  static const int v = [] {
    const char* e = std::getenv("SONICBOOM_DECODE_FAMILY");
    if (!e) return 0;
    if (std::strcmp(e, "gemv") == 0) return 1;
    if (std::strcmp(e, "mmq") == 0) return 2;
    std::fprintf(stderr,
                 "SONICBOOM_DECODE_FAMILY: '%s' is not gemv/mmq; using the "
                 "measured family\n",
                 e);
    return 0;
  }();
  return v;
}

std::mutex g_decode_family_mutex;
std::map<std::string, bool> g_decode_family;  // key -> mmq
std::string g_decode_family_build_id;
// Single-shape keys a sibling group warmed in THIS model load. A group's
// family is not always the member's single-shape table answer (the shipped
// q5_K|512x2560 single-shape record is gemv while its Q/K/V group is mmq), so
// the per-shape pass must not overwrite a member with its own key's record.
// The set is filled by warm_decode_family_group and consumed (cleared) by
// warm_decode_family, so an earlier model's groups in the same process cannot
// leak into this load.
std::set<std::string> g_decode_family_group_members;

std::string decode_family_key(QuantType qt, int rows, int cols) {
  return std::string("decode-family|") + verify_wp_type_name(qt) + "|" +
         std::to_string(rows) + "x" + std::to_string(cols);
}

// The key patterns of the three tables built in this file, for the build
// fingerprint. The verify per-position pick and the J tile are arithmetic-
// neutral (the split amounts only divide the same order); the decode family
// selects between two kernels' arithmetic.
[[maybe_unused]] const bool quant_key_patterns_registered = [] {
  ::sonicboom::tune::register_key_pattern(
      {"verify-gemv-wp.json", "verify-gemv-wp|<type>|n=<n>|<rows>x<cols>",
       false});
  ::sonicboom::tune::register_key_pattern(
      {"decode-gemv-wp.json",
       "decode-gemv-wp|<type>|<rows>x<cols> or "
       "decode-gemv-wp|g:<types>|<rows,...>x<cols>",
       true});
  ::sonicboom::tune::register_key_pattern(
      {"decode-family.json", "decode-family|<type>|<rows>x<cols>", true});
  ::sonicboom::tune::register_key_pattern(
      {"mmq-j.json", "mmq-j|c6:t<type>-M<rows>-bpr<bpr>[-n<bucket>|-nk]", true});
  return true;
}();

int decode_family_build_hash(std::string_view build_id) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : build_id) {
    h ^= c;
    h *= 0x100000001b3ull;
  }
  return int(static_cast<uint32_t>(h ^ (h >> 32)));
}

struct DecodeFamilyBuffers {
  void* dw = nullptr;
  void* dxq = nullptr;  // q8_1 blocks (gemv activation)
  void* dmq = nullptr;  // block_q8_1_mmq blocks (mmq activation)
  void* dy = nullptr;
};

void decode_family_free(DecodeFamilyBuffers& b) {
  if (b.dy) cudaFree(b.dy);
  if (b.dmq) cudaFree(b.dmq);
  if (b.dxq) cudaFree(b.dxq);
  if (b.dw) cudaFree(b.dw);
  b = {};
}

bool decode_family_alloc(const VerifyWpShape& s, DecodeFamilyBuffers& b) {
  // The mmq candidate reads whole 256-value K-iterations, so the probe weight
  // carries the same zeroed tail pad as the uploaded production copy.
  const size_t wbytes = size_t(s.rows) * size_t(s.bpr) *
                            size_t(quant_type_info(s.qt)->bytes_per_block) +
                        kMmqWeightTailPad;
  const size_t aqbytes = size_t(kDecodeFamilyN) * size_t(s.cols / 32) *
                         sizeof(q8_1::block_q8_1);
  const size_t mqblocks =
      size_t(mmq::mmq_q8_blocks(s.cols, kDecodeFamilyN));
  const size_t mqbytes = mqblocks * sizeof(mmq::block_q8_1_mmq);
  const size_t ybytes = size_t(kDecodeFamilyN) * size_t(s.rows) * sizeof(float);
  if (!mmq_probe_alloc(&b.dw, wbytes)) return false;
  if (!mmq_probe_alloc(&b.dxq, aqbytes)) {
    decode_family_free(b);
    return false;
  }
  if (!mmq_probe_alloc(&b.dmq, mqbytes)) {
    decode_family_free(b);
    return false;
  }
  if (!mmq_probe_alloc(&b.dy, ybytes)) {
    decode_family_free(b);
    return false;
  }
  cudaMemset(b.dw, 0, wbytes);  // no garbage scale in the arithmetic
  cudaMemset(b.dxq, 0, aqbytes);
  cudaMemset(b.dmq, 0, mqbytes);
  return true;
}

// M1: trace one line per warm-up candidate. Off unless
// SONICBOOM_DECODE_FAMILY_TRACE is set.
bool decode_family_trace() {
  static const bool on = std::getenv("SONICBOOM_DECODE_FAMILY_TRACE") != nullptr;
  return on;
}

// The launches one candidate call makes, read back from the plan recorder the
// launch hooks feed. Only used when tracing, so the extra call the capture
// costs never matters to a measurement (the timer has its own warm-ups).
template <typename Call>
std::vector<planner::LaunchRecord> decode_family_launches(Call&& call) {
  planner::PlanRecorder rec;
  planner::PlanRecorder* saved = planner::recorder();
  planner::set_thread_recorder(&rec);
  rec.begin_step(0, 0, 0, "", "", "", {}, nullptr);
  call();
  rec.end_step();
  planner::set_thread_recorder(saved);
  if (rec.steps().empty()) return {};
  return rec.steps().back().launches;
}

// shape, family, n, host function, kernel symbol, grid, block, the family's
// tuning parameter (warps per row for the gemv, tile config for the mmq), the
// weight bytes, the median time and the effective weight bandwidth. `ms` is the
// cudaEvent median; the line reports microseconds.
void decode_family_trace_line(const char* family, const char* host,
                              const VerifyWpShape& s, int n, int wp, int cfg,
                              int S,
                              const std::vector<planner::LaunchRecord>& l,
                              double ms) {
  const size_t wbytes = size_t(s.rows) * size_t(s.bpr) *
                        size_t(quant_type_info(s.qt)->bytes_per_block);
  const double us = ms * 1000.0;
  const double gbs = us > 0.0 ? double(wbytes) / (us * 1000.0) : 0.0;
  if (l.empty()) {
    std::fprintf(stderr,
                 "decode-family-trace family=%s type=%s rows=%d cols=%d n=%d "
                 "host=%s kernel=- grid=- block=- wp=%d cfg=%d S=%d "
                 "weight_bytes=%zu median_us=%.4f GB_per_s=%.2f\n",
                 family, verify_wp_type_name(s.qt).c_str(), s.rows, s.cols, n,
                 host, wp, cfg, S, wbytes, us, gbs);
    return;
  }
  for (const auto& x : l) {
    std::fprintf(stderr,
                 "decode-family-trace family=%s type=%s rows=%d cols=%d n=%d "
                 "host=%s kernel=%s tparams=%s grid=%u,%u,%u block=%u,%u,%u "
                 "wp=%d cfg=%d S=%d weight_bytes=%zu median_us=%.4f "
                 "GB_per_s=%.2f\n",
                 family, verify_wp_type_name(s.qt).c_str(), s.rows, s.cols, n,
                 host, x.kernel.c_str(), x.tparams.c_str(), x.grid[0], x.grid[1],
                 x.grid[2], x.block[0], x.block[1], x.block[2], wp, cfg, S,
                 wbytes, us, gbs);
  }
}

// Median of the timed launches, after the untimed warm-ups. `launch` runs one
// candidate.
template <typename Launch>
double decode_family_time(Launch&& launch) {
  for (int i = 0; i < kDecodeFamilyWarm; ++i) launch();
  cudaEvent_t begin = nullptr, end = nullptr;
  if (cudaEventCreate(&begin) != cudaSuccess) return 0.0;
  if (cudaEventCreate(&end) != cudaSuccess) {
    cudaEventDestroy(begin);
    return 0.0;
  }
  double times[kDecodeFamilyTimed];
  for (int i = 0; i < kDecodeFamilyTimed; ++i) {
    times[i] = 0.0;
    cudaEventRecord(begin, cur_stream());
    launch();
    cudaEventRecord(end, cur_stream());
    cudaEventSynchronize(end);
    float ms = 0.0f;
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventElapsedTime(&ms, begin, end) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    times[i] = double(ms);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  std::sort(times, times + kDecodeFamilyTimed);
  return times[kDecodeFamilyTimed / 2];
}

// The gemv candidate is the host call the deployed node makes at that row
// count: the decode step (n = 1) runs launch_gemv_q8_1_from_quantized, whose
// warps-per-row comes from the shape's q1 launch-width table; the verify step
// (n > 1) runs the batched mmvq at the warps-per-row warm_verify_gemv_wp pins.
double decode_family_gemv_ms(const VerifyWpShape& s,
                             const DecodeFamilyBuffers& b, int n) {
  const auto* dw = static_cast<const uint8_t*>(b.dw);
  const auto* xq = static_cast<const q8_1::block_q8_1*>(b.dxq);
  auto* dy = static_cast<float*>(b.dy);
  const int wp = n == 1
                     ? resolve_gemv_warps(s.qt, dw, xq, dy, s.bpr, s.rows,
                                          nullptr, nullptr)
                     : verify_gemv_wp_for(s.qt, s.rows, s.cols, n);
  const char* host = n == 1 ? "gemv_q8_1_dev"
                            : "gemv_q8_1_batched_dev";
  const double us = decode_family_time([&] {
    if (n == 1)
      launch_gemv_q8_1_from_quantized(s.qt, dw, xq, dy, s.bpr, s.rows);
    else
      launch_gemv_q8_1_batched(s.qt, wp, dw, xq, dy, s.bpr, s.rows, n);
  });
  if (decode_family_trace()) {
    const auto launches = decode_family_launches([&] {
      if (n == 1)
        launch_gemv_q8_1_from_quantized(s.qt, dw, xq, dy, s.bpr, s.rows);
      else
        launch_gemv_q8_1_batched(s.qt, wp, dw, xq, dy, s.bpr, s.rows, n);
    });
    decode_family_trace_line("gemv", host, s, n, wp, 0, 1, launches, us);
  }
  return us;
}

// The mmq candidate is matmul_mmq_q8_dev's launch: the same pinned tile config,
// the same split-K count, and the pad-plane pass that precedes the matmul.
double decode_family_mmq_ms(const VerifyWpShape& s, MmqUpType type,
                            const DecodeFamilyBuffers& b, int n) {
  const MmqUpPin pin = mmq_up_pin_for(type, s.rows, s.cols);
  const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
  auto* mq = static_cast<mmq::block_q8_1_mmq*>(b.dmq);
  auto launch = [&] {
    mmq::zero_pad_planes(mq, s.cols, n, cur_stream());
    (void)mmq_up_matmul(b.dw, type, reinterpret_cast<const int32_t*>(mq),
                        static_cast<float*>(b.dy), s.rows, s.cols, n, nullptr,
                        cfg, pin.split_k);
  };
  const double us = decode_family_time(launch);
  if (decode_family_trace()) {
    const auto launches = decode_family_launches(launch);
    const int S = launches.empty() ? 1 : int(launches.front().grid[2]);
    decode_family_trace_line("mmq", "matmul_mmq_q8_dev", s, n, 0, cfg, S,
                             launches, us);
  }
  return us;
}

// Canonical-only resolution for fixed numerics: the shipped table's answer for
// (key, arch), else the fixed fallback (the mmq family). Never reads the
// in-memory map, never times, never stores.
bool decode_family_from_canonical(const std::string& key, bool* mmq) {
  std::map<std::string, int> rec;
  if (::sonicboom::tune::canonical_record("decode-family", key, rec)) {
    const auto fi = rec.find("family");
    if (fi != rec.end() && (fi->second == 0 || fi->second == 1)) {
      *mmq = fi->second == 1;
      return true;
    }
  }
  *mmq = true;
  return true;
}

// Fixed numerics: a sibling group warmed earlier in this model load owns its
// members' family. Returns that family (false when the key is not one of this
// load's group members or has no entry).
bool decode_family_from_group_member(const std::string& key, bool* mmq) {
  std::lock_guard<std::mutex> lk(g_decode_family_mutex);
  if (g_decode_family_group_members.find(key) ==
      g_decode_family_group_members.end())
    return false;
  const auto it = g_decode_family.find(key);
  if (it == g_decode_family.end()) return false;
  *mmq = it->second;
  return true;
}

bool decode_family_cached(const VerifyWpShape& s, int build_key, bool* mmq) {
  const std::string key = decode_family_key(s.qt, s.rows, s.cols);
  if (::sonicboom::tune::canonical()) {
    // Canonical numerics: the mmq family for every shape, no tune record.
    *mmq = true;
    return true;
  }
  {
    // The in-memory map is checked first: a sibling group's warm-up writes
    // every member's group family here so the members merge into one launch,
    // and that group family can differ from the member's single-shape record.
    // A fixed-numerics map value is always canonical-derived (fixed numerics
    // never times or stores), so this is still timing- and cache-independent.
    std::lock_guard<std::mutex> lk(g_decode_family_mutex);
    const auto it = g_decode_family.find(key);
    if (it != g_decode_family.end()) {
      *mmq = it->second;
      return true;
    }
  }
  if (::sonicboom::tune::numerics_fixed())
    return decode_family_from_canonical(key, mmq);
  if (!tune::enabled() || build_key == 0) return false;
  const auto rec = tune::lookup("decode-family", key, build_key,
                                __builtin_FUNCTION());
  const auto fi = rec.find("family");
  const auto ki = rec.find("k");
  if (fi == rec.end() || ki == rec.end() || ki->second != build_key ||
      (fi->second != 0 && fi->second != 1))
    return false;
  *mmq = fi->second == 1;
  return true;
}

void decode_family_store(const VerifyWpShape& s, bool mmq, int build_key) {
  if (!tune::enabled() || build_key == 0) return;
  tune::store("decode-family", decode_family_key(s.qt, s.rows, s.cols),
              {{"family", mmq ? 1 : 0},
               {"k", decode_family_build_hash(g_decode_family_build_id)}});
}

// --- sibling-group family ---------------------------------------------------
//
// A sibling group runs as the merged gemv launch (the fused sibling gemv at
// the decode row count, its position-batched form at the verify row count) or
// as the grouped mmq launch on the group's pinned split-K. The two families are
// timed once per group; every member records the group's family, so the plan's
// sibling merge can carry the whole group on one launch.
std::map<std::string, bool> g_decode_family_group;  // key -> mmq

std::string decode_family_group_key(const QuantizedTensor* const* w, int count,
                                    int cols) {
  std::string k = "decode-family|";
  for (int i = 0; i < count; ++i) {
    if (i) k += ",";
    k += verify_wp_type_name(w[i]->type());
  }
  k += "|";
  for (int i = 0; i < count; ++i) {
    if (i) k += ",";
    k += std::to_string(int(w[i]->dims()[1]));
  }
  return k + "x" + std::to_string(cols);
}

struct DecodeFamilyGroupBuffers {
  void* dw[3] = {};
  void* dy[3] = {};
  void* dxq = nullptr;  // q8_1 blocks (gemv activation)
  void* dmq = nullptr;  // block_q8_1_mmq blocks (mmq activation)
};

void decode_family_group_free(DecodeFamilyGroupBuffers& b) {
  for (int k = 0; k < 3; ++k) {
    if (b.dy[k]) cudaFree(b.dy[k]);
    if (b.dw[k]) cudaFree(b.dw[k]);
  }
  if (b.dmq) cudaFree(b.dmq);
  if (b.dxq) cudaFree(b.dxq);
  b = {};
}

bool decode_family_group_alloc(const QuantizedTensor* const* w, int count,
                               int cols, DecodeFamilyGroupBuffers& b) {
  const size_t aqbytes = size_t(kDecodeFamilyN) * size_t(cols / 32) *
                         sizeof(q8_1::block_q8_1);
  const size_t mqblocks =
      size_t(mmq::mmq_q8_blocks(cols, kDecodeFamilyN));
  const size_t mqbytes = mqblocks * sizeof(mmq::block_q8_1_mmq);
  if (!mmq_probe_alloc(&b.dxq, aqbytes)) return false;
  if (!mmq_probe_alloc(&b.dmq, mqbytes)) {
    decode_family_group_free(b);
    return false;
  }
  // Zeroed weights and activations: no garbage scale reaches the arithmetic.
  cudaMemset(b.dxq, 0, aqbytes);
  cudaMemset(b.dmq, 0, mqbytes);
  for (int i = 0; i < count; ++i) {
    const int rows = int(w[i]->dims()[1]);
    // The grouped mmq launch over-reads the same weight tail as the per-shape
    // matmul; the probe buffer carries the zeroed pad.
    const size_t wbytes =
        size_t(rows) * size_t(w[i]->dims()[0] / w[i]->block_size()) *
            size_t(quant_type_info(w[i]->type())->bytes_per_block) +
        kMmqWeightTailPad;
    const size_t ybytes = size_t(rows) * size_t(kDecodeFamilyN) * sizeof(float);
    if (!mmq_probe_alloc(&b.dw[i], wbytes) ||
        !mmq_probe_alloc(&b.dy[i], ybytes)) {
      decode_family_group_free(b);
      return false;
    }
    cudaMemset(b.dw[i], 0, wbytes);
  }
  return true;
}

// The gemv family candidate: the merged sibling launch the deployed node makes
// at that row count.
double decode_family_group_gemv_ms(const QuantizedTensor* const* w, int count,
                                   const DecodeFamilyGroupBuffers& b, int n,
                                   int cols) {
  q8_1::legacy_slot slots[3] = {};
  int total_rows = 0;
  for (int i = 0; i < count; ++i) {
    const int rows = int(w[i]->dims()[1]);
    slots[i] = q8_1::legacy_slot{static_cast<const uint8_t*>(b.dw[i]), nullptr,
                                 static_cast<float*>(b.dy[i]), rows,
                                 sibling_slot_type(w[i]->type())};
    total_rows += rows;
  }
  const auto* xq = static_cast<const BlockQ8_1*>(b.dxq);
  // The merged gemv walks q8_1 blocks (32 elements), not weight blocks.
  const int bpr = cols / q8_1::QK8_1;
  return decode_family_time([&] {
    (void)launch_sibling_slots(slots, total_rows, bpr, xq, n > 1, n);
  });
}

// The mmq family candidate: the grouped launch with the group's pinned
// split-K, and the pad-plane pass that precedes it.
double decode_family_group_mmq_ms(const QuantizedTensor* const* w, int count,
                                  const DecodeFamilyGroupBuffers& b, int n,
                                  int cols) {
  MmqUpType types[3] = {};
  MmqGroupArgs args{};
  args.n_members = count;
  args.ncols_dst = n;
  args.ncols_y = n;
  for (int i = 0; i < count; ++i) {
    const int rows = int(w[i]->dims()[1]);
    types[i] = *mmq_up_type_of(w[i]->type());
    const int bpr = int(w[i]->dims()[0] / w[i]->block_size());
    MmqGroupMember& m = args.m[i];
    m.x = static_cast<const uint8_t*>(b.dw[i]);
    m.y = reinterpret_cast<const int32_t*>(b.dmq);
    m.dst = static_cast<float*>(b.dy[i]);
    m.bias = nullptr;
    m.add = nullptr;
    m.nrows = rows;
    m.stride_col_dst = rows;
    m.stride_row_x = bpr;
    m.blocks_per_row = bpr;
  }
  auto* mq = static_cast<mmq::block_q8_1_mmq*>(b.dmq);
  return decode_family_time([&] {
    mmq::zero_pad_planes(mq, cols, n, cur_stream());
    (void)mmq_up_group_matmul(args, types, cur_stream());
  });
}

bool decode_family_group_cached(const std::string& key, int build_key,
                                bool* mmq) {
  if (::sonicboom::tune::canonical()) {
    // Canonical numerics: the mmq family for every sibling group, no record.
    *mmq = true;
    return true;
  }
  {
    // A group warmed earlier in this load is authoritative; under fixed
    // numerics its value came from the canonical table (never from timing).
    std::lock_guard<std::mutex> lk(g_decode_family_mutex);
    const auto it = g_decode_family_group.find(key);
    if (it != g_decode_family_group.end()) {
      *mmq = it->second;
      return true;
    }
  }
  if (::sonicboom::tune::numerics_fixed())
    return decode_family_from_canonical(key, mmq);
  if (!tune::enabled() || build_key == 0) return false;
  const auto rec = tune::lookup("decode-family", key, build_key,
                                __builtin_FUNCTION());
  const auto fi = rec.find("family");
  const auto ki = rec.find("k");
  if (fi == rec.end() || ki == rec.end() || ki->second != build_key ||
      (fi->second != 0 && fi->second != 1))
    return false;
  *mmq = fi->second == 1;
  return true;
}

// The activation scale layout of a weight type, as the plan's sibling pass
// buckets its groups (Q4_K/Q5_K half2-ds4, Q6_K none). -1 marks a type the
// fused mmq activation emitter does not produce.
int decode_family_ds(QuantType qt) {
  if (qt == QuantType::Q4_K || qt == QuantType::Q5_K) return 1;
  if (qt == QuantType::Q6_K) return -1;
  if (qt == QuantType::Q4_0) return 1;
  return 0;
}

// The sibling-group kernels' shared-memory limits are set once, before any
// group launch: cudaFuncSetAttribute is a host-side setup call and never
// belongs on a launch path. The tuples are the format combinations the grouped
// launch instantiates (see mmq_up_group_matmul).
void mmq_group_warm_once() {
  static std::once_flag once;
  std::call_once(once, [] {
    using T = MmqUpType;
    const MmqUpType tuples[4][3] = {
        {T::Q3_K, T::Q3_K, T::Q3_K},
        {T::Q4_K, T::Q4_K, T::Q4_K},
        {T::Q5_0, T::Q5_0, T::Q5_0},
        {T::Q5_0, T::Q5_0, T::Q8_0},
    };
    for (const auto& t : tuples) (void)mmq_up_group_warm(t, 3);
  });
}

}  // namespace

bool decode_family_mmq(QuantType qt, int rows, int cols) {
  if (!available() || !q8_1_enabled() || !mmq_enabled()) return false;
  if (rows <= 0 || cols <= 0 || cols % mmq::QK8_1_MMQ != 0) return false;
  if (!mmq_up_type_of(qt)) return false;
  const int ov = decode_family_override();
  if (ov == 1) return false;
  if (ov == 2) return true;
  std::lock_guard<std::mutex> lk(g_decode_family_mutex);
  const auto it = g_decode_family.find(decode_family_key(qt, rows, cols));
  return it != g_decode_family.end() && it->second;
}

void warm_decode_family(const QuantizedTensor* const* weights, size_t count,
                        const char* build_id) {
  if (!available() || !q8_1_enabled() || !mmq_enabled() || !weights ||
      count == 0)
    return;
  mmq_group_warm_once();
  if (decode_family_override() != 0) return;  // the debug pin wins
  if (build_id) {
    // A shape this process already resolved is a map read in the loop below;
    // a second model load only adds its own shapes.
    std::lock_guard<std::mutex> lk(g_decode_family_mutex);
    if (g_decode_family_build_id.empty()) g_decode_family_build_id = build_id;
  }
  const int build_key =
      (build_id && *build_id) ? decode_family_build_hash(build_id) : 0;

  // Distinct projection shapes the mmq matmul can take, largest first. Every
  // shape is priced: the family is read by the plan builder, which runs before
  // generation, so a shape left unpublished here could only be decided inside a
  // decode step.
  std::vector<VerifyWpShape> shapes;
  for (size_t i = 0; i < count; ++i) {
    const QuantizedTensor* w = weights[i];
    if (!w || !w->valid() || w->dims().size() != 2) continue;
    if (!mmq_up_type_of(w->type())) continue;
    const int cols = int(w->dims()[0]);
    const int rows = int(w->dims()[1]);
    const int bpr = cols / int(w->block_size());
    if (rows <= 0 || cols % mmq::QK8_1_MMQ != 0 || bpr <= 0) continue;
    bool seen = false;
    for (const auto& s : shapes)
      if (s.qt == w->type() && s.rows == rows && s.cols == cols) {
        seen = true;
        break;
      }
    if (!seen) shapes.push_back({w->type(), rows, cols, bpr});
  }
  std::sort(shapes.begin(), shapes.end(), [](const VerifyWpShape& a,
                                             const VerifyWpShape& b) {
    return int64_t(a.rows) * a.cols > int64_t(b.rows) * b.cols;
  });

  const bool fixed = ::sonicboom::tune::numerics_fixed();
  for (const auto& s : shapes) {
    bool mmq = false;
    if (fixed) {
      // Resolve from the shipped table, not from a value an earlier model in
      // this process may have left in the map. The one exception is a member
      // this load's sibling-group pass just warmed: that group family is the
      // canonical answer for the group, and the member's single-shape record
      // can state the opposite family (splitting the group).
      const std::string key = decode_family_key(s.qt, s.rows, s.cols);
      if (!decode_family_from_group_member(key, &mmq))
        (void)decode_family_from_canonical(key, &mmq);
    } else if (!decode_family_cached(s, build_key, &mmq)) {
      // Both families are timed at the decode row count and at the widest
      // verify row count; the sum of the two is the family's cost. Every
      // shape resolves here: the choice is a property of the plan, and a
      // shape left unresolved would have to choose inside generation, where a
      // different process could choose differently.
      tune::trace_event("measure", "decode-family",
                        decode_family_key(s.qt, s.rows, s.cols),
                        std::to_string(decode_family_build_hash(
                            g_decode_family_build_id)),
                        __builtin_FUNCTION());
      DecodeFamilyBuffers b{};
      if (!decode_family_alloc(s, b)) {
        // A shape whose probe buffers do not fit keeps the gemv; record that
        // resolution so the table is complete for every process.
        decode_family_free(b);
        {
          std::lock_guard<std::mutex> lk(g_decode_family_mutex);
          g_decode_family[decode_family_key(s.qt, s.rows, s.cols)] = false;
        }
        decode_family_store(s, false, build_key);
        continue;
      }
      const double gemv1 = decode_family_gemv_ms(s, b, 1);
      const double mmq1 =
          decode_family_mmq_ms(s, *mmq_up_type_of(s.qt), b, 1);
      const double gemv8 = decode_family_gemv_ms(s, b, kDecodeFamilyN);
      const double mmq8 =
          decode_family_mmq_ms(s, *mmq_up_type_of(s.qt), b, kDecodeFamilyN);
      decode_family_free(b);
      mmq = gemv1 > 0.0 && mmq1 > 0.0 && gemv8 > 0.0 && mmq8 > 0.0 &&
            (mmq1 + mmq8) < (gemv1 + gemv8);
      if (std::getenv("SONICBOOM_MMQ_TUNE_VERBOSE") != nullptr) {
        std::fprintf(stderr,
                     "decode-family %s %dx%d family=%s t1=%.4f/%.4f "
                     "t%d=%.4f/%.4f\n",
                     verify_wp_type_name(s.qt).c_str(), s.rows, s.cols,
                     mmq ? "mmq" : "gemv", gemv1, mmq1, kDecodeFamilyN,
                     gemv8, mmq8);
      }
      decode_family_store(s, mmq, build_key);
    }
    std::lock_guard<std::mutex> lk(g_decode_family_mutex);
    g_decode_family[decode_family_key(s.qt, s.rows, s.cols)] = mmq;
  }
  // This load's group membership has been consumed; a later model load starts
  // its own group pass before its own per-shape pass.
  std::lock_guard<std::mutex> lk(g_decode_family_mutex);
  g_decode_family_group_members.clear();
}

void warm_decode_family_group(const QuantizedTensor* const* weights, int count,
                              const char* build_id) {
  if (!available() || !q8_1_enabled() || !mmq_enabled() || !weights ||
      count < 2 || count > 3)
    return;
  if (decode_family_override() != 0) return;  // the debug pin wins
  const QuantizedTensor* w[3] = {weights[0], weights[1], weights[2]};
  if (!w[0] || !w[0]->valid() || w[0]->dims().size() != 2) return;
  const int64_t cols64 = int64_t(w[0]->dims()[0]);
  if (cols64 <= 0 || cols64 % mmq::QK8_1_MMQ != 0) return;
  const int cols = int(cols64);
  int ds0 = 0;
  for (int i = 0; i < count; ++i) {
    if (!w[i] || !w[i]->valid() || w[i]->dims().size() != 2) return;
    if (int64_t(w[i]->dims()[0]) != cols64) return;
    const int64_t rows = int64_t(w[i]->dims()[1]);
    if (rows <= 0 || rows % 128 != 0) return;
    if (!mmq_up_type_of(w[i]->type())) return;
    if (sibling_slot_type(w[i]->type()) < 0) return;
    if (!is_legacy_quant(w[i]->type()) && cols % q8_1::QK_K != 0) return;
    const int ds = decode_family_ds(w[i]->type());
    if (ds < 0) return;  // no fused mmq activation layout for this member
    if (i == 0) ds0 = ds;
    else if (ds != ds0) return;  // the grouped launch needs one layout
  }

  const std::string key = decode_family_group_key(w, count, cols);
  const int build_key =
      (build_id && *build_id) ? decode_family_build_hash(build_id) : 0;
  bool mmq = false;
  if (::sonicboom::tune::numerics_fixed()) {
    // Fixed numerics: the shipped group record (the fixed mmq fallback when it
    // has none), never a value an earlier model in this process left in the
    // map. Never timed, never stored.
    (void)decode_family_from_canonical(key, &mmq);
  } else if (!decode_family_group_cached(key, build_key, &mmq)) {
    tune::trace_event("measure", "decode-family", key,
                      std::to_string(build_key), __builtin_FUNCTION());
    DecodeFamilyGroupBuffers b{};
    bool measured = decode_family_group_alloc(w, count, cols, b);
    double gemv1 = 0.0, mmq1 = 0.0, gemv8 = 0.0, mmq8 = 0.0;
    if (measured) {
      gemv1 = decode_family_group_gemv_ms(w, count, b, 1, cols);
      mmq1 = decode_family_group_mmq_ms(w, count, b, 1, cols);
      gemv8 = decode_family_group_gemv_ms(w, count, b, kDecodeFamilyN, cols);
      mmq8 = decode_family_group_mmq_ms(w, count, b, kDecodeFamilyN, cols);
    }
    decode_family_group_free(b);
    // A group that cannot be timed takes the merged gemv launch, and that
    // resolution is recorded like a measured one: the group's family is read
    // by the plan builder, so it cannot be left undecided.
    measured = measured && gemv1 > 0.0 && mmq1 > 0.0 && gemv8 > 0.0 &&
               mmq8 > 0.0;
    mmq = measured && (mmq1 + mmq8) < (gemv1 + gemv8);
    if (tune::enabled() && build_key != 0) {
      tune::store("decode-family", key,
                  {{"family", mmq ? 1 : 0}, {"k", build_key}});
    }
    if (std::getenv("SONICBOOM_MMQ_TUNE_VERBOSE") != nullptr) {
      std::fprintf(stderr,
                   "decode-family-group %s family=%s t1=%.4f/%.4f "
                   "t%d=%.4f/%.4f\n",
                   key.c_str(), mmq ? "mmq" : "gemv", gemv1, mmq1,
                   kDecodeFamilyN, gemv8, mmq8);
    }
  }
  std::lock_guard<std::mutex> lk(g_decode_family_mutex);
  g_decode_family_group[key] = mmq;
  for (int i = 0; i < count; ++i) {
    const std::string member_key = decode_family_key(
        w[i]->type(), int(w[i]->dims()[1]), cols);
    g_decode_family[member_key] = mmq;
    g_decode_family_group_members.insert(member_key);
  }
}

// MMQ int8 tensor-core batched matmul (C.2). Dequantizes the weight tile into
// shared memory as int8 and multiplies against a block_q8_1_mmq activation via
// m16n8k16/m16n8k32 tensor cores. X is [n, cols] position-major, which is
// already the layout the quantizer needs (each position's 128-element q8_1
// blocks contiguous), and the kernel writes dst [n, rows] — so no transpose on
// either side (C.3a). The activation scale layout follows the weight type:
// Q3_K/Q6_K/Q5_0/Q8_0 use float d4 scales, Q4_K/Q5_K use half2 ds4 scales.
namespace {

// The mmq launch over an existing device copy of W's packed bytes.
bool matmul_mmq_weight_dev(const QuantizedTensor& W, const void* d_w,
                           const float* X, float* Y, int n,
                           std::span<const float> bias, const float* add) {
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  const int ic = int(cols), ir = int(rows);
  const std::optional<MmqUpType> type = mmq_up_type_of(W.type());
  if (!type) return false;
  const uint8_t* wp = static_cast<const uint8_t*>(d_w);

  // 1. Quantize X [n, cols] -> block_q8_1_mmq [K/128][n] (+ J_max tail guard).
  mmq::block_q8_1_mmq* y_q8 = static_cast<mmq::block_q8_1_mmq*>(
      grow_scratch(g_mmq_q8, g_mmq_q8_bytes,
                   mmq::mmq_q8_blocks(ic, n) * sizeof(mmq::block_q8_1_mmq)));
  if (!y_q8) return false;

  // 2. Zero the pad plane(s) a K that is not a multiple of MMQ_ITER_K (256)
  // leaves: the last K-iteration reads a plane the quantizer never wrote. Runs
  // before the quantize but touches none of its blocks. No-op when K % 256 == 0.
  mmq::zero_pad_planes(y_q8, ic, n, cur_stream());

  if (!mmq_up_quantize(X, reinterpret_cast<int32_t*>(y_q8), ic, n, *type,
                       cur_stream()))
    return false;
  // The shape's pinned tile config and split-K from the warm-up table. The
  // split count is a function of the shape only; the tile width's config moves
  // with n (8 for n <= 8, 16 above) and every selectable config is
  // bit-identical to the imported table (R1).
  const MmqUpPin pin = mmq_up_pin_for(*type, ir, ic);
  const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
  const float* d_bias = nullptr;
  if (!bias.empty()) {
    if (bias.size() != rows) return false;
    d_bias = static_cast<const float*>(
        upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  return mmq_up_matmul(
      wp, *type, reinterpret_cast<const int32_t*>(y_q8), Y, ir, ic, n,
      cur_stream(), cfg, pin.split_k, d_bias, add);
}

}  // namespace

bool matmul_mmq_dev(const QuantizedTensor& W, const float* X, float* Y, int n,
                    std::span<const float> bias, const float* add) {
  const uint64_t cols = W.dims()[0];
  if (cols % mmq::QK8_1_MMQ != 0) return false;  // kernel precondition
  if (!mmq_up_type_of(W.type())) return false;
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return matmul_mmq_weight_dev(W, d_w, X, Y, n, bias, add);
}

// MMQ matmul consuming a *pre-quantized* block_q8_1_mmq activation (C.4): no
// internal quantize. W is the Q*_K weight [cols, rows]; y_q8 is [cols/128][n]
// (index blk*n + token); Y is [n, rows] position-major (the tensor-core matmul's
// native output — no transpose, matching matmul_mmq_dev's C.3a path).
bool quantize_mmq_q8_1_dev(const float* X, BlockQ8_1Mmq* yq, int dim, int n,
                           int ds) {
  if (!available() || !X || !yq || dim <= 0 || n <= 0 || dim % 128 != 0)
    return false;
  if (ds != MmqDsD4 && ds != MmqDsDS4) return false;
  // Reuse the upstream quantizer exactly as matmul_mmq_dev does: the weight
  // type selects the scale layout, and only the layout (D4 vs DS4) matters.
  const MmqUpType qt = ds == MmqDsDS4 ? MmqUpType::Q4_K : MmqUpType::Q8_0;
  mmq::zero_pad_planes(reinterpret_cast<const mmq::block_q8_1_mmq*>(yq), dim, n,
                       cur_stream());
  if (!mmq_up_quantize(X, reinterpret_cast<int32_t*>(yq), dim, n, qt,
                       cur_stream()))
    return false;
  return cudaGetLastError() == cudaSuccess;
}

bool matmul_mmq_q8_dev(const QuantizedTensor& W, const BlockQ8_1Mmq* y_q8,
                       float* Y, int n, MmqDecomp decomp,
                       std::span<const float> bias, const float* add) {
  if (!available() || !W.valid() || W.dims().size() != 2 || !y_q8 || !Y || n <= 0)
    return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols % mmq::QK8_1_MMQ != 0) return false;  // kernel precondition
  const int ic = int(cols), ir = int(rows);
  if (cols / W.block_size() == 0) return false;
  const std::optional<MmqUpType> type = mmq_up_type_of(W.type());
  if (!type) return false;

  // `decomp` is the plan's work decomposition for this weight class. The
  // imported kernel schedules whole tiles (stream-K is not used), so the plan
  // value is accepted for compatibility and has no effect on the launch.
  (void)decomp;

  const uint8_t* wp = static_cast<const uint8_t*>(upload_weight(W));
  if (!wp) return false;

  // A K that is not a multiple of MMQ_ITER_K (256) leaves an odd plane count; the
  // last K-iteration reads one plane past what the fused emitter wrote, so zero
  // it (no-op for K % 256 == 0, i.e. every K-quant weight).
  mmq::zero_pad_planes(reinterpret_cast<const mmq::block_q8_1_mmq*>(y_q8), ic,
                       n, cur_stream());

  // The shape's pinned tile config and split-K from the warm-up table (see
  // matmul_mmq_dev).
  const MmqUpPin pin = mmq_up_pin_for(*type, ir, ic);
  const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
  const float* d_bias = nullptr;
  if (!bias.empty()) {
    if (bias.size() != rows) return false;
    d_bias = static_cast<const float*>(
        upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  return mmq_up_matmul(
      wp, *type, reinterpret_cast<const int32_t*>(y_q8), Y, ir, ic, n,
      cur_stream(), cfg, pin.split_k, d_bias, add);
}

// Row-gathered MMQ over an f32 activation: the lm head's compact logits.
// Quantizes X exactly as matmul_mmq_dev, then runs the same tile body with each
// compact output row reading weight row row_idx[r]; Y is [n][m] position-major.
bool matmul_mmq_gather_dev(const QuantizedTensor& W, const float* X,
                           const int* row_idx, float* Y, int n, int m) {
  if (!available() || !W.valid() || W.dims().size() != 2 || !X || !row_idx ||
      !Y || n <= 0)
    return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols % mmq::QK8_1_MMQ != 0 || m <= 0 || uint64_t(m) > rows) return false;
  const int ic = int(cols), ir = int(rows);
  const std::optional<MmqUpType> type = mmq_up_type_of(W.type());
  if (!type) return false;

  const uint8_t* wp = static_cast<const uint8_t*>(upload_weight(W));
  if (!wp) return false;

  mmq::block_q8_1_mmq* y_q8 = static_cast<mmq::block_q8_1_mmq*>(
      grow_scratch(g_mmq_q8, g_mmq_q8_bytes,
                   mmq::mmq_q8_blocks(ic, n) * sizeof(mmq::block_q8_1_mmq)));
  if (!y_q8) return false;

  mmq::zero_pad_planes(y_q8, ic, n, cur_stream());
  if (!mmq_up_quantize(X, reinterpret_cast<int32_t*>(y_q8), ic, n, *type,
                       cur_stream()))
    return false;

  const MmqUpPin pin = mmq_up_pin_for(*type, ir, ic);
  const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
  return mmq_up_matmul_gather(
      wp, *type, reinterpret_cast<const int32_t*>(y_q8), Y, m, ic, n, row_idx,
      cur_stream(), cfg, pin.split_k);
}

// Row-gathered MMQ consuming a pre-quantized block_q8_1_mmq activation; the
// y_q8 operand and its J_max tail guard are matmul_mmq_q8_dev's.
bool matmul_mmq_q8_gather_dev(const QuantizedTensor& W, const BlockQ8_1Mmq* yq,
                              const int* row_idx, float* Y, int n, int m) {
  if (!available() || !W.valid() || W.dims().size() != 2 || !yq || !row_idx ||
      !Y || n <= 0)
    return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols % mmq::QK8_1_MMQ != 0 || m <= 0 || uint64_t(m) > rows) return false;
  const int ic = int(cols), ir = int(rows);
  if (cols / W.block_size() == 0) return false;
  const std::optional<MmqUpType> type = mmq_up_type_of(W.type());
  if (!type) return false;

  const uint8_t* wp = static_cast<const uint8_t*>(upload_weight(W));
  if (!wp) return false;

  mmq::zero_pad_planes(reinterpret_cast<const mmq::block_q8_1_mmq*>(yq), ic, n,
                       cur_stream());

  const MmqUpPin pin = mmq_up_pin_for(*type, ir, ic);
  const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
  return mmq_up_matmul_gather(
      wp, *type, reinterpret_cast<const int32_t*>(yq), Y, m, ic, n, row_idx,
      cur_stream(), cfg, pin.split_k);
}

// Grouped form of matmul_mmq_q8_dev: every member runs the same tile body at
// the shared column count's tile width, in one launch. The members must share
// the activation's column count; their rows fill whole 128-row tiles (the
// group kernel's tile body has no out-of-bounds check, exactly as the separate
// call's non-fallback body for rows % 128 == 0). `yq`'s J_max tail guard is
// zeroed once for the whole group — the separate calls would each zero it.
bool matmul_mmq_q8_siblings_dev(std::span<const MmqSibling> siblings,
                                const BlockQ8_1Mmq* yq, int n) {
  if (!available() || !yq || n <= 0 || siblings.size() < 2 ||
      siblings.size() > 3)
    return false;
  const QuantizedTensor& head = *siblings[0].weight;
  if (!head.valid() || head.dims().size() != 2) return false;
  const uint64_t cols = head.dims()[0];
  if (cols % mmq::QK8_1_MMQ != 0) return false;
  const int ic = int(cols);

  MmqGroupArgs args{};
  args.n_members = int(siblings.size());
  args.ncols_dst = n;
  args.ncols_y = n;
  MmqUpType types[3] = {};
  int64_t rows_v[3] = {};
  for (size_t k = 0; k < siblings.size(); ++k) {
    const MmqSibling& s = siblings[k];
    if (!s.weight || !s.weight->valid() || s.weight->dims().size() != 2 ||
        !s.y)
      return false;
    if (s.weight->dims()[0] != cols) return false;  // one shared activation
    const uint64_t rows = s.weight->dims()[1];
    if (rows == 0 || rows % 128 != 0) return false;
    const std::optional<MmqUpType> type = mmq_up_type_of(s.weight->type());
    if (!type) return false;
    const int bpr = int(cols / s.weight->block_size());
    if (bpr <= 0) return false;
    const uint8_t* wp =
        static_cast<const uint8_t*>(upload_weight(*s.weight));
    if (!wp) return false;
    const float* d_bias = nullptr;
    if (!s.bias.empty()) {
      if (s.bias.size() != rows) return false;
      d_bias = static_cast<const float*>(
          upload_bytes(s.bias.data(), rows * sizeof(float)));
      if (!d_bias) return false;
    }
    types[k] = *type;
    rows_v[k] = int64_t(rows);
    MmqGroupMember& m = args.m[k];
    m.x = wp;
    m.y = reinterpret_cast<const int32_t*>(yq);
    m.dst = s.y;
    m.bias = d_bias;
    m.add = s.add;
    m.nrows = int(rows);
    m.stride_col_dst = int(rows);
    m.stride_row_x = bpr;
    m.blocks_per_row = bpr;
  }

  // The tail plane a K that is not a multiple of MMQ_ITER_K leaves is read by
  // the last K-iteration; zero it once, before the group runs.
  mmq::zero_pad_planes(reinterpret_cast<const mmq::block_q8_1_mmq*>(yq), ic, n,
                       cur_stream());

  // Grouped or separate, per column-count bucket. The separate path runs each
  // member at the group's split count with its own pinned tile configuration,
  // so the two paths write bit-identical columns; only the launches differ.
  const int n_members = int(siblings.size());
  if (!mmq_up_group_use(types, rows_v, n_members, int64_t(ic), n)) {
    const int split =
        mmq_up_group_split_for(types, rows_v, n_members, int64_t(ic));
    for (int k = 0; k < n_members; ++k) {
      const MmqUpPin pin = mmq_up_pin_for(types[k], rows_v[k], int64_t(ic));
      const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
      if (!mmq_up_matmul(args.m[k].x, types[k], args.m[k].y, args.m[k].dst,
                         rows_v[k], int64_t(ic), n, cur_stream(), cfg, split,
                         args.m[k].bias, args.m[k].add)) {
        return false;
      }
    }
    return true;
  }
  return mmq_up_group_matmul(args, types, cur_stream());
}

// MMQ2: the generated kernel's (tile_m, tile_n) for one shape class. The first
// call for an unresolved class (autotune on, cold cache, budget left) times
// the candidate grid on the live buffers; a candidate is accepted only when
// its output matches the
// smallest config (16x16) bit for bit, and the winner is persisted per SM.
// Skipped inside CUDA-graph capture, where the host must not synchronize and a
// JIT module load allocates: the class is tuned by the first uncaptured call.
static compiler::MmqTcShape mmq_tc_shape_for(const mlir_tune::TileConfig& cfg,
                                             int ds) {
  compiler::MmqTcShape s;
  s.bm = cfg.tile_m;
  s.bn = cfg.tile_n;
  s.ds = ds;
  return s;
}

static compiler::MmqTcShape resolve_mmq_tc_shape(
    const compiler::MmqTcShape& base, const void* xq, const void* wq,
    const void* ws, float* y, int m_rows, int k, int n_tokens) {
  const mlir_tune::MmqTcChoice choice =
      mlir_tune::mmq_tc_choice(n_tokens, m_rows, k);
  if (choice.resolved()) {
    const compiler::MmqTcShape shape = mmq_tc_shape_for(choice.cfg, base.ds);
    return compiler::mmq_tc_shape_supported(shape) ? shape : base;
  }

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cur_stream(), &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone)
    return base;

  // Probe launches are not part of any run (same rule as the gemv and
  // attention tuners); the caller's real launch follows this function.
  struct RecorderGuard {
    planner::PlanRecorder* saved;
    RecorderGuard() : saved(planner::recorder()) {
      planner::set_thread_recorder(nullptr);
    }
    ~RecorderGuard() { planner::set_thread_recorder(saved); }
  } guard;

  // The comparison window is a prefix of the output, capped at 64 MiB so the
  // 151936-row logits projection does not turn every timed burst into a 300 MB
  // device-to-host copy. The tiles partition both dimensions, so the prefix
  // sees the same per-block code on every candidate; the token-tail guards are
  // covered by the small-M classes, where the whole output fits.
  constexpr size_t kMaxCompareBytes = size_t(64) << 20;
  const size_t out_bytes = size_t(m_rows) * size_t(n_tokens) * sizeof(float);
  const size_t cmp_bytes = std::min(out_bytes, kMaxCompareBytes);
  std::vector<float> host_out(cmp_bytes / sizeof(float));

  bool launch_ok = false;
  // Each "launch" is a short burst of the same matmul: the runner times one
  // launch per host wait, and a wait costs about as much as the smaller
  // projections, so the burst amortizes that floor (the gemv width probe uses
  // the same shape).
  constexpr int kProbeReps = 16;
  auto make_launch = [&](const compiler::MmqTcShape& shape) {
    return mlir_tune::AutotuneRunner::Launch([&, shape] {
      bool ok = true;
      for (int i = 0; i < kProbeReps && ok; ++i)
        ok = planner::glue::launch_mmq_tc(shape, xq, wq, ws, y, m_rows, k,
                                          n_tokens);
      launch_ok = ok;
    });
  };

  const std::span<const mlir_tune::TileConfig> grid =
      mlir_tune::mmq_tc_candidates();
  std::vector<mlir_tune::TileConfig> candidates;
  candidates.push_back(grid.front());  // the reference is never pruned
  for (size_t i = 1; i < grid.size(); ++i) {
    // Prune a token tile more than 4x the token count: its tail waste cannot
    // win, and launching it only costs probe time.
    if (grid[i].tile_n <= 4 * n_tokens) candidates.push_back(grid[i]);
  }

  mlir_tune::AutotuneRunner::Problem p;
  p.candidates = std::move(candidates);
  p.compile = [&](const mlir_tune::TileConfig& cfg)
      -> std::optional<mlir_tune::AutotuneRunner::Launch> {
    // Skip a config the generator does not cover (the runner then times the
    // rest; a covered grid always leaves the reference in place).
    const compiler::MmqTcShape shape = mmq_tc_shape_for(cfg, base.ds);
    if (!compiler::mmq_tc_shape_supported(shape)) return std::nullopt;
    return make_launch(shape);
  };
  p.output = host_out.data();
  p.output_bytes = cmp_bytes;
  p.sync = [&] {
    if (!launch_ok) {
      // A failed candidate must not look like a bit-identical fast one: poison
      // the window and clear the sticky error so the caller's node still runs.
      std::memset(host_out.data(), 0xFF, cmp_bytes);
      cudaGetLastError();
      return;
    }
    // The copy is enqueued behind the candidate on the same stream, so a burst
    // pays one host wait; the copy is identical for every candidate and
    // cancels in the ranking.
    cudaError_t e = cudaMemcpyAsync(host_out.data(), y, cmp_bytes,
                                    cudaMemcpyDeviceToHost, cur_stream());
    if (e == cudaSuccess) e = cudaStreamSynchronize(cur_stream());
    if (e != cudaSuccess) {
      std::fprintf(stderr, "[autotune] matmul_q8_tc probe: %s\n",
                   cudaGetErrorString(e));
      std::memset(host_out.data(), 0xFF, cmp_bytes);
      cudaGetLastError();
    }
  };
  // Timing waits on the stream only; the bit-identity copy belongs to the
  // check runs.
  p.timing_sync = [&] { (void)cudaStreamSynchronize(cur_stream()); };
  // 8 timed bursts of 16 launches, min: the tile differences are small and the
  // choice is persisted, so the measurement must be stable.
  p.iters = 8;
  const auto best = mlir_tune::AutotuneRunner::run(p);
  if (!best) return base;

  const bool stored =
      mlir_tune::mmq_tc_choice_store(n_tokens, m_rows, k, *best);
  std::fprintf(stderr, "[autotune] matmul_q8_tc %s: tile_m=%d tile_n=%d%s\n",
               mlir_tune::mmq_tc_shape_class(n_tokens, m_rows, k).c_str(),
               best->tile_m, best->tile_n, stored ? "" : " [not persisted]");
  const compiler::MmqTcShape shape = mmq_tc_shape_for(*best, base.ds);
  return compiler::mmq_tc_shape_supported(shape) ? shape : base;
}

// MMQ1: the same operands as matmul_mmq_q8_dev, multiplied by the generated
// int8 tensor-core kernel over the per-weight q8_1 copy (upload_tc_weight).
// The activation is the fused quantizers' block_q8_1_mmq — the kernel reads the
// same layout the ggml mmq kernel does — so the two paths differ only in the
// weight representation. The tile class comes from the MMQ2 autotuner.
bool matmul_mmq_tc_dev(const QuantizedTensor& W, const BlockQ8_1Mmq* yq,
                       float* Y, int n, int ds) {
  if (!available() || !W.valid() || W.dims().size() != 2 || !yq || !Y || n <= 0)
    return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols == 0 || rows == 0 || cols % 128 != 0) return false;
  if (cols > INT32_MAX || rows > INT32_MAX) return false;
  if (ds < 0 || ds > 2) return false;

  const TcWeight tw = upload_tc_weight(W, int(rows), int(cols));
  if (!tw.q) return false;

  compiler::MmqTcShape shape;
  shape.ds = ds;
  if (!compiler::mmq_tc_shape_supported(shape)) return false;
  shape = resolve_mmq_tc_shape(shape, yq, tw.q, tw.s, Y, int(rows), int(cols),
                               n);
  return planner::glue::launch_mmq_tc(shape, yq, tw.q, tw.s, Y, int(rows),
                                      int(cols), n);
}

// --- MMQ batched/fused prefill quantize (C.4, position-major) ---------------

// Quantize one 128-element block (32 lanes) to block_q8_1_mmq, bit-identical to
// mmq.cuh's quantize_mmq_q8_1: each lane owns a 4-float (float4)
// slot, amax is an fmaxf butterfly and the DS4 `sum` is the exact
// (s0+s4)+(s2+s6)+((s1+s5)+(s3+s7)) shuffle-xor tree. The fused kernels below
// route one 128-element block per warp so the lane mapping matches the unfused
// quantize, making the fused and unfused mmq paths write identical bytes (the
// prefix-cache full-vs-reuse test depends on this). The caller must have all 32
// lanes of the warp active (full shuffle mask).
template <int ds>  // mmq::D4 (Q3_K/Q6_K) or mmq::DS4 (Q4_K/Q5_K)
__device__ __forceinline__ void quantize_mmq_q8_1_block(
    const float (&f)[4], int blk, int token, int n, int lane,
    mmq::block_q8_1_mmq* __restrict__ y) {
  float amax = fabsf(f[0]);
  amax = fmaxf(amax, fabsf(f[1]));
  amax = fmaxf(amax, fabsf(f[2]));
  amax = fmaxf(amax, fabsf(f[3]));
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));

  float sum = 0.0f;
  if constexpr (ds == mmq::DS4) {
    sum = f[0] + f[1] + f[2] + f[3];
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
  }

  char4 q;
  float d;
  if constexpr (ds == mmq::D4_Q8_1) {
    d = amax / 127.0f;
    q.x = roundf(f[0] / d);
    q.y = roundf(f[1] / d);
    q.z = roundf(f[2] / d);
    q.w = roundf(f[3] / d);
  } else {
    const float d_inv = 127.0f / amax;
    d = 1.0f / d_inv;
    q.x = roundf(f[0] * d_inv);
    q.y = roundf(f[1] * d_inv);
    q.z = roundf(f[2] * d_inv);
    q.w = roundf(f[3] * d_inv);
  }

  mmq::block_q8_1_mmq& yb = y[(size_t)blk * n + token];
  reinterpret_cast<char4*>(yb.qs)[lane] = q;

  if (lane % 8 == 0) {
    const int sub = lane >> 3;
    if constexpr (ds == mmq::DS4) yb.ds4[sub] = make_half2(d, sum);
    else                          yb.d4[sub]  = d;
  }
}

// rms_norm -> block_q8_1_mmq fused (C.4, position-major), split into two
// kernels so both phases run in the geometry their standalone counterparts use,
// at any `dim`. The single-kernel form used one 1024-thread block per token and
// one 128-element block per warp for the quantize, which left only dim/128 of
// its 32 warps with quantize work (7 of 32 at Qwen's d_model 896) and measured
// 45 GB/s against the standalone quantize_mmq_q8_1's 226 GB/s; its 1024-thread
// double-precision reduction also cost ~4x the 256-thread one below (fp64
// shuffles/shared writes per row), which is what made the whole op slow at
// small dim.
//
// Phase A computes the per-row `inv` with nn::cuda::rms_norm_heads_dev's
// reduction verbatim — that is the norm the unfused prefill path runs for a
// batched RmsNorm node (the plan's RmsNorm+QuantizedMatmul pair), so the fused
// and unfused emitters write the same bytes; phase B carries the multiply and
// the quantize in the standalone quantizer's geometry. Both are then
// bandwidth-bound, and the byte-identity the prefix-cache reuse test needs is
// between these two emitters, not between either of them and rms_norm_dev.

// Phase A: the per-row `inv`. One 256-thread block per row, strided double
// partials + warp shuffle + a warp-0 shared reduce — same tree and same fp32
// rounding point as rms_heads_fused_kernel, so `inv` matches that kernel's.
template <typename R>
__global__ void __launch_bounds__(256) rms_norm_inv_kernel(
    const float* __restrict__ x, int dim, float eps,
    float* __restrict__ inv_out) {
  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xrow = x + (size_t)token * dim;

  __shared__ typename R::part_t warp_part[32];
  const typename R::acc_t t =
      sonicboom::nn::cuda::block_sum_sq<R>(xrow, dim, warp_part);
  if (tid == 0)
    inv_out[token] = 1.0f / sqrtf(R::mean_to_float(t, dim) + eps);
}

// Phase B: apply `inv` (and the optional norm weight) and quantize. 128 threads
// per block and one 128-element block per warp — mmq::quantize_activation's
// geometry (grid (n, dim/512)), with the same lane-owned float4, so the blocks
// written are the same bytes quantize_mmq_q8_1_block documents as bit-identical
// to quantize_mmq_q8_1. Warps with no block left in the tail plane exit whole
// (never a lane), keeping the amax/sum butterfly's shuffle masks full.
template <int ds>  // mmq::D4 (Q3_K/Q5_0/Q8_0) or mmq::DS4 (Q4_K/Q5_K)
__global__ void __launch_bounds__(128) scale_quantize_mmq_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ inv,
    const float* __restrict__ weight, int dim, int n,
    mmq::block_q8_1_mmq* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int blk = (int)blockIdx.y * 4 + (threadIdx.x >> 5);
  if (blk >= dim / 128) return;
  const int token = blockIdx.x;
  const int base = blk * 128 + lane * 4;
  const float* xrow = x + (size_t)token * dim;
  const float iv = inv[token];
  float f[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float v = xrow[base + k];
    f[k] = weight ? v * iv * weight[base + k] : v * iv;
  }
  quantize_mmq_q8_1_block<ds>(f, blk, token, n, lane, y);
}

bool rms_norm_quantize_mmq_q8_1_dev(std::span<const float> weight, const float* x,
                                    float eps, BlockQ8_1Mmq* yq, int dim, int n,
                                    int ds) {
  if (!available() || !x || !yq || dim <= 0 || n <= 0 || (dim & 127) != 0) return false;
  if (!weight.empty() && weight.size() < (size_t)dim) return false;
  const float* d_w = nullptr;
  if (!weight.empty()) {
    d_w = static_cast<const float*>(upload_bytes(weight.data(), dim * sizeof(float)));
    if (!d_w) return false;
  }
  float* inv = static_cast<float*>(
      grow_scratch(g_rms_inv, g_rms_inv_bytes, (size_t)n * sizeof(float)));
  if (!inv) return false;
  auto* y = reinterpret_cast<mmq::block_q8_1_mmq*>(yq);
  BOOM_NOTE_LAUNCH(rms_norm_inv_kernel, n, 256, 0, cur_stream());
  cudaStream_t st = cur_stream();
  switch (sonicboom::planner::device_reduce_mode()) {
    case sonicboom::compiler::ReduceMode::Df32:
      rms_norm_inv_kernel<sonicboom::nn::cuda::SumDf32>
          <<<n, 256, 0, st>>>(x, dim, eps, inv);
      break;
    case sonicboom::compiler::ReduceMode::F32:
      rms_norm_inv_kernel<sonicboom::nn::cuda::SumF32>
          <<<n, 256, 0, st>>>(x, dim, eps, inv);
      break;
    default:
      rms_norm_inv_kernel<sonicboom::nn::cuda::SumF64>
          <<<n, 256, 0, st>>>(x, dim, eps, inv);
      break;
  }
  const dim3 grid(n, (dim / 128 + 3) / 4);  // one 128-element block per warp
  if (ds == mmq::DS4) {
    BOOM_NOTE_LAUNCH_TP("scale_quantize_mmq_q8_1_kernel", "ds=ds4", grid, 128, 0, cur_stream());
    scale_quantize_mmq_q8_1_kernel<mmq::DS4><<<grid, 128, 0, cur_stream()>>>(
        x, inv, d_w, dim, n, y);
  } else if (ds == mmq::D4_Q8_1) {
    BOOM_NOTE_LAUNCH_TP("scale_quantize_mmq_q8_1_kernel", "ds=d4_q8_1", grid, 128, 0, cur_stream());
    scale_quantize_mmq_q8_1_kernel<mmq::D4_Q8_1><<<grid, 128, 0, cur_stream()>>>(
        x, inv, d_w, dim, n, y);
  } else {
    BOOM_NOTE_LAUNCH_TP("scale_quantize_mmq_q8_1_kernel", "ds=d4", grid, 128, 0, cur_stream());
    scale_quantize_mmq_q8_1_kernel<mmq::D4><<<grid, 128, 0, cur_stream()>>>(
        x, inv, d_w, dim, n, y);
  }
  return cudaGetLastError() == cudaSuccess;
}

// gelu×up -> block_q8_1_mmq fused (C.4, position-major): one 128-element block per
// warp, each lane computing gelu_fp16(gate) * up over its float4 and quantizing via
// quantize_mmq_q8_1_block (bit-identical to mmq::quantize_activation) — the f32 gelu
// and product intermediates are never materialized.
template <int ds>
__global__ void gelu_mul_quantize_mmq_q8_1_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int dim, int n,
    mmq::block_q8_1_mmq* __restrict__ y) {
  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const float* grow = gate + (size_t)token * dim;
  const float* urow = up + (size_t)token * dim;
  const int nblocks = dim / 128;
  for (int blk = warp; blk < nblocks; blk += nwarps) {
    const int base = blk * 128 + lane * 4;
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      f[k] = gelu_fp16(grow[base + k]) * urow[base + k];
    quantize_mmq_q8_1_block<ds>(f, blk, token, n, lane, y);
  }
}

bool gelu_mul_quantize_mmq_q8_1_dev(const float* gate, const float* up,
                                    BlockQ8_1Mmq* yq, int dim, int n, int ds) {
  if (!available() || !gate || !up || !yq || dim <= 0 || n <= 0 || (dim & 127) != 0)
    return false;
  auto* y = reinterpret_cast<mmq::block_q8_1_mmq*>(yq);
  if (ds == mmq::DS4) {
    BOOM_NOTE_LAUNCH_TP("gelu_mul_quantize_mmq_q8_1_kernel", "ds=ds4", n, 256, 0, cur_stream());
    gelu_mul_quantize_mmq_q8_1_kernel<mmq::DS4><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  } else if (ds == mmq::D4_Q8_1) {
    BOOM_NOTE_LAUNCH_TP("gelu_mul_quantize_mmq_q8_1_kernel", "ds=d4_q8_1", n, 256, 0, cur_stream());
    gelu_mul_quantize_mmq_q8_1_kernel<mmq::D4_Q8_1><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  } else {
    BOOM_NOTE_LAUNCH_TP("gelu_mul_quantize_mmq_q8_1_kernel", "ds=d4", n, 256, 0, cur_stream());
    gelu_mul_quantize_mmq_q8_1_kernel<mmq::D4><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  }
  return cudaGetLastError() == cudaSuccess;
}

// silu×up -> block_q8_1_mmq fused (C.4, position-major, SwiGLU): the Silu
// counterpart of gelu_mul_quantize_mmq_q8_1 — same fusion, same block mapping,
// same quantizer, only the activation differs (silu(g) = g/(1+expf(-g)), the
// expression nn::cuda::silu uses, so the fused blocks are bit-identical to the
// unfused silu + mul + the matmul's internal quantize).
template <int ds>
__global__ void silu_mul_quantize_mmq_q8_1_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int dim, int n,
    mmq::block_q8_1_mmq* __restrict__ y) {
  const int token = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const float* grow = gate + (size_t)token * dim;
  const float* urow = up + (size_t)token * dim;
  const int nblocks = dim / 128;
  for (int blk = warp; blk < nblocks; blk += nwarps) {
    const int base = blk * 128 + lane * 4;
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float g = grow[base + k];
      f[k] = (g / (1.0f + expf(-g))) * urow[base + k];
    }
    quantize_mmq_q8_1_block<ds>(f, blk, token, n, lane, y);
  }
}

bool silu_mul_quantize_mmq_q8_1_dev(const float* gate, const float* up,
                                    BlockQ8_1Mmq* yq, int dim, int n, int ds) {
  if (!available() || !gate || !up || !yq || dim <= 0 || n <= 0 || (dim & 127) != 0)
    return false;
  auto* y = reinterpret_cast<mmq::block_q8_1_mmq*>(yq);
  if (ds == mmq::DS4) {
    BOOM_NOTE_LAUNCH_TP("silu_mul_quantize_mmq_q8_1_kernel", "ds=ds4", n, 256, 0, cur_stream());
    silu_mul_quantize_mmq_q8_1_kernel<mmq::DS4><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  } else if (ds == mmq::D4_Q8_1) {
    BOOM_NOTE_LAUNCH_TP("silu_mul_quantize_mmq_q8_1_kernel", "ds=d4_q8_1", n, 256, 0, cur_stream());
    silu_mul_quantize_mmq_q8_1_kernel<mmq::D4_Q8_1><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  } else {
    BOOM_NOTE_LAUNCH_TP("silu_mul_quantize_mmq_q8_1_kernel", "ds=d4", n, 256, 0, cur_stream());
    silu_mul_quantize_mmq_q8_1_kernel<mmq::D4><<<n, 256, 0, cur_stream()>>>(
        gate, up, dim, n, y);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool fused_gate_up_act_mmq_q8_1_dev(const QuantizedTensor& gate,
                                    const QuantizedTensor& up,
                                    const BlockQ8_1Mmq* xq, BlockQ8_1Mmq* yq,
                                    int n, int ds, bool gelu) {
  if (!available() || !q8_1_enabled() || !xq || !yq || n <= 0 || n > 8)
    return false;
  if (ds != MmqDsD4 && ds != MmqDsDS4) return false;
  if (!gate.valid() || gate.dims().size() != 2) return false;
  if (!up.valid() || up.dims().size() != 2) return false;
  if (gate.dims()[0] != up.dims()[0] || gate.dims()[1] != up.dims()[1])
    return false;
  const uint64_t cols = gate.dims()[0];
  const uint64_t rows = gate.dims()[1];
  if (cols == 0 || cols % 256 != 0) return false;
  if (rows == 0 || rows % 128 != 0) return false;
  if (cols > uint64_t(INT_MAX) || rows > uint64_t(INT_MAX)) return false;
  const std::optional<MmqUpType> gt = mmq_up_type_of(gate.type());
  const std::optional<MmqUpType> ut = mmq_up_type_of(up.type());
  if (!gt || !ut) return false;
  const void* dg = upload_weight(gate);
  if (!dg) return false;
  const void* du = upload_weight(up);
  if (!du) return false;
  return mmq_up_fused_gate_up_act(
      dg, *gt, du, *ut, reinterpret_cast<const int32_t*>(xq),
      reinterpret_cast<int32_t*>(yq), int64_t(rows), int64_t(cols),
      int64_t(n), ds, gelu, cur_stream());
}

bool fused_proj_residual_norm_mmq_q8_1_dev(
    const QuantizedTensor& W, std::span<const float> bias,
    const float* residual, std::span<const float> norm_weight, float eps,
    const float* X, float* y, BlockQ8_1Mmq* yq, int norm_dim, int norm_ds) {
  if (!available() || !q8_1_enabled() || !X || !residual || !y || !yq)
    return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const QuantType qt = W.type();
  switch (qt) {
    case QuantType::Q3_K:
    case QuantType::Q4_K:
    case QuantType::Q5_K:
    case QuantType::Q6_K:
    case QuantType::Q8_0:
      break;
    default:
      return false;
  }
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols == 0 || cols % 256 != 0) return false;
  if (rows == 0 || rows % 128 != 0) return false;
  if (rows > uint64_t(INT_MAX) || cols > uint64_t(INT_MAX)) return false;
  if (norm_dim <= 0 || norm_dim % 128 != 0 || uint64_t(norm_dim) != rows)
    return false;
  if (norm_ds < 0 || norm_ds > 2) return false;
  if (!bias.empty() && bias.size() != rows) return false;
  if (!norm_weight.empty() && norm_weight.size() < size_t(rows)) return false;

  const std::optional<MmqUpType> type = mmq_up_type_of(qt);
  if (!type) return false;
  const void* d_w = upload_weight(W);
  if (!d_w) return false;

  const float* d_bias = nullptr;
  if (!bias.empty()) {
    d_bias = static_cast<const float*>(
        upload_bytes(bias.data(), rows * sizeof(float)));
    if (!d_bias) return false;
  }
  const float* d_nw = nullptr;
  if (!norm_weight.empty()) {
    d_nw = static_cast<const float*>(
        upload_bytes(norm_weight.data(), size_t(rows) * sizeof(float)));
    if (!d_nw) return false;
  }

  const int ic = int(cols);
  mmq::block_q8_1_mmq* q8 = static_cast<mmq::block_q8_1_mmq*>(
      grow_scratch(g_mmq_q8, g_mmq_q8_bytes,
                   mmq::mmq_q8_blocks(ic, 1) * sizeof(mmq::block_q8_1_mmq)));
  if (!q8) return false;
  mmq::zero_pad_planes(q8, ic, 1, cur_stream());
  if (!mmq_up_quantize(X, reinterpret_cast<int32_t*>(q8), ic, 1, *type,
                       cur_stream()))
    return false;

  return mmq_up_fused_proj_residual_norm(
      d_w, *type, reinterpret_cast<const int32_t*>(q8), d_bias, residual,
      d_nw, int64_t(rows), int64_t(cols), eps, norm_ds, y,
      reinterpret_cast<int32_t*>(yq), cur_stream());
}

namespace {

// The batched matmul over a weight copy that is already on the device. Shared
// by the uploading form (whose cache provides d_w) and the expert pool's slots.
// `identity` keeps the batch on the arithmetic that is per-column bit-identical
// to the decode gemv (see matmul_f32_dev_device_weight_identity): the MMQ and
// cuBLAS tiles reorder the K reduction, so a verify row built on them need not
// equal the plain decode step it stands for.
bool matmul_f32_weight_dev(const QuantizedTensor& W, const void* d_w,
                           const float* X, float* Y, int n,
                           bool identity = false) {
  if (n == 1) return matvec_f32_weight_dev(W, d_w, X, Y);
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  const uint32_t blocks_per_row = uint32_t(cols / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  // MMQ int8 tensor-core path (C.2) — measured faster than cuBLAS fp16 (C.1)
  // at every n tested (wall tok/s, mmq vs cuBLAS: 64→193/127, 128→326/224,
  // 256→434/336, 512→458/396, 2048→324/286), so it is selected for all
  // n >= mmq_min_n(); cuBLAS stays reachable via SONICBOOM_MMQ=0. Only when
  // q8_1 is active — the fp32 fallback is the CPU-matching differential path.
  // The MMQ kernel tiles for the 256-element K-quant super-block (Q3_K/Q4_K/Q5_K/
  // Q6_K) and for the legacy 32-element formats (Q5_0/Q8_0, 8 blocks per
  // 256-value iteration). The kernel needs K to be a multiple of QK8_1_MMQ
  // (128); a narrower K (e.g. the DiT's 128-wide input projection) takes the
  // dp4a/cuBLAS paths below instead of failing the whole call on
  // matmul_mmq_dev's precondition. A K that is not a multiple of 256 (Qwen
  // 0.5B's 896) stays on MMQ: zero_pad_planes covers its tail plane.
  // The MMQ kernel has no packed-format implementation for IQ3_XXS/IQ3_S/
  // IQ2_S/IQ4_NL (mmq_up_type_of is nullopt), so those types skip it and fall
  // through to the cuBLAS/gemv paths below instead of failing the call.
  const bool mmq_type = cols >= 256 && cols % mmq::QK8_1_MMQ == 0 &&
                        mmq_up_type_of(W.type()).has_value();
  if (!identity && q8_1_enabled() && mmq_enabled() && n >= mmq_min_n() &&
      mmq_type)
    return matmul_mmq_weight_dev(W, d_w, X, Y, n, {}, nullptr);

  // Every prefill n >= mmq_min_n() that does not take MMQ takes the blocked
  // fp16 cuBLAS GEMM, in both numerics profiles; n == 1 is the q8_1 dp4a
  // matvec above. Fixed block width + real-width tail make the result
  // per-column invariant, so a position computes the same whether its segment
  // is long or short (prefix-reuse identity). Only when q8_1 is active — the
  // fp32 fallback is the CPU-matching differential path and must stay fp32.
  if (!identity && q8_1_enabled() && cublas_enabled() && n >= mmq_min_n()) {
    // IQ types have no int8 MMQ kernel; run the fused fp16 tensor-core
    // dequant+MMA tile instead of materializing the fp16 weight in global
    // memory for cuBLAS. SONICBOOM_IQ_MMA=0 restores the cuBLAS path.
    if (iq_mma_enabled() && is_iq_mma_type(W.type()) &&
        matmul_iq_mma_weight_dev(W, d_w, X, Y, n))
      return true;
    return matmul_f16_cublas_weight_dev(W, d_w, X, Y, n,
                                        /*force_blocked=*/true);
  }

  const uint8_t* wp = static_cast<const uint8_t*>(d_w);
  const int ic = int(cols), ir = int(rows);

  if (q8_1_enabled()) {
    // X is [n, cols] position-major, so each position's 32-element q8_1 blocks
    // are already contiguous — no transpose before quantization (C.3a).
    const size_t nblocks =
        (size_t)blocks_per_row * q8_1_blocks_per_weight_block(W.type());
    q8_1::block_q8_1* xq = static_cast<q8_1::block_q8_1*>(grow_scratch(
        g_q8, g_q8_bytes, nblocks * (size_t)n * sizeof(q8_1::block_q8_1)));
    if (!xq) return false;
    BOOM_NOTE_LAUNCH(q8_1::quantize_q8_1, q8_1::quantize_q8_1_grid(int(nblocks * n)), q8_1::kQuantizeBlockThreads, 0, cur_stream());
    q8_1::quantize_q8_1<<<q8_1::quantize_q8_1_grid(int(nblocks * n)), q8_1::kQuantizeBlockThreads, 0, cur_stream()>>>(
        X, xq, int(nblocks * n));

    // Batched warp-per-row gemv -> Y[n, rows] (position-major).
    launch_gemv_q8_1_batched(W.type(), 1, wp, xq, Y, int(blocks_per_row), ir, n);
    return cudaGetLastError() == cudaSuccess;
  }

  // fp32 fallback (differential testing against the CPU reference): each
  // position is contiguous in X [n, cols], so the gemv reads the position's
  // row in place and the result is copied back contiguously to Y [n, rows].
  float* row = static_cast<float*>(
      grow_scratch(g_row, g_row_bytes, rows * sizeof(float)));
  if (!row) return false;
  for (int c = 0; c < n; ++c) {
    launch_gemv(W.type(), wp, X + (size_t)c * ic, row, int(blocks_per_row), ir);
    if (cudaMemcpyAsync(Y + (size_t)c * ir, row, rows * sizeof(float),
                        cudaMemcpyDeviceToDevice, cur_stream()) != cudaSuccess)
      return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool matmul_f32_dev(const QuantizedTensor& W, const float* X, float* Y, int n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  if (n <= 0 || !X || !Y) return false;
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return matmul_f32_weight_dev(W, d_w, X, Y, n);
}

// The expert pool's form: W's host bytes are never read, and no cache entry is
// created or consulted.
bool matmul_f32_device_weight(const QuantizedTensor& W, const void* d_w,
                              std::span<const float> X, std::span<float> Y,
                              uint64_t n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2 || !d_w) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (n == 0 || X.size() < cols * n || Y.size() < rows * n) return false;

  void* d_X = grow_scratch(g_dx, g_dx_bytes, cols * n * sizeof(float));
  void* d_Y = grow_scratch(g_dy, g_dy_bytes, rows * n * sizeof(float));
  if (!d_X || !d_Y) return false;
  if (cudaMemcpy(d_X, X.data(), cols * n * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  if (!matmul_f32_weight_dev(W, d_w, static_cast<const float*>(d_X),
                             static_cast<float*>(d_Y), int(n)))
    return false;
  return cudaMemcpy(Y.data(), d_Y, rows * n * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Both operands device-resident: the batched kernel exactly as above, with no
// staging copies and no synchronisation.
bool matmul_f32_dev_device_weight(const QuantizedTensor& W, const void* d_w,
                                  const float* X, float* Y, int n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2 || !d_w || !X || !Y || n <= 0)
    return false;
  return matmul_f32_weight_dev(W, d_w, X, Y, n);
}

bool matmul_f32_dev_device_weight_identity(const QuantizedTensor& W,
                                           const void* d_w, const float* X,
                                           float* Y, int n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2 || !d_w || !X || !Y || n <= 0)
    return false;
  return matmul_f32_weight_dev(W, d_w, X, Y, n, /*identity=*/true);
}

// Public host-span batched matmul: uploads X, runs the device-resident matmul,
// and copies Y back (the H2D/D2H pattern of matvec_f32).
bool matmul_f32(const QuantizedTensor& W, std::span<const float> X,
                std::span<float> Y, uint64_t n) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (n == 0) return false;
  if (X.size() < cols * n || Y.size() < rows * n) return false;
  if (n == 1) return matvec_f32(W, X, Y);

  void* d_X = grow_scratch(g_dx, g_dx_bytes, cols * n * sizeof(float));
  void* d_Y = grow_scratch(g_dy, g_dy_bytes, rows * n * sizeof(float));
  if (!d_X || !d_Y) return false;
  if (cudaMemcpy(d_X, X.data(), cols * n * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  if (!matmul_f32_dev(W, static_cast<const float*>(d_X),
                      static_cast<float*>(d_Y), int(n)))
    return false;
  return cudaMemcpy(Y.data(), d_Y, rows * n * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Device-resident single-row embedding gather (Phase 3.2): dequantize one row
// of a K-quant embedding to device f32, so the decode preamble's token_embd /
// per_layer_token_embd lookups run on the GPU and the two per-token H2D uploads
// (embd 10240 B, ple_row 43008 B) disappear. Only the token's packed row is
// uploaded (the full tensor may be ~1.5 GiB and is not kept resident); no host
// copy of the dequantized row happens.
bool gather_f32_dev(const QuantizedTensor& W, int64_t token, float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint64_t vocab = W.dims()[1];
  if (token < 0 || uint64_t(token) >= vocab || !out) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  // Upload only this token's packed row. The full tensor is ~1.5 GiB for
  // per_layer_token_embd ([total_per, vocab] Q4_K) and does not fit resident
  // next to the block weights on an 8 GiB part, so a whole-tensor cache is the
  // wrong tool here — the gather needs just `blocks_per_row` blocks.
  const uint32_t bpb = W.bytes_per_block();
  const size_t row_bytes = size_t(blocks_per_row) * bpb;
  const size_t row_off = size_t(token) * row_bytes;
  void* d_row = grow_scratch(g_gather, g_gather_bytes, row_bytes);
  if (!d_row) return false;
  if (cudaMemcpy(d_row, reinterpret_cast<const uint8_t*>(W.data().data()) + row_off,
                 row_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    return false;

  const uint8_t* wp = static_cast<const uint8_t*>(d_row);
  return launch_gather_row(wp, /*row_host=*/0, /*row_dev=*/nullptr, W.type(),
                           int(width), int(blocks_per_row), out);
}

// Public host-in/out single-row gather (Phase 3.2 B5): allocates a device output
// scratch, runs gather_f32_dev into it, and copies the dequantized row back to
// host. Exists so the differential test (vs quant::dequantize_row_f32) can stay a
// clean public-header suite without touching raw CUDA.
bool gather_f32(const QuantizedTensor& W, int64_t token, std::span<float> out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  if (token < 0 || uint64_t(token) >= W.dims()[1]) return false;
  if (out.size() < width) return false;

  float* d_out = static_cast<float*>(
      grow_scratch(g_gather_out, g_gather_out_bytes, width * sizeof(float)));
  if (!d_out) return false;
  if (!gather_f32_dev(W, token, d_out)) return false;
  return cudaMemcpy(out.data(), d_out, width * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Device-resident single-row gather (Phase 3.2 B2): like gather_f32_dev, but
// reads the token's row straight out of the cached resident weight — no
// per-token H2D upload. Only for token_embd (the tied lm_head), whose full
// tensor is already resident on the device (uploaded once by the logits matvec
// via upload_weight). The packed layout is [vocab][blocks_per_row] blocks, so
// the gather kernel's `row` offset walks straight to the token's packed row.
bool gather_f32_resident_dev(const QuantizedTensor& W, int64_t token, float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint64_t vocab = W.dims()[1];
  if (token < 0 || uint64_t(token) >= vocab || !out) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  // The resident copy is cached by (data pointer, byte size); the logits matvec
  // already uploaded it, so this is a lookup, not a copy.
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return launch_gather_row(static_cast<const uint8_t*>(d_w), int64_t(token),
                           /*row_dev=*/nullptr, W.type(), int(width),
                           int(blocks_per_row), out);
}

// Device-resident single-row gather, device-row variant (Phase 3.2 B4): like
// gather_f32_resident_dev but reads the token id from a device buffer
// (`token_dev`, a float index) at kernel time instead of a host value, so the
// next token id stays on the device between decode steps (argmax -> token_dev ->
// gather, no host round-trip). `token_dev` must point at one device float.
bool gather_f32_resident_dev_row(const QuantizedTensor& W, const float* token_dev,
                                 float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0 || !token_dev || !out) return false;
  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return launch_gather_row(static_cast<const uint8_t*>(d_w), /*row_host=*/0,
                           token_dev, W.type(), int(width), int(blocks_per_row),
                           out);
}

// Pin+map `W`'s packed bytes now and keep the mapping, so a later gather does
// no registration: cudaHostRegister is not capturable, and a decode graph's
// first replay must not be the first call. A model whose embedding table is
// gathered through the mapped path calls this once at load.
bool pin_mapped_weight(const QuantizedTensor& W) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  return mapped_table_dev(W) != nullptr;
}

// Zero-copy single-row gather (Phase 3.2 B3): pin+map W's packed bytes in place
// (cudaHostRegisterMapped) once, then let the gather kernel read the token's row
// straight out of host memory via the mapped device pointer. No per-token copy,
// synchronous or otherwise. For weights too big to keep resident (the ~1.5 GiB
// per_layer_token_embd, and an untied token_embd when the logits matvec keeps a
// separate output table resident).
bool gather_f32_mapped_dev(const QuantizedTensor& W, int64_t token, float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint64_t vocab = W.dims()[1];
  if (token < 0 || uint64_t(token) >= vocab || !out) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = mapped_table_dev(W);
  if (!d_w) return false;
  return launch_gather_row(static_cast<const uint8_t*>(d_w), int64_t(token),
                           /*row_dev=*/nullptr, W.type(), int(width),
                           int(blocks_per_row), out);
}

// Zero-copy single-row gather, device-row variant (Phase 3.2 B4): like
// gather_f32_mapped_dev but reads the token id from a device buffer at kernel
// time (see gather_f32_resident_dev_row).
bool gather_f32_mapped_dev_row(const QuantizedTensor& W, const float* token_dev,
                               float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0 || !token_dev || !out) return false;

  const void* d_w = mapped_table_dev(W);
  if (!d_w) return false;
  return launch_gather_row(static_cast<const uint8_t*>(d_w), /*row_host=*/0,
                           token_dev, W.type(), int(width), int(blocks_per_row),
                           out);
}

// Batched (prefill) embedding gather, resident variant: dequantize the n token
// rows of a device-resident packed tensor (token_embd, already resident via the
// logits matvec) to device f32 in one launch. `tokens` is a host span of n token
// ids, uploaded once to a device scratch; `out` is [width, n] column-major
// (n innermost). Mirrors gather_f32_resident_dev (the n == 1 case).
bool gather_f32_resident_dev_batched(const QuantizedTensor& W,
                                     std::span<const uint64_t> tokens, float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint64_t vocab = W.dims()[1];
  const int n = int(tokens.size());
  if (n <= 0 || !out) return false;
  for (uint64_t t : tokens)
    if (t >= vocab) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  void* d_rows = grow_scratch(g_tokens, g_tokens_bytes, size_t(n) * sizeof(uint64_t));
  if (!d_rows) return false;
  if (cudaMemcpy(d_rows, tokens.data(), size_t(n) * sizeof(uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  return launch_gather_batched(static_cast<const uint8_t*>(d_w),
                               static_cast<const uint64_t*>(d_rows), W.type(),
                               int(width), int(blocks_per_row), n, out);
}

// Batched (prefill) embedding gather, mapped variant: like the resident variant
// but reads rows straight out of the pin+mapped host tensor (per_layer_token_embd,
// ~1.5 GiB and not kept resident). Mirrors gather_f32_mapped_dev (n == 1).
bool gather_f32_mapped_dev_batched(const QuantizedTensor& W,
                                   std::span<const uint64_t> tokens, float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  const uint64_t vocab = W.dims()[1];
  const int n = int(tokens.size());
  if (n <= 0 || !out) return false;
  for (uint64_t t : tokens)
    if (t >= vocab) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = mapped_table_dev(W);
  if (!d_w) return false;
  void* d_rows = grow_scratch(g_tokens, g_tokens_bytes, size_t(n) * sizeof(uint64_t));
  if (!d_rows) return false;
  if (cudaMemcpy(d_rows, tokens.data(), size_t(n) * sizeof(uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  return launch_gather_batched(static_cast<const uint8_t*>(d_w),
                               static_cast<const uint64_t*>(d_rows), W.type(),
                               int(width), int(blocks_per_row), n, out);
}

// Device-token variants (CUDA Graphs for chunked prefill): read the n token ids
// straight from a persistent device buffer, skipping the synchronous cudaMemcpy
// H2D that the host-span variants perform (that copy cannot be recorded into a
// graph). The caller stages the ids into the device buffer between replays.
bool gather_f32_resident_dev_batched_ids(const QuantizedTensor& W,
                                         const uint64_t* token_ids_dev, int n,
                                         float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  if (n <= 0 || !token_ids_dev || !out) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = upload_weight(W);
  if (!d_w) return false;
  return launch_gather_batched(static_cast<const uint8_t*>(d_w), token_ids_dev,
                               W.type(), int(width), int(blocks_per_row), n, out);
}

bool gather_f32_mapped_dev_batched_ids(const QuantizedTensor& W,
                                       const uint64_t* token_ids_dev, int n,
                                       float* out) {
  if (!available()) return false;
  if (!W.valid() || W.dims().size() != 2) return false;
  const uint64_t width = W.dims()[0];
  if (n <= 0 || !token_ids_dev || !out) return false;
  const uint32_t blocks_per_row = uint32_t(width / W.block_size());  // exact (valid())
  if (blocks_per_row == 0) return false;

  const void* d_w = mapped_table_dev(W);
  if (!d_w) return false;
  return launch_gather_batched(static_cast<const uint8_t*>(d_w), token_ids_dev,
                               W.type(), int(width), int(blocks_per_row), n, out);
}


bool dequant_to_f16_device(const QuantizedTensor& W, const void* d_w,
                           void* out_f16, uint64_t row_begin,
                           uint64_t n_rows) {
  if (!d_w || !out_f16 || !W.valid() || W.dims().size() != 2) return false;
  const uint64_t cols = W.dims()[0];
  const uint64_t rows = W.dims()[1];
  if (cols == 0 || rows == 0 || row_begin > rows) return false;
  if (n_rows == 0) n_rows = rows - row_begin;
  if (n_rows > rows - row_begin || n_rows == 0) return false;
  const uint64_t row_bytes = W.byte_size() / rows;
  if (row_bytes == 0 || row_bytes * rows != W.byte_size()) return false;
  const int64_t numel = int64_t(n_rows * cols);
  const uint8_t* src = static_cast<const uint8_t*>(d_w) + row_begin * row_bytes;
  __half* dst = static_cast<__half*>(out_f16);
  const int threads = 256;
  const int blocks = int((numel + threads - 1) / threads);
  switch (W.type()) {
    case QuantType::Q3_K:
      dequant_q3_K_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q4_K:
      dequant_q4_K_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q5_K:
      dequant_q5_K_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q6_K:
      dequant_q6_K_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q5_0:
      dequant_q5_0_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q8_0:
      dequant_q8_0_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::Q4_0:
      dequant_q4_0_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::IQ3_XXS:
      dequant_iq3_xxs_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::IQ3_S:
      dequant_iq3_s_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    case QuantType::IQ2_S:
      dequant_iq2_s_f16<<<blocks, threads, 0, cur_stream()>>>(src, dst, numel);
      break;
    default:
      return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

} // namespace sonicboom::quant::cuda
