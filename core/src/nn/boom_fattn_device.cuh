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

// Device half of the boom_fattn backend. This header is the single source of
// truth for the kernels: the AOT translation unit (boom_fattn.cu)
// includes it, and the runtime JIT (fattn_jit.cpp) compiles this same text
// with NVRTC, so a JIT-compiled candidate is the same code as the AOT one.
// Keep it device-only: no host headers, no project includes, no <type_traits>
// (NVRTC has no host standard library); C++17 is the maximum both sides share.

#pragma once

#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
// NVRTC compiles without a hosted standard library: <cstddef>/<cstdint> are
// not available to it. The kernel needs only these two types (size_t is a
// compiler builtin), so they are spelled out for that path.
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#else
#include <cstddef>
#include <cstdint>
#endif

namespace sonicboom::nn::cuda {
namespace {

template <bool B, typename T, typename F>
struct boom_cond {
  using type = T;
};
template <typename T, typename F>
struct boom_cond<false, T, F> {
  using type = F;
};
template <bool B, typename T, typename F>
using boom_cond_t = typename boom_cond<B, T, F>::type;

// ---------------------------------------------------------------------------
// MMA and fragment helpers (m16n8k16 row.col; same fragment layout as the
// native tiled kernel: C holds 16 queries x 8 keys / dims).
// ---------------------------------------------------------------------------

__device__ __forceinline__ __half2 boom_as_h2(uint32_t u) {
  return *reinterpret_cast<__half2*>(&u);
}

__device__ __forceinline__ uint32_t boom_as_u32(__half2 h) {
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void boom_mma_f32(float c[4], const uint32_t a[4],
                                           const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void boom_mma_f16(uint32_t c[2], const uint32_t a[4],
                                           const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A-fragment from f16 Q: rows qr..qr+15 (chunk-relative), cols k0..k0+15 of
// query head hq. Rows past the chunk read zeros (their output is not written).
//
// Q is read once per key tile by the phase-1 warp, so this is the hottest load
// in the kernel: at pp8192 a block re-reads its 16-row Q slice for every
// 16-key tile, and the block's Q working set (BR x heads x head_dim) does not
// fit in L1. Materializing Q as f16 once per call halves that traffic and
// removes the per-tile float->half conversion (the f16 rounding is the same
// __float2half_rn the old pack2 did, so the result is bit-identical).
__device__ __forceinline__ void boom_load_q(uint32_t a[4],
                                          const __half* __restrict__ q, int hq,
                                          int n_heads_q, int head_dim, int qr,
                                          int k0, int n) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const size_t row_stride = (size_t)n_heads_q * head_dim;
  const int r0 = qr + g;
  const int r1 = qr + g + 8;
  const bool v0 = r0 < n;
  const bool v1 = r1 < n;
  const __half* p0 = q + (size_t)r0 * row_stride + (size_t)hq * head_dim + k0;
  const __half* p1 = q + (size_t)r1 * row_stride + (size_t)hq * head_dim + k0;
  a[0] = v0 ? *reinterpret_cast<const uint32_t*>(p0 + t * 2) : 0u;
  a[1] = v1 ? *reinterpret_cast<const uint32_t*>(p1 + t * 2) : 0u;
  a[2] = v0 ? *reinterpret_cast<const uint32_t*>(p0 + t * 2 + 8) : 0u;
  a[3] = v1 ? *reinterpret_cast<const uint32_t*>(p1 + t * 2 + 8) : 0u;
}

// A-fragment from f32 Q: the direct-load twin of boom_load_q. The source is the
// caller's f32 activation (no materialized q16 workspace); each pair is
// converted with the same __float2half_rn rounding the qcast kernel applied, so
// the fragment bits are unchanged.
__device__ __forceinline__ uint32_t boom_pack2_half(float x, float y) {
  const __half2 h = __halves2half2(__float2half_rn(x), __float2half_rn(y));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void boom_load_q_f32(uint32_t a[4],
                                                const float* __restrict__ q,
                                                int hq, int n_heads_q,
                                                int head_dim, int qr, int k0,
                                                int n) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const size_t row_stride = (size_t)n_heads_q * head_dim;
  const int r0 = qr + g;
  const int r1 = qr + g + 8;
  const bool v0 = r0 < n;
  const bool v1 = r1 < n;
  const float* p0 = q + (size_t)r0 * row_stride + (size_t)hq * head_dim + k0;
  const float* p1 = q + (size_t)r1 * row_stride + (size_t)hq * head_dim + k0;
  a[0] = v0 ? boom_pack2_half(p0[t * 2], p0[t * 2 + 1]) : 0u;
  a[1] = v1 ? boom_pack2_half(p1[t * 2], p1[t * 2 + 1]) : 0u;
  a[2] = v0 ? boom_pack2_half(p0[t * 2 + 8], p0[t * 2 + 9]) : 0u;
  a[3] = v1 ? boom_pack2_half(p1[t * 2 + 8], p1[t * 2 + 9]) : 0u;
}

// B-fragment from the K tile [BK][head_dim]: n = keys key_off..+7, k = dims
// k0..k0+15.
__device__ __forceinline__ void boom_load_k(uint32_t b[2],
                                          const __half* __restrict__ k_tile,
                                          int head_dim, int k0, int key_off) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const __half* p = k_tile + (key_off + g) * head_dim + k0;
  b[0] = *reinterpret_cast<const uint32_t*>(p + t * 2);
  b[1] = *reinterpret_cast<const uint32_t*>(p + t * 2 + 8);
}

// B-fragment from the transposed V tile [head_dim][v_stride]: n = dims
// n0..n0+7, k = keys key_off..+15.
__device__ __forceinline__ void boom_load_v(uint32_t b[2],
                                          const __half* __restrict__ v_tile,
                                          int v_stride, int n0, int key_off) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const __half* p = v_tile + (n0 + g) * v_stride + key_off;
  b[0] = *reinterpret_cast<const uint32_t*>(p + t * 2);
  b[1] = *reinterpret_cast<const uint32_t*>(p + t * 2 + 8);
}

__device__ __forceinline__ float boom_rmax4(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1, 4));
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2, 4));
  return x;
}

__device__ __forceinline__ float boom_rsum4(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1, 4);
  x += __shfl_xor_sync(0xffffffffu, x, 2, 4);
  return x;
}

// ---------------------------------------------------------------------------
// cp.async (16-byte copy, one commit group per key tile)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void boom_cp_async_16(void* dst, const void* src) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(src));
}

// 8-byte variant. cp.async.ca supports 4/8/16-byte transfers; .cg is 16-byte
// only, so a 40-byte V row (BKP = BK+4) can only be staged with .ca. Measured
// ~20 % slower than the 16-byte path on sm_86 -- the layout is kept as an
// explicit experiment candidate, never a default.
__device__ __forceinline__ void boom_cp_async_8(void* dst, const void* src) {
  uint32_t saddr = static_cast<uint32_t>(
      __cvta_generic_to_shared(static_cast<const char*>(src)));
  uint32_t daddr =
      static_cast<uint32_t>(__cvta_generic_to_shared(static_cast<char*>(dst)));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(daddr),
               "r"(saddr));
}

__device__ __forceinline__ void boom_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void boom_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---------------------------------------------------------------------------
// KV materialization: f16 K natural ([h][key][d]) and f16 V transposed
// ([h][d][key]), for the relative span [base, base + ne_pad).
//
// Grid: x = head_dim/64 dim tiles, y = ne_pad/32 key tiles, z = kv heads.
// Each thread loads 8 elements of one key row (K), writes them to the K span
// and to a 32x64 smem tile; the tile is then read transposed into the V span.
// Rows past the current key range are written as zeros. Every element of the
// span is written on every call, so the workspace needs no clearing.
//
// The span base is derived in-kernel from the device start position and
// aligned down to 32 keys; the attention kernel derives it the same way, so
// `start` never has to leave the device (CUDA-Graph capturable).
// ---------------------------------------------------------------------------

constexpr uint64_t kSpanAlign = 32;

__device__ __forceinline__ uint64_t boom_span_base(uint64_t start,
                                                 uint64_t window) {
  uint64_t b = (window > 0 && start + 1 >= window) ? start - (window - 1) : 0;
  b -= b % kSpanAlign;
  return b;
}

template <typename CACHE>
__device__ __forceinline__ void boom_fattn_copy8(__half dst[8], const CACHE* src) {
  if constexpr (std::is_same_v<CACHE, __half>) {
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = h[i];
  } else {
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    dst[0] = __float2half_rn(a.x);
    dst[1] = __float2half_rn(a.y);
    dst[2] = __float2half_rn(a.z);
    dst[3] = __float2half_rn(a.w);
    dst[4] = __float2half_rn(b.x);
    dst[5] = __float2half_rn(b.y);
    dst[6] = __float2half_rn(b.z);
    dst[7] = __float2half_rn(b.w);
  }
}

// q8 cache tag: a row is head_dim int8 values followed by that row's f32
// scale, so the row stride is head_dim + 4 bytes (cuda_elementwise.cu's
// kv_row/kv_load_at layout). The gather dequantizes into the same f16 K/V
// workspace every other cache type writes: the workspace is the backend's one
// value precision, exactly as the f16 cache path is. The batch rows are f32
// and take the same f16 rounding as the f16 cache path, which is the scalar
// kernel's kv_load_batch rounding for every non-f32 instantiation.
struct boom_q8_cache {};

// Cache row at `row` (element 0 of the row), elements d..d+7. Four-byte loads:
// a q8 row starts at a multiple of head_dim+4 bytes, which is only 4-byte
// aligned, so a uint2 would fault for an odd row index.
template <typename CACHE>
__device__ __forceinline__ void boom_fattn_copy8_row(__half dst[8],
                                                     const CACHE* row, int d,
                                                     int head_dim) {
  if constexpr (std::is_same_v<CACHE, boom_q8_cache>) {
    const int8_t* p = reinterpret_cast<const int8_t*>(row);
    const float scale = *reinterpret_cast<const float*>(p + head_dim);
    const int8_t* q = p + d;
    uint32_t lo = *reinterpret_cast<const uint32_t*>(q);
    uint32_t hi = *reinterpret_cast<const uint32_t*>(q + 4);
    const int8_t* lo_b = reinterpret_cast<const int8_t*>(&lo);
    const int8_t* hi_b = reinterpret_cast<const int8_t*>(&hi);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(float(lo_b[i]) * scale);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      dst[4 + i] = __float2half_rn(float(hi_b[i]) * scale);
  } else {
    boom_fattn_copy8(dst, row + d);
  }
}

union boom_half8 {
  __half h[8];
  uint4 u;
};

// Q materialization: [n][heads_q][head_dim] f32 -> f16, 8 elements per thread.
// Same rounding as the f32 fragment loads it replaces, so attention output is
// unchanged bit for bit.
__global__ void __launch_bounds__(256) boom_fattn_qcast_kernel(
    const float* __restrict__ q, int n_elems, __half* __restrict__ q16) {
  const int e = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (e >= n_elems) return;
  const float4 a = *reinterpret_cast<const float4*>(q + e);
  const float4 b = *reinterpret_cast<const float4*>(q + e + 4);
  boom_half8 h;
  h.h[0] = __float2half_rn(a.x);
  h.h[1] = __float2half_rn(a.y);
  h.h[2] = __float2half_rn(a.z);
  h.h[3] = __float2half_rn(a.w);
  h.h[4] = __float2half_rn(b.x);
  h.h[5] = __float2half_rn(b.y);
  h.h[6] = __float2half_rn(b.z);
  h.h[7] = __float2half_rn(b.w);
  *reinterpret_cast<uint4*>(q16 + e) = h.u;
}

template <typename CACHE>
__global__ void __launch_bounds__(256) boom_fattn_gather_kernel(
    const float* __restrict__ k_batch, const float* __restrict__ v_batch,
    const CACHE* __restrict__ k_cache, const CACHE* __restrict__ v_cache,
    const uint64_t* __restrict__ start_ptr, uint64_t n_slots, int n,
    int n_heads_kv, int head_dim, int ne_pad, uint64_t window,
    __half* __restrict__ k_ws, __half* __restrict__ v_ws) {
  const uint64_t start = *start_ptr;
  const uint64_t key_end = start + (uint64_t)n;  // exclusive
  const uint64_t base = boom_span_base(start, window);
  const int h = blockIdx.z;
  const int d0 = blockIdx.x * 64;

  __shared__ __half tile[32][72];  // 64 dims padded to a 16-byte row stride

  const int tid = threadIdx.x;
  const int key = tid >> 3;
  const int lane_d = tid & 7;
  const int d = d0 + lane_d * 8;
  // The grid's key dimension is a fixed lane count, not the span: the launch
  // geometry is part of the recorded prefill plan, and the plan body must not
  // depend on the KV capacity (n_ctx). Each lane walks its key tiles, so the
  // same launch covers any span.
  for (int key0 = blockIdx.y * 32; key0 < ne_pad;
       key0 += gridDim.y * 32) {
    __syncthreads();  // previous iteration's V read of `tile` is done
    const uint64_t abs = base + (uint64_t)(key0 + key);

    boom_half8 kv, vv;
    if (abs < key_end) {
      if (abs < start) {
        const uint64_t slot = abs % n_slots;
        const uint64_t row_index =
            slot * (uint64_t)n_heads_kv + (uint64_t)h;
        if constexpr (std::is_same_v<CACHE, boom_q8_cache>) {
          const size_t row_bytes = (size_t)row_index * (size_t)(head_dim + 4);
          boom_fattn_copy8_row(
              kv.h,
              reinterpret_cast<const boom_q8_cache*>(
                  reinterpret_cast<const int8_t*>(k_cache) + row_bytes),
              d, head_dim);
          boom_fattn_copy8_row(
              vv.h,
              reinterpret_cast<const boom_q8_cache*>(
                  reinterpret_cast<const int8_t*>(v_cache) + row_bytes),
              d, head_dim);
        } else {
          const size_t cache_off = row_index * (uint64_t)head_dim;
          boom_fattn_copy8_row(kv.h, k_cache + cache_off, d, head_dim);
          boom_fattn_copy8_row(vv.h, v_cache + cache_off, d, head_dim);
        }
      } else {
        const uint64_t bi = abs - start;
        const size_t batch_off =
            (bi * (uint64_t)n_heads_kv + (uint64_t)h) * (uint64_t)head_dim + d;
        boom_fattn_copy8(kv.h, k_batch + batch_off);
        boom_fattn_copy8(vv.h, v_batch + batch_off);
      }
    } else {
    #pragma unroll
      for (int i = 0; i < 8; ++i) {
        kv.h[i] = __float2half_rn(0.0f);
        vv.h[i] = __float2half_rn(0.0f);
      }
    }

    *reinterpret_cast<uint4*>(
        k_ws + ((size_t)h * (size_t)ne_pad + (size_t)(key0 + key)) *
                   (size_t)head_dim +
               d) = kv.u;
    *reinterpret_cast<uint4*>(&tile[key][lane_d * 8]) = vv.u;
    __syncthreads();

    const int dim = tid & 63;
    const int kc = tid >> 6;  // 4 groups of 8 keys
    boom_half8 tv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tv.h[i] = tile[kc * 8 + i][dim];
    *reinterpret_cast<uint4*>(v_ws + ((size_t)h * (size_t)head_dim +
                                      (size_t)(d0 + dim)) *
                                         (size_t)ne_pad +
                                     (size_t)(key0 + kc * 8)) = tv.u;
  }
}

// ---------------------------------------------------------------------------
// Attention kernel.
//
// Grid: x = ceil(n / BR) query tiles, y = kv heads. Block: UNITS*NW*32 threads.
//   unit u  = 16 consecutive query rows in one GQA group (rc = u / GQA,
//             qg = u % GQA, query head hq = kvh*GQA + qg).
//   warp w  = dim_slice (w / UNITS) and unit (w % UNITS).
// Phase 1 (S, online softmax) is computed by the slice-0 warps; phase 2 (P*V)
// by all NW slices of the unit.
// ---------------------------------------------------------------------------

template <int HEAD_DIM, int GQA, int BR, int BK, int NW, bool F16ACC>
__global__ void __launch_bounds__(1024) boom_fattn_attn_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_ws,
    const __half* __restrict__ v_ws, const uint64_t* __restrict__ start_ptr,
    uint64_t n_slots, uint64_t window, int n, int n_heads_q, int n_heads_kv,
    int ne_pad, float scale, float* __restrict__ out) {
  constexpr int NQ = BR / 16;
  constexpr int UNITS = NQ * GQA;
  constexpr int WARPS = UNITS * NW;
  constexpr int NT = (HEAD_DIM / NW) / 8;  // 8-dim output tiles per slice
  constexpr int BKP = BK + 8;              // 16-byte-aligned V tile stride
  constexpr int SUBS = BK / 16;
  constexpr int K_ELEMS = 2 * BK * HEAD_DIM;
  constexpr int V_ELEMS = 2 * HEAD_DIM * BKP;
  constexpr int P_ELEMS = UNITS * 16 * BK;
  constexpr int RS_ELEMS = UNITS * SUBS * 16;

  extern __shared__ __half smem[];
  __half* kbuf = smem;
  __half* vbuf = kbuf + K_ELEMS;
  __half* pbuf = vbuf + V_ELEMS;
  float* rsbuf = reinterpret_cast<float*>(pbuf + P_ELEMS);
  float* lbuf = rsbuf + RS_ELEMS;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int dim_slice = warp / UNITS;
  const int unit = warp - dim_slice * UNITS;
  const int qg = unit % GQA;
  const int rc = unit / GQA;
  const int kvh = blockIdx.y;
  const int hq = kvh * GQA + qg;
  const int qr = blockIdx.x * BR + rc * 16;
  const int dim0 = dim_slice * (HEAD_DIM / NW);

  const int p_base = unit * 16 * BK;
  const int rs_base = unit * SUBS * 16;

  const uint64_t start = *start_ptr;
  const uint64_t key_end = start + (uint64_t)n - 1;
  const int iq0 = qr + g;
  const int iq1 = qr + g + 8;
  const uint64_t p0 = start + (uint64_t)iq0;
  const uint64_t p1 = start + (uint64_t)iq1;
  uint64_t low0 = 0, low1 = 0;
  if (window > 0) {
    low0 = (p0 + 1 >= window) ? p0 - (window - 1) : 0;
    low1 = (p1 + 1 >= window) ? p1 - (window - 1) : 0;
  }

  // Key tile range: from the block's sliding-window low (absolute, aligned
  // down to BK so tile boundaries never depend on the chunk split) to the last
  // key of the chunk. Individual queries mask keys outside their own window.
  //
  // The range must be uniform across the block: the tile loop carries block-
  // wide barriers and block-wide cp.async staging. It is therefore derived
  // from the block's *first* query, not this warp's qr (which differs between
  // the rc groups of a BR=32 block). The extra leading tiles a later unit gets
  // are entirely below its window low, hence fully masked: m stays put, so the
  // rescale factor is exp(0)==1 and P is exactly 0, which makes them exact
  // no-ops -- including the bit pattern, so chunk-split invariance is intact.
  const uint64_t pblk = start + (uint64_t)blockIdx.x * (uint64_t)BR;
  uint64_t key_start = 0;
  if (window > 0) key_start = (pblk + 1 >= window) ? pblk - (window - 1) : 0;
  const uint64_t j0_start = key_start - key_start % (uint64_t)BK;
  // Last key any query in this block can see: its own last row (causal) or the
  // chunk end, whichever comes first. Without this cap every block would run
  // its key loop to the end of the chunk: causal prefill would do the full
  // n^2 instead of n^2/2, and a windowed block would scan the whole chunk
  // instead of its window. The dropped tiles are entirely above the block's
  // last query, hence fully masked -- m does not move, so rs == 1 and P == 0
  // and dropping them is bit-exact.
  const uint64_t last_q = start + (uint64_t)blockIdx.x * (uint64_t)BR + (uint64_t)(BR - 1);
  const uint64_t key_last = last_q < key_end ? last_q : key_end;
  const uint64_t base = boom_span_base(start, window);
  const uint64_t rel_first = j0_start - base;

  auto stage = [&](int b, uint64_t rel0) {
    __half* kd = kbuf + b * K_ELEMS / 2;
    for (int i = threadIdx.x; i < BK * HEAD_DIM / 8; i += WARPS * 32) {
      const int e = i * 8;
      const int key = e / HEAD_DIM;
      const int dd = e - key * HEAD_DIM;
      boom_cp_async_16(kd + key * HEAD_DIM + dd,
                     k_ws + ((size_t)kvh * (size_t)ne_pad +
                             (size_t)(rel0 + (uint64_t)key)) *
                                (size_t)HEAD_DIM +
                         dd);
    }
    __half* vd = vbuf + b * V_ELEMS / 2;
    for (int i = threadIdx.x; i < HEAD_DIM * BK / 8; i += WARPS * 32) {
      const int e = i * 8;
      const int dim = e / BK;
      const int koff = e - dim * BK;
      boom_cp_async_16(vd + dim * BKP + koff,
                     v_ws + ((size_t)kvh * (size_t)HEAD_DIM + (size_t)dim) *
                                (size_t)ne_pad +
                         rel0 + (uint64_t)koff);
    }
  };

  using ACC_T = boom_cond_t<F16ACC, uint32_t, float>;
  constexpr int ACC_N = F16ACC ? 2 : 4;
  ACC_T o[NT][ACC_N] = {};

  float m[2] = {-1e30f, -1e30f};
  float l[2] = {0.0f, 0.0f};

  stage(0, rel_first);
  boom_cp_commit();
  int buf = 0;
  for (uint64_t j0 = j0_start; j0 <= key_last; j0 += (uint64_t)BK) {
    __syncthreads();  // previous tile's compute finished; p_buf reusable
    const bool has_next = (j0 + (uint64_t)BK <= key_last);
    if (has_next) {
      stage(buf ^ 1, j0 + (uint64_t)BK - base);
      boom_cp_commit();
      boom_cp_wait<1>();
    } else {
      boom_cp_wait<0>();
    }
    __syncthreads();  // staged tile visible to every warp

    const __half* kt = kbuf + buf * K_ELEMS / 2;
    const __half* vt = vbuf + buf * V_ELEMS / 2;

    // ---- phase 1: S = Q K^T, mask, online softmax, P/rs to smem ----------
    if (dim_slice == 0) {
      for (int key_off = 0; key_off < BK; key_off += 16) {
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
          uint32_t aq[4], bb[2];
          boom_load_q(aq, q, hq, n_heads_q, HEAD_DIM, qr, k0, n);
          boom_load_k(bb, kt, HEAD_DIM, k0, key_off);
          boom_mma_f32(s0, aq, bb);
          boom_load_k(bb, kt, HEAD_DIM, k0, key_off + 8);
          boom_mma_f32(s1, aq, bb);
        }

        const uint64_t jb = j0 + (uint64_t)key_off + (uint64_t)t * 2;
        s0[0] = (jb > p0 || jb < low0) ? -1e30f : s0[0] * scale;
        s0[1] = (jb + 1 > p0 || jb + 1 < low0) ? -1e30f : s0[1] * scale;
        s1[0] = (jb + 8 > p0 || jb + 8 < low0) ? -1e30f : s1[0] * scale;
        s1[1] = (jb + 9 > p0 || jb + 9 < low0) ? -1e30f : s1[1] * scale;
        s0[2] = (jb > p1 || jb < low1) ? -1e30f : s0[2] * scale;
        s0[3] = (jb + 1 > p1 || jb + 1 < low1) ? -1e30f : s0[3] * scale;
        s1[2] = (jb + 8 > p1 || jb + 8 < low1) ? -1e30f : s1[2] * scale;
        s1[3] = (jb + 9 > p1 || jb + 9 < low1) ? -1e30f : s1[3] * scale;

        const float mx0 =
            boom_rmax4(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
        const float mx1 =
            boom_rmax4(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
        const float m_new0 = fmaxf(m[0], mx0);
        const float m_new1 = fmaxf(m[1], mx1);
        const float rs0 = expf(m[0] - m_new0);
        const float rs1 = expf(m[1] - m_new1);

        const float p00 = (s0[0] > -1e29f) ? expf(s0[0] - m_new0) : 0.0f;
        const float p01 = (s0[1] > -1e29f) ? expf(s0[1] - m_new0) : 0.0f;
        const float p08 = (s1[0] > -1e29f) ? expf(s1[0] - m_new0) : 0.0f;
        const float p09 = (s1[1] > -1e29f) ? expf(s1[1] - m_new0) : 0.0f;
        const float p10 = (s0[2] > -1e29f) ? expf(s0[2] - m_new1) : 0.0f;
        const float p11 = (s0[3] > -1e29f) ? expf(s0[3] - m_new1) : 0.0f;
        const float p18 = (s1[2] > -1e29f) ? expf(s1[2] - m_new1) : 0.0f;
        const float p19 = (s1[3] > -1e29f) ? expf(s1[3] - m_new1) : 0.0f;

        l[0] = l[0] * rs0 + boom_rsum4(p00 + p01 + p08 + p09);
        l[1] = l[1] * rs1 + boom_rsum4(p10 + p11 + p18 + p19);

        __half* pg = pbuf + p_base + g * BK + key_off;
        __half* pg8 = pg + 8 * BK;
        pg[t * 2] = __float2half_rn(p00);
        pg[t * 2 + 1] = __float2half_rn(p01);
        pg[t * 2 + 8] = __float2half_rn(p08);
        pg[t * 2 + 9] = __float2half_rn(p09);
        pg8[t * 2] = __float2half_rn(p10);
        pg8[t * 2 + 1] = __float2half_rn(p11);
        pg8[t * 2 + 8] = __float2half_rn(p18);
        pg8[t * 2 + 9] = __float2half_rn(p19);
        const int sub = key_off >> 4;
        rsbuf[rs_base + sub * 16 + g] = rs0;
        rsbuf[rs_base + sub * 16 + g + 8] = rs1;
        m[0] = m_new0;
        m[1] = m_new1;
      }
    }
    __syncthreads();

    // ---- phase 2: O = O * rs + P V, this warp's dim slice ----------------
    for (int key_off = 0; key_off < BK; key_off += 16) {
      const int sub = key_off >> 4;
      const float rs0 = rsbuf[rs_base + sub * 16 + g];
      const float rs1 = rsbuf[rs_base + sub * 16 + g + 8];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        if constexpr (F16ACC) {
          const __half2 h0 = __float2half2_rn(rs0);
          const __half2 h1 = __float2half2_rn(rs1);
          o[i][0] = boom_as_u32(__hmul2(boom_as_h2(o[i][0]), h0));
          o[i][1] = boom_as_u32(__hmul2(boom_as_h2(o[i][1]), h1));
        } else {
          o[i][0] *= rs0;
          o[i][1] *= rs0;
          o[i][2] *= rs1;
          o[i][3] *= rs1;
        }
      }
      const __half* pg = pbuf + p_base + g * BK + key_off;
      const __half* pg8 = pg + 8 * BK;
      uint32_t ap[4];
      ap[0] = *reinterpret_cast<const uint32_t*>(pg + t * 2);
      ap[1] = *reinterpret_cast<const uint32_t*>(pg8 + t * 2);
      ap[2] = *reinterpret_cast<const uint32_t*>(pg + t * 2 + 8);
      ap[3] = *reinterpret_cast<const uint32_t*>(pg8 + t * 2 + 8);
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        uint32_t bv[2];
        boom_load_v(bv, vt, BKP, dim0 + i * 8, key_off);
        if constexpr (F16ACC) {
          boom_mma_f16(o[i], ap, bv);
        } else {
          boom_mma_f32(o[i], ap, bv);
        }
      }
    }
    buf ^= 1;
  }

  if (dim_slice == 0) {
    lbuf[unit * 16 + g] = l[0];
    lbuf[unit * 16 + g + 8] = l[1];
  }
  __syncthreads();

  const float inv0 = 1.0f / lbuf[unit * 16 + g];
  const float inv1 = 1.0f / lbuf[unit * 16 + g + 8];
  const size_t row_stride = (size_t)n_heads_q * HEAD_DIM;
  const int dd0 = dim0 + t * 2;
  float* out0 = out + (size_t)iq0 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  float* out1 = out + (size_t)iq1 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  const bool w0 = iq0 < n;
  const bool w1 = iq1 < n;
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    if constexpr (F16ACC) {
      const float2 f0 = __half22float2(boom_as_h2(o[i][0]));
      const float2 f1 = __half22float2(boom_as_h2(o[i][1]));
      if (w0) {
        out0[i * 8] = f0.x * inv0;
        out0[i * 8 + 1] = f0.y * inv0;
      }
      if (w1) {
        out1[i * 8] = f1.x * inv1;
        out1[i * 8 + 1] = f1.y * inv1;
      }
    } else {
      if (w0) {
        out0[i * 8] = o[i][0] * inv0;
        out0[i * 8 + 1] = o[i][1] * inv0;
      }
      if (w1) {
        out1[i * 8] = o[i][2] * inv1;
        out1[i * 8 + 1] = o[i][3] * inv1;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Query-resident variant: the d512 f16 default (SONICBOOM_BOOM_FATTN_QREG=1)
// and the d256 f16 default (SONICBOOM_BOOM_FATTN_D256=1; NW and the tile
// geometry differ per head width). The 0 modes select the previous kernel
// above as the explicit fallback.
//
// The baseline kernel re-reads each unit's Q slice from global memory once per
// key tile: 16 KB per unit per 16-key tile, 128 KB per block per tile, which
// does not fit L1 and is the kernel's largest single cost (a constants-only Q
// diagnostic -- wrong results, timing only -- raised pp8192 from 1338 to 1848
// tok/s before f16 Q materialization). Here every warp keeps the
// HEAD_DIM/NW-dim slice it owns in registers for the whole key-tile loop, so Q
// is read from global exactly once per call, and phase 1 is split across the
// NW dim slices of the unit: each warp computes a partial S over its own dims,
// the partials are reduced through shared memory in a fixed slice order, and
// the slice-0 warp applies the mask and the online softmax (writing P and the
// rescale factors exactly as before). Phase 2 is unchanged.
//
// The smaller block is what makes the registers available: 512 threads with
// launch_bounds(512) lets ptxas use up to 128 registers instead of the 64 a
// 1024-thread block allows. The cost is half the resident warps per SM.
//
// The reduction changes the summation order of the QK dot product (NW partial
// chains summed in slice order) but not its determinism: the order depends
// only on the absolute tile, never on the chunk split, so the bitwise
// chunk-split invariance still holds.
// ---------------------------------------------------------------------------

// Layout and schedule knobs of the query-resident kernel. They are template
// parameters because they change only addresses and the order in which the
// phases are issued, never the arithmetic: every legal combination computes
// the same bits, which is what lets the runtime tuner choose between them
// (core/src/nn/fattn_tune.cu).
//   KPAD  extra halves per K row, 0 or 8: the K bank-conflict fix.
//   VPAD  extra halves per V row, 0, 4 or 8. 0 is the fastest measured on
//         sm_86 and the only layout that leaves room for the pipeline's third
//         V buffer; 4 needs 8-byte cp.async and is an experiment candidate.
//   SPW   warps that run phase 1b: 2 = split by row half (8 warps), 1 = the
//         earlier version on 4 warps.
//   PIPE  1 = issue PV_k together with QK_{k+1} (V triple-buffered),
//         0 = sequential phases (V double-buffered).
template <int HEAD_DIM, int GQA, int BR, int BK, int NW, bool F16ACC,
          bool QRES = true, int KPAD = 8, int VPAD = 0, int SPW = 2,
          bool PIPE = true>
__device__ __forceinline__ void boom_fattn_qreg_body(
    const __half* __restrict__ q, const __half* __restrict__ k_ws,
    const __half* __restrict__ v_ws, const uint64_t* __restrict__ start_ptr,
    uint64_t n_slots, uint64_t window, int n, int n_heads_q, int n_heads_kv,
    int ne_pad, float scale, float* __restrict__ out) {
  constexpr int UNITS = (BR / 16) * GQA;
  constexpr int WARPS = UNITS * NW;
  constexpr int NT = (HEAD_DIM / NW) / 8;  // 8-dim output tiles per slice
  constexpr int KSTEPS = (HEAD_DIM / NW) / 16;  // Q k-fragments per slice
  static_assert(KPAD == 0 || KPAD == 8,
                "K row padding is 0 or 8 halves (16-byte cp.async step)");
  static_assert(VPAD == 0 || VPAD == 4 || VPAD == 8,
                "V row padding is 0, 4 or 8 halves");
  static_assert(SPW == 1 || SPW == 2, "phase 1b runs on 4 or 8 warps");
  // SPW 2 splits the 16 query rows of a unit by row half across the first two
  // dim slices, so it needs a slice-1 warp to exist.
  static_assert(SPW == 1 || NW >= 2,
                "phase 1b row-half split needs two dim slices");
  // V row bytes must fill the cp.async width: 16 B for VPAD 0/8, 8 B for 4.
  static_assert(((2 * (BK + VPAD)) % (VPAD == 4 ? 8 : 16)) == 0,
                "V row must be a whole number of cp.async transfers");
  // V is unpadded by default: stride BK halves (32 B rows) keeps every
  // cp.async.cg 16-byte aligned at all HEAD_DIMs, and measured faster than
  // BKP = BK + 8 even though the 8-word stride makes the boom_load_v fragment
  // loads a 2-way conflict (BKP = BK + 4 needs 8-byte copies and loses ~20 %).
  // The 16 KB this saves pays for the third V buffer of the pipeline.
  constexpr int BKP = BK + VPAD;
  // K rows: at stride HEAD_DIM (= 256 words for d512) the 8 g-rows of a
  // fragment load all start on the same bank, an 8-way conflict on every
  // boom_load_k. HEAD_DIM+8 keeps 16-byte alignment for cp.async and gives a
  // 4-word row step, so the 8 rows cover the 32 banks.
  constexpr int KSTRIDE = HEAD_DIM + KPAD;
  constexpr int SUBS = BK / 16;
  constexpr int VBUF = PIPE ? 3 : 2;
  constexpr int K_ELEMS = 2 * BK * KSTRIDE;
  constexpr int V_ELEMS = VBUF * HEAD_DIM * BKP;
  constexpr int P_ELEMS = UNITS * 16 * BK;
  constexpr int RS_ELEMS = UNITS * SUBS * 16;

  extern __shared__ __half smem[];
  __half* kbuf = smem;
  __half* vbuf = kbuf + K_ELEMS;
  __half* pbuf = vbuf + V_ELEMS;
  float* rsbuf = reinterpret_cast<float*>(pbuf + P_ELEMS);
  float* lbuf = rsbuf + RS_ELEMS;
  // UNITS * NW * SUBS * 256 f32 partial-S planes; the host side sizes them.
  float* psbuf = lbuf + UNITS * 16;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int dim_slice = warp / UNITS;
  const int unit = warp - dim_slice * UNITS;
  const int qg = unit % GQA;
  const int rc = unit / GQA;
  const int kvh = blockIdx.y;
  const int hq = kvh * GQA + qg;
  const int qr = blockIdx.x * BR + rc * 16;
  const int dim0 = dim_slice * (HEAD_DIM / NW);

  const int p_base = unit * 16 * BK;
  const int rs_base = unit * SUBS * 16;

  const uint64_t start = *start_ptr;
  const uint64_t key_end = start + (uint64_t)n - 1;
  const int iq0 = qr + g;
  const int iq1 = qr + g + 8;
  const uint64_t p0 = start + (uint64_t)iq0;
  const uint64_t p1 = start + (uint64_t)iq1;
  uint64_t low0 = 0, low1 = 0;
  if (window > 0) {
    low0 = (p0 + 1 >= window) ? p0 - (window - 1) : 0;
    low1 = (p1 + 1 >= window) ? p1 - (window - 1) : 0;
  }

  // Same block-uniform tile range as the baseline kernel (see its comment).
  const uint64_t pblk = start + (uint64_t)blockIdx.x * (uint64_t)BR;
  uint64_t key_start = 0;
  if (window > 0) key_start = (pblk + 1 >= window) ? pblk - (window - 1) : 0;
  const uint64_t j0_start = key_start - key_start % (uint64_t)BK;
  const uint64_t last_q = start + (uint64_t)blockIdx.x * (uint64_t)BR + (uint64_t)(BR - 1);
  const uint64_t key_last = last_q < key_end ? last_q : key_end;
  const uint64_t base = boom_span_base(start, window);
  const uint64_t rel_first = j0_start - base;

  // Q, once per call: this warp's dim slice of its unit, f16, 4 words per
  // 16-dim fragment. QRES=false is the control variant: same split warp
  // mapping and block, Q re-read from global once per key tile (isolates the
  // effect of holding Q in registers from the effect of splitting QK^T).
  uint32_t qreg[KSTEPS][4];
  if constexpr (QRES) {
#pragma unroll
    for (int j = 0; j < KSTEPS; ++j)
      boom_load_q(qreg[j], q, hq, n_heads_q, HEAD_DIM, qr, dim0 + j * 16, n);
  }

  // Stage one 16-key tile into its buffers. K is double-buffered (tile & 1);
  // V is triple-buffered (tile % 3): the QK/PV pipeline keeps V_t live (PV_t)
  // while V_{t+1} waits and V_{t+2} is being copied.
  auto stage = [&](int tile, uint64_t rel0) {
    __half* kd = kbuf + (tile & 1) * K_ELEMS / 2;
    for (int i = threadIdx.x; i < BK * HEAD_DIM / 8; i += WARPS * 32) {
      const int e = i * 8;
      const int key = e / HEAD_DIM;
      const int dd = e - key * HEAD_DIM;
      boom_cp_async_16(kd + key * KSTRIDE + dd,
                     k_ws + ((size_t)kvh * (size_t)ne_pad +
                             (size_t)(rel0 + (uint64_t)key)) *
                                (size_t)HEAD_DIM +
                         dd);
    }
    __half* vd = vbuf + (tile % VBUF) * (V_ELEMS / VBUF);
    if constexpr (VPAD == 4) {
      // 40-byte rows: 8-byte cp.async.ca is the widest legal transfer.
      for (int i = threadIdx.x; i < HEAD_DIM * BK / 4; i += WARPS * 32) {
        const int e = i * 4;
        const int dim = e / BK;
        const int koff = e - dim * BK;
        boom_cp_async_8(vd + dim * BKP + koff,
                      v_ws + ((size_t)kvh * (size_t)HEAD_DIM + (size_t)dim) *
                                 (size_t)ne_pad +
                          rel0 + (uint64_t)koff);
      }
    } else {
      for (int i = threadIdx.x; i < HEAD_DIM * BK / 8; i += WARPS * 32) {
        const int e = i * 8;
        const int dim = e / BK;
        const int koff = e - dim * BK;
        boom_cp_async_16(vd + dim * BKP + koff,
                       v_ws + ((size_t)kvh * (size_t)HEAD_DIM + (size_t)dim) *
                                  (size_t)ne_pad +
                           rel0 + (uint64_t)koff);
      }
    }
  };

  using ACC_T = boom_cond_t<F16ACC, uint32_t, float>;
  constexpr int ACC_N = F16ACC ? 2 : 4;
  ACC_T o[NT][ACC_N] = {};

  float m[2] = {-1e30f, -1e30f};
  float l[2] = {0.0f, 0.0f};

  // ---- phase 1a for one tile: this slice's partial S = Q_slice K^T --------
  auto qk_tile = [&](const __half* kt) {
      for (int key_off = 0; key_off < BK; key_off += 16) {
        const int sub = key_off >> 4;
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
        for (int j = 0; j < KSTEPS; ++j) {
          uint32_t aql[4];
          const uint32_t* aq;
          if constexpr (QRES) {
            aq = qreg[j];
          } else {
            boom_load_q(aql, q, hq, n_heads_q, HEAD_DIM, qr, dim0 + j * 16, n);
            aq = aql;
          }
          uint32_t bb[2];
          boom_load_k(bb, kt, KSTRIDE, dim0 + j * 16, key_off);
          boom_mma_f32(s0, aq, bb);
          boom_load_k(bb, kt, KSTRIDE, dim0 + j * 16, key_off + 8);
          boom_mma_f32(s1, aq, bb);
        }
        float* p = psbuf + ((unit * NW + dim_slice) * SUBS + sub) * 256;
        p[g * 16 + t * 2 + 0] = s0[0];
        p[g * 16 + t * 2 + 1] = s0[1];
        p[g * 16 + t * 2 + 8] = s1[0];
        p[g * 16 + t * 2 + 9] = s1[1];
        p[(g + 8) * 16 + t * 2 + 0] = s0[2];
        p[(g + 8) * 16 + t * 2 + 1] = s0[3];
        p[(g + 8) * 16 + t * 2 + 8] = s1[2];
        p[(g + 8) * 16 + t * 2 + 9] = s1[3];
      }
  };

  // ---- phase 1b for one tile: reduce, mask, softmax, P/rs -----------------
  auto norm_tile = [&](uint64_t j0) {
    if constexpr (SPW == 2) {
        // The 16 query rows of a unit tile are split by row half: the slice-0
        // warp finishes rows 0-7 ("low half") and the slice-1 warp rows 8-15
        // ("high half"). Each half owns disjoint outputs - its pbuf rows, its
        // rsbuf entry, its lbuf slot - and keeps the running max/sum of its half
        // in its own m[0]/l[0] registers, so no cross-warp exchange is needed
        // beyond the barrier below. This halves the serial chain per warp
        // (16 plane loads and 5 expf instead of 32 and 10); the per-row
        // arithmetic, mask, 4-slice reduce order and l update are unchanged.
        if (dim_slice < 2) {
          const int rh = dim_slice * 8;
          for (int key_off = 0; key_off < BK; key_off += 16) {
            const int sub = key_off >> 4;
            float s0[2] = {0.f, 0.f};
            float s1[2] = {0.f, 0.f};
    #pragma unroll
            for (int sl = 0; sl < NW; ++sl) {
              const float* p = psbuf + ((unit * NW + sl) * SUBS + sub) * 256;
              s0[0] += p[(g + rh) * 16 + t * 2 + 0];
              s0[1] += p[(g + rh) * 16 + t * 2 + 1];
              s1[0] += p[(g + rh) * 16 + t * 2 + 8];
              s1[1] += p[(g + rh) * 16 + t * 2 + 9];
            }

            const uint64_t pe = rh ? p1 : p0;
            const uint64_t lo = rh ? low1 : low0;
            const uint64_t jb = j0 + (uint64_t)key_off + (uint64_t)t * 2;
            s0[0] = (jb > pe || jb < lo) ? -1e30f : s0[0] * scale;
            s0[1] = (jb + 1 > pe || jb + 1 < lo) ? -1e30f : s0[1] * scale;
            s1[0] = (jb + 8 > pe || jb + 8 < lo) ? -1e30f : s1[0] * scale;
            s1[1] = (jb + 9 > pe || jb + 9 < lo) ? -1e30f : s1[1] * scale;

            const float mx =
                boom_rmax4(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
            const float m_new = fmaxf(m[0], mx);
            const float rs = expf(m[0] - m_new);

            const float p00 = (s0[0] > -1e29f) ? expf(s0[0] - m_new) : 0.0f;
            const float p01 = (s0[1] > -1e29f) ? expf(s0[1] - m_new) : 0.0f;
            const float p08 = (s1[0] > -1e29f) ? expf(s1[0] - m_new) : 0.0f;
            const float p09 = (s1[1] > -1e29f) ? expf(s1[1] - m_new) : 0.0f;

            l[0] = l[0] * rs + boom_rsum4(p00 + p01 + p08 + p09);

            __half* pg = pbuf + p_base + (g + rh) * BK + key_off;
            pg[t * 2] = __float2half_rn(p00);
            pg[t * 2 + 1] = __float2half_rn(p01);
            pg[t * 2 + 8] = __float2half_rn(p08);
            pg[t * 2 + 9] = __float2half_rn(p09);
            rsbuf[rs_base + sub * 16 + g + rh] = rs;
            m[0] = m_new;
          }
        }
    } else {
    // The earlier version: 4 warps, each handling rows g and g+8 of its unit
    // with two independent max/sum pairs. Kept as a candidate because the
    // split's win is device- and shape-dependent (it was 6-10 % on sm_86).
    if (dim_slice == 0) {
      for (int key_off = 0; key_off < BK; key_off += 16) {
        const int sub = key_off >> 4;
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int sl = 0; sl < NW; ++sl) {
          const float* p = psbuf + ((unit * NW + sl) * SUBS + sub) * 256;
          s0[0] += p[g * 16 + t * 2 + 0];
          s0[1] += p[g * 16 + t * 2 + 1];
          s1[0] += p[g * 16 + t * 2 + 8];
          s1[1] += p[g * 16 + t * 2 + 9];
          s0[2] += p[(g + 8) * 16 + t * 2 + 0];
          s0[3] += p[(g + 8) * 16 + t * 2 + 1];
          s1[2] += p[(g + 8) * 16 + t * 2 + 8];
          s1[3] += p[(g + 8) * 16 + t * 2 + 9];
        }

        const uint64_t jb = j0 + (uint64_t)key_off + (uint64_t)t * 2;
        s0[0] = (jb > p0 || jb < low0) ? -1e30f : s0[0] * scale;
        s0[1] = (jb + 1 > p0 || jb + 1 < low0) ? -1e30f : s0[1] * scale;
        s1[0] = (jb + 8 > p0 || jb + 8 < low0) ? -1e30f : s1[0] * scale;
        s1[1] = (jb + 9 > p0 || jb + 9 < low0) ? -1e30f : s1[1] * scale;
        s0[2] = (jb > p1 || jb < low1) ? -1e30f : s0[2] * scale;
        s0[3] = (jb + 1 > p1 || jb + 1 < low1) ? -1e30f : s0[3] * scale;
        s1[2] = (jb + 8 > p1 || jb + 8 < low1) ? -1e30f : s1[2] * scale;
        s1[3] = (jb + 9 > p1 || jb + 9 < low1) ? -1e30f : s1[3] * scale;

        const float mx0 =
            boom_rmax4(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
        const float mx1 =
            boom_rmax4(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
        const float m_new0 = fmaxf(m[0], mx0);
        const float m_new1 = fmaxf(m[1], mx1);
        const float rs0 = expf(m[0] - m_new0);
        const float rs1 = expf(m[1] - m_new1);

        const float p00 = (s0[0] > -1e29f) ? expf(s0[0] - m_new0) : 0.0f;
        const float p01 = (s0[1] > -1e29f) ? expf(s0[1] - m_new0) : 0.0f;
        const float p08 = (s1[0] > -1e29f) ? expf(s1[0] - m_new0) : 0.0f;
        const float p09 = (s1[1] > -1e29f) ? expf(s1[1] - m_new0) : 0.0f;
        const float p10 = (s0[2] > -1e29f) ? expf(s0[2] - m_new1) : 0.0f;
        const float p11 = (s0[3] > -1e29f) ? expf(s0[3] - m_new1) : 0.0f;
        const float p18 = (s1[2] > -1e29f) ? expf(s1[2] - m_new1) : 0.0f;
        const float p19 = (s1[3] > -1e29f) ? expf(s1[3] - m_new1) : 0.0f;

        l[0] = l[0] * rs0 + boom_rsum4(p00 + p01 + p08 + p09);
        l[1] = l[1] * rs1 + boom_rsum4(p10 + p11 + p18 + p19);

        __half* pg = pbuf + p_base + g * BK + key_off;
        __half* pg8 = pg + 8 * BK;
        pg[t * 2] = __float2half_rn(p00);
        pg[t * 2 + 1] = __float2half_rn(p01);
        pg[t * 2 + 8] = __float2half_rn(p08);
        pg[t * 2 + 9] = __float2half_rn(p09);
        pg8[t * 2] = __float2half_rn(p10);
        pg8[t * 2 + 1] = __float2half_rn(p11);
        pg8[t * 2 + 8] = __float2half_rn(p18);
        pg8[t * 2 + 9] = __float2half_rn(p19);
        rsbuf[rs_base + sub * 16 + g] = rs0;
        rsbuf[rs_base + sub * 16 + g + 8] = rs1;
        m[0] = m_new0;
        m[1] = m_new1;
      }
    }
    }
  };
  // ---- phase 2 for one tile: O = O * rs + P V, this warp's dim slice ------
  auto pv_tile = [&](const __half* vt) {
      for (int key_off = 0; key_off < BK; key_off += 16) {
        const int sub = key_off >> 4;
        const float rs0 = rsbuf[rs_base + sub * 16 + g];
        const float rs1 = rsbuf[rs_base + sub * 16 + g + 8];
  #pragma unroll
        for (int i = 0; i < NT; ++i) {
          if constexpr (F16ACC) {
            const __half2 h0 = __float2half2_rn(rs0);
            const __half2 h1 = __float2half2_rn(rs1);
            o[i][0] = boom_as_u32(__hmul2(boom_as_h2(o[i][0]), h0));
            o[i][1] = boom_as_u32(__hmul2(boom_as_h2(o[i][1]), h1));
          } else {
            o[i][0] *= rs0;
            o[i][1] *= rs0;
            o[i][2] *= rs1;
            o[i][3] *= rs1;
          }
        }
        const __half* pg = pbuf + p_base + g * BK + key_off;
        const __half* pg8 = pg + 8 * BK;
        uint32_t ap[4];
        ap[0] = *reinterpret_cast<const uint32_t*>(pg + t * 2);
        ap[1] = *reinterpret_cast<const uint32_t*>(pg8 + t * 2);
        ap[2] = *reinterpret_cast<const uint32_t*>(pg + t * 2 + 8);
        ap[3] = *reinterpret_cast<const uint32_t*>(pg8 + t * 2 + 8);
  #pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t bv[2];
          boom_load_v(bv, vt, BKP, dim0 + i * 8, key_off);
          if constexpr (F16ACC) {
            boom_mma_f16(o[i], ap, bv);
          } else {
            boom_mma_f32(o[i], ap, bv);
          }
        }
      }
  };

  if constexpr (PIPE) {
    // ---- 2-stage QK/PV pipeline ---------------------------------------------
    // PV_k neither reads psbuf (which QK_{k+1} overwrites) nor writes it, and it
    // touches disjoint registers from QK_{k+1} apart from the shared operand
    // loads, so tile k's PV is issued in the same phase as tile k+1's QK instead
    // of serialising behind it:
    //   prologue              stage tiles 0,1 -> QK_0 -> softmax_0
    //   iteration k (k+1<N)   stage tile k+2 -> QK_{k+1} + PV_k -> softmax_{k+1}
    //   epilogue              PV_{N-1}
    // P/rs stay single-buffered: PV_k is complete at the post-phase barrier and
    // softmax_{k+1} overwrites them only after it. K_k is dead once QK_k has
    // finished, so tile k+2 may be copied into K_k's slot at the top of
    // iteration k; that is why K needs only two buffers.
    const int n_tiles = (int)((key_last - j0_start) / (uint64_t)BK) + 1;
    stage(0, rel_first);
    boom_cp_commit();
    if (n_tiles > 1) {
      stage(1, j0_start + (uint64_t)BK - base);
      boom_cp_commit();
      boom_cp_wait<1>();
    } else {
      boom_cp_wait<0>();
    }
    __syncthreads();  // staged tile 0 visible to every warp
    qk_tile(kbuf);
    __syncthreads();  // partial S visible to the slice-0/1 warps
    norm_tile(j0_start);

    uint64_t j0 = j0_start;
    for (int tile = 0; tile + 1 < n_tiles; ++tile) {
      __syncthreads();  // P/rs of this tile visible; psbuf free; PV done
      const uint64_t j0_next = j0 + (uint64_t)BK;
      if (tile + 2 < n_tiles) {
        stage(tile + 2, j0_next + (uint64_t)BK - base);
        boom_cp_commit();
        boom_cp_wait<1>();
      } else {
        boom_cp_wait<0>();
      }
      __syncthreads();  // K_{tile+1} / V_{tile+1} visible to every warp
      qk_tile(kbuf + ((tile + 1) & 1) * (K_ELEMS / 2));
      pv_tile(vbuf + (tile % VBUF) * (V_ELEMS / VBUF));
      __syncthreads();  // partial S complete; every warp finished PV
      norm_tile(j0_next);
      j0 = j0_next;
    }
    __syncthreads();  // P/rs of the last tile visible to the PV warps
    pv_tile(vbuf + ((n_tiles - 1) % VBUF) * (V_ELEMS / VBUF));  } else {
    // Sequential phases: QK_k, softmax_k and PV_k in order, V double-buffered
    // because only V_k is live at a time. The pre-pipeline schedule, kept as a
    // candidate (the pipeline's win is shape- and device-dependent).
    stage(0, rel_first);
    boom_cp_commit();
    int buf = 0;
    for (uint64_t j0 = j0_start; j0 <= key_last; j0 += (uint64_t)BK) {
      __syncthreads();  // previous tile's compute finished; pbuf reusable
      const bool has_next = (j0 + (uint64_t)BK <= key_last);
      if (has_next) {
        stage(buf ^ 1, j0 + (uint64_t)BK - base);
        boom_cp_commit();
        boom_cp_wait<1>();
      } else {
        boom_cp_wait<0>();
      }
      __syncthreads();  // staged tile visible to every warp
      qk_tile(kbuf + buf * (K_ELEMS / 2));
      __syncthreads();  // partial S visible to the slice-0/1 warps
      norm_tile(j0);
      __syncthreads();  // P/rs visible to the PV warps
      pv_tile(vbuf + buf * (V_ELEMS / VBUF));
      buf ^= 1;
    }
  }


  if constexpr (SPW == 2) {
    if (dim_slice < 2) {
      // Each phase-1b warp saved the l of its own row half in l[0].
      lbuf[unit * 16 + g + dim_slice * 8] = l[0];
    }
  } else {
    if (dim_slice == 0) {
      lbuf[unit * 16 + g] = l[0];
      lbuf[unit * 16 + g + 8] = l[1];
    }
  }
  __syncthreads();

  const float inv0 = 1.0f / lbuf[unit * 16 + g];
  const float inv1 = 1.0f / lbuf[unit * 16 + g + 8];
  const size_t row_stride = (size_t)n_heads_q * HEAD_DIM;
  const int dd0 = dim0 + t * 2;
  float* out0 = out + (size_t)iq0 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  float* out1 = out + (size_t)iq1 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  const bool w0 = iq0 < n;
  const bool w1 = iq1 < n;
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    if constexpr (F16ACC) {
      const float2 f0 = __half22float2(boom_as_h2(o[i][0]));
      const float2 f1 = __half22float2(boom_as_h2(o[i][1]));
      if (w0) {
        out0[i * 8] = f0.x * inv0;
        out0[i * 8 + 1] = f0.y * inv0;
      }
      if (w1) {
        out1[i * 8] = f1.x * inv1;
        out1[i * 8 + 1] = f1.y * inv1;
      }
    } else {
      if (w0) {
        out0[i * 8] = o[i][0] * inv0;
        out0[i * 8 + 1] = o[i][1] * inv0;
      }
      if (w1) {
        out1[i * 8] = o[i][2] * inv1;
        out1[i * 8 + 1] = o[i][3] * inv1;
      }
    }
  }
}

// AOT entry point for the default layout/schedule (the reference candidate).
// Every other candidate combination is instantiated by the tuner's table in
// fattn_tune.cu, and the JIT compiles its own extern "C" wrapper around the
// same body (fattn_jit.cpp), so AOT and JIT code are one implementation.
template <int HEAD_DIM, int GQA, int BR, int BK, int NW, bool F16ACC,
          bool QRES = true, int KPAD = 8, int VPAD = 0, int SPW = 2,
          bool PIPE = true>
__global__ void __launch_bounds__((BR / 16) * GQA * NW * 32)
boom_fattn_attn_qreg_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_ws,
    const __half* __restrict__ v_ws, const uint64_t* __restrict__ start_ptr,
    uint64_t n_slots, uint64_t window, int n, int n_heads_q, int n_heads_kv,
    int ne_pad, float scale, float* __restrict__ out) {
  boom_fattn_qreg_body<HEAD_DIM, GQA, BR, BK, NW, F16ACC, QRES, KPAD, VPAD, SPW,
                       PIPE>(q, k_ws, v_ws, start_ptr, n_slots, window, n,
                              n_heads_q, n_heads_kv, ne_pad, scale, out);
}

// ---------------------------------------------------------------------------
// FlashAttention-2 order, head dim 128: each warp owns whole query rows.
//
// One warp owns 16 query rows of one query head across the full head
// dimension. S, the online-softmax state, P and O live in registers; only K
// and V go through shared memory, and each key tile costs one barrier (the
// staging barrier; the trailing barrier protects the buffer the next tile
// overwrites). The deployed query-resident kernel instead splits a unit's
// head dimension across NW warps and round-trips partial S (f32) and P (f16)
// through shared memory with three barriers per tile.
//
// Warp mapping and the key-tile range are the query-resident body's:
// `(BR/16) * GQA` warps for one KV head, grid `(ceil(n/BR), n_heads_kv)`,
// warp `qg = warp % GQA` serving query head `kvh*GQA + qg`, rows
// `blockIdx.x*BR + rc*16 .. +15`. Candidate layouts differ only in BR, which
// changes which warps share a staged tile and never a row's arithmetic.
//
// The kernel reads the model's own K/V sources: the prior span straight from
// the layer's cache (cp.async, address = cache row for the position's ring
// slot) and the current chunk from the f32 batch buffer (converted with the
// same __float2half_rn rounding the gather applied). V is staged in the
// cache's natural [key][dim] order and read with ldmatrix.trans, so no
// transposing gather pass is needed. Q is read from the f32 activation and
// rounded in the fragment load. This replaces the per-call gather + qcast
// workspace materialization (round 14, Part B); the values and therefore the
// output are bit-identical to that path.
// ---------------------------------------------------------------------------

// Four 8x8 b16 matrices from shared memory; lane L supplies the address of
// row (L % 8) of matrix (L / 8). The caller's address pattern selects which
// rows and columns each matrix covers.
__device__ __forceinline__ void boom_fa2_ldsm_x4(uint32_t r[4],
                                                 const __half* p) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(const_cast<__half*>(p)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
               "{%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Transposed variant: four 8x8 b16 matrices loaded transposed. Used for V when
// the tile is staged in the cache's natural [key][dim] order: each transposed
// 8x8 block is exactly the [dim][key] block the PV B-fragment expects, with the
// same element values, so the mma operands are unchanged.
__device__ __forceinline__ void boom_fa2_ldsm_x4_trans(uint32_t r[4],
                                                       const __half* p) {
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(const_cast<__half*>(p)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
               "{%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Two f32 to one packed half2 word: x in the low half, y in the high half.
__device__ __forceinline__ uint32_t boom_fa2_pack2(float x, float y) {
  const __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int HEAD_DIM, int GQA, int BR, int BC, bool F16ACC, int MINB>
__global__ void __launch_bounds__((BR / 16) * GQA * 32, MINB)
boom_fattn_fa2_kernel(
    const float* __restrict__ q, const float* __restrict__ k_batch,
    const float* __restrict__ v_batch, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const uint64_t* __restrict__ start_ptr,
    uint64_t n_slots, uint64_t window, int n, int n_heads_q, int n_heads_kv,
    int kv_dtype, float scale, float* __restrict__ out) {
  // kv_dtype: 0 = f32 cache, 1 = f16 cache, 2 = q8 cache (row = head_dim int8
  // followed by its f32 scale), the same cache layouts the gather read.
  constexpr int WARPS = (BR / 16) * GQA;
  constexpr int KS = HEAD_DIM + 8;   // K and V tile row stride (halves)
  constexpr int NT = HEAD_DIM / 8;   // O n8 tiles
  constexpr int KSTEPS = HEAD_DIM / 16;
  constexpr int SN = BC / 8;         // S n8 tiles
  static_assert(HEAD_DIM % 16 == 0, "head dim is a whole number of k16 steps");
  static_assert(BC % 16 == 0, "key tile is a whole number of k16 steps");
  static_assert(BR % 16 == 0, "query tile is a whole number of 16-row units");
  static_assert(WARPS <= 32, "boom_fattn launch geometry is at most 1024 threads");

  extern __shared__ __half smem[];
  __half* kbuf = smem;                    // 2 * BC * KS
  __half* vbuf = kbuf + 2 * BC * KS;      // 2 * BC * KS (same [key][dim] layout)

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qg = warp % GQA;
  const int rc = warp / GQA;
  const int kvh = blockIdx.y;
  const int hq = kvh * GQA + qg;
  const int qr = blockIdx.x * BR + rc * 16;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint64_t start = *start_ptr;
  const uint64_t key_end = start + (uint64_t)n - 1;
  const int iq0 = qr + g;
  const int iq1 = qr + g + 8;
  const uint64_t p0 = start + (uint64_t)iq0;
  const uint64_t p1 = start + (uint64_t)iq1;
  uint64_t low0 = 0, low1 = 0;
  if (window > 0) {
    low0 = (p0 + 1 >= window) ? p0 - (window - 1) : 0;
    low1 = (p1 + 1 >= window) ? p1 - (window - 1) : 0;
  }

  // Block-uniform key-tile range, as the query-resident body derives it. The
  // tiles are aligned to absolute multiples of BC from the span base, so a
  // row's arithmetic does not depend on the chunk split.
  const uint64_t pblk = start + (uint64_t)blockIdx.x * (uint64_t)BR;
  uint64_t key_start = 0;
  if (window > 0) key_start = (pblk + 1 >= window) ? pblk - (window - 1) : 0;
  const uint64_t j0_start = key_start - key_start % (uint64_t)BC;
  const uint64_t last_q =
      start + (uint64_t)blockIdx.x * (uint64_t)BR + (uint64_t)(BR - 1);
  const uint64_t key_last = last_q < key_end ? last_q : key_end;
  const uint64_t base = boom_span_base(start, window);

  // Q, once per call: this warp's whole 16-row unit of its query head, read
  // from the f32 activation with the qcast rounding.
  uint32_t qreg[KSTEPS][4];
#pragma unroll
  for (int j = 0; j < KSTEPS; ++j)
    boom_load_q_f32(qreg[j], q, hq, n_heads_q, HEAD_DIM, qr, j * 16, n);

  // One 8-element chunk of one key row, from the cache (prior positions) or
  // the f32 batch (current chunk); positions past the chunk are zeros. Every
  // path reproduces the values the gather kernel wrote, including its f16
  // rounding, so the staged tiles are bit-identical to the workspace.
  const uint64_t key_end_excl = start + (uint64_t)n;
  auto stage8 = [&](__half* dst, const void* cache, const float* batch,
                    uint64_t abs, uint64_t slot, int dd) {
    if (abs >= start) {
      if (abs < key_end_excl) {
        const uint64_t bi = abs - start;
        const size_t off =
            (size_t)(bi * (uint64_t)n_heads_kv + (uint64_t)kvh) *
                (size_t)HEAD_DIM +
            (size_t)dd;
        const float* p = batch + off;
        boom_half8 h;
#pragma unroll
        for (int i = 0; i < 8; ++i) h.h[i] = __float2half_rn(p[i]);
        *reinterpret_cast<uint4*>(dst) = h.u;
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
      return;
    }
    const uint64_t row = slot * (uint64_t)n_heads_kv + (uint64_t)kvh;
    if (kv_dtype == 1) {
      // f16 cache: the row is already the staged dtype, 16-byte aligned, so
      // the tile copy is one cp.async straight from the cache.
      const __half* p = static_cast<const __half*>(cache) +
                        row * (uint64_t)HEAD_DIM + (uint64_t)dd;
      boom_cp_async_16(dst, p);
    } else if (kv_dtype == 2) {
      const int8_t* p = static_cast<const int8_t*>(cache) +
                        row * (uint64_t)(HEAD_DIM + 4);
      const float s = *reinterpret_cast<const float*>(p + HEAD_DIM);
      boom_half8 h;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        h.h[i] = __float2half_rn(float(p[dd + i]) * s);
      *reinterpret_cast<uint4*>(dst) = h.u;
    } else {
      const float* p = static_cast<const float*>(cache) +
                       row * (uint64_t)HEAD_DIM + (uint64_t)dd;
      boom_half8 h;
#pragma unroll
      for (int i = 0; i < 8; ++i) h.h[i] = __float2half_rn(p[i]);
      *reinterpret_cast<uint4*>(dst) = h.u;
    }
  };

  // Stage one key tile: K and V both as [key][dim] with padded rows (V is read
  // transposed with ldmatrix.trans).
  auto stage = [&](int buf, uint64_t rel0) {
    __half* kd = kbuf + buf * (BC * KS);
    __half* vd = vbuf + buf * (BC * KS);
    // One ring slot for the tile's first key, then a conditional subtract per
    // key: the keys are consecutive, so the 64-bit modulo runs once per tile
    // instead of once per chunk (K and V share the answer). With fewer slots
    // than a tile there can be more than one wrap, so that case keeps the
    // modulo; a tile wholly in the current chunk reads no slot at all.
    const uint64_t abs0 = base + rel0;
    const bool tile_has_cache = abs0 < start;
    const bool slots_span_tile = n_slots >= (uint64_t)BC;
    const uint64_t slot0 =
        (tile_has_cache && slots_span_tile) ? abs0 % n_slots : 0;
    for (int i = threadIdx.x; i < BC * HEAD_DIM / 8; i += WARPS * 32) {
      const int e = i * 8;
      const int key = e / HEAD_DIM;
      const int dd = e - key * HEAD_DIM;
      const uint64_t abs = abs0 + (uint64_t)key;
      uint64_t slot = 0;
      if (tile_has_cache) {
        if (slots_span_tile) {
          slot = slot0 + (uint64_t)key;
          if (slot >= n_slots) slot -= n_slots;
        } else {
          slot = abs % n_slots;
        }
      }
      const int dst = key * KS + dd;
      stage8(kd + dst, k_cache, k_batch, abs, slot, dd);
      stage8(vd + dst, v_cache, v_batch, abs, slot, dd);
    }
  };

  using ACC_T = boom_cond_t<F16ACC, uint32_t, float>;
  constexpr int ACC_N = F16ACC ? 2 : 4;
  ACC_T o[NT][ACC_N] = {};
  float m[2] = {-1e30f, -1e30f};
  float l[2] = {0.0f, 0.0f};

  // One key tile: QK^T, mask + online softmax, P in registers, PV. `s` holds
  // the S tile and is overwritten by P in place after the row max is folded.
  const float c = scale * 1.4426950408889634f;  // scale * log2(e)
  auto compute = [&](const __half* kt, const __half* vt, uint64_t j0) {
    float s[SN][4];
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      s[sn][0] = 0.f;
      s[sn][1] = 0.f;
      s[sn][2] = 0.f;
      s[sn][3] = 0.f;
    }
    // a) S = Q K^T. Two n8 key subtiles per ldmatrix.x4; the k-step loop is
    //    inside the subtile-pair loop, which fixes the accumulation order.
#pragma unroll
    for (int sp = 0; sp < SN; sp += 2) {
#pragma unroll
      for (int j = 0; j < KSTEPS; ++j) {
        uint32_t r[4];
        boom_fa2_ldsm_x4(r, kt + (sp * 8 + (lane / 16) * 8 + lane % 8) * KS +
                                j * 16 + ((lane / 8) % 2) * 8);
        const uint32_t b0[2] = {r[0], r[1]};
        const uint32_t b1[2] = {r[2], r[3]};
        boom_mma_f32(s[sp], qreg[j], b0);
        boom_mma_f32(s[sp + 1], qreg[j], b1);
      }
    }

    // b) scale and mask (causal, window, past the last key)
    const bool whole_tile_open =
        window == 0 && j0 + (uint64_t)(BC - 1) <= p0 && j0 + (uint64_t)(BC - 1) <= key_end;
    if (whole_tile_open) {
#pragma unroll
      for (int sn = 0; sn < SN; ++sn) {
        s[sn][0] *= c;
        s[sn][1] *= c;
        s[sn][2] *= c;
        s[sn][3] *= c;
      }
    } else {
#pragma unroll
      for (int sn = 0; sn < SN; ++sn) {
        const uint64_t k0 = j0 + (uint64_t)(sn * 8 + t * 2);
        const uint64_t k1 = k0 + 1;
        s[sn][0] = (k0 > p0 || k0 < low0 || k0 > key_end) ? -1e30f : s[sn][0] * c;
        s[sn][1] = (k1 > p0 || k1 < low0 || k1 > key_end) ? -1e30f : s[sn][1] * c;
        s[sn][2] = (k0 > p1 || k0 < low1 || k0 > key_end) ? -1e30f : s[sn][2] * c;
        s[sn][3] = (k1 > p1 || k1 < low1 || k1 > key_end) ? -1e30f : s[sn][3] * c;
      }
    }

    // c) online softmax (one max/sum pair per row)
    float mx0 = s[0][0], mx1 = s[0][2];
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      mx0 = fmaxf(mx0, fmaxf(s[sn][0], s[sn][1]));
      mx1 = fmaxf(mx1, fmaxf(s[sn][2], s[sn][3]));
    }
    mx0 = boom_rmax4(mx0);
    mx1 = boom_rmax4(mx1);
    const float m_new0 = fmaxf(m[0], mx0);
    const float m_new1 = fmaxf(m[1], mx1);
    const float rs0 = exp2f(m[0] - m_new0);
    const float rs1 = exp2f(m[1] - m_new1);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      const float a0 = (s[sn][0] > -1e29f) ? exp2f(s[sn][0] - m_new0) : 0.0f;
      const float a1 = (s[sn][1] > -1e29f) ? exp2f(s[sn][1] - m_new0) : 0.0f;
      const float b0 = (s[sn][2] > -1e29f) ? exp2f(s[sn][2] - m_new1) : 0.0f;
      const float b1 = (s[sn][3] > -1e29f) ? exp2f(s[sn][3] - m_new1) : 0.0f;
      s[sn][0] = a0;
      s[sn][1] = a1;
      s[sn][2] = b0;
      s[sn][3] = b1;
      sum0 += a0;
      sum0 += a1;
      sum1 += b0;
      sum1 += b1;
    }
    l[0] = l[0] * rs0 + boom_rsum4(sum0);
    l[1] = l[1] * rs1 + boom_rsum4(sum1);
    m[0] = m_new0;
    m[1] = m_new1;

    // O rows scaled by the rescale factor (f16 accumulate: two halves per row).
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if constexpr (F16ACC) {
        const __half2 h0 = __float2half2_rn(rs0);
        const __half2 h1 = __float2half2_rn(rs1);
        o[i][0] = boom_as_u32(__hmul2(boom_as_h2(o[i][0]), h0));
        o[i][1] = boom_as_u32(__hmul2(boom_as_h2(o[i][1]), h1));
      } else {
        o[i][0] *= rs0;
        o[i][1] *= rs0;
        o[i][2] *= rs1;
        o[i][3] *= rs1;
      }
    }

    // d) P to A fragments in registers, then e) O += P V.
#pragma unroll
    for (int kk = 0; kk < BC / 16; ++kk) {
      uint32_t a[4];
      a[0] = boom_fa2_pack2(s[2 * kk][0], s[2 * kk][1]);
      a[1] = boom_fa2_pack2(s[2 * kk][2], s[2 * kk][3]);
      a[2] = boom_fa2_pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      a[3] = boom_fa2_pack2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int i = 0; i < NT; i += 2) {
        uint32_t r[4];
        // V is staged [key][dim]; the transposed load gives the same [dim][key]
        // blocks the previous transposed workspace held.
        boom_fa2_ldsm_x4_trans(
            r, vt + (kk * 16 + ((lane / 8) % 2) * 8 + lane % 8) * KS +
                   i * 8 + (lane / 16) * 8);
        const uint32_t b0[2] = {r[0], r[1]};
        const uint32_t b1[2] = {r[2], r[3]};
        if constexpr (F16ACC) {
          boom_mma_f16(o[i], a, b0);
          boom_mma_f16(o[i + 1], a, b1);
        } else {
          boom_mma_f32(o[i], a, b0);
          boom_mma_f32(o[i + 1], a, b1);
        }
      }
    }
  };

  const int n_tiles = (int)((key_last - j0_start) / (uint64_t)BC) + 1;
  uint64_t j0 = j0_start;
  int buf = 0;
  stage(0, j0_start - base);
  boom_cp_commit();
  for (int tile = 0; tile < n_tiles; ++tile) {
    if (tile + 1 < n_tiles) {
      stage(buf ^ 1, j0 + (uint64_t)BC - base);
      boom_cp_commit();
      boom_cp_wait<1>();
    } else {
      boom_cp_wait<0>();
    }
    __syncthreads();  // staged tile visible to every warp
    // Tile past the warp's last row: fully masked for all 16 rows the warp
    // owns, so it would leave every row's state unchanged. The guard must be
    // warp-uniform, not row-uniform: compute() ends in warp-wide shuffles, so
    // every lane of the warp has to enter it (a partially entering warp waits
    // on lanes that never arrive). A row whose own last key is below j0
    // computes a fully masked tile; that is bit-identical to skipping it.
    if (j0 <= start + (uint64_t)(qr + 15))
      compute(kbuf + buf * (BC * KS), vbuf + buf * (BC * KS), j0);
    __syncthreads();  // the next tile may overwrite this buffer
    buf ^= 1;
    j0 += (uint64_t)BC;
  }

  const float inv0 = 1.0f / l[0];
  const float inv1 = 1.0f / l[1];
  const size_t row_stride = (size_t)n_heads_q * HEAD_DIM;
  const int dd0 = t * 2;
  float* out0 = out + (size_t)iq0 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  float* out1 = out + (size_t)iq1 * row_stride + (size_t)hq * HEAD_DIM + dd0;
  const bool w0 = iq0 < n;
  const bool w1 = iq1 < n;
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    if constexpr (F16ACC) {
      const float2 f0 = __half22float2(boom_as_h2(o[i][0]));
      const float2 f1 = __half22float2(boom_as_h2(o[i][1]));
      if (w0) {
        out0[i * 8] = f0.x * inv0;
        out0[i * 8 + 1] = f0.y * inv0;
      }
      if (w1) {
        out1[i * 8] = f1.x * inv1;
        out1[i * 8 + 1] = f1.y * inv1;
      }
    } else {
      if (w0) {
        out0[i * 8] = o[i][0] * inv0;
        out0[i * 8 + 1] = o[i][1] * inv0;
      }
      if (w1) {
        out1[i * 8] = o[i][2] * inv1;
        out1[i * 8 + 1] = o[i][3] * inv1;
      }
    }
  }
}


// Non-causal full attention (head_dim 128, GQA 1) on the mma.m16n8k16 tensor
// core. SPLIT=true is the two-term f16 refinement: each f32 input x is staged
// as x_hi = half(x) and x_lo = half(x - float(x_hi)); the dot products evaluate
// hi*hi + hi*lo + lo*hi and the probability/update product does the same,
// keeping the result within a few ulps of the f32 reference at 3 MMAs per tile
// per operand. SPLIT=false stages only the f16 plane (half the workspace and
// shared memory) and issues one MMA per QK/PV tile while keeping fp32 online
// softmax and fp32 output accumulation. Layouts and determinism are the same
// as the plain path: f32 [batch, rows, heads, dim] in, f32 out, fixed
// reduction order, no atomics.
template <bool SPLIT>
__global__ void __launch_bounds__(256) boom_fattn_full_cast_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, __half* __restrict__ q16,
    __half* __restrict__ k16, __half* __restrict__ v16, long long q_rows,
    long long kv_rows, int src_heads, int chunk_heads, int head_begin,
    int head_dim, int batch) {
  const int vec = head_dim / 8;
  const long long q_plane =
      (long long)batch * chunk_heads * q_rows * (long long)head_dim;
  const long long kv_plane =
      (long long)batch * chunk_heads * kv_rows * (long long)head_dim;
  const long long q_chunks = q_plane / 8;
  const long long kv_chunks = kv_plane / 8;
  const long long total = q_chunks + 2 * kv_chunks;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (long long)gridDim.x * blockDim.x) {
    const float* src;
    __half* dst;
    long long rows;
    long long plane;
    long long c;
    if (idx < q_chunks) {
      src = q;
      dst = q16;
      rows = q_rows;
      plane = q_plane;
      c = idx;
    } else if (idx < q_chunks + kv_chunks) {
      src = k;
      dst = k16;
      rows = kv_rows;
      plane = kv_plane;
      c = idx - q_chunks;
    } else {
      src = v;
      dst = v16;
      rows = kv_rows;
      plane = kv_plane;
      c = idx - q_chunks - kv_chunks;
    }
    const int d = (int)(c % vec) * 8;
    const long long i = c / vec;  // ((b * chunk_heads + h) * rows + row)
    const long long row = i % rows;
    const long long bh = i / rows;
    const int h_chunk = (int)(bh % chunk_heads);
    const int h = head_begin + h_chunk;
    const int b = (int)(bh / chunk_heads);
    const size_t soff =
        (((size_t)b * (size_t)rows + (size_t)row) * (size_t)src_heads +
         (size_t)h) *
            (size_t)head_dim +
        (size_t)d;
    const size_t doff =
        ((size_t)bh * (size_t)rows + (size_t)row) * (size_t)head_dim +
        (size_t)d;
    const float4* sp = reinterpret_cast<const float4*>(src + soff);
    const float4 a = sp[0];
    const float4 bb = sp[1];
    const __half2 h0 = __floats2half2_rn(a.x, a.y);
    const __half2 h1 = __floats2half2_rn(a.z, a.w);
    const __half2 h2 = __floats2half2_rn(bb.x, bb.y);
    const __half2 h3 = __floats2half2_rn(bb.z, bb.w);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(dst + doff) = out;
    if constexpr (SPLIT) {
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2);
      const float2 f3 = __half22float2(h3);
      const __half2 l0 = __floats2half2_rn(a.x - f0.x, a.y - f0.y);
      const __half2 l1 = __floats2half2_rn(a.z - f1.x, a.w - f1.y);
      const __half2 l2 = __floats2half2_rn(bb.x - f2.x, bb.y - f2.y);
      const __half2 l3 = __floats2half2_rn(bb.z - f3.x, bb.w - f3.y);
      uint4 lo;
      lo.x = *reinterpret_cast<const uint32_t*>(&l0);
      lo.y = *reinterpret_cast<const uint32_t*>(&l1);
      lo.z = *reinterpret_cast<const uint32_t*>(&l2);
      lo.w = *reinterpret_cast<const uint32_t*>(&l3);
      *reinterpret_cast<uint4*>(dst + plane + (long long)doff) = lo;
    }
  }
}

template <int HEAD_DIM, int BR, int BC, int MINB, bool SPLIT>
__global__ void __launch_bounds__((BR / 16) * 32, MINB)
boom_fattn_full_attn_kernel(const __half* __restrict__ q16,
                            const __half* __restrict__ k16,
                            const __half* __restrict__ v16, long long q_rows,
                            long long kv_rows, int chunk_heads, float scale,
                            float* __restrict__ out, int out_heads) {
  constexpr int WARPS = BR / 16;
  constexpr int KS = HEAD_DIM + 8;
  constexpr int NT = HEAD_DIM / 8;
  constexpr int KSTEPS = HEAD_DIM / 16;
  constexpr int SN = BC / 8;
  static_assert(HEAD_DIM % 16 == 0, "head dim is a whole number of k16 steps");
  static_assert(BC % 16 == 0, "key tile is a whole number of k16 steps");
  static_assert(BR % 16 == 0, "query tile is a whole number of 16-row units");

  extern __shared__ __half smem[];
  constexpr int SLOT = 2 * BC * KS;
  __half* kbuf_hi = smem;
  __half* vbuf_hi = SPLIT ? smem + 2 * SLOT : smem + SLOT;
  __half* kbuf_lo = SPLIT ? kbuf_hi + SLOT : nullptr;
  __half* vbuf_lo = SPLIT ? vbuf_hi + SLOT : nullptr;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const long long qr = (long long)blockIdx.x * BR + warp * 16;
  const long long iq0 = qr + g;
  const long long iq1 = qr + g + 8;
  const bool v0 = iq0 < q_rows;
  const bool v1 = iq1 < q_rows;

  const size_t q_plane =
      (size_t)gridDim.z * (size_t)chunk_heads * (size_t)q_rows *
      (size_t)HEAD_DIM;
  const size_t kv_plane =
      (size_t)gridDim.z * (size_t)chunk_heads * (size_t)kv_rows *
      (size_t)HEAD_DIM;
  const size_t qoff =
      (((size_t)b * (size_t)chunk_heads + (size_t)h) * (size_t)q_rows) *
      (size_t)HEAD_DIM;
  const size_t kvoff =
      (((size_t)b * (size_t)chunk_heads + (size_t)h) * (size_t)kv_rows) *
      (size_t)HEAD_DIM;
  const __half* qh = q16 + qoff;
  const __half* ql = SPLIT ? q16 + q_plane + qoff : q16;
  const __half* kh = k16 + kvoff;
  const __half* kl = SPLIT ? k16 + kv_plane + kvoff : k16;
  const __half* vh = v16 + kvoff;
  const __half* vl = SPLIT ? v16 + kv_plane + kvoff : v16;

  uint32_t qreg[KSTEPS][4];
  uint32_t qreg_lo[KSTEPS][4];
#pragma unroll
  for (int j = 0; j < KSTEPS; ++j) {
    const int k0 = j * 16;
    const __half* p0 = v0 ? qh + (size_t)iq0 * (size_t)HEAD_DIM + k0 : qh;
    const __half* p1 = v1 ? qh + (size_t)iq1 * (size_t)HEAD_DIM + k0 : qh;
    qreg[j][0] = v0 ? *reinterpret_cast<const uint32_t*>(p0 + t * 2) : 0u;
    qreg[j][1] = v1 ? *reinterpret_cast<const uint32_t*>(p1 + t * 2) : 0u;
    qreg[j][2] =
        v0 ? *reinterpret_cast<const uint32_t*>(p0 + t * 2 + 8) : 0u;
    qreg[j][3] =
        v1 ? *reinterpret_cast<const uint32_t*>(p1 + t * 2 + 8) : 0u;
    if constexpr (SPLIT) {
      const __half* l0 = v0 ? ql + (size_t)iq0 * (size_t)HEAD_DIM + k0 : ql;
      const __half* l1 = v1 ? ql + (size_t)iq1 * (size_t)HEAD_DIM + k0 : ql;
      qreg_lo[j][0] = v0 ? *reinterpret_cast<const uint32_t*>(l0 + t * 2) : 0u;
      qreg_lo[j][1] = v1 ? *reinterpret_cast<const uint32_t*>(l1 + t * 2) : 0u;
      qreg_lo[j][2] =
          v0 ? *reinterpret_cast<const uint32_t*>(l0 + t * 2 + 8) : 0u;
      qreg_lo[j][3] =
          v1 ? *reinterpret_cast<const uint32_t*>(l1 + t * 2 + 8) : 0u;
    }
  }

  auto stage = [&](int buf, long long j0) {
    __half* kdh = kbuf_hi + buf * (BC * KS);
    __half* vdh = vbuf_hi + buf * (BC * KS);
    for (int i = threadIdx.x; i < BC * HEAD_DIM / 8; i += WARPS * 32) {
      const int e = i * 8;
      const int key = e / HEAD_DIM;
      const int dd = e - key * HEAD_DIM;
      const long long abs = j0 + (long long)key;
      const int dst = key * KS + dd;
      if (abs < kv_rows) {
        const size_t off = (size_t)abs * (size_t)HEAD_DIM + (size_t)dd;
        boom_cp_async_16(kdh + dst, kh + off);
        boom_cp_async_16(vdh + dst, vh + off);
      } else {
        *reinterpret_cast<uint4*>(kdh + dst) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vdh + dst) = make_uint4(0, 0, 0, 0);
      }
      if constexpr (SPLIT) {
        __half* kdl = kbuf_lo + buf * (BC * KS);
        __half* vdl = vbuf_lo + buf * (BC * KS);
        if (abs < kv_rows) {
          const size_t off = (size_t)abs * (size_t)HEAD_DIM + (size_t)dd;
          boom_cp_async_16(kdl + dst, kl + off);
          boom_cp_async_16(vdl + dst, vl + off);
        } else {
          *reinterpret_cast<uint4*>(kdl + dst) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(vdl + dst) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

  float o[NT][4] = {};
  float m[2] = {-1e30f, -1e30f};
  float l[2] = {0.0f, 0.0f};
  const float c = scale * 1.4426950408889634f;  // scale * log2(e)

  auto split_pack2 = [](float x, float y, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x, y);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(x - f.x, y - f.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
  };

  auto compute = [&](const __half* kt_hi, const __half* kt_lo,
                     const __half* vt_hi, const __half* vt_lo, long long j0) {
    float s[SN][4];
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      s[sn][0] = 0.f;
      s[sn][1] = 0.f;
      s[sn][2] = 0.f;
      s[sn][3] = 0.f;
    }
#pragma unroll
    for (int sp = 0; sp < SN; sp += 2) {
#pragma unroll
      for (int j = 0; j < KSTEPS; ++j) {
        uint32_t rh[4];
        const int krow = sp * 8 + (lane / 16) * 8 + lane % 8;
        const int kcol = j * 16 + ((lane / 8) % 2) * 8;
        boom_fa2_ldsm_x4(rh, kt_hi + krow * KS + kcol);
        const uint32_t b0h[2] = {rh[0], rh[1]};
        const uint32_t b1h[2] = {rh[2], rh[3]};
        if constexpr (SPLIT) {
          uint32_t rl[4];
          boom_fa2_ldsm_x4(rl, kt_lo + krow * KS + kcol);
          const uint32_t b0l[2] = {rl[0], rl[1]};
          const uint32_t b1l[2] = {rl[2], rl[3]};
          boom_mma_f32(s[sp], qreg[j], b0h);
          boom_mma_f32(s[sp], qreg[j], b0l);
          boom_mma_f32(s[sp], qreg_lo[j], b0h);
          boom_mma_f32(s[sp + 1], qreg[j], b1h);
          boom_mma_f32(s[sp + 1], qreg[j], b1l);
          boom_mma_f32(s[sp + 1], qreg_lo[j], b1h);
        } else {
          boom_mma_f32(s[sp], qreg[j], b0h);
          boom_mma_f32(s[sp + 1], qreg[j], b1h);
        }
      }
    }
    if (j0 + (long long)BC <= kv_rows) {
#pragma unroll
      for (int sn = 0; sn < SN; ++sn) {
        s[sn][0] *= c;
        s[sn][1] *= c;
        s[sn][2] *= c;
        s[sn][3] *= c;
      }
    } else {
#pragma unroll
      for (int sn = 0; sn < SN; ++sn) {
        const long long k0 = j0 + (long long)(sn * 8 + t * 2);
        const long long k1 = k0 + 1;
        s[sn][0] = (k0 < kv_rows) ? s[sn][0] * c : -1e30f;
        s[sn][1] = (k1 < kv_rows) ? s[sn][1] * c : -1e30f;
        s[sn][2] = (k0 < kv_rows) ? s[sn][2] * c : -1e30f;
        s[sn][3] = (k1 < kv_rows) ? s[sn][3] * c : -1e30f;
      }
    }

    float mx0 = s[0][0], mx1 = s[0][2];
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      mx0 = fmaxf(mx0, fmaxf(s[sn][0], s[sn][1]));
      mx1 = fmaxf(mx1, fmaxf(s[sn][2], s[sn][3]));
    }
    mx0 = boom_rmax4(mx0);
    mx1 = boom_rmax4(mx1);
    const float m_new0 = fmaxf(m[0], mx0);
    const float m_new1 = fmaxf(m[1], mx1);
    const float rs0 = exp2f(m[0] - m_new0);
    const float rs1 = exp2f(m[1] - m_new1);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int sn = 0; sn < SN; ++sn) {
      const float a0 = (s[sn][0] > -1e29f) ? exp2f(s[sn][0] - m_new0) : 0.0f;
      const float a1 = (s[sn][1] > -1e29f) ? exp2f(s[sn][1] - m_new0) : 0.0f;
      const float b0 = (s[sn][2] > -1e29f) ? exp2f(s[sn][2] - m_new1) : 0.0f;
      const float b1 = (s[sn][3] > -1e29f) ? exp2f(s[sn][3] - m_new1) : 0.0f;
      s[sn][0] = a0;
      s[sn][1] = a1;
      s[sn][2] = b0;
      s[sn][3] = b1;
      sum0 += a0;
      sum0 += a1;
      sum1 += b0;
      sum1 += b1;
    }
    l[0] = l[0] * rs0 + boom_rsum4(sum0);
    l[1] = l[1] * rs1 + boom_rsum4(sum1);
    m[0] = m_new0;
    m[1] = m_new1;

#pragma unroll
    for (int i = 0; i < NT; ++i) {
      o[i][0] *= rs0;
      o[i][1] *= rs0;
      o[i][2] *= rs1;
      o[i][3] *= rs1;
    }

#pragma unroll
    for (int kk = 0; kk < BC / 16; ++kk) {
      uint32_t ah[4], al[4];
      if constexpr (SPLIT) {
        split_pack2(s[2 * kk][0], s[2 * kk][1], ah[0], al[0]);
        split_pack2(s[2 * kk][2], s[2 * kk][3], ah[1], al[1]);
        split_pack2(s[2 * kk + 1][0], s[2 * kk + 1][1], ah[2], al[2]);
        split_pack2(s[2 * kk + 1][2], s[2 * kk + 1][3], ah[3], al[3]);
      } else {
        const __half2 h0 = __floats2half2_rn(s[2 * kk][0], s[2 * kk][1]);
        const __half2 h1 = __floats2half2_rn(s[2 * kk][2], s[2 * kk][3]);
        const __half2 h2 =
            __floats2half2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        const __half2 h3 =
            __floats2half2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        ah[0] = *reinterpret_cast<const uint32_t*>(&h0);
        ah[1] = *reinterpret_cast<const uint32_t*>(&h1);
        ah[2] = *reinterpret_cast<const uint32_t*>(&h2);
        ah[3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
#pragma unroll
      for (int i = 0; i < NT; i += 2) {
        uint32_t rh[4];
        const int vrow = kk * 16 + ((lane / 8) % 2) * 8 + lane % 8;
        const int vcol = i * 8 + (lane / 16) * 8;
        boom_fa2_ldsm_x4_trans(rh, vt_hi + vrow * KS + vcol);
        const uint32_t b0h[2] = {rh[0], rh[1]};
        const uint32_t b1h[2] = {rh[2], rh[3]};
        if constexpr (SPLIT) {
          uint32_t rl[4];
          boom_fa2_ldsm_x4_trans(rl, vt_lo + vrow * KS + vcol);
          const uint32_t b0l[2] = {rl[0], rl[1]};
          const uint32_t b1l[2] = {rl[2], rl[3]};
          boom_mma_f32(o[i], ah, b0h);
          boom_mma_f32(o[i], ah, b0l);
          boom_mma_f32(o[i], al, b0h);
          boom_mma_f32(o[i + 1], ah, b1h);
          boom_mma_f32(o[i + 1], ah, b1l);
          boom_mma_f32(o[i + 1], al, b1h);
        } else {
          boom_mma_f32(o[i], ah, b0h);
          boom_mma_f32(o[i + 1], ah, b1h);
        }
      }
    }
  };

  const long long n_tiles = (kv_rows + BC - 1) / BC;
  long long j0 = 0;
  int buf = 0;
  stage(0, 0);
  boom_cp_commit();
  for (long long tile = 0; tile < n_tiles; ++tile) {
    if (tile + 1 < n_tiles) {
      stage(buf ^ 1, j0 + BC);
      boom_cp_commit();
      boom_cp_wait<1>();
    } else {
      boom_cp_wait<0>();
    }
    __syncthreads();
    compute(kbuf_hi + buf * (BC * KS), kbuf_lo + buf * (BC * KS),
            vbuf_hi + buf * (BC * KS), vbuf_lo + buf * (BC * KS), j0);
    __syncthreads();
    buf ^= 1;
    j0 += BC;
  }

  const float inv0 = 1.0f / l[0];
  const float inv1 = 1.0f / l[1];
  const size_t row_stride = (size_t)out_heads * HEAD_DIM;
  const int dd0 = t * 2;
  if (v0) {
    float* out0 = out +
                  (((size_t)b * (size_t)q_rows + (size_t)iq0) * row_stride) +
                  (size_t)h * HEAD_DIM + dd0;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      out0[i * 8] = o[i][0] * inv0;
      out0[i * 8 + 1] = o[i][1] * inv0;
    }
  }
  if (v1) {
    float* out1 = out +
                  (((size_t)b * (size_t)q_rows + (size_t)iq1) * row_stride) +
                  (size_t)h * HEAD_DIM + dd0;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      out1[i * 8] = o[i][2] * inv1;
      out1[i * 8 + 1] = o[i][3] * inv1;
    }
  }
}


}  // namespace
}  // namespace sonicboom::nn::cuda
