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

// TF32 tensor-core GEMM for the device training graph.
//
// C[M,N] = alpha * a * b + beta * bias
//
// where a is A[M,K] or transpose(A[K,M]) and b is transpose(B[N,K]) or
// B[K,N], selected by the TA/TB template flags. The traced training graph
// produces the three shapes that occur:
//
//   NT  A[M,K] row-major, B[N,K] row-major   (a `gemm` with :transB 1)
//   NN  A[M,K] row-major, B[K,N] row-major   (the forward `matmul`)
//   TN  A[K,M] row-major, B[N,K] row-major   (an adjoint dX = dY @ W)
//
// and TT (both operands transposed) as well, which the transpose folds can
// produce from an adjoint. Both operands are staged in one canonical
// orientation per stage — M-major for A, N-major for B — so the mma fragment
// mapping is a function of the tile and the lane alone; a transposed operand
// is staged K-major with the same 16-byte copy groups.
//
// Determinism (the rules are stated in full in device_graph_kernels.cu):
//
//   R1  Each C element is owned by one thread's accumulator; no atomics and
//       no split-K.
//   R2  The staging layout and the fragment mapping are a function of the
//       block tile and the lane, never of M, N or the k extent.
//   R3  K is consumed strictly ascending from k=0 in fixed steps of 8
//       (m16n8k8); the tile's BK only groups those steps.
//   R4  Out-of-range rows/columns of a tile are zero-filled in shared memory;
//       the epilogue tests the global bounds again before storing.
//   R5  Nothing here is selected by a vendor heuristic.
//
// Data path: cp.async 16-byte global->shared copies, two stages (double
// buffer), a 32-float shared stride with an XOR swizzle that keeps both the
// 16-byte copy groups aligned and the fragment loads bank-conflict free.
//
// Numerics: operands are rounded to TF32 (cvt.rna.tf32.f32, 10-bit mantissa)
// and accumulated in FP32, the same contract as the hardware TF32 mode. The
// caller chooses this kernel only in the default fidelity profile;
// SONICBOOM_FIDELITY=strict keeps plain FP32.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "det_reduce.cuh"

namespace sonicboom::training::detail::tf32 {

// BK is fixed: the XOR swizzle below maps a 4-float copy group to another
// 16-byte-aligned group inside a 32-float row.
constexpr int kBK = 32;

__device__ __forceinline__ void cp_async16(void* dst, const void* src,
                                           int bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
               "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ std::uint32_t to_tf32(float x) {
  std::uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_m16n8k8(float& c0, float& c1, float& c2,
                                            float& c3, std::uint32_t a0,
                                            std::uint32_t a1,
                                            std::uint32_t a2,
                                            std::uint32_t a3,
                                            std::uint32_t b0,
                                            std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Offset of shared element (row, col) in a BK-wide staged tile. The 4-float
// group at col & ~3 is XORed with row & 7, so a group stays contiguous and
// 16-byte aligned while the eight lanes that read the same column land on
// different banks.
__device__ __forceinline__ int tile_off(int row, int col) {
  return row * kBK + (col ^ ((row & 7) << 2));
}

// Offset of shared element (krow, col) in a K-major staged tile W floats
// wide. Same swizzle, masked to the row width (W is 16 or 128, both powers
// of two, so the group stays inside the row).
template <int W>
__device__ __forceinline__ int tile_off_k(int krow, int col) {
  return krow * W + (col ^ (((krow & 7) << 2) & (W - 1)));
}

// WARPS_M = BM / WARP_M, WARPS_N * WARPS_M == 8.
// BF16B stages the B operand (a frozen weight bound in its storage dtype)
// from bfloat16 global memory, widening each value while it is copied into the
// shared tile. The widened value is exactly the float32 the store's conversion
// would produce, so the product is unchanged; only the load path differs
// (plain loads with a convert instead of cp.async).
template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N, bool TA,
          bool TB, bool BF16B>
__global__ __launch_bounds__(256) void gemm_kernel(
    float* __restrict__ c, const float* __restrict__ a,
    const void* __restrict__ b, const float* __restrict__ bias, int m, int k,
    int n, float alpha, float beta, int bias_full) {
  const float* __restrict__ b_f32 =
      BF16B ? nullptr : static_cast<const float*>(b);
  const __nv_bfloat16* __restrict__ b_bf16 =
      BF16B ? static_cast<const __nv_bfloat16*>(b) : nullptr;
  static_assert(BM % WARP_M == 0 && BN == WARPS_N * WARP_N, "warp tile");
  static_assert((BM / WARP_M) * WARPS_N == 8, "eight warps");
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0, "mma shape");
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;

  extern __shared__ float smem[];
  constexpr int kStage = (BM + BN) * kBK;

  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  const auto copy_stage = [&](int stage, int k0) {
    float* as = smem + stage * kStage;
    float* bs = as + BM * kBK;
    if constexpr (!TA) {
      // A: BM rows x BK columns, 4 floats per copy along K.
      for (int idx = threadIdx.x; idx < BM * kBK / 4; idx += 256) {
        const int e = idx * 4;
        const int r = e / kBK;
        const int cc = e % kBK;
        const int gr = row0 + r;
        const int gk = k0 + cc;
        const bool ok = gr < m && gk + 3 < k;
        const float* src = ok ? a + gr * k + gk : a;
        cp_async16(&as[tile_off(r, cc)], src, ok ? 16 : 0);
      }
    } else {
      // A^T: BK rows (K) x BM columns (M), 4 contiguous floats along M.
      constexpr int kPer = BM / 4;
      for (int idx = threadIdx.x; idx < BM * kBK / 4; idx += 256) {
        const int kk = idx / kPer;
        const int r = (idx % kPer) * 4;
        const int gk = k0 + kk;
        const int gr = row0 + r;
        const bool ok = gk < k && gr + 3 < m;
        const float* src = ok ? a + gk * m + gr : a;
        cp_async16(&as[tile_off_k<BM>(kk, r)], src, ok ? 16 : 0);
      }
    }
    if constexpr (TB) {
      // B: BN rows (the N dimension) x BK columns, 4 values per copy along K.
      for (int idx = threadIdx.x; idx < BN * kBK / 4; idx += 256) {
        const int e = idx * 4;
        const int r = e / kBK;
        const int cc = e % kBK;
        const int gn = col0 + r;
        const int gk = k0 + cc;
        const bool ok = gn < n && gk + 3 < k;
        float* dst = &bs[tile_off(r, cc)];
        if constexpr (BF16B) {
          const __nv_bfloat16* src = ok ? b_bf16 + gn * k + gk : b_bf16;
          float4 v = ok ? make_float4(__bfloat162float(src[0]),
                                      __bfloat162float(src[1]),
                                      __bfloat162float(src[2]),
                                      __bfloat162float(src[3]))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(dst) = v;
        } else {
          const float* src = ok ? b_f32 + gn * k + gk : b_f32;
          cp_async16(dst, src, ok ? 16 : 0);
        }
      }
    } else {
      // B: BK rows (K) x BN columns (N), 4 contiguous values along N.
      constexpr int kPer = BN / 4;
      for (int idx = threadIdx.x; idx < BN * kBK / 4; idx += 256) {
        const int kk = idx / kPer;
        const int c = (idx % kPer) * 4;
        const int gk = k0 + kk;
        const int gn = col0 + c;
        const bool ok = gk < k && gn + 3 < n;
        float* dst = &bs[tile_off_k<BN>(kk, c)];
        if constexpr (BF16B) {
          const __nv_bfloat16* src = ok ? b_bf16 + gk * n + gn : b_bf16;
          float4 v = ok ? make_float4(__bfloat162float(src[0]),
                                      __bfloat162float(src[1]),
                                      __bfloat162float(src[2]),
                                      __bfloat162float(src[3]))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(dst) = v;
        } else {
          const float* src = ok ? b_f32 + gk * n + gn : b_f32;
          cp_async16(dst, src, ok ? 16 : 0);
        }
      }
    }
  };

  copy_stage(0, 0);
  cp_commit();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;  // 0..7: row within the m16 / column within n8
  const int tig = lane & 3;   // 0..3: column within k8
  const int wm = (warp / WARPS_N) * WARP_M;
  const int wn = (warp % WARPS_N) * WARP_N;

  float acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

  int stage = 0;
  det_mma_k_ascending<kBK>(k, [&](std::int64_t k0_64) {
    const int k0 = static_cast<int>(k0_64);
    const int next = k0 + kBK;
    if (next < k) copy_stage(stage ^ 1, next);
    cp_commit();
    cp_wait<1>();  // the stage being computed is complete
    __syncthreads();

    const float* as = smem + stage * kStage;
    const float* bs = as + BM * kBK;
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 8) {
      std::uint32_t af[MI][4];
      std::uint32_t bf[NJ][2];
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int r = wm + i * 16 + gid;
        if constexpr (!TA) {
          af[i][0] = to_tf32(as[tile_off(r, kk + tig)]);
          af[i][1] = to_tf32(as[tile_off(r + 8, kk + tig)]);
          af[i][2] = to_tf32(as[tile_off(r, kk + tig + 4)]);
          af[i][3] = to_tf32(as[tile_off(r + 8, kk + tig + 4)]);
        } else {
          af[i][0] = to_tf32(as[tile_off_k<BM>(kk + tig, r)]);
          af[i][1] = to_tf32(as[tile_off_k<BM>(kk + tig, r + 8)]);
          af[i][2] = to_tf32(as[tile_off_k<BM>(kk + tig + 4, r)]);
          af[i][3] = to_tf32(as[tile_off_k<BM>(kk + tig + 4, r + 8)]);
        }
      }
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r = wn + j * 8 + gid;
        if constexpr (TB) {
          bf[j][0] = to_tf32(bs[tile_off(r, kk + tig)]);
          bf[j][1] = to_tf32(bs[tile_off(r, kk + tig + 4)]);
        } else {
          bf[j][0] = to_tf32(bs[tile_off_k<BN>(kk + tig, r)]);
          bf[j][1] = to_tf32(bs[tile_off_k<BN>(kk + tig + 4, r)]);
        }
      }
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
          mma_m16n8k8(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                      af[i][0], af[i][1], af[i][2], af[i][3], bf[j][0],
                      bf[j][1]);
    }
    __syncthreads();
    stage ^= 1;
  });

#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int r = row0 + wm + i * 16 + gid;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int base = col0 + wn + j * 8 + 2 * tig;
      const int cols[2] = {base, base + 1};
      const int rows[2] = {r, r + 8};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int gr = rows[q >> 1];
        const int gc = cols[q & 1];
        if (gr >= m || gc >= n) continue;
        float v = alpha * acc[i][j][q];
        if (bias != nullptr)
          v += beta * (bias_full != 0 ? bias[gr * n + gc] : bias[gc]);
        c[gr * n + gc] = v;
      }
    }
  }
}

// Sibling NT GEMM: two or three projections of one activation A[M,K] onto
// separate transposed weights Bk[Nk,K] with separate results Ck[M,Nk]. The
// block grid's x axis spans the concatenation of the members' N tiles, so one
// launch covers every member; each member's tiles are the same BM x BN tiles
// the standalone kernel would launch, and K is consumed in the same ascending
// steps of 8 with the same staging, so a member's output is bit-identical to
// its own gemm_kernel launch. Member selection depends only on blockIdx.x and
// the tile counts, never on a heuristic.
template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
__global__ __launch_bounds__(256) void gemm_sibling_kernel(
    float* __restrict__ c0, float* __restrict__ c1, float* __restrict__ c2,
    const float* __restrict__ a, const float* __restrict__ b0,
    const float* __restrict__ b1, const float* __restrict__ b2,
    const float* __restrict__ bias0, const float* __restrict__ bias1,
    const float* __restrict__ bias2, int m, int k, int n0, int n1, int n2,
    float alpha, float beta, int bias_full0, int bias_full1, int bias_full2,
    int tiles0, int tiles01) {
  static_assert(BM % WARP_M == 0 && BN == WARPS_N * WARP_N, "warp tile");
  static_assert((BM / WARP_M) * WARPS_N == 8, "eight warps");
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0, "mma shape");
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  constexpr int kStage = (BM + BN) * kBK;

  float* c;
  const float* b;
  const float* bias;
  int n;
  int bias_full;
  int col_tile = blockIdx.x;
  if (col_tile < tiles0) {
    c = c0;
    b = b0;
    bias = bias0;
    n = n0;
    bias_full = bias_full0;
  } else if (col_tile < tiles01) {
    col_tile -= tiles0;
    c = c1;
    b = b1;
    bias = bias1;
    n = n1;
    bias_full = bias_full1;
  } else {
    col_tile -= tiles01;
    c = c2;
    b = b2;
    bias = bias2;
    n = n2;
    bias_full = bias_full2;
  }

  extern __shared__ float smem[];
  const int row0 = blockIdx.y * BM;
  const int col0 = col_tile * BN;

  const auto copy_stage = [&](int stage, int k0) {
    float* as = smem + stage * kStage;
    float* bs = as + BM * kBK;
    // A: BM rows x BK columns, 4 floats per copy along K.
    for (int idx = threadIdx.x; idx < BM * kBK / 4; idx += 256) {
      const int e = idx * 4;
      const int r = e / kBK;
      const int cc = e % kBK;
      const int gr = row0 + r;
      const int gk = k0 + cc;
      const bool ok = gr < m && gk + 3 < k;
      const float* src = ok ? a + gr * k + gk : a;
      cp_async16(&as[tile_off(r, cc)], src, ok ? 16 : 0);
    }
    // B: BN rows (the N dimension) x BK columns, 4 values per copy along K.
    for (int idx = threadIdx.x; idx < BN * kBK / 4; idx += 256) {
      const int e = idx * 4;
      const int r = e / kBK;
      const int cc = e % kBK;
      const int gn = col0 + r;
      const int gk = k0 + cc;
      const bool ok = gn < n && gk + 3 < k;
      const float* src = ok ? b + gn * k + gk : b;
      cp_async16(&bs[tile_off(r, cc)], src, ok ? 16 : 0);
    }
  };

  copy_stage(0, 0);
  cp_commit();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tig = lane & 3;
  const int wm = (warp / WARPS_N) * WARP_M;
  const int wn = (warp % WARPS_N) * WARP_N;

  float acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

  int stage = 0;
  det_mma_k_ascending<kBK>(k, [&](std::int64_t k0_64) {
    const int k0 = static_cast<int>(k0_64);
    const int next = k0 + kBK;
    if (next < k) copy_stage(stage ^ 1, next);
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    const float* as = smem + stage * kStage;
    const float* bs = as + BM * kBK;
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 8) {
      std::uint32_t af[MI][4];
      std::uint32_t bf[NJ][2];
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int r = wm + i * 16 + gid;
        af[i][0] = to_tf32(as[tile_off(r, kk + tig)]);
        af[i][1] = to_tf32(as[tile_off(r + 8, kk + tig)]);
        af[i][2] = to_tf32(as[tile_off(r, kk + tig + 4)]);
        af[i][3] = to_tf32(as[tile_off(r + 8, kk + tig + 4)]);
      }
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r = wn + j * 8 + gid;
        bf[j][0] = to_tf32(bs[tile_off(r, kk + tig)]);
        bf[j][1] = to_tf32(bs[tile_off(r, kk + tig + 4)]);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
          mma_m16n8k8(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                      af[i][0], af[i][1], af[i][2], af[i][3], bf[j][0],
                      bf[j][1]);
    }
    __syncthreads();
    stage ^= 1;
  });

#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int r = row0 + wm + i * 16 + gid;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int base = col0 + wn + j * 8 + 2 * tig;
      const int cols[2] = {base, base + 1};
      const int rows[2] = {r, r + 8};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int gr = rows[q >> 1];
        const int gc = cols[q & 1];
        if (gr >= m || gc >= n) continue;
        float v = alpha * acc[i][j][q];
        if (bias != nullptr)
          v += beta * (bias_full != 0 ? bias[gr * n + gc] : bias[gc]);
        c[gr * n + gc] = v;
      }
    }
  }
}

// Shared-memory opt-in, once per instantiation. It must not run while a
// stream is capturing, so the graph compiler calls init_default() before the
// first execute; `launch` still configures lazily for standalone callers.
template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N, bool TA,
          bool TB, bool BF16B = false>
inline bool configure() {
  static const bool ok = [] {
    constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
    if (kBytes <= 48 * 1024) return true;
    return cudaFuncSetAttribute(
               gemm_kernel<BM, BN, WARP_M, WARP_N, WARPS_N, TA, TB, BF16B>,
               cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes) ==
           cudaSuccess;
  }();
  return ok;
}

template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
inline bool configure_sibling() {
  static const bool ok = [] {
    constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
    if (kBytes <= 48 * 1024) return true;
    return cudaFuncSetAttribute(
               gemm_sibling_kernel<BM, BN, WARP_M, WARP_N, WARPS_N>,
               cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes) ==
           cudaSuccess;
  }();
  return ok;
}

inline void init_gemm_tiles() {
  (void)configure_sibling<16, 128, 16, 16, 8>();
  (void)configure_sibling<128, 128, 32, 64, 2>();
  (void)configure<16, 128, 16, 16, 8, false, true>();
  (void)configure<128, 128, 32, 64, 2, false, true>();
  (void)configure<16, 128, 16, 16, 8, false, false>();
  (void)configure<128, 128, 32, 64, 2, false, false>();
  (void)configure<16, 128, 16, 16, 8, true, false>();
  (void)configure<128, 128, 32, 64, 2, true, false>();
  (void)configure<16, 128, 16, 16, 8, true, true>();
  (void)configure<128, 128, 32, 64, 2, true, true>();
  // The storage-dtype B forms a folded weight GEMM takes.
  (void)configure<16, 128, 16, 16, 8, false, true, true>();
  (void)configure<128, 128, 32, 64, 2, false, true, true>();
  (void)configure<16, 128, 16, 16, 8, false, false, true>();
  (void)configure<128, 128, 32, 64, 2, false, false, true>();
}

// Launch one shape on `stream`. Both tiles stay under the 48 KiB static
// limit except the 128x128 one, which asks for its 64 KiB. With BF16B, B
// points at bfloat16 storage and is widened into the shared tile.
template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N, bool TA,
          bool TB, bool BF16B = false>
inline bool launch(float* c, const float* a, const void* b, const float* bias,
                   int m, int k, int n, float alpha, float beta,
                   int bias_full, cudaStream_t stream) {
  constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
  if (!configure<BM, BN, WARP_M, WARP_N, WARPS_N, TA, TB, BF16B>())
    return false;
  const dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM);
  gemm_kernel<BM, BN, WARP_M, WARP_N, WARPS_N, TA, TB, BF16B>
      <<<grid, 256, kBytes, stream>>>(c, a, b, bias, m, k, n, alpha, beta,
                                      bias_full);
  return cudaGetLastError() == cudaSuccess;
}

// The two tuned geometries: a full 128x128 tile for sequence-length rows and
// a 16-row tile for the adaLN / time-embedding projections (M = 2), whose
// cost is K*N and which a 128-row tile would launch almost idle.
template <bool TA, bool TB, bool BF16B = false>
inline bool launch_default(float* c, const float* a, const void* b,
                           const float* bias, int m, int k, int n, float alpha,
                           float beta, int bias_full, cudaStream_t stream) {
  if (m <= 16)
    return launch<16, 128, 16, 16, 8, TA, TB, BF16B>(
        c, a, b, bias, m, k, n, alpha, beta, bias_full, stream);
  return launch<128, 128, 32, 64, 2, TA, TB, BF16B>(
      c, a, b, bias, m, k, n, alpha, beta, bias_full, stream);
}

template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
inline bool launch_sibling_nt(float* c0, float* c1, float* c2, const float* a,
                              const float* b0, const float* b1,
                              const float* b2, const float* bias0,
                              const float* bias1, const float* bias2, int m,
                              int k, int n0, int n1, int n2, float alpha,
                              float beta, int bias_full0, int bias_full1,
                              int bias_full2, cudaStream_t stream) {
  constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
  if (!configure_sibling<BM, BN, WARP_M, WARP_N, WARPS_N>()) return false;
  const int tiles0 = (n0 + BN - 1) / BN;
  const int tiles1 = n1 > 0 ? (n1 + BN - 1) / BN : 0;
  const int tiles2 = n2 > 0 ? (n2 + BN - 1) / BN : 0;
  const dim3 grid(tiles0 + tiles1 + tiles2, (m + BM - 1) / BM);
  gemm_sibling_kernel<BM, BN, WARP_M, WARP_N, WARPS_N>
      <<<grid, 256, kBytes, stream>>>(c0, c1, c2, a, b0, b1, b2, bias0, bias1,
                                      bias2, m, k, n0, n1, n2, alpha, beta,
                                      bias_full0, bias_full1, bias_full2,
                                      tiles0, tiles0 + tiles1);
  return cudaGetLastError() == cudaSuccess;
}

inline bool launch_sibling_nt_default(float* c0, float* c1, float* c2,
                                      const float* a, const float* b0,
                                      const float* b1, const float* b2,
                                      const float* bias0, const float* bias1,
                                      const float* bias2, int m, int k, int n0,
                                      int n1, int n2, float alpha, float beta,
                                      int bias_full0, int bias_full1,
                                      int bias_full2, cudaStream_t stream) {
  if (m <= 16)
    return launch_sibling_nt<16, 128, 16, 16, 8>(
        c0, c1, c2, a, b0, b1, b2, bias0, bias1, bias2, m, k, n0, n1, n2,
        alpha, beta, bias_full0, bias_full1, bias_full2, stream);
  return launch_sibling_nt<128, 128, 32, 64, 2>(
      c0, c1, c2, a, b0, b1, b2, bias0, bias1, bias2, m, k, n0, n1, n2, alpha,
      beta, bias_full0, bias_full1, bias_full2, stream);
}

}  // namespace sonicboom::training::detail::tf32
