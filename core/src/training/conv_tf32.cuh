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

// conv1d as an implicit GEMM on TF32 tensor cores.
//
// For one group g the convolution
//
//   out[b, o, l] = sum_c sum_k x[b, g*Cpg + c, l*stride - pad + k*dil]
//                              * w[(g*Opg + o)*Cpg*KW + c*KW + k]
//
// is the GEMM  Cm[M, N] = A[M, K] * B[N, K]^T  with
//
//   M = B*Lout          the (batch, output position) pair
//   N = Opg             the group's output channels
//   K = Cpg*KW          the group's (in-channel, tap) pairs, k fastest
//
// A is never materialised: the staging copy computes the convolution index
// and zero-fills every tap outside the input (padding and the last partial
// K tile). The weight matrix is already [Opg, K] row-major, so B stages as
// contiguous 16-byte copies. One block index sweeps the groups.
//
// The determinism rules R1–R5 of device_graph_kernels.cu apply unchanged:
// one accumulator owner (R1), an M/N-independent lane and staging map (R2),
// K consumed ascending in fixed m16n8k8 steps (R3), every out-of-range tap
// kept as an exact zero (R4), no heuristic kernel selection (R5).

#pragma once

#include "gemm_tf32.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace sonicboom::training::detail::tf32 {

__device__ __forceinline__ void cp_async4(void* dst, const void* src,
                                          int bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s),
               "l"(src), "r"(bytes));
}

template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
__global__ __launch_bounds__(256) void conv1d_kernel(
    float* __restrict__ out, const float* __restrict__ x,
    const float* __restrict__ w, const float* __restrict__ bias, int m_total,
    int lout, int cin, int cout, int lin, int kw, int stride, int padding,
    int dilation, int kg, int cpg, int opg) {
  static_assert(BM % WARP_M == 0 && BN == WARPS_N * WARP_N, "warp tile");
  static_assert((BM / WARP_M) * WARPS_N == 8, "eight warps");
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0, "mma shape");
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;

  extern __shared__ float smem[];
  constexpr int kStage = (BM + BN) * kBK;

  const int g = blockIdx.z;
  const int row0 = blockIdx.y * BM;
  const int col0 = blockIdx.x * BN;

  const auto copy_stage = [&](int stage, int k0) {
    float* as = smem + stage * kStage;
    float* bs = as + BM * kBK;
    // A: one element per thread step, with the convolution gather and the
    // padding zero-fill folded in.
    for (int idx = threadIdx.x; idx < BM * kBK; idx += 256) {
      const int r = idx / kBK;
      const int qq = idx % kBK;
      const int q = k0 + qq;
      const int m = row0 + r;
      const int c = q / kw;
      const int k = q - c * kw;
      const int b = m / lout;
      const int l = m - b * lout;
      const int pos = l * stride - padding + k * dilation;
      const bool ok = m < m_total && q < kg && pos >= 0 && pos < lin;
      const float* src =
          ok ? x + (static_cast<std::size_t>(b) * cin + g * cpg + c) * lin + pos
             : x;
      cp_async4(&as[tile_off(r, qq)], src, ok ? 4 : 0);
    }
    // B: the group's weight rows. A row stride that is a multiple of four
    // floats keeps every 16-byte group aligned; otherwise copy elementwise
    // (a weight row longer than three floats is not 16-byte aligned).
    if (kg % 4 == 0) {
      for (int idx = threadIdx.x; idx < BN * kBK / 4; idx += 256) {
        const int r = idx / (kBK / 4);
        const int cc = (idx % (kBK / 4)) * 4;
        const int q = k0 + cc;
        const int n = col0 + r;
        const bool ok = n < opg && q + 3 < kg;
        const float* src =
            ok ? w + static_cast<std::size_t>(g * opg + n) * kg + q : w;
        cp_async16(&bs[tile_off(r, cc)], src, ok ? 16 : 0);
      }
    } else {
      for (int idx = threadIdx.x; idx < BN * kBK; idx += 256) {
        const int r = idx / kBK;
        const int qq = idx % kBK;
        const int q = k0 + qq;
        const int n = col0 + r;
        const bool ok = n < opg && q < kg;
        const float* src =
            ok ? w + static_cast<std::size_t>(g * opg + n) * kg + q : w;
        cp_async4(&bs[tile_off(r, qq)], src, ok ? 4 : 0);
      }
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
  det_mma_k_ascending<kBK>(kg, [&](std::int64_t k0_64) {
    const int k0 = static_cast<int>(k0_64);
    const int next = k0 + kBK;
    if (next < kg) copy_stage(stage ^ 1, next);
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

  // Cm[m, n] is written to out[(b*Cout + g*Opg + n)*Lout + l].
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
        const int m = rows[q >> 1];
        const int n = cols[q & 1];
        if (m >= m_total || n >= opg) continue;
        const int b = m / lout;
        const int l = m - b * lout;
        const int o = g * opg + n;
        float v = acc[i][j][q];
        if (bias != nullptr) v += bias[o];
        out[(static_cast<std::size_t>(b) * cout + o) * lout + l] = v;
      }
    }
  }
}

template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
inline bool configure_conv() {
  static const bool ok = [] {
    constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
    if (kBytes <= 48 * 1024) return true;
    return cudaFuncSetAttribute(
               conv1d_kernel<BM, BN, WARP_M, WARP_N, WARPS_N>,
               cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes) ==
           cudaSuccess;
  }();
  return ok;
}

inline void init_conv_tiles() {
  (void)configure_conv<128, 64, 32, 32, 2>();
  (void)configure_conv<128, 128, 32, 64, 2>();
  (void)configure_conv<64, 256, 32, 64, 4>();
}

template <int BM, int BN, int WARP_M, int WARP_N, int WARPS_N>
inline bool launch_one(float* out, const float* x, const float* w,
                       const float* bias, int m_total, int lout, int cin,
                       int cout, int lin, int kw, int stride, int padding,
                       int dilation, int groups, int kg, int cpg, int opg,
                       cudaStream_t stream) {
  constexpr int kBytes = 2 * (BM + BN) * kBK * sizeof(float);
  if (!configure_conv<BM, BN, WARP_M, WARP_N, WARPS_N>()) return false;
  const dim3 grid((opg + BN - 1) / BN, (m_total + BM - 1) / BM,
                  static_cast<unsigned>(groups));
  conv1d_kernel<BM, BN, WARP_M, WARP_N, WARPS_N>
      <<<grid, 256, kBytes, stream>>>(out, x, w, bias, m_total, lout, cin,
                                      cout, lin, kw, stride, padding, dilation,
                                      kg, cpg, opg);
  return cudaGetLastError() == cudaSuccess;
}

// Tile picks: a 64-row / 256-column block halves the activation re-read of
// the widest Flow convolution (N = 1024), a 128x64 block matches the 64-wide
// grouped convolutions (Opg = 64) without wasting half a 128-column tile, and
// 128x128 is the general fallback.
inline bool launch_conv1d(float* out, const float* x, const float* w,
                          const float* bias, int batch, int c, int lin,
                          int o, int kw, int lout, int stride, int padding,
                          int dilation, int groups, cudaStream_t stream) {
  if (batch <= 0 || c <= 0 || lin <= 0 || o <= 0 || kw <= 0 || lout <= 0)
    return false;
  if (stride <= 0 || padding < 0 || dilation <= 0 || groups <= 0) return false;
  if (c % groups != 0 || o % groups != 0) return false;
  const int cpg = c / groups;
  const int opg = o / groups;
  // The GEMM's leading dimensions are ints; reject a geometry whose products
  // overflow them rather than wrapping.
  const std::int64_t kg64 = static_cast<std::int64_t>(cpg) * kw;
  const std::int64_t m64 = static_cast<std::int64_t>(batch) * lout;
  constexpr std::int64_t kIntMax = std::numeric_limits<int>::max();
  if (kg64 > kIntMax || m64 > kIntMax) return false;
  const int kg = static_cast<int>(kg64);
  const int m_total = static_cast<int>(m64);
  if (opg <= 64)
    return launch_one<128, 64, 32, 32, 2>(out, x, w, bias, m_total, lout, c, o,
                                          lin, kw, stride, padding, dilation,
                                          groups, kg, cpg, opg, stream);
  if (opg <= 128)
    return launch_one<128, 128, 32, 64, 2>(out, x, w, bias, m_total, lout, c,
                                           o, lin, kw, stride, padding,
                                           dilation, groups, kg, cpg, opg,
                                           stream);
  return launch_one<64, 256, 32, 64, 4>(out, x, w, bias, m_total, lout, c, o,
                                        lin, kw, stride, padding, dilation,
                                        groups, kg, cpg, opg, stream);
}

}  // namespace sonicboom::training::detail::tf32
