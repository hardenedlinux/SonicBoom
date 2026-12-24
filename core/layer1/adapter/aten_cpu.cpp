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

// Native C++ kernels for the CPU Boom executor (dense matmul/bmm, NCHW
// convolution and max pooling). Pure C++23, no device or torch types.

#include "aten_cpu.h"

#include <algorithm>
#include <limits>

namespace sonicboom::cpu::detail {

bool aten_cpu_mm(float* out, const float* a, const float* b, std::int64_t M,
                 std::int64_t K, std::int64_t N) {
  if (out == nullptr || a == nullptr || b == nullptr || M <= 0 || K <= 0 ||
      N <= 0)
    return false;
  for (std::int64_t m = 0; m < M; ++m) {
    float* row = out + m * N;
    const float* ar = a + m * K;
    for (std::int64_t n = 0; n < N; ++n) row[n] = 0.0f;
    for (std::int64_t k = 0; k < K; ++k) {
      const float av = ar[k];
      if (av == 0.0f) continue;
      const float* br = b + k * N;
      for (std::int64_t n = 0; n < N; ++n) row[n] += av * br[n];
    }
  }
  return true;
}

bool aten_cpu_bmm(float* out, const float* a, const float* b,
                  std::int64_t batch, std::int64_t M, std::int64_t K,
                  std::int64_t N) {
  if (out == nullptr || a == nullptr || b == nullptr || batch <= 0 || M <= 0 ||
      K <= 0 || N <= 0)
    return false;
  for (std::int64_t i = 0; i < batch; ++i) {
    if (!aten_cpu_mm(out + i * M * N, a + i * M * K, b + i * K * N, M, K, N))
      return false;
  }
  return true;
}

bool aten_cpu_conv2d(float* out, const float* x, const float* w,
                     const float* bias, std::int64_t N, std::int64_t C,
                     std::int64_t H, std::int64_t W, std::int64_t O,
                     std::int64_t KH, std::int64_t KW, std::int64_t SH,
                     std::int64_t SW, std::int64_t OH, std::int64_t OW) {
  if (out == nullptr || x == nullptr || w == nullptr || N <= 0 || C <= 0 ||
      H <= 0 || W <= 0 || O <= 0 || KH <= 0 || KW <= 0 || SH <= 0 || SW <= 0 ||
      OH <= 0 || OW <= 0)
    return false;
  const std::int64_t hw = H * W;
  const std::int64_t ohw = OH * OW;
  for (std::int64_t n = 0; n < N; ++n) {
    for (std::int64_t o = 0; o < O; ++o) {
      float* dst = out + (n * O + o) * ohw;
      const float b = bias != nullptr ? bias[o] : 0.0f;
      for (std::int64_t i = 0; i < ohw; ++i) dst[i] = b;
      for (std::int64_t c = 0; c < C; ++c) {
        const float* xc = x + (n * C + c) * hw;
        const float* wc = w + (o * C + c) * KH * KW;
        for (std::int64_t ky = 0; ky < KH; ++ky) {
          for (std::int64_t kx = 0; kx < KW; ++kx) {
            const float wv = wc[ky * KW + kx];
            if (wv == 0.0f) continue;
            int64_t ox_end = OW;
            if (kx >= W) {
              ox_end = 0;
            } else {
              ox_end = std::min<std::int64_t>(OW, (W - 1 - kx) / SW + 1);
            }
            for (std::int64_t oy = 0; oy < OH; ++oy) {
              const std::int64_t iy = oy * SH + ky;
              if (iy < 0 || iy >= H) continue;
              const float* xr = xc + iy * W;
              float* dr = dst + oy * OW;
              for (std::int64_t ox = 0; ox < ox_end; ++ox) {
                dr[ox] += wv * xr[kx + ox * SW];
              }
            }
          }
        }
      }
    }
  }
  return true;
}

bool aten_cpu_max_pool2d(float* out, std::int64_t* indices, const float* x,
                         std::int64_t N, std::int64_t C, std::int64_t H,
                         std::int64_t W, std::int64_t KH, std::int64_t KW,
                         std::int64_t SH, std::int64_t SW, std::int64_t OH,
                         std::int64_t OW) {
  if (out == nullptr || indices == nullptr || x == nullptr || N <= 0 ||
      C <= 0 || H <= 0 || W <= 0 || KH <= 0 || KW <= 0 || SH <= 0 || SW <= 0 ||
      OH <= 0 || OW <= 0)
    return false;
  const std::int64_t ohw = OH * OW;
  for (std::int64_t nc = 0; nc < N * C; ++nc) {
    const float* src = x + nc * H * W;
    float* dst = out + nc * ohw;
    std::int64_t* idx = indices + nc * ohw;
    for (std::int64_t oy = 0; oy < OH; ++oy) {
      for (std::int64_t ox = 0; ox < OW; ++ox) {
        float best = -std::numeric_limits<float>::infinity();
        std::int64_t best_idx = 0;
        for (std::int64_t ky = 0; ky < KH; ++ky) {
          const std::int64_t iy = oy * SH + ky;
          if (iy < 0 || iy >= H) continue;
          for (std::int64_t kx = 0; kx < KW; ++kx) {
            const std::int64_t ix = ox * SW + kx;
            if (ix < 0 || ix >= W) continue;
            const std::int64_t flat = nc * H * W + iy * W + ix;
            const float v = x[flat];
            if (v > best) {
              best = v;
              best_idx = flat;
            }
          }
        }
        dst[oy * OW + ox] = best;
        idx[oy * OW + ox] = best_idx;
      }
    }
  }
  return true;
}

} // namespace sonicboom::cpu::detail
