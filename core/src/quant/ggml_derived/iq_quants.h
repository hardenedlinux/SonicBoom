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
// Derived from ggml (llama.cpp), MIT-licensed. The IQ2_S / IQ3_XXS / IQ3_S
// block layouts and the scalar dequantizers and q8_K inner products below
// reproduce the following upstream sources:
//
//   ggml/src/ggml-common.h   — block_iq2_s, block_iq3_xxs, block_iq3_s
//   ggml/src/ggml-quants.c   — dequantize_row_iq2_s / iq3_xxs / iq3_s
//   ggml/src/ggml-cpu/quants.c — ggml_vec_dot_iq2_s / iq3_xxs / iq3_s_q8_K_generic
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
// ---------------------------------------------------------------------------

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../vec_dot_qK_q8K.h"
#include "iq_tables.h"

namespace sonicboom::quant::ggml_derived {

// IQ2_S block (82 bytes): d(half)@0, qs[64]@2, qh[8]@66, scales[8]@74.
// qs[0..31] are the grid indices, qs[32..63] are the sign bits.

inline void dequantize_iq2_s_block(const std::byte* wp, float* y) {
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp));
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* scales = wb + 74;
  const uint8_t* signs = qs + 256 / 8;

  float db[2];
  for (int ib32 = 0; ib32 < 256 / 32; ++ib32) {
    db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
    db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const float dl = db[l / 2];
      const uint64_t grid = iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)];
      const uint8_t* g = reinterpret_cast<const uint8_t*>(&grid);
      for (int j = 0; j < 8; ++j)
        y[j] = dl * g[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
      y += 8;
    }
    qs += 4;
    signs += 4;
  }
}

// IQ3_XXS block (98 bytes): d(half)@0, qs[96]@2. qs[0..63] are grid indices,
// qs[64..95] are the 4-byte-per-32-group scales/signs.

inline void dequantize_iq3_xxs_block(const std::byte* wp, float* y) {
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp));
  const uint8_t* qs = wb + 2;
  const uint8_t* scales_and_signs = qs + 256 / 4;

  for (int ib32 = 0; ib32 < 256 / 32; ++ib32) {
    uint32_t aux32;
    std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
    const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
      const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
      const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
        y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
      }
      y += 8;
    }
    qs += 8;
  }
}

// IQ3_S block (110 bytes): d(half)@0, qs[64]@2, qh[8]@66, signs[32]@74,
// scales[4]@106.

inline void dequantize_iq3_s_block(const std::byte* wp, float* y) {
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp));
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* signs = wb + 74;
  const uint8_t* scales = wb + 106;

  for (int ib32 = 0; ib32 < 256 / 32; ib32 += 2) {
    const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
    const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
      const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
        y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
      }
      y += 8;
    }
    qs += 8;
    signs += 4;
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
      const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      for (int j = 0; j < 4; ++j) {
        y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
        y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
      }
      y += 8;
    }
    qh += 2;
    qs += 8;
    signs += 4;
  }
}

// Fused q8_K inner products, reproducing ggml's ggml_vec_dot_iq*_q8_K_generic
// block arithmetic. ggml applies a final row scale (0.125 for IQ2_S, 0.25 for
// IQ3_XXS, 1 for IQ3_S) after summing over all blocks; the caller applies it
// to the row total (see iq_q8_K_post_scale below), keeping the cross-block
// float accumulation order identical.

inline void dot_iq2_s_block(const std::byte* wp, const Q8KBlock& y,
                            float sums[8], float& sumf) {
  (void)sums;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp)) * y.d;
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* scales = wb + 74;
  const uint8_t* signs = qs + 256 / 8;
  const int8_t* q8 = y.qs;

  int bsum = 0;
  for (int ib32 = 0; ib32 < 256 / 32; ++ib32) {
    const int ls1 = 1 + 2 * (scales[ib32] & 0xf);
    const int ls2 = 1 + 2 * (scales[ib32] >> 4);
    int sumi1 = 0, sumi2 = 0;
    for (int l = 0; l < 2; ++l) {
      const uint64_t grid = iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)];
      const uint8_t* g = reinterpret_cast<const uint8_t*>(&grid);
      for (int j = 0; j < 8; ++j)
        sumi1 += q8[j] * g[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
      q8 += 8;
    }
    for (int l = 2; l < 4; ++l) {
      const uint64_t grid = iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)];
      const uint8_t* g = reinterpret_cast<const uint8_t*>(&grid);
      for (int j = 0; j < 8; ++j)
        sumi2 += q8[j] * g[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
      q8 += 8;
    }
    bsum += ls1 * sumi1 + ls2 * sumi2;
    qs += 4;
    signs += 4;
  }
  sumf += d * bsum;
}

inline void dot_iq3_xxs_block(const std::byte* wp, const Q8KBlock& y,
                              float sums[8], float& sumf) {
  (void)sums;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp)) * y.d;
  const uint8_t* q3 = wb + 2;
  const uint8_t* gas = q3 + 256 / 4;
  const int8_t* q8 = y.qs;

  int32_t bsum = 0;
  for (int ib32 = 0; ib32 < 256 / 32; ++ib32) {
    uint32_t aux32;
    std::memcpy(&aux32, gas, sizeof(uint32_t));
    gas += sizeof(uint32_t);
    const uint32_t ls = 2 * (aux32 >> 28) + 1;
    int32_t sumi = 0;
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq3xxs_grid[q3[2 * l + 0]];
      const uint32_t g2 = iq3xxs_grid[q3[2 * l + 1]];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
      for (int j = 0; j < 4; ++j) {
        sumi += grid1[j] * q8[j + 0] * (signs & kmask_iq2xs[j + 0] ? -1 : 1);
        sumi += grid2[j] * q8[j + 4] * (signs & kmask_iq2xs[j + 4] ? -1 : 1);
      }
      q8 += 8;
    }
    q3 += 8;
    bsum += sumi * ls;
  }
  sumf += d * bsum;
}

inline void dot_iq3_s_block(const std::byte* wp, const Q8KBlock& y,
                            float sums[8], float& sumf) {
  (void)sums;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(wp);
  const float d = half_to_float(load_u16_le(wp)) * y.d;
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* signs = wb + 74;
  const uint8_t* scales = wb + 106;
  const int8_t* q8 = y.qs;

  int32_t bsum = 0;
  for (int ib32 = 0; ib32 < 256 / 32; ib32 += 2) {
    const uint32_t ls1 = 2 * (scales[ib32 / 2] & 0xf) + 1;
    const uint32_t ls2 = 2 * (scales[ib32 / 2] >> 4) + 1;
    int32_t sumi = 0;
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[ib32 + 0] << (8 - 2 * l)) & 256)];
      const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[ib32 + 0] << (7 - 2 * l)) & 256)];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      for (int j = 0; j < 4; ++j) {
        sumi += grid1[j] * q8[j + 0] * (signs[l] & kmask_iq2xs[j + 0] ? -1 : 1);
        sumi += grid2[j] * q8[j + 4] * (signs[l] & kmask_iq2xs[j + 4] ? -1 : 1);
      }
      q8 += 8;
    }
    qs += 8;
    signs += 4;
    bsum += sumi * ls1;
    sumi = 0;
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[ib32 + 1] << (8 - 2 * l)) & 256)];
      const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[ib32 + 1] << (7 - 2 * l)) & 256)];
      const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(&g1);
      const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(&g2);
      for (int j = 0; j < 4; ++j) {
        sumi += grid1[j] * q8[j + 0] * (signs[l] & kmask_iq2xs[j + 0] ? -1 : 1);
        sumi += grid2[j] * q8[j + 4] * (signs[l] & kmask_iq2xs[j + 4] ? -1 : 1);
      }
      q8 += 8;
    }
    qs += 8;
    signs += 4;
    bsum += sumi * ls2;
  }
  sumf += d * bsum;
}

} // namespace sonicboom::quant::ggml_derived
