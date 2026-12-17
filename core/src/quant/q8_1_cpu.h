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

#pragma once

#include <cstdint>

// CPU mirror of the CUDA q8_1 warp-per-row gemv (mmvq_q8_1.cuh).
//
// This exists so a routed expert computed on the host is bit-identical to the
// same expert computed in the device pool: the same q8_1 activation
// quantization, the same integer dot products, the same per-lane block
// striding, the same per-lane float accumulation order and the same 32-lane
// shuffle-tree reduction. The mixed-expert placement then only changes where
// an expert runs, never a result.
//
// The translation unit is compiled with -ffp-contract=off; every contraction
// the CUDA compiler performs in the q8_1 path is written here as an explicit
// std::fmaf, so the sequence of IEEE operations is fixed by this source and
// not by the host compiler's flags.
//
// The multithreaded forms compute several rows at once. Each row's arithmetic
// is exactly the scalar row's (integer dp4a-equivalent dots are exact; only the
// per-row float sequence matters), so the partition of rows cannot change a
// result.

namespace sonicboom::quant::cpu {

// Same layout as the kernels' block_q8_1 (float d kept fp32).
struct Q8_1Block {
  float d;
  int8_t qs[32];
};

// Warp-per-block activation quantization, reproduced serially: amax over the
// 32 elements (max is order-independent), d = amax/127, q = roundf(x/d).
void quantize_q8_1(const float* x, Q8_1Block* y, int nblocks);

// One row of a quantized weight matrix against a q8_1 activation, computing
// exactly the warp-per-row q8_1 gemv's value for that row. `wrow` points at
// the row's first block; `blocks_per_row` its block count.
float gemv_row_q4_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq);
float gemv_row_q6_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq);
float gemv_row_q5_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq);
float gemv_row_q3_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq);
float gemv_row_iq3_xxs_q8_1(const uint8_t* wrow, int blocks_per_row,
                            const Q8_1Block* xq);
float gemv_row_iq3_s_q8_1(const uint8_t* wrow, int blocks_per_row,
                          const Q8_1Block* xq);
float gemv_row_iq2_s_q8_1(const uint8_t* wrow, int blocks_per_row,
                          const Q8_1Block* xq);

// The full matrix: dst[row] for every row, blocks_per_row blocks each.
void gemv_q4_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows);
void gemv_q6_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows);
void gemv_q5_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows);
void gemv_q3_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows);
void gemv_iq3_xxs_q8_1(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows);
void gemv_iq3_s_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                     float* dst, int rows);
void gemv_iq2_s_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                     float* dst, int rows);

// Multithreaded variants. Rows are independent, so the row range is split
// deterministically; every row is computed by the scalar (or AVX2) sequence
// above and the partition cannot change a result.
void gemv_q4_K_q8_1_mt(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows,
                       int threads);
void gemv_q6_K_q8_1_mt(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows,
                       int threads);

}  // namespace sonicboom::quant::cpu
