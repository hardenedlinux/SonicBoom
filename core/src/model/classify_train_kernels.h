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

// CUDA kernel launch wrappers for XLM-R LoRA training backward passes.
// Compiled only when SONICBOOM_USE_CUDA is ON.

#include <cstdint>

namespace sonicboom::classify::detail {

int ct_copy(float* dst, const float* src, int64_t n);
int ct_zero(float* dst, int64_t n);
int ct_add_scaled(float* dst, const float* src, float scale, int64_t n);
int ct_add2(float* dst, const float* a, const float* b, int64_t n);
int ct_add2_bias(float* dst, const float* a, const float* b, const float* bias,
                 int64_t M, int64_t N);
int ct_copy_scaled(float* dst, const float* src, float scale, int64_t n);
int ct_cast_f32_to_lp(void* dst, const float* src, int64_t n, int dtype);
int ct_gelu_to_lp(void* dst, const float* pre, int64_t n, int dtype);
int ct_bias_gelu_to_lp(float* pre, const float* bias, void* dst, int64_t M,
                       int64_t N, int dtype);
int ct_add_bias(float* y, const float* bias, int64_t M, int64_t N);
int ct_gelu_bwd(float* dx, const float* dy, const float* pre, int64_t n);
int ct_layernorm_bwd(const float* dy, const float* x, const float* g,
                     int rows, int dim, float eps, float* dx);
int ct_transpose_bsh_to_bhsd_lp(void* dst, const float* src, int B, int S,
                                int heads, int Dh, int dtype);
int ct_transpose_bsh_to_bhsd_lp_bias(void* dst, const float* src,
                                     const float* bias, int B, int S, int heads,
                                     int Dh, int dtype);
int ct_transpose_bsh_to_bhsd_lp_strided(void* dst, const float* src,
                                        int src_stride, int src_offset,
                                        const float* bias, int B, int S,
                                        int heads, int Dh, int dtype);
int ct_transpose_bhsd_to_bsh_f32_pack_lp(float* dst, void* dst_lp,
                                         int pack_stride, int pack_offset,
                                         const float* src, int B, int S,
                                         int heads, int Dh, int dtype);
int ct_transpose_bhsd_to_bsh_f32(float* dst, const float* src, int B, int S,
                                 int heads, int Dh);
int ct_mask_softmax_f32_to_lp(void* probs, const float* scores,
                              const uint8_t* mask, int B, int heads, int S,
                              int dtype);
int ct_softmax_bwd_to_lp(void* ds, const void* probs, const float* dp, int B,
                         int heads, int S, float scale, int dtype);
int ct_scatter_cls_grad(float* dout, const float* dpooled, int B, int S,
                        int H);
int ct_lora_sumsq(const float* grads, int64_t n, double inv, double* partial,
                  double* out, int blocks);
int ct_adamw_lora(float* params, const float* grads, float* m, float* v,
                  int64_t* steps, int64_t slice_elems, int n_slices,
                  double inv, double clip_scale, double lr, double weight_decay);

}  // namespace sonicboom::classify::detail
