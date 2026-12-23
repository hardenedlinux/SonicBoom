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
int ct_copy_scaled(float* dst, const float* src, float scale, int64_t n);
int ct_cast_f32_to_lp(void* dst, const float* src, int64_t n, int dtype);
int ct_add_bias(float* y, const float* bias, int64_t M, int64_t N);
int ct_gelu_bwd(float* dx, const float* dy, const float* pre, int64_t n);
int ct_layernorm_bwd(const float* dy, const float* x, const float* g,
                     int rows, int dim, float eps, float* dx);
int ct_attn_bwd_dp(float* dp, const float* d_attn, const float* v,
                   const float* probs, int B, int S, int H, int heads, int Dh);
int ct_attn_bwd_rowsum(float* row_sum, const float* dp, const float* probs,
                       int B, int heads, int S);
int ct_attn_bwd_dq(float* dq, const float* dp, const float* row_sum,
                   const float* probs, const float* k, int B, int S, int H,
                   int heads, int Dh);
int ct_attn_bwd_dkv(float* dk, float* dv, const float* dp,
                    const float* row_sum, const float* probs, const float* q,
                    const float* d_attn, int B, int S, int H, int heads,
                    int Dh);

}  // namespace sonicboom::classify::detail
