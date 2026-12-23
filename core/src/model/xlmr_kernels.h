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

// CUDA kernel launch wrappers for the native XLM-R encoder. Compiled only
// when SONICBOOM_USE_CUDA is ON. Host orchestration lives in xlmr_cuda.cpp.

#include <cstdint>

namespace sonicboom::xlmr::detail {

// dtype codes shared with the host orchestration.
constexpr int kDtypeF32 = 0;
constexpr int kDtypeF16 = 1;
constexpr int kDtypeBF16 = 2;

// All wrappers return 0 on success or a non-zero CUDA/cuBLAS error code.
int k_positions(const uint8_t* mask, int B, int S, int pad_id, int32_t* pos);
int k_embed(int dtype, const int32_t* ids, const int32_t* pos, const void* word,
            const void* posw, const void* typew, int B, int S, int H,
            float* out);
int k_layernorm(int dtype, const float* x, const void* g, const void* b,
                int rows, int dim, float eps, float* y);
int k_gelu(float* x, int64_t n);
int k_add(float* x, const float* y, int64_t n);
int k_linear(void* handle, int dtype, const float* x, const void* w,
             const void* bias, void* scratch_low, int M, int K, int N,
             float* y);
int k_attention(const float* q, const float* k, const float* v,
                const uint8_t* mask, int B, int S, int heads, int Dh,
                float* scores, float* out);
int k_pool(const float* hidden, int B, int S, int H, float* pooled);

}  // namespace sonicboom::xlmr::detail
