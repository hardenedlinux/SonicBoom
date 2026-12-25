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

// SonicBoom-owned CUDA/cuBLAS kernels backing the VAE decoder/encoder
// (aten_vae.cpp forwards to these; the device code lives in
// aten_vae_kernels.cu, compiled only with SONICBOOM_USE_CUDA).

#include <cstdint>

namespace sonicboom::vae::detail::cuda_impl {

bool conv2d(float* out, float* x, float* w, float* bias, std::int64_t N,
            std::int64_t C, std::int64_t H, std::int64_t W, std::int64_t O,
            std::int64_t KH, std::int64_t KW, std::int64_t SH, std::int64_t SW,
            std::int64_t PH, std::int64_t PW, std::int64_t OH,
            std::int64_t OW, std::int64_t max_im2col);
bool pad_br(float* out, float* x, std::int64_t N, std::int64_t C,
            std::int64_t H, std::int64_t W);
bool group_norm(float* out, float* mean, float* rstd, float* x, float* gamma,
                float* beta, std::int64_t N, std::int64_t C, std::int64_t HxW,
                std::int64_t groups, double eps);
bool silu(float* out, float* x, std::int64_t n);
bool add_row(float* out, float* a, float* b, std::int64_t rows,
             std::int64_t cols);
bool add(float* out, float* a, float* b, std::int64_t n);
bool transpose(float* out, float* src, std::int64_t c, std::int64_t s);
bool upsample2x(float* out, float* x, std::int64_t N, std::int64_t C,
                std::int64_t H, std::int64_t W);
bool bmm(float* out, float* a, float* b, std::int64_t B, std::int64_t M,
         std::int64_t K, std::int64_t N);
bool bmm_nt(float* out, float* a, float* b, std::int64_t B, std::int64_t M,
            std::int64_t K, std::int64_t N);
bool bmm_f16(void* out, void* a, void* b, std::int64_t B, std::int64_t M,
             std::int64_t K, std::int64_t N);
bool bmm_nt_f16(void* out, void* a, void* b, std::int64_t B, std::int64_t M,
                std::int64_t K, std::int64_t N);
bool softmax(float* out, float* x, std::int64_t rows, std::int64_t cols);
void release_cached_memory();

} // namespace sonicboom::vae::detail::cuda_impl
