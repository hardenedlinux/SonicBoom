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

// VAE decoder/encoder kernel entry points. The CUDA implementation is compiled
// by nvcc in aten_vae_kernels.cu; this translation unit is always built and
// provides the CPU-only stubs.

#include "aten_vae.h"

#if defined(SONICBOOM_USE_CUDA)
#include "aten_vae_kernels.h"
#endif

namespace sonicboom::vae::detail {

#if defined(SONICBOOM_USE_CUDA)

namespace cuda = cuda_impl;

bool aten_vae_conv2d_limited(VaeDevBuf out, VaeDevBuf x, VaeDevBuf w,
                             VaeDevBuf bias, std::int64_t N, std::int64_t C,
                             std::int64_t H, std::int64_t W, std::int64_t O,
                             std::int64_t KH, std::int64_t KW,
                             std::int64_t SH, std::int64_t SW,
                             std::int64_t PH, std::int64_t PW,
                             std::int64_t OH, std::int64_t OW,
                             std::int64_t max_im2col) {
  return cuda::conv2d(out, x, w, bias, N, C, H, W, O, KH, KW, SH, SW, PH, PW,
                      OH, OW, max_im2col);
}

bool aten_vae_conv2d(VaeDevBuf out, VaeDevBuf x, VaeDevBuf w, VaeDevBuf bias,
                     std::int64_t N, std::int64_t C, std::int64_t H,
                     std::int64_t W, std::int64_t O, std::int64_t KH,
                     std::int64_t KW, std::int64_t SH, std::int64_t SW,
                     std::int64_t PH, std::int64_t PW, std::int64_t OH,
                     std::int64_t OW) {
  return aten_vae_conv2d_limited(out, x, w, bias, N, C, H, W, O, KH, KW, SH,
                                 SW, PH, PW, OH, OW,
                                 std::int64_t(256) << 20);
}

bool aten_vae_pad_br(VaeDevBuf out, VaeDevBuf x, std::int64_t N,
                     std::int64_t C, std::int64_t H, std::int64_t W) {
  return cuda::pad_br(out, x, N, C, H, W);
}

bool aten_vae_group_norm(VaeDevBuf out, VaeDevBuf mean, VaeDevBuf rstd,
                         VaeDevBuf x, VaeDevBuf gamma, VaeDevBuf beta,
                         std::int64_t N, std::int64_t C, std::int64_t HxW,
                         std::int64_t groups, double eps) {
  return cuda::group_norm(out, mean, rstd, x, gamma, beta, N, C, HxW, groups,
                          eps);
}

bool aten_vae_silu(VaeDevBuf out, VaeDevBuf x, std::int64_t n) {
  return cuda::silu(out, x, n);
}

bool aten_vae_add_row(VaeDevBuf out, VaeDevBuf a, VaeDevBuf b,
                      std::int64_t rows, std::int64_t cols) {
  return cuda::add_row(out, a, b, rows, cols);
}

bool aten_vae_add(VaeDevBuf out, VaeDevBuf a, VaeDevBuf b, std::int64_t n) {
  return cuda::add(out, a, b, n);
}

bool aten_vae_transpose(VaeDevBuf out, VaeDevBuf src, std::int64_t c,
                        std::int64_t s) {
  return cuda::transpose(out, src, c, s);
}

bool aten_vae_upsample2x(VaeDevBuf out, VaeDevBuf x, std::int64_t N,
                         std::int64_t C, std::int64_t H, std::int64_t W) {
  return cuda::upsample2x(out, x, N, C, H, W);
}

bool aten_vae_bmm(VaeDevBuf out, VaeDevBuf a, VaeDevBuf b, std::int64_t B,
                  std::int64_t M, std::int64_t K, std::int64_t N) {
  return cuda::bmm(out, a, b, B, M, K, N);
}

bool aten_vae_bmm_nt(VaeDevBuf out, VaeDevBuf a, VaeDevBuf b, std::int64_t B,
                     std::int64_t M, std::int64_t K, std::int64_t N) {
  return cuda::bmm_nt(out, a, b, B, M, K, N);
}

bool aten_vae_bmm_f16(void* out, void* a, void* b, std::int64_t B,
                      std::int64_t M, std::int64_t K, std::int64_t N) {
  return cuda::bmm_f16(out, a, b, B, M, K, N);
}

bool aten_vae_bmm_nt_f16(void* out, void* a, void* b, std::int64_t B,
                         std::int64_t M, std::int64_t K, std::int64_t N) {
  return cuda::bmm_nt_f16(out, a, b, B, M, K, N);
}

bool aten_vae_softmax(VaeDevBuf out, VaeDevBuf x, std::int64_t rows,
                      std::int64_t cols) {
  return cuda::softmax(out, x, rows, cols);
}

void aten_vae_release_cached_memory() { cuda::release_cached_memory(); }

#else // !SONICBOOM_USE_CUDA

bool aten_vae_conv2d(VaeDevBuf, VaeDevBuf, VaeDevBuf, VaeDevBuf, std::int64_t,
                     std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                     std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                     std::int64_t, std::int64_t, std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_conv2d_limited(VaeDevBuf, VaeDevBuf, VaeDevBuf, VaeDevBuf,
                             std::int64_t, std::int64_t, std::int64_t,
                             std::int64_t, std::int64_t, std::int64_t,
                             std::int64_t, std::int64_t, std::int64_t,
                             std::int64_t, std::int64_t, std::int64_t,
                             std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_pad_br(VaeDevBuf, VaeDevBuf, std::int64_t, std::int64_t,
                     std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_group_norm(VaeDevBuf, VaeDevBuf, VaeDevBuf, VaeDevBuf, VaeDevBuf,
                         VaeDevBuf, std::int64_t, std::int64_t, std::int64_t,
                         std::int64_t, double) {
  return false;
}
bool aten_vae_silu(VaeDevBuf, VaeDevBuf, std::int64_t) { return false; }
bool aten_vae_add_row(VaeDevBuf, VaeDevBuf, VaeDevBuf, std::int64_t,
                      std::int64_t) {
  return false;
}
bool aten_vae_add(VaeDevBuf, VaeDevBuf, VaeDevBuf, std::int64_t) {
  return false;
}
bool aten_vae_transpose(VaeDevBuf, VaeDevBuf, std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_upsample2x(VaeDevBuf, VaeDevBuf, std::int64_t, std::int64_t,
                         std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_bmm(VaeDevBuf, VaeDevBuf, VaeDevBuf, std::int64_t, std::int64_t,
                  std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_bmm_nt(VaeDevBuf, VaeDevBuf, VaeDevBuf, std::int64_t,
                     std::int64_t, std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_bmm_f16(void*, void*, void*, std::int64_t, std::int64_t,
                      std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_bmm_nt_f16(void*, void*, void*, std::int64_t, std::int64_t,
                         std::int64_t, std::int64_t) {
  return false;
}
bool aten_vae_softmax(VaeDevBuf, VaeDevBuf, std::int64_t, std::int64_t) {
  return false;
}

void aten_vae_release_cached_memory() {}

#endif

} // namespace sonicboom::vae::detail
