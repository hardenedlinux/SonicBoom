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

// CUDA entry points for the Wan2.2 causal 3D VAE (fp16 activations, nvcc
// C++20 dialect). Host orchestration lives in wan_vae_cuda.cpp (C++23).
// Half buffers are passed as void* / uint16_t* device pointers. All work runs
// on the default stream; im2col / transpose / elementwise kernels are
// fixed-order.

#include <cstddef>
#include <cstdint>

namespace sonicboom::wan::cuda_vae {

bool device_available();
const char* last_error();
size_t device_total_bytes();
size_t device_used_bytes();

void* device_alloc(size_t bytes);
void device_free(void* p);
bool upload(void* dev, const void* host, size_t bytes);
bool download(void* host, const void* dev, size_t bytes);
// Host-side f32 <-> IEEE half conversion (no device work).
void host_f32_to_f16(const float* src, uint16_t* dst, size_t n);
// Convert while transferring.
bool upload_from_f32(void* dev_half, const float* host_f32, size_t n);
bool download_to_f32(float* host_f32, const void* dev_half, size_t n);
bool copy_half(void* dst, const void* src, size_t n);
bool zero_half(void* dst, size_t n);
// Crop [T][C][src_h][src_w] to [T][C][dst_h][dst_w] at origin (r0, c0).
bool crop_half(const void* src, void* dst, int64_t T, int64_t C,
               int64_t src_h, int64_t src_w, int64_t r0, int64_t c0,
               int64_t dst_h, int64_t dst_w);

// y[t][c][p] = rms_norm over c of x[t][c][p] * sqrt(C) * gamma[c], then SiLU
// when silu != 0. gamma may be null (all ones). Layout [T][C][HW].
bool rmsnorm(const void* x, const void* gamma, void* y, int64_t T, int64_t C,
             int64_t HW, int silu);
// dst[i] += src[i] over n half elements.
bool add_inplace(void* dst, const void* src, size_t n);
// [C][HW] half -> [HW][C] f32 (one frame).
bool transpose_half_to_f32(const void* src_half, float* dst_f32, int64_t C,
                           int64_t HW);
// [HW][C] f32 -> [C][HW] half (one frame).
bool transpose_f32_to_half(const float* src_f32, void* dst_half, int64_t HW,
                           int64_t C);
// Extract query rows [q0, q0+b) from a channel-major [C][HW] half buffer into
// a row-major [b][C] f32 chunk.
bool extract_q_chunk_f32(const void* qkv_slice, float* dst_f32, int64_t C,
                         int64_t HW, int64_t q0, int64_t b);
// Write a row-major [b][C] f32 attention chunk into a channel-major [C][HW]
// half buffer at columns [q0, q0+b).
bool store_attn_chunk_half(const float* src_f32, void* dst_half, int64_t C,
                           int64_t HW, int64_t q0, int64_t b);
bool scale_f32(float* x, size_t n, float scale);

// im2col of one output frame row band.
// x: [T][C][H][W] half; cache: [cache_n][C][H][W] half or null.
// Stream = `prefix` zero frames + cache_n cache frames + T input frames.
// patch: [band_rows * out_w, C * kt * kh * kw] half, weight-column order
// (c, ti, hi, wi).
bool conv_im2col_band(const void* x, const void* cache, int64_t cache_n,
                      void* patch, int64_t cin, int64_t T, int64_t H,
                      int64_t W, int64_t kt, int64_t kh, int64_t kw, int64_t st,
                      int64_t sh, int64_t sw, int64_t pad_top,
                      int64_t pad_left, int64_t prefix, int64_t out_h,
                      int64_t out_w, int64_t band_m0, int64_t M,
                      void* stream);

// im2col of a 2D 3x3 conv reading the nearest-exact 2x upsample of `src`
// (one frame [cin][src_h][src_w] half, a local crop whose origin is
// (src_orow, src_ocol) in the source grid of size (src_global_h,
// src_global_w)). Output pixels are in the doubled grid, local output rect
// origin (out_orow, out_ocol).
bool up2x_im2col_band(const void* src_frame, void* patch, int64_t cin,
                      int64_t src_h, int64_t src_w, int64_t src_fe,
                      int64_t src_orow, int64_t src_ocol, int64_t out_h,
                      int64_t out_w, int64_t out_orow, int64_t out_ocol,
                      int64_t src_global_h, int64_t src_global_w,
                      int64_t band_m0, int64_t M, void* stream);

// gemm [M][K] (patch, row-major) * [N][K]^T (weight, row-major)
// -> gemm [M][N] half (row-major) on `stream` (nullptr = default stream).
bool gemm_nt_f16_raw(const void* patch, const void* weight, void* gemm,
                     int64_t M, int64_t K, int64_t N, void* stream);

// gemm [M][co] half + bias[co] (half or null) -> out_frame [co][out_hw] half
// at pixel offset out_base (row-major pixels in the frame).
bool scatter_transpose_bias(const void* gemm, const void* bias, void* out_frame,
                            int64_t out_hw, int64_t out_base, int64_t M,
                            int64_t co, void* stream);

// Opaque CUDA stream/event handles for the conv im2col/GEMM/scatter pipeline.
void* stream_create();
void stream_destroy(void* stream);
void* event_create();
void event_destroy(void* event);
bool event_record(void* event, void* stream);
bool stream_wait_event(void* stream, void* event);
bool stream_sync(void* stream);

// tc [T][2C][HW] half -> out [2T][C][HW] half: out[2t+s][c] = tc[t][s*C+c].
bool interleave_time(const void* tc, void* out, int64_t T, int64_t C,
                     int64_t HW);

// dst += DupUp3D(src, first_chunk) restricted to a local dst crop.
// dst layout [T_out][Cout][out_h][out_w] with global output-grid origin
// (orow, ocol); src layout [Tin][Cin][src_h][src_w] local crop with origin
// (srow, scol) in the source grid (output-grid coords divided by fs).
bool dupup3d_add(void* dst, const void* src, int64_t tin, int64_t cin,
                 int64_t src_h, int64_t src_w, int64_t srow, int64_t scol,
                 int64_t cout, int64_t tout, int64_t out_h, int64_t out_w,
                 int64_t orow, int64_t ocol, int64_t ft, int64_t fs,
                 int first_chunk);

// AvgDown3D over [T][Cin][H][W] -> [Tout][Cout][Hout][Wout] (whole tensor).
bool avgdown3d(const void* x, void* out, int64_t cin, int64_t cout, int64_t T,
               int64_t H, int64_t W, int64_t ft, int64_t fs);

}  // namespace sonicboom::wan::cuda_vae
