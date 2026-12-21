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

// CUDA entry points for the Wan2.2 DiT, in the C++20 dialect nvcc accepts
// (CUDA 12.0 has no -std=c++23). The host orchestration in wan_dit_cuda.cpp
// (C++23) calls these; the kernels and the CUDA API stay in this TU. All
// activation pointers are device pointers; `rows`/`total` count floats.
//
// NOT part of the public Layer 2 surface: lives under core/src/.

#include <cstddef>
#include <cstdint>

namespace sonicboom::wan::cuda_dit {

bool device_available();

void* device_alloc(size_t bytes);
void device_free(void* p);
bool upload(void* dev, const void* host, size_t bytes);
bool download(void* host, const void* dev, size_t bytes);
bool copy_d2d(void* dst, const void* src, size_t bytes);
bool upload_async(void* dev, const void* pinned_host, size_t bytes,
                  void* stream);
void* pinned_alloc(size_t bytes);
void pinned_free(void* p);
void* stream_create();
void stream_destroy(void* stream);
bool stream_sync(void* stream);
void* event_create();
void event_destroy(void* ev);
bool event_record(void* ev, void* stream);
bool stream_wait_event(void* stream, void* ev);
bool event_sync(void* ev);
bool device_sync();
const char* last_error();

// y = x * rsqrt(mean(x^2) + eps) * w over the full row width [rows, dim].
bool rms_norm(const float* x, const float* w, float eps, float* y, int dim,
              long rows);
// Fused full-dim RMSNorm + interleaved 3D RoPE: the head's `head_dim` floats
// are head_dim/2 complex pairs (consecutive dims); rcos/rsin are
// [tokens, head_dim/2].
// `period` > 0 repeats the RoPE table every `period` rows (batched CFG).
bool rms_norm_rope(const float* x, const float* w, const float* rcos,
                   const float* rsin, float eps, float* y, int heads,
                   int head_dim, long tokens, long period);
// Non-affine LayerNorm * (1 + scale_g) + shift_g; shift/scale are [groups, dim]
// and rows < split use group 0, the rest group 1 (groups == 1: all group 0).
// `period` > 0 restarts the group split every `period` rows.
bool ln_modulate(const float* x, const float* shift, const float* scale,
                 float eps, float* y, int dim, long rows, int groups,
                 long split, long period);
bool ln_affine(const float* x, const float* w, const float* b, float eps,
               float* y, int dim, long rows);
// Non-causal attention: q [batch, q_rows, dim] attends to k/v
// [batch, kv_rows, dim], independently per batch entry.
bool sdpa(const float* q, const float* k, const float* v, long q_rows,
          long kv_rows, int heads, int head_dim, float scale, float* out,
          int batch);
bool gated_add(const float* x, const float* add, const float* gate, float* y,
               int dim, long rows, int groups, long split, long period);
bool add(const float* a, const float* b, float* y, long total);
bool gelu_tanh(const float* x, float* y, long total);
// y[r*width + i] += bias[i] over `rows` rows.
bool bias_add(float* y, const float* bias, int width, long rows);
// hidden [channels, f, h, w] -> patches [tokens, channels*pt*ph*pw] with the
// Conv3d patch order (((c*pt+qt)*ph+qh)*pw+qw).
bool patchify(const float* hidden, float* patches, int channels, long f,
              long h, long w, int pt, int ph, int pw);
// As patchify but writes `out_stride` columns per token (zero-padding columns
// past channels*pt*ph*pw). Used when the patch embedding projection pads its
// block-quantized input width.
bool patchify_strided(const float* hidden, float* patches, int channels,
                      long f, long h, long w, int pt, int ph, int pw,
                      long out_stride);
// head [tokens, out_dim*pt*ph*pw] -> out [out_dim, f, h, w] with the head's
// column order ((qh*pw + qw)*out_dim + c).
bool unpatchify(const float* head, float* out, int out_dim, long f, long h,
                long w, int pt, int ph, int pw);
// As unpatchify but `head` holds only tokens [tok_start, tok_start+tok_count)
// and writes only those tokens' latent values.
bool unpatchify_range(const float* head, float* out, int out_dim, long f,
                      long h, long w, int pt, int ph, int pw, long tok_start,
                      long tok_count);
// Runtime low-rank LoRA on quantized base weights (factors stored FP16):
//   t [rows, rank] = x [rows, cols] @ down [rank, cols]^T
//   y [rows, out_rows] += scale * t [rows, rank] @ up [out_rows, rank]^T
// Fixed K accumulation order, no atomics: deterministic for a given input.
bool lora_down_f16(const float* x, const uint16_t* down_f16, float* t,
                   long rows, int cols, int rank);
bool lora_up_add_f16(const float* t, const uint16_t* up_f16, float* y,
                     long rows, int out_rows, int rank, float scale);

}  // namespace sonicboom::wan::cuda_dit
