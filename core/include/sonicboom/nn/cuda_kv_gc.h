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

// CUDA device kernels for generational KV cache GC (gkvgc).
//
// These entry points operate on raw DEVICE pointers and take the stream as an
// opaque `void*` (a cudaStream_t) so this header stays free of CUDA runtime
// types, per the Layer 2 boundary. They are only linked when the build is
// configured with SONICBOOM_USE_CUDA=ON.

#include <cstdint>

#include <sonicboom/planner/kv_cache.h>

namespace sonicboom::nn::cuda {

// Record one query row (post-RoPE, [n_heads_q * head_dim] floats) into the
// per-layer observation ring `obs_q` ([obs_window, row_elems] floats) at slot
// `*pos % obs_window`. `pos` is a device pointer (the logical position slot),
// so the copy is CUDA-Graph-capturable (the ring index is read on device).
bool kv_gc_record_q_dev(float* obs_q, const float* q,
                        const uint64_t* pos, uint32_t obs_window,
                        uint32_t row_elems, void* stream);

// Record `rows` consecutive query rows `q` ([rows, row_elems] floats) starting
// at logical position `*pos_start` (device pointer) into the observation ring:
// row r lands at slot (pos_start + r) % obs_window.
bool kv_gc_record_q_rows_dev(float* obs_q, const float* q,
                             const uint64_t* pos_start, uint32_t rows,
                             uint32_t obs_window, uint32_t row_elems,
                             void* stream);

// Score the old generation [n_sink, kv_len - n_young) against the observation
// ring:
//   obs_q   [n_obs, n_heads_q, head_dim] fp32 device
//   k_cache [n_slots, n_heads_kv, kv_row_bytes(dtype, head_dim)] device
//   old_scores [old_len] fp32 device output, old_len = kv_len - n_sink - n_young
//   partial_scratch: device workspace of at least
//                    n_obs * n_heads_q * (kv_len + old_len) floats
// For each observation w and query head hq (kv head hq * n_heads_kv /
// n_heads_q), computes logits = dot(obs_q[w,hq], K[s,hkv]) * scale over
// s in [0, kv_len), a numerically stable softmax over s, and sums the
// resulting probabilities for old slots into old_scores[s - n_sink].
// Deterministic: the reduction order over (w, hq) is fixed.
bool kv_gc_score_old_dev(const float* obs_q, const void* k_cache,
                         planner::KvDtype dtype, uint64_t kv_len,
                         uint64_t n_slots, uint64_t n_sink, uint64_t n_young,
                         uint32_t n_obs, uint32_t n_heads_q,
                         uint32_t n_heads_kv, uint32_t head_dim, float scale,
                         float* old_scores, float* partial_scratch,
                         void* stream);

// Compact one KV buffer in place: rows [0, new_len) become rows
// src[keep_map[i]] (keep_map has new_len uint32 device entries), using
// `scratch` (device, at least new_len * row_bytes) as the gather target before
// copying scratch back into `buf`. `row_bytes` is the full per-slot row
// (n_heads_kv * kv_row_bytes(dtype, head_dim)); vectorized when it is a
// multiple of 16 bytes. Runs on `stream`; no host sync.
bool kv_gc_compact_rows_dev(void* buf, void* scratch,
                            const uint32_t* keep_map, uint64_t new_len,
                            uint64_t row_bytes, void* stream);

}  // namespace sonicboom::nn::cuda
