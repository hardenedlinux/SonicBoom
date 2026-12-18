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

// CUDA kernels for the Qwen4 (qwen4exp) operator families: hyper-connections
// (hc_*), the PLE in-memory n-gram layer, and the QSA indexer + selected
// attention. The arithmetic mirrors the CPU references in
// core/src/planner/sonic_backend.cpp; the reductions use the device's
// ReduceMode with one fixed order and no fast-math, so a result does not
// depend on the launch shape.
//
// Every pointer names device memory. `weight`-style host spans are uploaded on
// first use and cached by (pointer, byte size), as elsewhere in nn::cuda: a
// weight buffer's contents must not change, and its address must not be reused,
// while the process runs. The entry points launch on sonicboom's current CUDA
// stream and do not synchronize with the host.
//
// The declarations use only Layer 2 types plus raw pointers that name device
// memory — no CUDA, c10 or native-torch types appear here. The kernels live in
// core/src/nn/cuda_qwen4.cu and are only linked when the build is configured
// with SONICBOOM_USE_CUDA=ON.

#include <cstdint>
#include <span>

namespace sonicboom::nn::cuda {

// --- Hyper-connections ------------------------------------------------------

// out[(r*streams + s)*dim + i] = x[r*dim + i] for r < rows, s < streams.
bool hc_init_dev(const float* x, float* out, int rows, int dim, int streams);

// Per-stream grouped RMSNorm: y[(r*streams + s)*dim + i] =
//   (x_s[i] / sqrt(mean(x_s^2) + eps)) * weight[s*dim + i]
// for each row r and stream s. `weight` carries streams*dim floats.
bool hc_group_norm_dev(std::span<const float> weight, const float* x,
                       float eps, float* y, int rows, int streams, int dim);

// y[r*dim + i] = alpha * sum_{s=0}^{streams-1} x[(r*streams+s)*dim+i] *
//                                             sig[(r*streams+s)*dim+i]
// summed in ascending s. `x` is [rows, streams*dim], `sig` the same shape,
// `y` is [rows, dim].
bool hc_mix_reduce_dev(const float* x, const float* sig, float* y, int rows,
                       int dim, int streams, float alpha);

// y[(r*streams+s)*dim+i] = x[...] + block_out[r*dim+i] *
//                          2*sigmoid(inject[r*streams+s] * alpha)
bool hc_combine_dev(const float* x, const float* block_out,
                    const float* inject, float* y, int rows, int dim,
                    int streams, float alpha);

// Fused combine + per-stream grouped RMSNorm: computes the hc_combine_dev
// values into `y` and the hc_group_norm_dev normalization of those values into
// `xn` in one pass over each [stream, dim] slice. Bit-identical to the two
// calls in sequence (same arithmetic, same reduction tree); the stream is
// re-read from shared memory instead of global memory. `dim * 4` bytes of
// dynamic shared memory are used, so `dim` must keep it within the 48 KiB
// default limit.
bool hc_combine_norm_dev(std::span<const float> weight, const float* x,
                         const float* block_out, const float* inject, float eps,
                         float* y, float* xn, int rows, int dim, int streams,
                         float alpha);

// y = sigmoid(gate * alpha); out[r*dim+i] = sum_s x[...] * y[...] in
// ascending s — the hc_sigmoid_reduce kernel folds the mixer's sigmoid and
// weighted stream reduction into one launch. `x` and `gate` are
// [rows, streams*dim], `out` is [rows, dim].
bool hc_sigmoid_reduce_dev(const float* x, const float* gate, float* y,
                           int rows, int dim, int streams, float alpha);

// Scale + SiLU + q8_1 quantize: v = silu(x * alpha), then the q8_1 blocks
// (amax/127, one warp per 32-block) into `yq`, which points to `nblocks`
// quant::cuda::BlockQ8_1 records (36 bytes each). Bit-identical to
// scale_dev + silu_dev + quantize_q8_1_dev. `x` carries nblocks*32 floats.
bool hc_scale_silu_quant_dev(const float* x, float alpha, void* yq,
                             int nblocks);

// --- MTP tower --------------------------------------------------------------

// Interleave the normalized embedding and hidden rows for the MTP entry
// projection: for row r and stream s, `xcat[(r*streams + s)*2*dim + i]` is
// `e_norm[r*dim + i]` for i < dim and `h_norm[(r*streams + s)*dim + (i-dim)]`
// for i >= dim. `e_norm` is [rows, dim], `h_norm` is [rows, streams*dim],
// `xcat` is [rows, streams, 2*dim]. A pure copy (no arithmetic).
bool mtp_concat_dev(const float* e_norm, const float* h_norm, float* xcat,
                    int rows, int dim, int streams);

// --- PLE (per-layer token embedding block) ----------------------------------

// Per (row, stream): the normalized key and query dot product, the signed-magnitude
// gate and its sigmoid, and the conv-normed gated value:
//   key_n_s  = rms_norm(key_s, key_norm_s)
//   query_s  = rms_norm(hidden_s, query_norm_s)
//   sv       = (sum_i key_n_s[i] * query_s[i]) * inv_sqrt_d
//   sigma_s  = sigmoid(sign(sv) * sqrt(max(|sv|, 1e-6)))
//   norm_s   = rms_norm(value * sigma_s, conv_norm_s)
// `key` is [rows, streams*dim], `hidden` [rows, streams*dim], `value` [rows,
// dim]; `sigma` is [rows, streams], `normalized` [rows, streams*dim].
// `inv_sqrt_d` is 1/sqrt(dim) computed on the host. Each of the three norm
// weight spans carries streams*dim floats.
bool ple_norm_gate_dev(const float* key, const float* hidden, const float* value,
                       std::span<const float> key_norm,
                       std::span<const float> query_norm,
                       std::span<const float> conv_norm, float eps,
                       float inv_sqrt_d, float* sigma, float* normalized,
                       int rows, int dim, int streams);

// The dilated causal convolution over the padded history (history rows, then
// this call's normalized rows) with SiLU, added to the gated value and the
// residual: out[r, c] = hidden[r, c] + value[r, c%dim] * sigma[r, c/dim] +
// silu(conv[r, c]), with conv[r, c] = sum_k conv_w[c*kernel + k] *
// padded[hist_rows + r - (kernel-1-k)*dilation, c]. `hist` is [hist_rows,
// streams*dim] (may be null when (kernel-1)*dilation == 0); `conv_w` carries
// kernel * streams * dim floats. `out` has [rows, streams*dim] floats.
bool ple_conv_out_dev(const float* hidden, const float* value,
                      const float* sigma, const float* normalized,
                      const float* hist, std::span<const float> conv_w,
                      float* out, int rows, int dim, int streams, int kernel,
                      int dilation);

// Advance the convolution history by `rows` rows of `normalized` (the last
// hist_rows rows of (hist ++ normalized)). In place; `normalized` is not
// modified. No-op when hist_rows == 0.
bool ple_hist_update_dev(float* hist, const float* normalized, int rows,
                         int hist_rows, int hc_dim);

// --- QSA (indexer + selected attention) -------------------------------------

// Update the raw-key ring and the pooled keys for rows starting at `start`.
// Each row r (p = start + r) lands in raw slot p % pool; when it completes the
// pool (slot == pool - 1) the pool's mean is RMSNormed with `k_norm`, rotated
// with NEOX RoPE at position (p / pool) * pool over `rot_dims` leading values,
// and stored into pooled[(p/pool)*key_len ..]. `k_raw` is [rows, key_len];
// `raw` [pool, key_len]; `pooled` [max_pools, key_len]. `k_norm` carries
// key_len floats.
bool qsa_pool_update_dev(const float* k_raw, float* raw, float* pooled,
                         std::span<const float> k_norm, float eps,
                         uint64_t start, int rows, int key_len, int pool,
                         int max_pools, float rope_base, int rot_dims);

// Score and select one row's pools: for row r (p = start + r) every visible
// complete pool g < nv = min((p+1)/pool, max_pools) is scored
// sum_{h} max(0, q_h . pooled[g]) / sqrt(key_len) with double accumulators;
// n_top = min(nv, top_k/pool) pools are selected (score descending, index
// ascending) and written in ascending order into sel_pools[r*max_sel ..].
// n_sel_top[r] receives the count. When n_top == nv the selection is
// 0..nv-1 without scoring; when n_top == 0 nothing is written. `key_scores`
// and `key_ids` are scratch of [rows, pad] floats/ints used only by rows that
// rank (either may be null when no row ranks); `pad` is a power of two >=
// nv_max. `q_roped` is [rows, idx_heads, key_len]; `pooled` is
// [max_pools, key_len].
bool qsa_select_dev(const float* q_roped, const float* pooled,
                    float* key_scores, int* key_ids, int* sel_pools,
                    int* n_sel_top, uint64_t start, int rows, int idx_heads,
                    int key_len, int pool, int top_k, int max_pools,
                    int nv_max, int max_sel, int pad);

// Selected-cell GQA attention over the KV cache. For row r (p = start + r)
// the selected cells are the cells of each selected pool (ascending pool
// order), then the tail cells gcur*pool + c for c < (p+1)%pool where
// gcur = p/pool; cell x reads cache slot x % n_slots. `q_in` is
// [rows, n_heads_q, head_dim]; k_cache/v_cache hold slots of
// [n_heads_kv, head_dim] in the F32, F16 or Q8 (int8 + trailing f32 scale)
// layout; `out` is [rows, n_heads_q, head_dim]. `max_cells` is the shared
// score buffer width (>= max_sel*pool + pool) and must satisfy
// 4*max_cells*4 bytes <= the kernel's shared-memory limit.
bool qsa_attention_dev(const float* q_in, const void* k_cache,
                       const void* v_cache, bool kv_f16, bool kv_q8,
                       int head_dim, const int* sel_pools,
                       const int* n_sel_top, float* out, uint64_t start,
                       int rows, int n_heads_q, int n_heads_kv, int pool,
                       int max_sel, int max_cells, uint64_t n_slots,
                       float attn_scale);

} // namespace sonicboom::nn::cuda
