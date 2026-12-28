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
//
// The implementation adapts the upstream ggml MMQ kernels (MIT); those
// imported files carry their own MIT copyright and permission notice, and the
// attribution is recorded in NOTICE.

#pragma once

#include <sonicboom/quant/quantized_tensor.h>

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

// SonicBoom-owned glue around the imported upstream MMQ kernels.  No ggml
// type or API appears here: the entry points take raw pointers, integer
// dimensions and a CUDA stream only.
//
// This is the batch (n >= 2) int8 tensor-core matmul for every quant format
// cuda_quant_matmul.cu routes through MMQ, and the quantizer that produces its
// block_q8_1_mmq activation.

namespace sonicboom::quant::cuda {

// The seven GGUF quant formats SonicBoom uses.
enum class MmqUpType : int {
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q5_0,
    Q8_0,
    Q4_0,
};

// Every device copy of a packed weight carries this zeroed tail.  The tiled
// kernels read whole 256-value K-iterations, so a row whose K is not a
// multiple of 256 over-reads up to four legacy blocks (4 * 34 = 136 bytes)
// past its last block; the tail keeps that read inside the allocation and
// finite.  upload_weight pads the production copies; the tuning probes pad
// theirs the same way.
inline constexpr size_t kMmqWeightTailPad = 256;

// One block_q8_1_mmq activation block: 128 int8 values (128 B) plus the
// transposed scale/sum payload padded to 16 B.
inline constexpr size_t kMmqQ8BlockBytes = 144;

// Number of block_q8_1_mmq elements an mmq_up_quantize[_scatter] output needs
// for K columns and ncols destination columns.  The kernel consumes whole
// 256-value K iterations, so an odd 128-value plane count gets one trailing
// zero plane (the quantize_scatter entry point zeroes it), and 128 blocks
// trail for the J_max column over-read.  K must be a multiple of 128.
inline size_t mmq_up_q8_blocks(int64_t K, int64_t ncols) {
    if (K <= 0 || ncols <= 0 || K % 128 != 0) return 0;
    const int64_t used = K / 128;
    const int64_t planes = used + (used & 1);
    return size_t(planes) * size_t(ncols) + 128;
}

// Probe-buffer allocation for the tuners that price candidates against
// synthetic weights (the per-shape tile sweep, the group split/use probes, the
// decode-family probes and the verify split probes).  Returns false on failure
// and leaves no CUDA error state behind, so the caller skips the candidate
// instead of launching against an unallocated buffer.  The test switch
// SONICBOOM_MMQ_TUNE_ALLOC_FAIL (set to a nonzero value) reports failure
// without allocating, exercising those skip paths.
bool mmq_probe_alloc_impl(void ** ptr, size_t bytes);

template <typename T>
bool mmq_probe_alloc(T ** ptr, size_t bytes) {
    void * p = nullptr;
    if (!mmq_probe_alloc_impl(&p, bytes)) {
        *ptr = nullptr;
        return false;
    }
    *ptr = static_cast<T *>(p);
    return true;
}

// Compute dst = weights @ dequant(y_q8).
//
//   weights: raw GGUF blocks, M rows x K columns (row stride K/qk blocks),
//            followed by kMmqWeightTailPad zeroed bytes (see above).
//   y_q8:    activation blocks in the upstream block_q8_1_mmq layout,
//            [K/128][n] blocks, followed by room for J_max (<= 128) trailing
//            blocks that the tiled kernel may read past the end of a row.
//   dst:     [M][n] float32, column-major: dst[i + j*M].
//
// Returns false for an unsupported type, malformed dimensions, or when the
// selected configuration uses the stream-K decomposition (the imported
// configuration table disables it, so this is a guard only).
// cfg selects a small-n tile configuration (0 is the imported table; see
// mmq_up_cfg_count/mmq_up_cfg_allowed).  It only takes effect for tile widths
// 8 and 16.
//
// split_k > 1 splits the K tiles into that many contiguous slices, runs the
// tile body per slice and sums the float partials in slice order.  The split
// is capped at the number of K tiles; 1 is the single-pass path.  The partial
// buffer is owned by this translation unit, reused across calls and sized for
// the largest call seen; it is not allocated on the single-pass path.
//
// bias/add are the optional write-back epilogue, applied with the output: the
// kernel writes dst = sum + bias[row], then + add[token*M + row], with one f32
// add each, in that order — the values the separate elementwise kernels would
// store, without their launches.  bias is a device [M] buffer (one value per
// output row) and add is a device [n][M] buffer in dst's layout.  They apply to
// the final output whether the shape runs one pass (added in the tile
// write-back) or split-K (added once in the partial-combine kernel).
bool mmq_up_matmul(const void * weights, MmqUpType type, const int32_t * y_q8,
                   float * dst, int64_t M, int64_t K, int64_t n,
                   cudaStream_t stream, int cfg = 0, int split_k = 1,
                   const float * bias = nullptr, const float * add = nullptr);

// SonicBoom: row-gathered matmul of the lm head.  dst is [n][M] position-major
// with M the compact output rows; compact row r reads weight row row_idx[r]
// (a device [M] table).  The tile body, configuration and split-K are the
// dense call's; each compact row's value is the dense row's value bit for bit.
// The last tile's padding rows read the last table entry and are not written,
// so M need not be a multiple of 128.  No bias/residual epilogue.
bool mmq_up_matmul_gather(const void * weights, MmqUpType type,
                          const int32_t * y_q8, float * dst, int64_t M,
                          int64_t K, int64_t n, const int * row_idx,
                          cudaStream_t stream, int cfg = 0, int split_k = 1);

// Quantize x [n][K] (row-contiguous, row stride K) into the upstream
// block_q8_1_mmq layout [K/128][n] blocks, with n blocks of trailing room for
// the J_max over-read.  K must be a multiple of 128; a K that is not a
// multiple of 256 needs its trailing zero plane handled by the caller (see
// mmq_q8_blocks / zero_pad_planes and mmq_up_q8_blocks).  The bytes written
// are the upstream quantize_mmq_q8_1 output for the same input.
bool mmq_up_quantize(const float * x, int32_t * y_q8, int64_t K, int64_t n,
                     MmqUpType type, cudaStream_t stream);

// Quantize n_rows source rows [n_rows][K] (row stride K) once and scatter each
// to n_used destination columns given by the device table
// ids[row*n_used + slot]; the output is the upstream block_q8_1_mmq layout
// [K/128][n_dst] blocks.  The caller sizes y_q8 with mmq_up_q8_blocks(K,
// n_dst): an odd 128-value plane count gets its trailing zero plane zeroed
// here, and 128 blocks trail for the J_max over-read.  K must be a multiple
// of 128.
bool mmq_up_quantize_scatter(const float * x, int32_t * y_q8, int64_t K,
                             int64_t n_rows, int64_t n_dst, const int32_t * ids,
                             int64_t n_used, MmqUpType type,
                             cudaStream_t stream);

// Token-grouped MoE matmul for a resident expert pool on one launch per
// projection: expert e's weights live at weights + e*slot_stride_bytes (M rows
// x K columns, row stride K/qk blocks, with a zeroed tail after the last
// expert), and the y_q8 activation columns are sorted by expert:
// expert_bounds[e]..expert_bounds[e+1]-1 name the columns of expert e, and
// ids_dst[col] maps a sorted column back to its output row index in dst.
// dst is [ncols_y][M] float32 (dst[ids_dst[col]*M + row]); columns past an
// expert's slice are not written, so the caller handles entries the expert
// pool cannot serve.  ncols_max bounds the largest expert slice (the launch
// grid covers it); ncols_opt is the width the tile selection optimizes for.
// Returns false for unsupported types, malformed dimensions, or when a
// configuration selects stream-K.
bool mmq_up_moe_matmul(const void * weights, MmqUpType type,
                       const int32_t * y_q8, float * dst,
                       const int32_t * ids_dst, const int32_t * expert_bounds,
                       int64_t M, int64_t K, int64_t ncols_y,
                       int64_t ncols_max, int64_t ncols_opt,
                       int64_t n_experts, int64_t slot_stride_bytes,
                       cudaStream_t stream, int cfg = 0);

// CLO Level 2 batched MMQ mega-kernel: for one 128-row output tile per block,
// compute gate = W_gate @ y_q8, up = W_up @ y_q8, combine act(gate) * up
// (act = gelu_fp16 when `gelu`, else silu) and quantize the result into
// block_q8_1_mmq.  The f32 gate/up intermediates stay in shared memory.
//
//   gate_weights / up_weights: raw GGUF blocks, M rows x K columns, padded
//     like the weights passed to mmq_up_matmul.
//   y_q8:  activation blocks [K/128][n] (same pointer layout mmq_up_matmul
//     takes), with the same trailing room; n is 1..8.
//   y_out: [M/128][n] block_q8_1_mmq blocks, index block*n + token; the scale
//     layout is `ds` (0 = D4, 1 = DS4).
//   M = output rows of each projection (a multiple of 128), K = input width
//     (a multiple of 256).
//
// The bytes written are identical to the unfused sequence matmul(gate),
// matmul(up), then the MMQ activation quantize for the same inputs (the fused
// kernel runs the table's per-output arithmetic at CFG 6, which is bit-neutral
// for the supported types, and the same quantizer).  Returns false without
// launching when a type, layout or shape is unsupported; the caller then runs
// the unfused path.
bool mmq_up_fused_gate_up_act(const void * gate_weights, MmqUpType gate_type,
                              const void * up_weights, MmqUpType up_type,
                              const int32_t * y_q8, int32_t * y_out,
                              int64_t M, int64_t K, int64_t n, int ds,
                              bool gelu, cudaStream_t stream);

// Raise the fused MMQ kernels' dynamic shared-memory limit once before graph
// capture; called from mmq_up_warm even when the debug config skips tuning.
void fused_gate_up_act_mmq_grant();
void fused_proj_residual_norm_mmq_grant();

// CLO Level 3 batched-MMQ mega-kernel: one projection over the pre-quantized
// activation y_q8 writes both the residual stream y_out = W @ y_q8 + bias +
// residual (f32, [M]) and yq_out = quantize_mmq_q8_1(rms_norm(y_out,
// norm_weight, eps)) ([M/128] block_q8_1_mmq blocks, scale layout norm_ds =
// 0 D4 / 1 DS4 / 2 D4_Q8_1).  bias and norm_weight are optional (nullptr =>
// none / unit).  M must be a multiple of 128, K a multiple of 256; the
// projection runs the imported tile body at J = 8, CFG = 6, split 1.  The
// outputs are bit-identical to the unfused matmul + rms_norm_quantize pair
// when the shape's pinned config/split-K is bit-neutral with that geometry.
// Returns false without launching when a type, layout or shape is unsupported
// or the pinned config would diverge; the caller then runs the unfused path.
bool mmq_up_fused_proj_residual_norm(
    const void * weights, MmqUpType type, const int32_t * y_q8,
    const float * bias, const float * residual, const float * norm_weight,
    int64_t M, int64_t K, float eps, int norm_ds, float * y_out,
    int32_t * yq_out, cudaStream_t stream);

// Test-only helpers.  These query the imported configuration table; they do
// not launch anything.
//
// True when the imported kernel has a configuration for this tile width that
// fits the current device's shared-memory limit (the same test the launcher
// applies before choosing J).
bool mmq_up_j_allowed(MmqUpType type, int64_t M, int J);

// The tile width the launcher would choose for an n-column call, or 0 when no
// configuration fits.
int mmq_up_selected_j(MmqUpType type, int64_t M, int64_t n);

// The number of selectable tile configurations, including the table (index 0).
int mmq_up_cfg_count();

// True when the configuration reproduces the imported table's output bit for
// bit for this type at every tested shape and n <= 16.  A configuration that
// does not is never selected.
bool mmq_up_cfg_neutral(MmqUpType type, int cfg);

// True when the kernel has a configuration for this tile width, the selected
// configuration is neutral, and it fits the device shared-memory limit.
bool mmq_up_cfg_allowed(MmqUpType type, int64_t M, int J, int cfg);

// The (I, nthreads) pair a configuration selects.
void mmq_up_cfg_dims(MmqUpType type, int64_t M, int J, int cfg,
                     int * I, int * nthreads);

// The pinned small-n choice for one (type, rows, cols) shape: the tile
// configuration for tile width 8 (n <= 8) and 16 (n = 9..16), and the split-K
// count.  The split count comes from the warm-up's measured table (1, 2 or 4);
// the defaults 1/0/0 mean "not tuned".
struct MmqUpPin {
    int split_k = 1;
    int cfg_j8  = 0;
    int cfg_j16 = 0;
};
MmqUpPin mmq_up_pin_for(MmqUpType type, int64_t M, int64_t K);

// Test hook: install one shape's pin directly, without running the warm-up.
void mmq_up_pin_set_for_test(MmqUpType type, int64_t M, int64_t K,
                             MmqUpPin pin);

// Measure (or load from the tune file) the pinned choice for every distinct
// quantized projection shape, largest first.  Every shape is resolved: the
// plan reads the pins before generation, so none may be left for a decode
// step to decide.  A time budget switches the shapes it has not reached to a
// reduced candidate set; each still stores a record.  Synthetic zeroed weights
// of the real shapes.  build_id keys the stored records.
void mmq_up_warm(const QuantizedTensor * const * weights, size_t count,
                 const char * build_id);

// One projection of a sibling group (see mmq_up_group_matmul).
struct MmqGroupMember {
    const void *  x;              // weight blocks, M rows x K columns
    const int32_t * y;            // the shared activation's blocks
    float *       dst;            // [M][n] float32, column-major
    const float * bias;           // optional [M] write-back epilogue
    const float * add;            // optional [n][M] residual epilogue
    int nrows;                    // M
    int stride_col_dst;           // nrows for the dense layout
    int stride_row_x;             // K / qk
    int blocks_per_row;           // K / qk
};

// A group of sibling projections launched as one kernel.  All members read the
// same activation; each member's output rows are a run of blocks in the grid's
// x dimension, in member order.  ncols_dst is n and ncols_y is the activation's
// block-row stride (also n for a decode/verify step).  tile_prefix, rows_prefix,
// total_rows and part are completed by mmq_up_group_matmul; the caller need not
// fill them.  nsplit is the group's split count (1 is the single-pass path) and
// selects the [nsplit][n][total_rows] partial buffer the launcher supplies.
struct MmqGroupArgs {
    int            n_members;      // 2 or 3
    MmqGroupMember m[3];
    int            tile_prefix[4];
    int            rows_prefix[4];
    int            total_rows;
    int            nsplit;
    float *        part;
    int            ncols_dst;
    int            ncols_y;
};

// dst[k] = weights[k] @ dequant(y_q8) for every member, in one launch: each
// member runs the same tile body as mmq_up_matmul with the tile configuration
// the imported table selects for the shared column count.  The members must
// use formats and shapes this device serves (rows a multiple of 128, K a
// multiple of 128) and their configurations must agree on the block shape.
// Returns false when the group is not launchable; the caller then runs the
// members' separate matmuls.  The epilogue values are the ones mmq_up_matmul
// produces.
bool mmq_up_group_matmul(const MmqGroupArgs & args, const MmqUpType * types,
                         cudaStream_t stream);

// Test-only: launch a group with an explicit split count, bypassing the
// warm-up pin.  The private tests use it to check the grouped launch against
// the members' separate matmuls at each split count.
// Test-only: `cfg` selects one of the small-n tile configurations (0 is the
// deployed default geometry) so the identity test can compare them.  With
// `strict_cfg` the launch fails instead of falling back when the requested
// configuration is not launchable on this device, so a comparison cannot pass
// on a configuration that never ran.
bool mmq_up_group_matmul_split(const MmqGroupArgs & args,
                               const MmqUpType * types, int split_k,
                               cudaStream_t stream, int cfg = 0,
                               bool strict_cfg = false);

// Raise the group kernels' dynamic shared-memory limit for every tile width
// they can be launched with, for the closed set of format tuples this build
// instantiates.  Called once at warm-up; returns false for a tuple with no
// instantiation.
bool mmq_up_group_warm(const MmqUpType * types, int n_members);

// The group's split-K count, as measured (or loaded) by
// mmq_up_group_warm_split: 1 is the single-pass path.  mmq_up_group_matmul
// applies it itself.
int mmq_up_group_split_for(const MmqUpType * types, const int64_t * rows,
                           int n_members, int64_t cols);

// Measure (or load from the tune file) one sibling group's split-K count: the
// same S in {1, 2, 4} table, cost rule and row-count probes the per-shape
// choice uses, timed over the group launch.  The members must share one
// column count and be launchable as a group.  build_id keys the record.
void mmq_up_group_warm_split(const MmqUpType * types, const int64_t * rows,
                             int n_members, int64_t cols, const char * build_id);

// True when this group runs as one launch at this column count; false when the
// members run as separate launches.  The decision is numerics-neutral: the
// separate path runs every member at the group's split count, so both paths
// write bit-identical columns.  It is read from the table mmq_up_group_warm_use
// resolves at load, in two column-count buckets (n <= 16, n > 16).  The
// SONICBOOM_MMQ_GROUP switch ("0" separate, "1" grouped) overrides the table.
bool mmq_up_group_use(const MmqUpType * types, const int64_t * rows,
                      int n_members, int64_t cols, int64_t n);

// Measure (or load) the grouped-vs-separate decision for both buckets: the
// group launch at n in {1, 8, 16} and at one prefill microbatch against the
// members' separate launches at the same split count, 3 warm-ups and 7 timed
// repetitions each, median; the group runs when its total is not larger.  The
// members must share one column count and be launchable as a group.  build_id
// keys the record.  A no-op when SONICBOOM_MMQ_GROUP is set.
void mmq_up_group_warm_use(const MmqUpType * types, const int64_t * rows,
                           int n_members, int64_t cols, const char * build_id);

}  // namespace sonicboom::quant::cuda
