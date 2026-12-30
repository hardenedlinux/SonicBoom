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

// Internal device API of the training graph executor. Buffers are opaque
// device handles (uint64_t), so this header carries no CUDA type; the
// implementation lives in device_graph_kernels.cu and is compiled only when
// SONICBOOM_USE_CUDA is on.
//
// Every kernel runs on the current SonicBoom stream. Shape/stride arrays are
// host memory: they are small, per-node, and read at launch, not in-kernel.

#include <cstdint>

namespace sonicboom::training::detail {

using DevBuf = std::uint64_t;

// --- buffers ----------------------------------------------------------------

DevBuf dev_alloc(std::uint64_t bytes);
void dev_free(DevBuf buf);
bool dev_upload(DevBuf dst, const void* src, std::uint64_t bytes);
bool dev_download(DevBuf src, void* dst, std::uint64_t bytes);
bool dev_zero(DevBuf dst, std::uint64_t bytes);
bool dev_copy(DevBuf dst, DevBuf src, std::int64_t n);
// Wait for every kernel submitted on the current stream.
bool dev_sync();
// The device's free and total memory in bytes; false without CUDA.
bool dev_memory_info(std::uint64_t* free_bytes, std::uint64_t* total_bytes);

// The executor's private stream: one non-blocking stream per compiled graph,
// pushed as the thread's current stream for the duration of a run. Work that
// belongs to one graph is then ordered on one stream and the node launches can
// be captured (the legacy default stream cannot).
std::uint64_t dev_stream_create();
void dev_stream_destroy(std::uint64_t stream);
// Set the calling thread's current stream; returns the previous one.
std::uint64_t dev_stream_push(std::uint64_t stream);
void dev_stream_pop(std::uint64_t previous);
// The calling thread's current stream, as a handle (for a kernel provider that
// runs on the same stream outside this file).
std::uint64_t dev_stream_current();

// --- step capture -----------------------------------------------------------
// Begin/end a capture of the node launches of one step on the current stream.
// The captured region must not allocate or free device memory: every buffer is
// a compile-time allocation, and the few kernels that need scratch take it from
// the executor. `*exec_out` receives an instantiated graph to replay with
// dev_graph_launch; dev_graph_free releases it. All are no-ops returning false
// when the runtime refuses to capture on the current stream.
bool dev_capture_begin();
bool dev_capture_end(void** exec_out);
bool dev_graph_launch(void* exec);
void dev_graph_free(void* exec);

// --- forward ----------------------------------------------------------------

// out[r, :] = table[ids[r], :]; ids is int32, rows == number of ids. With
// `table_bf16`, the table is bfloat16 storage (a frozen embedding table bound
// in its storage dtype) and is widened on load, exactly.
bool graph_index_select(DevBuf out, DevBuf table, DevBuf ids, std::int64_t rows,
                        std::int64_t dim, bool table_bf16 = false);
// With `b_bf16`, B is bfloat16 storage (a frozen weight bound in its storage
// dtype) and is widened on load; the values are exactly the float32 form.
bool graph_matmul(DevBuf c, DevBuf a, DevBuf b, std::int64_t m,
                  std::int64_t k, std::int64_t n, bool b_bf16 = false);
// c[m, n] = a[m, k] @ b[n, k]^T (B row-major [n, k]); b_bf16 widens the table.
bool graph_matmul_nt(DevBuf c, DevBuf a, DevBuf b, std::int64_t m,
                     std::int64_t k, std::int64_t n, bool b_bf16 = false);
bool graph_bmm(DevBuf c, DevBuf a, DevBuf b, std::int64_t batch,
               std::int64_t m, std::int64_t k, std::int64_t n);
// Forward-mode GEMM/BMM: f32 accumulation in ascending k order (independent of
// M/N/bucket), used only by Forward-mode graphs. `bias` is 0 for none;
// otherwise `bias_full` selects a [m, n] bias over a per-column [n] bias.
// `use_tf32` selects the TF32 tensor-core GEMM for the A-row-major /
// B-transposed form; every other transposition, and the strict fidelity
// profile, stays on the FP32 tiled kernel. `b_bf16` marks B as bfloat16
// storage (a frozen weight bound in its storage dtype); both the tensor-core
// and tiled kernels widen it on load, and the widened values are exactly the
// float32 form, so the product is unchanged.
bool graph_gemm(DevBuf c, DevBuf a, DevBuf b, DevBuf bias, std::int64_t m,
                std::int64_t k, std::int64_t n, bool trans_a, bool trans_b,
                float alpha, float beta, bool bias_full, bool use_tf32,
                bool b_bf16 = false);
// Fused sibling NT GEMM: two or three float32 projections of one A[m, k]
// onto independent transposed weights Bk[nk, k] into independent results
// Ck[m, nk] in one launch (the FuseSiblingLinearPass form). Each member is
// computed with the same tile geometry and K order as graph_gemm, so its
// output is bit-identical to the standalone launch.
bool graph_gemm_sibling(int sibling_count, DevBuf c0, DevBuf c1, DevBuf c2,
                        DevBuf a, DevBuf b0, DevBuf b1, DevBuf b2,
                        DevBuf bias0, DevBuf bias1, DevBuf bias2,
                        std::int64_t m, std::int64_t k, std::int64_t n0,
                        std::int64_t n1, std::int64_t n2, float alpha,
                        float beta, int bias_full0, int bias_full1,
                        int bias_full2, bool use_tf32);

// One-time kernel setup that must not run inside a stream capture (the
// shared-memory opt-in of the tensor-core tiles). The graph compiler calls
// it before the first launch of a compiled graph.
void graph_forward_init();
bool graph_bmm_f32(DevBuf c, DevBuf a, DevBuf b, std::int64_t batch,
                   std::int64_t m, std::int64_t k, std::int64_t n,
                   bool trans_b);
// out[r, :] = table[ids[r], :] with int32 ids (the forward Embedding node).
// With `table_bf16`, the table is bfloat16 storage and is widened on load.
bool graph_embedding(DevBuf out, DevBuf ids, DevBuf table, std::int64_t rows,
                     std::int64_t dim, bool table_bf16 = false);
// `src_strides[d]` is the source's stride along output axis d; out_dims is
// the output shape (rank entries).
bool graph_permute(DevBuf out, DevBuf in, const std::int64_t* src_strides,
                   std::int64_t rank, std::int64_t out_numel,
                   const std::int64_t* out_dims);
bool graph_softmax(DevBuf out, DevBuf in, std::int64_t rows,
                   std::int64_t cols);
// y = x * rsqrt(mean(x^2) + eps) * w, with w a device buffer of `dim` floats.
bool graph_rms_norm(DevBuf out, DevBuf x, DevBuf w, std::int64_t rows,
                    std::int64_t dim, float eps);
// In-place GPT-NeoX rotation of [rows, heads * head_dim]; row r sits at
// position pos0 + r.
bool graph_rope_inplace(DevBuf x, std::int64_t rows, std::int64_t heads,
                        std::int64_t head_dim, std::uint64_t pos0,
                        float theta_base, float freq_scale,
                        std::int64_t rot_dims = 0);
bool graph_silu_mul(DevBuf out, DevBuf g, DevBuf u, std::int64_t n);
// out = max(in, 0) elementwise, with the CPU interpreter's rounding-free
// semantics (a negative zero becomes +0).
bool graph_relu(DevBuf out, DevBuf in, std::int64_t n);
// Mean negative log-likelihood over rows; targets is int32, loss one float.
// `scratch` is a device buffer of at least `rows` floats; the caller owns it so
// a step can be captured (a per-call allocation would be illegal in a graph).
bool graph_cross_entropy(DevBuf loss, DevBuf logits, DevBuf targets,
                         std::int64_t rows, std::int64_t cols, DevBuf scratch);
// Chunked language-model head loss: hidden [rows, hidden_dim] @ emb^T
// [hidden_dim, vocab] is projected `chunk_t` rows at a time into the scratch
// logits buffer (at `logits_off`) and reduced immediately, so no [rows,
// vocab] tensor exists. The per-row losses live at `row_loss_off` in scratch
// (rows floats). `emb` may be bfloat16 storage. `use_tf32` selects the TF32
// GEMM for the projection; otherwise the deterministic double-accumulation
// NT kernel runs.
bool graph_lm_head_loss(DevBuf loss, DevBuf hidden, DevBuf emb, DevBuf targets,
                        std::int64_t rows, std::int64_t hidden_dim,
                        std::int64_t vocab, std::int64_t chunk_t,
                        DevBuf scratch, std::uint64_t row_loss_off,
                        std::uint64_t logits_off, bool use_tf32,
                        bool emb_bf16);
// The adjoint of graph_lm_head_loss: d_hidden [rows, hidden_dim] written in
// full. The seed is a one-element float32 device buffer; scratch holds the
// valid-row count at offset 0 and the chunk logits/dlogits buffer at
// `logits_off`. No embedding gradient is produced (the tied table is frozen).
bool graph_lm_head_loss_bwd(DevBuf d_hidden, DevBuf hidden, DevBuf emb,
                            DevBuf targets, DevBuf seed, std::int64_t rows,
                            std::int64_t hidden_dim, std::int64_t vocab,
                            std::int64_t chunk_t, DevBuf scratch,
                            std::uint64_t logits_off, bool use_tf32,
                            bool emb_bf16);

// out = a + b and out = a * b with numpy broadcasting. `a_strides`/`b_strides`
// are aligned to the output rank, 0 on broadcast axes.
bool graph_add(DevBuf out, DevBuf a, DevBuf b, const std::int64_t* a_strides,
               const std::int64_t* b_strides, const std::int64_t* out_dims,
               std::int64_t rank, std::int64_t out_numel);
bool graph_mul(DevBuf out, DevBuf a, DevBuf b, const std::int64_t* a_strides,
               const std::int64_t* b_strides, const std::int64_t* out_dims,
               std::int64_t rank, std::int64_t out_numel);
// Sum over the axes whose bit is set in `axes_mask`; out is the tensor
// table's result shape (rank-lowering when keepdims == 0).
bool graph_reduce_sum(DevBuf out, DevBuf in, const std::int64_t* in_dims,
                      const std::int64_t* in_strides,
                      const std::int64_t* out_dims, std::int64_t rank,
                      std::uint64_t axes_mask, std::int64_t out_numel);

// One AdamW update written as a pure function: new param/m1/m2 into the three
// output buffers, `step` is a one-element int32 device buffer (1-based).
bool graph_adamw_step(DevBuf param_out, DevBuf m1_out, DevBuf m2_out,
                      DevBuf param, DevBuf grad, DevBuf m1, DevBuf m2,
                      std::int64_t n, DevBuf step, float lr, float beta1,
                      float beta2, float eps, float weight_decay);

// The lr-input form of the same update: the learning rate is read from a
// one-element float32 device buffer instead of the host scalar, so it never
// crosses to the host (a schedule can change it every step without a sync).
bool graph_adamw_step_lr(DevBuf param_out, DevBuf m1_out, DevBuf m2_out,
                         DevBuf param, DevBuf grad, DevBuf m1, DevBuf m2,
                         std::int64_t n, DevBuf step, DevBuf lr,
                         float beta1, float beta2, float eps,
                         float weight_decay);

// The packed-parameter optimizer update over contiguous parameter, gradient,
// moment-one and moment-two arrays of N float32 elements each, laid out in
// the same order (the state store's packed groups). INV is the reciprocal of
// the macro-batch's labelled-token count: the norm, the clip decision and the
// AdamW pass all read the mean gradient G*INV, exactly as the traced
// optimizer's scale-then-clip order does. The gradient norm is one
// deterministic lane reduction over the whole packed accumulator, the clip
// scale is decided by one thread, and one elementwise pass applies the AdamW
// update and zeroes the accumulator. SCRATCH holds at least two floats (the
// squared norm and the scale) and is reused across steps. With
// grad_norm_out non-null the call synchronizes and returns the norm.
bool packed_adamw(DevBuf p, DevBuf g, DevBuf m1, DevBuf m2, std::int64_t n,
                  std::int32_t step, float lr, float beta1, float beta2,
                  float eps, float weight_decay, float inv, float max_norm,
                  DevBuf scratch, float* grad_norm_out);

// Global-norm clipping. graph_sumsq_acc adds sum(x^2) over N float32 elements
// into ACC, a one-element double device buffer the caller has zeroed; the
// block sums are combined with double atomics, so the accumulation is one pass
// over the data. graph_scale_copy writes out = in * scale; with scale == 1.0
// it copies the values exactly.
bool graph_sumsq_acc(DevBuf acc, DevBuf x, std::int64_t n);
bool graph_scale_copy(DevBuf out, DevBuf in, std::int64_t n, double scale);

// --- forward-mode primitives (round 25) -------------------------------------

// Grouped 1-D convolution, NCL layout. `bias` may be 0 (no bias). The
// accumulation runs in a fixed (channel, tap) order in float.
// `use_tf32` runs the convolution as a TF32 implicit GEMM (one group per
// block index); the strict profile keeps the direct FP32 kernel.
// `compensated` runs the direct kernel with Kahan compensation (one accumulator
// per output element, same ascending order); it never uses TF32.
bool graph_conv1d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias, std::int64_t B,
                  std::int64_t C, std::int64_t L, std::int64_t O,
                  std::int64_t K, std::int64_t Lout, std::int64_t stride,
                  std::int64_t padding, std::int64_t dilation,
                  std::int64_t groups, bool use_tf32, bool compensated);
// Grouped 2-D convolution, NCHW layout, weight [O, C/groups, kH, kW], optional
// bias [O]. Fixed ascending (channel, kh, kw) accumulation order in float.
// `use_tf32` runs an ungrouped convolution as a tiled im2col plus graph_gemm
// (a 1x1 zero-im2col GEMM when the kernel, stride and padding are trivial);
// the strict profile keeps the direct FP32 kernel.
bool graph_conv2d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias, std::int64_t B,
                  std::int64_t C, std::int64_t H, std::int64_t W,
                  std::int64_t O, std::int64_t kH, std::int64_t kW,
                  std::int64_t Hout, std::int64_t Wout, std::int64_t sH,
                  std::int64_t sW, std::int64_t pH, std::int64_t pW,
                  std::int64_t dH, std::int64_t dW, std::int64_t groups,
                  bool use_tf32);
// Grouped transposed 2-D convolution, NCHW layout, weight [C, O/groups, kH,
// kW], optional bias [O], dilation 1. Output-gather with fixed ascending
// (channel, kh, kw) accumulation order. `use_tf32` runs an ungrouped
// transposed convolution as tiled gather-based col2im plus graph_gemm; the
// strict profile keeps the direct FP32 kernel.
bool graph_conv_transpose2d(DevBuf out, DevBuf x, DevBuf w, DevBuf bias,
                            std::int64_t B, std::int64_t C, std::int64_t H,
                            std::int64_t W, std::int64_t O, std::int64_t kH,
                            std::int64_t kW, std::int64_t Hout,
                            std::int64_t Wout, std::int64_t sH,
                            std::int64_t sW, std::int64_t pH,
                            std::int64_t pW, std::int64_t groups,
                            bool use_tf32);
// Fused masked self-attention, one node for
// softmax(scale * q k^T + mask) v over the trailing axis. q, k and v are
// [batch*heads, seq, head_dim] (float32, head_dim == 64), mask [seq], scale
// [1]. The key axis is swept in fixed blocks with an online softmax; no
// seq x seq tensor is written. `use_tf32` selects the TF32 tensor-core
// contractions, otherwise FP32 FMA, both under R1-R5.
bool graph_attention(DevBuf out, DevBuf q, DevBuf k, DevBuf v, DevBuf mask,
                     DevBuf scale, std::int64_t batch_heads,
                     std::int64_t seq, std::int64_t head_dim, bool use_tf32);
// Constant padding. `begins[d]`/`ends[d]` pad axis d; sources are host arrays
// read at launch, `value` fills the padding. Rank <= 8.
bool graph_pad(DevBuf out, DevBuf in, const std::int64_t* out_dims,
               const std::int64_t* in_dims, const std::int64_t* begins,
               std::int64_t rank, std::int64_t out_numel, float value);
// Each element of `axis` repeated `repeats` times.
bool graph_repeat_interleave(DevBuf out, DevBuf in,
                             const std::int64_t* out_dims,
                             const std::int64_t* in_dims, std::int64_t rank,
                             std::int64_t axis, std::int64_t repeats,
                             std::int64_t out_numel);
// Rank-preserving slice: out[o] reads in[sum_d (o[d] + starts[d]) *
// src_strides[d]]. Serves ONNX-style slice, chunk and the legacy last-axis
// offset/length/stride form.
bool graph_slice_copy(DevBuf out, DevBuf in, const std::int64_t* out_dims,
                      const std::int64_t* src_strides,
                      const std::int64_t* starts, std::int64_t rank,
                      std::int64_t out_numel);
// One concatenation operand written at `axis_offset` along `axis`.
bool graph_concat_part(DevBuf out, DevBuf in, const std::int64_t* in_dims,
                       const std::int64_t* out_dims, std::int64_t rank,
                       std::int64_t axis, std::int64_t axis_offset,
                       std::int64_t in_numel);
// Layer normalisation over the trailing `dim` floats of each row; `w`/`b` may
// be 0. Mean and biased variance accumulate in double.
bool graph_layer_norm(DevBuf out, DevBuf x, DevBuf w, DevBuf b,
                      std::int64_t rows, std::int64_t dim, float eps);
// The fused DeviceGraph glue regions (planner/device_glue.h): add then
// RMSNorm / LayerNorm over a broadcast sum, with the sum optionally written to
// `sum_out` (0 to drop it).
bool graph_add_rms_norm(DevBuf out, DevBuf sum_out, DevBuf a, DevBuf b,
                        DevBuf w, const std::int64_t* a_strides,
                        const std::int64_t* b_strides,
                        const std::int64_t* out_dims, std::int64_t rank,
                        std::int64_t rows, std::int64_t dim, float eps);
bool graph_add_layer_norm(DevBuf out, DevBuf sum_out, DevBuf a, DevBuf b,
                          DevBuf w, DevBuf bias,
                          const std::int64_t* a_strides,
                          const std::int64_t* b_strides,
                          const std::int64_t* out_dims, std::int64_t rank,
                          std::int64_t rows, std::int64_t dim, float eps);
// One elementwise region: `chain` triplets (opcode, lhs_ref, rhs_ref); stride
// array is flattened [n_inputs][rank], refs follow planner/device_glue.h.
bool graph_elementwise_chain(DevBuf out, const DevBuf* inputs,
                             std::int64_t n_inputs,
                             const std::int64_t* strides,
                             const std::int64_t* out_dims, std::int64_t rank,
                             const std::int32_t* program, std::int64_t n_instr,
                             std::int64_t out_numel);
// CosyVoice3 Flow/HiFT regions (planner/device_glue.h, Round 34 Part 3b):
// snake (x, a, ai) -> x + sin(x*a)^2 * ai; add_layer_norm_modulate
// (a, b, scale, one, shift) -> ((layer_norm(a+b) * (scale+one)) + shift)[, a+b].
// Stride arrays are flattened [n_inputs][rank].
bool graph_snake(DevBuf out, const DevBuf* inputs,
                 const std::int64_t* strides, const std::int64_t* out_dims,
                 std::int64_t rank, std::int64_t out_numel);
bool graph_add_layer_norm_modulate(DevBuf out, DevBuf sum_out,
                                   const DevBuf* inputs,
                                   const std::int64_t* strides,
                                   const std::int64_t* out_dims,
                                   std::int64_t rank, std::int64_t rows,
                                   std::int64_t dim, float eps);
// L2 normalise vectors of length `dim` spaced `inner` floats apart, dividing by
// max(||v||_2, eps).
bool graph_l2_normalize(DevBuf out, DevBuf in, std::int64_t numel,
                        std::int64_t dim, std::int64_t inner, float eps);
// Gated DeltaNet training vocabulary (Round 32).
// conv1d_bwd: input adjoint of conv1d (x [B,C,L], w [O,C/groups,K], dY
// [B,O,Lout]); writes dX [B,C,L]. The weight gradient is not produced.
bool graph_conv1d_bwd(DevBuf dX, DevBuf x, DevBuf w, DevBuf dY, std::int64_t B,
                      std::int64_t C, std::int64_t L, std::int64_t O,
                      std::int64_t K, std::int64_t Lout, std::int64_t stride,
                      std::int64_t padding, std::int64_t dilation,
                      std::int64_t groups);
// l2norm_bwd: adjoint of l2_normalize over the middle axis of an
// [outer, dim, inner] view, with the forward's max(||v||, eps) clamp.
bool graph_l2norm_bwd(DevBuf dX, DevBuf x, DevBuf dY, std::int64_t outer,
                      std::int64_t dim, std::int64_t inner, float eps);
// gdn_recurrence: forward gated delta-rule recurrence over T positions.
bool graph_gdn_recurrence(DevBuf o, DevBuf qn, DevBuf kn, DevBuf v,
                          DevBuf beta_raw, DevBuf a_raw, DevBuf a_log,
                          DevBuf dt_bias, std::int64_t T,
                          std::int64_t key_heads, std::int64_t value_heads,
                          std::int64_t key_dim, std::int64_t value_dim);
// gdn_recurrence_bwd: adjoint of gdn_recurrence for key_heads == value_heads.
// Writes dqn, dkn, dv, dbeta_raw, da_raw. `scratch` holds the per-head carry
// (value_heads*key_dim*value_dim floats), chunk workspace (value_heads*16*
// key_dim*value_dim) and checkpoints (value_heads*ceil(T/16)*key_dim*
// value_dim) in that order.
bool graph_gdn_recurrence_bwd(DevBuf dqn, DevBuf dkn, DevBuf dv,
                              DevBuf dbeta_raw, DevBuf da_raw, DevBuf qn,
                              DevBuf kn, DevBuf v, DevBuf beta_raw,
                              DevBuf a_raw, DevBuf a_log, DevBuf dt_bias,
                              DevBuf dO, std::int64_t T,
                              std::int64_t key_heads,
                              std::int64_t value_heads, std::int64_t key_dim,
                              std::int64_t value_dim, DevBuf scratch);
// Elementwise activations; the kind matches UnaryKind in the implementation.
enum class UnaryKind : int {
  Sin = 0,
  Cos,
  Tanh,
  Exp,
  Sqrt,
  Mish,
  GeluExact,
  GeluTanh,
  Sigmoid,
  Silu,
  Elu,
};
bool graph_unary(DevBuf out, DevBuf in, std::int64_t n, UnaryKind kind);

// Inclusive prefix sum along `axis` of an [outer, dim, inner] view: each output
// element is one ascending float accumulator starting from index 0.
bool graph_cumsum(DevBuf out, DevBuf in, std::int64_t outer, std::int64_t dim,
                  std::int64_t inner);
// out = a > b ? 1 : 0, with the same numpy broadcasting as graph_add.
bool graph_greater(DevBuf out, DevBuf a, DevBuf b,
                   const std::int64_t* a_strides,
                   const std::int64_t* b_strides,
                   const std::int64_t* out_dims, std::int64_t rank,
                   std::int64_t out_numel);
// out = a - b and out = a / b, with the same numpy broadcasting as graph_add.
bool graph_sub(DevBuf out, DevBuf a, DevBuf b,
               const std::int64_t* a_strides,
               const std::int64_t* b_strides,
               const std::int64_t* out_dims, std::int64_t rank,
               std::int64_t out_numel);
bool graph_div(DevBuf out, DevBuf a, DevBuf b,
               const std::int64_t* a_strides,
               const std::int64_t* b_strides,
               const std::int64_t* out_dims, std::int64_t rank,
               std::int64_t out_numel);
// out = a - floor(a / b) * b (torch.remainder), same broadcasting as
// graph_add. The SineGen2 phase increment wraps its fractional part this way.
bool graph_remainder(DevBuf out, DevBuf a, DevBuf b,
                     const std::int64_t* a_strides,
                     const std::int64_t* b_strides,
                     const std::int64_t* out_dims, std::int64_t rank,
                     std::int64_t out_numel);
// out = min(max(in, lo), hi) elementwise; NaN propagates.
bool graph_clamp(DevBuf out, DevBuf in, std::int64_t n, float lo, float hi);
// Short-time Fourier transform against a constant basis (torch.stft geometry,
// centre reflect padding). `x` is [B, L] row-major; `basis` is [2*F, n_fft]
// with `n_fft` even; the result is [B, 2*F, frames] where `frames` is
// 1 + L / hop (the element count is the caller's contract). Each output reads
// the reflect-padded signal at t*hop + n - n_fft/2 and accumulates n ascending.
bool graph_stft(DevBuf out, DevBuf x, DevBuf basis, std::int64_t B,
                std::int64_t L, std::int64_t n_fft, std::int64_t hop,
                std::int64_t frames);
// Windowed overlap-add of time-domain frames [B, TT, n]: out[b, t] sums the
// contributing frames in ascending frame order, and the result is divided by
// the window-squared envelope. The output holds hop * (TT - 1) samples.
bool graph_overlap_add(DevBuf out, DevBuf frames, DevBuf window,
                       std::int64_t B, std::int64_t TT, std::int64_t n,
                       std::int64_t hop, std::int64_t out_len);

} // namespace sonicboom::training::detail
