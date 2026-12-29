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

// The planner's operator vocabulary. The concrete operators mirror the frozen
// S-Expr v0.1 supported operator set (used for per-node capability and cost
// analysis); `Softmax` is a native-torch-routed operator (no MLIR lowering);
// `WholeGraph` is a task-granularity marker for the single whole-graph compute
// task the v0 compiler emits, not a node-level operator. The transformer
// operators (QuantizedMatmul .. Slice) are the Phase 6 node vocabulary
// emitted by the Gemma 4 plan emitter and dispatched by the SonicBackend.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace sonicboom::planner {

enum class OpKind : uint8_t {
  // Frozen S-Expr v0.1 CNN operators (existing).
  Conv,
  Relu,
  Add,
  MaxPool,
  ReduceMean,
  Reshape,
  Gemm,
  Softmax,
  WholeGraph,
  // Transformer operators (Phase 6 — the Gemma 4 decode path). Each is a
  // node-level operator the SonicBackend dispatches to a named nn::* / quant::*
  // kernel; the mapping below is the shared vocabulary, not the routing.
  QuantizedMatmul,  // K-quant matvec (quant::matvec)
  Quantize,         // activation -> q8_1 (explicit quantize-once node, CUDA)
  QuantizedMatmulQ8, // K-quant matvec consuming a pre-quantized q8_1 activation
  RmsNormQuantize,  // nn::rms_norm + q8_1 quantize fused (CUDA, T3)
  GeluMulQuantize,  // gelu_fp16(gate)*up + q8_1 quantize fused (CUDA, T5)
  SiluMulQuantize,  // silu(gate)*up + q8_1 quantize fused (CUDA, T5, SwiGLU)
  RmsNorm,          // nn::rms_norm
  RmsNormHeads,     // nn::rms_norm_heads (per-head, in place)
  GeluFp16,         // nn::gelu_fp16
  Silu,             // nn::silu (SwiGLU gate, Qwen2)
  Rope,             // nn::rope_neox_heads (multi-head NEOX RoPE)
  Attention,        // nn::decode_attention (incremental KV-cache SDPA); appends
                    // iff kc/vc inputs are present, attends the kv_source_layer cache
  GqaBroadcast,     // nn::gqa_broadcast (n_k == 1 donor-V spread)
  Embedding,        // nn::embedding_f32
  MatvecF32,        // nn::matvec_f32 (dense f32 gate/proj matvec)
  MatvecBf16,       // nn::matvec_bf16 (dense bf16 projection; attrs offset/rows)
  AddBias,          // nn::add_bias (optional projection bias; `slot` names the
                    // [width] vector). Generic: any linear layer whose
                    // architecture carries a bias emits it right after the
                    // matmul (Qwen2's Q/K/V and output projections do).
  Mul,              // nn::mul
  Scale,            // nn::scale
  CastFp16,         // nn::cast_fp16
  Softcap,          // final-logit softcapping sc * tanh(x / sc)
  Argmax,           // nn::argmax
  Slice,            // sub-span copy (attrs: offset, length, optional stride)

  // Transformer operators — chunked prefill (Phase 7 / Section C.3). The
  // per-token OpKinds above (Embedding, QuantizedMatmul, RmsNorm, RmsNormHeads,
  // Rope, MatvecF32, MatvecBf16, Slice) carry an optional `batch`
  // attribute (n == the prompt length); when present the SonicBackend loops the
  // same per-token kernel over the [n, dim] position-major batch (dim
  // innermost), otherwise it runs the single-token decode path. The batch size
  // n (and `dim` where needed) is baked into the node attributes by the prefill
  // graph emitter. Position-major (C.3) removed the [dim,n] column-major layout
  // and its Transpose nodes: every batched matmul/gather/norm writes [n, dim]
  // directly, so the attention path (which always consumed [n, dim]) no longer
  // needs a data-movement transpose on either side of it.
  FlashAttention,        // chunked flash attention over prior cache + current batch
                         // (kv_source_layer selects the cache: own or donor)
  KvAppend,              // append n KV rows to the cache (deferred to after all layers)

  // A fused glue region the compiler lowered through MLIR to a device kernel
  // (Stage 5, FuseGlueRegionsPass). The region's shape is named by the node's
  // `fused_region` string attribute; the node keeps the op it replaced as its
  // name, so the region and the kernel that runs it are both identified there.
  FusedRegion,

  // Training: one fused AdamW update of a parameter (decoupled weight decay).
  // Operands are [param, grad, m1, m2, step], where `step` is a one-element
  // int32 tensor holding the 1-based update index the bias correction needs.
  // The hyperparameters (lr, beta1, beta2, eps, weight_decay) ride on the
  // node's attributes; an optional sixth operand, a one-element float32
  // learning-rate tensor, overrides the `lr` attribute. Results are
  // [param', m1', m2'].
  AdamW,

  // Training: backward operators of the explicit reverse-mode graph.
  //
  // matmul_bwd: operands [A, B, dY] for the forward Y = A @ B with A [M,K],
  // B [K,N], dY [M,N]; results [dA [M,K], dB [K,N]].
  // softmax_bwd: operands [Y, dY] where Y is a last-axis softmax output;
  // result [dX] with the same shape.
  // cross_entropy_bwd: operands [logits [R,C], targets [R] int32]; results
  // [loss (scalar f32, mean over rows), dlogits [R,C]].
  MatmulBwd,
  SoftmaxBwd,
  CrossEntropyBwd,
  //
  // rmsnorm_bwd: operands [x [R,D], w [D], dY [R,D]]; results [dX [R,D],
  // dW [D]]. `eps` rides on node_attrs.
  // rope_bwd: operands [dY [R, H*D]]; result [dX]. Attributes: head_dim,
  // theta_base, freq_scale, and `pos0` (the position of row 0).
  // silu_mul_bwd: operands [g, u, dZ]; results [dG, dU], all the same shape.
  // embedding_bwd: operands [tokens [R] int32, dY [R,D]]; result
  // [dW [V,D]], written in full.
  RmsNormBwd,
  RopeBwd,
  SiluMulBwd,
  EmbeddingBwd,

  // Training: the forward operators a traced training graph needs that the
  // inference vocabulary above does not carry. They are the dense-matmul and
  // elementwise primitives of an explicitly differentiated graph:
  //
  // matmul: operands [A [M,K], B [K,N]]; result [M,N].
  // bmm: operands [A [B,M,K], B [B,K,N]]; result [B,M,N].
  // permute: operand X; attribute `dims` (the permutation); result with the
  //   permuted shape.
  // index_select: operands [table, indices [R] int32]; attribute `axis`;
  //   result gathers along that axis (the embedding lookup at axis 0).
  // reduce_sum: operand X; attributes `axes`, `keepdims`; result the sum over
  //   those axes.
  // silu_mul: operands [gate, up]; result silu(gate) * up.
  // cross_entropy: operands [logits [R,C], targets [R] int32]; result the mean
  //   negative log-likelihood (a rank-0 f32 value).
  //
  // The device training graph executor dispatches these to hand-written CUDA
  // kernels (core/src/training/device_graph.cu); no inference plan emits them.
  Matmul,
  Bmm,
  Permute,
  IndexSelect,
  ReduceSum,
  SiluMul,
  CrossEntropy,

  // Training: global-norm gradient clipping written as a pure function over N
  // gradients. Operands are the gradients, results the clipped gradients with
  // the operands' shapes; `max_norm` rides on node_attrs. The global L2 norm is
  // accumulated in double in one pass over every element; when it does not
  // exceed max_norm the results are copies of the operands (the values are
  // unchanged), otherwise each is scaled by max_norm / (norm + 1e-6).
  // Appended last: OpKind is an internal enum, but appending keeps the numeric
  // values of the operators above stable across this change.
  ClipGradNorm,

  // Prefill q8_1 tensor-core matmul (MMQ1, v1 Wave 4): the batched projection
  // against the per-weight q8_1 copy (int8 values, per-32 f32 scales) instead
  // of the K-quant weight. An attribute-only dispatch decision over the same
  // operands and attributes as QuantizedMatmulQ8: PrefillDispatchPass rewrites
  // an eligible batched QuantizedMatmulQ8 node into this op when the device's
  // q8_1 weight copy fits its budget, and leaves it as QuantizedMatmulQ8
  // otherwise (the ggml mmq fallback). Appended last for the same reason as
  // ClipGradNorm.
  MatmulQ8Tc,

  // VS1: async weight-prefetch markers (AsyncPrefetchPass). They have no
  // outputs: the async marker starts prefetching the layer's weight operands on
  // the runtime's prefetch stream, the sync marker waits for them before the
  // layer's first node. Both are no-ops while SONICBOOM_ASYNC_PREFETCH is not
  // "on" (the pass inserts none then). Appended last for the same reason as
  // ClipGradNorm.
  AsyncWeightPrefetch,
  SyncPrefetch,

  // Sampled decode's terminal step (r7): the top-kSampleCandidates adjusted
  // logits (nn::cuda::sample_select_dev) instead of an argmax index. It is the
  // sampled decode graph's replacement for Argmax; the host then draws from the
  // candidates (nn::sample_from_candidates), so the [vocab] pass and its
  // transfer stay on the device while the nucleus and the random draw stay on
  // the host. Appended last for the same reason as ClipGradNorm.
  SampleSelect,

  // Sigmoid activation: y = 1 / (1 + exp(-x)), elementwise, same shape. It
  // joins Silu and GeluFp16 as a plain activation and has no fused form of its
  // own (no model emits it yet). Appended last for the same reason as
  // ClipGradNorm.
  Sigmoid,

  // Mixture-of-experts feed-forward (qwen35moe). The router turns one
  // position's activation into the experts it uses: moe_route has one operand,
  // the activation, and two results, the selected expert ids ([used], int64)
  // and their renormalised weights ([used], f32); `layer`, `slot` (the
  // router), `experts`, `used` and an optional `scale` ride on node_attrs.
  // moe_experts operands are [activation, ids, weights] followed by the
  // expert_fetch token that orders the residents before the compute, and its
  // single result is the routed experts' weighted sum ([width], f32); `slot`,
  // `slot_up`, `slot_down`, `experts`, `used` and `activation` ride on
  // node_attrs.
  // Appended last for the same reason as ClipGradNorm.
  MoeRoute,
  MoeExperts,

  // A row-broadcast multiply: operand 0 is [rows, width], operand 1 is [rows],
  // and the result is [rows, width] with each row scaled by its own value. The
  // shared expert of a mixture-of-experts block gates its output this way (the
  // sigmoid of a width-1 projection). Appended last for the same reason as
  // ClipGradNorm.
  ScaleBy,

  // Gated DeltaNet state update (qwen35moe's recurrent blocks). Operands
  // [qkv [n, C], beta_logit [n, H_v], alpha_logit [n, H_v], pos [1], state
  // handle]; the handle is last and names the block's state in the backend's
  // state set. The single result is the rows' output [n, value_dim] f32. The
  // rows are sequential — row t+1 sees the state row t left — so the node is
  // neither pure nor row-independent. `layer`, `state` (the state index),
  // `slot` (the convolution weights), `slot_dt`, `slot_a`, `heads_k`,
  // `heads_v`, `dim` (S), `kernel` (K) and the phase's row marking ride on
  // node_attrs. Appended last for the same reason as ClipGradNorm.
  GdnScan,

  // Style steering (residual injection). Operands [x, v]: `x` is the residual
  // stream ([width] when decoding, [rows, width] when prefilling) and `v` is a
  // [width] float32 vector broadcast over its rows; the result is x + v. The
  // emitter writes the node after block `layer` only when the session that
  // asks for the graph carries a steering vector, so a model's graph is
  // unchanged when no style is set. The vector is a graph input: the CPU
  // backend reads it, and the CUDA backend keeps it in its own device slot
  // (staged before the step runs or is captured), like the position slot.
  // Appended last for the same reason as ClipGradNorm.
  Steer,

  // CLO's view of an expert fetch (round 20, 2c): the movement a moe_experts
  // node implies, between moe_route and moe_experts. Its one operand is the
  // route's ids; its one result is a token the experts node takes as its last
  // operand, which is what orders the residency before the compute. On the
  // device the node selects the routed experts into the pool and the experts
  // node only computes; on the host both are the experts node's arithmetic
  // alone, so the token is a zeroed buffer nobody reads. `layer`, `slot_bytes`
  // (one expert's three matrices), `experts` and `used` ride on node_attrs,
  // and the phase's row marking says how many positions select. The pricing is
  // E[misses] x slot_bytes, with misses = rows * used * (1 - h); h is the
  // pool's recorded routing hit rate when there is one, and 0.8 before any
  // routing has been seen (see expert_fetch.h). Appended last for the same
  // reason as ClipGradNorm.
  ExpertFetch,

  // Forward-mode operators (round 25) of the `.def` operator catalog: the
  // primitives a diffusion/flow estimator and similar forward-only models use
  // beyond the transformer vocabulary above. Each canonical name matches the
  // `.def` operator table (docs/model-definitions.md); the CPU interpreter and
  // the device inference graph both dispatch them, and no inference plan emits
  // them. Appended last for the same reason as ClipGradNorm.
  Conv1d,           // grouped 1-D convolution (stride/padding/dilation/groups)
  Pad,              // constant padding (`pads`, `value`)
  RepeatInterleave, // repeat each element of one axis (`repeats`, `axis`)
  Chunk,            // one chunk of a split (`chunks`, `axis`, `index`)
  LayerNorm,        // normalise over trailing dims from `axis`, optional affine
  L2Normalize,      // L2 normalise over `axis` (default last), `epsilon`
  Concat,           // concatenate operands along `axis`
  Sin,              // elementwise sine
  Cos,              // elementwise cosine
  Tanh,             // elementwise hyperbolic tangent
  Exp,              // elementwise exponential
  Sqrt,             // elementwise square root
  Mish,             // x * tanh(softplus(x))
  Gelu,             // exact or tanh-approximate GELU (`approximate`)

  // Forward-pass graph rewrite (round 26): the five-node masked self-attention
  // chain bmm(q, k^T) -> mul(scale) -> add(mask) -> softmax -> bmm(., v) as one
  // online-softmax node that never materialises the T x T score tensor. It is
  // synthesized by the device graph compiler from the span itself, never parsed
  // from a model or emitted by a plan; operands are [q, k, v, mask, scale] with
  // q/k/v [batch*heads, T, 64], mask [T] and scale [1]. Appended last for the
  // same reason as ClipGradNorm.
  FlashMaskedAttention,

  // Forward-mode primitives of the HiFT vocoder `.def` (round 26). Like the
  // round-25 forward vocabulary they are dispatched by the CPU interpreter and
  // the device inference graph; no inference plan emits them.
  //
  // cumsum: inclusive prefix sum along `axis` (default -1). Each output element
  //   is one accumulator summed ascending from index 0, so a result depends on
  //   nothing but its own prefix (R1) and the order never varies with the
  //   shape's other axes (R2).
  // greater: elementwise `a > b` (numpy broadcasting), result float32 0/1.
  // stft: frames of a short-time Fourier transform against a constant basis
  //   [2F, n_fft] that already carries the analysis window; the `center`
  //   reflect padding, n_fft and hop are its attributes. Result [B, 2F, TT],
  //   frequency-major like a conv1d input.
  // overlap_add: the inverse half of the same transform. Frames [B, TT, n]
  //   (the inverse DFT itself is a `bmm` against the constant inverse basis),
  //   a window [n] and the hop; each output sample sums its contributing
  //   frames ascending and divides by the summed squared window.
  // elu: x > 0 ? x : expm1(x), elementwise.
  // remainder: elementwise torch.remainder (numpy broadcasting); SineGen2 wraps
  //   its fractional phase increment with it.
  // clamp: elementwise min(max(x, lo), hi) with the `min`/`max` float
  //   attributes (NaN propagates); the HiFT magnitude and waveform bounds.
  // sub, div: elementwise a - b and a / b (numpy broadcasting), the two
  //   primitives SineGen2 and the resblock average spell directly.
  // Appended last for the same reason as ClipGradNorm.
  Cumsum,
  Greater,
  Stft,
  OverlapAdd,
  Elu,
  Remainder,
  Clamp,
  Sub,
  Div,

  // Chunked language-model head loss (Round 32): the projection, masked
  // cross-entropy and its adjoint fused so the [rows, vocab] logits never
  // materialize for the whole row set. Operands [hidden [R,H], emb [V,H],
  // targets [R] int32]; result the mean negative log-likelihood (rank-0 f32).
  // `chunk_t` rides on node_attrs and caps the rows of each logits chunk.
  // `lm_head_loss_bwd` takes the same operands plus the seed gradient
  // (operands [hidden, emb, targets, seed]) and returns d_hidden [R,H]; the
  // tied embedding table is frozen in LoRA training, so no table gradient is
  // produced. Appended last to keep the numeric values above stable.
  LmHeadLoss,
  LmHeadLossBwd,

  // Gated DeltaNet (Qwen3.5) training vocabulary (Round 32): backward of the
  // causal depthwise conv1d, backward of l2_normalize, and the gated-delta
  // recurrence and its adjoint. Appended last to keep the numeric values
  // above stable.
  Conv1dBwd,
  L2NormBwd,
  GdnRecurrence,
  GdnRecurrenceBwd,

  // Qwen4 (qwen4exp) hyper-connection, per-layer-embedding and indexer-
  // attention vocabulary (Round 35). Appended last to keep the numeric values
  // above stable.
  //
  // hc_init: expand the embedding [width] (or [rows, width]) into the `streams`
  //   hyper-connection residual copies ([streams*width], stream major).
  //   `dim` (width) and `streams` ride on node_attrs.
  // hc_mix: low-rank mix of the `streams` residual streams: operands
  //   [x [streams*width]]; results [mixed [width]] and, when `has_inject` is
  //   set, [inject_logits [streams]]. The normalisation weight, down and up
  //   projections are the node's `slot`, `slot_down`, `slot_up` (and
  //   `slot_inject`) roles; `dim`, `streams`, `rank`, `has_inject` ride on
  //   node_attrs.
  // hc_combine: operands [x [streams*width], block_out [width],
  //   inject_logits [streams]]; result [new_x [streams*width]]: each stream
  //   advances by the block output weighted by 2*sigmoid(inject_s / streams).
  // ple_layer: the per-layer token-embedding lookup, gate and dilated
  //   convolution of one block: operands [hidden [streams*width], token id,
  //   pos, state handle]; result [hidden_new [streams*width]]. The convolution
  //   history and the recent token ids live in the block's recurrent state;
  //   the geometry, `layer`, `state` and weight slots ride on node_attrs.
  // qsa_attention: indexer-selected grouped attention over the block's KV
  //   cache: operands [h [width], q, k, v, pos, kv handle, state handle]
  //   (`h` is the block input the indexer projects its own queries and keys
  //   from; the state handle in the tail position, the kv handle before it);
  //   result [q_width]. The indexer's raw/pooled key cache lives in the
  //   block's recurrent state; `layer`, `kv_source_layer`, `state` and the
  //   weight slots ride on node_attrs.
  HcInit,
  HcMix,
  HcCombine,
  PleLayer,
  QsaAttention,
  // Qwen4 multi-token-prediction (MTP) auxiliary ops (Round 36).
  //
  // mtp_prelude: the MTP tower's entry projection: operand [emb [rows, width]]
  //   (the token embedding); result [rows, streams*width], stream-major. The
  //   previous trunk/draft hidden rows are the backend's resident MTP hidden
  //   buffer (`hin`, rows aligned with the embedding rows). It normalises the
  //   embedding with `slot_enorm`, each hidden stream with `slot_hnorm`,
  //   concatenates [e_norm; h_norm_s] per row and stream, and projects it with
  //   `slot_eh_proj` ([2*width -> width]); `dim`, `streams`, `eps` and the
  //   three weight slots ride on node_attrs.
  // mtp_capture: copy the trunk or draft residual rows into the MTP hidden
  //   buffer: operand [hidden [rows, streams*width]]; result [dummy []]. The
  //   rows come from the execution (the `verify` / `batch` extent or the input
  //   tensor size); `dest` (0: capture buffer `hcap`, 1: draft input `hin`)
  //   rides on node_attrs.
  MtpPrelude,
  MtpCapture,

  // Forward-mode 2-D convolution primitives (Round 67) of the EAR_VAE2
  // spectrogram decoder `.def`. Like the round-25 forward vocabulary they are
  // dispatched by the CPU interpreter and the device inference graph.
  //
  // conv2d: NCHW grouped 2-D cross-correlation. Operands [x [B,C,H,W],
  //   weight [O,C/groups,kH,kW], optional bias [O]]; attributes `stride`,
  //   `padding` and `dilation` are `(H W)` pairs (a scalar is accepted as the
  //   same value on both axes) and `groups` is an integer.
  // conv_transpose2d: NCHW grouped transposed 2-D convolution. Operands
  //   [x [B,C,H,W], weight [C,O/groups,kH,kW], optional bias [O]]; attributes
  //   `stride`, `padding`, `output_padding` and `groups`. Dilation is 1.
  // Appended last to keep the numeric values above stable.
  Conv2d,
  ConvTranspose2d,
};

// Map a canonical operator name (e.g. "conv", "rms_norm") to its OpKind;
// nullopt if the name is not a recognized operator.
std::optional<OpKind> op_kind_from_name(std::string_view name) noexcept;

const char* op_kind_name(OpKind k) noexcept;

// The ops whose *first* operand is the mmq activation layout (Boom's
// `!boom.q8_1`): the K-quant matmuls. This is the whole q8_1-typing rule, and
// both lowerings derive it from it — `bladeToBoom` from the document's nodes
// and `graphToBoom` from the planner graph (`q8_1Ids` in BoomConversion.cpp).
// They must cover the same ops or the two routes disagree on which tensors are
// q8_1-typed; `matmul_q8_tc` is included even though the prefill dispatch pass
// is what normally introduces it, because a graph may carry it on input.
inline constexpr bool op_consumes_q8_1(OpKind k) noexcept {
  return k == OpKind::QuantizedMatmulQ8 || k == OpKind::MatmulQ8Tc;
}

} // namespace sonicboom::planner
