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

#include <cstdint>
#include <expected>
#include <string>
#include <span>
#include <vector>

#include <sonicboom/dtype.h>
#include <sonicboom/quant/quantized_tensor.h>

// Bound Gemma 4 weights (Phase 5A). A `Gemma4Weights` is a set of views over
// the GGUF reader's backing buffer: quantized tensors keep their packed bytes
// (QuantizedTensor borrows the byte span), f32 tensors are exposed as
// std::span<const float>, and the single bf16 tensor is exposed as raw halves.
//
// Alignment note: GGUF aligns every tensor's data offset to `general.alignment`
// (32 in the target model), so reinterpret_cast-ing the byte span to float (4)
// or uint16_t (2) is well-defined. The reader owns the buffer and outlives the
// model, so all spans are borrowed, never owned.

namespace sonicboom::model {

// bf16 <-> f32 conversions are shared with the nn kernels (whose bf16 matvec
// widens the same raw halves) and re-exported here for the model layer.
using sonicboom::bf16_to_f32;
using sonicboom::f32_to_bf16;

// The role a weight plays. A graph node that reads a weight carries its role as
// the `slot` attribute (and its block as `layer`); weight_f32 and weight_quant
// below are how a role is found in the loaded weights. Block roles
// (AttnNorm .. LayerOutputScale, and the biases) are one per block; the rest
// are one per model. A value never changes once assigned: it is written into
// plans.
enum class WeightSlot : uint8_t {
  None = 0,
  TokenEmbd,
  PerLayerTokenEmbd,
  PerLayerModelProj,
  PerLayerProjNorm,
  OutputNorm,
  RopeFreqs,
  AttnNorm,
  FfnNorm,
  AttnQNorm,
  AttnKNorm,
  PostAttentionNorm,
  PostFfwNorm,
  PostNorm,
  AttnQ,
  AttnK,
  AttnV,
  AttnOutput,
  FfnGate,
  FfnUp,
  FfnDown,
  InpGate,
  Proj,
  LayerOutputScale,
  // Optional linear-layer biases, f32 [width]. An architecture either carries
  // them (Qwen2's Q/K/V) or does not (Gemma 4); the loader binds what the file
  // has and the emitter emits an AddBias node only for a bound span, so an
  // absent bias costs nothing. Added after the original slots so a slot's
  // numeric value never moves.
  AttnQBias,
  AttnKBias,
  AttnVBias,
  AttnOutputBias,
  // The untied output projection (lm head); empty when the model ties its
  // embedding and output weights, in which case the emitter reuses TokenEmbd.
  Output,
  // Mixture-of-experts roles (Qwen3.6-MoE). The three expert roles carry one
  // weight per expert, addressed by WeightKey::index == the expert number: each
  // is a view over that expert's slice of the stacked tensor. The router, the
  // three shared-expert projections and the shared gate are one per block.
  ExpertRouter,
  ExpertGate,
  ExpertUp,
  ExpertDown,
  SharedGate,
  SharedUp,
  SharedDown,
  SharedGateIn,
  // Gated DeltaNet roles (Qwen3.6-A3B recurrent layers). The five projections
  // are quantized; the convolution kernel, the per-value-head dt bias and A,
  // and the per-key-head norm are f32.
  GdnQkv,
  GdnGate,
  GdnBeta,
  GdnAlpha,
  GdnOut,
  GdnConv,
  GdnDt,
  GdnA,
  GdnNorm,
  // Qwen4 (qwen4exp) hyper-connection mixers: one set around the attention
  // sub-layer and one around the feed-forward. The norm is f32 [hc*width];
  // down/inject/up are quantized projections. The head's mixer is model-level.
  HcAttnNorm,
  HcAttnDown,
  HcAttnInject,
  HcAttnUp,
  HcFfnNorm,
  HcFfnDown,
  HcFfnInject,
  HcFfnUp,
  // Qwen4 PLE (per-layer token embedding): bf16 projections, f32 grouped norms
  // and the depthwise convolution taps (stored F16, widened to f32 at load).
  PleKey,
  PleValue,
  PleNormKey,
  PleNormQuery,
  PleNormConv,
  PleConv1d,
  // Qwen4 QSA indexer (full-attention layers): bf16 projections and f32
  // per-head norms.
  IndexerQProj,
  IndexerKProj,
  IndexerQNorm,
  IndexerKNorm,
  // Qwen4 final head hyper-connection mixer (model-level).
  HeadHcNorm,
  HeadHcDown,
  HeadHcUp,
  // Qwen4 PLE hash table (model-level, borrowed host mapping, never uploaded).
  PleTable,
  // Qwen4 MTP (multi-token prediction) tower, model-level. The tower block
  // itself (blk.40.*) uses the ordinary block roles with layer == block_count;
  // these are the nextn projections that combine the token embedding with the
  // trunk's last hidden state and mix the MTP head.
  MtpEhProj,
  MtpEnorm,
  MtpHnorm,
  MtpHeadHcNorm,
  MtpHeadHcDown,
  MtpHeadHcUp,
};

// One transformer block's weights (block_count of these, layers 0..41).
//
// All 17 per-block tensor groups are bound. The 7 added in Phase 5C-1
// (attn_q_norm/attn_k_norm/post_attention_norm/post_ffw_norm/post_norm/
// inp_gate/proj) are bound + shape/type-validated but NOT yet consumed by
// run_block; their exact arithmetic (q/k norm convention, per-layer gating,
// post-norm residual order) is unresolved pending a baseline.
// Bound-but-not-consumed spans are empty() only
// when the loader failed to bind them, which the loader already reports.
struct BlockWeights {
  std::span<const float> attn_norm;   // [embedding_length]
  std::span<const float> ffn_norm;    // [embedding_length]
  std::span<const float> attn_q_norm; // [head_dim] (256 SWA / 512 global); scalar broadcast in this GGUF
  std::span<const float> attn_k_norm; // [head_dim]; scalar broadcast
  std::span<const float> post_attention_norm; // [embedding_length]
  std::span<const float> post_ffw_norm;       // [embedding_length]
  std::span<const float> post_norm;           // [embedding_length]
  quant::QuantizedTensor attn_q;      // [embedding_length, n_heads_q*head_dim]
  quant::QuantizedTensor attn_k;      // [embedding_length, n_heads_kv*head_dim]
  quant::QuantizedTensor attn_v;      // [embedding_length, n_heads_kv*head_dim]
  quant::QuantizedTensor attn_output; // [n_heads_q*head_dim, embedding_length]
  // Optional projection biases (empty when the architecture has none, as Gemma
  // 4 does). Qwen2 carries the Q/K/V ones.
  std::span<const float> attn_q_bias;      // [n_heads_q*head_dim]
  std::span<const float> attn_k_bias;      // [n_heads_kv*head_dim]
  std::span<const float> attn_v_bias;      // [n_heads_kv*head_dim]
  std::span<const float> attn_output_bias; // [embedding_length]
  quant::QuantizedTensor ffn_gate;    // [embedding_length, ff]
  quant::QuantizedTensor ffn_up;      // [embedding_length, ff]
  quant::QuantizedTensor ffn_down;    // [ff, embedding_length]
  std::span<const float> inp_gate;    // [embedding_length, per_layer_input] (f32)
  std::span<const float> proj;        // [per_layer_input, embedding_length] (f32)
  std::span<const float> layer_output_scale;  // [1]

  // Mixture-of-experts weights (Qwen3.6-MoE); empty for the other archs.
  // The router is bound in exactly one of the two forms, whichever the file
  // stores: a quantized [embedding_length, n_expert] tensor, or the same shape
  // as f32. weight_quant / weight_f32 (slot ExpertRouter) return whichever was
  // loaded and empty for the other.
  quant::QuantizedTensor expert_router;        // [embedding_length, n_expert]
  std::span<const float> expert_router_f32;    // [embedding_length, n_expert]
  // One 2-D view per expert over the stacked tensor's expert slice, no copy:
  // expert e starts at e * bytes_per_expert in the tensor's byte range.
  std::vector<quant::QuantizedTensor> expert_gate;  // [embedding_length, expert_ff] each
  std::vector<quant::QuantizedTensor> expert_up;    // [embedding_length, expert_ff] each
  std::vector<quant::QuantizedTensor> expert_down;  // [expert_ff, embedding_length] each
  quant::QuantizedTensor shared_gate;  // [embedding_length, shared_expert_ff]
  quant::QuantizedTensor shared_up;    // [embedding_length, shared_expert_ff]
  quant::QuantizedTensor shared_down;  // [shared_expert_ff, embedding_length]
  std::span<const float> shared_gate_in;  // [embedding_length]

  // Gated DeltaNet weights (Qwen3.6-A3B recurrent mixers); empty for the other
  // archs. The five projections are stored "as in the file", the way the
  // router is: a quantized tensor is bound in the quantized form, an f32 tensor
  // is bound in the f32 form. The convolution kernel is stored
  // [conv_kernel, channels] in GGUF order, so tap i of channel c is element
  // c*conv_kernel + i.
  quant::QuantizedTensor gdn_qkv;    // [embedding_length, 2*key_dim + value_dim]
  quant::QuantizedTensor gdn_gate;   // [embedding_length, value_dim]
  quant::QuantizedTensor gdn_beta;   // [embedding_length, n_heads_v]
  quant::QuantizedTensor gdn_alpha;  // [embedding_length, n_heads_v]
  quant::QuantizedTensor gdn_out;    // [value_dim, embedding_length]
  std::span<const float> gdn_qkv_f32;   // same shape, when the file stores f32
  std::span<const float> gdn_gate_f32;  // same shape, when the file stores f32
  std::span<const float> gdn_beta_f32;  // same shape, when the file stores f32
  std::span<const float> gdn_alpha_f32; // same shape, when the file stores f32
  std::span<const float> gdn_out_f32;   // same shape, when the file stores f32
  std::span<const float> gdn_conv;   // [conv_kernel, channels] (f32)
  std::span<const float> gdn_dt;     // [n_heads_v] (f32)
  std::span<const float> gdn_a;      // [n_heads_v] (f32)
  std::span<const float> gdn_norm;   // [state_size] (f32)

  // Qwen4 hyper-connections (empty for the other architectures). The down,
  // inject and up projections are quantized; inject is the low-rank head of
  // the fused down+inject tensor, bound as its own row-sliced view.
  std::span<const float> hc_attn_norm;      // [hc * width] (f32)
  quant::QuantizedTensor hc_attn_down;      // [hc * width, low_rank]
  quant::QuantizedTensor hc_attn_inject;    // [hc * width, hc]
  quant::QuantizedTensor hc_attn_up;        // [low_rank, hc * width]
  std::span<const float> hc_ffn_norm;       // [hc * width] (f32)
  quant::QuantizedTensor hc_ffn_down;       // [hc * width, low_rank]
  quant::QuantizedTensor hc_ffn_inject;     // [hc * width, hc]
  quant::QuantizedTensor hc_ffn_up;         // [low_rank, hc * width]

  // Qwen4 PLE (block 1 only): bf16 projections, f32 grouped norms and conv taps.
  std::span<const uint16_t> ple_key;        // bf16 [width, hc * width]
  std::span<const uint16_t> ple_value;      // bf16 [width, width]
  std::span<const float> ple_norm_key;      // [hc * width]
  std::span<const float> ple_norm_query;    // [hc * width]
  std::span<const float> ple_norm_conv;     // [hc * width]
  std::span<const float> ple_conv1d;        // [conv_kernel, hc * width] (f32)

  // Qwen4 QSA indexer (full-attention blocks): bf16 projections, f32 norms.
  std::span<const uint16_t> indexer_q_proj;  // bf16 [width, heads * key_length]
  std::span<const uint16_t> indexer_k_proj;  // bf16 [width, key_length]
  std::span<const float> indexer_q_norm;     // [key_length]
  std::span<const float> indexer_k_norm;     // [key_length]
};

struct Gemma4Weights {
  quant::QuantizedTensor token_embd;            // [embedding_length, vocab]
  quant::QuantizedTensor per_layer_token_embd;  // [block_count*per_layer_input, vocab]
  std::span<const float> per_layer_proj_norm;   // [per_layer_input]
  std::span<const uint16_t> per_layer_model_proj;  // bf16 [embedding_length, block_count*per_layer_input]
  std::span<const float> output_norm;           // [embedding_length]
  std::span<const float> rope_freqs;            // [256] (precomputed RoPE table)
  // Owned storage behind `rope_freqs` when the table is synthesized from
  // `{arch}.rope.scaling.*` metadata (generic linear/YaRN scaling) instead of
  // read from a `rope_freqs.weight` tensor. Metadata keys cannot borrow the
  // reader's tensor buffer the way `rope_freqs.weight` can, so the model owns
  // these floats; `rope_freqs` points into this vector and stays valid across
  // moves (a vector move transfers its heap buffer).
  std::vector<float> rope_freqs_table;
  // YaRN magnitude scaling, expressed as a multiplier on the ATTENTION SCORES.
  // YaRN rotates q and k by cos/sin multiplied by m = 0.1*ln(factor)+1 (times
  // the GGUF attn_factor), so the q·k dot product is m^2 times the unscaled
  // one. With full rope every component of q/k is rotated, which makes scaling
  // the scores by m^2 exactly equivalent; folding it into the emitter's
  // attention temperature avoids a per-pair magnitude argument in every rope
  // kernel. 1.0 = no magnitude scaling (linear scaling, or no scaling at all).
  float rope_attn_scale = 1.0f;
  // YaRN magnitude scaling for PARTIAL rope, applied per-pair inside the rope
  // kernels instead of on the scores. With `rope.dimension_count < head_dim`
  // only the leading pairs are rotated, so llama.cpp's m multiplies cos/sin of
  // those pairs while the unrotated tail is untouched — a score scale cannot
  // reproduce that, and this multiplier is passed to the rope op as-is. 1.0
  // whenever the scaling is folded into `rope_attn_scale` (full rope) or no
  // magnitude scaling applies.
  float rope_mscale = 1.0f;

  // The lm head. Empty when the model ties its output to the token embedding
  // (Gemma 4), in which case the emitter falls back to token_embd.
  quant::QuantizedTensor output;                // [embedding_length, vocab]

  // Qwen4 model-level weights; empty for the other architectures.
  // The PLE hash table stays in its host file mapping (file_backed, extent
  // recorded): only the 16 rows a token hashes to are read per step, and it is
  // never uploaded whole to a device.
  quant::QuantizedTensor ple_table;             // [ple_head_dim, total_rows]
  // The final head hyper-connection mixer, applied before the output matmul.
  std::span<const float> head_hc_norm;          // [hc * width]
  quant::QuantizedTensor head_hc_down;          // [hc * width, low_rank]
  quant::QuantizedTensor head_hc_up;            // [low_rank, hc * width]

  std::vector<BlockWeights> blocks;  // size == block_count

  // Qwen4 MTP (multi-token prediction) tower; empty/zero when the model has no
  // nextn layer. `mtp_block` is the nextn block (layer index block_count); its
  // tensors use the ordinary block roles addressed with layer == blocks.size().
  BlockWeights mtp_block;
  bool has_mtp = false;
  // The nextn prelude and head mixer:
  //   eh_proj(concat(e_norm(token_embd), hnorm(hidden))) -> hidden
  //   head_hc_{norm,down,up} -> output (lm head) -> logits.
  quant::QuantizedTensor mtp_eh_proj;           // [2 * width, width]
  std::span<const float> mtp_enorm;             // [width] (f32)
  std::span<const float> mtp_hnorm;             // [hc * width] (f32)
  std::span<const float> mtp_head_hc_norm;      // [hc * width] (f32)
  quant::QuantizedTensor mtp_head_hc_down;      // [hc * width, low_rank]
  quant::QuantizedTensor mtp_head_hc_up;        // [low_rank, hc * width]

  bool empty() const noexcept { return blocks.empty(); }
};

// The address of one weight: its role, the block it belongs to, and — for a
// role a block holds several weights of — which of them. Every role today has
// one weight per block (or per model), so `index` is 0; it is part of the
// address so that a layer kind with many weights of one role (the experts of a
// mixture) is addressed the same way as every other weight, by one lookup,
// instead of by a second mechanism beside it.
struct WeightKey {
  WeightSlot slot = WeightSlot::None;
  uint32_t layer = 0;  // ignored by a per-model role
  uint32_t index = 0;

  constexpr bool operator==(const WeightKey&) const noexcept = default;
};

// The f32 weight at `key`; empty when the role is not an f32 role, the model
// has no such weight, or the address is out of range.
std::span<const float> weight_f32(const Gemma4Weights& weights,
                                  WeightKey key) noexcept;

// The quantized weight at `key`; a tensor of no elements under the same
// conditions.
const quant::QuantizedTensor& weight_quant(const Gemma4Weights& weights,
                                           WeightKey key) noexcept;

// The bf16 weight at `key` (raw halves, row-major [in, out]); empty when the
// role is not a bf16 role or is not bound. The projections whose file stores
// bf16 (Qwen4's PLE and indexer projections) are read through this.
std::span<const uint16_t> weight_bf16(const Gemma4Weights& weights,
                                      WeightKey key) noexcept;

// A row-sliced view of a quantized tensor: `n_rows` output rows (along dims[1])
// starting at `row_begin`. Rows are contiguous in the serialized layout
// (dims[0] is the fastest-moving dimension), so the view borrows the same
// bytes and preserves the parent's extent and file_backed flag. Returns an
// invalid (zero-element) view on an out-of-range slice.
quant::QuantizedTensor quant_row_slice(const quant::QuantizedTensor& whole,
                                       uint64_t row_begin, uint64_t n_rows);

// Split a stacked expert tensor into one view per expert. `dims` is the whole
// tensor's shape in GGUF order (fastest-moving first, expert last), `data` its
// bytes, and `per_expert_dims` the shape of one expert's view (the whole shape
// without the last dimension). Expert e's view starts at e * bytes_per_expert;
// no bytes are copied. The tensor's type must be a supported quantized type
// and every expert's slice a whole number of blocks, otherwise an error is
// returned and nothing is bound. `extent`/`extent_bytes` are the storage that
// owns `data` and are recorded on every view (a view split from an aligned
// arena still knows the arena's bounds); omitted, each view's own bytes are
// its extent.
// A view of a mapped file's bytes also records `file_backed`; a consumer may
// then drop the resident pages of a range after reading it, because the bytes
// are re-read from the file rather than zeroed.
std::expected<std::vector<quant::QuantizedTensor>, std::string>
expert_views(uint32_t ggml_type, const std::vector<uint64_t>& dims,
             std::span<const std::byte> data, uint64_t n_expert,
             const std::vector<uint64_t>& per_expert_dims,
             const void* extent = nullptr, uint64_t extent_bytes = 0,
             bool file_backed = false);

// The two views of a merged gate+up expert tensor `[n_embd, 2*ff, n_expert]`:
// within each expert's slice the first `ff` rows are the gate projection and
// the next `ff` the up projection (the reference splits its merged matmul the
// same way). `extent`/`extent_bytes` are recorded on every view exactly as for
// expert_views(), and omitted the view's own bytes are its extent.
struct ExpertGateUpViews {
  std::vector<quant::QuantizedTensor> gate;
  std::vector<quant::QuantizedTensor> up;
};

std::expected<ExpertGateUpViews, std::string>
expert_gate_up_views(uint32_t ggml_type, const std::vector<uint64_t>& dims,
                     std::span<const std::byte> data, uint64_t n_expert,
                     uint64_t n_embd, uint64_t ff, const void* extent = nullptr,
                     uint64_t extent_bytes = 0, bool file_backed = false);

} // namespace sonicboom::model
