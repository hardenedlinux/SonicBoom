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

#include <sonicboom/planner/op_kind.h>

namespace sonicboom::planner {

std::optional<OpKind> op_kind_from_name(std::string_view name) noexcept {
  if (name == "conv")
    return OpKind::Conv;
  if (name == "relu")
    return OpKind::Relu;
  if (name == "add")
    return OpKind::Add;
  if (name == "max_pool")
    return OpKind::MaxPool;
  if (name == "reduce_mean")
    return OpKind::ReduceMean;
  if (name == "reshape")
    return OpKind::Reshape;
  if (name == "gemm")
    return OpKind::Gemm;
  if (name == "softmax")
    return OpKind::Softmax;
  if (name == "quantized_matmul")
    return OpKind::QuantizedMatmul;
  if (name == "quantize")
    return OpKind::Quantize;
  if (name == "quantized_matmul_q8")
    return OpKind::QuantizedMatmulQ8;
  if (name == "matmul_q8_tc")
    return OpKind::MatmulQ8Tc;
  if (name == "rms_norm_quantize")
    return OpKind::RmsNormQuantize;
  if (name == "gelu_mul_quantize")
    return OpKind::GeluMulQuantize;
  if (name == "silu_mul_quantize")
    return OpKind::SiluMulQuantize;
  if (name == "rms_norm")
    return OpKind::RmsNorm;
  if (name == "rms_norm_heads")
    return OpKind::RmsNormHeads;
  if (name == "gelu_fp16")
    return OpKind::GeluFp16;
  if (name == "silu")
    return OpKind::Silu;
  if (name == "rope")
    return OpKind::Rope;
  if (name == "attention")
    return OpKind::Attention;
  if (name == "gqa_broadcast")
    return OpKind::GqaBroadcast;
  if (name == "embedding")
    return OpKind::Embedding;
  if (name == "matvec_f32")
    return OpKind::MatvecF32;
  if (name == "matvec_bf16")
    return OpKind::MatvecBf16;
  if (name == "mul")
    return OpKind::Mul;
  if (name == "scale")
    return OpKind::Scale;
  if (name == "cast_fp16")
    return OpKind::CastFp16;
  if (name == "softcap")
    return OpKind::Softcap;
  if (name == "argmax")
    return OpKind::Argmax;
  if (name == "slice")
    return OpKind::Slice;
  if (name == "flash_attention")
    return OpKind::FlashAttention;
  if (name == "kv_append")
    return OpKind::KvAppend;
  if (name == "add_bias")
    return OpKind::AddBias;
  if (name == "fused_region")
    return OpKind::FusedRegion;
  if (name == "adamw")
    return OpKind::AdamW;
  if (name == "matmul_bwd")
    return OpKind::MatmulBwd;
  if (name == "softmax_bwd")
    return OpKind::SoftmaxBwd;
  if (name == "cross_entropy_bwd")
    return OpKind::CrossEntropyBwd;
  if (name == "rmsnorm_bwd")
    return OpKind::RmsNormBwd;
  if (name == "rope_bwd")
    return OpKind::RopeBwd;
  if (name == "silu_mul_bwd")
    return OpKind::SiluMulBwd;
  if (name == "embedding_bwd")
    return OpKind::EmbeddingBwd;
  if (name == "matmul")
    return OpKind::Matmul;
  if (name == "bmm")
    return OpKind::Bmm;
  if (name == "permute")
    return OpKind::Permute;
  if (name == "index_select")
    return OpKind::IndexSelect;
  if (name == "reduce_sum")
    return OpKind::ReduceSum;
  if (name == "silu_mul")
    return OpKind::SiluMul;
  if (name == "cross_entropy")
    return OpKind::CrossEntropy;
  if (name == "async_weight_prefetch")
    return OpKind::AsyncWeightPrefetch;
  if (name == "sync_prefetch")
    return OpKind::SyncPrefetch;
  if (name == "clip_grad_norm")
    return OpKind::ClipGradNorm;
  if (name == "sample_select")
    return OpKind::SampleSelect;
  if (name == "sigmoid")
    return OpKind::Sigmoid;
  if (name == "moe_route")
    return OpKind::MoeRoute;
  if (name == "moe_experts")
    return OpKind::MoeExperts;
  if (name == "scale_by")
    return OpKind::ScaleBy;
  if (name == "gdn_scan")
    return OpKind::GdnScan;
  if (name == "steer")
    return OpKind::Steer;
  if (name == "expert_fetch")
    return OpKind::ExpertFetch;
  if (name == "conv1d")
    return OpKind::Conv1d;
  if (name == "pad")
    return OpKind::Pad;
  if (name == "repeat_interleave")
    return OpKind::RepeatInterleave;
  if (name == "chunk")
    return OpKind::Chunk;
  if (name == "layer_norm")
    return OpKind::LayerNorm;
  if (name == "l2_normalize")
    return OpKind::L2Normalize;
  if (name == "concat")
    return OpKind::Concat;
  if (name == "sin")
    return OpKind::Sin;
  if (name == "cos")
    return OpKind::Cos;
  if (name == "tanh")
    return OpKind::Tanh;
  if (name == "exp")
    return OpKind::Exp;
  if (name == "sqrt")
    return OpKind::Sqrt;
  if (name == "mish")
    return OpKind::Mish;
  if (name == "gelu")
    return OpKind::Gelu;
  if (name == "flash_masked_attention")
    return OpKind::FlashMaskedAttention;
  if (name == "cumsum")
    return OpKind::Cumsum;
  if (name == "greater")
    return OpKind::Greater;
  if (name == "stft")
    return OpKind::Stft;
  if (name == "overlap_add")
    return OpKind::OverlapAdd;
  if (name == "elu")
    return OpKind::Elu;
  if (name == "remainder")
    return OpKind::Remainder;
  if (name == "clamp")
    return OpKind::Clamp;
  if (name == "sub")
    return OpKind::Sub;
  if (name == "div")
    return OpKind::Div;
  if (name == "lm_head_loss")
    return OpKind::LmHeadLoss;
  if (name == "lm_head_loss_bwd")
    return OpKind::LmHeadLossBwd;
  if (name == "conv1d_bwd")
    return OpKind::Conv1dBwd;
  if (name == "l2norm_bwd")
    return OpKind::L2NormBwd;
  if (name == "gdn_recurrence")
    return OpKind::GdnRecurrence;
  if (name == "gdn_recurrence_bwd")
    return OpKind::GdnRecurrenceBwd;
  if (name == "hc_init")
    return OpKind::HcInit;
  if (name == "hc_mix")
    return OpKind::HcMix;
  if (name == "hc_combine")
    return OpKind::HcCombine;
  if (name == "ple_layer")
    return OpKind::PleLayer;
  if (name == "qsa_attention")
    return OpKind::QsaAttention;
  if (name == "mtp_prelude")
    return OpKind::MtpPrelude;
  if (name == "mtp_capture")
    return OpKind::MtpCapture;
  if (name == "conv2d")
    return OpKind::Conv2d;
  if (name == "conv_transpose2d")
    return OpKind::ConvTranspose2d;
  return std::nullopt;
}

const char* op_kind_name(OpKind k) noexcept {
  switch (k) {
    case OpKind::Conv: return "conv";
    case OpKind::Relu: return "relu";
    case OpKind::Add: return "add";
    case OpKind::MaxPool: return "max_pool";
    case OpKind::ReduceMean: return "reduce_mean";
    case OpKind::Reshape: return "reshape";
    case OpKind::Gemm: return "gemm";
    case OpKind::Softmax: return "softmax";
    case OpKind::WholeGraph: return "whole_graph";
    case OpKind::QuantizedMatmul: return "quantized_matmul";
    case OpKind::Quantize: return "quantize";
    case OpKind::QuantizedMatmulQ8: return "quantized_matmul_q8";
    case OpKind::MatmulQ8Tc: return "matmul_q8_tc";
    case OpKind::RmsNormQuantize: return "rms_norm_quantize";
    case OpKind::GeluMulQuantize: return "gelu_mul_quantize";
    case OpKind::SiluMulQuantize: return "silu_mul_quantize";
    case OpKind::RmsNorm: return "rms_norm";
    case OpKind::RmsNormHeads: return "rms_norm_heads";
    case OpKind::GeluFp16: return "gelu_fp16";
    case OpKind::Silu: return "silu";
    case OpKind::Rope: return "rope";
    case OpKind::Attention: return "attention";
    case OpKind::GqaBroadcast: return "gqa_broadcast";
    case OpKind::Embedding: return "embedding";
    case OpKind::MatvecF32: return "matvec_f32";
    case OpKind::MatvecBf16: return "matvec_bf16";
    case OpKind::AddBias: return "add_bias";
    case OpKind::Mul: return "mul";
    case OpKind::Scale: return "scale";
    case OpKind::CastFp16: return "cast_fp16";
    case OpKind::Softcap: return "softcap";
    case OpKind::Argmax: return "argmax";
    case OpKind::Slice: return "slice";
    case OpKind::FlashAttention: return "flash_attention";
    case OpKind::KvAppend: return "kv_append";
    case OpKind::FusedRegion: return "fused_region";
    case OpKind::AdamW: return "adamw";
    case OpKind::MatmulBwd: return "matmul_bwd";
    case OpKind::SoftmaxBwd: return "softmax_bwd";
    case OpKind::CrossEntropyBwd: return "cross_entropy_bwd";
    case OpKind::RmsNormBwd: return "rmsnorm_bwd";
    case OpKind::RopeBwd: return "rope_bwd";
    case OpKind::SiluMulBwd: return "silu_mul_bwd";
    case OpKind::EmbeddingBwd: return "embedding_bwd";
    case OpKind::Matmul: return "matmul";
    case OpKind::Bmm: return "bmm";
    case OpKind::Permute: return "permute";
    case OpKind::IndexSelect: return "index_select";
    case OpKind::ReduceSum: return "reduce_sum";
    case OpKind::SiluMul: return "silu_mul";
    case OpKind::CrossEntropy: return "cross_entropy";
    case OpKind::ClipGradNorm: return "clip_grad_norm";
    case OpKind::AsyncWeightPrefetch: return "async_weight_prefetch";
    case OpKind::SyncPrefetch: return "sync_prefetch";
    case OpKind::SampleSelect: return "sample_select";
    case OpKind::Sigmoid: return "sigmoid";
    case OpKind::MoeRoute: return "moe_route";
    case OpKind::MoeExperts: return "moe_experts";
    case OpKind::ScaleBy: return "scale_by";
    case OpKind::GdnScan: return "gdn_scan";
    case OpKind::Steer: return "steer";
    case OpKind::ExpertFetch: return "expert_fetch";
    case OpKind::Conv1d: return "conv1d";
    case OpKind::Pad: return "pad";
    case OpKind::RepeatInterleave: return "repeat_interleave";
    case OpKind::Chunk: return "chunk";
    case OpKind::LayerNorm: return "layer_norm";
    case OpKind::L2Normalize: return "l2_normalize";
    case OpKind::Concat: return "concat";
    case OpKind::Sin: return "sin";
    case OpKind::Cos: return "cos";
    case OpKind::Tanh: return "tanh";
    case OpKind::Exp: return "exp";
    case OpKind::Sqrt: return "sqrt";
    case OpKind::Mish: return "mish";
    case OpKind::Gelu: return "gelu";
    case OpKind::FlashMaskedAttention: return "flash_masked_attention";
    case OpKind::Cumsum: return "cumsum";
    case OpKind::Greater: return "greater";
    case OpKind::Stft: return "stft";
    case OpKind::OverlapAdd: return "overlap_add";
    case OpKind::Elu: return "elu";
    case OpKind::Remainder: return "remainder";
    case OpKind::Clamp: return "clamp";
    case OpKind::Sub: return "sub";
    case OpKind::Div: return "div";
    case OpKind::LmHeadLoss: return "lm_head_loss";
    case OpKind::LmHeadLossBwd: return "lm_head_loss_bwd";
    case OpKind::Conv1dBwd: return "conv1d_bwd";
    case OpKind::L2NormBwd: return "l2norm_bwd";
    case OpKind::GdnRecurrence: return "gdn_recurrence";
    case OpKind::GdnRecurrenceBwd: return "gdn_recurrence_bwd";
    case OpKind::HcInit: return "hc_init";
    case OpKind::HcMix: return "hc_mix";
    case OpKind::HcCombine: return "hc_combine";
    case OpKind::PleLayer: return "ple_layer";
    case OpKind::QsaAttention: return "qsa_attention";
    case OpKind::MtpPrelude: return "mtp_prelude";
    case OpKind::MtpCapture: return "mtp_capture";
    case OpKind::Conv2d: return "conv2d";
    case OpKind::ConvTranspose2d: return "conv_transpose2d";
  }
  return "?";
}

} // namespace sonicboom::planner
