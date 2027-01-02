// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan dense-LLM executor. See vk_llm.h for the session contract and
// core/src/vulkan/shaders/ for the compute-shader operation semantics.
//
// Dense architectures supported:
//   * Gemma-4 (dense text path): per-layer token-embedding (PLE) gate,
//     Q/K per-head RMSNorm, V norm, post-attention / post-FFN / PLE norms,
//     GELU-fp16 activation, shared KV layers, per-layer output scale and
//     final-logit softcapping.
//   * Qwen2 / Qwen2.5 dense: Q/K/V biases, no Q/K norm or post norms, SiLU
//     gated FFN, untied lm head (or tied fallback), proportional-RoPE scaling
//     table and attention score scaling.
//
// The executor is intentionally non-MoE and non-recurrent: llama/qwen3 dense
// GGUF metadata is not recognized by the model loader yet (only "gemma4" and
// "qwen2" are detected today); MoE, Gated DeltaNet and Qwen4 hyper-connection /
// PLE / QSA layers are outside this MVP.

#include "vk_llm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <sonicboom/model/config.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/weights.h>
#include <sonicboom/quant/quantized_tensor.h>

#include "vk_buffer.h"
#include "vk_clo_glue.h"
#include "vk_context.h"

namespace sonicboom::vulkan {

namespace {

constexpr uint32_t kLocalSize = 64;

struct CopySlicePc {
  uint32_t n;
  uint32_t src_off;
  uint32_t dst_off;
  uint32_t pad;
};
static_assert(sizeof(CopySlicePc) == 16);

struct GemvPc {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t M;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
  uint32_t pad4;
};
static_assert(sizeof(GemvPc) == 32);

struct F32ToF16Pc {
  uint32_t M;
  uint32_t K;
  uint32_t Mp;
  uint32_t Kp;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(F32ToF16Pc) == 32);

struct DequantToF16Pc {
  uint32_t format;
  uint32_t N;
  uint32_t K;
  uint32_t Np;
  uint32_t Kp;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(DequantToF16Pc) == 32);

struct GemmF16Pc {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t lda;
  uint32_t ldb;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(GemmF16Pc) == 32);

struct GemmCoopQuantPc {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t lda;
  uint32_t format;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(GemmCoopQuantPc) == 32);

struct EmbedPc {
  uint32_t n_tokens;
  uint32_t dim;
  uint32_t format;
  uint32_t pad0;
  float scale;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(EmbedPc) == 32);

struct EmbedSlicePc {
  uint32_t n_tokens;
  uint32_t row_width;
  uint32_t offset;
  uint32_t dim;
  uint32_t format;
  uint32_t pad0;
  float scale;
  uint32_t pad1;
};
static_assert(sizeof(EmbedSlicePc) == 32);

struct Bf16RoundPc {
  uint32_t n;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

struct SoftcapPc {
  uint32_t n;
  float cap;
  uint32_t pad0, pad1;
};
static_assert(sizeof(Bf16RoundPc) == 16);

struct ArgmaxPc {
  uint32_t n;
  uint32_t pad0, pad1, pad2;
};
static_assert(sizeof(ArgmaxPc) == 16);

struct RmsNormPc {
  uint32_t n_rows;
  uint32_t dim;
  uint32_t weight_offset;
  uint32_t has_weight;
  float eps;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(RmsNormPc) == 32);

struct RmsNormAddPc {
  uint32_t n_rows;
  uint32_t dim;
  uint32_t flags;
  float eps;
  float scale_pre;
  float scale_post;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(RmsNormAddPc) == 32);

struct RopePc {
  uint32_t n_tokens;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  float base;
  float freq_scale;
  float mscale;
  uint32_t flags;
  uint32_t freqs_offset;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(RopePc) == 48);

struct ElemPc {
  uint32_t n;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(ElemPc) == 16);

struct AddBiasPc {
  uint32_t n;
  uint32_t dim;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(AddBiasPc) == 16);

struct ScalePc {
  uint32_t n;
  float scale;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(ScalePc) == 16);

struct KvUpdatePc {
  uint32_t n_new;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t cache_slots;
  uint32_t start_pos;
  uint32_t flags;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(KvUpdatePc) == 32);

struct AttentionDecodePc {
  uint32_t n_heads_q;
  uint32_t n_heads_kv;
  uint32_t head_dim;
  uint32_t pos;
  uint32_t n_slots;
  uint32_t sliding_window;
  uint32_t pad0;
  uint32_t pad1;
  float scale;
  float softcap;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(AttentionDecodePc) == 48);

struct AttentionPrefillPc {
  uint32_t n_heads_q;
  uint32_t n_heads_kv;
  uint32_t head_dim;
  uint32_t start_pos;
  uint32_t n_slots;
  uint32_t sliding_window;
  uint32_t n_tokens;
  uint32_t pad1;
  float scale;
  float softcap;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(AttentionPrefillPc) == 48);

struct KvGcRecordPc {
  uint32_t n_heads_q;
  uint32_t head_dim;
  uint32_t obs_window;
  uint32_t row_idx;
};
static_assert(sizeof(KvGcRecordPc) == 16);

struct KvGcScorePc {
  uint32_t mode;
  uint32_t kv_len;
  uint32_t n_sink;
  uint32_t n_young;
  uint32_t n_obs;
  uint32_t n_heads_q;
  uint32_t n_heads_kv;
  uint32_t head_dim;
  float scale;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(KvGcScorePc) == 48);

struct KvGcCompactPc {
  uint32_t new_kv_len;
  uint32_t row_floats;
  uint32_t mode;
  uint32_t pad;
};
static_assert(sizeof(KvGcCompactPc) == 16);

struct MoeRoutePc {
  uint32_t n_tokens;
  uint32_t n_experts;
  uint32_t n_used;
  uint32_t pad0;
  float weight_scale;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(MoeRoutePc) == 32);

struct MoeGemvPc {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t M;
  uint32_t bytes_per_expert;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(MoeGemvPc) == 32);

struct MoeGateUpPc {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t M;
  uint32_t n_used;
  uint32_t format_g;
  uint32_t format_u;
  uint32_t bytes_g;
  uint32_t bytes_u;
};
static_assert(sizeof(MoeGateUpPc) == 32);

struct MoeDownAccPc {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t M;
  uint32_t n_used;
  uint32_t format;
  uint32_t bytes_per_expert;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MoeDownAccPc) == 32);

struct SharedExpertGatePc {
  uint32_t n_tokens;
  uint32_t dim;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(SharedExpertGatePc) == 16);

struct GdnConvPc {
  uint32_t n_rows;
  uint32_t channels;
  uint32_t kernel;
  uint32_t pad0;
};
static_assert(sizeof(GdnConvPc) == 16);

struct GdnL2NormPc {
  uint32_t n_rows;
  uint32_t heads_k;
  uint32_t heads_v;
  uint32_t dim;
  float eps;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(GdnL2NormPc) == 32);

struct GdnScanPc {
  uint32_t n_rows;
  uint32_t heads_k;
  uint32_t heads_v;
  uint32_t dim;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(GdnScanPc) == 32);

struct GdnNormGatePc {
  uint32_t n_rows;
  uint32_t n_heads;
  uint32_t dim;
  uint32_t pad0;
  float eps;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
};
static_assert(sizeof(GdnNormGatePc) == 32);

struct AttnQSplitPc {
  uint32_t n_tokens;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t pad0;
};
static_assert(sizeof(AttnQSplitPc) == 16);

struct AttnQGatePc {
  uint32_t n;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(AttnQGatePc) == 16);

const char* moe_format_tag(uint32_t format) {
  switch (format) {
    case 3: return "q8_0";
    case 6: return "q4_k";
    case 7: return "q5_k";
    case 8: return "q6_k";
    default: return nullptr;
  }
}

std::string moe_gate_up_shader_name(uint32_t format_g, uint32_t format_u) {
  return std::string("moe_gemv_gate_up_") + moe_format_tag(format_g) + "_" +
         moe_format_tag(format_u);
}

std::string moe_down_acc_shader_name(uint32_t format) {
  return std::string("moe_gemv_down_acc_") + moe_format_tag(format);
}

const char* gemv_shader_name(uint32_t format) {
  switch (format) {
    case 0: return "gemv_f32";
    case 1: return "gemv_f16";
    case 2: return "gemv_bf16";
    case 3: return "gemv_q8_0";
    case 4: return "gemv_q4_0";
    case 5: return "gemv_q5_0";
    case 6: return "gemv_q4_k";
    case 7: return "gemv_q5_k";
    case 8: return "gemv_q6_k";
    default: return nullptr;
  }
}

const char* gemv_pair_shader_name(uint32_t format) {
  switch (format) {
    case 6: return "gemv_pair_q4_k";
    case 7: return "gemv_pair_q5_k";
    case 8: return "gemv_pair_q6_k";
    default: return nullptr;
  }
}

const char* gemv_tile_shader_name(uint32_t format) {
  switch (format) {
    case 0: return "gemv_tile_f32";
    case 1: return "gemv_tile_f16";
    case 2: return "gemv_tile_bf16";
    case 3: return "gemv_tile_q8_0";
    case 4: return "gemv_tile_q4_0";
    case 5: return "gemv_tile_q5_0";
    case 6: return "gemv_tile_q4_k";
    case 7: return "gemv_tile_q5_k";
    case 8: return "gemv_tile_q6_k";
    default: return nullptr;
  }
}

bool quant_format_of(quant::QuantType type, uint32_t* out) {
  switch (type) {
    case quant::QuantType::Q4_K: *out = 6; return true;
    case quant::QuantType::Q5_K: *out = 7; return true;
    case quant::QuantType::Q6_K: *out = 8; return true;
    case quant::QuantType::Q5_0: *out = 5; return true;
    case quant::QuantType::Q8_0: *out = 3; return true;
    case quant::QuantType::Q4_0: *out = 4; return true;
    // Q3_K and the IQ_* formats have no portable Vulkan shader in this MVP.
    default: return false;
  }
}

struct WeightRef {
  VkDeviceBuffer buf;
  uint32_t format = 0;
  bool present = false;
};

bool can_gemv_pair(const WeightRef& a, const WeightRef& b) {
  return a.present && b.present && a.format == b.format &&
         gemv_pair_shader_name(a.format) != nullptr;
}

struct LayerDevice {
  model::LayerConfig lc;
  uint32_t donor = 0;
  bool has_kv = false;
  bool has_q_bias = false;
  bool has_k_bias = false;
  bool has_v_bias = false;
  bool has_scale = false;
  float scale = 1.0f;
  uint32_t rope_flags = 0;
  float attn_scale = 1.0f;

  WeightRef attn_q;
  WeightRef attn_k;
  WeightRef attn_v;
  WeightRef attn_output;
  WeightRef ffn_gate;
  WeightRef ffn_up;
  WeightRef ffn_down;

  VkDeviceBuffer attn_norm;
  VkDeviceBuffer ffn_norm;
  VkDeviceBuffer q_norm;
  VkDeviceBuffer k_norm;
  VkDeviceBuffer post_attn;
  VkDeviceBuffer post_ffn;
  VkDeviceBuffer post_norm;
  VkDeviceBuffer q_bias;
  VkDeviceBuffer k_bias;
  VkDeviceBuffer v_bias;

  // Gemma-4 per-layer input (PLE) gate matrices (f32) and this layer's bf16
  // slice of per_layer_model_proj.
  WeightRef inp_gate;
  WeightRef proj;
  WeightRef per_proj;

  VkDeviceBuffer k_cache;
  VkDeviceBuffer v_cache;
  // Physical slot count allocated for k_cache/v_cache. Equals n_ctx_ in strict
  // mode and for sliding-window layers; bounded by kv_slots_ for full-
  // attention layers when generational KV GC is enabled.
  uint64_t kv_alloc_slots = 0;

  // Qwen3.5-MoE + Gated DeltaNet layer state.
  bool recurrent = false;
  bool moe = false;
  WeightRef gdn_qkv;
  WeightRef gdn_gate;
  WeightRef gdn_beta;
  WeightRef gdn_alpha;
  WeightRef gdn_out;
  VkDeviceBuffer gdn_conv;
  VkDeviceBuffer gdn_dt;
  VkDeviceBuffer gdn_a;
  VkDeviceBuffer gdn_norm;
  VkDeviceBuffer gdn_hist;
  VkDeviceBuffer gdn_mem;

  WeightRef expert_router;
  WeightRef shared_gate;
  WeightRef shared_up;
  WeightRef shared_down;
  VkDeviceBuffer shared_gate_in;

  WeightRef expert_gate;
  WeightRef expert_up;
  WeightRef expert_down;
  uint32_t expert_gate_bpe = 0;
  uint32_t expert_up_bpe = 0;
  uint32_t expert_down_bpe = 0;
  std::vector<const void*> expert_gate_src;
  std::vector<const void*> expert_up_src;
  std::vector<const void*> expert_down_src;
};

class Dispatcher {
 public:
  Dispatcher(VkContext* ctx, bool batch_mode, std::string* error)
      : ctx_(ctx), batch_mode_(batch_mode), error_(error) {}

  void use_replay_command_buffer(VkCommandBuffer cmd) { replay_cmd_ = cmd; }

  bool begin() {
    if (!batch_mode_) return true;
    if (!ctx_->ok()) {
      *error_ = "Vulkan context unavailable: " + ctx_->last_error();
      return false;
    }
    batch_ = replay_cmd_ ? ctx_->begin_replay_batch(replay_cmd_)
                         : ctx_->begin_batch();
    if (!batch_ || !batch_->ok()) {
      *error_ = "Vulkan batch begin failed: " + ctx_->last_error();
      batch_.reset();
      return false;
    }
    return true;
  }

  uint32_t subgroup_size() const {
    return ctx_ ? ctx_->subgroup_size() : 0u;
  }

  bool dispatch(const char* shader,
                std::initializer_list<VkDeviceBuffer*> buffers,
                const void* push, size_t push_bytes, uint32_t gx,
                uint32_t gy = 1, uint32_t gz = 1,
                uint32_t local_size = kLocalSize, uint32_t write_mask = 0) {
    if (gx == 0 || gy == 0 || gz == 0) {
      *error_ = std::string("invalid Vulkan dispatch grid for ") + shader;
      return false;
    }
    const char* eff_shader = vk_clo_resolve(*ctx_, shader, local_size);
    if (!batch_mode_) {
      auto b = ctx_->begin_batch();
      if (!b || !b->ok()) {
        *error_ = "Vulkan batch begin failed: " + ctx_->last_error();
        b.reset();
        return false;
      }
      b->dispatch(eff_shader, buffers, push, push_bytes, gx, gy, gz, local_size,
                  write_mask);
      bool ok = b->ok();
      if (ok) {
        ok = b->submit();
      } else {
        (void)b->submit();
      }
      b.reset();
      if (!ok) {
        if (error_->empty())
          *error_ = std::string("Vulkan dispatch failed in ") + shader + ": " +
                    ctx_->last_error();
        return false;
      }
      return true;
    }
    if (!batch_ || !batch_->ok()) {
      if (error_->empty())
        *error_ = std::string("Vulkan batch failed before ") + shader + ": " +
                  ctx_->last_error();
      return false;
    }
    batch_->dispatch(eff_shader, buffers, push, push_bytes, gx, gy, gz,
                     local_size, write_mask);
    if (!batch_->ok()) {
      if (error_->empty())
        *error_ = std::string("Vulkan dispatch failed in ") + shader + ": " +
                  ctx_->last_error();
      return false;
    }
    return true;
  }

  bool stage_download(VkDeviceBuffer& src, size_t bytes) {
    if (!batch_mode_) return false;
    if (!batch_ || !batch_->ok()) {
      if (error_->empty()) *error_ = "Vulkan batch failed before staging copy";
      return false;
    }
    batch_->copy_to_staging(src.handle(), bytes);
    if (!batch_->ok()) {
      if (error_->empty()) *error_ = "Vulkan staging copy failed: " +
                                     ctx_->last_error();
      return false;
    }
    return true;
  }

  bool upload_device(VkDeviceBuffer& dst, const void* src, size_t bytes) {
    if (!src && bytes > 0) return false;
    if (!batch_mode_) return dst.upload(src, bytes);
    if (!batch_ || !batch_->ok()) {
      if (error_->empty()) *error_ = "Vulkan batch failed before upload";
      return false;
    }
    if (dst.mapped()) return dst.upload(src, bytes);
    if (!batch_->upload_bytes(dst.handle(), 0, src, bytes)) {
      if (error_->empty())
        *error_ = "Vulkan batch upload failed: " + ctx_->last_error();
      return false;
    }
    return true;
  }

  bool end() {
    if (!batch_mode_) return true;
    if (!batch_) {
      if (error_->empty()) *error_ = "Vulkan batch missing at end";
      return false;
    }
    bool ok = batch_->ok();
    if (ok) {
      ok = batch_->submit();
    } else {
      (void)batch_->submit();
    }
    batch_.reset();
    if (!ok) {
      if (error_->empty())
        *error_ = "Vulkan batch submit failed: " + ctx_->last_error();
      return false;
    }
    return true;
  }

 private:
  VkContext* ctx_ = nullptr;
  bool batch_mode_ = true;
  std::string* error_ = nullptr;
  std::unique_ptr<VkContext::Batch> batch_;
  VkCommandBuffer replay_cmd_ = VK_NULL_HANDLE;
};

}  // namespace

struct VkLlmSession::Impl {
  VkContext* ctx_ = nullptr;
  bool initialized_ = false;
  std::string last_error_;

  VkCommandBuffer replay_cmd_ = VK_NULL_HANDLE;
  bool replay_valid_ = false;
  ~Impl() {
    if (ctx_ && replay_cmd_)
      ctx_->free_secondary_command_buffer(replay_cmd_);
  }

  model::ModelArch arch_ = model::ModelArch::Gemma4;
  bool gemma4_ = false;
  bool qwen35moe_ = false;
  enum class ExpertMode { Device, Host, Stream };
  ExpertMode expert_mode_ = ExpertMode::Device;
  uint32_t n_expert_ = 0;
  uint32_t n_used_ = 0;
  uint32_t expert_ff_ = 0;
  uint32_t shared_ff_ = 0;
  float expert_scale_ = 1.0f;
  uint32_t ssm_k_ = 0;
  uint32_t ssm_s_ = 0;
  uint32_t ssm_hk_ = 0;
  uint32_t ssm_hv_ = 0;
  uint32_t ssm_key_dim_ = 0;
  uint32_t ssm_value_dim_ = 0;
  uint32_t ssm_conv_dim_ = 0;
  uint64_t expert_total_bytes_ = 0;
  uint32_t d_ = 0;
  uint32_t ff_ = 0;
  uint32_t per_ = 0;
  uint32_t block_count_ = 0;
  uint32_t vocab_ = 0;
  uint32_t max_q_width_ = 0;
  uint32_t max_kv_width_ = 0;
  uint64_t n_ctx_ = 0;
  uint64_t position_ = 0;
  uint32_t chunk_ = 0;
  uint32_t wg_gemv_ = 128;
  bool batch_submit_ = true;
  bool pending_inputs_ = false;
  std::vector<uint32_t> pending_ids_;
  std::vector<uint32_t> pending_positions_;

  // Generational KV cache GC (gkvgc). Strict mode (kv_gc_enabled_ == false,
  // the default) allocates none of these buffers and dispatches none of the
  // kv_gc_* shaders.
  struct KvGcWorkspace {
    VkDeviceBuffer kv_pos;   // uint32[chunk_] physical slot indices
    VkDeviceBuffer probs;    // float[obs_window * max_nq * max_old]
    VkDeviceBuffer scores;   // float[max_old + 1]
    VkDeviceBuffer keep_map; // uint32[kv_slots_ + 1]
    VkDeviceBuffer scratch;  // float[max_kv_width * kv_slots_]
    std::vector<VkDeviceBuffer> obs_q;  // per global cache-owning layer
  };
  planner::KvGcConfig kv_gc_cfg_{};
  bool kv_gc_explicit_ = false;
  bool kv_gc_enabled_ = false;
  uint64_t kv_slots_ = 0;   // physical cap for full-attention caches
  uint64_t kv_len_ = 0;     // physical live rows in global caches
  uint64_t obs_filled_ = 0; // valid observation rows, capped at obs_window
  planner::KvGcStats kv_gc_stats_{};
  KvGcWorkspace gc_;
  std::vector<uint32_t> kv_gc_pos_host_;

  float rms_eps_ = 0.0f;
  float softcap_ = 0.0f;
  float rope_mscale_ = 1.0f;
  float rope_attn_scale_ = 1.0f;
  float embed_scale_ = 1.0f;
  uint32_t rotary_dims_ = 0;

  WeightRef token_embd_;
  WeightRef output_;
  bool has_output_ = false;
  WeightRef per_layer_token_embd_;
  bool has_rope_freqs_ = false;

  VkDeviceBuffer output_norm_;
  VkDeviceBuffer rope_freqs_;
  VkDeviceBuffer ple_proj_norm_;

  std::vector<LayerDevice> layers_;

  // Reusable activation scratch.
  VkDeviceBuffer ids_;
  VkDeviceBuffer pos_buf_;
  VkDeviceBuffer emb_bf16_;
  VkDeviceBuffer x_a_;
  VkDeviceBuffer x_b_;
  VkDeviceBuffer norm_h_;
  VkDeviceBuffer q_;
  VkDeviceBuffer q_tmp_;
  VkDeviceBuffer q_rope_;
  VkDeviceBuffer k_;
  VkDeviceBuffer k_tmp_;
  VkDeviceBuffer k_rope_;
  VkDeviceBuffer v_;
  VkDeviceBuffer v_tmp_;
  VkDeviceBuffer attn_out_;
  VkDeviceBuffer attn_proj_;
  VkDeviceBuffer o_;
  VkDeviceBuffer x1_;
  VkDeviceBuffer ff_gate_;
  VkDeviceBuffer ff_up_;
  VkDeviceBuffer ff_hidden_;
  VkDeviceBuffer ffn_out_;
  VkDeviceBuffer f2_;
  VkDeviceBuffer head_in_;
  VkDeviceBuffer head_norm_;
  VkDeviceBuffer logits_dev_;
  VkDeviceBuffer argmax_out_;
  VkDeviceBuffer dummy_f32_;
  // Optional f16 prefill staging scratch, grown lazily to the largest matrix
  // seen on the capability-gated prefill path.
  VkDeviceBuffer x16_;
  VkDeviceBuffer w16_;
  // Old scratch buffers retired when x16_/w16_ grow mid-batch; they cannot be
  // destroyed while the command buffer recorded earlier in the same batch
  // still references them. Cleared once the batch has completed.
  std::vector<VkDeviceBuffer> retired_scratch_;
  VkDeviceBuffer ple_a_;
  VkDeviceBuffer ple_b_;
  VkDeviceBuffer ple_tok_;
  VkDeviceBuffer ple_g0_;
  VkDeviceBuffer ple_gated_;
  VkDeviceBuffer ple_g1_;
  VkDeviceBuffer ple_g2_;

  // Qwen3.5-MoE / Gated DeltaNet scratch.
  VkDeviceBuffer q_gate_;
  VkDeviceBuffer gdn_qkv_raw_;
  VkDeviceBuffer gdn_qkv_conv_;
  VkDeviceBuffer gdn_qkv_norm_;
  VkDeviceBuffer gdn_gate_;
  VkDeviceBuffer gdn_beta_;
  VkDeviceBuffer gdn_alpha_;
  VkDeviceBuffer gdn_ds_;
  VkDeviceBuffer gdn_dm_;
  VkDeviceBuffer moe_logits_;
  VkDeviceBuffer moe_ids_;
  VkDeviceBuffer moe_weights_;
  VkDeviceBuffer moe_hidden_;
  VkDeviceBuffer moe_out_;
  VkDeviceBuffer stream_gate_;
  VkDeviceBuffer stream_up_;
  VkDeviceBuffer stream_down_;
  VkDeviceBuffer moe_x_single_;
  VkDeviceBuffer moe_stream_ids_;
  VkDeviceBuffer moe_stream_weights_;
  VkDeviceBuffer moe_single_out_;

  std::vector<float> logits_host_;
  bool logits_valid_ = false;

  bool fail(const std::string& msg) {
    last_error_ = msg;
    return false;
  }
  bool upload_quant(const quant::QuantizedTensor& qt, uint64_t cols,
                    uint64_t rows, WeightRef& ref, const char* what) {
    if (!qt.valid()) {
      return fail(std::string("missing or invalid quantized weight: ") + what);
    }
    const auto& dims = qt.dims();
    if (dims.size() != 2 || dims[0] != cols || dims[1] != rows) {
      return fail(std::string("unexpected shape for ") + what);
    }
    uint32_t fmt = 0;
    if (!quant_format_of(qt.type(), &fmt)) {
      return fail(std::string("unsupported quantized format for ") + what +
                   " (only Q4_K/Q5_K/Q6_K/Q5_0/Q8_0/Q4_0 are supported by "
                   "the Vulkan dense executor)");
    }
    const auto data = qt.data();
    if (data.empty()) {
      return fail(std::string("empty quantized tensor: ") + what);
    }
    if (!ref.buf.create(data.size())) {
      return fail(std::string("Vulkan buffer allocation failed for ") + what +
                   ": " + ctx_->last_error());
    }
    if (!ref.buf.upload(data)) {
      return fail(std::string("Vulkan weight upload failed for ") + what + ": " +
                   ctx_->last_error());
    }
    ref.format = fmt;
    ref.present = true;
    return true;
  }

  bool upload_vec(std::span<const float> s, uint64_t expected,
                  VkDeviceBuffer& out, const char* what, bool required) {
    if (s.empty()) {
      if (required) return fail(std::string("missing required weight: ") + what);
      return true;
    }
    if (s.size() != expected) {
      return fail(std::string("unexpected shape for ") + what);
    }
    if (!out.create(s.size_bytes())) {
      return fail(std::string("Vulkan buffer allocation failed for ") + what +
                   ": " + ctx_->last_error());
    }
    if (!out.upload(s)) {
      return fail(std::string("Vulkan weight upload failed for ") + what + ": " +
                   ctx_->last_error());
    }
    return true;
  }

  bool upload_matrix_f32(std::span<const float> s, uint64_t count,
                         WeightRef& out, const char* what) {
    if (s.empty()) return fail(std::string("missing required weight: ") + what);
    if (s.size() != count) {
      return fail(std::string("unexpected shape for ") + what);
    }
    if (!out.buf.create(s.size_bytes())) {
      return fail(std::string("Vulkan buffer allocation failed for ") + what +
                   ": " + ctx_->last_error());
    }
    if (!out.buf.upload(s)) {
      return fail(std::string("Vulkan weight upload failed for ") + what + ": " +
                   ctx_->last_error());
    }
    out.format = 0;
    out.present = true;
    return true;
  }

  bool upload_bf16_slice(std::span<const uint16_t> whole, uint64_t elems,
                         uint64_t offset_elems, WeightRef& out,
                         const char* what) {
    if (offset_elems > whole.size() || elems > whole.size() - offset_elems) {
      return fail(std::string("unexpected bf16 slice for ") + what);
    }
    const size_t bytes = static_cast<size_t>(elems) * sizeof(uint16_t);
    if (!out.buf.create(bytes)) {
      return fail(std::string("Vulkan buffer allocation failed for ") + what +
                   ": " + ctx_->last_error());
    }
    const auto* p = reinterpret_cast<const std::byte*>(whole.data() + offset_elems);
    if (!out.buf.upload(std::span<const std::byte>(p, bytes))) {
      return fail(std::string("Vulkan weight upload failed for ") + what + ": " +
                   ctx_->last_error());
    }
    out.format = 2;  // bf16
    out.present = true;
    return true;
  }

  bool make_f32(VkDeviceBuffer& b, uint64_t elems, const char* what) {
    if (elems == 0) elems = 1;
    if (elems > std::numeric_limits<size_t>::max() / sizeof(float))
      return fail(std::string("scratch size overflow for ") + what);
    if (!b.create(static_cast<size_t>(elems) * sizeof(float))) {
      return fail(std::string("Vulkan scratch allocation failed for ") +
                   what + ": " + ctx_->last_error());
    }
    return true;
  }

  bool ensure_f16_scratch(VkDeviceBuffer& b, uint64_t elems,
                          const char* what) {
    if (elems == 0) elems = 1;
    if (elems > std::numeric_limits<size_t>::max() / 2u)
      return fail(std::string("scratch size overflow for ") + what);
    const size_t bytes = static_cast<size_t>(elems) * 2u;
    if (b.valid() && b.size() >= bytes) return true;
    if (b.valid()) {
      VkDeviceBuffer fresh;
      if (!fresh.create(bytes)) {
        return fail(std::string("Vulkan scratch allocation failed for ") +
                     what + ": " + ctx_->last_error());
      }
      retired_scratch_.push_back(std::move(b));
      b = std::move(fresh);
      return true;
    }
    if (!b.create(bytes)) {
      return fail(std::string("Vulkan scratch allocation failed for ") +
                   what + ": " + ctx_->last_error());
    }
    return true;
  }

  bool make_u32(VkDeviceBuffer& b, uint64_t elems, const char* what) {
    if (elems == 0) elems = 1;
    if (elems > std::numeric_limits<size_t>::max() / sizeof(uint32_t))
      return fail(std::string("scratch size overflow for ") + what);
    if (!b.create(static_cast<size_t>(elems) * sizeof(uint32_t))) {
      return fail(std::string("Vulkan scratch allocation failed for ") +
                   what + ": " + ctx_->last_error());
    }
    return true;
  }

  bool upload_quant_or_f32(const quant::QuantizedTensor& qt,
                           std::span<const float> f32, uint64_t cols,
                           uint64_t rows, WeightRef& ref, const char* what) {
    if (qt.valid()) return upload_quant(qt, cols, rows, ref, what);
    if (!f32.empty()) return upload_matrix_f32(f32, cols * rows, ref, what);
    return fail(std::string("missing or invalid quantized weight: ") + what);
  }

  bool upload_to_buffer_at(VkDeviceBuffer& b, size_t off, const void* src,
                           size_t bytes, const char* what) {
    if (off > b.size() || bytes > b.size() - off)
      return fail(std::string("Vulkan buffer transfer out of range for ") +
                   what);
    if (bytes == 0) return true;
    if (!src) return fail(std::string("null transfer source for ") + what);
    if (b.mapped_ptr()) {
      std::memcpy(static_cast<std::byte*>(b.mapped_ptr()) + off, src, bytes);
      return true;
    }
    if (!ctx_->upload_buffer(b.handle(), off, src, bytes)) {
      return fail(std::string("Vulkan upload failed for ") + what + ": " +
                   ctx_->last_error());
    }
    return true;
  }

  bool zero_device_buffer(VkDeviceBuffer& b, const char* what) {
    if (!b.valid()) return true;
    std::vector<std::byte> zeros(static_cast<size_t>(b.size()),
                                 std::byte{0});
    if (!b.upload(zeros.data(), zeros.size())) {
      return fail(std::string("Vulkan zero init failed for ") + what + ": " +
                   ctx_->last_error());
    }
    return true;
  }

  bool collect_experts(const std::vector<quant::QuantizedTensor>& views,
                       uint64_t cols, uint64_t rows, uint32_t n_expert,
                       WeightRef& ref, uint32_t& bpe_out,
                       std::vector<const void*>& src_out, const char* what) {
    if (n_expert == 0)
      return fail(std::string("zero expert count for ") + what);
    if (views.size() != n_expert)
      return fail(std::string("expected ") + std::to_string(n_expert) +
                   " expert views for " + what + ", got " +
                   std::to_string(views.size()));
    uint32_t fmt = 0;
    uint64_t bpe = 0;
    src_out.assign(n_expert, nullptr);
    for (uint32_t e = 0; e < n_expert; ++e) {
      const auto& qt = views[e];
      if (!qt.valid())
        return fail(std::string("invalid expert view ") + std::to_string(e) +
                     " for " + what);
      const auto& dims = qt.dims();
      if (dims.size() != 2 || dims[0] != cols || dims[1] != rows)
        return fail(std::string("unexpected shape for expert ") +
                     std::to_string(e) + " of " + what);
      uint32_t f = 0;
      if (!quant_format_of(qt.type(), &f))
        return fail(std::string("unsupported quantized format for ") + what);
      if (f != 3u && f != 6u && f != 7u && f != 8u)
        return fail(std::string("MoE expert shader supports only Q4_K/Q5_K/"
                                "Q6_K/Q8_0; unsupported format for ") +
                     what);
      const auto data = qt.data();
      if (data.empty())
        return fail(std::string("empty expert data for ") + what);
      if (e == 0) {
        fmt = f;
        bpe = data.size();
        if (bpe > 0xffffffffull)
          return fail(std::string("expert slice exceeds 32-bit range for ") +
                       what);
      } else if (f != fmt || data.size() != bpe) {
        return fail(std::string("inconsistent expert format/size for ") +
                     what);
      }
      src_out[e] = data.data();
    }
    const uint64_t total = bpe * n_expert;
    if (total > 0xffffffffull)
      return fail(std::string("stacked expert tensor exceeds 32-bit shader "
                              "index range for ") +
                   what);
    ref.format = fmt;
    ref.present = true;
    bpe_out = static_cast<uint32_t>(bpe);
    return true;
  }

  bool upload_one_expert_stacked(WeightRef& ref,
                                 const std::vector<const void*>& srcs,
                                 uint32_t bpe, uint32_t n_expert, bool host,
                                 const char* what) {
    ref.buf.reset();
    const uint64_t total64 = uint64_t(bpe) * n_expert;
    if (total64 == 0 || total64 > 0xffffffffull)
      return fail(std::string("invalid stacked expert size for ") + what);
    const size_t total = static_cast<size_t>(total64);
    if (host) {
      if (!ref.buf.create_host_pinned(total)) {
        return fail(std::string("Vulkan host-pinned expert allocation "
                                "failed for ") +
                     what + ": " + ctx_->last_error());
      }
    } else if (!ref.buf.create(total)) {
      return fail(std::string("Vulkan expert allocation failed for ") + what +
                   ": " + ctx_->last_error());
    }
    bool contiguous = true;
    const auto* base = static_cast<const char*>(srcs[0]);
    for (uint32_t e = 0; e < n_expert; ++e) {
      if (srcs[e] != base + size_t(e) * bpe) {
        contiguous = false;
        break;
      }
    }
    if (host) {
      auto* dst = static_cast<char*>(ref.buf.mapped_ptr());
      if (!dst) {
        ref.buf.reset();
        return fail(std::string("host-pinned expert buffer is not mapped "
                                "for ") +
                     what);
      }
      for (uint32_t e = 0; e < n_expert; ++e)
        std::memcpy(dst + size_t(e) * bpe, srcs[e], bpe);
      return true;
    }
    if (contiguous) {
      if (!upload_to_buffer_at(ref.buf, 0, srcs[0], total, what)) {
        ref.buf.reset();
        return false;
      }
      return true;
    }
    // Merged gate/up views interleave per expert; pack contiguously once.
    std::vector<std::byte> packed(total);
    for (uint32_t e = 0; e < n_expert; ++e)
      std::memcpy(packed.data() + size_t(e) * bpe, srcs[e], bpe);
    if (!ref.buf.upload(packed.data(), packed.size())) {
      ref.buf.reset();
      return fail(std::string("Vulkan expert upload failed for ") + what +
                   ": " + ctx_->last_error());
    }
    return true;
  }

  void clear_expert_storage() {
    for (auto& ld : layers_) {
      ld.expert_gate.buf.reset();
      ld.expert_up.buf.reset();
      ld.expert_down.buf.reset();
    }
    stream_gate_.reset();
    stream_up_.reset();
    stream_down_.reset();
  }

  bool upload_all_experts(ExpertMode mode) {
    if (mode == ExpertMode::Stream) {
      uint32_t mg = 0, mu = 0, md = 0;
      for (const auto& ld : layers_) {
        mg = std::max(mg, ld.expert_gate_bpe);
        mu = std::max(mu, ld.expert_up_bpe);
        md = std::max(md, ld.expert_down_bpe);
      }
      if (mg == 0 || mu == 0 || md == 0)
        return fail("stream mode requires non-empty expert tensors");
      auto alloc = [&](VkDeviceBuffer& b, uint32_t bpe, const char* what) {
        const uint64_t bytes = uint64_t(bpe) * n_used_;
        if (bytes == 0 || bytes > 0xffffffffull)
          return fail(std::string("invalid stream slab size for ") + what);
        if (!b.create(static_cast<size_t>(bytes)))
          return fail(std::string("Vulkan stream slab allocation failed for ") +
                       what + ": " + ctx_->last_error());
        return true;
      };
      if (!alloc(stream_gate_, mg, "stream_gate")) return false;
      if (!alloc(stream_up_, mu, "stream_up")) return false;
      if (!alloc(stream_down_, md, "stream_down")) return false;
      return true;
    }
    const bool host = (mode == ExpertMode::Host);
    for (auto& ld : layers_) {
      if (!upload_one_expert_stacked(ld.expert_gate, ld.expert_gate_src,
                                     ld.expert_gate_bpe, n_expert_, host,
                                     "routed expert gate") ||
          !upload_one_expert_stacked(ld.expert_up, ld.expert_up_src,
                                     ld.expert_up_bpe, n_expert_, host,
                                     "routed expert up") ||
          !upload_one_expert_stacked(ld.expert_down, ld.expert_down_src,
                                     ld.expert_down_bpe, n_expert_, host,
                                     "routed expert down")) {
        clear_expert_storage();
        return false;
      }
    }
    return true;
  }

  bool host_memory_supported() {
    VkDeviceBuffer probe;
    if (!probe.create_host_pinned(64, false)) return false;
    return true;
  }

  std::vector<ExpertMode> choose_expert_modes() {
    const auto& info = ctx_->info();
    const uint64_t base = ctx_->memory_stats().used_bytes;
    const uint64_t margin = uint64_t(256) << 20;
    uint64_t modeled = base + expert_total_bytes_;
    if (modeled <= std::numeric_limits<uint64_t>::max() - margin)
      modeled += margin;
    const bool fits_vram =
        info.device_local_bytes > 0 && modeled <= info.device_local_bytes;
    const bool fits_ram =
        info.system_ram_bytes > modeled &&
        (info.system_ram_bytes - modeled) >= (uint64_t(2) << 30);
    const bool host_ok =
        !info.uma_active && fits_ram && host_memory_supported();
    bool explicit_mode = false;
    ExpertMode requested = ExpertMode::Device;
    if (const char* v = std::getenv("SONICBOOM_VK_EXPERT_MODE"); v && *v) {
      if (std::strcmp(v, "auto") == 0) {
        explicit_mode = false;
      } else if (std::strcmp(v, "device") == 0) {
        requested = ExpertMode::Device;
        explicit_mode = true;
      } else if (std::strcmp(v, "host") == 0) {
        requested = ExpertMode::Host;
        explicit_mode = true;
      } else if (std::strcmp(v, "stream") == 0) {
        requested = ExpertMode::Stream;
        explicit_mode = true;
      } else {
        std::fprintf(stderr,
                     "[vulkan] invalid SONICBOOM_VK_EXPERT_MODE='%s' "
                     "(expected auto/device/host/stream); using auto\n",
                     v);
      }
    }
    if (explicit_mode) return {requested};
    std::vector<ExpertMode> modes;
    if (info.uma_active) {
      modes.push_back(ExpertMode::Device);
      modes.push_back(ExpertMode::Stream);
      return modes;
    }
    if (fits_vram) {
      modes.push_back(ExpertMode::Device);
      if (host_ok) modes.push_back(ExpertMode::Host);
      modes.push_back(ExpertMode::Stream);
      return modes;
    }
    if (host_ok) modes.push_back(ExpertMode::Host);
    modes.push_back(ExpertMode::Stream);
    return modes;
  }

  const char* expert_mode_name(ExpertMode m) const {
    switch (m) {
      case ExpertMode::Device: return "device";
      case ExpertMode::Host: return "host";
      case ExpertMode::Stream: return "stream";
    }
    return "device";
  }

  bool zero_gdn_states() {
    if (!qwen35moe_) return true;
    for (size_t l = 0; l < layers_.size(); ++l) {
      auto& ld = layers_[l];
      if (!ld.recurrent) continue;
      if (!zero_device_buffer(ld.gdn_hist, "gdn_hist") ||
          !zero_device_buffer(ld.gdn_mem, "gdn_mem"))
        return false;
    }
    return true;
  }

  bool init_impl(const model::Gemma4Model& model, uint64_t n_ctx) {
    last_error_.clear();
    if (initialized_) return fail("VkLlmSession is already initialized");
    const auto& cfg = model.config;
    const auto& w = model.weights;
    if (!cfg.valid()) return fail("invalid model config");

    arch_ = cfg.arch;
    if (arch_ != model::ModelArch::Gemma4 &&
        arch_ != model::ModelArch::Qwen2 &&
        arch_ != model::ModelArch::Qwen35Moe) {
      return fail(
          "Vulkan executor supports Gemma-4, Qwen2/Qwen2.5 dense and "
          "Qwen3.5-MoE (Gated DeltaNet + full attention) models; Qwen4 and "
          "other architectures are not supported");
    }
    gemma4_ = (arch_ == model::ModelArch::Gemma4);
    qwen35moe_ = (arch_ == model::ModelArch::Qwen35Moe);
    expert_total_bytes_ = 0;
    ctx_ = &VkContext::get();
    if (!ctx_->ok()) {
      return fail("Vulkan context unavailable: " + ctx_->last_error());
    }
    {
      std::string clo_err;
      if (!vk_clo_prewarm(*ctx_, &clo_err)) {
#ifdef SONICBOOM_EMBEDDED_RUNTIME
        // The embedded runtime has no MLIR CLO compiler: vk_clo_prewarm
        // returns false and vk_clo_resolve keeps the embedded shader names,
        // so the pre-compiled GLSL→SPIR-V shaders are used.
        (void)clo_err;
#else
        return fail(clo_err.empty() ? "CLO SPIR-V prewarm failed" : clo_err);
#endif
      }
    }

    if (cfg.block_count == 0) return fail("model has zero blocks");
    if (w.blocks.size() != cfg.block_count)
      return fail("weight block count does not match config");
    if (!model.plan.empty() && model.plan.size() != cfg.block_count)
      return fail("execution plan size does not match config");
    if (cfg.vocab_size == 0 || cfg.vocab_size > 0xffffffffull)
      return fail("vocabulary size out of range");
    if (cfg.embedding_length == 0 || cfg.feed_forward_length == 0)
      return fail("embedding/feed-forward length is zero");
    if (cfg.head_count == 0 || cfg.head_count_kv == 0 ||
        cfg.head_count % cfg.head_count_kv != 0)
      return fail("invalid attention head counts");

    d_ = cfg.embedding_length;
    ff_ = cfg.feed_forward_length;
    per_ = cfg.per_layer_input;
    block_count_ = cfg.block_count;
    vocab_ = static_cast<uint32_t>(cfg.vocab_size);
    rms_eps_ = cfg.rms_epsilon;
    softcap_ = gemma4_ ? cfg.final_logit_softcapping : 0.0f;
    rope_mscale_ = w.rope_mscale;
    rope_attn_scale_ = w.rope_attn_scale > 0.0f ? w.rope_attn_scale : 1.0f;
    rotary_dims_ = cfg.rope_dimension_count;
    embed_scale_ = gemma4_ ? static_cast<float>(std::sqrt(double(d_))) : 1.0f;

    if (qwen35moe_) {
      if (cfg.recurrent_layers.size() != block_count_)
        return fail("qwen35moe recurrent layer map does not match blocks");
      if (cfg.n_expert == 0 || cfg.n_expert > 512)
        return fail("qwen35moe expert count out of supported range (1..512)");
      if (cfg.n_expert_used == 0 || cfg.n_expert_used > 64 ||
          cfg.n_expert_used > cfg.n_expert)
        return fail(
            "qwen35moe expert_used_count out of supported range (1..64, "
            "<= expert_count)");
      if (cfg.expert_ff == 0 || cfg.shared_expert_ff == 0)
        return fail("qwen35moe expert feed-forward length is zero");
      if (!(cfg.expert_weights_scale >= 0.0f) ||
          !std::isfinite(cfg.expert_weights_scale))
        return fail("qwen35moe expert_weights_scale is invalid");
      if (cfg.ssm_conv_kernel < 2 || cfg.ssm_state_size == 0 ||
          cfg.ssm_group_count == 0 || cfg.ssm_time_step_rank == 0 ||
          cfg.ssm_time_step_rank % cfg.ssm_group_count != 0)
        return fail("qwen35moe Gated DeltaNet geometry is invalid");
      n_expert_ = cfg.n_expert;
      n_used_ = cfg.n_expert_used;
      expert_ff_ = cfg.expert_ff;
      shared_ff_ = cfg.shared_expert_ff;
      expert_scale_ = cfg.expert_weights_scale;
      ssm_k_ = cfg.ssm_conv_kernel;
      ssm_s_ = cfg.ssm_state_size;
      ssm_hk_ = cfg.ssm_group_count;
      ssm_hv_ = cfg.ssm_time_step_rank;
      const uint64_t key_dim = uint64_t(ssm_hk_) * ssm_s_;
      const uint64_t value_dim = uint64_t(ssm_hv_) * ssm_s_;
      const uint64_t conv_dim = 2 * key_dim + value_dim;
      if (key_dim > 0xffffffffull || value_dim > 0xffffffffull ||
          conv_dim > 0xffffffffull)
        return fail("qwen35moe Gated DeltaNet geometry exceeds 32-bit range");
      if (cfg.ssm_inner_size != value_dim)
        return fail("qwen35moe ssm inner_size mismatch");
      ssm_key_dim_ = static_cast<uint32_t>(key_dim);
      ssm_value_dim_ = static_cast<uint32_t>(value_dim);
      ssm_conv_dim_ = static_cast<uint32_t>(conv_dim);
      const uint32_t exp_block = 256;
      if ((d_ % exp_block) != 0 || (expert_ff_ % exp_block) != 0)
        return fail(
            "qwen35moe embedding/expert width must be a multiple of 256 for "
            "the K-quant expert shaders");
    }

    uint64_t nc = n_ctx;
    if (nc == 0) {
      const uint64_t limit = cfg.context_length ? cfg.context_length : 2048;
      nc = std::min<uint64_t>(limit, 4096);
      if (nc == 0) nc = 2048;
    }
    if (nc > 0xffffffffull)
      return fail("n_ctx exceeds the Vulkan shader 32-bit range");
    n_ctx_ = nc;
    chunk_ = static_cast<uint32_t>(std::min<uint64_t>(64, n_ctx_));

    // Generational KV GC: off by default (strict mode allocates and dispatches
    // nothing extra). An explicit config set before init wins; otherwise the
    // SONICBOOM_KV_GC* environment opts in.
    if (!kv_gc_explicit_) {
      kv_gc_cfg_ = planner::kv_gc_config_from_env();
      planner::kv_gc_sanitize(kv_gc_cfg_);
    }
    kv_gc_enabled_ = kv_gc_cfg_.enabled;
    kv_slots_ = kv_gc_enabled_
                    ? std::min<uint64_t>(n_ctx_, kv_gc_cfg_.budget)
                    : n_ctx_;
    if (kv_gc_enabled_) {
      if (kv_gc_cfg_.n_sink > 0xffffffffull ||
          kv_gc_cfg_.n_young > 0xffffffffull ||
          kv_gc_cfg_.obs_window > 4096u)
        return fail("KV GC config exceeds 32-bit shader range");
      if (kv_gc_cfg_.n_sink + kv_gc_cfg_.n_young >= kv_slots_)
        return fail("KV GC budget leaves no collectable generation");
    }

    // Environment tuning knobs.
    wg_gemv_ = 128;
    if (const char* v = std::getenv("SONICBOOM_VK_WG_GEMV"); v && *v) {
      char* end = nullptr;
      const unsigned long n = std::strtoul(v, &end, 10);
      if (end && *end == '\0' &&
          (n == 32 || n == 64 || n == 128 || n == 256)) {
        wg_gemv_ = static_cast<uint32_t>(n);
      } else {
        std::fprintf(stderr,
                     "[vulkan] invalid SONICBOOM_VK_WG_GEMV='%s' (expected "
                     "32/64/128/256); using 128\n",
                     v);
      }
    }
    batch_submit_ = true;
    if (const char* v = std::getenv("SONICBOOM_VK_BATCH_SUBMIT"); v && *v) {
      if (std::strcmp(v, "0") == 0) {
        batch_submit_ = false;
      } else if (std::strcmp(v, "1") == 0) {
        batch_submit_ = true;
      } else {
        std::fprintf(stderr,
                     "[vulkan] invalid SONICBOOM_VK_BATCH_SUBMIT='%s' (expected "
                     "0/1); using 1\n",
                     v);
      }
    }

    if (!upload_quant(w.token_embd, d_, vocab_, token_embd_,
                      "token_embd.weight"))
      return false;
    if (!w.output.data().empty()) {
      if (!upload_quant(w.output, d_, vocab_, output_, "output.weight"))
        return false;
      has_output_ = true;
    } else {
      has_output_ = false;
    }
    if (!upload_vec(w.output_norm, d_, output_norm_, "output_norm.weight",
                    true))
      return false;

    if (!w.rope_freqs.empty()) {
      if (!rope_freqs_.create(w.rope_freqs.size_bytes()))
        return fail("Vulkan buffer allocation failed for rope_freqs: " +
                    ctx_->last_error());
      if (!rope_freqs_.upload(w.rope_freqs))
        return fail("Vulkan weight upload failed for rope_freqs: " +
                    ctx_->last_error());
      has_rope_freqs_ = true;
    }

    if (gemma4_ && per_ > 0) {
      const uint64_t per_cols = uint64_t(block_count_) * per_;
      if (per_cols > 0xffffffffull)
        return fail("per-layer token embedding width exceeds 32-bit range");
      if (!upload_quant(w.per_layer_token_embd, per_cols, vocab_,
                        per_layer_token_embd_,
                        "per_layer_token_embd.weight"))
        return false;
      if (!upload_vec(w.per_layer_proj_norm, per_, ple_proj_norm_,
                      "per_layer_proj_norm.weight", true))
        return false;
      const uint64_t expected_bf16 =
          uint64_t(block_count_) * uint64_t(per_) * uint64_t(d_);
      if (w.per_layer_model_proj.size() != expected_bf16)
        return fail("unexpected shape for per_layer_model_proj.weight");
    }

    layers_.clear();
    layers_.reserve(block_count_);
    for (uint32_t l = 0; l < block_count_; ++l) {
      LayerDevice ld;
      ld.lc = !model.plan.empty() ? model.plan[l] : cfg.layer_config(l);
      const model::LayerConfig& lc = ld.lc;
      if (lc.n_heads_q == 0 || lc.n_heads_kv == 0 ||
          lc.n_heads_q % lc.n_heads_kv != 0)
        return fail("invalid head counts in layer plan");
      if (lc.head_dim == 0 || lc.head_dim > 1024)
        return fail("head_dim out of supported range (max 1024)");
      if (rotary_dims_ != 0 &&
          (rotary_dims_ > lc.head_dim || (rotary_dims_ % 2) != 0))
        return fail("rotary dimension count exceeds head_dim");
      if (lc.sliding_window > 0xffffffffull)
        return fail("sliding window exceeds 32-bit range");

      const uint64_t q_width = uint64_t(lc.n_heads_q) * lc.head_dim;
      const uint64_t kv_width = uint64_t(lc.n_heads_kv) * lc.head_dim;
      if (q_width > 0xffffffffull || kv_width > 0xffffffffull)
        return fail("attention projection width exceeds 32-bit range");
      const uint64_t q_scratch_width =
          qwen35moe_ ? 2 * q_width : q_width;
      if (q_scratch_width > 0xffffffffull)
        return fail("attention projection width exceeds 32-bit range");
      max_q_width_ =
          std::max(max_q_width_, static_cast<uint32_t>(q_scratch_width));
      max_kv_width_ = std::max(max_kv_width_, static_cast<uint32_t>(kv_width));

      const auto& bw = w.blocks[l];
      if (qwen35moe_) {
        if (!upload_vec(bw.attn_norm, d_, ld.attn_norm, "attn_norm.weight",
                        true))
          return false;
        if (!upload_vec(bw.ffn_norm, d_, ld.ffn_norm, "ffn_norm.weight",
                        true))
          return false;
        const bool recurrent = l < cfg.recurrent_layers.size() &&
                               cfg.recurrent_layers[l];
        ld.recurrent = recurrent;
        ld.moe = true;
        if (recurrent) {
          if (!upload_quant_or_f32(bw.gdn_qkv, bw.gdn_qkv_f32, d_,
                                   ssm_conv_dim_, ld.gdn_qkv,
                                   "attn_qkv.weight"))
            return false;
          if (!upload_quant_or_f32(bw.gdn_gate, bw.gdn_gate_f32, d_,
                                   ssm_value_dim_, ld.gdn_gate,
                                   "attn_gate.weight"))
            return false;
          if (!upload_quant_or_f32(bw.gdn_beta, bw.gdn_beta_f32, d_, ssm_hv_,
                                   ld.gdn_beta, "ssm_beta.weight"))
            return false;
          if (!upload_quant_or_f32(bw.gdn_alpha, bw.gdn_alpha_f32, d_,
                                   ssm_hv_, ld.gdn_alpha, "ssm_alpha.weight"))
            return false;
          if (!upload_quant_or_f32(bw.gdn_out, bw.gdn_out_f32, ssm_value_dim_,
                                   d_, ld.gdn_out, "ssm_out.weight"))
            return false;
          if (!upload_vec(bw.gdn_conv, uint64_t(ssm_k_) * ssm_conv_dim_,
                          ld.gdn_conv, "ssm_conv1d.weight", true))
            return false;
          if (!upload_vec(bw.gdn_dt, ssm_hv_, ld.gdn_dt, "ssm_dt.bias",
                          true))
            return false;
          if (!upload_vec(bw.gdn_a, ssm_hv_, ld.gdn_a, "ssm_a", true))
            return false;
          if (!upload_vec(bw.gdn_norm, ssm_s_, ld.gdn_norm,
                          "ssm_norm.weight", true))
            return false;
          const uint64_t hist_elems = uint64_t(ssm_k_ - 1) * ssm_conv_dim_;
          const uint64_t mem_elems =
              uint64_t(ssm_hv_) * ssm_s_ * ssm_s_;
          if (hist_elems > 0xffffffffull || mem_elems > 0xffffffffull)
            return fail("qwen35moe GDN state exceeds 32-bit shader range");
          if (!make_f32(ld.gdn_hist, hist_elems, "gdn_hist")) return false;
          if (!make_f32(ld.gdn_mem, mem_elems, "gdn_mem")) return false;
          if (!zero_device_buffer(ld.gdn_hist, "gdn_hist") ||
              !zero_device_buffer(ld.gdn_mem, "gdn_mem"))
            return false;
          ld.has_kv = false;
          ld.donor = l;
          ld.rope_flags = 0;
        } else {
          if (!upload_quant(bw.attn_q, d_, 2 * q_width, ld.attn_q,
                            "attn_q.weight"))
            return false;
          if (!upload_quant(bw.attn_output, q_width, d_, ld.attn_output,
                            "attn_output.weight"))
            return false;
          if (!upload_quant(bw.attn_k, d_, kv_width, ld.attn_k,
                            "attn_k.weight"))
            return false;
          if (!upload_quant(bw.attn_v, d_, kv_width, ld.attn_v,
                            "attn_v.weight"))
            return false;
          if (!upload_vec(bw.attn_q_norm, lc.head_dim, ld.q_norm,
                          "attn_q_norm.weight", true))
            return false;
          if (!upload_vec(bw.attn_k_norm, lc.head_dim, ld.k_norm,
                          "attn_k_norm.weight", true))
            return false;
          ld.has_kv = true;
          ld.donor = l;
          ld.rope_flags = 0;
          ld.attn_scale = static_cast<float>(
                             1.0 / std::sqrt(double(lc.head_dim))) *
                          rope_attn_scale_;
          const uint64_t cache_slots =
              (kv_gc_enabled_ && lc.sliding_window == 0) ? kv_slots_ : n_ctx_;
          const uint64_t cache_elems = cache_slots * kv_width;
          if (cache_elems > 0xffffffffull)
            return fail("KV cache size exceeds 32-bit shader index range");
          if (!make_f32(ld.k_cache, cache_elems, "k_cache")) return false;
          if (!make_f32(ld.v_cache, cache_elems, "v_cache")) return false;
          ld.kv_alloc_slots = cache_slots;
        }
        if (!bw.expert_router_f32.empty()) {
          if (!upload_matrix_f32(bw.expert_router_f32,
                                 uint64_t(d_) * n_expert_, ld.expert_router,
                                 "ffn_gate_inp.weight"))
            return false;
        } else if (!upload_quant(bw.expert_router, d_, n_expert_,
                                 ld.expert_router, "ffn_gate_inp.weight")) {
          return false;
        }
        if (!collect_experts(bw.expert_gate, d_, expert_ff_, n_expert_,
                             ld.expert_gate, ld.expert_gate_bpe,
                             ld.expert_gate_src, "ffn_gate_exps.weight"))
          return false;
        if (!collect_experts(bw.expert_up, d_, expert_ff_, n_expert_,
                             ld.expert_up, ld.expert_up_bpe,
                             ld.expert_up_src, "ffn_up_exps.weight"))
          return false;
        if (!collect_experts(bw.expert_down, expert_ff_, d_, n_expert_,
                             ld.expert_down, ld.expert_down_bpe,
                             ld.expert_down_src, "ffn_down_exps.weight"))
          return false;
        const uint64_t layer_expert_bytes =
            uint64_t(n_expert_) *
            (uint64_t(ld.expert_gate_bpe) + ld.expert_up_bpe +
             ld.expert_down_bpe);
        if (layer_expert_bytes >
            std::numeric_limits<uint64_t>::max() - expert_total_bytes_)
          return fail("expert weight size overflow");
        expert_total_bytes_ += layer_expert_bytes;
        if (!upload_quant(bw.shared_gate, d_, shared_ff_, ld.shared_gate,
                          "ffn_gate_shexp.weight"))
          return false;
        if (!upload_quant(bw.shared_up, d_, shared_ff_, ld.shared_up,
                          "ffn_up_shexp.weight"))
          return false;
        if (!upload_quant(bw.shared_down, shared_ff_, d_, ld.shared_down,
                          "ffn_down_shexp.weight"))
          return false;
        if (!upload_vec(bw.shared_gate_in, d_, ld.shared_gate_in,
                        "ffn_gate_inp_shexp.weight", true))
          return false;
        layers_.push_back(std::move(ld));
        continue;
      }
      if (!upload_vec(bw.attn_norm, d_, ld.attn_norm, "attn_norm.weight", true))
        return false;
      if (!upload_vec(bw.ffn_norm, d_, ld.ffn_norm, "ffn_norm.weight", true))
        return false;
      if (!upload_quant(bw.attn_q, d_, q_width, ld.attn_q, "attn_q.weight"))
        return false;
      if (!upload_quant(bw.attn_output, q_width, d_, ld.attn_output,
                        "attn_output.weight"))
        return false;
      if (!upload_quant(bw.ffn_gate, d_, ff_, ld.ffn_gate, "ffn_gate.weight"))
        return false;
      if (!upload_quant(bw.ffn_up, d_, ff_, ld.ffn_up, "ffn_up.weight"))
        return false;
      if (!upload_quant(bw.ffn_down, ff_, d_, ld.ffn_down, "ffn_down.weight"))
        return false;

      if (!bw.attn_q_bias.empty()) {
        if (!upload_vec(bw.attn_q_bias, q_width, ld.q_bias, "attn_q.bias", true))
          return false;
        ld.has_q_bias = true;
      }
      if (!bw.attn_k_bias.empty()) {
        if (!upload_vec(bw.attn_k_bias, kv_width, ld.k_bias, "attn_k.bias",
                        true))
          return false;
        ld.has_k_bias = true;
      }
      if (!bw.attn_v_bias.empty()) {
        if (!upload_vec(bw.attn_v_bias, kv_width, ld.v_bias, "attn_v.bias",
                        true))
          return false;
        ld.has_v_bias = true;
      }
      // attn_output.bias is intentionally not applied, matching the model
      // recipe/emitter (WeightSlot::None for the attention output bias).

      if (gemma4_) {
        if (!upload_vec(bw.attn_q_norm, lc.head_dim, ld.q_norm,
                        "attn_q_norm.weight", true))
          return false;
        if (!upload_vec(bw.post_attention_norm, d_, ld.post_attn,
                        "post_attention_norm.weight", true))
          return false;
        if (!upload_vec(bw.post_ffw_norm, d_, ld.post_ffn,
                        "post_ffw_norm.weight", true))
          return false;
      }

      ld.has_kv = cfg.has_kv(l);
      ld.donor = ld.has_kv ? l : cfg.kv_donor_layer(l);
      if (ld.donor >= block_count_)
        return fail("invalid KV donor layer index");
      ld.rope_flags =
          (has_rope_freqs_ && lc.attention == model::AttentionKind::Global) ? 1u
                                                                           : 0u;
      if (ld.rope_flags != 0) {
        const uint64_t need =
            (rotary_dims_ ? rotary_dims_ : lc.head_dim) / 2;
        if (need > w.rope_freqs.size())
          return fail("rope_freqs table is too small for a global layer");
      }
      ld.attn_scale =
          gemma4_ ? 1.0f
                  : static_cast<float>(1.0 / std::sqrt(double(lc.head_dim))) *
                        rope_attn_scale_;

      if (ld.has_kv) {
        if (!upload_quant(bw.attn_k, d_, kv_width, ld.attn_k,
                          "attn_k.weight"))
          return false;
        if (!upload_quant(bw.attn_v, d_, kv_width, ld.attn_v,
                          "attn_v.weight"))
          return false;
        if (gemma4_) {
          if (!upload_vec(bw.attn_k_norm, lc.head_dim, ld.k_norm,
                          "attn_k_norm.weight", true))
            return false;
        }
        const uint64_t cache_slots =
            (kv_gc_enabled_ && lc.sliding_window == 0) ? kv_slots_ : n_ctx_;
        const uint64_t cache_elems = cache_slots * kv_width;
        if (cache_elems > 0xffffffffull)
          return fail("KV cache size exceeds 32-bit shader index range");
        if (!make_f32(ld.k_cache, cache_elems, "k_cache")) return false;
        if (!make_f32(ld.v_cache, cache_elems, "v_cache")) return false;
        ld.kv_alloc_slots = cache_slots;
      }

      if (gemma4_ && per_ > 0) {
        if (!upload_matrix_f32(bw.inp_gate, uint64_t(per_) * d_, ld.inp_gate,
                               "inp_gate.weight"))
          return false;
        if (!upload_matrix_f32(bw.proj, uint64_t(d_) * per_, ld.proj,
                               "proj.weight"))
          return false;
        if (!upload_vec(bw.post_norm, d_, ld.post_norm, "post_norm.weight",
                        true))
          return false;
        if (!upload_bf16_slice(w.per_layer_model_proj,
                               uint64_t(per_) * d_,
                               uint64_t(l) * per_ * d_, ld.per_proj,
                               "per_layer_model_proj.weight"))
          return false;
        if (!bw.layer_output_scale.empty()) {
          if (bw.layer_output_scale.size() != 1)
            return fail("unexpected shape for layer_output_scale.weight");
          ld.has_scale = true;
          ld.scale = bw.layer_output_scale[0];
        }
      } else if (gemma4_) {
        if (!bw.layer_output_scale.empty()) {
          if (bw.layer_output_scale.size() != 1)
            return fail("unexpected shape for layer_output_scale.weight");
          ld.has_scale = true;
          ld.scale = bw.layer_output_scale[0];
        }
      }

      layers_.push_back(std::move(ld));
    }

    if (!qwen35moe_) {
      for (uint32_t l = 0; l < block_count_; ++l) {
        const auto& ld = layers_[l];
        if (!ld.has_kv) {
          const auto& donor = layers_[ld.donor];
          if (!donor.has_kv)
            return fail("shared KV layer donor does not own a KV cache");
          if (donor.lc.head_dim != ld.lc.head_dim ||
              donor.lc.n_heads_kv != ld.lc.n_heads_kv)
            return fail("shared KV layer geometry does not match its donor");
        }
      }
    }

    if (qwen35moe_) {
      const auto modes = choose_expert_modes();
      ExpertMode chosen = ExpertMode::Device;
      bool uploaded = false;
      for (size_t i = 0; i < modes.size(); ++i) {
        last_error_.clear();
        if (upload_all_experts(modes[i])) {
          chosen = modes[i];
          uploaded = true;
          break;
        }
        if (i + 1 < modes.size()) {
          std::fprintf(stderr,
                       "[vulkan] expert mode %s failed (%s); trying %s\n",
                       expert_mode_name(modes[i]), last_error_.c_str(),
                       expert_mode_name(modes[i + 1]));
          clear_expert_storage();
        }
      }
      if (!uploaded) return false;
      expert_mode_ = chosen;
      std::fprintf(stderr, "[vulkan] Qwen3.5-MoE expert mode=%s\n",
                   expert_mode_name(expert_mode_));
    }

    // Scratch sized once for the largest chunk / width.
    const uint64_t cd = uint64_t(chunk_) * d_;
    const uint64_t cq = uint64_t(chunk_) * max_q_width_;
    const uint64_t ckv = uint64_t(chunk_) * max_kv_width_;
    const uint64_t cff =
        uint64_t(chunk_) *
        (qwen35moe_ ? std::max(ff_, shared_ff_) : ff_);
    const uint64_t cper = uint64_t(chunk_) * per_;
    if (cd > 0xffffffffull || cq > 0xffffffffull || ckv > 0xffffffffull ||
        cff > 0xffffffffull || cper > 0xffffffffull)
      return fail("activation scratch exceeds 32-bit shader index range");

    if (!make_u32(ids_, chunk_, "ids")) return false;
    if (!make_u32(pos_buf_, chunk_, "positions")) return false;
    if (!make_f32(emb_bf16_, cd, "emb_bf16")) return false;
    if (!make_f32(x_a_, cd, "x_a")) return false;
    if (!make_f32(x_b_, cd, "x_b")) return false;
    if (!make_f32(norm_h_, cd, "norm_h")) return false;
    if (!make_f32(q_, cq, "q")) return false;
    if (!make_f32(q_tmp_, cq, "q_tmp")) return false;
    if (!make_f32(q_rope_, cq, "q_rope")) return false;
    if (!make_f32(k_, ckv, "k")) return false;
    if (!make_f32(k_tmp_, ckv, "k_tmp")) return false;
    if (!make_f32(k_rope_, ckv, "k_rope")) return false;
    if (!make_f32(v_, ckv, "v")) return false;
    if (!make_f32(v_tmp_, ckv, "v_tmp")) return false;
    if (!make_f32(attn_out_, cq, "attn_out")) return false;
    if (!make_f32(attn_proj_, cd, "attn_proj")) return false;
    if (!make_f32(o_, cd, "o")) return false;
    if (!make_f32(x1_, cd, "x1")) return false;
    if (!make_f32(ff_gate_, cff, "ff_gate")) return false;
    if (!make_f32(ff_up_, cff, "ff_up")) return false;
    if (!make_f32(ff_hidden_, cff, "ff_hidden")) return false;
    if (!make_f32(ffn_out_, cd, "ffn_out")) return false;
    if (!make_f32(f2_, cd, "f2")) return false;
    if (!make_f32(head_in_, d_, "head_in")) return false;
    if (!make_f32(head_norm_, d_, "head_norm")) return false;
    if (!make_f32(logits_dev_, vocab_, "logits")) return false;
    if (!make_u32(argmax_out_, 1u, "argmax")) return false;
    if (!make_f32(dummy_f32_, 4, "dummy")) return false;
    const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!dummy_f32_.upload(zeros, sizeof(zeros)))
      return fail("Vulkan upload failed for dummy buffer: " +
                  ctx_->last_error());

    if (gemma4_ && per_ > 0) {
      if (!make_f32(ple_a_, cper, "ple_a")) return false;
      if (!make_f32(ple_b_, cper, "ple_b")) return false;
      if (!make_f32(ple_tok_, cper, "ple_tok")) return false;
      if (!make_f32(ple_g0_, cper, "ple_g0")) return false;
      if (!make_f32(ple_gated_, cper, "ple_gated")) return false;
      if (!make_f32(ple_g1_, cd, "ple_g1")) return false;
      if (!make_f32(ple_g2_, cd, "ple_g2")) return false;
    }

    if (qwen35moe_) {
      const uint64_t c_conv = uint64_t(chunk_) * ssm_conv_dim_;
      const uint64_t c_val = uint64_t(chunk_) * ssm_value_dim_;
      const uint64_t c_hv = uint64_t(chunk_) * ssm_hv_;
      const uint64_t c_exp = uint64_t(chunk_) * n_expert_;
      const uint64_t c_slots = uint64_t(chunk_) * n_used_;
      const uint64_t c_hidden = uint64_t(chunk_) * n_used_ * expert_ff_;
      if (c_conv > 0xffffffffull || c_val > 0xffffffffull ||
          c_hv > 0xffffffffull || c_exp > 0xffffffffull ||
          c_slots > 0xffffffffull || c_hidden > 0xffffffffull)
        return fail("Qwen3.5-MoE scratch exceeds 32-bit shader index range");
      if (!make_f32(q_gate_, cq, "q_gate")) return false;
      if (!make_f32(gdn_qkv_raw_, c_conv, "gdn_qkv_raw")) return false;
      if (!make_f32(gdn_qkv_conv_, c_conv, "gdn_qkv_conv")) return false;
      if (!make_f32(gdn_qkv_norm_, c_conv, "gdn_qkv_norm")) return false;
      if (!make_f32(gdn_gate_, c_val, "gdn_gate")) return false;
      if (!make_f32(gdn_beta_, c_hv, "gdn_beta")) return false;
      if (!make_f32(gdn_alpha_, c_hv, "gdn_alpha")) return false;
      if (!make_f32(gdn_ds_, c_val, "gdn_ds")) return false;
      if (!make_f32(gdn_dm_, c_val, "gdn_dm")) return false;
      if (!make_f32(moe_logits_, c_exp, "moe_logits")) return false;
      if (!make_u32(moe_ids_, c_slots, "moe_ids")) return false;
      if (!make_f32(moe_weights_, c_slots, "moe_weights")) return false;
      if (!make_f32(moe_hidden_, c_hidden, "moe_hidden")) return false;
      if (!make_f32(moe_out_, cd, "moe_out")) return false;
      if (expert_mode_ == ExpertMode::Stream) {
        if (!make_f32(moe_x_single_, d_, "moe_x_single")) return false;
        if (!make_u32(moe_stream_ids_, n_used_, "moe_stream_ids"))
          return false;
        if (!make_f32(moe_stream_weights_, n_used_, "moe_stream_weights"))
          return false;
        if (!make_f32(moe_single_out_, d_, "moe_single_out")) return false;
      }
    }

    if (kv_gc_enabled_ &&
        !allocate_kv_gc_workspace(kv_gc_cfg_, kv_slots_, gc_))
      return false;

    logits_host_.assign(vocab_, 0.0f);
    logits_valid_ = false;
    position_ = 0;
    kv_len_ = 0;
    obs_filled_ = 0;
    kv_gc_stats_ = {};
    if (!ctx_->profile_enabled())
      replay_cmd_ = ctx_->allocate_secondary_command_buffer();
    initialized_ = true;
    return true;
  }

  bool op_copy_slice(Dispatcher& d, VkDeviceBuffer& src, VkDeviceBuffer& dst,
                     uint32_t n, uint32_t src_off, uint32_t dst_off) {
    CopySlicePc pc{n, src_off, dst_off, 0};
    return d.dispatch("copy_slice", {&src, &dst}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 2u);
  }

  bool op_embed(Dispatcher& d, uint32_t M) {
    const uint64_t total = uint64_t(M) * d_;
    if (total == 0 || total > 0xffffffffull)
      return fail("embedding gather size out of range");
    EmbedPc pc{M, d_, token_embd_.format, 0, embed_scale_, 0, 0, 0};
    return d.dispatch("embed_lookup",
                      {&token_embd_.buf, &ids_, &x_a_}, &pc, sizeof(pc),
                      static_cast<uint32_t>((total + 63) / 64), 1u, 1u,
                      kLocalSize, 4u);
  }

  bool op_bf16_round(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& o,
                     uint32_t n) {
    Bf16RoundPc pc{n, 0, 0, 0};
    return d.dispatch("bf16_round", {&a, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 2u);
  }

  bool op_softcap(Dispatcher& d, VkDeviceBuffer& x, uint32_t n, float cap) {
    SoftcapPc pc{n, cap, 0, 0};
    return d.dispatch("softcap", {&x}, &pc, sizeof(pc), (n + 255u) / 256u,
                      1u, 1u, 256u, 1u);
  }

  bool op_argmax(Dispatcher& d, VkDeviceBuffer& x, VkDeviceBuffer& o,
                 uint32_t n) {
    ArgmaxPc pc{n, 0, 0, 0};
    return d.dispatch("argmax", {&x, &o}, &pc, sizeof(pc), 1u, 1u, 1u, 256u,
                      2u);
  }

  bool op_embed_slice(Dispatcher& d, VkDeviceBuffer& wbuf,
                      VkDeviceBuffer& ids, VkDeviceBuffer& o, uint32_t n_tokens,
                      uint32_t row_width, uint32_t offset, uint32_t dim,
                      uint32_t format, float scale) {
    const uint64_t total = uint64_t(n_tokens) * dim;
    if (total == 0 || total > 0xffffffffull)
      return fail("per-layer embedding gather size out of range");
    EmbedSlicePc pc{n_tokens, row_width, offset, dim, format, 0, scale, 0};
    return d.dispatch("embed_lookup_slice", {&wbuf, &ids, &o}, &pc,
                      sizeof(pc),
                      static_cast<uint32_t>((total + 63) / 64), 1u, 1u,
                      kLocalSize, 4u);
  }

  bool op_gemv(Dispatcher& d, WeightRef& w, VkDeviceBuffer& x,
               VkDeviceBuffer& o, uint32_t M, uint32_t n_in, uint32_t n_out,
               uint32_t epilogue = 0u, VkDeviceBuffer* aux = nullptr) {
    if (!w.present || !w.buf.valid())
      return fail("gemv called with missing weight");
    if (M == 0 || n_in == 0 || n_out == 0)
      return fail("gemv called with zero dimension");
    if (epilogue != 0u && (M != 1u || !aux || !aux->valid()))
      return fail("gemv epilogue requires decode M=1 and valid aux buffer");
    GemvPc pc{n_out, n_in, M, 0, epilogue, 0, 0, 0};
    if (M == 1u) {
      const char* shader = gemv_shader_name(w.format);
      if (!shader) return fail("gemv called with unsupported weight format");
      const uint32_t rows_pw = 4u;
      pc.pad0 = rows_pw;
      const uint32_t row_tiles = (n_out + rows_pw - 1u) / rows_pw;
      const uint32_t gx = std::min<uint32_t>(row_tiles, 65535u);
      const uint32_t gz = (row_tiles + gx - 1u) / gx;
      if (gz > 65535u) return fail("gemv dispatch grid exceeds device limits");
      uint32_t local = wg_gemv_;
      if ((w.format == 6u || w.format == 7u || w.format == 8u) &&
          wg_gemv_ == 128u)
        local = 64u;
      VkDeviceBuffer& auxb = aux ? *aux : w.buf;
      return d.dispatch(shader, {&w.buf, &w.buf, &x, &o, &auxb}, &pc,
                        sizeof(pc), gx, 1u, gz, local, 8u);
    }
    // Capability-gated prefill: f32 activation -> f16, weights dequantized to
    // f16 scratch, then a GEMM (cooperative matrix or shared-memory tiled).
    // Only used for batched M >= 16; decode (M == 1) keeps its own path and
    // baseline devices keep the portable gemv_tile path.
    if (M >= 16u && ctx_->caps_tier() != VulkanCapsTier::Baseline) {
      if (w.format > 8u)
        return fail("gemv called with unsupported weight format");
      const bool coop = ctx_->caps_tier() == VulkanCapsTier::Coop;
      const uint32_t Mp = coop ? ((M + 63u) & ~63u) : ((M + 15u) & ~15u);
      const uint32_t Kp = (n_in + 15u) & ~15u;
      const uint32_t Np = (n_out + 15u) & ~15u;
      if (!ensure_f16_scratch(x16_, uint64_t{Mp} * Kp, "x16"))
        return false;
      constexpr uint32_t kConvLocal = 512u;
      auto conv_gx = [&](uint64_t elems, uint32_t* gx) {
        const uint64_t inv = (elems + 3u) / 4u;
        const uint64_t grid = (inv + kConvLocal - 1u) / kConvLocal;
        if (grid > 65535u) return false;
        *gx = static_cast<uint32_t>(grid ? grid : 1u);
        return true;
      };
      F32ToF16Pc fpc{M, n_in, Mp, Kp, 0, 0, 0, 0};
      uint32_t gx = 0;
      if (!conv_gx(uint64_t{Mp} * Kp, &gx))
        return fail("f32_to_f16 dispatch grid exceeds device limits");
      if (!d.dispatch("f32_to_f16", {&x, &x16_}, &fpc, sizeof(fpc), gx, 1u,
                      1u, kConvLocal, 2u))
        return false;
      if (coop) {
        // Dequantize the weight tile inside the cooperative-matrix kernel;
        // materializing a full f16 weight copy costs more bandwidth than the
        // GEMM itself and does not fit device memory for 7B+ models.
        uint32_t sg = ctx_->subgroup_size();
        if (sg == 0u) sg = 32u;
        if (sg > 64u)
          return fail("gemm_coop_quant requires subgroup size <= 64");
        GemmCoopQuantPc qpc{M, n_out, n_in, Kp, w.format, sg, 0, 0};
        const uint32_t cgx = (n_out + 63u) / 64u;
        const uint32_t cgy = (Mp + 63u) / 64u;
        if (cgx == 0 || cgy == 0 || cgx > 65535u || cgy > 65535u)
          return fail("gemm_coop_quant dispatch grid exceeds device limits");
        const uint32_t local = 16u * sg;
        return d.dispatch("gemm_coop_quant", {&x16_, &w.buf, &o}, &qpc,
                          sizeof(qpc), cgx, cgy, 1u, local, 4u);
      }
      if (!ensure_f16_scratch(w16_, uint64_t{Np} * Kp, "w16"))
        return false;
      DequantToF16Pc dpc{w.format, n_out, n_in, Np, Kp, 0, 0, 0};
      if (!conv_gx(uint64_t{Np} * Kp, &gx))
        return fail("dequant_to_f16 dispatch grid exceeds device limits");
      if (!d.dispatch("dequant_to_f16", {&w.buf, &w16_}, &dpc, sizeof(dpc),
                      gx, 1u, 1u, kConvLocal, 2u))
        return false;
      GemmF16Pc gpc{M, n_out, n_in, Kp, Kp, 0, 0, 0};
      const uint32_t tgx = (n_out + 63u) / 64u;
      const uint32_t tgy = (M + 63u) / 64u;
      if (tgx == 0 || tgy == 0 || tgx > 65535u || tgy > 65535u)
        return fail("gemm_f16_tiled dispatch grid exceeds device limits");
      return d.dispatch("gemm_f16_tiled", {&x16_, &w16_, &o}, &gpc,
                        sizeof(gpc), tgx, tgy, 1u, 256u, 4u);
    }
    const char* shader = gemv_tile_shader_name(w.format);
    if (!shader) return fail("gemv called with unsupported weight format");
    const bool kquant = (w.format == 6u || w.format == 7u || w.format == 8u);
    if (kquant && (n_in & 255u) == 0u) {
      pc.pad0 = 1u;
      const uint32_t row_tiles = (n_out + 7u) / 8u;
      const uint32_t gx = std::min<uint32_t>(row_tiles, 65535u);
      const uint32_t gz = (row_tiles + gx - 1u) / gx;
      const uint32_t gy = (M + 7u) / 8u;
      if (gz > 65535u || gy > 65535u)
        return fail("gemv dispatch grid exceeds device limits");
      uint32_t local = wg_gemv_;
      const uint32_t sg = d.subgroup_size();
      if (sg > 0u) local = 4u * sg;
      return d.dispatch(shader, {&w.buf, &w.buf, &x, &o, &w.buf}, &pc,
                        sizeof(pc), gx, gy, gz, local, 8u);
    }
    const uint32_t gx = std::min<uint32_t>(n_out, 65535u);
    const uint32_t gz = (n_out + gx - 1u) / gx;
    const uint32_t gy = (M + 3u) / 4u;
    if (gz > 65535u || gy > 65535u)
      return fail("gemv dispatch grid exceeds device limits");
    return d.dispatch(shader, {&w.buf, &w.buf, &x, &o, &w.buf}, &pc,
                      sizeof(pc), gx, gy, gz, wg_gemv_, 8u);
  }

  bool op_gemv_pair(Dispatcher& d, WeightRef& wa, VkDeviceBuffer& oa,
                    WeightRef& wb, VkDeviceBuffer& ob, VkDeviceBuffer& x,
                    uint32_t M, uint32_t n_in, uint32_t n_out_a,
                    uint32_t n_out_b) {
    if (!can_gemv_pair(wa, wb))
      return fail("gemv pair called with incompatible weights");
    if (M != 1u || n_in == 0 || n_out_a == 0 || n_out_b == 0)
      return fail("gemv pair requires decode M=1 and nonzero dimensions");
    const char* shader = gemv_pair_shader_name(wa.format);
    const uint32_t tiles_a = (n_out_a + 3u) / 4u;
    const uint32_t tiles_b = (n_out_b + 3u) / 4u;
    const uint32_t total = tiles_a + tiles_b;
    const uint32_t gx = std::min<uint32_t>(total, 65535u);
    const uint32_t gz = (total + gx - 1u) / gx;
    if (gz > 65535u) return fail("gemv pair dispatch grid exceeds device limits");
    uint32_t local = wg_gemv_;
    if (wg_gemv_ == 128u) local = 64u;
    GemvPc pc{n_out_a, n_in, M, 0, 0, n_out_b, 0, 0};
    return d.dispatch(shader,
                      {&wa.buf, &wa.buf, &x, &oa, &wa.buf, &wb.buf, &wb.buf,
                       &ob},
                      &pc, sizeof(pc), gx, 1u, gz, local,
                      (1u << 3u) | (1u << 7u));
  }

  bool op_rmsnorm(Dispatcher& d, VkDeviceBuffer& x, VkDeviceBuffer* weight,
                  VkDeviceBuffer& o, uint32_t n_rows, uint32_t dim,
                  uint32_t has_weight, float eps) {
    if (n_rows == 0 || dim == 0)
      return fail("rmsnorm called with zero dimension");
    if (n_rows > 65535u)
      return fail("rmsnorm row count exceeds dispatch grid limit");
    VkDeviceBuffer& wb = (has_weight && weight) ? *weight : dummy_f32_;
    RmsNormPc pc{n_rows, dim, 0, has_weight ? 1u : 0u, eps, 0, 0, 0};
    const uint32_t wg = dim >= 8192u ? 1024u : (dim >= 1024u ? 512u : 256u);
    return d.dispatch("rmsnorm", {&x, &wb, &o}, &pc, sizeof(pc), n_rows, 1u,
                      1u, wg, 4u);
  }

  bool op_rmsnorm_add(Dispatcher& d, VkDeviceBuffer& x,
                      VkDeviceBuffer& w1, VkDeviceBuffer& r,
                      VkDeviceBuffer& o1, VkDeviceBuffer* w2,
                      VkDeviceBuffer* o2, uint32_t n_rows, uint32_t dim,
                      uint32_t flags, float eps, float scale_pre,
                      float scale_post) {
    if (n_rows == 0 || dim == 0)
      return fail("rmsnorm_add called with zero dimension");
    if (n_rows > 65535u)
      return fail("rmsnorm_add row count exceeds dispatch grid limit");
    VkDeviceBuffer& w2b = w2 ? *w2 : dummy_f32_;
    VkDeviceBuffer& o2b = o2 ? *o2 : dummy_f32_;
    RmsNormAddPc pc{n_rows, dim, flags, eps, scale_pre, scale_post, 0, 0};
    const uint32_t wg = dim >= 8192u ? 1024u : (dim >= 1024u ? 512u : 256u);
    uint32_t wmask = 8u | (o2 ? 32u : 0u);
    return d.dispatch("rmsnorm_add", {&x, &w1, &r, &o1, &w2b, &o2b}, &pc,
                      sizeof(pc), n_rows, 1u, 1u, wg, wmask);
  }

  bool op_rope(Dispatcher& d, VkDeviceBuffer& x, VkDeviceBuffer& o,
               uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
               uint32_t rotary_dim, float base, float mscale, uint32_t flags,
               VkDeviceBuffer& pos, VkDeviceBuffer& freqs) {
    if (n_tokens == 0 || n_heads == 0 || head_dim == 0)
      return fail("rope called with zero dimension");
    if (n_tokens > 65535u || n_heads > 65535u)
      return fail("rope dispatch grid exceeds device limits");
    VkDeviceBuffer& fb = (flags & 1u) ? freqs : dummy_f32_;
    RopePc pc{n_tokens, n_heads, head_dim, rotary_dim, base, 1.0f,
              mscale,    flags,    0,          0,     0,    0};
    return d.dispatch("rope", {&x, &o, &fb, &pos}, &pc, sizeof(pc), n_tokens,
                      n_heads, 1u, kLocalSize, 2u);
  }

  bool op_add_residual(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& b,
                       VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("add_residual called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("add_residual", {&a, &b, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 4u);
  }

  bool op_gelu_mul(Dispatcher& d, VkDeviceBuffer& gate, VkDeviceBuffer& up,
                   VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("gelu_mul called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("gelu_mul", {&gate, &up, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 4u);
  }

  bool op_silu_mul(Dispatcher& d, VkDeviceBuffer& gate, VkDeviceBuffer& up,
                   VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("silu_mul called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("silu_mul", {&gate, &up, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 4u);
  }

  bool op_add_bias(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& bias,
                   VkDeviceBuffer& o, uint32_t n, uint32_t dim) {
    if (n == 0 || dim == 0) return fail("add_bias called with zero dimension");
    AddBiasPc pc{n, dim, 0, 0};
    return d.dispatch("add_bias", {&a, &bias, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 4u);
  }

  bool op_scale(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& o,
                uint32_t n, float scale) {
    if (n == 0) return fail("scale_mul called with zero length");
    ScalePc pc{n, scale, 0, 0};
    return d.dispatch("scale_mul", {&a, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 2u);
  }

  bool op_kv_update(Dispatcher& d, VkDeviceBuffer& k, VkDeviceBuffer& v,
                    VkDeviceBuffer& kc, VkDeviceBuffer& vc, uint32_t n_new,
                    uint32_t n_heads, uint32_t head_dim, uint32_t flags,
                    bool gc_layer = false) {
    const uint64_t total = uint64_t(n_new) * n_heads * head_dim;
    if (total == 0 || total > 0xffffffffull)
      return fail("kv_update size out of range");
    const bool gc = gc_layer && kv_gc_enabled_;
    const uint32_t slots =
        static_cast<uint32_t>(gc ? kv_slots_ : n_ctx_);
    const uint32_t start =
        static_cast<uint32_t>(gc ? kv_len_ : position_);
    VkDeviceBuffer& pos = gc ? gc_.kv_pos : pos_buf_;
    KvUpdatePc pc{n_new, n_heads, head_dim, slots, start, flags, 0, 0};
    return d.dispatch("kv_update", {&k, &v, &kc, &vc, &pos}, &pc,
                      sizeof(pc), static_cast<uint32_t>((total + 63) / 64),
                      1u, 1u, kLocalSize, 12u);
  }

  bool op_attention(Dispatcher& d, VkDeviceBuffer& q, VkDeviceBuffer& kc,
                    VkDeviceBuffer& vc, VkDeviceBuffer& o,
                    const LayerDevice& ld, uint32_t M) {
    const uint32_t nq = ld.lc.n_heads_q;
    const uint32_t nkv = ld.lc.n_heads_kv;
    const uint32_t hd = ld.lc.head_dim;
    const uint32_t sw = static_cast<uint32_t>(
        std::min<uint64_t>(ld.lc.sliding_window, 0xffffffffull));
    // Global (non sliding-window) layers address the compacting physical
    // cache when gkvgc is enabled; sliding-window and strict-mode layers keep
    // the logical position and full-width cache.
    const bool gc = kv_gc_enabled_ && ld.lc.sliding_window == 0;
    if (M == 1) {
      AttentionDecodePc pc{nq, nkv, hd,
                           static_cast<uint32_t>(gc ? kv_len_ : position_),
                           static_cast<uint32_t>(gc ? kv_slots_ : n_ctx_), sw,
                           0, 0, ld.attn_scale, 0.0f, 0, 0};
      VkDeviceBuffer& pos = gc ? gc_.kv_pos : pos_buf_;
      return d.dispatch(
          "attention_decode",
          {&q, &kc, &vc, &o, &q, &kc, &vc, &pos}, &pc, sizeof(pc), nq, 1u,
          1u, 256u, 8u);
    }
    AttentionPrefillPc pc{nq, nkv, hd,
                          static_cast<uint32_t>(gc ? kv_len_ : position_),
                          static_cast<uint32_t>(gc ? kv_slots_ : n_ctx_), sw,
                          M, 0, ld.attn_scale, 0.0f, 0, 0};
    return d.dispatch("attention_prefill", {&q, &kc, &vc, &o}, &pc, sizeof(pc),
                      nq, M, 1u, kLocalSize, 8u);
  }

  bool op_kv_gc_record_q(Dispatcher& d, VkDeviceBuffer& q, uint32_t layer,
                         uint32_t n_heads_q, uint32_t head_dim, uint32_t M) {
    if (!kv_gc_enabled_) return true;
    if (layer >= gc_.obs_q.size() || !gc_.obs_q[layer].valid())
      return fail("KV GC observation ring missing for layer " +
                  std::to_string(layer));
    const uint64_t width64 = uint64_t(n_heads_q) * head_dim;
    if (width64 == 0 || width64 > 0xffffffffull)
      return fail("KV GC query row width out of range");
    const uint32_t width = static_cast<uint32_t>(width64);
    const uint32_t gx = std::min<uint32_t>((width + 63u) / 64u, 65535u);
    for (uint32_t r = 0; r < M; ++r) {
      KvGcRecordPc pc{n_heads_q, head_dim, kv_gc_cfg_.obs_window, r};
      if (!d.dispatch("kv_gc_record_q", {&q, &gc_.obs_q[layer], &pos_buf_},
                      &pc, sizeof(pc), gx, 1u, 1u, 64u, 2u))
        return false;
    }
    return true;
  }

  bool op_moe_route(Dispatcher& d, uint32_t M) {
    if (M == 0 || M > 65535u)
      return fail("moe_route token count out of range");
    MoeRoutePc pc{M, n_expert_, n_used_, 0, expert_scale_, 0, 0, 0};
    return d.dispatch("moe_route", {&moe_logits_, &moe_ids_, &moe_weights_},
                      &pc, sizeof(pc), M, 1u, 1u, 32u, 6u);
  }

  bool op_moe_gate_up(Dispatcher& d, VkDeviceBuffer& gate_buf,
                      VkDeviceBuffer& up_buf, uint32_t format_g,
                      uint32_t format_u, uint32_t bytes_g, uint32_t bytes_u,
                      VkDeviceBuffer& x, VkDeviceBuffer& ids,
                      VkDeviceBuffer& o, uint32_t M, uint32_t n_used,
                      uint32_t n_in, uint32_t n_out) {
    if (!gate_buf.valid() || !up_buf.valid() || !x.valid() || !ids.valid() ||
        !o.valid())
      return fail("moe_gemv_gate_up called with invalid buffer");
    auto fmt_ok = [](uint32_t f) {
      return f == 3u || f == 6u || f == 7u || f == 8u;
    };
    if (!fmt_ok(format_g) || !fmt_ok(format_u))
      return fail("moe_gemv_gate_up called with unsupported format");
    if (M == 0 || n_used == 0 || n_in == 0 || n_out == 0 || bytes_g == 0 ||
        bytes_u == 0)
      return fail("moe_gemv_gate_up called with zero dimension");
    const uint64_t slots = uint64_t(M) * n_used;
    if (slots > 0xffffffffull)
      return fail("moe_gemv_gate_up slot count exceeds 32-bit range");
    const uint32_t gx = std::min<uint32_t>(n_out, 65535u);
    const uint32_t gz = (n_out + gx - 1u) / gx;
    const uint64_t gy64 = (slots + 3u) / 4u;
    if (gz > 65535u || gy64 > 65535u)
      return fail("moe_gemv_gate_up dispatch grid exceeds device limits");
    MoeGateUpPc pc{n_out, n_in, M, n_used, format_g, format_u, bytes_g,
                   bytes_u};
    std::string shader = moe_gate_up_shader_name(format_g, format_u);
    return d.dispatch(shader.c_str(), {&gate_buf, &up_buf, &x, &ids, &o},
                      &pc, sizeof(pc), gx, static_cast<uint32_t>(gy64), gz,
                      wg_gemv_, 16u);
  }

  bool op_moe_down_acc(Dispatcher& d, VkDeviceBuffer& w_buf,
                       VkDeviceBuffer& h, VkDeviceBuffer& weights,
                       VkDeviceBuffer& ids, VkDeviceBuffer& o, uint32_t M,
                       uint32_t n_used, uint32_t n_in, uint32_t n_out,
                       uint32_t format, uint32_t bytes_per_expert) {
    if (!w_buf.valid() || !h.valid() || !weights.valid() || !ids.valid() ||
        !o.valid())
      return fail("moe_gemv_down_acc called with invalid buffer");
    if (format != 3u && format != 6u && format != 7u && format != 8u)
      return fail("moe_gemv_down_acc called with unsupported format");
    if (M == 0 || M > 65535u || n_used == 0 || n_in == 0 || n_out == 0 ||
        bytes_per_expert == 0)
      return fail("moe_gemv_down_acc called with invalid dimension");
    const uint32_t gx = std::min<uint32_t>(n_out, 65535u);
    const uint32_t gz = (n_out + gx - 1u) / gx;
    if (gz > 65535u)
      return fail("moe_gemv_down_acc dispatch grid exceeds device limits");
    MoeDownAccPc pc{n_out, n_in, M, n_used, format, bytes_per_expert, 0, 0};
    std::string shader = moe_down_acc_shader_name(format);
    return d.dispatch(shader.c_str(), {&w_buf, &h, &weights, &ids, &o}, &pc,
                      sizeof(pc), gx, M, gz, wg_gemv_, 16u);
  }

  bool op_shared_expert_gate(Dispatcher& d, VkDeviceBuffer& x,
                             VkDeviceBuffer& gate_in,
                             VkDeviceBuffer& shared_out,
                             VkDeviceBuffer& routed, VkDeviceBuffer& o,
                             uint32_t M, uint32_t dim) {
    if (M == 0 || M > 65535u || dim == 0)
      return fail("shared_expert_gate called with invalid dimension");
    SharedExpertGatePc pc{M, dim, 0, 0};
    return d.dispatch("shared_expert_gate",
                      {&x, &gate_in, &shared_out, &routed, &o}, &pc,
                      sizeof(pc), M, 1u, 1u, kLocalSize, 16u);
  }

  bool op_gdn_conv_silu(Dispatcher& d, VkDeviceBuffer& hist,
                        VkDeviceBuffer& qkv, VkDeviceBuffer& conv,
                        VkDeviceBuffer& o, uint32_t M) {
    if (M == 0) return fail("gdn_conv_silu called with zero rows");
    GdnConvPc pc{M, ssm_conv_dim_, ssm_k_, 0};
    return d.dispatch("gdn_conv_silu", {&hist, &qkv, &conv, &o}, &pc,
                      sizeof(pc), (ssm_conv_dim_ + 63u) / 64u, 1u, 1u,
                      kLocalSize, 9u);
  }

  bool op_gdn_l2_norm(Dispatcher& d, VkDeviceBuffer& x, VkDeviceBuffer& o,
                      uint32_t M) {
    const uint64_t segs =
        uint64_t(M) * (2u * ssm_hk_ + ssm_hv_);
    if (segs == 0 || segs > 0xffffffffull)
      return fail("gdn_l2_norm size out of range");
    GdnL2NormPc pc{M, ssm_hk_, ssm_hv_, ssm_s_, rms_eps_, 0, 0, 0};
    return d.dispatch("gdn_l2_norm", {&x, &o}, &pc, sizeof(pc),
                      static_cast<uint32_t>((segs + 63u) / 64u), 1u, 1u,
                      kLocalSize, 2u);
  }

  bool op_gdn_scan(Dispatcher& d, VkDeviceBuffer& qkv, VkDeviceBuffer& beta,
                   VkDeviceBuffer& alpha, VkDeviceBuffer& dt,
                   VkDeviceBuffer& a, VkDeviceBuffer& mem, VkDeviceBuffer& o,
                   uint32_t M) {
    if (M == 0) return fail("gdn_scan called with zero rows");
    GdnScanPc pc{M, ssm_hk_, ssm_hv_, ssm_s_, 0, 0, 0, 0};
    return d.dispatch("gdn_scan",
                      {&qkv, &beta, &alpha, &dt, &a, &mem, &o}, &pc,
                      sizeof(pc), ssm_hv_, 1u, 1u, kLocalSize, 96u);
  }

  bool op_gdn_norm_gate(Dispatcher& d, VkDeviceBuffer& x,
                        VkDeviceBuffer& gate, VkDeviceBuffer& weight,
                        VkDeviceBuffer& o, uint32_t M) {
    const uint64_t total = uint64_t(M) * ssm_hv_;
    if (total == 0 || total > 0xffffffffull)
      return fail("gdn_norm_gate size out of range");
    GdnNormGatePc pc{M, ssm_hv_, ssm_s_, 0, rms_eps_, 0, 0, 0};
    return d.dispatch("gdn_norm_gate", {&x, &gate, &weight, &o}, &pc,
                      sizeof(pc), static_cast<uint32_t>((total + 63u) / 64u),
                      1u, 1u, kLocalSize, 8u);
  }

  bool op_attn_q_split(Dispatcher& d, VkDeviceBuffer& raw,
                       VkDeviceBuffer& q, VkDeviceBuffer& gate, uint32_t M,
                       uint32_t n_heads, uint32_t head_dim) {
    const uint64_t total = uint64_t(M) * n_heads * head_dim;
    if (total == 0 || total > 0xffffffffull)
      return fail("attn_q_split size out of range");
    AttnQSplitPc pc{M, n_heads, head_dim, 0};
    return d.dispatch("attn_q_split", {&raw, &q, &gate}, &pc, sizeof(pc),
                      static_cast<uint32_t>((total + 63u) / 64u), 1u, 1u,
                      kLocalSize, 6u);
  }

  bool op_attn_q_gate(Dispatcher& d, VkDeviceBuffer& attn,
                      VkDeviceBuffer& gate, VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("attn_q_gate called with zero length");
    AttnQGatePc pc{n, 0, 0, 0};
    return d.dispatch("attn_q_gate", {&attn, &gate, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u, 1u, 1u, kLocalSize, 4u);
  }

  bool run_moe_ffn(Dispatcher& d, LayerDevice& ld, uint32_t M,
                   VkDeviceBuffer& x1, VkDeviceBuffer& x_alt, uint32_t md) {
    if (!op_gemv(d, ld.expert_router, norm_h_, moe_logits_, M, d_, n_expert_))
      return false;
    if (!op_moe_route(d, M)) return false;
    if (expert_mode_ == ExpertMode::Stream) {
      const size_t count = size_t(M) * n_used_;
      std::vector<uint32_t> ids_h(count);
      std::vector<float> weights_h(count);
      if (!moe_ids_.download(ids_h.data(), count * sizeof(uint32_t)))
        return fail("moe ids download failed: " + ctx_->last_error());
      if (!moe_weights_.download(weights_h.data(), count * sizeof(float)))
        return fail("moe weights download failed: " + ctx_->last_error());
      std::vector<uint32_t> slot_ids(n_used_);
      for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t s = 0; s < n_used_; ++s) {
          const uint32_t eid = ids_h[size_t(t) * n_used_ + s];
          if (eid >= n_expert_)
            return fail("moe_route produced expert id out of range");
          const size_t off = size_t(s) * ld.expert_gate_bpe;
          if (!upload_to_buffer_at(stream_gate_, off,
                                   ld.expert_gate_src[eid],
                                   ld.expert_gate_bpe, "stream expert gate"))
            return false;
          const size_t up_off = size_t(s) * ld.expert_up_bpe;
          if (!upload_to_buffer_at(stream_up_, up_off,
                                   ld.expert_up_src[eid], ld.expert_up_bpe,
                                   "stream expert up"))
            return false;
          const size_t down_off = size_t(s) * ld.expert_down_bpe;
          if (!upload_to_buffer_at(stream_down_, down_off,
                                   ld.expert_down_src[eid],
                                   ld.expert_down_bpe,
                                   "stream expert down"))
            return false;
          slot_ids[s] = s;
        }
        if (!moe_stream_ids_.upload(slot_ids.data(),
                                    slot_ids.size() * sizeof(uint32_t)))
          return fail("stream expert ids upload failed: " +
                      ctx_->last_error());
        if (!moe_stream_weights_.upload(
                weights_h.data() + size_t(t) * n_used_,
                size_t(n_used_) * sizeof(float)))
          return fail("stream expert weight upload failed: " +
                      ctx_->last_error());
        if (!op_copy_slice(d, norm_h_, moe_x_single_, d_, t * d_, 0))
          return false;
        if (!op_moe_gate_up(d, stream_gate_, stream_up_, ld.expert_gate.format,
                            ld.expert_up.format, ld.expert_gate_bpe,
                            ld.expert_up_bpe, moe_x_single_, moe_stream_ids_,
                            moe_hidden_, 1, n_used_, d_, expert_ff_))
          return false;
        if (!op_moe_down_acc(d, stream_down_, moe_hidden_,
                             moe_stream_weights_, moe_stream_ids_,
                             moe_single_out_, 1, n_used_, expert_ff_, d_,
                             ld.expert_down.format, ld.expert_down_bpe))
          return false;
        if (!op_copy_slice(d, moe_single_out_, moe_out_, d_, 0, t * d_))
          return false;
      }
    } else {
      if (!op_moe_gate_up(d, ld.expert_gate.buf, ld.expert_up.buf,
                          ld.expert_gate.format, ld.expert_up.format,
                          ld.expert_gate_bpe, ld.expert_up_bpe, norm_h_,
                          moe_ids_, moe_hidden_, M, n_used_, d_, expert_ff_))
        return false;
      if (!op_moe_down_acc(d, ld.expert_down.buf, moe_hidden_, moe_weights_,
                           moe_ids_, moe_out_, M, n_used_, expert_ff_, d_,
                           ld.expert_down.format, ld.expert_down_bpe))
        return false;
    }
    if (!op_gemv(d, ld.shared_gate, norm_h_, ff_gate_, M, d_, shared_ff_))
      return false;
    if (!op_gemv(d, ld.shared_up, norm_h_, ff_up_, M, d_, shared_ff_))
      return false;
    if (!op_silu_mul(d, ff_gate_, ff_up_, ff_hidden_, M * shared_ff_))
      return false;
    if (!op_gemv(d, ld.shared_down, ff_hidden_, ffn_out_, M, shared_ff_, d_))
      return false;
    if (!op_shared_expert_gate(d, norm_h_, ld.shared_gate_in, ffn_out_,
                               moe_out_, f2_, M, d_))
      return false;
    if (!op_add_residual(d, f2_, x1, x_alt, md)) return false;
    return true;
  }

  bool run_layer(Dispatcher& d, uint32_t l, uint32_t M,
                 VkDeviceBuffer*& x_cur) {
    LayerDevice& ld = layers_[l];
    const uint32_t nq = ld.lc.n_heads_q;
    const uint32_t nkv = ld.lc.n_heads_kv;
    const uint32_t hd = ld.lc.head_dim;
    const uint32_t q_width = nq * hd;
    const uint32_t kv_width = nkv * hd;
    VkDeviceBuffer* x_alt = (x_cur == &x_a_) ? &x_b_ : &x_a_;
    const uint32_t md = M * d_;

    if (qwen35moe_) {
      if (!op_rmsnorm(d, *x_cur, &ld.attn_norm, norm_h_, M, d_, 1,
                      rms_eps_))
        return false;
      if (ld.recurrent) {
        if (!op_gemv(d, ld.gdn_qkv, norm_h_, gdn_qkv_raw_, M, d_,
                     ssm_conv_dim_))
          return false;
        if (!op_gemv(d, ld.gdn_gate, norm_h_, gdn_gate_, M, d_,
                     ssm_value_dim_))
          return false;
        if (!op_gemv(d, ld.gdn_beta, norm_h_, gdn_beta_, M, d_, ssm_hv_))
          return false;
        if (!op_gemv(d, ld.gdn_alpha, norm_h_, gdn_alpha_, M, d_, ssm_hv_))
          return false;
        if (!op_gdn_conv_silu(d, ld.gdn_hist, gdn_qkv_raw_, ld.gdn_conv,
                              gdn_qkv_conv_, M))
          return false;
        if (!op_gdn_l2_norm(d, gdn_qkv_conv_, gdn_qkv_norm_, M))
          return false;
        if (!op_gdn_scan(d, gdn_qkv_norm_, gdn_beta_, gdn_alpha_, ld.gdn_dt,
                         ld.gdn_a, ld.gdn_mem, gdn_ds_, M))
          return false;
        if (!op_gdn_norm_gate(d, gdn_ds_, gdn_gate_, ld.gdn_norm, gdn_dm_,
                              M))
          return false;
        if (!op_gemv(d, ld.gdn_out, gdn_dm_, attn_proj_, M, ssm_value_dim_,
                     d_))
          return false;
        if (!op_add_residual(d, attn_proj_, *x_cur, x1_, md)) return false;
      } else {
        if (!op_gemv(d, ld.attn_q, norm_h_, q_tmp_, M, d_, 2 * q_width))
          return false;
        if (!op_attn_q_split(d, q_tmp_, q_, q_gate_, M, nq, hd))
          return false;
        if (!op_rmsnorm(d, q_, &ld.q_norm, q_tmp_, M * nq, hd, 1, rms_eps_))
          return false;
        if (!op_rope(d, q_tmp_, q_rope_, M, nq, hd, rotary_dims_,
                     ld.lc.rope_base, rope_mscale_, ld.rope_flags, pos_buf_,
                     rope_freqs_))
          return false;
        if (kv_gc_enabled_ && ld.lc.sliding_window == 0 &&
            !op_kv_gc_record_q(d, q_rope_, l, nq, hd, M))
          return false;
        if (!op_gemv(d, ld.attn_k, norm_h_, k_, M, d_, kv_width))
          return false;
        if (!op_rmsnorm(d, k_, &ld.k_norm, k_tmp_, M * nkv, hd, 1, rms_eps_))
          return false;
        if (!op_rope(d, k_tmp_, k_rope_, M, nkv, hd, rotary_dims_,
                     ld.lc.rope_base, rope_mscale_, ld.rope_flags, pos_buf_,
                     rope_freqs_))
          return false;
        if (!op_gemv(d, ld.attn_v, norm_h_, v_, M, d_, kv_width))
          return false;
        if (!op_kv_update(d, k_rope_, v_, ld.k_cache, ld.v_cache, M, nkv, hd,
                          3u, kv_gc_enabled_ && ld.lc.sliding_window == 0))
          return false;
        if (!op_attention(d, q_rope_, ld.k_cache, ld.v_cache, attn_out_, ld,
                          M))
          return false;
        if (!op_attn_q_gate(d, attn_out_, q_gate_, q_tmp_, M * q_width))
          return false;
        if (!op_gemv(d, ld.attn_output, q_tmp_, attn_proj_, M, q_width, d_))
          return false;
        if (!op_add_residual(d, attn_proj_, *x_cur, x1_, md)) return false;
      }
      if (!op_rmsnorm(d, x1_, &ld.ffn_norm, norm_h_, M, d_, 1, rms_eps_))
        return false;
      if (!run_moe_ffn(d, ld, M, x1_, *x_alt, md)) return false;
      x_cur = x_alt;
      return true;
    }

    if (!op_rmsnorm(d, *x_cur, &ld.attn_norm, norm_h_, M, d_, 1, rms_eps_))
      return false;

    const bool fuse_bias = (M == 1u);
    bool qk_paired = false;
    if (fuse_bias && ld.has_kv && !ld.has_q_bias && !ld.has_k_bias &&
        can_gemv_pair(ld.attn_q, ld.attn_k)) {
      if (!op_gemv_pair(d, ld.attn_q, q_, ld.attn_k, k_, norm_h_, M, d_,
                        q_width, kv_width))
        return false;
      qk_paired = true;
    } else if (!(fuse_bias && ld.has_q_bias)) {
      if (!op_gemv(d, ld.attn_q, norm_h_, q_, M, d_, q_width)) return false;
    } else if (!op_gemv(d, ld.attn_q, norm_h_, q_, M, d_, q_width, 2u,
                        &ld.q_bias))
      return false;
    VkDeviceBuffer* qcur = &q_;
    if (ld.has_q_bias && !fuse_bias) {
      VkDeviceBuffer* other = (qcur == &q_) ? &q_tmp_ : &q_;
      if (!op_add_bias(d, *qcur, ld.q_bias, *other, M * q_width, q_width))
        return false;
      qcur = other;
    }
    if (gemma4_) {
      VkDeviceBuffer* other = (qcur == &q_) ? &q_tmp_ : &q_;
      if (!op_rmsnorm(d, *qcur, &ld.q_norm, *other, M * nq, hd, 1, rms_eps_))
        return false;
      qcur = other;
    }
    if (!op_rope(d, *qcur, q_rope_, M, nq, hd, rotary_dims_,
                 ld.lc.rope_base, rope_mscale_, ld.rope_flags, pos_buf_,
                 rope_freqs_))
      return false;
    if (kv_gc_enabled_ && ld.has_kv && ld.lc.sliding_window == 0 &&
        !op_kv_gc_record_q(d, q_rope_, l, nq, hd, M))
      return false;

    if (ld.has_kv) {
      if (qk_paired) {
        // attn_k was produced with attn_q in the paired decode dispatch.
      } else if (!(fuse_bias && ld.has_k_bias)) {
        if (!op_gemv(d, ld.attn_k, norm_h_, k_, M, d_, kv_width))
          return false;
      } else if (!op_gemv(d, ld.attn_k, norm_h_, k_, M, d_, kv_width, 2u,
                          &ld.k_bias))
        return false;
      VkDeviceBuffer* kcur = &k_;
      if (ld.has_k_bias && !fuse_bias) {
        VkDeviceBuffer* other = (kcur == &k_) ? &k_tmp_ : &k_;
        if (!op_add_bias(d, *kcur, ld.k_bias, *other, M * kv_width, kv_width))
          return false;
        kcur = other;
      }
      if (gemma4_) {
        VkDeviceBuffer* other = (kcur == &k_) ? &k_tmp_ : &k_;
        if (!op_rmsnorm(d, *kcur, &ld.k_norm, *other, M * nkv, hd, 1,
                        rms_eps_))
          return false;
        kcur = other;
      }
      if (!op_rope(d, *kcur, k_rope_, M, nkv, hd, rotary_dims_,
                   ld.lc.rope_base, rope_mscale_, ld.rope_flags, pos_buf_,
                   rope_freqs_))
        return false;

      if (!(fuse_bias && ld.has_v_bias)) {
        if (!op_gemv(d, ld.attn_v, norm_h_, v_, M, d_, kv_width))
          return false;
      } else if (!op_gemv(d, ld.attn_v, norm_h_, v_, M, d_, kv_width, 2u,
                          &ld.v_bias))
        return false;
      VkDeviceBuffer* vcur = &v_;
      if (ld.has_v_bias && !fuse_bias) {
        VkDeviceBuffer* other = (vcur == &v_) ? &v_tmp_ : &v_;
        if (!op_add_bias(d, *vcur, ld.v_bias, *other, M * kv_width, kv_width))
          return false;
        vcur = other;
      }
      if (gemma4_) {
        VkDeviceBuffer* other = (vcur == &v_) ? &v_tmp_ : &v_;
        if (!op_rmsnorm(d, *vcur, nullptr, *other, M * nkv, hd, 0, rms_eps_))
          return false;
        vcur = other;
      }
      if (!op_kv_update(d, k_rope_, *vcur, ld.k_cache, ld.v_cache, M, nkv, hd,
                        3u, kv_gc_enabled_ && ld.lc.sliding_window == 0))
        return false;
    }

    LayerDevice& donor = layers_[ld.has_kv ? l : ld.donor];
    if (!op_attention(d, q_rope_, donor.k_cache, donor.v_cache, attn_out_, ld,
                      M))
      return false;

    if (!op_gemv(d, ld.attn_output, attn_out_, attn_proj_, M, q_width, d_))
      return false;
    if (gemma4_) {
      if (!op_rmsnorm_add(d, attn_proj_, ld.post_attn, *x_cur, x1_,
                          &ld.ffn_norm, &norm_h_, M, d_, 1u | 2u, rms_eps_,
                          1.0f, 1.0f))
        return false;
    } else {
      if (!op_rmsnorm_add(d, attn_proj_, ld.ffn_norm, *x_cur, x1_,
                          &ld.ffn_norm, &norm_h_, M, d_, 32u | 1u | 2u,
                          rms_eps_, 1.0f, 1.0f))
        return false;
    }
    if (M == 1u && can_gemv_pair(ld.ffn_up, ld.ffn_gate)) {
      if (!op_gemv_pair(d, ld.ffn_up, ff_up_, ld.ffn_gate, ff_gate_, norm_h_,
                        M, d_, ff_, ff_))
        return false;
    } else {
      if (!op_gemv(d, ld.ffn_up, norm_h_, ff_up_, M, d_, ff_)) return false;
      if (!op_gemv(d, ld.ffn_gate, norm_h_, ff_gate_, M, d_, ff_)) return false;
    }
    if (gemma4_) {
      if (!op_gelu_mul(d, ff_gate_, ff_up_, ff_hidden_, M * ff_))
        return false;
    } else {
      if (!op_silu_mul(d, ff_gate_, ff_up_, ff_hidden_, M * ff_))
        return false;
    }
    if (!op_gemv(d, ld.ffn_down, ff_hidden_, ffn_out_, M, ff_, d_))
      return false;
    // x_alt = x1 + ffn output (the block's x2).
    if (gemma4_) {
      if (!op_rmsnorm_add(d, ffn_out_, ld.post_ffn, x1_, *x_alt, nullptr,
                          nullptr, M, d_, 1u, rms_eps_, 1.0f, 1.0f))
        return false;
    } else {
      if (!op_add_residual(d, ffn_out_, x1_, *x_alt, md)) return false;
    }

    if (gemma4_ && per_ > 0) {
      if (!op_gemv(d, ld.per_proj, emb_bf16_, ple_a_, M, d_, per_))
        return false;
      if (!op_embed_slice(d, per_layer_token_embd_.buf, ids_, ple_tok_, M,
                          block_count_ * per_, l * per_, per_,
                          per_layer_token_embd_.format,
                          static_cast<float>(std::sqrt(double(per_)))))
        return false;
      if (!op_rmsnorm_add(d, ple_a_, ple_proj_norm_, ple_tok_, ple_b_,
                          nullptr, nullptr, M, per_, 8u | 1u | 4u, rms_eps_,
                          static_cast<float>(1.0 / std::sqrt(double(d_))),
                          static_cast<float>(1.0 / std::sqrt(2.0))))
        return false;
      if (M == 1u) {
        if (!op_gemv(d, ld.inp_gate, *x_alt, ple_gated_, M, d_, per_, 1u,
                     &ple_b_))
          return false;
      } else {
        if (!op_gemv(d, ld.inp_gate, *x_alt, ple_g0_, M, d_, per_))
          return false;
        if (!op_gelu_mul(d, ple_g0_, ple_b_, ple_gated_, M * per_))
          return false;
      }
      if (!op_gemv(d, ld.proj, ple_gated_, ple_g1_, M, per_, d_))
        return false;
      // x3 = x2 + g2 into the old residual buffer (dead since x1 was built).
      if (ld.has_scale) {
        if (!op_rmsnorm_add(d, ple_g1_, ld.post_norm, *x_alt, ple_g2_,
                            nullptr, x_cur, M, d_, 1u | 16u, rms_eps_,
                            1.0f, ld.scale))
          return false;
      } else {
        if (!op_rmsnorm_add(d, ple_g1_, ld.post_norm, *x_alt, *x_cur,
                            nullptr, nullptr, M, d_, 1u, rms_eps_, 1.0f,
                            1.0f))
          return false;
      }
    } else if (gemma4_ && ld.has_scale) {
      // x2 is in x_alt; scale into the dead x_cur buffer.
      if (!op_scale(d, *x_alt, *x_cur, md, ld.scale)) return false;
    } else {
      x_cur = x_alt;
    }
    return true;
  }

  bool run_head(Dispatcher& d, uint32_t M, VkDeviceBuffer& final_x) {
    if (M == 1) {
      if (!op_rmsnorm(d, final_x, &output_norm_, head_norm_, 1, d_, 1,
                      rms_eps_))
        return false;
    } else {
      const uint64_t off = uint64_t(M - 1) * d_;
      if (off > 0xffffffffull)
        return fail("final-token hidden offset out of range");
      if (M > chunk_)
        return fail("head chunk size out of range");
      if (!op_copy_slice(d, final_x, head_in_, d_,
                         static_cast<uint32_t>(off), 0))
        return false;
      if (!op_rmsnorm(d, head_in_, &output_norm_, head_norm_, 1, d_, 1,
                      rms_eps_))
        return false;
    }
    WeightRef& head = has_output_ ? output_ : token_embd_;
    if (!op_gemv(d, head, head_norm_, logits_dev_, 1, d_, vocab_))
      return false;
    if (softcap_ > 0.0f)
      return op_softcap(d, logits_dev_, vocab_, softcap_);
    return true;
  }

  void release_kv_gc_workspace(KvGcWorkspace& ws) {
    ws.kv_pos.reset();
    ws.probs.reset();
    ws.scores.reset();
    ws.keep_map.reset();
    ws.scratch.reset();
    for (auto& b : ws.obs_q) b.reset();
    ws.obs_q.clear();
  }

  bool allocate_kv_gc_workspace(const planner::KvGcConfig& cfg,
                                uint64_t slots, KvGcWorkspace& ws) {
    if (cfg.obs_window == 0 || cfg.obs_window > 4096u)
      return fail("KV GC obs_window out of range");
    if (slots == 0) return fail("KV GC: zero physical KV slots");
    if (!make_u32(ws.kv_pos, chunk_, "kv_gc_pos")) return false;
    if (!zero_device_buffer(ws.kv_pos, "kv_gc_pos")) return false;
    ws.obs_q.clear();
    ws.obs_q.resize(layers_.size());
    uint32_t max_nq = 1;
    uint64_t max_kv_width = 1;
    bool any = false;
    for (size_t l = 0; l < layers_.size(); ++l) {
      const LayerDevice& ld = layers_[l];
      if (!ld.has_kv || ld.lc.sliding_window != 0) continue;
      any = true;
      const uint32_t nq = ld.lc.n_heads_q;
      const uint32_t nkv = ld.lc.n_heads_kv;
      const uint32_t hd = ld.lc.head_dim;
      if (nq == 0 || nkv == 0 || hd == 0 || hd > 1024u || nq < nkv)
        return fail("KV GC: unsupported global attention geometry in layer " +
                    std::to_string(l));
      const uint64_t width = uint64_t(nq) * hd;
      const uint64_t elems = uint64_t(cfg.obs_window) * width;
      if (width > 0xffffffffull || elems > 0xffffffffull)
        return fail("KV GC: observation ring exceeds 32-bit shader range");
      if (!make_f32(ws.obs_q[l], elems, "kv_gc_obs_q")) return false;
      if (!zero_device_buffer(ws.obs_q[l], "kv_gc_obs_q")) return false;
      max_nq = std::max(max_nq, nq);
      max_kv_width = std::max(max_kv_width, uint64_t(nkv) * hd);
    }
    if (!any) return fail("KV GC: model has no global KV layers");
    const uint64_t used = cfg.n_sink + cfg.n_young;
    const uint64_t max_old = (slots > used) ? slots - used : 1;
    const uint64_t rows = uint64_t(cfg.obs_window) * max_nq;
    const uint64_t probs = rows * max_old;
    const uint64_t keep = slots + 1;
    const uint64_t scratch = max_kv_width * slots;
    if (probs > 0xffffffffull || keep > 0xffffffffull ||
        scratch > 0xffffffffull || max_old > 0xffffffffull)
      return fail("KV GC workspace exceeds 32-bit shader range");
    if (!make_f32(ws.probs, probs, "kv_gc_probs")) return false;
    if (!make_f32(ws.scores, max_old + 1, "kv_gc_scores")) return false;
    if (!make_u32(ws.keep_map, keep, "kv_gc_keep_map")) return false;
    if (!make_f32(ws.scratch, scratch, "kv_gc_scratch")) return false;
    return true;
  }

  bool compact_kv_buffer(Dispatcher& d, VkDeviceBuffer& cache,
                         uint32_t new_len, uint32_t row_floats) {
    const uint64_t total = uint64_t(new_len) * row_floats;
    if (total == 0) return true;
    if (total > 0xffffffffull || gc_.scratch.size() < total * sizeof(float))
      return fail("KV GC compact workspace too small");
    const uint32_t gx = static_cast<uint32_t>(
        std::min<uint64_t>((total + 63u) / 64u, 65535u));
    KvGcCompactPc pc0{new_len, row_floats, 0u, 0u};
    if (!d.dispatch("kv_gc_compact", {&cache, &gc_.scratch, &gc_.keep_map},
                    &pc0, sizeof(pc0), gx, 1u, 1u, 64u, 2u))
      return false;
    KvGcCompactPc pc1{new_len, row_floats, 1u, 0u};
    if (!d.dispatch("kv_gc_compact", {&gc_.scratch, &cache, &gc_.keep_map},
                    &pc1, sizeof(pc1), gx, 1u, 1u, 64u, 2u))
      return false;
    return true;
  }

  bool run_kv_gc_cycle() {
    if (!kv_gc_enabled_) return true;
    const uint64_t used = kv_gc_cfg_.n_sink + kv_gc_cfg_.n_young;
    if (kv_len_ <= used + 1)
      return fail("KV GC cache is full and no old generation is collectable");
    const uint64_t old_len64 = kv_len_ - used;
    if (old_len64 > 0xffffffffull)
      return fail("KV GC old generation exceeds 32-bit shader range");
    const uint32_t old_len = static_cast<uint32_t>(old_len64);
    if (kv_len_ > 0xffffffffull)
      return fail("KV GC physical length exceeds 32-bit shader range");
    const uint32_t n_obs = static_cast<uint32_t>(
        std::min<uint64_t>(kv_gc_cfg_.obs_window, obs_filled_));
    Dispatcher d(ctx_, false, &last_error_);
    std::vector<float> host_scores;
    uint64_t new_len = 0;
    bool any = false;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      LayerDevice& ld = layers_[l];
      if (!ld.has_kv || ld.lc.sliding_window != 0) continue;
      if (l >= gc_.obs_q.size() || !gc_.obs_q[l].valid())
        return fail("KV GC observation ring missing for layer " +
                    std::to_string(l));
      if (!ld.k_cache.valid() || !ld.v_cache.valid())
        return fail("KV GC cache missing for layer " + std::to_string(l));
      const uint32_t nq = ld.lc.n_heads_q;
      const uint32_t nkv = ld.lc.n_heads_kv;
      const uint32_t hd = ld.lc.head_dim;
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      KvGcScorePc pc0{0u,
                      static_cast<uint32_t>(kv_len_),
                      static_cast<uint32_t>(kv_gc_cfg_.n_sink),
                      static_cast<uint32_t>(kv_gc_cfg_.n_young),
                      n_obs,
                      nq,
                      nkv,
                      hd,
                      scale,
                      0u,
                      0u,
                      0u};
      const uint32_t total_rows = n_obs * nq;
      if (total_rows > 0) {
        if (!d.dispatch("kv_gc_score_old",
                        {&gc_.obs_q[l], &ld.k_cache, &gc_.probs,
                         &gc_.scores},
                        &pc0, sizeof(pc0), total_rows, 1u, 1u, 256u, 4u))
          return false;
      }
      KvGcScorePc pc1 = pc0;
      pc1.mode = 1u;
      const uint32_t gx1 = (old_len + 63u) / 64u;
      if (!d.dispatch("kv_gc_score_old",
                      {&gc_.obs_q[l], &ld.k_cache, &gc_.probs, &gc_.scores},
                      &pc1, sizeof(pc1), gx1, 1u, 1u, 64u, 8u))
        return false;
      host_scores.resize(old_len);
      if (!gc_.scores.download(host_scores.data(),
                               size_t(old_len) * sizeof(float)))
        return fail("KV GC score download failed: " + ctx_->last_error());
      auto layer_keep = planner::kv_gc_select_keep_indices(
          kv_len_,
          std::span<const float>(host_scores.data(), host_scores.size()),
          kv_gc_cfg_);
      if (layer_keep.size() < 2)
        return fail("KV GC could not select enough slots to keep");
      if (!any) {
        new_len = layer_keep.size();
        any = true;
      } else if (layer_keep.size() != new_len) {
        return fail("KV GC keep length mismatch across layers");
      }
      if (!gc_.keep_map.upload(layer_keep.data(),
                               layer_keep.size() * sizeof(uint32_t)))
        return fail("KV GC keep map upload failed: " +
                    ctx_->last_error());
      const uint32_t row_floats = nkv * hd;
      if (row_floats == 0) return fail("KV GC: zero KV row width");
      if (new_len > 0xffffffffull)
        return fail("KV GC new length exceeds shader range");
      if (!compact_kv_buffer(d, ld.k_cache, static_cast<uint32_t>(new_len),
                             row_floats))
        return false;
      if (!compact_kv_buffer(d, ld.v_cache, static_cast<uint32_t>(new_len),
                             row_floats))
        return false;
    }
    if (!any) return fail("KV GC: no global KV layers to collect");
    kv_gc_stats_.gc_cycles += 1;
    kv_gc_stats_.evicted_tokens += kv_len_ - new_len;
    kv_len_ = new_len;
    kv_gc_stats_.current_kv_len = kv_len_;
    kv_gc_stats_.logical_pos = position_;
    return true;
  }

  void set_kv_gc_impl(planner::KvGcConfig cfg) {
    last_error_.clear();
    planner::kv_gc_sanitize(cfg);
    kv_gc_explicit_ = true;
    if (!initialized_) {
      kv_gc_cfg_ = cfg;
      return;
    }
    if (cfg.enabled == kv_gc_cfg_.enabled && cfg.budget == kv_gc_cfg_.budget &&
        cfg.n_sink == kv_gc_cfg_.n_sink &&
        cfg.n_young == kv_gc_cfg_.n_young &&
        cfg.obs_window == kv_gc_cfg_.obs_window &&
        cfg.keep_old_ratio == kv_gc_cfg_.keep_old_ratio)
      return;
    const bool enabled = cfg.enabled;
    const uint64_t new_slots =
        enabled ? std::min<uint64_t>(n_ctx_, cfg.budget) : n_ctx_;
    if (enabled) {
      if (cfg.n_sink > 0xffffffffull || cfg.n_young > 0xffffffffull ||
          cfg.n_sink + cfg.n_young > 0xffffffffull ||
          cfg.obs_window > 4096u) {
        fail("KV GC config exceeds 32-bit shader range");
        return;
      }
      if (cfg.n_sink + cfg.n_young >= new_slots) {
        fail("KV GC budget leaves no collectable generation");
        return;
      }
    }
    struct PendingCache {
      uint32_t l;
      VkDeviceBuffer k;
      VkDeviceBuffer v;
      uint64_t slots;
    };
    std::vector<PendingCache> pending;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      const LayerDevice& ld = layers_[l];
      if (!ld.has_kv) continue;
      const uint64_t target =
          (enabled && ld.lc.sliding_window == 0) ? new_slots : n_ctx_;
      if (ld.kv_alloc_slots == target) continue;
      const uint64_t kv_width = uint64_t(ld.lc.n_heads_kv) * ld.lc.head_dim;
      const uint64_t elems = target * kv_width;
      if (elems > 0xffffffffull) {
        fail("KV cache size exceeds 32-bit shader index range");
        return;
      }
      PendingCache p;
      p.l = l;
      p.slots = target;
      if (!make_f32(p.k, elems, "k_cache")) return;
      if (!make_f32(p.v, elems, "v_cache")) return;
      pending.push_back(std::move(p));
    }
    KvGcWorkspace new_ws;
    if (enabled &&
        !allocate_kv_gc_workspace(cfg, new_slots, new_ws))
      return;
    for (auto& p : pending) {
      layers_[p.l].k_cache = std::move(p.k);
      layers_[p.l].v_cache = std::move(p.v);
      layers_[p.l].kv_alloc_slots = p.slots;
    }
    release_kv_gc_workspace(gc_);
    gc_ = std::move(new_ws);
    kv_gc_cfg_ = cfg;
    kv_gc_enabled_ = enabled;
    kv_slots_ = new_slots;
    kv_len_ = 0;
    obs_filled_ = 0;
    kv_gc_stats_ = {};
    position_ = 0;
    logits_valid_ = false;
    replay_valid_ = false;
    pending_inputs_ = false;
    (void)zero_gdn_states();
  }

  bool forward_chunk(uint32_t M, bool want_logits, bool want_argmax = false,
                     uint32_t* argmax_token = nullptr) {
    if (!ctx_ || !ctx_->ok()) return fail("Vulkan context unavailable");
    if (M == 0 || M > chunk_) return fail("invalid chunk size");
    // Any previous batch has completed and its Dispatcher is gone, so retired
    // f16 scratch buffers can be released now.
    retired_scratch_.clear();
    if (kv_gc_enabled_) {
      if (kv_len_ + M > kv_slots_) {
        if (!run_kv_gc_cycle()) return false;
      }
      if (kv_len_ + M > kv_slots_)
        return fail("KV GC physical cache is full after collection");
      kv_gc_pos_host_.resize(M);
      for (uint32_t i = 0; i < M; ++i)
        kv_gc_pos_host_[i] = static_cast<uint32_t>(kv_len_ + i);
    }
    const bool use_batch =
        batch_submit_ && !(qwen35moe_ && expert_mode_ == ExpertMode::Stream);
    const bool mapped_inputs = ids_.mapped() && pos_buf_.mapped();
    // The greedy decode graph is replayed from a cached command buffer once
    // recorded. Only per-step inputs (ids, position in pos_buf_) change; every
    // push constant and buffer binding is fixed for M=1 argmax decode.
    const bool replay_mode =
        use_batch && !ctx_->profile_enabled() && !qwen35moe_ &&
        !kv_gc_enabled_ && replay_cmd_ != VK_NULL_HANDLE && M == 1u &&
        !want_logits && want_argmax;
    if (!replay_mode) replay_valid_ = false;
    if (pending_inputs_ && (!use_batch || mapped_inputs)) {
      if (pending_ids_.size() != M || pending_positions_.size() != M)
        return fail("pending input token count mismatch");
      if (!ids_.upload(pending_ids_.data(),
                       pending_ids_.size() * sizeof(uint32_t)))
        return fail("ids upload failed: " + ctx_->last_error());
      if (!pos_buf_.upload(pending_positions_.data(),
                           pending_positions_.size() * sizeof(uint32_t)))
        return fail("position upload failed: " + ctx_->last_error());
      if (kv_gc_enabled_ &&
          !gc_.kv_pos.upload(kv_gc_pos_host_.data(),
                             kv_gc_pos_host_.size() * sizeof(uint32_t)))
        return fail("KV GC position upload failed: " + ctx_->last_error());
    }
    bool staged_logits = false;
    bool staged_argmax = false;
    if (replay_mode && replay_valid_) {
      if (!pending_inputs_)
        return fail("Vulkan replay requires pending decode inputs");
      if (!mapped_inputs) {
        // upload_bytes lays out the two 4-byte M=1 inputs at fixed 16-byte
        // aligned staging offsets: ids at 0, positions at 16.
        constexpr size_t kIdsStagingOff = 0u;
        constexpr size_t kPosStagingOff = 16u;
        if (!ctx_->write_staging(kIdsStagingOff, pending_ids_.data(),
                                 sizeof(uint32_t)) ||
            !ctx_->write_staging(kPosStagingOff, pending_positions_.data(),
                                 sizeof(uint32_t)))
          return fail("Vulkan replay staging write failed: " +
                      ctx_->last_error());
      }
      pending_inputs_ = false;
      if (!ctx_->submit_replay(replay_cmd_))
        return fail("Vulkan replay submit failed: " + ctx_->last_error());
      staged_argmax = !ctx_->uma_active();
    } else {
      Dispatcher d(ctx_, use_batch, &last_error_);
      if (replay_mode) d.use_replay_command_buffer(replay_cmd_);
      if (!d.begin()) return false;
      if (pending_inputs_ && use_batch && !mapped_inputs) {
        if (pending_ids_.size() != M || pending_positions_.size() != M)
          return fail("pending input token count mismatch");
        if (!d.upload_device(ids_, pending_ids_.data(),
                             pending_ids_.size() * sizeof(uint32_t)))
          return false;
        if (!d.upload_device(pos_buf_, pending_positions_.data(),
                             pending_positions_.size() * sizeof(uint32_t)))
          return false;
      }
      if (kv_gc_enabled_ && use_batch && !mapped_inputs) {
        if (!d.upload_device(gc_.kv_pos, kv_gc_pos_host_.data(),
                             kv_gc_pos_host_.size() * sizeof(uint32_t)))
          return false;
      }
      pending_inputs_ = false;

      if (!op_embed(d, M)) return false;
      if (gemma4_ && per_ > 0) {
        if (!op_bf16_round(d, x_a_, emb_bf16_, M * d_)) return false;
      }
      VkDeviceBuffer* x_cur = &x_a_;
      for (uint32_t l = 0; l < block_count_; ++l) {
        if (!run_layer(d, l, M, x_cur)) return false;
      }
      if (want_logits || want_argmax) {
        if (!run_head(d, M, *x_cur)) return false;
      }
      const size_t logits_bytes = logits_host_.size() * sizeof(float);
      if (want_logits && use_batch && !ctx_->uma_active()) {
        if (!d.stage_download(logits_dev_, logits_bytes)) return false;
        staged_logits = true;
      }
      if (want_argmax) {
        if (!op_argmax(d, logits_dev_, argmax_out_, vocab_)) return false;
        if (use_batch && !ctx_->uma_active()) {
          if (!d.stage_download(argmax_out_, sizeof(uint32_t))) return false;
          staged_argmax = true;
        }
      }
      if (!d.end()) return false;
      retired_scratch_.clear();
      if (replay_mode) replay_valid_ = true;
    }
    logits_valid_ = false;
    if (want_logits) {
      const size_t logits_bytes = logits_host_.size() * sizeof(float);
      if (staged_logits) {
        if (!ctx_->read_staging(logits_host_.data(), logits_bytes))
          return fail("logits staging read failed");
      } else if (!logits_dev_.download(logits_host_.data(), logits_bytes)) {
        return fail("logits download failed: " + ctx_->last_error());
      }
      logits_valid_ = true;
    }
    if (want_argmax) {
      uint32_t tok = 0u;
      if (staged_argmax) {
        if (!ctx_->read_staging(&tok, sizeof(uint32_t)))
          return fail("argmax staging read failed");
      } else if (!argmax_out_.download(&tok, sizeof(uint32_t))) {
        return fail("argmax download failed: " + ctx_->last_error());
      }
      if (!argmax_token) return fail("argmax output pointer missing");
      *argmax_token = tok;
    }
    if (kv_gc_enabled_) {
      kv_len_ += M;
      obs_filled_ = std::min<uint64_t>(kv_gc_cfg_.obs_window,
                                       obs_filled_ + M);
      kv_gc_stats_.current_kv_len = kv_len_;
      kv_gc_stats_.logical_pos = position_ + M;
    }
    return true;
  }

  bool prefill(std::span<const uint32_t> tokens) {
    last_error_.clear();
    if (!initialized_) return fail("VkLlmSession is not initialized");
    if (tokens.empty()) return fail("prefill requires at least one token");
    if (position_ > n_ctx_ || tokens.size() > n_ctx_ - position_) {
      return fail("prefill exceeds context length (" +
                  std::to_string(position_) + " + " +
                  std::to_string(tokens.size()) + " > " +
                  std::to_string(n_ctx_) + ")");
    }
    for (uint32_t t : tokens) {
      if (t >= vocab_)
        return fail("prefill token id out of range: " + std::to_string(t));
    }
    size_t off = 0;
    while (off < tokens.size()) {
      uint32_t M =
          static_cast<uint32_t>(std::min<size_t>(chunk_, tokens.size() - off));
      if (kv_gc_enabled_) {
        const uint64_t limit =
            planner::kv_gc_prefill_chunk_limit(kv_gc_cfg_, chunk_);
        if (limit == 0) return fail("KV GC prefill chunk limit is zero");
        if (M > limit) M = static_cast<uint32_t>(limit);
      }
      pending_ids_.assign(tokens.begin() + off, tokens.begin() + off + M);
      pending_positions_.resize(M);
      for (uint32_t i = 0; i < M; ++i)
        pending_positions_[i] = static_cast<uint32_t>(position_ + i);
      pending_inputs_ = true;
      const bool last = (off + M == tokens.size());
      if (!forward_chunk(M, last)) return false;
      position_ += M;
      off += M;
    }
    if (ctx_->profile_enabled()) ctx_->dump_profile("vk-prefill", true);
    return true;
  }

  bool decode_step(uint32_t token) {
    last_error_.clear();
    if (!initialized_) return fail("VkLlmSession is not initialized");
    if (position_ >= n_ctx_)
      return fail("decode_step exceeds context length (" +
                  std::to_string(position_) + " >= " +
                  std::to_string(n_ctx_) + ")");
    if (token >= vocab_)
      return fail("decode_step token id out of range: " +
                  std::to_string(token));
    const uint32_t p = static_cast<uint32_t>(position_);
    pending_ids_.assign(1, token);
    pending_positions_.assign(1, p);
    pending_inputs_ = true;
    if (!forward_chunk(1, true)) return false;
    position_ += 1;
    if (ctx_->profile_enabled()) ctx_->dump_profile("vk-decode", true);
    return true;
  }

  bool decode_step_argmax(uint32_t token, uint32_t* token_out) {
    last_error_.clear();
    if (!initialized_) return fail("VkLlmSession is not initialized");
    if (!token_out) return fail("argmax token output pointer missing");
    if (position_ >= n_ctx_)
      return fail("decode_step exceeds context length (" +
                  std::to_string(position_) + " >= " +
                  std::to_string(n_ctx_) + ")");
    if (token >= vocab_)
      return fail("decode_step token id out of range: " +
                  std::to_string(token));
    const uint32_t p = static_cast<uint32_t>(position_);
    pending_ids_.assign(1, token);
    pending_positions_.assign(1, p);
    pending_inputs_ = true;
    if (!forward_chunk(1, false, true, token_out)) return false;
    position_ += 1;
    if (ctx_->profile_enabled()) ctx_->dump_profile("vk-decode", true);
    return true;
  }
};

VkLlmSession::VkLlmSession() : impl_(std::make_unique<Impl>()) {}
VkLlmSession::~VkLlmSession() = default;
VkLlmSession::VkLlmSession(VkLlmSession&&) noexcept = default;
VkLlmSession& VkLlmSession::operator=(VkLlmSession&&) noexcept = default;

bool VkLlmSession::init(const model::Gemma4Model& model, uint64_t n_ctx,
                        std::string* error) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  const bool ok = impl_->init_impl(model, n_ctx);
  if (error) *error = ok ? std::string() : impl_->last_error_;
  return ok;
}

bool VkLlmSession::ok() const noexcept {
  return impl_ && impl_->initialized_;
}

const std::string& VkLlmSession::last_error() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->last_error_ : empty;
}

bool VkLlmSession::prefill(std::span<const uint32_t> tokens) {
  if (!impl_) return false;
  return impl_->prefill(tokens);
}

bool VkLlmSession::decode_step(uint32_t token) {
  if (!impl_) return false;
  return impl_->decode_step(token);
}

bool VkLlmSession::decode_step_argmax(uint32_t token, uint32_t* token_out) {
  if (!impl_) return false;
  return impl_->decode_step_argmax(token, token_out);
}

void VkLlmSession::reset() {
  if (impl_ && impl_->initialized_) {
    impl_->position_ = 0;
    impl_->kv_len_ = 0;
    impl_->obs_filled_ = 0;
    impl_->kv_gc_stats_ = {};
    impl_->logits_valid_ = false;
    impl_->replay_valid_ = false;
    impl_->pending_inputs_ = false;
    impl_->last_error_.clear();
    if (!impl_->zero_gdn_states()) {
      if (impl_->last_error_.empty())
        impl_->last_error_ = "failed to reset Gated DeltaNet state";
    }
  }
}

void VkLlmSession::set_kv_gc(const planner::KvGcConfig& cfg) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  impl_->set_kv_gc_impl(cfg);
}

planner::KvGcStats VkLlmSession::kv_gc_stats() const {
  if (!impl_) return {};
  return impl_->kv_gc_stats_;
}

const std::vector<float>& VkLlmSession::logits() const noexcept {
  static const std::vector<float> empty;
  return impl_ ? impl_->logits_host_ : empty;
}

VkLlmMemoryStats VkLlmSession::memory_stats() const {
  VkLlmMemoryStats stats;
  if (!impl_ || !impl_->ctx_) return stats;
  const VulkanMemoryStats ms = impl_->ctx_->memory_stats();
  stats.used_bytes = ms.used_bytes;
  stats.peak_bytes = ms.peak_bytes;
  stats.uma_active = ms.uma_active;
  stats.device_name = ms.device_name;
  stats.subgroup_size = ms.subgroup_size;
  return stats;
}

uint64_t VkLlmSession::n_ctx() const noexcept {
  return impl_ ? impl_->n_ctx_ : 0;
}

uint64_t VkLlmSession::position() const noexcept {
  return impl_ ? impl_->position_ : 0;
}

}  // namespace sonicboom::vulkan
