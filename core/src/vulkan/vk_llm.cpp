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
static_assert(sizeof(Bf16RoundPc) == 16);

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
};

class Dispatcher {
 public:
  Dispatcher(VkContext* ctx, bool batch_mode, std::string* error)
      : ctx_(ctx), batch_mode_(batch_mode), error_(error) {}

  bool begin() {
    if (!batch_mode_) return true;
    if (!ctx_->ok()) {
      *error_ = "Vulkan context unavailable: " + ctx_->last_error();
      return false;
    }
    batch_ = ctx_->begin_batch();
    if (!batch_ || !batch_->ok()) {
      *error_ = "Vulkan batch begin failed: " + ctx_->last_error();
      batch_.reset();
      return false;
    }
    return true;
  }

  bool dispatch(const char* shader,
                std::initializer_list<VkDeviceBuffer*> buffers,
                const void* push, size_t push_bytes, uint32_t gx,
                uint32_t gy = 1, uint32_t gz = 1,
                uint32_t local_size = kLocalSize) {
    if (gx == 0 || gy == 0 || gz == 0) {
      *error_ = std::string("invalid Vulkan dispatch grid for ") + shader;
      return false;
    }
    if (!batch_mode_) {
      auto b = ctx_->begin_batch();
      if (!b || !b->ok()) {
        *error_ = "Vulkan batch begin failed: " + ctx_->last_error();
        b.reset();
        return false;
      }
      b->dispatch(shader, buffers, push, push_bytes, gx, gy, gz, local_size);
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
    batch_->dispatch(shader, buffers, push, push_bytes, gx, gy, gz, local_size);
    if (!batch_->ok()) {
      if (error_->empty())
        *error_ = std::string("Vulkan dispatch failed in ") + shader + ": " +
                  ctx_->last_error();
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
};

}  // namespace

struct VkLlmSession::Impl {
  VkContext* ctx_ = nullptr;
  bool initialized_ = false;
  std::string last_error_;

  model::ModelArch arch_ = model::ModelArch::Gemma4;
  bool gemma4_ = false;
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
  uint32_t wg_gemv_ = 64;
  bool batch_submit_ = true;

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
  VkDeviceBuffer dummy_f32_;
  VkDeviceBuffer ple_a_;
  VkDeviceBuffer ple_b_;
  VkDeviceBuffer ple_tok_;
  VkDeviceBuffer ple_g0_;
  VkDeviceBuffer ple_gated_;
  VkDeviceBuffer ple_g1_;
  VkDeviceBuffer ple_g2_;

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

  bool init_impl(const model::Gemma4Model& model, uint64_t n_ctx) {
    last_error_.clear();
    if (initialized_) return fail("VkLlmSession is already initialized");
    const auto& cfg = model.config;
    const auto& w = model.weights;
    if (!cfg.valid()) return fail("invalid model config");

    arch_ = cfg.arch;
    if (arch_ != model::ModelArch::Gemma4 &&
        arch_ != model::ModelArch::Qwen2) {
      return fail(
          "Vulkan dense executor supports Gemma-4 and Qwen2/Qwen2.5 dense "
          "models; MoE, Gated DeltaNet, Qwen4 and unrecognized architectures "
          "are not supported");
    }
    gemma4_ = (arch_ == model::ModelArch::Gemma4);
    ctx_ = &VkContext::get();
    if (!ctx_->ok()) {
      return fail("Vulkan context unavailable: " + ctx_->last_error());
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

    // Environment tuning knobs.
    wg_gemv_ = 64;
    if (const char* v = std::getenv("SONICBOOM_VK_WG_GEMV"); v && *v) {
      char* end = nullptr;
      const unsigned long n = std::strtoul(v, &end, 10);
      if (end && *end == '\0' &&
          (n == 32 || n == 64 || n == 128 || n == 256)) {
        wg_gemv_ = static_cast<uint32_t>(n);
      } else {
        std::fprintf(stderr,
                     "[vulkan] invalid SONICBOOM_VK_WG_GEMV='%s' (expected "
                     "32/64/128/256); using 64\n",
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
      max_q_width_ = std::max(max_q_width_, static_cast<uint32_t>(q_width));
      max_kv_width_ = std::max(max_kv_width_, static_cast<uint32_t>(kv_width));

      const auto& bw = w.blocks[l];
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
        const uint64_t cache_elems = n_ctx_ * kv_width;
        if (cache_elems > 0xffffffffull)
          return fail("KV cache size exceeds 32-bit shader index range");
        if (!make_f32(ld.k_cache, cache_elems, "k_cache")) return false;
        if (!make_f32(ld.v_cache, cache_elems, "v_cache")) return false;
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

    // Scratch sized once for the largest chunk / width.
    const uint64_t cd = uint64_t(chunk_) * d_;
    const uint64_t cq = uint64_t(chunk_) * max_q_width_;
    const uint64_t ckv = uint64_t(chunk_) * max_kv_width_;
    const uint64_t cff = uint64_t(chunk_) * ff_;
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

    logits_host_.assign(vocab_, 0.0f);
    logits_valid_ = false;
    position_ = 0;
    initialized_ = true;
    return true;
  }

  bool op_copy_slice(Dispatcher& d, VkDeviceBuffer& src, VkDeviceBuffer& dst,
                     uint32_t n, uint32_t src_off, uint32_t dst_off) {
    CopySlicePc pc{n, src_off, dst_off, 0};
    return d.dispatch("copy_slice", {&src, &dst}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_embed(Dispatcher& d, uint32_t M) {
    const uint64_t total = uint64_t(M) * d_;
    if (total == 0 || total > 0xffffffffull)
      return fail("embedding gather size out of range");
    EmbedPc pc{M, d_, token_embd_.format, 0, embed_scale_, 0, 0, 0};
    return d.dispatch("embed_lookup",
                      {&token_embd_.buf, &ids_, &x_a_}, &pc, sizeof(pc),
                      static_cast<uint32_t>((total + 63) / 64));
  }

  bool op_bf16_round(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& o,
                     uint32_t n) {
    Bf16RoundPc pc{n, 0, 0, 0};
    return d.dispatch("bf16_round", {&a, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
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
                      static_cast<uint32_t>((total + 63) / 64));
  }

  bool op_gemv(Dispatcher& d, WeightRef& w, VkDeviceBuffer& x,
               VkDeviceBuffer& o, uint32_t M, uint32_t n_in, uint32_t n_out) {
    if (!w.present || !w.buf.valid())
      return fail("gemv called with missing weight");
    const char* shader = gemv_shader_name(w.format);
    if (!shader) return fail("gemv called with unsupported weight format");
    if (M == 0 || n_in == 0 || n_out == 0)
      return fail("gemv called with zero dimension");
    const uint32_t gx = std::min<uint32_t>(n_out, 65535u);
    const uint32_t gz = (n_out + gx - 1u) / gx;
    const uint32_t gy = (M + 3u) / 4u;
    if (gz > 65535u || gy > 65535u)
      return fail("gemv dispatch grid exceeds device limits");
    GemvPc pc{n_out, n_in, M, 0, 0, 0, 0, 0};
    return d.dispatch(shader, {&w.buf, &x, &o}, &pc, sizeof(pc), gx, gy, gz,
                      wg_gemv_);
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
    return d.dispatch("rmsnorm", {&x, &wb, &o}, &pc, sizeof(pc), n_rows);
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
                      n_heads);
  }

  bool op_add_residual(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& b,
                       VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("add_residual called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("add_residual", {&a, &b, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_gelu_mul(Dispatcher& d, VkDeviceBuffer& gate, VkDeviceBuffer& up,
                   VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("gelu_mul called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("gelu_mul", {&gate, &up, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_silu_mul(Dispatcher& d, VkDeviceBuffer& gate, VkDeviceBuffer& up,
                   VkDeviceBuffer& o, uint32_t n) {
    if (n == 0) return fail("silu_mul called with zero length");
    ElemPc pc{n, 0, 0, 0};
    return d.dispatch("silu_mul", {&gate, &up, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_add_bias(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& bias,
                   VkDeviceBuffer& o, uint32_t n, uint32_t dim) {
    if (n == 0 || dim == 0) return fail("add_bias called with zero dimension");
    AddBiasPc pc{n, dim, 0, 0};
    return d.dispatch("add_bias", {&a, &bias, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_scale(Dispatcher& d, VkDeviceBuffer& a, VkDeviceBuffer& o,
                uint32_t n, float scale) {
    if (n == 0) return fail("scale_mul called with zero length");
    ScalePc pc{n, scale, 0, 0};
    return d.dispatch("scale_mul", {&a, &o}, &pc, sizeof(pc),
                      (n + 63u) / 64u);
  }

  bool op_kv_update(Dispatcher& d, VkDeviceBuffer& k, VkDeviceBuffer& v,
                    VkDeviceBuffer& kc, VkDeviceBuffer& vc, uint32_t n_new,
                    uint32_t n_heads, uint32_t head_dim, uint32_t flags) {
    const uint64_t total = uint64_t(n_new) * n_heads * head_dim;
    if (total == 0 || total > 0xffffffffull)
      return fail("kv_update size out of range");
    KvUpdatePc pc{n_new, n_heads, head_dim, static_cast<uint32_t>(n_ctx_),
                  static_cast<uint32_t>(position_), flags, 0, 0};
    return d.dispatch("kv_update", {&k, &v, &kc, &vc}, &pc, sizeof(pc),
                      static_cast<uint32_t>((total + 63) / 64));
  }

  bool op_attention(Dispatcher& d, VkDeviceBuffer& q, VkDeviceBuffer& kc,
                    VkDeviceBuffer& vc, VkDeviceBuffer& o,
                    const LayerDevice& ld, uint32_t M) {
    const uint32_t nq = ld.lc.n_heads_q;
    const uint32_t nkv = ld.lc.n_heads_kv;
    const uint32_t hd = ld.lc.head_dim;
    const uint32_t sw = static_cast<uint32_t>(
        std::min<uint64_t>(ld.lc.sliding_window, 0xffffffffull));
    if (M == 1) {
      AttentionDecodePc pc{nq, nkv, hd, static_cast<uint32_t>(position_),
                           static_cast<uint32_t>(n_ctx_), sw, 0, 0,
                           ld.attn_scale, 0.0f, 0, 0};
      return d.dispatch("attention_decode", {&q, &kc, &vc, &o}, &pc,
                        sizeof(pc), nq);
    }
    AttentionPrefillPc pc{nq, nkv, hd, static_cast<uint32_t>(position_),
                          static_cast<uint32_t>(n_ctx_), sw, M, 0,
                          ld.attn_scale, 0.0f, 0, 0};
    return d.dispatch("attention_prefill", {&q, &kc, &vc, &o}, &pc, sizeof(pc),
                      nq, M);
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

    if (!op_rmsnorm(d, *x_cur, &ld.attn_norm, norm_h_, M, d_, 1, rms_eps_))
      return false;

    if (!op_gemv(d, ld.attn_q, norm_h_, q_, M, d_, q_width)) return false;
    VkDeviceBuffer* qcur = &q_;
    if (ld.has_q_bias) {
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

    if (ld.has_kv) {
      if (!op_gemv(d, ld.attn_k, norm_h_, k_, M, d_, kv_width)) return false;
      VkDeviceBuffer* kcur = &k_;
      if (ld.has_k_bias) {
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

      if (!op_gemv(d, ld.attn_v, norm_h_, v_, M, d_, kv_width)) return false;
      VkDeviceBuffer* vcur = &v_;
      if (ld.has_v_bias) {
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
                        3u))
        return false;
    }

    LayerDevice& donor = layers_[ld.has_kv ? l : ld.donor];
    if (!op_attention(d, q_rope_, donor.k_cache, donor.v_cache, attn_out_, ld,
                      M))
      return false;

    if (!op_gemv(d, ld.attn_output, attn_out_, attn_proj_, M, q_width, d_))
      return false;
    VkDeviceBuffer* o_cur = &attn_proj_;
    if (gemma4_) {
      if (!op_rmsnorm(d, attn_proj_, &ld.post_attn, o_, M, d_, 1, rms_eps_))
        return false;
      o_cur = &o_;
    }
    if (!op_add_residual(d, *o_cur, *x_cur, x1_, md)) return false;

    if (!op_rmsnorm(d, x1_, &ld.ffn_norm, norm_h_, M, d_, 1, rms_eps_))
      return false;
    if (!op_gemv(d, ld.ffn_up, norm_h_, ff_up_, M, d_, ff_)) return false;
    if (!op_gemv(d, ld.ffn_gate, norm_h_, ff_gate_, M, d_, ff_)) return false;
    if (gemma4_) {
      if (!op_gelu_mul(d, ff_gate_, ff_up_, ff_hidden_, M * ff_))
        return false;
    } else {
      if (!op_silu_mul(d, ff_gate_, ff_up_, ff_hidden_, M * ff_))
        return false;
    }
    if (!op_gemv(d, ld.ffn_down, ff_hidden_, ffn_out_, M, ff_, d_))
      return false;
    VkDeviceBuffer* fcur = &ffn_out_;
    if (gemma4_) {
      if (!op_rmsnorm(d, ffn_out_, &ld.post_ffn, f2_, M, d_, 1, rms_eps_))
        return false;
      fcur = &f2_;
    }
    // x_alt = x1 + ffn output (the block's x2).
    if (!op_add_residual(d, *fcur, x1_, *x_alt, md)) return false;

    if (gemma4_ && per_ > 0) {
      if (!op_gemv(d, ld.per_proj, emb_bf16_, ple_a_, M, d_, per_))
        return false;
      if (!op_scale(d, ple_a_, ple_b_, M * per_,
                    static_cast<float>(1.0 / std::sqrt(double(d_)))))
        return false;
      if (!op_rmsnorm(d, ple_b_, &ple_proj_norm_, ple_a_, M, per_, 1,
                      rms_eps_))
        return false;
      if (!op_embed_slice(d, per_layer_token_embd_.buf, ids_, ple_tok_, M,
                          block_count_ * per_, l * per_, per_,
                          per_layer_token_embd_.format,
                          static_cast<float>(std::sqrt(double(per_)))))
        return false;
      if (!op_add_residual(d, ple_a_, ple_tok_, ple_b_, M * per_))
        return false;
      if (!op_scale(d, ple_b_, ple_a_, M * per_,
                    static_cast<float>(1.0 / std::sqrt(2.0))))
        return false;
      if (!op_gemv(d, ld.inp_gate, *x_alt, ple_g0_, M, d_, per_))
        return false;
      if (!op_gelu_mul(d, ple_g0_, ple_a_, ple_gated_, M * per_))
        return false;
      if (!op_gemv(d, ld.proj, ple_gated_, ple_g1_, M, per_, d_))
        return false;
      if (!op_rmsnorm(d, ple_g1_, &ld.post_norm, ple_g2_, M, d_, 1, rms_eps_))
        return false;
      // x3 = x2 + g2 into the old residual buffer (dead since x1 was built).
      if (!op_add_residual(d, *x_alt, ple_g2_, *x_cur, md)) return false;
      if (ld.has_scale) {
        if (!op_scale(d, *x_cur, *x_alt, md, ld.scale)) return false;
        x_cur = x_alt;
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
    return op_gemv(d, head, head_norm_, logits_dev_, 1, d_, vocab_);
  }

  bool forward_chunk(uint32_t M, bool want_logits) {
    if (!ctx_ || !ctx_->ok()) return fail("Vulkan context unavailable");
    if (M == 0 || M > chunk_) return fail("invalid chunk size");
    Dispatcher d(ctx_, batch_submit_, &last_error_);
    if (!d.begin()) return false;

    if (!op_embed(d, M)) return false;
    if (gemma4_ && per_ > 0) {
      if (!op_bf16_round(d, x_a_, emb_bf16_, M * d_)) return false;
    }
    VkDeviceBuffer* x_cur = &x_a_;
    for (uint32_t l = 0; l < block_count_; ++l) {
      if (!run_layer(d, l, M, x_cur)) return false;
    }
    if (want_logits) {
      if (!run_head(d, M, *x_cur)) return false;
    }
    if (!d.end()) return false;
    logits_valid_ = false;
    if (want_logits) {
      if (!logits_dev_.download(logits_host_.data(),
                                logits_host_.size() * sizeof(float)))
        return fail("logits download failed: " + ctx_->last_error());
      if (softcap_ > 0.0f) {
        for (float& v : logits_host_) {
          v = softcap_ * std::tanh(v / softcap_);
        }
      }
      logits_valid_ = true;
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
      const uint32_t M =
          static_cast<uint32_t>(std::min<size_t>(chunk_, tokens.size() - off));
      if (!ids_.upload(tokens.data() + off, size_t(M) * sizeof(uint32_t)))
        return fail("ids upload failed: " + ctx_->last_error());
      std::vector<uint32_t> positions(M);
      for (uint32_t i = 0; i < M; ++i) positions[i] = static_cast<uint32_t>(position_ + i);
      if (!pos_buf_.upload(positions.data(), size_t(M) * sizeof(uint32_t)))
        return fail("position upload failed: " + ctx_->last_error());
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
    if (!ids_.upload(&token, sizeof(token)))
      return fail("ids upload failed: " + ctx_->last_error());
    const uint32_t p = static_cast<uint32_t>(position_);
    if (!pos_buf_.upload(&p, sizeof(p)))
      return fail("position upload failed: " + ctx_->last_error());
    if (!forward_chunk(1, true)) return false;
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

void VkLlmSession::reset() {
  if (impl_ && impl_->initialized_) {
    impl_->position_ = 0;
    impl_->logits_valid_ = false;
    impl_->last_error_.clear();
  }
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
