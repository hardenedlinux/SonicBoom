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

// Portable Vulkan Looped Transformer backend. Mirrors the CUDA host
// orchestration using the shared FP32 portable compute shaders (GEMM, RMSNorm,
// SwiGLU, residual add, scale-add, Gated DeltaNet conv/L2/scan, persistent-KV
// attention) through TtsOps. No Vulkan headers leak outside core/src/vulkan.

#include "../model/looped_engine.h"

#include "vk_context.h"
#include "vk_tts_ops.h"

#include <sonicboom/model/looped_transformer.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::vulkan {
namespace {

using sonicboom::model::LoopedLayerKind;
using sonicboom::model::LoopedLayerShape;
using sonicboom::model::LoopedLayerWeights;
using sonicboom::model::LoopedSlotMap;
using sonicboom::model::LoopedTransformerConfig;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

uint64_t buffer_handle(const TtsBuf& b) {
  if (!b.valid()) return 0;
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b.buf()->handle()));
}

bool upload_vec(TtsOps* ops, TtsBuf* b, const std::vector<float>& v) {
  if (v.empty()) return true;
  if (!b->reset(v.size() * sizeof(float))) return false;
  return ops->upload(b->buf(), v.data(), v.size() * sizeof(float));
}

struct VkLayer {
  TtsBuf attn_norm;
  TtsBuf wq, wk, wv, wo;
  TtsBuf wqkv, w_beta, w_alpha, gdn_out;
  TtsBuf gdn_conv, gdn_dt, gdn_a;
  TtsBuf ffn_norm, w_gate, w_up, w_down;
  LoopedLayerKind kind = LoopedLayerKind::Gdn;

  void bind(TtsOps* ops) {
    TtsBuf* all[] = {&attn_norm, &wq, &wk, &wv, &wo, &wqkv, &w_beta,
                     &w_alpha,    &gdn_out, &gdn_conv, &gdn_dt, &gdn_a,
                     &ffn_norm,   &w_gate, &w_up, &w_down};
    for (TtsBuf* b : all) b->bind(ops);
  }

  uint64_t handle() const {
    return kind == LoopedLayerKind::FullAttention ? buffer_handle(wq)
                                                  : buffer_handle(wqkv);
  }
};

struct VkSlot {
  TtsBuf kv_k, kv_v, gdn_hist, gdn_mem;
  void bind(TtsOps* ops) {
    kv_k.bind(ops);
    kv_v.bind(ops);
    gdn_hist.bind(ops);
    gdn_mem.bind(ops);
  }
  uint64_t handle() const {
    if (kv_k.valid()) return buffer_handle(kv_k);
    if (gdn_mem.valid()) return buffer_handle(gdn_mem);
    return buffer_handle(gdn_hist);
  }
};

struct VkScratch {
  TtsBuf x, hpre, norm, q, k, v, attn, proj_out, tmp, gdn_proj;
  TtsBuf qkv_raw, qkv_conv, qkv_norm, beta, alpha, gout;
  TtsBuf gate, up, act, down;
  TtsBuf proj_scaled, hpre_scale;
  TtsBuf scores;

  void bind(TtsOps* ops) {
    TtsBuf* all[] = {&x,       &hpre,      &norm,      &q,
                     &k,       &v,         &attn,      &proj_out,
                     &tmp,     &gdn_proj,  &qkv_raw,   &qkv_conv,
                     &qkv_norm, &beta,     &alpha,     &gout,
                     &gate,    &up,        &act,       &down,
                     &proj_scaled, &hpre_scale, &scores};
    for (TtsBuf* b : all) b->bind(ops);
  }
};

class VulkanLoopedBackend final : public model::detail::LoopedBackend {
 public:
  VulkanLoopedBackend(const LoopedTransformerConfig& config,
                      const LoopedSlotMap& map, uint32_t hidden,
                      const std::vector<LoopedLayerWeights>& layers,
                      std::string* error)
      : config_(config), map_(map), hidden_(hidden) {
    ops_ = std::make_unique<TtsOps>();
    if (!ops_->initialized()) {
      set_error(error, "looped vulkan: " + ops_->error());
      return;
    }
    const uint32_t physical = map_.physicalWeightLayers();
    if (layers.size() != physical) {
      set_error(error, "looped vulkan: weight stack size mismatch");
      return;
    }
    dev_layers_.resize(physical);
    for (uint32_t i = 0; i < physical; ++i) {
      VkLayer& dl = dev_layers_[i];
      dl.bind(ops_.get());
      const LoopedLayerWeights& lw = layers[i];
      dl.kind = lw.shape.kind;
      if (!upload_vec(ops_.get(), &dl.attn_norm, lw.attn_norm) ||
          !upload_vec(ops_.get(), &dl.ffn_norm, lw.ffn_norm) ||
          !upload_vec(ops_.get(), &dl.w_gate, lw.w_gate) ||
          !upload_vec(ops_.get(), &dl.w_up, lw.w_up) ||
          !upload_vec(ops_.get(), &dl.w_down, lw.w_down)) {
        fail(error, "looped vulkan: weight upload failed");
        return;
      }
      if (lw.shape.kind == LoopedLayerKind::FullAttention) {
        if (!upload_vec(ops_.get(), &dl.wq, lw.wq) ||
            !upload_vec(ops_.get(), &dl.wk, lw.wk) ||
            !upload_vec(ops_.get(), &dl.wv, lw.wv) ||
            !upload_vec(ops_.get(), &dl.wo, lw.wo)) {
          fail(error, "looped vulkan: attention weight upload failed");
          return;
        }
      } else {
        if (!upload_vec(ops_.get(), &dl.wqkv, lw.wqkv) ||
            !upload_vec(ops_.get(), &dl.w_beta, lw.w_beta) ||
            !upload_vec(ops_.get(), &dl.w_alpha, lw.w_alpha) ||
            !upload_vec(ops_.get(), &dl.gdn_out, lw.gdn_out) ||
            !upload_vec(ops_.get(), &dl.gdn_conv, lw.gdn_conv) ||
            !upload_vec(ops_.get(), &dl.gdn_dt, lw.gdn_dt) ||
            !upload_vec(ops_.get(), &dl.gdn_a, lw.gdn_a)) {
          fail(error, "looped vulkan: gdn weight upload failed");
          return;
        }
      }
    }

    scratch_.bind(ops_.get());
    const uint32_t h = hidden_;
    std::vector<float> proj;
    if (config_.input_write_projection.empty())
      proj = model::defaultLoopedProjection(h);
    else
      proj = config_.input_write_projection;
    std::vector<float> scaled(proj.size());
    for (size_t i = 0; i < proj.size(); ++i)
      scaled[i] = proj[i] * config_.input_write_alpha;
    hpre_scale_.assign(h, 1.0f - config_.input_write_alpha);
    if (!upload_vec(ops_.get(), &scratch_.proj_scaled, scaled) ||
        !upload_vec(ops_.get(), &scratch_.hpre_scale, hpre_scale_)) {
      fail(error, "looped vulkan: projection upload failed");
      return;
    }

    const uint32_t P = map_.prelude;
    const uint32_t M = map_.recurrent;
    const uint32_t R = map_.passes;
    const uint32_t Cc = map_.coda;
    logical_kinds_.resize(map_.logicalStateSlots());
    slot_phys_.resize(map_.logicalStateSlots());
    for (uint32_t l = 0; l < P; ++l) {
      logical_kinds_[l] = layers[l].shape.kind;
      slot_phys_[l] = l;
    }
    for (uint32_t p = 0; p < R; ++p)
      for (uint32_t l = 0; l < M; ++l) {
        const uint32_t st = P + p * M + l;
        logical_kinds_[st] = layers[P + l].shape.kind;
        slot_phys_[st] = P + l;
      }
    for (uint32_t l = 0; l < Cc; ++l) {
      const uint32_t st = P + R * M + l;
      logical_kinds_[st] = layers[P + M + l].shape.kind;
      slot_phys_[st] = P + M + l;
    }
    logical_slots_ = layers;
    dev_slots_.resize(map_.logicalStateSlots());
    for (VkSlot& s : dev_slots_) s.bind(ops_.get());
    slot_past_.assign(map_.logicalStateSlots(), 0);
    ready_ = true;
  }

  bool forward(uint32_t tokens, const std::vector<float>& hidden_in,
               std::vector<float>* hidden_out, model::LoopedTransformerState* state,
               std::string* error) override {
    if (error) error->clear();
    if (!ready_) {
      set_error(error, "looped vulkan: backend not initialized");
      return false;
    }
    if (tokens == 0) {
      hidden_out->clear();
      return true;
    }
    if (!state || state->slots.size() != map_.logicalStateSlots()) {
      set_error(error, "looped vulkan: invalid state");
      return false;
    }
    const uint32_t T = tokens;
    const uint32_t h = hidden_;
    if (hidden_in.size() < size_t(T) * h) {
      set_error(error, "looped vulkan: hidden_in too small");
      return false;
    }
    if (!prepare_slots(T, state, error)) return false;
    if (!ensure_scratch(T, error)) return false;
    if (!ops_->upload(scratch_.x.buf(), hidden_in.data(),
                      size_t(T) * h * sizeof(float))) {
      fail(error, "looped vulkan: hidden_in upload failed");
      return false;
    }

    const uint32_t P = map_.prelude;
    const uint32_t M = map_.recurrent;
    const uint32_t R = map_.passes;
    const uint32_t Cc = map_.coda;
    for (uint32_t l = 0; l < P; ++l) {
      const uint32_t w = map_.preludeWeight(l);
      const uint32_t st = map_.preludeState(l);
      if (!run_layer(dev_layers_[w], logical_slots_[w], dev_slots_[st], st, T,
                     error))
        return false;
    }
    if (!ops_->copy_words(scratch_.x.buf(), 0, scratch_.hpre.buf(), 0,
                          T * h)) {
      fail(error, "looped vulkan: copy h_pre failed");
      return false;
    }
    for (uint32_t p = 0; p < R; ++p) {
      if (p == 0) {
        if (!ops_->copy_words(scratch_.hpre.buf(), 0, scratch_.x.buf(), 0,
                              T * h)) {
          fail(error, "looped vulkan: copy pass input failed");
          return false;
        }
      } else {
        if (!ops_->gemm_f32(scratch_.x.buf(), 0, scratch_.proj_scaled.buf(), 0,
                            nullptr, 0, scratch_.tmp.buf(), 0, T, h, h)) {
          fail(error, "looped vulkan: projection gemm failed");
          return false;
        }
        if (!ops_->scale_add_f32(scratch_.tmp.buf(), scratch_.hpre.buf(),
                                 scratch_.hpre_scale.buf(), scratch_.x.buf(),
                                 T, h, h)) {
          fail(error, "looped vulkan: input write failed");
          return false;
        }
      }
      for (uint32_t l = 0; l < M; ++l) {
        const uint32_t w = map_.recurrentWeight(l);
        const uint32_t st = map_.recurrentState(p, l);
        if (!run_layer(dev_layers_[w], logical_slots_[w], dev_slots_[st], st, T,
                       error))
          return false;
      }
    }
    for (uint32_t l = 0; l < Cc; ++l) {
      const uint32_t w = map_.codaWeight(l);
      const uint32_t st = map_.codaState(l);
      if (!run_layer(dev_layers_[w], logical_slots_[w], dev_slots_[st], st, T,
                     error))
        return false;
    }

    if (!ops_->flush()) {
      fail(error, "looped vulkan: flush failed");
      return false;
    }
    hidden_out->resize(size_t(T) * h);
    if (!ops_->download(scratch_.x.buf(), hidden_out->data(),
                        size_t(T) * h * sizeof(float))) {
      fail(error, "looped vulkan: hidden_out download failed");
      return false;
    }
    if (!finish_slots(T, state, error)) return false;
    return true;
  }

  uint64_t weight_handle(uint32_t physical_slot) const override {
    if (physical_slot >= dev_layers_.size()) return 0;
    return dev_layers_[physical_slot].handle();
  }

  uint64_t state_handle(uint32_t logical_slot) const override {
    if (logical_slot >= dev_slots_.size()) return 0;
    return dev_slots_[logical_slot].handle();
  }

 private:
  void fail(std::string* error, const std::string& msg) {
    std::string full = msg;
    if (ops_ && !ops_->error().empty()) full += ": " + ops_->error();
    set_error(error, full);
  }

  bool prepare_slots(uint32_t T, model::LoopedTransformerState* state,
                     std::string* error) {
    const uint32_t h = hidden_;
    for (uint32_t i = 0; i < dev_slots_.size(); ++i) {
      VkSlot& ds = dev_slots_[i];
      model::LoopedSlotState& hs = state->slots[i];
      const LoopedLayerShape& shape = logical_slots_[slot_phys_[i]].shape;
      if (logical_kinds_[i] == LoopedLayerKind::FullAttention) {
        const uint32_t past = hs.kv_len;
        slot_past_[i] = past;
        const size_t rows = size_t(past) + T;
        const size_t bytes = rows * h * sizeof(float);
        if (!ds.kv_k.reset(bytes) || !ds.kv_v.reset(bytes)) {
          fail(error, "looped vulkan: KV slot allocation failed");
          return false;
        }
        if (max_scores_ < size_t(T) * shape.attn_heads * rows)
          max_scores_ = size_t(T) * shape.attn_heads * rows;
        if (past != 0) {
          if (hs.kv_k.size() != size_t(past) * h ||
              hs.kv_v.size() != size_t(past) * h) {
            set_error(error, "looped vulkan: host KV slot size mismatch");
            return false;
          }
          const size_t pbytes = size_t(past) * h * sizeof(float);
          if (!ops_->upload(ds.kv_k.buf(), hs.kv_k.data(), pbytes) ||
              !ops_->upload(ds.kv_v.buf(), hs.kv_v.data(), pbytes)) {
            fail(error, "looped vulkan: KV cache upload failed");
            return false;
          }
        }
      } else {
        const size_t hk = shape.gdn_key_heads;
        const size_t hv = shape.gdn_value_heads;
        const size_t S = shape.gdn_head_dim;
        const size_t K = shape.gdn_kernel;
        const size_t C = 2 * hk * S + hv * S;
        const size_t hist_n = (K - 1) * C;
        const size_t mem_n = hv * S * S;
        if (hist_n > 0) {
          if (!ds.gdn_hist.reset(hist_n * sizeof(float))) {
            fail(error, "looped vulkan: GDN history allocation failed");
            return false;
          }
          if (!hs.gdn_hist.empty() && hs.gdn_hist.size() != hist_n) {
            set_error(error, "looped vulkan: host GDN history size mismatch");
            return false;
          }
          if (!hs.gdn_hist.empty()) {
            if (!ops_->upload(ds.gdn_hist.buf(), hs.gdn_hist.data(),
                              hist_n * sizeof(float))) {
              fail(error, "looped vulkan: GDN history upload failed");
              return false;
            }
          } else {
            std::vector<float> zeros(hist_n, 0.0f);
            if (!ops_->upload(ds.gdn_hist.buf(), zeros.data(),
                              hist_n * sizeof(float))) {
              fail(error, "looped vulkan: GDN history zero failed");
              return false;
            }
          }
        }
        if (!ds.gdn_mem.reset(mem_n * sizeof(float))) {
          fail(error, "looped vulkan: GDN memory allocation failed");
          return false;
        }
        if (!hs.gdn_mem.empty() && hs.gdn_mem.size() != mem_n) {
          set_error(error, "looped vulkan: host GDN memory size mismatch");
          return false;
        }
        if (!hs.gdn_mem.empty()) {
          if (!ops_->upload(ds.gdn_mem.buf(), hs.gdn_mem.data(),
                            mem_n * sizeof(float))) {
            fail(error, "looped vulkan: GDN memory upload failed");
            return false;
          }
        } else {
          std::vector<float> zeros(mem_n, 0.0f);
          if (!ops_->upload(ds.gdn_mem.buf(), zeros.data(),
                            mem_n * sizeof(float))) {
            fail(error, "looped vulkan: GDN memory zero failed");
            return false;
          }
        }
      }
    }
    return true;
  }

  bool ensure_scratch(uint32_t T, std::string* error) {
    const uint32_t h = hidden_;
    size_t max_ffn = 0, max_c = 0, max_v = 0, max_hv = 0;
    for (const LoopedLayerWeights& lw : logical_slots_) {
      max_ffn = std::max<size_t>(max_ffn, lw.shape.ffn_dim);
      if (lw.shape.kind == LoopedLayerKind::Gdn) {
        const size_t hk = lw.shape.gdn_key_heads;
        const size_t hv = lw.shape.gdn_value_heads;
        const size_t S = lw.shape.gdn_head_dim;
        max_c = std::max<size_t>(max_c, 2 * hk * S + hv * S);
        max_v = std::max<size_t>(max_v, hv * S);
        max_hv = std::max<size_t>(max_hv, hv);
      }
    }
    const size_t bytes_th = size_t(T) * h * sizeof(float);
    const size_t bytes_tc = size_t(T) * max_c * sizeof(float);
    const size_t bytes_tffn = size_t(T) * max_ffn * sizeof(float);
    const bool ok =
        scratch_.x.reset(bytes_th) && scratch_.hpre.reset(bytes_th) &&
        scratch_.norm.reset(bytes_th) && scratch_.q.reset(bytes_th) &&
        scratch_.k.reset(bytes_th) && scratch_.v.reset(bytes_th) &&
        scratch_.attn.reset(bytes_th) && scratch_.proj_out.reset(bytes_th) &&
        scratch_.tmp.reset(bytes_th) && scratch_.gdn_proj.reset(bytes_th) &&
        scratch_.qkv_raw.reset(bytes_tc) && scratch_.qkv_conv.reset(bytes_tc) &&
        scratch_.qkv_norm.reset(bytes_tc) &&
        scratch_.beta.reset(size_t(T) * max_hv * sizeof(float)) &&
        scratch_.alpha.reset(size_t(T) * max_hv * sizeof(float)) &&
        scratch_.gout.reset(size_t(T) * std::max<size_t>(max_v, 1) *
                            sizeof(float)) &&
        scratch_.gate.reset(bytes_tffn) && scratch_.up.reset(bytes_tffn) &&
        scratch_.act.reset(bytes_tffn) && scratch_.down.reset(bytes_th) &&
        scratch_.scores.reset(std::max<size_t>(max_scores_, 1) *
                              sizeof(float));
    if (!ok) {
      fail(error, "looped vulkan: scratch allocation failed");
      return false;
    }
    return true;
  }

  bool finish_slots(uint32_t T, model::LoopedTransformerState* state,
                    std::string* error) {
    const uint32_t h = hidden_;
    for (uint32_t i = 0; i < dev_slots_.size(); ++i) {
      VkSlot& ds = dev_slots_[i];
      model::LoopedSlotState& hs = state->slots[i];
      const LoopedLayerShape& shape = logical_slots_[slot_phys_[i]].shape;
      if (logical_kinds_[i] == LoopedLayerKind::FullAttention) {
        const uint32_t total = slot_past_[i] + T;
        const size_t n = size_t(total) * h;
        hs.kv_len = total;
        hs.kv_k.resize(n);
        hs.kv_v.resize(n);
        if (!ops_->download(ds.kv_k.buf(), hs.kv_k.data(), n * sizeof(float)) ||
            !ops_->download(ds.kv_v.buf(), hs.kv_v.data(),
                            n * sizeof(float))) {
          fail(error, "looped vulkan: KV cache download failed");
          return false;
        }
      } else {
        const size_t hk = shape.gdn_key_heads;
        const size_t hv = shape.gdn_value_heads;
        const size_t S = shape.gdn_head_dim;
        const size_t K = shape.gdn_kernel;
        const size_t C = 2 * hk * S + hv * S;
        const size_t hist_n = (K - 1) * C;
        const size_t mem_n = hv * S * S;
        hs.gdn_hist.resize(hist_n);
        hs.gdn_mem.resize(mem_n);
        if (hist_n > 0 &&
            !ops_->download(ds.gdn_hist.buf(), hs.gdn_hist.data(),
                            hist_n * sizeof(float))) {
          fail(error, "looped vulkan: GDN history download failed");
          return false;
        }
        if (!ops_->download(ds.gdn_mem.buf(), hs.gdn_mem.data(),
                            mem_n * sizeof(float))) {
          fail(error, "looped vulkan: GDN memory download failed");
          return false;
        }
      }
    }
    return true;
  }

  bool run_layer(VkLayer& dl, const LoopedLayerWeights& lw,
                 VkSlot& slot, uint32_t slot_index, uint32_t T,
                 std::string* error) {
    const LoopedLayerShape& s = lw.shape;
    const uint32_t h = s.hidden;
    TtsOps* ops = ops_.get();
    if (!ops->rmsnorm_f32(scratch_.x.buf(), dl.attn_norm.buf(),
                          scratch_.norm.buf(), T, h, s.rms_eps)) {
      fail(error, "looped vulkan: attn rmsnorm failed");
      return false;
    }
    if (s.kind == LoopedLayerKind::FullAttention) {
      const uint32_t heads = s.attn_heads;
      const uint32_t hd = s.attn_head_dim;
      const uint32_t past = slot_past_[slot_index];
      if (!ops->gemm_f32(scratch_.norm.buf(), 0, dl.wq.buf(), 0, nullptr, 0,
                         scratch_.q.buf(), 0, T, h, h) ||
          !ops->gemm_f32(scratch_.norm.buf(), 0, dl.wk.buf(), 0, nullptr, 0,
                         scratch_.k.buf(), 0, T, h, h) ||
          !ops->gemm_f32(scratch_.norm.buf(), 0, dl.wv.buf(), 0, nullptr, 0,
                         scratch_.v.buf(), 0, T, h, h)) {
        fail(error, "looped vulkan: attention projections failed");
        return false;
      }
      if (!ops->copy_words(scratch_.k.buf(), 0, slot.kv_k.buf(), past * h,
                           T * h) ||
          !ops->copy_words(scratch_.v.buf(), 0, slot.kv_v.buf(), past * h,
                           T * h)) {
        fail(error, "looped vulkan: KV append failed");
        return false;
      }
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      if (!ops->looped_attention_f32(scratch_.q.buf(), slot.kv_k.buf(),
                                     slot.kv_v.buf(), scratch_.attn.buf(),
                                     scratch_.scores.buf(), T, heads, hd, past,
                                     scale)) {
        fail(error, "looped vulkan: attention failed");
        return false;
      }
      if (!ops->gemm_f32(scratch_.attn.buf(), 0, dl.wo.buf(), 0, nullptr, 0,
                         scratch_.proj_out.buf(), 0, T, h, h) ||
          !ops->add_f32_inplace(scratch_.x.buf(), scratch_.proj_out.buf(),
                                T * h)) {
        fail(error, "looped vulkan: attention output projection failed");
        return false;
      }
    } else {
      const uint32_t hk = s.gdn_key_heads;
      const uint32_t hv = s.gdn_value_heads;
      const uint32_t S = s.gdn_head_dim;
      const uint32_t K = s.gdn_kernel;
      const uint32_t value_dim = hv * S;
      const uint32_t C = 2 * hk * S + value_dim;
      if (!ops->gemm_f32(scratch_.norm.buf(), 0, dl.wqkv.buf(), 0, nullptr, 0,
                         scratch_.qkv_raw.buf(), 0, T, C, h) ||
          !ops->gemm_f32(scratch_.norm.buf(), 0, dl.w_beta.buf(), 0, nullptr, 0,
                         scratch_.beta.buf(), 0, T, hv, h) ||
          !ops->gemm_f32(scratch_.norm.buf(), 0, dl.w_alpha.buf(), 0, nullptr,
                         0, scratch_.alpha.buf(), 0, T, hv, h)) {
        fail(error, "looped vulkan: gdn projections failed");
        return false;
      }
      VkDeviceBuffer* hist =
          slot.gdn_hist.valid() ? slot.gdn_hist.buf() : nullptr;
      if (!ops->gdn_conv_silu(hist, scratch_.qkv_raw.buf(), dl.gdn_conv.buf(),
                              scratch_.qkv_conv.buf(), T, C, K) ||
          !ops->gdn_l2_norm(scratch_.qkv_conv.buf(), scratch_.qkv_norm.buf(),
                            T, hk, hv, S, s.rms_eps) ||
          !ops->gdn_scan(scratch_.qkv_norm.buf(), scratch_.beta.buf(),
                         scratch_.alpha.buf(), dl.gdn_dt.buf(), dl.gdn_a.buf(),
                         slot.gdn_mem.buf(), scratch_.gout.buf(), T, hk, hv,
                         S) ||
          !ops->gemm_f32(scratch_.gout.buf(), 0, dl.gdn_out.buf(), 0, nullptr,
                         0, scratch_.gdn_proj.buf(), 0, T, h, value_dim) ||
          !ops->add_f32_inplace(scratch_.x.buf(), scratch_.gdn_proj.buf(),
                                T * h)) {
        fail(error, "looped vulkan: gdn layer failed");
        return false;
      }
    }

    const uint32_t ffn = s.ffn_dim;
    if (!ops->rmsnorm_f32(scratch_.x.buf(), dl.ffn_norm.buf(),
                          scratch_.norm.buf(), T, h, s.rms_eps) ||
        !ops->gemm_f32(scratch_.norm.buf(), 0, dl.w_gate.buf(), 0, nullptr, 0,
                       scratch_.gate.buf(), 0, T, ffn, h) ||
        !ops->gemm_f32(scratch_.norm.buf(), 0, dl.w_up.buf(), 0, nullptr, 0,
                       scratch_.up.buf(), 0, T, ffn, h) ||
        !ops->swiglu_f32(scratch_.gate.buf(), scratch_.up.buf(),
                         scratch_.act.buf(), T * ffn) ||
        !ops->gemm_f32(scratch_.act.buf(), 0, dl.w_down.buf(), 0, nullptr, 0,
                       scratch_.down.buf(), 0, T, h, ffn) ||
        !ops->add_f32_inplace(scratch_.x.buf(), scratch_.down.buf(), T * h)) {
      fail(error, "looped vulkan: ffn failed");
      return false;
    }
    return true;
  }

  LoopedTransformerConfig config_;
  LoopedSlotMap map_;
  uint32_t hidden_ = 0;
  bool ready_ = false;
  std::unique_ptr<TtsOps> ops_;
  std::vector<LoopedLayerWeights> logical_slots_;
  std::vector<LoopedLayerKind> logical_kinds_;
  std::vector<uint32_t> slot_phys_;
  std::vector<VkLayer> dev_layers_;
  std::vector<VkSlot> dev_slots_;
  std::vector<uint32_t> slot_past_;
  size_t max_scores_ = 0;
  VkScratch scratch_;
  std::vector<float> hpre_scale_;
};

}  // namespace

std::unique_ptr<model::detail::LoopedBackend> create_vulkan_looped_backend_impl(
    const LoopedTransformerConfig& config, const LoopedSlotMap& map,
    uint32_t hidden, const std::vector<LoopedLayerWeights>& layers,
    std::string* error) {
  return std::make_unique<VulkanLoopedBackend>(config, map, hidden, layers,
                                               error);
}

}  // namespace sonicboom::vulkan

namespace sonicboom::model::detail {

std::unique_ptr<LoopedBackend> create_vulkan_looped_backend(
    const LoopedTransformerConfig& config, const LoopedSlotMap& map,
    uint32_t hidden, const std::vector<LoopedLayerWeights>& layers,
    std::string* error) {
  return sonicboom::vulkan::create_vulkan_looped_backend_impl(
      config, map, hidden, layers, error);
}

}  // namespace sonicboom::model::detail
