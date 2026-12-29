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

// CUDA host orchestration for the Looped Transformer backend. Compiled by g++
// (C++23); the only device kernel (persistent-KV attention) lives in
// looped_transformer_kernels.cu. Reuses the shared float32 CUDA primitives
// (cuBLAS GEMM, RMSNorm, SwiGLU, residual add, scale-add, Gated DeltaNet scan).

#include "looped_engine.h"

#include "looped_transformer_kernels.h"
#include "qwen3_tts_kernels.h"

#include "sonicboom/nn/cuda_gdn.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::model::detail {
namespace {

namespace cuda_rt = sonicboom::qwen3tts::cuda;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

// nn::cuda::gdn_scan_dev caches uploaded GDN weights by (host pointer, bytes)
// for the process lifetime, so the pointer must never be recycled with
// different contents. Keep a process-lifetime copy of each GDN weight slice
// here; the model's own host vectors may be moved or destroyed with the
// LoopedTransformer.
const float* keep_stable_gdn_weights(const std::vector<float>& v) {
  if (v.empty()) return nullptr;
  static std::mutex mutex;
  static std::vector<std::unique_ptr<std::vector<float>>>* registry =
      new std::vector<std::unique_ptr<std::vector<float>>>();
  auto copy = std::make_unique<std::vector<float>>(v);
  const float* data = copy->data();
  std::lock_guard<std::mutex> lock(mutex);
  registry->push_back(std::move(copy));
  return data;
}

struct DevBuf {
  void* p = nullptr;
  size_t cap = 0;
  bool ensure(size_t bytes) {
    if (bytes == 0) return true;
    if (cap >= bytes) return true;
    if (p) {
      cuda_rt::device_free(p);
      p = nullptr;
      cap = 0;
    }
    p = cuda_rt::device_alloc(bytes);
    if (!p) return false;
    cap = bytes;
    return true;
  }
  ~DevBuf() {
    if (p) cuda_rt::device_free(p);
  }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), cap(o.cap) {
    o.p = nullptr;
    o.cap = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (p) cuda_rt::device_free(p);
      p = o.p;
      cap = o.cap;
      o.p = nullptr;
      o.cap = 0;
    }
    return *this;
  }
};

struct DevLayer {
  DevBuf attn_norm;
  DevBuf wq, wk, wv, wo;
  DevBuf wqkv, w_beta, w_alpha, gdn_out;
  DevBuf ffn_norm;
  DevBuf w_gate, w_up, w_down;
  const float* gdn_conv = nullptr;
  const float* gdn_dt = nullptr;
  const float* gdn_a = nullptr;
  size_t gdn_conv_n = 0;
  size_t gdn_dt_n = 0;
  size_t gdn_a_n = 0;
  LoopedLayerKind kind = LoopedLayerKind::Gdn;

  uint64_t handle() const {
    if (kind == LoopedLayerKind::FullAttention) {
      uint64_t v = 0;
      std::memcpy(&v, &wq.p, sizeof(v));
      return v;
    }
    uint64_t v = 0;
    std::memcpy(&v, &wqkv.p, sizeof(v));
    return v;
  }
};

bool upload_vec(const std::vector<float>& v, DevBuf* out) {
  if (v.empty()) return true;
  if (!out->ensure(v.size() * sizeof(float))) return false;
  return cuda_rt::upload(out->p, v.data(), v.size() * sizeof(float));
}

struct DevSlot {
  DevBuf kv_k;
  DevBuf kv_v;
  DevBuf gdn_hist;
  DevBuf gdn_mem;

  uint64_t handle() const {
    uint64_t v = 0;
    const void* p = kv_k.p ? kv_k.p : gdn_mem.p;
    if (!p) p = gdn_hist.p;
    std::memcpy(&v, &p, sizeof(v));
    return v;
  }
};

class CudaLoopedBackend final : public LoopedBackend {
 public:
  CudaLoopedBackend(const LoopedTransformerConfig& config,
                    const LoopedSlotMap& map, uint32_t hidden,
                    const std::vector<LoopedLayerWeights>& layers,
                    std::string* error)
      : config_(config), map_(map), hidden_(hidden) {
    if (!cuda_rt::device_available()) {
      set_error(error, "looped cuda: no CUDA device available");
      return;
    }
    const uint32_t physical = map_.physicalWeightLayers();
    if (layers.size() != physical) {
      set_error(error, "looped cuda: weight stack size mismatch");
      return;
    }
    dev_layers_.resize(physical);
    for (uint32_t i = 0; i < physical; ++i) {
      DevLayer& dl = dev_layers_[i];
      const LoopedLayerWeights& lw = layers[i];
      dl.kind = lw.shape.kind;
      if (!upload_vec(lw.attn_norm, &dl.attn_norm) ||
          !upload_vec(lw.ffn_norm, &dl.ffn_norm) ||
          !upload_vec(lw.w_gate, &dl.w_gate) ||
          !upload_vec(lw.w_up, &dl.w_up) ||
          !upload_vec(lw.w_down, &dl.w_down)) {
        set_error(error, "looped cuda: weight upload failed");
        return;
      }
      if (lw.shape.kind == LoopedLayerKind::FullAttention) {
        if (!upload_vec(lw.wq, &dl.wq) || !upload_vec(lw.wk, &dl.wk) ||
            !upload_vec(lw.wv, &dl.wv) || !upload_vec(lw.wo, &dl.wo)) {
          set_error(error, "looped cuda: attention weight upload failed");
          return;
        }
      } else {
        if (!upload_vec(lw.wqkv, &dl.wqkv) ||
            !upload_vec(lw.w_beta, &dl.w_beta) ||
            !upload_vec(lw.w_alpha, &dl.w_alpha) ||
            !upload_vec(lw.gdn_out, &dl.gdn_out)) {
          set_error(error, "looped cuda: gdn weight upload failed");
          return;
        }
        dl.gdn_conv = keep_stable_gdn_weights(lw.gdn_conv);
        dl.gdn_dt = keep_stable_gdn_weights(lw.gdn_dt);
        dl.gdn_a = keep_stable_gdn_weights(lw.gdn_a);
        dl.gdn_conv_n = lw.gdn_conv.size();
        dl.gdn_dt_n = lw.gdn_dt.size();
        dl.gdn_a_n = lw.gdn_a.size();
      }
    }

    // Input-write projection: pre-scaled matrix + (1 - alpha) vector so the
    // injection is one GEMM followed by the shared scale_add primitive.
    const uint32_t h = hidden_;
    std::vector<float> proj;
    if (config_.input_write_projection.empty())
      proj = defaultLoopedProjection(h);
    else
      proj = config_.input_write_projection;
    std::vector<float> scaled(proj.size());
    for (size_t i = 0; i < proj.size(); ++i)
      scaled[i] = proj[i] * config_.input_write_alpha;
    hpre_scale_.assign(h, 1.0f - config_.input_write_alpha);
    if (!upload_vec(scaled, &proj_scaled_) ||
        !upload_vec(hpre_scale_, &hpre_scale_dev_)) {
      set_error(error, "looped cuda: projection upload failed");
      return;
    }

    // Per-logical-slot branch kind + physical layer mapping.
    const uint32_t P = map_.prelude;
    const uint32_t M = map_.recurrent;
    const uint32_t R = map_.passes;
    const uint32_t C = map_.coda;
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
    for (uint32_t l = 0; l < C; ++l) {
      const uint32_t st = P + R * M + l;
      logical_kinds_[st] = layers[P + M + l].shape.kind;
      slot_phys_[st] = P + M + l;
    }
    logical_slots_ = layers;
    dev_slots_.resize(map_.logicalStateSlots());
    slot_past_.assign(map_.logicalStateSlots(), 0);
    ready_ = true;
  }

  bool forward(uint32_t tokens, const std::vector<float>& hidden_in,
               std::vector<float>* hidden_out, LoopedTransformerState* state,
               std::string* error) override {
    if (error) error->clear();
    if (!ready_) {
      set_error(error, "looped cuda: backend not initialized");
      return false;
    }
    if (tokens == 0) {
      hidden_out->clear();
      return true;
    }
    if (!state || state->slots.size() != map_.logicalStateSlots()) {
      set_error(error, "looped cuda: invalid state");
      return false;
    }
    const uint32_t T = tokens;
    const uint32_t h = hidden_;
    if (hidden_in.size() < size_t(T) * h) {
      set_error(error, "looped cuda: hidden_in too small");
      return false;
    }
    if (!ensure_scratch(T, error)) return false;
    if (!prepare_slots(T, state, error)) return false;
    if (!cuda_rt::upload(x_.p, hidden_in.data(), size_t(T) * h * sizeof(float))) {
      set_error(error, "looped cuda: hidden_in upload failed");
      return false;
    }

    const uint32_t P = map_.prelude;
    const uint32_t M = map_.recurrent;
    const uint32_t R = map_.passes;
    const uint32_t Cc = map_.coda;
    for (uint32_t l = 0; l < P; ++l) {
      const uint32_t st = map_.preludeState(l);
      if (!run_layer(dev_layers_[map_.preludeWeight(l)], logical_slots_[map_.preludeWeight(l)],
                     dev_slots_[st], st, T, error))
        return false;
    }
    if (!cuda_rt::copy_dev(hpre_.p, x_.p, size_t(T) * h * sizeof(float))) {
      set_error(error, "looped cuda: copy h_pre failed");
      return false;
    }
    for (uint32_t p = 0; p < R; ++p) {
      if (p == 0) {
        if (!cuda_rt::copy_dev(x_.p, hpre_.p, size_t(T) * h * sizeof(float))) {
          set_error(error, "looped cuda: copy pass input failed");
          return false;
        }
      } else {
        if (!cuda_rt::gemm_f32(static_cast<const float*>(x_.p),
                               static_cast<const float*>(proj_scaled_.p),
                               nullptr, static_cast<float*>(tmp_.p),
                               static_cast<int>(T), static_cast<int>(h),
                               static_cast<int>(h))) {
          set_error(error, "looped cuda: projection gemm failed");
          return false;
        }
        if (!cuda_rt::scale_add_f32(static_cast<const float*>(tmp_.p),
                                    static_cast<const float*>(hpre_.p),
                                    static_cast<const float*>(hpre_scale_dev_.p),
                                    static_cast<float*>(x_.p),
                                    static_cast<int64_t>(T),
                                    static_cast<int64_t>(h))) {
          set_error(error, "looped cuda: input write failed");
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

    hidden_out->resize(size_t(T) * h);
    if (!cuda_rt::download(hidden_out->data(), x_.p, size_t(T) * h * sizeof(float))) {
      set_error(error, "looped cuda: hidden_out download failed");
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
  bool ensure_scratch(uint32_t T, std::string* error) {
    const uint32_t h = hidden_;
    size_t max_ffn = 0;
    size_t max_c = 0, max_v = 0, max_hv = 0;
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
    const size_t th = size_t(T) * h;
    const size_t bytes_th = th * sizeof(float);
    const bool ok =
        x_.ensure(bytes_th) && hpre_.ensure(bytes_th) &&
        norm_.ensure(bytes_th) && q_.ensure(bytes_th) &&
        k_.ensure(bytes_th) && v_.ensure(bytes_th) &&
        attn_.ensure(bytes_th) && proj_out_.ensure(bytes_th) &&
        tmp_.ensure(bytes_th) && gdn_proj_.ensure(bytes_th) &&
        qkv_.ensure(size_t(T) * max_c * sizeof(float)) &&
        beta_.ensure(size_t(T) * max_hv * sizeof(float)) &&
        alpha_.ensure(size_t(T) * max_hv * sizeof(float)) &&
        gout_.ensure(size_t(T) * std::max<size_t>(max_v, 1) * sizeof(float)) &&
        gate_.ensure(size_t(T) * max_ffn * sizeof(float)) &&
        up_.ensure(size_t(T) * max_ffn * sizeof(float)) &&
        act_.ensure(size_t(T) * max_ffn * sizeof(float)) &&
        down_.ensure(bytes_th);
    if (!ok) {
      set_error(error, "looped cuda: scratch allocation failed");
      return false;
    }
    return true;
  }

  bool prepare_slots(uint32_t T, LoopedTransformerState* state,
                     std::string* error) {
    const uint32_t h = hidden_;
    for (uint32_t i = 0; i < dev_slots_.size(); ++i) {
      DevSlot& ds = dev_slots_[i];
      LoopedSlotState& hs = state->slots[i];
      const LoopedLayerShape& shape = logical_slots_[slot_phys_[i]].shape;
      if (logical_kinds_[i] == LoopedLayerKind::FullAttention) {
        const uint32_t past = hs.kv_len;
        slot_past_[i] = past;
        const size_t rows = size_t(past) + T;
        const size_t bytes = rows * h * sizeof(float);
        if (!ds.kv_k.ensure(bytes) || !ds.kv_v.ensure(bytes)) {
          set_error(error, "looped cuda: KV slot allocation failed");
          return false;
        }
        if (past != 0) {
          if (hs.kv_k.size() != size_t(past) * h ||
              hs.kv_v.size() != size_t(past) * h) {
            set_error(error, "looped cuda: host KV slot size mismatch");
            return false;
          }
          const size_t pbytes = size_t(past) * h * sizeof(float);
          if (!cuda_rt::upload(ds.kv_k.p, hs.kv_k.data(), pbytes) ||
              !cuda_rt::upload(ds.kv_v.p, hs.kv_v.data(), pbytes)) {
            set_error(error, "looped cuda: KV cache upload failed");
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
        if (!ds.gdn_hist.ensure(hist_n * sizeof(float)) ||
            !ds.gdn_mem.ensure(mem_n * sizeof(float))) {
          set_error(error, "looped cuda: GDN slot allocation failed");
          return false;
        }
        if (hist_n > 0) {
          if (hs.gdn_hist.empty()) {
            if (!cuda_rt::zero_dev(ds.gdn_hist.p, hist_n * sizeof(float))) {
              set_error(error, "looped cuda: GDN history zero failed");
              return false;
            }
          } else {
            if (hs.gdn_hist.size() != hist_n) {
              set_error(error, "looped cuda: host GDN history size mismatch");
              return false;
            }
            if (!cuda_rt::upload(ds.gdn_hist.p, hs.gdn_hist.data(),
                                 hist_n * sizeof(float))) {
              set_error(error, "looped cuda: GDN history upload failed");
              return false;
            }
          }
        }
        if (hs.gdn_mem.empty()) {
          if (!cuda_rt::zero_dev(ds.gdn_mem.p, mem_n * sizeof(float))) {
            set_error(error, "looped cuda: GDN memory zero failed");
            return false;
          }
        } else {
          if (hs.gdn_mem.size() != mem_n) {
            set_error(error, "looped cuda: host GDN memory size mismatch");
            return false;
          }
          if (!cuda_rt::upload(ds.gdn_mem.p, hs.gdn_mem.data(),
                               mem_n * sizeof(float))) {
            set_error(error, "looped cuda: GDN memory upload failed");
            return false;
          }
        }
      }
    }
    return true;
  }

  bool finish_slots(uint32_t T, LoopedTransformerState* state,
                    std::string* error) {
    const uint32_t h = hidden_;
    if (!cuda_rt::sync()) {
      set_error(error, "looped cuda: device synchronize failed");
      return false;
    }
    for (uint32_t i = 0; i < dev_slots_.size(); ++i) {
      DevSlot& ds = dev_slots_[i];
      LoopedSlotState& hs = state->slots[i];
      const LoopedLayerShape& shape = logical_slots_[slot_phys_[i]].shape;
      if (logical_kinds_[i] == LoopedLayerKind::FullAttention) {
        const uint32_t total = slot_past_[i] + T;
        const size_t n = size_t(total) * h;
        hs.kv_len = total;
        hs.kv_k.resize(n);
        hs.kv_v.resize(n);
        if (!cuda_rt::download(hs.kv_k.data(), ds.kv_k.p, n * sizeof(float)) ||
            !cuda_rt::download(hs.kv_v.data(), ds.kv_v.p, n * sizeof(float))) {
          set_error(error, "looped cuda: KV cache download failed");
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
            !cuda_rt::download(hs.gdn_hist.data(), ds.gdn_hist.p,
                               hist_n * sizeof(float))) {
          set_error(error, "looped cuda: GDN history download failed");
          return false;
        }
        if (!cuda_rt::download(hs.gdn_mem.data(), ds.gdn_mem.p,
                               mem_n * sizeof(float))) {
          set_error(error, "looped cuda: GDN memory download failed");
          return false;
        }
      }
    }
    return true;
  }

  bool run_layer(const DevLayer& dl, const LoopedLayerWeights& lw,
                 DevSlot& slot, uint32_t slot_index, uint32_t T,
                 std::string* error) {
    const LoopedLayerShape& s = lw.shape;
    const uint32_t h = s.hidden;
    const int ti = static_cast<int>(T);
    const int hi = static_cast<int>(h);
    float* xp = static_cast<float*>(x_.p);
    float* normp = static_cast<float*>(norm_.p);
    if (!cuda_rt::rmsnorm_f32(xp, static_cast<const float*>(dl.attn_norm.p),
                              normp, ti, hi, s.rms_eps)) {
      set_error(error, "looped cuda: attn rmsnorm failed");
      return false;
    }
    if (s.kind == LoopedLayerKind::FullAttention) {
      const uint32_t heads = s.attn_heads;
      const uint32_t hd = s.attn_head_dim;
      float* qp = static_cast<float*>(q_.p);
      float* kp = static_cast<float*>(k_.p);
      float* vp = static_cast<float*>(v_.p);
      if (!cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.wq.p), nullptr,
                             qp, ti, hi, hi) ||
          !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.wk.p), nullptr,
                             kp, ti, hi, hi) ||
          !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.wv.p), nullptr,
                             vp, ti, hi, hi)) {
        set_error(error, "looped cuda: attention projections failed");
        return false;
      }
      const uint32_t past = slot_past_[slot_index];
      const size_t th = size_t(T) * h;
      const size_t tbytes = th * sizeof(float);
      if (!cuda_rt::copy_dev(static_cast<char*>(slot.kv_k.p) +
                                 size_t(past) * h * sizeof(float),
                             kp, tbytes) ||
          !cuda_rt::copy_dev(static_cast<char*>(slot.kv_v.p) +
                                 size_t(past) * h * sizeof(float),
                             vp, tbytes)) {
        set_error(error, "looped cuda: KV append failed");
        return false;
      }
      float* attnp = static_cast<float*>(attn_.p);
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      if (!cuda::launch_looped_attention_f32(
              qp, static_cast<const float*>(slot.kv_k.p),
              static_cast<const float*>(slot.kv_v.p), attnp, T, heads, hd, past,
              scale)) {
        set_error(error, "looped cuda: attention kernel failed");
        return false;
      }
      if (!cuda_rt::gemm_f32(attnp, static_cast<const float*>(dl.wo.p), nullptr,
                             static_cast<float*>(proj_out_.p), ti, hi, hi) ||
          !cuda_rt::add_f32_inplace(xp, static_cast<const float*>(proj_out_.p),
                                    th)) {
        set_error(error, "looped cuda: attention output projection failed");
        return false;
      }
    } else {
      const uint32_t hk = s.gdn_key_heads;
      const uint32_t hv = s.gdn_value_heads;
      const uint32_t S = s.gdn_head_dim;
      const uint32_t K = s.gdn_kernel;
      const uint32_t value_dim = hv * S;
      const uint32_t C = 2 * hk * S + value_dim;
      float* qkvp = static_cast<float*>(qkv_.p);
      float* betap = static_cast<float*>(beta_.p);
      float* alphap = static_cast<float*>(alpha_.p);
      float* goutp = static_cast<float*>(gout_.p);
      if (!cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.wqkv.p),
                             nullptr, qkvp, ti, hi,
                             static_cast<int>(C)) ||
          !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.w_beta.p),
                             nullptr, betap, ti, hi,
                             static_cast<int>(hv)) ||
          !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.w_alpha.p),
                             nullptr, alphap, ti, hi,
                             static_cast<int>(hv))) {
        set_error(error, "looped cuda: gdn projections failed");
        return false;
      }
      if (!cuda_rt::sync()) {
        set_error(error, "looped cuda: sync before gdn failed");
        return false;
      }
      const nn::GdnDims dims{hk, hv, S, K, s.rms_eps};
      const nn::GdnWeights gw{
          std::span<const float>(dl.gdn_conv, dl.gdn_conv_n),
          std::span<const float>(dl.gdn_dt, dl.gdn_dt_n),
          std::span<const float>(dl.gdn_a, dl.gdn_a_n)};
      const bool has_hist = K > 1;
      if (!nn::cuda::gdn_scan_dev(
              dims, gw, qkvp, betap, alphap, ti,
              has_hist ? static_cast<const float*>(slot.gdn_hist.p) : nullptr,
              has_hist ? static_cast<float*>(slot.gdn_hist.p) : nullptr,
              static_cast<const float*>(slot.gdn_mem.p),
              static_cast<float*>(slot.gdn_mem.p), goutp)) {
        set_error(error, "looped cuda: gdn_scan_dev failed");
        return false;
      }
      if (!cuda_rt::sync()) {
        set_error(error, "looped cuda: sync after gdn failed");
        return false;
      }
      if (!cuda_rt::gemm_f32(goutp, static_cast<const float*>(dl.gdn_out.p),
                             nullptr, static_cast<float*>(gdn_proj_.p), ti,
                             static_cast<int>(value_dim), hi) ||
          !cuda_rt::add_f32_inplace(xp, static_cast<const float*>(gdn_proj_.p),
                                    size_t(T) * h)) {
        set_error(error, "looped cuda: gdn output projection failed");
        return false;
      }
    }

    float* gatep = static_cast<float*>(gate_.p);
    float* upp = static_cast<float*>(up_.p);
    float* actp = static_cast<float*>(act_.p);
    const int fi = static_cast<int>(s.ffn_dim);
    if (!cuda_rt::rmsnorm_f32(xp, static_cast<const float*>(dl.ffn_norm.p),
                              normp, ti, hi, s.rms_eps) ||
        !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.w_gate.p),
                           nullptr, gatep, ti, hi, fi) ||
        !cuda_rt::gemm_f32(normp, static_cast<const float*>(dl.w_up.p), nullptr,
                           upp, ti, hi, fi) ||
        !cuda_rt::swiglu_f32(gatep, upp, actp, size_t(T) * s.ffn_dim) ||
        !cuda_rt::gemm_f32(actp, static_cast<const float*>(dl.w_down.p), nullptr,
                           static_cast<float*>(down_.p), ti, fi, hi) ||
        !cuda_rt::add_f32_inplace(xp, static_cast<const float*>(down_.p),
                                  size_t(T) * h)) {
      set_error(error, "looped cuda: ffn failed");
      return false;
    }
    return true;
  }

  LoopedTransformerConfig config_;
  LoopedSlotMap map_;
  uint32_t hidden_ = 0;
  bool ready_ = false;
  std::vector<LoopedLayerWeights> logical_slots_;
  std::vector<LoopedLayerKind> logical_kinds_;
  std::vector<uint32_t> slot_phys_;
  std::vector<DevLayer> dev_layers_;
  std::vector<DevSlot> dev_slots_;
  std::vector<uint32_t> slot_past_;

  DevBuf proj_scaled_;
  DevBuf hpre_scale_dev_;
  std::vector<float> hpre_scale_;

  DevBuf x_, hpre_, norm_, q_, k_, v_, attn_, proj_out_, tmp_, gdn_proj_;
  DevBuf qkv_, beta_, alpha_, gout_, gate_, up_, act_, down_;
};

}  // namespace

std::unique_ptr<LoopedBackend> create_cuda_looped_backend(
    const LoopedTransformerConfig& config, const LoopedSlotMap& map,
    uint32_t hidden, const std::vector<LoopedLayerWeights>& layers,
    std::string* error) {
  auto backend = std::make_unique<CudaLoopedBackend>(config, map, hidden,
                                                     layers, error);
  // Construction sets `ready_`; forward reports an explicit error otherwise.
  return backend;
}

}  // namespace sonicboom::model::detail
