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

// Portable Vulkan backend for the Flow-Matching music DiT. Uses the shared
// TtsOps FP32 GEMM / RMSNorm / SwiGLU / elementwise primitives plus the
// embedded music_attn_bidir_f32 compute shader. No Vulkan headers leak outside
// core/src/vulkan.

#include "../model/music_dit_engine.h"

#include "vk_context.h"
#include "vk_tts_ops.h"

#include <sonicboom/model/music_dit.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::vulkan {
namespace {

using sonicboom::model::MusicDitConfig;
using sonicboom::model::MusicDitLayerWeights;
using sonicboom::model::MusicDitWeights;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

bool upload_vec(TtsOps* ops, TtsBuf* b, const std::vector<float>& v) {
  if (v.empty()) return true;
  if (!b->reset(v.size() * sizeof(float))) return false;
  return ops->upload(b->buf(), v.data(), v.size() * sizeof(float));
}

class VulkanMusicDitBackend final : public model::detail::MusicDitBackend {
 public:
  VulkanMusicDitBackend(const MusicDitConfig& config,
                        const MusicDitWeights& weights, std::string* error)
      : cfg_(config) {
    if (!ops_.initialized()) {
      set_error(error, "music dit: Vulkan context unavailable" +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      return;
    }
    for (TtsBuf* b : all_buffers()) b->bind(&ops_);
    const uint32_t L = cfg_.latent_channels;
    const uint32_t C = cfg_.cond_dim;
    const uint32_t D = cfg_.hidden_size;
    std::vector<float> in_proj(size_t(D) * (L + C));
    for (uint32_t o = 0; o < D; ++o) {
      float* row = in_proj.data() + size_t(o) * (L + C);
      for (uint32_t i = 0; i < L; ++i)
        row[i] = weights.x_proj[size_t(o) * L + i];
      for (uint32_t i = 0; i < C; ++i)
        row[L + i] = weights.cond_proj[size_t(o) * C + i];
    }
    if (!upload_vec(&ops_, &in_proj_, in_proj) ||
        !upload_vec(&ops_, &out_norm_, weights.out_norm) ||
        !upload_vec(&ops_, &out_proj_, weights.out_proj)) {
      set_error(error, "music dit: Vulkan weight upload failed" +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      return;
    }
    dev_layers_.resize(weights.layers.size());
    for (size_t i = 0; i < weights.layers.size(); ++i) {
      const MusicDitLayerWeights& lw = weights.layers[i];
      DevLayer& dl = dev_layers_[i];
      for (TtsBuf* b : dl.all()) b->bind(&ops_);
      if (!upload_vec(&ops_, &dl.norm1, lw.norm1) ||
          !upload_vec(&ops_, &dl.wqkv, lw.wqkv) ||
          !upload_vec(&ops_, &dl.wo, lw.wo) ||
          !upload_vec(&ops_, &dl.norm2, lw.norm2) ||
          !upload_vec(&ops_, &dl.w_gate, lw.w_gate) ||
          !upload_vec(&ops_, &dl.w_up, lw.w_up) ||
          !upload_vec(&ops_, &dl.w_down, lw.w_down)) {
        set_error(error, "music dit: Vulkan weight upload failed" +
                             (ops_.error().empty() ? std::string()
                                                   : ": " + ops_.error()));
        return;
      }
    }
    ok_ = true;
  }

  bool okay() const { return ok_; }

  bool velocity(const std::vector<float>& latent,
                const std::vector<float>& cond,
                const std::vector<float>& time_bias, uint32_t frames,
                std::vector<float>* out, std::string* error) override {
    const MusicDitConfig& c = cfg_;
    const uint32_t L = c.latent_channels;
    const uint32_t C = c.cond_dim;
    const uint32_t D = c.hidden_size;
    const uint32_t F = c.ffn_dim;
    const uint32_t K = L + C;
    const size_t T = frames;
    auto fail = [&](const char* what) {
      set_error(error, std::string("music dit: Vulkan ") + what +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      return false;
    };
    const size_t td = T * D;
    const size_t tf = T * F;
    const size_t t_heads = T * c.num_heads * T;
    if (!in_cat_.reset(T * K * sizeof(float)) ||
        !tb_.reset(D * sizeof(float)) || !h_.reset(td * sizeof(float)) ||
        !hn_.reset(td * sizeof(float)) || !q_.reset(td * sizeof(float)) ||
        !k_.reset(td * sizeof(float)) || !v_.reset(td * sizeof(float)) ||
        !attn_.reset(td * sizeof(float)) || !proj_.reset(td * sizeof(float)) ||
        !gate_.reset(tf * sizeof(float)) || !up_.reset(tf * sizeof(float)) ||
        !act_.reset(tf * sizeof(float)) || !down_.reset(td * sizeof(float)) ||
        !res_.reset(T * L * sizeof(float)) ||
        !scores_.reset(t_heads * sizeof(float))) {
      return fail("scratch allocation failed");
    }
    std::vector<float> in_cat(T * K);
    for (uint32_t t = 0; t < frames; ++t) {
      float* row = in_cat.data() + size_t(t) * K;
      for (uint32_t i = 0; i < L; ++i)
        row[i] = latent[size_t(t) * L + i];
      for (uint32_t i = 0; i < C; ++i)
        row[L + i] = cond[size_t(t) * C + i];
    }
    if (!ops_.upload(in_cat_.buf(), in_cat.data(), T * K * sizeof(float)) ||
        !ops_.upload(tb_.buf(), time_bias.data(), D * sizeof(float)))
      return fail("input upload failed");
    const uint32_t tframes = static_cast<uint32_t>(frames);
    if (!ops_.gemm_f32(in_cat_.buf(), 0, in_proj_.buf(), 0, tb_.buf(), 0,
                       h_.buf(), 0, tframes, D, K))
      return fail("input projection failed");
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    for (size_t i = 0; i < dev_layers_.size(); ++i) {
      DevLayer& dl = dev_layers_[i];
      if (!ops_.rmsnorm_f32(h_.buf(), dl.norm1.buf(), hn_.buf(), tframes, D,
                            c.rms_eps))
        return fail("norm1 failed");
      if (!ops_.gemm_f32(hn_.buf(), 0, dl.wqkv.buf(), 0, nullptr, 0, q_.buf(),
                         0, tframes, D, D) ||
          !ops_.gemm_f32(hn_.buf(), 0, dl.wqkv.buf(),
                         static_cast<uint32_t>(size_t(D) * D), nullptr, 0,
                         k_.buf(), 0, tframes, D, D) ||
          !ops_.gemm_f32(hn_.buf(), 0, dl.wqkv.buf(),
                         static_cast<uint32_t>(size_t(2) * D * D), nullptr, 0,
                         v_.buf(), 0, tframes, D, D))
        return fail("qkv projection failed");
      if (!ops_.music_attn_bidir_f32(q_.buf(), k_.buf(), v_.buf(),
                                     attn_.buf(), scores_.buf(), tframes,
                                     c.num_heads, c.head_dim, scale))
        return fail("bidirectional attention failed");
      if (!ops_.gemm_f32(attn_.buf(), 0, dl.wo.buf(), 0, nullptr, 0,
                         proj_.buf(), 0, tframes, D, D) ||
          !ops_.add_f32_inplace(h_.buf(), proj_.buf(),
                                static_cast<uint32_t>(td)))
        return fail("attention projection failed");
      if (!ops_.rmsnorm_f32(h_.buf(), dl.norm2.buf(), hn_.buf(), tframes, D,
                            c.rms_eps))
        return fail("norm2 failed");
      if (!ops_.gemm_f32(hn_.buf(), 0, dl.w_gate.buf(), 0, nullptr, 0,
                         gate_.buf(), 0, tframes, F, D) ||
          !ops_.gemm_f32(hn_.buf(), 0, dl.w_up.buf(), 0, nullptr, 0, up_.buf(),
                         0, tframes, F, D) ||
          !ops_.swiglu_f32(gate_.buf(), up_.buf(), act_.buf(),
                           static_cast<uint32_t>(tf)) ||
          !ops_.gemm_f32(act_.buf(), 0, dl.w_down.buf(), 0, nullptr, 0,
                         down_.buf(), 0, tframes, D, F) ||
          !ops_.add_f32_inplace(h_.buf(), down_.buf(),
                                static_cast<uint32_t>(td)))
        return fail("ffn failed");
    }
    if (!ops_.rmsnorm_f32(h_.buf(), out_norm_.buf(), hn_.buf(), tframes, D,
                          c.rms_eps) ||
        !ops_.gemm_f32(hn_.buf(), 0, out_proj_.buf(), 0, nullptr, 0,
                       res_.buf(), 0, tframes, L, D) ||
        !ops_.flush())
      return fail("output projection failed");
    out->resize(T * L);
    if (!ops_.download(res_.buf(), out->data(), T * L * sizeof(float)))
      return fail("output download failed");
    return true;
  }

 private:
  struct DevLayer {
    TtsBuf norm1, wqkv, wo, norm2, w_gate, w_up, w_down;
    std::array<TtsBuf*, 7> all() {
      return {&norm1, &wqkv, &wo, &norm2, &w_gate, &w_up, &w_down};
    }
  };

  std::array<TtsBuf*, 18> all_buffers() {
    return {&in_proj_, &out_norm_, &out_proj_, &in_cat_, &tb_,
            &h_,       &hn_,       &q_,         &k_,      &v_,
            &attn_,    &proj_,     &gate_,      &up_,     &act_,
            &down_,    &res_,      &scores_};
  }

  MusicDitConfig cfg_;
  TtsOps ops_;
  TtsBuf in_proj_, out_norm_, out_proj_;
  std::vector<DevLayer> dev_layers_;
  TtsBuf in_cat_, tb_, h_, hn_, q_, k_, v_, attn_, proj_;
  TtsBuf gate_, up_, act_, down_, res_, scores_;
  bool ok_ = false;
};

}  // namespace

std::unique_ptr<model::detail::MusicDitBackend>
create_vulkan_music_dit_backend_impl(const MusicDitConfig& config,
                                     const MusicDitWeights& weights,
                                     std::string* error) {
  auto b = std::make_unique<VulkanMusicDitBackend>(config, weights, error);
  if (!b->okay()) return nullptr;
  return b;
}

}  // namespace sonicboom::vulkan

namespace sonicboom::model::detail {

std::unique_ptr<MusicDitBackend> create_vulkan_music_dit_backend(
    const MusicDitConfig& config, const MusicDitWeights& weights,
    std::string* error) {
  return sonicboom::vulkan::create_vulkan_music_dit_backend_impl(
      config, weights, error);
}

}  // namespace sonicboom::model::detail
