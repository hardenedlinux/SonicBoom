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

// CUDA host orchestration for the Flow-Matching music DiT: uploads combined
// input projection and per-layer weights once, then runs RMSNorm, cuBLAS FP32
// GEMMs, bidirectional attention and SwiGLU for one velocity evaluation.
// Compiled only with CUDA and excluded from the embedded runtime.

#include "music_dit_engine.h"

#include "music_dit_kernels.h"
#include "qwen3_tts_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model::detail {
namespace {

namespace cuda_rt = sonicboom::qwen3tts::cuda;
namespace dit_cuda = sonicboom::music::dit::cuda;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

struct DevBuf {
  void* p = nullptr;
  size_t cap = 0;
  DevBuf() = default;
  ~DevBuf() {
    if (p) cuda_rt::device_free(p);
  }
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
  bool ensure(size_t bytes) {
    if (bytes == 0) return true;
    if (p && cap >= bytes) return true;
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
  float* f() { return static_cast<float*>(p); }
  const float* f() const { return static_cast<const float*>(p); }
};

bool uploadVec(DevBuf* buf, const std::vector<float>& v) {
  if (v.empty()) return true;
  if (!buf->ensure(v.size() * sizeof(float))) return false;
  return cuda_rt::upload(buf->p, v.data(), v.size() * sizeof(float));
}

struct DevLayer {
  DevBuf norm1, wqkv, wo, norm2, w_gate, w_up, w_down;
};

class CudaMusicDitBackend final : public MusicDitBackend {
 public:
  CudaMusicDitBackend(const MusicDitConfig& config,
                      const MusicDitWeights& weights, std::string* error)
      : cfg_(config) {
    if (!cuda_rt::device_available()) {
      set_error(error, "music dit: CUDA device not available");
      return;
    }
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
    if (!uploadVec(&in_proj_, in_proj) || !uploadVec(&out_norm_, weights.out_norm) ||
        !uploadVec(&out_proj_, weights.out_proj)) {
      set_error(error, std::string("music dit: CUDA weight upload failed: ") +
                           cuda_rt::last_error());
      return;
    }
    dev_layers_.resize(weights.layers.size());
    for (size_t i = 0; i < weights.layers.size(); ++i) {
      const MusicDitLayerWeights& lw = weights.layers[i];
      DevLayer& dl = dev_layers_[i];
      if (!uploadVec(&dl.norm1, lw.norm1) || !uploadVec(&dl.wqkv, lw.wqkv) ||
          !uploadVec(&dl.wo, lw.wo) || !uploadVec(&dl.norm2, lw.norm2) ||
          !uploadVec(&dl.w_gate, lw.w_gate) || !uploadVec(&dl.w_up, lw.w_up) ||
          !uploadVec(&dl.w_down, lw.w_down)) {
        set_error(error, std::string("music dit: CUDA weight upload failed: ") +
                             cuda_rt::last_error());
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
      set_error(error, std::string("music dit: CUDA ") + what + ": " +
                           (cuda_rt::last_error()[0] ? cuda_rt::last_error()
                                                     : dit_cuda::last_error()));
      return false;
    };
    if (!in_cat_.ensure(T * K * sizeof(float)) ||
        !tb_.ensure(D * sizeof(float)) || !h_.ensure(T * D * sizeof(float)) ||
        !hn_.ensure(T * D * sizeof(float)) ||
        !q_.ensure(T * D * sizeof(float)) ||
        !k_.ensure(T * D * sizeof(float)) ||
        !v_.ensure(T * D * sizeof(float)) ||
        !attn_.ensure(T * D * sizeof(float)) ||
        !proj_.ensure(T * D * sizeof(float)) ||
        !gate_.ensure(T * F * sizeof(float)) ||
        !up_.ensure(T * F * sizeof(float)) ||
        !act_.ensure(T * F * sizeof(float)) ||
        !down_.ensure(T * D * sizeof(float)) ||
        !res_.ensure(T * L * sizeof(float))) {
      return fail("scratch allocation");
    }
    std::vector<float> in_cat(T * K);
    for (uint32_t t = 0; t < frames; ++t) {
      float* row = in_cat.data() + size_t(t) * K;
      for (uint32_t i = 0; i < L; ++i)
        row[i] = latent[size_t(t) * L + i];
      for (uint32_t i = 0; i < C; ++i)
        row[L + i] = cond[size_t(t) * C + i];
    }
    if (!cuda_rt::upload(in_cat_.p, in_cat.data(), T * K * sizeof(float)) ||
        !cuda_rt::upload(tb_.p, time_bias.data(), D * sizeof(float))) {
      return fail("input upload");
    }
    const int ti = static_cast<int>(frames);
    const int ki = static_cast<int>(K);
    const int di = static_cast<int>(D);
    const int fi = static_cast<int>(F);
    const int li = static_cast<int>(L);
    if (!cuda_rt::gemm_f32(in_cat_.f(), in_proj_.f(), tb_.f(), h_.f(), ti, ki,
                           di))
      return fail("input projection");
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    for (size_t i = 0; i < dev_layers_.size(); ++i) {
      DevLayer& dl = dev_layers_[i];
      if (!cuda_rt::rmsnorm_f32(h_.f(), dl.norm1.f(), hn_.f(), ti, di,
                                c.rms_eps))
        return fail("norm1");
      if (!cuda_rt::gemm_f32(hn_.f(), dl.wqkv.f(), nullptr, q_.f(), ti, di, di) ||
          !cuda_rt::gemm_f32(hn_.f(), dl.wqkv.f() + size_t(D) * D, nullptr,
                             k_.f(), ti, di, di) ||
          !cuda_rt::gemm_f32(hn_.f(), dl.wqkv.f() + size_t(2) * D * D, nullptr,
                             v_.f(), ti, di, di))
        return fail("qkv projection");
      if (!dit_cuda::attention_bidir_f32(q_.f(), k_.f(), v_.f(), attn_.f(), ti,
                                         static_cast<int>(c.num_heads),
                                         static_cast<int>(c.head_dim), scale))
        return fail("bidirectional attention");
      if (!cuda_rt::gemm_f32(attn_.f(), dl.wo.f(), nullptr, proj_.f(), ti, di,
                             di) ||
          !cuda_rt::add_f32_inplace(h_.f(), proj_.f(), T * D))
        return fail("attention projection");
      if (!cuda_rt::rmsnorm_f32(h_.f(), dl.norm2.f(), hn_.f(), ti, di,
                                c.rms_eps))
        return fail("norm2");
      if (!cuda_rt::gemm_f32(hn_.f(), dl.w_gate.f(), nullptr, gate_.f(), ti, di,
                             fi) ||
          !cuda_rt::gemm_f32(hn_.f(), dl.w_up.f(), nullptr, up_.f(), ti, di,
                             fi) ||
          !cuda_rt::swiglu_f32(gate_.f(), up_.f(), act_.f(), T * F) ||
          !cuda_rt::gemm_f32(act_.f(), dl.w_down.f(), nullptr, down_.f(), ti,
                             fi, di) ||
          !cuda_rt::add_f32_inplace(h_.f(), down_.f(), T * D))
        return fail("ffn");
    }
    if (!cuda_rt::rmsnorm_f32(h_.f(), out_norm_.f(), hn_.f(), ti, di,
                              c.rms_eps) ||
        !cuda_rt::gemm_f32(hn_.f(), out_proj_.f(), nullptr, res_.f(), ti, di,
                           li) ||
        !cuda_rt::sync())
      return fail("output projection");
    out->resize(T * L);
    if (!cuda_rt::download(out->data(), res_.f(), T * L * sizeof(float)))
      return fail("output download");
    return true;
  }

 private:
  MusicDitConfig cfg_;
  DevBuf in_proj_, out_norm_, out_proj_;
  std::vector<DevLayer> dev_layers_;
  DevBuf in_cat_, tb_, h_, hn_, q_, k_, v_, attn_, proj_;
  DevBuf gate_, up_, act_, down_, res_;
  bool ok_ = false;
};

}  // namespace

std::unique_ptr<MusicDitBackend> create_cuda_music_dit_backend(
    const MusicDitConfig& config, const MusicDitWeights& weights,
    std::string* error) {
  auto b = std::make_unique<CudaMusicDitBackend>(config, weights, error);
  if (!b->okay()) return nullptr;
  return b;
}

}  // namespace sonicboom::model::detail
