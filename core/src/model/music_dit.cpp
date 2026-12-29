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

// Flow-Matching music DiT: CPU reference forward, deterministic noise,
// Euler / midpoint ODE sampling with classifier-free guidance and sliding
// window overlap conditioning, plus synthetic weights. Device backends are
// selected per call through music_dit_engine.h.

#include "sonicboom/model/music_dit.h"

#include "music_dit_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::model {
namespace {

constexpr uint64_t kMaxSynth = 1ull << 53;

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  float uniform() {
    return static_cast<float>(next() >> 11) / static_cast<float>(kMaxSynth);
  }
  float normal() {
    const float u1 = std::max(1e-7f, uniform());
    const float u2 = uniform();
    return std::sqrt(-2.0f * std::log(u1)) *
           std::cos(6.2831853071795864769f * u2);
  }
};

float silu(float v) { return v / (1.0f + std::exp(-v)); }

std::expected<void, std::string> check_size(const char* name, size_t got,
                                            size_t want) {
  if (got == want) return {};
  return std::unexpected(std::string("music dit: ") + name + " has " +
                         std::to_string(got) + " elements, expected " +
                         std::to_string(want));
}

void fill_synth(std::vector<float>* out, size_t n, uint32_t fan_in,
                SplitMix64* rng, float gain = 1.0f) {
  out->resize(n);
  const float scale =
      fan_in ? gain / std::sqrt(static_cast<float>(fan_in)) : gain;
  for (float& v : *out) v = rng->normal() * scale;
}

// Row-major y[t, n] = sum_k x[t, k] * w[n, k].
void linear_rows(const float* x, uint32_t rows, uint32_t k, const float* w,
                 uint32_t n, float* y) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * k;
    float* yr = y + static_cast<size_t>(r) * n;
    for (uint32_t o = 0; o < n; ++o) {
      const float* wo = w + static_cast<size_t>(o) * k;
      float acc = 0.0f;
      for (uint32_t i = 0; i < k; ++i) acc += xr[i] * wo[i];
      yr[o] = acc;
    }
  }
}

void rmsnorm_rows(const float* x, uint32_t rows, uint32_t dim, const float* w,
                  float eps, float* y) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += double(xr[i]) * xr[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv * w[i];
  }
}

void attention_bidir(const float* q, const float* k, const float* v, uint32_t t,
                     uint32_t heads, uint32_t hd, float scale, float* out) {
  std::vector<float> scores(t);
  const size_t stride = static_cast<size_t>(heads) * hd;
  for (uint32_t ti = 0; ti < t; ++ti) {
    for (uint32_t h = 0; h < heads; ++h) {
      const float* qr = q + ti * stride + static_cast<size_t>(h) * hd;
      float mx = -1.0e30f;
      for (uint32_t j = 0; j < t; ++j) {
        const float* kr = k + j * stride + static_cast<size_t>(h) * hd;
        float dot = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) dot += qr[d] * kr[d];
        dot *= scale;
        scores[j] = dot;
        if (dot > mx) mx = dot;
      }
      double sum = 0.0;
      for (uint32_t j = 0; j < t; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        sum += scores[j];
      }
      const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
      float* orow = out + ti * stride + static_cast<size_t>(h) * hd;
      for (uint32_t d = 0; d < hd; ++d) orow[d] = 0.0f;
      for (uint32_t j = 0; j < t; ++j) {
        const float p = scores[j] * inv;
        const float* vr = v + j * stride + static_cast<size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) orow[d] += p * vr[d];
      }
    }
  }
}

}  // namespace

std::expected<void, std::string> validateMusicDitConfig(
    const MusicDitConfig& config) {
  if (config.latent_channels == 0)
    return std::unexpected("music dit: latent_channels must be non-zero");
  if (config.hidden_size == 0 || config.num_layers == 0 ||
      config.num_heads == 0 || config.head_dim == 0 ||
      config.ffn_dim == 0 || config.cond_dim == 0 ||
      config.time_dim == 0)
    return std::unexpected("music dit: all dimensions must be non-zero");
  if (config.hidden_size != config.num_heads * config.head_dim)
    return std::unexpected("music dit: hidden_size must equal num_heads * "
                           "head_dim");
  if (config.head_dim > 256)
    return std::unexpected("music dit: head_dim must be <= 256");
  if (config.time_dim % 2 != 0)
    return std::unexpected("music dit: time_dim must be even");
  if (config.max_window_frames == 0)
    return std::unexpected("music dit: max_window_frames must be non-zero");
  if (!(config.rms_eps > 0.0f) || !std::isfinite(config.rms_eps))
    return std::unexpected("music dit: rms_eps must be finite and > 0");
  return {};
}

std::expected<void, std::string> validateMusicDitWeights(
    const MusicDitConfig& config, const MusicDitWeights& w) {
  if (auto ok = validateMusicDitConfig(config); !ok)
    return ok;
  const size_t L = config.latent_channels;
  const size_t D = config.hidden_size;
  const size_t F = config.ffn_dim;
  const size_t C = config.cond_dim;
  const size_t T = config.time_dim;
  if (auto ok = check_size("x_proj", w.x_proj.size(), D * L); !ok) return ok;
  if (auto ok = check_size("cond_proj", w.cond_proj.size(), D * C); !ok)
    return ok;
  if (auto ok = check_size("time_w1", w.time_w1.size(), D * T); !ok)
    return ok;
  if (auto ok = check_size("time_w2", w.time_w2.size(), D * D); !ok)
    return ok;
  if (auto ok = check_size("out_norm", w.out_norm.size(), D); !ok) return ok;
  if (auto ok = check_size("out_proj", w.out_proj.size(), L * D); !ok)
    return ok;
  if (w.layers.size() != config.num_layers)
    return std::unexpected("music dit: layer count mismatch");
  for (size_t i = 0; i < w.layers.size(); ++i) {
    const MusicDitLayerWeights& l = w.layers[i];
    const std::string p = "layers[" + std::to_string(i) + "].";
    if (auto ok = check_size((p + "norm1").c_str(), l.norm1.size(), D); !ok)
      return ok;
    if (auto ok = check_size((p + "wqkv").c_str(), l.wqkv.size(), 3 * D * D);
        !ok)
      return ok;
    if (auto ok = check_size((p + "wo").c_str(), l.wo.size(), D * D); !ok)
      return ok;
    if (auto ok = check_size((p + "norm2").c_str(), l.norm2.size(), D); !ok)
      return ok;
    if (auto ok = check_size((p + "w_gate").c_str(), l.w_gate.size(), F * D);
        !ok)
      return ok;
    if (auto ok = check_size((p + "w_up").c_str(), l.w_up.size(), F * D); !ok)
      return ok;
    if (auto ok = check_size((p + "w_down").c_str(), l.w_down.size(), D * F);
        !ok)
      return ok;
  }
  return {};
}

std::expected<MusicDitWeights, std::string> makeSyntheticMusicDitWeights(
    const MusicDitConfig& config, uint64_t seed) {
  if (auto ok = validateMusicDitConfig(config); !ok)
    return std::unexpected(ok.error());
  SplitMix64 rng(seed ^ 0x6d75736963446954ull);
  const uint32_t L = config.latent_channels;
  const uint32_t D = config.hidden_size;
  const uint32_t F = config.ffn_dim;
  const uint32_t C = config.cond_dim;
  const uint32_t T = config.time_dim;
  MusicDitWeights w;
  fill_synth(&w.x_proj, size_t(D) * L, L, &rng, 0.5f);
  fill_synth(&w.cond_proj, size_t(D) * C, C, &rng, 0.5f);
  fill_synth(&w.time_w1, size_t(D) * T, T, &rng, 0.5f);
  fill_synth(&w.time_w2, size_t(D) * D, D, &rng, 0.25f);
  w.out_norm.assign(D, 1.0f);
  fill_synth(&w.out_proj, size_t(L) * D, D, &rng, 0.5f);
  w.layers.resize(config.num_layers);
  for (MusicDitLayerWeights& l : w.layers) {
    l.norm1.assign(D, 1.0f);
    fill_synth(&l.wqkv, size_t(3) * D * D, D, &rng, 0.5f);
    fill_synth(&l.wo, size_t(D) * D, D, &rng, 0.25f);
    l.norm2.assign(D, 1.0f);
    fill_synth(&l.w_gate, size_t(F) * D, D, &rng, 0.5f);
    fill_synth(&l.w_up, size_t(F) * D, D, &rng, 0.5f);
    fill_synth(&l.w_down, size_t(D) * F, F, &rng, 0.25f);
  }
  return w;
}

std::vector<float> makeMusicNoise(uint32_t frames, uint32_t channels,
                                  uint64_t seed) {
  SplitMix64 rng(seed ^ 0x6e6f6973654d7573ull);
  std::vector<float> out(static_cast<size_t>(frames) * channels);
  for (float& v : out) {
    float value = rng.normal();
    if (!std::isfinite(value)) value = 0.0f;
    v = std::clamp(value, -4.0f, 4.0f);
  }
  return out;
}

struct MusicDit::Impl {
  MusicDitConfig config;
  MusicDitWeights weights;
  std::unique_ptr<detail::MusicDitBackend> cuda_backend;
  std::unique_ptr<detail::MusicDitBackend> vulkan_backend;

  void time_bias(float t, std::vector<float>* out) const {
    const uint32_t T = config.time_dim;
    const uint32_t D = config.hidden_size;
    const uint32_t half = T / 2;
    std::vector<float> emb(T, 0.0f);
    for (uint32_t i = 0; i < half; ++i) {
      const double denom = half > 1 ? double(half - 1) : 1.0;
      const double freq =
          std::exp(-std::log(10000.0) * double(i) / denom);
      const double angle = double(t) * freq;
      emb[i] = static_cast<float>(std::sin(angle));
      emb[half + i] = static_cast<float>(std::cos(angle));
    }
    std::vector<float> h1(D);
    for (uint32_t o = 0; o < D; ++o) {
      const float* row = weights.time_w1.data() + size_t(o) * T;
      float acc = 0.0f;
      for (uint32_t i = 0; i < T; ++i) acc += row[i] * emb[i];
      h1[o] = silu(acc);
    }
    out->assign(D, 0.0f);
    for (uint32_t o = 0; o < D; ++o) {
      const float* row = weights.time_w2.data() + size_t(o) * D;
      float acc = 0.0f;
      for (uint32_t i = 0; i < D; ++i) acc += row[i] * h1[i];
      (*out)[o] = acc;
    }
  }

  bool velocity_cpu(const std::vector<float>& latent,
                    const std::vector<float>& cond,
                    const std::vector<float>& tb, uint32_t frames,
                    std::vector<float>* out, std::string* error) const {
    const MusicDitConfig& c = config;
    const uint32_t L = c.latent_channels;
    const uint32_t D = c.hidden_size;
    const uint32_t F = c.ffn_dim;
    const uint32_t C = c.cond_dim;
    const uint32_t NL = c.num_heads;
    const uint32_t hd = c.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> h(size_t(frames) * D);
    for (uint32_t t = 0; t < frames; ++t) {
      const float* lr = latent.data() + size_t(t) * L;
      const float* cr = cond.data() + size_t(t) * C;
      float* hr = h.data() + size_t(t) * D;
      for (uint32_t o = 0; o < D; ++o) {
        float acc = tb[o];
        const float* xo = weights.x_proj.data() + size_t(o) * L;
        for (uint32_t i = 0; i < L; ++i) acc += lr[i] * xo[i];
        const float* co = weights.cond_proj.data() + size_t(o) * C;
        for (uint32_t i = 0; i < C; ++i) acc += cr[i] * co[i];
        hr[o] = acc;
      }
    }
    std::vector<float> hn(size_t(frames) * D);
    std::vector<float> q(size_t(frames) * D);
    std::vector<float> k(size_t(frames) * D);
    std::vector<float> v(size_t(frames) * D);
    std::vector<float> attn(size_t(frames) * D);
    std::vector<float> proj(size_t(frames) * D);
    std::vector<float> gate(size_t(frames) * F);
    std::vector<float> up(size_t(frames) * F);
    std::vector<float> act(size_t(frames) * F);
    std::vector<float> down(size_t(frames) * D);
    for (const MusicDitLayerWeights& l : weights.layers) {
      rmsnorm_rows(h.data(), frames, D, l.norm1.data(), c.rms_eps,
                   hn.data());
      linear_rows(hn.data(), frames, D, l.wqkv.data(), D, q.data());
      linear_rows(hn.data(), frames, D, l.wqkv.data() + size_t(D) * D, D,
                  k.data());
      linear_rows(hn.data(), frames, D, l.wqkv.data() + size_t(2) * D * D, D,
                  v.data());
      attention_bidir(q.data(), k.data(), v.data(), frames, NL, hd, scale,
                      attn.data());
      linear_rows(attn.data(), frames, D, l.wo.data(), D, proj.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];
      rmsnorm_rows(h.data(), frames, D, l.norm2.data(), c.rms_eps,
                   hn.data());
      linear_rows(hn.data(), frames, D, l.w_gate.data(), F, gate.data());
      linear_rows(hn.data(), frames, D, l.w_up.data(), F, up.data());
      for (size_t i = 0; i < gate.size(); ++i)
        act[i] = silu(gate[i]) * up[i];
      linear_rows(act.data(), frames, F, l.w_down.data(), D, down.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += down[i];
    }
    rmsnorm_rows(h.data(), frames, D, weights.out_norm.data(), c.rms_eps,
                 hn.data());
    out->resize(size_t(frames) * L);
    linear_rows(hn.data(), frames, D, weights.out_proj.data(), L, out->data());
    (void)error;
    return true;
  }

  bool velocity(const std::vector<float>& latent,
                const std::vector<float>& cond, uint32_t frames, float t,
                MusicAudioBackend backend, std::vector<float>* out,
                std::string* error) {
    const MusicDitConfig& c = config;
    if (frames == 0 || frames > c.max_window_frames) {
      if (error)
        *error = "music dit: frame count out of range (1.." +
                 std::to_string(c.max_window_frames) + ")";
      return false;
    }
    if (latent.size() != size_t(frames) * c.latent_channels) {
      if (error) *error = "music dit: latent size does not match frames";
      return false;
    }
    if (cond.size() != size_t(frames) * c.cond_dim) {
      if (error) *error = "music dit: cond size does not match frames";
      return false;
    }
    if (!std::isfinite(t)) {
      if (error) *error = "music dit: flow time must be finite";
      return false;
    }
    std::vector<float> tb;
    time_bias(t, &tb);
    if (backend == MusicAudioBackend::Cpu)
      return velocity_cpu(latent, cond, tb, frames, out, error);
    if (backend == MusicAudioBackend::Cuda) {
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
      if (!cuda_backend) {
        cuda_backend =
            detail::create_cuda_music_dit_backend(config, weights, error);
        if (!cuda_backend) return false;
      }
      return cuda_backend->velocity(latent, cond, tb, frames, out, error);
#else
      if (error) *error = "music dit: built without CUDA support";
      return false;
#endif
    }
    if (backend == MusicAudioBackend::Vulkan) {
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
      if (!vulkan_backend) {
        vulkan_backend =
            detail::create_vulkan_music_dit_backend(config, weights, error);
        if (!vulkan_backend) return false;
      }
      return vulkan_backend->velocity(latent, cond, tb, frames, out, error);
#else
      if (error) *error = "music dit: built without Vulkan support";
      return false;
#endif
    }
    if (error) *error = "music dit: unknown backend";
    return false;
  }

  bool velocity_guided(const std::vector<float>& x, const std::vector<float>& c,
                       const std::vector<float>& cu, uint32_t frames, float t,
                       float cfg, bool use_cfg, MusicAudioBackend backend,
                       std::vector<float>* out, std::string* error) {
    if (!velocity(x, c, frames, t, backend, out, error)) return false;
    if (!use_cfg) return true;
    std::vector<float> vu;
    if (!velocity(x, cu, frames, t, backend, &vu, error)) return false;
    for (size_t i = 0; i < out->size(); ++i)
      (*out)[i] = vu[i] + cfg * ((*out)[i] - vu[i]);
    return true;
  }
};

MusicDit::MusicDit(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MusicDit::~MusicDit() = default;

std::expected<std::unique_ptr<MusicDit>, std::string> MusicDit::create(
    MusicDitConfig config, MusicDitWeights weights) {
  if (auto ok = validateMusicDitWeights(config, weights); !ok)
    return std::unexpected(ok.error());
  auto impl = std::make_unique<Impl>();
  impl->config = std::move(config);
  impl->weights = std::move(weights);
  return std::unique_ptr<MusicDit>(new MusicDit(std::move(impl)));
}

const MusicDitConfig& MusicDit::config() const { return impl_->config; }
const MusicDitWeights& MusicDit::weights() const { return impl_->weights; }

bool MusicDit::velocity(const std::vector<float>& latent,
                        const std::vector<float>& cond, uint32_t frames,
                        float t, MusicAudioBackend backend,
                        std::vector<float>* out, std::string* error) {
  return impl_->velocity(latent, cond, frames, t, backend, out, error);
}

bool MusicDit::sample(const std::vector<float>& noise,
                      const std::vector<float>& cond, uint32_t frames,
                      uint32_t overlap_frames,
                      const std::vector<float>& overlap_latent, uint32_t steps,
                      MusicOdeSolver solver, float cfg_strength,
                      const std::vector<float>& uncond_cond,
                      MusicAudioBackend backend, std::vector<float>* out,
                      std::string* error) {
  const MusicDitConfig& c = impl_->config;
  auto fail = [&](const std::string& msg) {
    if (error) *error = msg;
    return false;
  };
  if (frames == 0 || frames > c.max_window_frames)
    return fail("music dit: sample frames out of range (1.." +
                std::to_string(c.max_window_frames) + ")");
  if (noise.size() != size_t(frames) * c.latent_channels)
    return fail("music dit: noise size does not match frames");
  if (cond.size() != size_t(frames) * c.cond_dim)
    return fail("music dit: cond size does not match frames");
  if (steps < 1 || steps > 256)
    return fail("music dit: steps must be in [1, 256]");
  if (solver != MusicOdeSolver::Euler && solver != MusicOdeSolver::Midpoint)
    return fail("music dit: unknown ODE solver");
  if (!std::isfinite(cfg_strength) || cfg_strength < 0.0f)
    return fail("music dit: cfg_strength must be finite and >= 0");
  if (overlap_frames > frames)
    return fail("music dit: overlap_frames exceeds frames");
  const bool pin_overlap =
      overlap_frames > 0 && !overlap_latent.empty();
  if (overlap_frames > 0 && !overlap_latent.empty() &&
      overlap_latent.size() != size_t(overlap_frames) * c.latent_channels)
    return fail("music dit: overlap_latent size does not match frames");
  const bool use_cfg = std::fabs(cfg_strength - 1.0f) > 1e-6f;
  std::vector<float> uncond;
  if (use_cfg) {
    if (uncond_cond.empty()) {
      uncond.assign(size_t(frames) * c.cond_dim, 0.0f);
    } else if (uncond_cond.size() == size_t(frames) * c.cond_dim) {
      uncond = uncond_cond;
    } else {
      return fail("music dit: uncond cond size does not match frames");
    }
  }
  const size_t row_lat = size_t(c.latent_channels);
  auto pin = [&](std::vector<float>* x) {
    if (!pin_overlap) return;
    for (uint32_t r = 0; r < overlap_frames; ++r) {
      std::copy_n(overlap_latent.data() + size_t(r) * row_lat, row_lat,
                  x->data() + size_t(r) * row_lat);
    }
  };
  std::vector<float> x = noise;
  pin(&x);
  const float dt = -1.0f / static_cast<float>(steps);
  float t = 1.0f;
  std::vector<float> k1;
  std::vector<float> x_mid;
  std::vector<float> k2;
  for (uint32_t i = 0; i < steps; ++i) {
    if (!impl_->velocity_guided(x, cond, uncond, frames, t, cfg_strength,
                                use_cfg, backend, &k1, error))
      return false;
    if (solver == MusicOdeSolver::Euler) {
      for (size_t j = 0; j < x.size(); ++j) x[j] += dt * k1[j];
    } else {
      x_mid.resize(x.size());
      for (size_t j = 0; j < x.size(); ++j) x_mid[j] = x[j] + 0.5f * dt * k1[j];
      pin(&x_mid);
      const float tm = t + 0.5f * dt;
      if (!impl_->velocity_guided(x_mid, cond, uncond, frames, tm, cfg_strength,
                                  use_cfg, backend, &k2, error))
        return false;
      for (size_t j = 0; j < x.size(); ++j) x[j] += dt * k2[j];
    }
    pin(&x);
    t += dt;
  }
  *out = std::move(x);
  return true;
}

}  // namespace sonicboom::model
