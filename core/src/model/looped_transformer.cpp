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

// Looped Transformer runtime: validation, slot mapping, synthetic weights and
// the CPU reference forward. CUDA and Vulkan backends implement LoopedBackend
// (looped_engine.h) and are lazily created on first use.

#include "sonicboom/model/looped_transformer.h"

#include "looped_engine.h"

#include "sonicboom/nn/gdn.h"
#include "sonicboom/nn/norm.h"
#include "sonicboom/quant/quantized_matmul.h"

#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
#include "../planner/vulkan_backend.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::model {

namespace {

constexpr uint32_t kMaxPasses = 3;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

bool is_finite(float v) { return std::isfinite(v); }

bool expect_size(const std::vector<float>& v, size_t want,
                 const char* what, std::string* error) {
  if (v.size() == want) return true;
  set_error(error, std::string("looped layer weight '") + what +
                       "' has " + std::to_string(v.size()) +
                       " floats, expected " + std::to_string(want));
  return false;
}

bool validate_layer_weights(uint32_t hidden, const LoopedLayerWeights& lw,
                            std::string* error) {
  const LoopedLayerShape& s = lw.shape;
  if (s.hidden != hidden) {
    set_error(error, "looped layer hidden dimension " +
                         std::to_string(s.hidden) + " does not match model " +
                         std::to_string(hidden));
    return false;
  }
  if (s.ffn_dim == 0) {
    set_error(error, "looped layer ffn_dim must be positive");
    return false;
  }
  if (!is_finite(s.rms_eps) || s.rms_eps < 0.0f) {
    set_error(error, "looped layer rms_eps must be finite and non-negative");
    return false;
  }
  const size_t h = hidden;
  const size_t f = s.ffn_dim;
  if (!expect_size(lw.attn_norm, h, "attn_norm", error)) return false;
  if (!expect_size(lw.ffn_norm, h, "ffn_norm", error)) return false;
  if (!expect_size(lw.w_gate, f * h, "w_gate", error)) return false;
  if (!expect_size(lw.w_up, f * h, "w_up", error)) return false;
  if (!expect_size(lw.w_down, h * f, "w_down", error)) return false;

  if (s.kind == LoopedLayerKind::FullAttention) {
    if (s.attn_heads == 0 || s.attn_head_dim == 0 ||
        uint64_t(s.attn_heads) * s.attn_head_dim != hidden) {
      set_error(error,
                "full-attention layer requires attn_heads * attn_head_dim == "
                "hidden");
      return false;
    }
    if (!expect_size(lw.wq, h * h, "wq", error)) return false;
    if (!expect_size(lw.wk, h * h, "wk", error)) return false;
    if (!expect_size(lw.wv, h * h, "wv", error)) return false;
    if (!expect_size(lw.wo, h * h, "wo", error)) return false;
  } else {
    const uint64_t hk = s.gdn_key_heads;
    const uint64_t hv = s.gdn_value_heads;
    const uint64_t S = s.gdn_head_dim;
    const uint64_t K = s.gdn_kernel;
    if (hk == 0 || hv == 0 || S == 0 || K == 0 || hv % hk != 0) {
      set_error(error,
                "gdn layer requires positive key/value heads with "
                "gdn_value_heads % gdn_key_heads == 0, head dim and kernel");
      return false;
    }
    const uint64_t value_dim = hv * S;
    const uint64_t C = 2 * hk * S + value_dim;
    if (C > (1ull << 26) || value_dim > (1ull << 26)) {
      set_error(error, "gdn layer geometry is too large");
      return false;
    }
    if (!expect_size(lw.wqkv, static_cast<size_t>(C) * h, "wqkv", error))
      return false;
    if (!expect_size(lw.w_beta, static_cast<size_t>(hv) * h, "w_beta", error))
      return false;
    if (!expect_size(lw.w_alpha, static_cast<size_t>(hv) * h, "w_alpha", error))
      return false;
    if (!expect_size(lw.gdn_out, h * static_cast<size_t>(value_dim), "gdn_out",
                     error))
      return false;
    if (!expect_size(lw.gdn_conv, static_cast<size_t>(C) * static_cast<size_t>(K),
                     "gdn_conv", error))
      return false;
    if (!expect_size(lw.gdn_dt, static_cast<size_t>(hv), "gdn_dt", error))
      return false;
    if (!expect_size(lw.gdn_a, static_cast<size_t>(hv), "gdn_a", error))
      return false;
  }
  return true;
}

std::vector<LoopedLayerKind> resolve_layer_kinds(
    const LoopedTransformerConfig& config) {
  if (!config.layer_kinds.empty()) return config.layer_kinds;
  std::vector<LoopedLayerKind> kinds(config.physicalWeightLayers());
  for (uint32_t i = 0; i < kinds.size(); ++i)
    kinds[i] =
        (i % 4 == 3) ? LoopedLayerKind::FullAttention : LoopedLayerKind::Gdn;
  return kinds;
}

// Deterministic PRNG (splitmix64) for synthetic weights: no platform-dependent
// library distribution.
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed + 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform in [-1, 1] using the top 24 bits (exact in float).
  float symmetric() {
    const uint32_t u = static_cast<uint32_t>(next() >> 40);
    return (static_cast<float>(u) / static_cast<float>(0xffffffu)) * 2.0f -
           1.0f;
  }
};

void fill_uniform(std::vector<float>& v, size_t n, float scale,
                  SplitMix64& rng) {
  v.resize(n);
  for (size_t i = 0; i < n; ++i) v[i] = rng.symmetric() * scale;
}

void fill_ones(std::vector<float>& v, size_t n) {
  v.assign(n, 1.0f);
}

// --- CPU reference primitives ---------------------------------------------

// y[t, o] = sum_i x[t, i] * w[o, i]  (x [T, K], w [N, K], y [T, N]).
void linear_cpu(const float* x, const float* w, float* y, uint32_t tokens,
                uint32_t k, uint32_t n) {
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xr = x + static_cast<size_t>(t) * k;
    float* yr = y + static_cast<size_t>(t) * n;
    for (uint32_t o = 0; o < n; ++o) {
      const float* wr = w + static_cast<size_t>(o) * k;
      float acc = 0.0f;
      for (uint32_t i = 0; i < k; ++i) acc += xr[i] * wr[i];
      yr[o] = acc;
    }
  }
}

bool rms_norm_rows_cpu(const std::vector<float>& x,
                       const std::vector<float>& weight, uint32_t tokens,
                       uint32_t dim, float eps, std::vector<float>* out) {
  out->resize(static_cast<size_t>(tokens) * dim);
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xr = x.data() + static_cast<size_t>(t) * dim;
    float* yr = out->data() + static_cast<size_t>(t) * dim;
    if (!nn::rms_norm(std::span<const float>(xr, dim),
                      std::span<const float>(weight.data(), weight.size()),
                      eps, std::span<float>(yr, dim)))
      return false;
  }
  return true;
}

bool run_layer_cpu(const LoopedLayerWeights& lw, LoopedSlotState& slot,
                   uint32_t tokens, std::vector<float>* x, std::string* error) {
  const LoopedLayerShape& s = lw.shape;
  const uint32_t hidden = s.hidden;
  std::vector<float> norm;
  if (!rms_norm_rows_cpu(*x, lw.attn_norm, tokens, hidden, s.rms_eps, &norm)) {
    set_error(error, "looped cpu: attn rms_norm failed");
    return false;
  }

  if (s.kind == LoopedLayerKind::FullAttention) {
    const uint32_t heads = s.attn_heads;
    const uint32_t hd = s.attn_head_dim;
    const size_t th = static_cast<size_t>(tokens) * hidden;
    std::vector<float> q(th), k(th), v(th);
    linear_cpu(norm.data(), lw.wq.data(), q.data(), tokens, hidden, hidden);
    linear_cpu(norm.data(), lw.wk.data(), k.data(), tokens, hidden, hidden);
    linear_cpu(norm.data(), lw.wv.data(), v.data(), tokens, hidden, hidden);

    const uint32_t past = slot.kv_len;
    if (!slot.kv_k.empty() &&
        slot.kv_k.size() != static_cast<size_t>(past) * hidden) {
      set_error(error, "looped cpu: attention slot KV cache size mismatch");
      return false;
    }
    const uint32_t total = past + tokens;
    slot.kv_k.resize(static_cast<size_t>(total) * hidden);
    slot.kv_v.resize(static_cast<size_t>(total) * hidden);
    std::memcpy(slot.kv_k.data() + static_cast<size_t>(past) * hidden,
                k.data(), th * sizeof(float));
    std::memcpy(slot.kv_v.data() + static_cast<size_t>(past) * hidden,
                v.data(), th * sizeof(float));

    std::vector<float> attn(th, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> scores(static_cast<size_t>(total));
    for (uint32_t t = 0; t < tokens; ++t) {
      const uint32_t allowed = past + t;
      for (uint32_t h = 0; h < heads; ++h) {
        const float* qh =
            q.data() + static_cast<size_t>(t) * hidden +
            static_cast<size_t>(h) * hd;
        float maxv = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float* kj =
              slot.kv_k.data() + static_cast<size_t>(j) * hidden +
              static_cast<size_t>(h) * hd;
          float dot = 0.0f;
          for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kj[d];
          const float sc = dot * scale;
          scores[j] = sc;
          if (sc > maxv) maxv = sc;
        }
        float denom = 0.0f;
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float e = std::exp(scores[j] - maxv);
          scores[j] = e;
          denom += e;
        }
        float* oh = attn.data() + static_cast<size_t>(t) * hidden +
                    static_cast<size_t>(h) * hd;
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float p = scores[j] / denom;
          const float* vj =
              slot.kv_v.data() + static_cast<size_t>(j) * hidden +
              static_cast<size_t>(h) * hd;
          for (uint32_t d = 0; d < hd; ++d) oh[d] += p * vj[d];
        }
      }
    }
    slot.kv_len = total;

    std::vector<float> projected(th);
    linear_cpu(attn.data(), lw.wo.data(), projected.data(), tokens, hidden,
               hidden);
    for (size_t i = 0; i < th; ++i) (*x)[i] += projected[i];
  } else {
    const uint32_t hk = s.gdn_key_heads;
    const uint32_t hv = s.gdn_value_heads;
    const uint32_t S = s.gdn_head_dim;
    const uint32_t K = s.gdn_kernel;
    const uint32_t key_dim = hk * S;
    const uint32_t value_dim = hv * S;
    const uint32_t C = 2 * key_dim + value_dim;
    const size_t tc = static_cast<size_t>(tokens) * C;
    const size_t tv = static_cast<size_t>(tokens) * value_dim;
    const size_t thv = static_cast<size_t>(tokens) * hv;
    std::vector<float> qkv(tc), beta(thv), alpha(thv), gout(tv);
    linear_cpu(norm.data(), lw.wqkv.data(), qkv.data(), tokens, hidden, C);
    linear_cpu(norm.data(), lw.w_beta.data(), beta.data(), tokens, hidden, hv);
    linear_cpu(norm.data(), lw.w_alpha.data(), alpha.data(), tokens, hidden,
               hv);

    const size_t hist_size = static_cast<size_t>(K - 1) * C;
    if (slot.gdn_hist.empty() && hist_size != 0)
      slot.gdn_hist.assign(hist_size, 0.0f);
    else if (slot.gdn_hist.size() != hist_size) {
      set_error(error, "looped cpu: gdn slot history size mismatch");
      return false;
    }
    const size_t mem_size = static_cast<size_t>(hv) * S * S;
    if (slot.gdn_mem.empty())
      slot.gdn_mem.assign(mem_size, 0.0f);
    else if (slot.gdn_mem.size() != mem_size) {
      set_error(error, "looped cpu: gdn slot memory size mismatch");
      return false;
    }

    const nn::GdnDims dims{hk, hv, S, K, s.rms_eps};
    const nn::GdnWeights gw{
        std::span<const float>(lw.gdn_conv.data(), lw.gdn_conv.size()),
        std::span<const float>(lw.gdn_dt.data(), lw.gdn_dt.size()),
        std::span<const float>(lw.gdn_a.data(), lw.gdn_a.size())};
    if (!nn::gdn_scan(dims, gw, qkv, beta, alpha, slot.gdn_hist,
                      slot.gdn_mem, gout)) {
      set_error(error, "looped cpu: gdn_scan failed");
      return false;
    }
    std::vector<float> projected(static_cast<size_t>(tokens) * hidden);
    linear_cpu(gout.data(), lw.gdn_out.data(), projected.data(), tokens,
               value_dim, hidden);
    for (size_t i = static_cast<size_t>(tokens) * hidden; i-- > 0;)
      (*x)[i] += projected[i];
  }

  std::vector<float> norm2;
  if (!rms_norm_rows_cpu(*x, lw.ffn_norm, tokens, hidden, s.rms_eps, &norm2)) {
    set_error(error, "looped cpu: ffn rms_norm failed");
    return false;
  }
  const size_t tf = static_cast<size_t>(tokens) * s.ffn_dim;
  std::vector<float> gate(tf), up(tf), act(tf);
  linear_cpu(norm2.data(), lw.w_gate.data(), gate.data(), tokens, hidden,
             s.ffn_dim);
  linear_cpu(norm2.data(), lw.w_up.data(), up.data(), tokens, hidden,
             s.ffn_dim);
  for (size_t i = 0; i < tf; ++i) {
    const float g = gate[i];
    act[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
  std::vector<float> down(static_cast<size_t>(tokens) * hidden);
  linear_cpu(act.data(), lw.w_down.data(), down.data(), tokens, s.ffn_dim,
             hidden);
  for (size_t i = static_cast<size_t>(tokens) * hidden; i-- > 0;)
    (*x)[i] += down[i];
  return true;
}

}  // namespace

std::expected<void, std::string> validateLoopedTransformerConfig(
    const LoopedTransformerConfig& config, uint32_t hidden) {
  if (config.recurrent_layers == 0)
    return std::unexpected("looped transformer requires recurrent_layers >= 1");
  if (config.num_passes < 1 || config.num_passes > kMaxPasses)
    return std::unexpected("looped transformer num_passes must be 1, 2, or 3");
  if (config.prelude_layers > (1u << 20) || config.recurrent_layers > (1u << 20) ||
      config.coda_layers > (1u << 20))
    return std::unexpected("looped transformer layer counts are too large");
  if (!is_finite(config.input_write_alpha))
    return std::unexpected("looped transformer input_write_alpha must be finite");
  if (!config.layer_kinds.empty()) {
    if (config.layer_kinds.size() != config.physicalWeightLayers())
      return std::unexpected(
          "looped transformer layer_kinds size must equal physical layers");
    for (LoopedLayerKind k : config.layer_kinds) {
      if (k != LoopedLayerKind::Gdn && k != LoopedLayerKind::FullAttention)
        return std::unexpected("looped transformer layer_kinds has an unknown "
                               "layer kind");
    }
  }
  if (!config.input_write_projection.empty()) {
    if (hidden == 0)
      return std::unexpected(
          "looped transformer projection needs a non-zero hidden size");
    if (config.input_write_projection.size() != size_t(hidden) * hidden)
      return std::unexpected(
          "looped transformer input_write_projection must be hidden * hidden");
  }
  return {};
}

std::expected<LoopedSlotMap, std::string> buildLoopedSlotMap(
    const LoopedTransformerConfig& config) {
  auto ok = validateLoopedTransformerConfig(config);
  if (!ok) return std::unexpected(ok.error());
  LoopedSlotMap map;
  map.prelude = config.prelude_layers;
  map.recurrent = config.recurrent_layers;
  map.coda = config.coda_layers;
  map.passes = config.num_passes;
  return map;
}

std::vector<float> defaultLoopedProjection(uint32_t dim) {
  std::vector<float> p(static_cast<size_t>(dim) * dim);
  constexpr double pi = 3.14159265358979323846;
  for (uint32_t i = 0; i < dim; ++i) {
    const double ci =
        (i == 0) ? std::sqrt(1.0 / static_cast<double>(dim))
                 : std::sqrt(2.0 / static_cast<double>(dim));
    for (uint32_t j = 0; j < dim; ++j) {
      const double angle =
          pi * (static_cast<double>(j) + 0.5) * static_cast<double>(i) /
          static_cast<double>(dim);
      p[static_cast<size_t>(i) * dim + j] =
          static_cast<float>(ci * std::cos(angle));
    }
  }
  return p;
}

void loopedInputWrite(std::span<const float> h_pre,
                      std::span<const float> h_prev, uint32_t tokens,
                      uint32_t dim, float alpha,
                      std::span<const float> projection,
                      std::span<float> out) {
  const size_t n = static_cast<size_t>(tokens) * dim;
  if (h_pre.size() < n || h_prev.size() < n || out.size() < n ||
      projection.size() < static_cast<size_t>(dim) * dim)
    return;
  const float keep = 1.0f - alpha;
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* pre = h_pre.data() + static_cast<size_t>(t) * dim;
    const float* prev = h_prev.data() + static_cast<size_t>(t) * dim;
    float* o = out.data() + static_cast<size_t>(t) * dim;
    for (uint32_t i = 0; i < dim; ++i) {
      const float* row = projection.data() + static_cast<size_t>(i) * dim;
      float acc = 0.0f;
      for (uint32_t j = 0; j < dim; ++j) acc += row[j] * prev[j];
      o[i] = keep * pre[i] + alpha * acc;
    }
  }
}

std::expected<LoopedModelWeights, std::string> makeSyntheticLoopedWeights(
    const LoopedTransformerConfig& config, const LoopedGeometry& geometry,
    uint64_t seed) {
  auto ok = validateLoopedTransformerConfig(config);
  if (!ok) return std::unexpected(ok.error());
  if (geometry.hidden == 0 || geometry.ffn_dim == 0)
    return std::unexpected(
        "synthetic looped weights need non-zero hidden and ffn_dim");
  const uint32_t physical = config.physicalWeightLayers();
  if (physical == 0)
    return std::unexpected("synthetic looped weights need at least one layer");
  const std::vector<LoopedLayerKind> kinds = resolve_layer_kinds(config);

  bool needs_attn = false, needs_gdn = false;
  for (LoopedLayerKind k : kinds) {
    if (k == LoopedLayerKind::FullAttention) needs_attn = true;
    if (k == LoopedLayerKind::Gdn) needs_gdn = true;
  }
  if (needs_attn &&
      (geometry.attn_heads == 0 || geometry.attn_head_dim == 0 ||
       uint64_t(geometry.attn_heads) * geometry.attn_head_dim !=
           geometry.hidden))
    return std::unexpected(
        "synthetic looped weights: attn_heads * attn_head_dim must equal "
        "hidden");
  if (needs_gdn && (geometry.gdn_key_heads == 0 ||
                    geometry.gdn_value_heads == 0 ||
                    geometry.gdn_head_dim == 0 || geometry.gdn_kernel == 0 ||
                    geometry.gdn_value_heads % geometry.gdn_key_heads != 0))
    return std::unexpected("synthetic looped weights: invalid GDN geometry");

  const size_t hidden = geometry.hidden;
  const size_t ffn = geometry.ffn_dim;
  const float wscale = 1.0f / std::sqrt(static_cast<float>(hidden));
  SplitMix64 rng(seed);
  LoopedModelWeights out;
  out.hidden = geometry.hidden;
  out.layers.resize(physical);
  for (uint32_t idx = 0; idx < physical; ++idx) {
    LoopedLayerWeights& lw = out.layers[idx];
    LoopedLayerShape& s = lw.shape;
    s.kind = kinds[idx];
    s.hidden = geometry.hidden;
    s.attn_heads = geometry.attn_heads;
    s.attn_head_dim = geometry.attn_head_dim;
    s.gdn_key_heads = geometry.gdn_key_heads;
    s.gdn_value_heads = geometry.gdn_value_heads;
    s.gdn_head_dim = geometry.gdn_head_dim;
    s.gdn_kernel = geometry.gdn_kernel;
    s.ffn_dim = geometry.ffn_dim;
    s.rms_eps = geometry.rms_eps;

    fill_ones(lw.attn_norm, hidden);
    fill_ones(lw.ffn_norm, hidden);
    fill_uniform(lw.w_gate, ffn * hidden, wscale, rng);
    fill_uniform(lw.w_up, ffn * hidden, wscale, rng);
    fill_uniform(lw.w_down, hidden * ffn, wscale, rng);
    if (s.kind == LoopedLayerKind::FullAttention) {
      fill_uniform(lw.wq, hidden * hidden, wscale, rng);
      fill_uniform(lw.wk, hidden * hidden, wscale, rng);
      fill_uniform(lw.wv, hidden * hidden, wscale, rng);
      fill_uniform(lw.wo, hidden * hidden, wscale, rng);
    } else {
      const size_t hk = s.gdn_key_heads;
      const size_t hv = s.gdn_value_heads;
      const size_t S = s.gdn_head_dim;
      const size_t K = s.gdn_kernel;
      const size_t value_dim = hv * S;
      const size_t C = 2 * hk * S + value_dim;
      fill_uniform(lw.wqkv, C * hidden, wscale, rng);
      fill_uniform(lw.w_beta, hv * hidden, wscale, rng);
      fill_uniform(lw.w_alpha, hv * hidden, wscale, rng);
      fill_uniform(lw.gdn_out, hidden * value_dim, wscale, rng);
      fill_uniform(lw.gdn_conv, C * K, 0.5f, rng);
      fill_uniform(lw.gdn_dt, hv, 0.1f, rng);
      lw.gdn_a.resize(hv);
      for (size_t i = 0; i < hv; ++i) lw.gdn_a[i] = -0.5f - 0.5f * (rng.symmetric() + 1.0f) * 0.5f;
    }
  }
  return out;
}

bool loopedBackendAvailable(LoopedBackendKind backend) {
  switch (backend) {
    case LoopedBackendKind::Cpu:
      return true;
    case LoopedBackendKind::Cuda:
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
      return quant::cuda_available();
#else
      return false;
#endif
    case LoopedBackendKind::Vulkan:
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
      return vulkan::vulkan_runtime_available();
#else
      return false;
#endif
  }
  return false;
}

struct LoopedTransformer::Impl {
  LoopedTransformerConfig config;
  LoopedSlotMap map;
  LoopedModelWeights weights;
  uint32_t hidden = 0;
  std::vector<float> projection;  // resolved [hidden, hidden]
  std::unique_ptr<detail::LoopedBackend> cuda;
  std::unique_ptr<detail::LoopedBackend> vulkan;

  bool forward_cpu(uint32_t tokens, std::span<const float> in,
                   std::vector<float>* out, LoopedTransformerState* state,
                   std::string* error) {
    const uint32_t P = config.prelude_layers;
    const uint32_t M = config.recurrent_layers;
    const uint32_t C = config.coda_layers;
    const uint32_t R = config.num_passes;
    std::vector<float> x(in.begin(), in.begin() + static_cast<size_t>(tokens) * hidden);
    for (uint32_t l = 0; l < P; ++l) {
      const uint32_t w = map.preludeWeight(l);
      const uint32_t st = map.preludeState(l);
      if (!run_layer_cpu(weights.layers[w], state->slots[st], tokens, &x, error))
        return false;
    }
    const std::vector<float> h_pre = x;
    std::vector<float> pass_in;
    std::vector<float> cur = h_pre;
    for (uint32_t p = 0; p < R; ++p) {
      if (p == 0) {
        pass_in = h_pre;
      } else {
        pass_in.resize(static_cast<size_t>(tokens) * hidden);
        loopedInputWrite(std::span<const float>(h_pre),
                         std::span<const float>(cur), tokens, hidden,
                         config.input_write_alpha,
                         std::span<const float>(projection),
                         std::span<float>(pass_in));
      }
      cur = pass_in;
      for (uint32_t l = 0; l < M; ++l) {
        const uint32_t w = map.recurrentWeight(l);
        const uint32_t st = map.recurrentState(p, l);
        if (!run_layer_cpu(weights.layers[w], state->slots[st], tokens, &cur,
                           error))
          return false;
      }
    }
    for (uint32_t l = 0; l < C; ++l) {
      const uint32_t w = map.codaWeight(l);
      const uint32_t st = map.codaState(l);
      if (!run_layer_cpu(weights.layers[w], state->slots[st], tokens, &cur,
                         error))
        return false;
    }
    *out = std::move(cur);
    return true;
  }

  detail::LoopedBackend* ensure_backend(LoopedBackendKind backend,
                                        std::string* error) {
    if (backend == LoopedBackendKind::Cuda) {
      if (cuda) return cuda.get();
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
      if (!quant::cuda_available()) {
        set_error(error, "looped transformer: CUDA backend is not available");
        return nullptr;
      }
      if (!loopedBackendAvailable(LoopedBackendKind::Cuda)) {
        set_error(error, "looped transformer: CUDA device is not available");
        return nullptr;
      }
      cuda = detail::create_cuda_looped_backend(config, map, hidden,
                                                weights.layers, error);
      if (!cuda)
        set_error(error, error && !error->empty()
                               ? *error
                               : "looped transformer: CUDA backend init failed");
      return cuda.get();
#else
      set_error(error, "looped transformer: built without CUDA");
      return nullptr;
#endif
    }
    if (backend == LoopedBackendKind::Vulkan) {
      if (vulkan) return vulkan.get();
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
      if (!loopedBackendAvailable(LoopedBackendKind::Vulkan)) {
        set_error(error, "looped transformer: Vulkan backend is not available");
        return nullptr;
      }
      vulkan = detail::create_vulkan_looped_backend(config, map, hidden,
                                                    weights.layers, error);
      if (!vulkan)
        set_error(error, error && !error->empty()
                               ? *error
                               : "looped transformer: Vulkan backend init "
                                 "failed");
      return vulkan.get();
#else
      set_error(error, "looped transformer: built without Vulkan");
      return nullptr;
#endif
    }
    return nullptr;
  }
};

std::expected<std::unique_ptr<LoopedTransformer>, std::string>
LoopedTransformer::create(LoopedTransformerConfig config,
                          LoopedModelWeights weights) {
  auto cfg_ok = validateLoopedTransformerConfig(config, weights.hidden);
  if (!cfg_ok) return std::unexpected(cfg_ok.error());
  if (weights.hidden == 0)
    return std::unexpected("looped transformer hidden size must be non-zero");
  if (weights.layers.size() != config.physicalWeightLayers())
    return std::unexpected(
        "looped transformer weight stack must contain exactly prelude + "
        "recurrent + coda physical layers");
  std::string err;
  for (const LoopedLayerWeights& lw : weights.layers)
    if (!validate_layer_weights(weights.hidden, lw, &err))
      return std::unexpected(err);

  auto map = buildLoopedSlotMap(config);
  if (!map) return std::unexpected(map.error());

  auto impl = std::make_unique<Impl>();
  impl->config = std::move(config);
  impl->weights = std::move(weights);
  impl->hidden = impl->weights.hidden;
  impl->map = *map;
  if (impl->config.input_write_projection.empty())
    impl->projection = defaultLoopedProjection(impl->hidden);
  else
    impl->projection = impl->config.input_write_projection;
  return std::unique_ptr<LoopedTransformer>(
      new LoopedTransformer(std::move(impl)));
}

LoopedTransformer::LoopedTransformer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
LoopedTransformer::~LoopedTransformer() = default;

const LoopedTransformerConfig& LoopedTransformer::config() const {
  return impl_->config;
}
const LoopedSlotMap& LoopedTransformer::slotMap() const { return impl_->map; }
uint32_t LoopedTransformer::hidden() const { return impl_->hidden; }
uint32_t LoopedTransformer::physicalLayers() const {
  return static_cast<uint32_t>(impl_->weights.layers.size());
}
const LoopedLayerWeights& LoopedTransformer::layerWeights(
    uint32_t physical_slot) const {
  return impl_->weights.layers.at(physical_slot);
}
const std::vector<float>& LoopedTransformer::projection() const {
  return impl_->projection;
}

bool LoopedTransformer::forward(std::span<const float> hidden_in,
                                uint32_t tokens, LoopedBackendKind backend,
                                LoopedTransformerState* state,
                                std::vector<float>* hidden_out,
                                std::string* error) {
  if (error) error->clear();
  if (!state) {
    set_error(error, "looped transformer: null state");
    return false;
  }
  if (state->slots.size() != impl_->map.logicalStateSlots()) {
    set_error(error,
              "looped transformer: state slot count does not match this "
              "model's slot map");
    return false;
  }
  if (hidden_out == nullptr) {
    set_error(error, "looped transformer: null hidden_out");
    return false;
  }
  if (!hidden_in.data() && tokens != 0) {
    set_error(error, "looped transformer: null hidden_in");
    return false;
  }
  const size_t n = static_cast<size_t>(tokens) * impl_->hidden;
  if (hidden_in.size() < n) {
    set_error(error, "looped transformer: hidden_in has fewer than tokens * "
                     "hidden floats");
    return false;
  }
  if (tokens == 0) {
    hidden_out->clear();
    return true;
  }
  if (backend == LoopedBackendKind::Cpu) {
    if (!impl_->forward_cpu(tokens, hidden_in, hidden_out, state, error))
      return false;
    return true;
  }
  detail::LoopedBackend* eng = impl_->ensure_backend(backend, error);
  if (!eng) return false;
  std::vector<float> in(hidden_in.begin(), hidden_in.begin() + n);
  return eng->forward(tokens, in, hidden_out, state, error);
}

const float* LoopedTransformer::weightData(uint32_t physical_slot) const {
  if (physical_slot >= impl_->weights.layers.size()) return nullptr;
  const LoopedLayerWeights& lw = impl_->weights.layers[physical_slot];
  if (lw.shape.kind == LoopedLayerKind::FullAttention)
    return lw.wq.empty() ? nullptr : lw.wq.data();
  return lw.wqkv.empty() ? nullptr : lw.wqkv.data();
}

uint64_t LoopedTransformer::physicalWeightHandle(LoopedBackendKind backend,
                                                 uint32_t physical_slot,
                                                 std::string* error) {
  if (error) error->clear();
  if (physical_slot >= impl_->weights.layers.size()) {
    set_error(error, "looped transformer: physical slot out of range");
    return 0;
  }
  if (backend == LoopedBackendKind::Cpu)
    return reinterpret_cast<uint64_t>(weightData(physical_slot));
  detail::LoopedBackend* eng = impl_->ensure_backend(backend, error);
  if (!eng) return 0;
  return eng->weight_handle(physical_slot);
}

uint64_t LoopedTransformer::logicalStateHandle(LoopedBackendKind backend,
                                               LoopedTransformerState* state,
                                               uint32_t logical_slot,
                                               std::string* error) {
  if (error) error->clear();
  if (logical_slot >= impl_->map.logicalStateSlots()) {
    set_error(error, "looped transformer: logical state slot out of range");
    return 0;
  }
  if (backend == LoopedBackendKind::Cpu) {
    if (!state || logical_slot >= state->slots.size()) return 0;
    const LoopedSlotState& s = state->slots[logical_slot];
    if (!s.kv_k.empty()) return reinterpret_cast<uint64_t>(s.kv_k.data());
    if (!s.gdn_mem.empty()) return reinterpret_cast<uint64_t>(s.gdn_mem.data());
    if (!s.gdn_hist.empty())
      return reinterpret_cast<uint64_t>(s.gdn_hist.data());
    return 0;
  }
  detail::LoopedBackend* eng = impl_->ensure_backend(backend, error);
  if (!eng) return 0;
  return eng->state_handle(logical_slot);
}

}  // namespace sonicboom::model
