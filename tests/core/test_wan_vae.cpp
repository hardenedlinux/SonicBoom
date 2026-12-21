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

// Wan2.2/Wan2.1 causal 3D VAE CPU reference tests with tiny synthetic
// weights generated from vae_layout::required_tensors (no external model).
// Checks both layouts against the real Wan2.2_VAE.pth (196 tensors) and
// Wan2.1_VAE.pth (194 tensors) counts/shapes, auto-detection and flat-name
// normalization, decode/encode shapes, determinism, causal streaming
// consistency across chunk counts, and error handling.

#include <sonicboom/model/wan_vae.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "../../core/src/model/wan_vae_layout.h"

namespace wan = sonicboom::wan;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}

uint64_t lcg(uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return s >> 11;
}

std::vector<std::pair<std::string, wan::WanVaeTensor>> make_weights(
    const wan::WanVaeConfig& cfg, uint64_t seed) {
  const auto net = wan::vae_layout::make_network(cfg);
  const auto specs = wan::vae_layout::required_tensors(net);
  std::vector<std::pair<std::string, wan::WanVaeTensor>> out;
  out.reserve(specs.size());
  uint64_t s = seed;
  for (const auto& spec : specs) {
    int64_t n = 1;
    for (int64_t d : spec.shape) n *= d;
    wan::WanVaeTensor t;
    t.shape = spec.shape;
    t.data.resize(static_cast<size_t>(n));
    const bool is_gamma = spec.name.size() >= 6 &&
                          spec.name.compare(spec.name.size() - 6, 6, ".gamma") == 0;
    const bool is_bias = spec.name.size() >= 5 &&
                         spec.name.compare(spec.name.size() - 5, 5, ".bias") == 0;
    for (int64_t i = 0; i < n; ++i) {
      const double u = static_cast<double>(lcg(s)) / static_cast<double>(1ull << 53);
      float v = static_cast<float>((u - 0.5) * 0.4);
      if (is_gamma) v = 1.0f + v * 0.2f;
      if (is_bias) v = v * 0.1f;
      t.data[static_cast<size_t>(i)] = v;
    }
    out.emplace_back(spec.name, std::move(t));
  }
  return out;
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

}  // namespace

int main() {
  // Real Wan2.2 VAE layout: 196 tensors with the known shapes.
  {
    wan::WanVaeConfig real;
    real.dim = 160;
    real.dec_dim = 256;
    real.z_dim = 48;
    real.num_res_blocks = 2;
    real.temperal_downsample = {0, 1, 1};
    real.use_cuda = false;
    const auto net = wan::vae_layout::make_network(real);
    const auto specs = wan::vae_layout::required_tensors(net);
    check(specs.size() == 196, "real layout tensor count is 196, got " +
                                   std::to_string(specs.size()));
    bool found_top = false, found_time = false;
    for (const auto& sp : specs) {
      if (sp.name == "decoder.upsamples.3.upsamples.0.residual.2.weight") {
        found_top = sp.shape == std::vector<int64_t>{256, 512, 3, 3, 3};
      }
      if (sp.name == "decoder.upsamples.0.upsamples.3.time_conv.weight") {
        found_time = sp.shape == std::vector<int64_t>{2048, 1024, 3, 1, 1};
      }
    }
    check(found_top, "decoder.upsamples.3 shape");
    check(found_time, "decoder time_conv shape");
    check(wan::vae_layout::make_network(real).dec_dims ==
              std::vector<int64_t>{1024, 1024, 1024, 512, 256},
          "real decoder dims");
  }

  // Real Wan2.1 16-channel VAE layout: 194 tensors, patch 1, 8x scale.
  {
    wan::WanVaeConfig real;
    real.dim = 96;
    real.dec_dim = 96;
    real.z_dim = 16;
    real.num_res_blocks = 2;
    real.temperal_downsample = {0, 1, 1};
    real.use_cuda = false;
    const auto net = wan::vae_layout::make_network(real);
    const auto specs = wan::vae_layout::required_tensors(net);
    check(specs.size() == 194, "Wan2.1 layout tensor count is 194, got " +
                                   std::to_string(specs.size()));
    check(net.patch == 1, "Wan2.1 auto patch 1");
    check(!net.skip_add, "Wan2.1 no skip adds");
    check(net.dec_dims == std::vector<int64_t>{384, 384, 384, 192, 96},
          "Wan2.1 decoder dims");
    auto find_shape = [&](const std::string& name) {
      for (const auto& sp : specs)
        if (sp.name == name) return sp.shape;
      return std::vector<int64_t>{};
    };
    check(find_shape("encoder.conv1.weight") ==
              std::vector<int64_t>{96, 3, 3, 3, 3},
          "Wan2.1 encoder.conv1 shape");
    check(find_shape("encoder.head.2.weight") ==
              std::vector<int64_t>{32, 384, 3, 3, 3},
          "Wan2.1 encoder.head.2 shape");
    check(find_shape("decoder.conv1.weight") ==
              std::vector<int64_t>{384, 16, 3, 3, 3},
          "Wan2.1 decoder.conv1 shape");
    check(find_shape("decoder.upsamples.0.upsamples.3.resample.1.weight") ==
              std::vector<int64_t>{192, 384, 3, 3},
          "Wan2.1 upsample0 resample shape");
    check(find_shape("decoder.upsamples.0.upsamples.3.time_conv.weight") ==
              std::vector<int64_t>{768, 384, 3, 1, 1},
          "Wan2.1 upsample0 time_conv shape");
    check(find_shape("decoder.upsamples.2.upsamples.3.resample.1.weight") ==
              std::vector<int64_t>{96, 192, 3, 3},
          "Wan2.1 upsample2 resample shape");
    check(find_shape("decoder.head.2.weight") ==
              std::vector<int64_t>{3, 96, 3, 3, 3},
          "Wan2.1 decoder.head.2 shape");
  }

  // Optional real Wan2.1 checkpoint load (auto-detection from shapes).
  if (const char* vae_path = std::getenv("SONICBOOM_WAN21_VAE_PTH");
      vae_path && *vae_path) {
    wan::WanVaeConfig auto_cfg;
    auto_cfg.use_cuda = false;
    auto real_vae = wan::WanVae::load(vae_path, auto_cfg);
    check(real_vae.has_value(), "Wan2.1 VAE load");
    if (!real_vae) {
      std::cerr << real_vae.error() << "\n";
    } else {
      const auto& c = (*real_vae)->config();
      check(c.z_dim == 16 && c.dim == 96 && c.dec_dim == 96 && c.patch == 1,
            "Wan2.1 config auto-detected");
      check((*real_vae)->spatial_scale() == 8, "Wan2.1 spatial scale 8");
      check((*real_vae)->weight_bytes() == 507570124ll,
            "Wan2.1 weight bytes, got " +
                std::to_string((*real_vae)->weight_bytes()));
      std::vector<float> lat16(static_cast<size_t>(16 * 2 * 2 * 2), 0.05f);
      auto d = (*real_vae)->decode(lat16, 2, 2, 2);
      check(d.has_value(), "Wan2.1 decode ok");
      if (d) {
        check(d->size() == static_cast<size_t>(3 * 5 * 16 * 16),
              "Wan2.1 decode shape, got " + std::to_string(d->size()));
        check(all_finite(*d), "Wan2.1 decode finite");
      }
      std::vector<float> im(3 * 16 * 16, 0.25f);
      auto e = (*real_vae)->encode(im, 16, 16);
      check(e.has_value() && all_finite(*e), "Wan2.1 encode ok");
      if (e) check(e->size() == static_cast<size_t>(16 * 2 * 2),
                   "Wan2.1 encode shape");
    }
  }

  // Optional real-checkpoint load (names, shapes, dtype, byte sizes) when
  // the Wan2.2_VAE.pth path is provided.
  if (const char* vae_path = std::getenv("SONICBOOM_WAN_VAE_PTH");
      vae_path && *vae_path) {
    wan::WanVaeConfig real;
    real.dim = 160;
    real.dec_dim = 256;
    real.z_dim = 48;
    real.num_res_blocks = 2;
    real.temperal_downsample = {0, 1, 1};
    real.use_cuda = false;
    auto real_vae = wan::WanVae::load(vae_path, real);
    check(real_vae.has_value(), "real VAE load");
    if (!real_vae) {
      std::cerr << real_vae.error() << "\n";
    } else {
      check((*real_vae)->weight_bytes() > 100ll * 1024 * 1024,
            "real VAE weight_bytes > 100 MiB");
      std::cout << "real VAE weights: " << (*real_vae)->weight_bytes()
                << " bytes\n";
    }
  }

  wan::WanVaeConfig cfg;
  cfg.dim = 4;
  cfg.dec_dim = 8;
  cfg.z_dim = 4;
  cfg.dim_mult = {1, 2, 4, 4};
  cfg.num_res_blocks = 2;
  cfg.temperal_downsample = {0, 1, 1};
  cfg.use_cuda = false;

  auto weights = make_weights(cfg, 12345);
  auto loaded = wan::WanVae::from_tensors(weights, cfg);
  check(loaded.has_value(), "from_tensors load");
  if (!loaded) {
    std::cerr << loaded.error() << "\n";
    return 1;
  }
  auto& vae = **loaded;
  check(!vae.uses_cuda(), "CPU build disabled CUDA path");
  check(vae.weight_bytes() > 0, "weight_bytes non-zero");

  // Decode one latent frame -> 1 frame, 16x16.
  const int64_t z = cfg.z_dim;
  std::vector<float> lat1(static_cast<size_t>(z));
  for (int64_t c = 0; c < z; ++c) lat1[static_cast<size_t>(c)] = 0.3f * (c + 1) - 0.5f;
  auto dec1 = vae.decode(lat1, 1, 1, 1);
  check(dec1.has_value(), "decode T=1 ok");
  if (dec1) {
    check(dec1->size() == static_cast<size_t>(3 * 1 * 16 * 16),
          "decode T=1 shape, got " + std::to_string(dec1->size()));
    check(all_finite(*dec1), "decode T=1 finite");
    float mn = 1e9f, mx = -1e9f;
    for (float x : *dec1) {
      mn = std::min(mn, x);
      mx = std::max(mx, x);
    }
    check(mn >= -1.f && mx <= 1.f && mx > mn, "decode T=1 clamped and non-constant");
  }
  auto dec1b = vae.decode(lat1, 1, 1, 1);
  check(dec1.has_value() && dec1b.has_value() && *dec1 == *dec1b,
        "decode deterministic");

  // Decode two latent frames -> 5 output frames; frame 0 must equal the
  // one-frame decode (causal streaming with chunk0 caches).
  std::vector<float> lat2(static_cast<size_t>(z) * 2, 0.f);
  for (int64_t c = 0; c < z; ++c) {
    lat2[static_cast<size_t>(c * 2 + 0)] = lat1[static_cast<size_t>(c)];
    lat2[static_cast<size_t>(c * 2 + 1)] = 0.15f * (c + 1) - 0.2f;
  }
  auto dec2 = vae.decode(lat2, 2, 1, 1);
  check(dec2.has_value(), "decode T=2 ok");
  if (dec2 && dec1) {
    check(dec2->size() == static_cast<size_t>(3 * 5 * 16 * 16),
          "decode T=2 shape, got " + std::to_string(dec2->size()));
    check(all_finite(*dec2), "decode T=2 finite");
    const size_t fsz = 16 * 16;
    double maxd = 0.0;
    for (int64_t c = 0; c < 3; ++c) {
      for (size_t p = 0; p < fsz; ++p) {
        const float a = (*dec1)[static_cast<size_t>(c) * fsz + p];
        const float b = (*dec2)[static_cast<size_t>(c) * 5 * fsz + p];
        maxd = std::max(maxd, std::abs(static_cast<double>(a - b)));
      }
    }
    check(maxd < 1e-5, "frame 0 matches 1-frame decode, max diff " +
                           std::to_string(maxd));
    // Later frames must depend on the second latent frame.
    double d01 = 0.0;
    for (int64_t c = 0; c < 3; ++c) {
      for (size_t p = 0; p < fsz; ++p) {
        const float a =
            (*dec2)[static_cast<size_t>(c) * 5 * fsz + 4 * fsz + p];
        const float b = (*dec2)[static_cast<size_t>(c) * 5 * fsz + p];
        d01 += std::abs(static_cast<double>(a - b));
      }
    }
    check(d01 > 1e-4, "frame 4 differs from frame 0");
  }

  // Encode a single 16x16 image -> [4,1,1,1] finite, deterministic.
  std::vector<float> img(3 * 16 * 16);
  uint64_t s = 99;
  for (float& v : img) {
    v = static_cast<float>((static_cast<double>(lcg(s)) / (1ull << 53) - 0.5) * 2.0);
  }
  auto enc = vae.encode(img, 16, 16);
  check(enc.has_value(), "encode ok");
  if (enc) {
    check(enc->size() == static_cast<size_t>(4), "encode shape, got " +
                                                     std::to_string(enc->size()));
    check(all_finite(*enc), "encode finite");
    auto enc2 = vae.encode(img, 16, 16);
    check(enc2.has_value() && *enc == *enc2, "encode deterministic");
  }

  // Error handling.
  {
    auto bad = weights;
    bad.erase(bad.begin() + 3);
    check(!wan::WanVae::from_tensors(bad, cfg).has_value(), "missing tensor rejected");
  }
  {
    auto bad = weights;
    bad[0].second.shape[0] += 1;
    check(!wan::WanVae::from_tensors(bad, cfg).has_value(), "shape mismatch rejected");
  }
  {
    auto bad = weights;
    wan::WanVaeTensor extra;
    extra.shape = {4};
    extra.data.assign(4, 0.f);
    bad.emplace_back("bogus.tensor", extra);
    check(!wan::WanVae::from_tensors(bad, cfg).has_value(), "unknown tensor rejected");
  }
  {
    auto bad = weights;
    bad[0].second.data.pop_back();
    check(!wan::WanVae::from_tensors(bad, cfg).has_value(), "data size mismatch rejected");
  }
  {
    auto dup = weights;
    dup.push_back(dup[0]);
    check(!wan::WanVae::from_tensors(dup, cfg).has_value(), "duplicate tensor rejected");
  }
  check(!vae.encode(img, 15, 16).has_value(), "non-multiple-of-16 encode rejected");
  check(!vae.decode(lat1, 1, 1, 2).has_value(), "latent size mismatch rejected");
  check(!vae.decode(lat1, 0, 1, 1).has_value(), "zero latent frames rejected");

  // ---- Wan2.1-style patch=1 tiny VAE (8x spatial scale) ----
  {
    wan::WanVaeConfig p1;
    p1.dim = 4;
    p1.dec_dim = 8;
    p1.z_dim = 4;
    p1.dim_mult = {1, 2, 4, 4};
    p1.num_res_blocks = 2;
    p1.temperal_downsample = {0, 1, 1};
    p1.patch = 1;
    p1.use_cuda = false;
    auto w1 = make_weights(p1, 4242);
    // Real Wan2.1 checkpoints name downsamples/upsamples as a flat sequence;
    // flatten the synthetic weights to exercise name normalization.
    auto make_flat = [&](const std::vector<std::pair<std::string, wan::WanVaeTensor>>& in) {
      auto out = in;
      for (auto& [name, t] : out) {
        (void)t;
        auto to_flat = [&](const std::string& pre, const std::string& inner,
                           int64_t per_stage, std::string& res) {
          if (name.rfind(pre, 0) != 0) return false;
          const std::string rest0 = name.substr(pre.size());
          size_t d1 = rest0.find('.');
          if (d1 == std::string::npos) return false;
          const std::string stage_s = rest0.substr(0, d1);
          const std::string tail = rest0.substr(d1 + 1);
          if (tail.rfind(inner + ".", 0) != 0) return false;
          const std::string remtail = tail.substr(inner.size() + 1);
          size_t d2 = remtail.find('.');
          if (d2 == std::string::npos) return false;
          const std::string rem_s = remtail.substr(0, d2);
          const int64_t flat_idx = std::stoll(stage_s) * per_stage +
                                   std::stoll(rem_s);
          res = pre + std::to_string(flat_idx) + "." +
                remtail.substr(d2 + 1);
          return true;
        };
        std::string f;
        if (to_flat("encoder.downsamples.", "downsamples", 3, f) ||
            to_flat("decoder.upsamples.", "upsamples", 4, f)) {
          name = f;
        }
      }
      return out;
    };
    auto wflat = make_flat(w1);
    // Auto-detect config from shapes (patch=0, z/dim/dec overridden).
    wan::WanVaeConfig auto_cfg;
    auto_cfg.dim_mult = {1, 2, 4, 4};
    auto_cfg.num_res_blocks = 2;
    auto_cfg.temperal_downsample = {0, 1, 1};
    auto_cfg.use_cuda = false;
    auto p1v = wan::WanVae::from_tensors(wflat, auto_cfg);
    check(p1v.has_value(), "Wan2.1 tiny flat-name load");
    if (!p1v) std::cerr << p1v.error() << "\n";
    if (p1v) {
      check((*p1v)->config().patch == 1, "Wan2.1 auto-detect patch 1");
      check((*p1v)->config().z_dim == 4, "Wan2.1 auto-detect z_dim");
      check((*p1v)->spatial_scale() == 8, "Wan2.1 tiny spatial scale 8");
      auto p1n = wan::WanVae::from_tensors(w1, p1);
      check(p1n.has_value(), "Wan2.1 tiny nested load");
      if (p1n) {
        std::vector<float> l1(4, 0.2f);
        auto da = (*p1v)->decode(l1, 1, 1, 1);
        auto db = (*p1n)->decode(l1, 1, 1, 1);
        check(da.has_value() && db.has_value() && *da == *db,
              "flat vs nested decode identical");
        if (da) {
          check(da->size() == static_cast<size_t>(3 * 1 * 8 * 8),
                "Wan2.1 tiny decode T=1 shape 8x8, got " +
                    std::to_string(da->size()));
          check(all_finite(*da), "Wan2.1 tiny decode finite");
        }
        std::vector<float> l2(8, 0.1f);
        auto d2 = (*p1n)->decode(l2, 2, 1, 1);
        check(d2.has_value() &&
                  d2->size() == static_cast<size_t>(3 * 5 * 8 * 8),
              "Wan2.1 tiny decode T=2 shape 3x5x8x8");
        std::vector<float> im16(3 * 16 * 16);
        uint64_t ss = 7;
        for (float& x : im16)
          x = static_cast<float>((static_cast<double>(lcg(ss)) /
                                  static_cast<double>(1ull << 53) - 0.5) *
                                 2.0);
        auto e = (*p1n)->encode(im16, 16, 16);
        check(e.has_value(), "Wan2.1 tiny encode 16x16 ok");
        if (e) {
          check(e->size() == static_cast<size_t>(4 * 2 * 2),
                "Wan2.1 tiny encode shape 4x2x2, got " +
                    std::to_string(e->size()));
          check(all_finite(*e), "Wan2.1 tiny encode finite");
        }
        check(!(*p1n)->encode(im16, 15, 16).has_value(),
              "Wan2.1 non-multiple-of-8 encode rejected");
        // encode_video: reference chunked causal flow (chunks 1, 4, 4, ...).
        std::vector<float> vid5(static_cast<size_t>(3 * 5 * 16 * 16));
        uint64_t vs = 11;
        for (float& x : vid5)
          x = static_cast<float>((static_cast<double>(lcg(vs)) /
                                  static_cast<double>(1ull << 53) - 0.5) * 2.0);
        std::vector<float> vid1(static_cast<size_t>(3 * 16 * 16));
        vs = 10;
        for (float& x : vid1)
          x = static_cast<float>((static_cast<double>(lcg(vs)) /
                                  static_cast<double>(1ull << 53) - 0.5) * 2.0);
        auto e1 = (*p1n)->encode(vid1, 16, 16);
        auto ev1 = (*p1n)->encode_video(vid1, 1, 16, 16);
        check(ev1.has_value() && e1 && *ev1 == *e1,
              "Wan2.1 encode_video(1 frame) equals encode");
        auto ev5 = (*p1n)->encode_video(vid5, 5, 16, 16);
        check(ev5.has_value() &&
                  ev5->size() == static_cast<size_t>(4 * 2 * 2 * 2),
              "Wan2.1 encode_video 5 frames shape, got " +
                  std::to_string(ev5 ? ev5->size() : 0));
        if (ev5) check(all_finite(*ev5), "Wan2.1 encode_video 5 finite");
        auto ev5b = (*p1n)->encode_video(vid5, 5, 16, 16);
        check(ev5 && ev5b && *ev5 == *ev5b,
              "Wan2.1 encode_video deterministic");
        std::vector<float> vid9(static_cast<size_t>(3 * 9 * 16 * 16));
        vs = 12;
        for (float& x : vid9)
          x = static_cast<float>((static_cast<double>(lcg(vs)) /
                                  static_cast<double>(1ull << 53) - 0.5) * 2.0);
        auto ev9 = (*p1n)->encode_video(vid9, 9, 16, 16);
        check(ev9.has_value() &&
                  ev9->size() == static_cast<size_t>(4 * 3 * 2 * 2),
              "Wan2.1 encode_video 9 frames shape, got " +
                  std::to_string(ev9 ? ev9->size() : 0));
        if (ev9) check(all_finite(*ev9), "Wan2.1 encode_video 9 finite");
        check(!(*p1n)->encode_video(vid5, 3, 16, 16).has_value(),
              "Wan2.1 encode_video non-1-mod-4 frames rejected");
        check(!(*p1n)->encode_video(vid5, 5, 15, 16).has_value(),
              "Wan2.1 encode_video non-multiple-of-8 rejected");
      }
    }
  }

  if (failures == 0) {
    std::cout << "test_wan_vae: OK\n";
    return 0;
  }
  std::cerr << "test_wan_vae: " << failures << " failure(s)\n";
  return 1;
}
