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

// Wan2.2 causal 3D VAE CPU reference tests with tiny synthetic weights
// generated from vae_layout::required_tensors (no external model). Checks
// the layout against the real Wan2.2_VAE.pth tensor count/shapes, decode and
// encode shapes, determinism, causal streaming consistency across chunk
// counts, and error handling.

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

  if (failures == 0) {
    std::cout << "test_wan_vae: OK\n";
    return 0;
  }
  std::cerr << "test_wan_vae: " << failures << " failure(s)\n";
  return 1;
}
