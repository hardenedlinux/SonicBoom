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

// Wan2.2 causal 3D VAE CUDA parity tests: synthetic tiny weights, CPU
// reference vs fp16 CUDA (untiled and tiled), tiling equivalence, causal
// chunk consistency, determinism, encode parity, device lifecycle, and a
// 480p/720p spatial decode peak-VRAM smoke. Skips (77) without a CUDA device.
// An optional real-checkpoint smoke runs when SONICBOOM_WAN_VAE_PTH is set.

#include <sonicboom/model/wan_vae.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <tuple>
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

bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::char_traits<char>::length(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// Fan-in-scaled synthetic weights so activations stay O(1) through the
// RMSNorm-preceded convolutions and the parity comparison is meaningful.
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
    int64_t fan_in = 1;
    for (size_t i = 1; i < spec.shape.size(); ++i) fan_in *= spec.shape[i];
    if (spec.shape.size() == 1) fan_in = 1;
    const double amp = std::sqrt(3.0 / static_cast<double>(std::max<int64_t>(1, fan_in)));
    wan::WanVaeTensor t;
    t.shape = spec.shape;
    t.data.resize(static_cast<size_t>(n));
    const bool is_gamma = ends_with(spec.name, ".gamma");
    const bool is_bias = ends_with(spec.name, ".bias");
    for (int64_t i = 0; i < n; ++i) {
      const double u =
          static_cast<double>(lcg(s)) / static_cast<double>(1ull << 53);
      float v;
      if (is_gamma) {
        v = 1.0f + static_cast<float>((u - 0.5) * 0.1);
      } else if (is_bias) {
        v = static_cast<float>((u - 0.5) * 0.05);
      } else {
        v = static_cast<float>((u - 0.5) * 2.0 * amp);
      }
      t.data[static_cast<size_t>(i)] = v;
    }
    out.emplace_back(spec.name, std::move(t));
  }
  return out;
}

struct Diff {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  bool finite = true;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
  Diff d;
  if (a.size() != b.size()) {
    d.finite = false;
    return d;
  }
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      d.finite = false;
      continue;
    }
    const double e = std::abs(static_cast<double>(a[i]) - b[i]);
    d.max_abs = std::max(d.max_abs, e);
    num += e * e;
    den += static_cast<double>(b[i]) * b[i];
  }
  d.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  return d;
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

bool in_range(const std::vector<float>& v) {
  for (float x : v) {
    if (x < -1.000001f || x > 1.000001f) return false;
  }
  return true;
}

wan::WanVaeConfig tiny_cfg(bool use_cuda) {
  wan::WanVaeConfig cfg;
  cfg.dim = 4;
  cfg.dec_dim = 8;
  cfg.z_dim = 4;
  cfg.dim_mult = {1, 2, 4, 4};
  cfg.num_res_blocks = 2;
  cfg.temperal_downsample = {0, 1, 1};
  cfg.use_cuda = use_cuda;
  cfg.tile_rows = 1;
  cfg.tile_cols = 1;
  return cfg;
}

std::vector<float> make_latent(int64_t z, int64_t f, int64_t h, int64_t w,
                               uint64_t seed) {
  uint64_t s = seed;
  std::vector<float> lat(static_cast<size_t>(z * f * h * w));
  for (float& v : lat) {
    const double u =
        static_cast<double>(lcg(s)) / static_cast<double>(1ull << 53);
    v = static_cast<float>((u - 0.5) * 1.4);
  }
  return lat;
}

}  // namespace

int main() {
  if (!wan::vae_cuda_available()) {
    std::cout << "test_wan_vae_cuda: SKIP (no CUDA device)\n";
    return 77;
  }

  // CPU reference.
  const auto cpu_cfg = tiny_cfg(false);
  auto cpu_loaded =
      wan::WanVae::from_tensors(make_weights(cpu_cfg, 777), cpu_cfg);
  check(cpu_loaded.has_value(), "CPU from_tensors");
  if (!cpu_loaded) {
    std::cerr << cpu_loaded.error() << "\n";
    return 1;
  }
  auto& cpu_vae = **cpu_loaded;

  // CUDA untiled.
  auto cuda_cfg = tiny_cfg(true);
  auto cuda_loaded =
      wan::WanVae::from_tensors(make_weights(cuda_cfg, 777), cuda_cfg);
  check(cuda_loaded.has_value(), "CUDA from_tensors");
  if (!cuda_loaded) {
    std::cerr << cuda_loaded.error() << "\n";
    return 1;
  }
  auto& cuda_vae = **cuda_loaded;
  check(cuda_vae.uses_cuda(), "uses_cuda true");

  // CUDA tiled 2x2 (exercises halo geometry and host cache swaps).
  auto tiled_cfg = tiny_cfg(true);
  tiled_cfg.tile_rows = 2;
  tiled_cfg.tile_cols = 2;
  auto tiled_loaded =
      wan::WanVae::from_tensors(make_weights(tiled_cfg, 777), tiled_cfg);
  check(tiled_loaded.has_value(), "CUDA tiled from_tensors");
  if (!tiled_loaded) {
    std::cerr << tiled_loaded.error() << "\n";
    return 1;
  }
  auto& tiled_vae = **tiled_loaded;

  const int64_t z = cuda_cfg.z_dim;
  const int64_t HL = 2, WL = 3;

  // ---- decode one latent frame ----
  const auto lat1 = make_latent(z, 1, HL, WL, 101);
  auto cpu_d1 = cpu_vae.decode(lat1, 1, HL, WL);
  auto cuda_d1 = cuda_vae.decode(lat1, 1, HL, WL);
  auto tiled_d1 = tiled_vae.decode(lat1, 1, HL, WL);
  if (!cuda_d1) std::cerr << "cuda_d1: " << cuda_d1.error() << "\n";
  if (!tiled_d1) std::cerr << "tiled_d1: " << tiled_d1.error() << "\n";
  check(cpu_d1.has_value() && cuda_d1.has_value() && tiled_d1.has_value(),
        "decode f=1 ok");
  if (cpu_d1 && cuda_d1 && tiled_d1) {
    const size_t exp = static_cast<size_t>(3 * 1 * 16 * HL * 16 * WL);
    check(cpu_d1->size() == exp, "decode f=1 shape");
    check(all_finite(*cuda_d1), "CUDA decode f=1 finite");
    check(in_range(*cuda_d1), "CUDA decode f=1 clamped");
    auto d_cp = compare(*cuda_d1, *cpu_d1);
    check(d_cp.finite && d_cp.rel_l2 < 2e-2,
          "CUDA vs CPU f=1 rel_l2=" + std::to_string(d_cp.rel_l2) +
              " max_abs=" + std::to_string(d_cp.max_abs));
    auto d_tu = compare(*tiled_d1, *cuda_d1);
    check(d_tu.finite && d_tu.max_abs < 2e-3,
          "tiled vs untiled f=1 max_abs=" + std::to_string(d_tu.max_abs) +
              " rel_l2=" + std::to_string(d_tu.rel_l2));
  }
  auto cuda_d1b = cuda_vae.decode(lat1, 1, HL, WL);
  check(cuda_d1 && cuda_d1b && *cuda_d1 == *cuda_d1b,
        "CUDA decode deterministic");
  check(cuda_vae.last_stats().cuda, "stats.cuda flag");
  check(cuda_vae.last_stats().tile_count == 1, "untiled tile_count 1");

  // ---- decode three latent frames (causal chunks: T,4,4) ----
  // Frame 0 reuses lat1 so the first output frame can be checked.
  std::vector<float> lat3(static_cast<size_t>(z * 3 * HL * WL));
  {
    const size_t hw = static_cast<size_t>(HL * WL);
    uint64_t s = 202;
    for (int64_t c = 0; c < z; ++c) {
      for (int64_t f = 0; f < 3; ++f) {
        for (size_t p = 0; p < hw; ++p) {
          float v;
          if (f == 0) {
            v = lat1[static_cast<size_t>(c) * hw + p];
          } else {
            const double u =
                static_cast<double>(lcg(s)) / static_cast<double>(1ull << 53);
            v = static_cast<float>((u - 0.5) * 1.4);
          }
          lat3[(static_cast<size_t>(c) * 3 + f) * hw + p] = v;
        }
      }
    }
  }
  auto cpu_d3 = cpu_vae.decode(lat3, 3, HL, WL);
  auto cuda_d3 = cuda_vae.decode(lat3, 3, HL, WL);
  auto tiled_d3 = tiled_vae.decode(lat3, 3, HL, WL);
  check(cpu_d3.has_value() && cuda_d3.has_value() && tiled_d3.has_value(),
        "decode f=3 ok");
  if (cpu_d3 && cuda_d3 && tiled_d3) {
    check(cuda_d3->size() == static_cast<size_t>(3 * 9 * 16 * HL * 16 * WL),
          "decode f=3 shape");
    check(all_finite(*cuda_d3), "CUDA decode f=3 finite");
    auto d_cp = compare(*cuda_d3, *cpu_d3);
    check(d_cp.finite && d_cp.rel_l2 < 3e-2,
          "CUDA vs CPU f=3 rel_l2=" + std::to_string(d_cp.rel_l2) +
              " max_abs=" + std::to_string(d_cp.max_abs));
    auto d_tu = compare(*tiled_d3, *cuda_d3);
    check(d_tu.finite && d_tu.max_abs < 3e-3,
          "tiled vs untiled f=3 max_abs=" + std::to_string(d_tu.max_abs) +
              " rel_l2=" + std::to_string(d_tu.rel_l2));
    // Frame 0 of the 3-frame decode equals the 1-frame decode.
    if (cuda_d1) {
      const size_t fsz = static_cast<size_t>(16 * HL * 16 * WL);
      const size_t f3 = 9 * fsz;
      std::vector<float> frame0(3 * fsz);
      for (int64_t c = 0; c < 3; ++c) {
        for (size_t p = 0; p < fsz; ++p) {
          frame0[static_cast<size_t>(c) * fsz + p] =
              (*cuda_d3)[static_cast<size_t>(c) * f3 + p];
        }
      }
      auto d0 = compare(frame0, *cuda_d1);
      check(d0.finite && d0.max_abs < 3e-3,
            "chunk consistency frame0 max_abs=" + std::to_string(d0.max_abs));
      if (cpu_d1) {
        std::vector<float> cframe0(3 * fsz);
        for (int64_t c = 0; c < 3; ++c) {
          for (size_t p = 0; p < fsz; ++p) {
            cframe0[static_cast<size_t>(c) * fsz + p] =
                (*cpu_d3)[static_cast<size_t>(c) * f3 + p];
          }
        }
        auto dc0 = compare(cframe0, *cpu_d1);
        check(dc0.finite && dc0.max_abs < 1e-4, "CPU chunk consistency");
      }
    }
  }
  check(tiled_vae.last_stats().tile_count == 4, "tiled tile_count 4");

  // ---- encode 32x48 image ----
  const int64_t Hc = 16 * HL, Wc = 16 * WL;
  std::vector<float> img(static_cast<size_t>(3 * Hc * Wc));
  uint64_t s = 303;
  for (float& v : img) {
    const double u =
        static_cast<double>(lcg(s)) / static_cast<double>(1ull << 53);
    v = static_cast<float>((u - 0.5) * 2.0);
  }
  auto cpu_e = cpu_vae.encode(img, Hc, Wc);
  auto cuda_e = cuda_vae.encode(img, Hc, Wc);
  check(cpu_e.has_value() && cuda_e.has_value(), "encode ok");
  if (cpu_e && cuda_e) {
    check(cuda_e->size() == static_cast<size_t>(z * HL * WL),
          "encode shape");
    check(all_finite(*cuda_e), "encode finite");
    auto d = compare(*cuda_e, *cpu_e);
    check(d.finite && d.rel_l2 < 2e-2,
          "encode CUDA vs CPU rel_l2=" + std::to_string(d.rel_l2) +
              " max_abs=" + std::to_string(d.max_abs));
  }
  auto cuda_e2 = cuda_vae.encode(img, Hc, Wc);
  check(cuda_e && cuda_e2 && *cuda_e == *cuda_e2, "encode deterministic");

  // ---- Wan2.1-style patch=1 tiny VAE parity (8x spatial scale) ----
  {
    auto p1_cpu_cfg = tiny_cfg(false);
    p1_cpu_cfg.patch = 1;
    auto p1_cuda_cfg = tiny_cfg(true);
    p1_cuda_cfg.patch = 1;
    auto p1_tiled_cfg = tiny_cfg(true);
    p1_tiled_cfg.patch = 1;
    p1_tiled_cfg.tile_rows = 2;
    p1_tiled_cfg.tile_cols = 2;
    const auto p1w = make_weights(p1_cpu_cfg, 888);
    auto p1_cpu = wan::WanVae::from_tensors(p1w, p1_cpu_cfg);
    auto p1_cuda = wan::WanVae::from_tensors(p1w, p1_cuda_cfg);
    auto p1_tiled = wan::WanVae::from_tensors(p1w, p1_tiled_cfg);
    check(p1_cpu.has_value() && p1_cuda.has_value() && p1_tiled.has_value(),
          "Wan2.1 tiny load");
    if (p1_cpu && p1_cuda && p1_tiled) {
      check((*p1_cuda)->spatial_scale() == 8, "Wan2.1 CUDA scale 8");
      const int64_t pz = p1_cpu_cfg.z_dim;
      const int64_t PHL = 2, PWL = 3;
      const auto pl1 = make_latent(pz, 1, PHL, PWL, 901);
      auto pc1 = (*p1_cpu)->decode(pl1, 1, PHL, PWL);
      auto pg1 = (*p1_cuda)->decode(pl1, 1, PHL, PWL);
      check(pc1.has_value() && pg1.has_value(), "Wan2.1 decode f=1 ok");
      if (pc1 && pg1) {
        check(pg1->size() == static_cast<size_t>(3 * 1 * 8 * PHL * 8 * PWL),
              "Wan2.1 decode f=1 shape");
        auto d = compare(*pg1, *pc1);
        check(d.finite && d.rel_l2 < 2e-2,
              "Wan2.1 decode f=1 CUDA vs CPU rel_l2=" +
                  std::to_string(d.rel_l2) + " max_abs=" +
                  std::to_string(d.max_abs));
      }
      auto pt1 = (*p1_tiled)->decode(pl1, 1, PHL, PWL);
      if (pg1 && pt1) {
        auto d = compare(*pt1, *pg1);
        check(d.finite && d.max_abs < 3e-3,
              "Wan2.1 tiled vs untiled max_abs=" + std::to_string(d.max_abs));
      }
      const auto pl3 = make_latent(pz, 3, PHL, PWL, 902);
      auto pc3 = (*p1_cpu)->decode(pl3, 3, PHL, PWL);
      auto pg3 = (*p1_cuda)->decode(pl3, 3, PHL, PWL);
      check(pc3.has_value() && pg3.has_value(), "Wan2.1 decode f=3 ok");
      if (pc3 && pg3) {
        check(pg3->size() == static_cast<size_t>(3 * 9 * 8 * PHL * 8 * PWL),
              "Wan2.1 decode f=3 shape");
        auto d = compare(*pg3, *pc3);
        check(d.finite && d.rel_l2 < 3e-2,
              "Wan2.1 decode f=3 CUDA vs CPU rel_l2=" +
                  std::to_string(d.rel_l2) + " max_abs=" +
                  std::to_string(d.max_abs));
      }
      const int64_t PHc = 8 * PHL, PWc = 8 * PWL;
      std::vector<float> pimg(3 * PHc * PWc);
      uint64_t ps = 903;
      for (float& v : pimg) {
        const double u =
            static_cast<double>(lcg(ps)) / static_cast<double>(1ull << 53);
        v = static_cast<float>((u - 0.5) * 2.0);
      }
      auto pec = (*p1_cpu)->encode(pimg, PHc, PWc);
      auto peg = (*p1_cuda)->encode(pimg, PHc, PWc);
      check(pec.has_value() && peg.has_value(), "Wan2.1 encode ok");
      if (pec && peg) {
        check(peg->size() == static_cast<size_t>(pz * PHL * PWL),
              "Wan2.1 encode shape");
        auto d = compare(*peg, *pec);
        check(d.finite && d.rel_l2 < 2e-2,
              "Wan2.1 encode CUDA vs CPU rel_l2=" + std::to_string(d.rel_l2) +
                  " max_abs=" + std::to_string(d.max_abs));
      }
      // Chunked causal encode_video: chunks 1,4,4,... with persistent feature
      // caches and temporal downsample caches.
      auto make_video = [&](int64_t frames, uint64_t seed) {
        std::vector<float> vid(static_cast<size_t>(3 * frames * PHc * PWc));
        uint64_t s2 = seed;
        for (float& v : vid) {
          const double u =
              static_cast<double>(lcg(s2)) / static_cast<double>(1ull << 53);
          v = static_cast<float>((u - 0.5) * 2.0);
        }
        return vid;
      };
      const auto pvid1 = make_video(1, 910);
      auto pe1 = (*p1_cpu)->encode(pvid1, PHc, PWc);
      auto ec1 = (*p1_cpu)->encode_video(pvid1, 1, PHc, PWc);
      check(ec1.has_value() && pe1 && ec1->size() == pe1->size(),
            "Wan2.1 encode_video 1 frame shape");
      if (ec1 && pe1) {
        auto d = compare(*ec1, *pe1);
        check(d.finite && d.max_abs < 1e-5,
              "Wan2.1 CPU encode_video(1) equals encode max_abs=" +
                  std::to_string(d.max_abs));
      }
      auto pg1v = (*p1_cuda)->encode_video(pvid1, 1, PHc, PWc);
      if (pg1v && pe1) {
        check(pg1v->size() == pe1->size(),
              "Wan2.1 CUDA encode_video 1 shape");
        auto d = compare(*pg1v, *pe1);
        check(d.finite && d.rel_l2 < 2e-2,
              "Wan2.1 CUDA encode_video(1) vs CPU encode rel_l2=" +
                  std::to_string(d.rel_l2) + " max_abs=" +
                  std::to_string(d.max_abs));
      }
      const auto pvid5 = make_video(5, 911);
      auto ec5 = (*p1_cpu)->encode_video(pvid5, 5, PHc, PWc);
      auto eg5 = (*p1_cuda)->encode_video(pvid5, 5, PHc, PWc);
      check(ec5.has_value() && eg5.has_value(),
            "Wan2.1 encode_video 5 frames ok");
      if (ec5 && eg5) {
        check(eg5->size() ==
                  static_cast<size_t>(pz * 2 * PHL * PWL),
              "Wan2.1 encode_video 5 shape, got " +
                  std::to_string(eg5->size()));
        check(all_finite(*eg5), "Wan2.1 encode_video 5 finite");
        auto d = compare(*eg5, *ec5);
        check(d.finite && d.rel_l2 < 3e-2,
              "Wan2.1 encode_video 5 CUDA vs CPU rel_l2=" +
                  std::to_string(d.rel_l2) + " max_abs=" +
                  std::to_string(d.max_abs));
      }
      auto eg5b = (*p1_cuda)->encode_video(pvid5, 5, PHc, PWc);
      check(eg5 && eg5b && *eg5 == *eg5b,
            "Wan2.1 encode_video deterministic");
      const auto pvid9 = make_video(9, 912);
      auto ec9 = (*p1_cpu)->encode_video(pvid9, 9, PHc, PWc);
      auto eg9 = (*p1_cuda)->encode_video(pvid9, 9, PHc, PWc);
      check(ec9.has_value() && eg9.has_value(),
            "Wan2.1 encode_video 9 frames ok");
      if (ec9 && eg9) {
        check(eg9->size() ==
                  static_cast<size_t>(pz * 3 * PHL * PWL),
              "Wan2.1 encode_video 9 shape, got " +
                  std::to_string(eg9->size()));
        check(all_finite(*eg9), "Wan2.1 encode_video 9 finite");
        auto d = compare(*eg9, *ec9);
        check(d.finite && d.rel_l2 < 4e-2,
              "Wan2.1 encode_video 9 CUDA vs CPU rel_l2=" +
                  std::to_string(d.rel_l2) + " max_abs=" +
                  std::to_string(d.max_abs));
      }
      check(!(*p1_cuda)->encode_video(pvid5, 3, PHc, PWc).has_value(),
            "Wan2.1 encode_video rejects non-1-mod-4 frames");
      check(!(*p1_cuda)->encode_video(pvid5, 5, PHc, PWc + 1).has_value(),
            "Wan2.1 encode_video rejects non-multiple-of-8 width");
    }
  }

  // ---- lifecycle ----
  check(cuda_vae.device_resident(), "device resident after decode");
  check(cuda_vae.device_weight_bytes() > 0, "device weight bytes > 0");
  cuda_vae.release_device();
  check(!cuda_vae.device_resident(), "release_device clears residency");
  check(cuda_vae.device_weight_bytes() == 0, "release_device clears bytes");
  cuda_vae.release_workspace();
  auto again = cuda_vae.decode(lat1, 1, HL, WL);
  check(again.has_value() && cuda_d1 && *again == *cuda_d1,
        "decode after release_device matches");
  check(cuda_vae.device_resident(), "re-resident after decode");
  auto ens = cuda_vae.ensure_device_resident();
  check(ens.has_value(), "ensure_device_resident idempotent");

  // ---- auto tiling grid selection ----
  {
    auto auto_cfg = tiny_cfg(true);
    auto_cfg.tile_rows = 0;
    auto_cfg.tile_cols = 0;
    auto_cfg.tile_cache_budget_bytes = 1024ll * 1024;
    auto av = wan::WanVae::from_tensors(make_weights(auto_cfg, 777), auto_cfg);
    check(av.has_value(), "auto-grid load");
    if (av) {
      const int64_t AHL = 6, AWL = 8;
      const auto lat_a = make_latent(z, 2, AHL, AWL, 606);
      auto d = (*av)->decode(lat_a, 2, AHL, AWL);
      check(d.has_value(), "auto-grid decode ok");
      if (d) check(all_finite(*d), "auto-grid decode finite");
      const auto st = (*av)->last_stats();
      check(st.tile_count > 1, "auto-grid chooses >1 tile, got " +
                                   std::to_string(st.tile_count));
      std::cout << "auto grid tile_count=" << st.tile_count
                << " peak=" << (st.peak_device_bytes / (1024.0 * 1024.0))
                << " MiB\n";
      // Tiled equals explicit 1x1 on the same latent.
      auto flat_cfg = auto_cfg;
      flat_cfg.tile_rows = 1;
      flat_cfg.tile_cols = 1;
      auto fv = wan::WanVae::from_tensors(make_weights(flat_cfg, 777), flat_cfg);
      if (fv) {
        auto df = (*fv)->decode(lat_a, 2, AHL, AWL);
        check(df.has_value() && d.has_value(), "flat decode ok");
        if (df && d) {
          auto dd = compare(*d, *df);
          check(dd.finite && dd.max_abs < 3e-3,
                "auto-grid vs 1x1 max_abs=" + std::to_string(dd.max_abs));
        }
      }
    }
  }

  // ---- 480p / 720p spatial peak-VRAM smoke (tiny channels) ----
  {
    const auto smoke_cfg = tiny_cfg(true);
    const auto w = make_weights(smoke_cfg, 777);
    auto small_cfg = smoke_cfg;
    small_cfg.tile_rows = 0;
    small_cfg.tile_cols = 0;
    small_cfg.tile_cache_budget_bytes = 8ll * 1024 * 1024;
    auto sv = wan::WanVae::from_tensors(w, small_cfg);
    check(sv.has_value(), "smoke load");
    if (sv) {
      for (auto [Hl, Wl, label] : std::vector<std::tuple<int64_t, int64_t, const char*>>{
               {30, 52, "480p"}, {45, 80, "720p"}}) {
        const auto lat = make_latent(z, 2, Hl, Wl, 404);
        auto d = (*sv)->decode(lat, 2, Hl, Wl);
        const auto st = (*sv)->last_stats();
        check(d.has_value(), std::string(label) + " decode ok");
        if (d) {
          check(all_finite(*d), std::string(label) + " decode finite");
          check(d->size() ==
                    static_cast<size_t>(3 * 5 * 16 * Hl * 16 * Wl),
                std::string(label) + " shape");
        }
        check(st.tile_count > 1, std::string(label) + " tiled");
        check(st.peak_device_bytes < 2048ll * 1024 * 1024,
              std::string(label) + " peak < 2 GiB, got " +
                  std::to_string(st.peak_device_bytes / (1024.0 * 1024.0)) +
                  " MiB");
        std::cout << label << ": tiles=" << st.tile_count
                  << " peak_device="
                  << (st.peak_device_bytes / (1024.0 * 1024.0)) << " MiB\n";
      }
    }
  }

  // ---- Wan2.1 480p/720p tiled peak-VRAM smoke (tiny channels) ----
  {
    auto p1s_cfg = tiny_cfg(true);
    p1s_cfg.patch = 1;
    p1s_cfg.tile_rows = 0;
    p1s_cfg.tile_cols = 0;
    p1s_cfg.tile_cache_budget_bytes = 8ll * 1024 * 1024;
    auto sw = make_weights(p1s_cfg, 777);
    auto sv = wan::WanVae::from_tensors(sw, p1s_cfg);
    check(sv.has_value(), "Wan2.1 smoke load");
    if (sv) {
      for (auto [Hl, Wl, label] :
           std::vector<std::tuple<int64_t, int64_t, const char*>>{
               {60, 104, "Wan2.1 480p"}, {88, 160, "Wan2.1 720p"}}) {
        const auto lat = make_latent(4, 2, Hl, Wl, 405);
        auto d = (*sv)->decode(lat, 2, Hl, Wl);
        const auto st = (*sv)->last_stats();
        check(d.has_value(), std::string(label) + " decode ok");
        if (d) {
          check(all_finite(*d), std::string(label) + " decode finite");
          check(d->size() ==
                    static_cast<size_t>(3 * 5 * 8 * Hl * 8 * Wl),
                std::string(label) + " shape");
        }
        check(st.tile_count > 1, std::string(label) + " tiled");
        check(st.peak_device_bytes < 200ll * 1024 * 1024,
              std::string(label) + " peak < 200 MiB, got " +
                  std::to_string(st.peak_device_bytes / (1024.0 * 1024.0)) +
                  " MiB");
        std::cout << label << ": tiles=" << st.tile_count
                  << " peak_device="
                  << (st.peak_device_bytes / (1024.0 * 1024.0)) << " MiB\n";
      }
    }
  }

  // ---- optional real-checkpoint smoke ----
  if (const char* vae_path = std::getenv("SONICBOOM_WAN_VAE_PTH");
      vae_path && *vae_path) {
    wan::WanVaeConfig real;
    real.dim = 160;
    real.dec_dim = 256;
    real.z_dim = 48;
    real.num_res_blocks = 2;
    real.temperal_downsample = {0, 1, 1};
    real.use_cuda = true;
    auto rv = wan::WanVae::load(vae_path, real);
    check(rv.has_value(), "real CUDA VAE load");
    if (rv) {
      const auto lat = make_latent(48, 1, 2, 2, 505);
      auto d = (*rv)->decode(lat, 1, 2, 2);
      check(d.has_value(), "real CUDA decode");
      if (d) {
        check(d->size() == static_cast<size_t>(3 * 1 * 32 * 32),
              "real CUDA decode shape");
        check(all_finite(*d), "real CUDA decode finite");
      }
      real.use_cuda = false;
      auto rvc = wan::WanVae::load(vae_path, real);
      check(rvc.has_value(), "real CPU VAE load for parity");
      if (rvc && d) {
        auto dref = (*rvc)->decode(lat, 1, 2, 2);
        check(dref.has_value(), "real CPU decode");
        if (dref) {
          auto dd = compare(*d, *dref);
          check(dd.finite && dd.rel_l2 < 2e-2,
                "real CUDA vs CPU rel_l2=" + std::to_string(dd.rel_l2) +
                    " max_abs=" + std::to_string(dd.max_abs));
        }
      }
      const auto st = (*rv)->last_stats();
      check(st.peak_device_bytes < 2048ll * 1024 * 1024,
            "real CUDA decode peak < 2 GiB");
      std::cout << "real VAE CUDA peak_device="
                << (st.peak_device_bytes / (1024.0 * 1024.0)) << " MiB\n";
      std::vector<float> im(3 * 32 * 32);
      for (size_t i = 0; i < im.size(); ++i) im[i] = 0.1f;
      auto e = (*rv)->encode(im, 32, 32);
      check(e.has_value() && all_finite(*e), "real CUDA encode");
    }
  }

  // ---- optional real Wan2.1 16-ch checkpoint smoke ----
  if (const char* vae_path = std::getenv("SONICBOOM_WAN21_VAE_PTH");
      vae_path && *vae_path) {
    wan::WanVaeConfig auto_cfg;
    auto_cfg.use_cuda = true;
    auto_cfg.tile_rows = 0;
    auto_cfg.tile_cols = 0;
    auto_cfg.tile_cache_budget_bytes = 64ll * 1024 * 1024;
    auto rv = wan::WanVae::load(vae_path, auto_cfg);
    check(rv.has_value(), "Wan2.1 real CUDA VAE load");
    if (!rv) std::cerr << rv.error() << "\n";
    if (rv) {
      check((*rv)->config().z_dim == 16 && (*rv)->config().patch == 1,
            "Wan2.1 real auto-detected");
      const auto lat = make_latent(16, 1, 2, 2, 506);
      auto d = (*rv)->decode(lat, 1, 2, 2);
      check(d.has_value(), "Wan2.1 real CUDA decode");
      if (d) {
        check(d->size() == static_cast<size_t>(3 * 1 * 16 * 16),
              "Wan2.1 real CUDA decode shape");
        check(all_finite(*d), "Wan2.1 real CUDA decode finite");
      }
      auto_cfg.use_cuda = false;
      auto rvc = wan::WanVae::load(vae_path, auto_cfg);
      check(rvc.has_value(), "Wan2.1 real CPU load");
      if (rvc && d) {
        auto dref = (*rvc)->decode(lat, 1, 2, 2);
        check(dref.has_value(), "Wan2.1 real CPU decode");
        if (dref) {
          auto dd = compare(*d, *dref);
          check(dd.finite && dd.rel_l2 < 2e-2,
                "Wan2.1 real CUDA vs CPU rel_l2=" + std::to_string(dd.rel_l2) +
                    " max_abs=" + std::to_string(dd.max_abs));
        }
      }
      std::vector<float> im(3 * 16 * 16);
      for (size_t i = 0; i < im.size(); ++i)
        im[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 10.f;
      auto e = (*rv)->encode(im, 16, 16);
      check(e.has_value() && all_finite(*e), "Wan2.1 real CUDA encode");
      if (rvc && e) {
        auto eref = (*rvc)->encode(im, 16, 16);
        check(eref.has_value(), "Wan2.1 real CPU encode");
        if (eref) {
          auto de = compare(*e, *eref);
          check(de.finite && de.rel_l2 < 2e-2,
                "Wan2.1 real encode CUDA vs CPU rel_l2=" +
                    std::to_string(de.rel_l2) + " max_abs=" +
                    std::to_string(de.max_abs));
        }
      }
      // 480p / 720p real-channel tiled decode peak VRAM.
      for (auto [Hl, Wl, label] :
           std::vector<std::tuple<int64_t, int64_t, const char*>>{
               {60, 104, "Wan2.1 real 480p"}, {88, 160, "Wan2.1 real 720p"}}) {
        const auto blat = make_latent(16, 1, Hl, Wl, 507);
        auto bd = (*rv)->decode(blat, 1, Hl, Wl);
        const auto st = (*rv)->last_stats();
        check(bd.has_value(), std::string(label) + " decode ok");
        if (bd) {
          check(bd->size() == static_cast<size_t>(3 * 1 * 8 * Hl * 8 * Wl),
                std::string(label) + " shape");
          check(all_finite(*bd), std::string(label) + " decode finite");
        }
        check(st.tile_count > 1, std::string(label) + " tiled");
        check(st.peak_device_bytes < 200ll * 1024 * 1024,
              std::string(label) + " peak < 200 MiB, got " +
                  std::to_string(st.peak_device_bytes / (1024.0 * 1024.0)) +
                  " MiB");
        std::cout << label << ": tiles=" << st.tile_count
                  << " peak_device="
                  << (st.peak_device_bytes / (1024.0 * 1024.0)) << " MiB\n";
      }
    }
  }

  if (failures == 0) {
    std::cout << "test_wan_vae_cuda: OK\n";
    return 0;
  }
  std::cerr << "test_wan_vae_cuda: " << failures << " failure(s)\n";
  return 1;
}
