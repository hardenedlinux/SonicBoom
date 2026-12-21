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

// Wan2.2-TI2V-5B pipeline tests: FlowUniPC schedule and solver properties
// (exact-velocity recovery for both solver orders and the terminal step),
// best_output_size, Lanczos-3 image preparation against Pillow values, and a
// tiny synthetic DiT + VAE pipeline exercising sample()/decode()/encode_image
// (CFG determinism, frame-0 re-injection, cancellation, error handling) plus
// the validation-only paths of t2v()/i2v() (no synthetic UMT5 checkpoint).

#include <sonicboom/model/wan_pipeline.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../../core/src/model/wan_vae_layout.h"

namespace wan = sonicboom::wan;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

bool near(float got, double want, double tol) {
  return std::fabs(static_cast<double>(got) - want) <= tol;
}

// ---- tiny synthetic DiT checkpoint (same layout as test_wan_dit) ----

uint32_t fnv1a(const std::string& s) {
  uint32_t h = 2166136261u;
  for (unsigned char c : s) h = (h ^ c) * 16777619u;
  return h;
}

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t next() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float v(double amp, double center) {
    return static_cast<float>(center +
                              amp * (double(next()) / 2147483648.0 - 1.0));
  }
};

struct TensorGen {
  std::string name;
  std::vector<uint64_t> shape;
  uint64_t elements = 1;
  double amp = 0.2, center = 0.0;
};

std::vector<TensorGen> make_dit_tensors(int64_t in_dim = 2,
                                        int64_t out_dim = 2) {
  std::vector<TensorGen> t;
  auto add = [&](std::string name, std::vector<uint64_t> shape, double amp,
                 double center = 0.0) {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    t.push_back({std::move(name), std::move(shape), n, amp, center});
  };
  add("time_embedding.0.weight", {12, 4}, 0.2);
  add("time_embedding.0.bias", {12}, 0.05);
  add("time_embedding.2.weight", {12, 12}, 0.2);
  add("time_embedding.2.bias", {12}, 0.05);
  add("time_projection.1.weight", {72, 12}, 0.2);
  add("time_projection.1.bias", {72}, 0.05);
  add("text_embedding.0.weight", {12, 4}, 0.2);
  add("text_embedding.0.bias", {12}, 0.05);
  add("text_embedding.2.weight", {12, 12}, 0.2);
  add("text_embedding.2.bias", {12}, 0.05);
  add("patch_embedding.weight", {12, uint64_t(in_dim), 1, 2, 2}, 0.2);
  add("patch_embedding.bias", {12}, 0.05);
  add("head.head.weight", {uint64_t(out_dim * 4), 12}, 0.2);
  add("head.head.bias", {uint64_t(out_dim * 4)}, 0.05);
  add("head.modulation", {1, 2, 12}, 0.1);
  for (int l = 0; l < 2; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    for (const char* nm :
         {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"}) {
      add(p + nm + ".weight", {12, 12}, 0.2);
      add(p + nm + ".bias", {12}, 0.05);
    }
    for (const char* nm :
         {"self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q",
          "cross_attn.norm_k", "norm3"})
      add(p + nm + ".weight", {12}, 0.1, 1.0);
    add(p + "norm3.bias", {12}, 0.05);
    add(p + "ffn.0.weight", {16, 12}, 0.2);
    add(p + "ffn.0.bias", {16}, 0.05);
    add(p + "ffn.2.weight", {12, 16}, 0.2);
    add(p + "ffn.2.bias", {12}, 0.05);
    add(p + "modulation", {1, 6, 12}, 0.1);
  }
  return t;
}

void write_le(uint32_t v, std::string& out) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}

bool write_dit_checkpoint(const fs::path& dir, int64_t in_dim = 2,
                          int64_t out_dim = 2) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) return false;
  const auto tensors = make_dit_tensors(in_dim, out_dim);
  std::ostringstream header;
  header << "{";
  std::string body;
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    Lcg rng(fnv1a("wan-pipeline-test:" + t.name));
    const uint64_t bytes = t.elements * 4;
    if (i) header << ",";
    header << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) {
      if (d) header << ",";
      header << t.shape[d];
    }
    header << "],\"data_offsets\":[" << offset << "," << offset + bytes << "]}";
    for (uint64_t e = 0; e < t.elements; ++e) {
      const float v = rng.v(t.amp, t.center);
      uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      write_le(bits, body);
    }
    offset += bytes;
  }
  header << "}";
  std::string h = header.str();
  while (h.size() % 8 != 0) h.push_back(' ');
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  if (!out) return false;
  const uint64_t hlen = h.size();
  for (int i = 0; i < 8; ++i)
    out.put(static_cast<char>((hlen >> (8 * i)) & 0xff));
  out.write(h.data(), static_cast<std::streamsize>(h.size()));
  out.write(body.data(), static_cast<std::streamsize>(body.size()));
  if (!out) return false;
  std::ofstream idx(dir / "diffusion_pytorch_model.safetensors.index.json");
  idx << "{\"metadata\":{},\"weight_map\":{";
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i) idx << ",";
    idx << "\"" << tensors[i].name << "\":\"model.safetensors\"";
  }
  idx << "}}";
  if (!idx) return false;
  std::ofstream cfg(dir / "config.json");
  cfg << "{\"dim\":12,\"ffn_dim\":16,\"num_heads\":2,\"num_layers\":2,"
         "\"in_dim\":" << in_dim << ",\"out_dim\":" << out_dim
      << ",\"text_dim\":4,\"freq_dim\":4,"
         "\"text_len\":6,\"eps\":1e-6,\"patch_size\":[1,2,2]}";
  return static_cast<bool>(cfg);
}

uint64_t lcg64(uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return s >> 11;
}

std::vector<std::pair<std::string, wan::WanVaeTensor>> make_vae_weights(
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
    const bool is_gamma =
        spec.name.size() >= 6 &&
        spec.name.compare(spec.name.size() - 6, 6, ".gamma") == 0;
    const bool is_bias =
        spec.name.size() >= 5 &&
        spec.name.compare(spec.name.size() - 5, 5, ".bias") == 0;
    for (int64_t i = 0; i < n; ++i) {
      const double u =
          static_cast<double>(lcg64(s)) / static_cast<double>(1ull << 53);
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
  for (float x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

wan::WanTextStates make_text(int64_t tokens, int64_t dim, uint64_t seed) {
  wan::WanTextStates st;
  st.tokens = tokens;
  st.dim = dim;
  st.values.resize(static_cast<size_t>(tokens * dim));
  uint64_t s = seed;
  for (float& v : st.values)
    v = static_cast<float>((static_cast<double>(lcg64(s)) /
                            static_cast<double>(1ull << 53)) -
                           0.5) *
        2.0f;
  return st;
}

// Runs the exact-velocity trajectory x(sigma) = x0 + sigma * eps through the
// solver and checks every intermediate latent against the closed form.
void run_exact_velocity(wan::FlowUniPC& sched, int64_t steps, float shift,
                        double tol) {
  sched.set_timesteps(steps, shift);
  const auto& sigmas = sched.sigmas();
  const size_t n = 6;
  const float x0[6] = {-1.2f, 0.3f, 0.7f, -0.1f, 2.0f, 0.0f};
  const float eps[6] = {0.5f, -0.8f, 0.25f, 1.1f, -0.3f, 0.9f};
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = x0[i] + sigmas[0] * eps[i];
  std::vector<float> x_start = x;
  for (int64_t k = 0; k < steps; ++k) {
    const float sigma = sigmas[static_cast<size_t>(k)];
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (x[i] - x0[i]) / sigma;
    std::vector<float> next = sched.step(v, x);
    const float s_next = sigmas[static_cast<size_t>(k + 1)];
    double maxd = 0.0;
    for (size_t i = 0; i < n; ++i) {
      maxd = std::max(
          maxd, std::fabs(static_cast<double>(next[i]) -
                          (static_cast<double>(x0[i]) +
                           static_cast<double>(s_next) * eps[i])));
    }
    if (maxd > tol) {
      check(false, "exact velocity steps=" + std::to_string(steps) +
                       " shift=" + std::to_string(shift) + " step=" +
                       std::to_string(k) + " max_abs=" + std::to_string(maxd));
      return;
    }
    x = std::move(next);
  }
  check(sched.step_index() == steps, "step_index reaches steps");
  // Terminal result is x0 (sigma = 0).
  for (size_t i = 0; i < n; ++i)
    if (std::fabs(static_cast<double>(x[i]) - x0[i]) > tol) {
      check(false, "terminal latent equals x0");
      return;
    }
  // Feeding the same schedule again starts fresh from x_start
  (void)x_start;
}

}  // namespace

int main() {
  // ---- schedule ----
  {
    auto s40 = wan::wan_flow_schedule(40, 5.0f);
    check(s40.sigmas.size() == 41, "40-step sigmas size 41");
    check(s40.timesteps.size() == 40, "40-step timesteps size 40");
    if (s40.sigmas.size() == 41 && s40.timesteps.size() == 40) {
      check(near(s40.sigmas.front(), 0.999799842450943, 1e-7),
            "40-step sigma[0]");
      check(near(s40.sigmas.back(), 0.0, 0.0), "terminal sigma is 0");
      check(s40.timesteps.front() == 999.0f, "first timestep 999");
      check(s40.timesteps.back() == 113.0f, "last timestep 113");
      bool decreasing = true;
      for (size_t i = 0; i + 1 < 40; ++i)
        if (!(s40.sigmas[i] > s40.sigmas[i + 1])) decreasing = false;
      check(decreasing, "sigmas strictly decreasing");
      bool ts_decreasing = true;
      for (size_t i = 0; i + 1 < 40; ++i)
        if (!(s40.timesteps[i] >= s40.timesteps[i + 1])) ts_decreasing = false;
      check(ts_decreasing, "timesteps non-increasing");
    }
    auto s50 = wan::wan_flow_schedule(50, 5.0f);
    check(s50.timesteps.size() == 50 && s50.timesteps.front() == 999.0f &&
              s50.timesteps.back() == 92.0f,
          "50-step schedule ends at 92");
    auto s2 = wan::wan_flow_schedule(2, 5.0f);
    check(s2.timesteps.size() == 2 && s2.timesteps[0] == 999.0f &&
              s2.timesteps[1] == 833.0f,
          "2-step schedule [999, 833]");
    auto s5 = wan::wan_flow_schedule(5, 5.0f);
    check(s5.timesteps.size() == 5 && s5.timesteps.back() == 555.0f,
          "5-step schedule ends at 555");
    auto s3 = wan::wan_flow_schedule(3, 1.0f);
    check(s3.timesteps.size() == 3 && s3.timesteps.front() == 999.0f &&
              s3.timesteps.back() == 333.0f &&
              near(s3.sigmas.front(), 0.9990000128746033, 1e-7),
          "shift=1 schedule");
    auto bad = wan::wan_flow_schedule(0, 5.0f);
    check(bad.sigmas.empty() && bad.timesteps.empty(),
          "zero steps yields empty schedule");
  }

  // ---- FlowUniPC exact-velocity recovery ----
  {
    for (int64_t steps : {1, 2, 3, 5, 40}) {
      for (float shift : {5.0f, 3.0f}) {
        wan::FlowUniPC sched;
        const double tol = steps >= 40 ? 4e-4 : 2e-4;
        run_exact_velocity(sched, steps, shift, tol);
      }
    }
    // History reset: a second run with the same schedule matches.
    wan::FlowUniPC sched;
    sched.set_timesteps(5, 5.0f);
    const float x0[4] = {-0.5f, 0.25f, 1.0f, 0.0f};
    const float eps[4] = {0.7f, -0.4f, 0.2f, 0.9f};
    std::vector<float> x(4);
    for (int i = 0; i < 4; ++i)
      x[i] = x0[i] + sched.sigmas()[0] * eps[i];
    for (int k = 0; k < 5; ++k) {
      std::vector<float> v(4);
      for (int i = 0; i < 4; ++i)
        v[i] = (x[i] - x0[i]) / sched.sigmas()[static_cast<size_t>(k)];
      x = sched.step(v, x);
    }
    sched.set_timesteps(5, 5.0f);
    check(sched.step_index() == 0, "set_timesteps resets step_index");
    std::vector<float> x2(4);
    for (int i = 0; i < 4; ++i)
      x2[i] = x0[i] + sched.sigmas()[0] * eps[i];
    for (int k = 0; k < 5; ++k) {
      std::vector<float> v(4);
      for (int i = 0; i < 4; ++i)
        v[i] = (x2[i] - x0[i]) / sched.sigmas()[static_cast<size_t>(k)];
      x2 = sched.step(v, x2);
    }
    check(x == x2, "solver determinism across reset");
    // Zero velocity: every step leaves the latent unchanged.
    sched.set_timesteps(5, 5.0f);
    std::vector<float> z = {0.3f, -1.1f, 0.0f, 2.5f};
    const std::vector<float> zero(4, 0.0f);
    for (int k = 0; k < 5; ++k) {
      std::vector<float> next = sched.step(zero, z);
      double maxd = 0.0;
      for (int i = 0; i < 4; ++i)
        maxd = std::max(maxd, std::fabs(double(next[i]) - z[i]));
      check(maxd < 1e-5, "zero velocity keeps sample at step " +
                             std::to_string(k));
    }
    // Past the end the solver returns zeros of the right size.
    std::vector<float> past = sched.step(zero, z);
    check(past.size() == 4 && past[0] == 0.0f && past[3] == 0.0f,
          "step past end returns zeros");
  }

  // ---- best_output_size ----
  {
    struct Case {
      int64_t w, h, ow, oh;
    };
    const Case cases[] = {
        {1280, 720, 1248, 704}, {720, 1280, 704, 1248},
        {1000, 600, 1216, 736}, {512, 512, 960, 928},
        {1024, 768, 1088, 800}, {640, 480, 1088, 800},
        {1280, 704, 1280, 704}, {704, 1280, 704, 1280},
        {333, 500, 768, 1152},  {1920, 1080, 1248, 704},
    };
    for (const auto& c : cases) {
      auto [ow, oh] = wan::wan_best_output_size(c.w, c.h, 32, 32, 704 * 1280);
      check(ow == c.ow && oh == c.oh,
            "best_output_size " + std::to_string(c.w) + "x" +
                std::to_string(c.h) + " -> " + std::to_string(ow) + "x" +
                std::to_string(oh));
      check(ow % 32 == 0 && oh % 32 == 0 && ow * oh <= 704 * 1280,
            "best_output_size constraints");
    }
    auto [ow0, oh0] = wan::wan_best_output_size(0, 100);
    check(ow0 == 0 && oh0 == 0, "best_output_size rejects zero width");
  }

  // ---- wan_default_negative_prompt ----
  {
    const std::string neg = wan::wan_default_negative_prompt();
    check(neg.find("色调艳丽") != std::string::npos &&
              neg.find("倒着走") != std::string::npos,
          "default negative prompt");
  }

  // ---- wan_prepare_i2v_image ----
  {
    // Identity.
    wan::WanImage img;
    img.channels = 3;
    img.height = 48;
    img.width = 64;
    img.values.resize(static_cast<size_t>(3 * 48 * 64));
    uint64_t s = 7;
    for (float& v : img.values)
      v = static_cast<float>(2.0 * (double(lcg64(s)) / double(1ull << 53)) -
                             1.0);
    auto same = wan::wan_prepare_i2v_image(img, 64, 48);
    check(same.has_value() && same->height == 48 && same->width == 64 &&
              same->values == img.values,
          "prepare identity");

    // Constant image stays constant through Lanczos resize.
    wan::WanImage cst;
    cst.channels = 3;
    cst.height = 24;
    cst.width = 32;
    cst.values.assign(static_cast<size_t>(3 * 24 * 32), 0.37f);
    auto up = wan::wan_prepare_i2v_image(cst, 64, 48);
    check(up.has_value(), "prepare constant ok");
    if (up) {
      double maxd = 0.0;
      for (float v : up->values)
        maxd = std::max(maxd, std::fabs(double(v) - 0.37));
      check(maxd < 1e-4, "constant preserved, max_abs=" +
                             std::to_string(maxd));
    }

    // Pillow Lanczos-3 golden: 7x5 -> 8x6 (scale 1.2, no crop). The expected
    // values were produced by Pillow Image.resize(..., Image.LANCZOS) from
    // the same 8-bit pattern (tolerance covers Pillow's uint8 quantization).
    {
      wan::WanImage small;
      small.channels = 3;
      small.height = 5;
      small.width = 7;
      small.values.resize(static_cast<size_t>(3 * 5 * 7));
      auto norm = [](int v) {
        return static_cast<float>(static_cast<double>(v) / 255.0 * 2.0 - 1.0);
      };
      for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 7; ++x) {
          small.values[static_cast<size_t>(0 * 35 + y * 7 + x)] =
              norm((x * 37 + y * 11) % 256);
          small.values[static_cast<size_t>(1 * 35 + y * 7 + x)] =
              norm((x * 13 + y * 53) % 256);
          small.values[static_cast<size_t>(2 * 35 + y * 7 + x)] =
              norm((x * 7 + y * 29) % 256);
        }
      }
      auto out = wan::wan_prepare_i2v_image(small, 8, 6);
      check(out.has_value(), "prepare small ok");
      if (out) {
        check(out->height == 6 && out->width == 8 &&
                  out->values.size() == static_cast<size_t>(3 * 6 * 8),
              "prepare small shape");
        check(all_finite(out->values), "prepare small finite");
        struct Sample {
          int x, y;
          float r, g, b;
        };
        const Sample samples[] = {
            {0, 0, -1.0f, -1.0f, -1.0f},
            {1, 0, -0.780392f, -0.937255f, -0.968627f},
            {7, 5, -1.0f, -0.819608f, 0.247059f},
            {3, 2, -0.113725f, -0.058824f, -0.482353f},
            {4, 3, 0.207843f, 0.435294f, -0.278431f},
            {7, 0, 0.749020f, -0.403922f, -0.678431f},
            {0, 5, -0.662745f, 0.678431f, -0.082353f},
        };
        for (const auto& sm : samples) {
          const size_t idx =
              static_cast<size_t>(sm.y * 8 + sm.x);
          const float got[3] = {out->values[idx],
                                out->values[48 + idx],
                                out->values[96 + idx]};
          const float want[3] = {sm.r, sm.g, sm.b};
          for (int c = 0; c < 3; ++c)
            check(std::fabs(static_cast<double>(got[c] - want[c])) < 0.02,
                  "PIL golden (" + std::to_string(sm.x) + "," +
                      std::to_string(sm.y) + ") c" + std::to_string(c) +
                      " got " + std::to_string(got[c]) + " want " +
                      std::to_string(want[c]));
        }
      }
    }

    // Center crop: 64x48 -> 32x32 resizes to 43x32 then crops 5..37.
    {
      wan::WanImage ramp;
      ramp.channels = 3;
      ramp.height = 48;
      ramp.width = 64;
      ramp.values.resize(static_cast<size_t>(3 * 48 * 64));
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 48; ++y)
          for (int x = 0; x < 64; ++x)
            ramp.values[static_cast<size_t>((c * 48 + y) * 64 + x)] =
                static_cast<float>(2.0 * x / 63.0 - 1.0);
      auto out = wan::wan_prepare_i2v_image(ramp, 32, 32);
      check(out.has_value() && out->height == 32 && out->width == 32,
            "prepare crop shape");
      if (out) {
        check(all_finite(out->values), "prepare crop finite");
        bool in_range = true;
        for (float v : out->values)
          if (v < -1.0f - 1e-6f || v > 1.0f + 1e-6f) in_range = false;
        check(in_range, "prepare crop in [-1,1]");
        const float left = out->values[0];
        const float right =
            out->values[static_cast<size_t>(31)];
        check(left < 0.0f && right > 0.0f &&
                  left > -0.95f && right < 0.95f,
              "prepare crop removes ramp endpoints");
        auto again = wan::wan_prepare_i2v_image(ramp, 32, 32);
        check(again.has_value() && again->values == out->values,
              "prepare deterministic");
      }
    }

    // Error handling.
    {
      wan::WanImage bad = img;
      bad.channels = 4;
      bad.values.resize(static_cast<size_t>(4 * 48 * 64));
      check(!wan::wan_prepare_i2v_image(bad, 64, 48).has_value(),
            "prepare rejects non-RGB");
      check(!wan::wan_prepare_i2v_image(img, 0, 48).has_value(),
            "prepare rejects zero output");
      bad = img;
      bad.values.pop_back();
      check(!wan::wan_prepare_i2v_image(bad, 64, 48).has_value(),
            "prepare rejects size mismatch");
    }
  }

  // ---- synthetic pipeline ----
  const fs::path dit_dir =
      fs::temp_directory_path() / "sonicboom-test-wan-pipeline-dit";
  if (!write_dit_checkpoint(dit_dir)) {
    std::cerr << "cannot write synthetic DiT checkpoint\n";
    return 1;
  }
  auto dit = wan::WanDiffusionTransformer::load(dit_dir);
  if (!dit) {
    std::cerr << "synthetic DiT load failed: " << dit.error() << "\n";
    fs::remove_all(dit_dir);
    return 1;
  }
  wan::WanVaeConfig vcfg;
  vcfg.dim = 4;
  vcfg.dec_dim = 8;
  vcfg.z_dim = 2;
  vcfg.dim_mult = {1, 2, 4, 4};
  vcfg.num_res_blocks = 2;
  vcfg.temperal_downsample = {0, 1, 1};
  vcfg.use_cuda = false;
  auto vae = wan::WanVae::from_tensors(make_vae_weights(vcfg, 12345), vcfg);
  if (!vae) {
    std::cerr << "synthetic VAE load failed: " << vae.error() << "\n";
    fs::remove_all(dit_dir);
    return 1;
  }
  auto pipe = wan::WanPipeline::from_components(std::move(*dit),
                                                std::move(*vae));
  check(!pipe->has_text(), "pipeline without text");
  check(!pipe->uses_cuda_dit(), "from_components CPU DiT");
  check(pipe->dit_config().in_dim == 2 && pipe->vae_config().z_dim == 2,
        "pipeline configs exposed");
  check(pipe->stage_summary().find("wan.dit") != std::string::npos,
        "stage summary names wan.dit");
  check(!pipe->encode_text("hello").has_value(),
        "encode_text requires text encoder");

  // encode_image / decode.
  {
    wan::WanImage im;
    im.channels = 3;
    im.height = 32;
    im.width = 32;
    im.values.resize(static_cast<size_t>(3 * 32 * 32));
    uint64_t s = 55;
    for (float& v : im.values)
      v = static_cast<float>(
          2.0 * (double(lcg64(s)) / double(1ull << 53)) - 1.0);
    auto z1 = pipe->encode_image(im);
    check(z1.has_value(), "encode_image ok");
    if (z1) {
      check(z1->channels == 2 && z1->frames == 1 && z1->height == 2 &&
                z1->width == 2 && z1->count() == 8,
            "encode_image geometry");
      check(all_finite(z1->values), "encode_image finite");
      auto z2 = pipe->encode_image(im);
      check(z2.has_value() && *z2->values.data() == *z1->values.data() &&
                z2->values == z1->values,
            "encode_image deterministic");
    }
    wan::WanLatent lat;
    lat.channels = 2;
    lat.frames = 2;
    lat.height = 2;
    lat.width = 2;
    s = 77;
    lat.values.resize(static_cast<size_t>(lat.count()));
    for (float& v : lat.values)
      v = static_cast<float>(
          2.0 * (double(lcg64(s)) / double(1ull << 53)) - 1.0);
    wan::WanSampleStats st{};
    auto vid = pipe->decode(lat, &st);
    check(vid.has_value(), "decode ok");
    if (vid) {
      check(vid->channels == 3 && vid->frames == 5 && vid->height == 32 &&
                vid->width == 32,
            "decode geometry");
      check(all_finite(vid->values), "decode finite");
      double mn = 10.0, mx = -10.0;
      for (float v : vid->values) {
        mn = std::min(mn, double(v));
        mx = std::max(mx, double(v));
      }
      check(mn >= -1.0 && mx <= 1.0 && mx > mn, "decode clamped non-constant");
      check(st.vae_tile_count >= 1, "decode reports tile count");
      auto vid2 = pipe->decode(lat, nullptr);
      check(vid2.has_value() && vid2->values == vid->values,
            "decode deterministic");
      check(pipe->stage_summary().find("wan.vae") != std::string::npos,
            "stage summary names wan.vae");
    }
    check(!pipe->decode(wan::WanLatent{2, 0, 2, 2, {}}).has_value(),
          "decode rejects zero frames");
    wan::WanLatent bad = lat;
    bad.channels = 3;
    check(!pipe->decode(bad).has_value(), "decode rejects channel mismatch");
    wan::WanImage bad_img = im;
    bad_img.height = 30;
    bad_img.values.resize(static_cast<size_t>(3 * 30 * 32));
    check(!pipe->encode_image(bad_img).has_value(),
          "encode_image rejects non-16-multiple height");
  }

  // sample() + decode() with synthetic components.
  {
    wan::WanLatent init;
    init.channels = 2;
    init.frames = 3;
    init.height = 2;
    init.width = 2;
    init.values.resize(static_cast<size_t>(init.count()));
    uint64_t s = 99;
    for (float& v : init.values)
      v = static_cast<float>(
          1.5 * (double(lcg64(s)) / double(1ull << 53) - 0.5));
    const wan::WanTextStates cond = make_text(2, 4, 1001);
    const wan::WanTextStates uncond = make_text(2, 4, 2002);
    wan::WanPipelineConfig cfg;
    cfg.steps = 4;
    cfg.shift = 5.0f;
    cfg.guide_scale = 5.0f;
    const std::vector<float> mask = {0.0f, 1.0f, 1.0f};

    wan::WanSampleStats st{};
    std::vector<wan::WanLatent> trace;
    auto out = pipe->sample(init, cond, uncond, cfg, mask, &st, {}, &trace);
    check(out.has_value(), "sample ok");
    if (out) {
      check(st.forwards == 8, "sample runs 2 CFG forwards per step");
      check(st.sample_seconds >= 0.0, "sample timing recorded");
      check(trace.size() == 4, "trace has one entry per step");
      check(trace.back().values == out->values,
            "trace last entry equals sample output");
      // Frame 0 stays exactly the injected initial frame at every step.
      const int64_t frame_stride = init.height * init.width;
      const int64_t channel_stride = init.frames * frame_stride;
      bool frame0_exact = true;
      for (const auto& t : trace) {
        for (int64_t c = 0; c < init.channels; ++c) {
          for (int64_t i = 0; i < frame_stride; ++i) {
            if (t.values[static_cast<size_t>(c * channel_stride + i)] !=
                init.values[static_cast<size_t>(c * channel_stride + i)])
              frame0_exact = false;
          }
        }
      }
      check(frame0_exact, "masked frame 0 re-injected exactly after each step");
      // Free frames change.
      double diff = 0.0;
      for (int64_t c = 0; c < init.channels; ++c)
        for (int64_t i = frame_stride; i < channel_stride; ++i)
          diff += std::fabs(double(out->values[static_cast<size_t>(
              c * channel_stride + i)]) -
                            double(init.values[static_cast<size_t>(
                                c * channel_stride + i)]));
      check(diff > 1e-6, "unmasked frames move");
      // Determinism.
      auto again = pipe->sample(init, cond, uncond, cfg, mask, nullptr);
      check(again.has_value() && again->values == out->values,
            "sample deterministic");
      // CFG changes the result.
      wan::WanPipelineConfig cfg0 = cfg;
      cfg0.guide_scale = 0.0f;
      auto unguided = pipe->sample(init, cond, uncond, cfg0, mask, nullptr);
      check(unguided.has_value() && unguided->values != out->values,
            "guide_scale changes the sample");
      // Decode the final latent.
      auto vid = pipe->decode(*out);
      check(vid.has_value() && vid->frames == 9 &&
                vid->height == 32 && vid->width == 32,
            "pipeline decode geometry");
      if (vid) check(all_finite(vid->values), "pipeline decode finite");
    }

    // Empty mask behaves as all-ones (no re-injection).
    {
      auto free = pipe->sample(init, cond, uncond, cfg, {}, nullptr);
      auto masked = pipe->sample(init, cond, uncond, cfg, mask, nullptr);
      check(free.has_value() && masked.has_value() &&
                free->values != masked->values,
            "frame mask changes the sample");
    }

    // Cancellation.
    {
      auto cancelled = pipe->sample(
          init, cond, uncond, cfg, mask, nullptr,
          [](int64_t step, int64_t total) {
            check(total == 4, "progress receives total steps");
            return step < 2;
          });
      check(!cancelled.has_value() &&
                cancelled.error().find("cancelled") != std::string::npos,
            "progress cancellation reports cancelled");
    }

    // Validation errors.
    {
      wan::WanPipelineConfig bad = cfg;
      bad.steps = 0;
      check(!pipe->sample(init, cond, uncond, bad, mask).has_value(),
            "sample rejects steps=0");
      wan::WanLatent bad_lat = init;
      bad_lat.height = 3;
      bad_lat.width = 2;
      bad_lat.values.resize(static_cast<size_t>(bad_lat.count()));
      check(!pipe->sample(bad_lat, cond, uncond, cfg, mask).has_value(),
            "sample rejects odd latent height with 2x2 patches");
      const std::vector<float> short_mask = {0.0f, 1.0f};
      check(!pipe->sample(init, cond, uncond, cfg, short_mask).has_value(),
            "sample rejects wrong frame_mask length");
      wan::WanTextStates wrong = make_text(2, 3, 5);
      check(!pipe->sample(init, cond, wrong, cfg, mask).has_value(),
            "sample rejects text dim mismatch");
      wan::WanLatent bad_ch = init;
      bad_ch.channels = 3;
      bad_ch.values.resize(static_cast<size_t>(bad_ch.count()));
      check(!pipe->sample(bad_ch, cond, uncond, cfg, mask).has_value(),
            "sample rejects channel mismatch");
      wan::WanPipelineConfig bad_shift = cfg;
      bad_shift.shift = std::nanf("");
      check(!pipe->sample(init, cond, uncond, bad_shift, mask).has_value(),
            "sample rejects non-finite shift");
      const std::vector<float> stray_cond(static_cast<size_t>(init.count()),
                                          0.25f);
      check(!pipe->sample(init, cond, uncond, cfg, mask, nullptr, {}, nullptr,
                          stray_cond)
                 .has_value(),
            "sample rejects conditioning when in_dim == out_dim");
    }
  }

  // ---- synthetic I2V (in_dim = out_dim + 2 conditioning channels) ----
  {
    const fs::path i2v_dir =
        fs::temp_directory_path() / "sonicboom-test-wan-pipeline-dit-i2v";
    const fs::path bad_dir =
        fs::temp_directory_path() / "sonicboom-test-wan-pipeline-dit-bad";
    if (!write_dit_checkpoint(i2v_dir, 4, 2)) {
      std::cerr << "cannot write synthetic I2V DiT checkpoint\n";
      return 1;
    }
    auto dit_i2v = wan::WanDiffusionTransformer::load(i2v_dir);
    check(dit_i2v.has_value(), "I2V DiT load ok");
    if (!dit_i2v) std::cerr << dit_i2v.error() << "\n";
    if (dit_i2v) {
      check((*dit_i2v)->config().in_dim == 4 &&
                (*dit_i2v)->config().out_dim == 2,
            "I2V DiT config in_dim=4 out_dim=2");
      wan::WanVaeConfig vcfg2 = vcfg;
      auto vae2 =
          wan::WanVae::from_tensors(make_vae_weights(vcfg2, 54321), vcfg2);
      check(vae2.has_value(), "I2V synthetic VAE load");
      if (vae2) {
        auto pipe2 = wan::WanPipeline::from_components(std::move(*dit_i2v),
                                                       std::move(*vae2));
        check(pipe2->uses_i2v_a14b() == false,
              "synthetic I2V has no A14B metadata");
        check(pipe2->dit_config().in_dim == 4 &&
                  pipe2->dit_config().out_dim == 2,
              "I2V pipeline preserves DiT config");
        wan::WanLatent init;
        init.channels = 2;
        init.frames = 3;
        init.height = 2;
        init.width = 2;
        init.values.resize(static_cast<size_t>(init.count()));
        uint64_t s = 321;
        for (float& v : init.values)
          v = static_cast<float>(
              1.5 * (double(lcg64(s)) / double(1ull << 53) - 0.5));
        const wan::WanTextStates cond = make_text(2, 4, 3003);
        const wan::WanTextStates uncond = make_text(2, 4, 4004);
        std::vector<float> conditioning(
            static_cast<size_t>(2 * init.count() / init.channels));
        s = 654;
        for (float& v : conditioning)
          v = static_cast<float>(
              2.0 * (double(lcg64(s)) / double(1ull << 53)) - 1.0);
        wan::WanPipelineConfig cfg2;
        cfg2.steps = 2;
        cfg2.shift = 5.0f;
        cfg2.guide_scale = 1.0f;
        cfg2.seed = 7;
        auto out = pipe2->sample(init, cond, uncond, cfg2, {}, nullptr, {},
                                 nullptr, conditioning);
        if (!out) std::cerr << "I2V sample error: " << out.error() << "\n";
        check(out.has_value(), "I2V sample with conditioning ok");
        if (out) {
          check(out->channels == 2 && out->frames == 3 &&
                    out->height == 2 && out->width == 2 &&
                    out->values.size() ==
                        static_cast<size_t>(init.count()),
                "I2V sample output keeps out_dim geometry");
          check(all_finite(out->values), "I2V sample output finite");
          bool moved = false;
          for (size_t i = 0; i < out->values.size(); ++i)
            if (std::fabs(out->values[i] - init.values[i]) > 1e-6)
              moved = true;
          check(moved, "I2V sample changes latent");
          auto again = pipe2->sample(init, cond, uncond, cfg2, {}, nullptr,
                                     {}, nullptr, conditioning);
          check(again.has_value() && again->values == out->values,
                "I2V sample deterministic");
          std::vector<float> other = conditioning;
          for (float& v : other) v = -v;
          auto out2 = pipe2->sample(init, cond, uncond, cfg2, {}, nullptr,
                                    {}, nullptr, other);
          check(out2.has_value() && out2->values != out->values,
                "I2V conditioning channels affect the output");
          check(!pipe2->sample(init, cond, uncond, cfg2, {}, nullptr, {},
                               nullptr, {})
                     .has_value(),
                "I2V sample rejects missing conditioning");
          std::vector<float> short_cond(conditioning.begin(),
                                        conditioning.end() - 1);
          check(!pipe2->sample(init, cond, uncond, cfg2, {}, nullptr, {},
                               nullptr, short_cond)
                     .has_value(),
                "I2V sample rejects wrong conditioning size");
        }
        // Direct DiT forward on the concatenated [noisy, cond] hidden.
        const int64_t ff = 2, hh = 2, ww = 2, toks = 2;
        std::vector<float> hidden4(static_cast<size_t>(4 * ff * hh * ww));
        s = 77;
        for (float& v : hidden4)
          v = static_cast<float>(
              1.0 * (double(lcg64(s)) / double(1ull << 53) - 0.5));
        std::vector<float> ts(toks, 0.5f);
        std::vector<float> text(3 * 4);
        for (float& v : text) v = 0.1f;
        auto dit_direct = wan::WanDiffusionTransformer::load(i2v_dir);
        check(dit_direct.has_value(), "I2V direct DiT load");
        if (dit_direct) {
          auto f4 = (*dit_direct)->forward(hidden4, ff, hh, ww, ts, text);
          if (!f4) std::cerr << "I2V direct forward error: " << f4.error()
                             << "\n";
          check(f4.has_value() &&
                    f4->size() == static_cast<size_t>(2 * ff * hh * ww),
                "I2V DiT forward accepts 4-channel hidden");
          if (f4) check(all_finite(*f4), "I2V DiT forward finite");
          std::vector<float> hidden2(static_cast<size_t>(2 * ff * hh * ww),
                                     0.1f);
          check(!(*dit_direct)->forward(hidden2, ff, hh, ww, ts, text)
                     .has_value(),
                "I2V DiT forward rejects 2-channel hidden for in_dim=4");
        }
      }
    }
    // Config/tensor mismatch: patch_embedding has 2 input channels but the
    // config declares in_dim=4.
    if (write_dit_checkpoint(bad_dir, 2, 2)) {
      std::ofstream cfg(bad_dir / "config.json");
      cfg << "{\"dim\":12,\"ffn_dim\":16,\"num_heads\":2,"
             "\"num_layers\":2,\"in_dim\":4,\"out_dim\":2,"
             "\"text_dim\":4,\"freq_dim\":4,\"text_len\":6,"
             "\"eps\":1e-6,\"patch_size\":[1,2,2]}";
      cfg.close();
      auto bad = wan::WanDiffusionTransformer::load(bad_dir);
      check(!bad.has_value(),
            "DiT load rejects patch_embedding in_channels != config in_dim");
    }
    fs::remove_all(i2v_dir);
    fs::remove_all(bad_dir);
  }

  // Partial FlowMatch refine schedule, noise mixing, latent upsample and
  // low-noise-only routing.
  {
    auto rs = wan::wan_flow_refine_schedule(2, 0.35f);
    check(rs.sigmas.size() == 3 && rs.timesteps.size() == 2,
          "refine schedule shapes");
    check(near(rs.sigmas[0], 0.35, 1e-7) && near(rs.sigmas[1], 0.175, 1e-7) &&
              near(rs.sigmas[2], 0.0, 1e-7),
          "refine sigmas linear from strength to 0");
    check(rs.timesteps[0] ==
                  static_cast<float>(static_cast<int64_t>(
                      static_cast<double>(rs.sigmas[0]) * 1000.0)) &&
              rs.timesteps[1] ==
                  static_cast<float>(static_cast<int64_t>(
                      static_cast<double>(rs.sigmas[1]) * 1000.0)) &&
              rs.timesteps[0] >= 349.0f && rs.timesteps[0] <= 350.0f,
          "refine timesteps truncate sigma*1000");
    check(wan::wan_refine_skips_high_noise(rs, 0.875f),
          "refine at 0.35 skips HighNoise under 0.875 threshold");
    auto hi = wan::wan_flow_refine_schedule(2, 0.9f);
    check(!wan::wan_refine_skips_high_noise(hi, 0.875f),
          "refine above threshold does not claim HighNoise skip");
    check(wan::wan_flow_refine_schedule(0, 0.35f).sigmas.empty(),
          "refine rejects zero steps");
    check(wan::wan_flow_refine_schedule(2, 0.0f).sigmas.empty(),
          "refine rejects zero strength");
    check(wan::wan_flow_refine_schedule(2, 1.5f).sigmas.empty(),
          "refine rejects strength above 1");

    std::vector<float> clean = {0.5f, -0.25f, 1.0f, -1.0f, 0.125f, 0.75f};
    auto n1 = wan::wan_flow_noise(clean, 0.35f, 42);
    auto n2 = wan::wan_flow_noise(clean, 0.35f, 42);
    check(n1 == n2, "refine noise deterministic");
    auto n3 = wan::wan_flow_noise(clean, 0.35f, 43);
    check(n1 != n3, "refine noise depends on seed");
    bool linear = true;
    auto a = wan::wan_flow_noise(clean, 0.5f, 7);
    auto b = wan::wan_flow_noise(clean, 0.25f, 7);
    for (size_t i = 0; i < clean.size(); ++i) {
      float eps_a = (a[i] - 0.5f * clean[i]) / 0.5f;
      float eps_b = (b[i] - 0.75f * clean[i]) / 0.25f;
      if (std::fabs(eps_a - eps_b) > 1e-5f) linear = false;
    }
    check(linear, "refine noise mixes clean and noise linearly");
    std::vector<float> other = clean;
    for (float& v : other) v = -v;
    check(wan::wan_flow_noise(clean, 1.0f, 7) ==
              wan::wan_flow_noise(other, 1.0f, 7) &&
              wan::wan_flow_noise(clean, 1.0f, 7).size() == clean.size(),
          "refine noise at sigma 1 is pure seeded noise");

    wan::WanLatent small;
    small.channels = 1;
    small.frames = 1;
    small.height = 2;
    small.width = 2;
    small.values = {1.0f, 2.0f, 3.0f, 4.0f};
    auto up = wan::wan_upsample_latent(small, 4, 4);
    check(up.has_value(), "latent upsample 2x2 -> 4x4");
    if (up) {
      check(up->channels == 1 && up->frames == 1 && up->height == 4 &&
                up->width == 4 && up->count() == 16,
            "latent upsample geometry");
      check(near(up->values[0], 1.0, 1e-6) &&
                near(up->values[3], 2.0, 1e-6) &&
                near(up->values[12], 3.0, 1e-6) &&
                near(up->values[15], 4.0, 1e-6),
            "latent upsample edge-clamped corners");
      check(near(up->values[5], 1.75, 1e-6) &&
                near(up->values[6], 2.25, 1e-6) &&
                near(up->values[9], 2.75, 1e-6) &&
                near(up->values[10], 3.25, 1e-6),
            "latent upsample bilinear interior");
    }
    auto same = wan::wan_upsample_latent(small, 2, 2);
    check(same.has_value() && same->values == small.values,
          "latent upsample same size copies");
    auto geom = wan::wan_upsample_latent(small, 88, 160);
    check(geom.has_value() && geom->height == 88 && geom->width == 160 &&
              geom->count() == 88 * 160,
          "latent upsample 88x160 target");
    auto bad_up = wan::wan_upsample_latent(small, 0, 4);
    check(!bad_up.has_value(), "latent upsample rejects non-positive size");
    wan::WanLatent bad_lat = small;
    bad_lat.values.pop_back();
    check(!wan::wan_upsample_latent(bad_lat, 4, 4).has_value(),
          "latent upsample rejects size mismatch");

    auto sched_flow = wan::FlowUniPC{};
    sched_flow.set_timesteps_from(2, 0.35f);
    check(sched_flow.steps() == 2 && sched_flow.step_index() == 0,
          "FlowUniPC partial schedule");
  }

  // t2v / i2v validation paths without a text encoder.
  {
    wan::WanPipelineConfig cfg;
    cfg.frame_num = 9;
    cfg.height = 32;
    cfg.width = 32;
    cfg.steps = 2;
    auto r = pipe->t2v("hello", cfg);
    check(!r.has_value() &&
              r.error().find("text encoder is not loaded") !=
                  std::string::npos,
          "t2v requires text encoder");
    wan::WanPipelineConfig bad = cfg;
    bad.frame_num = 10;
    r = pipe->t2v("hello", bad);
    check(!r.has_value() && r.error().find("frame_num") != std::string::npos,
          "t2v validates frame_num first");
    bad = cfg;
    bad.height = 33;
    r = pipe->t2v("hello", bad);
    check(!r.has_value() && r.error().find("multiples of 32") !=
                                std::string::npos,
          "t2v validates height multiple of 32");

    wan::WanImage im;
    im.channels = 3;
    im.height = 16;
    im.width = 16;
    im.values.assign(static_cast<size_t>(3 * 16 * 16), 0.0f);
    r = pipe->i2v("hello", im, cfg);
    check(!r.has_value() &&
              r.error().find("text encoder is not loaded") !=
                  std::string::npos,
          "i2v requires text encoder");
    bad = cfg;
    bad.frame_num = 0;
    r = pipe->i2v("hello", im, bad);
    check(!r.has_value() && r.error().find("frame_num") != std::string::npos,
          "i2v validates frame_num first");
    wan::WanImage bad_im = im;
    bad_im.channels = 1;
    bad_im.values.resize(static_cast<size_t>(16 * 16));
    r = pipe->i2v("hello", bad_im, cfg);
    check(!r.has_value() && r.error().find("input image") != std::string::npos,
          "i2v validates input image");

    // refine validation paths without a text encoder.
    wan::WanVideo rin;
    rin.channels = 3;
    rin.frames = 9;
    rin.height = 32;
    rin.width = 32;
    rin.values.assign(static_cast<size_t>(3 * 9 * 32 * 32), 0.0f);
    auto rr = pipe->refine("hello", rin, cfg, 0.35f);
    check(!rr.has_value() &&
              rr.error().find("text encoder is not loaded") !=
                  std::string::npos,
          "refine requires text encoder");
    rr = pipe->refine("hello", rin, cfg, 0.0f);
    check(!rr.has_value() && rr.error().find("strength") != std::string::npos,
          "refine validates strength");
    rr = pipe->refine("hello", rin, cfg, 1.5f);
    check(!rr.has_value() && rr.error().find("strength") != std::string::npos,
          "refine rejects strength above 1");
    wan::WanPipelineConfig badr = cfg;
    badr.frame_num = 10;
    rr = pipe->refine("hello", rin, badr, 0.35f);
    check(!rr.has_value() && rr.error().find("frame_num") != std::string::npos,
          "refine validates frame_num");
    rin.frames = 5;
    rr = pipe->refine("hello", rin, cfg, 0.35f);
    check(!rr.has_value() && rr.error().find("input video") != std::string::npos,
          "refine validates input video geometry");
  }

  fs::remove_all(dit_dir);
  if (g_failures) {
    std::cerr << "test_wan_pipeline: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_wan_pipeline: ok\n";
  return 0;
}
