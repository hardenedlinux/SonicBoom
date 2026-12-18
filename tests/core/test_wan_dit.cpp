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

// Wan2.2 DiT CPU reference tests. Builds a tiny synthetic F32 sharded
// checkpoint in a temp directory from a name-seeded LCG (no external model)
// and compares the forward output, the post-text_embedding context and the
// post-first-block tokens against goldens computed with an independent
// reference transcription of the Apache-2.0 WanModel arithmetic (same LCG
// weights; the reference runs in float64, so the match is tolerance-level).
// Also checks determinism across repeated calls and error handling.

#include <sonicboom/model/wan_dit.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace wan = sonicboom::wan;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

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

std::vector<TensorGen> make_tensors() {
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
  add("patch_embedding.weight", {12, 2, 1, 2, 2}, 0.2);
  add("patch_embedding.bias", {12}, 0.05);
  add("head.head.weight", {8, 12}, 0.2);
  add("head.head.bias", {8}, 0.05);
  add("head.modulation", {1, 2, 12}, 0.1);
  for (int l = 0; l < 2; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    for (const char* nm :
         {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"}) {
      add(p + nm + ".weight", {12, 12}, 0.2);
      add(p + nm + ".bias", {12}, 0.05);
    }
    for (const char* nm : {"self_attn.norm_q", "self_attn.norm_k",
                           "cross_attn.norm_q", "cross_attn.norm_k",
                           "norm3"})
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

bool write_checkpoint(const fs::path& dir) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) return false;
  const auto tensors = make_tensors();
  std::ostringstream header;
  header << "{";
  std::string body;
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    Lcg rng(fnv1a("wan-dit-test:" + t.name));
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
      static_assert(sizeof(bits) == sizeof(v));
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
         "\"in_dim\":2,\"out_dim\":2,\"text_dim\":4,\"freq_dim\":4,"
         "\"text_len\":6,\"eps\":1e-6,\"patch_size\":[1,2,2]}";
  return static_cast<bool>(cfg);
}

void compare(const char* what, const float* got, const float* want, size_t n,
             double tol) {
  double maxd = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = std::fabs(double(got[i]) - double(want[i]));
    if (d > maxd) maxd = d;
  }
  if (maxd > tol) {
    std::cerr << "  FAIL: " << what << " max_abs=" << maxd << " > " << tol
              << "\n";
    ++g_failures;
  }
}

}  // namespace

int main() {
  const fs::path dir =
      fs::temp_directory_path() / "sonicboom-test-wan-dit";
  if (!write_checkpoint(dir)) {
    std::cerr << "cannot write synthetic checkpoint\n";
    return 1;
  }
  auto dit = wan::WanDiffusionTransformer::load(dir);
  if (!dit) {
    std::cerr << "load failed: " << dit.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  const auto& c = (*dit)->config();
  check(c.dim == 12 && c.num_layers == 2 && c.head_dim() == 6,
        "config parsed");
  check((*dit)->weight_bytes() > 0, "weight bytes reported");

  const int64_t f = 2, h = 4, w = 4, tokens = 8;
  std::vector<float> hidden(static_cast<size_t>(c.in_dim * f * h * w));
  for (int64_t ch = 0; ch < c.in_dim; ++ch)
    for (int64_t fi = 0; fi < f; ++fi)
      for (int64_t hi = 0; hi < h; ++hi)
        for (int64_t wi = 0; wi < w; ++wi)
          hidden[static_cast<size_t>(((ch * f + fi) * h + hi) * w + wi)] =
              static_cast<float>(std::sin(0.11 * (ch * 64 + fi * 16 + hi * 4 +
                                                  wi)) * 0.5);
  std::vector<float> ts(tokens, 0.5f);
  for (int i = 0; i < 4; ++i) ts[static_cast<size_t>(i)] = 0.0f;  // I2V
  std::vector<float> text(3 * static_cast<size_t>(c.text_dim));
  for (int64_t r = 0; r < 3; ++r)
    for (int64_t col = 0; col < c.text_dim; ++col)
      text[static_cast<size_t>(r * c.text_dim + col)] =
          static_cast<float>(std::cos(0.17 * (r * 4 + col)) * 0.3);

  wan::WanDitDebug dbg;
  auto out = (*dit)->forward(hidden, f, h, w, ts, text, &dbg);
  if (!out) {
    std::cerr << "forward failed: " << out.error() << "\n";
    return 1;
  }
  const float want_out[8] = {0.028732f, -0.553602f, -0.105686f, -0.593081f,
                             0.147958f, -0.103669f, 0.413396f, -0.077726f};
  const float want_ctx[4] = {-0.007425f, 0.031146f, 0.036619f, -0.010445f};
  const float want_first[4] = {-0.028735f, -0.094461f, -0.050386f,
                               -0.013236f};
  check(out->size() == static_cast<size_t>(c.out_dim * f * h * w),
        "output shape");
  compare("output", out->data(), want_out, 8, 2e-4);
  compare("context", dbg.context.data(), want_ctx, 4, 2e-4);
  compare("first_block", dbg.after_first_block.data(), want_first, 4, 2e-4);
  double sum = 0.0;
  for (float v : *out) sum += v;
  if (std::fabs(sum - 2.010401) > 2e-3) {
    std::cerr << "  FAIL: output sum " << sum << "\n";
    ++g_failures;
  }

  auto out2 = (*dit)->forward(hidden, f, h, w, ts, text);
  check(out2 && *out2 == *out, "repeated forward is bit-identical");

  auto bad = wan::WanDiffusionTransformer::load(dir / "missing");
  check(!bad.has_value(), "missing checkpoint rejected");
  check(!(*dit)->forward(hidden, 1, 3, 4, ts, text).has_value(),
        "odd latent grid rejected");

  fs::remove_all(dir);
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_wan_dit: ok\n";
  return 0;
}
