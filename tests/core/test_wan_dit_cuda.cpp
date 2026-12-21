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

// Wan2.2 DiT CUDA parity tests. Builds a tiny synthetic F32 sharded checkpoint
// (dim divisible by 128 and 256 so the mmq path and Q4_K are exercised) and
// compares the CUDA forward (CLO plan and hand-written loop, Q8_0 and Q4_K,
// one and two timestep groups) against the CPU reference, checks repeated
// forwards are bit-identical, and exercises the weight cache, device release
// and error handling. Skips (exit 77) without a CUDA device.

#include <sonicboom/gguf/writer.h>
#include <sonicboom/model/wan_dit.h>
#include <sonicboom/model/wan_dit_cuda.h>

#include "../../core/src/quant/legacy_quants_q5_0_q8_0.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
  double amp = 0.1, center = 0.0;
};

constexpr int64_t kDim = 256;
constexpr int64_t kFfn = 256;
constexpr int64_t kHeads = 8;
constexpr int64_t kLayers = 2;
constexpr int64_t kInDim = 2;
constexpr int64_t kOutDim = 2;
constexpr int64_t kTextDim = 64;
constexpr int64_t kFreqDim = 32;

std::vector<TensorGen> make_tensors(int64_t in_dim = kInDim,
                                    int64_t out_dim = kOutDim,
                                    int64_t patch_t = 1,
                                    int64_t patch_h = 4,
                                    int64_t patch_w = 4) {
  std::vector<TensorGen> t;
  auto add = [&](std::string name, std::vector<uint64_t> shape, double amp,
                 double center = 0.0) {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    t.push_back({std::move(name), std::move(shape), n, amp, center});
  };
  const uint64_t d = kDim, f = kFfn;
  add("time_embedding.0.weight", {d, uint64_t(kFreqDim)}, 0.1);
  add("time_embedding.0.bias", {d}, 0.05);
  add("time_embedding.2.weight", {d, d}, 0.1);
  add("time_embedding.2.bias", {d}, 0.05);
  add("time_projection.1.weight", {6 * d, d}, 0.1);
  add("time_projection.1.bias", {6 * d}, 0.05);
  add("text_embedding.0.weight", {d, uint64_t(kTextDim)}, 0.1);
  add("text_embedding.0.bias", {d}, 0.05);
  add("text_embedding.2.weight", {d, d}, 0.1);
  add("text_embedding.2.bias", {d}, 0.05);
  add("patch_embedding.weight",
      {d, uint64_t(in_dim), uint64_t(patch_t), uint64_t(patch_h),
       uint64_t(patch_w)}, 0.1);
  add("patch_embedding.bias", {d}, 0.05);
  const uint64_t head_out = uint64_t(out_dim * patch_t * patch_h * patch_w);
  add("head.head.weight", {head_out, d}, 0.1);
  add("head.head.bias", {head_out}, 0.05);
  add("head.modulation", {1, 2, d}, 0.1);
  for (int64_t l = 0; l < kLayers; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    for (const char* nm :
         {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"}) {
      add(p + nm + ".weight", {d, d}, 0.1);
      add(p + nm + ".bias", {d}, 0.05);
    }
    for (const char* nm : {"self_attn.norm_q", "self_attn.norm_k",
                           "cross_attn.norm_q", "cross_attn.norm_k",
                           "norm3"})
      add(p + nm + ".weight", {d}, 0.1, 1.0);
    add(p + "norm3.bias", {d}, 0.05);
    add(p + "ffn.0.weight", {f, d}, 0.1);
    add(p + "ffn.0.bias", {f}, 0.05);
    add(p + "ffn.2.weight", {d, f}, 0.1);
    add(p + "ffn.2.bias", {d}, 0.05);
    add(p + "modulation", {1, 6, d}, 0.1);
  }
  return t;
}

void write_le(uint32_t v, std::string& out) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}

bool write_checkpoint(const fs::path& dir, int64_t in_dim = kInDim,
                      int64_t out_dim = kOutDim, int64_t patch_t = 1,
                      int64_t patch_h = 4, int64_t patch_w = 4) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) return false;
  const auto tensors = make_tensors(in_dim, out_dim, patch_t, patch_h, patch_w);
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
  cfg << "{\"dim\":" << kDim << ",\"ffn_dim\":" << kFfn
      << ",\"num_heads\":" << kHeads << ",\"num_layers\":" << kLayers
      << ",\"in_dim\":" << in_dim << ",\"out_dim\":" << out_dim
      << ",\"text_dim\":" << kTextDim << ",\"freq_dim\":" << kFreqDim
      << ",\"text_len\":6,\"eps\":1e-6,\"patch_size\":["
      << patch_t << "," << patch_h << "," << patch_w << "]}";
  return static_cast<bool>(cfg);
}

// Streamable GGUF twin of the synthetic checkpoint: the 10 body weight
// matrices per layer are Q8_0 (matching the safetensors CUDA load's
// quantization), every other tensor is F32. Tensor bytes reproduce the exact
// LCG stream of write_checkpoint().
bool write_stream_gguf(const fs::path& gguf_path) {
  using sonicboom::gguf::TensorSpec;
  const auto tensors = make_tensors();
  auto is_stream_weight = [](const std::string& n) {
    if (n.rfind("blocks.", 0) != 0) return false;
    const size_t dot = n.find('.', 7);
    if (dot == std::string::npos) return false;
    const std::string rest = n.substr(dot + 1);
    return rest == "self_attn.q.weight" || rest == "self_attn.k.weight" ||
           rest == "self_attn.v.weight" || rest == "self_attn.o.weight" ||
           rest == "cross_attn.q.weight" || rest == "cross_attn.k.weight" ||
           rest == "cross_attn.v.weight" || rest == "cross_attn.o.weight" ||
           rest == "ffn.0.weight" || rest == "ffn.2.weight";
  };
  std::vector<TensorSpec> specs;
  std::vector<std::vector<std::byte>> payloads;
  specs.reserve(tensors.size());
  payloads.reserve(tensors.size());
  for (const auto& t : tensors) {
    Lcg rng(fnv1a("wan-dit-test:" + t.name));
    std::vector<float> vals(static_cast<size_t>(t.elements));
    for (auto& v : vals) v = rng.v(t.amp, t.center);
    TensorSpec s;
    s.name = t.name;
    s.dims.assign(t.shape.rbegin(), t.shape.rend());
    if (is_stream_weight(t.name)) {
      s.type = 8;  // Q8_0
      const uint64_t rows = t.shape[0], cols = t.shape[1];
      const uint64_t nb = cols / 32;
      s.byte_size = rows * nb * 34;
      std::vector<std::byte> bytes(static_cast<size_t>(s.byte_size));
      auto* out =
          reinterpret_cast<sonicboom::quant::ggml_derived::block_q8_0*>(
              bytes.data());
      for (uint64_t r = 0; r < rows; ++r)
        sonicboom::quant::ggml_derived::quantize_q8_0(
            vals.data() + r * cols, cols, out + r * nb);
      payloads.push_back(std::move(bytes));
    } else {
      s.type = 0;  // F32
      s.byte_size = t.elements * 4;
      std::vector<std::byte> bytes(static_cast<size_t>(s.byte_size));
      std::memcpy(bytes.data(), vals.data(), bytes.size());
      payloads.push_back(std::move(bytes));
    }
    specs.push_back(std::move(s));
  }
  std::vector<std::pair<std::string, sonicboom::gguf::Value>> metadata;
  auto produce = [&](size_t i)
      -> std::expected<std::vector<std::byte>, std::string> {
    return payloads[i];
  };
  return bool(
      sonicboom::gguf::write_file(gguf_path, 3, 32, metadata, specs, produce));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

bool compare(const char* what, const std::vector<float>& got,
             const std::vector<float>& want, double tol) {
  if (got.size() != want.size()) {
    std::cerr << "  FAIL: " << what << " size " << got.size() << " != "
              << want.size() << "\n";
    ++g_failures;
    return false;
  }
  const double d = max_abs_diff(got, want);
  double scale = 0.0;
  for (float v : want) scale = std::max(scale, std::fabs(double(v)));
  std::cerr << "  info: " << what << " max_abs_diff=" << d
            << " want_max=" << scale << "\n";
  if (!(d <= tol)) {
    std::cerr << "  FAIL: " << what << " max_abs=" << d << " > " << tol
              << "\n";
    ++g_failures;
    return false;
  }
  return true;
}

}  // namespace

int main() {
  // Pure VRAM-adaptive residency planner: simulated 8/12/16/24/32 GB budgets.
  {
    const int64_t block = 219LL * 1024 * 1024;
    struct Case {
      int64_t budget_mb;
      int64_t want_n;
      const char* want_mode;
    } cases[] = {
        {8192, 0, "stream"},  {12288, 18, "hybrid"},
        {16384, 37, "hybrid"}, {24576, 40, "full"},
        {32768, 40, "full"},
    };
    for (const auto& tc : cases) {
      const auto p = wan::plan_wan_residency(8192, tc.budget_mb, block, 8192,
                                             40);
      check(p.n_resident == tc.want_n,
            "residency n_resident matches simulated budget");
      check(std::strcmp(p.mode, tc.want_mode) == 0,
            "residency mode matches simulated budget");
      check(p.budget_mb == tc.budget_mb,
            "residency budget override recorded");
      std::fprintf(stderr,
                   "  info: residency budget=%lldMB n_resident=%lld/40 mode=%s\n",
                   (long long)tc.budget_mb, (long long)p.n_resident,
                   p.mode);
    }
    const auto measured =
        wan::plan_wan_residency(7008, 0, block, 8192, 40);
    check(measured.n_resident == 0 &&
              std::strcmp(measured.mode, "stream") == 0,
          "measured 8GB free VRAM plans stream mode");
  }
  // Pure host-cache policy: auto/on/off, short-run default off, safety caps.
  {
    const uint64_t GiB = 1024ull * 1024 * 1024;
    const uint64_t total = 9ull * GiB;
    auto p = wan::plan_wan_host_cache("auto", 4, total, 32 * GiB, 4 * GiB);
    check(!p.enabled && std::strcmp(p.reason, "auto_few_steps") == 0,
          "host cache auto off for short run");
    p = wan::plan_wan_host_cache("auto", 12, total, 32 * GiB, 4 * GiB);
    check(p.enabled && std::strcmp(p.reason, "auto") == 0,
          "host cache auto on for long run");
    p = wan::plan_wan_host_cache("auto", 12, total, 32 * GiB, 10 * GiB);
    check(!p.enabled && std::strcmp(p.reason, "auto_rss_cap") == 0,
          "host cache auto rss cap");
    p = wan::plan_wan_host_cache(nullptr, 12, total, total + GiB, 4 * GiB);
    check(!p.enabled && std::strcmp(p.reason, "auto_mem_available") == 0,
          "host cache auto needs 2 GiB MemAvailable margin");
    p = wan::plan_wan_host_cache(nullptr, 0, total, 32 * GiB, 4 * GiB);
    check(!p.enabled && std::strcmp(p.reason, "auto_steps_unknown") == 0,
          "host cache auto off when steps unknown");
    p = wan::plan_wan_host_cache("on", 4, total, 0, 0);
    check(p.enabled && std::strcmp(p.reason, "forced_on") == 0,
          "host cache forced on");
    p = wan::plan_wan_host_cache("off", 20, total, 64 * GiB, 1 * GiB);
    check(!p.enabled && std::strcmp(p.reason, "forced_off") == 0,
          "host cache forced off");
  }
  if (!wan::dit_cuda_available()) {
    std::printf("SKIP: no CUDA device\n");
    return 77;
  }
  char tmpl[] = "/tmp/sonicboom-test-wan-dit-cuda-XXXXXX";
  const char* tmpdir = ::mkdtemp(tmpl);
  if (tmpdir == nullptr) {
    std::cerr << "cannot create temp dir\n";
    return 1;
  }
  const fs::path dir = fs::path(tmpdir);
  const fs::path cache_dir = dir / "cache";
  ::setenv("SONICBOOM_WEIGHT_CACHE", cache_dir.c_str(), 1);
  ::unsetenv("SONICBOOM_WAN_QUANT");
  ::unsetenv("SONICBOOM_WAN_LICM");
  ::unsetenv("SONICBOOM_WAN_CLO");
  ::unsetenv("SONICBOOM_WAN_LOAD");

  if (!write_checkpoint(dir)) {
    std::cerr << "cannot write synthetic checkpoint\n";
    fs::remove_all(dir);
    return 1;
  }
  auto cpu = wan::WanDiffusionTransformer::load(dir);
  if (!cpu) {
    std::cerr << "cpu load failed: " << cpu.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  auto dut = wan::CudaWanDiffusionTransformer::load(dir);
  if (!dut) {
    std::cerr << "cuda load failed: " << dut.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  const auto& c = (*dut)->config();
  check(c.dim == kDim && c.num_layers == kLayers &&
            c.head_dim() == 32 && c.patch_h == 4 && c.patch_w == 4,
        "config parsed");
  check((*dut)->weight_bytes() > 0, "weight bytes reported");
  check((*dut)->device_resident(), "weights resident after load");
  // The first load stored a weight cache entry.
  bool cache_nonempty = false;
  {
    std::error_code ec;
    if (fs::exists(cache_dir, ec))
      for (auto it = fs::directory_iterator(cache_dir, ec);
           !ec && it != fs::directory_iterator(); ++it)
        cache_nonempty = true;
  }
  check(cache_nonempty, "weight cache written after first load");

  const int64_t f = 2, h = 8, w = 8, tokens = 8;  // hp*wp = 4
  std::vector<float> hidden(static_cast<size_t>(c.in_dim * f * h * w));
  for (int64_t ch = 0; ch < c.in_dim; ++ch)
    for (int64_t fi = 0; fi < f; ++fi)
      for (int64_t hi = 0; hi < h; ++hi)
        for (int64_t wi = 0; wi < w; ++wi)
          hidden[static_cast<size_t>(((ch * f + fi) * h + hi) * w + wi)] =
              static_cast<float>(std::sin(0.11 * (ch * 64 + fi * 16 + hi * 4 +
                                                  wi)) * 0.5);
  std::vector<float> ts_one(tokens, 0.5f);
  // Two groups in first-appearance order: first frame at 0.5, the rest at 0.
  std::vector<float> ts_two(tokens, 0.0f);
  for (int i = 0; i < 4; ++i) ts_two[static_cast<size_t>(i)] = 0.5f;
  std::vector<float> text(3 * static_cast<size_t>(c.text_dim));
  for (int64_t r = 0; r < 3; ++r)
    for (int64_t col = 0; col < c.text_dim; ++col)
      text[static_cast<size_t>(r * c.text_dim + col)] =
          static_cast<float>(std::cos(0.17 * (r * 4 + col)) * 0.3);

  auto cpu_one = (*cpu)->forward(hidden, f, h, w, ts_one, text);
  auto cpu_two = (*cpu)->forward(hidden, f, h, w, ts_two, text);
  if (!cpu_one || !cpu_two) {
    std::cerr << "cpu forward failed\n";
    fs::remove_all(dir);
    return 1;
  }

  ::setenv("SONICBOOM_WAN_CLO", "1", 1);
  auto clo_one = (*dut)->forward(hidden, f, h, w, ts_one, text);
  if (!clo_one) {
    std::cerr << "cuda clo forward failed: " << clo_one.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  auto st_clo = (*dut)->last_stats();
  check(st_clo.clo, "CLO route reported");
  check(st_clo.node_dispatches > 0, "CLO dispatch count > 0");
  std::cerr << "  info: CLO dispatches=" << st_clo.node_dispatches << "\n";
  compare("CLO vs CPU (1 group, q8_0)", *clo_one, *cpu_one, 6e-2);

  auto clo_one2 = (*dut)->forward(hidden, f, h, w, ts_one, text);
  check(clo_one2 && *clo_one2 == *clo_one, "CLO repeated forward bit-identical");

  ::setenv("SONICBOOM_WAN_CLO", "0", 1);
  auto hand_one = (*dut)->forward(hidden, f, h, w, ts_one, text);
  if (!hand_one) {
    std::cerr << "cuda hand forward failed: " << hand_one.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  auto st_hand = (*dut)->last_stats();
  check(!st_hand.clo, "hand route reported");
  check(st_hand.node_dispatches > 0, "hand dispatch count > 0");
  std::cerr << "  info: hand dispatches=" << st_hand.node_dispatches << "\n";
  compare("hand vs CPU (1 group, q8_0)", *hand_one, *cpu_one, 6e-2);
  compare("CLO vs hand (1 group, q8_0)", *clo_one, *hand_one, 5e-3);

  ::setenv("SONICBOOM_WAN_CLO", "1", 1);
  auto clo_two = (*dut)->forward(hidden, f, h, w, ts_two, text);
  if (!clo_two) {
    std::cerr << "cuda clo 2-group failed: " << clo_two.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  compare("CLO vs CPU (2 groups, q8_0)", *clo_two, *cpu_two, 6e-2);
  ::setenv("SONICBOOM_WAN_CLO", "0", 1);
  auto hand_two = (*dut)->forward(hidden, f, h, w, ts_two, text);
  if (!hand_two) {
    std::cerr << "cuda hand 2-group failed: " << hand_two.error() << "\n";
    fs::remove_all(dir);
    return 1;
  }
  compare("hand vs CPU (2 groups, q8_0)", *hand_two, *cpu_two, 6e-2);
  compare("CLO vs hand (2 groups, q8_0)", *clo_two, *hand_two, 5e-3);

  // LICM off: the rope/context caches are bypassed; results must be unchanged.
  ::setenv("SONICBOOM_WAN_CLO", "1", 1);
  ::setenv("SONICBOOM_WAN_LICM", "0", 1);
  auto nolicm = (*dut)->forward(hidden, f, h, w, ts_one, text);
  check(nolicm && *nolicm == *clo_one, "LICM off is bit-identical to LICM on");
  ::unsetenv("SONICBOOM_WAN_LICM");

  // Cache-backed reload: same weights, same output bit-identically.
  {
    auto dut2 = wan::CudaWanDiffusionTransformer::load(dir);
    if (!dut2) {
      std::cerr << "cuda reload failed: " << dut2.error() << "\n";
      fs::remove_all(dir);
      return 1;
    }
    check((*dut2)->weight_bytes() == (*dut)->weight_bytes(),
          "cached load weight bytes match");
    auto cached = (*dut2)->forward(hidden, f, h, w, ts_one, text);
    check(cached && *cached == *clo_one,
          "cached-load forward bit-identical to uncached");
  }

  // Device release and re-upload.
  (*dut)->release_device();
  check(!(*dut)->device_resident(), "release_device drops residency");
  if (auto r = (*dut)->ensure_device_resident(); !r) {
    std::cerr << "  FAIL: ensure_device_resident: " << r.error() << "\n";
    ++g_failures;
  }
  check((*dut)->device_resident(), "ensure_device_resident restores residency");
  auto reup = (*dut)->forward(hidden, f, h, w, ts_one, text);
  check(reup && *reup == *clo_one, "re-uploaded forward bit-identical");

  // Step-cache lifecycle and expert-switch flush.
  ::setenv("SONICBOOM_WAN_STEP_CACHE", "balanced", 1);
  auto sc0 = (*dut)->forward(hidden, f, h, w, ts_one, text, 0, 8, 0);
  check(sc0.has_value(), "step-cache forward step 0 succeeds");
  check((*dut)->step_cache_populated(), "step-cache populated after step 0");
  (*dut)->clear_step_cache();
  check(!(*dut)->step_cache_populated(),
        "clear_step_cache empties step-cache state");
  auto sc_after = (*dut)->forward(hidden, f, h, w, ts_one, text, 0, 8, 0);
  check(sc_after && sc0 && *sc_after == *sc0,
        "forward after clear_step_cache is bit-identical");
  ::unsetenv("SONICBOOM_WAN_STEP_CACHE");

  // Q4_K body weights.
  ::setenv("SONICBOOM_WAN_QUANT", "q4_k", 1);
  {
    auto dut4 = wan::CudaWanDiffusionTransformer::load(dir);
    if (!dut4) {
      std::cerr << "  FAIL: q4_k load: " << dut4.error() << "\n";
      ++g_failures;
    } else {
      check((*dut4)->weight_bytes() < (*dut)->weight_bytes(),
            "q4_k is smaller than q8_0");
      ::setenv("SONICBOOM_WAN_CLO", "1", 1);
      auto c4 = (*dut4)->forward(hidden, f, h, w, ts_two, text);
      if (!c4) {
        std::cerr << "  FAIL: q4_k clo forward: " << c4.error() << "\n";
        ++g_failures;
      } else {
        compare("CLO vs CPU (2 groups, q4_k)", *c4, *cpu_two, 3e-1);
        auto c4b = (*dut4)->forward(hidden, f, h, w, ts_two, text);
        check(c4b && *c4b == *c4, "q4_k repeated forward bit-identical");
        ::setenv("SONICBOOM_WAN_CLO", "0", 1);
        auto h4 = (*dut4)->forward(hidden, f, h, w, ts_two, text);
        if (!h4) {
          std::cerr << "  FAIL: q4_k hand forward: " << h4.error() << "\n";
          ++g_failures;
        } else {
          compare("hand vs CPU (2 groups, q4_k)", *h4, *cpu_two, 3e-1);
          compare("CLO vs hand (2 groups, q4_k)", *c4, *h4, 5e-3);
        }
      }
    }
  }
  ::unsetenv("SONICBOOM_WAN_QUANT");
  ::setenv("SONICBOOM_WAN_CLO", "1", 1);

  check(!(*dut)->forward(hidden, 2, 6, 8, ts_one, text).has_value(),
        "latent grid not divisible by patch rejected");
  {
    std::vector<float> ts_bad(tokens, 0.0f);
    ts_bad[2] = 0.25f;  // three values / interleaved runs
    check(!(*dut)->forward(hidden, f, h, w, ts_bad, text).has_value(),
          "non-contiguous timestep groups rejected");
  }
  check(!(*dut)->forward(std::span<const float>(hidden.data(), 10), f, h, w,
                         ts_one, text)
             .has_value(),
        "hidden size mismatch rejected");

  // GGUF streaming path: background prefetch worker + pinned staging overlap
  // must be bit-identical to the serial reference and close to the resident
  // safetensors forward.
  {
    const fs::path gguf_path = dir / "model-stream.gguf";
    check(write_stream_gguf(gguf_path), "synthetic streaming GGUF written");
    ::setenv("SONICBOOM_WAN_VRAM_BUDGET_MB", "1", 1);
    ::setenv("SONICBOOM_WAN_HOST_CACHE", "off", 1);
    ::unsetenv("SONICBOOM_WAN_PREFETCH");
    ::setenv("SONICBOOM_WAN_CLO", "1", 1);

    auto g_async = wan::CudaWanDiffusionTransformer::load_gguf(
        dir / "config.json", gguf_path, nullptr, "high-noise");
    if (!g_async) {
      std::cerr << "  FAIL: stream gguf load (worker): " << g_async.error()
                << "\n";
      ++g_failures;
    } else {
      check((*g_async)->streaming(), "gguf streaming path active");
      auto ga1 = (*g_async)->forward(hidden, f, h, w, ts_one, text, 0, 4, 0);
      auto ga2 = (*g_async)->forward(hidden, f, h, w, ts_one, text, 1, 4, 0);
      if (!ga1 || !ga2) {
        std::cerr << "  FAIL: stream gguf forward (worker): "
                  << (!ga1 ? ga1.error() : ga2.error()) << "\n";
        ++g_failures;
      } else {
        check(*ga1 == *ga2,
              "prefetch worker forward repeat bit-identical");
        compare("stream GGUF worker vs resident hand", *ga1, *hand_one, 5e-2);
      }
      ::setenv("SONICBOOM_WAN_PREFETCH", "off", 1);
      auto g_serial = wan::CudaWanDiffusionTransformer::load_gguf(
          dir / "config.json", gguf_path, nullptr, "high-noise");
      if (!g_serial) {
        std::cerr << "  FAIL: stream gguf load (serial): "
                  << g_serial.error() << "\n";
        ++g_failures;
      } else {
        auto gs1 =
            (*g_serial)->forward(hidden, f, h, w, ts_one, text, 0, 4, 0);
        if (!gs1) {
          std::cerr << "  FAIL: stream gguf forward (serial): "
                    << gs1.error() << "\n";
          ++g_failures;
        } else if (ga1) {
          check(*ga1 == *gs1,
                "prefetch worker matches serial reference bit-identically");
        }
      }
      ::unsetenv("SONICBOOM_WAN_PREFETCH");
      // Forced host-cache path (pageable cache loaded via pread).
      ::setenv("SONICBOOM_WAN_HOST_CACHE", "on", 1);
      auto g_cache = wan::CudaWanDiffusionTransformer::load_gguf(
          dir / "config.json", gguf_path, nullptr, "high-noise");
      if (!g_cache) {
        std::cerr << "  FAIL: stream gguf load (host cache): "
                  << g_cache.error() << "\n";
        ++g_failures;
      } else {
        auto gc1 =
            (*g_cache)->forward(hidden, f, h, w, ts_one, text, 0, 4, 0);
        if (!gc1) {
          std::cerr << "  FAIL: stream gguf forward (host cache): "
                    << gc1.error() << "\n";
          ++g_failures;
        } else if (ga1) {
          check(*gc1 == *ga1,
                "host-cache streaming matches prefetch path bit-identically");
        }
      }
    }
    ::unsetenv("SONICBOOM_WAN_VRAM_BUDGET_MB");
    ::unsetenv("SONICBOOM_WAN_HOST_CACHE");
    ::unsetenv("SONICBOOM_WAN_PREFETCH");
    ::setenv("SONICBOOM_WAN_CLO", "1", 1);
  }

  // ---- I2V-style 36->16 channel shape (synthetic 4->2 here) ----
  {
    const fs::path i2v_dir = dir / "i2v";
    check(write_checkpoint(i2v_dir, 4, 2), "I2V synthetic checkpoint written");
    auto cpu_i = wan::WanDiffusionTransformer::load(i2v_dir);
    if (!cpu_i) {
      std::cerr << "  FAIL: I2V cpu load: " << cpu_i.error() << "\n";
      ++g_failures;
    } else {
      check((*cpu_i)->config().in_dim == 4 && (*cpu_i)->config().out_dim == 2,
            "I2V DiT config parsed");
      ::setenv("SONICBOOM_WAN_QUANT", "q8_0", 1);
      ::setenv("SONICBOOM_WAN_CLO", "1", 1);
      auto dut_i = wan::CudaWanDiffusionTransformer::load(i2v_dir);
      if (!dut_i) {
        std::cerr << "  FAIL: I2V cuda load: " << dut_i.error() << "\n";
        ++g_failures;
      } else {
        check((*dut_i)->config().in_dim == 4 &&
                  (*dut_i)->config().out_dim == 2,
              "I2V CUDA config parsed");
        const int64_t f2 = 2, h2 = 8, w2 = 8, tok2 = 8;
        std::vector<float> h4(static_cast<size_t>(4 * f2 * h2 * w2));
        for (int64_t ch = 0; ch < 4; ++ch)
          for (int64_t fi = 0; fi < f2; ++fi)
            for (int64_t hi = 0; hi < h2; ++hi)
              for (int64_t wi = 0; wi < w2; ++wi)
                h4[static_cast<size_t>(((ch * f2 + fi) * h2 + hi) * w2 + wi)] =
                    static_cast<float>(
                        std::sin(0.13 * (ch * 64 + fi * 16 + hi * 4 + wi)) *
                        0.5);
        std::vector<float> ts2(tok2, 0.5f);
        std::vector<float> text2(3 * static_cast<size_t>((*cpu_i)->config().text_dim));
        for (int64_t r = 0; r < 3; ++r)
          for (int64_t col = 0; col < (*cpu_i)->config().text_dim; ++col)
            text2[static_cast<size_t>(
                r * (*cpu_i)->config().text_dim + col)] =
                static_cast<float>(std::cos(0.19 * (r * 4 + col)) * 0.3);
        auto c_ref = (*cpu_i)->forward(h4, f2, h2, w2, ts2, text2);
        check(c_ref.has_value() &&
                  c_ref->size() == static_cast<size_t>(2 * f2 * h2 * w2),
              "I2V CPU forward 4-channel hidden -> 2-channel output");
        if (c_ref) {
          auto g = (*dut_i)->forward(h4, f2, h2, w2, ts2, text2);
          if (!g) {
            std::cerr << "  FAIL: I2V CUDA forward: " << g.error() << "\n";
            ++g_failures;
          } else {
            check(g->size() == static_cast<size_t>(2 * f2 * h2 * w2),
                  "I2V CUDA output channels == out_dim");
            compare("I2V CLO vs CPU", *g, *c_ref, 6e-2);
            auto g2 = (*dut_i)->forward(h4, f2, h2, w2, ts2, text2);
            check(g2 && *g2 == *g, "I2V CUDA repeated forward bit-identical");
            ::setenv("SONICBOOM_WAN_CLO", "0", 1);
            auto gh = (*dut_i)->forward(h4, f2, h2, w2, ts2, text2);
            if (!gh) {
              std::cerr << "  FAIL: I2V CUDA hand forward: " << gh.error()
                        << "\n";
              ++g_failures;
            } else {
              compare("I2V hand vs CPU", *gh, *c_ref, 6e-2);
              compare("I2V CLO vs hand", *g, *gh, 5e-3);
            }
            ::setenv("SONICBOOM_WAN_CLO", "1", 1);
          }
        }
        std::vector<float> h2_bad(static_cast<size_t>(2 * f2 * h2 * w2), 0.1f);
        check(!(*dut_i)->forward(h2_bad, f2, h2, w2, ts2, text2).has_value(),
              "I2V CUDA rejects hidden with wrong channel count");
      }
      ::unsetenv("SONICBOOM_WAN_QUANT");
    }
    // patch_embedding in_channels (2) != config in_dim (4) is rejected.
    const fs::path bad_dir = dir / "i2v-bad";
    if (write_checkpoint(bad_dir, 2, 2)) {
      std::ofstream cfg(bad_dir / "config.json");
      cfg << "{\"dim\":" << kDim << ",\"ffn_dim\":" << kFfn
          << ",\"num_heads\":" << kHeads << ",\"num_layers\":" << kLayers
          << ",\"in_dim\":4,\"out_dim\":2,\"text_dim\":" << kTextDim
          << ",\"freq_dim\":" << kFreqDim
          << ",\"text_len\":6,\"eps\":1e-6,\"patch_size\":[1,4,4]}";
      cfg.close();
      auto b = wan::WanDiffusionTransformer::load(bad_dir);
      check(!b.has_value(),
            "DiT load rejects patch_embedding channels != config in_dim");
    }
  }

  // ---- Real I2V-A14B 36-channel patch embedding with 2x2 patches ----
  // kern = 36*1*2*2 = 144 is not a multiple of the Q8_0 block (32); the
  // loader pads the projection to 160 columns and patchify zero-fills them.
  {
    const fs::path i2v36_dir = dir / "i2v36";
    check(write_checkpoint(i2v36_dir, 36, 16, 1, 2, 2),
          "I2V-36 synthetic checkpoint written");
    auto cpu_i = wan::WanDiffusionTransformer::load(i2v36_dir);
    if (!cpu_i) {
      std::cerr << "  FAIL: I2V-36 cpu load: " << cpu_i.error() << "\n";
      ++g_failures;
    } else {
      const auto& cfg = (*cpu_i)->config();
      check(cfg.in_dim == 36 && cfg.out_dim == 16 && cfg.patch_h == 2 &&
                cfg.patch_w == 2,
            "I2V-36 DiT config parsed");
      ::setenv("SONICBOOM_WAN_QUANT", "q8_0", 1);
      ::setenv("SONICBOOM_WAN_CLO", "1", 1);
      auto dut_i = wan::CudaWanDiffusionTransformer::load(i2v36_dir);
      if (!dut_i) {
        std::cerr << "  FAIL: I2V-36 cuda load: " << dut_i.error() << "\n";
        ++g_failures;
      } else {
        const int64_t f2 = 2, h2 = 8, w2 = 8, tok2 = 32;
        std::vector<float> h36(static_cast<size_t>(36 * f2 * h2 * w2));
        for (int64_t ch = 0; ch < 36; ++ch)
          for (int64_t fi = 0; fi < f2; ++fi)
            for (int64_t hi = 0; hi < h2; ++hi)
              for (int64_t wi = 0; wi < w2; ++wi)
                h36[static_cast<size_t>(
                    ((ch * f2 + fi) * h2 + hi) * w2 + wi)] =
                    static_cast<float>(
                        std::sin(0.11 * (ch * 64 + fi * 16 + hi * 4 + wi)) *
                        0.5);
        std::vector<float> ts2(tok2, 0.5f);
        const int64_t td = cfg.text_dim;
        std::vector<float> text2(3 * static_cast<size_t>(td));
        for (int64_t r = 0; r < 3; ++r)
          for (int64_t col = 0; col < td; ++col)
            text2[static_cast<size_t>(r * td + col)] =
                static_cast<float>(std::cos(0.17 * (r * 4 + col)) * 0.3);
        auto c_ref = (*cpu_i)->forward(h36, f2, h2, w2, ts2, text2);
        check(c_ref.has_value() &&
                  c_ref->size() == static_cast<size_t>(16 * f2 * h2 * w2),
              "I2V-36 CPU forward 36-channel hidden -> 16-channel output");
        if (c_ref) {
          auto g = (*dut_i)->forward(h36, f2, h2, w2, ts2, text2);
          if (!g) {
            std::cerr << "  FAIL: I2V-36 CUDA forward: " << g.error() << "\n";
            ++g_failures;
          } else {
            check(g->size() == static_cast<size_t>(16 * f2 * h2 * w2),
                  "I2V-36 CUDA output channels == 16");
            compare("I2V-36 CLO vs CPU", *g, *c_ref, 6e-2);
          }
        }
        std::vector<float> h35(static_cast<size_t>(35 * f2 * h2 * w2), 0.1f);
        check(!(*dut_i)->forward(h35, f2, h2, w2, ts2, text2).has_value(),
              "I2V-36 CUDA rejects hidden with wrong channel count");
      }
      ::unsetenv("SONICBOOM_WAN_QUANT");
      ::setenv("SONICBOOM_WAN_CLO", "1", 1);
    }
  }

  fs::remove_all(dir);
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_wan_dit_cuda: ok\n";
  return 0;
}
