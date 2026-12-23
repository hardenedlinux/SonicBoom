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

// Unit test for MOSS-Image runtime multi-LoRA stacking: synthetic tiny BF16
// DiT checkpoint + Kohya/diffusers/PEFT adapter key variants, exact CPU
// reference merge, scale-0 identity, diagnostics, C ABI validation, and the
// guarded CUDA load/forward path.

#include <sonicboom/dtype.h>
#include <sonicboom/model/moss_dit.h>
#include <sonicboom/model/moss_lora.h>

#if defined(BOOM_TEST_CUDA)
#include <sonicboom/model/moss_dit_cuda.h>
#endif

#include <sonicboom/capi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

using namespace sonicboom::moss;
using sonicboom::bf16_to_f32;
using sonicboom::f32_to_bf16;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++g_failures;
  }
}

uint32_t fnv1a(const std::string& s) {
  uint32_t h = 2166136261u;
  for (unsigned char c : s) {
    h ^= c;
    h *= 16777619u;
  }
  return h;
}

struct Lcg {
  uint64_t state;
  explicit Lcg(const std::string& tag)
      : state(0x9e3779b97f4a7c15ull ^
              (uint64_t(fnv1a(tag)) << 32) ^
              uint64_t(fnv1a("salt:" + tag))) {}
  float next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const uint32_t bits = static_cast<uint32_t>(state >> 32);
    return (static_cast<float>(bits & 0x00ffffffu) / 8388608.0f) - 1.0f;
  }
};

std::vector<float> gen_values(const std::string& tag, size_t n, double amp,
                              double center) {
  Lcg rng(tag);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i)
    out[i] = static_cast<float>(center + amp * double(rng.next()));
  return out;
}

constexpr int64_t kDim = 128;
constexpr int64_t kFfn = 256;
constexpr int64_t kHeads = 2;
constexpr int64_t kHeadDim = 64;
constexpr int64_t kLayers = 2;
constexpr int64_t kTextDim = 32;
constexpr int64_t kFreqDim = 32;
constexpr int64_t kChannels = 32;

DitConfig test_cfg() {
  DitConfig cfg;
  cfg.dim = kDim;
  cfg.ffn_dim = kFfn;
  cfg.num_heads = kHeads;
  cfg.num_layers = kLayers;
  cfg.text_dim = kTextDim;
  cfg.freq_dim = kFreqDim;
  cfg.latent_channels = kChannels;
  cfg.rope_base = 10000.0;
  return cfg;
}

struct BaseSpec {
  std::string name;
  std::vector<uint64_t> shape;
  double amp = 0.35;
  double center = 0.0;
};

void add_weight(std::vector<BaseSpec>& out, const std::string& module,
                uint64_t rows, uint64_t cols, bool with_bias) {
  out.push_back({module + ".weight", {rows, cols}, 0.35, 0.0});
  if (with_bias)
    out.push_back({module + ".bias", {rows}, 0.03, 0.0});
}

std::vector<BaseSpec> base_specs() {
  std::vector<BaseSpec> out;
  const uint64_t d = kDim, f = kFfn, td = kTextDim, fd = kFreqDim,
                 ch = kChannels, hd = kHeadDim;
  add_weight(out, "time_embedding.0", d, fd, true);
  add_weight(out, "time_embedding.2", d, d, true);
  add_weight(out, "shared_block_modulation", 6 * d, d, true);
  add_weight(out, "video_head_modulation", 2 * d, d, true);
  add_weight(out, "video_embedder", d, ch, true);
  add_weight(out, "text_embedder.proj", d, td, true);
  for (int64_t b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    add_weight(out, p + "qkv", 3 * d, d, true);
    add_weight(out, p + "proj", d, d, true);
    add_weight(out, p + "ffn_up", f, d, true);
    add_weight(out, p + "ffn_gate", f, d, true);
    add_weight(out, p + "ffn_down", d, f, true);
    out.push_back({p + "norm1.weight", {d}, 0.1, 1.0});
    out.push_back({p + "norm2.weight", {d}, 0.1, 1.0});
    out.push_back({p + "q_norm.weight", {hd}, 0.1, 1.0});
    out.push_back({p + "k_norm.weight", {hd}, 0.1, 1.0});
  }
  for (int64_t l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    add_weight(out, p + "proj.q", d, d, false);
    add_weight(out, p + "proj.k", d, d, false);
    add_weight(out, p + "proj.v", d, d, false);
    add_weight(out, p + "proj.o", d, d, false);
    add_weight(out, p + "proj.ffn_up_gate", 2 * f, d, false);
    add_weight(out, p + "proj.ffn_down", d, f, false);
    out.push_back({p + "norm1.weight", {d}, 0.1, 1.0});
    out.push_back({p + "norm2.weight", {d}, 0.1, 1.0});
    out.push_back({p + "q_norm.weight", {hd}, 0.1, 1.0});
    out.push_back({p + "k_norm.weight", {hd}, 0.1, 1.0});
  }
  out.push_back({"final_norm_video.weight", {d}, 0.1, 1.0});
  add_weight(out, "final_linear_video", ch, d, false);
  return out;
}

const BaseSpec* find_spec(const std::vector<BaseSpec>& specs,
                          const std::string& name) {
  for (const BaseSpec& s : specs)
    if (s.name == name) return &s;
  return nullptr;
}

uint64_t numel(const std::vector<uint64_t>& shape) {
  uint64_t n = 1;
  for (uint64_t d : shape) n *= d;
  return n;
}

std::vector<uint16_t> gen_base(const BaseSpec& spec) {
  const std::vector<float> f =
      gen_values("base:" + spec.name, numel(spec.shape), spec.amp, spec.center);
  std::vector<uint16_t> out(f.size());
  for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16(f[i]);
  return out;
}

void append_u16_le(std::string& s, uint16_t v) {
  s.push_back(static_cast<char>(v & 0xffu));
  s.push_back(static_cast<char>((v >> 8) & 0xffu));
}

void append_f32_le(std::string& s, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  for (int i = 0; i < 4; ++i)
    s.push_back(static_cast<char>((bits >> (8 * i)) & 0xffu));
}

struct RawTensor {
  std::string name;
  std::vector<uint64_t> shape;
  bool bf16 = false;
  std::vector<float> values;
};

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<RawTensor>& tensors) {
  std::string header = "{";
  uint64_t offset = 0;
  std::string body;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const RawTensor& t = tensors[i];
    const uint64_t bytes =
        t.values.size() * (t.bf16 ? sizeof(uint16_t) : sizeof(float));
    if (i) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"" +
              (t.bf16 ? "BF16" : "F32") + "\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s) header += ",";
      header += std::to_string(t.shape[s]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
    for (float v : t.values) {
      if (t.bf16)
        append_u16_le(body, f32_to_bf16(v));
      else
        append_f32_le(body, v);
    }
  }
  header += "}";
  // Pad the JSON header to an 8-byte boundary so the tensor data section is
  // aligned (safetensors convention).
  while (header.size() % 8 != 0) header += ' ';
  std::ofstream f(path, std::ios::binary);
  const uint64_t hlen = header.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(header.data(), std::streamsize(header.size()));
  f.write(body.data(), std::streamsize(body.size()));
}

std::vector<RawTensor> base_raw_tensors(
    const std::vector<BaseSpec>& specs,
    const std::map<std::string, std::vector<uint16_t>>& overrides) {
  std::vector<RawTensor> out;
  out.reserve(specs.size());
  for (const BaseSpec& spec : specs) {
    RawTensor t;
    t.name = spec.name;
    t.shape = spec.shape;
    t.bf16 = true;
    t.values.resize(numel(spec.shape));
    std::vector<uint16_t> weights;
    auto it = overrides.find(spec.name);
    if (it != overrides.end()) {
      weights = it->second;
    } else {
      weights = gen_base(spec);
    }
    for (size_t i = 0; i < weights.size(); ++i)
      t.values[i] = bf16_to_f32(weights[i]);
    out.push_back(std::move(t));
  }
  return out;
}

void write_transformer_dir(
    const std::filesystem::path& dir, const std::vector<BaseSpec>& specs,
    const std::map<std::string, std::vector<uint16_t>>& overrides) {
  std::filesystem::create_directories(dir);
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{\"dim\":" << kDim << ",\"ffn_dim\":" << kFfn
        << ",\"num_heads\":" << kHeads << ",\"num_layers\":" << kLayers
        << ",\"text_dim\":" << kTextDim << ",\"freq_dim\":" << kFreqDim
        << ",\"latent_channels\":" << kChannels << ",\"rope_base\":10000.0}\n";
  }
  const std::vector<RawTensor> tensors = base_raw_tensors(specs, overrides);
  write_safetensors(dir / "model.safetensors", tensors);
  std::string index = "{\"metadata\":{},\"weight_map\":{";
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i) index += ",";
    index += "\"" + tensors[i].name + "\":\"model.safetensors\"";
  }
  index += "}}";
  std::ofstream idx(dir / "diffusion_pytorch_model.safetensors.index.json");
  idx << index;
}

struct PairData {
  std::string target;  // canonical weight name used by the reference merge
  std::string raw_module;
  std::string down_suffix = ".lora_down.weight";
  std::string up_suffix = ".lora_up.weight";
  std::string alpha_suffix = ".alpha";
  uint64_t rows = 0;
  uint64_t cols = 0;
  uint64_t rank = 0;
  double alpha = 0.0;  // equals rank when alpha_suffix is empty
  bool bf16 = false;
  std::vector<float> down;
  std::vector<float> up;
};

PairData make_pair(const std::string& tag, const std::string& target,
                   const std::string& raw_module, uint64_t rows, uint64_t cols,
                   uint64_t rank, bool bf16, bool with_alpha, double alpha) {
  PairData p;
  p.target = target;
  p.raw_module = raw_module;
  p.rows = rows;
  p.cols = cols;
  p.rank = rank;
  p.alpha = with_alpha ? alpha : static_cast<double>(rank);
  p.bf16 = bf16;
  auto gen = [&](const std::string& what, size_t n) {
    std::vector<float> v = gen_values(tag + ":" + what, n, 0.25, 0.0);
    if (bf16) {
      for (float& x : v) x = bf16_to_f32(f32_to_bf16(x));
    }
    return v;
  };
  p.down = gen("down", static_cast<size_t>(rank * cols));
  p.up = gen("up", static_cast<size_t>(rows * rank));
  if (!with_alpha) p.alpha_suffix.clear();
  return p;
}

void write_adapter(const std::filesystem::path& path,
                   const std::vector<PairData>& pairs) {
  std::vector<RawTensor> tensors;
  for (const PairData& p : pairs) {
    tensors.push_back({p.raw_module + p.down_suffix, {p.rank, p.cols}, p.bf16,
                       p.down});
    tensors.push_back({p.raw_module + p.up_suffix, {p.rows, p.rank}, p.bf16,
                       p.up});
    if (!p.alpha_suffix.empty())
      tensors.push_back({p.raw_module + p.alpha_suffix,
                         {1},
                         false,
                         {static_cast<float>(p.alpha)}});
  }
  write_safetensors(path, tensors);
}

std::map<std::string, std::vector<uint16_t>> reference_override(
    const std::vector<BaseSpec>& specs,
    const std::vector<std::pair<float, std::vector<PairData>>>& adapters) {
  std::map<std::string, std::vector<uint16_t>> out;
  for (const BaseSpec& spec : specs) {
    if (spec.shape.size() != 2) continue;
    const uint64_t rows = spec.shape[0], cols = spec.shape[1];
    bool used = false;
    for (const auto& [scale, pairs] : adapters)
      for (const PairData& p : pairs)
        if (p.target == spec.name) used = true;
    if (!used) continue;
    const std::vector<uint16_t> base = gen_base(spec);
    std::vector<uint16_t> merged(base.size());
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t c = 0; c < cols; ++c) {
        double delta = 0.0;
        for (const auto& [user_scale, pairs] : adapters) {
          for (const PairData& p : pairs) {
            if (p.target != spec.name) continue;
            double acc = 0.0;
            for (uint64_t k = 0; k < p.rank; ++k)
              acc += double(p.up[r * p.rank + k]) *
                     double(p.down[k * cols + c]);
            const double f = double(user_scale) * p.alpha / double(p.rank);
            delta += f * acc;
          }
        }
        const size_t idx = static_cast<size_t>(r * cols + c);
        const float v =
            static_cast<float>(double(bf16_to_f32(base[idx])) + delta);
        merged[idx] = f32_to_bf16(v);
      }
    }
    out.emplace(spec.name, std::move(merged));
  }
  return out;
}

std::vector<float> make_input(const std::string& tag, size_t n) {
  return gen_values(tag, n, 1.0, 0.0);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return INFINITY;
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

}  // namespace

int main() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("sb-moss-lora-test-" + std::to_string(::getpid()));
  std::filesystem::create_directories(root);

  const DitConfig cfg = test_cfg();
  const std::vector<BaseSpec> specs = base_specs();

  // Target table and key-variant parsing.
  auto targets = moss_lora_targets(cfg);
  check(targets.has_value(), "moss_lora_targets succeeds");
  if (targets) {
    check(targets->size() == 29,
          "target count 29 (got " + std::to_string(targets->size()) + ")");
  }

  const float a_scale = 0.6f;
  const float b_scale = 1.25f;

  // Adapter A (F32): Kohya flattened key with alpha, and canonical key using
  // lora_A/lora_B with no alpha.
  std::vector<PairData> adapter_a;
  adapter_a.push_back(make_pair(
      "A0", "layers.0.proj.q.weight", "lora_unet_layers_0_proj_q", kDim, kDim,
      2, false, true, 4.0));
  {
    PairData p = make_pair("A1", "layers.1.proj.v.weight", "layers.1.proj.v",
                           kDim, kDim, 4, false, false, 0.0);
    p.down_suffix = ".lora_A.weight";
    p.up_suffix = ".lora_B.weight";
    adapter_a.push_back(std::move(p));
  }

  // Adapter B (BF16): PEFT adapter-id diffusers key overlapping adapter A's
  // q projection with a different rank/alpha, a diffusers FFN key, and a text
  // block FFN key.
  std::vector<PairData> adapter_b;
  {
    PairData p = make_pair(
        "B0", "layers.0.proj.q.weight",
        "base_model.model.transformer_blocks.0.attn1.to_q", kDim, kDim, 4,
        true, true, 8.0);
    p.down_suffix = ".lora_A.default.weight";
    p.up_suffix = ".lora_B.default.weight";
    p.alpha_suffix = ".alpha";
    adapter_b.push_back(std::move(p));
  }
  adapter_b.push_back(make_pair(
      "B1", "layers.1.proj.ffn_down.weight",
      "transformer_blocks.1.ff.net.2", kDim, kFfn, 2, true, false, 0.0));
  adapter_b.push_back(make_pair(
      "B2", "text_embedder.blocks.1.ffn_up.weight",
      "text_embedder.blocks.1.ffn_up", kFfn, kDim, 2, true, false, 0.0));

  const auto path_a = root / "adapter_a.safetensors";
  const auto path_b = root / "adapter_b.safetensors";
  write_adapter(path_a, adapter_a);
  write_adapter(path_b, adapter_b);

  // Direct load diagnostics and effective scales.
  auto loaded_a = load_moss_lora(path_a, a_scale, cfg);
  check(loaded_a.has_value(),
        "adapter A loads: " + (loaded_a ? "ok" : loaded_a.error()));
  if (loaded_a) {
    check(loaded_a->tensors.size() == 2, "adapter A has two targets");
    const auto& q = loaded_a->tensors.at("layers.0.proj.q.weight");
    check(q.rows == static_cast<uint64_t>(kDim) &&
              q.cols == static_cast<uint64_t>(kDim) && q.rank == 2,
          "adapter A q shape/rank");
    check(std::fabs(q.scale - double(a_scale) * 4.0 / 2.0) < 1e-6,
          "adapter A q scale = user_scale * alpha / rank");
    const auto& v = loaded_a->tensors.at("layers.1.proj.v.weight");
    check(std::fabs(v.scale - double(a_scale)) < 1e-6,
          "default alpha equals rank");
  }
  auto loaded_b = load_moss_lora(path_b, b_scale, cfg);
  check(loaded_b.has_value(),
        "adapter B loads: " + (loaded_b ? "ok" : loaded_b.error()));
  if (loaded_b) {
    check(loaded_b->tensors.size() == 3, "adapter B has three targets");
    check(loaded_b->tensors.count("layers.0.proj.q.weight") == 1 &&
              loaded_b->tensors.count("layers.1.proj.ffn_down.weight") == 1 &&
              loaded_b->tensors.count("text_embedder.blocks.1.ffn_up.weight") ==
                  1,
          "adapter B key variants map to canonical targets");
  }

  // Scale zero has no effect and skips merging.
  auto zero_a = load_moss_lora(path_a, 0.0f, cfg);
  check(zero_a.has_value() && !moss_lora_has_effect({*zero_a}),
        "scale 0 adapter has no effect");
  {
    std::vector<uint16_t> out;
    const std::vector<uint16_t> base(static_cast<size_t>(kDim * kDim), 0);
    auto r = merge_moss_lora_tensor("layers.0.proj.q.weight", kDim, kDim,
                                    base.data(), {&*zero_a}, out);
    check(r.has_value() && !*r, "merge with scale 0 returns false");
  }

  // Error diagnostics.
  const auto bad_dir = root / "bad";
  std::filesystem::create_directories(bad_dir);
  auto expect_error = [&](const std::string& file,
                          const std::vector<RawTensor>& tensors,
                          const std::string& needle, float scale = 1.0f) {
    const auto p = bad_dir / file;
    write_safetensors(p, tensors);
    auto r = load_moss_lora(p, scale, cfg);
    check(!r.has_value(), file + " rejected");
    if (!r)
      check(r.error().find(needle) != std::string::npos,
            file + " error contains \"" + needle + "\" (got: " + r.error() +
                ")");
  };
  {
    std::vector<float> d(2 * kDim, 0.1f), u(kDim * 2, 0.1f);
    expect_error("unmatched.safetensors",
                 {{"layers.0.proj.nope.lora_down.weight", {2, kDim}, false, d},
                  {"layers.0.proj.nope.lora_up.weight", {kDim, 2}, false, u}},
                 "unmatched target");
    expect_error("rank.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim}, false, d},
                  {"layers.0.proj.q.lora_up.weight", {kDim, 3}, false,
                   std::vector<float>(kDim * 3, 0.1f)}},
                 "rank mismatch");
    expect_error("shape.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim - 32}, false,
                   std::vector<float>(2 * (kDim - 32), 0.1f)},
                  {"layers.0.proj.q.lora_up.weight", {kDim, 2}, false, u}},
                 "shape mismatch");
    expect_error("incomplete.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim}, false, d}},
                 "incomplete pair");
    expect_error("duplicate.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim}, false, d},
                  {"layers.0.proj.q.lora_A.weight", {2, kDim}, false, d},
                  {"layers.0.proj.q.lora_up.weight", {kDim, 2}, false, u}},
                 "duplicate");
    expect_error("unsupported.safetensors",
                 {{"layers.0.proj.q.lora_magic.weight", {2, kDim}, false, d}},
                 "unsupported tensor");
    expect_error("alpha_scalar.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim}, false, d},
                  {"layers.0.proj.q.lora_up.weight", {kDim, 2}, false, u},
                  {"layers.0.proj.q.alpha", {2}, false, {1.0f, 2.0f}}},
                 "alpha must be a scalar");
    expect_error("alpha_nan.safetensors",
                 {{"layers.0.proj.q.lora_down.weight", {2, kDim}, false, d},
                  {"layers.0.proj.q.lora_up.weight", {kDim, 2}, false, u},
                  {"layers.0.proj.q.alpha", {1}, false, {NAN}}},
                 "alpha is not finite");
    expect_error("empty.safetensors",
                 {{"foo.weight", {1}, false, {1.0f}}}, "no LoRA tensors");
    auto nan_scale = load_moss_lora(path_a, NAN, cfg);
    check(!nan_scale.has_value() &&
              nan_scale.error().find("scale must be finite") !=
                  std::string::npos,
          "non-finite user scale rejected");
  }

  // Build the base checkpoint and independently merged reference checkpoint.
  const auto transformer_dir = root / "transformer";
  const auto ref_dir = root / "transformer_ref";
  write_transformer_dir(transformer_dir, specs, {});
  const auto overrides = reference_override(
      specs, {{a_scale, adapter_a}, {b_scale, adapter_b}});
  check(overrides.size() == 4, "reference overrides four tensors");
  write_transformer_dir(ref_dir, specs, overrides);

  const int64_t height = 2, width = 2, text_len = 2;
  const size_t hw = static_cast<size_t>(height * width);
  const std::vector<float> hidden = make_input(
      "hidden", static_cast<size_t>(kChannels) * hw);
  const std::vector<float> text =
      make_input("text", static_cast<size_t>(text_len * kTextDim));
  const float timestep = 321.0f;

  auto base_model = DiffusionTransformer::load(transformer_dir);
  check(base_model.has_value(),
        "CPU base loads: " + (base_model ? "ok" : base_model.error()));
  auto lora_model = DiffusionTransformer::load(
      transformer_dir, {{path_a, a_scale}, {path_b, b_scale}});
  check(lora_model.has_value(),
        "CPU LoRA model loads: " + (lora_model ? "ok" : lora_model.error()));
  auto zero_model = DiffusionTransformer::load(
      transformer_dir, {{path_a, 0.0f}, {path_b, 0.0f}});
  check(zero_model.has_value(), "CPU zero-scale loads");
  auto ref_model = DiffusionTransformer::load(ref_dir);
  check(ref_model.has_value(),
        "CPU reference loads: " + (ref_model ? "ok" : ref_model.error()));

  if (base_model && lora_model && zero_model && ref_model) {
    auto base_out = (*base_model)->forward(hidden, height, width, timestep,
                                           text, text_len);
    auto zero_out = (*zero_model)->forward(hidden, height, width, timestep,
                                           text, text_len);
    auto lora_out = (*lora_model)->forward(hidden, height, width, timestep,
                                           text, text_len);
    auto lora_out2 = (*lora_model)->forward(hidden, height, width, timestep,
                                            text, text_len);
    auto ref_out = (*ref_model)->forward(hidden, height, width, timestep, text,
                                         text_len);
    check(base_out.has_value() && zero_out.has_value() &&
              lora_out.has_value() && lora_out2.has_value() &&
              ref_out.has_value(),
          "CPU forwards succeed");
    if (base_out && zero_out && lora_out && lora_out2 && ref_out) {
      check(base_out->values == zero_out->values,
            "scale=0 output is byte-identical to no LoRA");
      check(lora_out->values == lora_out2->values,
            "CPU LoRA forward is deterministic");
      const double diff =
          max_abs_diff(base_out->values, lora_out->values);
      check(diff > 1e-4,
            "LoRA changes CPU output (max_abs_diff " +
                std::to_string(diff) + ")");
      const double ref_diff =
          max_abs_diff(lora_out->values, ref_out->values);
      check(ref_diff == 0.0,
            "double LoRA CPU output matches merged reference exactly (max " +
                std::to_string(ref_diff) + ")");
    }
  }

  // C ABI argument validation.
  {
    boom_image_model* model = nullptr;
    boom_error* err = nullptr;
    const char* one_path = "adapter.safetensors";
    const float good_scale[1] = {1.0f};
    const float empty_scale[1] = {0.0f};
    const float nan_scale[1] = {NAN};
    const auto tdir = transformer_dir.string();
    boom_status st = boom_image_model_load_loras(
        tdir.c_str(), nullptr, good_scale, 1, &model, &err);
    check(st == BOOM_ERR_BINDING && model == nullptr && err != nullptr,
          "C ABI rejects NULL lora_paths");
    if (err) boom_error_free(err);
    err = nullptr;
    const char* paths[1] = {one_path};
    st = boom_image_model_load_loras(tdir.c_str(), paths, good_scale, 0,
                                     &model, &err);
    check(st == BOOM_ERR_BINDING && model == nullptr && err != nullptr,
          "C ABI rejects lora_count == 0");
    if (err) boom_error_free(err);
    err = nullptr;
    const char* empty_path[1] = {""};
    st = boom_image_model_load_loras(tdir.c_str(), empty_path, good_scale, 1,
                                     &model, &err);
    check(st == BOOM_ERR_BINDING && model == nullptr && err != nullptr,
          "C ABI rejects empty lora path");
    if (err) boom_error_free(err);
    err = nullptr;
    st = boom_image_model_load_loras(tdir.c_str(), paths, nan_scale, 1, &model,
                                     &err);
    check(st == BOOM_ERR_BINDING && model == nullptr && err != nullptr,
          "C ABI rejects non-finite scale");
    if (err) boom_error_free(err);
    err = nullptr;
    st = boom_image_model_load_loras(tdir.c_str(), paths, empty_scale, 1,
                                     nullptr, &err);
    check(st == BOOM_ERR_INTERNAL && err == nullptr,
          "C ABI rejects NULL out handle");
    if (err) boom_error_free(err);
  }

#if defined(BOOM_TEST_CUDA)
  if (dit_cuda_available()) {
    const auto cache = root / "cache";
    std::filesystem::create_directories(cache);
    const char* old_cache = std::getenv("SONICBOOM_WEIGHT_CACHE");
    std::string saved = old_cache ? std::string(old_cache) : std::string();
    setenv("SONICBOOM_WEIGHT_CACHE", cache.c_str(), 1);

    auto cuda_base = CudaDiffusionTransformer::load(transformer_dir);
    check(cuda_base.has_value(),
          "CUDA base loads: " + (cuda_base ? "ok" : cuda_base.error()));
    auto cuda_zero = CudaDiffusionTransformer::load(
        transformer_dir, {{path_a, 0.0f}, {path_b, 0.0f}});
    check(cuda_zero.has_value(),
          "CUDA zero-scale loads: " +
              (cuda_zero ? "ok" : cuda_zero.error()));
    auto cuda_lora = CudaDiffusionTransformer::load(
        transformer_dir, {{path_a, a_scale}, {path_b, b_scale}});
    check(cuda_lora.has_value(),
          "CUDA LoRA loads (bypassing weight cache): " +
              (cuda_lora ? "ok" : cuda_lora.error()));
    if (cuda_base && cuda_zero && cuda_lora) {
      auto cb = (*cuda_base)->forward(hidden, height, width, timestep, text,
                                      text_len);
      auto cz = (*cuda_zero)->forward(hidden, height, width, timestep, text,
                                      text_len);
      auto cl = (*cuda_lora)->forward(hidden, height, width, timestep, text,
                                      text_len);
      auto cl2 = (*cuda_lora)->forward(hidden, height, width, timestep, text,
                                       text_len);
      check(cb.has_value() && cz.has_value() && cl.has_value() &&
                cl2.has_value(),
            "CUDA forwards succeed");
      if (cb && cz && cl && cl2) {
        bool finite = true;
        for (float v : cl->values) finite = finite && std::isfinite(v);
        check(finite, "CUDA LoRA output finite");
        check(cb->values == cz->values,
              "CUDA scale=0 output is byte-identical to no LoRA");
        const double diff = max_abs_diff(cb->values, cl->values);
        check(diff > 1e-4,
              "CUDA LoRA changes output (max_abs_diff " +
                  std::to_string(diff) + ")");
        check(cl->values == cl2->values,
              "CUDA LoRA forward is deterministic");
      }
    }
    if (old_cache)
      setenv("SONICBOOM_WEIGHT_CACHE", saved.c_str(), 1);
    else
      unsetenv("SONICBOOM_WEIGHT_CACHE");
  }
#endif

  std::filesystem::remove_all(root);
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_moss_lora: ok\n";
  return 0;
}
