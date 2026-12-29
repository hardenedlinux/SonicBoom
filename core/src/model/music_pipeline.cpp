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

// End-to-end music pipeline: Stage A Looped Transformer planner, Stage B
// Flow-Matching DiT over 128-channel 25 Hz latents with 768-frame sliding
// windows, Stage C 48 kHz stereo decoder + raised-cosine OLA streaming. Also
// hosts the external config.json + safetensors/GGUF weight loader and the
// deterministic synthetic-weight builder.

#include "sonicboom/model/music_pipeline.h"

#include "music_dit_engine.h"

#include "../safetensors/json.h"

#include <sonicboom/gguf/reader.h>
#include <sonicboom/safetensors/reader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::model {
namespace {

constexpr uint64_t kMaxSynth53 = 1ull << 53;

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
    return static_cast<float>(next() >> 11) / static_cast<float>(kMaxSynth53);
  }
  float normal() {
    const float u1 = std::max(1e-7f, uniform());
    const float u2 = uniform();
    return std::sqrt(-2.0f * std::log(u1)) *
           std::cos(6.2831853071795864769f * u2);
  }
};

void fill_normal(std::vector<float>* v, size_t n, float scale, SplitMix64* rng) {
  v->resize(n);
  for (float& x : *v) {
    const float y = rng->normal() * scale;
    x = std::isfinite(y) ? y : 0.0f;
  }
}

float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float bf16_to_float(uint16_t h) {
  const uint32_t bits = uint32_t(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::string shape_str(const std::vector<uint64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

std::expected<std::string, std::string> read_text_file(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof())
    return std::unexpected("cannot read " + path.string());
  return ss.str();
}

// ---------------------------------------------------------------- tensor store

class TensorStore {
 public:
  enum class Kind { None, Single, Sharded, Gguf };

  bool open(const std::filesystem::path& dir, std::string* error) {
    const auto index = dir / "model.safetensors.index.json";
    const auto single = dir / "model.safetensors";
    const auto gguf_path = dir / "model.gguf";
    std::error_code ec;
    if (std::filesystem::exists(index, ec)) {
      auto r = safetensors::ShardedReader::load(index);
      if (!r) {
        if (error) *error = "music model: " + index.string() + ": " + r.error().message;
        return false;
      }
      sharded_ = std::make_unique<safetensors::ShardedReader>(std::move(*r));
      kind_ = Kind::Sharded;
      return true;
    }
    if (std::filesystem::exists(single, ec)) {
      auto r = safetensors::Reader::load(single);
      if (!r) {
        if (error) *error = "music model: " + single.string() + ": " + r.error().message;
        return false;
      }
      single_ = std::make_unique<safetensors::Reader>(std::move(*r));
      kind_ = Kind::Single;
      return true;
    }
    if (std::filesystem::exists(gguf_path, ec)) {
      auto r = gguf::Reader::load(gguf_path);
      if (!r) {
        if (error) *error = "music model: " + gguf_path.string() + ": " + r.error().message;
        return false;
      }
      gguf_ = std::make_unique<gguf::Reader>(std::move(*r));
      kind_ = Kind::Gguf;
      return true;
    }
    if (error)
      *error = "music model: " + dir.string() +
               " has no model.safetensors, model.safetensors.index.json or "
               "model.gguf";
    return false;
  }

  bool has(std::string_view name) const {
    switch (kind_) {
      case Kind::Single:
        return single_->tensor(name) != nullptr;
      case Kind::Sharded:
        return sharded_->tensor(name) != nullptr;
      case Kind::Gguf:
        return gguf_->tensor(name) != nullptr;
      case Kind::None:
        break;
    }
    return false;
  }

  std::expected<std::vector<float>, std::string> get_f32(
      const std::string& name, const std::vector<uint64_t>& expected) const {
    auto fail = [&](const std::string& why) {
      return std::unexpected("music model: tensor " + name + ": " + why);
    };
    uint64_t n = 0;
    std::vector<uint64_t> shape;
    std::span<const std::byte> data;
    int fmt = 0;  // 0 f32, 1 f16, 2 bf16
    if (kind_ == Kind::Single) {
      const auto* t = single_->tensor(name);
      if (!t) return fail("missing");
      n = t->n_elements;
      shape = t->shape;
      auto d = single_->tensor_data(*t);
      if (!d) return fail("unreadable data");
      data = *d;
      if (t->dtype == safetensors::DType::F32) fmt = 0;
      else if (t->dtype == safetensors::DType::F16) fmt = 1;
      else if (t->dtype == safetensors::DType::BF16) fmt = 2;
      else return fail("unsupported dtype " +
                       std::string(safetensors::dtype_name(t->dtype)) +
                       " (expected F32/F16/BF16)");
    } else if (kind_ == Kind::Sharded) {
      const auto* t = sharded_->tensor(name);
      if (!t) return fail("missing");
      n = t->info.n_elements;
      shape = t->info.shape;
      auto d = sharded_->tensor_data(name);
      if (!d) return fail("unreadable data");
      data = *d;
      if (t->info.dtype == safetensors::DType::F32) fmt = 0;
      else if (t->info.dtype == safetensors::DType::F16) fmt = 1;
      else if (t->info.dtype == safetensors::DType::BF16) fmt = 2;
      else return fail("unsupported dtype " +
                       std::string(safetensors::dtype_name(t->info.dtype)) +
                       " (expected F32/F16/BF16)");
    } else if (kind_ == Kind::Gguf) {
      const auto* t = gguf_->tensor(name);
      if (!t) return fail("missing");
      n = t->n_elements;
      // GGUF dims are fastest-moving first; reverse for row-major shape.
      shape.assign(t->dims.rbegin(), t->dims.rend());
      auto d = gguf_->tensor_data(*t);
      if (!d) return fail("unreadable data");
      data = *d;
      if (t->type == 0) fmt = 0;
      else if (t->type == 1) fmt = 1;
      else if (t->type == 30) fmt = 2;
      else return fail("unsupported ggml type " + std::to_string(t->type) +
                       " (" + std::string(gguf::ggml_type_name(t->type)) +
                       "; expected F32/F16/BF16)");
    } else {
      return fail("no tensor store");
    }
    if (shape != expected)
      return fail("shape " + shape_str(shape) + " != expected " +
                  shape_str(expected));
    const size_t elem_bytes = fmt == 0 ? 4 : 2;
    if (data.size() < size_t(n) * elem_bytes)
      return fail("truncated data");
    std::vector<float> out(static_cast<size_t>(n));
    if (fmt == 0) {
      std::memcpy(out.data(), data.data(), size_t(n) * sizeof(float));
    } else if (fmt == 1) {
      for (size_t i = 0; i < size_t(n); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, data.data() + i * 2, 2);
        out[i] = half_to_float(raw);
      }
    } else {
      for (size_t i = 0; i < size_t(n); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, data.data() + i * 2, 2);
        out[i] = bf16_to_float(raw);
      }
    }
    return out;
  }

  static std::vector<uint64_t> shape(std::initializer_list<uint64_t> s) {
    return std::vector<uint64_t>(s);
  }

 private:
  Kind kind_ = Kind::None;
  std::unique_ptr<safetensors::Reader> single_;
  std::unique_ptr<safetensors::ShardedReader> sharded_;
  std::unique_ptr<gguf::Reader> gguf_;
};

// --------------------------------------------------------------- config JSON

bool read_u32_field(const safetensors::detail::JsonValue& root,
                    const char* section, const char* key, uint32_t* dest,
                    std::string* error) {
  const safetensors::detail::JsonValue* v = root.find(key);
  if (!v && section) {
    if (const auto* s = root.find(section); s) v = s->find(key);
  }
  if (!v) return true;
  if (v->type != safetensors::detail::JsonValue::Type::Number ||
      !v->is_integer || v->integer < 0 ||
      uint64_t(v->integer) > std::numeric_limits<uint32_t>::max()) {
    if (error)
      *error = std::string("config.json: ") + key +
               " must be a non-negative 32-bit integer";
    return false;
  }
  *dest = static_cast<uint32_t>(v->integer);
  return true;
}

bool read_f32_field(const safetensors::detail::JsonValue& root,
                    const char* section, const char* key, float* dest,
                    std::string* error) {
  const safetensors::detail::JsonValue* v = root.find(key);
  if (!v && section) {
    if (const auto* s = root.find(section); s) v = s->find(key);
  }
  if (!v) return true;
  if (v->type != safetensors::detail::JsonValue::Type::Number) {
    if (error) *error = std::string("config.json: ") + key + " must be a number";
    return false;
  }
  *dest = static_cast<float>(v->number);
  return true;
}

std::expected<MusicPipelineWeights, std::string> load_from_store(
    const std::filesystem::path& dir) {
  auto text = read_text_file(dir / "config.json");
  if (!text) return std::unexpected("music model: " + text.error());
  std::string jerr;
  auto root_opt = safetensors::detail::parse_json(*text, &jerr);
  if (!root_opt)
    return std::unexpected("music model: config.json: " + jerr);
  const auto& root = *root_opt;

  MusicPipelineConfig defaults;
  MusicPipelineWeights w;
  w.loop_config = defaults.loop;
  w.geometry = defaults.geometry;
  w.dit_config = defaults.dit;
  w.vocab_size = defaults.vocab_size;
  std::string cerr;
  bool ok = true;
  ok = ok && read_u32_field(root, "loop", "hidden_size", &w.geometry.hidden, &cerr);
  ok = ok && read_u32_field(root, "loop", "prelude_layers",
                            &w.loop_config.prelude_layers, &cerr);
  ok = ok && read_u32_field(root, "loop", "recurrent_layers",
                            &w.loop_config.recurrent_layers, &cerr);
  ok = ok && read_u32_field(root, "loop", "coda_layers",
                            &w.loop_config.coda_layers, &cerr);
  ok = ok && read_u32_field(root, "loop", "num_passes",
                            &w.loop_config.num_passes, &cerr);
  ok = ok && read_u32_field(root, "loop", "ffn_dim", &w.geometry.ffn_dim, &cerr);
  ok = ok && read_u32_field(root, "loop", "attn_heads",
                            &w.geometry.attn_heads, &cerr);
  ok = ok && read_u32_field(root, "loop", "attn_head_dim",
                            &w.geometry.attn_head_dim, &cerr);
  ok = ok && read_u32_field(root, "loop", "gdn_key_heads",
                            &w.geometry.gdn_key_heads, &cerr);
  ok = ok && read_u32_field(root, "loop", "gdn_value_heads",
                            &w.geometry.gdn_value_heads, &cerr);
  ok = ok && read_u32_field(root, "loop", "gdn_head_dim",
                            &w.geometry.gdn_head_dim, &cerr);
  ok = ok && read_u32_field(root, "loop", "gdn_kernel",
                            &w.geometry.gdn_kernel, &cerr);
  ok = ok && read_f32_field(root, "loop", "rms_eps", &w.geometry.rms_eps, &cerr);
  ok = ok && read_f32_field(root, "loop", "input_write_alpha",
                            &w.loop_config.input_write_alpha, &cerr);
  ok = ok && read_u32_field(root, "dit", "latent_channels",
                            &w.dit_config.latent_channels, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_hidden_size",
                            &w.dit_config.hidden_size, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_num_layers",
                            &w.dit_config.num_layers, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_num_heads",
                            &w.dit_config.num_heads, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_head_dim",
                            &w.dit_config.head_dim, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_ffn_dim",
                            &w.dit_config.ffn_dim, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_cond_dim",
                            &w.dit_config.cond_dim, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_time_dim",
                            &w.dit_config.time_dim, &cerr);
  ok = ok && read_u32_field(root, "dit", "dit_max_window_frames",
                            &w.dit_config.max_window_frames, &cerr);
  ok = ok && read_f32_field(root, "dit", "rms_eps", &w.dit_config.rms_eps,
                            &cerr);
  ok = ok && read_u32_field(root, "planner", "vocab_size", &w.vocab_size,
                            &cerr);
  if (!ok) return std::unexpected("music model: " + cerr);
  if (w.geometry.hidden == 0 || w.geometry.ffn_dim == 0)
    return std::unexpected("music model: config.json needs non-zero "
                           "hidden_size and ffn_dim");
  if (w.vocab_size == 0)
    return std::unexpected("music model: vocab_size must be non-zero");
  if (w.dit_config.latent_channels != kMusicLatentChannels)
    return std::unexpected("music model: dit latent_channels must be 128");

  TensorStore store;
  std::string oerr;
  if (!store.open(dir, &oerr)) return std::unexpected(oerr);

  using S = TensorStore;
  const uint32_t H = w.geometry.hidden;
  const uint32_t F = w.geometry.ffn_dim;
  const uint32_t attn_H = w.geometry.attn_heads;
  const uint32_t attn_D = w.geometry.attn_head_dim;
  const uint32_t gk = w.geometry.gdn_key_heads;
  const uint32_t gv = w.geometry.gdn_value_heads;
  const uint32_t gd = w.geometry.gdn_head_dim;
  const uint32_t gkern = w.geometry.gdn_kernel;
  if (attn_H == 0 || attn_D == 0 || uint64_t(attn_H) * attn_D != H)
    return std::unexpected("music model: attn_heads * attn_head_dim must "
                           "equal hidden_size");
  if (gk == 0 || gv == 0 || gd == 0 || gkern == 0 ||
      gv % gk != 0 || uint64_t(gv) * gd != H)
    return std::unexpected("music model: invalid GDN geometry");
  const uint32_t C = 2 * gk * gd + gv * gd;

  auto embed = store.get_f32("planner.embed", S::shape({w.vocab_size, H}));
  if (!embed) return std::unexpected(embed.error());
  w.planner_embed = std::move(*embed);
  auto proj = store.get_f32("planner.proj",
                            S::shape({w.dit_config.cond_dim, H}));
  if (!proj) return std::unexpected(proj.error());
  w.planner_proj = std::move(*proj);

  auto loop_ok = validateLoopedTransformerConfig(w.loop_config, H);
  if (!loop_ok) return std::unexpected("music model: " + loop_ok.error());
  const uint32_t physical = w.loop_config.physicalWeightLayers();
  w.loop_weights.hidden = H;
  w.loop_weights.layers.resize(physical);
  w.loop_config.layer_kinds.clear();
  for (uint32_t i = 0; i < physical; ++i) {
    const std::string p = "loop.layers." + std::to_string(i) + ".";
    LoopedLayerWeights& lw = w.loop_weights.layers[i];
    LoopedLayerShape& s = lw.shape;
    s.hidden = H;
    s.attn_heads = attn_H;
    s.attn_head_dim = attn_D;
    s.gdn_key_heads = gk;
    s.gdn_value_heads = gv;
    s.gdn_head_dim = gd;
    s.gdn_kernel = gkern;
    s.ffn_dim = F;
    s.rms_eps = w.geometry.rms_eps;
    const bool full_attn =
        store.has(p + "wq") || store.has(p + "wk") || store.has(p + "wv");
    s.kind = full_attn ? LoopedLayerKind::FullAttention : LoopedLayerKind::Gdn;
    w.loop_config.layer_kinds.push_back(s.kind);
    auto attn_norm = store.get_f32(p + "attn_norm", S::shape({H}));
    auto ffn_norm = store.get_f32(p + "ffn_norm", S::shape({H}));
    if (!attn_norm) return std::unexpected(attn_norm.error());
    if (!ffn_norm) return std::unexpected(ffn_norm.error());
    lw.attn_norm = std::move(*attn_norm);
    lw.ffn_norm = std::move(*ffn_norm);
    if (s.kind == LoopedLayerKind::FullAttention) {
      auto wq = store.get_f32(p + "wq", S::shape({H, H}));
      auto wk = store.get_f32(p + "wk", S::shape({H, H}));
      auto wv = store.get_f32(p + "wv", S::shape({H, H}));
      auto wo = store.get_f32(p + "wo", S::shape({H, H}));
      if (!wq) return std::unexpected(wq.error());
      if (!wk) return std::unexpected(wk.error());
      if (!wv) return std::unexpected(wv.error());
      if (!wo) return std::unexpected(wo.error());
      lw.wq = std::move(*wq);
      lw.wk = std::move(*wk);
      lw.wv = std::move(*wv);
      lw.wo = std::move(*wo);
    } else {
      auto wqkv = store.get_f32(p + "wqkv", S::shape({C, H}));
      auto wb = store.get_f32(p + "w_beta", S::shape({gv, H}));
      auto wa = store.get_f32(p + "w_alpha", S::shape({gv, H}));
      auto gout = store.get_f32(p + "gdn_out", S::shape({H, uint64_t(gv) * gd}));
      auto gconv = store.get_f32(p + "gdn_conv", S::shape({uint64_t(C) * gkern}));
      auto gdt = store.get_f32(p + "gdn_dt", S::shape({gv}));
      auto ga = store.get_f32(p + "gdn_a", S::shape({gv}));
      if (!wqkv) return std::unexpected(wqkv.error());
      if (!wb) return std::unexpected(wb.error());
      if (!wa) return std::unexpected(wa.error());
      if (!gout) return std::unexpected(gout.error());
      if (!gconv) return std::unexpected(gconv.error());
      if (!gdt) return std::unexpected(gdt.error());
      if (!ga) return std::unexpected(ga.error());
      lw.wqkv = std::move(*wqkv);
      lw.w_beta = std::move(*wb);
      lw.w_alpha = std::move(*wa);
      lw.gdn_out = std::move(*gout);
      lw.gdn_conv = std::move(*gconv);
      lw.gdn_dt = std::move(*gdt);
      lw.gdn_a = std::move(*ga);
    }
    auto wg = store.get_f32(p + "w_gate", S::shape({F, H}));
    auto wu = store.get_f32(p + "w_up", S::shape({F, H}));
    auto wd = store.get_f32(p + "w_down", S::shape({H, F}));
    if (!wg) return std::unexpected(wg.error());
    if (!wu) return std::unexpected(wu.error());
    if (!wd) return std::unexpected(wd.error());
    lw.w_gate = std::move(*wg);
    lw.w_up = std::move(*wu);
    lw.w_down = std::move(*wd);
  }

  const MusicDitConfig& dc = w.dit_config;
  auto dit_ok = validateMusicDitConfig(dc);
  if (!dit_ok) return std::unexpected("music model: " + dit_ok.error());
  const uint32_t DL = dc.latent_channels;
  const uint32_t DD = dc.hidden_size;
  const uint32_t DF = dc.ffn_dim;
  const uint32_t DC = dc.cond_dim;
  const uint32_t DT = dc.time_dim;
  auto xp = store.get_f32("dit.x_proj", S::shape({DD, DL}));
  auto cp = store.get_f32("dit.cond_proj", S::shape({DD, DC}));
  auto tw1 = store.get_f32("dit.time_w1", S::shape({DD, DT}));
  auto tw2 = store.get_f32("dit.time_w2", S::shape({DD, DD}));
  auto on = store.get_f32("dit.out_norm", S::shape({DD}));
  auto op = store.get_f32("dit.out_proj", S::shape({DL, DD}));
  if (!xp) return std::unexpected(xp.error());
  if (!cp) return std::unexpected(cp.error());
  if (!tw1) return std::unexpected(tw1.error());
  if (!tw2) return std::unexpected(tw2.error());
  if (!on) return std::unexpected(on.error());
  if (!op) return std::unexpected(op.error());
  w.dit_weights.x_proj = std::move(*xp);
  w.dit_weights.cond_proj = std::move(*cp);
  w.dit_weights.time_w1 = std::move(*tw1);
  w.dit_weights.time_w2 = std::move(*tw2);
  w.dit_weights.out_norm = std::move(*on);
  w.dit_weights.out_proj = std::move(*op);
  w.dit_weights.layers.resize(dc.num_layers);
  for (uint32_t i = 0; i < dc.num_layers; ++i) {
    const std::string p = "dit.layers." + std::to_string(i) + ".";
    MusicDitLayerWeights& l = w.dit_weights.layers[i];
    auto n1 = store.get_f32(p + "norm1", S::shape({DD}));
    auto wqkv = store.get_f32(p + "wqkv", S::shape({3 * uint64_t(DD), DD}));
    auto wo = store.get_f32(p + "wo", S::shape({DD, DD}));
    auto n2 = store.get_f32(p + "norm2", S::shape({DD}));
    auto wg = store.get_f32(p + "w_gate", S::shape({DF, DD}));
    auto wu = store.get_f32(p + "w_up", S::shape({DF, DD}));
    auto wd = store.get_f32(p + "w_down", S::shape({DD, DF}));
    if (!n1) return std::unexpected(n1.error());
    if (!wqkv) return std::unexpected(wqkv.error());
    if (!wo) return std::unexpected(wo.error());
    if (!n2) return std::unexpected(n2.error());
    if (!wg) return std::unexpected(wg.error());
    if (!wu) return std::unexpected(wu.error());
    if (!wd) return std::unexpected(wd.error());
    l.norm1 = std::move(*n1);
    l.wqkv = std::move(*wqkv);
    l.wo = std::move(*wo);
    l.norm2 = std::move(*n2);
    l.w_gate = std::move(*wg);
    l.w_up = std::move(*wu);
    l.w_down = std::move(*wd);
  }
  auto dit_w_ok = validateMusicDitWeights(dc, w.dit_weights);
  if (!dit_w_ok) return std::unexpected("music model: " + dit_w_ok.error());

  auto cw = store.get_f32("decoder.conv_weight", S::shape({128, 3, 128}));
  auto cb = store.get_f32("decoder.conv_bias", S::shape({128}));
  auto hlw = store.get_f32("decoder.head_l_weight",
                           S::shape({kMusicSpectrumStride, 128}));
  auto hlb = store.get_f32("decoder.head_l_bias", S::shape({kMusicSpectrumStride}));
  auto hrw = store.get_f32("decoder.head_r_weight",
                           S::shape({kMusicSpectrumStride, 128}));
  auto hrb = store.get_f32("decoder.head_r_bias", S::shape({kMusicSpectrumStride}));
  if (!cw) return std::unexpected(cw.error());
  if (!cb) return std::unexpected(cb.error());
  if (!hlw) return std::unexpected(hlw.error());
  if (!hlb) return std::unexpected(hlb.error());
  if (!hrw) return std::unexpected(hrw.error());
  if (!hrb) return std::unexpected(hrb.error());
  w.decoder_weights.conv_weight = std::move(*cw);
  w.decoder_weights.conv_bias = std::move(*cb);
  w.decoder_weights.head_l_weight = std::move(*hlw);
  w.decoder_weights.head_l_bias = std::move(*hlb);
  w.decoder_weights.head_r_weight = std::move(*hrw);
  w.decoder_weights.head_r_bias = std::move(*hrb);
  auto dec_ok = validateMusicAudioDecoderWeights(w.decoder_weights);
  if (!dec_ok) return std::unexpected("music model: " + dec_ok.error());
  return w;
}

// --------------------------------------------------------- WAV stream writer

class StreamingWavWriter {
 public:
  bool open(const std::string& path, uint64_t sample_frames,
            std::string* error) {
    const uint16_t channels = uint16_t(kMusicChannels);
    const uint32_t rate = kMusicSampleRate;
    const uint32_t block_align = uint32_t(channels) * 2u;
    if (sample_frames * block_align >
        uint64_t(std::numeric_limits<uint32_t>::max()) - 36) {
      if (error) *error = "music wav: file too large for RIFF";
      return false;
    }
    const uint32_t data_bytes =
        static_cast<uint32_t>(sample_frames * block_align);
    std::vector<uint8_t> h;
    h.reserve(44);
    auto put32 = [&](uint32_t v) {
      h.push_back(uint8_t(v & 0xff));
      h.push_back(uint8_t((v >> 8) & 0xff));
      h.push_back(uint8_t((v >> 16) & 0xff));
      h.push_back(uint8_t((v >> 24) & 0xff));
    };
    auto put16 = [&](uint16_t v) {
      h.push_back(uint8_t(v & 0xff));
      h.push_back(uint8_t((v >> 8) & 0xff));
    };
    h.insert(h.end(), {'R', 'I', 'F', 'F'});
    put32(36u + data_bytes);
    h.insert(h.end(), {'W', 'A', 'V', 'E'});
    h.insert(h.end(), {'f', 'm', 't', ' '});
    put32(16u);
    put16(1u);
    put16(channels);
    put32(rate);
    put32(rate * block_align);
    put16(uint16_t(block_align));
    put16(16u);
    h.insert(h.end(), {'d', 'a', 't', 'a'});
    put32(data_bytes);
    file_.open(path, std::ios::binary | std::ios::trunc);
    if (!file_) {
      if (error) *error = "music wav: cannot open " + path;
      return false;
    }
    file_.write(reinterpret_cast<const char*>(h.data()),
                std::streamsize(h.size()));
    if (!file_) {
      if (error) *error = "music wav: write failed for " + path;
      return false;
    }
    path_ = path;
    expected_frames_ = sample_frames;
    return true;
  }

  static void chunk_cb(const float* stereo_interleaved, size_t sample_frames,
                       void* user) {
    auto* self = static_cast<StreamingWavWriter*>(user);
    self->writeChunk(stereo_interleaved, sample_frames);
  }

  bool finish(std::string* error) {
    file_.flush();
    if (!file_ || write_failed_ || written_frames_ != expected_frames_) {
      if (error)
        *error = "music wav: short write for " + path_ +
                 (file_ ? "" : " (I/O error)");
      return false;
    }
    return true;
  }

 private:
  void writeChunk(const float* interleaved, size_t sample_frames) {
    if (!file_ || write_failed_) return;
    if (written_frames_ + sample_frames > expected_frames_) {
      write_failed_ = true;
      return;
    }
    std::vector<int16_t> pcm(sample_frames * kMusicChannels);
    auto q = [](float v) -> int16_t {
      if (v > 1.0f) v = 1.0f;
      if (v < -1.0f) v = -1.0f;
      long s = std::lrintf(v * 32767.0f);
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      return int16_t(s);
    };
    for (size_t i = 0; i < sample_frames * kMusicChannels; ++i)
      pcm[i] = q(interleaved[i]);
    file_.write(reinterpret_cast<const char*>(pcm.data()),
                std::streamsize(pcm.size() * sizeof(int16_t)));
    if (!file_) write_failed_ = true;
    written_frames_ += sample_frames;
  }

  std::ofstream file_;
  std::string path_;
  uint64_t expected_frames_ = 0;
  uint64_t written_frames_ = 0;
  bool write_failed_ = false;
};

uint64_t mix_seed(uint64_t seed, uint64_t index) {
  SplitMix64 rng(seed ^ (0x9e3779b97f4a7c15ull * (index + 1)));
  return rng.next();
}

LoopedBackendKind loop_backend_for(MusicAudioBackend backend) {
  switch (backend) {
    case MusicAudioBackend::Cuda:
      return LoopedBackendKind::Cuda;
    case MusicAudioBackend::Vulkan:
      return LoopedBackendKind::Vulkan;
    case MusicAudioBackend::Cpu:
      break;
  }
  return LoopedBackendKind::Cpu;
}

bool request_frames(const MusicRequest& req, uint32_t* frames_out,
                    std::string* error) {
  if (!std::isfinite(req.duration_sec) || req.duration_sec <= 0.0) {
    if (error) *error = "music: duration must be finite and > 0";
    return false;
  }
  if (req.duration_sec > double(kMusicMaxDurationSec)) {
    if (error)
      *error = "music: duration must be <= " +
               std::to_string(kMusicMaxDurationSec) + " s";
    return false;
  }
  const double f = req.duration_sec * double(kMusicLatentFps);
  if (f < 0.5) {
    if (error) *error = "music: duration is shorter than one 25 Hz frame";
    return false;
  }
  const uint64_t frames = static_cast<uint64_t>(std::llround(f));
  if (frames == 0 || frames > uint64_t(kMusicMaxDurationSec) * kMusicLatentFps) {
    if (error) *error = "music: duration frame count out of range";
    return false;
  }
  *frames_out = static_cast<uint32_t>(frames);
  return true;
}

}  // namespace

MusicPipelineConfig makeMusicSmokeConfig() {
  MusicPipelineConfig cfg;
  return cfg;
}

MusicPipelineConfig makeMusicRealShapeConfig() {
  MusicPipelineConfig cfg;
  cfg.geometry = LoopedGeometry{2048, 8, 256, 16, 16, 128, 4, 6144, 1e-6f};
  cfg.dit.latent_channels = 128;
  cfg.dit.hidden_size = 512;
  cfg.dit.num_layers = 8;
  cfg.dit.num_heads = 8;
  cfg.dit.head_dim = 64;
  cfg.dit.ffn_dim = 1024;
  cfg.dit.cond_dim = 128;
  cfg.dit.time_dim = 64;
  cfg.dit.max_window_frames = kMusicWindowFrames;
  cfg.loop.prelude_layers = 8;
  cfg.loop.recurrent_layers = 8;
  cfg.loop.coda_layers = 8;
  cfg.loop.num_passes = 2;
  cfg.synthetic_weights = true;
  return cfg;
}

std::expected<MusicPipelineWeights, std::string>
makeSyntheticMusicPipelineWeights(const MusicPipelineConfig& config,
                                  uint64_t seed) {
  if (!config.synthetic_weights)
    return std::unexpected("music pipeline: synthetic weights requested on a "
                           "non-synthetic config");
  if (config.vocab_size == 0)
    return std::unexpected("music pipeline: vocab_size must be non-zero");
  if (auto ok = validateLoopedTransformerConfig(config.loop,
                                                config.geometry.hidden);
      !ok)
    return std::unexpected(ok.error());
  if (config.geometry.hidden == 0 || config.geometry.ffn_dim == 0)
    return std::unexpected("music pipeline: loop geometry hidden/ffn must be "
                           "non-zero");
  MusicPipelineWeights w;
  w.loop_config = config.loop;
  w.geometry = config.geometry;
  w.vocab_size = config.vocab_size;
  auto loop_w = makeSyntheticLoopedWeights(config.loop, config.geometry,
                                           seed ^ 0x1111111111111111ull);
  if (!loop_w) return std::unexpected(loop_w.error());
  w.loop_weights = std::move(*loop_w);
  SplitMix64 rng(seed ^ 0x2222222222222222ull);
  const float pscale = 1.0f / std::sqrt(float(config.geometry.hidden));
  fill_normal(&w.planner_embed,
              size_t(config.vocab_size) * config.geometry.hidden, pscale,
              &rng);
  w.dit_config = config.dit;
  auto dit_w = makeSyntheticMusicDitWeights(config.dit,
                                            seed ^ 0x3333333333333333ull);
  if (!dit_w) return std::unexpected(dit_w.error());
  w.dit_weights = std::move(*dit_w);
  fill_normal(&w.planner_proj,
              size_t(config.dit.cond_dim) * config.geometry.hidden, pscale,
              &rng);
  w.decoder_weights =
      makeSyntheticMusicAudioDecoderWeights(seed ^ 0x4444444444444444ull);
  if (auto dec_ok = validateMusicAudioDecoderWeights(w.decoder_weights);
      !dec_ok)
    return std::unexpected(dec_ok.error());
  return w;
}

std::expected<MusicPipelineWeights, std::string>
loadMusicPipelineWeights(const std::string& model_dir) {
  if (model_dir.empty())
    return std::unexpected("music model: model directory must not be empty");
  std::error_code ec;
  const std::filesystem::path dir(model_dir);
  if (!std::filesystem::exists(dir, ec) ||
      !std::filesystem::is_directory(dir, ec))
    return std::unexpected("music model: directory does not exist: " +
                           model_dir);
  return load_from_store(dir);
}

struct MusicPipeline::Impl {
  MusicPipelineConfig config;
  LoopedTransformerConfig loop_cfg;
  LoopedGeometry geometry;
  MusicDitConfig dit_cfg;
  uint32_t vocab_size = 256;
  std::vector<float> planner_embed;
  std::vector<float> planner_proj;
  std::unique_ptr<LoopedTransformer> loop;
  std::unique_ptr<MusicDit> dit;
  std::unique_ptr<MusicAudioDecoder> decoder;
  MusicAudioBackend backend = MusicAudioBackend::Cpu;
  MusicOdeSolver solver = MusicOdeSolver::Midpoint;
  uint32_t default_steps = 16;
  float default_cfg = 1.0f;

  bool run_planner(uint32_t frames, uint32_t frame_offset,
                   const std::string& prompt, const std::string& lyrics,
                   const std::string& abc, std::vector<float>* cond,
                   std::string* error) {
    const uint32_t H = geometry.hidden;
    const uint32_t Cdim = dit_cfg.cond_dim;
    if (frames == 0) {
      cond->clear();
      return true;
    }
    std::string stream;
    if (!prompt.empty()) stream += prompt;
    if (!lyrics.empty()) {
      if (!stream.empty()) stream.push_back('\n');
      stream += lyrics;
    }
    if (!abc.empty()) {
      if (!stream.empty()) stream.push_back('\n');
      stream += abc;
    }
    std::vector<float> input(size_t(frames) * H);
    const float pos_gain = 0.1f / std::sqrt(float(H));
    const uint32_t half = H / 2;
    for (uint32_t t = 0; t < frames; ++t) {
      const uint64_t pos = uint64_t(frame_offset) + t;
      uint32_t token = 0;
      if (!stream.empty()) {
        token = static_cast<uint8_t>(stream[pos % stream.size()]);
        if (token >= vocab_size) token %= vocab_size;
      }
      const float* emb = planner_embed.data() + size_t(token) * H;
      float* row = input.data() + size_t(t) * H;
      std::memcpy(row, emb, size_t(H) * sizeof(float));
      for (uint32_t i = 0; i < half; ++i) {
        const double denom = half > 1 ? double(half) : 1.0;
        const double freq = std::exp(-std::log(10000.0) * double(i) / denom);
        const double angle = double(pos) * freq;
        row[2 * i] += pos_gain * static_cast<float>(std::sin(angle));
        row[2 * i + 1] += pos_gain * static_cast<float>(std::cos(angle));
      }
    }
    LoopedTransformerState state(loop->slotMap());
    std::vector<float> hidden_out;
    if (!loop->forward(std::span<const float>(input.data(), input.size()),
                       frames, loop_backend_for(backend), &state, &hidden_out,
                       error))
      return false;
    if (hidden_out.size() != size_t(frames) * H) {
      if (error) *error = "music: planner output size mismatch";
      return false;
    }
    cond->assign(size_t(frames) * Cdim, 0.0f);
    for (uint32_t t = 0; t < frames; ++t) {
      const float* hr = hidden_out.data() + size_t(t) * H;
      float* cr = cond->data() + size_t(t) * Cdim;
      for (uint32_t c = 0; c < Cdim; ++c) {
        const float* pr = planner_proj.data() + size_t(c) * H;
        float acc = 0.0f;
        for (uint32_t i = 0; i < H; ++i) acc += pr[i] * hr[i];
        cr[c] = acc;
      }
    }
    return true;
  }

  bool generate_impl(const MusicRequest& request, MusicPcmChunkFn cb,
                     void* user, MusicGenStats* stats, std::string* error) {
    auto fail = [&](const std::string& msg) {
      if (error) *error = msg;
      return false;
    };
    uint32_t total_frames = 0;
    if (!request_frames(request, &total_frames, error)) return false;
    const uint32_t steps =
        request.steps != 0 ? request.steps : default_steps;
    if (steps < 1 || steps > 256)
      return fail("music: steps must be in [1, 256]");
    const float cfg_strength = request.cfg_strength >= 0.0f
                                   ? request.cfg_strength
                                   : default_cfg;
    if (!std::isfinite(cfg_strength) || cfg_strength < 0.0f)
      return fail("music: cfg_strength must be finite and >= 0");
    if (request.solver != MusicOdeSolver::Euler &&
        request.solver != MusicOdeSolver::Midpoint)
      return fail("music: unknown ODE solver");
    const MusicOdeSolver solver_now = request.solver;
    const bool use_cfg = std::fabs(cfg_strength - 1.0f) > 1e-6f;
    const auto t_start = std::chrono::steady_clock::now();
    struct StreamState {
      MusicPcmChunkFn cb;
      void* user;
      std::chrono::steady_clock::time_point start;
      bool first = true;
      double ttfa_ms = 0.0;
    } ss{cb, user, t_start};
    auto trampoline = [](const float* pcm, size_t frames, void* ud) {
      auto* s = static_cast<StreamState*>(ud);
      if (s->first) {
        s->first = false;
        const auto now = std::chrono::steady_clock::now();
        s->ttfa_ms =
            std::chrono::duration<double, std::milli>(now - s->start).count();
      }
      if (s->cb) s->cb(pcm, frames, s->user);
    };
    MusicStreamingOla ola(trampoline, &ss);
    const uint32_t W = kMusicWindowFrames;
    const uint32_t OV = kMusicOverlapFrames;
    const uint32_t ADV = kMusicAdvanceFrames;
    const uint32_t L = dit_cfg.latent_channels;
    const uint32_t Cdim = dit_cfg.cond_dim;
    uint64_t peak = 0;
    uint32_t start = 0;
    std::vector<float> prev_tail;
    uint64_t emitted_windows = 0;
    while (true) {
      const uint32_t remaining = total_frames - start;
      const uint32_t win_len = std::min(W, remaining);
      const bool last = (uint64_t(start) + win_len >= total_frames);
      std::vector<float> cond;
      if (!run_planner(win_len, start, request.prompt, request.lyrics,
                       request.abc, &cond, error))
        return false;
      std::vector<float> uncond;
      if (use_cfg) {
        if (!request.negative_prompt.empty()) {
          if (!run_planner(win_len, start, request.negative_prompt, "", "",
                           &uncond, error))
            return false;
        } else {
          uncond.assign(size_t(win_len) * Cdim, 0.0f);
        }
      }
      const uint32_t overlap =
          (start == 0) ? 0u : std::min(OV, win_len);
      const std::vector<float> overlap_latent =
          (start == 0) ? std::vector<float>{} : prev_tail;
      const std::vector<float> noise =
          makeMusicNoise(win_len, L, mix_seed(uint64_t(request.seed), start));
      std::vector<float> latent;
      if (!dit->sample(noise, cond, win_len, overlap, overlap_latent, steps,
                       solver_now, cfg_strength, uncond, backend, &latent,
                       error))
        return false;
      peak = std::max(peak, detail::music_backend_peak_bytes(backend));
      if (!last && win_len == W) {
        prev_tail.assign(size_t(OV) * L, 0.0f);
        for (uint32_t r = 0; r < OV; ++r) {
          std::copy_n(latent.data() + size_t(ADV + r) * L, L,
                      prev_tail.data() + size_t(r) * L);
        }
      }
      std::vector<float> pcm;
      if (!decoder->decode(
              std::span<const float>(latent.data(), latent.size()), win_len,
              backend, &pcm, error))
        return false;
      peak = std::max(peak, detail::music_backend_peak_bytes(backend));
      if (!ola.pushWindow(pcm.data(), win_len, last, error)) return false;
      ++emitted_windows;
      if (last) break;
      start += ADV;
    }
    if (!ola.finished())
      return fail("music: streaming overlay did not finish");
    const uint64_t expected_samples =
        uint64_t(total_frames) * kMusicSamplesPerFrame;
    if (ola.total_emitted_frames() != expected_samples)
      return fail("music: decoded sample count mismatch (" +
                  std::to_string(ola.total_emitted_frames()) + " != " +
                  std::to_string(expected_samples) + ")");
    const auto t_end = std::chrono::steady_clock::now();
    if (stats) {
      const double total_ms =
          std::chrono::duration<double, std::milli>(t_end - t_start).count();
      const double audio_s =
          double(expected_samples) / double(kMusicSampleRate);
      stats->ttfa_ms = ss.ttfa_ms;
      stats->total_ms = total_ms;
      stats->audio_duration_s = audio_s;
      stats->rtf = audio_s > 0.0 ? (total_ms / 1000.0) / audio_s : 0.0;
      stats->loop_passes = loop_cfg.num_passes;
      stats->effective_layers = loop_cfg.effectiveDepth();
      stats->physical_layers = loop_cfg.physicalWeightLayers();
      stats->peak_vram_bytes = peak;
      stats->sample_frames = expected_samples;
      stats->sample_rate = kMusicSampleRate;
      stats->channels = kMusicChannels;
      stats->backend = backend;
    }
    (void)emitted_windows;
    return true;
  }
};

MusicPipeline::MusicPipeline(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
MusicPipeline::~MusicPipeline() = default;

std::expected<std::unique_ptr<MusicPipeline>, std::string>
MusicPipeline::create(const MusicPipelineConfig& config) {
  if (auto ok = validateLoopedTransformerConfig(config.loop); !ok)
    return std::unexpected("music pipeline: " + ok.error());
  if (auto ok = validateMusicDitConfig(config.dit); !ok)
    return std::unexpected("music pipeline: " + ok.error());
  if (config.steps < 1 || config.steps > 256)
    return std::unexpected("music pipeline: steps must be in [1, 256]");
  if (!std::isfinite(config.cfg_strength) || config.cfg_strength < 0.0f)
    return std::unexpected(
        "music pipeline: cfg_strength must be finite and >= 0");
  if (config.solver != MusicOdeSolver::Euler &&
      config.solver != MusicOdeSolver::Midpoint)
    return std::unexpected("music pipeline: unknown ODE solver");
  if (!musicAudioBackendAvailable(config.backend))
    return std::unexpected(
        "music pipeline: selected audio backend is unavailable in this build "
        "or on this device");
  if (!loopedBackendAvailable(loop_backend_for(config.backend)))
    return std::unexpected(
        "music pipeline: selected loop planner backend is unavailable in this "
        "build or on this device");

  MusicPipelineWeights w;
  if (config.synthetic_weights) {
    auto got = makeSyntheticMusicPipelineWeights(config, config.synthetic_seed);
    if (!got) return std::unexpected(got.error());
    w = std::move(*got);
  } else {
    if (config.model_dir.empty())
      return std::unexpected(
          "music pipeline: model_dir is required when synthetic_weights is "
          "false");
    auto got = loadMusicPipelineWeights(config.model_dir);
    if (!got) return std::unexpected(got.error());
    w = std::move(*got);
    w.loop_config.num_passes = config.loop.num_passes;
    if (!w.loop_config.input_write_projection.empty())
      w.loop_config.input_write_projection =
          config.loop.input_write_projection;
  }
  if (auto ok = validateLoopedTransformerConfig(w.loop_config,
                                                w.geometry.hidden);
      !ok)
    return std::unexpected("music pipeline: " + ok.error());
  if (w.loop_weights.hidden != w.geometry.hidden)
    return std::unexpected(
        "music pipeline: loop weight hidden size does not match geometry");
  if (w.vocab_size == 0)
    return std::unexpected("music pipeline: vocab_size must be non-zero");
  if (w.planner_embed.size() != size_t(w.vocab_size) * w.geometry.hidden)
    return std::unexpected(
        "music pipeline: planner embedding size does not match vocab/hidden");
  if (w.planner_proj.size() !=
      size_t(w.dit_config.cond_dim) * w.geometry.hidden)
    return std::unexpected(
        "music pipeline: planner projection size does not match cond/hidden");
  if (auto ok = validateMusicDitWeights(w.dit_config, w.dit_weights); !ok)
    return std::unexpected("music pipeline: " + ok.error());
  if (auto ok = validateMusicAudioDecoderWeights(w.decoder_weights); !ok)
    return std::unexpected("music pipeline: " + ok.error());

  auto loop = LoopedTransformer::create(w.loop_config, std::move(w.loop_weights));
  if (!loop) return std::unexpected("music pipeline: " + loop.error());
  auto dit = MusicDit::create(w.dit_config, std::move(w.dit_weights));
  if (!dit) return std::unexpected("music pipeline: " + dit.error());
  auto decoder =
      MusicAudioDecoder::create(std::move(w.decoder_weights));
  if (!decoder)
    return std::unexpected("music pipeline: " + decoder.error());

  auto impl = std::make_unique<Impl>();
  impl->config = config;
  impl->loop_cfg = w.loop_config;
  impl->geometry = w.geometry;
  impl->dit_cfg = w.dit_config;
  impl->vocab_size = w.vocab_size;
  impl->planner_embed = std::move(w.planner_embed);
  impl->planner_proj = std::move(w.planner_proj);
  impl->loop = std::move(*loop);
  impl->dit = std::move(*dit);
  impl->decoder = std::move(*decoder);
  impl->backend = config.backend;
  impl->solver = config.solver;
  impl->default_steps = config.steps;
  impl->default_cfg = config.cfg_strength;
  return std::unique_ptr<MusicPipeline>(new MusicPipeline(std::move(impl)));
}

const LoopedTransformerConfig& MusicPipeline::loopConfig() const {
  return impl_->loop_cfg;
}
const LoopedGeometry& MusicPipeline::geometry() const {
  return impl_->geometry;
}
const MusicDitConfig& MusicPipeline::ditConfig() const {
  return impl_->dit_cfg;
}
const MusicAudioDecoderWeights& MusicPipeline::decoderWeights() const {
  return impl_->decoder->weights();
}

bool MusicPipeline::generate(const MusicRequest& request, MusicPcmChunkFn cb,
                             void* user, MusicGenStats* stats,
                             std::string* error) {
  return impl_->generate_impl(request, cb, user, stats, error);
}

bool MusicPipeline::generateWav(const MusicRequest& request,
                                const std::string& wav_path,
                                MusicGenStats* stats, std::string* error) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = msg;
    return false;
  };
  uint32_t frames = 0;
  if (!request_frames(request, &frames, error)) return false;
  StreamingWavWriter writer;
  if (!writer.open(wav_path, uint64_t(frames) * kMusicSamplesPerFrame, error))
    return false;
  if (!impl_->generate_impl(request, &StreamingWavWriter::chunk_cb, &writer,
                            stats, error))
    return false;
  if (!writer.finish(error)) return false;
  (void)fail;
  return true;
}

}  // namespace sonicboom::model
