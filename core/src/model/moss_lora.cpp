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

#include <sonicboom/model/moss_lora.h>

#include <sonicboom/dtype.h>
#include <sonicboom/model/moss_dit.h>
#include <sonicboom/safetensors/reader.h>
#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <optional>
#include <span>
#include <string>

namespace sonicboom::moss {
namespace {

using safetensors::DType;
using safetensors::TensorInfo;

bool starts_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

bool ends_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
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
      exp = 127 - 14;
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
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::expected<float, std::string> read_element(std::span<const std::byte> data,
                                               DType dtype, uint64_t index) {
  switch (dtype) {
    case DType::F32: {
      float v = 0.0f;
      std::memcpy(&v, data.data() + index * 4, 4);
      return v;
    }
    case DType::F64: {
      double v = 0.0;
      std::memcpy(&v, data.data() + index * 8, 8);
      return static_cast<float>(v);
    }
    case DType::F16: {
      uint16_t v = 0;
      std::memcpy(&v, data.data() + index * 2, 2);
      return half_to_float(v);
    }
    case DType::BF16: {
      uint16_t v = 0;
      std::memcpy(&v, data.data() + index * 2, 2);
      return bf16_to_f32(v);
    }
    case DType::I64: {
      int64_t v = 0;
      std::memcpy(&v, data.data() + index * 8, 8);
      return static_cast<float>(v);
    }
    case DType::I32: {
      int32_t v = 0;
      std::memcpy(&v, data.data() + index * 4, 4);
      return static_cast<float>(v);
    }
    case DType::I16: {
      int16_t v = 0;
      std::memcpy(&v, data.data() + index * 2, 2);
      return static_cast<float>(v);
    }
    case DType::I8:
    case DType::U8:
    case DType::BOOL:
      return static_cast<float>(static_cast<uint8_t>(data[index]));
    case DType::U16: {
      uint16_t v = 0;
      std::memcpy(&v, data.data() + index * 2, 2);
      return static_cast<float>(v);
    }
    case DType::U32: {
      uint32_t v = 0;
      std::memcpy(&v, data.data() + index * 4, 4);
      return static_cast<float>(v);
    }
    case DType::U64: {
      uint64_t v = 0;
      std::memcpy(&v, data.data() + index * 8, 8);
      return static_cast<float>(v);
    }
    default:
      return std::unexpected(std::string("unsupported dtype ") +
                             std::string(safetensors::dtype_name(dtype)));
  }
}

std::expected<std::vector<float>, std::string> read_tensor(
    const safetensors::Reader& reader, const TensorInfo& t) {
  auto data = reader.tensor_data(t);
  if (!data) return std::unexpected("unreadable tensor " + t.name);
  if (data->size() !=
      t.n_elements * safetensors::dtype_size(t.dtype).value_or(0))
    return std::unexpected("tensor " + t.name + ": size mismatch");
  std::vector<float> out(static_cast<size_t>(t.n_elements));
  for (uint64_t i = 0; i < t.n_elements; ++i) {
    auto v = read_element(*data, t.dtype, i);
    if (!v) return std::unexpected(t.name + ": " + v.error());
    out[static_cast<size_t>(i)] = *v;
  }
  return out;
}

std::string normalized_module(std::string name) {
  for (;;) {
    if (starts_with(name, "base_model.model."))
      name.erase(0, 17);
    else if (starts_with(name, "base_model."))
      name.erase(0, 11);
    else if (starts_with(name, "diffusion_model."))
      name.erase(0, 16);
    else if (starts_with(name, "transformer."))
      name.erase(0, 12);
    else if (starts_with(name, "model."))
      name.erase(0, 6);
    else
      break;
  }
  for (;;) {
    if (starts_with(name, "lora_unet_"))
      name.erase(0, 10);
    else if (starts_with(name, "lora_transformer_"))
      name.erase(0, 18);
    else if (starts_with(name, "lora_model_"))
      name.erase(0, 11);
    else
      break;
  }
  static constexpr std::pair<std::string_view, std::string_view> kMap[] = {
      {"transformer_blocks.", "layers."},
      {"single_transformer_blocks.", "layers."},
      {".attn1.to_q", ".proj.q"},
      {".attn1.to_k", ".proj.k"},
      {".attn1.to_v", ".proj.v"},
      {".attn1.to_out.0", ".proj.o"},
      {".attn.to_q", ".proj.q"},
      {".attn.to_k", ".proj.k"},
      {".attn.to_v", ".proj.v"},
      {".attn.to_out.0", ".proj.o"},
      {".self_attn.to_q", ".proj.q"},
      {".self_attn.to_k", ".proj.k"},
      {".self_attn.to_v", ".proj.v"},
      {".self_attn.to_out.0", ".proj.o"},
      {".self_attn.q", ".proj.q"},
      {".self_attn.k", ".proj.k"},
      {".self_attn.v", ".proj.v"},
      {".self_attn.o", ".proj.o"},
      {".ff.net.0.proj", ".proj.ffn_up_gate"},
      {".ff.net.2", ".proj.ffn_down"},
      {".ffn.net.0.proj", ".proj.ffn_up_gate"},
      {".ffn.net.2", ".proj.ffn_down"},
      {".feed_forward.net.0.proj", ".proj.ffn_up_gate"},
      {".feed_forward.net.2", ".proj.ffn_down"},
  };
  for (const auto& [from, to] : kMap) {
    const size_t pos = name.find(from);
    if (pos != std::string::npos) name.replace(pos, from.size(), to);
  }
  return name;
}

std::string flattened(std::string s) {
  for (char& c : s)
    if (c == '.') c = '_';
  return s;
}

struct TargetTable {
  std::map<std::string, MossLoraTarget> by_module;
  std::map<std::string, std::string> flat_to_module;
};

TargetTable build_table(const DitConfig& cfg,
                        std::vector<MossLoraTarget>* order = nullptr) {
  TargetTable table;
  auto add = [&](const std::string& module, uint64_t rows, uint64_t cols) {
    MossLoraTarget t;
    t.name = module + ".weight";
    t.module = module;
    t.rows = rows;
    t.cols = cols;
    if (order != nullptr) order->push_back(t);
    table.flat_to_module[flattened(module)] = module;
    table.by_module.emplace(module, std::move(t));
  };
  const uint64_t d = static_cast<uint64_t>(cfg.dim);
  const uint64_t f = static_cast<uint64_t>(cfg.ffn_dim);
  const uint64_t td = static_cast<uint64_t>(cfg.text_dim);
  const uint64_t fd = static_cast<uint64_t>(cfg.freq_dim);
  const uint64_t ch = static_cast<uint64_t>(cfg.latent_channels);
  add("time_embedding.0", d, fd);
  add("time_embedding.2", d, d);
  add("shared_block_modulation", 6 * d, d);
  add("video_head_modulation", 2 * d, d);
  add("video_embedder", d, ch);
  add("text_embedder.proj", d, td);
  for (int64_t b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    add(p + "qkv", 3 * d, d);
    add(p + "proj", d, d);
    add(p + "ffn_up", f, d);
    add(p + "ffn_gate", f, d);
    add(p + "ffn_down", d, f);
  }
  for (int64_t l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".proj.";
    add(p + "q", d, d);
    add(p + "k", d, d);
    add(p + "v", d, d);
    add(p + "o", d, d);
    add(p + "ffn_up_gate", 2 * f, d);
    add(p + "ffn_down", d, f);
  }
  add("final_linear_video", ch, d);
  return table;
}

const MossLoraTarget* resolve_target(const TargetTable& table,
                                     std::string_view module) {
  const std::string m = normalized_module(std::string(module));
  auto it = table.by_module.find(m);
  if (it != table.by_module.end()) return &it->second;
  auto fit = table.flat_to_module.find(flattened(m));
  if (fit == table.flat_to_module.end()) return nullptr;
  auto mit = table.by_module.find(fit->second);
  return mit == table.by_module.end() ? nullptr : &mit->second;
}

enum class KeyKind { None, Down, Up, Alpha };

struct ParsedKey {
  std::string_view module;
  KeyKind kind = KeyKind::None;
};

KeyKind token_kind(std::string_view token) {
  if (token == "lora_down" || token == "lora_A") return KeyKind::Down;
  if (token == "lora_up" || token == "lora_B") return KeyKind::Up;
  return KeyKind::None;
}

ParsedKey parse_key(std::string_view name) {
  if (ends_with(name, ".alpha")) {
    return {name.substr(0, name.size() - 6), KeyKind::Alpha};
  }
  if (ends_with(name, ".lora_alpha")) {
    return {name.substr(0, name.size() - 11), KeyKind::Alpha};
  }
  if (!ends_with(name, ".weight")) return {};
  const std::string_view body = name.substr(0, name.size() - 7);
  const size_t p1 = body.rfind('.');
  if (p1 == std::string_view::npos) return {};
  const std::string_view t1 = body.substr(p1 + 1);
  if (KeyKind k = token_kind(t1); k != KeyKind::None) {
    if (p1 == 0) return {};
    return {body.substr(0, p1), k};
  }
  // PEFT adapter-id form: module.lora_A.default.weight
  if (p1 == 0) return {};
  const size_t p2 = body.rfind('.', p1 - 1);
  if (p2 == std::string_view::npos || p2 == 0) return {};
  const std::string_view t2 = body.substr(p2 + 1, p1 - p2 - 1);
  if (KeyKind k = token_kind(t2); k != KeyKind::None)
    return {body.substr(0, p2), k};
  return {};
}

struct Part {
  const TensorInfo* down = nullptr;
  const TensorInfo* up = nullptr;
  const TensorInfo* alpha = nullptr;
};

std::unexpected<std::string> fail(const std::filesystem::path& path,
                                  const std::string& msg) {
  return std::unexpected("moss lora: " + path.string() + ": " + msg);
}

}  // namespace

std::expected<std::vector<MossLoraTarget>, std::string> moss_lora_targets(
    const DitConfig& cfg) {
  if (cfg.dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_layers <= 0 ||
      cfg.text_dim <= 0 || cfg.freq_dim <= 0 || cfg.latent_channels <= 0)
    return std::unexpected("moss lora: invalid DiT configuration");
  std::vector<MossLoraTarget> out;
  build_table(cfg, &out);
  return out;
}

std::expected<MossLoraAdapter, std::string> load_moss_lora(
    const std::filesystem::path& path, float scale, const DitConfig& cfg) {
  if (!std::isfinite(scale)) return fail(path, "scale must be finite");
  auto reader = safetensors::Reader::load(path);
  if (!reader) return fail(path, reader.error().message);
  const TargetTable table = build_table(cfg);

  std::map<std::string, Part> parts;  // canonical full weight name -> factors
  for (const TensorInfo& t : reader->tensors()) {
    const ParsedKey pk = parse_key(t.name);
    if (pk.kind == KeyKind::None) {
      if (t.name.find(".lora_") != std::string::npos ||
          starts_with(t.name, "lora_"))
        return fail(path, "unsupported tensor " + t.name);
      continue;
    }
    if (pk.module.empty()) return fail(path, "empty module in " + t.name);
    const MossLoraTarget* target = resolve_target(table, pk.module);
    if (target == nullptr) {
      const std::string norm = normalized_module(std::string(pk.module));
      return fail(path, "unmatched target \"" + std::string(pk.module) +
                            "\" (normalized \"" + norm + "\") in " + t.name);
    }
    Part& p = parts[target->name];
    const TensorInfo** slot = pk.kind == KeyKind::Down
                                  ? &p.down
                                  : (pk.kind == KeyKind::Up ? &p.up : &p.alpha);
    if (*slot != nullptr)
      return fail(path, "duplicate tensor for " + target->name);
    *slot = &t;
  }
  if (parts.empty()) return fail(path, "no LoRA tensors found");

  MossLoraAdapter adapter;
  for (const auto& [weight_name, p] : parts) {
    const MossLoraTarget& target = table.by_module.at(
        weight_name.substr(0, weight_name.size() - 7));
    if (p.down == nullptr || p.up == nullptr)
      return fail(path, "incomplete pair for " + weight_name);
    if (p.down->shape.size() != 2 || p.up->shape.size() != 2)
      return fail(path, weight_name + " factors must be 2-D");
    const uint64_t rank = p.down->shape[0];
    const uint64_t cols = p.down->shape[1];
    const uint64_t rows = p.up->shape[0];
    const uint64_t up_rank = p.up->shape[1];
    if (rank == 0 || rows == 0 || cols == 0 || up_rank != rank) {
      return fail(path, weight_name + " rank mismatch: down [" +
                            std::to_string(rank) + ", " +
                            std::to_string(cols) + "] up [" +
                            std::to_string(rows) + ", " +
                            std::to_string(up_rank) + "]");
    }
    if (rows != target.rows || cols != target.cols) {
      return fail(path, weight_name + " shape mismatch: LoRA [" +
                            std::to_string(rows) + ", " +
                            std::to_string(cols) + "] expected [" +
                            std::to_string(target.rows) + ", " +
                            std::to_string(target.cols) + "]");
    }
    double alpha = static_cast<double>(rank);
    if (p.alpha != nullptr) {
      if (p.alpha->n_elements != 1)
        return fail(path, weight_name + " alpha must be a scalar");
      auto data = reader->tensor_data(*p.alpha);
      if (!data) return fail(path, "unreadable alpha for " + weight_name);
      auto a = read_element(*data, p.alpha->dtype, 0);
      if (!a) return fail(path, weight_name + " alpha: " + a.error());
      alpha = static_cast<double>(*a);
      if (!std::isfinite(alpha))
        return fail(path, weight_name + " alpha is not finite");
    }
    auto down = read_tensor(*reader, *p.down);
    if (!down) return fail(path, down.error());
    auto up = read_tensor(*reader, *p.up);
    if (!up) return fail(path, up.error());
    MossLoraTensor l;
    l.rows = rows;
    l.cols = cols;
    l.rank = static_cast<uint32_t>(rank);
    l.up = std::move(*up);
    l.down = std::move(*down);
    l.scale = static_cast<double>(scale) * alpha / static_cast<double>(rank);
    if (!std::isfinite(l.scale))
      return fail(path, weight_name + " effective scale is not finite");
    adapter.tensors.emplace(weight_name, std::move(l));
  }
  return adapter;
}

bool moss_lora_has_effect(const std::vector<MossLoraAdapter>& adapters) {
  for (const MossLoraAdapter& a : adapters)
    for (const auto& [name, t] : a.tensors)
      if (t.scale != 0.0) return true;
  return false;
}

std::expected<bool, std::string> merge_moss_lora_tensor(
    std::string_view name, uint64_t rows, uint64_t cols, const uint16_t* base,
    const std::vector<const MossLoraAdapter*>& adapters,
    std::vector<uint16_t>& out) {
  if (base == nullptr && rows * cols != 0)
    return std::unexpected("moss lora: null base weight for " +
                           std::string(name));
  struct Factor {
    const MossLoraTensor* t;
    double scale;
  };
  std::vector<Factor> active;
  for (const MossLoraAdapter* adapter : adapters) {
    if (adapter == nullptr) continue;
    auto it = adapter->tensors.find(std::string(name));
    if (it == adapter->tensors.end()) continue;
    const MossLoraTensor& t = it->second;
    if (t.rows != rows || t.cols != cols)
      return std::unexpected("moss lora: shape mismatch for " +
                             std::string(name) + " while merging");
    if (t.scale == 0.0) continue;
    active.push_back(Factor{&t, t.scale});
  }
  if (active.empty()) return false;
  out.resize(static_cast<size_t>(rows * cols));
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t begin, uint64_t end) {
    for (uint64_t r = begin; r < end; ++r) {
      for (uint64_t c = 0; c < cols; ++c) {
        double delta = 0.0;
        for (const Factor& f : active) {
          const MossLoraTensor& t = *f.t;
          const float* ur = t.up.data() + r * t.rank;
          double acc = 0.0;
          for (uint64_t k = 0; k < t.rank; ++k)
            acc += static_cast<double>(ur[k]) *
                   static_cast<double>(t.down[k * cols + c]);
          delta += f.scale * acc;
        }
        const size_t idx = static_cast<size_t>(r * cols + c);
        const double value =
            static_cast<double>(bf16_to_f32(base[idx])) + delta;
        out[idx] = f32_to_bf16(static_cast<float>(value));
      }
    }
  });
  return true;
}

}  // namespace sonicboom::moss
