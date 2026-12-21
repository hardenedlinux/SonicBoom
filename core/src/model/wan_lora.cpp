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

#include <sonicboom/model/wan_lora.h>

#include <sonicboom/safetensors/reader.h>
#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <span>
#include <string_view>
#include <system_error>

namespace sonicboom::wan {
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

uint16_t float_to_half(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp_field = (x >> 23) & 0xffu;
  uint32_t mant = x & 0x7fffffu;
  if (exp_field == 0xffu) {
    if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t nan_mant = mant >> 13;
    if (nan_mant == 0) nan_mant = 1;
    return static_cast<uint16_t>(sign | 0x7c00u | nan_mant);
  }
  const int half_exp = int(exp_field) - 127 + 15;
  if (half_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (half_exp <= 0) {
    if (half_exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    const uint32_t rem = mant & ((uint32_t{1} << shift) - 1u);
    const uint32_t mid = uint32_t{1} << (shift - 1);
    uint32_t out = mant >> shift;
    if (rem > mid || (rem == mid && (out & 1u))) ++out;
    return static_cast<uint16_t>(sign | out);
  }
  uint32_t half_mant = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  uint32_t out = sign | (uint32_t(half_exp) << 10) | half_mant;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) ++out;
  return static_cast<uint16_t>(out);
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
      const uint32_t bits = uint32_t(v) << 16;
      float out = 0.0f;
      std::memcpy(&out, &bits, sizeof(out));
      return out;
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
      return static_cast<float>(
          static_cast<uint8_t>(data[index]));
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
      return std::unexpected(
          std::string("unsupported dtype ") + std::string(safetensors::dtype_name(dtype)));
  }
}

std::expected<std::vector<float>, std::string> read_tensor(
    const safetensors::Reader& reader, const TensorInfo& t) {
  auto data = reader.tensor_data(t);
  if (!data) return std::unexpected("unreadable tensor " + t.name);
  if (data->size() != t.n_elements * safetensors::dtype_size(t.dtype).value_or(0))
    return std::unexpected("tensor " + t.name + ": size mismatch");
  std::vector<float> out(static_cast<size_t>(t.n_elements));
  for (uint64_t i = 0; i < t.n_elements; ++i) {
    auto v = read_element(*data, t.dtype, i);
    if (!v) return std::unexpected(t.name + ": " + v.error());
    out[static_cast<size_t>(i)] = *v;
  }
  return out;
}

std::expected<std::vector<uint16_t>, std::string> read_tensor_half(
    const safetensors::Reader& reader, const TensorInfo& t) {
  auto data = reader.tensor_data(t);
  if (!data) return std::unexpected("unreadable tensor " + t.name);
  const uint64_t elem_size = safetensors::dtype_size(t.dtype).value_or(0);
  if (elem_size == 0 || data->size() != t.n_elements * elem_size)
    return std::unexpected("tensor " + t.name + ": size mismatch");
  const size_t n = static_cast<size_t>(t.n_elements);
  std::vector<uint16_t> out(n);
  switch (t.dtype) {
    case DType::F16:
      if (n) std::memcpy(out.data(), data->data(), n * sizeof(uint16_t));
      break;
    case DType::BF16:
      for (size_t i = 0; i < n; ++i) {
        uint16_t v = 0;
        std::memcpy(&v, data->data() + i * 2, 2);
        const uint32_t bits = uint32_t(v) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        out[i] = float_to_half(f);
      }
      break;
    case DType::F32:
      for (size_t i = 0; i < n; ++i) {
        float f = 0.0f;
        std::memcpy(&f, data->data() + i * 4, 4);
        out[i] = float_to_half(f);
      }
      break;
    case DType::F64:
      for (size_t i = 0; i < n; ++i) {
        double v = 0.0;
        std::memcpy(&v, data->data() + i * 8, 8);
        out[i] = float_to_half(static_cast<float>(v));
      }
      break;
    default:
      return std::unexpected(
          "unsupported dtype " +
          std::string(safetensors::dtype_name(t.dtype)));
  }
  return out;
}

std::string map_module_name(std::string name) {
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
  static constexpr std::pair<std::string_view, std::string_view> kMap[] = {
      {"attn1.to_q", "self_attn.q"},
      {"attn1.to_k", "self_attn.k"},
      {"attn1.to_v", "self_attn.v"},
      {"attn1.to_out.0", "self_attn.o"},
      {"attn2.to_q", "cross_attn.q"},
      {"attn2.to_k", "cross_attn.k"},
      {"attn2.to_v", "cross_attn.v"},
      {"attn2.to_out.0", "cross_attn.o"},
      {"ffn.net.0.proj", "ffn.0"},
      {"ffn.net.2", "ffn.2"},
  };
  for (const auto& [from, to] : kMap) {
    const size_t pos = name.find(from);
    if (pos != std::string::npos) {
      name.replace(pos, from.size(), to);
      break;
    }
  }
  return name;
}

struct Part {
  const TensorInfo* down = nullptr;
  const TensorInfo* up = nullptr;
  const TensorInfo* alpha = nullptr;
};

struct PartMeta {
  uint64_t rank = 0;
  uint64_t cols = 0;
  uint64_t rows = 0;
  double alpha = 0.0;
};

std::expected<std::map<std::string, Part>, std::string> collect_parts(
    const safetensors::Reader& reader) {
  std::map<std::string, Part> parts;
  for (const TensorInfo& t : reader.tensors()) {
    const std::string_view name = t.name;
    enum class Kind { Down, Up, Alpha };
    Kind kind;
    std::string_view suffix;
    if (ends_with(name, ".lora_down.weight")) {
      kind = Kind::Down;
      suffix = ".lora_down.weight";
    } else if (ends_with(name, ".lora_A.weight")) {
      kind = Kind::Down;
      suffix = ".lora_A.weight";
    } else if (ends_with(name, ".lora_up.weight")) {
      kind = Kind::Up;
      suffix = ".lora_up.weight";
    } else if (ends_with(name, ".lora_B.weight")) {
      kind = Kind::Up;
      suffix = ".lora_B.weight";
    } else if (ends_with(name, ".alpha")) {
      kind = Kind::Alpha;
      suffix = ".alpha";
    } else if (ends_with(name, ".lora_alpha")) {
      kind = Kind::Alpha;
      suffix = ".lora_alpha";
    } else {
      if (name.find(".lora_") != std::string_view::npos)
        return std::unexpected("wan lora: unsupported tensor " + t.name);
      continue;
    }
    std::string module(name.substr(0, name.size() - suffix.size()));
    module = map_module_name(std::move(module));
    const std::string weight_name = module + ".weight";
    Part& p = parts[weight_name];
    const TensorInfo** slot =
        kind == Kind::Down ? &p.down : (kind == Kind::Up ? &p.up : &p.alpha);
    if (*slot != nullptr)
      return std::unexpected("wan lora: duplicate tensor for " + weight_name);
    *slot = &t;
  }
  if (parts.empty()) return std::unexpected("wan lora: no LoRA tensors found");
  return parts;
}

std::expected<PartMeta, std::string> part_meta(
    const safetensors::Reader& reader, const std::string& weight_name,
    const Part& p) {
  if (p.down == nullptr || p.up == nullptr)
    return std::unexpected("wan lora: incomplete pair for " + weight_name);
  if (p.down->shape.size() != 2 || p.up->shape.size() != 2)
    return std::unexpected("wan lora: " + weight_name +
                           " factors must be 2-D");
  PartMeta m;
  m.rank = p.down->shape[0];
  m.cols = p.down->shape[1];
  m.rows = p.up->shape[0];
  if (m.rank == 0 || m.rows == 0 || m.cols == 0 ||
      p.up->shape[1] != m.rank)
    return std::unexpected("wan lora: " + weight_name + " rank/shape mismatch");
  m.alpha = double(m.rank);
  if (p.alpha != nullptr) {
    if (p.alpha->n_elements < 1)
      return std::unexpected("wan lora: empty alpha for " + weight_name);
    auto data = reader.tensor_data(*p.alpha);
    if (!data) return std::unexpected("wan lora: unreadable alpha");
    auto a = read_element(*data, p.alpha->dtype, 0);
    if (!a) return std::unexpected("wan lora: alpha: " + a.error());
    m.alpha = double(*a);
  }
  return m;
}

std::string ascii_lower(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

std::expected<WanLoraAdapter, std::string> load_wan_lora(
    const std::filesystem::path& path, float scale) {
  if (!std::isfinite(scale))
    return std::unexpected("wan lora: scale must be finite");
  auto reader = safetensors::Reader::load(path);
  if (!reader) return std::unexpected("wan lora: " + reader.error().message);
  auto parts = collect_parts(*reader);
  if (!parts) return std::unexpected(parts.error());
  WanLoraAdapter adapter;
  for (const auto& [weight_name, p] : *parts) {
    auto meta = part_meta(*reader, weight_name, p);
    if (!meta) return std::unexpected(meta.error());
    auto down = read_tensor(*reader, *p.down);
    if (!down) return std::unexpected("wan lora: " + down.error());
    auto up = read_tensor(*reader, *p.up);
    if (!up) return std::unexpected("wan lora: " + up.error());
    WanLoraTensor l;
    l.rows = meta->rows;
    l.cols = meta->cols;
    l.rank = static_cast<uint32_t>(meta->rank);
    l.up = std::move(*up);
    l.down = std::move(*down);
    l.scale = double(scale) * meta->alpha / double(meta->rank);
    adapter.tensors.emplace(weight_name, std::move(l));
  }
  return adapter;
}

std::expected<size_t, std::string> visit_wan_lora_half(
    const std::filesystem::path& path, float scale,
    const WanLoraHalfVisitor& visitor) {
  if (!std::isfinite(scale))
    return std::unexpected("wan lora: scale must be finite");
  auto reader = safetensors::Reader::load(path);
  if (!reader) return std::unexpected("wan lora: " + reader.error().message);
  auto parts = collect_parts(*reader);
  if (!parts) return std::unexpected(parts.error());
  size_t count = 0;
  for (const auto& [weight_name, p] : *parts) {
    auto meta = part_meta(*reader, weight_name, p);
    if (!meta) return std::unexpected(meta.error());
    auto down = read_tensor_half(*reader, *p.down);
    if (!down) return std::unexpected("wan lora: " + down.error());
    auto up = read_tensor_half(*reader, *p.up);
    if (!up) return std::unexpected("wan lora: " + up.error());
    const double lscale = double(scale) * meta->alpha / double(meta->rank);
    auto r = visitor(weight_name, meta->rows, meta->cols,
                     static_cast<uint32_t>(meta->rank), lscale, *down, *up);
    if (!r) return std::unexpected(r.error());
    ++count;
  }
  return count;
}

std::expected<WanLoraPair, std::string> find_wan_lora_pair(
    const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec) || ec)
    return std::unexpected("wan lora: not a directory: " + dir.string());
  std::vector<std::filesystem::path> high, low;
  std::filesystem::directory_iterator it(dir, ec);
  if (ec)
    return std::unexpected("wan lora: cannot read directory " + dir.string() +
                           ": " + ec.message());
  for (const auto& entry : it) {
    std::error_code fec;
    if (!entry.is_regular_file(fec) || fec) continue;
    if (entry.path().extension() != ".safetensors") continue;
    const std::string name =
        ascii_lower(entry.path().filename().string());
    const bool is_high = name.find("high") != std::string::npos;
    const bool is_low = name.find("low") != std::string::npos;
    if (is_high && !is_low)
      high.push_back(entry.path());
    else if (is_low && !is_high)
      low.push_back(entry.path());
  }
  std::sort(high.begin(), high.end());
  std::sort(low.begin(), low.end());
  if (high.size() != 1 || low.size() != 1)
    return std::unexpected(
        "wan lora: expected exactly one high-noise and one low-noise "
        ".safetensors in " +
        dir.string() + " (found high=" + std::to_string(high.size()) +
        " low=" + std::to_string(low.size()) + ")");
  return WanLoraPair{high.front(), low.front()};
}

void wan_lora_apply(const WanLoraTensor& lora, float* weight, uint64_t rows,
                    uint64_t cols) {
  const uint64_t rank = lora.rank;
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t begin, uint64_t end) {
    for (uint64_t r = begin; r < end; ++r) {
      const float* ur = lora.up.data() + r * rank;
      float* wr = weight + r * cols;
      for (uint64_t c = 0; c < cols; ++c) {
        double acc = 0.0;
        for (uint64_t k = 0; k < rank; ++k)
          acc += double(ur[k]) * double(lora.down[k * cols + c]);
        wr[c] = static_cast<float>(double(wr[c]) + lora.scale * acc);
      }
    }
  });
}

}  // namespace sonicboom::wan
