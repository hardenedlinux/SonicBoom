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

#include <sonicboom/gguf/quantize.h>

#include <sonicboom/gguf/writer.h>
#include <sonicboom/safetensors/reader.h>
#include <sonicboom/thread_pool.h>

#include "../quant/quant_common.h"
#include "../quant/quantize_legacy.h"
#include "../quant/quantize_q5_k.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::gguf {
namespace {

namespace st = sonicboom::safetensors;

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ4_0 = 2;
constexpr uint32_t kQ5_0 = 6;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kQ5_K = 13;
constexpr uint32_t kQ6_K = 14;

enum class Recipe { Q8_0, Q4_0, Q4_K_M, Q5_K_M };

std::optional<Recipe> parse_recipe(std::string_view name) {
  if (name == "q8_0") return Recipe::Q8_0;
  if (name == "q4_0") return Recipe::Q4_0;
  if (name == "q4_k_m") return Recipe::Q4_K_M;
  if (name == "q5_k_m") return Recipe::Q5_K_M;
  return std::nullopt;
}

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.substr(s.size() - suffix.size()) == suffix;
}

// --- Hugging Face <-> GGUF tensor naming -----------------------------------
//
// The llama.cpp naming convention. Only the tensors the runtime binds are
// mapped; anything else is reported as unmapped rather than guessed.

std::optional<std::string> hf_top_level_name(std::string_view g) {
  if (g == "token_embd.weight") return std::string("model.embed_tokens.weight");
  if (g == "output_norm.weight") return std::string("model.norm.weight");
  if (g == "output.weight") return std::string("lm_head.weight");
  return std::nullopt;
}

std::optional<std::string> hf_block_suffix(std::string_view suffix) {
  static constexpr std::pair<std::string_view, std::string_view> kTable[] = {
      {"attn_norm.weight", "input_layernorm.weight"},
      {"post_attention_norm.weight", "post_attention_layernorm.weight"},
      {"ffn_norm.weight", "post_attention_layernorm.weight"},
      {"attn_q.weight", "self_attn.q_proj.weight"},
      {"attn_k.weight", "self_attn.k_proj.weight"},
      {"attn_v.weight", "self_attn.v_proj.weight"},
      {"attn_output.weight", "self_attn.o_proj.weight"},
      {"attn_q.bias", "self_attn.q_proj.bias"},
      {"attn_k.bias", "self_attn.k_proj.bias"},
      {"attn_v.bias", "self_attn.v_proj.bias"},
      {"attn_output.bias", "self_attn.o_proj.bias"},
      {"attn_q_norm.weight", "self_attn.q_norm.weight"},
      {"attn_k_norm.weight", "self_attn.k_norm.weight"},
      {"ffn_gate.weight", "mlp.gate_proj.weight"},
      {"ffn_up.weight", "mlp.up_proj.weight"},
      {"ffn_down.weight", "mlp.down_proj.weight"},
      // Qwen3.5 gated DeltaNet (Qwen3-Next) blocks.
      {"attn_qkv.weight", "linear_attn.in_proj_qkv.weight"},
      {"attn_gate.weight", "linear_attn.in_proj_z.weight"},
      {"ssm_beta.weight", "linear_attn.in_proj_b.weight"},
      {"ssm_alpha.weight", "linear_attn.in_proj_a.weight"},
      {"ssm_out.weight", "linear_attn.out_proj.weight"},
      {"ssm_conv1d.weight", "linear_attn.conv1d.weight"},
      {"ssm_dt.bias", "linear_attn.dt_bias"},
      {"ssm_a", "linear_attn.A_log"},
      {"ssm_norm.weight", "linear_attn.norm.weight"},
  };
  for (const auto& [from, to] : kTable)
    if (from == suffix) return std::string(to);
  return std::nullopt;
}

// The HF name for a GGUF tensor, or nullopt when the tensor is not part of the
// supported naming set.
std::optional<std::string> hf_name(std::string_view g) {
  if (auto top = hf_top_level_name(g)) return top;
  if (!g.starts_with("blk.")) return std::nullopt;
  const size_t dot = g.find('.', 4);
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view index = g.substr(4, dot - 4);
  if (index.empty() ||
      !std::all_of(index.begin(), index.end(),
                   [](char c) { return c >= '0' && c <= '9'; }))
    return std::nullopt;
  auto suffix = hf_block_suffix(g.substr(dot + 1));
  if (!suffix) return std::nullopt;
  return "model.layers." + std::string(index) + "." + *suffix;
}

// --- output type selection --------------------------------------------------

std::expected<uint32_t, std::string> pick_type(
    Recipe recipe, const std::string& name,
    const std::vector<uint64_t>& dims) {
  if (dims.size() == 1) return kF32;
  if (dims.size() != 2)
    return std::unexpected("tensor '" + name + "' has rank " +
                           std::to_string(dims.size()) + " (expected 1 or 2)");
  const uint64_t width = dims[0];
  const bool block32 = width % 32 == 0;
  const bool block256 = width % 256 == 0;
  const bool attn_v = ends_with(name, ".attn_v.weight");
  const bool ffn_down = ends_with(name, ".ffn_down.weight");
  const bool embd = name == "token_embd.weight";
  const bool head = name == "output.weight";

  auto too_narrow = [&]() -> std::expected<uint32_t, std::string> {
    return std::unexpected("tensor '" + name + "' has row width " +
                           std::to_string(width) +
                           ", not a multiple of 32");
  };

  switch (recipe) {
    case Recipe::Q8_0:
      return block32 ? std::expected<uint32_t, std::string>(kQ8_0)
                     : too_narrow();
    case Recipe::Q4_0:
      return block32 ? std::expected<uint32_t, std::string>(kQ4_0)
                     : too_narrow();
    case Recipe::Q4_K_M: {
      const bool low = attn_v || ffn_down || embd || head;
      if (block256) return low ? kQ6_K : kQ4_K;
      if (!block32) return too_narrow();
      return low ? kQ8_0 : kQ5_0;
    }
    case Recipe::Q5_K_M:
      if (block256) return kQ5_K;
      if (!block32) return too_narrow();
      return (embd || head) ? kQ8_0 : kQ5_0;
  }
  return std::unexpected("unknown recipe");
}

// --- plan ------------------------------------------------------------------

struct Entry {
  TensorSpec spec;
  std::span<const std::byte> src;
  st::DType dtype = st::DType::F32;
  uint64_t elem_size = 0;  // source bytes per element
  uint64_t width = 0;   // elements per row (= dims[0])
  uint64_t rows = 0;
};

const float* row_to_floats(const std::byte* p, st::DType dtype, uint64_t width,
                           std::vector<float>& scratch) {
  switch (dtype) {
    case st::DType::F32:
      if (reinterpret_cast<uintptr_t>(p) % alignof(float) == 0)
        return reinterpret_cast<const float*>(p);
      scratch.resize(width);
      std::memcpy(scratch.data(), p, width * sizeof(float));
      return scratch.data();
    case st::DType::F16:
      scratch.resize(width);
      for (uint64_t i = 0; i < width; ++i) {
        uint16_t h;
        std::memcpy(&h, p + 2 * i, 2);
        scratch[i] = quant::detail::fp16_to_fp32(h);
      }
      return scratch.data();
    case st::DType::BF16:
      scratch.resize(width);
      for (uint64_t i = 0; i < width; ++i) {
        uint16_t h;
        std::memcpy(&h, p + 2 * i, 2);
        const uint32_t bits = uint32_t(h) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        scratch[i] = f;
      }
      return scratch.data();
    default:
      return nullptr;
  }
}

std::vector<std::byte> quantize_tensor(const Entry& e) {
  std::vector<std::byte> out(e.spec.byte_size);
  const uint64_t src_elem = e.elem_size;
  const uint64_t src_row_bytes = e.width * src_elem;
  const uint64_t dst_row_bytes = e.spec.byte_size / e.rows;

  ThreadPool::instance().parallel_for(0, e.rows, [&](uint64_t begin, uint64_t end) {
    std::vector<float> scratch;
    for (uint64_t r = begin; r < end; ++r) {
      const std::byte* src_row = e.src.data() + r * src_row_bytes;
      std::byte* dst_row = out.data() + r * dst_row_bytes;
      if (e.spec.type == kF32) {
        const float* f = row_to_floats(src_row, e.dtype, e.width, scratch);
        for (uint64_t i = 0; i < e.width; ++i) {
          uint32_t bits;
          std::memcpy(&bits, &f[i], 4);
          for (int b = 0; b < 4; ++b)
            dst_row[4 * i + b] = std::byte((bits >> (8 * b)) & 0xff);
        }
        continue;
      }
      const float* f = row_to_floats(src_row, e.dtype, e.width, scratch);
      std::vector<uint8_t> q;
      switch (e.spec.type) {
        case kQ4_0:
          q = quant::quantize_f32_to_q4_0(f, e.width);
          break;
        case kQ5_0:
          q = quant::quantize_f32_to_q5_0(f, e.width);
          break;
        case kQ8_0:
          q = quant::quantize_f32_to_q8_0(f, e.width);
          break;
        case kQ4_K:
          q = quant::quantize_f32_to_q4_k(f, e.width);
          break;
        case kQ5_K:
          q = quant::quantize_f32_to_q5_k(f, e.width);
          break;
        case kQ6_K:
          q = quant::quantize_f32_to_q6_k(f, e.width);
          break;
        default:
          // The kF32 branch above handles float storage; pick_type only
          // selects the quantized types listed here.
          break;
      }
      std::memcpy(dst_row, q.data(), q.size());
    }
  });
  return out;
}

std::expected<Entry, Error> make_entry(const st::Reader& src,
                                       const TensorInfo& t, Recipe recipe) {
  auto mapped = hf_name(t.name);
  if (!mapped)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "unmapped GGUF tensor '" + t.name + "'",
                                 std::nullopt});

  const st::TensorInfo* info = src.tensor(*mapped);
  if (!info && t.name == "output.weight") {
    // A tied-embedding checkpoint carries no lm_head; the head is the
    // embedding matrix.
    info = src.tensor("model.embed_tokens.weight");
  }
  if (!info)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "no safetensors tensor for GGUF tensor '" +
                                     t.name + "' (expected HF name '" + *mapped +
                                     "')",
                                 std::nullopt});

  if (info->dtype != st::DType::F32 && info->dtype != st::DType::F16 &&
      info->dtype != st::DType::BF16)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + t.name + "' has unsupported dtype " +
                                     std::string(st::dtype_name(info->dtype)),
                                 std::nullopt});

  if (info->shape.size() != t.dims.size())
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + t.name + "': rank mismatch",
                                 std::nullopt});
  if (t.dims.size() == 1) {
    if (info->shape[0] != t.dims[0])
      return std::unexpected(Error{ErrorCategory::Format,
                                   "tensor '" + t.name + "': dimension mismatch",
                                   std::nullopt});
  } else if (t.dims.size() == 2) {
    if (info->shape[0] != t.dims[1] || info->shape[1] != t.dims[0])
      return std::unexpected(Error{ErrorCategory::Format,
                                   "tensor '" + t.name +
                                       "': shape mismatch (template dims [" +
                                       std::to_string(t.dims[0]) + ", " +
                                       std::to_string(t.dims[1]) +
                                       "])",
                                   std::nullopt});
  }

  auto type = pick_type(recipe, t.name, t.dims);
  if (!type)
    return std::unexpected(
        Error{ErrorCategory::Format, type.error(), std::nullopt});

  const uint64_t n_elements =
      std::accumulate(t.dims.begin(), t.dims.end(), uint64_t(1),
                      std::multiplies<uint64_t>());
  auto bytes = ggml_type_size(*type, n_elements);
  if (!bytes)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + t.name + "': unknown ggml type",
                                 std::nullopt});

  auto data = src.tensor_data(*info);
  if (!data)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + t.name + "': data out of range",
                                 std::nullopt});

  const auto elem_size = st::dtype_size(info->dtype);
  if (!elem_size)  // the float storage dtypes above all have a byte size
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + t.name + "': no element size",
                                 std::nullopt});

  const uint64_t width = t.dims[0];
  Entry e;
  e.spec = TensorSpec{t.name, t.dims, *type, *bytes};
  e.src = *data;
  e.dtype = info->dtype;
  e.elem_size = *elem_size;
  e.width = width;
  e.rows = n_elements / width;
  return e;
}

} // namespace

std::expected<void, Error> quantize_model(const std::filesystem::path& safetensors_path,
                                          const std::filesystem::path& template_gguf,
                                          std::string_view recipe_name,
                                          const std::filesystem::path& out_path) {
  const auto recipe = parse_recipe(recipe_name);
  if (!recipe)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "unknown quantization type '" +
                                     std::string(recipe_name) +
                                     "' (expected q8_0, q4_0, q4_k_m, q5_k_m)",
                                 std::nullopt});

  // The template is read for its metadata and directory only; the reader is
  // released before the (potentially large) output is written.
  uint32_t version = 3;
  uint64_t alignment = 32;
  std::vector<std::pair<std::string, Value>> metadata;
  std::vector<TensorInfo> template_tensors;
  {
    auto tmpl = Reader::load(template_gguf);
    if (!tmpl) return std::unexpected(tmpl.error());
    version = tmpl->version();
    alignment = tmpl->alignment();
    metadata = tmpl->metadata();
    template_tensors = tmpl->tensors();
  }

  auto src = st::Reader::load(safetensors_path);
  if (!src)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot read safetensors: " + src.error().message,
                                 std::nullopt});

  std::vector<Entry> entries;
  entries.reserve(template_tensors.size());
  for (const TensorInfo& t : template_tensors) {
    auto e = make_entry(*src, t, *recipe);
    if (!e) return std::unexpected(e.error());
    entries.push_back(std::move(*e));
  }
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.spec.name < b.spec.name; });

  std::vector<TensorSpec> specs;
  specs.reserve(entries.size());
  for (const Entry& e : entries) specs.push_back(e.spec);

  auto produce = [&](size_t index)
      -> std::expected<std::vector<std::byte>, std::string> {
    return quantize_tensor(entries[index]);
  };
  auto written = write_file(out_path, version, alignment, metadata, specs, produce);
  if (!written) return written;
  return {};
}

} // namespace sonicboom::gguf
