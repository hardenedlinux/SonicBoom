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
#include <cctype>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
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

// --- pruned vocabulary ------------------------------------------------------
//
// `boom prune` writes vocab_remap.json beside the pruned checkpoint. Only the
// new_to_old table and the two sizes are needed here, so a narrow scan of the
// small deterministic document replaces a JSON dependency.

struct VocabRemap {
  std::vector<uint64_t> new_to_old;
  uint64_t old_vocab = 0;  // 0 when the document omits the field
  uint64_t new_vocab = 0;
};

std::expected<VocabRemap, Error> load_vocab_remap(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot read vocabulary remap '" +
                                     path.string() + "'",
                                 std::nullopt});
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());

  const auto bad = [&](std::string_view what) {
    return std::unexpected(Error{ErrorCategory::Format,
                                 "vocabulary remap '" + path.string() +
                                     "': " + std::string(what),
                                 std::nullopt});
  };
  const auto skip_ws = [&](size_t p) {
    while (p < text.size() &&
           std::isspace(static_cast<unsigned char>(text[p])))
      ++p;
    return p;
  };
  const auto find_key = [&](std::string_view key) -> std::optional<size_t> {
    const std::string quoted = "\"" + std::string(key) + "\"";
    size_t p = text.find(quoted);
    if (p == std::string::npos) return std::nullopt;
    p = text.find(':', p + quoted.size());
    if (p == std::string::npos) return std::nullopt;
    return skip_ws(p + 1);
  };
  const auto read_number = [&](size_t p, uint64_t& out)
      -> std::optional<size_t> {
    if (p >= text.size() ||
        !std::isdigit(static_cast<unsigned char>(text[p])))
      return std::nullopt;
    size_t q = p;
    uint64_t value = 0;
    while (q < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[q]))) {
      value = value * 10 + uint64_t(text[q] - '0');
      ++q;
    }
    out = value;
    return q;
  };

  VocabRemap remap;
  if (auto p = find_key("old_vocab_size")) {
    if (!read_number(*p, remap.old_vocab)) return bad("bad old_vocab_size");
  }
  if (auto p = find_key("vocab_size")) {
    if (!read_number(*p, remap.new_vocab)) return bad("bad vocab_size");
  }

  auto p = find_key("new_to_old");
  if (!p) return bad("no new_to_old array");
  if (*p >= text.size() || text[*p] != '[') return bad("new_to_old is not an array");
  ++*p;
  for (;;) {
    p = skip_ws(*p);
    if (*p >= text.size()) return bad("unterminated new_to_old array");
    if (text[*p] == ']') break;
    uint64_t old_id = 0;
    auto q = read_number(*p, old_id);
    if (!q) return bad("bad new_to_old entry");
    remap.new_to_old.push_back(old_id);
    *p = skip_ws(*q);
    if (*p >= text.size()) return bad("unterminated new_to_old array");
    if (text[*p] == ',') { ++*p; continue; }
    if (text[*p] == ']') break;
    return bad("bad new_to_old separator");
  }
  if (remap.new_to_old.empty()) return bad("empty new_to_old");
  if (remap.new_vocab && remap.new_vocab != remap.new_to_old.size())
    return bad("vocab_size does not match new_to_old");
  return remap;
}

Value* metadata_value(std::vector<std::pair<std::string, Value>>& metadata,
                      std::string_view key) {
  for (auto& [k, v] : metadata)
    if (k == key) return &v;
  return nullptr;
}

// Select ARRAY's elements with the remap and renumber it in place.
std::expected<void, Error>
remap_array(Value& array, ValueType elem_type, const VocabRemap& remap,
            uint64_t old_vocab) {
  if (array.type != ValueType::Array || array.elem_type != elem_type ||
      array.elems.size() != old_vocab)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tokenizer table does not cover the old vocabulary",
                                 std::nullopt});
  std::vector<Value> selected;
  selected.reserve(remap.new_to_old.size());
  for (uint64_t old_id : remap.new_to_old) {
    if (old_id >= old_vocab)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "new_to_old entry " + std::to_string(old_id) +
                                       " is outside the vocabulary",
                                   std::nullopt});
    selected.push_back(array.elems[old_id]);
  }
  array.elems = std::move(selected);
  return {};
}

std::expected<void, Error> apply_vocab_remap(
    std::vector<std::pair<std::string, Value>>& metadata,
    std::vector<TensorInfo>& tensors, const std::filesystem::path& remap_path) {
  auto remap = load_vocab_remap(remap_path);
  if (!remap) return std::unexpected(remap.error());
  const uint64_t new_vocab = remap->new_to_old.size();

  auto* tokens = metadata_value(metadata, "tokenizer.ggml.tokens");
  if (!tokens)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "the template has no tokenizer vocabulary",
                                 std::nullopt});
  const uint64_t old_vocab = tokens->elems.size();
  if (remap->old_vocab && remap->old_vocab != old_vocab)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "the remap describes " +
                                     std::to_string(remap->old_vocab) +
                                     " tokens but the template has " +
                                     std::to_string(old_vocab),
                                 std::nullopt});

  // Every old id maps to its new id (or -1 when pruned away).
  std::vector<int64_t> new_id(old_vocab, -1);
  for (size_t i = 0; i < remap->new_to_old.size(); ++i) {
    const uint64_t old_id = remap->new_to_old[i];
    if (old_id >= old_vocab)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "new_to_old entry " +
                                       std::to_string(old_id) +
                                       " is outside the vocabulary",
                                   std::nullopt});
    new_id[old_id] = static_cast<int64_t>(i);
  }

  if (auto r = remap_array(*tokens, ValueType::String, *remap, old_vocab); !r)
    return std::unexpected(r.error());
  if (auto* types = metadata_value(metadata, "tokenizer.ggml.token_type"))
    if (auto r = remap_array(*types, ValueType::Int32, *remap, old_vocab); !r)
      return std::unexpected(r.error());
  if (auto* scores = metadata_value(metadata, "tokenizer.ggml.scores"))
    if (auto r = remap_array(*scores, ValueType::Float32, *remap, old_vocab); !r)
      return std::unexpected(r.error());

  // A merge survives only when both operands and the merged piece do.
  if (auto* merges = metadata_value(metadata, "tokenizer.ggml.merges")) {
    if (merges->type != ValueType::Array ||
        merges->elem_type != ValueType::String)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "the template merge table is not strings",
                                   std::nullopt});
    std::unordered_set<std::string> kept;
    kept.reserve(new_vocab * 2);
    for (const Value& v : tokens->elems) kept.insert(v.s);
    std::vector<Value> filtered;
    filtered.reserve(merges->elems.size());
    for (const Value& v : merges->elems) {
      const size_t space = v.s.find(' ');
      if (space == std::string::npos) continue;
      const std::string_view left(v.s.data(), space);
      const std::string_view right(v.s.data() + space + 1,
                                   v.s.size() - space - 1);
      if (!kept.contains(std::string(left)) ||
          !kept.contains(std::string(right)))
        continue;
      if (!kept.contains(std::string(left) + std::string(right))) continue;
      filtered.push_back(v);
    }
    merges->elems = std::move(filtered);
  }

  // Special ids follow the tokens; a pruned special would be a bug in the
  // pruner, so refuse rather than guess.
  const auto map_id = [&](Value& v) -> std::expected<void, Error> {
    const bool is_unsigned = v.type == ValueType::UInt8 ||
                             v.type == ValueType::UInt16 ||
                             v.type == ValueType::UInt32 ||
                             v.type == ValueType::UInt64;
    const uint64_t old_id =
        is_unsigned ? v.u : static_cast<uint64_t>(v.i);
    if (old_id >= old_vocab || new_id[old_id] < 0)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "special token id " +
                                       std::to_string(old_id) +
                                       " did not survive pruning",
                                   std::nullopt});
    if (!is_unsigned)
      v.i = new_id[old_id];
    else
      v.u = static_cast<uint64_t>(new_id[old_id]);
    return {};
  };
  for (auto& [key, value] : metadata) {
    if (key.starts_with("tokenizer.") && ends_with(key, "_token_id")) {
      if (auto r = map_id(value); !r) return std::unexpected(r.error());
    } else if (key == "tokenizer.ggml.eos_token_ids") {
      if (value.type != ValueType::Array)
        return std::unexpected(Error{ErrorCategory::Format,
                                     "eos_token_ids is not an array",
                                     std::nullopt});
      for (Value& v : value.elems)
        if (auto r = map_id(v); !r) return std::unexpected(r.error());
    } else if (ends_with(key, ".vocab_size") &&
               (value.type == ValueType::UInt32 ||
                value.type == ValueType::Int32)) {
      const uint64_t n = value.type == ValueType::UInt32
                             ? value.u
                             : static_cast<uint64_t>(value.i);
      if (n == old_vocab) {
        if (value.type == ValueType::UInt32)
          value.u = new_vocab;
        else
          value.i = static_cast<int64_t>(new_vocab);
      }
    }
  }

  bool patched_embedding = false;
  for (TensorInfo& t : tensors) {
    if (t.dims.size() < 2 || t.dims[1] != old_vocab) continue;
    t.dims[1] = new_vocab;
    t.n_elements = std::accumulate(t.dims.begin(), t.dims.end(), uint64_t(1),
                                   std::multiplies<uint64_t>());
    if (t.name == "token_embd.weight") patched_embedding = true;
  }
  if (!patched_embedding)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "the template has no token_embd.weight over the "
                                 "old vocabulary",
                                 std::nullopt});
  return {};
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

namespace {

std::expected<void, Error> quantize_impl(
    const std::filesystem::path& safetensors_path,
    const std::filesystem::path& template_gguf, std::string_view recipe_name,
    const std::filesystem::path& out_path,
    const std::filesystem::path* vocab_remap) {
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

  if (vocab_remap) {
    auto applied = apply_vocab_remap(metadata, template_tensors, *vocab_remap);
    if (!applied) return applied;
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

} // namespace

namespace {

// --- XLM-R classifier export ------------------------------------------------

bool is_word_embeddings_weight(std::string_view name) {
  return name == "embeddings.word_embeddings.weight" ||
         name == "roberta.embeddings.word_embeddings.weight";
}

bool is_encoder_linear_weight(std::string_view name) {
  static constexpr std::string_view kSuffixes[] = {
      ".attention.self.query.weight",
      ".attention.self.key.weight",
      ".attention.self.value.weight",
      ".attention.output.dense.weight",
      ".intermediate.dense.weight",
      ".output.dense.weight"};
  if (name.find("encoder.layer.") == std::string_view::npos) return false;
  for (std::string_view suffix : kSuffixes)
    if (ends_with(name, suffix)) return true;
  return false;
}

// Output type for one classifier tensor. Only the encoder linear weights and
// the word embedding are candidates for quantization; everything else
// (classifier heads, LayerNorm, pooler, position/token-type embeddings,
// biases, unknown tensors) stays F32.
std::expected<uint32_t, std::string> classifier_pick_type(
    Recipe recipe, const std::string& name, const std::vector<uint64_t>& dims,
    bool quant_embed) {
  const auto rank_error = [&]() -> std::expected<uint32_t, std::string> {
    return std::unexpected("tensor '" + name + "' has rank " +
                           std::to_string(dims.size()) + " (expected 2)");
  };
  const auto too_narrow = [&]() -> std::expected<uint32_t, std::string> {
    return std::unexpected("tensor '" + name + "' has row width " +
                           std::to_string(dims.empty() ? 0 : dims[0]) +
                           ", not a multiple of 32");
  };

  if (is_word_embeddings_weight(name)) {
    if (!quant_embed) return kF32;
    if (dims.size() != 2) return rank_error();
    const uint64_t width = dims[0];
    if (width % 32 != 0) return too_narrow();
    if (recipe == Recipe::Q4_K_M && width % 256 == 0) return kQ6_K;
    return kQ8_0;
  }
  if (!is_encoder_linear_weight(name)) return kF32;
  if (dims.size() != 2) return rank_error();
  const uint64_t width = dims[0];
  const bool block32 = width % 32 == 0;
  const bool block256 = width % 256 == 0;
  if (recipe == Recipe::Q4_K_M) {
    const bool low = ends_with(name, ".attention.self.value.weight") ||
                     ends_with(name, ".output.dense.weight");
    if (block256) return low ? kQ6_K : kQ4_K;
    if (!block32) return too_narrow();
    return low ? kQ8_0 : kQ5_0;
  }
  // Q5_K_M: every encoder linear is Q5_K (Q5_0 for widths that are a
  // multiple of 32 but not of 256).
  if (block256) return kQ5_K;
  if (!block32) return too_narrow();
  return kQ5_0;
}

std::expected<Entry, Error> make_classifier_entry(const st::Reader& src,
                                                  const st::TensorInfo& info,
                                                  Recipe recipe,
                                                  bool quant_embed) {
  if (info.shape.empty() || info.shape.size() > 2)
    return std::unexpected(Error{
        ErrorCategory::Format,
        "tensor '" + info.name + "' has rank " +
            std::to_string(info.shape.size()) + " (expected 1 or 2)",
        std::nullopt});
  if (info.dtype != st::DType::F32 && info.dtype != st::DType::F16 &&
      info.dtype != st::DType::BF16)
    return std::unexpected(Error{
        ErrorCategory::Format,
        "tensor '" + info.name + "' has unsupported dtype " +
            std::string(st::dtype_name(info.dtype)),
        std::nullopt});

  std::vector<uint64_t> dims(info.shape.rbegin(), info.shape.rend());
  auto type = classifier_pick_type(recipe, info.name, dims, quant_embed);
  if (!type)
    return std::unexpected(Error{ErrorCategory::Format, type.error(),
                                 std::nullopt});

  auto bytes = ggml_type_size(*type, info.n_elements);
  if (!bytes)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + info.name + "': unknown ggml type",
                                 std::nullopt});

  auto data = src.tensor_data(info);
  if (!data)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + info.name + "': data out of range",
                                 std::nullopt});

  const auto elem_size = st::dtype_size(info.dtype);
  if (!elem_size)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor '" + info.name + "': no element size",
                                 std::nullopt});

  Entry e;
  e.spec = TensorSpec{info.name, dims, *type, *bytes};
  e.src = *data;
  e.dtype = info.dtype;
  e.elem_size = *elem_size;
  e.width = dims[0];
  e.rows = info.n_elements / e.width;
  return e;
}

std::expected<void, Error> quantize_classifier_impl(
    const std::filesystem::path& model_dir, std::string_view recipe_name,
    bool quant_embed, const std::filesystem::path& out_dir) {
  const auto recipe = parse_recipe(recipe_name);
  if (!recipe || (*recipe != Recipe::Q4_K_M && *recipe != Recipe::Q5_K_M))
    return std::unexpected(Error{
        ErrorCategory::Format,
        "classifier export supports quantization type q4_k_m or q5_k_m (got '" +
            std::string(recipe_name) + "')",
        std::nullopt});

  std::error_code ec;
  if (!std::filesystem::is_directory(model_dir, ec))
    return std::unexpected(Error{ErrorCategory::Io,
                                 "classifier model directory '" +
                                     model_dir.string() + "' does not exist",
                                 std::nullopt});
  for (const char* required :
       {"config.json", "labels.scm", "model.safetensors"}) {
    if (!std::filesystem::is_regular_file(model_dir / required, ec))
      return std::unexpected(Error{ErrorCategory::Io,
                                   "classifier model directory '" +
                                       model_dir.string() + "' is missing " +
                                       required,
                                   std::nullopt});
  }

  auto src = st::Reader::load(model_dir / "model.safetensors");
  if (!src)
    return std::unexpected(Error{
        ErrorCategory::Io,
        "cannot read safetensors: " + src.error().message, std::nullopt});

  std::vector<Entry> entries;
  entries.reserve(src->tensors().size());
  for (const st::TensorInfo& t : src->tensors()) {
    auto e = make_classifier_entry(*src, t, *recipe, quant_embed);
    if (!e) return std::unexpected(e.error());
    entries.push_back(std::move(*e));
  }
  if (entries.empty())
    return std::unexpected(Error{ErrorCategory::Format,
                                 "model.safetensors contains no tensors",
                                 std::nullopt});
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) {
              return a.spec.name < b.spec.name;
            });

  std::vector<TensorSpec> specs;
  specs.reserve(entries.size());
  for (const Entry& e : entries) specs.push_back(e.spec);

  std::vector<std::pair<std::string, Value>> metadata;
  {
    Value v;
    v.type = ValueType::String;
    v.s = "xlm-roberta";
    metadata.emplace_back("general.architecture", std::move(v));
  }
  {
    Value v;
    v.type = ValueType::String;
    v.s = std::string(recipe_name);
    metadata.emplace_back("quant.recipe", std::move(v));
  }
  {
    Value v;
    v.type = ValueType::Bool;
    v.b = quant_embed;
    metadata.emplace_back("quant.embed_quantized", std::move(v));
  }

  std::filesystem::create_directories(out_dir, ec);
  if (ec)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot create output directory '" +
                                     out_dir.string() + "': " + ec.message(),
                                 std::nullopt});

  auto produce = [&](size_t index)
      -> std::expected<std::vector<std::byte>, std::string> {
    return quantize_tensor(entries[index]);
  };
  auto written = write_file(out_dir / "model.gguf", 3, 32, metadata, specs,
                            produce);
  if (!written) return written;

  // Companion files travel beside model.gguf so the exported directory is a
  // drop-in replacement for the classifier directory. Required files were
  // checked above; the rest are copied when present.
  for (const char* name :
       {"config.json", "labels.scm", "tokenizer.json",
        "sentencepiece.bpe.model", "special_tokens_map.json"}) {
    const auto src_path = model_dir / name;
    const auto dst_path = out_dir / name;
    if (!std::filesystem::is_regular_file(src_path, ec)) continue;
    std::error_code eq_ec;
    if (std::filesystem::exists(dst_path, eq_ec) &&
        std::filesystem::equivalent(src_path, dst_path, eq_ec) && !eq_ec)
      continue;
    std::error_code copy_ec;
    std::filesystem::copy_file(src_path, dst_path,
                               std::filesystem::copy_options::overwrite_existing,
                               copy_ec);
    if (copy_ec)
      return std::unexpected(Error{ErrorCategory::Io,
                                   "cannot copy " + std::string(name) +
                                       " to '" + out_dir.string() +
                                       "': " + copy_ec.message(),
                                   std::nullopt});
  }
  return {};
}

} // namespace

std::expected<void, Error> quantize_model(const std::filesystem::path& safetensors,
                                          const std::filesystem::path& template_gguf,
                                          std::string_view recipe,
                                          const std::filesystem::path& out_path) {
  return quantize_impl(safetensors, template_gguf, recipe, out_path, nullptr);
}

std::expected<void, Error> quantize_model(
    const std::filesystem::path& safetensors,
    const std::filesystem::path& template_gguf, std::string_view recipe,
    const std::filesystem::path& out_path,
    const std::filesystem::path& vocab_remap_json) {
  return quantize_impl(safetensors, template_gguf, recipe, out_path,
                       &vocab_remap_json);
}

std::expected<void, Error> quantize_classifier(
    const std::filesystem::path& model_dir, std::string_view recipe,
    bool quant_embed, const std::filesystem::path& out_dir) {
  return quantize_classifier_impl(model_dir, recipe, quant_embed, out_dir);
}

} // namespace sonicboom::gguf
