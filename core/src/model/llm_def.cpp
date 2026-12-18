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

// LLM model definitions: the `.def` form that describes a decoder as a recipe
// (model/llm_def.h, docs/model-definitions.md). The document is a small,
// closed S-expression language: a config block naming GGUF metadata keys, a
// layer-type schedule, one block form per family (gated DeltaNet, attention,
// dense or mixture-of-experts feed-forward) in terms of the weight slots the
// emitter consumes, and the output head.

#include <sonicboom/model/llm_def.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "../sx/lexer.h"
#include "../sx/sexpr.h"

namespace sonicboom::model {

namespace {

namespace fs = std::filesystem;
using sx::SourceLocation;
using sx::detail::Lexer;
using sx::detail::Reader;
using sx::detail::SExpr;

SExpr symbol(std::string s, SourceLocation loc = {}) {
  SExpr e;
  e.kind = SExpr::Kind::Symbol;
  e.text = std::move(s);
  e.loc = loc;
  return e;
}

std::string where(const SExpr& e) {
  return "line " + std::to_string(e.loc.line) + ": ";
}

std::string where(SourceLocation loc) {
  return "line " + std::to_string(loc.line) + ": ";
}

bool is_keyword(const SExpr& e) {
  return e.kind == SExpr::Kind::Symbol && !e.text.empty() &&
         e.text.front() == ':';
}

// ---------------------------------------------------------------- config ----

enum class CfgKind { Int, Float, Bool, Bools, Activation, Gate, Indices };

struct CfgName {
  const char* name;
  CfgKind kind;
};

// The closed vocabulary of the config block. Every value is a number, a flag
// or the activation name; everything a block's geometry needs is one of these.
constexpr CfgName kCfgNames[] = {
    {"width", CfgKind::Int},
    {"vocab", CfgKind::Int},
    {"context-length", CfgKind::Int},
    {"block-count", CfgKind::Int},
    {"scale-embedding", CfgKind::Bool},
    {"per-layer-input", CfgKind::Int},
    {"final-logit-softcap", CfgKind::Float},
    {"tied-head", CfgKind::Bool},
    {"shared-kv-layers", CfgKind::Int},
    {"heads-q", CfgKind::Int},
    {"heads-kv", CfgKind::Int},
    {"head-dim", CfgKind::Int},
    {"window", CfgKind::Int},
    {"rotary-dims", CfgKind::Int},
    {"qk-norm", CfgKind::Bool},
    {"v-norm", CfgKind::Bool},
    {"output-gate", CfgKind::Bool},
    {"post-mixer-norm", CfgKind::Bool},
    {"post-ffn-norm", CfgKind::Bool},
    {"score-scale", CfgKind::Float},
    {"activation", CfgKind::Activation},
    {"feed-forward-length", CfgKind::Int},
    {"gdn-heads-k", CfgKind::Int},
    {"gdn-heads-v", CfgKind::Int},
    {"gdn-head-dim", CfgKind::Int},
    {"gdn-conv-kernel", CfgKind::Int},
    {"experts", CfgKind::Int},
    {"experts-used", CfgKind::Int},
    {"expert-ff", CfgKind::Int},
    {"shared-expert-ff", CfgKind::Int},
    {"expert-weight-scale", CfgKind::Float},
    {"gdn-output-gate", CfgKind::Gate},
    {"hc-mult", CfgKind::Int},
    {"hc-low-rank", CfgKind::Int},
    {"ple-head-dim", CfgKind::Int},
    {"ple-ngram", CfgKind::Int},
    {"ple-heads-per-ngram", CfgKind::Int},
    {"ple-conv-kernel", CfgKind::Int},
    {"ple-eos-token", CfgKind::Int},
    {"ple-layer-multipliers", CfgKind::Indices},
    {"ple-head-offsets", CfgKind::Indices},
    {"ple-head-vocab-sizes", CfgKind::Indices},
    {"indexer-heads", CfgKind::Int},
    {"indexer-key-length", CfgKind::Int},
    {"indexer-top-k", CfgKind::Int},
    {"indexer-pool", CfgKind::Int},
    {"indexer-rotary-dims", CfgKind::Int},
};

const CfgName* cfg_name(const std::string& name) {
  for (const CfgName& n : kCfgNames)
    if (name == n.name) return &n;
  return nullptr;
}

struct CfgValue {
  CfgKind kind = CfgKind::Int;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::vector<bool> bools;
  Activation act = Activation::Silu;
  std::string sym;
  std::vector<uint64_t> indices;
  bool set = false;
};

struct CfgEntry {
  std::string name;
  SExpr value;  // unevaluated
  SourceLocation loc;
};

struct BlockForm {
  std::string kind;
  std::map<std::string, std::string> slots;  // key -> logical weight name
  SourceLocation loc;
};

struct LlmDef {
  std::string version;
  std::string name;
  std::vector<CfgEntry> config;
  std::vector<CfgEntry> schedule;
  std::vector<BlockForm> blocks;
};

constexpr const char* kConfigKeys[] = {
    "width",            "vocab",
    "context-length",   "block-count",
    "scale-embedding",  "per-layer-input",
    "final-logit-softcap", "tied-head",
    "shared-kv-layers", "heads-q",
    "heads-kv",         "head-dim",
    "window",           "rotary-dims",
    "qk-norm",          "v-norm",
    "output-gate",      "post-mixer-norm",
    "post-ffn-norm",
    "score-scale",      "activation",
    "feed-forward-length", "gdn-heads-k",
    "gdn-heads-v",      "gdn-head-dim",
    "gdn-conv-kernel",  "experts",
    "experts-used",     "expert-ff",
    "shared-expert-ff", "expert-weight-scale",
    "gdn-output-gate",
    "hc-mult",          "hc-low-rank",
    "ple-head-dim",     "ple-ngram",
    "ple-heads-per-ngram", "ple-conv-kernel",
    "ple-eos-token",
    "ple-layer-multipliers", "ple-head-offsets", "ple-head-vocab-sizes",
    "indexer-heads",    "indexer-key-length",
    "indexer-top-k",    "indexer-pool",
    "indexer-rotary-dims",
};

const BlockForm* find_block(const LlmDef& def, const std::string& kind) {
  for (const BlockForm& b : def.blocks)
    if (b.kind == kind) return &b;
  return nullptr;
}

// The slot vocabulary of each block form: which logical weights make up the
// block. Key names are the definition's names; each maps to a fixed WeightSlot
// the emitter reads.
const char* const kGdnKeys[] = {"norm",  "qkv",  "gate",    "beta",       "alpha",
                                "out",   "conv", "dt",      "decay",      "state-norm"};
const char* const kAttentionKeys[] = {"norm", "q",   "k",   "v",      "out",
                                      "q-bias", "k-bias", "v-bias",
                                      "q-norm", "k-norm",
                                      "indexer-q", "indexer-k",
                                      "indexer-q-norm", "indexer-k-norm"};
const char* const kDenseKeys[] = {"norm", "gate", "up", "down"};
const char* const kMoeKeys[] = {"norm",  "router", "gate", "up", "down",
                                "shared-gate", "shared-up", "shared-down",
                                "shared-gate-in"};
const char* const kHcKeys[] = {"attn-norm",   "attn-down",  "attn-inject",
                               "attn-up",     "ffn-norm",   "ffn-down",
                               "ffn-inject",  "ffn-up"};
const char* const kPleKeys[] = {"key",       "value",     "norm-key",
                                "norm-query", "norm-conv", "conv",
                                "table"};
const char* const kHeadKeys[] = {"weight", "hc-norm", "hc-down", "hc-up"};
const char* const kMtpKeys[] = {"eh-proj",      "enorm",         "hnorm",
                                "hc-head-norm", "hc-head-down",  "hc-head-up"};

bool key_allowed(const std::string& kind, const std::string& key) {
  const auto has = [&key](const auto& keys) {
    for (const char* k : keys)
      if (key == k) return true;
    return false;
  };
  if (kind == "gdn") return has(kGdnKeys);
  if (kind == "attention") return has(kAttentionKeys);
  if (kind == "ffn-dense") return has(kDenseKeys);
  if (kind == "ffn-moe") return has(kMoeKeys);
  if (kind == "hc") return has(kHcKeys);
  if (kind == "ple") return has(kPleKeys);
  if (kind == "head") return has(kHeadKeys);
  if (kind == "mtp") return has(kMtpKeys);
  return false;
}

bool known_block_kind(const std::string& kind) {
  return kind == "gdn" || kind == "attention" || kind == "ffn-dense" ||
         kind == "ffn-moe" || kind == "hc" || kind == "ple" ||
         kind == "head" || kind == "mtp";
}

// -------------------------------------------------------------- parsing -----

std::expected<SExpr, std::string> parse_tree(std::string_view text) {
  Lexer lex(text);
  auto toks = lex.tokenize();
  if (!toks) return std::unexpected(toks.error().message);
  Reader rd(*toks);
  auto root = rd.read_one();
  if (!root) return std::unexpected(root.error().message);
  if (!rd.at_end())
    return std::unexpected(where(rd.peek_location()) + "trailing form");
  return std::move(*root);
}

std::expected<std::vector<CfgEntry>, std::string>
parse_entries(const SExpr& list, const std::string& section) {
  if (!list.is_list())
    return std::unexpected(where(list) + ":" + section +
                           " must be a list of (name value) entries");
  std::vector<CfgEntry> out;
  std::map<std::string, bool> seen;
  for (const SExpr& e : list.items) {
    if (!e.is_list() || e.items.size() != 2 ||
        e.items[0].kind != SExpr::Kind::Symbol ||
        e.items[0].text.empty() || e.items[0].text.front() == ':')
      return std::unexpected(
          where(e) + "a " + section + " entry must be (name value)");
    const std::string name = e.items[0].text;
    if (seen[name])
      return std::unexpected(where(e) + ":" + section +
                             " repeats '" + name + "'");
    seen[name] = true;
    out.push_back(CfgEntry{name, e.items[1], e.loc});
  }
  return out;
}

std::expected<std::vector<BlockForm>, std::string>
parse_blocks(const SExpr& list) {
  if (!list.is_list())
    return std::unexpected(where(list) + ":blocks must be a list of forms");
  std::vector<BlockForm> out;
  std::map<std::string, bool> seen;
  for (const SExpr& e : list.items) {
    if (!e.is_list() || e.items.empty() ||
        e.items[0].kind != SExpr::Kind::Symbol)
      return std::unexpected(where(e) + "a block form must start with a kind");
    BlockForm b;
    b.kind = e.items[0].text;
    b.loc = e.loc;
    if (!known_block_kind(b.kind))
      return std::unexpected(where(e) + "unknown block form '" + b.kind + "'");
    if (seen[b.kind])
      return std::unexpected(where(e) + "repeats the block form '" + b.kind +
                             "'");
    seen[b.kind] = true;
    for (std::size_t k = 1; k < e.items.size(); k += 2) {
      const SExpr& key = e.items[k];
      if (!is_keyword(key))
        return std::unexpected(where(key) + "expected a :key in the '" +
                               b.kind + "' block");
      if (k + 1 >= e.items.size())
        return std::unexpected(where(key) + ":'" +
                               key.text.substr(1) + "' has no value");
      const std::string name = key.text.substr(1);
      if (!key_allowed(b.kind, name))
        return std::unexpected(where(key) + "unknown key ':" + name +
                               "' in the '" + b.kind + "' block");
      const SExpr& value = e.items[k + 1];
      if (value.kind != SExpr::Kind::Symbol || value.text.empty() ||
          value.text.front() == ':')
        return std::unexpected(where(value) + "the value of ':" + name +
                               "' must be a weight name");
      if (b.slots.count(name))
        return std::unexpected(where(key) + ":'" + name +
                               "' is given twice");
      b.slots[name] = value.text;
    }
    out.push_back(std::move(b));
  }
  return out;
}

std::expected<LlmDef, std::string> parse_def(std::string_view text) {
  auto root = parse_tree(text);
  if (!root) return std::unexpected(root.error());
  if (!root->is_list() || root->items.empty() ||
      root->items[0].kind != SExpr::Kind::Symbol ||
      root->items[0].text != "llm-model")
    return std::unexpected(where(*root) +
                           "the document must be one (llm-model ...) form");
  LlmDef def;
  bool have_version = false, have_name = false;
  bool have_config = false, have_schedule = false, have_blocks = false;
  const auto& items = root->items;
  for (std::size_t k = 1; k < items.size(); k += 2) {
    const SExpr& key = items[k];
    if (!is_keyword(key))
      return std::unexpected(where(key) + "expected a :key in llm-model");
    if (k + 1 >= items.size())
      return std::unexpected(where(key) + ":'" + key.text.substr(1) +
                             "' has no value");
    const SExpr& value = items[k + 1];
    const std::string name = key.text.substr(1);
    if (name == "version") {
      if (value.kind != SExpr::Kind::String)
        return std::unexpected(where(value) + ":version must be a string");
      def.version = value.text;
      have_version = true;
    } else if (name == "name") {
      if (value.kind != SExpr::Kind::String)
        return std::unexpected(where(value) + ":name must be a string");
      def.name = value.text;
      have_name = true;
    } else if (name == "config") {
      auto entries = parse_entries(value, "config");
      if (!entries) return std::unexpected(entries.error());
      def.config = std::move(*entries);
      have_config = true;
    } else if (name == "schedule") {
      auto entries = parse_entries(value, "schedule");
      if (!entries) return std::unexpected(entries.error());
      def.schedule = std::move(*entries);
      have_schedule = true;
    } else if (name == "blocks") {
      auto blocks = parse_blocks(value);
      if (!blocks) return std::unexpected(blocks.error());
      def.blocks = std::move(*blocks);
      have_blocks = true;
    } else {
      return std::unexpected(where(key) + "unknown llm-model key ':" + name +
                             "'");
    }
  }
  if (!have_version) return std::unexpected("the document has no :version");
  if (def.version != "1")
    return std::unexpected("unsupported llm-model version '" + def.version +
                           "' (expected \"1\")");
  if (!have_name) return std::unexpected("the document has no :name");
  if (!have_config) return std::unexpected("the document has no :config");
  if (!have_schedule) return std::unexpected("the document has no :schedule");
  if (!have_blocks) return std::unexpected("the document has no :blocks");
  return def;
}

// --------------------------------------------------------- value checks -----

// The literal form a config name accepts, and the `(meta ...)` / `(tensor-dim
// ...)` / `(inv-sqrt ...)` shapes. Without a model file this checks form only;
// the metadata lookups happen during expansion.
std::expected<void, std::string> check_value(const CfgEntry& e,
                                             CfgKind kind) {
  const SExpr& v = e.value;
  if (v.is_list()) {
    const std::string head = v.items.empty() || v.items[0].kind !=
                                     SExpr::Kind::Symbol
                                 ? std::string()
                                 : v.items[0].text;
    if (head == "meta") {
      if (v.items.size() != 2 && v.items.size() != 3)
        return std::unexpected(where(v) +
                               "(meta) takes a key and an optional default");
      if (v.items[1].kind != SExpr::Kind::String || v.items[1].text.empty())
        return std::unexpected(where(v.items[1]) +
                               "the metadata key must be a string");
      if (v.items.size() == 3) {
        const SExpr& d = v.items[2];
        if (kind == CfgKind::Int && d.kind != SExpr::Kind::Int)
          return std::unexpected(where(d) + "the default must be an integer");
        if (kind == CfgKind::Float && d.kind != SExpr::Kind::Int &&
            d.kind != SExpr::Kind::Float)
          return std::unexpected(where(d) + "the default must be a number");
        if (kind == CfgKind::Bool && d.kind != SExpr::Kind::Bool)
          return std::unexpected(where(d) + "the default must be #t or #f");
      }
      return {};
    }
    if (head == "tensor-dim") {
      if (kind != CfgKind::Int)
        return std::unexpected(where(v) +
                               "(tensor-dim) is only an integer value");
      if (v.items.size() != 3 ||
          v.items[1].kind != SExpr::Kind::String ||
          v.items[2].kind != SExpr::Kind::Int || v.items[2].i < 0)
        return std::unexpected(where(v) +
                               "(tensor-dim) takes a tensor name and an axis");
      return {};
    }
    if (head == "inv-sqrt") {
      if (kind != CfgKind::Float)
        return std::unexpected(where(v) +
                               "(inv-sqrt) is only a float value");
      if (v.items.size() != 2 ||
          v.items[1].kind != SExpr::Kind::Symbol)
        return std::unexpected(where(v) +
                               "(inv-sqrt) takes a config name");
      if (!cfg_name(v.items[1].text))
        return std::unexpected(where(v.items[1]) + "unknown config name '" +
                               v.items[1].text + "'");
      return {};
    }
    if (kind == CfgKind::Indices) {
      // A literal index list: a list of non-negative integers.
      for (const SExpr& x : v.items)
        if (x.kind != SExpr::Kind::Int || x.i < 0)
          return std::unexpected(where(x) + "'" + e.name +
                                 "' expects non-negative integers");
      return {};
    }
    return std::unexpected(where(v) +
                           "unsupported value form (expected meta, "
                           "tensor-dim, inv-sqrt or a literal)");
  }
  if (kind == CfgKind::Indices)
    return std::unexpected(where(v) + "'" + e.name +
                           "' expects an index list or (meta \"key\")");
  switch (kind) {
    case CfgKind::Int:
      if (v.kind != SExpr::Kind::Int)
        return std::unexpected(where(v) + "'" + e.name +
                               "' expects an integer");
      break;
    case CfgKind::Float:
      if (v.kind != SExpr::Kind::Int && v.kind != SExpr::Kind::Float)
        return std::unexpected(where(v) + "'" + e.name +
                               "' expects a number");
      break;
    case CfgKind::Bool:
      if (v.kind != SExpr::Kind::Bool)
        return std::unexpected(where(v) + "'" + e.name +
                               "' expects #t or #f");
      break;
    case CfgKind::Bools:
      if (v.kind != SExpr::Kind::List)
        return std::unexpected(where(v) + "'" + e.name +
                               "' expects a list of #t/#f values");
      for (const SExpr& x : v.items)
        if (x.kind != SExpr::Kind::Bool)
          return std::unexpected(where(x) + "'" + e.name +
                                 "' expects #t or #f values");
      break;
    case CfgKind::Activation:
      if (v.kind != SExpr::Kind::Symbol ||
          (v.text != "silu" && v.text != "gelu-fp16"))
        return std::unexpected(where(v) +
                               "activation must be silu or gelu-fp16");
      break;
    case CfgKind::Gate:
      if (v.kind != SExpr::Kind::Symbol ||
          (v.text != "silu" && v.text != "sigmoid"))
        return std::unexpected(where(v) +
                               "gate must be silu or sigmoid");
      break;
    case CfgKind::Indices:
      return std::unexpected(where(v) + "'" + e.name +
                             "' expects an index list or (meta \"key\")");
  }
  return {};
}

std::expected<void, std::string>
check_schedule_entry(const CfgEntry& e) {
  if (e.name == "interval") return check_value(e, CfgKind::Int);
  if (e.name == "ple-layers") return check_value(e, CfgKind::Indices);
  if (e.name == "recurrent-layers") {
    if (e.value.is_list() && !e.value.items.empty() &&
        e.value.items[0].kind == SExpr::Kind::Symbol &&
        e.value.items[0].text == "meta") {
      if (e.value.items.size() != 2 ||
          e.value.items[1].kind != SExpr::Kind::String)
        return std::unexpected(where(e.value) +
                               "(meta) takes the array's key");
      return {};
    }
    if (!e.value.is_list())
      return std::unexpected(where(e.value) +
                             "'recurrent-layers' expects a list of #t/#f "
                             "values or (meta \"key\")");
    for (const SExpr& x : e.value.items)
      if (x.kind != SExpr::Kind::Bool)
        return std::unexpected(where(x) +
                               "'recurrent-layers' expects #t or #f values");
    return {};
  }
  return std::unexpected(where(e.loc) + "unknown schedule entry '" + e.name +
                         "' (expected interval, recurrent-layers or "
                         "ple-layers)");
}

std::expected<void, std::string> check_shape(const LlmDef& def) {
  std::map<std::string, bool> seen_cfg;
  for (const CfgEntry& e : def.config) {
    const CfgName* n = cfg_name(e.name);
    if (!n)
      return std::unexpected(where(e.loc) + "unknown config name '" + e.name +
                             "'");
    seen_cfg[e.name] = true;
    auto ok = check_value(e, n->kind);
    if (!ok) return std::unexpected(ok.error());
  }
  for (const char* required : {"width", "vocab", "context-length",
                               "block-count"})
    if (!seen_cfg[required])
      return std::unexpected(std::string("the config block must declare ':") +
                             required + "'");
  for (const CfgEntry& e : def.schedule) {
    auto ok = check_schedule_entry(e);
    if (!ok) return std::unexpected(ok.error());
  }
  bool ffn_seen = false;
  for (const BlockForm& b : def.blocks) {
    if (b.kind == "ffn-dense" || b.kind == "ffn-moe") {
      if (ffn_seen)
        return std::unexpected(where(b.loc) +
                               "declare exactly one feed-forward form "
                               "(ffn-dense or ffn-moe)");
      ffn_seen = true;
    }
  }
  if (!ffn_seen)
    return std::unexpected("the blocks declare no feed-forward form "
                           "(ffn-dense or ffn-moe)");
  if (!find_block(def, "head"))
    return std::unexpected("the blocks declare no head form");
  return {};
}

// -------------------------------------------------------- weight mapping ----

struct WeightsMap {
  std::map<std::string, std::string> logical_to_state;
  bool present = false;
};

std::expected<WeightsMap, std::string> parse_weights_map(std::string_view text) {
  WeightsMap map;
  std::map<std::string, bool> logical_seen;
  std::size_t line_no = 1, pos = 0;
  while (pos <= text.size()) {
    const std::size_t eol = text.find('\n', pos);
    const std::size_t end = eol == std::string_view::npos ? text.size() : eol;
    std::string line(text.substr(pos, end - pos));
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::size_t b = 0, e = line.size();
    while (b < e && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
    std::string_view view(line.data() + b, e - b);
    if (!view.empty() && view[0] != '#') {
      const std::size_t tab = view.find('\t');
      if (tab == std::string_view::npos)
        return std::unexpected("weights.map line " + std::to_string(line_no) +
                               ": expected state_dict_name<TAB>logical_name");
      auto trim = [](std::string s) {
        std::size_t x = 0, y = s.size();
        while (x < y && std::isspace(static_cast<unsigned char>(s[x]))) ++x;
        while (y > x && std::isspace(static_cast<unsigned char>(s[y - 1])))
          --y;
        return s.substr(x, y - x);
      };
      const std::string state = trim(std::string(view.substr(0, tab)));
      const std::string logical = trim(std::string(view.substr(tab + 1)));
      if (state.empty() || logical.empty())
        return std::unexpected("weights.map line " + std::to_string(line_no) +
                               ": empty name");
      if (!logical_seen.insert({logical, true}).second)
        return std::unexpected("weights.map line " + std::to_string(line_no) +
                               ": two tensors map to '" + logical + "'");
      if (map.logical_to_state.count(logical))
        return std::unexpected("weights.map line " + std::to_string(line_no) +
                               ": duplicate mapping for '" + logical + "'");
      map.logical_to_state[logical] = state;
      map.present = true;
    }
    if (eol == std::string_view::npos) break;
    pos = eol + 1;
    ++line_no;
  }
  return map;
}

std::string substitute_index(std::string_view s, uint32_t layer) {
  std::string out;
  const std::string needle = "{i}";
  std::size_t pos = 0;
  while (true) {
    const std::size_t at = s.find(needle, pos);
    if (at == std::string_view::npos) {
      out.append(s.substr(pos));
      break;
    }
    out.append(s.substr(pos, at - pos));
    out += std::to_string(layer);
    pos = at + needle.size();
  }
  return out;
}

// ------------------------------------------------------------ evaluation ----

struct EvalCtx {
  const gguf::Reader& r;
  const Gemma4Model& m;
  const WeightsMap& map;
  std::map<std::string, CfgValue> cfg;
};

std::optional<int64_t> meta_int(const gguf::Value& v) {
  switch (v.type) {
    case gguf::ValueType::UInt8:
    case gguf::ValueType::UInt16:
    case gguf::ValueType::UInt32:
    case gguf::ValueType::UInt64:
      if (v.u > static_cast<uint64_t>(INT64_MAX)) return std::nullopt;
      return static_cast<int64_t>(v.u);
    case gguf::ValueType::Int8:
    case gguf::ValueType::Int16:
    case gguf::ValueType::Int32:
    case gguf::ValueType::Int64:
      return v.i;
    default:
      return std::nullopt;
  }
}

std::optional<double> meta_float(const gguf::Value& v) {
  if (v.type == gguf::ValueType::Float32 || v.type == gguf::ValueType::Float64)
    return v.f;
  if (auto i = meta_int(v)) return static_cast<double>(*i);
  return std::nullopt;
}

std::expected<CfgValue, std::string> eval_entry(const CfgEntry& e,
                                                CfgKind kind, EvalCtx& ctx) {
  const SExpr& v = e.value;
  CfgValue out;
  out.kind = kind;
  out.set = true;
  if (!v.is_list()) {
    switch (kind) {
      case CfgKind::Int:
        out.i = v.i;
        break;
      case CfgKind::Float:
        // The C++ config carries these as floats; round through float so the
        // recipe's doubles are the same either way.
        out.f = static_cast<double>(
            static_cast<float>(v.kind == SExpr::Kind::Int
                                   ? static_cast<double>(v.i)
                                   : v.f));
        break;
      case CfgKind::Bool:
        out.b = v.b;
        break;
      case CfgKind::Bools:
        for (const SExpr& x : v.items) out.bools.push_back(x.b);
        break;
      case CfgKind::Activation:
        out.act = v.text == "silu" ? Activation::Silu : Activation::GeluFp16;
        break;
      case CfgKind::Gate:
        out.sym = v.text;
        break;
      case CfgKind::Indices:
        return std::unexpected(where(v) + "'" + e.name +
                               "' expects an index list or (meta \"key\")");
    }
    return out;
  }

  // A schedule's boolean array written out literally: (#t #t #f ...).
  if (kind == CfgKind::Bools &&
      (v.items.empty() || v.items[0].kind != SExpr::Kind::Symbol ||
       v.items[0].text != "meta")) {
    for (const SExpr& x : v.items) out.bools.push_back(x.b);
    return out;
  }
  // An index list written out literally: (1) or (0 3 7).
  if (kind == CfgKind::Indices &&
      (v.items.empty() || v.items[0].kind != SExpr::Kind::Symbol ||
       v.items[0].text != "meta")) {
    for (const SExpr& x : v.items)
      out.indices.push_back(static_cast<uint64_t>(x.i));
    return out;
  }

  const std::string head = v.items[0].text;
  if (head == "meta") {
    const std::string key = v.items[1].text;
    const gguf::Value* mv = ctx.r.find(key);
    if (!mv && v.items.size() == 3) {
      // A declared default fills the absent key.
      CfgEntry d{"", v.items[2], v.items[2].loc};
      return eval_entry(d, kind, ctx);
    }
    if (!mv)
      return std::unexpected(where(v) + "missing metadata key '" + key + "'");
    switch (kind) {
      case CfgKind::Int:
        if (auto x = meta_int(*mv)) out.i = *x;
        else
          return std::unexpected(where(v) + "metadata '" + key +
                                 "' is not an integer");
        break;
      case CfgKind::Float:
        if (auto x = meta_float(*mv))
          out.f = static_cast<double>(static_cast<float>(*x));
        else
          return std::unexpected(where(v) + "metadata '" + key +
                                 "' is not a number");
        break;
      case CfgKind::Bool:
        if (mv->type == gguf::ValueType::Bool) out.b = mv->b;
        else
          return std::unexpected(where(v) + "metadata '" + key +
                                 "' is not a boolean");
        break;
      case CfgKind::Bools:
        // GGUF stores the flag arrays either as booleans or as integers; both
        // mean the same thing (nonzero is true).
        if (mv->type != gguf::ValueType::Array)
          return std::unexpected(where(v) + "metadata '" + key +
                                 "' is not an array");
        for (const gguf::Value& x : mv->elems) {
          if (x.type == gguf::ValueType::Bool) out.bools.push_back(x.b);
          else if (auto n = meta_int(x)) out.bools.push_back(*n != 0);
          else
            return std::unexpected(where(v) + "metadata '" + key +
                                   "' is not a flag array");
        }
        break;
      case CfgKind::Activation:
        return std::unexpected(where(v) +
                               "activation cannot be read from metadata");
      case CfgKind::Gate:
        return std::unexpected(where(v) +
                               "gate cannot be read from metadata");
      case CfgKind::Indices:
        if (mv->type != gguf::ValueType::Array)
          return std::unexpected(where(v) + "metadata '" + key +
                                 "' is not an array");
        for (const gguf::Value& x : mv->elems) {
          if (auto n = meta_int(x); n && *n >= 0)
            out.indices.push_back(static_cast<uint64_t>(*n));
          else
            return std::unexpected(where(v) + "metadata '" + key +
                                   "' is not an integer array");
        }
        break;
    }
    return out;
  }
  if (head == "tensor-dim") {
    const std::string name = v.items[1].text;
    const int64_t axis = v.items[2].i;
    const gguf::TensorInfo* t = ctx.r.tensor(name);
    if (!t)
      return std::unexpected(where(v) + "missing tensor '" + name + "'");
    if (axis < 0 || static_cast<std::size_t>(axis) >= t->dims.size())
      return std::unexpected(where(v) + "tensor '" + name + "' has no axis " +
                             std::to_string(axis));
    if (t->dims[static_cast<std::size_t>(axis)] >
        static_cast<uint64_t>(INT64_MAX))
      return std::unexpected(where(v) + "tensor dimension overflows");
    out.i = static_cast<int64_t>(t->dims[static_cast<std::size_t>(axis)]);
    return out;
  }
  if (head == "inv-sqrt") {
    const std::string ref = v.items[1].text;
    auto it = ctx.cfg.find(ref);
    if (it == ctx.cfg.end())
      return std::unexpected(where(v) + "'" + ref +
                             "' must be declared before it is used");
    double x = it->second.kind == CfgKind::Int ? static_cast<double>(it->second.i)
                                               : it->second.f;
    if (!(x > 0.0))
      return std::unexpected(where(v) + "'" + ref + "' must be positive");
    // The C++ recipe computes the attention temperature in float; do the same
    // so the emitted attribute is bit-identical.
    out.f = static_cast<double>(1.0f / std::sqrt(static_cast<float>(x)));
    return out;
  }
  return std::unexpected(where(v) + "unsupported value form");
}

int64_t cfg_int(const EvalCtx& ctx, const char* name) {
  auto it = ctx.cfg.find(name);
  return it == ctx.cfg.end() ? 0 : it->second.i;
}
double cfg_float(const EvalCtx& ctx, const char* name) {
  auto it = ctx.cfg.find(name);
  return it == ctx.cfg.end() ? 0.0 : it->second.f;
}
bool cfg_bool(const EvalCtx& ctx, const char* name) {
  auto it = ctx.cfg.find(name);
  return it == ctx.cfg.end() ? false : it->second.b;
}
const std::vector<uint64_t>* cfg_indices(const EvalCtx& ctx,
                                         const char* name) {
  auto it = ctx.cfg.find(name);
  return it == ctx.cfg.end() ? nullptr : &it->second.indices;
}

// ------------------------------------------------------------- expansion ----

struct BuildCtx {
  const gguf::Reader& r;
  const Gemma4Model& m;
  const WeightsMap& map;
  std::string err;
};

std::string resolve_state(const WeightsMap& map, const std::string& logical,
                          uint32_t layer) {
  std::string state = logical;
  auto it = map.logical_to_state.find(logical);
  if (it != map.logical_to_state.end()) state = it->second;
  return substitute_index(state, layer);
}

bool check_tensor(BuildCtx& ctx, const std::string& logical, uint32_t layer) {
  if (!ctx.map.present) return true;  // no map: names are only documentation
  const std::string state = resolve_state(ctx.map, logical, layer);
  if (ctx.r.tensor(state) == nullptr) {
    ctx.err = "layer " + std::to_string(layer) + ": '" + logical +
              "' resolves to missing tensor '" + state + "'";
    return false;
  }
  return true;
}

bool check_f32(BuildCtx& ctx, const std::string& logical, WeightSlot slot,
               uint32_t layer, uint64_t n) {
  if (!check_tensor(ctx, logical, layer)) return false;
  const auto span = weight_f32(ctx.m.weights, {slot, layer, 0});
  if (span.empty()) {
    ctx.err = "layer " + std::to_string(layer) + ": f32 slot '" + logical +
              "' is not bound";
    return false;
  }
  if (span.size() != n) {
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' has " + std::to_string(span.size()) + " values, expected " +
              std::to_string(n);
    return false;
  }
  return true;
}

bool check_bf16(BuildCtx& ctx, const std::string& logical, WeightSlot slot,
                uint32_t layer, uint64_t n) {
  if (!check_tensor(ctx, logical, layer)) return false;
  const auto span = weight_bf16(ctx.m.weights, {slot, layer, 0});
  if (span.empty()) {
    ctx.err = "layer " + std::to_string(layer) + ": bf16 slot '" + logical +
              "' is not bound";
    return false;
  }
  if (span.size() != n) {
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' has " + std::to_string(span.size()) + " bf16 values, expected " +
              std::to_string(n);
    return false;
  }
  return true;
}

bool dims_are(const quant::QuantizedTensor& q, uint64_t in, uint64_t out) {
  const auto& d = q.dims();
  return d.size() == 2 && d[0] == in && d[1] == out;
}

bool quant_projection(BuildCtx& ctx, const std::string& logical,
                      WeightSlot slot, uint32_t layer, uint32_t in,
                      uint32_t out, Projection* p) {
  if (!check_tensor(ctx, logical, layer)) return false;
  const quant::QuantizedTensor& q =
      weight_quant(ctx.m.weights, {slot, layer, 0});
  if (q.numel() == 0) {
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' is not bound";
    return false;
  }
  if (!dims_are(q, in, out)) {
    const auto& d = q.dims();
    std::string got = "[";
    for (std::size_t k = 0; k < d.size(); ++k) {
      if (k) got += ", ";
      got += std::to_string(d[k]);
    }
    got += "]";
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' has dims " + got + ", expected [" + std::to_string(in) +
              ", " + std::to_string(out) + "]";
    return false;
  }
  *p = Projection{slot, WeightSlot::None, q.type(), in, out};
  return true;
}

// A GDN projection is stored either quantized or f32; the recipe records which.
bool gdn_projection(BuildCtx& ctx, const std::string& logical, WeightSlot slot,
                    uint32_t layer, uint32_t in, uint32_t out,
                    Projection* p) {
  if (!check_tensor(ctx, logical, layer)) return false;
  const quant::QuantizedTensor& q =
      weight_quant(ctx.m.weights, {slot, layer, 0});
  const auto f = weight_f32(ctx.m.weights, {slot, layer, 0});
  if (q.numel() == 0 && f.empty()) {
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' is not bound";
    return false;
  }
  if (q.numel() != 0 && !f.empty()) {
    ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
              "' is bound twice (quantized and f32)";
    return false;
  }
  if (q.numel() != 0) {
    if (!dims_are(q, in, out)) {
      ctx.err = "layer " + std::to_string(layer) + ": slot '" + logical +
                "' has unexpected dims";
      return false;
    }
  } else if (f.size() != uint64_t(in) * out) {
    ctx.err = "layer " + std::to_string(layer) + ": f32 slot '" + logical +
              "' has " + std::to_string(f.size()) + " values, expected " +
              std::to_string(uint64_t(in) * out);
    return false;
  }
  *p = Projection{slot, WeightSlot::None, q.type(), in, out};
  p->f32 = !f.empty();
  return true;
}

std::expected<Recipe, std::string> expand(const LlmDef& def,
                                          const WeightsMap& map,
                                          const gguf::Reader& r,
                                          const Gemma4Model& m) {
  BuildCtx ctx{r, m, map, {}};

  EvalCtx ev{r, m, map, {}};
  for (const CfgEntry& e : def.config) {
    const CfgName* n = cfg_name(e.name);
    auto v = eval_entry(e, n->kind, ev);
    if (!v) return std::unexpected(v.error());
    ev.cfg[e.name] = *v;
  }

  const int64_t width = cfg_int(ev, "width");
  const int64_t vocab = cfg_int(ev, "vocab");
  const int64_t context = cfg_int(ev, "context-length");
  const int64_t blocksn = cfg_int(ev, "block-count");
  if (width <= 0 || vocab <= 0 || context <= 0 || blocksn <= 0)
    return std::unexpected("width, vocab, context-length and block-count "
                           "must be positive");
  if (blocksn > INT32_MAX)
    return std::unexpected("block-count is too large");
  const uint32_t block_count = static_cast<uint32_t>(blocksn);
  const uint32_t d = static_cast<uint32_t>(width);
  if (m.weights.blocks.size() != block_count)
    return std::unexpected("block-count " + std::to_string(block_count) +
                           " does not match the file's " +
                           std::to_string(m.weights.blocks.size()) +
                           " loaded blocks");

  // The layer-type schedule: an explicit array wins; otherwise every layer
  // whose 1-based index is not a multiple of `interval` is a recurrent (gated
  // DeltaNet) layer; without either, every layer attends.
  std::vector<bool> recurrent(block_count, false);
  bool have_recurrent = false;
  int64_t interval = 0;
  for (const CfgEntry& e : def.schedule) {
    if (e.name == "interval") {
      auto v = eval_entry(e, CfgKind::Int, ev);
      if (!v) return std::unexpected(v.error());
      interval = v->i;
    } else if (e.name == "recurrent-layers") {
      auto v = eval_entry(e, CfgKind::Bools, ev);
      if (!v) return std::unexpected(v.error());
      if (v->bools.size() < block_count)
        return std::unexpected("recurrent-layers has " +
                               std::to_string(v->bools.size()) +
                               " entries for " + std::to_string(block_count) +
                               " blocks");
      for (uint32_t l = 0; l < block_count; ++l)
        recurrent[l] = v->bools[l];
      have_recurrent = true;
    }
  }
  if (!have_recurrent && interval > 0)
    for (uint32_t l = 0; l < block_count; ++l)
      recurrent[l] = (l + 1) % static_cast<uint32_t>(interval) != 0;

  // The PLE schedule: which blocks run the per-layer token embedding.
  std::vector<bool> ple_flags(block_count, false);
  for (const CfgEntry& e : def.schedule) {
    if (e.name != "ple-layers") continue;
    auto v = eval_entry(e, CfgKind::Indices, ev);
    if (!v) return std::unexpected(v.error());
    for (uint64_t il : v->indices) {
      if (il >= block_count)
        return std::unexpected("ple-layers names out-of-range block " +
                               std::to_string(il));
      ple_flags[il] = true;
    }
  }
  {
    uint32_t ple_count = 0;
    for (uint32_t l = 0; l < block_count; ++l)
      if (ple_flags[l]) {
        ++ple_count;
        if (!recurrent[l])
          return std::unexpected("the PLE layer must be a recurrent layer");
      }
    if (ple_count > 1)
      return std::unexpected("the schedule names more than one PLE layer");
  }

  bool any_recurrent = false, any_attention = false;
  for (bool b : recurrent) (b ? any_recurrent : any_attention) = true;

  const BlockForm* gdn_form = find_block(def, "gdn");
  const BlockForm* at_form = find_block(def, "attention");
  const BlockForm* moe_form = find_block(def, "ffn-moe");
  const BlockForm* dense_form = find_block(def, "ffn-dense");
  const BlockForm* hc_form = find_block(def, "hc");
  const BlockForm* ple_form = find_block(def, "ple");
  const BlockForm* head_form = find_block(def, "head");
  const BlockForm* mtp_form = find_block(def, "mtp");
  if (any_recurrent && !gdn_form)
    return std::unexpected("the schedule has recurrent layers but there is no "
                           "gdn block");
  if (any_attention && !at_form)
    return std::unexpected("the schedule has attention layers but there is no "
                           "attention block");

  const int64_t shared_kv = cfg_int(ev, "shared-kv-layers");
  if (shared_kv < 0 || shared_kv >= blocksn)
    return std::unexpected("shared-kv-layers must be in [0, block-count)");
  const uint32_t caches = block_count - static_cast<uint32_t>(shared_kv);

  Recipe recipe;
  recipe.width = d;
  recipe.vocab = static_cast<uint64_t>(vocab);
  recipe.context_length = static_cast<uint64_t>(context);
  recipe.scale_embedding = cfg_bool(ev, "scale-embedding");
  const int64_t per_layer = cfg_int(ev, "per-layer-input");
  if (per_layer > 0)
    recipe.per_layer_input = PerLayerInput{static_cast<uint32_t>(per_layer)};
  recipe.caches = caches;

  // Hyper-connections (Qwen4): hc-mult parallel residual streams mixed through
  // a low-rank gate of rank hc-low-rank.
  const uint32_t hc_mult = static_cast<uint32_t>(cfg_int(ev, "hc-mult"));
  const uint32_t hc_rank = static_cast<uint32_t>(cfg_int(ev, "hc-low-rank"));
  if (hc_form && (hc_mult < 2 || hc_rank == 0))
    return std::unexpected("the hc block needs hc-mult >= 2 and hc-low-rank");
  if (!hc_form && (hc_mult != 0 || hc_rank != 0))
    return std::unexpected("hc-mult/hc-low-rank given without an hc block");
  recipe.hyper_streams = hc_form ? hc_mult : 0;
  const uint64_t hc_dim = uint64_t(hc_mult) * d;

  // Per-layer token embedding (Qwen4 PLE): the shared geometry plus the hashed
  // table view (model-level slot PleTable, never uploaded whole).
  bool any_ple = false;
  for (bool b : ple_flags) if (b) any_ple = true;
  if (any_ple) {
    if (!ple_form)
      return std::unexpected("the schedule has PLE layers but there is no ple "
                             "block");
    if (!hc_form)
      return std::unexpected("the ple block needs the hc block's residual "
                             "streams");
    PleSpec p;
    p.head_dim = static_cast<uint32_t>(cfg_int(ev, "ple-head-dim"));
    p.ngram_size = static_cast<uint32_t>(cfg_int(ev, "ple-ngram"));
    p.heads_per_ngram = static_cast<uint32_t>(cfg_int(ev, "ple-heads-per-ngram"));
    p.conv_kernel = static_cast<uint32_t>(cfg_int(ev, "ple-conv-kernel"));
    if (p.head_dim == 0 || p.ngram_size < 2 || p.heads_per_ngram == 0 ||
        p.conv_kernel == 0)
      return std::unexpected("the ple block needs ple-head-dim, ple-ngram >= 2, "
                             "ple-heads-per-ngram and ple-conv-kernel");
    p.eos_token_id = static_cast<uint64_t>(cfg_int(ev, "ple-eos-token"));
    const auto* mult = cfg_indices(ev, "ple-layer-multipliers");
    const auto* offs = cfg_indices(ev, "ple-head-offsets");
    const auto* vocs = cfg_indices(ev, "ple-head-vocab-sizes");
    const uint32_t n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    if (!mult || !offs || !vocs ||
        mult->size() < p.ngram_size || offs->size() < n_heads ||
        vocs->size() < n_heads)
      return std::unexpected("the ple block needs ple-layer-multipliers, "
                             "ple-head-offsets and ple-head-vocab-sizes of "
                             "matching lengths");
    p.layer_multipliers.assign(mult->begin(), mult->begin() + p.ngram_size);
    p.head_offsets.assign(offs->begin(), offs->begin() + n_heads);
    p.head_vocab_sizes.assign(vocs->begin(), vocs->begin() + n_heads);
    if (!check_tensor(ctx, ple_form->slots.at("table"), 0))
      return std::unexpected(ctx.err);
    const quant::QuantizedTensor& tab =
        weight_quant(m.weights, {WeightSlot::PleTable, 0, 0});
    if (tab.numel() == 0)
      return std::unexpected("the ple table slot is not bound");
    uint64_t rows_needed = 0;
    for (uint32_t h = 0; h < n_heads; ++h)
      rows_needed = std::max(rows_needed,
                             p.head_offsets[h] + p.head_vocab_sizes[h]);
    const auto& td = tab.dims();
    if (td.size() != 2 || td[0] != p.head_dim || td[1] < rows_needed)
      return std::unexpected("the ple table does not cover the head ranges");
    recipe.ple = p;
  }

  // Attention geometry and flags shared by every attention layer.
  const uint32_t heads_q = static_cast<uint32_t>(cfg_int(ev, "heads-q"));
  const uint32_t heads_kv = static_cast<uint32_t>(cfg_int(ev, "heads-kv"));
  const uint32_t head_dim = static_cast<uint32_t>(cfg_int(ev, "head-dim"));
  const uint64_t window = static_cast<uint64_t>(cfg_int(ev, "window"));
  const uint32_t rotary_dims = static_cast<uint32_t>(cfg_int(ev, "rotary-dims"));
  const bool qk_norm = cfg_bool(ev, "qk-norm");
  const bool v_norm = cfg_bool(ev, "v-norm");
  const bool output_gate = cfg_bool(ev, "output-gate");
  const bool post_mixer_norm = cfg_bool(ev, "post-mixer-norm");
  const bool post_ffn_norm = cfg_bool(ev, "post-ffn-norm");
  const double score_scale = cfg_float(ev, "score-scale");
  auto act_it = ev.cfg.find("activation");
  const Activation activation = act_it == ev.cfg.end() ? Activation::Silu
                                                       : act_it->second.act;

  if (any_attention && (heads_q == 0 || heads_kv == 0 || head_dim == 0))
    return std::unexpected("the attention block needs heads-q, heads-kv and "
                           "head-dim");
  if (any_attention && heads_q % heads_kv != 0)
    return std::unexpected("heads-q must be a multiple of heads-kv");
  const uint32_t q_width = heads_q * head_dim;
  const uint32_t kv_width = heads_kv * head_dim;

  // Gated DeltaNet geometry.
  const uint32_t gdn_hk = static_cast<uint32_t>(cfg_int(ev, "gdn-heads-k"));
  const uint32_t gdn_hv = static_cast<uint32_t>(cfg_int(ev, "gdn-heads-v"));
  const uint32_t gdn_dim = static_cast<uint32_t>(cfg_int(ev, "gdn-head-dim"));
  const uint32_t gdn_conv = static_cast<uint32_t>(cfg_int(ev, "gdn-conv-kernel"));
  if (any_recurrent &&
      (gdn_hk == 0 || gdn_hv == 0 || gdn_dim == 0 || gdn_conv == 0))
    return std::unexpected("the gdn block needs gdn-heads-k, gdn-heads-v, "
                           "gdn-head-dim and gdn-conv-kernel");
  const uint32_t key_dim = gdn_hk * gdn_dim;
  const uint32_t value_dim = gdn_hv * gdn_dim;

  // Feed-forward geometry.
  const uint32_t experts = static_cast<uint32_t>(cfg_int(ev, "experts"));
  const uint32_t experts_used =
      static_cast<uint32_t>(cfg_int(ev, "experts-used"));
  const uint32_t expert_ff = static_cast<uint32_t>(cfg_int(ev, "expert-ff"));
  const uint32_t shared_ff =
      static_cast<uint32_t>(cfg_int(ev, "shared-expert-ff"));
  const uint32_t ff = static_cast<uint32_t>(cfg_int(ev, "feed-forward-length"));
  const double expert_scale = cfg_float(ev, "expert-weight-scale");
  if (moe_form) {
    if (experts == 0 || experts_used == 0 || expert_ff == 0)
      return std::unexpected("the ffn-moe block needs experts, experts-used "
                             "and expert-ff");
    if (experts_used > experts)
      return std::unexpected("experts-used exceeds experts");
  } else if (ff == 0) {
    return std::unexpected("the ffn-dense block needs feed-forward-length");
  }

  // The weights a block names must exist in the file (the map resolves the
  // definition name to its GGUF tensor) — checked per selected block form.
  auto check_form = [&](const BlockForm& form, uint32_t layer) -> bool {
    for (const auto& [key, logical] : form.slots)
      if (!check_tensor(ctx, logical, layer)) return false;
    return true;
  };

  auto build_hc = [&](const BlockForm& form, const std::string& pfx,
                      WeightSlot norm_slot, WeightSlot down_slot,
                      WeightSlot inject_slot, WeightSlot up_slot,
                      uint32_t layer, uint32_t streams, bool has_inject,
                      HyperMixer& hm) -> bool {
    hm.streams = streams;
    hm.has_inject = has_inject;
    hm.norm = norm_slot;
    if (!check_f32(ctx, form.slots.at(pfx + "-norm"), norm_slot, layer,
                   uint64_t(streams) * d))
      return false;
    if (!quant_projection(ctx, form.slots.at(pfx + "-down"), down_slot, layer,
                          streams * d, hc_rank, &hm.down))
      return false;
    if (has_inject &&
        !quant_projection(ctx, form.slots.at(pfx + "-inject"), inject_slot,
                          layer, streams * d, streams, &hm.inject))
      return false;
    if (!quant_projection(ctx, form.slots.at(pfx + "-up"), up_slot, layer,
                          hc_rank, streams * d, &hm.up))
      return false;
    return true;
  };

  uint32_t next_state = 0;
  uint32_t qsa_pool = 0;
  // One block, built from the shared forms. The trunk blocks are layers
  // 0..block_count-1; the MTP tower's block sits at layer == block_count and
  // reads its weights from the MTP block record.
  auto build_block = [&](uint32_t l, bool is_mtp)
      -> std::expected<Block, std::string> {
    Block block;
    const BlockWeights& bw =
        is_mtp ? m.weights.mtp_block : m.weights.blocks[l];

    // State slots are numbered in the order the graph runs: the PLE block of
    // the layer precedes its mixer, so its state precedes the mixer's.
    if (!is_mtp && ple_flags[l]) recipe.ple->state = next_state++;

    if (!is_mtp && recurrent[l]) {
      if (!check_form(*gdn_form, l)) return std::unexpected(ctx.err);
      GatedDeltaNet g;
      g.heads_k = gdn_hk;
      g.heads_v = gdn_hv;
      g.head_dim = gdn_dim;
      g.conv_kernel = gdn_conv;
      const auto& s = gdn_form->slots;
      if (!gdn_projection(ctx, s.at("qkv"), WeightSlot::GdnQkv, l, d,
                          2 * key_dim + value_dim, &g.qkv) ||
          !gdn_projection(ctx, s.at("gate"), WeightSlot::GdnGate, l, d,
                          value_dim, &g.gate) ||
          !gdn_projection(ctx, s.at("beta"), WeightSlot::GdnBeta, l, d,
                          gdn_hv, &g.beta) ||
          !gdn_projection(ctx, s.at("alpha"), WeightSlot::GdnAlpha, l, d,
                          gdn_hv, &g.alpha) ||
          !gdn_projection(ctx, s.at("out"), WeightSlot::GdnOut, l, value_dim, d,
                          &g.out))
        return std::unexpected(ctx.err);
      g.state = next_state++;
      {
        auto git = ev.cfg.find("gdn-output-gate");
        g.output_gate_sigmoid = git != ev.cfg.end() && git->second.sym == "sigmoid";
      }
      block.mixer = g;

      // The scan's f32 side inputs, read by the emitter from their slots. With
      // hyper-connections the block has no plain pre-mixer norm.
      if (s.count("norm")
              ? !check_f32(ctx, s.at("norm"), WeightSlot::AttnNorm, l, d)
              : !hc_form) {
        if (!s.count("norm"))
          ctx.err = "layer " + std::to_string(l) +
                    ": the gdn block needs :norm (or an hc block)";
        return std::unexpected(ctx.err);
      }
      if (!check_f32(ctx, s.at("conv"), WeightSlot::GdnConv, l,
                     uint64_t(gdn_conv) * (2 * key_dim + value_dim)) ||
          !check_f32(ctx, s.at("dt"), WeightSlot::GdnDt, l, gdn_hv) ||
          !check_f32(ctx, s.at("decay"), WeightSlot::GdnA, l, gdn_hv) ||
          !check_f32(ctx, s.at("state-norm"), WeightSlot::GdnNorm, l, gdn_dim))
        return std::unexpected(ctx.err);
    } else {
      if (!check_form(*at_form, l)) return std::unexpected(ctx.err);
      SelfAttention a;
      a.heads_q = heads_q;
      a.heads_kv = heads_kv;
      a.head_dim = head_dim;
      a.window = window;
      if (!quant_projection(ctx, at_form->slots.at("q"), WeightSlot::AttnQ, l,
                            d, output_gate ? 2 * q_width : q_width, &a.q) ||
          !quant_projection(ctx, at_form->slots.at("k"), WeightSlot::AttnK, l,
                            d, kv_width, &a.k) ||
          !quant_projection(ctx, at_form->slots.at("v"), WeightSlot::AttnV, l,
                            d, kv_width, &a.v) ||
          !quant_projection(ctx, at_form->slots.at("out"),
                            WeightSlot::AttnOutput, l, q_width, d, &a.out))
        return std::unexpected(ctx.err);
      // A model with attention biases names them per projection; each is an
      // f32 vector as wide as its projection's output.
      if (at_form->slots.count("q-bias")) {
        if (!check_f32(ctx, at_form->slots.at("q-bias"), WeightSlot::AttnQBias,
                       l, output_gate ? 2 * q_width : q_width))
          return std::unexpected(ctx.err);
        a.q.bias = WeightSlot::AttnQBias;
      }
      if (at_form->slots.count("k-bias")) {
        if (!check_f32(ctx, at_form->slots.at("k-bias"), WeightSlot::AttnKBias,
                       l, kv_width))
          return std::unexpected(ctx.err);
        a.k.bias = WeightSlot::AttnKBias;
      }
      if (at_form->slots.count("v-bias")) {
        if (!check_f32(ctx, at_form->slots.at("v-bias"), WeightSlot::AttnVBias,
                       l, kv_width))
          return std::unexpected(ctx.err);
        a.v.bias = WeightSlot::AttnVBias;
      }
      a.qk_norm = qk_norm;
      a.v_norm = v_norm;
      a.output_gate = output_gate;
      a.rotary_dims = rotary_dims;
      a.scale = score_scale * static_cast<double>(m.weights.rope_attn_scale);
      // The MTP tower owns the cache one past the trunk's (reserved by
      // n_layer_kv); trunk layers past the owning ones share the last.
      a.cache = is_mtp ? caches : (l < caches ? l : caches - 1);
      a.owns_cache = is_mtp || l < caches;
      // QSA indexer: all four weights together, or none.
      if (at_form->slots.count("indexer-q")) {
        if (!at_form->slots.count("indexer-k") ||
            !at_form->slots.count("indexer-q-norm") ||
            !at_form->slots.count("indexer-k-norm"))
          return std::unexpected("layer " + std::to_string(l) +
                                 ": indexer-q needs indexer-k, indexer-q-norm "
                                 "and indexer-k-norm");
        QsaIndexer ix;
        ix.heads = static_cast<uint32_t>(cfg_int(ev, "indexer-heads"));
        ix.key_length = static_cast<uint32_t>(cfg_int(ev, "indexer-key-length"));
        ix.top_k = static_cast<uint32_t>(cfg_int(ev, "indexer-top-k"));
        ix.pool = static_cast<uint32_t>(cfg_int(ev, "indexer-pool"));
        ix.rotary_dims =
            static_cast<uint32_t>(cfg_int(ev, "indexer-rotary-dims"));
        if (ix.heads == 0 || ix.key_length == 0 || ix.top_k == 0 ||
            ix.pool < 2 || ix.top_k % ix.pool != 0)
          return std::unexpected("the indexer needs indexer-heads, "
                                 "indexer-key-length, indexer-top-k and "
                                 "indexer-pool >= 2 dividing indexer-top-k");
        if (ix.rotary_dims == 0 || ix.rotary_dims > ix.key_length ||
            ix.rotary_dims % 2 != 0)
          return std::unexpected("indexer-rotary-dims must be an even value "
                                 "in [2, indexer-key-length]");
        if (qsa_pool == 0)
          qsa_pool = ix.pool;
        else if (qsa_pool != ix.pool)
          return std::unexpected("every QSA indexer layer must share one "
                                 "compress ratio");
        ix.state = next_state++;
        const auto& s = at_form->slots;
        if (!check_bf16(ctx, s.at("indexer-q"), WeightSlot::IndexerQProj, l,
                        uint64_t(d) * ix.key_width()) ||
            !check_bf16(ctx, s.at("indexer-k"), WeightSlot::IndexerKProj, l,
                        uint64_t(d) * ix.key_length) ||
            !check_f32(ctx, s.at("indexer-q-norm"), WeightSlot::IndexerQNorm, l,
                       ix.key_length) ||
            !check_f32(ctx, s.at("indexer-k-norm"), WeightSlot::IndexerKNorm, l,
                       ix.key_length))
          return std::unexpected(ctx.err);
        a.indexer = ix;
      } else if (at_form->slots.count("indexer-k") ||
                 at_form->slots.count("indexer-q-norm") ||
                 at_form->slots.count("indexer-k-norm")) {
        return std::unexpected("layer " + std::to_string(l) +
                               ": the indexer weights must be given together");
      }
      block.mixer = a;
      block.post_mixer_norm = post_mixer_norm;

      if (at_form->slots.count("norm")
              ? !check_f32(ctx, at_form->slots.at("norm"), WeightSlot::AttnNorm,
                           l, d)
              : !hc_form) {
        if (!at_form->slots.count("norm"))
          ctx.err = "layer " + std::to_string(l) +
                    ": the attention block needs :norm (or an hc block)";
        return std::unexpected(ctx.err);
      }
      if (qk_norm) {
        if (!at_form->slots.count("q-norm") ||
            !at_form->slots.count("k-norm"))
          return std::unexpected("layer " + std::to_string(l) +
                                 ": qk-norm needs :q-norm and :k-norm");
        if (!check_f32(ctx, at_form->slots.at("q-norm"),
                       WeightSlot::AttnQNorm, l, head_dim) ||
            !check_f32(ctx, at_form->slots.at("k-norm"),
                       WeightSlot::AttnKNorm, l, head_dim))
          return std::unexpected(ctx.err);
      }
    }

    if (moe_form) {
      if (!check_form(*moe_form, l)) return std::unexpected(ctx.err);
      const auto& s = moe_form->slots;
      MoeFfn moe;
      if (!check_tensor(ctx, s.at("router"), l))
        return std::unexpected(ctx.err);
      // The router's type is whatever the bound quantized view carries (an
      // f32 router leaves it default); the emitter resolves the f32 form by
      // slot, exactly as the C++ recipe does.
      moe.router = Projection{WeightSlot::ExpertRouter, WeightSlot::None,
                              bw.expert_router.type(), d, experts};
      if (!bw.expert_router_f32.empty() && bw.expert_router.numel() == 0) {
        if (bw.expert_router_f32.size() != uint64_t(d) * experts) {
          ctx.err = "layer " + std::to_string(l) +
                    ": f32 expert router has the wrong size";
          return std::unexpected(ctx.err);
        }
      } else if (bw.expert_router.numel() == 0) {
        ctx.err = "layer " + std::to_string(l) + ": expert router is not bound";
        return std::unexpected(ctx.err);
      } else if (!dims_are(bw.expert_router, d, experts)) {
        ctx.err = "layer " + std::to_string(l) +
                  ": expert router has unexpected dims";
        return std::unexpected(ctx.err);
      }
      moe.experts = experts;
      moe.used = experts_used;
      const quant::QuantType et =
          bw.expert_gate.empty() ? quant::QuantType{}
                                 : bw.expert_gate[0].type();
      moe.routed.gate = {WeightSlot::ExpertGate, WeightSlot::None, et, d,
                         expert_ff};
      moe.routed.up = {WeightSlot::ExpertUp, WeightSlot::None, et, d,
                       expert_ff};
      moe.routed.down = {WeightSlot::ExpertDown, WeightSlot::None, et,
                         expert_ff, d};
      if (bw.expert_gate.size() != experts ||
          bw.expert_up.size() != experts ||
          bw.expert_down.size() != experts) {
        ctx.err = "layer " + std::to_string(l) + ": expected " +
                  std::to_string(experts) + " expert views, found " +
                  std::to_string(bw.expert_gate.size()) + "/" +
                  std::to_string(bw.expert_up.size()) + "/" +
                  std::to_string(bw.expert_down.size());
        return std::unexpected(ctx.err);
      }
      if (!dims_are(bw.expert_gate[0], d, expert_ff) ||
          !dims_are(bw.expert_up[0], d, expert_ff) ||
          !dims_are(bw.expert_down[0], expert_ff, d)) {
        ctx.err = "layer " + std::to_string(l) +
                  ": routed expert dims do not match the config";
        return std::unexpected(ctx.err);
      }
      moe.weight_scale = expert_scale;
      moe.activation = activation;
      if (shared_ff > 0) {
        if (!s.count("shared-gate") || !s.count("shared-up") ||
            !s.count("shared-down") || !s.count("shared-gate-in"))
          return std::unexpected(
              "shared-expert-ff > 0 needs the shared-expert weights");
        Expert shared;
        if (!quant_projection(ctx, s.at("shared-gate"), WeightSlot::SharedGate,
                              l, d, shared_ff, &shared.gate) ||
            !quant_projection(ctx, s.at("shared-up"), WeightSlot::SharedUp, l,
                              d, shared_ff, &shared.up) ||
            !quant_projection(ctx, s.at("shared-down"),
                              WeightSlot::SharedDown, l, shared_ff, d,
                              &shared.down))
          return std::unexpected(ctx.err);
        moe.shared = shared;
        moe.shared_gate = WeightSlot::SharedGateIn;
        if (!check_f32(ctx, s.at("shared-gate-in"), WeightSlot::SharedGateIn, l,
                       d))
          return std::unexpected(ctx.err);
      }
      if (s.count("norm")
              ? !check_f32(ctx, s.at("norm"), WeightSlot::FfnNorm, l, d)
              : !hc_form) {
        if (!s.count("norm"))
          ctx.err = "layer " + std::to_string(l) +
                    ": the ffn-moe block needs :norm (or an hc block)";
        return std::unexpected(ctx.err);
      }
      block.ffn = moe;
    } else {
      if (!check_form(*dense_form, l)) return std::unexpected(ctx.err);
      const auto& s = dense_form->slots;
      GatedFfn dense;
      if (!quant_projection(ctx, s.at("gate"), WeightSlot::FfnGate, l, d, ff,
                            &dense.gate) ||
          !quant_projection(ctx, s.at("up"), WeightSlot::FfnUp, l, d, ff,
                            &dense.up) ||
          !quant_projection(ctx, s.at("down"), WeightSlot::FfnDown, l, ff, d,
                            &dense.down))
        return std::unexpected(ctx.err);
      dense.activation = activation;
      block.ffn = dense;
      if (s.count("norm")
              ? !check_f32(ctx, s.at("norm"), WeightSlot::FfnNorm, l, d)
              : !hc_form) {
        if (!s.count("norm"))
          ctx.err = "layer " + std::to_string(l) +
                    ": the ffn-dense block needs :norm (or an hc block)";
        return std::unexpected(ctx.err);
      }
    }

    // Hyper-connections and PLE apply to every block the forms name.
    if (hc_form) {
      HyperMixer hm, hf;
      if (!build_hc(*hc_form, "attn", WeightSlot::HcAttnNorm,
                    WeightSlot::HcAttnDown, WeightSlot::HcAttnInject,
                    WeightSlot::HcAttnUp, l, hc_mult, true, hm) ||
          !build_hc(*hc_form, "ffn", WeightSlot::HcFfnNorm,
                    WeightSlot::HcFfnDown, WeightSlot::HcFfnInject,
                    WeightSlot::HcFfnUp, l, hc_mult, true, hf))
        return std::unexpected(ctx.err);
      block.hc_mixer = hm;
      block.hc_ffn = hf;
    }
    if (!is_mtp && ple_flags[l]) {
      if (!check_form(*ple_form, l)) return std::unexpected(ctx.err);
      const auto& s = ple_form->slots;
      if (!check_bf16(ctx, s.at("key"), WeightSlot::PleKey, l,
                      uint64_t(d) * hc_dim) ||
          !check_bf16(ctx, s.at("value"), WeightSlot::PleValue, l,
                      uint64_t(d) * d) ||
          !check_f32(ctx, s.at("norm-key"), WeightSlot::PleNormKey, l, hc_dim) ||
          !check_f32(ctx, s.at("norm-query"), WeightSlot::PleNormQuery, l,
                     hc_dim) ||
          !check_f32(ctx, s.at("norm-conv"), WeightSlot::PleNormConv, l,
                     hc_dim) ||
          !check_f32(ctx, s.at("conv"), WeightSlot::PleConv1d, l,
                     uint64_t(recipe.ple->conv_kernel) * hc_dim))
        return std::unexpected(ctx.err);
      block.ple = true;
    }

    block.post_ffn_norm = post_ffn_norm;
    block.per_layer_gate = !is_mtp && recipe.per_layer_input.has_value();
    return block;
  };

  recipe.blocks.reserve(block_count);
  for (uint32_t l = 0; l < block_count; ++l) {
    auto b = build_block(l, false);
    if (!b) return std::unexpected(b.error());
    recipe.blocks.push_back(std::move(*b));
  }

  // The MTP tower: the file's nextn block runs as layer block_count against
  // its own KV cache slot and QSA state; eh_proj feeds it per stream and the
  // nextn head mixer reduces its streams to the output head's width.
  if (mtp_form) {
    if (!m.weights.has_mtp || m.config.n_layer_nextn < 1)
      return std::unexpected("the blocks declare an mtp form but the model "
                             "has no MTP tower");
    if (!hc_form)
      return std::unexpected("the mtp block needs the hc block's residual "
                             "streams");
    for (const char* key : kMtpKeys)
      if (!mtp_form->slots.count(key))
        return std::unexpected(std::string("the mtp block needs :") + key);
    const uint32_t l = block_count;
    if (!check_form(*mtp_form, l)) return std::unexpected(ctx.err);
    auto mb = build_block(l, true);
    if (!mb) return std::unexpected(mb.error());
    const auto* ma = std::get_if<SelfAttention>(&mb->mixer);
    if (!ma || !ma->indexer)
      return std::unexpected("the mtp block needs the attention block with a "
                             "QSA indexer");
    MtpSpec mtp;
    mtp.enorm = WeightSlot::MtpEnorm;
    mtp.hnorm = WeightSlot::MtpHnorm;
    if (!check_f32(ctx, mtp_form->slots.at("enorm"), WeightSlot::MtpEnorm, l,
                   d) ||
        !check_f32(ctx, mtp_form->slots.at("hnorm"), WeightSlot::MtpHnorm, l,
                   hc_dim) ||
        !quant_projection(ctx, mtp_form->slots.at("eh-proj"),
                          WeightSlot::MtpEhProj, l, 2 * d, d, &mtp.eh_proj))
      return std::unexpected(ctx.err);
    mtp.block = std::move(*mb);
    HyperMixer head;
    head.streams = hc_mult;
    head.has_inject = false;
    head.norm = WeightSlot::MtpHeadHcNorm;
    if (!check_f32(ctx, mtp_form->slots.at("hc-head-norm"),
                   WeightSlot::MtpHeadHcNorm, l, hc_dim) ||
        !quant_projection(ctx, mtp_form->slots.at("hc-head-down"),
                          WeightSlot::MtpHeadHcDown, l, hc_mult * d, hc_rank,
                          &head.down) ||
        !quant_projection(ctx, mtp_form->slots.at("hc-head-up"),
                          WeightSlot::MtpHeadHcUp, l, hc_rank, hc_mult * d,
                          &head.up))
      return std::unexpected(ctx.err);
    mtp.head_hc = head;
    recipe.mtp = std::move(mtp);
  }
  recipe.states = next_state;

  // The output head. A tied head is the token embedding, whose tensor the
  // engine reads itself; the slot's name is then documentation and need not
  // resolve.
  const bool tied = cfg_bool(ev, "tied-head");
  const std::string head_name = head_form->slots.at("weight");
  if (tied) {
    recipe.head.weight = WeightSlot::TokenEmbd;
    recipe.head.type = m.weights.token_embd.type();
    if (m.weights.token_embd.numel() == 0)
      return std::unexpected("a tied head needs the token embedding");
  } else {
    if (!check_tensor(ctx, head_name, 0)) return std::unexpected(ctx.err);
    recipe.head.weight = WeightSlot::Output;
    recipe.head.type = m.weights.output.type();
    if (m.weights.output.numel() == 0)
      return std::unexpected("an untied head needs output.weight");
    if (!dims_are(m.weights.output, d, static_cast<uint64_t>(vocab)))
      return std::unexpected("output.weight does not match width x vocab");
  }
  const double softcap = cfg_float(ev, "final-logit-softcap");
  recipe.head.softcap = softcap > 0.0 ? softcap : 0.0;

  // The head's hyper-connection mixer: the final reduction of the hc streams
  // to one width-d vector (it carries the output norm, so the three weights
  // are given together and there is no inject projection).
  const auto& hs = head_form->slots;
  if (hs.count("hc-norm") || hs.count("hc-down") || hs.count("hc-up")) {
    if (!hs.count("hc-norm") || !hs.count("hc-down") || !hs.count("hc-up"))
      return std::unexpected("the head hyper-connection needs hc-norm, hc-down "
                             "and hc-up together");
    if (!hc_form)
      return std::unexpected("the head hyper-connection needs an hc block");
    HyperMixer hm;
    hm.streams = hc_mult;
    hm.has_inject = false;
    hm.norm = WeightSlot::HeadHcNorm;
    if (!check_f32(ctx, hs.at("hc-norm"), WeightSlot::HeadHcNorm, 0, hc_dim) ||
        !quant_projection(ctx, hs.at("hc-down"), WeightSlot::HeadHcDown, 0,
                          hc_mult * d, hc_rank, &hm.down) ||
        !quant_projection(ctx, hs.at("hc-up"), WeightSlot::HeadHcUp, 0, hc_rank,
                          hc_mult * d, &hm.up))
      return std::unexpected(ctx.err);
    recipe.head_hc = hm;
  }

  return recipe;
}

std::string read_file(const fs::path& path, std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *err = "cannot open '" + path.string() + "'";
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string normalize_name(const std::string& s) {
  std::string out;
  bool dash = false;
  for (char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (std::isalnum(c) || c == '.' || c == '-') {
      out += static_cast<char>(std::tolower(c));
      dash = false;
    } else if (!dash && !out.empty()) {
      out += '-';
      dash = true;
    }
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  return out;
}

// The definition directory to try when general.name does not name one.
// qwen35's single definition (the dense sibling of qwen35moe) lives under
// models_def/qwen3.5-9b, a name the file's general.name need not carry.
const char* def_dir_alias(std::string_view arch) {
  if (arch == "qwen35") return "qwen3.5-9b";
  if (arch == "qwen4exp") return "qwen4-35b-a3b";
  return nullptr;
}

// Search roots for the automatic definition lookup: the working directory,
// the directory holding this shared library, and the running executable's
// directory. The library and executable roots make the automatic selection
// independent of where a process was started: a harness in build/ or an
// installed CLI still finds the checkout's models_def without an environment
// variable.
std::vector<fs::path> def_search_roots() {
  std::vector<fs::path> roots;
  std::error_code ec;
  roots.push_back(fs::current_path(ec));
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&def_search_roots), &info) != 0 &&
      info.dli_fname)
    roots.push_back(fs::path(info.dli_fname).parent_path());
#ifdef __linux__
  // /proc/self/exe names the binary even through a PATH lookup or a symlink.
  if (auto exe = fs::read_symlink("/proc/self/exe", ec); !ec)
    roots.push_back(exe.parent_path());
#endif
  return roots;
}

std::expected<fs::path, std::string> resolve_def_path(const gguf::Reader& r,
                                                      std::string_view value) {
  if (value == "auto") {
    const gguf::Value* name = r.find("general.name");
    const gguf::Value* arch = r.find("general.architecture");
    std::string model;
    if (name && name->type == gguf::ValueType::String)
      model = normalize_name(name->s);
    std::string arch_name;
    if (arch && arch->type == gguf::ValueType::String)
      arch_name = normalize_name(arch->s);
    if (model.empty() && arch_name.empty())
      return std::unexpected(
          "SONICBOOM_MODEL_DEF=auto: the file has no general.name");
    if (model.empty()) model = arch_name;
    std::vector<std::string> names{model};
    if (const char* alias = def_dir_alias(arch_name)) names.emplace_back(alias);
    for (const fs::path& root : def_search_roots()) {
      fs::path dir = root;
      for (int up = 0; up < 4; ++up) {
        for (const std::string& n : names) {
          fs::path candidate = dir / "models_def" / n / "model.def";
          if (fs::is_regular_file(candidate)) return candidate;
        }
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
      }
    }
    return std::unexpected("SONICBOOM_MODEL_DEF=auto: no models_def/" + model +
                           "/model.def found from the working, library or "
                           "executable directory (cwd " +
                           fs::current_path().string() + ")");
  }
  fs::path p{std::string(value)};
  std::error_code ec;
  if (fs::is_directory(p, ec)) p /= "model.def";
  if (!fs::exists(p, ec))
    return std::unexpected("model definition not found: " + p.string());
  return p;
}

} // namespace

std::expected<void, std::string> llm_def_check(std::string_view def_text) {
  auto def = parse_def(def_text);
  if (!def) return std::unexpected(def.error());
  return check_shape(*def);
}

std::expected<Recipe, std::string>
expand_llm_def(std::string_view def_text, std::string_view weights_map_text,
               const gguf::Reader& r, const Gemma4Model& m) {
  auto def = parse_def(def_text);
  if (!def) return std::unexpected(def.error());
  auto shape = check_shape(*def);
  if (!shape) return std::unexpected(shape.error());
  auto map = parse_weights_map(weights_map_text);
  if (!map) return std::unexpected(map.error());
  return expand(*def, *map, r, m);
}

std::expected<void, std::string> maybe_apply_llm_def(const gguf::Reader& r,
                                                    Gemma4Model& m) {
  // Qwen3.5 has no C++ recipe: its definition is the only description of the
  // block, so an unset variable means "the architecture's default definition"
  // (resolved by name, then by architecture alias). Every other architecture
  // keeps the opt-in behavior.
  std::string_view value;
  if (const char* env = std::getenv("SONICBOOM_MODEL_DEF"); env && *env)
    value = env;
  else if (m.config.arch == ModelArch::Qwen35 ||
           m.config.arch == ModelArch::Qwen4Exp)
    value = "auto";
  else
    return {};
  auto path = resolve_def_path(r, value);
  if (!path) return std::unexpected(path.error());

  std::string err;
  const std::string def_text = read_file(*path, &err);
  if (!err.empty()) return std::unexpected(err);

  // weights.map sits beside the definition; it is optional but required for
  // the definition's weight names to be checked against the file.
  const fs::path map_path = path->parent_path() / "weights.map";
  std::string map_text;
  std::error_code ec;
  if (fs::is_regular_file(map_path, ec)) map_text = read_file(map_path, &err);
  if (!err.empty()) return std::unexpected(err);

  auto recipe = expand_llm_def(def_text, map_text, r, m);
  if (!recipe)
    return std::unexpected(path->string() + ": " + recipe.error());
  m.recipe_override = std::make_shared<const Recipe>(std::move(*recipe));
  std::fprintf(stderr, "sonicboom: model definition: %s\n",
               path->string().c_str());
  return {};
}

} // namespace sonicboom::model
