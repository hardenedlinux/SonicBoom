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

// test_llm_def.cpp — the LLM `.def` conformance suite.
//
// Every file under tests/data/def-conformance/llm/valid must pass the
// form-level check; every file under invalid/ must be rejected. The check runs
// without a model: it validates the document's shape, not the metadata it
// consults.
//
// When SONICBOOM_QWEN36_GGUF names the Qwen3.6-35B-A3B checkpoint, the suite
// expands models_def/qwen3.6-35b-a3b/model.def and requires the result to
// equal, field for field, the recipe the C++ architecture code builds for the
// same file. That equality is what makes the definition a replacement for the
// emitter: the emitter consumes only the recipe. The same run then loads the
// model again with SONICBOOM_MODEL_DEF set and requires the loader to install
// the expanded recipe as the override. SONICBOOM_QWEN05_GGUF does the same for
// models_def/qwen2.5-0.5b-instruct; a file without output.weight ties its head,
// which the C++ Qwen2 recipe does not express, so the head fields are compared
// against the tie rule instead. SONICBOOM_QWEN05B_GGUF checks the engine-bridge
// definition models_def/qwen2.5-0.5b, which a merged Qwen2.5-0.5B fine-tune
// serves through.
//
// Skips (exit 77) when no model is configured.

#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/llm_def.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/recipe.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

namespace fs = std::filesystem;
namespace sbg = sonicboom::gguf;
namespace sbm = sonicboom::model;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<fs::path> def_files(const fs::path& dir) {
  std::vector<fs::path> out;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    const std::string name = e.path().filename().string();
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".def") == 0)
      out.push_back(e.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

void test_valid(const fs::path& dir) {
  for (const fs::path& path : def_files(dir)) {
    const std::string name = path.filename().string();
    auto ok = sbm::llm_def_check(read_file(path));
    check(ok.has_value(), name + ": valid file rejected" +
                              (ok ? "" : ": " + ok.error()));
  }
}

void test_invalid(const fs::path& dir) {
  for (const fs::path& path : def_files(dir)) {
    const std::string name = path.filename().string();
    auto ok = sbm::llm_def_check(read_file(path));
    check(!ok.has_value(), name + ": invalid file accepted");
  }
}

// ------------------------------------------------- recipe equality ----------

void compare_projection(const sbm::Projection& a, const sbm::Projection& b,
                        const std::string& where) {
  check(a.weight == b.weight, where + ": weight slot");
  check(a.bias == b.bias, where + ": bias slot");
  check(a.type == b.type, where + ": quantization type");
  check(a.in == b.in, where + ": input width");
  check(a.out == b.out, where + ": output width");
  check(a.f32 == b.f32, where + ": f32 flag");
}

void compare_attention(const sbm::SelfAttention& a,
                       const sbm::SelfAttention& b, const std::string& w) {
  check(a.heads_q == b.heads_q, w + ": heads_q");
  check(a.heads_kv == b.heads_kv, w + ": heads_kv");
  check(a.head_dim == b.head_dim, w + ": head_dim");
  check(a.window == b.window, w + ": window");
  compare_projection(a.q, b.q, w + ": q");
  compare_projection(a.k, b.k, w + ": k");
  compare_projection(a.v, b.v, w + ": v");
  compare_projection(a.out, b.out, w + ": out");
  check(a.qk_norm == b.qk_norm, w + ": qk_norm");
  check(a.v_norm == b.v_norm, w + ": v_norm");
  check(a.rotary_dims == b.rotary_dims, w + ": rotary_dims");
  check(a.output_gate == b.output_gate, w + ": output_gate");
  check(a.scale == b.scale, w + ": scale");
  check(a.cache == b.cache, w + ": cache");
  check(a.owns_cache == b.owns_cache, w + ": owns_cache");
}

void compare_gdn(const sbm::GatedDeltaNet& a, const sbm::GatedDeltaNet& b,
                 const std::string& w) {
  check(a.heads_k == b.heads_k, w + ": heads_k");
  check(a.heads_v == b.heads_v, w + ": heads_v");
  check(a.head_dim == b.head_dim, w + ": head_dim");
  check(a.conv_kernel == b.conv_kernel, w + ": conv_kernel");
  compare_projection(a.qkv, b.qkv, w + ": qkv");
  compare_projection(a.gate, b.gate, w + ": gate");
  compare_projection(a.beta, b.beta, w + ": beta");
  compare_projection(a.alpha, b.alpha, w + ": alpha");
  compare_projection(a.out, b.out, w + ": out");
  check(a.state == b.state, w + ": state");
}

void compare_ffn(const sbm::FeedForward& a, const sbm::FeedForward& b,
                 const std::string& w) {
  check(a.index() == b.index(), w + ": kind");
  if (a.index() != b.index()) return;
  if (const auto* fa = std::get_if<sbm::GatedFfn>(&a)) {
    const auto& fb = std::get<sbm::GatedFfn>(b);
    check(fa->activation == fb.activation, w + ": activation");
    compare_projection(fa->gate, fb.gate, w + ": gate");
    compare_projection(fa->up, fb.up, w + ": up");
    compare_projection(fa->down, fb.down, w + ": down");
    return;
  }
  const auto& ma = std::get<sbm::MoeFfn>(a);
  const auto& mb = std::get<sbm::MoeFfn>(b);
  check(ma.experts == mb.experts, w + ": experts");
  check(ma.used == mb.used, w + ": used");
  check(ma.weight_scale == mb.weight_scale, w + ": weight_scale");
  check(ma.activation == mb.activation, w + ": activation");
  compare_projection(ma.router, mb.router, w + ": router");
  compare_projection(ma.routed.gate, mb.routed.gate, w + ": routed.gate");
  compare_projection(ma.routed.up, mb.routed.up, w + ": routed.up");
  compare_projection(ma.routed.down, mb.routed.down, w + ": routed.down");
  check(ma.shared.has_value() == mb.shared.has_value(), w + ": shared expert");
  if (ma.shared && mb.shared) {
    compare_projection(ma.shared->gate, mb.shared->gate, w + ": shared.gate");
    compare_projection(ma.shared->up, mb.shared->up, w + ": shared.up");
    compare_projection(ma.shared->down, mb.shared->down, w + ": shared.down");
  }
  check(ma.shared_gate == mb.shared_gate, w + ": shared_gate");
}

void compare_recipes(const sbm::Recipe& a, const sbm::Recipe& b,
                     const std::string& w, bool compare_head = true) {
  check(a.width == b.width, w + ": width");
  check(a.vocab == b.vocab, w + ": vocab");
  check(a.context_length == b.context_length, w + ": context_length");
  check(a.scale_embedding == b.scale_embedding, w + ": scale_embedding");
  check(a.per_layer_input.has_value() == b.per_layer_input.has_value(),
        w + ": per_layer_input presence");
  if (a.per_layer_input && b.per_layer_input)
    check(a.per_layer_input->width == b.per_layer_input->width,
          w + ": per_layer_input width");
  check(a.caches == b.caches, w + ": caches");
  check(a.states == b.states, w + ": states");
  if (compare_head) {
    check(a.head.weight == b.head.weight, w + ": head weight");
    check(a.head.type == b.head.type, w + ": head type");
    check(a.head.softcap == b.head.softcap, w + ": head softcap");
  } else {
    // The C++ Qwen2 path hardcodes an untied head; a file that omits
    // output.weight ties it instead, and only the definition says so.
    check(a.head.weight == sbm::WeightSlot::Output,
          w + ": C++ head is untied");
    check(b.head.weight == sbm::WeightSlot::TokenEmbd,
          w + ": def head is tied");
  }
  check(a.blocks.size() == b.blocks.size(), w + ": block count");
  if (a.blocks.size() != b.blocks.size()) return;
  for (std::size_t l = 0; l < a.blocks.size(); ++l) {
    const std::string b_w = w + ": block " + std::to_string(l);
    const auto& x = a.blocks[l];
    const auto& y = b.blocks[l];
    check(x.post_mixer_norm == y.post_mixer_norm, b_w + ": post_mixer_norm");
    check(x.post_ffn_norm == y.post_ffn_norm, b_w + ": post_ffn_norm");
    check(x.per_layer_gate == y.per_layer_gate, b_w + ": per_layer_gate");
    check(x.output_scale.has_value() == y.output_scale.has_value(),
          b_w + ": output_scale presence");
    if (x.output_scale && y.output_scale)
      check(*x.output_scale == *y.output_scale, b_w + ": output_scale");
    check(x.mixer.index() == y.mixer.index(), b_w + ": mixer kind");
    if (x.mixer.index() == y.mixer.index()) {
      if (const auto* ax = std::get_if<sbm::SelfAttention>(&x.mixer))
        compare_attention(*ax, std::get<sbm::SelfAttention>(y.mixer), b_w);
      else
        compare_gdn(std::get<sbm::GatedDeltaNet>(x.mixer),
                    std::get<sbm::GatedDeltaNet>(y.mixer), b_w);
    }
    compare_ffn(x.ffn, y.ffn, b_w + ": ffn");
  }
}

// ------------------------------------------------- model-gated expansion -----

// Expand the definition in DEFDIR against the checkpoint named by VAR and
// compare it with the C++ recipe for the same file. Returns whether the
// checkpoint was configured.
bool test_model_against(const char* var, const fs::path& defdir) {
  const char* gguf = std::getenv(var);
  if (!gguf || !*gguf) return false;

  // The C++ path must be what loads by default: no definition in the
  // environment, no override on the model.
  ::unsetenv("SONICBOOM_MODEL_DEF");
  auto reader = sbg::Reader::load(gguf);
  check(reader.has_value(),
        std::string("cannot read ") + gguf +
            (reader ? "" : ": " + reader.error().message));
  if (!reader) return true;

  auto model = sbm::load_gemma4(*reader);
  check(model.has_value(),
        std::string("cannot load ") + gguf +
            (model ? "" : ": " + model.error()));
  if (!model) return true;
  check(!model->recipe_override,
        "the default load installed a recipe override");

  const std::string def = read_file(defdir / "model.def");
  const std::string map = read_file(defdir / "weights.map");
  check(!def.empty(), defdir.filename().string() + ": model.def missing");
  check(!map.empty(), defdir.filename().string() + ": weights.map missing");

  auto expanded = sbm::expand_llm_def(def, map, *reader, *model);
  check(expanded.has_value(), defdir.filename().string() +
                                  ": expansion failed" +
                                  (expanded ? "" : ": " + expanded.error()));
  if (expanded) {
    // A file without output.weight ties the head to the token embedding; the
    // C++ recipe cannot express that (it always names an untied head), so only
    // the head fields are exempt from the equality check.
    const bool file_ties_head = reader->tensor("output.weight") == nullptr;
    const std::string label = defdir.filename().string();
    const int before = g_failures;
    compare_recipes(sbm::recipe_for(*model), *expanded,
                    label + ": expanded vs C++", !file_ties_head);
    if (g_failures == before)
      std::printf("  %s: %zu blocks, recipe matches the C++ path%s\n",
                  label.c_str(), expanded->blocks.size(),
                  file_ties_head ? " (head tied only in the definition)" : "");
  }

  // The same definition through the loader's opt-in seam: SONICBOOM_MODEL_DEF
  // selects the directory, the loader installs the expanded recipe, and every
  // consumer of the model then sees it.
  const std::string sel = defdir.string();
  ::setenv("SONICBOOM_MODEL_DEF", sel.c_str(), 1);
  auto applied = sbm::maybe_apply_llm_def(*reader, *model);
  check(applied.has_value(),
        defdir.filename().string() + ": the loader's model-definition seam "
                                      "failed" +
            (applied ? "" : ": " + applied.error()));
  check(model->recipe_override != nullptr,
        defdir.filename().string() +
            ": SONICBOOM_MODEL_DEF did not install a recipe override");
  if (model->recipe_override && expanded)
    compare_recipes(sbm::recipe_for(*model), *expanded,
                    defdir.filename().string() + ": loader override vs "
                                                  "expanded");
  ::unsetenv("SONICBOOM_MODEL_DEF");
  return true;
}

} // namespace

int main() {
  const fs::path src(SONICBOOM_SRC_DIR);
  const fs::path corpus = src / "tests/data/def-conformance/llm";
  test_valid(corpus / "valid");
  test_invalid(corpus / "invalid");

  if (g_failures != 0) {
    std::fprintf(stderr, "test_llm_def FAILED: %d check(s)\n", g_failures);
    return 1;
  }

  bool ran = test_model_against("SONICBOOM_QWEN36_GGUF",
                                src / "models_def/qwen3.6-35b-a3b");
  ran |= test_model_against("SONICBOOM_QWEN05_GGUF",
                            src / "models_def/qwen2.5-0.5b-instruct");
  ran |= test_model_against("SONICBOOM_QWEN05B_GGUF",
                            src / "models_def/qwen2.5-0.5b");
  if (g_failures != 0) {
    std::fprintf(stderr, "test_llm_def FAILED: %d check(s)\n", g_failures);
    return 1;
  }

  if (!ran) {
    std::printf("test_llm_def SKIP (no model configured)\n");
    return 77;
  }
  std::printf("test_llm_def OK\n");
  return 0;
}
