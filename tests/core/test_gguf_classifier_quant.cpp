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

// Deterministic XLM-R classifier GGUF export (no template GGUF):
//   - q4_k_m / q5_k_m tensor-type selection and F32 preservation for
//     classifier heads, LayerNorm, pooler, position/token-type embeddings
//     and every bias
//   - non-256-multiple width fallbacks (Q5_0 / Q8_0)
//   - --no-quant-embed keeps word_embeddings F32
//   - consecutive exports are byte-identical (same SHA-256)
//   - companion files are copied; missing required files and unsupported
//     recipes are rejected with clear errors
//   - C ABI boom_gguf_quantize_classifier round-trip

#include <sonicboom/capi.h>
#include <sonicboom/gguf/quantize.h>
#include <sonicboom/gguf/reader.h>

#include "../../core/src/model/weight_cache.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace sbgguf = sonicboom::gguf;
namespace sbwc = sonicboom::model::weight_cache;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ5_0 = 6;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kQ5_K = 13;
constexpr uint32_t kQ6_K = 14;

std::string read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void write_text(const fs::path& p, const std::string& text) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << text;
  check(static_cast<bool>(out), "write " + p.string());
}

void write_f32_le(std::ofstream& out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const char b[4] = {char(u & 0xFF), char((u >> 8) & 0xFF),
                     char((u >> 16) & 0xFF), char((u >> 24) & 0xFF)};
  out.write(b, 4);
}

struct TensorSpec {
  std::string name;
  std::vector<int64_t> shape;
};

std::vector<TensorSpec> classifier_specs(int64_t H, int64_t I) {
  constexpr int64_t V = 16, MP = 8, T = 1, L = 1;
  std::vector<TensorSpec> specs;
  auto add = [&](std::string n, std::vector<int64_t> s) {
    specs.push_back({std::move(n), std::move(s)});
  };
  add("embeddings.word_embeddings.weight", {V, H});
  add("embeddings.position_embeddings.weight", {MP, H});
  add("embeddings.token_type_embeddings.weight", {T, H});
  add("embeddings.LayerNorm.weight", {H});
  add("embeddings.LayerNorm.bias", {H});
  for (int64_t l = 0; l < L; ++l) {
    const std::string p = "encoder.layer." + std::to_string(l) + ".";
    add(p + "attention.self.query.weight", {H, H});
    add(p + "attention.self.query.bias", {H});
    add(p + "attention.self.key.weight", {H, H});
    add(p + "attention.self.key.bias", {H});
    add(p + "attention.self.value.weight", {H, H});
    add(p + "attention.self.value.bias", {H});
    add(p + "attention.output.dense.weight", {H, H});
    add(p + "attention.output.dense.bias", {H});
    add(p + "attention.output.LayerNorm.weight", {H});
    add(p + "attention.output.LayerNorm.bias", {H});
    add(p + "intermediate.dense.weight", {I, H});
    add(p + "intermediate.dense.bias", {I});
    add(p + "output.dense.weight", {H, I});
    add(p + "output.dense.bias", {H});
    add(p + "output.LayerNorm.weight", {H});
    add(p + "output.LayerNorm.bias", {H});
  }
  add("pooler.dense.weight", {H, H});
  add("pooler.dense.bias", {H});
  add("classifier.topic.weight", {3, H});
  add("classifier.topic.bias", {3});
  add("classifier.sentiment.weight", {2, H});
  add("classifier.sentiment.bias", {2});
  return specs;
}

// Synthetic merged classifier directory: F32 safetensors with deterministic
// smooth values plus the required companion files.
void write_classifier_dir(const fs::path& dir, int64_t H, int64_t I) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  write_text(dir / "config.json",
             "{\"vocab_size\":16,\"hidden_size\":" + std::to_string(H) +
                 ",\"num_hidden_layers\":1,\"num_attention_heads\":4,"
                 "\"intermediate_size\":" + std::to_string(I) +
                 ",\"max_position_embeddings\":8,\"type_vocab_size\":1,"
                 "\"pad_token_id\":1,\"layer_norm_eps\":1e-5,"
                 "\"hidden_act\":\"gelu\"}\n");
  write_text(dir / "labels.scm",
             "(labels (name qtest) (schema 1) (max-tokens 8) (heads "
             "(topic (alpha beta gamma) (temperature 0.25)) "
             "(sentiment (pos neg) (temperature 2.5))))\n");
  write_text(dir / "tokenizer.json", "{\"model\":{\"vocab\":[]}}\n");
  write_text(dir / "special_tokens_map.json", "{}\n");
  write_text(dir / "sentencepiece.bpe.model", "synthetic-bpe-model");

  const auto specs = classifier_specs(H, I);
  size_t total = 0;
  std::ostringstream hdr;
  hdr << "{";
  for (size_t i = 0; i < specs.size(); ++i) {
    size_t n = 1;
    for (int64_t d : specs[i].shape) n *= size_t(d);
    if (i) hdr << ",";
    hdr << "\"" << specs[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t j = 0; j < specs[i].shape.size(); ++j) {
      if (j) hdr << ",";
      hdr << specs[i].shape[j];
    }
    hdr << "],\"data_offsets\":[" << total << "," << (total + n * 4) << "]}";
    total += n * 4;
  }
  hdr << "}";
  std::string h = hdr.str();
  while ((h.size() % 8) != 0) h.push_back(' ');
  std::ofstream f(dir / "model.safetensors", std::ios::binary);
  const uint64_t hlen = h.size();
  char lb[8];
  for (int i = 0; i < 8; ++i) lb[i] = char((hlen >> (8 * i)) & 0xFF);
  f.write(lb, 8);
  f.write(h.data(), static_cast<std::streamsize>(h.size()));
  size_t idx = 0;
  for (const TensorSpec& spec : specs) {
    size_t n = 1;
    for (int64_t d : spec.shape) n *= size_t(d);
    for (size_t j = 0; j < n; ++j) {
      const double phase = 0.0017 * double(idx) + 0.013 * double(j);
      write_f32_le(f, static_cast<float>(0.25 * std::sin(phase) +
                                         0.1 * std::cos(0.5 * phase)));
    }
    ++idx;
  }
  f.flush();
  check(static_cast<bool>(f), "write model.safetensors");
}

bool is_encoder_linear(const std::string& name) {
  static const char* kSuffixes[] = {
      ".attention.self.query.weight", ".attention.self.key.weight",
      ".attention.self.value.weight", ".attention.output.dense.weight",
      ".intermediate.dense.weight", ".output.dense.weight"};
  if (name.find("encoder.layer.") == std::string::npos) return false;
  for (const char* suffix : kSuffixes) {
    const std::string s(suffix);
    if (name.size() >= s.size() &&
        name.compare(name.size() - s.size(), s.size(), s) == 0)
      return true;
  }
  return false;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

uint32_t expected_type(const std::string& name, const std::vector<uint64_t>& dims,
                       bool q4, bool quant_embed) {
  if (name == "embeddings.word_embeddings.weight") {
    if (!quant_embed) return kF32;
    const uint64_t width = dims[0];
    if (q4 && width % 256 == 0) return kQ6_K;
    return kQ8_0;
  }
  if (!is_encoder_linear(name)) return kF32;
  const uint64_t width = dims[0];
  const bool block256 = width % 256 == 0;
  if (q4) {
    const bool low = ends_with(name, ".attention.self.value.weight") ||
                     ends_with(name, ".output.dense.weight");
    if (block256) return low ? kQ6_K : kQ4_K;
    return low ? kQ8_0 : kQ5_0;
  }
  return block256 ? kQ5_K : kQ5_0;
}

void verify_export(const fs::path& src_dir, const fs::path& out_dir,
                   const std::string& recipe, bool quant_embed, int64_t H,
                   int64_t I) {
  auto r = sbgguf::Reader::load(out_dir / "model.gguf");
  check(static_cast<bool>(r), recipe + ": load model.gguf");
  if (!r) return;
  const auto* arch = r->find("general.architecture");
  check(arch && arch->type == sbgguf::ValueType::String &&
            arch->s == "xlm-roberta",
        recipe + ": general.architecture is xlm-roberta");
  const auto* rec = r->find("quant.recipe");
  check(rec && rec->type == sbgguf::ValueType::String && rec->s == recipe,
        recipe + ": quant.recipe metadata");
  const auto* emb = r->find("quant.embed_quantized");
  check(emb && emb->type == sbgguf::ValueType::Bool &&
            emb->b == quant_embed,
        recipe + ": quant.embed_quantized metadata");

  const auto specs = classifier_specs(H, I);
  check(r->tensors().size() == specs.size(),
        recipe + ": tensor count matches source");
  const bool q4 = recipe == "q4_k_m";

  // Every source tensor is present with its expected GGUF dims and type.
  for (const TensorSpec& s : specs) {
    const auto* t = r->tensor(s.name);
    check(t != nullptr, recipe + ": tensor " + s.name + " present");
    if (!t) continue;
    std::vector<uint64_t> dims(s.shape.rbegin(), s.shape.rend());
    check(t->dims == dims, recipe + ": dims of " + s.name);
    const uint32_t want = expected_type(s.name, dims, q4, quant_embed);
    check(t->type == want,
          recipe + ": type of " + s.name + " is " +
              std::to_string(t->type) + " (expected " + std::to_string(want) +
              ")");
  }

  // Strict F32 preservation, asserted explicitly by class.
  for (const sbgguf::TensorInfo& t : r->tensors()) {
    const bool protected_tensor =
        t.name.starts_with("classifier.") ||
        t.name.find("LayerNorm") != std::string::npos ||
        t.name.starts_with("pooler.") ||
        t.name == "embeddings.position_embeddings.weight" ||
        t.name == "embeddings.token_type_embeddings.weight" ||
        ends_with(t.name, ".bias");
    if (protected_tensor)
      check(t.type == kF32,
            recipe + ": protected tensor " + t.name + " stays F32");
  }

  // Companion files travel with model.gguf, byte-identical to the source.
  for (const char* name : {"config.json", "labels.scm", "tokenizer.json",
                           "special_tokens_map.json",
                           "sentencepiece.bpe.model"}) {
    check(fs::exists(out_dir / name),
          recipe + ": companion " + name + " copied");
    check(read_bytes(src_dir / name) == read_bytes(out_dir / name),
          recipe + ": companion " + name + " content preserved");
  }
}

void test_fixture(const fs::path& root, const std::string& tag, int64_t H,
                  int64_t I) {
  const fs::path dir = root / ("src-" + tag);
  write_classifier_dir(dir, H, I);

  for (const std::string recipe : {"q4_k_m", "q5_k_m"}) {
    const fs::path a = root / (tag + "-" + recipe + "-a");
    const fs::path b = root / (tag + "-" + recipe + "-b");
    auto ra = sbgguf::quantize_classifier(dir, recipe, true, a);
    auto rb = sbgguf::quantize_classifier(dir, recipe, true, b);
    check(static_cast<bool>(ra), recipe + " export A succeeds" +
                                     (ra ? "" : ": " + ra.error().message));
    check(static_cast<bool>(rb), recipe + " export B succeeds");
    if (!ra || !rb) continue;
    const std::string sha_a = sbwc::sha256_file(a / "model.gguf");
    const std::string sha_b = sbwc::sha256_file(b / "model.gguf");
    check(!sha_a.empty() && sha_a == sha_b,
          tag + " " + recipe + ": repeat export has identical SHA-256");
    check(read_bytes(a / "model.gguf") == read_bytes(b / "model.gguf"),
          tag + " " + recipe + ": repeat export is byte-identical");
    verify_export(dir, a, recipe, true, H, I);
  }

  // --no-quant-embed: word embedding stays F32, linears still quantized.
  const fs::path ne = root / (tag + "-q4_k_m-noembed");
  auto rne = sbgguf::quantize_classifier(dir, "q4_k_m", false, ne);
  check(static_cast<bool>(rne), "no-quant-embed export succeeds");
  if (rne) verify_export(dir, ne, "q4_k_m", false, H, I);
}

void test_errors(const fs::path& root) {
  const fs::path dir = root / "src-err";
  write_classifier_dir(dir, 64, 128);
  const fs::path out = root / "err-out";

  auto bad_recipe = sbgguf::quantize_classifier(dir, "q8_0", true, out);
  check(!bad_recipe, "q8_0 is rejected for classifier export");
  if (!bad_recipe)
    check(bad_recipe.error().message.find("q4_k_m or q5_k_m") !=
              std::string::npos,
          "unsupported recipe error names the accepted types");

  for (const char* missing :
       {"config.json", "labels.scm", "model.safetensors"}) {
    const fs::path broken = root / (std::string("missing-") + missing);
    fs::remove_all(broken);
    fs::create_directories(broken);
    for (const char* name : {"config.json", "labels.scm",
                             "model.safetensors"}) {
      if (std::string(name) != missing)
        fs::copy_file(dir / name, broken / name);
    }
    const fs::path o = root / (std::string("missing-out-") + missing);
    auto r = sbgguf::quantize_classifier(broken, "q4_k_m", true, o);
    check(!r, std::string("missing ") + missing + " is rejected");
    if (!r) {
      check(r.error().message.find(missing) != std::string::npos,
            std::string("missing-file error names ") + missing);
    }
    check(!fs::exists(o / "model.gguf"),
          std::string("no model.gguf written when ") + missing + " is missing");
  }

  auto not_dir = sbgguf::quantize_classifier(dir / "config.json", "q4_k_m",
                                             true, out);
  check(!not_dir, "a file is rejected as classifier directory");
}

void test_capi(const fs::path& root) {
  const fs::path dir = root / "src-capi";
  write_classifier_dir(dir, 64, 128);
  const fs::path out = root / "capi-out";
  boom_error* err = nullptr;
  const boom_status st = boom_gguf_quantize_classifier(
      dir.c_str(), "q5_k_m", 0, out.c_str(), &err);
  check(st == BOOM_OK, "C ABI classifier export succeeds");
  if (err) boom_error_free(err);
  check(fs::exists(out / "model.gguf"), "C ABI classifier export wrote model.gguf");
  check(fs::exists(out / "labels.scm"), "C ABI classifier export copied labels.scm");

  boom_error* err2 = nullptr;
  const boom_status bad = boom_gguf_quantize_classifier(
      nullptr, "q5_k_m", 1, out.c_str(), &err2);
  check(bad != BOOM_OK, "C ABI rejects a null directory");
  if (err2) boom_error_free(err2);
}

}  // namespace

int main() {
  const fs::path root =
      std::filesystem::temp_directory_path() / "boom-gguf-classifier-test";
  fs::remove_all(root);
  fs::create_directories(root);

  // 256-multiple widths: full K-quant path.
  test_fixture(root, "k256", 256, 512);
  // 32-multiple, non-256 widths: Q5_0/Q8_0 fallbacks.
  test_fixture(root, "w64", 64, 128);
  test_errors(root);
  test_capi(root);

  fs::remove_all(root);
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all classifier GGUF export tests passed\n";
  return 0;
}
