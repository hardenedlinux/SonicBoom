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

// Generic multi-head XLM-R classification inference:
//  - CPU classification over a synthetic 1024-hidden tiny model: S-expr shape,
//    two-decimal probabilities, top-k alternatives, input-order preservation,
//    string escaping, and repeat-run byte identity of OUT.sexp and OUT.f32,
//  - C ABI boom_classify_* model load/run/free, stats, embed size N*1024*4,
//  - CUDA path on the tiny model when a device is available (byte-identical
//    repeat runs on the same device), or BOOM_ERR_UNSUPPORTED on a CPU-only
//    build,
//  - real bge-m3 merged synthetic multi-head model batch-32 max-tokens-512
//    smoke on CUDA, recording wall time, throughput and peak VRAM (< 7.5 GiB).

#include <sonicboom/capi.h>
#include <sonicboom/model/classify.h>
#include <sonicboom/model/classify_train.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using sonicboom::classify::ClassifyOptions;
using sonicboom::classify::Classifier;
using sonicboom::classify::Item;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond      \
                << '\n';                                                \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

namespace {

std::string read_text(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void write_file(const fs::path& p, const std::string& text) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << text;
  CHECK(static_cast<bool>(out));
}

void write_f32_le(std::ofstream& out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const char b[4] = {char(u & 0xFF), char((u >> 8) & 0xFF),
                     char((u >> 16) & 0xFF), char((u >> 24) & 0xFF)};
  out.write(b, 4);
}

const char* kTokenizerJson = R"JSON({
  "model": {
    "type": "Unigram",
    "unk_id": 3,
    "vocab": [
      ["<s>", -1000.0], ["<pad>", -1000.0], ["</s>", -1000.0],
      ["<unk>", -1000.0], ["▁", -5.0],
      ["a", -1.0], ["b", -1.0], ["c", -1.0], ["d", -1.0], ["e", -1.0],
      ["f", -1.0], ["g", -1.0], ["h", -1.0], ["i", -1.0], ["j", -1.0],
      ["k", -1.0], ["l", -1.0], ["m", -1.0], ["n", -1.0], ["o", -1.0],
      ["p", -1.0], ["q", -1.0], ["r", -1.0], ["s", -1.0], ["t", -1.0],
      ["u", -1.0], ["v", -1.0], ["w", -1.0], ["x", -1.0], ["y", -1.0],
      ["z", -1.0], [".", -1.0], [",", -1.0], ["!", -1.0], ["?", -1.0],
      ["0", -1.0], ["1", -1.0], ["2", -1.0], ["3", -1.0], ["4", -1.0],
      ["5", -1.0], ["6", -1.0], ["7", -1.0], ["8", -1.0], ["9", -1.0]
    ]
  },
  "normalizer": null,
  "added_tokens": [
    {"id": 0, "content": "<s>", "special": true},
    {"id": 1, "content": "<pad>", "special": true},
    {"id": 2, "content": "</s>", "special": true},
    {"id": 3, "content": "<unk>", "special": true}
  ]
})JSON";

const char* kLabels = R"SCM((labels
  (name test-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 16)
  (heads
    (topic (alpha beta gamma) (temperature 1.0))
    (sentiment (pos neg) (temperature 1.0))))
)SCM";

// Synthetic 1024-hidden, one-layer XLM-R classifier model. Weights are small
// deterministic functions of (tensor, index); the file is ~18 MiB.
void write_tiny_1024_model(const fs::path& dir) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  const int64_t V = 64, H = 1024, L = 1, I = 64, MP = 32, T = 1;
  write_file(dir / "config.json",
             "{\"vocab_size\":64,\"hidden_size\":1024,"
             "\"num_hidden_layers\":1,\"num_attention_heads\":4,"
             "\"intermediate_size\":64,\"max_position_embeddings\":32,"
             "\"type_vocab_size\":1,\"pad_token_id\":1,"
             "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"}\n");
  write_file(dir / "tokenizer.json", kTokenizerJson);
  write_file(dir / "labels.scm", kLabels);
  struct Spec {
    std::string name;
    std::vector<int64_t> shape;
  };
  std::vector<Spec> specs;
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
  add("classifier.topic.weight", {3, H});
  add("classifier.topic.bias", {3});
  add("classifier.sentiment.weight", {2, H});
  add("classifier.sentiment.bias", {2});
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
  for (const Spec& spec : specs) {
    size_t n = 1;
    for (int64_t d : spec.shape) n *= size_t(d);
    const bool is_norm = (spec.shape.size() == 1 &&
                          spec.name.find("LayerNorm.weight") != std::string::npos);
    const bool is_bias = (spec.shape.size() == 1 &&
                          spec.name.find("LayerNorm.bias") != std::string::npos);
    const bool is_head = (spec.name.find("classifier.") != std::string::npos);
    for (size_t j = 0; j < n; ++j) {
      const double phase = 0.0013 * double(idx) + 0.37 * double(j);
      float w;
      if (is_head) {
        w = float(0.05 * std::sin(phase * 1.7));
      } else if (is_norm) {
        w = float(1.0 + 0.05 * std::sin(phase));
      } else if (is_bias) {
        w = float(0.01 * std::cos(phase));
      } else if (spec.name.find("embeddings") != std::string::npos) {
        w = float(0.08 * std::sin(phase));
      } else {
        w = float(0.12 * std::cos(phase));
      }
      write_f32_le(f, w);
    }
    ++idx;
  }
  f.flush();
  CHECK(static_cast<bool>(f));
}

void write_input_jsonl(const fs::path& path) {
  std::ostringstream os;
  os << "{\"id\": \"t3_abc:c_def\", \"text\": \"alpha beta gamma\","
        " \"context\": \"ctx one\", \"extra\": 1}\n";
  os << "{\"id\": \"t4\", \"text\": \"beta gamma\", \"context\": \"\"}\n";
  os << "{\"id\": \"t5\", \"text\": \"alpha\", \"context\": null}\n";
  os << "{\"id\": \"quote\\\"id\", \"text\": \"gamma alpha\"}\n";
  os << "{\"id\": \"back\\\\slash\", \"text\": \"delta epsilon\"}\n";
  write_file(path, os.str());
}

void check_sexpr_line(const std::string& line, int alts_expected,
                      const std::string& model_name = "test-classifier") {
  CHECK(!line.empty() && line.back() == ')');
  CHECK(line.rfind("(item \"", 0) == 0);
  CHECK(line.find(" (model " + model_name + " 1 \"2027.01\")") !=
        std::string::npos);
  // Every head probability and alternate probability is printed with exactly
  // two decimal digits.
  const std::regex head_re(
      R"(\((topic|sentiment) [a-z]+ [0-9]+\.[0-9]{2}( \(alt [a-z]+ [0-9]+\.[0-9]{2}\))*\))");
  CHECK(std::regex_search(line, head_re));
  const std::string alt_tok = "(alt ";
  int alts = 0;
  size_t pos = 0;
  while ((pos = line.find(alt_tok, pos)) != std::string::npos) {
    ++alts;
    pos += alt_tok.size();
  }
  CHECK(alts == alts_expected);
  // A newline inside a line would break the one-record-per-line contract.
  CHECK(line.find('\n') == std::string::npos);
}

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  size_t start = 0;
  while (start < text.size()) {
    size_t nl = text.find('\n', start);
    if (nl == std::string::npos) {
      lines.push_back(text.substr(start));
      break;
    }
    lines.push_back(text.substr(start, nl - start));
    start = nl + 1;
  }
  return lines;
}

void test_core_cpu(const fs::path& root, const fs::path& model) {
  auto cls = Classifier::load(model);
  if (!cls) std::cerr << "load error: " << cls.error() << "\n";
  CHECK(cls.has_value());
  const fs::path input = root / "input.jsonl";
  write_input_jsonl(input);
  auto items = sonicboom::classify::read_items_jsonl(input);
  CHECK(items.has_value());
  CHECK(items->size() == 5);

  ClassifyOptions opt;
  opt.batch_size = 2;
  opt.top_k = 2;
  opt.max_tokens = 16;
  sonicboom::classify::Stats st;
  auto res = (*cls)->classify(*items, opt, &st);
  if (!res) std::cerr << "classify error: " << res.error() << "\n";
  CHECK(res.has_value());
  CHECK(res->size() == items->size());
  CHECK(st.seconds > 0.0);
  for (size_t i = 0; i < res->size(); ++i) {
    CHECK((*res)[i].id == (*items)[i].id);
    CHECK((*res)[i].embedding.size() == 1024);
    CHECK((*res)[i].heads.size() == 2);
    for (const auto& hr : (*res)[i].heads) {
      double sum = 0.0;
      for (double p : hr.probs) {
        CHECK(std::isfinite(p) && p >= 0.0 && p <= 1.0);
        sum += p;
      }
      CHECK(std::fabs(sum - 1.0) < 1e-9);
      CHECK(hr.top_label >= 0);
      CHECK(hr.top_prob >= 0.0 && hr.top_prob <= 1.0);
    }
    CHECK((*res)[i].heads[0].alts.size() == 1);  // top_k - 1 = 1
    CHECK((*res)[i].heads[1].alts.size() == 1);
    const std::string line =
        sonicboom::classify::format_result_sexpr((*res)[i], (*cls)->labels(), 2);
    check_sexpr_line(line, 2);
    if (i == 3) CHECK(line.find("quote\\\"id") != std::string::npos);
    if (i == 4) CHECK(line.find("back\\\\slash") != std::string::npos);
    const std::string line1 =
        sonicboom::classify::format_result_sexpr((*res)[i], (*cls)->labels(), 1);
    check_sexpr_line(line1, 0);
    CHECK(sonicboom::classify::format_result_sexpr(
              (*res)[i], (*cls)->labels(), 1) == line1);
  }
  // Repeat run is deterministic.
  auto res2 = (*cls)->classify(*items, opt, nullptr);
  CHECK(res2.has_value() && res2->size() == res->size());
  for (size_t i = 0; i < res->size(); ++i) {
    CHECK((*res2)[i].embedding == (*res)[i].embedding);
    CHECK((*res2)[i].heads[0].top_label == (*res)[i].heads[0].top_label);
    CHECK((*res2)[i].heads[0].top_prob == (*res)[i].heads[0].top_prob);
  }
}

boom_status load_model_capi(const fs::path& dir, int use_cuda,
                            boom_classify_model** out) {
  boom_error* err = nullptr;
  boom_status st = boom_classify_model_load(dir.c_str(), nullptr, use_cuda,
                                            out, &err);
  if (st != BOOM_OK && err) {
    std::cerr << "capi load error: " << boom_error_message(err) << "\n";
    boom_error_free(err);
  }
  return st;
}

void capi_run(const fs::path& model_dir, const fs::path& input,
              const fs::path& out, const fs::path& embed, int use_cuda,
              int64_t batch, int64_t top_k, int64_t max_tokens,
              boom_classify_stats* stats) {
  boom_classify_model* model = nullptr;
  CHECK(load_model_capi(model_dir, use_cuda, &model) == BOOM_OK);
  CHECK(model != nullptr);
  boom_classify_options opt;
  opt.struct_size = sizeof(opt);
  opt.batch_size = batch;
  opt.top_k = top_k;
  opt.max_tokens = max_tokens;
  opt.reserved = 0;
  stats->struct_size = sizeof(*stats);
  boom_error* err = nullptr;
  boom_status st = boom_classify_run(
      model, input.c_str(), out.c_str(), embed.c_str(), &opt, stats, &err);
  if (st != BOOM_OK && err) {
    std::cerr << "capi run error: " << boom_error_message(err) << "\n";
    boom_error_free(err);
  }
  CHECK(st == BOOM_OK);
  boom_classify_model_free(model);
}

void test_capi_cpu(const fs::path& root, const fs::path& model) {
  const fs::path input = root / "input.jsonl";
  const fs::path out1 = root / "out1.sexp";
  const fs::path out2 = root / "out2.sexp";
  const fs::path emb1 = root / "emb1.f32";
  const fs::path emb2 = root / "emb2.f32";
  boom_classify_stats st1{}, st2{};
  capi_run(model, input, out1, emb1, 0, 2, 2, 16, &st1);
  capi_run(model, input, out2, emb2, 0, 2, 2, 16, &st2);
  CHECK(st1.items == 5);
  CHECK(st1.cuda == 0);
  CHECK(st1.peak_device_bytes == 0);
  CHECK(st1.seconds > 0.0);
  CHECK(st2.items == 5);
  const std::string text1 = read_text(out1);
  const std::string text2 = read_text(out2);
  CHECK(text1 == text2);
  CHECK(read_text(emb1) == read_text(emb2));
  auto lines = split_lines(text1);
  CHECK(lines.size() == 5);
  for (const auto& line : lines) check_sexpr_line(line, 2);
  CHECK(fs::file_size(emb1) == uintmax_t(5 * 1024 * 4));
  const std::string emb = read_text(emb1);
  for (size_t i = 0; i < emb.size(); i += 4) {
    uint32_t u = 0;
    std::memcpy(&u, emb.data() + i, 4);
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    CHECK(std::isfinite(v));
  }
  // Default options (top_k = 1) omit alternatives.
  const fs::path out_default = root / "out_default.sexp";
  const fs::path emb_default = root / "emb_default.f32";
  boom_classify_stats st3{};
  capi_run(model, input, out_default, emb_default, 0, 32, 1, 0, &st3);
  for (const auto& line : split_lines(read_text(out_default)))
    check_sexpr_line(line, 0);
  // Error paths: missing model dir and null arguments are clean binding/weight
  // failures, not crashes.
  boom_classify_model* bad = nullptr;
  boom_error* err = nullptr;
  boom_status st = boom_classify_model_load("/nonexistent/classifier", nullptr,
                                            0, &bad, &err);
  CHECK(st != BOOM_OK && bad == nullptr);
  if (err) boom_error_free(err);
  err = nullptr;
  st = boom_classify_run(nullptr, input.c_str(), out_default.c_str(), nullptr,
                         nullptr, nullptr, &err);
  CHECK(st == BOOM_ERR_BINDING);
  if (err) boom_error_free(err);
}

void test_cuda(const fs::path& root, const fs::path& model) {
  auto free_b = sonicboom::classify::cuda_free_bytes();
  if (!free_b) {
    const std::string& msg = free_b.error();
    if (msg.find("without CUDA") != std::string::npos) {
      int64_t bytes = 0;
      boom_error* err = nullptr;
      boom_status st = boom_classify_free_vram(&bytes, &err);
      CHECK(st == BOOM_ERR_UNSUPPORTED);
      if (err) boom_error_free(err);
      boom_classify_model* m = nullptr;
      err = nullptr;
      st = boom_classify_model_load(model.c_str(), nullptr, 1, &m, &err);
      CHECK(st == BOOM_ERR_UNSUPPORTED && m == nullptr);
      if (err) boom_error_free(err);
      std::cout << "cuda: skipped (built without CUDA; UNSUPPORTED verified)\n";
    } else {
      std::cout << "cuda: skipped (" << msg << ")\n";
    }
    return;
  }
  CHECK(*free_b > 0);
  int64_t capi_free = 0;
  boom_error* err = nullptr;
  CHECK(boom_classify_free_vram(&capi_free, &err) == BOOM_OK);
  if (err) boom_error_free(err);
  CHECK(capi_free > 0);

  const fs::path input = root / "input.jsonl";
  const fs::path out1 = root / "cuda1.sexp";
  const fs::path out2 = root / "cuda2.sexp";
  const fs::path emb1 = root / "cuda1.f32";
  const fs::path emb2 = root / "cuda2.f32";
  boom_classify_stats st1{}, st2{};
  capi_run(model, input, out1, emb1, 1, 2, 2, 16, &st1);
  capi_run(model, input, out2, emb2, 1, 2, 2, 16, &st2);
  CHECK(st1.items == 5);
  CHECK(st1.cuda == 1);
  CHECK(st1.peak_device_bytes > 0);
  CHECK(st2.cuda == 1);
  CHECK(read_text(out1) == read_text(out2));
  CHECK(read_text(emb1) == read_text(emb2));
  for (const auto& line : split_lines(read_text(out1)))
    check_sexpr_line(line, 2);
  CHECK(fs::file_size(emb1) == uintmax_t(5 * 1024 * 4));
  std::cout << "cuda tiny: 5 items batch=2 peak_mb="
            << (st1.peak_device_bytes / (1024 * 1024)) << " repeat identical\n";
}

// Construct (or reuse) the real bge-m3 synthetic multi-head merged model from
// Part 2 and run a batch-32 max-tokens-512 inference smoke through the C ABI.
void test_bge_smoke(const fs::path& root, const fs::path& base) {
  if (!fs::exists(base / "tokenizer.json") || !fs::exists(base / "config.json")) {
    std::cout << "bge-m3 smoke: skipped (base model not found at " << base
              << ")\n";
    return;
  }
  auto free_b = sonicboom::classify::cuda_free_bytes();
  if (!free_b) {
    std::cout << "bge-m3 smoke: skipped (no CUDA device)\n";
    return;
  }
  const fs::path work = root / "bge";
  fs::create_directories(work);
  const fs::path labels = work / "labels.scm";
  write_file(labels, R"SCM((labels
  (name bge-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 512)
  (heads
    (topic (alpha beta gamma) (temperature 1.0))
    (sentiment (pos neg) (temperature 1.0))))
)SCM");
  const fs::path train = work / "train.jsonl";
  write_file(train,
             "{\"id\":\"s1\",\"text\":\"alpha beta\",\"labels\":{\"topic\":\"alpha\",\"sentiment\":\"pos\"}}\n"
             "{\"id\":\"s2\",\"text\":\"beta gamma\",\"labels\":{\"topic\":\"beta\",\"sentiment\":\"neg\"}}\n"
             "{\"id\":\"s3\",\"text\":\"gamma alpha\",\"labels\":{\"topic\":\"gamma\",\"sentiment\":\"pos\"}}\n"
             "{\"id\":\"s4\",\"text\":\"alpha gamma\",\"labels\":{\"topic\":\"alpha\",\"sentiment\":\"neg\"}}\n");
  const fs::path merged = work / "merged";
  if (!fs::exists(merged / "model.safetensors") ||
      !fs::exists(merged / "labels.scm")) {
    sonicboom::classify::TrainConfig tc;
    tc.model_dir = base;
    tc.labels_path = labels;
    tc.train_data = train;
    tc.calib_data = train;
    tc.out_dir = merged;
    tc.lora_rank = 8;
    tc.lora_alpha = 16.0;
    tc.epochs = 1;
    tc.batch_size = 2;
    tc.grad_accum = 1;
    tc.lr = 2e-4;
    tc.seed = 42;
    tc.use_cuda = true;
    tc.max_tokens = 512;
    auto r = sonicboom::classify::run_classify_train(tc);
    if (!r) std::cerr << "bge smoke train error: " << r.error() << "\n";
    CHECK(r.has_value());
  }
  // 40 records exercise batch 32 (32 + 8).
  const fs::path input = work / "input40.jsonl";
  {
    std::ostringstream os;
    for (int i = 0; i < 40; ++i) {
      os << "{\"id\":\"b" << i << "\",\"text\":\"sample alpha beta gamma "
         << i << "\",\"context\":\"context sample " << (i % 5) << "\"}\n";
    }
    write_file(input, os.str());
  }
  const fs::path out = work / "out40.sexp";
  const fs::path embed = work / "out40.f32";
  boom_classify_stats st{};
  capi_run(merged, input, out, embed, 1, 32, 1, 512, &st);
  CHECK(st.items == 40);
  CHECK(st.cuda == 1);
  CHECK(st.seconds > 0.0);
  CHECK(st.peak_device_bytes > 0);
  const int64_t kLimit = int64_t(7.5 * 1024.0 * 1024.0 * 1024.0);
  CHECK(st.peak_device_bytes < kLimit);
  auto lines = split_lines(read_text(out));
  CHECK(lines.size() == 40);
  for (const auto& line : lines) check_sexpr_line(line, 0, "bge-classifier");
  CHECK(fs::file_size(embed) == uintmax_t(40 * 1024 * 4));
  const double ips = double(st.items) / st.seconds;
  std::cout << "bge-m3 classify smoke: items=" << st.items
            << " batch=32 max_tokens=512 seconds=" << st.seconds
            << " items/s=" << ips << " peak_mb="
            << (st.peak_device_bytes / (1024 * 1024)) << "\n";
}

}  // namespace

int main() {
  try {
    const fs::path root = "/tmp/r46/classify";
    fs::create_directories(root);
    const fs::path model = root / "tiny1024";
    write_tiny_1024_model(model);
    write_input_jsonl(root / "input.jsonl");

    test_core_cpu(root, model);
    test_capi_cpu(root, model);
    test_cuda(root, model);
    fs::path base;
    if (const char* env = std::getenv("SONICBOOM_BGE_M3_DIR"))
      base = env;
    if (base.empty()) base = fs::path(SONICBOOM_SRC_DIR) / "models/bge-m3";
    test_bge_smoke(root, base);
    std::cout << "test_classify: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "test_classify: exception: " << e.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "test_classify: unknown exception\n";
    return 1;
  }
}
