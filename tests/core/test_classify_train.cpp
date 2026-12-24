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

// Multi-head XLM-R classification LoRA training:
//  - masked per-head loss: an all-null head gets exactly zero gradient and no
//    parameter update,
//  - multi-head training loss decreases on a tiny synthetic model (CPU),
//  - held-out temperature calibration never raises NLL and is written into
//    labels.scm,
//  - the merged directory reproduces pre-merge LoRA logits,
//  - same-seed runs are byte-identical,
//  - CUDA training on the tiny model (when available),
//  - real bge-m3 synthetic JSONL 2-step smoke at max-tokens 512 on CUDA
//    recording peak VRAM (< 7.5 GiB).
// Skips (exit 77) when the bge-m3 model directory is not present.

#include <sonicboom/model/classify.h>
#include <sonicboom/model/classify_train.h>
#include <sonicboom/model/xlmr.h>

#include "../../core/src/model/classify_train_cuda.h"
#include "../../core/src/model/classify_train_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using sonicboom::classify::ClassifyOptions;
using sonicboom::classify::Classifier;
using sonicboom::classify::Item;
using sonicboom::classify::LabelsSpec;
using sonicboom::classify::TrainConfig;
using sonicboom::classify::TrainReport;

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

std::string write_file(const fs::path& p, const std::string& text) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << text;
  CHECK(static_cast<bool>(out));
  (void)read_text(p);
  return p.string();
}

void write_f32_le(std::ofstream& out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  char b[4] = {char(u & 0xFF), char((u >> 8) & 0xFF),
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

void write_small_classifier_model(const fs::path& dir) {
  fs::create_directories(dir);
  const int64_t V = 64, H = 16, L = 2, I = 32, MP = 32, T = 1;
  write_file(dir / "config.json",
             "{\"vocab_size\":64,\"hidden_size\":16,\"num_hidden_layers\":2,"
             "\"num_attention_heads\":2,\"intermediate_size\":32,"
             "\"max_position_embeddings\":32,\"type_vocab_size\":1,"
             "\"pad_token_id\":1,\"layer_norm_eps\":1e-5,"
             "\"hidden_act\":\"gelu\"}\n");
  write_file(dir / "tokenizer.json", kTokenizerJson);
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

const char* kLabelsBoth = R"SCM((labels
  (name test-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 16)
  (heads
    (topic (alpha beta gamma) (temperature 1.0))
    (sentiment (pos neg) (temperature 1.0))))
)SCM";

std::string jsonl_line(const std::string& id, const std::string& text,
                       const std::string& topic, const std::string& sentiment) {
  // sentiment/topic empty string renders null.
  std::ostringstream os;
  os << "{\"id\":\"" << id << "\",\"text\":\"" << text
     << "\",\"labels\":{\"topic\":";
  if (topic.empty()) os << "null"; else os << "\"" << topic << "\"";
  os << ",\"sentiment\":";
  if (sentiment.empty()) os << "null"; else os << "\"" << sentiment << "\"";
  os << "}}\n";
  return os.str();
}

TrainConfig base_config(const fs::path& model, const fs::path& labels,
                        const fs::path& train, const fs::path& calib,
                        const fs::path& out) {
  TrainConfig c;
  c.model_dir = model;
  c.labels_path = labels;
  c.train_data = train;
  c.calib_data = calib;
  c.out_dir = out;
  c.lora_rank = 4;
  c.lora_alpha = 8.0;
  c.epochs = 3;
  c.batch_size = 4;
  c.grad_accum = 1;
  c.lr = 5e-3;
  c.seed = 7;
  c.use_cuda = false;
  c.max_tokens = 16;
  return c;
}

void check_report_basic(const TrainReport& r) {
  CHECK(r.steps > 0);
  CHECK(r.micro_steps >= r.steps);
  CHECK(std::isfinite(r.first_loss));
  CHECK(std::isfinite(r.final_loss));
  CHECK(r.seconds > 0.0);
  CHECK(r.temperatures.size() == 2);
  for (double t : r.temperatures) CHECK(std::isfinite(t) && t > 0.0);
}

void test_masked_head(const fs::path& root, const fs::path& model,
                      const fs::path& labels) {
  const fs::path dir = root / "masked";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path train = dir / "train.jsonl";
  std::string body;
  body += jsonl_line("m1", "alpha input", "alpha", "");
  body += jsonl_line("m2", "beta input", "beta", "");
  body += jsonl_line("m3", "gamma input", "gamma", "");
  body += jsonl_line("m4", "alpha beta", "alpha", "");
  write_file(train, body);
  TrainConfig c = base_config(model, labels, train, train, dir / "out");
  c.epochs = 1;
  c.batch_size = 2;
  auto r = sonicboom::classify::run_classify_train(c);
  if (!r) std::cerr << "masked run error: " << r.error() << "\n";
  CHECK(r.has_value());
  check_report_basic(*r);
  CHECK(r->first_batch_head_grad_max.size() == 2);
  CHECK(r->first_batch_head_grad_max[0] > 0.0);
  CHECK(r->first_batch_head_grad_max[1] == 0.0);
  CHECK(r->head_update_steps[0] > 0);
  CHECK(r->head_update_steps[1] == 0);
  std::cout << "masked head: grad_max=" << r->first_batch_head_grad_max[1]
            << " update_steps=" << r->head_update_steps[1] << "\n";
}

void check_merge_equivalence(const fs::path& out_dir,
                             const TrainReport& r,
                             const std::vector<Item>& calib_items,
                             double tol) {
  auto cls = Classifier::load(out_dir);
  if (!cls) std::cerr << "load merged error: " << cls.error() << "\n";
  CHECK(cls.has_value());
  std::vector<std::vector<std::vector<double>>> logits;
  std::vector<std::vector<float>> pooled;
  auto lr = (*cls)->logits(calib_items, 2, 16, &logits, &pooled, nullptr);
  if (!lr) std::cerr << "merged logits error: " << lr.error() << "\n";
  CHECK(lr.has_value());
  CHECK(logits.size() == r.premerge_logits.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    CHECK(logits[i].size() == r.premerge_logits[i].size());
    for (size_t h = 0; h < logits[i].size(); ++h) {
      CHECK(logits[i][h].size() == r.premerge_logits[i][h].size());
      for (size_t l = 0; l < logits[i][h].size(); ++l) {
        max_diff = std::max(max_diff,
                            std::fabs(logits[i][h][l] -
                                      r.premerge_logits[i][h][l]));
      }
    }
    CHECK(pooled[i].size() == r.premerge_pooled[i].size());
    for (size_t d = 0; d < pooled[i].size(); ++d) {
      max_diff = std::max(max_diff, std::fabs(static_cast<double>(
                                        pooled[i][d] - r.premerge_pooled[i][d])));
    }
  }
  std::cout << "merge equivalence max_abs_diff=" << max_diff << "\n";
  CHECK(max_diff < tol);
}

void test_multihead_cpu(const fs::path& root, const fs::path& model,
                        const fs::path& labels) {
  const fs::path dir = root / "cpu";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path train = dir / "train.jsonl";
  const fs::path calib = dir / "calib.jsonl";
  std::string body;
  body += jsonl_line("t1", "alpha", "alpha", "pos");
  body += jsonl_line("t2", "beta", "beta", "neg");
  body += jsonl_line("t3", "gamma", "gamma", "pos");
  body += jsonl_line("t4", "alpha beta", "alpha", "pos");
  body += jsonl_line("t5", "beta gamma", "beta", "neg");
  body += jsonl_line("t6", "gamma alpha", "gamma", "neg");
  body += jsonl_line("t7", "alpha gamma", "alpha", "");
  body += jsonl_line("t8", "beta alpha", "beta", "");
  write_file(train, body);
  std::string cbody;
  cbody += jsonl_line("c1", "alpha gamma", "alpha", "pos");
  cbody += jsonl_line("c2", "beta alpha", "beta", "neg");
  cbody += jsonl_line("c3", "gamma beta", "gamma", "pos");
  cbody += jsonl_line("c4", "alpha", "alpha", "");
  write_file(calib, cbody);

  const fs::path out = dir / "out";
  TrainConfig c = base_config(model, labels, train, calib, out);
  c.epochs = 4;
  c.batch_size = 4;
  c.grad_accum = 1;
  c.lr = 1e-2;
  std::vector<std::string> logs;
  c.log = [&](const std::string& line) { logs.push_back(line); };
  auto r = sonicboom::classify::run_classify_train(c);
  if (!r) std::cerr << "cpu run error: " << r.error() << "\n";
  CHECK(r.has_value());
  check_report_basic(*r);
  std::cout << "cpu train: steps=" << r->steps << " loss " << r->first_loss
            << " -> " << r->final_loss << " secs=" << r->seconds << "\n";
  CHECK(r->final_loss < r->first_loss);
  CHECK(r->head_update_steps[0] > 0 && r->head_update_steps[1] > 0);
  CHECK(r->before.size() == 2 && r->after.size() == 2);
  bool found_calib_line = false;
  for (size_t h = 0; h < 2; ++h) {
    CHECK(r->after[h].nll <= r->before[h].nll + 1e-9);
  }
  for (const std::string& line : logs) {
    if (line.find("calibration head=") == 0) found_calib_line = true;
  }
  CHECK(found_calib_line);
  CHECK(r->report_lines.size() == 2);

  // labels.scm carries the fitted per-head temperatures.
  CHECK(fs::exists(out / "model.safetensors"));
  CHECK(fs::exists(out / "config.json"));
  CHECK(fs::exists(out / "tokenizer.json"));
  CHECK(fs::exists(out / "labels.scm"));
  auto spec = sonicboom::classify::load_labels(out / "labels.scm");
  CHECK(spec.has_value());
  CHECK(spec->name == "test-classifier");
  CHECK(spec->heads.size() == 2);
  CHECK(spec->heads[0].name == "topic");
  CHECK(spec->heads[1].name == "sentiment");
  CHECK(std::fabs(spec->heads[0].temperature - r->temperatures[0]) < 1e-6);
  CHECK(std::fabs(spec->heads[1].temperature - r->temperatures[1]) < 1e-6);

  std::vector<Item> calib_items;
  for (int i = 0; i < 4; ++i) {
    Item it;
    it.id = "c" + std::to_string(i + 1);
    static const char* kTexts[4] = {"alpha gamma", "beta alpha",
                                    "gamma beta", "alpha"};
    it.text = kTexts[i];
    calib_items.push_back(it);
  }
  check_merge_equivalence(out, *r, calib_items, 3e-3);

  // Same-seed determinism: identical merged bytes and labels.
  const fs::path out2 = dir / "out2";
  TrainConfig c2 = c;
  c2.out_dir = out2;
  auto r2 = sonicboom::classify::run_classify_train(c2);
  CHECK(r2.has_value());
  CHECK(r2->steps == r->steps);
  CHECK(r2->first_loss == r->first_loss);
  CHECK(r2->final_loss == r->final_loss);
  CHECK(read_text(out / "model.safetensors") ==
        read_text(out2 / "model.safetensors"));
  CHECK(read_text(out / "labels.scm") == read_text(out2 / "labels.scm"));
  CHECK(read_text(out / "model.safetensors").size() > 1024);
  std::cout << "cpu merge + calibration + determinism: PASS\n";
}

void test_cuda_small(const fs::path& root, const fs::path& model,
                     const fs::path& labels) {
  if (!sonicboom::xlmr::cuda_available()) {
    std::cout << "cuda small: skipped (no CUDA in build/device)\n";
    return;
  }
#if defined(SONICBOOM_USE_CUDA)
  {
    std::string perr;
    const bool ok =
        sonicboom::classify::detail::cuda_attention_parity_check(&perr);
    if (!ok) std::cerr << "attention parity error: " << perr << "\n";
    CHECK(ok);
    std::cout << "cuda attention parity: PASS\n";
  }
#endif
  const fs::path dir = root / "cuda";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path train = dir / "train.jsonl";
  std::string body;
  body += jsonl_line("t1", "alpha", "alpha", "pos");
  body += jsonl_line("t2", "beta", "beta", "neg");
  body += jsonl_line("t3", "gamma", "gamma", "pos");
  body += jsonl_line("t4", "alpha beta", "alpha", "neg");
  write_file(train, body);
  const fs::path out = dir / "out";
  TrainConfig c = base_config(model, labels, train, train, out);
  c.epochs = 4;
  c.batch_size = 4;
  c.grad_accum = 1;
  c.lr = 5e-3;
  c.use_cuda = true;
  auto r = sonicboom::classify::run_classify_train(c);
  if (!r) std::cerr << "cuda run error: " << r.error() << "\n";
  CHECK(r.has_value());
  CHECK(r->cuda);
  CHECK(r->peak_device_bytes > 0);
  CHECK(r->steps == 4);
  CHECK(std::isfinite(r->final_loss));
  CHECK(r->final_loss < r->first_loss);
  CHECK(r->head_update_steps[0] > 0 && r->head_update_steps[1] > 0);
  for (size_t h = 0; h < 2; ++h)
    CHECK(r->after[h].nll <= r->before[h].nll + 1e-9);
  std::vector<Item> items;
  for (int i = 0; i < 4; ++i) {
    Item it;
    it.id = "t" + std::to_string(i + 1);
    static const char* kTexts[4] = {"alpha", "beta", "gamma", "alpha beta"};
    it.text = kTexts[i];
    items.push_back(it);
  }
  check_merge_equivalence(out, *r, items, 5e-3);
  // GPU repeat determinism at the logit level.
  const fs::path out2 = dir / "out2";
  TrainConfig c2 = c;
  c2.out_dir = out2;
  auto r2 = sonicboom::classify::run_classify_train(c2);
  CHECK(r2.has_value());
  CHECK(r2->steps == r->steps);
  CHECK(r2->first_loss == r->first_loss);
  CHECK(r2->final_loss == r->final_loss);
  CHECK(r2->premerge_logits.size() == r->premerge_logits.size());
  double max_d = 0.0;
  for (size_t i = 0; i < r->premerge_logits.size(); ++i)
    for (size_t h = 0; h < r->premerge_logits[i].size(); ++h)
      for (size_t l = 0; l < r->premerge_logits[i][h].size(); ++l)
        max_d = std::max(max_d, std::fabs(r->premerge_logits[i][h][l] -
                                          r2->premerge_logits[i][h][l]));
  CHECK(max_d == 0.0);
  std::cout << "cuda small: steps=" << r->steps << " loss " << r->first_loss
            << " -> " << r->final_loss
            << " peak_mb=" << (r->peak_device_bytes / (1024 * 1024))
            << " repeat_max_diff=" << max_d << "\n";
  // Masked head: no sentiment labels => zero grad, zero AdamW updates.
  const fs::path mdir = dir / "masked";
  fs::create_directories(mdir);
  const fs::path mtrain = mdir / "train.jsonl";
  std::string mbody;
  mbody += jsonl_line("m1", "alpha input", "alpha", "");
  mbody += jsonl_line("m2", "beta input", "beta", "");
  mbody += jsonl_line("m3", "gamma input", "gamma", "");
  mbody += jsonl_line("m4", "alpha beta", "alpha", "");
  write_file(mtrain, mbody);
  TrainConfig mc = base_config(model, labels, mtrain, mtrain, mdir / "out");
  mc.epochs = 1;
  mc.batch_size = 2;
  mc.use_cuda = true;
  auto mr = sonicboom::classify::run_classify_train(mc);
  if (!mr) std::cerr << "cuda masked run error: " << mr.error() << "\n";
  CHECK(mr.has_value());
  CHECK(mr->cuda);
  CHECK(mr->first_batch_head_grad_max.size() == 2);
  CHECK(mr->first_batch_head_grad_max[0] > 0.0);
  CHECK(mr->first_batch_head_grad_max[1] == 0.0);
  CHECK(mr->head_update_steps[0] > 0);
  CHECK(mr->head_update_steps[1] == 0);
  std::cout << "cuda masked head: grad_max="
            << mr->first_batch_head_grad_max[1]
            << " update_steps=" << mr->head_update_steps[1] << "\n";
}

void test_bge_smoke(const fs::path& root, const fs::path& model_dir) {
  if (!sonicboom::xlmr::cuda_available()) {
    std::cout << "bge-m3 smoke: skipped (no CUDA in build/device)\n";
    return;
  }
  const fs::path dir = root / "bge";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path labels = dir / "labels.scm";
  write_file(labels, R"SCM((labels
  (name bge-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 512)
  (heads
    (topic (alpha beta) (temperature 1.0))
    (sentiment (pos neg) (temperature 1.0)))
)
)SCM");
  const fs::path jsonl = dir / "train.jsonl";
  std::ofstream out(jsonl, std::ios::binary);
  auto esc = [](const std::string& s) {
    std::string o;
    for (char c : s) {
      if (c == '"' || c == '\\') o.push_back('\\');
      o.push_back(c);
    }
    return o;
  };
  const struct {
    const char* id;
    const char* text;
    const char* context;
    const char* topic;
    const char* sent;
  } rows[4] = {
      {"b1", "这是一条测试文本。", "上下文一", "alpha", "pos"},
      {"b2", "Another short English sentence.", "context b", "beta", "neg"},
      {"b3", "混合 mixed 文本 text test.", "", "alpha", "neg"},
      {"b4", "Final sentence for the smoke run.", "", "beta", "pos"},
  };
  for (const auto& row : rows) {
    out << "{\"id\":\"" << row.id << "\",\"text\":\"" << esc(row.text)
        << "\",\"context\":\"" << esc(row.context) << "\",\"labels\":{\"topic\":\""
        << row.topic << "\",\"sentiment\":\"" << row.sent << "\"}}\n";
  }
  out.flush();
  CHECK(static_cast<bool>(out));
  const fs::path outdir = dir / "out";
  TrainConfig c;
  c.model_dir = model_dir;
  c.labels_path = labels;
  c.train_data = jsonl;
  c.calib_data = jsonl;
  c.out_dir = outdir;
  c.lora_rank = 8;
  c.lora_alpha = 16.0;
  c.epochs = 1;
  c.batch_size = 2;
  c.grad_accum = 1;
  c.lr = 2e-4;
  c.seed = 42;
  c.use_cuda = true;
  c.max_tokens = 512;
  auto r = sonicboom::classify::run_classify_train(c);
  if (!r) std::cerr << "bge smoke error: " << r.error() << "\n";
  CHECK(r.has_value());
  CHECK(r->cuda);
  CHECK(r->steps == 2);
  CHECK(r->peak_device_bytes > 0);
  const int64_t kLimit = int64_t(7.5 * 1024.0 * 1024.0 * 1024.0);
  CHECK(r->peak_device_bytes < kLimit);
  CHECK(std::isfinite(r->final_loss));
  CHECK(fs::exists(outdir / "model.safetensors"));
  CHECK(fs::exists(outdir / "labels.scm"));
  std::cout << "bge-m3 smoke: steps=" << r->steps << " loss " << r->first_loss
            << " -> " << r->final_loss << " wall=" << r->seconds
            << "s peak_mb=" << (r->peak_device_bytes / (1024 * 1024))
            << " (\"" << r->temperatures[0] << "\",\""
            << r->temperatures[1] << "\")\n";
}

void test_temperature_clamp() {
  using sonicboom::classify::detail::fit_temperature;
  sonicboom::classify::LabelsSpec spec;
  sonicboom::classify::HeadSpec head;
  head.name = "topic";
  head.labels = {"alpha", "beta"};
  spec.heads.push_back(head);

  // High-separation head: every sample is classified correctly but with a
  // modest margin, so the unconstrained NLL optimum collapses toward 0.
  std::vector<sonicboom::classify::Sample> samples;
  sonicboom::classify::detail::Logits logits;
  for (int i = 0; i < 32; ++i) {
    const int32_t y = i % 2;
    sonicboom::classify::Sample s;
    s.labels = {y};
    samples.push_back(s);
    const double z_correct = 0.7;
    const double z_wrong = 0.0;
    logits.push_back({y == 0 ? std::vector<double>{z_correct, z_wrong}
                             : std::vector<double>{z_wrong, z_correct}});
  }
  const double T = fit_temperature(logits, samples, spec, 0);
  CHECK(std::isfinite(T));
  CHECK(T >= 0.25 - 1e-12);
  CHECK(T <= 5.0 + 1e-12);
  CHECK(T < 0.5);  // clamped at the lower bound rather than 0.01
  CHECK(std::fabs(T - 0.25) < 1e-9);

  // Flat logits: calibration must not improve NLL, so T stays 1.0.
  sonicboom::classify::detail::Logits flat;
  std::vector<sonicboom::classify::Sample> flat_samples;
  for (int i = 0; i < 8; ++i) {
    sonicboom::classify::Sample s;
    s.labels = {i % 2};
    flat_samples.push_back(s);
    flat.push_back({{0.0, 0.0}});
  }
  const double T_flat = fit_temperature(flat, flat_samples, spec, 0);
  CHECK(std::isfinite(T_flat));
  CHECK(T_flat >= 0.25 && T_flat <= 5.0);
  CHECK(std::fabs(T_flat - 1.0) < 1e-9);
}

}  // namespace

int main() {
  test_temperature_clamp();
  fs::path model_dir;
  if (const char* env = std::getenv("SONICBOOM_BGE_M3_DIR"))
    model_dir = env;
  if (model_dir.empty())
    model_dir = fs::path(SONICBOOM_SRC_DIR) / "models/bge-m3";
  if (!fs::exists(model_dir / "tokenizer.json") ||
      !fs::exists(model_dir / "config.json")) {
    std::cerr << "skip: bge-m3 model not found at " << model_dir << "\n";
    return 77;
  }
  const fs::path root = "/tmp/r46/classify_train";
  fs::create_directories(root);
  const fs::path model = root / "tiny_model";
  fs::remove_all(model);
  write_small_classifier_model(model);
  const fs::path labels = root / "labels.scm";
  write_file(labels, kLabelsBoth);

  test_masked_head(root, model, labels);
  test_multihead_cpu(root, model, labels);
  test_cuda_small(root, model, labels);
  test_bge_smoke(root, model_dir);
  std::cout << "test_classify_train: PASS\n";
  return 0;
}
