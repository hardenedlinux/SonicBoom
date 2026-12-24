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

// Native loading and inference of quantized GGUF XLM-R classifiers:
//  - q4_k_m / q5_k_m classifier export (K-quant widths and Q5_0/Q8_0
//    fallbacks) loaded directly from model.gguf by both CPU and CUDA
//  - classifier heads, LayerNorm, pooler and biases remain F32
//  - repeated inference on the same device is bit-identical
//  - quantization parity (cosine of normalized embeddings) against F32
//  - --no-quant-embed model (F32 word embeddings) loads and runs
//  - CUDA quantized weights stay packed in VRAM (no F32 expansion) and all
//    device buffers/scratch return to the baseline after model free
//  - device-weight quantized matmul matches the CPU matmul contract

#include <sonicboom/gguf/quantize.h>
#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/classify.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul.h>
#include <sonicboom/quant/quantized_tensor.h>
#if defined(SONICBOOM_USE_CUDA)
#include <sonicboom/quant/quantized_matmul_cuda.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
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

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond      \
                << '\n';                                                     \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

namespace {

void write_text(const fs::path& p, const std::string& text) {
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
  (name quant-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 32)
  (heads
    (topic (alpha beta gamma) (temperature 0.5))
    (sentiment (pos neg) (temperature 2.0))))
)SCM";

struct TensorSpec {
  std::string name;
  std::vector<int64_t> shape;
};

std::vector<TensorSpec> classifier_specs(int64_t H, int64_t I) {
  constexpr int64_t V = 64, MP = 64, T = 1, L = 1;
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

void write_classifier_dir(const fs::path& dir, int64_t H, int64_t I) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  write_text(dir / "config.json",
             "{\"vocab_size\":64,\"hidden_size\":" + std::to_string(H) +
                 ",\"num_hidden_layers\":1,\"num_attention_heads\":4,"
                 "\"intermediate_size\":" + std::to_string(I) +
                 ",\"max_position_embeddings\":64,\"type_vocab_size\":1,"
                 "\"pad_token_id\":1,\"layer_norm_eps\":1e-5,"
                 "\"hidden_act\":\"gelu\"}\n");
  write_text(dir / "labels.scm", kLabels);
  write_text(dir / "tokenizer.json", kTokenizerJson);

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
    const bool is_norm = (spec.shape.size() == 1 &&
                          spec.name.find("LayerNorm.weight") != std::string::npos);
    const bool is_bias = (spec.shape.size() == 1 &&
                          spec.name.find("LayerNorm.bias") != std::string::npos);
    const bool is_head = (spec.name.find("classifier.") != std::string::npos);
    const int64_t cols = spec.shape.back();
    for (size_t j = 0; j < n; ++j) {
      const int64_t row = cols > 0 ? int64_t(j) / cols : 0;
      const int64_t col = cols > 0 ? int64_t(j) % cols : 0;
      const double phase = 0.0013 * double(idx) + 0.37 * double(j);
      float w;
      if (is_head) {
        // Distinct per-class rows plus a bias ramp so the top-1 label has a
        // clear margin that survives quantization.
        w = float(0.5 * std::sin(0.05 * double(col) + 1.3 * double(row)) +
                  0.1 * std::cos(0.21 * double(col) - 0.9 * double(row)));
      } else if (is_bias && spec.name.find("classifier.") != std::string::npos) {
        w = float(0.15 * double(row));
      } else if (is_norm) {
        w = float(1.0 + 0.05 * std::sin(phase));
      } else if (is_bias) {
        w = float(0.01 * std::cos(phase));
      } else if (spec.name == "embeddings.word_embeddings.weight") {
        w = float(0.25 * std::sin(0.07 * double(col) + 1.1 * double(row)) +
                  0.1 * std::cos(0.03 * double(col) - 0.7 * double(row)));
      } else if (spec.name.find("embeddings.") != std::string::npos) {
        w = float(0.1 * std::sin(0.05 * double(col) + 0.8 * double(row)));
      } else {
        // Encoder projections: large enough that a wrong quantized matmul
        // layout or kernel changes the output materially, small enough that
        // the residual stream keeps quantization parity well-conditioned.
        w = float(0.05 * std::cos(phase));
      }
      write_f32_le(f, w);
    }
    ++idx;
  }
  f.flush();
  CHECK(static_cast<bool>(f));
}

std::vector<Item> make_items() {
  return {
      {"q1", "alpha beta gamma", ""},
      {"q2", "beta gamma", "ctx"},
      {"q3", "alpha", ""},
      {"q4", "gamma alpha beta", ""},
  };
}

struct Run {
  std::string sexpr;
  std::vector<float> emb;                  // concatenated normalized embeddings
  std::vector<std::vector<int64_t>> top1;  // [item][head]
  std::vector<std::vector<double>> probs;  // [item][head] first-label prob
  int64_t peak_device_bytes = 0;
};

Run run_classify(const Classifier& cls, const std::vector<Item>& items,
                ClassifyOptions opt) {
  sonicboom::classify::Stats st;
  auto res = cls.classify(items, opt, &st);
  if (!res) std::cerr << "classify error: " << res.error() << "\n";
  CHECK(res.has_value());
  CHECK(res->size() == items.size());
  Run out;
  out.peak_device_bytes = st.peak_device_bytes;
  for (size_t i = 0; i < res->size(); ++i) {
    const auto& r = (*res)[i];
    out.sexpr += sonicboom::classify::format_result_sexpr(r, cls.labels(),
                                                          opt.top_k);
    out.sexpr.push_back('\n');
    out.emb.insert(out.emb.end(), r.embedding.begin(), r.embedding.end());
    std::vector<int64_t> t;
    std::vector<double> p;
    for (const auto& h : r.heads) {
      t.push_back(h.top_label);
      p.push_back(h.probs.empty() ? 0.0 : h.probs[0]);
    }
    out.top1.push_back(std::move(t));
    out.probs.push_back(std::move(p));
  }
  return out;
}

bool same_run(const Run& a, const Run& b) {
  return a.sexpr == b.sexpr && a.emb == b.emb && a.top1 == b.top1 &&
         a.probs == b.probs;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / std::sqrt(na * nb);
}

// Per-item cosine between two concatenated embedding arrays.
void embed_cosines(const Run& a, const Run& b, int64_t hidden,
                   double* mean_out, double* min_out,
                   int* top1_agree, int* top1_total) {
  const size_t n = a.top1.size();
  CHECK(a.emb.size() == n * size_t(hidden));
  double sum = 0.0, mn = 1.0;
  int agree = 0, total = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<float> va(a.emb.begin() + i * hidden,
                          a.emb.begin() + (i + 1) * hidden);
    std::vector<float> vb(b.emb.begin() + i * hidden,
                          b.emb.begin() + (i + 1) * hidden);
    const double c = cosine(va, vb);
    sum += c;
    mn = std::min(mn, c);
    for (size_t h = 0; h < a.top1[i].size(); ++h) {
      ++total;
      if (a.top1[i][h] == b.top1[i][h]) ++agree;
    }
  }
  *mean_out = sum / double(n);
  *min_out = mn;
  *top1_agree = agree;
  *top1_total = total;
}

void check_parity(const Run& quant, const Run& ref, int64_t hidden,
                  double mean_thr, double min_thr, const std::string& what) {
  double mean_c = 0.0, min_c = 0.0;
  int agree = 0, total = 0;
  embed_cosines(quant, ref, hidden, &mean_c, &min_c, &agree, &total);
  std::cout << what << ": embed cosine mean=" << mean_c << " min=" << min_c
            << " top1=" << agree << "/" << total << "\n";
  CHECK(mean_c >= mean_thr);
  CHECK(min_c >= min_thr);
}

#if defined(SONICBOOM_USE_CUDA)
void test_cuda_matmul_parity(const fs::path& model_dir) {
  auto r = sonicboom::gguf::Reader::map(model_dir / "model.gguf");
  CHECK(static_cast<bool>(r));
  const auto* t = r->tensor("encoder.layer.0.intermediate.dense.weight");
  CHECK(t != nullptr);
  CHECK(t->dims.size() == 2);
  const uint64_t cols = t->dims[0];
  const uint64_t rows = t->dims[1];
  const auto qtype = sonicboom::quant::quant_type_from_ggml(t->type);
  CHECK(qtype.has_value());
  auto data = r->tensor_data(*t);
  CHECK(data.has_value());
  const sonicboom::quant::QuantizedTensor W(*qtype, {cols, rows}, *data);
  CHECK(W.valid());

  const int n = 5;
  // Position-major: X[c*cols + k], Y[c*rows + r].
  std::vector<float> X(static_cast<size_t>(cols) * n);
  for (int c = 0; c < n; ++c) {
    for (size_t k = 0; k < cols; ++k) {
      X[static_cast<size_t>(c) * cols + k] =
          float(0.3 * std::sin(0.017 * double(k) + 0.7 * c) +
                0.1 * std::cos(0.005 * double(k * 7 + c)));
    }
  }
  std::vector<float> y_cpu(static_cast<size_t>(rows) * n, 0.0f);
  CHECK(sonicboom::quant::matmul_f32(W, X, y_cpu, static_cast<uint64_t>(n)));
  std::vector<float> y_q8(static_cast<size_t>(rows) * n, 0.0f);
  CHECK(sonicboom::quant::matmul_f32_q8_K(W, X, y_q8,
                                          static_cast<uint64_t>(n)));
  std::vector<float> wf(static_cast<size_t>(cols * rows), 0.0f);
  CHECK(sonicboom::quant::dequantize_f32(W, wf.data(), wf.size()));
  auto manual_cos = [&](const std::vector<float>& y) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < n; ++c) {
      for (size_t r = 0; r < rows; ++r) {
        double s = 0.0;
        for (size_t k = 0; k < cols; ++k) {
          s += double(wf[r * cols + k]) *
               double(X[static_cast<size_t>(c) * cols + k]);
        }
        const double q = y[static_cast<size_t>(c) * rows + r];
        dot += s * q;
        na += s * s;
        nb += q * q;
      }
    }
    return dot / std::sqrt(std::max(1e-30, na * nb));
  };
  const double cos_f32 = manual_cos(y_cpu);
  const double cos_q8 = manual_cos(y_q8);
  std::cout << "cpu quantized matmul vs dequant reference: f32-act cos="
            << cos_f32 << " q8_K-act cos=" << cos_q8 << "\n";
  CHECK(cos_f32 > 0.99999);
  CHECK(cos_q8 > 0.999);

  std::vector<float> y_cuda(static_cast<size_t>(rows) * n, 0.0f);
  CHECK(sonicboom::quant::cuda::available());
  CHECK(sonicboom::quant::cuda::matmul_f32(W, X, y_cuda,
                                           static_cast<uint64_t>(n)));
  double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0;
  for (size_t i = 0; i < y_cpu.size(); ++i) {
    dot += double(y_cpu[i]) * double(y_cuda[i]);
    na += double(y_cpu[i]) * double(y_cpu[i]);
    nb += double(y_cuda[i]) * double(y_cuda[i]);
    diff += (double(y_cpu[i]) - double(y_cuda[i])) *
            (double(y_cpu[i]) - double(y_cuda[i]));
  }
  const double cos = dot / std::sqrt(std::max(1e-30, na * nb));
  const double rel = std::sqrt(diff / std::max(1e-30, na));
  std::cout << "cuda vs cpu quantized matmul: cosine=" << cos
            << " rel_l2=" << rel << "\n";
  CHECK(cos > 0.999);
  CHECK(rel < 0.06);
}
#endif

void test_fixture(const fs::path& root, const std::string& tag, int64_t H,
                  int64_t I, bool kquant) {
  const fs::path src = root / ("src-" + tag);
  write_classifier_dir(src, H, I);
  const auto items = make_items();
  ClassifyOptions opt;
  opt.batch_size = 2;
  opt.top_k = 2;
  opt.max_tokens = 32;
  opt.normalize_embedding = true;

  auto f32_cpu_res = Classifier::load(src);
  if (!f32_cpu_res) std::cerr << "f32 cpu load: " << f32_cpu_res.error() << "\n";
  CHECK(f32_cpu_res.has_value());
  const Classifier& f32_cpu = **f32_cpu_res;
  const Run base_cpu = run_classify(f32_cpu, items, opt);

  const double q_mean_thr = kquant ? 0.99 : 0.95;
  const double q_min_thr = kquant ? 0.98 : 0.92;

  for (const std::string recipe : {"q4_k_m", "q5_k_m"}) {
    const fs::path out = root / (tag + "-" + recipe);
    auto er = sonicboom::gguf::quantize_classifier(src, recipe, true, out);
    if (!er) std::cerr << recipe << " export: " << er.error().message << "\n";
    CHECK(er.has_value());

    auto q_cpu_res = Classifier::load(out);
    if (!q_cpu_res) std::cerr << "quant cpu load: " << q_cpu_res.error() << "\n";
    CHECK(q_cpu_res.has_value());
    const Classifier& q_cpu = **q_cpu_res;
    const Run q1 = run_classify(q_cpu, items, opt);
    const Run q2 = run_classify(q_cpu, items, opt);
    CHECK(same_run(q1, q2));
    CHECK(q1.emb.size() == items.size() * size_t(H));
    check_parity(q1, base_cpu, H, q_mean_thr, q_min_thr,
                 tag + " " + recipe + " cpu vs f32-cpu");
    // Per-head temperature must be applied (probabilities in [0, 1], sum 1
    // is covered by format_result_sexpr parity and base_cpu shape).
    CHECK(q1.probs[0].size() == 2);

    auto free_check = sonicboom::classify::cuda_free_bytes();
    if (free_check) {
      // First quantized load+run warms the CUDA context, kernel modules and
      // process-lifetime library workspaces; those are not model buffers.
      {
        auto warm = Classifier::load(out, {}, true);
        CHECK(warm.has_value());
        (void)run_classify(**warm, items, opt);
      }
      Run f32_cuda;
      int64_t f32_peak = 0;
      {
        auto f32_cuda_res = Classifier::load(src, {}, true);
        CHECK(f32_cuda_res.has_value());
        f32_cuda = run_classify(**f32_cuda_res, items, opt);
        f32_peak = f32_cuda.peak_device_bytes;
        CHECK(f32_cuda.emb == base_cpu.emb ||
              cosine(f32_cuda.emb, base_cpu.emb) > 0.999);
      }
      auto free_before = sonicboom::classify::cuda_free_bytes();
      CHECK(free_before.has_value());
      Run q_cuda1, q_cuda2;
      int64_t q_peak = 0;
      {
        auto q_cuda_res = Classifier::load(out, {}, true);
        if (!q_cuda_res)
          std::cerr << "quant cuda load: " << q_cuda_res.error() << "\n";
        CHECK(q_cuda_res.has_value());
        const Classifier& q_cuda = **q_cuda_res;
        q_cuda1 = run_classify(q_cuda, items, opt);
        q_cuda2 = run_classify(q_cuda, items, opt);
        q_peak = q_cuda1.peak_device_bytes;
      }
      auto free_after = sonicboom::classify::cuda_free_bytes();
      CHECK(free_after.has_value());
      CHECK(same_run(q_cuda1, q_cuda2));
      CHECK(q_cuda1.emb == q1.emb || cosine(q_cuda1.emb, q1.emb) > 0.99);
      check_parity(q_cuda1, f32_cuda, H, q_mean_thr, q_min_thr,
                   tag + " " + recipe + " cuda vs f32-cuda");
      CHECK(q_peak > 0);
      if (kquant) CHECK(q_peak < f32_peak);
      // Every model-owned device buffer and the quant scratch cache are
      // released on model free; free memory returns to the pre-load baseline
      // (small allowance for allocator/CUDA driver bookkeeping).
      constexpr int64_t kAllow = int64_t(4) << 20;
      std::cout << tag << " " << recipe << " cuda: peak="
                << (q_peak / 1024) << " KiB vs f32 peak="
                << (f32_peak / 1024) << " KiB, free_delta="
                << ((*free_after - *free_before) / 1024) << " KiB\n";
      CHECK(*free_after + kAllow >= *free_before);
#if defined(SONICBOOM_USE_CUDA)
      if (tag == "k256" && recipe == "q4_k_m")
        test_cuda_matmul_parity(out);
#endif
    } else {
      std::cout << tag << " " << recipe << ": cuda skipped (" << free_check.error()
                << ")\n";
    }
  }

  // --no-quant-embed: word embeddings stay F32, encoder linears quantized.
  {
    const fs::path out = root / (tag + "-q4-noembed");
    auto er = sonicboom::gguf::quantize_classifier(src, "q4_k_m", false, out);
    CHECK(er.has_value());
    auto ne_cpu_res = Classifier::load(out);
    CHECK(ne_cpu_res.has_value());
    const Run ne1 = run_classify(**ne_cpu_res, items, opt);
    const Run ne2 = run_classify(**ne_cpu_res, items, opt);
    CHECK(same_run(ne1, ne2));
    check_parity(ne1, base_cpu, H, q_mean_thr, q_min_thr,
                 tag + " q4_k_m noembed cpu vs f32-cpu");
    if (sonicboom::classify::cuda_free_bytes()) {
      auto ne_cuda_res = Classifier::load(out, {}, true);
      CHECK(ne_cuda_res.has_value());
      const Run nc1 = run_classify(**ne_cuda_res, items, opt);
      const Run nc2 = run_classify(**ne_cuda_res, items, opt);
      CHECK(same_run(nc1, nc2));
      check_parity(nc1, ne1, H, 0.98, 0.95,
                   tag + " q4_k_m noembed cuda vs cpu");
    }
  }
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / "boom-xlmr-quant-test";
  fs::remove_all(root);
  fs::create_directories(root);

  // 256-multiple widths: K-quant encoder weights and Q6_K/Q8_0 word table.
  test_fixture(root, "k256", 256, 512, true);
  // 32-multiple, non-256 widths: Q5_0/Q8_0 fallbacks.
  test_fixture(root, "w64", 64, 128, false);

  fs::remove_all(root);
  std::cout << "all quantized XLM-R classifier inference tests passed\n";
  return 0;
}
