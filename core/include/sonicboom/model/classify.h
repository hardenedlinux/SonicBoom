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

#pragma once

// Generic multi-head classification over the native XLM-R encoder.
//
// A model directory holds the encoder (model.safetensors + config.json), the
// XLM-R tokenizer (tokenizer.json), the multi-head label specification
// (labels.scm), and one linear head per label list stored as
// `classifier.<head>.weight` [num_labels, hidden] and
// `classifier.<head>.bias` [num_labels].
//
// Layer 2: plain C++ types only.

#include <sonicboom/model/xlmr.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonicboom::classify {

struct HeadSpec {
  std::string name;
  std::vector<std::string> labels;  // order defines logit index order
  double temperature = 1.0;
};

struct LabelsSpec {
  std::string name = "classifier";
  int64_t schema = 1;
  std::string build = "1.0";
  int64_t max_tokens = 512;
  std::vector<HeadSpec> heads;
};

// Generic labels.scm parser/writer. The file is an S-expression:
//
//   (labels
//     (name my-classifier)
//     (schema 1)
//     (build "2027.01")
//     (max-tokens 512)
//     (heads
//       (head_a (lbl1 lbl2 lbl3) (temperature 1.0))
//       (head_b (yes no)         (temperature 1.0))))
std::expected<LabelsSpec, std::string> parse_labels(std::string_view text);
std::expected<LabelsSpec, std::string> load_labels(
    const std::filesystem::path& path);
std::string format_labels(const LabelsSpec& spec);

// Input JSONL records. Extra fields are ignored. `context` is optional and
// defaults to "".
struct Item {
  std::string id;
  std::string text;
  std::string context;
};

std::expected<std::vector<Item>, std::string> read_items_jsonl(
    const std::filesystem::path& path);

// Labeled JSONL records:
//   {"id":"...","text":"...","context":"...","labels":{"head":"label",...}}
// A null, missing or empty-label field becomes -1 (masked) for that head.
struct Sample {
  std::string id;
  std::string text;
  std::string context;
  std::vector<int32_t> labels;  // per head; -1 = null/missing
};

std::expected<std::vector<Sample>, std::string> read_labeled_jsonl(
    const std::filesystem::path& path, const LabelsSpec& spec);

struct ClassifyOptions {
  int64_t batch_size = 32;
  int64_t top_k = 1;
  // 0 selects the labels.scm max-tokens value.
  int64_t max_tokens = 0;
  bool normalize_embedding = true;
};

struct HeadResult {
  int64_t top_label = 0;
  double top_prob = 0.0;
  // (label index, probability) alternatives sorted by decreasing probability
  // (ties broken by label index), up to top_k - 1 entries.
  std::vector<std::pair<int64_t, double>> alts;
  // Full probability distribution, index order of HeadSpec::labels.
  std::vector<double> probs;
};

struct Result {
  std::string id;
  std::vector<HeadResult> heads;
  std::vector<float> embedding;  // 1024-dim (hidden_size) float32
  std::vector<float> pooled;     // raw pre-temperature CLS representation
};

struct Stats {
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool cuda = false;
};

class Classifier {
 public:
  // Load a complete classifier model directory. `labels_path` overrides
  // <model_dir>/labels.scm when non-empty. `use_cuda` selects the CUDA XLM-R
  // backend (F32); the CPU backend is always F32.
  static std::expected<std::unique_ptr<Classifier>, std::string> load(
      const std::filesystem::path& model_dir,
      const std::filesystem::path& labels_path = {},
      bool use_cuda = false);

  Classifier(const Classifier&) = delete;
  Classifier& operator=(const Classifier&) = delete;
  ~Classifier();

  const LabelsSpec& labels() const noexcept;
  const xlmr::Config& config() const noexcept;
  const std::filesystem::path& model_dir() const noexcept;
  bool uses_cuda() const noexcept;

  // Classify items in input order. Each batch is padded to its own maximum
  // length; results do not depend on batch composition beyond floating-point
  // matrix-multiply order.
  std::expected<std::vector<Result>, std::string> classify(
      const std::vector<Item>& items, const ClassifyOptions& options = {},
      Stats* stats = nullptr) const;

  // Raw logits and unnormalized CLS pooled vectors, mainly for calibration
  // and merge-equivalence verification.
  std::expected<void, std::string> logits(
      const std::vector<Item>& items, int64_t batch_size,
      int64_t max_tokens,
      std::vector<std::vector<std::vector<double>>>* logits_out,
      std::vector<std::vector<float>>* pooled_out,
      Stats* stats = nullptr) const;

 private:
  Classifier();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Free device memory in bytes, or an error when the build has no CUDA or no
// usable device. Used for the pre-load VRAM admission check.
std::expected<int64_t, std::string> cuda_free_bytes();

// Scheme string escaping with surrounding double quotes.
std::string scheme_quote(std::string_view text);

// One output line for the S-expression result format:
//   (item "id" (model NAME SCHEMA "BUILD") (head LABEL P 0.91) ...)
// `top_k` adds up to top_k - 1 (alt LABEL P) entries per head.
std::string format_result_sexpr(const Result& result, const LabelsSpec& spec,
                                int64_t top_k);

}  // namespace sonicboom::classify
