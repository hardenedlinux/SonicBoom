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

// Shared internals of the XLM-R multi-head classifier, CPU/CUDA LoRA trainer,
// calibration and merge writer. Layer 2: plain C++ types only.

#include <sonicboom/model/classify.h>
#include <sonicboom/model/classify_train.h>
#include <sonicboom/model/xlmr.h>
#include <sonicboom/vocab/xlmr_tokenizer.h>

#include "xlmr_internal.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace sonicboom::classify::detail {

// Deterministic SplitMix64 stream used for parameter initialization and
// dataset order; independent of the standard library distributions.
struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next_u64();
  double uniform();       // [0, 1)
  float normal(float sigma);
};

struct LoRASlot {
  int64_t layer = 0;
  int proj = 0;  // 0=q, 1=k, 2=v, 3=o
  int64_t in = 0;
  int64_t out = 0;
  int64_t rank = 0;
  int64_t a_offset = 0;
  int64_t b_offset = 0;
};

struct HeadSlot {
  int head = 0;
  int64_t num_labels = 0;
  int64_t hidden = 0;
  int64_t w_offset = 0;
  int64_t b_offset = 0;
};

struct ParamSlice {
  int64_t offset = 0;
  int64_t count = 0;
  int kind = 0;  // 0=lora A, 1=lora B, 2=head W, 3=head b
  int index = 0;  // lora slot index or head index
};

struct ParamLayout {
  int64_t layers = 0;
  int64_t hidden = 0;
  int64_t rank = 0;
  double scale = 1.0;
  int64_t lora_total = 0;  // [0, lora_total) are LoRA params on device
  int64_t total = 0;
  std::vector<LoRASlot> loras;
  std::vector<HeadSlot> heads;
  std::vector<ParamSlice> slices;

  const LoRASlot& lora(int64_t layer, int proj) const {
    return loras[static_cast<size_t>(layer * 4 + proj)];
  }
};

ParamLayout make_layout(const xlmr::Config& cfg, const LabelsSpec& spec,
                        int64_t rank, double alpha);

// Deterministic initial parameters: LoRA A ~ N(0, 0.02), LoRA B = 0,
// head W ~ N(0, 0.02), head b = 0.
std::vector<float> init_params(const ParamLayout& layout, uint64_t seed);

struct AdamState {
  std::vector<float> m;
  std::vector<float> v;
  std::vector<uint64_t> step;
};

AdamState make_adam(const ParamLayout& layout);

struct OptimizerStepInfo {
  double grad_norm = 0.0;
  std::vector<int64_t> head_updates;  // per-head increment this step
};

// Apply one AdamW update to host master params. `grads` is scaled in place by
// the global clip factor and already averaged over gradient accumulation.
// A slice whose accumulated gradient is exactly all zero is skipped entirely
// (no AdamW weight decay), so a masked head stays bit-unchanged.
OptimizerStepInfo adamw_step(const ParamLayout& layout, std::vector<float>& params,
                             std::vector<float>& grads, AdamState& state,
                             double lr, double weight_decay, double grad_clip);

struct TokenizedSample {
  std::vector<int32_t> ids;
  std::vector<int32_t> labels;  // per head, -1 = null
};

std::vector<TokenizedSample> tokenize_samples(
    const std::vector<Sample>& samples, const vocab::XlmrTokenizer& tok,
    int64_t max_tokens);

struct PaddedBatch {
  int64_t B = 0;
  int64_t S = 0;
  std::vector<int32_t> ids;   // B*S row-major, padded with pad_id
  std::vector<uint8_t> mask;  // B*S row-major
  std::vector<int32_t> labels;  // B*heads row-major
  std::vector<int> order_indices;
};

PaddedBatch build_batch(const std::vector<TokenizedSample>& data,
                        const std::vector<int>& order, int64_t start,
                        int64_t count, int32_t pad_id);

std::vector<int> make_order(int64_t n, uint64_t seed, int64_t epoch);

// Raw logits type: [item][head][label].
using Logits = std::vector<std::vector<std::vector<double>>>;

void head_logits(const ParamLayout& layout, const std::vector<float>& params,
                 const std::vector<float>& pooled, int64_t B, Logits* out);

// One micro-batch of per-head masked cross entropy. `pooled` is B*hidden,
// `labels` B*heads. Adds the averaged gradients (over valid samples in the
// batch) into `grads` (already containing LoRA gradients), adds the pooled
// gradient into `dpooled` (overwritten), and returns the average loss over
// samples that have at least one valid head. Heads with null labels contribute
// strictly zero loss and zero gradient.
double head_loss_backward(const ParamLayout& layout,
                          const std::vector<float>& params,
                          std::vector<float>& grads,
                          const std::vector<float>& pooled,
                          const std::vector<int32_t>& labels, int64_t B,
                          std::vector<float>* dpooled);

struct HeadMetrics {
  double nll = 0.0;
  double accuracy = 0.0;
  double macro_f1 = 0.0;
  double ece = 0.0;
};

HeadMetrics head_metrics(const Logits& logits, const std::vector<Sample>& samples,
                         const LabelsSpec& spec, int head, double temperature);

double fit_temperature(const Logits& logits, const std::vector<Sample>& samples,
                       const LabelsSpec& spec, int head);

std::string read_text_file_or_empty(const std::filesystem::path& path);
bool write_text_file(const std::filesystem::path& path, const std::string& text,
                     std::string* err);

// Merge LoRA into host encoder weights in place.
void merge_lora_host(xlmr::detail::HostWeights& w, const ParamLayout& layout,
                     const std::vector<float>& params);

// Write model.safetensors, config.json, tokenizer files and labels.scm.
bool write_merged_directory(const xlmr::detail::HostWeights& w,
                            const ParamLayout& layout,
                            const std::vector<float>& params,
                            const LabelsSpec& out_spec,
                            const std::filesystem::path& model_dir,
                            const std::filesystem::path& out_dir,
                            std::string* err);

// CPU training loop over a preloaded frozen encoder and tokenized data.
struct CpuTrainResult {
  std::vector<float> params;
  double first_loss = 0.0;
  double final_loss = 0.0;
  int64_t steps = 0;
  int64_t micro_steps = 0;
  std::vector<double> step_losses;
  std::vector<double> first_batch_head_grad_max;
  std::vector<int64_t> head_update_steps;
};

CpuTrainResult train_cpu(const xlmr::detail::HostWeights& host,
                         const ParamLayout& layout,
                         const LabelsSpec& spec,
                         const std::vector<TokenizedSample>& data,
                         int64_t epochs, int64_t batch_size, int64_t grad_accum,
                         double lr, double weight_decay, double grad_clip,
                         uint64_t seed,
                         const std::function<void(const std::string&)>& log);

// CPU evaluation of LoRA-augmented encoder on items.
Logits eval_cpu_logits(const xlmr::detail::HostWeights& host,
                       const ParamLayout& layout,
                       const std::vector<float>& params,
                       const std::vector<Sample>& samples,
                       const vocab::XlmrTokenizer& tok, int64_t max_tokens,
                       int64_t batch_size, std::vector<std::vector<float>>* pooled_out);

}  // namespace sonicboom::classify::detail
