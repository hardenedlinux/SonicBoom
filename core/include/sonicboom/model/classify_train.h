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

// Multi-head XLM-R classification fine-tuning, masked per-head cross entropy,
// held-out temperature calibration, and offline LoRA merge.
//
// Trainable parameters: rank-r LoRA adapters on every layer's q/k/v/o
// projections plus one linear classification head per labels.scm head. The
// encoder base weights are frozen. On CUDA the frozen F32 base stays resident
// while per-layer activations are recomputed during backward (activation
// checkpointing) so bge-m3 fits comfortably on an 8 GB RTX 3050 at
// max_tokens 512.
//
// Layer 2: plain C++ types only.

#include <sonicboom/model/classify.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace sonicboom::classify {

struct TrainConfig {
  std::filesystem::path model_dir;
  // Empty selects <model_dir>/labels.scm.
  std::filesystem::path labels_path;
  std::filesystem::path train_data;
  // Empty uses train_data for calibration.
  std::filesystem::path calib_data;
  std::filesystem::path out_dir;

  int64_t lora_rank = 8;
  double lora_alpha = 16.0;
  int64_t epochs = 3;
  int64_t batch_size = 4;
  int64_t grad_accum = 4;
  double lr = 2e-4;
  double weight_decay = 0.01;
  double grad_clip = 1.0;
  uint64_t seed = 42;
  bool use_cuda = false;
  // 0 selects the labels.scm max_tokens value.
  int64_t max_tokens = 0;
  // Optional line sink for progress and calibration metrics.
  std::function<void(const std::string&)> log;
};

struct CalibMetrics {
  std::string head;
  double nll = 0.0;
  double accuracy = 0.0;
  double macro_f1 = 0.0;
  double ece = 0.0;
};

struct TrainReport {
  int64_t steps = 0;            // optimizer updates
  int64_t micro_steps = 0;      // micro-batches processed
  double first_loss = 0.0;
  double final_loss = 0.0;
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool cuda = false;
  std::vector<double> step_losses;
  std::vector<double> first_batch_head_grad_max;  // per head, first micro-batch
  std::vector<int64_t> head_update_steps;         // per head, non-skipped updates
  std::vector<CalibMetrics> before;
  std::vector<CalibMetrics> after;
  std::vector<double> temperatures;
  // Final LoRA-model logits on the calibration split before merge:
  // [item][head][label].
  std::vector<std::vector<std::vector<double>>> premerge_logits;
  std::vector<std::vector<float>> premerge_pooled;
  std::vector<std::string> report_lines;
};

// Run training, calibration, merge and write the self-contained model
// directory (`model.safetensors`, `config.json`, `tokenizer.json` and/or
// `sentencepiece.bpe.model`, `labels.scm` with fitted temperatures).
std::expected<TrainReport, std::string> run_classify_train(
    const TrainConfig& config);

}  // namespace sonicboom::classify
