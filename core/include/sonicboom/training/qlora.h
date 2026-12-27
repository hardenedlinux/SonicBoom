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

// QLoRA fine-tuning of a quantized GGUF base model.
//
// The frozen base projections stay packed in their GGUF quant format (also on
// the GPU: each GEMM streams row chunks through one reusable fp16 scratch
// buffer into cuBLAS Tensor Core GEMM) and only the low-rank LoRA factors,
// their gradients and AdamW moments are float32. No full-model dequantized
// copy is ever allocated. Per-block recomputation bounds activation memory.
//
// This header exposes only plain C++ types (strings, vectors, expected) — no
// CUDA and no implementation-specific types.

#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace sonicboom::training {

struct QloraConfig {
  std::string model_path;        // quantized GGUF base model
  std::string shards_dir;        // SBDS shard directory (manifest.txt required)
  std::string save_path = "boom-final.ckpt";
  std::string save_every_epoch;  // directory for epoch-<n>.ckpt / best.ckpt
  std::string resume_path;       // SBCKPT1 checkpoint to resume from
  std::string export_merged;     // --export-merged directory
  std::string export_adapter;    // --export-adapter directory (PEFT)
  std::string checkpoint_mode = "auto";  // auto | all | none
  std::string backend;           // "", auto | cuda | vulkan | cpu
  std::string dtype;             // accepted for CLI compatibility (tf32|strict)
  int64_t lora_rank = 8;
  int64_t epochs = 3;
  int64_t max_steps = 0;  // 0 = all epochs
  int64_t grad_accum = 8;
  int64_t seed = 20261209;
  int64_t save_every_steps = 0;
  double lora_alpha = 16.0;
  double lr = 2e-4;
  double min_lr = 1e-5;
  double warmup_fraction = 0.05;
  double weight_decay = 0.01;
  double grad_clip = 1.0;
  bool use_cuda = true;  // legacy backend choice when backend is empty
  bool qlora = true;
  std::function<void(const std::string&)> log;
};

struct QloraReport {
  int64_t steps = 0;
  int64_t micro_steps = 0;
  int64_t labelled_tokens = 0;
  int64_t resumed_at_step = 0;
  int64_t final_step = 0;
  int64_t peak_device_bytes = 0;
  int64_t total_device_bytes = 0;
  double first_loss = 0.0;
  double final_loss = 0.0;
  double seconds = 0.0;
  bool cuda = false;
  bool vulkan = false;
  std::vector<double> step_losses;
};

// Runs QLoRA training. Returns an error string on validation or runtime
// failure (including "without CUDA" / "without Vulkan" when a backend is
// requested in a build without it). Backend selection: an explicit
// `backend` (cuda|vulkan|cpu) wins; `auto` or an empty `backend` honors
// SONICBOOM_BACKEND (auto|cuda|vulkan|cpu); with no environment override,
// empty `backend` keeps the legacy use_cuda choice (CUDA or CPU), while
// `auto` chooses CUDA -> Vulkan -> CPU in availability order.
std::expected<QloraReport, std::string> run_qlora_train(const QloraConfig& cfg);

}  // namespace sonicboom::training
