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

// Host-side entry point for CUDA XLM-R LoRA training and calibration
// evaluation. The implementation file contains no CUDA headers when the
// project is built without CUDA and returns an error in that case.

#include "classify_train_internal.h"

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace sonicboom::classify::detail {

struct CudaTrainResult {
  std::vector<float> params;
  double first_loss = 0.0;
  double final_loss = 0.0;
  int64_t steps = 0;
  int64_t micro_steps = 0;
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool cuda = false;
  std::vector<double> step_losses;
  std::vector<double> first_batch_head_grad_max;
  std::vector<int64_t> head_update_steps;
  Logits premerge_logits;
  std::vector<std::vector<float>> premerge_pooled;
};

std::expected<CudaTrainResult, std::string> train_cuda_and_eval(
    const xlmr::detail::HostWeights& host, const ParamLayout& layout,
    const LabelsSpec& spec, const std::vector<TokenizedSample>& train_data,
    const std::vector<Sample>& calib_samples,
    const std::vector<TokenizedSample>& calib_tok, int64_t epochs,
    int64_t batch_size, int64_t grad_accum, double lr, double weight_decay,
    double grad_clip, uint64_t seed,
    const std::function<void(const std::string&)>& log);

// Self-check of the batched training attention forward/backward kernels
// against a CPU reference (CUDA builds only).
bool cuda_attention_parity_check(std::string* err);

}  // namespace sonicboom::classify::detail
