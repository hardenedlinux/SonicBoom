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

// Native XLM-RoBERTa bidirectional encoder (BAAI/bge-m3 and compatible
// XLMRobertaModel checkpoints): post-LayerNorm transformer encoder with
// absolute position embeddings (padding_idx 1, offset 2), exact-erf GELU,
// bidirectional self-attention with a padding mask, and CLS pooling.
//
// Weights are read from a model directory holding `config.json` plus either
// `model.safetensors` (F32) or the original Hugging Face `pytorch_model.bin`.
// The CPU path is F32; the CUDA path stores the projection/embedding matrices
// in F32, FP16 or BF16 with F32 accumulation, residual stream and kernels.
//
// Layer 2: plain C++ types only; no device or ATen/c10 types cross the API.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::xlmr {

enum class DType { F32, F16, BF16 };

struct Config {
  int64_t vocab_size = 250002;
  int64_t hidden_size = 1024;
  int64_t num_hidden_layers = 24;
  int64_t num_attention_heads = 16;
  int64_t intermediate_size = 4096;
  int64_t max_position_embeddings = 8194;
  int64_t type_vocab_size = 1;
  int64_t pad_token_id = 1;
  double layer_norm_eps = 1e-5;
  std::string hidden_act = "gelu";

  int64_t head_dim() const noexcept {
    return num_attention_heads > 0 ? hidden_size / num_attention_heads : 0;
  }
};

// Parse config.json from `dir`.
std::expected<Config, std::string> load_config(
    const std::filesystem::path& dir);

struct Stats {
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool cuda = false;
};

// True when built with CUDA and a usable device is present.
bool cuda_available() noexcept;

class XlmrEncoder {
 public:
  // `dtype` selects the CUDA weight storage/compute precision; the CPU path is
  // always F32 and accepts F32 only. `use_cuda` selects the CUDA backend.
  static std::expected<std::unique_ptr<XlmrEncoder>, std::string> load(
      const std::filesystem::path& model_dir, DType dtype = DType::F32,
      bool use_cuda = false);

  XlmrEncoder(const XlmrEncoder&) = delete;
  XlmrEncoder& operator=(const XlmrEncoder&) = delete;
  ~XlmrEncoder();

  const Config& config() const noexcept;
  DType dtype() const noexcept;
  bool uses_cuda() const noexcept;
  // Host F32 parameter byte count (all encoder matrices and vectors).
  int64_t weight_bytes() const noexcept;

  // Batch forward. `ids` holds B variable-length token sequences and `mask`
  // the matching attention masks (1 = token, 0 = pad). The sequences are
  // right-padded to the batch maximum. Output: pooled[b] is the CLS hidden
  // state (optionally L2-normalized), hidden_size floats.
  std::expected<void, std::string> forward(
      const std::vector<std::vector<int32_t>>& ids,
      const std::vector<std::vector<uint8_t>>& mask,
      std::vector<std::vector<float>>* pooled, bool normalize = false,
      Stats* stats = nullptr) const;

  // Same input contract; returns the full last hidden state with shape
  // B x S_max x hidden_size, row-major (pads are included in S_max).
  std::expected<void, std::string> forward_hidden(
      const std::vector<std::vector<int32_t>>& ids,
      const std::vector<std::vector<uint8_t>>& mask,
      std::vector<float>* hidden, Stats* stats = nullptr) const;

 private:
  struct Impl;
  explicit XlmrEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::xlmr
