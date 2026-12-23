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

// Internal weight layout and loaders shared by the XLM-R CPU reference
// (xlmr.cpp), CUDA backend (xlmr_cuda.cpp / xlmr_kernels.cu) and the
// classification fine-tuning engine. Layer 2: plain C++ types only.

#include <sonicboom/model/xlmr.h>
#include <sonicboom/model/wan_pth.h>
#include <sonicboom/safetensors/reader.h>

#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sonicboom::xlmr::detail {

// Read-only view over a model directory's F32 weights, from model.safetensors
// when present, otherwise pytorch_model.bin.
class WeightSource {
 public:
  static std::expected<WeightSource, std::string> open(
      const std::filesystem::path& dir);

  // Returns the F32 data pointer for `name` when present with exactly
  // `shape`; nullptr with *err set otherwise.
  const float* tensor(const std::string& name,
                      const std::vector<int64_t>& shape,
                      std::string* err) const;

  // Optional tensor: nullopt when absent, error only on shape/dtype mismatch.
  std::expected<const float*, std::string> optional_tensor(
      const std::string& name, const std::vector<int64_t>& shape) const;

  bool from_safetensors() const noexcept { return st_.has_value(); }

 private:
  WeightSource() = default;
  mutable std::optional<safetensors::Reader> st_;
  std::unique_ptr<wan::PthArchive> pth_;
};

struct DenseW {
  int64_t out = 0;
  int64_t in = 0;
  std::vector<float> w;  // [out][in]
  std::vector<float> b;  // [out]
};

struct NormW {
  int64_t dim = 0;
  std::vector<float> g;
  std::vector<float> b;
};

struct LayerW {
  DenseW q, k, v, o;
  NormW attn_ln;
  DenseW fc1, fc2;
  NormW out_ln;
};

struct HostWeights {
  Config cfg;
  std::vector<float> word_emb;   // [vocab][hidden]
  std::vector<float> pos_emb;    // [max_pos][hidden]
  std::vector<float> type_emb;   // [type_vocab][hidden]
  NormW emb_ln;
  std::vector<LayerW> layers;
  int64_t total_floats = 0;
};

// Load the full encoder into host F32 tensors from `dir`.
std::expected<HostWeights, std::string> load_host_weights(
    const std::filesystem::path& dir);

// Layer names for the source checkpoints.
inline std::string layer_prefix(int64_t layer) {
  return "encoder.layer." + std::to_string(layer) + ".";
}

// CPU forward over a padded batch. `ids` and `mask` are B*S row-major.
// Computes the final hidden state into `hidden` (B*S*hidden); when
// `stop_layer` >= 0 only that many layers are run (used by tests/training).
std::expected<void, std::string> forward_cpu_hidden(
    const HostWeights& w, const int32_t* ids, const uint8_t* mask, int64_t B,
    int64_t S, std::vector<float>* hidden);

// Validate padded batch inputs against the config; returns the batch/max-seq
// after checking ids, masks, and position bounds.
std::expected<std::pair<int64_t, int64_t>, std::string> validate_batch(
    const Config& cfg, const std::vector<std::vector<int32_t>>& ids,
    const std::vector<std::vector<uint8_t>>& mask);

// Total F32 parameter count implied by `cfg` (encoder tensors only; ignores
// the unused pooler).
int64_t weight_float_count(const Config& cfg);

// L2 normalize a vector in place (no-op on zero vector).
void l2_normalize(float* v, int64_t n);

}  // namespace sonicboom::xlmr::detail
