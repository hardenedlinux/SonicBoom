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

// Wan2.2 TI2V-5B diffusion transformer (WanModel from the Apache-2.0
// reference). The CPU executor runs the reference arithmetic in f32 straight
// from the memory-mapped F32 safetensors shards: it is the numerical
// reference for the CUDA/CLO executor.
//
// Geometry: a latent video [in_dim, f_lat, h_lat, w_lat] is patchified with a
// (1, 2, 2) Conv3d into seq = f_lat * (h_lat/2) * (w_lat/2) tokens. Every
// token carries its own timestep (T2V: all equal; I2V: the first-frame tokens
// are 0 and the rest the step timestep); tokens sharing a timestep share the
// time-embedding outputs exactly, so the executor evaluates the time MLP once
// per distinct timestep value.
//
// Self-attention is non-causal over the video tokens; cross-attention attends
// to the text_len padded context rows (the reference pads the raw UMT5 states
// with zero rows to text_len before the text_embedding MLP, so the padded
// rows do produce a constant conditioning vector and are included here).
//
// Layer 2: plain C++ types only.

#include <sonicboom/model/wan_lora.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::wan {

struct WanDitConfig {
  int64_t dim = 3072;
  int64_t ffn_dim = 14336;
  int64_t num_heads = 24;
  int64_t num_layers = 30;
  int64_t in_dim = 48;
  int64_t out_dim = 48;
  int64_t text_dim = 4096;
  int64_t freq_dim = 256;
  int64_t text_len = 512;
  int64_t patch_t = 1;
  int64_t patch_h = 2;
  int64_t patch_w = 2;
  float eps = 1e-6f;

  int64_t head_dim() const noexcept { return dim / num_heads; }
};

// Optional intermediate dumps (token-major, valid tokens only) for the
// layer-by-layer numerics gate.
struct WanDitDebug {
  std::vector<float> after_first_block;  // [tokens, dim]
  std::vector<float> prehead;            // [tokens, dim] (post last block)
  std::vector<float> context;            // [text_len, dim] (post text_embedding)
};

class WanDiffusionTransformer {
 public:
  static std::expected<std::unique_ptr<WanDiffusionTransformer>, std::string>
  load(const std::filesystem::path& dir,
           const WanLoraAdapter* lora = nullptr);

  WanDiffusionTransformer(const WanDiffusionTransformer&) = delete;
  WanDiffusionTransformer& operator=(const WanDiffusionTransformer&) = delete;
  ~WanDiffusionTransformer();

  const WanDitConfig& config() const noexcept;
  int64_t weight_bytes() const noexcept;

  // hidden: [in_dim, f_lat, h_lat, w_lat] row-major f32.
  // token_timesteps: [seq] f32, one per patch token in token order
  //   (f-major, then patch row, then patch column);
  //   seq = f_lat * (h_lat / patch_h) * (w_lat / patch_w).
  // text: [text_rows, text_dim] f32 (the UMT5 encoder hidden states, 1 <=
  //   text_rows <= text_len); padded with zero rows to text_len internally.
  // Returns the predicted clean latent [out_dim, f_lat, h_lat, w_lat].
  std::expected<std::vector<float>, std::string> forward(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> token_timesteps,
      std::span<const float> text, WanDitDebug* debug = nullptr) const;

 private:
  struct Impl;
  explicit WanDiffusionTransformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
