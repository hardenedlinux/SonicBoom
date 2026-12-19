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

// Wan2.2 text encoder: the UMT5-XXL encoder (24 pre-norm encoder layers,
// d_model 4096, d_ff 10240, 64 heads, per-layer relative position bias,
// gated GELU feed-forward), run on the CPU from the mmap'd bf16 .pth.
//
// The reference runs the activations in bf16; this executor keeps them in
// float32 against the bf16 weights, which is the same model to well below the
// DiT's tolerance. All linear projections run through a local blocked bf16
// GEMM (AVX2/FMA fast path, deterministic scalar fallback); the per-layer
// relative position buckets are shared across layers and computed once per
// sequence length.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::wan {

struct WanTextConfig {
  int64_t vocab_size = 256384;
  int64_t dim = 4096;
  int64_t ffn_dim = 10240;
  int64_t num_heads = 64;
  int64_t num_layers = 24;
  int64_t num_buckets = 32;
  int64_t max_distance = 128;
  float eps = 1e-6f;
  int64_t text_len = 512;
};

struct WanTextStates {
  int64_t tokens = 0;
  int64_t dim = 0;
  std::vector<float> values;  // tokens * dim, post final norm
};

class WanTextEncoder {
 public:
  static std::expected<std::unique_ptr<WanTextEncoder>, std::string> load(
      const std::filesystem::path& pth_path);

  WanTextEncoder(const WanTextEncoder&) = delete;
  WanTextEncoder& operator=(const WanTextEncoder&) = delete;
  ~WanTextEncoder();

  // Run the encoder over `ids` (1..text_len tokens). Deterministic.
  WanTextStates forward(std::span<const int32_t> ids) const;

  // Drop the mapped weight pages that are not heap copies (RSS relief).
  void drop_cache() const noexcept;

  const WanTextConfig& config() const noexcept;
  int64_t weight_bytes() const noexcept;

 private:
  struct Impl;
  explicit WanTextEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
