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

// Minimal Wan2.2 LoRA safetensors reader and offline F32 merge. The adapter
// stores lora_down [rank, in] / lora_up [out, rank] (also lora_A / lora_B)
// with the PEFT scale scale * alpha / rank, mapped from both Wan original
// block names and diffusers attn1/attn2/ffn names onto the SonicBoom DiT
// weight names (blocks.N.self_attn.q.weight, ...).
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sonicboom::wan {

struct WanLoraSpec {
  std::filesystem::path path;
  float scale = 1.0f;
};

struct WanLoraTensor {
  uint64_t rows = 0;  // base weight rows (out features)
  uint64_t cols = 0;  // base weight cols (in features)
  uint32_t rank = 0;
  std::vector<float> up;    // [rows, rank]
  std::vector<float> down;  // [rank, cols]
  double scale = 1.0;       // user scale * alpha / rank
};

struct WanLoraAdapter {
  // Keyed by base DiT weight name, e.g. "blocks.0.self_attn.q.weight".
  std::unordered_map<std::string, WanLoraTensor> tensors;
};

std::expected<WanLoraAdapter, std::string> load_wan_lora(
    const std::filesystem::path& path, float scale);

// Streaming FP16 visitor for runtime low-rank LoRA on quantized weights:
// calls `visitor` once per mapped weight with lora_down [rank, cols] and
// lora_up [rows, rank] as IEEE binary16 bit patterns (uint16_t), row-major.
// Only one weight pair is converted at a time so the full adapter never has
// to stay resident in host memory.
using WanLoraHalfVisitor = std::function<std::expected<void, std::string>(
    std::string_view weight_name, uint64_t rows, uint64_t cols, uint32_t rank,
    double scale, std::span<const uint16_t> down,
    std::span<const uint16_t> up)>;
std::expected<size_t, std::string> visit_wan_lora_half(
    const std::filesystem::path& path, float scale,
    const WanLoraHalfVisitor& visitor);

// Auto-pair a Wan2.2-T2V-A14B LightX2V-style LoRA directory: exactly one
// high-noise and one low-noise .safetensors file.
struct WanLoraPair {
  std::filesystem::path high;
  std::filesystem::path low;
};
std::expected<WanLoraPair, std::string> find_wan_lora_pair(
    const std::filesystem::path& dir);

// weight += lora.scale * (up @ down), in place, row-major [rows, cols].
void wan_lora_apply(const WanLoraTensor& lora, float* weight, uint64_t rows,
                    uint64_t cols);

}  // namespace sonicboom::wan
