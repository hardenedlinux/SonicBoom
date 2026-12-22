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

// Runtime multi-LoRA support for the MOSS-Image DiT. Adapters are safetensors
// files holding lora_down [rank, in] / lora_up [out, rank] pairs (also
// lora_A / lora_B), optionally with alpha scalars; the effective scale is
// user_scale * alpha / rank. Both Kohya-style flattened keys
// (lora_unet_layers_0_proj_q) and diffusers/PEFT key layouts are mapped onto
// the SonicBoom DiT weight names. Several adapters stack in argument order
// over the BF16 base weights in double precision, then round back to BF16.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sonicboom::moss {

struct DitConfig;

struct MossLoraSpec {
  std::filesystem::path path;
  float scale = 1.0f;
};

struct MossLoraTensor {
  uint64_t rows = 0;  // base weight rows (out features)
  uint64_t cols = 0;  // base weight cols (in features)
  uint32_t rank = 0;
  std::vector<float> up;    // [rows, rank]
  std::vector<float> down;  // [rank, cols]
  double scale = 1.0;       // user scale * alpha / rank
};

struct MossLoraAdapter {
  // Keyed by base DiT weight name, e.g. "layers.0.proj.q.weight".
  std::unordered_map<std::string, MossLoraTensor> tensors;
};

struct MossLoraTarget {
  std::string name;    // full base weight name, e.g. "layers.0.proj.q.weight"
  std::string module;  // name without the trailing ".weight"
  uint64_t rows = 0;
  uint64_t cols = 0;
};

// The linear weights of a DiT configuration that accept LoRA deltas.
std::expected<std::vector<MossLoraTarget>, std::string> moss_lora_targets(
    const DitConfig& cfg);

// Parse and validate one adapter against the DiT configuration. Unmatched
// target keys, unsupported tensor names, rank/shape mismatches, incomplete
// pairs, duplicates and non-finite scales are errors.
std::expected<MossLoraAdapter, std::string> load_moss_lora(
    const std::filesystem::path& path, float scale, const DitConfig& cfg);

// True when at least one loaded tensor has a nonzero effective scale.
bool moss_lora_has_effect(const std::vector<MossLoraAdapter>& adapters);

// Merge all matching adapters into one BF16 base weight [rows, cols].
// Adapters are applied in order in double precision, then the final value is
// rounded to BF16 with f32_to_bf16. Returns false (leaving `out` untouched)
// when no adapter has a nonzero-scale delta for `name`; returns an error on
// a geometry mismatch. `base` must point to rows * cols BF16 elements.
std::expected<bool, std::string> merge_moss_lora_tensor(
    std::string_view name, uint64_t rows, uint64_t cols, const uint16_t* base,
    const std::vector<const MossLoraAdapter*>& adapters,
    std::vector<uint16_t>& out);

}  // namespace sonicboom::moss
