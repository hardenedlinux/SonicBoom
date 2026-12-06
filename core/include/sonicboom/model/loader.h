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

#include <atomic>
#include <expected>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/config.h>
#include <sonicboom/model/weights.h>

// Gemma 4 model loader (Phase 5A): bind the frozen model facts to a validated
// in-memory model — explicit config, bound
// weights, and a 42-layer execution plan. Pure C++23; depends only on the GGUF
// reader and the quant representation, never on ggml/llama.cpp.

namespace sonicboom::model {

struct Recipe;

// A loaded, validated Gemma 4 model. All spans borrow the reader's buffer.
struct Gemma4Model {
  // Set by the loader when an LLM model definition (`.def`) is active
  // (SONICBOOM_MODEL_DEF, model/llm_def.h). recipe_for returns it instead of
  // building the recipe from the architecture; empty by default, so the C++
  // path is unchanged. The pointed-to Recipe is immutable once loaded.
  std::shared_ptr<const Recipe> recipe_override;
  Gemma4Config config;
  Gemma4Weights weights;
  std::vector<LayerConfig> plan;  // one per block, index == layer
  // Owns converted Q5_K bytes referenced by weight QuantizedTensors.
  std::vector<std::vector<uint8_t>> owned_quant_buffers;
  // Owns f32 copies of tensors a file stores in another type (Gemma's
  // per-layer gating matrices); the bound spans point into these buffers.
  std::vector<std::vector<float>> owned_f32_buffers;
  // Device initialization state: false until ensure_device_ready() runs for
  // this model. The load is host-side only, so a process that forks before its
  // first device use forks with no CUDA state; the child's first runtime build
  // initializes the device in the child.
  std::shared_ptr<std::atomic<bool>> device_ready =
      std::make_shared<std::atomic<bool>>(false);
  // True when token_embd was pinned as a mapped host table at device
  // initialization, so the embedding gather reads it zero-copy instead of
  // keeping a device copy. Only an untied embedding (the logits matvec uses
  // `output`) is pinned; a table backed by a file mapping cannot be registered
  // and stays on the resident path.
  std::shared_ptr<std::atomic<bool>> embd_mapped =
      std::make_shared<std::atomic<bool>>(false);
};

// Load and validate `r` as a Gemma 4 E4B model. Returns an error string when
// the metadata is inconsistent, a required tensor is missing, or a tensor's
// type/shape disagrees with the config (see the model map for the expected
// shapes). Never throws; never reads past the reader's buffer.
std::expected<Gemma4Model, std::string> load_gemma4(const gguf::Reader& r);

// Read `general.architecture` and map it to a ModelArch. Returns an error when
// the metadata is absent or names an architecture SonicBoom does not yet model.
// The string values are the GGUF conventions: "gemma4" and "qwen2" (Qwen2.5
// files also report "qwen2").
std::expected<ModelArch, std::string> detect_arch(const gguf::Reader& r);

// Read and validate the model config (metadata + token_embd vocab) for the
// architecture `detect_arch` reports. Gemma 4 reads gemma4.*; Qwen2 reads
// qwen2.* and derives head_dim_global = embedding_length / head_count with every
// Gemma-only field (SWA head dim/window/rope, per-layer input, softcap, shared
// KV) zeroed. This is the arch-generic entry point a generalized loader uses;
// it binds no weights and produces no execution plan.
std::expected<Gemma4Config, std::string> load_config(const gguf::Reader& r);

} // namespace sonicboom::model
