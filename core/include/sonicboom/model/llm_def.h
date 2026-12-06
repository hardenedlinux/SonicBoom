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

// LLM model definitions (`.def` for a decoder).
//
// A `.def` replaces the model *emitter*, not the runtime. It describes the
// same per-layer structure the C++ recipe (model/recipe.h) describes — the
// config block, the layer-type schedule, the block definitions in terms of the
// existing LLM ops, the MoE block and the output head — and the loader expands
// it into a Recipe. The emitter then produces the same Boom IR program for
// either source, so KV cache, prefix reuse, chunked/layer-major prefill,
// speculative verify, captures and the expert pool keep running unchanged.
//
// The document form and its vocabulary are specified in
// docs/model-definitions.md ("LLM model definitions"). This header is pure
// C++23 with no CUDA or native-torch dependency.

#include <expected>
#include <string>
#include <string_view>

#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/recipe.h>

namespace sonicboom::model {

// Parse the document and check its shape: the top-level form, the header, the
// known config names and their value forms, and one block form per kind. No
// GGUF metadata is read and no model is needed, so this is the conformance
// entry point (an invalid document is rejected here, without a model file).
std::expected<void, std::string> llm_def_check(std::string_view def_text);

// Expand `def_text` into the Recipe the definition describes, using `r` for
// the metadata keys the config block names and `m` for the weight types and
// quantization each block's slots resolve to. `weights_map_text` maps a GGUF
// tensor name to the definition name a block uses (`{i}` is the block index);
// every tensor a block names must exist in `r` with the shape the config
// implies. Returns a diagnostic naming the line on any disagreement.
//
// The result is exactly the shape recipe_for(m) describes for the same model:
// the caller's plan, numerics and goldens are unchanged by which source
// produced it.
std::expected<Recipe, std::string>
expand_llm_def(std::string_view def_text, std::string_view weights_map_text,
               const gguf::Reader& r, const Gemma4Model& m);

// The loader's opt-in seam. When SONICBOOM_MODEL_DEF is unset or empty this
// does nothing and the C++ recipe stays the default. Otherwise it resolves the
// path (a `.def` file, a directory holding model.def, or "auto" for
// models_def/<general.name>/model.def), reads `weights.map` beside the
// definition when present, expands, and stores the result in
// `m.recipe_override`. Returns a diagnostic on failure.
std::expected<void, std::string> maybe_apply_llm_def(const gguf::Reader& r,
                                                    Gemma4Model& m);

} // namespace sonicboom::model
