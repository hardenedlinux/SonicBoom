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

// safetensors -> quantized GGUF conversion.
//
// A `--template` GGUF supplies the metadata and the tensor directory (names,
// dimensions, alignment); the source safetensors file supplies the float
// weights. Each template tensor is looked up under its Hugging Face name
// (llama.cpp's naming, covering the Qwen2 / Qwen3 / Qwen3.5 / Gemma
// transformer blocks), quantized with the reference quantizers and written in
// deterministic ascending-name order by gguf::write_file.
//
// Supported recipes:
//   q8_0   — every 2D tensor Q8_0, 1D tensors F32
//   q4_0   — every 2D tensor Q4_0, 1D tensors F32
//   q4_k_m — Q4_K most 2D tensors; Q6_K for attn_v / ffn_down / token_embd /
//            output; rows whose width is not a multiple of 256 fall back to
//            Q5_0 (Q8_0 for the Q6_K tensors), as llama.cpp does
//   q5_k_m — Q5_K 2D tensors; Q8_0 for token_embd / output; odd widths fall
//            back to Q5_0 as above
//
// A 1D tensor is always written F32. A template tensor with no mapped HF name
// is a hard error: the converter never guesses.

#include <sonicboom/gguf/reader.h>

#include <expected>
#include <filesystem>
#include <string_view>

namespace sonicboom::gguf {

std::expected<void, Error> quantize_model(const std::filesystem::path& safetensors,
                                          const std::filesystem::path& template_gguf,
                                          std::string_view recipe,
                                          const std::filesystem::path& out_path);

// The same conversion for a checkpoint whose vocabulary was pruned by
// `boom prune`. VOCAB_REMAP_JSON is the pruned directory's vocab_remap.json:
// its new_to_old table selects and renumbers the template's tokenizer tables
// (tokens, token_type, merges, scores, the special ids), rewrites a
// *.vocab_size metadata value, and patches the vocabulary dimension of
// token_embd.weight and output.weight so the pruned embedding quantizes
// against the template's naming.
std::expected<void, Error> quantize_model(
    const std::filesystem::path& safetensors,
    const std::filesystem::path& template_gguf, std::string_view recipe,
    const std::filesystem::path& out_path,
    const std::filesystem::path& vocab_remap_json);

} // namespace sonicboom::gguf
