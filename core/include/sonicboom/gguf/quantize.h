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

// Export a merged XLM-R multi-head classifier directory as a quantized GGUF
// directory. `model_dir` must be a directory holding config.json, labels.scm
// and model.safetensors; `recipe` is "q4_k_m" or "q5_k_m". Writes
// `<out_dir>/model.gguf` (deterministic ascending-name order, 32-byte
// alignment, canonical HF tensor names) and copies the companion files
// (config.json, labels.scm, tokenizer.json, plus sentencepiece.bpe.model and
// special_tokens_map.json when present).
//
// Precision policy:
//   q4_k_m — encoder linears Q4_K; attn value and FFN output.dense Q6_K;
//            word_embeddings Q6_K (--quant_embed false leaves it F32); widths
//            that are not a multiple of 256 fall back to Q5_0 (Q8_0 for the
//            Q6_K/Q6_K-embedding tensors).
//   q5_k_m — encoder linears Q5_K; word_embeddings Q8_0; odd widths (multiple
//            of 32) fall back to Q5_0.
// Classifier heads, LayerNorm weights/biases, pooler, position and token-type
// embeddings, and every 1D bias tensor stay F32 in both recipes.
std::expected<void, Error> quantize_classifier(
    const std::filesystem::path& model_dir, std::string_view recipe,
    bool quant_embed, const std::filesystem::path& out_dir);

} // namespace sonicboom::gguf
