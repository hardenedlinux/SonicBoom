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

// XLM-RoBERTa (BAAI/bge-m3) tokenizer driven from `tokenizer.json`.
//
// Reproduces the tokenizer library pipeline declared by the file: the
// Precompiled charmap normalizer (corresponding to SentencePiece's
// `nmt_nfkc` normalization), WhitespaceSplit + Metaspace pre-tokenization,
// the Unigram Viterbi model, added-token splitting, and the XLM-R sentence
// template for text pairs:
//
//   text only:   <s> text </s>
//   with context <s> context </s> </s> text </s>
//
// Encoded pairs are tail-truncated to `max_tokens` while keeping the trailing
// `</s>`. No Python, SentencePiece library or external tokenizer is used.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sonicboom::vocab {

class XlmrTokenizer {
 public:
  // Load from a model directory containing `tokenizer.json`, or directly from
  // the tokenizer.json path.
  static std::expected<std::unique_ptr<XlmrTokenizer>, std::string> load(
      const std::filesystem::path& dir_or_json);

  XlmrTokenizer(const XlmrTokenizer&) = delete;
  XlmrTokenizer& operator=(const XlmrTokenizer&) = delete;
  ~XlmrTokenizer();

  // Raw content ids (no specials, no pair template).
  std::vector<int32_t> encode_content(std::string_view text) const;

  // Full XLM-R encoding. `context` is the optional first segment of a pair;
  // an empty context selects the single-sentence template. When max_tokens >
  // 0 the result is tail-truncated to at most max_tokens ids with a trailing
  // eos id.
  std::vector<int32_t> encode(std::string_view text,
                              std::string_view context = {},
                              int64_t max_tokens = 512) const;

  int32_t bos_id() const noexcept;
  int32_t eos_id() const noexcept;
  int32_t pad_id() const noexcept;
  int32_t unk_id() const noexcept;
  int64_t vocab_size() const noexcept;

 private:
  XlmrTokenizer();

  struct Impl;
  std::unique_ptr<Impl> impl_;
  int32_t bos_id_ = 0;
  int32_t pad_id_ = 1;
  int32_t eos_id_ = 2;
  int32_t unk_id_ = 3;
  int64_t vocab_size_ = 0;
};

}  // namespace sonicboom::vocab
