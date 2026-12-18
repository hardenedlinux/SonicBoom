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

// Wan2.2 text tokenizer: the UMT5-XXL SentencePiece Unigram model, driven from
// `google/umt5-xxl/tokenizer.json`.
//
// Scope is exactly the pipeline the tokenizer.json declares: the whitespace
// clean Wan applies before encoding, the Metaspace pre-tokenizer (spaces
// become U+2581 and a leading U+2581 is prepended), the 256300-piece Unigram
// Viterbi over the whole normalised string, and the `</s>` post-processor.
// There is no NFC normalisation and no byte fallback in this tokenizer, so
// neither is implemented. Special/added tokens embedded in the input text are
// not split out; prompts do not contain them.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sonicboom::wan {

class WanTokenizer {
 public:
  struct Impl;

  static std::expected<std::unique_ptr<WanTokenizer>, std::string> load(
      const std::filesystem::path& path);

  WanTokenizer(const WanTokenizer&) = delete;
  WanTokenizer& operator=(const WanTokenizer&) = delete;
  ~WanTokenizer();

  // Encode `text` into token ids. The sequence ends with `</s>` and is at
  // most `max_len` ids long.
  std::vector<int32_t> encode(std::string_view text,
                              int64_t max_len = 512) const;

  int32_t eos_id() const noexcept { return eos_id_; }
  int32_t pad_id() const noexcept { return pad_id_; }
  int32_t unk_id() const noexcept { return unk_id_; }
  int64_t vocab_size() const noexcept { return vocab_size_; }

 private:
  WanTokenizer() = default;

  int32_t eos_id_ = 1;
  int32_t pad_id_ = 0;
  int32_t unk_id_ = 3;
  int64_t vocab_size_ = 0;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
