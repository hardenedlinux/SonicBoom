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

// CLIP BPE text tokenizer (the SimpleTokenizer used by MMAudio's OpenCLIP
// text encoder), implemented in plain C++ from the bpe_simple_vocab_16e6.txt
// vocabulary file. Pure host code; unconditionally compiled.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sonicboom::mm {

class ClipTokenizer {
 public:
  static std::expected<ClipTokenizer, std::string> load(
      const std::filesystem::path& vocab_path);

  // 77-token padded context: [SOT] + BPE(text) + [EOT], truncated to 77 with
  // the final slot forced to [EOT], padded with 0.
  std::vector<int64_t> encode(std::string_view text) const;

  // Unpadded token ids including [SOT]/[EOT].
  std::vector<int64_t> encode_raw(std::string_view text) const;

  static constexpr int64_t kContextLength = 77;
  static constexpr int64_t kSot = 49406;
  static constexpr int64_t kEot = 49407;

 private:
  std::unordered_map<std::string, int64_t> encoder_;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::string> byte_encoder_;  // 256 entries: byte -> unicode str
  mutable std::unordered_map<std::string, std::string> cache_;

  std::string bpe(const std::string& token) const;
  std::vector<std::string> regex_tokens(std::string_view text) const;
};

}  // namespace sonicboom::mm
