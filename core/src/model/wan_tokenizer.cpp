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

#include "sonicboom/model/wan_tokenizer.h"

#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>

#include "../safetensors/json.h"

namespace sonicboom::wan {

namespace {

constexpr const char* kMetaspace = "\xE2\x96\x81";  // U+2581

int utf8_char_len(unsigned char b) {
  if (b < 0x80) return 1;
  if ((b >> 5) == 0x6) return 2;
  if ((b >> 4) == 0xe) return 3;
  if ((b >> 3) == 0x1e) return 4;
  return 1;
}

int64_t as_int(const safetensors::detail::JsonValue& v) {
  return v.is_integer ? v.integer : static_cast<int64_t>(v.number);
}

}  // namespace

struct WanTokenizer::Impl {
  struct Piece {
    int32_t id = 0;
    float score = 0.0f;
  };
  std::unordered_map<std::string, Piece> pieces;
  size_t max_piece_bytes = 0;
  float min_score = 0.0f;
  int32_t unk_id = 3;
};

WanTokenizer::~WanTokenizer() = default;

std::expected<std::unique_ptr<WanTokenizer>, std::string> WanTokenizer::load(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open tokenizer: " + path.string());
  std::string text((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  if (text.empty()) return std::unexpected("empty tokenizer: " + path.string());

  std::string error;
  auto root = safetensors::detail::parse_json(text, &error);
  if (!root) return std::unexpected("tokenizer JSON: " + error);

  auto* model = root->find("model");
  auto* vocab = model ? model->find("vocab") : nullptr;
  if (!vocab || vocab->type != safetensors::detail::JsonValue::Type::Array)
    return std::unexpected("tokenizer JSON: missing model.vocab");

  auto tok = std::unique_ptr<WanTokenizer>(new WanTokenizer());
  auto impl = std::make_unique<Impl>();
  impl->pieces.reserve(vocab->array.size() * 2);
  float min_score = std::numeric_limits<float>::infinity();
  int32_t id = 0;
  for (const auto& entry : vocab->array) {
    if (entry.type != safetensors::detail::JsonValue::Type::Array ||
        entry.array.size() != 2 ||
        entry.array[0].type != safetensors::detail::JsonValue::Type::String ||
        entry.array[1].type != safetensors::detail::JsonValue::Type::Number)
      return std::unexpected("tokenizer JSON: malformed vocab entry");
    const std::string& piece = entry.array[0].string;
    float score = static_cast<float>(entry.array[1].number);
    impl->pieces.emplace(piece, Impl::Piece{id, score});
    impl->max_piece_bytes = std::max(impl->max_piece_bytes, piece.size());
    min_score = std::min(min_score, score);
    ++id;
  }
  tok->vocab_size_ = id;

  if (auto* unk = model->find("unk_id");
      unk && unk->type == safetensors::detail::JsonValue::Type::Number)
    impl->unk_id = static_cast<int32_t>(as_int(*unk));
  tok->unk_id_ = impl->unk_id;
  impl->min_score = min_score;

  if (auto* added = root->find("added_tokens");
      added && added->type == safetensors::detail::JsonValue::Type::Array) {
    for (const auto& t : added->array) {
      auto* content = t.find("content");
      auto* tid = t.find("id");
      if (!content || !tid) continue;
      if (content->type != safetensors::detail::JsonValue::Type::String ||
          tid->type != safetensors::detail::JsonValue::Type::Number)
        continue;
      if (content->string == "</s>") tok->eos_id_ = static_cast<int32_t>(as_int(*tid));
      if (content->string == "<pad>") tok->pad_id_ = static_cast<int32_t>(as_int(*tid));
    }
  }

  tok->impl_ = std::move(impl);
  return tok;
}

std::vector<int32_t> WanTokenizer::encode(std::string_view text,
                                          int64_t max_len) const {
  std::vector<int32_t> ids;
  if (!impl_ || max_len <= 0) return ids;

  // Wan's HuggingfaceTokenizer(clean='whitespace'): collapse whitespace runs
  // to one space and strip both ends.
  std::string clean;
  clean.reserve(text.size());
  bool pending_space = false;
  for (char c : text) {
    bool ws = c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
              c == '\f';
    if (ws) {
      if (!clean.empty()) pending_space = true;
      continue;
    }
    if (pending_space) {
      clean.push_back(' ');
      pending_space = false;
    }
    clean.push_back(c);
  }

  // Normalizer Replace(" {2,}" -> " ") is a no-op after the clean. Metaspace
  // replaces every space with U+2581 and prepends one.
  std::string s;
  s.reserve(clean.size() + 8);
  s += kMetaspace;
  for (size_t i = 0; i < clean.size(); ++i) {
    if (clean[i] == ' ') {
      s += kMetaspace;
    } else {
      s.push_back(clean[i]);
    }
  }

  const size_t n = s.size();
  const double unk_score = static_cast<double>(impl_->min_score) - 10.0;
  const double neg_inf = -std::numeric_limits<double>::infinity();
  std::vector<double> best(n + 1, neg_inf);
  std::vector<int32_t> next_pos(n + 1, -1);
  std::vector<int32_t> next_id(n + 1, -1);
  best[n] = 0.0;

  std::string piece;
  piece.reserve(impl_->max_piece_bytes);
  std::vector<uint8_t> boundary(n + 1, 0);
  for (size_t i = 0; i < n;) {
    boundary[i] = 1;
    int len = utf8_char_len(static_cast<unsigned char>(s[i]));
    if (i + static_cast<size_t>(len) > n) len = 1;
    i += static_cast<size_t>(len);
  }
  boundary[n] = 1;

  for (size_t pos = n; pos-- > 0;) {
    if (!boundary[pos]) continue;
    const size_t char_len = static_cast<size_t>(utf8_char_len(
        static_cast<unsigned char>(s[pos])));
    double best_val = neg_inf;
    int32_t best_pos = -1;
    int32_t best_id = -1;
    bool has_single = false;
    const size_t max_len_b =
        std::min(impl_->max_piece_bytes, n - pos);
    for (size_t len = 1; len <= max_len_b; ++len) {
      // A valid UTF-8 piece can only match an aligned substring, and its end
      // is then a character boundary whose DP value is finite.
      piece.assign(s, pos, len);
      auto it = impl_->pieces.find(piece);
      if (it == impl_->pieces.end()) continue;
      if (len == char_len) has_single = true;
      if (best[pos + len] == neg_inf) continue;
      double val = static_cast<double>(it->second.score) + best[pos + len];
      if (val > best_val) {
        best_val = val;
        best_pos = static_cast<int32_t>(pos + len);
        best_id = it->second.id;
      }
    }
    if (!has_single) {
      size_t end = pos + char_len;
      if (end > n) end = n;
      if (best[end] != neg_inf) {
        double val = unk_score + best[end];
        if (val > best_val) {
          best_val = val;
          best_pos = static_cast<int32_t>(end);
          best_id = impl_->unk_id;
        }
      }
    }
    best[pos] = best_val;
    next_pos[pos] = best_pos;
    next_id[pos] = best_id;
  }

  if (best[0] == neg_inf) {
    ids.push_back(unk_id_);
  } else {
    for (int32_t pos = 0; pos < static_cast<int32_t>(n);) {
      int32_t nx = next_pos[pos];
      if (nx <= pos) break;
      ids.push_back(next_id[pos]);
      pos = nx;
    }
  }

  // TemplateProcessing appends `</s>`; truncation keeps the first max_len ids.
  ids.push_back(eos_id_);
  if (static_cast<int64_t>(ids.size()) > max_len)
    ids.resize(static_cast<size_t>(max_len));
  return ids;
}

}  // namespace sonicboom::wan
