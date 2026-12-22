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

// CLIP BPE tokenizer; see mmaudio_tokenizer.h.

#include "mmaudio_tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>

namespace sonicboom::mm {
namespace {

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// Decode one UTF-8 codepoint at `i`; invalid bytes decode as U+FFFD with
// length 1.
uint32_t decode_utf8(const std::string& s, size_t i, size_t* len) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) {
    *len = 1;
    return c;
  }
  auto cont = [&](size_t k) {
    return i + k < s.size() &&
           (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
  };
  if ((c & 0xE0) == 0xC0 && cont(1)) {
    *len = 2;
    return ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
  }
  if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
    *len = 3;
    return ((c & 0x0F) << 12) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3F);
  }
  if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
    *len = 4;
    return ((c & 0x07) << 18) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3F);
  }
  *len = 1;
  return 0xFFFD;
}

std::vector<std::string> utf8_chars(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0; i < s.size();) {
    size_t len = 1;
    decode_utf8(s, i, &len);
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

bool is_space_cp(uint32_t cp) {
  if (cp <= 0x20) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D);
  if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
  if (cp >= 0x2000 && cp <= 0x200A) return true;
  return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

bool is_digit_cp(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  if (cp >= 0x0660 && cp <= 0x0669) return true;
  if (cp >= 0x06F0 && cp <= 0x06F9) return true;
  if (cp >= 0x0966 && cp <= 0x096F) return true;
  if (cp >= 0xFF10 && cp <= 0xFF19) return true;
  return false;
}

bool is_letter_cp(uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
  if (cp >= 0xAA && cp <= 0x2C1) {
    // Latin-1 supplement, Latin Extended, IPA, modifier letters, Greek,
    // Cyrillic. Exclude common punctuation blocks within the range.
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || cp == 0xBA ||
        (cp >= 0xBC && cp <= 0xBE) || cp == 0xD7 || cp == 0xF7)
      return false;
    return true;
  }
  if (cp >= 0x2C6 && cp <= 0x2D1) return true;
  if (cp >= 0x370 && cp <= 0x1FFF) {
    if (cp >= 0x370 && cp <= 0x3FF) return cp != 0x375 && cp != 0x37E &&
                                            cp != 0x384 && cp != 0x385 &&
                                            cp != 0x387 && cp != 0x38B &&
                                            cp != 0x38D && cp != 0x3A2;
    return true;
  }
  if (cp >= 0x3040 && cp <= 0x30FF) return true;   // kana
  if (cp >= 0x3400 && cp <= 0x4DBF) return true;   // CJK ext A
  if (cp >= 0x4E00 && cp <= 0x9FFF) return true;   // CJK
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;   // Hangul
  if (cp >= 0xF900 && cp <= 0xFAFF) return true;   // CJK compat
  if (cp >= 0x20000 && cp <= 0x3134F) return true;
  return false;
}

std::string html_unescape_once(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] != '&') {
      out.push_back(in[i]);
      continue;
    }
    const size_t semi = in.find(';', i + 1);
    if (semi == std::string::npos || semi - i > 12) {
      out.push_back('&');
      continue;
    }
    const std::string ent = in.substr(i + 1, semi - i - 1);
    std::string repl;
    if (ent == "amp") repl = "&";
    else if (ent == "lt") repl = "<";
    else if (ent == "gt") repl = ">";
    else if (ent == "quot") repl = "\"";
    else if (ent == "apos") repl = "'";
    else if (ent == "nbsp") repl = "\xC2\xA0";
    else if (ent.size() >= 2 && ent[0] == '#') {
      uint32_t cp = 0;
      bool ok = true;
      if (ent[1] == 'x' || ent[1] == 'X') {
        if (ent.size() < 3 || ent.size() > 9) ok = false;
        for (size_t k = 2; k < ent.size() && ok; ++k) {
          const char c = ent[k];
          if (c >= '0' && c <= '9') cp = cp * 16 + uint32_t(c - '0');
          else if (c >= 'a' && c <= 'f') cp = cp * 16 + uint32_t(c - 'a' + 10);
          else if (c >= 'A' && c <= 'F') cp = cp * 16 + uint32_t(c - 'A' + 10);
          else ok = false;
        }
      } else {
        if (ent.size() > 8) ok = false;
        for (size_t k = 1; k < ent.size() && ok; ++k) {
          const char c = ent[k];
          if (c >= '0' && c <= '9') cp = cp * 10 + uint32_t(c - '0');
          else ok = false;
        }
      }
      if (ok && cp <= 0x10FFFF) {
        append_utf8(repl, cp);
      } else {
        repl.clear();
        repl = in.substr(i, semi - i + 1);
        i = semi;
      }
    } else {
      out.push_back('&');
      continue;
    }
    out += repl;
    i = semi;
  }
  return out;
}

std::string clean_text(const std::string& in) {
  std::string s = html_unescape_once(html_unescape_once(in));
  // whitespace_clean: collapse runs of whitespace to a single space, strip.
  std::string collapsed;
  collapsed.reserve(s.size());
  bool pending_space = false;
  for (size_t i = 0; i < s.size();) {
    size_t len = 1;
    const uint32_t cp = decode_utf8(s, i, &len);
    if (is_space_cp(cp)) {
      if (!collapsed.empty()) pending_space = true;
    } else {
      if (pending_space) collapsed.push_back(' ');
      pending_space = false;
      collapsed.append(s, i, len);
    }
    i += len;
  }
  // .lower(): ASCII and Latin-1 uppercase.
  std::string out;
  out.reserve(collapsed.size());
  for (size_t i = 0; i < collapsed.size();) {
    size_t len = 1;
    uint32_t cp = decode_utf8(collapsed, i, &len);
    if ((cp >= 'A' && cp <= 'Z') ||
        (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7)) {
      cp += 0x20;
      append_utf8(out, cp);
    } else {
      out.append(collapsed, i, len);
    }
    i += len;
  }
  return out;
}

}  // namespace

std::expected<ClipTokenizer, std::string> ClipTokenizer::load(
    const std::filesystem::path& vocab_path) {
  std::ifstream f(vocab_path, std::ios::binary);
  if (!f) {
    return std::unexpected(vocab_path.string() + ": cannot open CLIP BPE vocab");
  }
  std::string data((std::istreambuf_iterator<char>(f)),
                   std::istreambuf_iterator<char>());
  std::vector<std::string> lines;
  {
    size_t start = 0;
    while (start <= data.size()) {
      const size_t nl = data.find('\n', start);
      if (nl == std::string::npos) {
        lines.push_back(data.substr(start));
        break;
      }
      std::string line = data.substr(start, nl - start);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      lines.push_back(std::move(line));
      start = nl + 1;
    }
  }
  if (lines.size() < 48895) {
    return std::unexpected(vocab_path.string() +
                           ": CLIP BPE vocab has too few lines");
  }

  ClipTokenizer tok;
  // bytes_to_unicode(): printable ASCII, then Latin-1 letters/symbols, then
  // remaining bytes in ascending order mapped to U+0100+.
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) bs.push_back(b);
  for (int b = 161; b <= 172; ++b) bs.push_back(b);
  for (int b = 174; b <= 255; ++b) bs.push_back(b);
  std::vector<uint32_t> cs;
  cs.reserve(256);
  for (int b : bs) cs.push_back(uint32_t(b));
  std::array<bool, 256> present{};
  for (int b : bs) present[size_t(b)] = true;
  uint32_t next_missing = 256;
  for (int b = 0; b < 256; ++b) {
    if (!present[size_t(b)]) {
      bs.push_back(b);
      cs.push_back(next_missing++);
    }
  }
  // The missing-byte counter is simply 256 + order among missing bytes; bs and
  // cs now have 256 entries in vocabulary order.
  tok.byte_encoder_.resize(256);
  std::array<int, 256> byte_pos{};
  for (size_t i = 0; i < 256; ++i) {
    std::string s;
    append_utf8(s, cs[i]);
    tok.byte_encoder_[size_t(bs[i])] = s;
    tok.encoder_[s] = static_cast<int64_t>(i);
    byte_pos[size_t(bs[i])] = int(i);
  }
  // '</w>' variants: ids 256..511 in vocabulary (byte) order.
  for (size_t b = 0; b < 256; ++b) {
    const std::string s = tok.byte_encoder_[b] + "</w>";
    tok.encoder_[s] = static_cast<int64_t>(256 + byte_pos[b]);
  }
  // Merges: lines[1:48895] -> ids 512..49405.
  constexpr int kNumMerges = 49408 - 512 - 2;
  for (int m = 0; m < kNumMerges; ++m) {
    const std::string& line = lines[size_t(1 + m)];
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) {
      return std::unexpected(vocab_path.string() +
                             ": malformed CLIP BPE merge line");
    }
    const std::string a = line.substr(0, sp);
    const std::string b = line.substr(sp + 1);
    tok.ranks_[a + '\x01' + b] = m;
    tok.encoder_[a + b] = static_cast<int64_t>(512 + m);
  }
  tok.encoder_["<|startoftext|>"] = kSot;
  tok.encoder_["<|endoftext|>"] = kEot;
  return tok;
}

std::string ClipTokenizer::bpe(const std::string& token) const {
  auto cached = cache_.find(token);
  if (cached != cache_.end()) return cached->second;

  std::vector<std::string> word = utf8_chars(token);
  if (word.empty()) return "";
  word.back() += "</w>";
  auto get_pairs = [](const std::vector<std::string>& w) {
    std::set<std::string> pairs;
    for (size_t i = 0; i + 1 < w.size(); ++i) {
      pairs.insert(w[i] + '\x01' + w[i + 1]);
    }
    return pairs;
  };
  auto pairs = get_pairs(word);
  if (pairs.empty()) {
    const std::string res = word[0];
    cache_[token] = res;
    return res;
  }
  const int kInf = std::numeric_limits<int>::max();
  while (true) {
    std::string best_key;
    int best_rank = kInf;
    for (const std::string& pair : pairs) {
      auto it = ranks_.find(pair);
      if (it != ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_key = pair;
      }
    }
    if (best_key.empty()) break;
    const size_t sep = best_key.find('\x01');
    const std::string first = best_key.substr(0, sep);
    const std::string second = best_key.substr(sep + 1);
    std::vector<std::string> new_word;
    size_t i = 0;
    while (i < word.size()) {
      size_t j = i;
      bool found = false;
      while (j < word.size()) {
        if (word[j] == first) {
          found = true;
          break;
        }
        ++j;
      }
      if (!found) {
        while (i < word.size()) new_word.push_back(word[i++]);
        break;
      }
      while (i < j) new_word.push_back(word[i++]);
      if (i < word.size() - 1 && word[i] == first &&
          word[i + 1] == second) {
        new_word.push_back(first + second);
        i += 2;
      } else {
        new_word.push_back(word[i++]);
      }
    }
    word = std::move(new_word);
    if (word.size() == 1) break;
    pairs = get_pairs(word);
  }
  std::string out;
  for (size_t i = 0; i < word.size(); ++i) {
    if (i) out.push_back(' ');
    out += word[i];
  }
  cache_[token] = out;
  return out;
}

std::vector<std::string> ClipTokenizer::regex_tokens(
    std::string_view text_view) const {
  const std::string text(text_view);
  std::vector<std::string> out;
  size_t i = 0;
  auto ci_starts = [&](size_t pos, const char* pat) {
    const size_t n = std::char_traits<char>::length(pat);
    if (pos + n > text.size()) return false;
    for (size_t k = 0; k < n; ++k) {
      char c = text[pos + k];
      if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
      if (c != pat[k]) return false;
    }
    return true;
  };
  while (i < text.size()) {
    // Contractions: 's|'t|'re|'ve|'m|'ll|'d (case-insensitive).
    if (text[i] == '\'') {
      static constexpr const char* kContractions[] = {
          "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
      bool matched = false;
      for (const char* c : kContractions) {
        if (ci_starts(i, c)) {
          const size_t n = std::char_traits<char>::length(c);
          out.push_back(text.substr(i, n));
          i += n;
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }
    size_t len = 1;
    const uint32_t cp = decode_utf8(text, i, &len);
    if (is_space_cp(cp)) {
      ++i;  // whitespace not in pattern
      continue;
    }
    if (is_letter_cp(cp)) {
      const size_t start = i;
      i += len;
      while (i < text.size()) {
        size_t l2 = 1;
        const uint32_t c2 = decode_utf8(text, i, &l2);
        if (!is_letter_cp(c2)) break;
        i += l2;
      }
      out.push_back(text.substr(start, i - start));
      continue;
    }
    if (is_digit_cp(cp)) {
      out.push_back(text.substr(i, len));
      i += len;
      continue;
    }
    // [^\s\p{L}\p{N}]+
    const size_t start = i;
    while (i < text.size()) {
      size_t l2 = 1;
      const uint32_t c2 = decode_utf8(text, i, &l2);
      if (is_space_cp(c2) || is_letter_cp(c2) || is_digit_cp(c2)) break;
      i += l2;
    }
    out.push_back(text.substr(start, i - start));
  }
  return out;
}

std::vector<int64_t> ClipTokenizer::encode_raw(std::string_view text) const {
  const std::string cleaned = clean_text(std::string(text));
  std::vector<int64_t> ids;
  ids.push_back(kSot);
  for (const std::string& tok : regex_tokens(cleaned)) {
    std::string mapped;
    mapped.reserve(tok.size() * 2);
    for (unsigned char b : tok) mapped += byte_encoder_[b];
    std::istringstream bpe_stream(bpe(mapped));
    std::string piece;
    while (bpe_stream >> piece) {
      auto it = encoder_.find(piece);
      if (it != encoder_.end()) ids.push_back(it->second);
    }
  }
  ids.push_back(kEot);
  return ids;
}

std::vector<int64_t> ClipTokenizer::encode(std::string_view text) const {
  std::vector<int64_t> ids = encode_raw(text);
  if (static_cast<int64_t>(ids.size()) > kContextLength) {
    ids.resize(kContextLength);
    ids[kContextLength - 1] = kEot;
  }
  ids.resize(kContextLength, 0);
  return ids;
}

}  // namespace sonicboom::mm
