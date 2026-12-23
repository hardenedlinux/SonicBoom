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

#include "sonicboom/vocab/xlmr_tokenizer.h"

#include "../safetensors/json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::vocab {
namespace {

using safetensors::detail::JsonValue;

constexpr const char* kMetaspace = "\xE2\x96\x81";  // U+2581

// Unicode classification table used to approximate the extended grapheme
// cluster boundaries the tokenizer normalizer applies before the charmap
// pass. Flags: bit 1 = Extend/SpacingMark, bit 2 = Control (excluding ZWNJ and
// ZWJ, which attach to the preceding cluster as Extend). Generated from the
// Unicode general categories with the Grapheme_Extend/SpaceMark extras.
// Generated from Unicode general categories: bit 1 = Extend/SpacingMark, bit 2 = Control.
struct URange { uint32_t lo, hi; uint8_t flags; };
constexpr URange kUnicodeRanges[] = {
    {0x0, 0x1F, 2},
    {0x7F, 0x9F, 2},
    {0xAD, 0xAD, 2},
    {0x300, 0x36F, 1},
    {0x483, 0x489, 1},
    {0x591, 0x5BD, 1},
    {0x5BF, 0x5BF, 1},
    {0x5C1, 0x5C2, 1},
    {0x5C4, 0x5C5, 1},
    {0x5C7, 0x5C7, 1},
    {0x600, 0x605, 2},
    {0x610, 0x61A, 1},
    {0x61C, 0x61C, 2},
    {0x64B, 0x65F, 1},
    {0x670, 0x670, 1},
    {0x6D6, 0x6DC, 1},
    {0x6DD, 0x6DD, 2},
    {0x6DF, 0x6E4, 1},
    {0x6E7, 0x6E8, 1},
    {0x6EA, 0x6ED, 1},
    {0x70F, 0x70F, 2},
    {0x711, 0x711, 1},
    {0x730, 0x74A, 1},
    {0x7A6, 0x7B0, 1},
    {0x7EB, 0x7F3, 1},
    {0x7FD, 0x7FD, 1},
    {0x816, 0x819, 1},
    {0x81B, 0x823, 1},
    {0x825, 0x827, 1},
    {0x829, 0x82D, 1},
    {0x859, 0x85B, 1},
    {0x890, 0x891, 2},
    {0x898, 0x89F, 1},
    {0x8CA, 0x8E1, 1},
    {0x8E2, 0x8E2, 2},
    {0x8E3, 0x903, 1},
    {0x93A, 0x93C, 1},
    {0x93E, 0x94F, 1},
    {0x951, 0x957, 1},
    {0x962, 0x963, 1},
    {0x981, 0x983, 1},
    {0x9BC, 0x9BC, 1},
    {0x9BE, 0x9C4, 1},
    {0x9C7, 0x9C8, 1},
    {0x9CB, 0x9CD, 1},
    {0x9D7, 0x9D7, 1},
    {0x9E2, 0x9E3, 1},
    {0x9FE, 0x9FE, 1},
    {0xA01, 0xA03, 1},
    {0xA3C, 0xA3C, 1},
    {0xA3E, 0xA42, 1},
    {0xA47, 0xA48, 1},
    {0xA4B, 0xA4D, 1},
    {0xA51, 0xA51, 1},
    {0xA70, 0xA71, 1},
    {0xA75, 0xA75, 1},
    {0xA81, 0xA83, 1},
    {0xABC, 0xABC, 1},
    {0xABE, 0xAC5, 1},
    {0xAC7, 0xAC9, 1},
    {0xACB, 0xACD, 1},
    {0xAE2, 0xAE3, 1},
    {0xAFA, 0xAFF, 1},
    {0xB01, 0xB03, 1},
    {0xB3C, 0xB3C, 1},
    {0xB3E, 0xB44, 1},
    {0xB47, 0xB48, 1},
    {0xB4B, 0xB4D, 1},
    {0xB55, 0xB57, 1},
    {0xB62, 0xB63, 1},
    {0xB82, 0xB82, 1},
    {0xBBE, 0xBC2, 1},
    {0xBC6, 0xBC8, 1},
    {0xBCA, 0xBCD, 1},
    {0xBD7, 0xBD7, 1},
    {0xC00, 0xC04, 1},
    {0xC3C, 0xC3C, 1},
    {0xC3E, 0xC44, 1},
    {0xC46, 0xC48, 1},
    {0xC4A, 0xC4D, 1},
    {0xC55, 0xC56, 1},
    {0xC62, 0xC63, 1},
    {0xC81, 0xC83, 1},
    {0xCBC, 0xCBC, 1},
    {0xCBE, 0xCC4, 1},
    {0xCC6, 0xCC8, 1},
    {0xCCA, 0xCCD, 1},
    {0xCD5, 0xCD6, 1},
    {0xCE2, 0xCE3, 1},
    {0xCF3, 0xCF3, 1},
    {0xD00, 0xD03, 1},
    {0xD3B, 0xD3C, 1},
    {0xD3E, 0xD44, 1},
    {0xD46, 0xD48, 1},
    {0xD4A, 0xD4D, 1},
    {0xD57, 0xD57, 1},
    {0xD62, 0xD63, 1},
    {0xD81, 0xD83, 1},
    {0xDCA, 0xDCA, 1},
    {0xDCF, 0xDD4, 1},
    {0xDD6, 0xDD6, 1},
    {0xDD8, 0xDDF, 1},
    {0xDF2, 0xDF3, 1},
    {0xE31, 0xE31, 1},
    {0xE34, 0xE3A, 1},
    {0xE47, 0xE4E, 1},
    {0xEB1, 0xEB1, 1},
    {0xEB4, 0xEBC, 1},
    {0xEC8, 0xECE, 1},
    {0xF18, 0xF19, 1},
    {0xF35, 0xF35, 1},
    {0xF37, 0xF37, 1},
    {0xF39, 0xF39, 1},
    {0xF3E, 0xF3F, 1},
    {0xF71, 0xF84, 1},
    {0xF86, 0xF87, 1},
    {0xF8D, 0xF97, 1},
    {0xF99, 0xFBC, 1},
    {0xFC6, 0xFC6, 1},
    {0x102B, 0x103E, 1},
    {0x1056, 0x1059, 1},
    {0x105E, 0x1060, 1},
    {0x1062, 0x1064, 1},
    {0x1067, 0x106D, 1},
    {0x1071, 0x1074, 1},
    {0x1082, 0x108D, 1},
    {0x108F, 0x108F, 1},
    {0x109A, 0x109D, 1},
    {0x135D, 0x135F, 1},
    {0x1712, 0x1715, 1},
    {0x1732, 0x1734, 1},
    {0x1752, 0x1753, 1},
    {0x1772, 0x1773, 1},
    {0x17B4, 0x17D3, 1},
    {0x17DD, 0x17DD, 1},
    {0x180B, 0x180D, 1},
    {0x180E, 0x180E, 2},
    {0x180F, 0x180F, 1},
    {0x1885, 0x1886, 1},
    {0x18A9, 0x18A9, 1},
    {0x1920, 0x192B, 1},
    {0x1930, 0x193B, 1},
    {0x1A17, 0x1A1B, 1},
    {0x1A55, 0x1A5E, 1},
    {0x1A60, 0x1A7C, 1},
    {0x1A7F, 0x1A7F, 1},
    {0x1AB0, 0x1ACE, 1},
    {0x1B00, 0x1B04, 1},
    {0x1B34, 0x1B44, 1},
    {0x1B6B, 0x1B73, 1},
    {0x1B80, 0x1B82, 1},
    {0x1BA1, 0x1BAD, 1},
    {0x1BE6, 0x1BF3, 1},
    {0x1C24, 0x1C37, 1},
    {0x1CD0, 0x1CD2, 1},
    {0x1CD4, 0x1CE8, 1},
    {0x1CED, 0x1CED, 1},
    {0x1CF4, 0x1CF4, 1},
    {0x1CF7, 0x1CF9, 1},
    {0x1DC0, 0x1DFF, 1},
    {0x200B, 0x200B, 2},
    {0x200C, 0x200D, 1},
    {0x200E, 0x200F, 2},
    {0x2028, 0x202E, 2},
    {0x2060, 0x2064, 2},
    {0x2066, 0x206F, 2},
    {0x20D0, 0x20F0, 1},
    {0x2CEF, 0x2CF1, 1},
    {0x2D7F, 0x2D7F, 1},
    {0x2DE0, 0x2DFF, 1},
    {0x302A, 0x302F, 1},
    {0x3099, 0x309A, 1},
    {0xA66F, 0xA672, 1},
    {0xA674, 0xA67D, 1},
    {0xA69E, 0xA69F, 1},
    {0xA6F0, 0xA6F1, 1},
    {0xA802, 0xA802, 1},
    {0xA806, 0xA806, 1},
    {0xA80B, 0xA80B, 1},
    {0xA823, 0xA827, 1},
    {0xA82C, 0xA82C, 1},
    {0xA880, 0xA881, 1},
    {0xA8B4, 0xA8C5, 1},
    {0xA8E0, 0xA8F1, 1},
    {0xA8FF, 0xA8FF, 1},
    {0xA926, 0xA92D, 1},
    {0xA947, 0xA953, 1},
    {0xA980, 0xA983, 1},
    {0xA9B3, 0xA9C0, 1},
    {0xA9E5, 0xA9E5, 1},
    {0xAA29, 0xAA36, 1},
    {0xAA43, 0xAA43, 1},
    {0xAA4C, 0xAA4D, 1},
    {0xAA7B, 0xAA7D, 1},
    {0xAAB0, 0xAAB0, 1},
    {0xAAB2, 0xAAB4, 1},
    {0xAAB7, 0xAAB8, 1},
    {0xAABE, 0xAABF, 1},
    {0xAAC1, 0xAAC1, 1},
    {0xAAEB, 0xAAEF, 1},
    {0xAAF5, 0xAAF6, 1},
    {0xABE3, 0xABEA, 1},
    {0xABEC, 0xABED, 1},
    {0xD800, 0xDFFF, 3},
    {0xFB1E, 0xFB1E, 1},
    {0xFE00, 0xFE0F, 1},
    {0xFE20, 0xFE2F, 1},
    {0xFEFF, 0xFEFF, 2},
    {0xFF9E, 0xFF9F, 1},
    {0xFFF9, 0xFFFB, 2},
    {0x101FD, 0x101FD, 1},
    {0x102E0, 0x102E0, 1},
    {0x10376, 0x1037A, 1},
    {0x10A01, 0x10A03, 1},
    {0x10A05, 0x10A06, 1},
    {0x10A0C, 0x10A0F, 1},
    {0x10A38, 0x10A3A, 1},
    {0x10A3F, 0x10A3F, 1},
    {0x10AE5, 0x10AE6, 1},
    {0x10D24, 0x10D27, 1},
    {0x10EAB, 0x10EAC, 1},
    {0x10EFD, 0x10EFF, 1},
    {0x10F46, 0x10F50, 1},
    {0x10F82, 0x10F85, 1},
    {0x11000, 0x11002, 1},
    {0x11038, 0x11046, 1},
    {0x11070, 0x11070, 1},
    {0x11073, 0x11074, 1},
    {0x1107F, 0x11082, 1},
    {0x110B0, 0x110BA, 1},
    {0x110BD, 0x110BD, 2},
    {0x110C2, 0x110C2, 1},
    {0x110CD, 0x110CD, 2},
    {0x11100, 0x11102, 1},
    {0x11127, 0x11134, 1},
    {0x11145, 0x11146, 1},
    {0x11173, 0x11173, 1},
    {0x11180, 0x11182, 1},
    {0x111B3, 0x111C0, 1},
    {0x111C9, 0x111CC, 1},
    {0x111CE, 0x111CF, 1},
    {0x1122C, 0x11237, 1},
    {0x1123E, 0x1123E, 1},
    {0x11241, 0x11241, 1},
    {0x112DF, 0x112EA, 1},
    {0x11300, 0x11303, 1},
    {0x1133B, 0x1133C, 1},
    {0x1133E, 0x11344, 1},
    {0x11347, 0x11348, 1},
    {0x1134B, 0x1134D, 1},
    {0x11357, 0x11357, 1},
    {0x11362, 0x11363, 1},
    {0x11366, 0x1136C, 1},
    {0x11370, 0x11374, 1},
    {0x11435, 0x11446, 1},
    {0x1145E, 0x1145E, 1},
    {0x114B0, 0x114C3, 1},
    {0x115AF, 0x115B5, 1},
    {0x115B8, 0x115C0, 1},
    {0x115DC, 0x115DD, 1},
    {0x11630, 0x11640, 1},
    {0x116AB, 0x116B7, 1},
    {0x1171D, 0x1172B, 1},
    {0x1182C, 0x1183A, 1},
    {0x11930, 0x11935, 1},
    {0x11937, 0x11938, 1},
    {0x1193B, 0x1193E, 1},
    {0x11940, 0x11940, 1},
    {0x11942, 0x11943, 1},
    {0x119D1, 0x119D7, 1},
    {0x119DA, 0x119E0, 1},
    {0x119E4, 0x119E4, 1},
    {0x11A01, 0x11A0A, 1},
    {0x11A33, 0x11A39, 1},
    {0x11A3B, 0x11A3E, 1},
    {0x11A47, 0x11A47, 1},
    {0x11A51, 0x11A5B, 1},
    {0x11A8A, 0x11A99, 1},
    {0x11C2F, 0x11C36, 1},
    {0x11C38, 0x11C3F, 1},
    {0x11C92, 0x11CA7, 1},
    {0x11CA9, 0x11CB6, 1},
    {0x11D31, 0x11D36, 1},
    {0x11D3A, 0x11D3A, 1},
    {0x11D3C, 0x11D3D, 1},
    {0x11D3F, 0x11D45, 1},
    {0x11D47, 0x11D47, 1},
    {0x11D8A, 0x11D8E, 1},
    {0x11D90, 0x11D91, 1},
    {0x11D93, 0x11D97, 1},
    {0x11EF3, 0x11EF6, 1},
    {0x11F00, 0x11F01, 1},
    {0x11F03, 0x11F03, 1},
    {0x11F34, 0x11F3A, 1},
    {0x11F3E, 0x11F42, 1},
    {0x13430, 0x1343F, 2},
    {0x13440, 0x13440, 1},
    {0x13447, 0x13455, 1},
    {0x16AF0, 0x16AF4, 1},
    {0x16B30, 0x16B36, 1},
    {0x16F4F, 0x16F4F, 1},
    {0x16F51, 0x16F87, 1},
    {0x16F8F, 0x16F92, 1},
    {0x16FE4, 0x16FE4, 1},
    {0x16FF0, 0x16FF1, 1},
    {0x1BC9D, 0x1BC9E, 1},
    {0x1BCA0, 0x1BCA3, 2},
    {0x1CF00, 0x1CF2D, 1},
    {0x1CF30, 0x1CF46, 1},
    {0x1D165, 0x1D169, 1},
    {0x1D16D, 0x1D172, 1},
    {0x1D173, 0x1D17A, 2},
    {0x1D17B, 0x1D182, 1},
    {0x1D185, 0x1D18B, 1},
    {0x1D1AA, 0x1D1AD, 1},
    {0x1D242, 0x1D244, 1},
    {0x1DA00, 0x1DA36, 1},
    {0x1DA3B, 0x1DA6C, 1},
    {0x1DA75, 0x1DA75, 1},
    {0x1DA84, 0x1DA84, 1},
    {0x1DA9B, 0x1DA9F, 1},
    {0x1DAA1, 0x1DAAF, 1},
    {0x1E000, 0x1E006, 1},
    {0x1E008, 0x1E018, 1},
    {0x1E01B, 0x1E021, 1},
    {0x1E023, 0x1E024, 1},
    {0x1E026, 0x1E02A, 1},
    {0x1E08F, 0x1E08F, 1},
    {0x1E130, 0x1E136, 1},
    {0x1E2AE, 0x1E2AE, 1},
    {0x1E2EC, 0x1E2EF, 1},
    {0x1E4EC, 0x1E4EF, 1},
    {0x1E8D0, 0x1E8D6, 1},
    {0x1E944, 0x1E94A, 1},
    {0x1F3FB, 0x1F3FF, 1},
    {0xE0001, 0xE0001, 2},
    {0xE0020, 0xE007F, 1},
    {0xE0100, 0xE01EF, 1},
};


uint8_t unicode_flags(uint32_t cp) {
  size_t lo = 0;
  size_t hi = sizeof(kUnicodeRanges) / sizeof(kUnicodeRanges[0]);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (cp < kUnicodeRanges[mid].lo) {
      hi = mid;
    } else if (cp > kUnicodeRanges[mid].hi) {
      lo = mid + 1;
    } else {
      return kUnicodeRanges[mid].flags;
    }
  }
  return 0;
}

bool is_extend(uint32_t cp) { return (unicode_flags(cp) & 1) != 0; }
bool is_control(uint32_t cp) { return (unicode_flags(cp) & 2) != 0; }

int utf8_len(unsigned char b) {
  if (b < 0x80) return 1;
  if ((b >> 5) == 0x6) return 2;
  if ((b >> 4) == 0xe) return 3;
  if ((b >> 3) == 0x1e) return 4;
  return 1;
}

// Decode one UTF-8 scalar; invalid bytes yield cp = 0xFFFD and length 1 while
// leaving the original bytes intact in the input string.
uint32_t decode_utf8(const char* p, size_t avail, int* len) {
  const auto b0 = static_cast<unsigned char>(p[0]);
  if (b0 < 0x80) {
    *len = 1;
    return b0;
  }
  const int n = utf8_len(b0);
  if (n <= 1 || static_cast<size_t>(n) > avail) {
    *len = 1;
    return 0xFFFD;
  }
  uint32_t cp = 0;
  if (n == 2) {
    cp = b0 & 0x1Fu;
  } else if (n == 3) {
    cp = b0 & 0x0Fu;
  } else {
    cp = b0 & 0x07u;
  }
  for (int i = 1; i < n; ++i) {
    const auto bi = static_cast<unsigned char>(p[i]);
    if ((bi & 0xC0) != 0x80) {
      *len = 1;
      return 0xFFFD;
    }
    cp = (cp << 6) | (bi & 0x3Fu);
  }
  *len = n;
  return cp;
}

// Rust char::is_whitespace (Unicode White_Space plus the ASCII separators).
bool is_whitespace(uint32_t cp) {
  if (cp >= 0x09 && cp <= 0x0D) return true;
  if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
  if (cp >= 0x2000 && cp <= 0x200A) return true;
  return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

std::expected<std::string, std::string> read_file(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + path.string());
  std::vector<char> buf((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  if (!in.good() && !in.eof()) {
    return std::unexpected("cannot read " + path.string());
  }
  return std::string(buf.begin(), buf.end());
}

int base64_value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::expected<std::vector<uint8_t>, std::string> base64_decode(
    std::string_view in) {
  std::vector<uint8_t> out;
  out.reserve((in.size() / 4) * 3);
  uint32_t acc = 0;
  int bits = 0;
  for (char ch : in) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '=') break;
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    const int v = base64_value(c);
    if (v < 0) return std::unexpected("tokenizer.json: invalid base64 charsmap");
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

int64_t as_int(const JsonValue& v) {
  return v.is_integer ? v.integer : static_cast<int64_t>(v.number);
}

constexpr double kUnknownScoreOffset = 10.0;

}  // namespace

struct XlmrTokenizer::Impl {
  struct Piece {
    int32_t id = 0;
    double score = 0.0;
  };
  struct AddedToken {
    std::string text;
    int32_t id = 0;
  };

  // Precompiled (Darts-clone double-array trie + normalized string blob).
  std::vector<uint32_t> units;
  std::vector<uint8_t> normalized_blob;
  bool has_charsmap = false;

  std::unordered_map<std::string, Piece> pieces;
  size_t max_piece_bytes = 0;
  double min_score = 0.0;
  int32_t unk_id = 3;
  std::vector<AddedToken> added;

  // Darts-clone commonPrefixSearch: returns the first prefix match as
  // (matched bytes, replacement string).
  bool transform_prefix(const char* data, size_t len, size_t* match_len,
                        std::string* repl) const {
    if (!has_charsmap || units.empty() || len == 0) return false;
    uint32_t node = 0;
    auto unit_at = [&](uint32_t idx) -> uint32_t { return units[idx]; };
    auto offset_of = [](uint32_t u) -> uint32_t {
      return (u >> 10) << ((u & (1u << 9)) >> 6);
    };
    auto label_of = [](uint32_t u) -> uint32_t {
      return u & ((1u << 31) | 0xFFu);
    };
    auto has_leaf = [](uint32_t u) -> bool { return ((u >> 8) & 1u) != 0; };
    auto value_of = [](uint32_t u) -> uint32_t {
      return u & ((1u << 31) - 1u);
    };
    uint32_t unit = unit_at(0);
    node ^= offset_of(unit);
    for (size_t i = 0; i < len; ++i) {
      const uint32_t c = static_cast<unsigned char>(data[i]);
      node ^= c;
      if (node >= units.size()) break;
      unit = unit_at(node);
      if (label_of(unit) != c) break;
      node ^= offset_of(unit);
      if (has_leaf(unit)) {
        if (node >= units.size()) return false;
        const uint32_t val = value_of(unit_at(node));
        if (val >= normalized_blob.size()) return false;
        const size_t start = val;
        size_t end = start;
        while (end < normalized_blob.size() && normalized_blob[end] != 0) ++end;
        *match_len = i + 1;
        repl->assign(reinterpret_cast<const char*>(normalized_blob.data() + start),
                     end - start);
        return true;
      }
    }
    return false;
  }

  std::string normalize(std::string_view text) const {
    struct Span {
      size_t pos;
      size_t len;
      uint32_t cp;
      bool crlf = false;
    };
    std::vector<Span> chars;
    chars.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
      int n = 1;
      const uint32_t cp = decode_utf8(text.data() + pos, text.size() - pos, &n);
      Span s;
      s.pos = pos;
      s.len = static_cast<size_t>(n);
      s.cp = cp;
      chars.push_back(s);
      pos += static_cast<size_t>(n);
    }

    std::string out;
    out.reserve(text.size());
    auto emit_char = [&](const Span& s) {
      size_t ml = 0;
      std::string repl;
      if (transform_prefix(text.data() + s.pos, s.len, &ml, &repl) && ml == s.len) {
        out += repl;
      } else {
        out.append(text.data() + s.pos, s.len);
      }
    };

    size_t i = 0;
    while (i < chars.size()) {
      const Span& c = chars[i];
      if (is_control(c.cp)) {
        if (c.cp == '\r' && i + 1 < chars.size() &&
            chars[i + 1].cp == '\n') {
          // CRLF is one grapheme cluster in the tokenizer pipeline; the
          // charmap prefix rule maps the leading CR to a space.
          size_t ml = 0;
          std::string repl;
          const size_t span_len = c.len + chars[i + 1].len;
          if (transform_prefix(text.data() + c.pos, span_len, &ml, &repl) &&
              ml == span_len) {
            out += repl;
          } else {
            out.append(text.data() + c.pos, c.len);
            out.append(text.data() + chars[i + 1].pos, chars[i + 1].len);
          }
          i += 2;
          continue;
        }
        emit_char(c);
        ++i;
        continue;
      }
      // Extend the cluster over following Extend/SpacingMark characters.
      size_t j = i + 1;
      while (j < chars.size() && is_extend(chars[j].cp)) ++j;
      size_t total = 0;
      for (size_t k = i; k < j; ++k) total += chars[k].len;
      if (total < 6) {
        size_t ml = 0;
        std::string repl;
        if (transform_prefix(text.data() + c.pos, total, &ml, &repl) &&
            ml == total) {
          out += repl;
        } else {
          for (size_t k = i; k < j; ++k) emit_char(chars[k]);
        }
      } else {
        for (size_t k = i; k < j; ++k) emit_char(chars[k]);
      }
      i = j;
    }
    return out;
  }

  std::vector<int32_t> encode_segment(std::string_view text) const {
    const std::string norm = normalize(text);
    std::vector<int32_t> ids;
    // WhitespaceSplit + Metaspace: split the normalized string on Unicode
    // whitespace; every word becomes "▁" + word.
    size_t pos = 0;
    std::string word;
    while (pos < norm.size()) {
      int n = 1;
      const uint32_t cp = decode_utf8(norm.data() + pos, norm.size() - pos, &n);
      if (is_whitespace(cp)) {
        if (!word.empty()) {
          viterbi_word(word, &ids);
          word.clear();
        }
      } else {
        word.append(norm.data() + pos, static_cast<size_t>(n));
      }
      pos += static_cast<size_t>(n);
    }
    if (!word.empty()) viterbi_word(word, &ids);
    return ids;
  }

  void viterbi_word(const std::string& word, std::vector<int32_t>* out) const {
    std::string pretoken;
    pretoken.reserve(word.size() + 3);
    pretoken += kMetaspace;
    pretoken += word;
    const size_t n = pretoken.size();

    // Character boundaries within the pretoken.
    std::vector<size_t> bounds;
    bounds.reserve(n + 1);
    bounds.push_back(0);
    size_t p = 0;
    while (p < n) {
      int len = utf8_len(static_cast<unsigned char>(pretoken[p]));
      if (len <= 1 || p + static_cast<size_t>(len) > n) len = 1;
      p += static_cast<size_t>(len);
      bounds.push_back(p);
    }
    const size_t m = bounds.size() - 1;
    std::vector<int32_t> pos_to_cp(n + 1, -1);
    for (size_t i = 0; i <= m; ++i) {
      pos_to_cp[bounds[i]] = static_cast<int32_t>(i);
    }

    const double neg = -1e30;
    std::vector<double> best(m + 1, neg);
    std::vector<int32_t> next_cp(m + 1, -1);
    std::vector<int32_t> next_id(m + 1, -1);
    best[m] = 0.0;
    const double unk_transition = min_score - kUnknownScoreOffset;
    std::string piece;
    piece.reserve(max_piece_bytes);

    for (size_t ci = m; ci-- > 0;) {
      const size_t p0 = bounds[ci];
      const size_t max_l = std::min(max_piece_bytes, n - p0);
      double bv = neg;
      int32_t bn_cp = -1;
      int32_t bn_id = -1;
      for (size_t l = 1; l <= max_l; ++l) {
        const int32_t pj = pos_to_cp[p0 + l];
        if (pj < 0) continue;
        if (best[static_cast<size_t>(pj)] <= neg / 2) continue;
        piece.assign(pretoken, p0, l);
        const auto it = pieces.find(piece);
        if (it == pieces.end()) continue;
        const double v = it->second.score + best[static_cast<size_t>(pj)];
        if (v > bv) {
          bv = v;
          bn_cp = pj;
          bn_id = it->second.id;
        }
      }
      {
        const int32_t pj = static_cast<int32_t>(ci + 1);
        const double v = unk_transition + best[static_cast<size_t>(pj)];
        if (v > bv) {
          bv = v;
          bn_cp = pj;
          bn_id = unk_id;
        }
      }
      best[ci] = bv;
      next_cp[ci] = bn_cp;
      next_id[ci] = bn_id;
    }

    size_t ci = 0;
    while (ci < m) {
      const int32_t pj = next_cp[ci];
      const int32_t id = next_id[ci];
      if (pj < 0 || static_cast<size_t>(pj) <= ci) break;
      if (id == unk_id && !out->empty() && out->back() == unk_id) {
        // Consecutive unknown tokens inside a word fuse into one <unk>.
      } else {
        out->push_back(id);
      }
      ci = static_cast<size_t>(pj);
    }
  }

  std::vector<int32_t> encode_content_impl(std::string_view text) const {
    if (added.empty()) return encode_segment(text);
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
      size_t best_pos = std::string_view::npos;
      const AddedToken* best = nullptr;
      for (const AddedToken& a : added) {
        const size_t found = text.find(a.text, pos);
        if (found == std::string_view::npos) continue;
        if (best == nullptr || found < best_pos ||
            (found == best_pos && a.text.size() > best->text.size())) {
          best_pos = found;
          best = &a;
        }
      }
      if (best == nullptr) {
        const auto seg = encode_segment(text.substr(pos));
        ids.insert(ids.end(), seg.begin(), seg.end());
        break;
      }
      if (best_pos > pos) {
        const auto seg = encode_segment(text.substr(pos, best_pos - pos));
        ids.insert(ids.end(), seg.begin(), seg.end());
      }
      ids.push_back(best->id);
      pos = best_pos + best->text.size();
    }
    return ids;
  }
};

XlmrTokenizer::XlmrTokenizer() = default;
XlmrTokenizer::~XlmrTokenizer() = default;

int32_t XlmrTokenizer::bos_id() const noexcept { return bos_id_; }
int32_t XlmrTokenizer::eos_id() const noexcept { return eos_id_; }
int32_t XlmrTokenizer::pad_id() const noexcept { return pad_id_; }
int32_t XlmrTokenizer::unk_id() const noexcept { return unk_id_; }
int64_t XlmrTokenizer::vocab_size() const noexcept { return vocab_size_; }

std::expected<std::unique_ptr<XlmrTokenizer>, std::string>
XlmrTokenizer::load(const std::filesystem::path& dir_or_json) {
  std::filesystem::path path = dir_or_json;
  if (std::filesystem::is_directory(path)) path /= "tokenizer.json";
  auto text = read_file(path);
  if (!text) return std::unexpected(text.error());
  std::string error;
  auto root = safetensors::detail::parse_json(*text, &error);
  if (!root) return std::unexpected("tokenizer.json: " + error);

  const JsonValue* model = root->find("model");
  if (!model) return std::unexpected("tokenizer.json: no model");
  const JsonValue* mtype = model->find("type");
  if (!mtype || mtype->type != JsonValue::Type::String ||
      mtype->string != "Unigram") {
    return std::unexpected("tokenizer.json: expected Unigram model");
  }
  const JsonValue* vocab = model->find("vocab");
  if (!vocab || vocab->type != JsonValue::Type::Array || vocab->array.empty()) {
    return std::unexpected("tokenizer.json: missing model.vocab");
  }

  auto tok = std::unique_ptr<XlmrTokenizer>(new XlmrTokenizer());
  auto impl = std::make_unique<Impl>();
  impl->pieces.reserve(vocab->array.size() * 2);
  double min_score = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < vocab->array.size(); ++i) {
    const JsonValue& entry = vocab->array[i];
    if (entry.type != JsonValue::Type::Array || entry.array.size() != 2 ||
        entry.array[0].type != JsonValue::Type::String ||
        entry.array[1].type != JsonValue::Type::Number) {
      return std::unexpected("tokenizer.json: malformed vocab entry " +
                             std::to_string(i));
    }
    const std::string& piece = entry.array[0].string;
    const double score = entry.array[1].number;
    impl->pieces[piece] = Impl::Piece{static_cast<int32_t>(i), score};
    impl->max_piece_bytes = std::max(impl->max_piece_bytes, piece.size());
    min_score = std::min(min_score, score);
  }
  if (impl->max_piece_bytes == 0) {
    return std::unexpected("tokenizer.json: empty vocabulary");
  }
  impl->min_score = min_score;
  if (const JsonValue* unk = model->find("unk_id");
      unk && unk->type == JsonValue::Type::Number) {
    impl->unk_id = static_cast<int32_t>(as_int(*unk));
  }
  if (const JsonValue* fb = model->find("byte_fallback");
      fb && fb->type == JsonValue::Type::Bool && fb->boolean) {
    return std::unexpected("tokenizer.json: byte_fallback not supported");
  }
  tok->vocab_size_ = static_cast<int64_t>(vocab->array.size());
  tok->unk_id_ = impl->unk_id;

  // Locate the Precompiled normalizer's charmap (directly or inside a
  // normalizer sequence).
  auto read_charmap = [&](const JsonValue& obj) -> std::expected<bool, std::string> {
    const JsonValue* type = obj.find("type");
    if (!type || type->type != JsonValue::Type::String) return false;
    if (type->string != "Precompiled") return false;
    const JsonValue* cm = obj.find("precompiled_charsmap");
    if (!cm || cm->type != JsonValue::Type::String) {
      return std::unexpected("tokenizer.json: Precompiled normalizer has no charmap");
    }
    auto raw = base64_decode(cm->string);
    if (!raw) return std::unexpected(raw.error());
    if (raw->size() < 4) {
      return std::unexpected("tokenizer.json: truncated charmap");
    }
    uint32_t trie_bytes = 0;
    std::memcpy(&trie_bytes, raw->data(), 4);
    if (trie_bytes == 0 || (trie_bytes % 4) != 0 ||
        static_cast<size_t>(trie_bytes) + 4 > raw->size()) {
      return std::unexpected("tokenizer.json: invalid charmap trie size");
    }
    const size_t units_count = trie_bytes / 4;
    impl->units.resize(units_count);
    std::memcpy(impl->units.data(), raw->data() + 4, trie_bytes);
    const unsigned char* blob_start = raw->data() + 4 + trie_bytes;
    const unsigned char* blob_end = raw->data() + raw->size();
    impl->normalized_blob.assign(blob_start, blob_end);
    impl->has_charsmap = true;
    return true;
  };
  if (const JsonValue* norm = root->find("normalizer");
      norm && norm->type == JsonValue::Type::Object) {
    if (const JsonValue* seq = norm->find("normalizers");
        seq && seq->type == JsonValue::Type::Array) {
      for (const JsonValue& part : seq->array) {
        auto r = read_charmap(part);
        if (!r) return std::unexpected(r.error());
        if (*r) break;
      }
    } else {
      auto r = read_charmap(*norm);
      if (!r) return std::unexpected(r.error());
    }
  }
  // A tokenizer without a Precompiled charmap (for example a small synthetic
  // tokenizer.json with a null normalizer) still runs the rest of the pipeline
  // with normalization as an identity over Unicode graphemes.

  // Added tokens: emitted whole when their literal text appears in the input.
  if (const JsonValue* added = root->find("added_tokens");
      added && added->type == JsonValue::Type::Array) {
    for (const JsonValue& entry : added->array) {
      if (entry.type != JsonValue::Type::Object) continue;
      const JsonValue* content = entry.find("content");
      const JsonValue* id = entry.find("id");
      if (!content || content->type != JsonValue::Type::String || !id ||
          id->type != JsonValue::Type::Number) {
        continue;
      }
      const bool special = (entry.find("special") &&
                            entry.find("special")->type == JsonValue::Type::Bool &&
                            entry.find("special")->boolean);
      if (content->string == "<s>") tok->bos_id_ = static_cast<int32_t>(as_int(*id));
      else if (content->string == "</s>") tok->eos_id_ = static_cast<int32_t>(as_int(*id));
      else if (content->string == "<pad>") tok->pad_id_ = static_cast<int32_t>(as_int(*id));
      else if (content->string == "<unk>") {
        tok->unk_id_ = static_cast<int32_t>(as_int(*id));
        impl->unk_id = tok->unk_id_;
      }
      // Match the tokenizer library: all added tokens participate in
      // pre-tokenization splitting (special and non-special alike), and the
      // longest/earliest match wins at a given position.
      if (!content->string.empty() &&
          (special || !content->string.empty())) {
        impl->added.push_back(Impl::AddedToken{content->string,
                                               static_cast<int32_t>(as_int(*id))});
      }
    }
  }
  // Longest entries first helps deterministic matching on ties.
  std::stable_sort(impl->added.begin(), impl->added.end(),
                   [](const Impl::AddedToken& a, const Impl::AddedToken& b) {
                     return a.text.size() > b.text.size();
                   });
  tok->impl_ = std::move(impl);
  return tok;
}

std::vector<int32_t> XlmrTokenizer::encode_content(std::string_view text) const {
  return impl_->encode_content_impl(text);
}

std::vector<int32_t> XlmrTokenizer::encode(std::string_view text,
                                           std::string_view context,
                                           int64_t max_tokens) const {
  const bool has_context = !context.empty();
  const std::vector<int32_t> text_ids = encode_content(text);
  const std::vector<int32_t> ctx_ids =
      has_context ? encode_content(context) : std::vector<int32_t>{};
  std::vector<int32_t> ids;
  ids.reserve((has_context ? ctx_ids.size() + 3 : 2) + text_ids.size() + 1);
  ids.push_back(bos_id_);
  if (has_context) {
    ids.insert(ids.end(), ctx_ids.begin(), ctx_ids.end());
    ids.push_back(eos_id_);
    ids.push_back(eos_id_);
  }
  ids.insert(ids.end(), text_ids.begin(), text_ids.end());
  ids.push_back(eos_id_);
  if (max_tokens > 0 && static_cast<int64_t>(ids.size()) > max_tokens) {
    ids.resize(static_cast<size_t>(max_tokens - 1));
    ids.push_back(eos_id_);
  }
  return ids;
}

}  // namespace sonicboom::vocab
