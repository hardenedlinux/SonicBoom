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

#ifndef SONICBOOM_PLANNER_EXPERT_STAGE_RING_H
#define SONICBOOM_PLANNER_EXPERT_STAGE_RING_H

// Staging-ring sizing for the MoE expert pool (Round 33 Part 2a).
//
// Explicit overrides keep their precedence:
//   SONICBOOM_EXPERT_STAGE_KB  >  SONICBOOM_STAGE_RING_MB  >  default.
// When neither is set and the host pin is Ring, the default is a deterministic
// L3 fit read from /sys/devices/system/cpu/cpu0/cache/index3/size: K/M suffix
// parsed, clamped to [8, 32] MiB, aligned down to 2 MiB; 16 MiB on any read or
// parse failure. Full mode keeps the fixed 16 MiB default.
//
// Header-only so the CPU unit test exercises the exact policy code without
// exporting planner internals from libsonicboom.so.

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace sonicboom::planner::stage_ring {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kFallbackBytes = 16ull * kMiB;
inline constexpr uint64_t kMinBytes = 8ull * kMiB;
inline constexpr uint64_t kMaxBytes = 32ull * kMiB;
inline constexpr uint64_t kAlignBytes = 2ull * kMiB;
inline constexpr const char* kSysfsL3Size =
    "/sys/devices/system/cpu/cpu0/cache/index3/size";

struct Resolution {
  uint64_t bytes = kFallbackBytes;
  const char* source = "default";  // "env" | "l3-auto" | "default"
};

// Parse a sysfs cache size such as "16384K" or "16M". A bare number is bytes.
// Returns nullopt for empty input, an unknown suffix, overflow, or zero.
inline std::optional<uint64_t> parse_cache_size(std::string_view text) {
  while (!text.empty() &&
         (text.front() == ' ' || text.front() == '\t' ||
          text.front() == '\r' || text.front() == '\n'))
    text.remove_prefix(1);
  while (!text.empty() &&
         (text.back() == ' ' || text.back() == '\t' ||
          text.back() == '\r' || text.back() == '\n'))
    text.remove_suffix(1);
  if (text.empty()) return std::nullopt;
  uint64_t shift = 0;
  const char last = text.back();
  if (last == 'K' || last == 'k') {
    shift = 10;
    text.remove_suffix(1);
  } else if (last == 'M' || last == 'm') {
    shift = 20;
    text.remove_suffix(1);
  } else if (last == 'G' || last == 'g') {
    shift = 30;
    text.remove_suffix(1);
  }
  if (text.empty()) return std::nullopt;
  uint64_t value = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') return std::nullopt;
    const uint64_t digit = uint64_t(c - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      return std::nullopt;
    value = value * 10 + digit;
  }
  if (value == 0) return std::nullopt;
  if (shift != 0 && value > (std::numeric_limits<uint64_t>::max() >> shift))
    return std::nullopt;
  return value << shift;
}

// Clamp to [8, 32] MiB, then align down to 2 MiB. Input is expected from a
// successful parse_cache_size (non-zero).
inline uint64_t shape_l3_bytes(uint64_t bytes) {
  if (bytes < kMinBytes) bytes = kMinBytes;
  if (bytes > kMaxBytes) bytes = kMaxBytes;
  return (bytes / kAlignBytes) * kAlignBytes;
}

// Read and parse one L3 size file. nullopt on open/read/parse failure.
inline std::optional<uint64_t> read_l3_cache_bytes(
    const char* path = kSysfsL3Size) {
  std::ifstream in(path);
  if (!in) return std::nullopt;
  std::string text;
  if (!std::getline(in, text)) return std::nullopt;
  auto parsed = parse_cache_size(text);
  if (!parsed) return std::nullopt;
  return shape_l3_bytes(*parsed);
}

// Resolve the staging ring bytes. `kb_env` and `mb_env` are the raw
// environment values (null or empty when unset); `l3_bytes` is the parsed L3
// cache size (nullopt when unavailable). Returns false with a message in
// `error` for an invalid explicit override.
inline bool resolve(bool ring, const char* kb_env, const char* mb_env,
                    const std::optional<uint64_t>& l3_bytes,
                    Resolution& out, std::string& error) {
  if (kb_env && *kb_env) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long kb = std::strtoull(kb_env, &end, 10);
    if (end == kb_env || *end != '\0' || kb == 0 || errno == ERANGE)
      return (error = std::string("expert pool: SONICBOOM_EXPERT_STAGE_KB is "
                                  "not a positive size in KiB: ") +
                       kb_env,
              false);
    out = {uint64_t(kb) * 1024ull, "env"};
    return true;
  }
  if (mb_env && *mb_env) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long mb = std::strtoull(mb_env, &end, 10);
    if (end == mb_env || *end != '\0' || mb == 0 || errno == ERANGE ||
        mb > (std::numeric_limits<uint64_t>::max() >> 20))
      return (error = std::string("expert pool: SONICBOOM_STAGE_RING_MB is "
                                  "not a positive size in MiB: ") +
                       mb_env,
              false);
    out = {uint64_t(mb) << 20, "env"};
    return true;
  }
  if (!ring) {
    out = {kFallbackBytes, "default"};
    return true;
  }
  if (l3_bytes) {
    out = {*l3_bytes, "l3-auto"};
    return true;
  }
  out = {kFallbackBytes, "default"};
  return true;
}

} // namespace sonicboom::planner::stage_ring

#endif // SONICBOOM_PLANNER_EXPERT_STAGE_RING_H
