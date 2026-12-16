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

// test_expert_stage_ring.cpp — the MoE staging-ring size policy (Round 33
// Part 2a): explicit env precedence, sysfs L3 string parsing, clamping and
// 2 MiB alignment, and the 16 MiB fallback.

#include "../../core/src/planner/expert_stage_ring.h"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

using sonicboom::planner::stage_ring::kFallbackBytes;
using sonicboom::planner::stage_ring::kMiB;
using sonicboom::planner::stage_ring::parse_cache_size;
using sonicboom::planner::stage_ring::resolve;
using sonicboom::planner::stage_ring::Resolution;
using sonicboom::planner::stage_ring::shape_l3_bytes;

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static bool eq(const Resolution& r, uint64_t bytes, const char* source) {
  return r.bytes == bytes && r.source && std::string(r.source) == source;
}

int main() {
  // L3 sysfs string parsing.
  CHECK(parse_cache_size("16384K") == std::optional<uint64_t>(16 * kMiB));
  CHECK(parse_cache_size("16M") == std::optional<uint64_t>(16 * kMiB));
  CHECK(parse_cache_size("16384k") == std::optional<uint64_t>(16 * kMiB));
  CHECK(parse_cache_size("16m\n") == std::optional<uint64_t>(16 * kMiB));
  CHECK(parse_cache_size(" 512K \n") == std::optional<uint64_t>(512 * 1024));
  CHECK(parse_cache_size("3M") == std::optional<uint64_t>(3 * kMiB));
  CHECK(parse_cache_size("1048576") == std::optional<uint64_t>(kMiB));
  CHECK(!parse_cache_size(""));
  CHECK(!parse_cache_size("K"));
  CHECK(!parse_cache_size("0K"));
  CHECK(!parse_cache_size("16X"));
  CHECK(!parse_cache_size("-16M"));
  CHECK(!parse_cache_size("999999999999999999999999M"));

  // Clamp to [8, 32] MiB, then align down to 2 MiB.
  CHECK(shape_l3_bytes(1 * kMiB) == 8 * kMiB);
  CHECK(shape_l3_bytes(8 * kMiB) == 8 * kMiB);
  CHECK(shape_l3_bytes(16 * kMiB) == 16 * kMiB);
  CHECK(shape_l3_bytes(15 * kMiB) == 14 * kMiB);
  CHECK(shape_l3_bytes(33 * kMiB) == 32 * kMiB);
  CHECK(shape_l3_bytes(64 * kMiB) == 32 * kMiB);

  Resolution r;
  std::string err;

  // No override, no L3 information: deterministic 16 MiB fallback.
  CHECK(resolve(true, nullptr, nullptr, std::nullopt, r, err));
  CHECK(eq(r, kFallbackBytes, "default"));
  CHECK(resolve(true, "", "", std::nullopt, r, err));
  CHECK(eq(r, kFallbackBytes, "default"));

  // Full pin mode keeps the fixed 16 MiB default even with L3 present.
  CHECK(resolve(false, nullptr, nullptr,
                std::optional<uint64_t>(16 * kMiB), r, err));
  CHECK(eq(r, kFallbackBytes, "default"));

  // Ring mode with a parsed L3 size: l3-auto.
  CHECK(resolve(true, nullptr, nullptr, std::optional<uint64_t>(16 * kMiB), r,
                err));
  CHECK(eq(r, 16 * kMiB, "l3-auto"));
  CHECK(resolve(true, "", "", std::optional<uint64_t>(8 * kMiB), r, err));
  CHECK(eq(r, 8 * kMiB, "l3-auto"));

  // Explicit overrides win over L3, KB over MB, and are tagged env.
  CHECK(resolve(true, "4096", "128", std::optional<uint64_t>(16 * kMiB), r,
                err));
  CHECK(eq(r, 4 * kMiB, "env"));
  CHECK(resolve(true, nullptr, "128", std::optional<uint64_t>(16 * kMiB), r,
                err));
  CHECK(eq(r, 128 * kMiB, "env"));
  CHECK(resolve(false, "8192", nullptr, std::nullopt, r, err));
  CHECK(eq(r, 8 * kMiB, "env"));

  // Invalid overrides report through the error string.
  err.clear();
  CHECK(!resolve(true, "abc", nullptr, std::nullopt, r, err));
  CHECK(err.find("SONICBOOM_EXPERT_STAGE_KB") != std::string::npos);
  err.clear();
  CHECK(!resolve(true, "0", nullptr, std::nullopt, r, err));
  CHECK(err.find("SONICBOOM_EXPERT_STAGE_KB") != std::string::npos);
  err.clear();
  CHECK(!resolve(true, nullptr, "12M", std::nullopt, r, err));
  CHECK(err.find("SONICBOOM_STAGE_RING_MB") != std::string::npos);
  err.clear();
  CHECK(!resolve(true, nullptr, "0", std::nullopt, r, err));
  CHECK(err.find("SONICBOOM_STAGE_RING_MB") != std::string::npos);

  // The local machine's sysfs path (when present) parses to the same policy.
  if (auto l3 = sonicboom::planner::stage_ring::read_l3_cache_bytes()) {
    CHECK(*l3 >= 8 * kMiB && *l3 <= 32 * kMiB && *l3 % (2 * kMiB) == 0);
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("test_expert_stage_ring: ok\n");
  return 0;
}
