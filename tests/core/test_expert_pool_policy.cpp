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

// test_expert_pool_policy.cpp — the expert pool sizing policy (Round 34
// Part 1a): SONICBOOM_EXPERT_POOL_INIT_FRAC parsing, 64-slot block alignment
// and boundary clamping. Header-only policy, CPU-only.

#include "../../core/src/planner/expert_pool_policy.h"

#include <cmath>
#include <cstdio>
#include <string>

using sonicboom::planner::expert_pool_policy::initial_pool_slots;
using sonicboom::planner::expert_pool_policy::kDefaultInitFrac;
using sonicboom::planner::expert_pool_policy::kSlotBlock;
using sonicboom::planner::expert_pool_policy::parse_init_frac;
using sonicboom::planner::expert_pool_policy::pool_floor_slots;

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

int main() {
  // Default: unset or empty means 0.75.
  CHECK(kDefaultInitFrac == 0.75);
  {
    auto r = parse_init_frac(nullptr);
    CHECK(r.has_value() && *r == 0.75);
  }
  {
    auto r = parse_init_frac("");
    CHECK(r.has_value() && *r == 0.75);
  }
  // Valid fractions in (0, 1].
  for (const char* s : {"0.75", "0.5", "0.01", "1", "1.0", "1e-2"}) {
    auto r = parse_init_frac(s);
    CHECK(r.has_value());
    if (r) CHECK(*r > 0.0 && *r <= 1.0);
  }
  {
    auto r = parse_init_frac("0.25");
    CHECK(r.has_value() && std::fabs(*r - 0.25) < 1e-12);
  }
  // Invalid: zero, negative, above one, garbage, trailing text, non-finite.
  for (const char* s : {"0", "0.0", "-0.5", "1.0001", "1.1", "2", "abc",
                        "0.5x", "0.5 ", "nan", "inf", "-inf", "0x1", "."}) {
    auto r = parse_init_frac(s);
    CHECK(!r.has_value());
  }

  // Floor: a whole block or every expert one block may select, whichever is
  // larger, never more than the budget.
  CHECK(pool_floor_slots(1000, 8) == 64);
  CHECK(pool_floor_slots(1000, 64) == 64);
  CHECK(pool_floor_slots(1000, 65) == 128);
  CHECK(pool_floor_slots(1000, 200) == 256);
  CHECK(pool_floor_slots(100, 200) == 100);  // clamped to the budget
  CHECK(pool_floor_slots(0, 8) == 0);
  CHECK(pool_floor_slots(64, 8) == 64);

  // Initial slots: floor(max_slots * frac) aligned down to 64-slot blocks.
  CHECK(initial_pool_slots(1000, 8, 0.75) == 704);   // floor(750)=750 -> 704
  CHECK(initial_pool_slots(1000, 8, 0.75, kSlotBlock) == 704);
  CHECK(initial_pool_slots(640, 8, 0.75) == 448);    // floor(480) -> 448
  CHECK(initial_pool_slots(640, 8, 1.0) == 640);     // exact block multiple
  CHECK(initial_pool_slots(1000, 8, 0.5) == 448);    // floor(500) -> 448
  CHECK(initial_pool_slots(1000, 8, 0.1) == 64);     // 100 -> 64
  CHECK(initial_pool_slots(1000, 8, 0.05) == 64);    // 50 -> floor 64
  CHECK(initial_pool_slots(1000, 200, 0.1) == 256);  // 100 -> clamped to floor
  CHECK(initial_pool_slots(1000, 200, 0.25) == 256); // 250 -> 192 -> floor 256
  CHECK(initial_pool_slots(1000, 200, 0.5) == 448);  // 500 -> 448
  // At or below the floor, the floor is returned unchanged.
  CHECK(initial_pool_slots(64, 8, 0.75) == 64);
  CHECK(initial_pool_slots(40, 8, 0.75) == 40);
  CHECK(initial_pool_slots(100, 200, 0.75) == 100);
  // A frac of 1.0 still aligns down to whole blocks (never above the budget).
  CHECK(initial_pool_slots(1000, 8, 1.0) == 960);
  CHECK(initial_pool_slots(1000, 8, 1.0) <= 1000);
  // Result is always within [floor, max_slots] and block aligned above floor.
  for (uint64_t max_slots = 64; max_slots <= 1500; max_slots += 37) {
    for (uint64_t max_experts : {uint64_t{4}, uint64_t{64}, uint64_t{200}}) {
      for (double frac : {0.05, 0.25, 0.5, 0.75, 1.0}) {
        const uint64_t floor = pool_floor_slots(max_slots, max_experts);
        const uint64_t init =
            initial_pool_slots(max_slots, max_experts, frac);
        CHECK(init >= floor);
        CHECK(init <= max_slots);
        if (init > floor) CHECK(init % kSlotBlock == 0);
        // Deterministic: the same inputs give the same count.
        CHECK(init == initial_pool_slots(max_slots, max_experts, frac));
      }
    }
  }

  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_expert_pool_policy: PASS\n");
  return 0;
}
