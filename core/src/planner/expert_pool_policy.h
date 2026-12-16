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

#ifndef SONICBOOM_PLANNER_EXPERT_POOL_POLICY_H
#define SONICBOOM_PLANNER_EXPERT_POOL_POLICY_H

// Expert-pool sizing and eviction policy helpers (Round 34 Part 1).
//
// Header-only so the CPU unit test exercises the exact policy code without
// exporting planner internals from libsonicboom.so.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <string>

namespace sonicboom::planner::expert_pool_policy {

// The pool grows and shrinks in whole blocks of this many slots.
inline constexpr uint64_t kSlotBlock = 64;

// SONICBOOM_EXPERT_POOL_INIT_FRAC: share of an auto-sized streaming pool's
// budget the creation allocates at once. The rest stays free until
// rebalance() needs it; make_room() can always give it back to the KV set.
inline constexpr double kDefaultInitFrac = 0.75;

// Parse SONICBOOM_EXPERT_POOL_INIT_FRAC: a finite fraction in (0, 1]; unset or
// empty means the default. Returns an error for anything else.
inline std::expected<double, std::string> parse_init_frac(const char* env) {
  if (!env || !*env) return kDefaultInitFrac;
  // Reject hexadecimal float forms (strtod accepts "0x1"): a fraction is
  // written in decimal.
  for (const char* p = env; *p; ++p)
    if (*p == 'x' || *p == 'X')
      return std::unexpected(
          std::string("expert pool: SONICBOOM_EXPERT_POOL_INIT_FRAC is not a "
                      "fraction in (0, 1]: ") +
          env);
  char* end = nullptr;
  errno = 0;
  const double f = std::strtod(env, &end);
  if (errno != 0 || end == env || *end != '\0' || !std::isfinite(f) ||
      !(f > 0.0) || f > 1.0)
    return std::unexpected(
        std::string("expert pool: SONICBOOM_EXPERT_POOL_INIT_FRAC is not a "
                    "fraction in (0, 1]: ") +
        env);
  return f;
}

// The smallest slot count the pool may be made to hold: a whole block, or
// every expert one block may select at once, whichever is larger, never more
// than the budget.
inline uint64_t pool_floor_slots(uint64_t max_slots, uint64_t max_experts,
                                 uint64_t block = kSlotBlock) {
  if (max_slots == 0) return 0;
  const uint64_t start = std::max<uint64_t>(max_experts, block);
  const uint64_t aligned = (start + block - 1) / block * block;
  return std::min(max_slots, aligned);
}

// Initial slot count of an auto-sized streaming pool: floor(budget*frac)
// aligned down to whole blocks, clamped to [floor, max_slots].
inline uint64_t initial_pool_slots(uint64_t max_slots, uint64_t max_experts,
                                   double init_frac,
                                   uint64_t block = kSlotBlock) {
  const uint64_t floor = pool_floor_slots(max_slots, max_experts, block);
  if (max_slots <= floor) return floor;
  const double scaled = double(max_slots) * init_frac;
  uint64_t target =
      scaled >= double(max_slots) ? max_slots : static_cast<uint64_t>(scaled);
  target = target / block * block;
  if (target < floor) target = floor;
  if (target > max_slots) target = max_slots;
  return target;
}

}  // namespace sonicboom::planner::expert_pool_policy

#endif  // SONICBOOM_PLANNER_EXPERT_POOL_POLICY_H
