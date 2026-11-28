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

// The priced cost of one expert fetch (round 20, 2c).
//
// A `boom.expert_fetch` node names the movement a routed experts node
// implies: `rows` positions each select `used` experts, and the pool must
// upload the ones it does not already hold. The expected misses are
// rows * used * (1 - h), where h is the fraction the pool has resident. The
// move itself is misses * slot_bytes, where slot_bytes is one expert's three
// matrices; pricing it at the upload bandwidth gives the time the fetch adds.
//
// h comes from the pool's recorded routing when it has one (`PoolRouting::
// hit_rate`); before any routed node has run there is no record, and the
// offline trace figure below stands in. The cost never decides what is
// computed — it is reporting and (later) movement scheduling.

#include <cstdint>

namespace sonicboom::planner {

// The trace-level routing hit rate used when the pool has no record yet.
inline constexpr double kExpertFetchDefaultHitRate = 0.8;

struct ExpertFetchCost {
  double misses = 0.0;   // expected entries not resident (fractional)
  double bytes = 0.0;    // misses * slot_bytes (fractional)
  double us = 0.0;       // bytes / bandwidth; 0 when bandwidth is unknown
};

// E[misses] x slot_bytes, priced at `bandwidth_bytes_per_s`. A zero or
// non-finite bandwidth prices the move at 0 us rather than an infinity.
inline ExpertFetchCost expert_fetch_cost(uint64_t rows, uint32_t used,
                                         uint64_t slot_bytes, double hit_rate,
                                         double bandwidth_bytes_per_s) noexcept {
  ExpertFetchCost c;
  const double missed_fraction = 1.0 - hit_rate;
  if (missed_fraction > 0.0)
    c.misses = double(rows) * double(used) * missed_fraction;
  c.bytes = c.misses * double(slot_bytes);
  if (bandwidth_bytes_per_s > 0.0)
    c.us = c.bytes / bandwidth_bytes_per_s * 1.0e6;
  return c;
}

} // namespace sonicboom::planner
