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

//===----------------------------------------------------------------------===//
// Static-offset activation arena over Boom IR.
//
// BufferReusePass gives each node result a buffer class (`buf`, `buf_1`, ...):
// members of one class have disjoint lifetimes and share one slot. This layer
// packs the classes — and, in the device executor, the executor's own slots —
// into one arena using liveness intervals: two classes may share the same
// byte range when their live intervals do not overlap, even when they belong
// to different classes (different byte sizes). The offsets are deterministic:
// classes are considered by (live_begin, class id), each takes the first
// aligned offset that does not collide with an overlapping-interval class, so
// the same IR always produces the same layout.
//
// `analyzeArena` is read-only. `recordArenaPlan` writes the result onto the IR
// as node attributes `buf_offset` / `buf_offset_<r>` (alongside `buf` /
// `buf_<r>`) plus the unit attribute `arena_bytes`, so the planner, the CPU
// executor, and the device executor read one static layout instead of
// re-deriving it.
//===----------------------------------------------------------------------===//

#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Operation.h"

#include <cstdint>

namespace sonicboom::compiler {

// One interval to place in the arena. `key` identifies the slot/class; `bytes`
// is its extent; the interval [live_begin, live_end] is in node positions with
// INT64_MAX meaning "live to the end of the unit".
struct ArenaInterval {
  int64_t key = 0;
  uint64_t bytes = 0;
  int64_t live_begin = 0;
  int64_t live_end = 0;
};

struct ArenaPacking {
  bool ok = true;
  uint64_t total_bytes = 0;
  llvm::DenseMap<int64_t, uint64_t> offsets;
};

// Deterministic interval packing. `alignment` must be a power of two or a
// positive integer; offsets are multiples of it.
ArenaPacking packArenaIntervals(llvm::ArrayRef<ArenaInterval> intervals,
                                uint64_t alignment = 256);

struct ArenaClass {
  int64_t buffer_class = -1;
  uint64_t bytes = 0;
  uint64_t offset = 0;
  int64_t live_begin = 0;
  int64_t live_end = 0;
};

struct ArenaPlan {
  bool ok = false;
  uint64_t alignment = 256;
  uint64_t total_bytes = 0;
  llvm::DenseMap<int64_t, ArenaClass> classes;
};

// Pack the buffer classes recorded on a unit's nodes. Does not modify the IR.
ArenaPlan analyzeArena(mlir::Operation *unit, uint64_t alignment = 256);

// Record `plan` on `unit`: `buf_offset` / `buf_offset_<r>` on every node result
// that carries a `buf` class attribute, and `arena_bytes` on the unit. Replaces
// existing attributes of the same names, so re-running is idempotent.
bool recordArenaPlan(mlir::Operation *unit, const ArenaPlan &plan);

//--- Looped Transformer weight/state slot accounting ------------------------

// A Looped Transformer executes `prelude + passes * recurrent + coda` layers
// but only stores `prelude + recurrent + coda` distinct physical weight slots:
// the shared recurrent stack is one set of weights read in every pass. Its
// KV / GDN state, by contrast, is per executed layer — the recurrent layers of
// pass p own state slots distinct from pass p+1's, never aliased — so there
// are `prelude + passes * recurrent + coda` logical state slots.
//
// The two regions are packed with the same deterministic interval packer as
// the activation arena. Weight slots and state slots are all live for the whole
// forward (every slot must have its own byte range), so the packer gives each
// slot a distinct, aligned offset; `weight_region_bytes` and `state_region_bytes`
// are the packed extents of the two regions.
struct LoopedArenaPlan {
  bool ok = false;
  uint64_t alignment = 256;
  int64_t prelude = 0;
  int64_t recurrent = 0;
  int64_t coda = 0;
  int64_t passes = 0;
  int64_t physical_weight_slots = 0;
  int64_t logical_state_slots = 0;
  uint64_t weight_slot_bytes = 0;
  uint64_t state_slot_bytes = 0;
  uint64_t weight_region_bytes = 0;
  uint64_t state_region_bytes = 0;
  uint64_t total_bytes = 0;
  // Offsets relative to the arena base, indexed by physical weight slot /
  // logical state slot.
  llvm::SmallVector<uint64_t, 8> weight_offsets;
  llvm::SmallVector<uint64_t, 8> state_offsets;
};

// Plans the weight and state slot regions for the given geometry. `ok` is false
// when the geometry violates the loop_spec contract (prelude/coda < 0,
// recurrent < 1, passes not in {1, 2, 3}) or the slot sizes overflow.
LoopedArenaPlan planLoopedArena(int64_t prelude, int64_t recurrent, int64_t coda,
                                int64_t passes, uint64_t weight_slot_bytes,
                                uint64_t state_slot_bytes,
                                uint64_t alignment = 256);

} // namespace sonicboom::compiler
