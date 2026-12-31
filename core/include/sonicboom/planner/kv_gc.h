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

// Generational KV cache GC (gkvgc): model-agnostic policy for an opt-in,
// compacting mark-sweep KV cache. Logical positions (`rope_pos`) stay
// monotonic for RoPE; physical slots (`kv_pos`) are densely packed and bounded
// by `budget`. When the physical cache fills, a minor GC keeps:
//   - attention sinks:      slots [0, n_sink)
//   - highest-scoring old:  top-K slots by recent-query attention mass
//   - young generation:     slots [kv_len - n_young, kv_len)
// and compacts the survivors into dense slots [0, new_len) in ascending keep
// order. The policy is pure CPU, deterministic, and Layer 2 only: no CUDA or
// implementation types appear here.

#include <cstdint>
#include <span>
#include <vector>

namespace sonicboom::planner {

struct KvGcConfig {
  bool enabled = false;
  uint64_t budget = 1024;   // max physical KV length before a GC cycle
  uint64_t n_sink = 4;      // attention-sink slots kept at the front
  uint64_t n_young = 256;   // young-generation slots kept at the tail
  uint32_t obs_window = 32; // recent-query rows used to score old slots
  float keep_old_ratio = 0.5f;  // fraction of old-gen slots kept, [0.1, 0.9]
};

struct KvGcStats {
  uint64_t gc_cycles = 0;
  uint64_t evicted_tokens = 0;
  uint64_t current_kv_len = 0;
  uint64_t logical_pos = 0;
};

// Parse SONICBOOM_KV_GC (1/on/true, case-insensitive) and its tuning knobs:
//   SONICBOOM_KV_GC_BUDGET  (default 1024, clamped >= n_sink + n_young + 16)
//   SONICBOOM_KV_GC_SINK    (default 4)
//   SONICBOOM_KV_GC_YOUNG   (default 256)
//   SONICBOOM_KV_GC_OBS     (default 32, clamped to [1, 4096])
//   SONICBOOM_KV_GC_KEEP    (default 0.5, clamped to [0.1, 0.9])
// Invalid or missing values keep the defaults.
KvGcConfig kv_gc_config_from_env() noexcept;

// Choose the keep map for one GC cycle over `kv_len` live slots.
// `old_scores` holds one score per old-generation slot, i.e. its length is
// `kv_len - n_sink - n_young` (extra trailing entries are ignored; a shorter
// span returns an empty map).
//
// Returns a strictly ascending vector of source row indices to keep:
//   [0, n_sink)  +  top-K old indices (ascending, ties broken by smaller
//   index)  +  [kv_len - n_young, kv_len).
// K = clamp(floor(clamp(keep_old_ratio, 0.1, 0.9) * old_len), 1, old_len - 1).
// Returns empty when kv_len <= n_sink + n_young + 1 (nothing worth collecting,
// old_len < 2). Deterministic for identical inputs.
std::vector<uint32_t> kv_gc_select_keep_indices(
    uint64_t kv_len, std::span<const float> old_scores, const KvGcConfig& cfg);

// Clamp a config's fields into their valid ranges (budget >= n_sink + n_young
// + 16, keep_old_ratio in [0.1, 0.9], obs_window in [1, 4096]). Used after
// direct field overrides (CLI flags) as well as by the environment parser.
void kv_gc_sanitize(KvGcConfig& cfg) noexcept;

// Largest prefill segment that still fits after a GC cycle has compacted the
// cache to its worst-case post-GC length: the greatest power of two <= both
// `preferred` and the free tail the policy leaves below `budget` (at least 1).
// A segment of this length can always be appended (run_kv_gc_if_needed is able
// to collect first), so the prefill loop never overruns the bounded cache.
uint64_t kv_gc_prefill_chunk_limit(const KvGcConfig& cfg,
                                   uint64_t preferred) noexcept;

}  // namespace sonicboom::planner
