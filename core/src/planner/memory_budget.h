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

// The one device-memory budget planner (round 31, part 1).
//
// Every consumer that decides how much device memory to take -- the expert
// pool at creation, the session that allocates a KV set, the prefill segment
// size, the training driver's kept-block plan -- asks this module instead of
// doing its own arithmetic. The tiers are strictly ordered:
//
//   1. the non-expert weights, plus a fixed safety margin;
//   2. the KV set for the configured n_ctx, plus the spec verify runtime,
//      reserved identically whether speculation is off or auto;
//   3. the prefill chunk workspace, at the largest of 4096/2048/1024/512
//      tokens that fits;
//   4. the expert pool, in whole 64-slot blocks, gets what remains.
//
// A plan is a budget, not a promise: the pool may be trimmed at a request
// boundary to make room for a larger KV set (tier 2 outranks it), and a
// prefill segment allocation that still fails steps the chunk down one size.
// A session keeps the chunk it was allocated with for its lifetime, so the
// segment grid (and with it the boundary-relative bit pattern) never moves
// between requests; the plan's tier-3 figure is the recommendation for that
// first allocation. Token streams do not depend on any of it.
//
// The module is internal runtime machinery (core/src/planner); it carries no
// device API and no native-torch type.

#include <sonicboom/model/weights.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sonicboom::planner {

// Tier 1's fixed margin. The same figure the pool used before the planner
// existed, so its creation-time numbers do not move.
inline constexpr uint64_t kMemorySafetyMargin = uint64_t{1} << 30;

// Headroom held above the planned tiers for the lazily uploaded lm_head
// weight and the prefill workspace's estimate error. The headroom is at least
// max(kMinPrefillHeadroom, lm_head_bytes + kPrefillHeadroomMargin): a 515 MiB
// output weight reserves a little over 1 GiB, which keeps a late lm_head
// upload from landing on a full card.
inline constexpr uint64_t kPrefillHeadroomMargin = uint64_t{512} << 20;
inline constexpr uint64_t kMinPrefillHeadroom = uint64_t{1} << 30;

inline uint64_t prefill_headroom_bytes(uint64_t lm_head_bytes) {
  return std::max(kMinPrefillHeadroom,
                  lm_head_bytes + kPrefillHeadroomMargin);
}

// Tier 4 grows and shrinks in whole blocks of this many expert slots. It is
// also the spec verify runtime's reserve, so a spec-off and a spec-auto
// process size their pool from the same figure.
inline constexpr uint64_t kExpertPoolBlockSlots = 64;

// The chunk sizes tier 3 considers, largest first.
inline constexpr uint64_t kPrefillChunkSizes[] = {4096, 2048, 1024, 512};
inline constexpr uint64_t kPrefillChunkDefault = 512;

// The bytes every weight outside the routed experts takes on the device, plus
// the lazily uploaded shared/norm tensors the pool creation path already
// reserved. One definition, shared by the pool and the plan text.
uint64_t non_expert_weight_bytes(const model::Gemma4Weights& weights);

// The lazy lm_head (output weight) upload size: part of non_expert_weight_bytes,
// but not uploaded until the head runs, so the budget reserves headroom for it
// above the planned tiers.
uint64_t lm_head_weight_bytes(const model::Gemma4Weights& weights);

// The device bytes one prefill segment of `chunk` tokens holds: its activation
// buffers, the layer-major residual and the token staging slots. An estimate
// for planning, not a measurement; the ledger's "prefill" purpose is the
// measured figure. Calibrated on Qwen3.6-35B-A3B at chunk 4096.
uint64_t prefill_chunk_bytes(uint64_t chunk, uint64_t hidden, uint64_t ffn);

// The largest candidate chunk whose workspace fits in `avail` bytes. Never
// returns more than `pref` (the configured ceiling); returns 0 when not even
// the smallest candidate fits.
uint64_t choose_prefill_chunk(uint64_t avail, uint64_t hidden, uint64_t ffn,
                              uint64_t pref);

struct LlmMemoryInputs {
  // Device free bytes right now.
  uint64_t free_bytes = 0;
  // Device bytes already allocated, which `free_bytes` therefore excludes
  // but the plan legitimately counts again: the pool's live slot arrays (it
  // may yield them) and a session's current KV set (tier 2 re-reserves the
  // whole replacement, so counting the old one cancels it down to the
  // growth). Added to `free_bytes` to form the plan's total. The non-expert
  // weights are not held: they are uploaded lazily, so tier 1 reserves them
  // out of `free_bytes`.
  uint64_t held_bytes = 0;
  uint64_t non_expert_bytes = 0;
  // Tier 2: the KV set for the configured n_ctx and the verify runtime.
  uint64_t kv_bytes = 0;
  uint64_t verify_bytes = 0;
  // Tier 3 / 4 shape.
  uint64_t hidden = 0;
  uint64_t ffn = 0;
  // The largest chunk tier 3 may choose. Zero means "no session yet" (the
  // pool's creation-time call): tier 3 reserves nothing and tier 4 takes the
  // whole remainder.
  uint64_t chunk_pref = kPrefillChunkSizes[0];
  // The lm_head (output) weight bytes uploaded at the head, used to size the
  // headroom reserve (prefill_headroom_bytes). Zero still reserves the 1 GiB
  // minimum when tier 3 is active.
  uint64_t lm_head_bytes = 0;
  bool has_experts = true;
  uint64_t slot_bytes = 0;             // gate+up+down for one expert
  uint64_t max_experts_per_block = 0;  // the pool's non-negotiable floor
  uint64_t total_expert_keys = 0;      // every (block, expert) pair
};

struct LlmMemoryPlan {
  uint64_t total_bytes = 0;
  uint64_t tier1_bytes = 0;  // non-expert + margin
  uint64_t tier2_bytes = 0;  // kv + verify
  uint64_t headroom_bytes = 0;  // lm_head + prefill-estimate reserve
  uint64_t chunk_tokens = 0; // tier 3's chosen segment
  uint64_t tier3_bytes = 0;  // its workspace estimate
  uint64_t tier4_bytes = 0;  // the expert pool's budget
  uint64_t pool_slots = 0;   // tier4_bytes / slot_bytes
  uint64_t pool_floor_slots = 0;
  bool resident = false;
  // False when tiers 1-3 do not fit even with the pool at its floor; the
  // caller still gets every figure, so it can log the shortfall and decide.
  bool fits = true;
  // One line per tier (and a summary line), for the load log and the query.
  std::string text;
};

// Compute the plan. Pure: no device query, no allocation.
LlmMemoryPlan plan_llm_memory(const LlmMemoryInputs& in);

// The plan as padded text lines, "tier1 ..." etc. Exposed for callers that
// already hold the inputs (the C ABI plan query builds them from a model).
std::string format_memory_plan(const LlmMemoryPlan& plan);

// The training driver's budget. Reproduces the round-30 Scheme arithmetic
// exactly -- budget = free * 0.95 as a double, or the override in bytes --
// so the kept-block decisions, and hence R1'/R2', do not move. `keep` is the
// number of trailing blocks that keep their activations; 0 means recompute
// every block.
struct TrainMemoryPlan {
  uint64_t keep_blocks = 0;
  bool budget_known = false;
  uint64_t budget_bytes = 0;
  bool all = false;  // no budget known: recompute everything
};
TrainMemoryPlan plan_train_memory(bool free_known, uint64_t free_bytes,
                                  bool override_known, uint64_t override_bytes,
                                  uint64_t weights_bytes,
                                  uint64_t persistent_bytes,
                                  uint64_t boundaries_bytes,
                                  uint64_t per_block_bytes, uint32_t n_layers);


// Unified device-memory stage lifecycle for multi-stage pipelines (MOSS:
// text encoder -> DiT -> VAE decoder). Each stage declares its device-resident
// footprint; a stage that needs working space asks `plan_acquire`, which names
// the resident stages to release first. The caller performs the releases (the
// planner carries no device API) and updates residency. The same plan shape
// serves an async prefetch scheduler: `plan_prefetch` answers what the next
// stage needs without evicting the active one.
enum class StageId : uint32_t { Text = 0, Dit = 1, Vae = 2, Count = 3 };
inline constexpr size_t kStageCount = static_cast<size_t>(StageId::Count);

struct StageSlot {
  const char* name = "";
  bool resident = false;
  uint64_t bytes = 0;
};

using StageHook = std::function<void()>;

struct StageAcquirePlan {
  uint64_t need_bytes = 0;
  uint64_t free_bytes = 0;
  uint64_t margin_bytes = 0;
  std::vector<StageId> evict;  // release order
  uint64_t reclaimed_bytes = 0;
  bool fits = true;
  bool already_resident = false;
};

class StageLifecycle {
 public:
  StageLifecycle();
  void declare(StageId id, const char* name);
  // Register the device-side release actions for a stage's resident weights
  // and for its transient working memory (e.g. a decoder's cached workspace).
  // The planner itself still carries no device API; these hooks let the
  // pipeline route every release through the lifecycle instead of calling
  // subsystem release methods directly.
  void set_release(StageId id, StageHook fn);
  void set_workspace_release(StageId id, StageHook fn);
  // Apply the registered weight-release hook (if any) and mark the stage
  // released. Returns false when no hook is registered or the id is invalid.
  bool release(StageId id);
  // Apply the registered workspace-release hook (if any) without changing the
  // stage's resident weight accounting. Returns false when no hook is set.
  bool release_workspace(StageId id);
  void mark_resident(StageId id, uint64_t bytes);
  void mark_released(StageId id);
  bool is_resident(StageId id) const;
  uint64_t resident_bytes(StageId id) const;
  uint64_t total_resident_bytes() const;
  const char* name(StageId id) const;
  // What must be released so `need_bytes` of additional working space fits in
  // `free_bytes` after the safety margin. Resident stages are considered for
  // eviction in reverse pipeline order (Vae, Dit, Text), skipping `id` itself.
  // Pure; the caller issues the releases in `evict` order and calls
  // mark_released, then marks `id` resident with its new footprint.
  StageAcquirePlan plan_acquire(StageId id, uint64_t need_bytes,
                                uint64_t free_bytes,
                                uint64_t margin_bytes = 0) const;
  // Async-prefetch query: what a future stage would have to evict without
  // touching `keep` (the stage currently running). A scheduler starts the
  // upload once `evict` is applied and `fits` is true.
  StageAcquirePlan plan_prefetch(StageId next, uint64_t need_bytes,
                                 uint64_t free_bytes, uint64_t margin_bytes,
                                 StageId keep) const;
  std::string format() const;

 private:
  StageSlot slots_[kStageCount];
  StageHook release_[kStageCount];
  StageHook workspace_release_[kStageCount];
};

} // namespace sonicboom::planner
