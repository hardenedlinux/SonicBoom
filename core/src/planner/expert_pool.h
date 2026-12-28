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

// The bounded device pool of routed experts (design: the Qwen3.6 run, §9).
//
// A mixture-of-experts model keeps its routed experts in host memory (they are
// most of the file) and a bounded pool on the device holds the ones in use,
// one slot per (block, expert):
//
//   pool_gate [N * B_gate]   pool_up [N * B_up]   pool_down [N * B_down]
//
// B_role is the largest byte size of one expert's matrix of that role over all
// blocks, rounded up to the kernels' 256-byte read-ahead tail (see
// register_weight_device); the bytes after a matrix's packed bytes in its slot
// are kept zero. N is the pool bytes divided by B_gate + B_up + B_down, where
// the pool bytes are SONICBOOM_EXPERT_POOL_MB when set and otherwise the free
// device memory at creation minus the model's non-expert weights minus
// 1024 MB, raised to one block's worth of experts when that figure is
// smaller: the default always covers every expert one block can select at
// once, taking the floor out of the margin if needed. The default also
// reserves one 64-slot block for the lazily built spec verify runtime, which
// would otherwise take its memory after the pool was sized and leave a
// spec-off process with a larger pool than a spec-auto one. A setting below
// that floor is an error that names the missing bytes.
//
// Before a node's kernel runs, select() reads its selected expert ids (the
// caller has already read them from the device), copies each absent expert's
// three matrices from host memory into a slot — evicting the least recently
// used slot this node does not need — and writes the slot of every selected
// expert to a device buffer. A scenario in which residency cannot change a
// result: the kernel's arithmetic, including the ascending-expert summation
// order, is unchanged, and only where a matrix is found moves.
//
// The copies go through a bounded pinned, double-buffered staging ring
// (device::Staging): the host fills a pinned half, the half travels on a
// dedicated copy stream, and events order it against the compute stream.
// SONICBOOM_EXPERT_PIN selects where the host bytes live: "ring" (the default)
// leaves them in the loader's storage -- for a memory-mapped GGUF, unpinned
// read-only file pages read on a miss; SONICBOOM_RING_ADVISE=1 additionally
// asks the kernel to drop them after each copy, while the default leaves that
// to normal page reclaim (no per-copy madvise) -- while "full" pins every
// expert's bytes in place (register_host_experts) for one direct DMA per
// upload. SONICBOOM_EXPERT_STAGE_KB and SONICBOOM_STAGE_RING_MB size the
// staging ring explicitly (KB wins; the tests use 64 KiB). With neither set,
// ring mode derives the ring from the L3 cache size (clamped to [8, 32] MiB and
// aligned down to 2 MiB, 16 MiB when the cache size cannot be read); full pin
// mode keeps the fixed 16 MiB default. The arrays are zeroed once at creation;
// a slot's read-ahead tail is still zeroed when it is filled, because a
// smaller matrix may follow a larger one there.
//
// The pool is internal runtime machinery (core/src/planner), not part of the
// Layer 2 surface: no CUDA type appears here.

#include <sonicboom/model/weights.h>

#include "device_pool.h"
#include "expert_pool_policy.h"

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::planner {

class ExpertPool {
 public:
  // Counters reported when SONICBOOM_EXPERT_STATS=1. hits/misses count
  // selection entries (a repeated (block, expert) within one node is a hit
  // after the first), so they are a function of the token history alone. The
  // prefetch counters (SONICBOOM_MOE_PREFETCH) split the uploads into those
  // issued ahead of a selection node and those a selection node issued itself;
  // bytes counts both. prefetched_hits are slots a selection found resident
  // because of a prefetch; prefetched_waste is bytes evicted again unused.
  struct Stats {
    uint64_t nodes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes = 0;
    uint64_t prefetch_nodes = 0;
    uint64_t prefetch_uploads = 0;
    uint64_t prefetch_bytes = 0;
    uint64_t prefetch_hits = 0;
    uint64_t prefetch_waste = 0;
    // Selection entries left to the host because no slot could hold them
    // (SONICBOOM_MOE_CPU_MISSES); they are misses and are also counted in
    // `misses`, but they moved no bytes.
    uint64_t cpu_misses = 0;
    // Hot-expert placement: the bytes rebalance() copied into the pinned
    // region, and how many request boundaries ran it. Also counted in
    // `bytes` when they are uploads (a move from the cache region copies the
    // same bytes); reporting only, never a scheduling input.
    uint64_t pin_bytes = 0;
    uint64_t pin_calls = 0;
    // Round 31 Part 4: the placement solver's labels at the last request
    // boundary and how long it took. One label per (block, expert):
    // resident, upload-on-demand, or host compute. Reporting only.
    uint64_t placed_resident = 0;
    uint64_t placed_upload = 0;
    uint64_t placed_cpu = 0;
    uint64_t solve_us = 0;
    // The resolved staging ring (Round 33 Part 2a): size in MiB and where it
    // came from ("env", "l3-auto", or "default"). Reporting only.
    uint64_t stage_ring_mb = 0;
    const char* stage_ring_source = "default";
  };

  // SONICBOOM_EXPERT_PIN. `Ring` (default): the experts stay in the loader's
  // storage, unpinned, and each miss is read through the staging ring; a
  // file-mapped range's pages are released again once the copy has consumed
  // them. `Full`: pin them in place (register_host_experts) so each upload is
  // one direct DMA -- the pre-round-31 behaviour, at the cost of VmLck equal
  // to the expert bytes.
  enum class HostPin { Ring, Full };

  // SONICBOOM_MOE_PREFETCH=auto session-build gate (pure integer rule, no
  // timing): prefetch is enabled only when the pool holds at least 35% of the
  // routed experts and is not resident (pool_slots >= total_experts).
  static bool prefetch_auto_allowed(uint64_t pool_slots,
                                    uint64_t total_experts) noexcept {
    if (pool_slots >= total_experts) return false;
    return pool_slots * 100 >= total_experts * 35;
  }

  // Request-boundary precision gate for SONICBOOM_MOE_PREFETCH=auto (pure
  // integer rule, no timing): prefetch hits must be at least 90% of the
  // uploads it issued.
  static bool prefetch_auto_precise(uint64_t hits,
                                    uint64_t uploads) noexcept {
    return hits * 100 >= uploads * 90;
  }

  // Size the pool from `weights` and allocate its three device arrays.
  // Returns an error naming the missing bytes when the pool cannot hold every
  // expert a block may select at once, or when no device is present.
  static std::expected<std::unique_ptr<ExpertPool>, std::string> create(
      const model::Gemma4Weights& weights);
  ~ExpertPool();
  ExpertPool(const ExpertPool&) = delete;
  ExpertPool& operator=(const ExpertPool&) = delete;

  uint64_t slots() const noexcept { return n_slots_; }
  uint64_t slot_bytes(uint32_t role) const noexcept { return stride_[role]; }
  // The planner's view: the full three-role stride, the device bytes the pool
  // holds (its current arrays), the floor it may not go below, and the keys.
  uint64_t total_slot_bytes() const noexcept {
    return stride_[kGate] + stride_[kUp] + stride_[kDown];
  }
  // What the pool holds on the device now: its live slot arrays. max_slots_
  // is the ceiling the budget plans against, not an allocation.
  uint64_t allocated_bytes() const noexcept {
    return n_slots_ * total_slot_bytes();
  }
  uint64_t floor_slots() const noexcept { return floor_slots_; }
  uint32_t max_experts_per_block() const noexcept { return max_experts_; }
  uint64_t total_keys() const noexcept { return total_keys_; }
  // The device budget's slot ceiling (what the pool may hold at most, as
  // opposed to the slots allocated now). The MTP auto gate reads it.
  uint64_t max_slots() const noexcept { return max_slots_; }
  // Whole-model residency: every routed expert of every block has its own
  // slot, filled once at creation. When it fits, the pool never streams --
  // unless a KV set later needs the memory and make_room() trims it, after
  // which the trimmed keys stream again (a cache decision, never a result).
  bool resident() const noexcept { return resident_; }
  // The resident pool's fixed expert-id -> slot lookup table, filled once by
  // preload_all() (slot i holds key i). Null unless resident() and not cleared
  // or trimmed. The table lets a device kernel map a routed expert id to its
  // slot without a host round trip, so a resident decode step is capturable.
  const int32_t* resident_lut() const noexcept;
  uint64_t resident_lut_handle() const noexcept { return lut_handle_; }
  // Block geometry: block_count() indexes the model's layers (dense blocks
  // have zero experts); block_key_base(l) is the global key of expert 0.
  uint32_t block_count() const noexcept { return uint32_t(blocks_.size()); }
  uint32_t block_key_base(uint32_t block) const noexcept {
    return block < blocks_.size() ? blocks_[block].key_base : 0;
  }
  uint32_t block_experts(uint32_t block) const noexcept {
    return block < blocks_.size() ? blocks_[block].experts : 0;
  }

  // The three device arrays (slot s of role r starts at data(r) + s *
  // slot_bytes(r)).
  const void* data(uint32_t role) const noexcept;

  // The device buffer holding one slot per selection entry, in the order of
  // the node's `ids`, as written by the last select().
  const void* selection() const noexcept;

  // The host copy of that buffer, valid until the next select().
  const int32_t* selection_host() const noexcept { return sel_host_.data(); }

  // Placement labels (round 31 Part 4). The solver runs at request boundaries
  // (rebalance()) when SONICBOOM_EXPERT_CPU=auto and labels each (block,
  // expert) resident (pinned), upload-on-demand (cache), or host compute.
  // Labels are placement hints only: host compute is bit-identical to the
  // device kernel, and residency never changes arithmetic. Before the first
  // solve every expert is upload-on-demand.
  enum class Placement : uint8_t { Upload = 0, Resident = 1, Cpu = 2 };
  bool placement_enabled() const noexcept { return placement_enabled_; }
  // Fill `mask` (indexed by expert id within `block`) with 1 at the entries
  // the solver labelled Cpu. Empty when placement is off.
  void cpu_mask(uint32_t block, std::span<const int64_t> ids,
                std::vector<uint8_t>& mask) const;

  // Steps 2-4 of a node: bring every selected expert resident (evicting the
  // slot this node does not need whose aging use count is lowest), stamp every
  // slot this node uses, and write the selection buffer. `block` indexes the
  // weights' blocks; `ids` is the node's rows*used selected experts in node
  // order. Thread-safe and deterministic: counts are per key, halved every
  // kAgePeriod nodes, and ties fall back to the stamp, then the lowest slot.
  //
  // With `upload_misses` false (SONICBOOM_MOE_CPU_MISSES) a key that has no
  // empty slot is not uploaded and not evicted for: its selection entry is -1
  // and the caller computes that expert on the host. Empty slots are still
  // filled, so the pool warms up the way it would with uploads on, and
  // residency stays a function of the routing history. No slot is ever taken
  // from a key this way, so the pool's contents never change once it is full.
  //
  // With `defer_wait` true the caller takes the node's ordering on itself: when
  // the upload overlap is on (SONICBOOM_EXPERT_OVERLAP) the node does not end
  // with a compute-stream wait for all its copies, and each uploaded entry gets
  // a completion mark (entry_event) that the caller must hand to the kernel
  // that uses that entry's expert. Hits carry no mark, or the mark of the
  // earlier entry of this node that uploaded the same key, so a resident expert
  // never starts before the copy that fills its slot. Nothing about which slot
  // holds which key, or the order the kernel visits entries, depends on
  // timing. The default, false, ends the call with the compute stream ordered
  // behind every copy it issued, which is what a caller that does not know
  // about the marks needs.
  //
  // `cpu_experts` (optional, indexed by expert id within the block) marks
  // experts the caller's placement assigned to host compute: their selection
  // entries are -1 like an unfillable miss, no copy is issued for them and no
  // slot is evicted for them. The host computation is bit-identical to the
  // device kernel (nn::moe_gate_up_decode_cpu / nn::moe_down_decode_cpu around
  // the device activation), so the label is a placement hint and never changes
  // a result.
  std::expected<void, std::string> select(uint32_t block,
                                          std::span<const int64_t> ids,
                                          bool upload_misses = true,
                                          bool defer_wait = false,
                                          uint32_t rows = 1,
                                          std::span<const uint8_t> cpu_experts = {});

  // Upload the predicted experts `ids` of `block` ahead of its selection node
  // (SONICBOOM_MOE_PREFETCH). The copies travel on a second staging pipeline
  // and are not waited for here: the next select() makes the compute stream
  // wait for them, and lets its own copies start only after they finish. An id
  // that is already resident is skipped, as is one for which no slot can be
  // found — the call is advisory and never fails the run for a full pool. The
  // slot choice follows select()'s aging-LFU order, so residency (and every
  // output) stays a function of the routing history, not of timing. A missing
  // pipeline (prefetch off) makes it a no-op.
  std::expected<void, std::string> prefetch(uint32_t block,
                                            std::span<const int64_t> ids);

  // Whether the prefetch pipeline exists (SONICBOOM_MOE_PREFETCH=on, or
  // =auto with the session-build static gate open and the precision gate not
  // yet closed). Once =auto's precision gate closes it at a request boundary
  // the pipeline is released and this is false from then on.
  bool prefetch_enabled() const noexcept { return prefetch_staging_ != nullptr; }

  // Storage pruning (SONICBOOM_EXPERT_POOL_GROW, default on): an auto-sized
  // pool starts at SONICBOOM_EXPERT_POOL_INIT_FRAC of its computed budget
  // (default 0.75, aligned down to whole 64-slot blocks, clamped to the block
  // floor: one 64-slot block raised to cover every expert one block may
  // select at once) and grows at request boundaries toward the full budget
  // while the routing misses more than a quarter of the entries it selects
  // between boundaries. Growth copies the resident slots
  // (where a matrix is found does not change a result) and is capped by the
  // budget `create()` computed, and by the memory the device can spare beyond
  // the 1024 MB margin and the KV set's predicted growth (the caller passes
  // that prediction in); an explicit SONICBOOM_EXPERT_POOL_MB takes the whole
  // budget at creation instead, so a caller that names a size gets it.
  // `rebalance()` is the request-boundary call for both this and placement.
  //
  // The pool also yields bytes to the KV set (make_room), whatever its sizing
  // rule: when a session's cache cannot be allocated in the memory the device
  // has, the pool frees whole 64-slot blocks at the tail of its cache region,
  // choosing the blocks with the lowest aging use counts first (the keys they
  // hold are evicted; the surviving slots are copied into the smaller arrays),
  // down to its floor. A pinned slot is never yielded. Nothing about where a
  // matrix is found changes a result, and the choice reads only the routing
  // history, so the pool stays deterministic.

  // Hot-expert placement (SONICBOOM_EXPERT_PIN_FRAC, default 0: a pin share
  // measured no gain on code edit and a loss on chat, see pin_fraction()). A share
  // of the pool is reserved for a pinned set, chosen at request boundaries from
  // the pool's aging use counts: each block's hottest experts, up to a
  // per-block share of the reserved slots. A pinned slot is never a victim,
  // so a request's first steps find its hottest experts resident; the rest of
  // the pool stays cache under the aging-LFU policy. The set decides only where
  // a matrix is copied — the arithmetic and the summation order are unchanged,
  // so residency cannot change a result — and it is a function of the routing
  // history, so the pool is deterministic. `rebalance()` is the request-
  // boundary call; the reserved count is `pinned_slots()`, which is 0 when the
  // knob is 0 and is capped so the cache region still holds every expert one
  // block may select at once.
  // `kv_reserve_bytes` is the device memory the next turn's KV growth is
  // predicted to need beyond what the session already holds; growth leaves it
  // free (plus the 1024 MB margin).
  std::expected<void, std::string> rebalance(uint64_t kv_reserve_bytes = 0);
  uint64_t pinned_slots() const noexcept { return pin_slots_; }

  // Yield device memory to a KV set that cannot be allocated without it:
  // while the free bytes (parked, reclaimable pool blocks included) fall
  // short of `need`, free one 64-slot block of the cache region at a time,
  // lowest aging first, never below the floor. Returns the bytes yielded; the
  // extents go back to the driver here, so a following allocation finds them.
  std::expected<uint64_t, std::string> make_room(uint64_t need);

  // Routing history, for the speculative gate's live cost model. `distinct[w]`
  // is an EWMA (alpha 0.25) over selection nodes of how many distinct experts
  // the most recent w nodes of a block selected, for w = 1, 2, 4, 8, 16;
  // `hit_rate` is the fraction of selection entries in each block's last 64
  // nodes that found their expert resident, and `hit_delta` its change from
  // the 64 nodes before. The summary is the mean over the pool's blocks.
  // Decode- and verify-sized nodes are recorded; a prefill node's id list is
  // not (recording it would cost more than the gate saves).
  struct Routing {
    std::array<double, 5> distinct{};
    double hit_rate = 0.0;
    double hit_delta = 0.0;
    // Upload throughput as measured over the select() calls that moved bytes
    // (an EWMA, alpha 0.25), in bytes per second. 0 while nothing has moved.
    double upload_bw = 0.0;
    uint64_t nodes = 0;  // nodes recorded in the block with the most history
    // The number of routed blocks the distinct means were taken over: a
    // verify's expected upload is the per-layer union summed over them.
    uint32_t blocks = 0;
  };
  Routing routing() const;

  // Upload overlap (SONICBOOM_EXPERT_OVERLAP). When it is on, a select() called
  // with defer_wait does not make the compute stream wait for every copy of the
  // node at its end; each selection entry that uploaded an expert is given a
  // completion mark (entry_event), and the kernel waits for that entry's own
  // mark just before using it. Residents compute while the misses travel; the
  // arithmetic and the per-entry order are unchanged, so the output does not
  // depend on how much of the copy finished first. Off under a CUDA Graph
  // capture (the copies are host-issued stream waits) and when the staged
  // pipeline is missing.
  bool overlap_enabled() const noexcept { return overlap_; }

  // The completion mark of selection entry j (0 when it has none), as written
  // by the last select() called with defer_wait; valid until the next select().
  // Zero for a select() without it: that call ended with the node-wide wait.
  uint64_t entry_event(size_t j) const noexcept {
    return j < entry_events_.size() ? entry_events_[j] : 0;
  }

  Stats stats() const;

  // Test hook: forget what is resident and zero the counters; the arrays stay
  // allocated (every selection then misses again).
  void clear();

  // Role indices for data()/slot_bytes().
  static constexpr uint32_t kGate = 0;
  static constexpr uint32_t kUp = 1;
  static constexpr uint32_t kDown = 2;

 private:
  ExpertPool() = default;

  struct BlockInfo {
    uint32_t experts = 0;
    uint32_t key_base = 0;  // global key of expert 0 of this block
    // The routing history select() keeps for the speculative gate: a ring of
    // the most recent decode-sized nodes, each with the experts it selected
    // (a bit per expert id, so counting a union of nodes is an OR and a
    // popcount) and its hit/entry counts, the trailing-window distinct EWMAs,
    // and the two 64-node hit sums the rate and its delta come from.
    struct NodeRec {
      std::array<uint64_t, 64> bits{};  // expert id -> one bit
      uint16_t hit = 0;
      uint16_t entries = 0;
      uint16_t rows = 1;  // positions this node selects for
    };
    std::array<NodeRec, 128> ring{};
    size_t ring_next = 0;
    size_t ring_n = 0;
    std::array<double, 5> distinct{};
    uint64_t recent_hit = 0;   // newest 64 nodes
    uint64_t recent_ent = 0;
    uint64_t prior_hit = 0;    // the 64 before them
    uint64_t prior_ent = 0;
    uint64_t nodes = 0;        // nodes recorded (saturates the ring)
  };
  void note_routing(BlockInfo& b, std::span<const int64_t> ids,
                    uint32_t hits, uint32_t rows);

  // Round 31 Part 4: record one node's routing into the placement statistics
  // (activation counts per key and pairwise co-activation within the block),
  // and solve the placement at a request boundary.
  void note_placement(uint32_t block, std::span<const int64_t> ids,
                      uint32_t rows);
  // Assign every key one label (Resident / Upload / Cpu) from the statistics
  // and set the pinned region to the Resident set. Costs are fixed machine
  // constants (link and host bandwidth plus per-copy latency) and the
  // co-activation EWMA; no runtime timing enters. Deterministic: the result is
  // a function of the routing history alone.
  void solve_placement();

  std::expected<void, std::string> allocate(uint64_t pool_bytes);

  // Pin the routed experts' host bytes in place (device::host_register_pages)
  // so their uploads are one direct DMA each instead of a host memcpy into the
  // staging half plus a DMA. Ranges the driver refuses are left pageable, and
  // those uploads keep the staged path. Only under SONICBOOM_EXPERT_PIN=full;
  // SONICBOOM_EXPERT_DIRECT_DMA=0 also turns it off. The ranges live until the
  // pool is destroyed.
  void register_host_experts();

  // The slot select()/prefetch() would evict for this node's `needed` keys:
  // lowest aging use, then oldest stamp, then lowest index; empty slots first.
  // Under the protected-hot policy probation/empty slots are preferred over
  // protected ones. -1 when every slot holds a needed key.
  int32_t victim_for(const std::vector<int64_t>& needed) const;
  // Protected-hot eviction (SONICBOOM_EXPERT_EVICT=protected, default).
  // `protected_key_` marks the resident keys in the protected region; new
  // misses enter probation, a key is promoted after kPromoteHits hits fetched
  // while in probation, and a full protected region demotes its lowest-use,
  // oldest-stamped protected key back to probation. All decisions read the
  // routing history and slot order only.
  bool protected_evict() const noexcept {
    return evict_policy_ == expert_pool_policy::EvictPolicy::Protected;
  }
  uint64_t protected_cap() const noexcept {
    return expert_pool_policy::protected_cap_slots(n_slots_, max_experts_,
                                                   pin_slots_);
  }
  void clear_protected(int64_t key);
  void forget_protection();
  int32_t protected_demotion(const std::vector<int64_t>& needed) const;
  void promote_protected(int64_t key, const std::vector<int64_t>& needed);
  void enforce_protected_cap();
  // Drop the prefetch bookkeeping of an evicted key: a slot uploaded ahead and
  // evicted before any selection used it is wasted upload.
  void note_evicted(int64_t key);

  uint64_t protected_count_ = 0;
  uint64_t placement_nodes_ = 0;  // nodes recorded since the last boundary
  uint64_t n_slots_ = 0;
  // Hot-expert placement: the reserved slot count and, per slot, whether it
  // holds a pinned key (only then is it skipped by the victim search). A
  // reserved slot holding an ordinary key is cache; rebalance() is what
  // evicts it. Slot pins are re-established from the use counts at every
  // request boundary, never from timing.
  uint64_t pin_slots_ = 0;
  double pin_frac_ = 0.0;    // re-applied when the pool grows
  // Storage pruning: the budget's slot count, whether the pool grows toward it
  // lazily, and the selection entries/misses since the last request boundary
  // (the pressure a growth decision reads). Counters, not timings: a given
  // routing history sizes the pool the same way.
  uint64_t max_slots_ = 0;
  // The smallest slot count the pool may be made to hold: a whole block, or
  // every expert one block may select at once, whichever is larger.
  uint64_t floor_slots_ = 0;
  uint64_t entries_since_boundary_ = 0;
  uint64_t misses_since_boundary_ = 0;
  // The selection buffer: one int32 slot per selection entry.
  uint64_t sel_handle_ = 0;
  uint64_t sel_entries_ = 0;
  // The pinned staging pipeline; null when it could not be created, in which
  // case select() falls back to the synchronous copy.
  device::Staging* staging_ = nullptr;
  // The second pipeline, for copies issued ahead of their selection node; null
  // unless SONICBOOM_MOE_PREFETCH is on. ready_ says a fence event has been
  // recorded on it since the last select().
  device::Staging* prefetch_staging_ = nullptr;
  double upload_bw_ = 0.0;

  mutable std::mutex mutex_;
  std::vector<BlockInfo> blocks_;
  // Per global key: the host view whose type and shape the kernel reads.
  std::vector<const quant::QuantizedTensor*> gate_of_;
  std::vector<const quant::QuantizedTensor*> up_of_;
  std::vector<const quant::QuantizedTensor*> down_of_;
  // Per global key: its slot, or -1 when not resident.
  std::vector<int32_t> slot_of_;
  // Per slot: the global key it holds (-1 empty) and its use stamp.
  std::vector<int64_t> owner_;
  std::vector<uint64_t> stamp_;
  // Per global key: node-uses since the count last halved. Kept across an
  // eviction, so a key that leaves and comes back returns with its history.
  std::vector<uint32_t> uses_;
  // Protected-hot state (per global key).
  std::vector<uint8_t> protected_key_;
  std::vector<uint8_t> prob_hits_;  // hits while in probation, current stay

  // Round 31 Part 4 placement statistics (grown only when the solver is on).
  // Per global key: activations observed since the last boundary and the EWMA
  // (alpha 0.25) of its per-boundary activation frequency. `pair_rate_` is the
  // EWMA of how often two keys of a block were selected in the same node,
  // keyed by (low << 32 | high); it feeds the cross-device join penalty.
  std::vector<uint8_t> label_;  // Placement per global key
  std::vector<uint64_t> act_count_;
  std::vector<double> act_rate_;
  std::unordered_map<uint64_t, uint32_t> pair_count_;  // per boundary
  std::unordered_map<uint64_t, double> pair_rate_;     // across boundaries

  uint64_t handles_[3] = {0, 0, 0};
  uint64_t stride_[3] = {0, 0, 0};
  // Resident expert-id -> slot table (int32 per global key); zero when the
  // pool is streaming or was trimmed.
  uint64_t lut_handle_ = 0;
  std::vector<uint8_t> pinned_;
  std::vector<int32_t> sel_host_;
  // Per global key: 1 when prefetch() brought it in and no select() has used it
  // yet (so evicting it is a wasted upload).
  std::vector<uint8_t> prefetched_;
  // The host expert ranges registered in place for direct copies, with the
  // owning storage extent each was registered against; unregistered at
  // destruction. The extent is part of the registration: the same pointer and
  // length must be passed back to release this pool's reference.
  struct HostRegistration {
    const void* p;
    uint64_t bytes;
    const void* extent;
    uint64_t extent_bytes;
  };
  std::vector<HostRegistration> host_registered_;
  // Upload overlap: the per-entry mark of the last select() (0 when the entry
  // needs no wait), and the marks themselves, one reused per entry index and
  // created on first use.
  std::vector<uint64_t> entry_events_;
  std::vector<uint64_t> event_handles_;
  // Upload throughput: the mean bytes/s over the selection calls that moved
  // bytes, an EWMA (alpha 0.25) of each such call's copy completion span. A
  // node's bytes are booked when a later select() finds its end mark complete,
  // so the sample is the link's physical rate, not the host's issue rate. The
  // span is a start/end timed-event pair on the copy stream; four slots hold the
  // samples that can be in flight at once.
  struct UploadSample {
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t bytes = 0;
    bool pending = false;
  };
  static constexpr size_t kUploadSamples = 4;
  std::array<UploadSample, kUploadSamples> upload_samples_{};
  Stats stats_;
  uint32_t total_keys_ = 0;
  // Eviction policy (per global key state is above).
  expert_pool_policy::EvictPolicy evict_policy_ =
      expert_pool_policy::EvictPolicy::Protected;
  uint32_t max_experts_ = 0; // the cache-region floor
  // SONICBOOM_EXPERT_PIN, resolved once at creation.
  HostPin host_pin_ = HostPin::Ring;
  bool placement_enabled_ = false;
  bool growable_ = false;
  // True when the pool holds every expert of every block at once; n_slots_ is
  // then total_keys_, slot i holds key i, and select() finds every key resident.
  bool resident_ = false;
  bool prefetch_ready_ = false;
  // SONICBOOM_RING_ADVISE, resolved once at creation: per-copy madvise of
  // mapped expert pages (off by default).
  bool ring_advise_ = false;
  // SONICBOOM_MOE_PREFETCH=auto with the static gate open: rebalance() applies
  // the integer precision gate and releases the pipeline for good if it fails.
  bool prefetch_auto_ = false;
  bool overlap_ = false;

  // Fill every slot from its key's host matrices (resident pools only). The
  // copies run on the staging pipeline and are completed before it returns.
  std::expected<void, std::string> preload_all();
  std::expected<void, std::string> grow_to(uint64_t slots);
  // make_room()'s step: evict the `blocks` 64-slot blocks of the cache region
  // with the lowest aging use counts, then resize the three arrays to the
  // smaller count. The arrays are resized beside the old ones when the card
  // can hold both; otherwise the surviving prefix travels through host memory.
  std::expected<void, std::string> shrink_blocks(uint64_t blocks);
  std::expected<void, std::string> resize_arrays(uint64_t target);
  // Book every completed sample; called at select() entry. The synchronous
  // fallback has no copy stream, so it books its host span instead.
  void collect_upload_samples();
};

// Wall-clock seconds the CUDA backend spent in the mixture-of-experts stages,
// accumulated only when SONICBOOM_EXPERT_STATS is on: inside ExpertPool::select,
// inside the routed-expert kernel call, and inside a routing node. Printed with
// the counters at exit.
struct ExpertTiming {
  double select_s = 0.0;
  double experts_s = 0.0;
  double route_s = 0.0;
  // The expert-fetch markers (2c): how many ran and the upload time their cost
  // model expects, priced at the pool's recorded routing hit rate and upload
  // bandwidth. Reporting only — the marker itself moves nothing.
  uint64_t fetch_nodes = 0;
  double fetch_expected_s = 0.0;
};

void add_expert_timing(const ExpertTiming& t);

// The process's pool for this weights set, created on first use and kept on
// the same lifetime as the device weight cache (one per model; a reload at a
// new address is a different weights object and so a different pool).
std::expected<ExpertPool*, std::string> expert_pool_for(
    const model::Gemma4Weights& weights);

// The existing pool for `weights`, or nullptr when none has been created yet
// (or the pool belongs to another weights object). Never allocates.
ExpertPool* expert_pool_if_exists(const model::Gemma4Weights& weights);

// Drop the process's pool (tests, teardown).
void clear_expert_pool();

// Drop the process's pool when it belongs to device owner `owner` (the model
// whose load and session calls created it). The pool pins the model's GGUF
// expert ranges in place, so this must run while the weights mapping is still
// alive: release_device_owner() calls it before it hands the model's device
// memory back. A pool of another owner is left alone.
void clear_expert_pool_for_owner(uint64_t owner);

// The pool's routing summary and the bytes one expert upload moves, for the
// speculative gate's live cost model. `valid` is false when this process has
// no pool for the weights set (a dense recipe, or before the first routed
// node). The gate prices a verify's expected expert movement as
// (rows * used) entries times the bytes, less the hit rate.
struct PoolRouting {
  bool valid = false;
  ExpertPool::Routing routing;
  uint64_t expert_bytes = 0;
};
PoolRouting routing_for(const model::Gemma4Weights& weights);

// Request-boundary hook for hot-expert placement: re-pin the pool's hottest
// experts from its aging use counts (SONICBOOM_EXPERT_PIN_FRAC) and grow it
// toward its budget while the routing misses (SONICBOOM_EXPERT_POOL_GROW),
// leaving `kv_reserve_bytes` of the device free for the next turn's KV growth.
// A no-op when the process has no pool for these weights or the share is 0. A
// failed rebalance leaves the pool usable — the affected slot is left empty
// and the next select() treats it as a miss — and never changes a result.
void rebalance_expert_pool(const model::Gemma4Weights& weights,
                           uint64_t kv_reserve_bytes = 0);

// Storage pruning's KV side: make `bytes` more device memory available by
// shrinking the pool (see ExpertPool::make_room). A no-op when this process
// has no pool for these weights. A failure is reported under
// SONICBOOM_EXPERT_STATS and leaves the pool usable; the caller's allocation
// then fails on its own if the memory is truly missing.
void expert_pool_make_room(const model::Gemma4Weights& weights, uint64_t bytes);

} // namespace sonicboom::planner
