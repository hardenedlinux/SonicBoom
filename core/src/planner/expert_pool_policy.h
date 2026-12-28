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
#include <cstring>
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

// Eviction policy (SONICBOOM_EXPERT_EVICT): `protected` (default) keeps a
// deterministic protected-hot region beside a probation admission region;
// `lfu` is the round-33 aging-LFU rule that prefers the globally lowest use
// count. Both pick victims from the routing history and slot order alone.
enum class EvictPolicy { Lfu, Protected };
inline constexpr uint64_t kPromoteHits = 2;  // hits in probation to promote
inline constexpr double kProtectedShare = 0.5;

inline std::expected<EvictPolicy, std::string> parse_evict_policy(
    const char* env) {
  if (!env || !*env) return EvictPolicy::Protected;
  if (std::strcmp(env, "protected") == 0) return EvictPolicy::Protected;
  if (std::strcmp(env, "lfu") == 0) return EvictPolicy::Lfu;
  return std::unexpected(
      std::string("expert pool: SONICBOOM_EXPERT_EVICT is not protected or "
                  "lfu: ") +
      env);
}

// Protected-hot region size: about half the slots, capped so the probation
// region still holds every expert one node may select at once (minus the
// slots already outside the evictable set through pinning).
inline uint64_t protected_cap_slots(uint64_t n_slots, uint64_t max_experts,
                                    uint64_t pin_slots = 0) {
  if (n_slots == 0) return 0;
  const uint64_t pinned = std::min(pin_slots, n_slots);
  const uint64_t eligible = n_slots - pinned;
  const uint64_t cache_floor = std::min<uint64_t>(max_experts, eligible);
  const uint64_t room = eligible > cache_floor ? eligible - cache_floor : 0;
  const uint64_t share =
      static_cast<uint64_t>(double(n_slots) * kProtectedShare);
  return std::min(share, room);
}

// Deterministic victim choice for the protected-hot policy. A slot holding a
// key not in `needed` is a candidate; a probation or empty slot is preferred
// over a protected one. Within a class the lowest use count wins, then the
// oldest stamp, then the lowest slot index. If every candidate is protected
// (protected overflow) the lowest-ranked protected slot is chosen and the
// caller demotes its key back to probation.
template <typename KeyFn, typename UseFn, typename StampFn, typename PinnedFn,
          typename ProtectedFn, typename NeededFn>
inline int32_t pick_victim_protected(uint64_t n_slots, KeyFn key_fn,
                                     UseFn use_fn, StampFn stamp_fn,
                                     PinnedFn pinned_fn, ProtectedFn prot_fn,
                                     NeededFn needed_fn) {
  int32_t victim = -1;
  uint64_t victim_use = 0, victim_stamp = 0;
  int32_t overflow = -1;
  uint64_t overflow_use = 0, overflow_stamp = 0;
  for (uint64_t s = 0; s < n_slots; ++s) {
    if (pinned_fn(s)) continue;
    const int64_t key = key_fn(s);
    if (key >= 0 && needed_fn(key)) continue;
    const uint64_t use = key >= 0 ? uint64_t(use_fn(s)) : uint64_t{0};
    const uint64_t stamp = uint64_t(stamp_fn(s));
    if (key >= 0 && prot_fn(key)) {
      if (overflow < 0 || use < overflow_use ||
          (use == overflow_use && stamp < overflow_stamp)) {
        overflow = int32_t(s);
        overflow_use = use;
        overflow_stamp = stamp;
      }
      continue;
    }
    if (victim < 0 || use < victim_use ||
        (use == victim_use && stamp < victim_stamp)) {
      victim = int32_t(s);
      victim_use = use;
      victim_stamp = stamp;
    }
  }
  return victim >= 0 ? victim : overflow;
}

// Deterministic demotion candidate: the protected resident slot outside
// `needed` with the lowest use count, then the oldest stamp, then the lowest
// slot index. -1 when there is none.
template <typename KeyFn, typename UseFn, typename StampFn, typename PinnedFn,
          typename ProtectedFn, typename NeededFn>
inline int32_t pick_demotion_protected(uint64_t n_slots, KeyFn key_fn,
                                       UseFn use_fn, StampFn stamp_fn,
                                       PinnedFn pinned_fn,
                                       ProtectedFn prot_fn,
                                       NeededFn needed_fn) {
  int32_t best = -1;
  uint64_t best_use = 0, best_stamp = 0;
  for (uint64_t s = 0; s < n_slots; ++s) {
    if (pinned_fn(s)) continue;
    const int64_t key = key_fn(s);
    if (key < 0 || !prot_fn(key) || needed_fn(key)) continue;
    const uint64_t use = uint64_t(use_fn(s));
    const uint64_t stamp = uint64_t(stamp_fn(s));
    if (best < 0 || use < best_use ||
        (use == best_use && stamp < best_stamp)) {
      best = int32_t(s);
      best_use = use;
      best_stamp = stamp;
    }
  }
  return best;
}

// SONICBOOM_MTP=auto spill gate (Round 37 Part 1a): automatic MTP speculation
// is enabled only when the expert pool can keep at least this share of the
// model's routed experts resident. Below it, multi-row verifies disperse the
// MoE routing and the extra PCIe expert traffic outweighs the drafts saved.
inline constexpr uint64_t kMtpAutoMinExpertResidencyPercent = 90;
inline constexpr double kMtpAutoMinExpertResidency =
    double(kMtpAutoMinExpertResidencyPercent) / 100.0;

// True when the pool's slot ceiling can hold at least the residency threshold
// of the routed experts. Integer tenths, so an exact 90% qualifies.
inline bool mtp_auto_residency_ok(uint64_t max_slots,
                                  uint64_t total_expert_keys) noexcept {
  if (total_expert_keys == 0) return true;  // dense: nothing to spill
  return max_slots * 100 >=
         total_expert_keys * kMtpAutoMinExpertResidencyPercent;
}

enum class MtpGateMode { Off, On, Auto };

// The MTP enable gate shared by the plan and its unit test. A model without
// the tower never speculates; explicit On/Off wins over the spill gate; Auto
// admits a dense model, or a MoE model whose pool keeps the residency above
// the threshold.
inline bool mtp_gate_enabled(MtpGateMode mode, bool has_tower,
                             bool has_routed_experts, uint64_t max_slots,
                             uint64_t total_expert_keys) noexcept {
  if (!has_tower) return false;
  if (mode == MtpGateMode::Off) return false;
  if (mode == MtpGateMode::On) return true;
  if (!has_routed_experts) return true;
  return mtp_auto_residency_ok(max_slots, total_expert_keys);
}

// Layer-major prefill (SONICBOOM_CLO_LAYER_MAJOR): the sweep exists to fetch
// a layer's routed experts once per layer instead of once per chunk, so it is
// useful only while the pool streams. When the pool keeps every expert
// resident, auto leaves it off; "0" forces off and "1" forces on.
enum class LayerMajorMode { Off, On, Auto };

inline LayerMajorMode parse_layer_major_mode(const char* env) noexcept {
  if (!env || !*env) return LayerMajorMode::Auto;
  if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0)
    return LayerMajorMode::Off;
  if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0)
    return LayerMajorMode::On;
  return LayerMajorMode::Auto;  // "auto" or anything unrecognized
}

inline bool layer_major_gate(LayerMajorMode mode,
                             bool pool_resident) noexcept {
  if (mode == LayerMajorMode::Off) return false;
  if (mode == LayerMajorMode::On) return true;
  return !pool_resident;
}

}  // namespace sonicboom::planner::expert_pool_policy

#endif  // SONICBOOM_PLANNER_EXPERT_POOL_POLICY_H
