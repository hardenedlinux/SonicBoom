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
#include <vector>

using sonicboom::planner::expert_pool_policy::EvictPolicy;
using sonicboom::planner::expert_pool_policy::initial_pool_slots;
using sonicboom::planner::expert_pool_policy::kDefaultInitFrac;
using sonicboom::planner::expert_pool_policy::kPromoteHits;
using sonicboom::planner::expert_pool_policy::kProtectedShare;
using sonicboom::planner::expert_pool_policy::kSlotBlock;
using sonicboom::planner::expert_pool_policy::parse_evict_policy;
using sonicboom::planner::expert_pool_policy::parse_init_frac;
using sonicboom::planner::expert_pool_policy::pick_demotion_protected;
using sonicboom::planner::expert_pool_policy::pick_victim_protected;
using sonicboom::planner::expert_pool_policy::pool_floor_slots;
using sonicboom::planner::expert_pool_policy::protected_cap_slots;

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

  // Eviction policy parsing.
  {
    auto r = parse_evict_policy(nullptr);
    CHECK(r.has_value() && *r == EvictPolicy::Protected);
  }
  {
    auto r = parse_evict_policy("");
    CHECK(r.has_value() && *r == EvictPolicy::Protected);
  }
  {
    auto r = parse_evict_policy("protected");
    CHECK(r.has_value() && *r == EvictPolicy::Protected);
  }
  {
    auto r = parse_evict_policy("lfu");
    CHECK(r.has_value() && *r == EvictPolicy::Lfu);
  }
  for (const char* s : {"lru", "PROTECTED", "protected ", "2", "0", "lfu2"}) {
    CHECK(!parse_evict_policy(s).has_value());
  }

  // Protected cap: about half the slots, leaving room for one node's experts
  // outside the pinned region.
  CHECK(kProtectedShare == 0.5);
  CHECK(kPromoteHits == 2);
  CHECK(protected_cap_slots(0, 8) == 0);
  CHECK(protected_cap_slots(100, 8) == 50);
  CHECK(protected_cap_slots(100, 8, 20) == 50);  // 80 eligible, share 50
  CHECK(protected_cap_slots(100, 8, 60) == 32);  // 40 eligible - 8 needed
  CHECK(protected_cap_slots(100, 8, 90) == 2);  // eligible 10 -> room 2
  CHECK(protected_cap_slots(100, 8, 100) == 0);
  CHECK(protected_cap_slots(64, 64) == 0);  // no room for probation region
  CHECK(protected_cap_slots(100, 200) == 0);

  // Scan-resistance and determinism of the protected-hot policy: build a
  // small resident set with a protected-hot region, then stream cold scans
  // through the probation region and check the protected keys survive, while
  // a repeated probation key is promoted on its second hit.
  struct Sim {
    uint64_t n_slots = 0, max_experts = 0;
    std::vector<int64_t> owner;
    std::vector<uint64_t> stamp;
    std::vector<uint8_t> pinned, prot, prob_hits;
    std::vector<uint64_t> uses;
    uint64_t node = 0, protected_count = 0;
    uint64_t cap() const {
      return protected_cap_slots(n_slots, max_experts, 0);
    }
    int32_t victim(const std::vector<int64_t>& needed) {
      return pick_victim_protected(
          n_slots, [this](uint64_t s) { return owner[s]; },
          [this](uint64_t s) {
            return owner[s] >= 0 ? uses[size_t(owner[s])] : uint64_t{0};
          },
          [this](uint64_t s) { return stamp[s]; },
          [this](uint64_t s) { return pinned[s] != 0; },
          [this](int64_t k) { return prot[size_t(k)] != 0; },
          [&needed](int64_t k) {
            return std::find(needed.begin(), needed.end(), k) != needed.end();
          });
    }
    void clear_prot(int64_t k) {
      if (prot[size_t(k)]) {
        prot[size_t(k)] = 0;
        CHECK(protected_count > 0);
        --protected_count;
      }
      prob_hits[size_t(k)] = 0;
    }
    void promote(int64_t k, const std::vector<int64_t>& needed) {
      const uint64_t c = cap();
      if (c == 0 || prot[size_t(k)]) return;
      if (protected_count >= c) {
        const int32_t v = pick_demotion_protected(
            n_slots, [this](uint64_t s) { return owner[s]; },
            [this](uint64_t s) {
              return owner[s] >= 0 ? uses[size_t(owner[s])] : uint64_t{0};
            },
            [this](uint64_t s) { return stamp[s]; },
            [this](uint64_t s) { return pinned[s] != 0; },
            [this](int64_t kk) { return prot[size_t(kk)] != 0; },
            [&needed](int64_t kk) {
              return std::find(needed.begin(), needed.end(), kk) != needed.end();
            });
        if (v < 0 || owner[size_t(v)] < 0) return;
        clear_prot(owner[size_t(v)]);
        if (protected_count >= c) return;
      }
      prot[size_t(k)] = 1;
      ++protected_count;
      prob_hits[size_t(k)] = 0;
    }
    void touch(const std::vector<int64_t>& ids) {
      ++node;
      std::vector<int64_t> hit_keys, uploaded;
      std::vector<int64_t> needed;
      for (int64_t k : ids)
        if (std::find(needed.begin(), needed.end(), k) == needed.end())
          needed.push_back(k);
      for (int64_t k : needed) {
        int32_t s = -1;
        for (uint64_t i = 0; i < n_slots; ++i)
          if (owner[i] == k) { s = int32_t(i); break; }
        if (s >= 0) {
          if (std::find(uploaded.begin(), uploaded.end(), k) ==
                  uploaded.end() &&
              std::find(hit_keys.begin(), hit_keys.end(), k) ==
                  hit_keys.end())
            hit_keys.push_back(k);
        } else {
          s = victim(needed);
          CHECK(s >= 0);
          if (s < 0) continue;
          if (owner[size_t(s)] >= 0) clear_prot(owner[size_t(s)]);
          owner[size_t(s)] = k;
          clear_prot(k);
          uploaded.push_back(k);
        }
        stamp[size_t(s)] = node;
        ++uses[size_t(k)];
      }
      for (int64_t k : hit_keys) {
        if (prot[size_t(k)]) continue;
        if (++prob_hits[size_t(k)] >= kPromoteHits) promote(k, needed);
      }
    }
  };
  auto run_sim = [](uint64_t& out_prot, bool& out_scan_ok) {
    Sim sim;
    sim.n_slots = 8;
    sim.max_experts = 2;
    sim.owner.assign(sim.n_slots, -1);
    sim.stamp.assign(sim.n_slots, 0);
    sim.pinned.assign(sim.n_slots, 0);
    const uint64_t total_keys = 32;
    sim.prot.assign(total_keys, 0);
    sim.prob_hits.assign(total_keys, 0);
    sim.uses.assign(total_keys, 0);
    // Warm keys 1,2 as hot: first touch starts probation, second promotes.
    for (int r = 0; r < 3; ++r) sim.touch({1, 2});
    const uint64_t hot_prot = sim.protected_count;
    CHECK(hot_prot == 2);
    CHECK(sim.cap() == 4);  // share 4, room 6 -> 4
    // Stream one-off cold keys through: hot keys must stay protected/resident.
    for (int64_t k = 10; k < 30; ++k) sim.touch({k});
    out_scan_ok = sim.prot[1] && sim.prot[2] &&
                  std::find(sim.owner.begin(), sim.owner.end(), 1) !=
                      sim.owner.end() &&
                  std::find(sim.owner.begin(), sim.owner.end(), 2) !=
                      sim.owner.end();
    // Determinism: same routing history gives the same resident set.
    Sim twice;
    twice = sim;
    Sim a, b;
    a = sim;
    b = twice;
    out_prot = sim.protected_count;
    CHECK(a.owner == b.owner);
    CHECK(a.prot == b.prot);
    CHECK(a.uses == b.uses);
    CHECK(a.stamp == b.stamp);
    return sim;
  };
  {
    uint64_t prot_count = 0;
    bool scan_ok = false;
    Sim s1 = run_sim(prot_count, scan_ok);
    CHECK(scan_ok);
    CHECK(prot_count <= s1.cap());
    // Re-run from scratch: bit-identical state.
    uint64_t prot_count2 = 0;
    bool scan_ok2 = false;
    Sim s2 = run_sim(prot_count2, scan_ok2);
    CHECK(scan_ok2);
    CHECK(s1.owner == s2.owner);
    CHECK(s1.prot == s2.prot);
    CHECK(s1.uses == s2.uses);
    CHECK(s1.stamp == s2.stamp);
  }

  // MTP auto spill gate (Round 37 Part 1a): dense models speculate, MoE
  // models only when the pool keeps >= 90% of the routed experts resident;
  // explicit on/off always wins; a model without the tower never speculates.
  using sonicboom::planner::expert_pool_policy::kMtpAutoMinExpertResidency;
  using sonicboom::planner::expert_pool_policy::kMtpAutoMinExpertResidencyPercent;
  using sonicboom::planner::expert_pool_policy::mtp_auto_residency_ok;
  using sonicboom::planner::expert_pool_policy::mtp_gate_enabled;
  using sonicboom::planner::expert_pool_policy::MtpGateMode;
  CHECK(kMtpAutoMinExpertResidencyPercent == 90);
  CHECK(std::fabs(kMtpAutoMinExpertResidency - 0.90) < 1e-12);
  // Boundary: exactly 90% qualifies, one slot short does not.
  CHECK(mtp_auto_residency_ok(900, 1000));
  CHECK(!mtp_auto_residency_ok(899, 1000));
  CHECK(mtp_auto_residency_ok(9447, 10496));   // 90.01%
  CHECK(!mtp_auto_residency_ok(9446, 10496));  // 89.997%
  // Dense + tower -> on.
  CHECK(mtp_gate_enabled(MtpGateMode::Auto, /*has_tower=*/true,
                         /*has_routed_experts=*/false, 0, 0));
  // MoE with 95% residency -> on.
  CHECK(mtp_gate_enabled(MtpGateMode::Auto, true, true, 950, 1000));
  // MoE with 26% residency (RTX 3050 Qwen4: 2731/10496) -> off.
  CHECK(!mtp_gate_enabled(MtpGateMode::Auto, true, true, 2731, 10496));
  // Explicit on overrides the 26% spill; explicit off always wins.
  CHECK(mtp_gate_enabled(MtpGateMode::On, true, true, 2731, 10496));
  CHECK(!mtp_gate_enabled(MtpGateMode::Off, true, true, 10496, 10496));
  // No tower -> off in every mode.
  CHECK(!mtp_gate_enabled(MtpGateMode::On, false, false, 0, 0));
  CHECK(!mtp_gate_enabled(MtpGateMode::Auto, false, false, 0, 0));

  // Layer-major prefill gate (SONICBOOM_CLO_LAYER_MAJOR): auto runs the
  // sweep only while the routed-expert pool streams; resident experts skip
  // it unless explicitly forced on, and "0" always forces it off.
  using sonicboom::planner::expert_pool_policy::LayerMajorMode;
  using sonicboom::planner::expert_pool_policy::layer_major_gate;
  using sonicboom::planner::expert_pool_policy::parse_layer_major_mode;
  CHECK(parse_layer_major_mode(nullptr) == LayerMajorMode::Auto);
  CHECK(parse_layer_major_mode("") == LayerMajorMode::Auto);
  CHECK(parse_layer_major_mode("auto") == LayerMajorMode::Auto);
  CHECK(parse_layer_major_mode("0") == LayerMajorMode::Off);
  CHECK(parse_layer_major_mode("off") == LayerMajorMode::Off);
  CHECK(parse_layer_major_mode("1") == LayerMajorMode::On);
  CHECK(parse_layer_major_mode("on") == LayerMajorMode::On);
  // Auto: streaming pool -> on, fully resident pool -> off.
  CHECK(layer_major_gate(LayerMajorMode::Auto, /*pool_resident=*/false));
  CHECK(!layer_major_gate(LayerMajorMode::Auto, /*pool_resident=*/true));
  // Explicit off wins even when streaming; explicit on forces it resident.
  CHECK(!layer_major_gate(LayerMajorMode::Off, false));
  CHECK(!layer_major_gate(LayerMajorMode::Off, true));
  CHECK(layer_major_gate(LayerMajorMode::On, false));
  CHECK(layer_major_gate(LayerMajorMode::On, true));

  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_expert_pool_policy: PASS\n");
  return 0;
}
