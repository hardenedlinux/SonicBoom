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

// test_memory_budget.cpp — the LLM device-memory planner on the 24 GB
// Qwen3.6-35B-A3B pp32768 workload that OOM'd in issue #8 (free 23709 MiB,
// 17.28 GiB resident experts, 515 MiB lm_head, 32K KV). The plan must bounded
// the prefill chunk/workspace to what fits and keep at least 1 GiB of headroom
// after every planned allocation; a tight card must step the chunk down and
// never plan more bytes than the card holds.

#include "../../core/src/planner/memory_budget.h"

#include <cstdint>
#include <cstdio>

using sonicboom::planner::LlmMemoryInputs;
using sonicboom::planner::LlmMemoryPlan;
using sonicboom::planner::kMemorySafetyMargin;
using sonicboom::planner::kPrefillHeadroomMargin;
using sonicboom::planner::kMinPrefillHeadroom;
using sonicboom::planner::plan_llm_memory;
using sonicboom::planner::prefill_chunk_bytes;
using sonicboom::planner::prefill_headroom_bytes;

namespace {

int failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kSlotBytes = 1769472;  // 1024*512 * 144/256 * 3 roles
constexpr uint64_t kExpertKeys = 10240;   // 40 blocks * 256 experts
constexpr uint64_t kLmHeadBytes = 540344576;
constexpr uint64_t kKvBytes32768 = 2751547392;  // 41 layers, 32769 slots

void test_24gb_pp32768() {
  // The issue #8 state at session creation: the device has 23709 MiB free
  // before the pool (24145 MiB total minus the CUDA context), the resident
  // pool already holds all 10240 expert slots (17280 MiB), and a 32768-token
  // session asks for the full KV set and the largest prefill chunk.
  const uint64_t total = 23709 * kMiB;
  const uint64_t pool_held = kExpertKeys * kSlotBytes;
  CHECK(pool_held == 17280 * kMiB);
  LlmMemoryInputs in;
  in.free_bytes = total - pool_held;
  in.held_bytes = pool_held;
  in.non_expert_bytes = 2300 * kMiB;
  in.lm_head_bytes = kLmHeadBytes;
  in.kv_bytes = kKvBytes32768;
  in.verify_bytes = kSlotBytes * sonicboom::planner::kExpertPoolBlockSlots;
  in.hidden = 2048;
  in.ffn = 1024;
  in.chunk_pref = 4096;
  in.has_experts = true;
  in.slot_bytes = kSlotBytes;
  in.max_experts_per_block = 256;
  in.total_expert_keys = kExpertKeys;

  const LlmMemoryPlan p = plan_llm_memory(in);
  CHECK(prefill_headroom_bytes(kLmHeadBytes) >= kMinPrefillHeadroom);
  CHECK(p.headroom_bytes == prefill_headroom_bytes(kLmHeadBytes));
  CHECK(p.headroom_bytes >= kMinPrefillHeadroom);  // at least 1 GiB
  CHECK(p.headroom_bytes == kLmHeadBytes + kPrefillHeadroomMargin);
  CHECK(p.fits);
  CHECK(p.tier1_bytes == 2300 * kMiB + kMemorySafetyMargin);
  CHECK(p.chunk_tokens == 4096);
  CHECK(p.tier3_bytes ==
        prefill_chunk_bytes(4096, 2048, 1024));  // 544 MiB
  // The 1 GiB headroom plus the 32768-token KV set leaves less than the full
  // resident pool: the plan trims it by whole 64-slot blocks (9472 slots =
  // 15984 MiB), so the pool streams and layer_major may still run.
  CHECK(p.pool_slots == 9472);
  CHECK(!p.resident);
  const uint64_t planned =
      p.tier1_bytes + p.tier2_bytes + p.headroom_bytes + p.tier3_bytes +
      p.pool_slots * kSlotBytes;
  CHECK(planned <= p.total_bytes);  // never plans more than the card holds
  // Headroom remaining once every planned byte is allocated: at least 1 GiB.
  const uint64_t free_after =
      p.total_bytes - (p.tier1_bytes + p.tier2_bytes + p.tier3_bytes +
                       p.pool_slots * kSlotBytes);
  CHECK(free_after >= kMinPrefillHeadroom);
  // The workspace is bounded by what the budget can actually hold after
  // tiers 1-2 and the headroom.
  const uint64_t usable =
      p.total_bytes - p.tier1_bytes - p.tier2_bytes - p.headroom_bytes;
  CHECK(p.tier3_bytes <= usable);
}

void test_tight_card_steps_down() {
  // A card with room for only 512 tokens of workspace after the non-expert
  // weights and headroom: the planner steps 4096 -> 2048 -> 1024 -> 512 and
  // still plans no more bytes than are available.
  // free 2950 = 800 non-expert + 1024 margin + 1024 headroom + 102 usable,
  // which fits the 512-token (68 MiB) workspace but not the 1024-token one.
  LlmMemoryInputs in;
  in.free_bytes = 2950 * kMiB;
  in.non_expert_bytes = 800 * kMiB;
  in.lm_head_bytes = 64 * kMiB;
  in.hidden = 2048;
  in.ffn = 1024;
  in.chunk_pref = 4096;
  in.has_experts = false;

  const LlmMemoryPlan p = plan_llm_memory(in);
  CHECK(p.headroom_bytes == kMinPrefillHeadroom);  // 1 GiB floor
  CHECK(p.chunk_tokens == 512);
  CHECK(p.tier3_bytes == prefill_chunk_bytes(512, 2048, 1024));
  CHECK(p.tier1_bytes + p.tier2_bytes + p.headroom_bytes + p.tier3_bytes <=
        p.total_bytes);
  CHECK(p.fits);

  // Below the smallest chunk plus headroom the plan reports tight instead of
  // requesting a workspace the card cannot hold.
  in.free_bytes = 2900 * kMiB;
  const LlmMemoryPlan tight = plan_llm_memory(in);
  CHECK(tight.chunk_tokens == 0);
  CHECK(tight.tier3_bytes == 0);
  CHECK(!tight.fits);
}

}  // namespace

int main() {
  test_24gb_pp32768();
  test_tight_card_steps_down();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_memory_budget: PASS\n");
  return 0;
}
