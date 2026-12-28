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

#include "memory_budget.h"

#include <sonicboom/quant/quantized_tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>

namespace sonicboom::planner {

namespace {

uint64_t mib(uint64_t bytes) { return bytes >> 20; }

uint64_t span_bytes(std::span<const float> s) {
  return uint64_t(s.size()) * sizeof(float);
}

uint64_t span_bytes(std::span<const uint16_t> s) {
  return uint64_t(s.size()) * sizeof(uint16_t);
}

uint64_t tensor_bytes(const quant::QuantizedTensor& t) {
  return t.valid() ? t.byte_size() : 0;
}

// The activation streams a prefill segment keeps per token. The figure is a
// planning estimate; the first measurement (Qwen3.6-35B-A3B, chunk 4096,
// SONICBOOM_MEM_LEDGER=1) priced the segment at roughly 40 hidden-width
// float rows per token, and the 16 used here leaves the margin for the
// layer-major sweep's per-layer graphs. It exists to keep the pool from
// eating the workspace, not to predict the allocator exactly -- an
// allocation that still fails steps the chunk down.
constexpr uint64_t kHiddenRowsPerToken = 16;
constexpr uint64_t kFfnRowsPerToken = 2;
constexpr uint64_t kChunkWorkspaceFloor = uint64_t{8} << 20;

} // namespace

uint64_t lm_head_weight_bytes(const model::Gemma4Weights& weights) {
  return tensor_bytes(weights.output);
}

uint64_t non_expert_weight_bytes(const model::Gemma4Weights& weights) {
  uint64_t n = tensor_bytes(weights.token_embd) +
               tensor_bytes(weights.per_layer_token_embd) +
               tensor_bytes(weights.output) +
               span_bytes(weights.per_layer_proj_norm) +
               span_bytes(weights.per_layer_model_proj) +
               span_bytes(weights.output_norm) +
               span_bytes(weights.rope_freqs);
  for (const model::BlockWeights& b : weights.blocks) {
    n += span_bytes(b.attn_norm) + span_bytes(b.ffn_norm) +
         span_bytes(b.attn_q_norm) + span_bytes(b.attn_k_norm) +
         span_bytes(b.post_attention_norm) + span_bytes(b.post_ffw_norm) +
         span_bytes(b.post_norm) + span_bytes(b.attn_q_bias) +
         span_bytes(b.attn_k_bias) + span_bytes(b.attn_v_bias) +
         span_bytes(b.attn_output_bias) + span_bytes(b.inp_gate) +
         span_bytes(b.proj) + span_bytes(b.layer_output_scale) +
         span_bytes(b.expert_router_f32) + span_bytes(b.shared_gate_in) +
         span_bytes(b.gdn_qkv_f32) + span_bytes(b.gdn_gate_f32) +
         span_bytes(b.gdn_beta_f32) + span_bytes(b.gdn_alpha_f32) +
         span_bytes(b.gdn_out_f32) + span_bytes(b.gdn_conv) +
         span_bytes(b.gdn_dt) + span_bytes(b.gdn_a) + span_bytes(b.gdn_norm);
    n += tensor_bytes(b.attn_q) + tensor_bytes(b.attn_k) +
         tensor_bytes(b.attn_v) + tensor_bytes(b.attn_output) +
         tensor_bytes(b.ffn_gate) + tensor_bytes(b.ffn_up) +
         tensor_bytes(b.ffn_down) + tensor_bytes(b.expert_router) +
         tensor_bytes(b.shared_gate) + tensor_bytes(b.shared_up) +
         tensor_bytes(b.shared_down) + tensor_bytes(b.gdn_qkv) +
         tensor_bytes(b.gdn_gate) + tensor_bytes(b.gdn_beta) +
         tensor_bytes(b.gdn_alpha) + tensor_bytes(b.gdn_out);
  }
  if (weights.has_mtp) {
    const model::BlockWeights& b = weights.mtp_block;
    n += span_bytes(weights.mtp_enorm) + span_bytes(weights.mtp_hnorm) +
         span_bytes(weights.mtp_head_hc_norm) +
         tensor_bytes(weights.mtp_eh_proj) +
         tensor_bytes(weights.mtp_head_hc_down) +
         tensor_bytes(weights.mtp_head_hc_up);
    n += span_bytes(b.attn_norm) + span_bytes(b.ffn_norm) +
         span_bytes(b.attn_q_norm) + span_bytes(b.attn_k_norm) +
         span_bytes(b.post_attention_norm) + span_bytes(b.post_ffw_norm) +
         span_bytes(b.post_norm) + span_bytes(b.attn_q_bias) +
         span_bytes(b.attn_k_bias) + span_bytes(b.attn_v_bias) +
         span_bytes(b.attn_output_bias) + span_bytes(b.inp_gate) +
         span_bytes(b.proj) + span_bytes(b.layer_output_scale) +
         span_bytes(b.expert_router_f32) + span_bytes(b.shared_gate_in) +
         span_bytes(b.gdn_qkv_f32) + span_bytes(b.gdn_gate_f32) +
         span_bytes(b.gdn_beta_f32) + span_bytes(b.gdn_alpha_f32) +
         span_bytes(b.gdn_out_f32) + span_bytes(b.gdn_conv) +
         span_bytes(b.gdn_dt) + span_bytes(b.gdn_a) + span_bytes(b.gdn_norm);
    n += tensor_bytes(b.attn_q) + tensor_bytes(b.attn_k) +
         tensor_bytes(b.attn_v) + tensor_bytes(b.attn_output) +
         tensor_bytes(b.ffn_gate) + tensor_bytes(b.ffn_up) +
         tensor_bytes(b.ffn_down) + tensor_bytes(b.expert_router) +
         tensor_bytes(b.shared_gate) + tensor_bytes(b.shared_up) +
         tensor_bytes(b.shared_down) + tensor_bytes(b.gdn_qkv) +
         tensor_bytes(b.gdn_gate) + tensor_bytes(b.gdn_beta) +
         tensor_bytes(b.gdn_alpha) + tensor_bytes(b.gdn_out);
  }
  return n;
}

uint64_t prefill_chunk_bytes(uint64_t chunk, uint64_t hidden, uint64_t ffn) {
  if (chunk == 0) return 0;
  const uint64_t per_token =
      kHiddenRowsPerToken * hidden * sizeof(float) +
      kFfnRowsPerToken * ffn * sizeof(float);
  const uint64_t bytes = chunk * per_token;
  return std::max(bytes, kChunkWorkspaceFloor);
}

uint64_t choose_prefill_chunk(uint64_t avail, uint64_t hidden, uint64_t ffn,
                              uint64_t pref) {
  for (uint64_t c : kPrefillChunkSizes) {
    if (c > pref) continue;
    if (prefill_chunk_bytes(c, hidden, ffn) <= avail) return c;
  }
  return 0;
}

std::string format_memory_plan(const LlmMemoryPlan& p) {
  char line[256];
  std::string out;
  std::snprintf(line, sizeof line,
                "[mem-plan] total %llu MiB (weights %llu, pool held %llu)\n",
                (unsigned long long)mib(p.total_bytes),
                (unsigned long long)mib(p.tier1_bytes),
                (unsigned long long)mib(p.tier4_bytes));
  out += line;
  std::snprintf(line, sizeof line,
                "[mem-plan] tier1 non-expert + %llu MiB margin = %llu MiB\n",
                (unsigned long long)mib(kMemorySafetyMargin),
                (unsigned long long)mib(p.tier1_bytes));
  out += line;
  std::snprintf(line, sizeof line,
                "[mem-plan] tier2 kv + verify = %llu MiB\n",
                (unsigned long long)mib(p.tier2_bytes));
  out += line;
  if (p.headroom_bytes != 0) {
    std::snprintf(line, sizeof line,
                  "[mem-plan] headroom lm_head + prefill reserve = %llu MiB\n",
                  (unsigned long long)mib(p.headroom_bytes));
    out += line;
  }
  if (p.chunk_tokens != 0 || p.tier3_bytes != 0) {
    std::snprintf(line, sizeof line,
                  "[mem-plan] tier3 prefill chunk %llu tokens, workspace "
                  "%llu MiB\n",
                  (unsigned long long)p.chunk_tokens,
                  (unsigned long long)mib(p.tier3_bytes));
  } else {
    std::snprintf(line, sizeof line, "[mem-plan] tier3 prefill chunk n/a\n");
  }
  out += line;
  if (p.pool_slots != 0 || p.tier4_bytes != 0) {
    std::snprintf(line, sizeof line,
                  "[mem-plan] tier4 experts %llu MiB = %llu slots in %llu-slot "
                  "blocks (floor %llu, resident %s)%s\n",
                  (unsigned long long)mib(p.tier4_bytes),
                  (unsigned long long)p.pool_slots,
                  (unsigned long long)kExpertPoolBlockSlots,
                  (unsigned long long)p.pool_floor_slots,
                  p.resident ? "yes" : "no", p.fits ? "" : " [OVER BUDGET]");
  } else {
    std::snprintf(line, sizeof line, "[mem-plan] tier4 experts n/a%s\n",
                  p.fits ? "" : " [OVER BUDGET]");
  }
  out += line;
  return out;
}

LlmMemoryPlan plan_llm_memory(const LlmMemoryInputs& in) {
  LlmMemoryPlan p;
  p.total_bytes = in.free_bytes + in.held_bytes;

  // Tier 1: the non-expert weights and the fixed margin. They are not
  // negotiable; a shortfall here is reported, not redistributed.
  p.tier1_bytes = in.non_expert_bytes + kMemorySafetyMargin;
  uint64_t remain = p.total_bytes;
  if (remain >= p.tier1_bytes) {
    remain -= p.tier1_bytes;
  } else {
    remain = 0;
    p.fits = false;
  }

  // Tier 2: the KV set and the verify runtime. Both are reserved whether or
  // not speculation will run, so spec-off and spec-auto size the rest alike.
  p.tier2_bytes = in.kv_bytes + in.verify_bytes;
  if (remain >= p.tier2_bytes) {
    remain -= p.tier2_bytes;
  } else {
    remain = 0;
    p.fits = false;
  }

  // Headroom above tiers 1-2 for the lazily uploaded lm_head and for the
  // prefill workspace estimate's error. It is reserved before tier 3 picks a
  // chunk, so a full expert pool cannot crowd the head out on a long-context
  // session.
  p.headroom_bytes = prefill_headroom_bytes(in.lm_head_bytes);
  uint64_t usable = remain;
  if (usable >= p.headroom_bytes) {
    usable -= p.headroom_bytes;
  } else {
    usable = 0;
    p.fits = false;
  }

  // Tier 3: the largest chunk whose workspace fits what tiers 1-2 and the
  // headroom left. One block of experts is held back from it, because tier
  // 4's floor is a correctness bound (a block's selected experts must all be
  // resident at once) and an infeasible floor is an error, not a smaller pool.
  // A zero ceiling means "no chunk tier yet": pool creation runs before any
  // session, so the whole remainder below the floor is the pool's.
  if (!in.has_experts) {
    p.chunk_tokens = choose_prefill_chunk(usable, in.hidden, in.ffn,
                                          in.chunk_pref);
    p.tier3_bytes = prefill_chunk_bytes(p.chunk_tokens, in.hidden, in.ffn);
    p.tier4_bytes = 0;
    p.pool_slots = 0;
    p.pool_floor_slots = 0;
    if (p.chunk_tokens == 0 && in.chunk_pref != 0) p.fits = false;
  } else {
    p.pool_floor_slots = in.max_experts_per_block;
    const uint64_t floor_bytes = in.slot_bytes * in.max_experts_per_block;
    const uint64_t chunk_space = usable > floor_bytes ? usable - floor_bytes : 0;
    p.chunk_tokens =
        choose_prefill_chunk(chunk_space, in.hidden, in.ffn, in.chunk_pref);
    p.tier3_bytes = prefill_chunk_bytes(p.chunk_tokens, in.hidden, in.ffn);
    if (in.chunk_pref != 0 && p.chunk_tokens == 0) p.fits = false;

    // Tier 4: what the first three tiers and the headroom left, at least the
    // block floor. The floor comes out of the margin on a card too small to
    // hold both, exactly as the pool's creation-time rule always did.
    uint64_t pool = usable > p.tier3_bytes ? usable - p.tier3_bytes : 0;
    if (in.slot_bytes == 0) {
      pool = 0;
    } else {
      pool = std::max(pool, floor_bytes);
    }
    p.tier4_bytes = pool;
    // The pool grows and shrinks in whole 64-slot blocks, so its size is a
    // block multiple; the remainder stays in the margin.
    p.pool_slots =
        in.slot_bytes
            ? (pool / in.slot_bytes) / kExpertPoolBlockSlots *
                  kExpertPoolBlockSlots
            : 0;
    const uint64_t expert_bytes = in.slot_bytes * in.total_expert_keys;
    p.resident = expert_bytes != 0 &&
                 pool >= expert_bytes + expert_bytes / 20;
    if (p.resident) {
      p.tier4_bytes = std::max(pool, expert_bytes);
      p.pool_slots = std::max(p.pool_slots, in.total_expert_keys);
    }
  }
  // A plan that allocates more than the card holds is infeasible even when
  // the arithmetic above somehow left room: the caller logs the shortfall.
  const uint64_t planned_pool =
      p.pool_slots * in.slot_bytes;
  if (p.tier1_bytes + p.tier2_bytes + p.headroom_bytes +
          p.tier3_bytes + planned_pool > p.total_bytes)
    p.fits = false;

  p.text = format_memory_plan(p);
  return p;
}

TrainMemoryPlan plan_train_memory(bool free_known, uint64_t free_bytes,
                                  bool override_known, uint64_t override_bytes,
                                  uint64_t weights_bytes,
                                  uint64_t persistent_bytes,
                                  uint64_t boundaries_bytes,
                                  uint64_t per_block_bytes, uint32_t n_layers) {
  TrainMemoryPlan p;
  // The round-30 driver mixed exact integers with the inexact 0.95 budget and
  // floored the quotient. Reproduce that order exactly: the decisions, and
  // therefore the recomputation pattern and R1'/R2', must not move.
  double budget = 0.0;
  if (override_known) {
    budget = static_cast<double>(override_bytes);
  } else if (free_known) {
    budget = static_cast<double>(free_bytes) * 0.95;
  } else {
    p.all = true;
    return p;  // no figure: every block recomputed
  }
  p.budget_known = true;
  p.budget_bytes = static_cast<uint64_t>(budget);
  const double avail = budget - static_cast<double>(weights_bytes) -
                       static_cast<double>(persistent_bytes) -
                       static_cast<double>(boundaries_bytes);
  const double x = std::max(0.0, avail);
  const double q = std::floor(x / static_cast<double>(per_block_bytes));
  const double k = std::max(0.0, std::min<double>(n_layers, q - 1.0));
  p.keep_blocks = static_cast<uint64_t>(k);
  return p;
}


StageLifecycle::StageLifecycle() = default;

namespace {
size_t stage_index(StageId id) {
  const size_t i = static_cast<size_t>(id);
  return i < kStageCount ? i : kStageCount;
}
} // namespace

void StageLifecycle::declare(StageId id, const char* name) {
  const size_t i = stage_index(id);
  if (i < kStageCount) slots_[i].name = name != nullptr ? name : "";
}

void StageLifecycle::set_release(StageId id, StageHook fn) {
  const size_t i = stage_index(id);
  if (i < kStageCount) release_[i] = std::move(fn);
}

void StageLifecycle::set_workspace_release(StageId id, StageHook fn) {
  const size_t i = stage_index(id);
  if (i < kStageCount) workspace_release_[i] = std::move(fn);
}

bool StageLifecycle::release(StageId id) {
  const size_t i = stage_index(id);
  if (i >= kStageCount) return false;
  const bool hooked = static_cast<bool>(release_[i]);
  if (hooked) release_[i]();
  mark_released(id);
  return hooked;
}

bool StageLifecycle::release_workspace(StageId id) {
  const size_t i = stage_index(id);
  if (i >= kStageCount || !workspace_release_[i]) return false;
  workspace_release_[i]();
  return true;
}

void StageLifecycle::mark_resident(StageId id, uint64_t bytes) {
  const size_t i = stage_index(id);
  if (i >= kStageCount) return;
  slots_[i].resident = true;
  slots_[i].bytes = bytes;
}

void StageLifecycle::mark_released(StageId id) {
  const size_t i = stage_index(id);
  if (i >= kStageCount) return;
  slots_[i].resident = false;
  slots_[i].bytes = 0;
}

bool StageLifecycle::is_resident(StageId id) const {
  const size_t i = stage_index(id);
  return i < kStageCount && slots_[i].resident;
}

uint64_t StageLifecycle::resident_bytes(StageId id) const {
  const size_t i = stage_index(id);
  return i < kStageCount ? slots_[i].bytes : 0;
}

uint64_t StageLifecycle::total_resident_bytes() const {
  uint64_t total = 0;
  for (const StageSlot& slot : slots_)
    if (slot.resident) total += slot.bytes;
  return total;
}

const char* StageLifecycle::name(StageId id) const {
  const size_t i = stage_index(id);
  return i < kStageCount && slots_[i].name != nullptr ? slots_[i].name : "";
}

StageAcquirePlan StageLifecycle::plan_acquire(StageId id, uint64_t need_bytes,
                                              uint64_t free_bytes,
                                              uint64_t margin_bytes) const {
  const size_t self = stage_index(id);
  StageAcquirePlan plan;
  plan.need_bytes = need_bytes;
  plan.free_bytes = free_bytes;
  plan.margin_bytes = margin_bytes;
  plan.already_resident = self < kStageCount && slots_[self].resident;
  const uint64_t target = need_bytes + margin_bytes;
  uint64_t available = free_bytes;
  for (size_t k = kStageCount; k > 0; --k) {
    const size_t i = k - 1;
    if (i == self || !slots_[i].resident || slots_[i].bytes == 0) continue;
    if (available >= target) break;
    plan.evict.push_back(static_cast<StageId>(i));
    plan.reclaimed_bytes += slots_[i].bytes;
    available += slots_[i].bytes;
  }
  plan.fits = available >= target;
  return plan;
}

StageAcquirePlan StageLifecycle::plan_prefetch(StageId next,
                                               uint64_t need_bytes,
                                               uint64_t free_bytes,
                                               uint64_t margin_bytes,
                                               StageId keep) const {
  const size_t self = stage_index(next);
  const size_t kept = stage_index(keep);
  StageAcquirePlan plan;
  plan.need_bytes = need_bytes;
  plan.free_bytes = free_bytes;
  plan.margin_bytes = margin_bytes;
  plan.already_resident = self < kStageCount && slots_[self].resident;
  const uint64_t target = need_bytes + margin_bytes;
  uint64_t available = free_bytes;
  for (size_t k = kStageCount; k > 0; --k) {
    const size_t i = k - 1;
    if (i == self || i == kept || !slots_[i].resident || slots_[i].bytes == 0) continue;
    if (available >= target) break;
    plan.evict.push_back(static_cast<StageId>(i));
    plan.reclaimed_bytes += slots_[i].bytes;
    available += slots_[i].bytes;
  }
  plan.fits = available >= target;
  return plan;
}

std::string StageLifecycle::format() const {
  std::string out;
  char line[256];
  for (size_t i = 0; i < kStageCount; ++i) {
    const StageSlot& slot = slots_[i];
    if (slot.name == nullptr || slot.name[0] == '\0') continue;
    std::snprintf(line, sizeof line,
                  "[stage-budget] %s %s resident_bytes=%llu (%.1f MiB)\n",
                  slot.name, slot.resident ? "resident" : "released",
                  (unsigned long long)slot.bytes,
                  static_cast<double>(slot.bytes) / (1024.0 * 1024.0));
    out += line;
  }
  std::snprintf(line, sizeof line,
                "[stage-budget] total resident_bytes=%llu (%.1f MiB)\n",
                (unsigned long long)total_resident_bytes(),
                static_cast<double>(total_resident_bytes()) /
                    (1024.0 * 1024.0));
  out += line;
  return out;
}

} // namespace sonicboom::planner
