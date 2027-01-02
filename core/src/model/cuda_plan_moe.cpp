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


#include "cuda_plan_internal.h"

#ifdef SONICBOOM_USE_CUDA
#include <sonicboom/nn/cuda_moe.h>
#endif

namespace sonicboom::model {


// SONICBOOM_PREFILL_CHUNK_MOE raises the device prefill segment for a model
// with routed experts: the segment bounds the prefill graph's token buffer and
// sets how many prompt tokens one batched segment carries, so it is the lever
// for the MoE prefill measurements. Unset (or a dense model) keeps the default.
// A windowed model keeps its ring size: a segment that wraps the ring is a
// correctness boundary, not a tuning choice. A malformed value is reported and
// ignored rather than silently changing the run.
static uint64_t moe_prefill_chunk_override() {
  const char* env = std::getenv("SONICBOOM_PREFILL_CHUNK_MOE");
  if (!env || !*env) return 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(env, &end, 10);
  if (end == env || *end != '\0' || v == 0) {
    std::fprintf(stderr,
                 "[prefill-cuda] ignoring SONICBOOM_PREFILL_CHUNK_MOE=%s "
                 "(not a positive count)\n",
                 env);
    return 0;
  }
  return uint64_t(v);
}


// The prefill segment size, shared by kv_cache_spec (which sizes the device
// prefill token buffer) and the segment loop that executes it.
uint64_t prefill_chunk_for(const Gemma4Config& cfg) {
  uint64_t chunk = kDefaultPrefillChunk;
  if (cfg.sliding_window > 0) {
    chunk = cfg.sliding_window;
  } else if (cfg.n_expert > 0) {
    const uint64_t o = moe_prefill_chunk_override();
    if (o) chunk = o;
  }
  const planner::KvGcConfig gc = planner::kv_gc_config_from_env();
  if (gc.enabled) chunk = planner::kv_gc_prefill_chunk_limit(gc, chunk);
  return chunk;
}


// The segment a session actually runs: an explicit SONICBOOM_PREFILL_CHUNK_MOE
// still wins (it is the manual lever), then the size the memory-budget planner
// chose when the set was allocated, then the configuration default.
uint64_t prefill_chunk_for_session(const Gemma4Config& cfg,
                                   const planner::KvCacheSession* session) {
  uint64_t chunk = kDefaultPrefillChunk;
  if (cfg.sliding_window > 0) {
    chunk = cfg.sliding_window;
  } else if (cfg.n_expert > 0) {
    const uint64_t o = moe_prefill_chunk_override();
    if (o) chunk = o;
  } else if (session && session->prefill_chunk != 0) {
    chunk = session->prefill_chunk;
  }
  // A session's explicit gkvgc config (C ABI / CLI) wins over the environment
  // for its own segments; a session that never overrides stays on the env path.
  const planner::KvGcConfig gc =
      (session && session->kv_gc_cfg_explicit) ? session->kv_gc_cfg
                                               : planner::kv_gc_config_from_env();
  if (gc.enabled) chunk = planner::kv_gc_prefill_chunk_limit(gc, chunk);
  return chunk;
}


// Storage pruning: the bytes a KV set of `capacity` positions allocates, with
// the storage dtype the numerics profile selects. Windowed layers are rings
// and do not grow with the capacity, so only the global layers' share changes
// with it. CPU arithmetic, so it lives outside the CUDA-only section.
static uint64_t kv_set_bytes(const planner::KvCacheSpec& spec,
                             uint64_t capacity) {
  const KvStorage storage = numerics_kv_storage();
  const planner::KvDtype dtype =
      storage == KvStorage::F32   ? planner::KvDtype::F32
      : storage == KvStorage::Q8  ? planner::KvDtype::Q8
                                  : planner::KvDtype::F16;
  const planner::KvGcConfig gc = planner::kv_gc_config_from_env();
  const uint64_t global_slots =
      (gc.enabled && capacity > gc.budget) ? gc.budget : capacity;
  uint64_t bytes = 0;
  for (const planner::KvCacheSpec::Layer& l : spec.layers) {
    const uint64_t slots =
        l.window > 0 ? l.window + uint64_t(planner::kMaxVerifyRows)
                     : global_slots;
    bytes += 2 * slots * l.kv_heads * planner::kv_row_bytes(dtype, l.head_dim);
  }
  return bytes;
}


// The device-memory plan as text (round 31, part 1). Every figure comes from
// the model and the planner, so it lives outside the CUDA-only section and the
// C ABI can answer in every build; without a device it answers only when the
// caller supplies a free-VRAM figure.
std::string memory_plan_text(const Gemma4Model& m, uint64_t n_ctx,
                             bool free_bytes_known, uint64_t free_bytes) {
  if (n_ctx == 0) n_ctx = m.config.context_length;
  planner::LlmMemoryInputs in;
  if (free_bytes_known) {
    in.free_bytes = free_bytes;
  } else {
    uint64_t f = 0;
    if (!planner::device::free_bytes(&f)) return std::string();  // no device
    in.free_bytes = f;
  }
  in.non_expert_bytes = planner::non_expert_weight_bytes(m.weights);
  in.lm_head_bytes = planner::lm_head_weight_bytes(m.weights);
  const planner::KvCacheSpec spec = kv_cache_spec(m.config);
  in.kv_bytes = kv_set_bytes(spec, n_ctx);

  // The pool's shape, computed the way ExpertPool::create derives it (a
  // slot is the gate/up/down triple, each stride aligned to the kernels'
  // 256-byte read-ahead), without allocating anything.
  auto align256 = [](uint64_t n) { return (n + 255) / 256 * 256; };
  uint64_t stride_g = 0, stride_u = 0, stride_d = 0, keys = 0;
  uint64_t max_experts = 0;
  for (const model::BlockWeights& b : m.weights.blocks) {
    const size_t n = b.expert_gate.size();
    if (n == 0 || b.expert_up.size() != n || b.expert_down.size() != n) continue;
    bool valid = true;
    for (size_t e = 0; e < n; ++e) {
      if (!b.expert_gate[e].valid() || !b.expert_up[e].valid() ||
          !b.expert_down[e].valid()) {
        valid = false;
        break;
      }
    }
    if (!valid) continue;
    for (size_t e = 0; e < n; ++e) {
      stride_g = std::max(stride_g, align256(b.expert_gate[e].byte_size()));
      stride_u = std::max(stride_u, align256(b.expert_up[e].byte_size()));
      stride_d = std::max(stride_d, align256(b.expert_down[e].byte_size()));
    }
    keys += n;
    max_experts = std::max<uint64_t>(max_experts, n);
  }
  in.slot_bytes = stride_g + stride_u + stride_d;
  in.max_experts_per_block = max_experts;
  in.total_expert_keys = keys;
  in.hidden = m.config.embedding_length;
  in.ffn = std::max<uint64_t>(
      m.config.feed_forward_length,
      uint64_t(m.config.expert_ff) + uint64_t(m.config.shared_expert_ff));
  in.has_experts = keys != 0;
  in.verify_bytes = in.slot_bytes * planner::kExpertPoolBlockSlots;
  if (in.has_experts && m.config.sliding_window == 0) {
    const uint64_t o = moe_prefill_chunk_override();
    in.chunk_pref = o != 0 ? o : planner::kPrefillChunkSizes[0];
  } else {
    in.chunk_pref = 0;  // windowed (ring) or dense: tier 3 does not apply
  }
  const planner::LlmMemoryPlan plan = planner::plan_llm_memory(in);
  char head[128];
  std::snprintf(head, sizeof head,
                "[mem-plan] query n_ctx=%llu free=%llu MiB%s\n",
                (unsigned long long)n_ctx,
                (unsigned long long)(in.free_bytes >> 20),
                free_bytes_known ? " (given)" : " (live)");
  return std::string(head) + plan.text;
}

#ifdef SONICBOOM_USE_CUDA


// §10's entry guards read these two recipe predicates. A recipe has one entry
// per block and never changes after load, so the recipe is rebuilt here rather
// than cached; the call sites are load-time or once per generation call.
bool model_has_routed_experts(const Gemma4Model& m) {
  return has_routed_experts(recipe_for(m));
}


bool model_has_recurrent_state(const Gemma4Model& m) {
  return has_recurrent_state(recipe_for(m));
}


static bool moe_host_decode_env_requested() {
  const char* miss = std::getenv("SONICBOOM_MOE_CPU_MISSES");
  const bool cpu_misses =
      miss && *miss && std::strcmp(miss, "0") != 0 &&
      std::strcmp(miss, "off") != 0;
  const char* cpu = std::getenv("SONICBOOM_EXPERT_CPU");
  const bool expert_cpu =
      cpu && *cpu &&
      (std::strcmp(cpu, "all") == 0 || std::strcmp(cpu, "on") == 0 ||
       std::strcmp(cpu, "auto") == 0);
  return cpu_misses || expert_cpu;
}

bool model_resident_moe_capturable(const Gemma4Model& m) {
  const Recipe r = recipe_for(m);
  if (!has_routed_experts(r)) return true;
  // Host-compute debug paths keep the host-routed executor uncaptured.
  if (moe_host_decode_env_requested()) return false;
  auto pool = planner::expert_pool_for(m.weights);
  if (!pool || !(*pool)->resident() || !(*pool)->resident_lut()) return false;
  for (uint32_t l = 0; l < r.blocks.size(); ++l) {
    const auto* moe = std::get_if<MoeFfn>(&r.blocks[l].ffn);
    if (!moe) continue;
    if (l >= m.weights.blocks.size()) return false;
    std::vector<quant::QuantizedTensor> gates, ups, downs;
    gates.reserve(moe->experts);
    ups.reserve(moe->experts);
    downs.reserve(moe->experts);
    for (uint32_t e = 0; e < moe->experts; ++e) {
      gates.push_back(model::weight_quant(
          m.weights, {model::WeightSlot::ExpertGate, l, e}));
      ups.push_back(model::weight_quant(
          m.weights, {model::WeightSlot::ExpertUp, l, e}));
      downs.push_back(model::weight_quant(
          m.weights, {model::WeightSlot::ExpertDown, l, e}));
    }
    const nn::MoeExpertWeights views{
        std::span<const quant::QuantizedTensor>(gates.data(), gates.size()),
        std::span<const quant::QuantizedTensor>(ups.data(), ups.size()),
        std::span<const quant::QuantizedTensor>(downs.data(), downs.size())};
    if (!nn::cuda::moe_experts_resident_supported(views, 1, moe->used,
                                                  r.width))
      return false;
  }
  return true;
}


// A layer that attends over another layer's cache (KV sharing, Gemma 4's
// shared attention). A layer-major graph runs one block alone and has no
// donor's K/V for its own positions, so such a recipe stays chunk-major.
bool model_has_shared_kv(const Gemma4Model& m) {
  for (const Block& blk : recipe_for(m).blocks)
    if (const auto* at = std::get_if<SelfAttention>(&blk.mixer);
        at && !at->owns_cache)
      return true;
  return false;
}


// Storage pruning: the KV bytes the next turn could add. A request may reach
// depth + 2048 positions while the set holds `capacity` of them, and the pool
// grows only into memory that leaves this much (plus the margin) free. Zero
// when the set is full size (pages off), which is when it never grows.
static uint64_t predicted_kv_growth(const Gemma4Model& m,
                                    const planner::KvCacheSession* session,
                                    uint64_t start_pos) {
  if (!kv_pages_enabled()) return 0;
  const uint64_t depth = (session && !session->filled_tokens.empty())
                             ? uint64_t(session->filled_tokens.size())
                             : start_pos;
  const uint64_t capacity = session ? session->capacity : 0;
  const uint64_t n_ctx =
      (session && session->n_ctx != 0) ? session->n_ctx : depth + 2048;
  const uint64_t want = std::min(n_ctx, depth + 2048);
  if (want <= capacity) return 0;
  const planner::KvCacheSpec spec = kv_cache_spec(m.config);
  const uint64_t full = kv_set_bytes(spec, want);
  const uint64_t have = kv_set_bytes(spec, capacity);
  return full > have ? full - have : 0;
}


// Hot-expert placement (SONICBOOM_EXPERT_PIN_FRAC): one generate call is one
// request, and its start is when the pool re-pins its hottest experts from the
// use counts the routing history left. The same boundary is where storage
// pruning grows the pool, leaving the next turn's predicted KV growth free. A
// no-op for a dense recipe or before the pool exists; never a scheduling input
// beyond which slot a copy lands in.
void rebalance_pool_at_request(const Gemma4Model& m,
                                      const planner::KvCacheSession* session,
                                      uint64_t start_pos) {
  if (model_has_routed_experts(m))
    planner::rebalance_expert_pool(m.weights,
                                   predicted_kv_growth(m, session, start_pos));
}


// MTP speculative decoding (models with a `mtp` recipe section, e.g. Qwen4):
// the draft block proposes k tokens and the trunk verify step confirms them.
// SONICBOOM_MTP=off disables it, on enables it, and auto (default) enables it
// only for a dense model or a MoE model whose expert pool keeps at least
// kMtpAutoMinExpertResidency of the routed experts resident. A spill-heavy
// pool turns auto off because multi-row verifies disperse the routing and the
// extra PCIe traffic outweighs the drafts. SONICBOOM_MTP_DRAFTS selects k.
using MtpMode = planner::expert_pool_policy::MtpGateMode;


static MtpMode mtp_env_mode() {
  static const MtpMode mode = [] {
    const char* e = std::getenv("SONICBOOM_MTP");
    if (!e || !*e) return MtpMode::Auto;
    if (std::string_view(e) == "off") return MtpMode::Off;
    if (std::string_view(e) == "on") return MtpMode::On;
    if (std::string_view(e) == "auto") return MtpMode::Auto;
    std::cerr << "[mtp] unknown SONICBOOM_MTP='" << e
              << "' (expected off|on|auto); using off\n";
    return MtpMode::Off;
  }();
  return mode;
}


uint32_t mtp_draft_count() {
  static const uint32_t v = [] {
    const char* e = std::getenv("SONICBOOM_MTP_DRAFTS");
    if (!e || !*e) return 2u;
    char* end = nullptr;
    const unsigned long n = std::strtoul(e, &end, 10);
    if (end == e || *end != '\0' || n < 1 || n > 3) {
      std::cerr << "[mtp] ignoring SONICBOOM_MTP_DRAFTS='" << e
                << "' (expected 1..3)\n";
      return 2u;
    }
    return uint32_t(n);
  }();
  return v;
}


bool mtp_diag_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_MTP_DIAG");
    return e && *e && std::string_view(e) != "0";
  }();
  return v;
}


bool model_has_mtp(const Gemma4Model& m) {
  return recipe_for(m).mtp.has_value();
}


bool mtp_enabled(const Gemma4Model& m) {
  namespace gate = planner::expert_pool_policy;
  const MtpMode mode = mtp_env_mode();
  if (!model_has_mtp(m)) return false;
  if (mode == MtpMode::Off || mode == MtpMode::On)
    return gate::mtp_gate_enabled(mode, /*has_tower=*/true,
                                  /*has_routed_experts=*/false, 0, 0);
  if (!model_has_routed_experts(m))
    return gate::mtp_gate_enabled(mode, /*has_tower=*/true,
                                  /*has_routed_experts=*/false, 0, 0);
  // MoE + auto: read the live pool's slot ceiling. Without a pool yet the
  // residency is unknown, which keeps auto off (conservative).
  const planner::ExpertPool* pool = planner::expert_pool_if_exists(m.weights);
  const uint64_t max_slots = pool ? pool->max_slots() : 0;
  const uint64_t total_keys = pool ? pool->total_keys() : 0;
  const bool ok =
      pool != nullptr &&
      gate::mtp_gate_enabled(mode, /*has_tower=*/true,
                             /*has_routed_experts=*/true, max_slots,
                             total_keys);
  if (!ok) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
      if (pool) {
        std::cerr << "[mtp] auto disabled: expert residency " << max_slots
                  << "/" << total_keys << " < "
                  << gate::kMtpAutoMinExpertResidencyPercent << "%\n";
      } else {
        std::cerr << "[mtp] auto disabled: expert pool not created\n";
      }
    }
  }
  return ok;
}


// 2g: the verify's first layer, prefetched from the drafts
// (SONICBOOM_CLO_DRAFT_PREFETCH, default off; needs the pool's prefetch
// pipeline, which expert_pool.cpp creates for either this knob or
// SONICBOOM_MOE_PREFETCH). As soon as a proposal exists, the draft rows are
// routed for block 0 on the host and the pool uploads those experts on its
// prefetch pipeline, so the verify's own fetch finds them resident. The route
// reads the draft token's embedding through block 0's ffn_norm: the verify
// computes block 0's router from the post-mixer activation, which does not
// exist yet, so the prediction is advisory. It only fills pool slots ahead of
// the selection — which slot holds which key never changes a result (the pool
// identity check covers residency), and a fetched expert the verify does not
// select simply stays resident.
static bool draft_prefetch_on() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_CLO_DRAFT_PREFETCH");
    return e && *e && std::strcmp(e, "0") != 0 &&
           std::strcmp(e, "off") != 0;
  }();
  return v;
}



struct DraftPrefetch {
  bool bound = false;      // geometry resolved for this model
  bool usable = false;     // pool and prefetch pipeline present
  uint32_t experts = 0;
  uint32_t used = 0;
  float scale = 1.0f;
  float embd_scale = 1.0f;
  std::span<const float> norm_w;
  const quant::QuantizedTensor* router_q = nullptr;
  std::span<const float> router_f32;
  std::vector<float> x;
  std::vector<float> row;
  std::vector<int64_t> ids;
  std::vector<float> wts;
  // Distinct ids handed to one prefetch() call. The pipeline holds 64 MiB of
  // staging by default; a k = 16 verify's union can exceed it, and a partial
  // copy only loses the advisory slots, but there is no point requesting more
  // than a deterministic prefix of a set that would not fit anyway.
  static constexpr size_t kMaxIds = 32;
};



void draft_prefetch_layer0(const Gemma4Model& m,
                                  std::span<const uint64_t> drafts) {
  if (drafts.empty() || !draft_prefetch_on()) return;
  static DraftPrefetch st;
  static const model::Gemma4Weights* bound = nullptr;
  if (!st.bound || bound != &m.weights) {
    st = DraftPrefetch{};
    bound = &m.weights;
    st.bound = true;
    const Recipe recipe = recipe_for(m);
    auto pool = planner::expert_pool_for(m.weights);
    // The first block only, and only when it is a mixture-of-experts block
    // (an architecture whose MoE starts later has no layer-0 fetch to lead).
    if (!pool || !(*pool)->prefetch_enabled() || recipe.blocks.empty() ||
        !std::holds_alternative<MoeFfn>(recipe.blocks[0].ffn))
      return;
    const MoeFfn& ffn = std::get<MoeFfn>(recipe.blocks[0].ffn);
    if (ffn.experts == 0 || ffn.used == 0 || ffn.used > ffn.experts)
      return;
    if (m.weights.blocks.empty() || !m.weights.token_embd.valid()) return;
    const auto norm_w =
        model::weight_f32(m.weights, {model::WeightSlot::FfnNorm, 0, 0});
    if (norm_w.size() != recipe.width) return;
    const quant::QuantizedTensor& router_q =
        model::weight_quant(m.weights, {ffn.router.weight, 0, 0});
    const auto router_f32 =
        model::weight_f32(m.weights, {ffn.router.weight, 0, 0});
    if (!router_q.valid() && router_f32.empty()) return;
    st.experts = ffn.experts;
    st.used = ffn.used;
    st.scale = float(ffn.weight_scale);
    st.embd_scale = recipe.scale_embedding
                        ? std::sqrt(float(recipe.width))
                        : 1.0f;
    st.norm_w = norm_w;
    st.router_q = router_q.valid() ? &router_q : nullptr;
    st.router_f32 = router_f32;
    st.x.resize(recipe.width);
    st.row.resize(recipe.width);
    st.ids.resize(ffn.used);
    st.wts.resize(ffn.used);
    st.usable = true;
  }
  if (!st.usable) return;
  auto pool = planner::expert_pool_for(m.weights);
  if (!pool) return;
  std::vector<int64_t> distinct;
  distinct.reserve(drafts.size() * st.used);
  for (uint64_t draft : drafts) {
    if (!nn::embedding_f32(m.weights.token_embd, draft, st.row)) continue;
    for (float& v : st.row) v *= st.embd_scale;
    if (!nn::rms_norm(st.row, st.norm_w, m.config.rms_epsilon, st.x)) continue;
    if (!nn::moe_route(st.x, st.router_q, st.router_f32, st.experts, st.used,
                       st.scale, st.ids, st.wts))
      continue;
    for (int64_t id : st.ids)
      if (std::find(distinct.begin(), distinct.end(), id) == distinct.end())
        distinct.push_back(id);
  }
  if (distinct.empty()) return;
  if (distinct.size() > DraftPrefetch::kMaxIds)
    distinct.resize(DraftPrefetch::kMaxIds);
  if (auto r = (*pool)->prefetch(0, distinct); !r)
    std::fprintf(stderr, "draft prefetch: %s\n", r.error().c_str());
}


bool kv_session_allocate(const Gemma4Model& m, planner::KvCacheSession& session,
                         uint64_t n_ctx) {
  return kv_session_allocate_capacity(m, session, n_ctx, 0, false);
}


bool kv_session_allocate_capacity(const Gemma4Model& m,
                                  planner::KvCacheSession& session,
                                  uint64_t n_ctx, uint64_t capacity,
                                  bool copy_prefix) {
  // Everything this call acquires is the session's cache and its scratch; the
  // ledger names it so a report can separate KV from the step workspaces.
  planner::device::PurposeScope purpose("kv");
  if (!ensure_device_ready(m)) return false;
  if (m.weights.blocks.empty() || n_ctx == 0) return false;
  if (capacity == 0 || capacity > n_ctx) capacity = n_ctx;
  // gkvgc bounds the global KV cache to its fixed budget (allocate_cache_set
  // caps n_slots), so storage paging must not shrink the set below it: the
  // session's capacity is the full logical context. A session's explicit
  // gkvgc config (C ABI / CLI) wins over the environment for its own set.
  const planner::KvGcConfig gc_alloc =
      session.kv_gc_cfg_explicit ? session.kv_gc_cfg
                                 : planner::kv_gc_config_from_env();
  if (gc_alloc.enabled) capacity = n_ctx;
  // Allocate first, assign only on success: a failure must not leave the
  // session with a cleared cache (or a new id pointing at nothing).
  // The set's geometry (slots per position) does not depend on the prefill
  // segment, so the default spec prices the set before tier 3 picks a segment.
  const planner::KvCacheSpec base_spec = kv_cache_spec(m.config);
  const uint64_t kv_want = kv_set_bytes(base_spec, capacity);
  // The session's current set stays live until the new one is allocated
  // (allocate first, assign on success), so only the growth over it is short.
  // A fresh session asks for the whole set.
  const uint64_t kv_held =
      session.caches ? kv_set_bytes(base_spec, session.capacity) : 0;
  const uint64_t kv_growth = kv_want > kv_held ? kv_want - kv_held : 0;
  uint64_t chunk = prefill_chunk_for_session(m.config, &session);

  // Memory-budget plan (round 31, part 1). Tiers 1-2 are the resident
  // non-expert weights and the set about to be allocated; tier 3 chooses the
  // largest prefill segment (4096 down to 512) whose workspace the rest can
  // hold; tier 4 is the expert pool, which yields whole 64-slot blocks now so
  // both fit. The math is advisory to the result — only where bytes live moves.
  if (model_has_routed_experts(m) && m.config.sliding_window == 0) {
    // Resolve the pool before sampling free memory: expert_pool_for() creates
    // the pool lazily, and its allocation must be inside held_bytes, not
    // counted a second time as free memory it no longer holds.
    uint64_t pool_held = 0;
    uint64_t slot_bytes = 0;
    uint64_t max_experts = 0;
    uint64_t total_keys = 0;
    if (auto pool = planner::expert_pool_for(m.weights); pool && *pool) {
      pool_held = (*pool)->allocated_bytes();
      slot_bytes = (*pool)->total_slot_bytes();
      max_experts = (*pool)->max_experts_per_block();
      total_keys = (*pool)->total_keys();
    }
    uint64_t free_now = 0;
    if (planner::device::free_bytes(&free_now)) {
      const uint64_t hidden = m.config.embedding_length;
      const uint64_t ffn = std::max<uint64_t>(
          m.config.feed_forward_length,
          uint64_t(m.config.expert_ff) + uint64_t(m.config.shared_expert_ff));
      const uint64_t manual = moe_prefill_chunk_override();
      const uint64_t non_expert = planner::non_expert_weight_bytes(m.weights);
      // Weights already uploaded are no longer part of free memory, so only
      // the still-pending share has to be reserved from it here.
      const uint64_t resident_non_expert =
          std::min(non_expert, planner::device::live_external_weights());
      const uint64_t upload_pending = non_expert - resident_non_expert;
      const uint64_t verify_bytes =
          slot_bytes * planner::kExpertPoolBlockSlots;
      // Headroom for the lazily uploaded lm_head and the prefill workspace
      // estimate's error; the same reserve the planner takes above its tiers
      // so make_room and the plan trim the pool to the same figure.
      const uint64_t headroom =
          planner::prefill_headroom_bytes(planner::lm_head_weight_bytes(m.weights));
      // make_room() must leave room for everything tiers 1-3 reserve out of
      // the budget, not only the KV growth and segment workspace: the
      // non-expert weights are uploaded lazily after this point, and the
      // margin and verify runtime stay reserved. Otherwise a large initial
      // pool passes the allocation check and is over-committed later.
      const uint64_t yield_need = upload_pending +
                                  planner::kMemorySafetyMargin + kv_growth +
                                  verify_bytes;
      if (manual != 0) {
        chunk = manual;
        const uint64_t chunk_bytes =
            planner::prefill_chunk_bytes(chunk, hidden, ffn);
        std::fprintf(stderr,
                     "[mem-plan] session n_ctx=%llu chunk=%llu (manual), "
                     "kv %llu MiB + workspace %llu MiB\n",
                     (unsigned long long)n_ctx, (unsigned long long)chunk,
                     (unsigned long long)(kv_want >> 20),
                     (unsigned long long)(chunk_bytes >> 20));
        planner::expert_pool_make_room(m.weights,
                                       yield_need + headroom + chunk_bytes);
      } else {
        planner::LlmMemoryInputs in;
        in.free_bytes = free_now;
        // The live allocations free_now excludes but the plan may redistribute
        // (the pool's slot arrays) or is about to re-reserve (the session's
        // current KV set, which the new one replaces). The non-expert weights
        // are not counted: they are uploaded lazily, so free_now has not paid
        // for them yet and tier 1 reserves their space from it.
        in.held_bytes = pool_held + kv_held;
        in.non_expert_bytes = non_expert;
        in.lm_head_bytes = planner::lm_head_weight_bytes(m.weights);
        in.kv_bytes = kv_want;
        in.verify_bytes = slot_bytes * planner::kExpertPoolBlockSlots;
        in.hidden = hidden;
        in.ffn = ffn;
        in.chunk_pref = planner::kPrefillChunkSizes[0];
        in.has_experts = slot_bytes != 0;
        in.slot_bytes = slot_bytes;
        in.max_experts_per_block = max_experts;
        in.total_expert_keys = total_keys;
        const planner::LlmMemoryPlan plan = planner::plan_llm_memory(in);
        std::fputs(plan.text.c_str(), stderr);
        // A session keeps the segment grid it was allocated with: the segment
        // boundaries, and the state checkpoints saved on them, are relative to
        // it, so re-choosing the chunk at a later boundary would re-segment
        // the next request (and change its bits). Only a fresh allocation
        // takes the plan's choice; a boundary re-plans the pool, which is a
        // placement budget only.
        if (session.prefill_chunk == 0)
          chunk = plan.chunk_tokens != 0
                      ? plan.chunk_tokens
                      : planner::kPrefillChunkSizes[3];
        std::fprintf(stderr,
                     "[mem-plan] session n_ctx=%llu capacity=%llu chunk=%llu "
                     "%s\n",
                     (unsigned long long)n_ctx,
                     (unsigned long long)capacity, (unsigned long long)chunk,
                     plan.fits ? "" : "(tight)");
        const uint64_t chunk_bytes =
            planner::prefill_chunk_bytes(chunk, hidden, ffn);
        planner::expert_pool_make_room(m.weights,
                                       yield_need + headroom + chunk_bytes);
      }
    }
  }
  if (gc_alloc.enabled)
    chunk = planner::kv_gc_prefill_chunk_limit(gc_alloc, chunk);
  const planner::KvCacheSpec spec = kv_cache_spec(m.config, chunk);
  auto caches = planner::SonicCudaBackend::allocate_cache_set(
      spec, n_ctx, capacity,
      session.kv_gc_cfg_explicit ? &gc_alloc : nullptr);
  if (!caches) return false;
  // Growing a pruned set at a request boundary carries the rows it already
  // holds into the new one. Slot j is j for a global layer and a windowed
  // layer keeps its whole ring, so the positions below the old capacity land
  // on the very slots a full set would have used; copying them (and keeping
  // the token history that describes them) lets the request reuse its prefix
  // instead of re-prefilling the prompt. Only positions with a recorded token
  // are copied: anything past `filled_tokens` is not part of the reuse match.
  // The copy is done and waited for here, so the old set can be dropped by the
  // caller's later assignment; on failure the new set is discarded and the
  // session keeps the old one untouched.
  if (copy_prefix && session.caches) {
    const std::vector<planner::KvCacheDev>& old = *session.caches;
    const uint64_t used = session.filled_tokens.size();
    for (uint32_t l = 0; l < spec.n_layers; ++l) {
      const planner::KvCacheDev& os = old[l];
      const planner::KvCacheDev& ns = (*caches)[l];
      const uint64_t slots = spec.layers[l].window > 0
                                 ? os.n_slots
                                 : std::min({used, os.n_slots, ns.n_slots});
      if (slots == 0) continue;
      const uint64_t bytes = os.bytes / os.n_slots * slots;
      if (!planner::device::device_copy_wait(os.k_buf.id, ns.k_buf.id, bytes) ||
          !planner::device::device_copy_wait(os.v_buf.id, ns.v_buf.id, bytes))
        return false;
    }
  }
  session.caches = std::move(caches);
  session.cache_id = planner::next_kv_cache_id();
  session.n_ctx = n_ctx;
  // The segment the plan sized this set for (a windowed model keeps its ring).
  session.prefill_chunk = m.config.sliding_window == 0 ? chunk : 0;
  // What the set can actually address: the smallest global layer's slot count.
  // A model whose layers are all windowed has no positional bound of its own.
  // Under gkvgc global slots are budget-capped while logical positions run to
  // n_ctx, so the capacity stays n_ctx (physical bound lives in GC).
  uint64_t reach = n_ctx;
  if (!gc_alloc.enabled) {
    for (const planner::KvCacheSpec::Layer& l : spec.layers)
      if (l.window == 0) reach = std::min(reach, capacity);
  }
  session.capacity = reach;
  if (!copy_prefix) session.filled_tokens.clear();
  // Reserve the split-KV merge scratch for this session's reachable extent,
  // before any graph is captured: the model-load reserve covers the default
  // extent, and a larger session grows the workspace here rather than every
  // model paying the largest extent up front.
  {
    const bool kv_f16 = numerics_kv_storage() == KvStorage::F16;
    const bool kv_q8 = numerics_kv_storage() == KvStorage::Q8;
    std::vector<std::array<uint64_t, 4>> seen;
    for (uint32_t l = 0; l < m.config.block_count; ++l) {
      const LayerConfig& lc = m.config.layer_config(l);
      const int n_q = int(lc.n_heads_q);
      const int n_kv = int(lc.n_heads_kv);
      if (n_kv <= 0 || n_q <= 0) continue;
      const std::array<uint64_t, 4> cls{uint64_t(lc.head_dim),
                                        uint64_t(n_q / n_kv), uint64_t(n_q),
                                        lc.sliding_window != 0 ? 1u : 0u};
      if (std::find(seen.begin(), seen.end(), cls) != seen.end()) continue;
      seen.push_back(cls);
      nn::cuda::attn_fdec_reserve_extent(int(lc.head_dim), n_q / n_kv, n_q,
                                         n_kv, lc.sliding_window, n_ctx,
                                         kv_f16, kv_q8);
    }
  }
  // Release the runtimes bound to this set when the set's last owner goes,
  // even if the caller never calls release_session_runtimes (see
  // SessionRuntimeOwner). Assigned after `caches`, so it is destroyed first.
  session.runtime_owner =
      std::make_shared<SessionRuntimeOwner>(m, session.cache_id);
  device_ledger_report("session-create");
  return true;
}


// ---------------------------------------------------------------------------
// MTP speculative decoding (Qwen4 blk.40): the tower drafts k tokens, the
// trunk's verify step confirms the longest matching prefix, and the tower's
// hidden batch catches its KV/QSA state up to the accepted rows.
// ---------------------------------------------------------------------------

// Whether the model's MTP tower is usable: the recipe carries the tower and its
// block is full attention with a QSA indexer (the tower's own state slot).
bool mtp_cfg_ok(const Gemma4Model& m) {
  if (!model_has_mtp(m) || m.config.n_layer_nextn == 0 ||
      m.config.hc_mult <= 1)
    return false;
  const Recipe& r = recipe_for(m);
  const auto* at = std::get_if<SelfAttention>(&r.mtp->block.mixer);
  return at && at->indexer.has_value();
}


// The tower's state invariants for one trunk position: the session states are
// published, the tower's QSA slot is committed at `mtp_pos` with no tentative
// rows, the set as a whole (slot 0, the trunk's PLE state) is at `trunk_pos`,
// and the hidden buffers hold one hc_dim-wide row per capacity slot.
static bool mtp_session_check(const Gemma4Model& m,
                              const planner::KvCacheSession& session,
                              uint64_t trunk_pos, uint64_t mtp_pos) {
  if (!session.states || !session.mtp_hidden) return false;
  auto* set = static_cast<planner::StateSetDev*>(session.states.get());
  auto* hid = static_cast<planner::MtpHiddenDev*>(session.mtp_hidden.get());
  if (!set->valid() || !hid->valid()) return false;
  const uint64_t slot = std::get<SelfAttention>(recipe_for(m).mtp->block.mixer)
                            .indexer->state;
  if (slot >= set->size() || set->kind(slot) != planner::StateKind::Qsa)
    return false;
  planner::QsaStateDev& qs = set->qsa(slot);
  if (!qs.valid() || qs.pending() != 0 || qs.pos() != mtp_pos) return false;
  if (set->pos() != trunk_pos) return false;
  const uint64_t hc_dim =
      uint64_t(m.config.hc_mult) * m.config.embedding_length;
  return hid->hc_dim() == hc_dim &&
         hid->capacity() >= uint64_t(planner::kMaxVerifyRows);
}


// Fresh session: trunk and tower both at 0, nothing pending.
bool mtp_session_boot_ok(const Gemma4Model& m,
                                const planner::KvCacheSession& session) {
  return mtp_session_check(m, session, 0, 0);
}


// Live invariant after any prompt catch-up or decode iteration: the trunk
// stands at `trunk_pos` with the last hidden row pending, the tower's KV/QSA
// stand one row behind it (`mtp_pos = trunk_pos - 1`).
bool mtp_session_ready(const Gemma4Model& m,
                              const planner::KvCacheSession& session,
                              uint64_t trunk_pos, uint64_t mtp_pos) {
  return trunk_pos > 0 && mtp_pos + 1 == trunk_pos &&
         mtp_session_check(m, session, trunk_pos, mtp_pos);
}

#endif


}  // namespace sonicboom::model
