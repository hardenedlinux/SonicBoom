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

namespace sonicboom::model {

#ifdef SONICBOOM_USE_CUDA
// NVTX step markers are opt-in (see SonicCudaBackend::nvtx_enabled for why):
// they perturb host timing and shift the split-gemv's non-deterministic
// atomicAdd order, so they stay OFF for normal runs and ON only when
// SONICBOOM_NVTX is set (the nsys measurement runs).
bool nvtx_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_NVTX");
    return e && *e && std::string_view(e) != "0";
  }();
  return on;
}
#endif


#ifdef SONICBOOM_USE_CUDA



PlannerEnv planner_env() {
  // The getters first (they record the decisions they resolve), then the
  // fingerprint over the resulting set.
  PlannerEnv env{quant::cuda::q8_1_enabled(), quant::cuda::mmq_enabled(),
                 quant::cuda::mmq_min_n(), compiler::mmq_tc_mode(),
                 compiler::mmq_tc_max_mb(), compiler::async_prefetch_mode(),
                 compiler::vram_threshold_mb(),
                 planner::device_reduce_mode(), numerics_profile(), 0};
  planner::decisions::seed_static_knobs();
  env.decisions = planner::decisions::fingerprint();
  return env;
}




// The style identity a session's runtimes are keyed by (0: off).
uint64_t session_style_id(const planner::KvCacheSession* s) {
  return s ? s->style_digest : 0;
}


// The graph-input bytes of a steering vector, as the executor's `steer` input.
// A steering graph's input list ends with this one; the device backend ignores
// it (it reads its own staged slot), the host backend adds it.
sx::Bytes encode_steer(std::span<const float> v) {
  sx::Bytes b(v.size() * sizeof(float));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}


// A fed decode runtime: the uncaptured decode graph `decode_steps_spine_cuda`
// drives with caller-supplied tokens. Bound to the session cache from
// construction, like every other runtime.
struct FedRuntime {
  std::unique_ptr<DecodeRuntime> rt;
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
};


void log_capture_refusal(const char* where, const Gemma4Model& m,
                                uint64_t n_ctx, uint64_t cache_id);


// SONICBOOM_IR_PROGRAM=0 runs the hand-written decode loop instead of the
// program-driven one (ablation group "ir-program"). Default: the program.
bool ir_program_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_IR_PROGRAM");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
}




// SONICBOOM_KV_PAGES=0 keeps a session's global (non-windowed) KV layers at the
// full n_ctx instead of allocating them in 256-position pages sized to the
// request (storage pruning). Both layouts write every position to the slot a
// full set would use, so the logits are bit-identical; the switch exists for
// the storage ablation.
bool kv_pages_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_KV_PAGES");
    return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
  }();
  return v;
}






// kSpecMaxDrafts (the speculative draft cap) is defined above the policy
// functions, which need it.

static bool spec_enabled() {
  const SpecMode m = spec_mode();
  return m == SpecMode::On || m == SpecMode::Auto ||
         m == SpecMode::Reckless;
}




// One line per process, the first time a guarded recipe is generated from, so
// what the loop gives up for it is visible. A guarded recipe still speculates
// under an explicit mode or under auto; its recurrent state makes each verify
// tentative and resolved by the run, and its routed experts refuse the captured
// single step.
void log_plain_loop(const Gemma4Model& m) {
  static std::atomic<bool> logged{false};
  if (logged.exchange(true, std::memory_order_relaxed)) return;
  std::cerr << "[loop] guarded recipe (model=" << &m << "):";
  if (model_has_routed_experts(m)) {
    const planner::ExpertPool* pool =
        planner::expert_pool_if_exists(m.weights);
    const bool resident_capture =
        pool && pool->resident() && pool->resident_lut() &&
        model_resident_moe_capturable(m);
    if (!resident_capture)
      std::cerr << " no captured steps (routed experts)";
  }
  if (model_has_recurrent_state(m))
    std::cerr << (spec_enabled_for(m) ? " tentative verifies (recurrent state)"
                                      : " no speculation (recurrent state)");
  std::cerr << "\n";
}


// The stop_check node: EOS membership, and the emitted-count bound. The count
// the program carries is the number of tokens emitted before this one, so the
// bound is tested against it.
bool program_stop(const GreedyProgramDesc& p, int64_t token,
                         uint64_t emitted_before) {
  if (p.max_tokens > 0 && emitted_before >= uint64_t(p.max_tokens))
    return true;
  return std::find(p.eos_tokens.begin(), p.eos_tokens.end(), token) !=
         p.eos_tokens.end();
}


// Execute the program's decode loop from `step` (the caller has already emitted
// `step` tokens and `token` is the next input, at `pos`). The step node is one
// StepProgram replay — k chained steps per replay in chunk mode — the sample
// node is the argmax the replay wrote, emit writes the host token, stop_check
// tests the program's stop set and pos_inc advances the position. Returns the
// number of tokens written.
// How many of a step's `n` tokens the caller's emit hook took. A null hook
// takes the whole batch; the clamp keeps a misbehaving hook from committing
// past the step.
size_t emit_take(const EmitHook* on_emit, const int64_t* toks, size_t n) {
  if (!on_emit || n == 0) return n;
  const size_t took = (*on_emit)(toks, n);
  return took < n ? took : n;
}


uint64_t run_program_steps(
    const Gemma4Model& m, uint64_t n_ctx, DecodeRuntime& rt,
    const GreedyProgramDesc& p, uint64_t token, uint64_t pos,
    std::span<int64_t> tokens, uint64_t step,
    std::chrono::steady_clock::time_point* first_out,
    const EmitHook* on_emit) {
  const uint64_t limit = p.max_tokens > 0
                             ? std::min<uint64_t>(uint64_t(p.max_tokens),
                                                  tokens.size())
                             : tokens.size();
  const uint32_t chunk = rt.cuda->decode_chunk();
  // A capture replays only while every resource it recorded still has its
  // recorded identity (KV set, staging buffers, global scratch). Otherwise the
  // same step runs as an executor dispatch: the same graph and kernels, only
  // without the graph launch.
  const uint64_t cache_id = rt.cuda->cache_id();
  const bool replay_ok = rt.prog && rt.cuda->capture_resources_ok(cache_id);
  if (rt.prog && !replay_ok)
    log_capture_refusal("program", m, n_ctx, cache_id);
  if (replay_ok && chunk > 1 && !rt.cuda->kv_gc_enabled()) {
    // One replay per k loop iterations: the step node is executed k times, and
    // sample/emit/stop_check/pos_inc run on each of its k results in order.
    float carry = float(token);
    std::vector<uint64_t> positions(chunk);
    std::vector<float> out(chunk);
    while (step < limit) {
      for (uint32_t j = 0; j < chunk; ++j) positions[j] = pos + j;
      const std::string name = "decode_chunk_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(name.c_str());
      const bool ok = rt.cuda->state_position_ok(pos) &&
                      rt.cuda->stage_chunk(*rt.prog, carry, positions) &&
                      rt.prog->replay() &&
                      rt.cuda->read_chunk_tokens(out.data(), chunk);
      if (ok) rt.cuda->advance_replayed_state(chunk);
      if (nvtx_enabled()) nvtxRangePop();
      if (!ok) {
        std::cerr << "[program] chunk at step " << step << " failed\n";
        break;
      }
      bool stopped = false;
      for (uint32_t j = 0; j < chunk && step < limit; ++j) {
        const int64_t next = int64_t(out[j]);
        if (next < 0) { stopped = true; break; }
        if (emit_take(on_emit, &next, 1) == 0) { stopped = true; break; }
        tokens[step] = next;
        const bool stop = program_stop(p, next, step);
        carry = out[j];
        ++pos;
        ++step;
        if (first_out && step == 1) *first_out = std::chrono::steady_clock::now();
        if (stop) { stopped = true; break; }
      }
      if (stopped) break;
    }
  } else if (replay_ok) {
    for (; step < limit; ++step) {
      // Same NVTX step marker as decode_steps_spine_cuda: opt-in via
      // SONICBOOM_NVTX so nsys can isolate one steady-state decode window.
      const std::string name = "decode_step_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(name.c_str());
      const int64_t next = greedy_step(rt, token, pos, replay_ok, [] {});
      if (nvtx_enabled()) nvtxRangePop();
      if (next < 0) {
        std::cerr << "[program] step " << step << " graph replay failed\n";
        break;
      }
      if (emit_take(on_emit, &next, 1) == 0) break;
      tokens[step] = next;
      const bool stop = program_stop(p, next, step);
      token = static_cast<uint64_t>(next);
      ++pos;
      if (first_out && step == 0) *first_out = std::chrono::steady_clock::now();
      if (stop) { ++step; break; }
    }
  } else {
    // No re-playable graph: the step node is one executor dispatch.
    for (; step < limit; ++step) {
      std::string err;
      const int64_t next =
          greedy_step(rt, token, pos, /*replay_ok=*/false, [] {}, &err);
      if (next < 0) {
        std::cerr << "[program] step " << step << " execute failed: " << err
                  << "\n";
        break;
      }
      if (emit_take(on_emit, &next, 1) == 0) break;
      tokens[step] = next;
      const bool stop = program_stop(p, next, step);
      token = static_cast<uint64_t>(next);
      ++pos;
      if (first_out && step == 0) *first_out = std::chrono::steady_clock::now();
      if (stop) { ++step; break; }
    }
  }
  return step;
}


// B0.2 runtime lifecycle.
//
// Every execution runtime is bound to exactly one KV cache set from
// construction and keyed by that set's identity (KvCacheSession::cache_id):
//
//   decode   (model, n_ctx, cache_id)
//   sampled  (model, n_ctx, cache_id)
//   verify   (model, n_ctx, cache_id), all row counts in one set
//   fed      (model, n_ctx, cache_id)
//
// cache_id 0 is the anonymous key: a non-session caller (tooling, plan records)
// uses one runtime per (model, n_ctx) owning its own cache, exactly as before.
// Ids are monotonic and never reused, so a released set cannot alias a later
// one; every entry also retains the cache's shared_ptr, which keeps the id's
// set alive for as long as a capture bound to it can replay.
//
// Lock order: g_exec_mutex (outer) -> g_registry_mutex (inner). No path waits
// for the execution mutex while holding the registry mutex: a build runs
// outside the registry, and the insert re-checks for a racing builder. The
// execution mutex serializes a complete session operation (prefill, decode,
// sampled/verify/spec step, session free), not one token.
std::mutex g_registry_mutex;


static std::map<DecodeKey, std::unique_ptr<DecodeRuntime>> g_decode_runtimes;

// Grammar sessions' decode runtimes: the same step with the row-gathered lm
// head and the compacted terminal selection, bound to the same session cache
// and keyed identically. Built and captured on the first constrained step.
static std::map<DecodeKey, std::unique_ptr<DecodeRuntime>> g_grammar_runtimes;

static std::map<DecodeKey, std::unique_ptr<FedRuntime>> g_fed_runtimes;


// A captured step was refused because a resource it recorded no longer has its
// recorded identity. The runtime falls back to the uncaptured executor (the same
// graph, the same kernels, only without the graph launch); the reason is
// reported here once per site so a per-token stream cannot spam.
void log_capture_refusal(const char* where, const Gemma4Model& m,
                                uint64_t n_ctx, uint64_t cache_id) {
  static std::atomic<unsigned> logged{0};
  if (logged.fetch_add(1, std::memory_order_relaxed) >= 8) return;
  std::cerr << "[capture] " << where << ": replay refused (model=" << &m
            << " n_ctx=" << n_ctx << " cache_id=" << cache_id
            << "); using the uncaptured executor\n";
}


// Decode and prefill captures are separate features so an ablation can turn
// off either one; SONICBOOM_CUDA_GRAPHS=0 still disables both.
bool cuda_graph_decode_enabled() {
  return runtime::feature_enabled(runtime::Feature::CudaGraphDecode);
}


// Whether a recipe's decode step can be recorded as a CUDA Graph. Routed
// experts require a fully resident pool: the fixed-launch indexed gemv path
// reads the resident LUT on device and never needs the host between the router
// and the experts. Gated DeltaNet recurrence is captured with the state
// position saved and restored around warm-up/capture, then advanced on each
// replay. Extended state (PLE/QSA) and streaming routed experts keep the
// uncaptured executor.
static bool decode_capture_recipe_ok(const Gemma4Model& m) {
  const Recipe& r = recipe_for(m);
  if (has_extended_state(r)) return false;
  if (has_routed_experts(r) && !model_resident_moe_capturable(m)) return false;
  return true;
}






// The number of greedy decode steps one captured graph runs (§10): one. The
// k > 1 chunk switch was never selected by a default or autotune path (1 was
// the fastest in the {1,4,8,16} autotune), so it was removed; the decode step
// is captured one step per graph.
static uint32_t decode_chunk_size() { return 1; }


// A grammar mask that allows at most nn::kGrammarGatherCap ids selects over the
// compacted allowed list with a row-gathered lm head. SONICBOOM_GRAMMAR_GATHER=0
// keeps the dense lm head and the dense masked selection.
static bool grammar_gather_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_GRAMMAR_GATHER");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
}


// SONICBOOM_GRAMMAR_DIAG: one line per constrained step with the allowed-list
// width and the path it ran (measurement only, off by default).
static bool grammar_diag_enabled() {
  static const bool v = std::getenv("SONICBOOM_GRAMMAR_DIAG") != nullptr;
  return v;
}


// Build (or fetch) the cached greedy decode runtime for (m, n_ctx, cache). The
// first call builds the graph + quantize passes + plan + backends and captures
// one decode step (HAL record_step); later calls return the same runtime. The
// capture reads token/pos from the device slots, so it is replay-agnostic to the
// real start token/position (the caller re-seeds/re-stages before each replay).
// A non-null `session` binds the runtime to that session's cache from
// construction; null builds the anonymous runtime-owned runtime (non-session
// callers, keyed by cache_id 0). Returns nullptr on a build/plan failure.
DecodeRuntime* get_decode_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                         const planner::KvCacheSession* session,
                                         bool gather) {
  if (!ensure_device_ready(m)) return nullptr;
  const uint64_t cache_id = session ? session->cache_id : 0;
  if (session && (!session->caches || cache_id == 0)) return nullptr;
  const DecodeKey key{&m, n_ctx, cache_id, session_style_id(session)};
  auto& reg = gather ? g_grammar_runtimes : g_decode_runtimes;
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = reg.find(key);
    if (it != reg.end()) return it->second.get();
  }

  auto rt = build_decode_runtime(m, n_ctx, /*transform=*/nullptr, session,
                                 gather);
  if (!rt) return nullptr;
  // The resolution epoch closed at model load: a numerics-affecting miss during
  // the plan build means the model can launch a choice that was never resolved.
  // The lookup already reported it; fail the build rather than measure inside
  // it.
  if (tune_resolution_failed("decode runtime")) return nullptr;

  if (gather) {
    // The compacted allowed list and its live count exist before any capture:
    // the captured launches bake their device addresses in. The warm-up below
    // runs with the full capacity staged, so every buffer the gather matmul
    // allocates lazily is allocated before the capture records.
    if (!rt->cuda->grammar_gather_init()) return nullptr;
    const int cap = int(nn::kGrammarGatherCap);
    const int rows = int(m.config.vocab_size);
    std::vector<int32_t> warm_ids(static_cast<size_t>(cap));
    for (int i = 0; i < cap; ++i)
      warm_ids[static_cast<size_t>(i)] = rows > 0 ? i % rows : 0;
    if (!rt->cuda->set_grammar_ids(warm_ids)) return nullptr;
  } else if (m.config.vocab_size > 0) {
    // The Argmax mask buffer (constrained decoding). It is allocated here,
    // before any capture, because the captured graphs bake the Argmax kernel
    // choice in: with the buffer present the masked kernel is recorded for
    // every decode runtime, and all-ones makes it bit-identical to the unmasked
    // one. A runtime without it (the build failed) simply cannot be
    // constrained.
    rt->cuda->argmax_mask_init(size_t((m.config.vocab_size + 7) / 8));
  }

  // Capture the greedy decode step once (the warm-up run allocates every pooled
  // device buffer and weight-upload so the capture pass only records). Routed
  // experts are captured when the pool is whole-model resident (the fixed-launch
  // indexed kernels read the resident LUT on device); Gated DeltaNet models
  // snapshot and restore their recurrent state around the warm-up and capture
  // passes, and every replay advances the host position twin. Streaming routed
  // experts and extended-state recipes keep the uncaptured executor.
  if (cuda_graph_decode_enabled() && decode_capture_recipe_ok(m)) {
    const bool recurrent = model_has_recurrent_state(m);
    std::shared_ptr<planner::StateSetDev> capture_states;
    std::vector<planner::GdnStateSnapshot> capture_state_snapshot;
    uint64_t capture_state_pos = 0;
    bool state_ready = true;
    if (recurrent) {
      capture_states = rt->cuda->states();
      if (!capture_states || capture_states->size() == 0) {
        state_ready = false;
      } else {
        capture_state_pos = capture_states->pos();
        capture_state_snapshot = capture_states->save();
      }
    }
    auto restore_capture_state = [&]() -> bool {
      if (!recurrent) return true;
      if (!capture_states) return false;
      if (auto r = capture_states->restore(capture_state_snapshot); !r) {
        std::cerr << "[capture] recurrent state restore failed: "
                  << r.error() << "\n";
        return false;
      }
      return true;
    };

    // The warm-up run executes the step but has its KV stores suppressed (see
    // set_kv_write_suppressed): a session that already holds history must not
    // have any live row overwritten, and on a sliding-window ring the tail
    // position aliases an in-window slot. The position still selects the
    // attention extent the warm-up exercises.
    const uint64_t warm_pos =
        (session && !session->filled_tokens.empty()) ? n_ctx - 1 : 0;
    // The k-step capture (§10): step j reads the token step j-1's argmax wrote
    // and its own staged position. The warm-up runs the same k steps so every
    // pooled buffer the capture records is already allocated.
    rt->cuda->enable_decode_chunking(decode_chunk_size());
    const uint32_t k = rt->cuda->decode_chunk();
    const uint64_t host_pos = recurrent ? capture_state_pos : 0;
    auto run_steps = [&](uint64_t pos_in) {
      for (uint32_t j = 0; j < k; ++j) {
        if (!rt->cuda->set_step_index(j)) return false;
        std::vector<sx::Bytes> in;
        in.push_back(encode_i64(0));
        in.push_back(encode_i64(pos_in));
        rt->add_steer(in);
        auto res = rt->exec->execute(rt->plan, rt->snap, in);
        if (!res) return false;
      }
      return true;
    };

    // Multi-tier capture: one graph per depth tier, each with that tier's
    // launch geometry baked in. Every tier is warmed before the first capture:
    // the warm-up allocates the pooled buffers and the split-KV partial scratch
    // for that tier's grid (grow_scratch frees the old buffer, which a graph
    // captured earlier would still point at) and loads the JIT'd module.
    // Recurrent models stay on the single-graph path because every warm-up and
    // capture pass is bracketed by a state snapshot/restore.
    bool captured = false;
    if (state_ready && k == 1 && !recurrent &&
        nn::cuda::decode_multigraph_enabled()) {
      const auto t0 = std::chrono::steady_clock::now();
      uint64_t caps[nn::cuda::kDecodeTierCount];
      const int nt = nn::cuda::decode_tier_caps(n_ctx, caps);
      bool ok = true;
      // The warm-up must not write a row of the session cache: the runtime may
      // be built after the session already holds history, and a sliding-window
      // ring maps the tail position onto a live slot. The capture below is
      // recorded with the flag cleared, so the replayed graph stores normally.
      rt->cuda->set_kv_write_suppressed(true);
      for (int t = 0; t < nt && ok; ++t) {
        rt->cuda->set_capture_tier(t);
        ok = rt->cuda->seed_token(0) && rt->cuda->set_pos(warm_pos) &&
             run_steps(host_pos);
        rt->cuda->synchronize();
      }
      rt->cuda->set_kv_write_suppressed(false);
      std::unique_ptr<hal::StepProgram> progs[nn::cuda::kDecodeTierCount];
      if (ok) {
        for (int t = 0; t < nt; ++t) {
          rt->cuda->set_capture_tier(t);
          if (!rt->cuda->seed_token(0) || !rt->cuda->set_pos(warm_pos)) {
            ok = false;
            break;
          }
          progs[t] = rt->cuda->record_step([&]() { return run_steps(host_pos); });
          if (!progs[t]) {
            ok = false;
            break;
          }
        }
      }
      rt->cuda->set_capture_tier(-1);
      if (ok) {
        rt->prog = std::move(progs[0]);
        for (int t = 1; t < nt; ++t) rt->prog_tier[t] = std::move(progs[t]);
        rt->tier_count = nt;
        for (int t = 0; t < nt; ++t) rt->tier_cap[t] = caps[t];
        rt->prog_cache = rt->cuda->cache_identity();
        captured = true;
        using ms = std::chrono::duration<double, std::milli>;
        std::cerr << "[decode-tiers] " << nt << " decode graphs in "
                  << ms(std::chrono::steady_clock::now() - t0).count()
                  << " ms (warm-up + capture); caps=";
        for (int t = 0; t < nt; ++t)
          std::cerr << (t ? "," : "") << caps[t];
        std::cerr << "\n";
      }
    }

    if (state_ready && !captured) {
      // The single-graph path (unchanged default): one capture covering every
      // position, with the class schedule. Also the fallback when a tier
      // capture failed.
      rt->cuda->set_kv_write_suppressed(true);
      rt->cuda->seed_token(0);
      rt->cuda->set_pos(warm_pos);
      const bool warmed = run_steps(host_pos);
      rt->cuda->set_kv_write_suppressed(false);
      bool ok = warmed;
      if (ok) rt->cuda->synchronize();
      if (ok && recurrent) ok = restore_capture_state();
      if (ok) {
        ok = bool(rt->cuda->seed_token(0));
        if (ok)
          rt->prog = rt->cuda->record_step([&]() { return run_steps(host_pos); });
        if (rt->prog) rt->prog_cache = rt->cuda->cache_identity();
        // Constrained decoding's one-step view of the same chunked backend: step
        // 0 reads the staged carry token and position 0, writes token 0.
        if (rt->prog && k > 1) {
          auto run_one = [&]() {
            if (!rt->cuda->set_step_index(0)) return false;
            std::vector<sx::Bytes> in;
            in.push_back(encode_i64(0));
            in.push_back(encode_i64(0));
            rt->add_steer(in);
            return bool(rt->exec->execute(rt->plan, rt->snap, in));
          };
          rt->prog_one = rt->cuda->record_step(run_one);
          if (rt->prog_one) rt->prog_one_cache = rt->cuda->cache_identity();
        }
      }
      // The capture pass runs the GdnScan host commit (advancing only the host
      // position; its kernels are recorded, not executed), so putting the
      // snapshot back leaves the sequence exactly where the caller's position
      // expects it. A failed restore refuses the capture.
      if (recurrent && !restore_capture_state()) {
        rt->prog.reset();
        rt->prog_one.reset();
        rt->prog_cache.reset();
      }
    }
    if (rt->prog && (model_has_routed_experts(m) || recurrent)) {
      std::cerr << "[capture] decode step captured (model=" << &m << "):";
      if (model_has_routed_experts(m))
        std::cerr << " resident routed experts";
      if (recurrent) std::cerr << " recurrent state";
      std::cerr << "\n";
    }
    // No re-playable graph (capture failed, e.g. a plan whose decode step has a
    // host task): the executor loop stages the single pos/token slots itself,
    // so the ring slots must not stay selected.
    if (!rt->prog) rt->cuda->enable_decode_chunking(1);
  }

  // Another thread may have built the same key while we did: keep the one in
  // the map (a capture bound to this cache is equivalent) and drop ours.
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = reg.find(key);
  if (it != reg.end()) return it->second.get();
  DecodeRuntime* raw = rt.get();
  reg.emplace(key, std::move(rt));
  return raw;
}


uintptr_t decode_runtime_identity(const Gemma4Model& m, uint64_t n_ctx,
                                  const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return 0;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it =
      g_decode_runtimes.find(
          DecodeKey{&m, n_ctx, session.cache_id, session_style_id(&session)});
  return it == g_decode_runtimes.end()
             ? 0
             : reinterpret_cast<uintptr_t>(it->second.get());
}


bool kv_session_publish_states(const Gemma4Model& m,
                               planner::KvCacheSession& session) {
  if (!model_has_recurrent_state(m)) return false;
  if (!session.caches || session.cache_id == 0 || session.n_ctx == 0)
    return false;
  // An MTP model also publishes its hidden-capture buffers with the states.
  const bool need_hidden = model_has_mtp(m);
  if (session.states && (!need_hidden || session.mtp_hidden)) return true;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  DecodeRuntime* drt = get_decode_runtime(m, session.n_ctx, &session);
  if (!drt || !drt->cuda->states()) return false;
  if (need_hidden && !drt->cuda->mtp_hidden()) return false;
  if (!session.states) session.states = drt->cuda->states();
  if (!session.mtp_hidden && drt->cuda->mtp_hidden())
    session.mtp_hidden = drt->cuda->mtp_hidden();
  return true;
}


static std::map<DecodeKey, std::unique_ptr<SampledRuntime>> g_sampled_runtimes;

// The same, with the row-gathered lm head and the compacted-list selection
// (grammar-constrained steps).
static std::map<DecodeKey, std::unique_ptr<SampledRuntime>>
    g_sampled_grammar_runtimes;


// Build (or fetch) the sampled decode runtime bound to `session`'s cache from
// construction. The capture bakes that cache's device pointers in, so the
// runtime is keyed by the cache's identity: a second session gets its own
// runtime rather than evicting the first session's capture. The first call also
// pays the capture, which is why the session warm-up builds it ahead of the
// first request.
static SampledRuntime* get_sampled_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                           planner::KvCacheSession& session,
                                           bool gather = false) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!session.caches || session.cache_id == 0 ||
      m.config.vocab_size == 0)
    return nullptr;
  // A recurrent model's sampled runtime must scan the SAME device state set
  // the prefill/decode runtime advanced. Publish that set onto the session
  // before the build (so build_sampled_runtime adopts it instead of a fresh
  // zeroed set at position 0), and adopt it into an already-built runtime
  // (e.g. one warmed before the first prefill) when the two differ.
  (void)kv_session_publish_states(m, session);
  const DecodeKey key{&m, n_ctx, session.cache_id, session_style_id(&session)};
  auto& reg = gather ? g_sampled_grammar_runtimes : g_sampled_runtimes;
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = reg.find(key);
    if (it != reg.end()) {
      SampledRuntime* rt = it->second.get();
      if (session.states &&
          rt->cuda->states().get() != session.states.get())
        rt->cuda->share_caches(session);
      return rt;
    }
  }

  auto rt = build_sampled_runtime(m, n_ctx, session, gather);
  if (!rt) return nullptr;
  // Same rule as the greedy runtime: a numerics-affecting miss during the
  // build fails it instead of resolving outside the model-load epoch.
  if (tune_resolution_failed("sampled runtime")) return nullptr;
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  // The candidate/parameter/window buffers (and the grammar mask bitmap) exist
  // before any capture: a captured launch bakes their device pointers in. The
  // gathered runtime's candidate geometry is the compacted cap, and its allowed
  // list starts as a valid full-capacity list so the capture's warm-up step
  // allocates every buffer the gathered lm head needs.
  if (gather) {
    if (!rt->cuda->grammar_gather_init()) return nullptr;
    const int cap = int(nn::kGrammarGatherCap);
    const int rows = int(m.config.vocab_size);
    std::vector<int32_t> warm_ids(static_cast<size_t>(cap));
    for (int i = 0; i < cap; ++i)
      warm_ids[static_cast<size_t>(i)] = rows > 0 ? i % rows : 0;
    if (!rt->cuda->set_grammar_ids(warm_ids)) return nullptr;
    if (!rt->cuda->sample_select_init(cap)) return nullptr;
  } else if (!rt->cuda->sample_select_init(int(m.config.vocab_size))) {
    return nullptr;
  }

  // Warm-up on the session cache with KV stores suppressed: the step would
  // otherwise append a row at a tail position, which a sliding-window ring maps
  // onto a live prompt slot. The captured graph (recorded with the flag
  // cleared) carries the session cache's pointers and stores normally on
  // replay; the warm-up only allocates and loads what the capture records.
  // Routed experts are captured when the pool is whole-model resident; GDN
  // recurrence snapshots and restores its state around warm-up and capture.
  // Streaming routed experts and extended state stay uncaptured.
  if (cuda_graph_decode_enabled() && decode_capture_recipe_ok(m)) {
    const bool recurrent = model_has_recurrent_state(m);
    std::shared_ptr<planner::StateSetDev> capture_states;
    std::vector<planner::GdnStateSnapshot> capture_state_snapshot;
    uint64_t capture_state_pos = 0;
    bool state_ready = true;
    if (recurrent) {
      capture_states = rt->cuda->states();
      if (!capture_states || capture_states->size() == 0) {
        state_ready = false;
      } else {
        capture_state_pos = capture_states->pos();
        capture_state_snapshot = capture_states->save();
      }
    }
    auto restore_capture_state = [&]() -> bool {
      if (!recurrent) return true;
      if (!capture_states) return false;
      if (auto r = capture_states->restore(capture_state_snapshot); !r) {
        std::cerr << "[capture] recurrent state restore failed: "
                  << r.error() << "\n";
        return false;
      }
      return true;
    };
    if (state_ready) {
      const uint64_t warm_pos = n_ctx > 0 ? n_ctx - 1 : 0;
      const uint64_t host_pos = recurrent ? capture_state_pos : 0;
      std::vector<sx::Bytes> warm_in{encode_i64(0), encode_i64(host_pos)};
      rt->add_steer(warm_in);
      auto warm_run = [&]() -> bool {
        return bool(rt->exec->execute(rt->plan, rt->snap, warm_in));
      };
      rt->cuda->set_kv_write_suppressed(true);
      const bool warmed =
          rt->cuda->seed_token(0) && rt->cuda->set_pos(warm_pos) && warm_run();
      rt->cuda->set_kv_write_suppressed(false);
      bool ok = warmed;
      if (ok) rt->cuda->synchronize();
      if (ok && recurrent) ok = restore_capture_state();
      if (ok) {
        std::vector<sx::Bytes> in{encode_i64(0), encode_i64(host_pos)};
        rt->add_steer(in);
        auto run = [&]() -> bool {
          return bool(rt->exec->execute(rt->plan, rt->snap, in));
        };
        if (rt->cuda->seed_token(0) && rt->cuda->set_pos(0))
          rt->prog = rt->cuda->record_step(run);
      }
      if (recurrent && !restore_capture_state()) rt->prog.reset();
      if (rt->prog && (model_has_routed_experts(m) || recurrent)) {
        std::cerr << "[capture] sampled decode step captured (model=" << &m
                  << "):";
        if (model_has_routed_experts(m))
          std::cerr << " resident routed experts";
        if (recurrent) std::cerr << " recurrent state";
        std::cerr << "\n";
      }
    }
  }

  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = reg.find(key);
  if (it != reg.end()) return it->second.get();
  SampledRuntime* raw = rt.get();
  reg.emplace(key, std::move(rt));
  return raw;
}


// Apply the per-position grammar mask to the sampled runtime's device bitmap
// (the SampleSelect node reads the same argmax_mask_ the greedy Argmax node
// does). An empty mask means unconstrained: clear to all-ones so a previous
// constrained step cannot leak, exactly like the greedy path.
static bool set_sample_mask(planner::SonicCudaBackend& cuda,
                            std::span<const uint8_t> mask) {
  return mask.empty() ? cuda.clear_argmax_mask() : cuda.set_argmax_mask(mask);
}


struct SampledState {
  uint64_t logits = 0;   // device [vocab] f32: the last prefill's final logits
  uint64_t bytes = 0;
  int vocab = 0;
  uint64_t window = 0;   // device int32[kSampleSelectMaxWindow] penalty window
  uint64_t mask = 0;     // device ceil(vocab / 8) grammar bitmap
  uint64_t mask_bytes = 0;
  uint64_t cands = 0;    // device kSampleCandidates Candidates, then the int count
  uint64_t cand_bytes = 0;
  // Grammar selection over the compacted allowed list: the list itself and the
  // logits gathered onto it, kGrammarGatherCap entries each.
  uint64_t ids = 0;      // device int32[kGrammarGatherCap]
  uint64_t compact = 0;  // device float[kGrammarGatherCap]
  uint64_t ids_bytes = 0;
  uint64_t compact_bytes = 0;
  std::vector<int32_t> window_host;
  std::vector<nn::Candidate> cand_host;
};


// Draw a token from a step's candidate list at its absolute position.
static int64_t draw_from_candidates(const nn::SamplingParams& sampling,
                                    std::span<const nn::Candidate> cands,
                                    uint64_t position) {
  if (cands.empty()) return -1;
  return nn::sample_from_candidates(cands, sampling, position);
}


SampledState* sampled_state_new() {
  return new (std::nothrow) SampledState();
}


void sampled_state_free(SampledState* state) {
  if (!state) return;
  if (state->logits) planner::device::release(state->logits, state->bytes);
  if (state->window)
    planner::device::release(state->window,
                             uint64_t(nn::cuda::kSampleSelectMaxWindow) *
                                 sizeof(int32_t));
  if (state->mask) planner::device::release(state->mask, state->mask_bytes);
  if (state->cands) planner::device::release(state->cands, state->cand_bytes);
  if (state->ids) planner::device::release(state->ids, state->ids_bytes);
  if (state->compact)
    planner::device::release(state->compact, state->compact_bytes);
  delete state;
}


bool sampled_state_store_logits(SampledState& state,
                                std::span<const float> logits) {
  if (logits.empty()) return false;
  // The sampled turn's own device state, for the memory ledger.
  planner::device::PurposeScope purpose("sampled");
  const uint64_t bytes = logits.size() * sizeof(float);
  if (state.logits && state.bytes != bytes) {
    planner::device::release(state.logits, state.bytes);
    state.logits = 0;
  }
  if (!state.logits) {
    const uint64_t window_bytes =
        uint64_t(nn::cuda::kSampleSelectMaxWindow) * sizeof(int32_t);
    const uint64_t mask_bytes = (bytes / sizeof(float) + 7) / 8;
    const uint64_t cand_bytes =
        uint64_t(nn::kSampleCandidates) * sizeof(nn::Candidate) + sizeof(int32_t);
    state.logits = planner::device::acquire(bytes);
    state.window = planner::device::acquire(window_bytes);
    state.mask = planner::device::acquire(mask_bytes);
    state.cands = planner::device::acquire(cand_bytes);
    if (!state.logits || !state.window || !state.mask || !state.cands) {
      if (state.logits) planner::device::release(state.logits, bytes);
      if (state.window) planner::device::release(state.window, window_bytes);
      if (state.mask) planner::device::release(state.mask, mask_bytes);
      if (state.cands) planner::device::release(state.cands, cand_bytes);
      state.logits = state.window = state.mask = state.cands = 0;
      return false;
    }
    state.bytes = bytes;
    state.vocab = int(bytes / sizeof(float));
    state.mask_bytes = mask_bytes;
    state.cand_bytes = cand_bytes;
    state.window_host.assign(nn::cuda::kSampleSelectMaxWindow, 0);
    state.cand_host.assign(nn::kSampleCandidates, nn::Candidate{});
  }
  return planner::device::upload(logits.data(), state.logits, bytes);
}


int64_t sampled_first_token_cuda(const Gemma4Model& m, SampledState& state,
                                 planner::KvCacheSession& session,
                                 uint64_t position,
                                 const nn::SamplingParams& sampling,
                                 std::span<const int64_t> history,
                                 std::span<const uint8_t> sample_mask) {
  (void)session;  // the first token reads the stored logits, not the cache
  // Serialize against session free, which frees `state` under the same lock.
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (state.logits == 0 || state.vocab != int(m.config.vocab_size))
    return -1;
  if (!(sampling.temperature > 0.0f)) return -1;
  if (sampling.repeat_last_n > uint32_t(nn::cuda::kSampleSelectMaxWindow))
    return -1;
  const size_t n = std::min<size_t>(sampling.repeat_last_n, history.size());
  const size_t start = history.size() - n;
  for (size_t i = 0; i < n; ++i) {
    const int64_t t = history[start + i];
    if (t < 0 || t > INT32_MAX) return -1;
    state.window_host[i] = int32_t(t);
  }
  if (n > 0 &&
      !planner::device::upload(state.window_host.data(), state.window,
                               uint64_t(n) * sizeof(int32_t)))
    return -1;
  const uint8_t* mask_dev = nullptr;
  std::vector<int32_t> allowed;
  if (!sample_mask.empty()) {
    if (sample_mask.size() != state.mask_bytes ||
        !planner::device::upload(sample_mask.data(), state.mask,
                                 state.mask_bytes))
      return -1;
    mask_dev = reinterpret_cast<const uint8_t*>(uintptr_t(state.mask));
    allowed = nn::allowed_ids(sample_mask, int64_t(state.vocab));
  }
  const uint64_t count_dev =
      state.cands + uint64_t(nn::kSampleCandidates) * sizeof(nn::Candidate);
  const auto* logits_dev =
      reinterpret_cast<const float*>(uintptr_t(state.logits));
  const auto* window_dev =
      reinterpret_cast<const int32_t*>(uintptr_t(state.window));
  auto* cands_dev = reinterpret_cast<nn::Candidate*>(uintptr_t(state.cands));
  auto* count_out = reinterpret_cast<int*>(uintptr_t(count_dev));
  bool ok = false;
  if (nn::grammar_gather_ok(int64_t(allowed.size()))) {
    // The mask narrows the choice to a small list: gather the dense logits onto
    // it and select over the list (same candidates, same draw).
    const uint64_t ids_bytes =
        uint64_t(nn::kGrammarGatherCap) * sizeof(int32_t);
    const uint64_t compact_bytes =
        uint64_t(nn::kGrammarGatherCap) * sizeof(float);
    if (!state.ids) {
      planner::device::PurposeScope purpose("sampled");
      state.ids = planner::device::acquire(ids_bytes);
      state.compact = planner::device::acquire(compact_bytes);
      if (!state.ids || !state.compact) {
        if (state.ids) planner::device::release(state.ids, ids_bytes);
        if (state.compact) planner::device::release(state.compact, compact_bytes);
        state.ids = state.compact = 0;
        return -1;
      }
      state.ids_bytes = ids_bytes;
      state.compact_bytes = compact_bytes;
    }
    const int m = int(allowed.size());
    const auto* ids_dev =
        reinterpret_cast<const int32_t*>(uintptr_t(state.ids));
    auto* compact_dev = reinterpret_cast<float*>(uintptr_t(state.compact));
    ok = planner::device::upload(allowed.data(), state.ids,
                                 uint64_t(m) * sizeof(int32_t)) &&
         nn::cuda::compact_f32_dev(logits_dev, ids_dev, m, compact_dev) &&
         nn::cuda::sample_select_ids_dev(
             compact_dev, m, ids_dev, window_dev, int(n),
             sampling.temperature, sampling.repeat_penalty,
             sampling.presence_penalty, sampling.frequency_penalty, cands_dev,
             count_out);
  } else {
    ok = nn::cuda::sample_select_dev(
        logits_dev, state.vocab, mask_dev, window_dev, int(n),
        sampling.temperature, sampling.repeat_penalty,
        sampling.presence_penalty, sampling.frequency_penalty, cands_dev,
        count_out);
  }
  if (!ok) return -1;
  int count = 0;
  if (!planner::device::download(count_dev, &count, sizeof(count))) return -1;
  if (count < 0 || count > nn::kSampleCandidates) return -1;
  if (count > 0 &&
      !planner::device::download(state.cands, state.cand_host.data(),
                                 uint64_t(count) * sizeof(nn::Candidate)))
    return -1;
  return draw_from_candidates(
      sampling, std::span<const nn::Candidate>(state.cand_host.data(),
                                               size_t(count)),
      position);
}


int64_t sampled_step_cuda(const Gemma4Model& m, uint64_t token,
                          uint64_t position, planner::KvCacheSession& session,
                          const nn::SamplingParams& sampling,
                          std::span<const int64_t> history,
                          std::span<const uint8_t> sample_mask) {
  if (m.config.vocab_size == 0 || token >= m.config.vocab_size) return -1;
  if (!(sampling.temperature > 0.0f) || session.n_ctx == 0) return -1;
  // The step writes the KV row at `position`; a page-sized set stops at its
  // capacity exactly where the greedy loop would.
  if (position + 1 > kv_position_limit(session)) return -1;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  // A narrow grammar mask selects over the compacted allowed list and the
  // row-gathered lm head; a dense step keeps the full-vocabulary graph.
  std::vector<int32_t> allowed;
  if (!sample_mask.empty())
    allowed = nn::allowed_ids(sample_mask, int64_t(m.config.vocab_size));
  const bool gather =
      grammar_gather_enabled() && nn::grammar_gather_ok(int64_t(allowed.size()));
  if (grammar_diag_enabled())
    std::fprintf(stderr, "[grammar] m=%zu gather=%d\n", allowed.size(),
                 gather ? 1 : 0);
  SampledRuntime* rt = get_sampled_runtime(m, session.n_ctx, session, gather);
  if (!rt) return -1;
  if (gather) {
    if (!rt->cuda->set_grammar_ids(allowed)) return -1;
  } else if (sample_mask.empty()) {
    if (!rt->cuda->clear_argmax_mask()) return -1;
  } else if (!rt->cuda->set_argmax_mask(sample_mask)) {
    return -1;
  }
  if (!rt->cuda->set_pos(position) || !rt->cuda->seed_token(token)) return -1;
  // A capture may be replayed only while every resource it recorded still has
  // its recorded identity: this session's KV set, the backend's staging/candidate
  // buffers, and the process-global kernel scratch. Otherwise run the same graph
  // through the uncaptured executor (identical arithmetic).
  const bool replay_ok =
      rt->prog && rt->cuda->capture_resources_ok(session.cache_id);
  if (rt->prog && !replay_ok)
    log_capture_refusal("sampled", m, session.n_ctx, session.cache_id);
  if (replay_ok) {
    if (!rt->cuda->state_position_ok(position) ||
        !rt->cuda->stage_sample(*rt->prog, sampling, history) ||
        !rt->prog->replay())
      return -1;
    rt->cuda->advance_replayed_state(1);
  } else {
    // CUDA graphs disabled (or the capture resource check failed): run the same
    // graph through the executor. The parameters are staged synchronously; the
    // node arithmetic is identical.
    if (!rt->cuda->upload_sample(sampling, history)) return -1;
    std::vector<sx::Bytes> in{encode_i64(token), encode_i64(position)};
    rt->add_steer(in);
    if (auto res = rt->exec->execute(rt->plan, rt->snap, in); !res) {
      std::fprintf(stderr,
                   "[sampled] decode step execute failed at position %llu: "
                   "%s\n",
                   static_cast<unsigned long long>(position),
                   res.error().message.c_str());
      return -1;
    }
  }
  std::vector<nn::Candidate> cands(nn::kSampleCandidates);
  int count = 0;
  // The blocking D2H is this step's completion barrier (like read_token).
  if (!rt->cuda->read_sample_candidates(cands.data(), &count)) return -1;
  return draw_from_candidates(
      sampling, std::span<const nn::Candidate>(cands.data(), size_t(count)),
      position + 1);
}


bool decode_steps_spine_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out) {
  auto fail = [](const char* why) {
    std::cerr << "[spec] decode_steps: " << why << "\n";
    return false;
  };
  if (tokens.empty() || out.size() < tokens.size())
    return fail("empty input");
  // One complete operation holds the execution mutex; the lock is recursive so
  // the verify/spec helpers it calls re-enter. Session free takes the same lock,
  // which is how it waits out an in-flight operation.
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  if (start_pos + uint64_t(tokens.size()) > kv_position_limit(session))
    return fail("positions exceed the session cache");

  // Deliberately not the captured runtime: a capture bakes the cache it was
  // recorded against, and this seam is fed arbitrary tokens. The uncaptured
  // runtime runs the very same decode graph through the very same executor
  // dispatch; only the graph launch is absent, and it has no numerical effect.
  // It is built once per cache identity and bound to the session's cache from
  // construction (B0.2: no allocate-then-replace).
  if (session.cache_id == 0) return fail("session cache has no identity");
  const DecodeKey key{&m, session.n_ctx, session.cache_id,
                      session_style_id(&session)};
  FedRuntime* fr = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_fed_runtimes.find(key);
    if (it != g_fed_runtimes.end()) fr = it->second.get();
  }
  if (!fr) {
    auto rt = build_decode_runtime(m, session.n_ctx, nullptr, &session);
    if (!rt) return fail("decode runtime build failed");
    if (tune_resolution_failed("fed decode runtime"))
      return fail("decode runtime numerics unresolved");
    auto entry = std::make_unique<FedRuntime>(
        FedRuntime{std::move(rt), std::shared_ptr<void>(session.caches),
                   session.cache_id});
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto ins = g_fed_runtimes.emplace(key, std::move(entry));
    fr = ins.first->second.get();
  }

  const bool gc_on = fr->rt->cuda->kv_gc_enabled();
  if (gc_on && start_pos == 0) fr->rt->cuda->kv_gc_reset_request();
  for (size_t i = 0; i < tokens.size(); ++i) {
    // Feed the given token rather than the previous step's argmax: reseed the
    // device token slot and stage the row's position, then dispatch the step.
    if (gc_on) {
      if (!fr->rt->cuda->kv_gc_begin(start_pos + i, 1) ||
          !fr->rt->cuda->set_kv_pos(fr->rt->cuda->kv_gc_kv_position()))
        return fail("kv gc failed");
    }
    if (!fr->rt->cuda->seed_token(tokens[i]) ||
        !fr->rt->cuda->set_pos(start_pos + i))
      return fail("device slot staging failed");
    std::vector<sx::Bytes> in{encode_i64(tokens[i]),
                              encode_i64(start_pos + i)};
    fr->rt->add_steer(in);
    auto res = fr->rt->exec->execute(fr->rt->plan, fr->rt->snap, in);
    if (!res) {
      std::cerr << "[spec] decode_steps: step " << i
                << " execute failed: " << res.error().message << "\n";
      return false;
    }
    if (res->outputs.empty()) return fail("step produced no output");
    const sx::Bytes& arg = res->outputs[0];
    if (arg.size() < sizeof(float)) return fail("argmax output too small");
    out[i] = int64_t(*reinterpret_cast<const float*>(arg.data()));
    if (gc_on) fr->rt->cuda->kv_gc_commit_rows(1, start_pos + i + 1);
  }
  if (gc_on) fr->rt->cuda->publish_cache(session);
  return true;
}


// Release every runtime bound to one session cache. Called by session_free
// after no new operation can start on the session: taking the execution mutex
// waits out an in-flight operation (a complete decode/prefill/verify, not one
// token), then the registry mutex orders the erasure against a concurrent
// get_* build (which re-checks the map on insert). Destruction drops the
// runtimes' captures and their shared_ptr to the cache set; the session then
// releases the last reference. n_ctx == 0 releases the key for every context
// size of that cache (the id alone identifies the set).
void release_session_runtimes(const Gemma4Model& m, uint64_t n_ctx,
                              uint64_t cache_id) {
  if (cache_id == 0) return;
  std::lock_guard<std::recursive_mutex> ex(g_exec_mutex);
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto matches = [&](const DecodeKey& k) {
    return std::get<0>(k) == &m && std::get<2>(k) == cache_id &&
           (n_ctx == 0 || std::get<1>(k) == n_ctx);
  };
  for (auto it = g_decode_runtimes.begin(); it != g_decode_runtimes.end();) {
    if (matches(it->first)) it = g_decode_runtimes.erase(it);
    else ++it;
  }
  for (auto it = g_grammar_runtimes.begin(); it != g_grammar_runtimes.end();) {
    if (matches(it->first)) it = g_grammar_runtimes.erase(it);
    else ++it;
  }
  for (auto it = g_sampled_runtimes.begin(); it != g_sampled_runtimes.end();) {
    if (matches(it->first)) it = g_sampled_runtimes.erase(it);
    else ++it;
  }
  for (auto it = g_sampled_grammar_runtimes.begin();
       it != g_sampled_grammar_runtimes.end();) {
    if (matches(it->first)) it = g_sampled_grammar_runtimes.erase(it);
    else ++it;
  }
  for (auto it = g_fed_runtimes.begin(); it != g_fed_runtimes.end();) {
    if (matches(it->first)) it = g_fed_runtimes.erase(it);
    else ++it;
  }
  for (auto it = g_verify_runtimes.begin(); it != g_verify_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_verify_runtimes.erase(it);
    else
      ++it;
  }
  for (auto it = g_repro_verify_runtimes.begin();
       it != g_repro_verify_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_repro_verify_runtimes.erase(it);
    else
      ++it;
  }
  for (auto it = g_forced_verify_runtimes.begin();
       it != g_forced_verify_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_forced_verify_runtimes.erase(it);
    else
      ++it;
  }
  for (auto it = g_repro_eval_runtimes.begin();
       it != g_repro_eval_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_repro_eval_runtimes.erase(it);
    else
      ++it;
  }
  // Reckless mode's prefill-dealt verify set is keyed the same way (model,
  // n_ctx, cache_id, rows) and holds the session's cache too.
  for (auto it = g_reckless_verify_runtimes.begin();
       it != g_reckless_verify_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_reckless_verify_runtimes.erase(it);
    else
      ++it;
  }
  // The MTP tower's runtimes are keyed like the decode runtimes and hold the
  // session's caches and states.
  for (auto it = g_mtp_runtimes.begin(); it != g_mtp_runtimes.end();) {
    if (std::get<0>(it->first) == &m &&
        std::get<2>(it->first) == cache_id &&
        (n_ctx == 0 || std::get<1>(it->first) == n_ctx))
      it = g_mtp_runtimes.erase(it);
    else
      ++it;
  }
  // The session's real-step measurements become the stored curve, so the
  // next process (or the next session after a restart) starts from them.
  spec_flush_refined_costs(m);
}


DevicePoolStats device_pool_stats() {
  const planner::device::Stats s = planner::device::stats();
  return DevicePoolStats{s.live_bytes, s.live_blocks, s.retained_bytes,
                         s.retained_blocks};
}


bool kv_read_rows_cuda(const planner::KvCacheSession& session, uint32_t layer,
                       bool is_k, uint64_t first, uint64_t count,
                       std::span<float> out) {
  if (!session.caches || layer >= session.caches->size() || count == 0)
    return false;
  const planner::KvCacheDev& c = (*session.caches)[layer];
  const uint64_t row = c.n_heads_kv * c.head_dim;
  if (row == 0 || out.size() < count * row) return false;
  for (uint64_t i = 0; i < count; ++i) {
    if (!planner::SonicCudaBackend::read_cache_row(
            c, is_k, first + i,
            out.subspan(size_t(i * row), size_t(row))))
      return false;
  }
  return true;
}


// The verify gemv's warps-per-row split is measured once per (quant type, rows,
// cols, row count) on this device; the measurement needs only the model's
// projection shapes, not the weights themselves. It is resolved at model load
// for every process — the table is a property of the model and the build, so a
// process that does not verify now must still leave the record a later one
// reads — and is a no-op when the split is pinned (SONICBOOM_VERIFY_GEMV_WP).
static void warm_verify_gemv_wp_model(const Gemma4Model& m) {
  std::vector<const quant::QuantizedTensor*> weights;
  const auto add = [&weights](const quant::QuantizedTensor& w) {
    if (w.valid()) weights.push_back(&w);
  };
  for (const auto& b : m.weights.blocks) {
    add(b.attn_q);
    add(b.attn_k);
    add(b.attn_v);
    add(b.attn_output);
    add(b.ffn_gate);
    add(b.ffn_up);
    add(b.ffn_down);
  }
  add(m.weights.output);     // untied lm head
  add(m.weights.token_embd); // tied lm head
  const std::string fingerprint = spec_kernel_fingerprint();
  quant::cuda::warm_verify_gemv_wp(weights.data(), weights.size(),
                                   fingerprint.c_str());
}


// The n == 1 decode gemv warps-per-row split (WP in {1, 2, 4}).  On a device
// whose numerics are covered by the canonical table (sm_86) this is a no-op
// and the reference WP = 1 the canonical table pins stays byte-identical; on
// an uncovered device it measures the fastest split per projection shape for
// the sibling groups (attention q/k/v trio, ffn gate/up pair) first and then
// the remaining standalone shapes.  The groups go first so their pick is also
// what the members' standalone keys carry, keeping per-member fallback launches
// bit-identical to the merged decode launch.
static void warm_decode_gemv_wp_model(const Gemma4Model& m) {
  if (!quant::cuda::q8_1_enabled()) return;
  std::vector<const quant::QuantizedTensor*> weights;
  const auto add = [&weights](const quant::QuantizedTensor& w) {
    if (w.valid()) weights.push_back(&w);
  };
  const std::string fingerprint = spec_kernel_fingerprint();
  for (const auto& b : m.weights.blocks) {
    const quant::QuantizedTensor* attn[3] = {&b.attn_q, &b.attn_k,
                                             &b.attn_v};
    if (b.attn_q.valid() && b.attn_k.valid() && b.attn_v.valid())
      quant::cuda::warm_decode_gemv_wp_group(attn, 3, fingerprint.c_str());
    const quant::QuantizedTensor* ffn[2] = {&b.ffn_gate, &b.ffn_up};
    if (b.ffn_gate.valid() && b.ffn_up.valid())
      quant::cuda::warm_decode_gemv_wp_group(ffn, 2, fingerprint.c_str());
  }
  for (const auto& b : m.weights.blocks) {
    add(b.attn_q);
    add(b.attn_k);
    add(b.attn_v);
    add(b.attn_output);
    add(b.ffn_gate);
    add(b.ffn_up);
    add(b.ffn_down);
  }
  add(m.weights.output);
  add(m.weights.token_embd);
  quant::cuda::warm_decode_gemv_wp(weights.data(), weights.size(),
                                   fingerprint.c_str());
}


static void warm_mmq_group_split_model(const Gemma4Model& m,
                                       const std::string& fingerprint);


// The tile configuration the decode and verify mmq projections run with, and
// the gemv-or-mmq family of each projection shape, are measured per shape at
// load on the same synthetic-weight basis as the verify gemv split above.  The
// pins must exist before the family timing uses them, and both before the
// runtimes below build their graphs.
static void warm_mmq_decode_model(const Gemma4Model& m) {
  if (!quant::cuda::q8_1_enabled() || !quant::cuda::mmq_enabled()) return;
  std::vector<const quant::QuantizedTensor*> weights;
  const auto add = [&weights](const quant::QuantizedTensor& w) {
    if (w.valid()) weights.push_back(&w);
  };
  for (const auto& b : m.weights.blocks) {
    add(b.attn_q);
    add(b.attn_k);
    add(b.attn_v);
    add(b.attn_output);
    add(b.ffn_gate);
    add(b.ffn_up);
    add(b.ffn_down);
  }
  add(m.weights.output);     // untied lm head
  add(m.weights.token_embd); // tied lm head
  const std::string fingerprint = spec_kernel_fingerprint();
  quant::cuda::mmq_up_warm(weights.data(), weights.size(),
                           fingerprint.c_str());
  // The sibling groups first: their family fixes their members' entries, and
  // the per-shape pass below leaves those shapes alone. The groups' mmq
  // candidates run on the split-K counts measured here.
  warm_mmq_group_split_model(m, fingerprint);
  quant::cuda::warm_decode_family(weights.data(), weights.size(),
                                  fingerprint.c_str());
}


// The sibling projections the plan's MMQ group launch can carry: the attention
// triple and the feed-forward pair of every block, partitioned by activation
// layout (one group reads one quantized activation buffer) and restricted to
// the formats, column counts and row counts the group kernel takes — the same
// filter the plan's sibling pass applies.  Each group's split-K count and its
// decode/verify family are measured once here, before any graph is built.
static void warm_mmq_group_split_model(const Gemma4Model& m,
                                       const std::string& fingerprint) {
  using quant::QuantType;
  using quant::cuda::MmqUpType;
  const auto up_type = [](QuantType qt) -> std::optional<MmqUpType> {
    switch (qt) {
      case QuantType::Q3_K: return MmqUpType::Q3_K;
      case QuantType::Q4_K: return MmqUpType::Q4_K;
      case QuantType::Q5_K: return MmqUpType::Q5_K;
      case QuantType::Q6_K: return MmqUpType::Q6_K;
      case QuantType::Q5_0: return MmqUpType::Q5_0;
      case QuantType::Q8_0: return MmqUpType::Q8_0;
      case QuantType::Q4_0: return MmqUpType::Q4_0;
      default: return std::nullopt;
    }
  };
  // 0 for the float-d4 activation layout, 1 for the half2-ds4 one; -1 marks a
  // format the fused activation emitter does not produce (Q6_K).
  const auto ds_of = [](QuantType qt) {
    return (qt == QuantType::Q4_K || qt == QuantType::Q5_K)
               ? 1
               : (qt == QuantType::Q6_K ? -1 : 0);
  };
  const auto try_group = [&](const quant::QuantizedTensor* const* w, int count) {
    // Members in plan order, one bucket per activation layout.
    struct Slot {
      MmqUpType type;
      int64_t rows;
      int64_t cols;
      const quant::QuantizedTensor* src;
    };
    Slot slot[3][3];
    int nslot[3] = {0, 0, 0};
    constexpr int kSlotOfDs[2] = {0, 1};
    for (int i = 0; i < count; ++i) {
      if (!w[i] || !w[i]->valid() || w[i]->dims().size() != 2) return;
      const int ds = ds_of(w[i]->type());
      if (ds < 0) continue;
      const std::optional<MmqUpType> t = up_type(w[i]->type());
      if (!t) return;
      const int64_t cols = int64_t(w[i]->dims()[0]);
      const int64_t rows = int64_t(w[i]->dims()[1]);
      if (cols <= 0 || cols % 128 != 0 || rows <= 0 || rows % 128 != 0) return;
      Slot& s = slot[kSlotOfDs[ds]][nslot[kSlotOfDs[ds]]++];
      s = {*t, rows, cols, w[i]};
    }
    for (int b = 0; b < 2; ++b) {
      if (nslot[b] < 2) continue;
      MmqUpType types[3] = {};
      int64_t rows[3] = {};
      const quant::QuantizedTensor* members[3] = {};
      bool same_cols = true;
      for (int i = 0; i < nslot[b]; ++i) {
        types[i] = slot[b][i].type;
        rows[i] = slot[b][i].rows;
        members[i] = slot[b][i].src;
        same_cols = same_cols && slot[b][i].cols == slot[b][0].cols;
      }
      if (!same_cols) continue;
      quant::cuda::mmq_up_group_warm_split(types, rows, nslot[b],
                                           slot[b][0].cols,
                                           fingerprint.c_str());
      quant::cuda::mmq_up_group_warm_use(types, rows, nslot[b],
                                         slot[b][0].cols,
                                         fingerprint.c_str());
      quant::cuda::warm_decode_family_group(members, nslot[b],
                                            fingerprint.c_str());
    }
  };
  for (const auto& b : m.weights.blocks) {
    const quant::QuantizedTensor* attn[3] = {&b.attn_q, &b.attn_k, &b.attn_v};
    try_group(attn, 3);
    const quant::QuantizedTensor* ffn[2] = {&b.ffn_gate, &b.ffn_up};
    try_group(ffn, 2);
  }
}


// One resolve per decode-attention class the model can launch: the plan
// builder uses the same (head_dim, GQA, head counts, mask) class for every
// layer that shares a KV geometry, so the table is complete once each distinct
// class has been priced. `capacity` only bounds the depths the tuner times at.
static void warm_decode_attn_model(const Gemma4Model& m) {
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
    (void)nn::cuda::attn_decode_plan_chunk(int(lc.head_dim), n_q / n_kv, n_q,
                                           n_kv, lc.sliding_window,
                                           m.config.context_length, kv_f16,
                                           kv_q8);
  }
}


// Serializes the one-time device initialization of a loaded model. The
// per-model flag makes every later call a single atomic read.
static std::mutex g_device_ready_mutex;


bool ensure_device_ready(const Gemma4Model& m) {
  // Nothing device-side exists for a model with no weights (the stub tools and
  // the non-CUDA path pass one through).
  if (m.weights.blocks.empty() || !m.device_ready) return true;
  if (m.device_ready->load(std::memory_order_acquire)) return true;
  std::lock_guard<std::mutex> lk(g_device_ready_mutex);
  if (m.device_ready->load(std::memory_order_acquire)) return true;
  // The runtime API owns the primary context; create it here so the driver
  // calls and measurements below have one, in this process. A parent that
  // loaded the model host-side and forked never reaches this point, so the
  // child initializes its own context.
  ::cudaFree(nullptr);
  if (!quant::cuda::available()) {
    std::cerr << "[cuda] no device available for this model\n";
    return false;
  }
  // The loaded weights are host-side only; the runtimes upload what they use
  // on first execution.
  if (!resolve_tune_for_model(m)) return false;
  m.device_ready->store(true, std::memory_order_release);
  return true;
}


bool resolve_tune_for_model(const Gemma4Model& m) {
  if (m.weights.blocks.empty()) return true;
#ifdef SONICBOOM_USE_CUDA
  // The resolution epoch: every choice below may measure and write. The
  // choices are all per shape class, never per request, so they are final for
  // the life of the loaded model.
  tune::open();
  warm_verify_gemv_wp_model(m);
  warm_decode_gemv_wp_model(m);
  warm_mmq_decode_model(m);
  warm_decode_attn_model(m);
  // An untied token_embd is gathered through the zero-copy mapped path (the
  // logits matvec keeps its own output table resident). Pin it now: the
  // registration is not capturable, and a decode step that first gathers the
  // table inside a captured graph would otherwise fail. A table the host will
  // not register (a file-backed mapping) keeps the resident path.
  if (m.weights.output.valid() && !m.weights.per_layer_token_embd.valid())
    m.embd_mapped->store(quant::cuda::pin_mapped_weight(m.weights.token_embd),
                         std::memory_order_release);
  tune::seal();
  if (tune::sealed_missed()) {
    std::cerr << "[tune] BUG unresolved key=" << tune::sealed_miss_key()
              << " at model load\n";
    return false;
  }
  return true;
#else
  return true;
#endif
}


bool warmup_spine_cuda(const Gemma4Model& m, uint64_t n_ctx,
                       planner::KvCacheSession* session) {
  if (m.weights.blocks.empty() || n_ctx == 0) return false;
  // Ablatable warm-up: with the feature off nothing is built here, so the
  // first generate call pays the plan/capture cost inside its own timed
  // region. Reported as success: skipping the warm-up is not a failure.
  if (!runtime::feature_enabled(runtime::Feature::Warmup)) return true;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  // The numerics-affecting choices are resolved by the common model load
  // (model::load_gemma4), which is the only resolver. A model that reached
  // this path without that step is refused by the runtime build below: the
  // unresolved lookup is reported and the build fails, rather than silently
  // resolving outside the load epoch.
  // The warm-up builds the same runtimes the first request would, bound to the
  // caller's session cache from construction. The sampled capture bakes that
  // cache's device pointers in, so it cannot be warmed on a temporary set and
  // adopted later; a null session (non-session tooling) uses the anonymous
  // runtime-owned cache as before.
  DecodeRuntime* rt = get_decode_runtime(m, n_ctx, session);
  if (!rt) return false;
  // The cache the runtimes below are bound to: the caller's session cache, or
  // the anonymous runtime's own (published into a local identity).
  planner::KvCacheSession local;
  planner::KvCacheSession* kv = session;
  if (session) {
    if (!session->caches || session->cache_id == 0) return false;
    (void)get_sampled_runtime(m, n_ctx, *session);
  } else {
    local.n_ctx = n_ctx;
    rt->cuda->publish_cache(local);
    (void)get_sampled_runtime(m, n_ctx, local);
    kv = &local;
  }
  // The verify graphs a request can reach are built (and the anchors captured)
  // here, before any request; spec_measure_cost_curve then prices the curve on
  // those captured graphs.
  // Reckless verifies through the prefill path, so the decode-dealt verify
  // set is never reached and is not built (the prefill segments it uses are
  // built on first use).
  if (kv->caches && kv->cache_id != 0 && spec_mode() != SpecMode::Reckless)
    warm_verify_set(m, n_ctx, *kv);
  // 4b: price the verify cost curve here, at load, so the first generation call
  // starts with every draft length priced and none of the warm-up lands inside
  // its first token.
  if (kv->caches && kv->cache_id != 0)
    spec_measure_cost_curve(m, n_ctx, *rt, *kv);
  return true;
}


// SONICBOOM_MEM_LEDGER phases: the first decode of the process, and the end of
// every generated turn (one generate_spine* call is one request's decode).
// device_ledger_report is a no-op unless the ledger is on.
void ledger_first_decode() {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    device_ledger_report("first-decode");
}


uint64_t generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                             uint64_t start_pos, std::span<int64_t> tokens,
                             uint64_t n_ctx,
                             std::span<const uint8_t> sample_mask,
                             planner::KvCacheSession* session,
                             const EmitHook* on_emit) {
  const LedgerTurn ledger_turn(session);
  if (m.weights.blocks.empty() || start_token >= m.config.vocab_size) return 0;
  if (n_ctx == 0) n_ctx = start_pos + tokens.size();
  rebalance_pool_at_request(m, session, start_pos);
  if (spec_reckless_unsupported()) {
    std::cerr << "[spec] reckless mode is unsupported under the strict "
                 "numerics profile\n";
    return 0;
  }
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[spine] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }
  // The first generate call of a guarded recipe announces what the loop gives
  // up for it.
  if (model_has_routed_experts(m) || model_has_recurrent_state(m))
    log_plain_loop(m);
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);

  const bool gen_timing = std::getenv("SONICBOOM_GEN_TIMING") != nullptr;
  const auto t_plan0 = std::chrono::steady_clock::now();
  // C.2: the greedy decode graph/plan/backends and the captured decode step are
  // cached per (model, n_ctx, cache identity); the first call builds + captures,
  // later calls only re-seed/re-stage the device params and replay. A session
  // caller gets the runtime bound to its own cache from construction.
  DecodeRuntime* rt = get_decode_runtime(m, n_ctx, session);
  if (!rt) return 0;
  rt = spec_resolve_probe(m, rt, n_ctx, start_pos, session);
  if (!rt) return 0;
  const bool gc_on = rt->cuda->kv_gc_enabled();
  if (gc_on) {
    if (session) rt->cuda->publish_cache(*session);
    if (start_pos == 0) rt->cuda->kv_gc_reset_request();
  }
  // A narrow grammar mask runs the gathered decode graph: the lm head reads
  // only the allowed vocabulary rows and the Argmax reduces the compacted list.
  // The runtime is bound to the same session cache and captured per tier, so
  // the step below is the same replay path with a different graph.
  std::vector<int32_t> allowed;
  bool gather_step = false;
  if (masked) {
    allowed = nn::allowed_ids(sample_mask, int64_t(m.config.vocab_size));
    gather_step =
        grammar_gather_enabled() && nn::grammar_gather_ok(int64_t(allowed.size()));
    if (gather_step) {
      DecodeRuntime* gathered = get_decode_runtime(m, n_ctx, session, true);
      if (!gathered) return 0;
      rt = gathered;
    }
    if (grammar_diag_enabled())
      std::fprintf(stderr, "[grammar] m=%zu gather=%d\n", allowed.size(),
                   gather_step ? 1 : 0);
  }
  // Every replay below is gated on the capture's recorded resources still
  // having their identities. A refused capture falls back to the uncaptured
  // executor for the same step (same graph, same kernels).
  const bool replay_ok = rt->prog && rt->cuda->capture_resources_ok(
                                            rt->cuda->cache_id());
  if (rt->prog && !replay_ok)
    log_capture_refusal("decode", m, n_ctx, rt->cuda->cache_id());

  const auto t_loop0 = std::chrono::steady_clock::now();
  auto t_first = t_loop0;
  uint64_t token = start_token;
  uint64_t pos = start_pos;
  uint64_t step = 0;

  // Seed the device-resident token-id slot (Phase 3.2 B4). The cached capture was
  // warmed with a placeholder token, so every call re-seeds the real start token.
  rt->cuda->seed_token(start_token);

  if (masked) {
    // Constrained decoding: one masked step, then return (the caller accepts
    // the token and supplies the next position's mask). The captured graphs bake
    // in the masked Argmax kernel (get_decode_runtime initializes the mask
    // buffer before capture), so this only stages the bitmap and the inputs. A
    // gathered step stages the allowed list and its count instead, and re-seeds
    // the token slot on the gathered runtime.
    if (gather_step) {
      if (!rt->cuda->set_grammar_ids(allowed)) {
        std::cerr << "[spine] constrained step: grammar list upload failed\n";
        return 0;
      }
      rt->cuda->seed_token(start_token);
    } else if (!rt->cuda->set_argmax_mask(sample_mask)) {
      std::cerr << "[spine] constrained step: mask upload failed\n";
      return 0;
    }
    const std::string name = "decode_step_0";
    if (nvtx_enabled()) nvtxRangePushA(name.c_str());
    float next_f = -1.0f;
    bool ok = true;
    if (gc_on) {
      if (!rt->cuda->kv_gc_begin(pos, 1) ||
          !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] constrained step: kv gc failed\n";
        return 0;
      }
    }
    if (rt->prog_one && replay_ok) {
      // One captured step on the chunked backend: carry + position slot 0 in,
      // token slot 0 out. (The chunk graph cannot take a per-step host mask,
      // which is why this second capture exists.)
      std::vector<uint64_t> positions(rt->cuda->decode_chunk(), pos);
      ok = rt->cuda->state_position_ok(pos) &&
           rt->cuda->stage_chunk(*rt->prog_one, float(token), positions) &&
           rt->prog_one->replay() &&
           rt->cuda->read_chunk_tokens(&next_f, 1);
      if (ok) rt->cuda->advance_replayed_state(1);
    } else if (replay_ok && rt->step_at(pos)) {
      hal::StepProgram* step_prog = rt->step_at(pos);
      ok = rt->cuda->state_position_ok(pos) && rt->cuda->set_pos(pos) &&
           step_prog->replay() && rt->cuda->read_token(&next_f);
      if (ok) rt->cuda->advance_replayed_state(1);
    } else {
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(token));
      in.push_back(encode_i64(pos));
      rt->add_steer(in);
      rt->cuda->set_pos(pos);
      auto res = rt->exec->execute(rt->plan, rt->snap, in);
      ok = bool(res) && !res->outputs.empty() &&
           res->outputs[0].size() >= sizeof(float);
      if (ok) next_f = *reinterpret_cast<const float*>(res->outputs[0].data());
    }
    if (nvtx_enabled()) nvtxRangePop();
    if (!ok) {
      std::cerr << "[spine] constrained step failed\n";
      return 0;
    }
    if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
    const int64_t next = int64_t(next_f);
    if (next < 0) return 0;  // the mask allowed nothing (the grammar is stuck)
    tokens[0] = next;
    t_first = std::chrono::steady_clock::now();
    step = 1;
  } else {
    // An unconstrained call must not replay a previous call's grammar mask.
    rt->cuda->clear_argmax_mask();
  }

  const uint32_t chunk = rt->cuda->decode_chunk();
  // MTP speculative decoding: a model with the tower and a session whose state
  // set carries it runs the draft/verify loop instead of the plain step.
  MtpRuntime* mtp_rt = nullptr;
  bool use_mtp = false;
  if (!masked && session && !gc_on &&
      !(session->style_layer >= 0 && !session->style_vector.empty()) &&
      mtp_enabled(m) && mtp_cfg_ok(m) &&
      kv_session_publish_states(m, *session)) {
    mtp_rt = get_mtp_runtime(m, n_ctx, *session);
    const bool ready = (pos == 0 && step == 0)
                           ? mtp_session_boot_ok(m, *session)
                           : mtp_session_ready(m, *session, pos, pos - 1);
    use_mtp = mtp_rt && ready;
  }
  // §10: a recipe with recurrent state runs the speculative program too, but
  // only under a mode that resolves to auto (spec_enabled_for): its verifies
  // are tentative and resolved by the run length, and its draft length is the
  // shadow gate's decision, never a fixed cap.
  if (masked) {
    // the masked single step above already produced the call's one token
  } else if (use_mtp) {
    step = run_mtp_greedy_steps(m, *session, *mtp_rt, n_ctx, token, pos, tokens,
                                step, on_emit, &t_first);
  } else if (ir_program_enabled() && rt->program.valid && !gc_on &&
             rt->program.speculative && spec_enabled_for(m)) {
    // The speculative program drives the loop. Its proposals are verified,
    // never trusted, so the token stream is the plain loop's. The drafter is
    // seeded with the session's filled history (the prompt plus the tokens fed
    // since), which is the sequence this call continues; a non-session caller
    // has no history and uses the runtime's own cache, published into a local
    // identity (no implicit fallback: a session caller always passes its own).
    planner::KvCacheSession local;
    planner::KvCacheSession* kv = session;
    if (!kv) {
      rt->cuda->publish_cache(local);
      kv = &local;
    }
    step = run_spec_program_steps(m, *rt, rt->program, token, pos, tokens, step,
                                  *kv, kv->filled_tokens, &t_first, nullptr,
                                  on_emit);
  } else if (ir_program_enabled() && rt->program.valid) {
    // The lowered boom.program drives the loop; each step node is the captured
    // StepProgram replay (or the executor dispatch when nothing was captured).
    step = run_program_steps(m, n_ctx, *rt, rt->program, token, pos, tokens,
                             step, &t_first, on_emit);
  } else if (replay_ok && chunk > 1 && !gc_on) {
    // Replay one captured k-step chunk: stage the carry token and the k
    // positions on the graph's stream, launch once, then read the k tokens in
    // one D2H. The device feeds each step's token to the next, so the host
    // touches the device once per chunk instead of once per step.
    float carry = float(start_token);
    std::vector<uint64_t> positions(chunk);
    std::vector<float> out(chunk);
    while (step < tokens.size()) {
      for (uint32_t j = 0; j < chunk; ++j) positions[j] = pos + j;
      const std::string name = "decode_chunk_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(name.c_str());
      if (!rt->cuda->state_position_ok(pos) ||
          !rt->cuda->stage_chunk(*rt->prog, carry, positions) ||
          !rt->prog->replay() ||
          !rt->cuda->read_chunk_tokens(out.data(), chunk)) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] chunk at step " << step << " failed\n";
        break;
      }
      rt->cuda->advance_replayed_state(chunk);
      if (nvtx_enabled()) nvtxRangePop();
      bool stopped = false;
      for (uint32_t j = 0; j < chunk && step < tokens.size(); ++j) {
        const int64_t next = int64_t(out[j]);
        if (next < 0) { stopped = true; break; }
        if (emit_take(on_emit, &next, 1) == 0) { stopped = true; break; }
        tokens[step] = next;
        carry = out[j];
        ++pos;
        ++step;
        if (step == 1) t_first = std::chrono::steady_clock::now();
      }
      if (stopped) break;
    }
  } else if (replay_ok) {
    // Replay the cached captured step: stage the position, launch the graph, read
    // the winning token back from the persistent device slot. The synchronous D2H
    // read also drains the graph stream before the next step.
    for (; step < tokens.size(); ++step) {
      const std::string step_name = "decode_step_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(step_name.c_str());
      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, 1) ||
            !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
          if (nvtx_enabled()) nvtxRangePop();
          std::cerr << "[spine] step " << step << " kv gc failed\n";
          break;
        }
      }
      rt->cuda->set_pos(pos);
      hal::StepProgram* step_prog = rt->step_at(pos);
      if (!step_prog || !rt->cuda->state_position_ok(pos) ||
          !step_prog->replay()) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] step " << step << " graph replay failed\n";
        break;
      }
      rt->cuda->advance_replayed_state(1);
      float next_f = -1.0f;
      if (!rt->cuda->read_token(&next_f)) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] step " << step << " token read failed\n";
        break;
      }
      if (nvtx_enabled()) nvtxRangePop();
      const int64_t next = int64_t(next_f);
      if (next < 0) break;
      if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
      if (emit_take(on_emit, &next, 1) == 0) break;
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
      if (step == 0) t_first = std::chrono::steady_clock::now();
    }
  } else {
    // Fallback: per-step executor dispatch (capture disabled or failed).
    for (; step < tokens.size(); ++step) {
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(token));
      in.push_back(encode_i64(pos));
      rt->add_steer(in);

      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, 1) ||
            !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
          std::cerr << "[spine] step " << step << " kv gc failed\n";
          break;
        }
      }
      // Stage the position into the device slot read by RoPE / KV-append /
      // attention (Phase 3.2 B4 / CUDA Graphs): the kernels read it in-kernel.
      rt->cuda->set_pos(pos);

      // NVTX step marker: brackets one decode step so nsys can isolate the
      // steady-state per-token window (instead of dividing whole-run totals).
      const std::string step_name = "decode_step_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(step_name.c_str());
      auto res = rt->exec->execute(rt->plan, rt->snap, in);
      if (nvtx_enabled()) nvtxRangePop();
      if (!res || res->outputs.empty()) {
        if (!res)
          std::cerr << "[spine] step " << step << " execute failed: "
                    << res.error().message << "\n";
        else
          std::cerr << "[spine] step " << step << " no outputs\n";
        break;
      }
      const sx::Bytes& arg = res->outputs[0];
      if (arg.size() < sizeof(float)) {
        std::cerr << "[spine] step " << step << " argmax too small: "
                  << arg.size() << " < " << sizeof(float) << "\n";
        break;
      }
      const int64_t next = int64_t(*reinterpret_cast<const float*>(arg.data()));
      if (next < 0) break;
      if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
      if (emit_take(on_emit, &next, 1) == 0) break;
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
      if (step == 0) t_first = std::chrono::steady_clock::now();
    }
  }

  if (session && gc_on) rt->cuda->publish_cache(*session);

  if (gen_timing) {
    using ms = std::chrono::duration<double, std::milli>;
    const auto t_loop1 = std::chrono::steady_clock::now();
    const double plan_ms = ms(t_loop0 - t_plan0).count();
    const double loop_ms = ms(t_loop1 - t_loop0).count();
    const double first_ms = ms(t_first - t_loop0).count();
    const double rest_ms = loop_ms - first_ms;
    std::cerr << "[cuda-timing] plan " << plan_ms << " ms | decode " << loop_ms
              << " ms / " << step << " steps ("
              << (loop_ms > 0 ? step * 1000.0 / loop_ms : 0.0)
              << " tok/s) | first " << first_ms << " ms | steady "
              << (rest_ms > 0 && step > 1 ? (step - 1) * 1000.0 / rest_ms : 0.0)
              << " tok/s (excl plan+first)\n";
  }
  return step;
}


// RAII: install `rec` as this thread's plan recorder for the scope, so an early
// return cannot leave a dangling recorder installed.
struct RecorderScope {
  explicit RecorderScope(planner::PlanRecorder* rec) { planner::set_thread_recorder(rec); }
  ~RecorderScope() { planner::set_thread_recorder(nullptr); }
  RecorderScope(const RecorderScope&) = delete;
  RecorderScope& operator=(const RecorderScope&) = delete;
};


static const char* arch_name(ModelArch a) {
  // The plan records' architecture label. Qwen3.5 gets its own name; the
  // Qwen3.6-MoE label stays "qwen2" so existing recorded plans keep it.
  return a == ModelArch::Gemma4  ? "gemma4"
         : a == ModelArch::Qwen35 ? "qwen35"
                                  : "qwen2";
}


// The device a record was taken on, for the record's `device` line. Part of the
// record is device-dependent (the decode-attention split-KV grid is sized from
// the SM count), so a stored record has to carry which GPU produced it. Queried
// here because this is the translation unit that owns the CUDA context.
static std::string device_identity() {
  int dev = 0;
  cudaDeviceProp p{};
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaGetDeviceProperties(&p, dev) != cudaSuccess)
    return "unknown";
  char buf[288];
  std::snprintf(buf, sizeof buf, "%s sm %d cc %d.%d", p.name,
                p.multiProcessorCount, p.major, p.minor);
  return buf;
}


// One decode step through the executor, with the same device-slot staging the
// non-captured generate_spine_cuda loop does. Returns false when the step failed
// (the caller stops and keeps whatever was recorded so far).
static bool decode_step_through_executor(DecodeRuntime& rt, uint64_t token, uint64_t pos,
                                  int64_t* next_out) {
  const std::vector<sx::Bytes> in{encode_i64(token), encode_i64(pos)};
  // The device Embedding reads the token id from the persistent token slot, not
  // from the host graph input (Phase 3.2 B4). Every generate loop seeds it
  // before its first step; a recorder that skipped the seed made step 0 read
  // whatever the pooled slot last held, which is another model's f32 when two
  // models are recorded in one process.
  if (!rt.cuda->seed_token(token)) return false;
  rt.cuda->set_pos(pos);
  auto res = rt.exec->execute(rt.plan, rt.snap, in);
  if (!res || res->outputs.empty()) return false;
  const sx::Bytes& arg = res->outputs[0];
  if (arg.size() < sizeof(float)) return false;
  *next_out = int64_t(*reinterpret_cast<const float*>(arg.data()));
  return true;
}


std::string cuda_device_identity() { return device_identity(); }


std::optional<planner::PlanRunRecord> record_decode_plan(const Gemma4Model& m,
                                                         uint64_t n_ctx,
                                                         uint64_t steps) {
  return record_decode_plan(m, n_ctx, steps, GraphTransform{});
}


std::optional<planner::PlanRunRecord> record_decode_plan(
    const Gemma4Model& m, uint64_t n_ctx, uint64_t steps,
    const GraphTransform& transform) {
  // Deliberately not get_decode_runtime: that runtime is captured, and a
  // captured step replays as a single graph launch with no executor walk, so
  // there would be no per-step kernels to record.
  if (!ensure_device_ready(m)) return std::nullopt;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  auto rt = build_decode_runtime(m, n_ctx, &transform);
  if (!rt) return std::nullopt;
  if (tune_resolution_failed("record decode plan")) return std::nullopt;

  planner::PlanRecorder rec;
  RecorderScope scope(&rec);
  rec.set_run(arch_name(m.config.arch), "decode", n_ctx, steps, rt->plan.plan_id,
              rt->plan.model_fingerprint, planner::backend_tag_name(
                                              planner::BackendTag::Sonic));
  rec.set_device(device_identity());

  int64_t token = 0;
  for (uint64_t step = 0; step < steps; ++step) {
    if (!decode_step_through_executor(*rt, uint64_t(token), step, &token)) break;
    if (token < 0) break;  // model-empty: no further step to record
  }
  return rec.finish();
}


std::optional<planner::PlanRunRecord> record_prefill_plan(const Gemma4Model& m,
                                                          uint64_t n) {
  return record_prefill_plan(m, n, GraphTransform{});
}


std::optional<planner::PlanRunRecord> record_prefill_plan(
    const Gemma4Model& m, uint64_t n, const GraphTransform& transform) {
  if (n == 0) return std::nullopt;
  if (!ensure_device_ready(m)) return std::nullopt;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  GraphIr ir = emit_prefill_ir(recipe_for(m), n);
  // The same mmq fusion the prefill segments use, under the same conditions, so
  // the recorded steps are the ones a real prefill segment would run.
  planner::Graph graph = lower_graph(
      ir, planner::IrPassPhase::Prefill,
      quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
          n >= uint64_t(quant::cuda::mmq_min_n()),
      /*dynamic_extent=*/0, /*skip_kv_append_fusion=*/false,
      /*fuse_silu_mul=*/
      numerics_profile() == NumericsProfile::Standard);
  // After every graph-level pass (plan.h: GraphTransform).
  if (transform) transform(graph);
  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap) return std::nullopt;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) return std::nullopt;

  // A prefill segment is one batched pass over the whole [n, dim] activation, so
  // it executes as a single step whose launches are the segment's kernels. The
  // cache has to be large enough to hold the run without wrapping a sliding
  // window: size it to the longest ring the model declares (and at least n), so
  // the segment lands in a straight, wrap-free run exactly as a real one must.
  uint64_t n_ctx = n;
  for (uint32_t l = 0; l < m.config.n_layer_kv(); ++l)
    n_ctx = std::max<uint64_t>(n_ctx, m.config.layer_config(l).sliding_window);
  planner::SonicCudaBackend cuda(kv_cache_spec(m.config), graph, n_ctx);
  cuda.bind_model(m);
  planner::SonicBackend cpu(m, graph);
  planner::RuntimeExecutor exec(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, &cuda}});
  route_host_tasks(exec, *plan, cpu);

  planner::PlanRecorder rec;
  RecorderScope scope(&rec);
  rec.set_run(arch_name(m.config.arch), "prefill", 0, n, plan->plan_id,
              plan->model_fingerprint,
              planner::backend_tag_name(planner::BackendTag::Sonic));
  rec.set_device(device_identity());

  // Token ids are staged into the device slot the batched Embedding reads; the
  // ids themselves do not affect the plan (only the [n, dim] shapes do).
  const std::vector<uint64_t> prompt(n, 0);
  cuda.set_prefill_tokens(prompt);
  cuda.set_pos(0);
  const std::vector<sx::Bytes> in{encode_tokens(prompt), encode_i64(0)};
  (void)exec.execute(*plan, *snap, in);
  return rec.finish();
}


// The CUDA residual read (plan.h): one prefill segment over a throwaway cache,
// the same lowering and kernels generation's segments use, whose graph stops at
// `layer` so the segment's output is that layer's residual rows.
bool capture_residual_spine_cuda(const Gemma4Model& m,
                                 std::span<const uint64_t> tokens, int64_t layer,
                                 std::span<float> out) {
  if (m.weights.blocks.empty() || tokens.empty()) return false;
  if (layer < 0 || uint64_t(layer) >= m.weights.blocks.size()) {
    std::cerr << "[residual-cuda] layer " << layer << " outside the model ("
              << m.weights.blocks.size() << " blocks)\n";
    return false;
  }
  const uint64_t n = tokens.size();
  const uint64_t d = m.config.embedding_length;
  const uint64_t chunk = m.config.sliding_window > 0
                             ? m.config.sliding_window
                             : kDefaultPrefillChunk;
  if (n > chunk) {
    std::cerr << "[residual-cuda] " << n
              << " tokens do not fit one wrap-free segment (" << chunk << ")\n";
    return false;
  }
  if (out.size() < n * d) {
    std::cerr << "[residual-cuda] output too small: " << out.size() << " < "
              << n * d << "\n";
    return false;
  }
  for (uint64_t t : tokens)
    if (t >= m.config.vocab_size) return false;
  if (!ensure_device_ready(m)) return false;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  GraphIr ir = emit_prefill_ir(recipe_for(m), n, /*dynamic_extent=*/false,
                               /*steer_layer=*/-1, /*stop_layer=*/layer);
  planner::Graph graph = lower_graph(
      ir, planner::IrPassPhase::Prefill,
      quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
          n >= uint64_t(quant::cuda::mmq_min_n()),
      /*dynamic_extent=*/0, /*skip_kv_append_fusion=*/false,
      /*fuse_silu_mul=*/numerics_profile() == NumericsProfile::Standard);
  if (graph.nodes.empty()) return false;
  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap) return false;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) return false;
  // A straight, wrap-free run big enough for the segment on every cache.
  uint64_t n_ctx = n;
  for (uint32_t l = 0; l < m.config.n_layer_kv(); ++l)
    n_ctx = std::max<uint64_t>(n_ctx, m.config.layer_config(l).sliding_window);
  planner::SonicCudaBackend cuda(kv_cache_spec(m.config), graph, n_ctx);
  cuda.bind_model(m);
  planner::SonicBackend cpu(m, graph);
  planner::RuntimeExecutor exec(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, &cuda}});
  route_host_tasks(exec, *plan, cpu);
  if (!cuda.set_prefill_tokens(tokens) || !cuda.set_pos(0)) return false;
  const std::vector<sx::Bytes> in{encode_tokens(tokens), encode_i64(0)};
  auto res = exec.execute(*plan, *snap, in, /*segment_extent=*/n);
  if (!res || res->outputs.empty()) return false;
  const sx::Bytes& hidden = res->outputs[0];
  if (hidden.size() < n * d * sizeof(float)) return false;
  std::memcpy(out.data(), hidden.data(), n * d * sizeof(float));
  return true;
}
#endif


#ifndef SONICBOOM_USE_CUDA

uint64_t generate_spine_cuda(const Gemma4Model&, uint64_t, uint64_t,
                             std::span<int64_t>, uint64_t,
                             std::span<const uint8_t>,
                             planner::KvCacheSession*, const EmitHook*) {
  return 0;  // built without CUDA: no device spine is available
}


uint64_t spec_generate_spine_cuda(const Gemma4Model&, uint64_t, uint64_t,
                                  std::span<int64_t>, uint64_t, const char*,
                                  planner::KvCacheSession*) {
  return 0;  // built without CUDA: no speculative loop to run
}


bool warmup_spine_cuda(const Gemma4Model&, uint64_t,
                       planner::KvCacheSession*) {
  return false;  // built without CUDA: there is no runtime to build
}


bool resolve_tune_for_model(const Gemma4Model&) {
  return true;  // built without CUDA: there are no device choices to resolve
}


bool ensure_device_ready(const Gemma4Model&) {
  return true;  // built without CUDA: there is no device to initialize
}


bool kv_session_allocate(const Gemma4Model&, planner::KvCacheSession&,
                         uint64_t) {
  return false;  // built without CUDA: no device cache to allocate
}


bool kv_session_allocate_capacity(const Gemma4Model&,
                                  planner::KvCacheSession&, uint64_t, uint64_t,
                                  bool) {
  return false;  // built without CUDA: no device cache to allocate
}


bool decode_steps_spine_cuda(const Gemma4Model&, std::span<const uint64_t>,
                             uint64_t, planner::KvCacheSession&,
                             std::span<int64_t>) {
  return false;  // built without CUDA: no device spine to run
}


bool verify_step_spine_cuda(const Gemma4Model&, std::span<const uint64_t>,
                            uint64_t, planner::KvCacheSession&,
                            std::span<int64_t>) {
  return false;  // built without CUDA: no device spine to run
}


bool verify_step_forced_cuda(const Gemma4Model&, std::span<const uint64_t>,
                             uint64_t, planner::KvCacheSession&,
                             std::span<int64_t>) {
  return false;  // built without CUDA: no device spine to run
}


bool spec_step_spine_cuda(const Gemma4Model&, uint64_t,
                          std::span<const uint64_t>, planner::KvCacheSession&,
                          std::span<int64_t>, uint64_t*) {
  return false;  // built without CUDA: no device spine to run
}


bool kv_read_rows_cuda(const planner::KvCacheSession&, uint32_t, bool,
                       uint64_t, uint64_t, std::span<float>) {
  return false;  // built without CUDA: there is no device cache to read
}


void release_session_runtimes(const Gemma4Model&, uint64_t, uint64_t) {}

bool kv_session_publish_states(const Gemma4Model&, planner::KvCacheSession&) {
  return false;  // built without CUDA: there is no device state to publish
}

bool verify_resolve_states(const Gemma4Model&, planner::KvCacheSession&,
                           uint64_t) {
  return true;  // built without CUDA: there is no tentative scan to resolve
}

DevicePoolStats device_pool_stats() { return DevicePoolStats{}; }


std::optional<planner::PlanRunRecord> record_decode_plan(const Gemma4Model&,
                                                         uint64_t, uint64_t) {
  return std::nullopt;  // built without CUDA: nothing launches
}


std::optional<planner::PlanRunRecord> record_decode_plan(const Gemma4Model&,
                                                         uint64_t, uint64_t,
                                                         const GraphTransform&) {
  return std::nullopt;  // built without CUDA: nothing launches
}


std::optional<planner::PlanRunRecord> record_prefill_plan(const Gemma4Model&,
                                                          uint64_t) {
  return std::nullopt;  // built without CUDA: nothing launches
}


std::optional<planner::PlanRunRecord> record_prefill_plan(const Gemma4Model&,
                                                          uint64_t,
                                                          const GraphTransform&) {
  return std::nullopt;  // built without CUDA: nothing launches
}


std::string cuda_device_identity() { return "unknown"; }


bool capture_residual_spine_cuda(const Gemma4Model&, std::span<const uint64_t>,
                                 int64_t, std::span<float>) {
  return false;  // built without CUDA: no device prefill to read
}

#endif



}  // namespace sonicboom::model
