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


// The positions the recurrent-state checkpoints are written at, and the grid
// the reuse rule resolves a continuation on: the sliding window, or the
// default segment size. It is deliberately not the session's segment size.
// The memory-budget planner may raise a session's prefill segment to 4096
// tokens when the device has room, and a memory decision must not change which
// positions a later request can resume from — the grid accepted_reuse_len and
// the checkpoint fallback already resolve on this figure, so a checkpoint
// saved anywhere else would only be rejected on restore. A segment that ends
// off this grid (a short tail) is still skipped; one that ends on it is a
// position a replay can resume from.
static uint64_t reuse_checkpoint_grid(const Gemma4Config& cfg) {
  return cfg.sliding_window > 0 ? cfg.sliding_window : kDefaultPrefillChunk;
}


// The prefill segment cache is a runtime feature (plan_cache), so it can be
// ablated with SONICBOOM_FEATURE_DISABLE=plan_cache; the historical
// SONICBOOM_PLAN_CACHE=0 remains as its alias.
static bool plan_cache_enabled() {
  return runtime::feature_enabled(runtime::Feature::PlanCache);
}


// SONICBOOM_REPRO_PREFILL=decode runs a prompt through the row-invariant verify
// graph in chunks of at most kMaxVerifyRows rows instead of the batched prefill
// graph, so its KV is written by exactly the arithmetic a plain decode step
// uses at each position. A full prefill and a prefix-reuse suffix then produce
// the same KV row for a shared position, which the batched prefill cannot
// guarantee (a position computed inside a multi-token segment differs from the
// one-token segment a reuse boundary can leave). Opt-in: the batched path is
// the default because it is far faster. Requires a session (the reuse identity
// is a property of the session cache); without one the normal prefill runs.
static bool repro_prefill_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_REPRO_PREFILL");
    return e && std::string_view(e) == "decode";
  }();
  return v;
}


// SONICBOOM_PREFILL_EFFECTS=0 plans every prefill segment as a segment whose
// output is read: each one ends at the residual stream and the final row is
// taken from whichever segment ran last. Default (unset, any other value): a
// segment whose output nobody reads declares the "effects" consumer and is
// planned for its cache writes alone (compiler/BoomPasses.h).
static bool prefill_effects_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_PREFILL_EFFECTS");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
}


// SONICBOOM_PREFILL_SPLIT_LAST = auto | on | off (see prefill_split.h for the
// policy). `auto` applies the static rule, `on` splits a final segment of at
// least two batched segments regardless of the block count and `off` keeps the
// pre-round plan.
static detail::SplitLastMode prefill_split_last_mode() {
  static const detail::SplitLastMode v = [] {
    const char* e = std::getenv("SONICBOOM_PREFILL_SPLIT_LAST");
    if (!e) return detail::kPrefillSplitDefault;
    const std::string_view s(e);
    if (s == "on") return detail::SplitLastMode::On;
    if (s == "off") return detail::SplitLastMode::Off;
    return detail::kPrefillSplitDefault;  // "auto", or an unrecognized value
  }();
  return v;
}


// Prefill a prompt longer than one chunk by completing one layer for every
// chunk before the next layer starts, activations passing through a host
// residual buffer. The expert pool then sees one layer's routing at a time, so
// the union of its experts is fetched once per layer instead of once per
// chunk. Chunk-major stays the reference: it is the fallback (dense recipes,
// shared K/V, steering, reproduction mode) and the comparison in the tests.
// Auto enables it only while the pool streams (a resident pool has nothing to
// fetch); SONICBOOM_CLO_LAYER_MAJOR=0 forces it off and =1 forces it on.
static planner::expert_pool_policy::LayerMajorMode layer_major_mode() {
  static const auto v = [] {
    return planner::expert_pool_policy::parse_layer_major_mode(
        std::getenv("SONICBOOM_CLO_LAYER_MAJOR"));
  }();
  return v;
}


static bool cuda_graph_prefill_enabled() {
  return runtime::feature_enabled(runtime::Feature::CudaGraphPrefill);
}


static bool capture_reuse_enabled() {
  return runtime::feature_enabled(runtime::Feature::CaptureReuse);
}



// ---------------------------------------------------------------------------
// Prefill + decode (CUDA spine). Same token-stream contract as the CPU
// generate_prefill_spine, but the prefill fills the device-resident KV caches
// (SonicCudaBackend::prefill: batched f32 matmul + flash attention) and the
// decode runs through the CUDA spine loop. lm_head uses the CUDA backend so the
// first-token logits match the device spine's lm-head arithmetic.
// ---------------------------------------------------------------------------
// Env-gated logit dump (C.4 isolation measurement). When SONICBOOM_DUMP_LOGITS
// is set, the decode graph is built non-greedy (Softcap output) so each step's
// softcapped logits reach the host, and the top-2 (with their logits) are
// appended to SONICBOOM_DUMP_LOGITS_FILE (default stderr). Argmax(softcapped) ==
// Argmax(raw), so the token stream is unchanged — this is measurement only.
static void dump_logits_top2(const char* file, uint64_t step, uint64_t pos,
                             std::span<const float> logits) {
  int64_t i1 = -1, i2 = -1;
  float l1 = -INFINITY, l2 = -INFINITY;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (v > l1) {
      l2 = l1;
      i2 = i1;
      l1 = v;
      i1 = int64_t(i);
    } else if (v > l2) {
      l2 = v;
      i2 = int64_t(i);
    }
  }
  FILE* f = file ? std::fopen(file, "a") : stderr;
  if (!f) f = stderr;
  std::fprintf(f,
               "[dump-logits] step=%llu pos=%llu top1=%lld logit1=%.6f top2=%lld "
               "logit2=%.6f diff=%.6f\n",
               (unsigned long long)step, (unsigned long long)pos, (long long)i1,
               double(l1), (long long)i2, double(l2), double(l1 - l2));
  if (file && f != stderr) std::fclose(f);
}


// The cached non-greedy one-row runtime for the repro prefill's final token
// (see g_repro_eval_runtimes). Registered under the session's cache identity,
// so release_session_runtimes drops it with the set.
static DecodeRuntime* get_repro_eval_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_repro_eval_runtimes.find(key);
    if (it != g_repro_eval_runtimes.end()) return it->second.get();
  }
  auto rt = build_eval_runtime(m, n_ctx, /*raw_logits=*/false, &session);
  if (!rt) return nullptr;
  if (tune_resolution_failed("eval runtime")) return nullptr;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_repro_eval_runtimes.find(key);
  if (it != g_repro_eval_runtimes.end()) return it->second.get();
  DecodeRuntime* raw = rt.get();
  g_repro_eval_runtimes.emplace(key, std::move(rt));
  return raw;
}


// B1: prefill in decode arithmetic (SONICBOOM_REPRO_PREFILL=decode).
//
// The prompt's tokens 0..n-2 are written to the session cache by the same
// row-invariant verify graph the speculative decoder verifies with, in chunks
// of at most kMaxVerifyRows rows at absolute positions start_pos+off. Row i of
// a chunk is bit-identical to a plain decode step at that position (the B3
// contract), so the cache state is exactly what a chain of decode steps writes
// — independent of how the prompt is split into chunks, of where a reuse
// boundary falls, and of the model's batch kernels. The final prompt token runs
// one non-greedy decode step, which is where the caller's logits (and the first
// sampled token) come from.
//
// Returns false on failure. `logits` (vocab floats, softcapped) and `first` are
// only meaningful on success.
static bool prefill_in_decode_arithmetic(
    const Gemma4Model& m, std::span<const uint64_t> prompt, uint64_t start_pos,
    planner::KvCacheSession& session, uint64_t n_ctx,
    std::span<const uint8_t> sample_mask, std::vector<float>& logits,
    std::span<float> logits_out, int64_t& first) {
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true))
    std::cerr << "[prefill-cuda] repro prefill: token rows through the verify "
                 "graph (decode arithmetic)\n";
  const uint64_t n = prompt.size();
  const uint64_t vocab = m.config.vocab_size;
  if (n == 0 || logits.size() < vocab) return false;
  const bool masked = !sample_mask.empty();
  // A verify chunk must be a wrap-free run inside the sliding-window ring, the
  // same constraint the verify step observes.
  const uint64_t ring = m.config.sliding_window > 0 ? m.config.sliding_window
                                                    : kDefaultPrefillChunk;
  const uint64_t prefix = n - 1;
  // The repro path's chunk width is pinned to the width it was introduced
  // with (not derived from the verify envelope), so its chunking — and the
  // graphs it builds — do not move when the envelope widens.
  constexpr uint64_t kReproChunkRows = 16;
  for (uint64_t off = 0; off < prefix;) {
    const uint64_t pos = start_pos + off;
    uint64_t rows = std::min<uint64_t>(kReproChunkRows, prefix - off);
    if (m.config.sliding_window > 0) rows = std::min(rows, ring - pos % ring);
    if (rows < 2) {
      // One row: the plain decode step is the row-invariant arithmetic here.
      std::vector<int64_t> one(1, -1);
      if (!decode_steps_spine_cuda(m, prompt.subspan(off, 1), pos, session, one))
        return false;
      off += 1;
      continue;
    }
    VerifyRuntime* rt =
        get_repro_verify_runtime(m, n_ctx, int(rows), session);
    if (!rt) return false;
    const bool replay_ok =
        rt->prog && rt->cuda->capture_resources_ok(session.cache_id);
    if (replay_ok) {
      if (!rt->cuda->stage_prefill_tokens(*rt->prog,
                                          prompt.subspan(off, rows)) ||
          !rt->cuda->stage_verify_pos(*rt->prog, pos, int(rows)) ||
          !rt->prog->replay() || !rt->prog->sync())
        return false;
    } else {
      if (!rt->cuda->set_prefill_tokens(prompt.subspan(off, rows)) ||
          !rt->cuda->set_verify_pos(pos, int(rows)))
        return false;
      std::vector<sx::Bytes> in{encode_i64(0), encode_i64(pos)};
      rt->add_steer(in);
      auto res = rt->exec->execute(rt->plan, rt->snap, in);
      if (!res) return false;
      // The readback-free path has no natural completion point of its own;
      // the last chunk's KV must be visible to the decode step below.
      if (!rt->cuda->synchronize()) return false;
    }
    off += rows;
  }

  // Final prompt token: one non-greedy decode step on the session cache. Its
  // KV row is the plain decode step's row at that position, and its output is
  // the prompt's final softcapped logits (the same values lm_head hands the
  // batched path).
  DecodeRuntime* eval = get_repro_eval_runtime(m, n_ctx, session);
  if (!eval) return false;
  const uint64_t last_pos = start_pos + n - 1;
  if (!eval->cuda->seed_token(prompt[size_t(n - 1)]) ||
      !eval->cuda->set_pos(last_pos))
    return false;
  std::vector<sx::Bytes> in{encode_i64(prompt[size_t(n - 1)]),
                            encode_i64(last_pos)};
  eval->add_steer(in);
  auto res = eval->exec->execute(eval->plan, eval->snap, in);
  if (!res || res->outputs.empty()) return false;
  const sx::Bytes& lo = res->outputs[0];
  if (lo.size() < vocab * sizeof(float)) return false;
  std::memcpy(logits.data(), lo.data(), vocab * sizeof(float));
  if (!logits_out.empty())
    std::copy(logits.begin(), logits.end(), logits_out.begin());
  first = masked ? nn::argmax_masked(logits, sample_mask) : nn::argmax(logits);
  return first >= 0;
}


// Shared prefill + decode body. `prompt` is the tokens to actually prefill
// (already the suffix when prefix reuse skipped a shared prefix); `session`, when
// non-null, is the persistent prefix-cache session this run adopts/publishes its
// device cache to. The full prompt prefill (generate_prefill_spine_cuda) passes
// null; the prefix-reuse path passes the live session.
static uint64_t prefill_decode_cuda_impl(
    const Gemma4Model& m, std::span<const uint64_t> prompt, uint64_t start_pos,
    std::span<int64_t> tokens, uint64_t n_ctx, bool use_prefill,
    planner::KvCacheSession* session, std::span<const uint64_t> history,
    std::span<const uint8_t> sample_mask, std::span<float> logits_out,
    const std::vector<planner::GdnStateSnapshot>* restore_state = nullptr,
    bool reset_state = false) {
  if (!ensure_device_ready(m)) return 0;
  if (m.weights.blocks.empty() || prompt.empty() || tokens.empty()) return 0;
  if (n_ctx == 0) n_ctx = start_pos + prompt.size() + tokens.size();
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[prefill-cuda] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }
  if (spec_reckless_unsupported()) {
    std::cerr << "[spec] reckless mode is unsupported under the strict "
                 "numerics profile\n";
    return 0;
  }
  // The first generate call of a guarded recipe announces what the loop gives
  // up for it.
  if (model_has_routed_experts(m) || model_has_recurrent_state(m))
    log_plain_loop(m);
  // The final logits exist only on the attention prefill path (lm_head over the
  // last hidden column); the per-token reference graph emits an argmax only.
  if (!logits_out.empty() &&
      (logits_out.size() < m.config.vocab_size || !use_prefill)) {
    std::cerr << "[prefill-cuda] prefill logits requested on a path that "
                 "cannot produce them\n";
    return 0;
  }

  const bool gen_timing = std::getenv("SONICBOOM_GEN_TIMING") != nullptr;
  const bool dump_logits = std::getenv("SONICBOOM_DUMP_LOGITS") != nullptr;
  const char* dump_logits_file = std::getenv("SONICBOOM_DUMP_LOGITS_FILE");
  // Host-side phase breakdown for the prefill host-overhead investigation (step
  // 1). Opt-in via SONICBOOM_PREFILL_PHASE_TIMING: each Phase prints its wall ms
  // on destruction and (when SONICBOOM_NVTX is set) brackets the region with an
  // NVTX range of the same name so nsys attributes cudaMalloc/cudaMemcpy/
  // cudaLaunchKernel host time to the phase. Measurement only — OFF by default.
  const bool phase_timing = std::getenv("SONICBOOM_PREFILL_PHASE_TIMING") != nullptr;
  struct Phase {
    const char* name;
    bool report;
    std::chrono::steady_clock::time_point t0;
    Phase(const char* n, bool rep)
        : name(n), report(rep), t0(std::chrono::steady_clock::now()) {
      if (nvtx_enabled()) nvtxRangePushA(n);
    }
    ~Phase() {
      if (nvtx_enabled()) nvtxRangePop();
      if (report) {
        using ms = std::chrono::duration<double, std::milli>;
        std::cerr << "[phase] " << name << " "
                  << ms(std::chrono::steady_clock::now() - t0).count() << " ms\n";
      }
    }
  };
  // Decode runtime. The normal path reuses the cached greedy runtime (and its
  // captured decode step) keyed by (model, n_ctx); the logit-dump path builds a
  // non-greedy throwaway runtime because it must reach the full softcapped logits
  // on the host (argmax(softcapped) == argmax(raw), so only measurement differs).
  DecodeRuntime* rt = nullptr;
  std::unique_ptr<DecodeRuntime> dump_rt;
  if (!dump_logits) {
    Phase _p("prefill:get_decode_runtime", phase_timing);
    rt = get_decode_runtime(m, n_ctx, session);
    if (!rt) return 0;
    // V2: with SONICBOOM_SPEC unset, settle the loop shape (probe or cached
    // ratio) before the prefill/loop below reads rt->program.
    Phase _pp("prefill:spec_probe", phase_timing);
    rt = spec_resolve_probe(m, rt, n_ctx, start_pos, session);
    if (!rt) return 0;
  } else {
    Phase _p("prefill:build_decode_graph", phase_timing);
    dump_rt = build_eval_runtime(m, n_ctx, /*raw_logits=*/false, session);
    if (!dump_rt) return 0;
    if (tune_resolution_failed("prefill eval runtime")) return 0;
    rt = dump_rt.get();
  }
  const bool gc_on = rt->cuda->kv_gc_enabled();
  if (gc_on) {
    if (session) rt->cuda->publish_cache(*session);
    if (start_pos == 0) rt->cuda->kv_gc_reset_request();
  }
  // Either stage this call's grammar mask or make sure a previous call's mask
  // cannot leak into this one. The prefill branch samples on the host (masked
  // argmax below); the per-token reference branch goes through the backend's
  // Argmax, which reads the device mask.
  if (masked && !use_prefill) {
    if (!rt->cuda->set_argmax_mask(sample_mask)) {
      std::cerr << "[prefill-cuda] sample mask upload failed\n";
      return 0;
    }
  } else if (!masked) {
    rt->cuda->clear_argmax_mask();
  }
  const planner::ResourceSnapshot& snap = rt->snap;
  // Cost model for planning a prefill segment graph the first time it is seen
  // (Section C.2's decode runtime is cached; a segment is planned once and then
  // reused from rt->prefills — see segment_for below).
  planner::AnalyticalCpuCostModel cost(snap);

  // Every backend here was constructed against the session's cache; there is no
  // adoption step. A mismatch means the registry handed back a runtime bound to
  // a different set, which must be reported rather than papered over with a
  // post-hoc share_caches (B0.2 forbids that replacement).
  if (session) {
    if (!session->caches || session->cache_id == 0) {
      std::cerr << "[prefill-cuda] session has no KV cache\n";
      return 0;
    }
    if (rt->cuda->cache_id() != session->cache_id) {
      std::cerr << "[prefill-cuda] decode runtime is bound to cache "
                << rt->cuda->cache_id() << ", session owns "
                << session->cache_id << "\n";
      return 0;
    }
  }

  // Section 11: the prefix-reuse caller rolled the recurrent state back to the
  // position it picked (or found none and resets). Restore into the state set
  // of the runtime that will run the segments — a cached greedy runtime, or
  // the dump path's own throwaway one — so the scan resumes where the KV cache
  // does. A model with no recurrent state never gets here.
  if (restore_state || reset_state) {
    const std::shared_ptr<planner::StateSetDev>& st = rt->cuda->states();
    if (!st) {
      std::cerr << "[prefill-cuda] state restore requested, but the runtime "
                   "holds no recurrent state\n";
      return 0;
    }
    if (reset_state) {
      st->reset();
      if (const auto& mh = rt->cuda->mtp_hidden(); mh && mh->valid())
        mh->zero();
    } else if (auto r = st->restore(*restore_state); !r) {
      std::cerr << "[prefill-cuda] state restore failed: " << r.error() << "\n";
      return 0;
    }
  }

  const uint64_t vocab = m.config.vocab_size;
  const uint32_t d = m.config.embedding_length;
  std::vector<float> logits(vocab);

  uint64_t token = 0;
  uint64_t pos = start_pos;
  uint64_t step = 0;

  int64_t first = -1;
  MtpRuntime* mtp_rt = nullptr;
  bool mtp_active = false;
  // SONICBOOM_REPRO_PREFILL=decode replaces the batched segments with the
  // row-invariant verify graph (see prefill_in_decode_arithmetic). It needs a
  // session cache to be meaningful; without one the batched path runs.
  const bool repro_prefill =
      use_prefill && session != nullptr && session->caches &&
      session->cache_id != 0 && repro_prefill_enabled();
  if (repro_prefill) {
    if (!prefill_in_decode_arithmetic(m, prompt, start_pos, *session, n_ctx,
                                      sample_mask, logits, logits_out, first))
      return 0;
    if (dump_logits)
      dump_logits_top2(dump_logits_file, /*step=*/0, start_pos + prompt.size(),
                       std::span<const float>(logits.data(), vocab));
  } else if (use_prefill) {
    // Chunked device-resident prefill: the prompt is processed in segments of
    // `chunk` tokens (the SWA ring size, so a segment is a wrap-free run and the
    // batched kernels' consecutive-slot assumption holds). Each segment runs the
    // batched prefill graph; within a segment the attention reads the segment's
    // own K/V from the batch buffer plus the prior context from the shared KV
    // cache, and the cache append is deferred until every layer — including the
    // shared donors — has read the prior window, so a segment that wraps the SWA
    // ring still attends correctly. Only the last segment's final hidden column
    // feeds lm_head.
    const uint64_t n = prompt.size();
    // Segment size == the KV spec's chunk (see kv_cache_spec): the ring size
    // where the model has a window, the MoE override for a window-less mixture
    // of experts, else the fixed default segment.
    const uint64_t chunk = prefill_chunk_for_session(m.config, session);
    // MTP speculative decoding: the trunk segments capture their residual rows
    // into the tower's hidden buffer and the tower catches up after every
    // segment, so the decode loop continues with the tower at `pos - 1`.
    if (!dump_logits && !masked && !repro_prefill && !restore_state && !gc_on &&
        session && session->caches && session->cache_id != 0 &&
        rt->cuda->states() &&
        rt->cuda->mtp_hidden() && mtp_enabled(m) && mtp_cfg_ok(m) &&
        !rt->steers &&
        !(session->style_layer >= 0 && !session->style_vector.empty()) &&
        kv_session_publish_states(m, *session)) {
      const bool ready =
          (start_pos == 0 && mtp_session_boot_ok(m, *session)) ||
          (start_pos > 0 &&
           mtp_session_ready(m, *session, start_pos, start_pos - 1));
      if (ready) mtp_rt = get_mtp_runtime(m, n_ctx, *session);
      mtp_active = mtp_rt != nullptr;
    }

    // One symbolic plan per shape class (the full chunk; the final segment is
    // usually shorter but stays in the chunk's class and binds its own length
    // at execute time). Each is bound to its own graph but shares the decode
    // backend's KV cache, so prior segments' context is visible. The full-chunk
    // segment is captured into a CUDA Graph (prog) and replayed per non-final
    // segment; the final (possibly shorter) segment runs uncaptured so its
    // hidden column reaches the host through the executor's output path.
    //
    // A segment has two variants per shape class. The final one ends at the
    // residual stream, whose output is read. An interior (non-final) segment's
    // output is read by nobody — the loop reads the final segment's last
    // hidden row — so it declares the "effects" consumer and the compiler
    // keeps only what its cache writes (and recurrent state scans) need. The
    // two are different graphs, so both the segment cache and the per-call
    // segment map key on the class extent with the variant in the low bit.
    const bool effects_segments =
        prefill_effects_enabled() && !rt->program.prefill_has_results;
    //
    // The segment build (graph + rewrites + plan + backends) is a pure function
    // of (model, n_ctx, shape class, planner environment) and costs ~115 ms of
    // planning per 512-token Gemma segment, so it is cached across calls in the
    // decode runtime (see the DecodeRuntime note). The offset a segment is executed at
    // is not part of it: pos reaches the kernels as an execute-time binding
    // (set_pos + the `in` argument), and a plan records no position. The
    // CUDA-graph capture is kept with the segment and reused across calls for
    // the one thing it does bake in — the KV cache's device pointers: it is
    // replayed only while the segment shares the cache vector it was recorded
    // against (chunk_prog_cache), otherwise it is captured again. The replay
    // path below is reachable when a capture was made now or reused.
    const PlannerEnv env_now = planner_env();
    if (!rt->prefill_env_set || !(rt->prefill_env == env_now)) {
      rt->prefills.clear();  // planner environment changed: every entry is stale
      rt->prefill_env = env_now;
      rt->prefill_env_set = true;
    }
    const bool cache_segments = plan_cache_enabled();
    // Shape classes. A plan is a function of the kernel-selection decisions
    // that depend on the segment length, not of the length itself. The only
    // such decision in the prefill passes is whether the mmq folds run at all
    // (the segment must support the q8_1 activation footprint, i.e.
    // length >= mmq_min_n), so every segment at or above that threshold shares
    // one plan sized at the full chunk and every shorter segment (a one-token
    // final segment) shares the plan sized at min_n - 1. The plan is lowered
    // from symbolic IR and executed with the actual segment length bound at
    // execute time; the cache is keyed by the class's sizing extent.
    const bool symbolic_plans =
        runtime::feature_enabled(runtime::Feature::SymbolicPrefill);
    const uint64_t mmq_min_n = std::max<uint64_t>(
        uint64_t(quant::cuda::mmq_min_n()), 1);
    auto plan_extent_for = [&](uint64_t nseg) -> uint64_t {
      if (!symbolic_plans) return nseg;  // ablation: concrete plan per length
      return nseg >= mmq_min_n ? chunk : mmq_min_n - 1;
    };
    // Per-call owners: segments when the cache is off. A captured program is
    // owned by its segment (which the replay loop reads through `progs`), so
    // it outlives the call with the segment that recorded it.
    std::map<uint64_t, std::unique_ptr<PrefillSegment>> call_segments;
    std::map<uint64_t, hal::StepProgram*> progs;
    // The extent, the variant and the hidden capture, in one key:
    // `extent << 2 | interior | capture << 1`.
    auto segment_key = [](uint64_t extent, bool interior, bool capture) {
      return (extent << 2) | (interior ? 1u : 0u) | (capture ? 2u : 0u);
    };
    // `layer_only` >= 0 builds the one-block graph a layer-major sweep runs
    // (keys carry the layer above bit 63, out of every chunk-major key's
    // range); -1 is the whole-model segment.
    auto segment_for = [&](uint64_t nseg, bool interior,
                           int64_t layer_only = -1,
                           bool capture = false) -> PrefillSegment* {
      const uint64_t extent = plan_extent_for(nseg);
      const uint64_t key =
          segment_key(extent, interior, capture) |
          (layer_only >= 0
               ? (uint64_t(1) << 63) | (uint64_t(layer_only) << 40)
               : 0);
      if (cache_segments) {
        auto it = std::find_if(
            rt->prefills.begin(), rt->prefills.end(),
            [key](const auto& e) { return e.first == key; });
        if (it != rt->prefills.end()) {
          Phase _h("prefill:segment_cache_hit", phase_timing);
          PrefillSegment* hit = it->second.get();
          // The segment is bound to the decode runtime's cache at construction
          // and its capture bakes those pointers in. The runtime itself is
          // keyed by cache identity, so a hit can only be for this cache; a
          // stale entry (different identity) is dropped and rebuilt rather than
          // re-adopted via share_caches.
          if (hit->cuda->cache_id() == rt->cuda->cache_id()) {
            rt->prefills.splice(rt->prefills.begin(), rt->prefills, it);  // LRU
            return hit;
          }
          rt->prefills.erase(it);
        }
      }
      auto seg = std::make_unique<PrefillSegment>();
      {
        Phase _b("prefill:segment_build_graph", phase_timing);
        // A steering session's segments carry the Steer node after its block,
        // so the prompt's KV is written by the same arithmetic the decode
        // steps continue from.
        GraphIr seg_ir =
            layer_only >= 0
                ? emit_prefill_layer_ir(recipe_for(m), extent,
                                        /*dynamic_extent=*/symbolic_plans,
                                        uint32_t(layer_only))
                : emit_prefill_ir(
                      recipe_for(m), extent,
                      /*dynamic_extent=*/symbolic_plans,
                      (session && session->style_layer >= 0 &&
                       !session->style_vector.empty())
                          ? session->style_layer
                          : -1,
                      /*stop_layer=*/-1, /*capture_hidden=*/capture);
        // The interior variant's output is read by nothing: the declaration
        // lets the compiler keep only the writes (KV appends, state scans).
        if (interior && (!seg_ir.module ||
                         !compiler::declareGraphConsumer(*seg_ir.module,
                                                         "effects"))) {
          std::cerr << "[prefill-cuda] n=" << nseg
                    << " graph lowering failed\n";
          return nullptr;
        }
        // C.4: fold the mmq activation quantize into the norm/gelu kernels when
        // the mmq tensor-core path is active for this segment (same conditions
        // the batched matmul uses, so fused and unfused positions never disagree
        // about which kernel a position runs). A class's extent decides it on
        // the class's behalf: all members share the decision.
        seg->graph = lower_graph(
            seg_ir, planner::IrPassPhase::Prefill,
            quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
                extent >= mmq_min_n,
            /*dynamic_extent=*/symbolic_plans ? extent : 0,
            /*skip_kv_append_fusion=*/false,
            // Standard only: the generated region's exp is covered by the
            // profile's acceptance gate; strict keeps the two reference kernels.
            /*fuse_silu_mul=*/
            numerics_profile() == NumericsProfile::Standard);
      }
      if (seg->graph.nodes.empty()) {
        std::cerr << "[prefill-cuda] n=" << nseg << " graph lowering failed\n";
        return nullptr;
      }
      std::expected<planner::ExecutionPlan, planner::PlannerError> pplan;
      {
        Phase _p("prefill:segment_plan", phase_timing);
        pplan = planner::plan_execution(seg->graph, snap, cost);
      }
      if (!pplan) {
        std::cerr << "[prefill-cuda] n=" << nseg << " plan failed\n";
        return nullptr;
      }
      seg->plan = std::move(*pplan);
      seg->cpu = std::make_unique<planner::SonicBackend>(m, seg->graph);
      // Bind the decode runtime's cache directly. The segment used to allocate
      // a full KV set in its constructor and replace it via share_caches; the
      // discarded set stayed in the device pool for the process lifetime, so a
      // second full KV set was resident at every context length (0a).
      auto seg_caches = rt->cuda->caches();
      if (!seg_caches) {
        std::cerr << "[prefill-cuda] n=" << nseg
                  << " decode runtime has no KV cache\n";
        return nullptr;
      }
      seg->cuda = std::make_unique<planner::SonicCudaBackend>(
          kv_cache_spec(m.config, chunk), seg->graph, n_ctx,
          std::move(seg_caches), rt->cuda->cache_id());
      // A session's explicit gkvgc config must land on the segment backend too:
      // share_caches below only adopts the decode runtime's kv_gc_ when both
      // backends have one, so an env/session mismatch (session on while env is
      // off, or off while env is on) would otherwise leave the segment with the
      // wrong GC state and a wrong physical position. Applying first makes both
      // consistent; share_caches then folds the segment onto the decode
      // runtime's shared state.
      if (session && session->kv_gc_cfg_explicit)
        seg->cuda->apply_kv_gc_config(session->kv_gc_cfg);
      // A segment is one more backend of the sequence: it shares the decode
      // runtime's cache set and its recurrent state set, so the scans it
      // commits are the positions the decode steps continue from. The state
      // lives where the KV caches live (design doc section 6), and the CPU
      // prefill backend has shared both through share_caches from the start.
      seg->cuda->share_caches(*rt->cuda);
      seg->cuda->bind_model(m);
      // A steering segment's Steer node reads the backend's own slot: stage the
      // session's vector before any warm-up or capture bakes the address in.
      if (rt->steers && !seg->cuda->set_steer(session->style_vector)) {
        std::cerr << "[prefill-cuda] segment steering upload failed\n";
        return nullptr;
      }
      seg->exec = std::make_unique<planner::RuntimeExecutor>(
          std::map<planner::BackendTag, planner::Backend*>{
              {planner::BackendTag::Sonic, seg->cuda.get()}});
      route_host_tasks(*seg->exec, seg->plan, *seg->cpu);
      PrefillSegment* raw = seg.get();
      if (cache_segments) {
        rt->prefills.emplace_front(key, std::move(seg));
        // The cap bounds chunk-major segments (a handful of shape classes).
        // Layer-major entries are one per (block, class) and are kept: evicting
        // them between calls would replan every block on every prefill. They
        // are bounded by the recipe's block count, and a planner-environment
        // change clears the list. The cap counts chunk-major entries only: a
        // kept layer-major set fills the total over the cap permanently, and a
        // total-size loop would then evict the chunk-major segment just built
        // (the only entry it may evict) — leaving the caller's raw pointer
        // dangling. With the count over the cap there are at least cap+1
        // chunk-major entries, so the back-most one is never the new front.
        auto chunk_major_count = [](const auto& list) {
          return std::size_t(std::count_if(
              list.begin(), list.end(),
              [](const auto& e) { return (e.first >> 63) == 0; }));
        };
        while (chunk_major_count(rt->prefills) > kMaxCachedSegments) {
          auto victim = std::find_if(rt->prefills.rbegin(),
                                     rt->prefills.rend(), [](const auto& e) {
                                       return (e.first >> 63) == 0;
                                     });
          if (victim == rt->prefills.rend()) break;
          rt->prefills.erase(std::next(victim).base());
        }
      } else {
        // Uncached: keep it alive for the rest of the call (a later segment of
        // the same class must reuse it, not rebuild it).
        call_segments.emplace(key, std::move(seg));
      }
      return raw;
    };

    // Layer-major prefill (2e): one block for every chunk before the next
    // block starts, so a layer's routed experts are fetched (and stay
    // resident) once per layer instead of once per chunk. The residual stream
    // passes between the block graphs as a host f32 buffer, which is lossless,
    // so the sweep computes the same numbers as the chunk-major segments; the
    // segment boundaries and shape classes are the chunk-major loop's own.
    // Restricted to a routed recipe over more than one chunk whose layers own
    // their caches; every other case keeps the chunk-major path.
    //
    // The sweep checkpoints at chunk boundaries as it goes: no single moment
    // during it holds one consistent state of every layer (layer l has run all
    // chunks, layer l+1 none), but each recurrent block's state at a boundary
    // is final as soon as that block's last chunk before the boundary has run,
    // so the block contributes its snapshot then and the boundary is assembled
    // once every block has. A later request then resumes from an aligned
    // prefix exactly as after a chunk-major prefill. Outputs are unchanged —
    // the same tokens are produced (verified on the code-edit trace: identical
    // tokens_hash with the sweep on and off) — and with the checkpoints the
    // sweep also reuses a prefix: the suffix is the unit below, so a reused
    // turn sweeps only the tokens it added.
    const planner::ExpertPool* expert_pool =
        planner::expert_pool_if_exists(m.weights);
    const bool pool_resident = expert_pool && expert_pool->resident();
    const bool layer_major =
        planner::expert_pool_policy::layer_major_gate(layer_major_mode(),
                                                      pool_resident) &&
        n > chunk && !repro_prefill && !mtp_active &&
        recipe_for(m).hyper_streams == 0 && model_has_routed_experts(m) &&
        !model_has_shared_kv(m) && !rt->steers && !gc_on;
    if (layer_major) {
      Phase _lm("prefill:layer_major", phase_timing);
      struct ChunkRun {
        uint64_t off;
        uint64_t nseg;
      };
      std::vector<ChunkRun> chunks;
      for (uint64_t off = 0; off < n;) {
        uint64_t nseg = std::min(chunk, n - off);
        const uint64_t rem = (start_pos + off) % chunk;
        if (rem != 0 && chunk - rem < nseg) nseg = chunk - rem;
        chunks.push_back({off, nseg});
        off += nseg;
      }
      const Recipe& recipe = recipe_for(m);
      const uint64_t n_layers = recipe.blocks.size();
      // The state slots each layer owns, in the order the recipe numbers
      // them: a block's PLE state precedes its mixer's.
      std::vector<std::vector<int>> layer_slots(n_layers);
      for (uint64_t l = 0; l < n_layers; ++l) {
        const Block& blk = recipe.blocks[l];
        if (blk.ple && recipe.ple) layer_slots[l].push_back(int(recipe.ple->state));
        if (const auto* g = std::get_if<GatedDeltaNet>(&blk.mixer))
          layer_slots[l].push_back(int(g->state));
        else if (const auto* a = std::get_if<SelfAttention>(&blk.mixer);
                 a && a->indexer)
          layer_slots[l].push_back(int(a->indexer->state));
      }
      // Checkpoints at the absolute chunk-grid ends (the positions the reuse
      // rule resumes at; a short tail end is skipped, as in the chunk-major
      // path). A checkpoint is one consistent state of every recurrent block
      // at one position; the sweep visits layers one at a time, so no single
      // moment during it has that, but each block's
      // state at a boundary is final as soon as that block's last chunk
      // before the boundary has run. Save it then and assemble the boundary
      // once every block has contributed. Without this a layer-major prefill
      // leaves no checkpoint, and the next request restarts from position 0
      // instead of reusing the prefix (the review's 3.35 s vs 6.10 s TTFT).
      planner::StateCheckpointStoreDev* state_checkpoints = nullptr;
      if (recipe.states > 0 && session) {
        if (!session->state_checkpoints)
          session->state_checkpoints =
              std::make_shared<planner::StateCheckpointStoreDev>();
        state_checkpoints = static_cast<planner::StateCheckpointStoreDev*>(
            session->state_checkpoints.get());
      }
      std::map<uint64_t, std::vector<std::optional<planner::GdnStateSnapshot>>>
          boundary_states;
      // The sweep's transient copy. A long prompt's boundaries do not fit at
      // once (Qwen3.6 is tens of MiB per boundary), so the map is capped and
      // drops its lowest position — the same choice the store makes under its
      // own budget, and the reuse rule reads the highest boundary below the
      // match anyway.
      constexpr uint64_t kBoundaryBudgetBytes = 512ull << 20;
      uint64_t boundary_bytes = 0;
      auto snapshot_bytes = [](const planner::GdnStateSnapshot& s) {
        return 4ull * (s.hist.size() + s.mem.size() + s.ple_hist.size() +
                       s.qsa_pooled.size() + s.qsa_raw.size()) +
               8ull * s.ple_ids.size();
      };
      const std::shared_ptr<planner::StateSetDev>& state_set =
          rt->cuda->states();
      // One residual buffer per chunk, carried from one block's graph to the
      // next. The final block's last chunk is the only output read.
      std::vector<std::vector<float>> residual(chunks.size());
      bool ok = true;
      for (uint64_t l = 0; l < n_layers && ok; ++l) {
        const bool final_layer = (l + 1 == n_layers);
        for (size_t c = 0; c < chunks.size() && ok; ++c) {
          const ChunkRun& ch = chunks[c];
          PrefillSegment* seg =
              segment_for(ch.nseg, /*interior=*/false, int64_t(l));
          if (!seg) {
            ok = false;
            break;
          }
          seg->cuda->set_prefill_tokens(prompt.subspan(ch.off, ch.nseg));
          seg->cuda->set_pos(start_pos + ch.off);
          std::vector<sx::Bytes> in;
          in.push_back(encode_tokens(prompt.subspan(ch.off, ch.nseg)));
          in.push_back(encode_i64(start_pos + ch.off));
          if (l > 0) {
            const std::vector<float>& prev = residual[c];
            sx::Bytes rb(prev.size() * sizeof(float));
            std::memcpy(rb.data(), prev.data(), rb.size());
            in.push_back(std::move(rb));
          }
          auto res = seg->exec->execute(seg->plan, snap, in,
                                        /*segment_extent=*/ch.nseg);
          if (!res) {
            std::cerr << "[prefill-cuda] layer-major layer " << l << " chunk "
                      << c << " execute failed: " << res.error().message
                      << "\n";
            ok = false;
            break;
          }
          const uint64_t end_pos = start_pos + ch.off + ch.nseg;
          // Grid positions only, the same rule as the chunk-major path: the
          // reuse rule resumes on the window-or-default grid, not on the
          // session's planner-chosen segment size, and a short tail end is
          // not a boundary it resumes at.
          if (state_checkpoints && state_set && !layer_slots[l].empty() &&
              end_pos % reuse_checkpoint_grid(m.config) == 0) {
            auto& slots = boundary_states[end_pos];
            if (slots.empty()) slots.resize(recipe.states);
            bool grew = false;
            for (int idx : layer_slots[l]) {
              auto& slot = slots[size_t(idx)];
              if (!slot) {
                slot = state_set->save_slot(size_t(idx));
                boundary_bytes += snapshot_bytes(*slot);
                grew = true;
              }
            }
            while (grew && boundary_bytes > kBoundaryBudgetBytes &&
                   boundary_states.size() > 1) {
              auto low = boundary_states.begin();
              if (low->first == end_pos) break;
              for (auto& s : low->second)
                if (s) boundary_bytes -= snapshot_bytes(*s);
              boundary_states.erase(low);
            }
          }
          if (final_layer && c + 1 != chunks.size())
            continue;  // nothing reads an earlier chunk after the last block
          if (res->outputs.empty() ||
              res->outputs[0].size() < uint64_t(d) * ch.nseg * sizeof(float)) {
            std::cerr << "[prefill-cuda] layer-major layer " << l << " chunk "
                      << c << " output too small\n";
            ok = false;
            break;
          }
          const float* src =
              reinterpret_cast<const float*>(res->outputs[0].data());
          residual[c].assign(src, src + uint64_t(d) * ch.nseg);
        }
      }
      if (!ok) return 0;
      // Every block contributed its boundary, so each complete position is now
      // a consistent checkpoint of the whole state set — the KV rows past it
      // are written too, and a later reuse below a boundary reads only what the
      // chunk-major path would have written.
      for (auto& [pos, slots] : boundary_states) {
        if (!state_checkpoints || slots.empty()) continue;
        std::vector<planner::GdnStateSnapshot> snapshot;
        snapshot.reserve(slots.size());
        bool complete = true;
        for (auto& s : slots) {
          if (!s) {
            complete = false;
            break;
          }
          snapshot.push_back(std::move(*s));
        }
        if (complete)
          state_checkpoints->checkpoint_snapshots(std::move(snapshot), pos);
      }
      const uint64_t nseg = chunks.back().nseg;
      const std::vector<float>& last = residual.back();
      std::vector<float> hidden(d);
      for (uint32_t k = 0; k < d; ++k) hidden[k] = last[(nseg - 1) * d + k];
      if (!lm_head(m, hidden, logits, quant::MatmulBackend::Cuda)) {
        std::cerr << "[prefill-cuda] layer-major lm_head failed\n";
        return 0;
      }
      if (!logits_out.empty())
        std::copy(logits.begin(), logits.end(), logits_out.begin());
      first = masked ? nn::argmax_masked(logits, sample_mask)
                     : nn::argmax(logits);
      if (dump_logits) {
        std::vector<float> capped(vocab);
        const float cap = m.config.final_logit_softcapping;
        const float* z = logits.data();
        if (cap > 0.0f && nn::softcap(logits, cap, capped)) z = capped.data();
        dump_logits_top2(dump_logits_file, /*step=*/0, start_pos + n,
                         std::span<const float>(z, vocab));
      }
    }
    // Everything below is the chunk-major path: the reference order, run when
    // layer-major is off or does not apply.
    if (!layer_major) {

    // CUDA Graph capture of the full-chunk segment (HAL record_step), replayed
    // per non-final segment so the ~420 per-segment device-op launches collapse
    // into one graph launch. Capture only when there is at least one non-final
    // full-chunk segment (n > chunk); a single segment is always final and runs
    // uncaptured. The capture warm-up runs the full-chunk segment once and its
    // deferred KvAppend overwrites the shared KV cache — safe only when
    // the cache is empty before the run (start_pos == 0, a fresh full prefill).
    // A prefix-reuse suffix (start_pos > 0) already holds the shared prefix in
    // the cache, and the warm-up append would clobber the prefix positions the
    // suffix's first segment still attends over, so reuse runs uncaptured
    // (correctness over the launch-overhead win, which only matters for long
    // prompts). Opt-out via SONICBOOM_CUDA_GRAPHS=0; a capture failure leaves
    // `prog` null and falls back to per-segment dispatch.
    //
    // A previous call's capture is reused when the segment still shares the
    // cache vector it was recorded against. That holds for every call on the
    // same decode runtime: a fresh session publishes (or adopts) the runtime's
    // persistent cache, so the device pointers do not move. Reuse skips the
    // warm-up too — it exists to initialize the kernels and allocations the
    // capture records, and those are already initialized once the graph exists.
    // The capture's warm-up executes the first chunk on the live cache, which a
  // recipe with routed experts or recurrent state must not capture (§10, as
  // for the decode step).
  const bool use_graphs = cuda_graph_prefill_enabled() && !gc_on &&
                          !model_has_routed_experts(m) &&
                          !model_has_recurrent_state(m) && !mtp_active;
    if (use_graphs && n > chunk && start_pos == 0) {
      Phase _cap("prefill:capture_graph", phase_timing);
      // The captured graph is replayed only for non-final segments, which read
      // no output: it is the interior variant whenever that treatment is on
      // (and the output-bearing one under SONICBOOM_PREFILL_EFFECTS=0, which
      // keeps the pre-round plan).
      PrefillSegment* full = segment_for(chunk, /*interior=*/effects_segments);
      if (full) {
        const std::shared_ptr<void> cache_id = full->cuda->cache_identity();
        if (capture_reuse_enabled() && full->chunk_prog &&
            full->chunk_prog_cache.get() == cache_id.get() &&
            full->cuda->capture_resources_ok(rt->cuda->cache_id())) {
          Phase _reuse("prefill:capture_reuse", phase_timing);
          progs[chunk] = full->chunk_prog.get();
        } else {
          const std::span<const uint64_t> first_chunk = prompt.subspan(0, chunk);
          full->cuda->set_prefill_tokens(first_chunk);
          full->cuda->set_pos(start_pos);
          std::vector<sx::Bytes> in;
          in.push_back(encode_tokens(first_chunk));
          in.push_back(encode_i64(start_pos));
          rt->add_steer(in);
          std::expected<planner::ExecutionResult, planner::RuntimeError> res;
          {
            Phase _w("prefill:capture_warmup", phase_timing);
            res = full->exec->execute(full->plan, snap, in, /*segment_extent=*/chunk);
          }
          if (res) {
            full->cuda->synchronize();
            std::unique_ptr<hal::StepProgram> prog;
            {
              Phase _r("prefill:capture_record", phase_timing);
              prog = full->cuda->record_step([&]() {
                std::vector<sx::Bytes> cin;
                cin.push_back(encode_tokens(first_chunk));
                cin.push_back(encode_i64(start_pos));
                rt->add_steer(cin);
                auto cres = full->exec->execute(full->plan, snap, cin,
                                                /*segment_extent=*/chunk);
                return cres.has_value();
              });
            }
            if (prog) {
              full->chunk_prog = std::move(prog);
              full->chunk_prog_cache = cache_id;
              progs[chunk] = full->chunk_prog.get();
            }
          }
        }
      }
    }

    const auto t_pf0 = std::chrono::steady_clock::now();
    // Section 11: a checkpoint of the recurrent state after a segment that
    // ends on the reuse grid (the positions a later request's replay can
    // resume at — see reuse_checkpoint_grid). The state lives in the decode
    // runtime's set, which every segment shares, so the copy is the sequence's
    // own; it is kept in the session's store so it outlives the runtime. The
    // synchronous host copy orders after the segment's kernels: they run on a
    // blocking stream, which a synchronous cudaMemcpy on the legacy stream
    // waits for. A model with no recurrent state has no store and takes this
    // path unchanged.
    planner::StateCheckpointStoreDev* state_checkpoints = nullptr;
    if (model_has_recurrent_state(m) && session && !mtp_active) {
      if (!session->state_checkpoints)
        session->state_checkpoints =
            std::make_shared<planner::StateCheckpointStoreDev>();
      state_checkpoints = static_cast<planner::StateCheckpointStoreDev*>(
          session->state_checkpoints.get());
    }
    // A checkpoint is taken at a position on the reuse grid only: that is
    // where accepted_reuse_len and the checkpoint fallback resolve a
    // continuation, so a checkpoint saved anywhere else would only be rejected
    // on restore. The grid is the window or the default segment size, not the
    // session's segment size; the memory-budget planner chooses the latter
    // from free memory, and a memory decision must not move the positions a
    // later request can resume from (it would change reuse, and with it the
    // KV bits, across two pool sizes). A segment that ends off the grid — a
    // short tail — is skipped: a seed that ended mid-segment is recomputed
    // from its segment's start, because a tail position's KV rows and state
    // carry the tail batch's bits, not a prefill's from the same position in
    // a full segment.
    const uint64_t ckpt_grid = reuse_checkpoint_grid(m.config);
    auto checkpoint_segment = [&](uint64_t end_pos) {
      if (!state_checkpoints || end_pos % ckpt_grid != 0) return;
      const std::shared_ptr<planner::StateSetDev>& st = rt->cuda->states();
      if (st) state_checkpoints->checkpoint(*st, end_pos);
    };
    for (uint64_t off = 0; off < n; ) {
      Phase _seg("prefill:segment", phase_timing);
      const uint64_t pos = start_pos + off;
      uint64_t nseg = std::min(chunk, n - off);
      // Align the segment boundary to an absolute multiple of `chunk`. The SWA
      // ring is sized `chunk + kMaxVerifyRows` (the verify headroom), so a
      // segment is a run of at most `chunk` consecutive positions, never a full
      // ring. The alignment also makes a prefix-reuse suffix (start_pos not a
      // multiple of `chunk`) split at the same boundaries a full prefill would,
      // so the two paths write the same per-position KV.
      const uint64_t rem = pos % chunk;
      if (rem != 0 && chunk - rem < nseg)
        nseg = chunk - rem;
      // A split final segment runs its `nseg - tail` interior rows now; the
      // next iteration runs the last `tail` rows, whose hidden state reaches
      // lm_head. Both parts stay at or above the batch threshold, so every row
      // is computed by the same kernels as in the unsplit segment. The rows
      // made interior pay off by planning away the trailing blocks that own no
      // cache or state (split_tail_rows); the split is only taken while the
      // effects treatment is on.
      if (off + nseg == n && effects_segments) {
        const uint64_t tail = detail::split_tail_rows(
            recipe_for(m), nseg, mmq_min_n, prefill_split_last_mode());
        if (tail > 0) nseg -= tail;
      }
      const bool is_final = (off + nseg == n);
      // Nothing reads a non-final segment's output; the effects treatment
      // plans it for its cache writes. The final segment always produces the
      // hidden row the lm_head tail reads.
      PrefillSegment* seg = segment_for(nseg, effects_segments && !is_final,
                                        /*layer_only=*/-1, mtp_active);
      if (!seg)
        return 0;

      auto prog_it = progs.find(nseg);
      hal::StepProgram* prog =
          (prog_it == progs.end()) ? nullptr : prog_it->second;
      if (!is_final && prog) {
        // Replay the captured full-chunk graph: stage this segment's token ids
        // and start position into the persistent device slots on the program's
        // own stream (async H2D, ordered before the replay), then launch the
        // graph on that same stream. Staging + replay both live on the program's
        // non-default stream, so consecutive segments serialize on the GPU while
        // the host never blocks (a synchronous H2D on the legacy default stream
        // would wait for every prior replay — the original per-segment host stall).
        if (gc_on) {
          std::cerr << "[prefill-cuda] internal: captured segment under gkvgc\n";
          return 0;
        }
        seg->cuda->stage_prefill_tokens(*prog, prompt.subspan(off, nseg));
        seg->cuda->stage_pos(*prog, pos);
        if (!prog->replay()) {
          std::cerr << "[prefill-cuda] segment off=" << off
                    << " graph replay failed\n";
          return 0;
        }
        checkpoint_segment(pos + nseg);
        off += nseg;
        continue;
      }

      // Uncached (final segment, or capture disabled/fell back). The KV cache
      // is already shared — at build for a fresh segment, re-adopted on a cache
      // hit — so only the per-position bindings are set here.
      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, nseg)) {
          std::cerr << "[prefill-cuda] segment off=" << off
                    << " kv gc failed\n";
          return 0;
        }
        if (!seg->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
          std::cerr << "[prefill-cuda] segment off=" << off
                    << " kv pos staging failed\n";
          return 0;
        }
      }
      seg->cuda->set_prefill_tokens(prompt.subspan(off, nseg));
      seg->cuda->set_pos(pos);
      std::vector<sx::Bytes> in;
      in.push_back(encode_tokens(prompt.subspan(off, nseg)));
      in.push_back(encode_i64(pos));
      rt->add_steer(in);
      auto res = seg->exec->execute(seg->plan, snap, in,
                                    /*segment_extent=*/nseg);
      if (!res) {
        std::cerr << "[prefill-cuda] segment off=" << off << " execute failed: "
                  << res.error().message << "\n";
        return 0;
      }
      if (gc_on) rt->cuda->kv_gc_commit_rows(nseg, pos + nseg);
      if (is_final) {
        // Final segment: its last hidden column is the prompt's final state.
        // Only this variant has an output to read.
        if (res->outputs.empty()) {
          std::cerr << "[prefill-cuda] segment off=" << off << " no outputs\n";
          return 0;
        }
        const sx::Bytes& hidden_b = res->outputs[0];
        if (hidden_b.size() < uint64_t(d) * nseg * sizeof(float)) {
          std::cerr << "[prefill-cuda] n=" << n << " hidden too small: "
                    << hidden_b.size() << " < " << uint64_t(d) * nseg * sizeof(float)
                    << "\n";
          return 0;
        }
        std::span<const float> hf(reinterpret_cast<const float*>(hidden_b.data()),
                                  uint64_t(d) * nseg);
        std::vector<float> hidden(d);
        for (uint32_t k = 0; k < d; ++k)
          hidden[k] = hf[(nseg - 1) * d + k];
        if (!lm_head(m, hidden, logits, quant::MatmulBackend::Cuda)) {
          std::cerr << "[prefill-cuda] n=" << n << " lm_head failed\n";
          return 0;
        }
        // The first token of a sampled turn is drawn from exactly these values
        // (softcap already applied by lm_head), so hand them back before they
        // die with this frame.
        if (!logits_out.empty())
          std::copy(logits.begin(), logits.end(), logits_out.begin());
        first = masked ? nn::argmax_masked(logits, sample_mask)
                       : nn::argmax(logits);
        if (dump_logits) {
          std::vector<float> capped(vocab);
          const float cap = m.config.final_logit_softcapping;
          const float* z = logits.data();
          if (cap > 0.0f && nn::softcap(logits, cap, capped)) z = capped.data();
          dump_logits_top2(dump_logits_file, /*step=*/0, start_pos + n,
                           std::span<const float>(z, vocab));
        }
      }
      if (mtp_active && mtp_rt &&
          !mtp_prompt_catchup(m, *session, *mtp_rt, n_ctx, prompt, off, nseg,
                              pos))
        return 0;
      checkpoint_segment(pos + nseg);
      off += nseg;
    }
    if (gen_timing) {
      using ms = std::chrono::duration<double, std::milli>;
      const double pf_ms = ms(std::chrono::steady_clock::now() - t_pf0).count();
      const double pp_tps = pf_ms > 0.0 ? double(n) * 1000.0 / pf_ms : 0.0;
      std::cerr << "[prefill-cuda] n=" << n << " prefill " << pf_ms << " ms ("
                << pp_tps << " tok/s)\n";
    }
    }  // if (!layer_major)
  } else {
    // Reference: feed the prompt one token at a time through the CUDA spine
    // (greedy graph -> per-token argmax output), keeping the final token's index.
    // Each prompt token is seeded into the device token slot before its step
    // (Phase 3.2 B4), since the Embedding gather now reads the token id on the
    // device rather than the host graph input.
    float last_argmax = -1.0f;
    std::vector<float> last_capped;  // softcapped logits of the final prompt token
    for (uint64_t p : prompt) {
      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, 1) ||
            !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position()))
          return 0;
      }
      rt->cuda->seed_token(p);
      rt->cuda->set_pos(pos);
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(p));
      in.push_back(encode_i64(pos));
      rt->add_steer(in);
      auto res = rt->exec->execute(rt->plan, snap, in);
      if (!res || res->outputs.empty()) return 0;
      if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
      const sx::Bytes& lo = res->outputs[0];
      if (dump_logits) {
        if (lo.size() < vocab * sizeof(float)) return 0;
        last_capped.assign(reinterpret_cast<const float*>(lo.data()),
                           reinterpret_cast<const float*>(lo.data()) + vocab);
        const int64_t a = nn::argmax(last_capped);
        if (a < 0) return 0;
        last_argmax = float(a);
      } else {
        if (lo.size() < sizeof(float)) return 0;
        last_argmax = *reinterpret_cast<const float*>(lo.data());
      }
      ++pos;
    }
    first = int64_t(last_argmax);
    if (dump_logits)
      dump_logits_top2(dump_logits_file, /*step=*/0, pos, last_capped);
  }

  if (first < 0) return 0;
  tokens[0] = first;
  token = static_cast<uint64_t>(first);
  pos = start_pos + prompt.size();
  step = 1;  // tokens[0] is `first`; the decode loop continues from index 1
  // Constrained decoding: the mask covers this one position (plan.h), so the
  // call ends here; the caller accepts the token and supplies the next mask.
  if (masked) {
    if (session && gc_on) rt->cuda->publish_cache(*session);
    return step;
  }
  // The decode loop below reads the next token id from the device slot, which the
  // reference path already left at `first`; the prefill path never ran an
  // Embedding/Argmax step, so seed it explicitly (Phase 3.2 B4). The cached
  // decode runtime's capture is warmed with a placeholder token, so every call
  // re-seeds the real one (C.2: no re-capture per call).
  rt->cuda->seed_token(token);

  // Decode the remaining tokens with the same planner/backend/cache. When the
  // cached greedy decode step is captured (and we are not dumping logits, which
  // needs the full softcapped vector rather than the argmax scalar), replay it:
  // k steps per launch in chunk mode (carry + k positions in, k tokens out),
  // else one step per launch staging the position and reading the winning token
  // back from the persistent device slot (the synchronous D2H also drains the
  // graph stream). Otherwise fall back to per-step executor dispatch.
  const uint32_t chunk = rt->cuda->decode_chunk();
  // The prefill run may have built segments and captured their graphs since the
  // decode step was captured; the recorded resources must still match before a
  // replay, otherwise the step runs through the executor.
  const bool replay_ok = rt->prog && rt->cuda->capture_resources_ok(
                                            rt->cuda->cache_id());
  if (rt->prog && !replay_ok)
    log_capture_refusal("prefill-decode", m, n_ctx, rt->cuda->cache_id());
  // §10: a recipe with recurrent state runs the speculative program under the
  // mode spec_mode_for resolves for it (auto when undecided).
  if (!dump_logits && !gc_on && mtp_active && mtp_rt && session &&
      mtp_session_ready(m, *session, pos, pos - 1)) {
    step = run_mtp_greedy_steps(m, *session, *mtp_rt, n_ctx, token, pos, tokens,
                                step, nullptr, nullptr);
  } else if (!dump_logits && !gc_on && ir_program_enabled() &&
      rt->program.valid && rt->program.speculative && spec_enabled_for(m)) {
    // The speculative program drives the loop over the same cache the prefill
    // filled: the session's when the caller passed one, otherwise a session
    // published from this runtime's own cache (the one the step capture was
    // recorded against).
    planner::KvCacheSession local;
    planner::KvCacheSession* kv = session;
    if (!kv) {
      rt->cuda->publish_cache(local);
      kv = &local;
    }
    // The drafter must see the session's accepted token history, not the
    // prefill suffix: on a prefix-reuse call the suffix can be a single token,
    // which leaves the n-gram tables with nothing to match. `history` is the
    // caller's full accepted sequence (see the prefix wrapper).
    step = run_spec_program_steps(m, *rt, rt->program, token, pos, tokens, step,
                                  *kv, history.empty() ? prompt : history);
  } else if (!dump_logits && ir_program_enabled() && rt->program.valid) {
    step = run_program_steps(m, n_ctx, *rt, rt->program, token, pos, tokens,
                             step);
  } else if (!dump_logits && replay_ok && chunk > 1 && !gc_on) {
    float carry = float(token);
    std::vector<uint64_t> positions(chunk);
    std::vector<float> out(chunk);
    while (step < tokens.size()) {
      for (uint32_t j = 0; j < chunk; ++j) positions[j] = pos + j;
      const std::string name = "decode_chunk_" + std::to_string(step);
      if (nvtx_enabled()) nvtxRangePushA(name.c_str());
      const bool ok = rt->cuda->state_position_ok(pos) &&
                      rt->cuda->stage_chunk(*rt->prog, carry, positions) &&
                      rt->prog->replay() &&
                      rt->cuda->read_chunk_tokens(out.data(), chunk);
      if (ok) rt->cuda->advance_replayed_state(chunk);
      if (nvtx_enabled()) nvtxRangePop();
      if (!ok) {
        std::cerr << "[prefill-spine-cuda] chunk at step " << step
                  << " failed\n";
        break;
      }
      bool stopped = false;
      for (uint32_t j = 0; j < chunk && step < tokens.size(); ++j) {
        const int64_t next = int64_t(out[j]);
        if (next < 0) { stopped = true; break; }
        tokens[step] = next;
        carry = out[j];
        ++pos;
        ++step;
      }
      if (stopped) break;
    }
  } else if (!dump_logits && replay_ok) {
    for (; step < tokens.size(); ++step) {
      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, 1) ||
            !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
          std::cerr << "[prefill-spine-cuda] step " << step
                    << " kv gc failed\n";
          break;
        }
      }
      rt->cuda->set_pos(pos);
      hal::StepProgram* step_prog = rt->step_at(pos);
      if (!step_prog || !rt->cuda->state_position_ok(pos) ||
          !step_prog->replay()) {
        std::cerr << "[prefill-spine-cuda] step " << step
                  << " graph replay failed\n";
        break;
      }
      rt->cuda->advance_replayed_state(1);
      float next_f = -1.0f;
      if (!rt->cuda->read_token(&next_f)) {
        std::cerr << "[prefill-spine-cuda] step " << step
                  << " token read failed\n";
        break;
      }
      const int64_t next = int64_t(next_f);
      if (next < 0) break;
      if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
    }
  } else {
    for (; step < tokens.size(); ++step) {
      if (gc_on) {
        if (!rt->cuda->kv_gc_begin(pos, 1) ||
            !rt->cuda->set_kv_pos(rt->cuda->kv_gc_kv_position())) {
          std::cerr << "[prefill-spine-cuda] step " << step
                    << " kv gc failed\n";
          break;
        }
      }
      rt->cuda->set_pos(pos);
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(token));
      in.push_back(encode_i64(pos));
      auto res = rt->exec->execute(rt->plan, snap, in);
      if (!res || res->outputs.empty()) {
        if (!res)
          std::cerr << "[prefill-spine-cuda] step " << step << " execute failed: "
                    << res.error().message << "\n";
        else
          std::cerr << "[prefill-spine-cuda] step " << step << " no outputs\n";
        break;
      }
      const sx::Bytes& lo = res->outputs[0];
      int64_t next;
      if (dump_logits) {
        if (lo.size() < vocab * sizeof(float)) break;
        std::span<const float> lf(reinterpret_cast<const float*>(lo.data()), vocab);
        next = nn::argmax(lf);
        if (next < 0) break;
        dump_logits_top2(dump_logits_file, step, pos, lf);
      } else {
        if (lo.size() < sizeof(float)) break;
        next = int64_t(*reinterpret_cast<const float*>(lo.data()));
        if (next < 0) break;
      }
      if (gc_on) rt->cuda->kv_gc_commit_rows(1, pos + 1);
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
    }
  }
  if (session && gc_on) rt->cuda->publish_cache(*session);
  return step;
}


uint64_t generate_prefill_spine_cuda(const Gemma4Model& m,
                                     std::span<const uint64_t> prompt,
                                     uint64_t start_pos, std::span<int64_t> tokens,
                                     uint64_t n_ctx, bool use_prefill) {
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  return prefill_decode_cuda_impl(m, prompt, start_pos, tokens, n_ctx,
                                  use_prefill, /*session=*/nullptr, prompt, {},
                                  {});
}



// Shared teacher-forced scoring loop. Fills `trace` when non-null (top_k > 0):
// one row per scored position with the full-distribution logsumexp, the argmax
// and the k largest scored logits. A min-heap keeps the head without sorting
// the vocabulary; the rows are then emitted descending.
static bool score_spine_cuda_impl(const Gemma4Model& m,
                           std::span<const uint64_t> tokens, uint64_t n_ctx,
                           ScoreTrace* trace, size_t top_k, double& sum_nll,
                           uint64_t& n_scored) {
  sum_nll = 0;
  n_scored = 0;
  if (trace) {
    trace->top_k = 0;
    trace->vocab = 0;
    trace->target.clear();
    trace->top.clear();
    trace->log_z.clear();
    trace->logits.clear();
    trace->ids.clear();
  }
  if (!ensure_device_ready(m)) return false;
  if (m.weights.blocks.empty() || tokens.size() < 2) {
    std::cerr << "[score] empty model (" << m.weights.blocks.size()
              << " blocks) or short input (" << tokens.size() << ")\n";
    return false;
  }
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  const uint64_t vocab = m.config.vocab_size;
  for (uint64_t t : tokens)
    if (t >= vocab) {
      std::cerr << "[score] token " << t << " outside vocab " << vocab << "\n";
      return false;
    }
  if (trace && top_k > 0) {
    trace->top_k = std::min(top_k, size_t(vocab));
    trace->vocab = vocab;
    const size_t rows = size_t(tokens.size() - 1);
    trace->target.reserve(rows);
    trace->top.reserve(rows);
    trace->log_z.reserve(rows);
    trace->logits.reserve(rows * trace->top_k);
    trace->ids.reserve(rows * trace->top_k);
  }
  if (n_ctx < tokens.size()) n_ctx = tokens.size();
  // Teacher forcing on the non-greedy decode graph: token p is seeded and fed
  // at position p, and the graph's full logits predict token p+1. This is the
  // same per-token graph the greedy spine runs, so the score reflects exactly
  // the profile's kernels (KV storage, reductions, dense precision).
  std::unique_ptr<DecodeRuntime> rt =
      build_eval_runtime(m, n_ctx, /*raw_logits=*/true);
  if (!rt) {
    std::cerr << "[score] eval runtime build failed\n";
    return false;
  }
  if (tune_resolution_failed("score eval runtime")) return false;
  std::vector<float> lf(vocab);
  // The model's distribution is the softcapped one. Gemma defines its output
  // logits as cap * tanh(logits / cap) — HF's GemmaForCausalLM applies it inside
  // forward, and llama.cpp applies it in-graph (src/models/gemma4.cpp, the
  // result_output node) before the logits leave the model — so the scored
  // distribution, and any perplexity compared against the baseline, must be the
  // capped one. The graph still emits the raw logits (raw_logits=true) and the
  // cap is applied here in f32: same arithmetic as the baseline's CPU pass, no
  // extra device op, and the raw distribution stays available for diagnostics.
  const float cap = m.config.final_logit_softcapping;
  std::vector<float> capped(vocab);
  struct HeadItem {
    float logit;
    uint32_t id;
  };
  struct HeadWorse {
    bool operator()(const HeadItem& a, const HeadItem& b) const {
      return a.logit > b.logit;  // min-heap on logit
    }
  };
  std::vector<HeadItem> head;
  if (trace && trace->top_k > 0) head.reserve(trace->top_k);
  double sum = 0;
  uint64_t scored = 0;
  for (uint64_t p = 0; p + 1 < tokens.size(); ++p) {
    rt->cuda->seed_token(tokens[p]);
    rt->cuda->set_pos(p);
    std::vector<sx::Bytes> in;
    in.push_back(encode_i64(tokens[p]));
    in.push_back(encode_i64(p));
    auto res = rt->exec->execute(rt->plan, rt->snap, in);
    if (!res) {
      std::cerr << "[score] step " << p
                << " execute failed: " << res.error().message << "\n";
      return false;
    }
    if (res->outputs.empty()) {
      std::cerr << "[score] step " << p << " no outputs\n";
      return false;
    }
    const sx::Bytes& lo = res->outputs[0];
    if (lo.size() < vocab * sizeof(float)) {
      std::cerr << "[score] step " << p << " logits too small: " << lo.size()
                << " < " << vocab * sizeof(float) << "\n";
      return false;
    }
    std::memcpy(lf.data(), lo.data(), vocab * sizeof(float));
    const float* z = lf.data();
    if (cap > 0.0f && nn::softcap(lf, cap, capped)) z = capped.data();
    float mx = -INFINITY;
    for (uint64_t v = 0; v < vocab; ++v) mx = std::max(mx, z[v]);
    double se = 0.0;
    for (uint64_t v = 0; v < vocab; ++v)
      se += std::exp(double(z[v]) - double(mx));
    const double log_z = double(mx) + std::log(se);
    sum += log_z - double(z[tokens[p + 1]]);
    if (trace && trace->top_k > 0) {
      const size_t k = trace->top_k;
      head.clear();
      for (uint64_t v = 0; v < vocab; ++v) {
        const HeadItem item{z[v], uint32_t(v)};
        if (head.size() < k) {
          head.push_back(item);
          std::push_heap(head.begin(), head.end(), HeadWorse{});
        } else if (item.logit > head.front().logit) {
          std::pop_heap(head.begin(), head.end(), HeadWorse{});
          head.back() = item;
          std::push_heap(head.begin(), head.end(), HeadWorse{});
        }
      }
      std::sort(head.begin(), head.end(),
                [](const HeadItem& a, const HeadItem& b) {
                  return a.logit > b.logit;
                });
      trace->target.push_back(uint32_t(tokens[p + 1]));
      trace->top.push_back(head.empty() ? 0u : head.front().id);
      trace->log_z.push_back(float(log_z));
      for (const HeadItem& h : head) {
        trace->logits.push_back(h.logit);
        trace->ids.push_back(h.id);
      }
    }
    ++scored;
  }
  sum_nll = sum;
  n_scored = scored;
  if (trace)
    trace->top_k = (trace->top_k && scored) ? trace->top_k : 0;
  return scored > 0;
}



bool score_spine_cuda(const Gemma4Model& m, std::span<const uint64_t> tokens,
                      uint64_t n_ctx, double& sum_nll, uint64_t& n_scored) {
  return score_spine_cuda_impl(m, tokens, n_ctx, /*trace=*/nullptr, 0, sum_nll,
                               n_scored);
}


bool score_spine_cuda_trace(const Gemma4Model& m,
                            std::span<const uint64_t> tokens, uint64_t n_ctx,
                            size_t top_k, ScoreTrace& trace, double& sum_nll,
                            uint64_t& n_scored) {
  return score_spine_cuda_impl(m, tokens, n_ctx, &trace, top_k, sum_nll,
                               n_scored);
}



// Prefill-path corpus scoring (gate v2). The corpus is run through the same
// chunked prefill segments generation uses — same IR, same lowering phase, same
// planner and kernels — and every segment's hidden columns are projected
// through the lm-head, so prefill-only kernel choices are visible in the scored
// distribution. Segment boundaries follow prefill_decode_cuda_impl exactly
// (absolute multiples of the ring/chunk), and the deferred KV append of each
// segment is what the next segment attends over. No CUDA-graph replay: this
// path needs each segment's hidden output on the host, and a replay does not
// surface it.
static bool score_spine_cuda_prefill_impl(const Gemma4Model& m,
                                   std::span<const uint64_t> tokens,
                                   uint64_t n_ctx, size_t top_k,
                                   ScoreTrace* trace, double& sum_nll,
                                   uint64_t& n_scored) {
  sum_nll = 0;
  n_scored = 0;
  if (trace) {
    trace->top_k = 0;
    trace->vocab = 0;
    trace->target.clear();
    trace->top.clear();
    trace->log_z.clear();
    trace->logits.clear();
    trace->ids.clear();
  }
  if (!ensure_device_ready(m)) return false;
  if (m.weights.blocks.empty() || tokens.size() < 2) {
    std::cerr << "[score-prefill] empty model (" << m.weights.blocks.size()
              << " blocks) or short input (" << tokens.size() << ")\n";
    return false;
  }
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  const uint64_t vocab = m.config.vocab_size;
  for (uint64_t t : tokens)
    if (t >= vocab) {
      std::cerr << "[score-prefill] token " << t << " outside vocab " << vocab
                << "\n";
      return false;
    }
  if (trace && top_k > 0) {
    trace->top_k = std::min(top_k, size_t(vocab));
    trace->vocab = vocab;
    const size_t rows = size_t(tokens.size() - 1);
    trace->target.reserve(rows);
    trace->top.reserve(rows);
    trace->log_z.reserve(rows);
    trace->logits.reserve(rows * trace->top_k);
    trace->ids.reserve(rows * trace->top_k);
  }
  if (n_ctx < tokens.size()) n_ctx = tokens.size();

  // Scoring is non-session tooling: the anonymous runtime owns its own cache.
  DecodeRuntime* rt = get_decode_runtime(m, n_ctx, /*session=*/nullptr);
  if (!rt) {
    std::cerr << "[score-prefill] decode runtime build failed\n";
    return false;
  }
  const planner::ResourceSnapshot& snap = rt->snap;
  planner::AnalyticalCpuCostModel cost(snap);

  const uint64_t d = m.config.embedding_length;
  const uint64_t n = tokens.size();
  const uint64_t chunk = (m.config.sliding_window > 0)
                             ? m.config.sliding_window
                             : kDefaultPrefillChunk;
  const bool symbolic_plans =
      runtime::feature_enabled(runtime::Feature::SymbolicPrefill);
  const uint64_t mmq_min_n =
      std::max<uint64_t>(uint64_t(quant::cuda::mmq_min_n()), 1);
  auto plan_extent_for = [&](uint64_t nseg) -> uint64_t {
    if (!symbolic_plans) return nseg;
    return nseg >= mmq_min_n ? chunk : mmq_min_n - 1;
  };
  // One segment per shape class, owned by this call.
  std::map<uint64_t, std::unique_ptr<PrefillSegment>> segs;
  auto segment_for = [&](uint64_t nseg) -> PrefillSegment* {
    const uint64_t extent = plan_extent_for(nseg);
    auto it = segs.find(extent);
    if (it != segs.end()) return it->second.get();
    auto seg = std::make_unique<PrefillSegment>();
    GraphIr seg_ir = emit_prefill_ir(recipe_for(m), extent, symbolic_plans);
    seg->graph = lower_graph(
        seg_ir, planner::IrPassPhase::Prefill,
        quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
            extent >= mmq_min_n,
        symbolic_plans ? extent : 0,
        /*skip_kv_append_fusion=*/false,
        /*fuse_silu_mul=*/numerics_profile() == NumericsProfile::Standard);
    if (seg->graph.nodes.empty()) {
      std::cerr << "[score-prefill] n=" << nseg << " graph lowering failed\n";
      return nullptr;
    }
    auto pplan = planner::plan_execution(seg->graph, snap, cost);
    if (!pplan) {
      std::cerr << "[score-prefill] n=" << nseg << " plan failed\n";
      return nullptr;
    }
    seg->plan = std::move(*pplan);
    seg->cpu = std::make_unique<planner::SonicBackend>(m, seg->graph);
    auto seg_caches = rt->cuda->caches();
    if (!seg_caches) {
      std::cerr << "[score-prefill] n=" << nseg
                << " decode runtime has no KV cache\n";
      return nullptr;
    }
    seg->cuda = std::make_unique<planner::SonicCudaBackend>(
        kv_cache_spec(m.config), seg->graph, n_ctx, std::move(seg_caches),
        rt->cuda->cache_id());
    seg->cuda->bind_model(m);
    seg->exec = std::make_unique<planner::RuntimeExecutor>(
        std::map<planner::BackendTag, planner::Backend*>{
            {planner::BackendTag::Sonic, seg->cuda.get()}});
    route_host_tasks(*seg->exec, seg->plan, *seg->cpu);
    PrefillSegment* raw = seg.get();
    segs.emplace(extent, std::move(seg));
    return raw;
  };

  struct HeadItem {
    float logit;
    uint32_t id;
  };
  struct HeadWorse {
    bool operator()(const HeadItem& a, const HeadItem& b) const {
      return a.logit > b.logit;  // min-heap on logit
    }
  };
  std::vector<HeadItem> head;
  if (trace && trace->top_k > 0) head.reserve(trace->top_k);
  std::vector<float> logits(vocab);
  double sum = 0;
  uint64_t scored = 0;
  for (uint64_t off = 0; off < n;) {
    const uint64_t pos = off;
    uint64_t nseg = std::min(chunk, n - off);
    const uint64_t rem = pos % chunk;
    if (rem != 0 && chunk - rem < nseg) nseg = chunk - rem;
    PrefillSegment* seg = segment_for(nseg);
    if (!seg) return false;
    seg->cuda->set_prefill_tokens(tokens.subspan(off, nseg));
    seg->cuda->set_pos(pos);
    std::vector<sx::Bytes> in;
    in.push_back(encode_tokens(tokens.subspan(off, nseg)));
    in.push_back(encode_i64(pos));
    auto res = seg->exec->execute(seg->plan, snap, in,
                                  /*segment_extent=*/nseg);
    if (!res) {
      std::cerr << "[score-prefill] segment off=" << off
                << " execute failed: " << res.error().message << "\n";
      return false;
    }
    if (res->outputs.empty()) {
      std::cerr << "[score-prefill] segment off=" << off << " no outputs\n";
      return false;
    }
    const sx::Bytes& hidden_b = res->outputs[0];
    if (hidden_b.size() < uint64_t(d) * nseg * sizeof(float)) {
      std::cerr << "[score-prefill] hidden too small: " << hidden_b.size()
                << " < " << uint64_t(d) * nseg * sizeof(float) << "\n";
      return false;
    }
    const float* hf = reinterpret_cast<const float*>(hidden_b.data());
    for (uint64_t i = 0; i < nseg; ++i) {
      const uint64_t p = off + i;
      if (p + 1 >= n) continue;  // the final corpus column has no target
      // lm_head applies the model's own logit softcap; the result is the
      // scored distribution (no second cap).
      if (!lm_head(m, std::span<const float>(hf + i * d, d), logits,
                   quant::MatmulBackend::Cuda)) {
        std::cerr << "[score-prefill] lm_head failed at position " << p << "\n";
        return false;
      }
      const float* z = logits.data();
      float mx = -INFINITY;
      for (uint64_t v = 0; v < vocab; ++v) mx = std::max(mx, z[v]);
      // One pass over the vocabulary does the softmax sum and, when tracing,
      // the top-k heap. expf (not exp(double)) matters at corpus scale: the
      // gate scores 24k positions over a 100k-260k vocabulary, where the double
      // transcendental would dominate the run; the sum is still accumulated in
      // double, so log_z keeps its precision.
      double se = 0.0;
      const size_t k = (trace && trace->top_k > 0) ? trace->top_k : 0;
      if (k) head.clear();
      for (uint64_t v = 0; v < vocab; ++v) {
        const float zz = z[v];
        se += double(std::exp(zz - mx));
        if (k == 0) continue;
        const HeadItem item{zz, uint32_t(v)};
        if (head.size() < k) {
          head.push_back(item);
          std::push_heap(head.begin(), head.end(), HeadWorse{});
        } else if (item.logit > head.front().logit) {
          std::pop_heap(head.begin(), head.end(), HeadWorse{});
          head.back() = item;
          std::push_heap(head.begin(), head.end(), HeadWorse{});
        }
      }
      const double log_z = double(mx) + std::log(se);
      sum += log_z - double(z[tokens[p + 1]]);
      if (k) {
        std::sort(head.begin(), head.end(),
                  [](const HeadItem& a, const HeadItem& b) {
                    return a.logit > b.logit;
                  });
        trace->target.push_back(uint32_t(tokens[p + 1]));
        trace->top.push_back(head.empty() ? 0u : head.front().id);
        trace->log_z.push_back(float(log_z));
        for (const HeadItem& h : head) {
          trace->logits.push_back(h.logit);
          trace->ids.push_back(h.id);
        }
      }
      ++scored;
    }
    off += nseg;
  }
  sum_nll = sum;
  n_scored = scored;
  if (trace) trace->top_k = (trace->top_k && scored) ? trace->top_k : 0;
  return scored > 0 && scored == tokens.size() - 1;
}



bool score_spine_cuda_prefill_trace(const Gemma4Model& m,
                                    std::span<const uint64_t> tokens,
                                    uint64_t n_ctx, size_t top_k,
                                    ScoreTrace& trace, double& sum_nll,
                                    uint64_t& n_scored) {
  return score_spine_cuda_prefill_impl(m, tokens, n_ctx, top_k, &trace,
                                       sum_nll, n_scored);
}



// Whether the reuse boundary is held back onto a prefill chunk boundary when a
// seeded prefix would otherwise end with a one-token final segment.
// SONICBOOM_PREFIX_ALIGN=0 restores the old boundary (divergence analysis).
static bool prefix_align_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_PREFIX_ALIGN");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
}


// The reuse length a prefill keeps when `candidate` tokens of the request are
// already resident. `prompt_size` is the request's full length. This is the
// prefill's own rule, callable with any candidate boundary: the minimum-suffix
// hold-back, the chunk alignment that keeps every segment off a one-token run,
// and the sliding-window frontier check. 0 means nothing can be reused.
static uint64_t accepted_reuse_len(const Gemma4Model& m,
                            const planner::KvCacheSession& session,
                            uint64_t prompt_size, uint64_t candidate) {
  if (prompt_size == 0) return 0;
  uint64_t prefix_len = candidate;

  const uint64_t chunk = reuse_checkpoint_grid(m.config);
  const uint64_t mmq_min_n = std::max<uint64_t>(
      uint64_t(quant::cuda::mmq_min_n()), 1);

  // A prompt the session already holds in full leaves an empty suffix, and
  // prefilling nothing produces no logits at all (the backend returns 0, which
  // the C ABI reads as a failure). The activation of the *last* prompt token is
  // what yields the next-token logits, so that token always has to be
  // processed. The suffix always keeps at least `mmq_min_n` tokens: a shorter
  // one takes the single-column kernels, whose arithmetic disagrees with the
  // batched ones a full prefill uses at the same position, so the reused
  // suffix writes a different KV row (measured: the layer-0 V row differs by
  // ~3e-2 at a one-token position, the K row is bit-identical) and produces
  // different logits than the same prompt prefilled in full. Recomputed with
  // the batched arithmetic, those rows match the full prefill bit for bit, so
  // a reused session reproduces the fresh one (attention's FA2 path amplifies
  // the difference into token flips otherwise). The reported reuse count stays
  // honest — this is exactly what was reused.
  if (prefix_len > 0 && prompt_size - prefix_len < mmq_min_n)
    prefix_len = (prompt_size > mmq_min_n) ? prompt_size - mmq_min_n : 0;

  // Prefill lays its segments on absolute multiples of the chunk and a segment
  // shorter than the mmq threshold takes the single-column kernels instead of
  // the batched ones. A full prefill of a longer prompt computes the same
  // position inside a multi-token segment, and the two disagree in the KV
  // cache (measured: the layer-0 V row differs by ~3e-2 at a one-token
  // position, the K row is bit-identical). Two boundaries can put such a
  // segment next to the reuse point:
  //   - the seed's final segment: prefix_len % chunk is nonzero but shorter
  //     than the mmq threshold. Hold those tokens back so the seed ends on a
  //     chunk boundary (the full prefill's segmentation).
  //   - the suffix's first segment: the suffix starts less than threshold-many
  //     tokens before a chunk boundary, so the boundary truncation would give
  //     it a one-token first segment while the full prefill computes those
  //     positions in a multi-token one. Hold back just enough tokens to lift
  //     the first segment to the threshold.
  // Both costs are at most threshold-1 recomputed tokens.
  if (prefix_align_enabled() && prefix_len > 0) {
    const uint64_t rem = prefix_len % chunk;
    if (rem != 0 && rem < mmq_min_n) {
      prefix_len -= rem;
    } else if (rem != 0 && chunk - rem < mmq_min_n) {
      prefix_len -= mmq_min_n - (chunk - rem);
    }
  }
  // Let a sliding-window session reuse only a prefix whose KV is still resident
  // in the ring. The windowed ring holds `window + kMaxVerifyRows` slots, and a
  // verify writes its whole bucket (padding included), and a verify accepts at
  // least the verifier's own token, so rows past the accepted length reach at
  // most kMaxVerifyRows-2 positions past the last token the session records.
  // Those writes overwrite the slots of positions at or below
  // `history - window - 2`. A prefill starting at `prefix_len`
  // first attends position `prefix_len` over `prefix_len - window + 1 ..
  // prefix_len`, so the reuse is sound only when that earliest position is at
  // or above the overwritten frontier — or when the prefill restarts at 0 and
  // writes every row it reads before attending. Continuing the recorded
  // history (the minimum-suffix hold-back above included) always lands above the
  // frontier.
  if (m.config.sliding_window > 0) {
    const int64_t window = int64_t(m.config.sliding_window);
    const int64_t history = int64_t(session.filled_tokens.size());
    const int64_t earliest =
        std::max<int64_t>(0, int64_t(prefix_len) - window + 1);
    if (earliest < history - window - 1) prefix_len = 0;
  }
  return prefix_len;
}


// The position the session's device recurrent state actually stands at, read
// from the decode runtime bound to the session's cache. The recorded token
// history cannot stand in for it: a prefix-cache caller may rewind the history
// between requests (prefix_cache_bench strips the suffix it added) while the
// device state stays where the last request left it, so a live continuation is
// only what the state itself says it is.
static bool session_state_pos(const Gemma4Model& m,
                              planner::KvCacheSession& session, uint64_t& pos) {
  if (!session.caches || session.cache_id == 0 || session.n_ctx == 0)
    return false;
  DecodeRuntime* rt = get_decode_runtime(m, session.n_ctx, &session);
  if (!rt) return false;
  const std::shared_ptr<planner::StateSetDev>& st = rt->cuda->states();
  if (!st) return false;
  pos = st->pos();
  return true;
}



uint64_t generate_prefill_spine_cuda_prefix(const Gemma4Model& m,
                                            std::span<const uint64_t> prompt,
                                            uint64_t start_pos,
                                            std::span<int64_t> tokens,
                                            planner::KvCacheSession& session,
                                            bool use_prefill,
                                            uint64_t* n_reused_out,
                                            std::span<const uint8_t> sample_mask,
                                            std::span<float> logits_out) {
  if (n_reused_out) *n_reused_out = 0;
  if (!ensure_device_ready(m)) return 0;
  if (m.weights.blocks.empty() || prompt.empty() || tokens.empty()) return 0;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  // The request boundary for every caller that drives the spine through the
  // C API (a prefill call, then a decode call per token): the same point
  // generate_spine_cuda rebalances at. Rebalancing here too means the pool
  // grows and re-pins whichever entry a harness uses; the second call for a
  // generate() request sees the counters zeroed by the first and only repeats
  // the pin it just made, which is deterministic.
  rebalance_pool_at_request(m, &session, start_pos);

  // Prefix reuse only anchors at position 0 (the session's token history is a
  // contiguous run from 0); a non-zero start_pos disables reuse. Common is the
  // session's recorded history's match with this request; the existing rule
  // then yields the reuse length R. A session's explicit gkvgc config (C ABI /
  // CLI) wins over the environment; both disable reuse, because compaction
  // invalidates the "rows at token positions" identity prefix reuse depends on.
  const bool gc_enabled =
      session.kv_gc_cfg_explicit ? session.kv_gc_cfg.enabled
                                 : planner::kv_gc_config_from_env().enabled;
  const uint64_t common =
      (start_pos == 0 && !gc_enabled) ? session.common_prefix_len(prompt) : 0;

  // Spec-gate evidence is session state (plan.h). A request that reuses the
  // whole recorded prefix continues the same text, so the acceptance estimate
  // still describes it and the evidence carries; a request that does not
  // either branches or changes topic, so the evidence decays rather than
  // transfers. A fresh session holds nothing to decay. The C API's CPU fallback
  // decays for the path that never reaches this function.
  const bool spec_continues = start_pos == 0 && !session.filled_tokens.empty() &&
                              common == session.filled_tokens.size();
  if (!spec_continues) spec_session_decay(session);

  // Continuation policy (see plan.h). Live: a request that extends the whole
  // recorded session starts right after it, from the state the session already
  // holds, with no checkpoint restore and no alignment hold-back (the recorded
  // session's end is exactly where the live state stands). Every other request
  // follows the checkpoint rule below, in both modes. A model without recurrent
  // state keeps one behaviour: the live state is the KV cache, whose reuse
  // length is already `common`.
  // A live continuation also needs the device state to be where the recorded
  // history says it is. The caller may have rewound the history (the
  // prefix-cache control does) while the state stayed at the end of the
  // abandoned continuation; then the request is a checkpoint restore, not a
  // continuation.
  uint64_t state_pos = 0;
  const bool state_pos_known =
      model_has_recurrent_state(m) && start_pos == 0 && common > 0 &&
      session_state_pos(m, session, state_pos);
  // Under MTP the session's tower state is only reconstructible at its live
  // end (there are no host checkpoints for the tower cache), so a request
  // either continues the whole recorded session or restarts from 0.
  const bool mtp_path = !gc_enabled && mtp_enabled(m) && mtp_cfg_ok(m);
  const bool live_continue =
      !repro_continue_replay() && model_has_recurrent_state(m) &&
      start_pos == 0 && common > 0 && common == session.filled_tokens.size() &&
      prompt.size() > common && state_pos_known && state_pos == common &&
      (!mtp_path ||
       (session.caches && session.cache_id != 0 &&
        kv_session_publish_states(m, session) &&
        mtp_session_ready(m, session, common, common - 1)));
  uint64_t prefix_len =
      live_continue ? common
                    : accepted_reuse_len(m, session, prompt.size(), common);

  // Section 11: both memories of a model with recurrent state restart from one
  // position. R (above) is the most the KV cache can keep; the state can only
  // resume at a checkpoint at or below it, or — when the request continues the
  // whole session and that session ends on a prefill segment boundary — at the
  // live state, which is already there. The segment boundary matters: a seed
  // prefill that ended mid-segment computed its last positions in a shorter
  // segment than a prefill from zero would, and those KV rows and that state
  // carry its bits, not the full prefill's. Resuming from the segment's start
  // checkpoint recomputes at most one segment and restores the agreement. The
  // checkpoints live in the session (opaque, next to `states`): the device
  // state set that runs the segments may be replaced between calls, while the
  // checkpoints outlive it. The restore itself happens in
  // prefill_decode_cuda_impl, on the state set the runtime that will run the
  // segments actually holds.
  const std::vector<planner::GdnStateSnapshot>* restore_state = nullptr;
  bool reset_state = false;
  if (mtp_path && model_has_recurrent_state(m) && start_pos == 0) {
    if (!live_continue) {
      prefix_len = 0;
      reset_state = true;
    }
  } else if (model_has_recurrent_state(m) && start_pos == 0) {
    if (!session.state_checkpoints)
      session.state_checkpoints =
          std::make_shared<planner::StateCheckpointStoreDev>();
    auto* checkpoints = static_cast<planner::StateCheckpointStoreDev*>(
        session.state_checkpoints.get());
    const uint64_t session_len = session.filled_tokens.size();
    // A checkpoint above the common prefix belongs to the abandoned
    // continuation and cannot describe this request.
    checkpoints->drop_checkpoints_above(common);
    const uint64_t chunk = reuse_checkpoint_grid(m.config);
    // An empty prefix is not a continuation: a session cleared to no history
    // must restart its recurrent state, not resume whatever position the old
    // continuation left behind.
    const bool continues_live =
        prefix_len > 0 && prefix_len == session_len && session_len % chunk == 0 &&
        state_pos_known && state_pos == session_len;
    if (live_continue) {
      // Continue the whole recorded session from the live state: it is already
      // at the end of the session, so there is nothing to restore.
    } else if (!continues_live) {
      // The highest checkpoint the existing rule accepts as a reuse length.
      uint64_t pick_pos = 0;
      uint64_t bound = prefix_len;
      while (checkpoints->checkpoint_below(bound, pick_pos, restore_state)) {
        if (accepted_reuse_len(m, session, prompt.size(), pick_pos) == pick_pos)
          break;
        restore_state = nullptr;
        if (pick_pos == 0) break;
        bound = pick_pos - 1;
      }
      if (restore_state) {
        prefix_len = pick_pos;
      } else {
        // No checkpoint describes a position the cache can still serve: start
        // both memories over.
        prefix_len = 0;
        reset_state = true;
      }
    }
  }
  if (n_reused_out) *n_reused_out = prefix_len;

  // The cache size is the session's n_ctx (pre-set by the caller for its largest
  // request); the first call sizes it from its own prompt when session.n_ctx is
  // zero. A request larger than the session's cache is rejected outright rather
  // than silently wrapping the global layers' ring.
  const uint64_t required = start_pos + prompt.size() + tokens.size();
  // The session always owns a cache of its own, allocated here on first use if
  // it has none (n_ctx == 0 keeps its old meaning: size it from this request).
  // The cache is a real, identity-bearing session set, so every runtime bound
  // to it is keyed by its id and can be released with it; nothing is adopted
  // from a runtime-owned set.
  //
  // Storage pruning: a session pre-set to a large context allocates its global
  // layers in 256-position pages sized to this request, not to n_ctx. The
  // launch geometry stays n_ctx, so a position below capacity lands in the slot
  // a full set would use and the logits are bit-identical. A later request that
  // needs more pages grows the set here, at the request boundary, before any
  // work: the old runtimes are released (their captures bind the old set), the
  // set is reallocated with the larger capacity, and the rows it already holds
  // are copied into the new one — every position keeps its slot, so the request
  // still reuses its prefix. A model with recurrent state carries that state
  // the same way: the session publishes its state set before the old identity
  // is released (below), so the memory moves with the rows instead of
  // restarting.
  constexpr uint64_t kKvPage = 256;
  constexpr uint64_t kKvRoom = uint64_t(planner::kMaxVerifyRows);
  auto page_up = [](uint64_t v) { return (v + kKvPage - 1) / kKvPage * kKvPage; };
  auto page_fit = [&](uint64_t want, uint64_t n_ctx) {
    return kv_pages_enabled() ? std::min(n_ctx, page_up(want)) : n_ctx;
  };
  if (!session.caches || session.cache_id == 0) {
    const uint64_t alloc_ctx = session.n_ctx != 0 ? session.n_ctx : required;
    const uint64_t capacity = page_fit(required + kKvRoom, alloc_ctx);
    if (!kv_session_allocate_capacity(m, session, alloc_ctx, capacity)) {
      std::cerr << "[prefill-cuda] cannot allocate the session KV cache\n";
      return 0;
    }
    // Build the session's verify set here, at the request boundary that
    // minted its cache identity, not inside the first decode step that needs
    // a width. With a warmed identity this is a map hit; without one (a
    // session that did not adopt a load-warmed set) it is the envelope's
    // build, and a decode step must not pay it: measured at 1.7-2.2 s of
    // builds and captures, charged to the first decode call of every session.
    // A mode that can never verify builds nothing: off and reckless. The
    // forced-closed seam builds the set like any auto run: it forces the
    // gate, not the session setup, and skipping the set would move that
    // setup (measured at 3% of decode) into the cell it measures.
    if (!mtp_path && !gc_enabled && spec_mode() != SpecMode::Off &&
        spec_mode() != SpecMode::Reckless)
      warm_verify_set(m, session.n_ctx, session);
  } else if (session.capacity != 0 &&
             session.capacity < session.n_ctx && required > session.capacity) {
    const uint64_t old = session.capacity;
    const uint64_t target =
        page_fit(std::max(required + kKvRoom, 2 * old), session.n_ctx);
    // The rows below the old capacity keep their slots in the new set, so the
    // grow carries the used prefix over and this request reuses it — for a
    // model with recurrent state too. The state set is published on the
    // session (`states`) independently of the cache identity, and the runtime
    // that replaces the one bound to the old cache adopts it back, so the
    // recurrent memory moves with the KV rows instead of restarting: the
    // session's state and its host checkpoints both survive the release. A
    // model with no recurrent state has neither and takes the same path.
    // The verify set bound to the old identity is detached before the release
    // and rebound to the grown set after it: a width's graph, plan and warmed
    // buffers do not depend on the cache, only its recording does. Rebuilding
    // the envelope here would charge the growth 1.7-2.2 s inside a decode
    // step; rebinding re-records each width the next time it is used.
    //
    // The recurrent state set moves with the rows: publish the live runtime's
    // set onto the session before the release, so the runtime built for the new
    // identity adopts it (build_decode_runtime) instead of a fresh one at 0.
    // Without this a reuse that continues the live state (no checkpoint
    // restore) hands the prefill a scan starting past 0 on a state at 0.
    if (model_has_recurrent_state(m) &&
        decode_runtime_identity(m, session.n_ctx, session) != 0)
      kv_session_publish_states(m, session);
    auto verify_set = take_verify_set(m, session.n_ctx, session.cache_id,
                                      session_style_id(&session));
    release_session_runtimes(m, 0, session.cache_id);
    session.runtime_owner.reset();
    if (!kv_session_allocate_capacity(m, session, session.n_ctx, target,
                                      /*copy_prefix=*/true)) {
      // The allocation assigns only on success: the session still owns the
      // old set, so the detached runtimes still belong to it.
      register_verify_set(m, session.n_ctx, session, std::move(verify_set));
      std::cerr << "[prefill-cuda] cannot grow the session KV cache\n";
      return 0;
    }
    if (verify_set) {
      rebind_verify_set(*verify_set, session);
      register_verify_set(m, session.n_ctx, session, std::move(verify_set));
    }
    std::fprintf(stderr, "[kv] grew the session set %llu -> %llu (n_ctx %llu)\n",
                 (unsigned long long)old, (unsigned long long)session.capacity,
                 (unsigned long long)session.n_ctx);
  }
  const uint64_t n_ctx = session.n_ctx;
  if (n_ctx < required) return 0;
  if (kv_position_limit(session) < required) {
    std::cerr << "[prefill-cuda] the session cache cannot hold this request\n";
    return 0;
  }

  const uint64_t prefill_start = start_pos + prefix_len;
  const std::span<const uint64_t> suffix = prompt.subspan(prefix_len);

  // `prompt` is the full accepted sequence this request extends; `suffix` is
  // only what the cache still needs prefilled. The spec drafter is seeded with
  // the former so its n-gram tables cover the whole session, not just the
  // reuse tail.
  const uint64_t done = prefill_decode_cuda_impl(
      m, suffix, prefill_start, tokens, n_ctx, use_prefill, &session, prompt,
      sample_mask, logits_out, restore_state, reset_state);
  if (done == 0) return 0;

  // Record every token whose KV this call actually wrote, for the next
  // request's prefix match: the prompt, then the generated tokens the decode
  // loop fed back. The loop at `step` fed tokens[0..step-2] (tokens[0] is fed at
  // step 1 and the last generated token is never fed — it was only sampled), so
  // the cache holds prompt + tokens[0..done-2]. Recording only the prompt (the
  // old behaviour) re-prefilled a session's own generation on every later turn.
  if (start_pos == 0) {
    session.filled_tokens.assign(prompt.begin(), prompt.end());
    const uint64_t fed = (done > 1) ? done - 1 : 0;
    for (uint64_t j = 0; j < fed; ++j)
      session.filled_tokens.push_back(static_cast<uint64_t>(tokens[j]));
  } else {
    session.filled_tokens.clear();
  }
  return done;
}

#endif


#ifndef SONICBOOM_USE_CUDA

uint64_t generate_prefill_spine_cuda(const Gemma4Model&,
                                     std::span<const uint64_t>, uint64_t,
                                     std::span<int64_t>, uint64_t, bool) {
  return 0;  // built without CUDA: no device prefill is available
}

uint64_t generate_prefill_spine_cuda_prefix(const Gemma4Model&,
                                            std::span<const uint64_t>, uint64_t,
                                            std::span<int64_t>,
                                            planner::KvCacheSession&, bool,
                                            uint64_t* n_reused_out,
                                            std::span<const uint8_t>,
                                            std::span<float>) {
  if (n_reused_out) *n_reused_out = 0;
  return 0;  // built without CUDA: no device prefill is available
}

SampledState* sampled_state_new() { return nullptr; }

void sampled_state_free(SampledState*) {}

bool sampled_state_store_logits(SampledState&, std::span<const float>) {
  return false;
}

int64_t sampled_first_token_cuda(const Gemma4Model&, SampledState&,
                                 planner::KvCacheSession&, uint64_t,
                                 const nn::SamplingParams&,
                                 std::span<const int64_t>,
                                 std::span<const uint8_t>) {
  return -1;
}

int64_t sampled_step_cuda(const Gemma4Model&, uint64_t, uint64_t,
                          planner::KvCacheSession&,
                          const nn::SamplingParams&,
                          std::span<const int64_t>,
                          std::span<const uint8_t>) {
  return -1;  // built without CUDA: no device decode is available
}

bool score_spine_cuda(const Gemma4Model&, std::span<const uint64_t>, uint64_t,
                      double& sum_nll, uint64_t& n_scored) {
  sum_nll = 0;
  n_scored = 0;
  return false;  // built without CUDA: no device scoring
}

bool score_spine_cuda_trace(const Gemma4Model&, std::span<const uint64_t>,
                            uint64_t, size_t, ScoreTrace& trace,
                            double& sum_nll, uint64_t& n_scored) {
  trace = ScoreTrace{};
  sum_nll = 0;
  n_scored = 0;
  return false;  // built without CUDA: no device scoring
}

bool score_spine_cuda_prefill_trace(const Gemma4Model&,
                                    std::span<const uint64_t>, uint64_t, size_t,
                                    ScoreTrace& trace, double& sum_nll,
                                    uint64_t& n_scored) {
  trace = ScoreTrace{};
  sum_nll = 0;
  n_scored = 0;
  return false;  // built without CUDA: no device scoring
}

void spec_session_decay(planner::KvCacheSession&) {}

#endif



}  // namespace sonicboom::model
