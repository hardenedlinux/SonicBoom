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

// ---------------------------------------------------------------------------
// B3: the row-invariant verify step. One verify graph per row count: the decode
// graph emitted with `rows` query positions, run through the verify phase's
// passes (decode fusions, KV append left on attention), planned and captured as
// its own graph. Sharing the decode runtime's cache is the point: the verify
// appends rows at pos..pos+rows-1 exactly as `rows` plain decode steps would, so
// the cache after a verify is the cache a chained decode would have written.
//
// The graphs are held in one set per (model, n_ctx, cache identity). The load
// warm-up builds and captures every row count the policy can reach, so no
// request pays graph construction or capture; the set shares the session's KV
// cache and the process-wide device-resident weights, and each runtime's
// staging buffers are sized for the widest row set (planner::kMaxVerifyRows).
// ---------------------------------------------------------------------------
// The row buckets a verify step runs in. Counts 2..16 are each their own
// bucket; above that the buckets widen to 24, 32, 48 and 64. A step with r
// rows runs the smallest bucket >= r, so the set holds one captured graph per
// bucket (19) rather than one per reachable width (63), while every width in
// 2..64 stays reachable. The rows a step adds past its own feed repeat the
// last draft token: their logits are ignored and their KV entries lie beyond
// the accepted length, where the next steps overwrite them in order.
constexpr int kVerifyBuckets[] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                  12, 13, 14, 15, 16, 24, 32, 48, 64};


// The smallest bucket that can serve `rows` rows, or 0 above the envelope.
int verify_bucket_of(int rows) {
  for (int b : kVerifyBuckets)
    if (b >= rows) return b;
  return 0;
}


// The largest bucket that fits in `rows` positions, or 0 when none does. This
// is the widest step whose whole launch (its own rows plus the bucket's
// padding) stays inside the requested span.
int verify_bucket_at_most(int rows) {
  int b = 0;
  for (int x : kVerifyBuckets)
    if (x <= rows) b = x;
  return b;
}


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_verify_runtimes;


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<MtpRuntime>>
    g_mtp_runtimes;


// The widest verify the current mode can run. "on" verifies at one fixed cap,
// so only that row count is reachable; "auto" and an undecided mode (the probe
// may still select auto) can verify every length the policy proposes, up to
// the envelope unless the environment shortens the cap. The cost measurement
// prices every knot of its band, and the deepest knot is the 64-row bucket, so
// the pricing path builds the whole envelope whatever the mode's own cap is:
// the record belongs to the build, and a process of any mode may be the one
// that prices it. The record still covers every length (the ones between
// knots are interpolated).
static int verify_row_limit() {
  const SpecMode mode = spec_mode();
  const int cap =
      int(std::min<int64_t>(kSpecMaxDrafts, spec_max_drafts(spec_adaptive())));
  if (g_spec_pricing) return verify_bucket_of(int(kSpecMaxDrafts) + 1);
  if (mode == SpecMode::Off) return 1;
  return verify_bucket_of(cap + 1);
}


// Whether this recipe's verify widths are warmed and captured at load. A recipe
// with routed experts or recurrent state cannot be warmed (§10), and with the
// decode graph disabled nothing can be captured; for those, building the whole
// envelope at load buys no capture, and each width's backend holds device
// memory for the life of the process (measured: ~55 MB per width on the 35B
// MoE), so the widths are built one at a time when a verify first reaches
// them, under the same headroom rule.
bool verify_capturable(const Gemma4Model& m) {
  return cuda_graph_decode_enabled() && !model_has_routed_experts(m) &&
         !model_has_recurrent_state(m);
}


// Warm one row count and, when `capture`, record its step. The warm-up run
// allocates every pooled buffer and uploads the weights the capture pass then
// only records. Its KV stores are suppressed: the rows it would append land on
// the cache's ring at positions past the session's live length, which a
// sliding-window ring maps onto live slots. The ids and position are
// placeholders, every real call stages its own before replay. The capture reads
// the token ids from `tokens_buf_` and the base position from `pos_buf_`, both
// restaged before every replay, so one capture per row count serves every call
// at any depth. Returns whether the runtime ended up captured.
static bool warm_verify_runtime(VerifyRuntime& rt, uint64_t n_ctx, int rows,
                                bool capture) {
  const uint64_t warm_pos = n_ctx > uint64_t(rows) ? n_ctx - uint64_t(rows) : 0;
  const std::vector<uint64_t> warm(size_t(rows), 0);
  std::vector<sx::Bytes> warm_in{encode_i64(0), encode_i64(warm_pos)};
  rt.add_steer(warm_in);
  auto warm_run = [&]() {
    return bool(rt.exec->execute(rt.plan, rt.snap, warm_in));
  };
  std::vector<sx::Bytes> in{encode_i64(0), encode_i64(0)};
  rt.add_steer(in);
  auto run = [&]() {
    return bool(rt.exec->execute(rt.plan, rt.snap, in));
  };
  rt.cuda->set_kv_write_suppressed(true);
  const bool warmed = rt.cuda->set_prefill_tokens(warm) &&
                      rt.cuda->set_verify_pos(warm_pos, rows) && warm_run();
  rt.cuda->set_kv_write_suppressed(false);
  if (!warmed) return false;
  rt.cuda->synchronize();
  rt.warmed = true;
  if (!capture) return true;
  // Capture records the launches without executing them, so the graph bakes the
  // session's pointers while no kernel writes a row of it.
  if (rt.cuda->set_prefill_tokens(warm) && rt.cuda->set_verify_pos(0, rows))
    rt.prog = rt.cuda->record_step(run);
  return bool(rt.prog);
}


// Build every row count the mode can reach, bound to `session`'s cache, and
// capture them here at load. Each row count is its own shape-specialized graph
// (the verify attribute scales every node), so "one runtime" is the set, not a
// re-planned graph: the cache, the device-resident weights and the process-wide
// scratch allocator are shared. A build failure for one row count leaves that
// slot empty; a verify at that width then fails cleanly instead of silently
// running another graph.
static std::unique_ptr<VerifySet> build_verify_set(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, int limit_override = 0) {
  auto set = std::make_unique<VerifySet>();
  set->cache = session.caches;
  set->cache_id = session.cache_id;
  const int limit =
      std::min<int>(planner::kMaxVerifyRows,
                    limit_override > 0 ? limit_override : verify_row_limit());
  if (limit < 2) return nullptr;
  // Only the bucket widths are built; every row count up to `limit` rounds up
  // to one of them.
  const int build_upto = verify_bucket_at_most(limit);
  if (build_upto < 2) return nullptr;
  // Each bucket's warm-up executes a verify step on the session; a recipe with
  // routed experts or recurrent state is neither warmed nor captured (§10).
  const bool graphs = verify_capturable(m);
  // A recipe that is not warmed claims no device memory here: its runtimes run
  // through the executor and allocate their working set on first use. On a
  // device already below the warm headroom those allocations cannot be served,
  // so the set is not built at all; every width then prices as unusable and
  // the loop takes the plain step (the same behaviour as a mode that never
  // verifies). A dense recipe is covered by the memory floor in the warm loop
  // below, which measures the same headroom before each warm.
  uint64_t free_before = 0;
  (void)planner::device::free_bytes(&free_before);
  if (!graphs && free_before != 0 && free_before < kVerifyWarmHeadroomBytes)
    return nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  int built = 0;
  for (int rows : kVerifyBuckets) {
    if (rows > build_upto) break;
    auto rt = build_verify_runtime(m, n_ctx, rows, session);
    if (!rt) continue;
    set->rows[size_t(rows)] = std::move(rt);
    ++built;
  }

  // Warm and capture. The four anchor widths are paid first: they carry the
  // load cost curve's knots and include the probe's k = 1, so a request's first
  // bootstrap and the policy's first decision find their graphs captured.
  // The widest reachable width is paid next (the evidence bootstrap verifies
  // there). With the budget spent, the remaining widths stay built but
  // uncaptured: they run the same graph and kernels through the set's executor
  // without a graph launch, and no build or capture moves into a request.
  int order[planner::kMaxVerifyRows + 1];
  int n_order = 0;
  bool queued[planner::kMaxVerifyRows + 1] = {};
  bool anchor_row[planner::kMaxVerifyRows + 1] = {};
  auto enqueue = [&](int rows, bool anchor) {
    if (rows < 2 || rows > build_upto) return;
    if (anchor) anchor_row[rows] = true;
    if (queued[rows]) return;
    queued[rows] = true;
    order[n_order++] = rows;
  };
  for (int rows : {2, 4, 8, 16}) enqueue(rows, /*anchor=*/true);
  enqueue(build_upto, /*anchor=*/true);
  for (int rows : kVerifyBuckets) enqueue(rows, /*anchor=*/false);

  int captured = 0, warmed = 0;
  bool warmed_bucket[planner::kMaxVerifyRows + 1] = {};
  int limit_rows = build_upto;
  bool memory_stop = false;
  for (int i = 0; graphs && i < n_order; ++i) {
    const int rows = order[i];
    VerifyRuntime* rt = set->rows[size_t(rows)].get();
    if (!rt) continue;
    // The anchors are always paid; the rest only while the set's share of the
    // load budget lasts (the curve measures in the rest of it). A budget stop
    // leaves those widths built and usable through the executor (a later call
    // allocates them), so it does not shrink the envelope.
    if (!anchor_row[rows] && elapsed_ms() >= kSpecVerifySetBudgetMs) break;
    // The memory floor: a warm claims device memory for the rest of the
    // process, and a later prefill needs its own working set. Stop paying
    // (and claiming) once the next warm could push the device under it, and
    // shrink the envelope to the widths that did warm (below).
    uint64_t free_b = 0;
    const bool have_free = planner::device::free_bytes(&free_b);
    if (have_free && free_b < kVerifyWarmHeadroomBytes) {
      memory_stop = true;
      break;
    }
    if (warm_verify_runtime(*rt, n_ctx, rows, /*capture=*/true)) {
      ++warmed;
      warmed_bucket[rows] = true;
      if (rt->prog) ++captured;
      continue;
    }
    // A failed warm under memory pressure means this width cannot run here:
    // release it so its partial buffers return to the pool. A capture failure
    // without pressure leaves the runtime in place: it runs the same graph
    // through the executor.
    if (have_free) {
      uint64_t after_b = 0;
      if (planner::device::free_bytes(&after_b) &&
          after_b >= kVerifyWarmHeadroomBytes)
        continue;
    }
    memory_stop = true;
    set->rows[size_t(rows)].reset();
    limit_rows = std::min(limit_rows, rows - 1);
    --built;
  }
  // Under memory pressure the envelope is the largest bucket whose whole run
  // warmed: the warm order pays anchors out of order, so "the widest warmed"
  // can sit above an unaffordable gap, and a width in that gap would allocate
  // its runtime inside a request. A width past the gap would be reachable only
  // by stepping over it, which the bucket lookup never does.
  if (memory_stop) {
    int contiguous = 1;
    for (int rows : kVerifyBuckets) {
      if (rows > build_upto) break;
      if (!warmed_bucket[rows] || !set->rows[size_t(rows)]) break;
      contiguous = rows;
    }
    limit_rows = std::min(limit_rows, contiguous);
  }
  // Widths above the servable limit are released too: the policy is clamped to
  // the limit, so nothing can reach them, and their host plans are dead weight.
  for (int rows : kVerifyBuckets) {
    if (rows <= limit_rows) continue;
    if (set->rows[size_t(rows)]) {
      set->rows[size_t(rows)].reset();
      --built;
    }
  }
  set->limit = verify_bucket_at_most(limit_rows);
  if (spec_diag_enabled()) {
    uint64_t free_b = 0;
    (void)planner::device::free_bytes(&free_b);
    std::fprintf(stderr,
                 "[spec-cost] verify set rows=2..%d (buckets) built=%d "
                 "warmed=%d captured=%d %.0fms budget=%.0fms free=%llu->%llu\n",
                 build_upto, built, warmed, captured, elapsed_ms(),
                 kSpecVerifySetBudgetMs, (unsigned long long)free_before,
                 (unsigned long long)free_b);
  }
  return built > 0 ? std::move(set) : nullptr;
}


// Build (or fetch) the verify set bound to `session`'s cache. Keyed by the
// cache identity as well as the shape: a capture is only replayable against the
// set it was recorded with, and a second session must not evict the first
// session's captures. Returns nullptr when the mode never verifies (except
// under the cost measurement, which needs the runtimes to price them) or on a
// build/plan failure.
static VerifySet* get_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                                 const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  // The decode-dealt verify set exists only for modes that run it; reckless
  // verifies through the prefill path (verify_step_reckless).
  if (spec_mode() == SpecMode::Reckless) return nullptr;
  if (spec_mode() == SpecMode::Off && !g_spec_pricing) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_verify_runtimes.find(key);
    if (it != g_verify_runtimes.end()) return it->second.get();
  }

  // A recipe that cannot be warmed or captured builds no width here: the set
  // is registered empty and get_verify_runtime builds each width on first use.
  // Building the envelope at load would hold one backend's device memory per
  // width (see verify_capturable) with no capture to amortize it.
  if (!verify_capturable(m)) {
    auto set = std::make_unique<VerifySet>();
    set->cache = session.caches;
    set->cache_id = session.cache_id;
    set->limit = 0;  // no built limit: each width is priced when reached
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_verify_runtimes.find(key);
    if (it != g_verify_runtimes.end()) return it->second.get();
    VerifySet* raw = set.get();
    g_verify_runtimes.emplace(key, std::move(set));
    return raw;
  }

  auto set = build_verify_set(m, n_ctx, session);
  if (!set) return nullptr;
  if (tune_resolution_failed("verify set")) return nullptr;

  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_verify_runtimes.find(key);
  if (it != g_verify_runtimes.end()) return it->second.get();
  VerifySet* raw = set.get();
  g_verify_runtimes.emplace(key, std::move(set));
  return raw;
}


void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                            const planner::KvCacheSession& session) {
  // §10: no warm (or captured) run is executed for a recipe with recurrent
  // state or routed experts — the former would advance its state, the latter
  // would stream expert weights. Such a recipe builds no width at load at all:
  // this call only registers the session's (empty) set, and each width is
  // built when a verify first reaches it (get_verify_runtime).
  (void)get_verify_set(m, n_ctx, session);
}


// Detach the session's verify set from its cache identity so a KV growth can
// rebind it to the grown set instead of releasing every width and rebuilding
// the envelope inside a decode step (measured: 1.7-2.2 s of graph builds and
// captures per grown identity, all of it inside the first verify of the new
// identity). The set keeps the old cache set alive until rebind drops it.
std::unique_ptr<VerifySet> take_verify_set(
    const Gemma4Model& m, uint64_t n_ctx, uint64_t cache_id,
    uint64_t style_id) {
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it =
      g_verify_runtimes.find(std::make_tuple(&m, n_ctx, cache_id, style_id));
  if (it == g_verify_runtimes.end()) return nullptr;
  auto set = std::move(it->second);
  g_verify_runtimes.erase(it);
  return set;
}


// Point a detached set at the session's new cache identity. Every width's
// backend adopts the new set (and, for a recurrent recipe, the state set the
// session published). A recording is dropped: the growth changed the cache
// buffers' device pointers and the slot count their launches carried, so the
// recorded graph cannot be replayed. The graph, the plan and the warmed
// buffers stay; run_verify_step re-records the step from them at its next
// call, which costs a capture rather than a rebuild-and-warm of the width.
void rebind_verify_set(VerifySet& set,
                              const planner::KvCacheSession& session) {
  set.cache = session.caches;
  set.cache_id = session.cache_id;
  for (auto& slot : set.rows) {
    VerifyRuntime* rt = slot.get();
    if (!rt) continue;
    rt->cuda->share_caches(session);
    rt->cache = session.caches;
    rt->cache_id = session.cache_id;
    if (rt->prog) {
      rt->prog.reset();
      rt->recapture = true;
      rt->capture_failed = false;
    }
  }
}


// Register a detached set under the session's current identity. First insert
// wins, as in get_verify_set: a set built concurrently for the same identity
// keeps its place and this one is dropped.
void register_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                                const planner::KvCacheSession& session,
                                std::unique_ptr<VerifySet> set) {
  if (!set) return;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  if (g_verify_runtimes.find(key) != g_verify_runtimes.end()) return;
  g_verify_runtimes.emplace(key, std::move(set));
}


// The verify graph for one width, from the session's set. A capturable
// recipe's widths were built by the load warm-up (see build_verify_set); a
// recipe that cannot be captured builds the one width here, on first use, and
// keeps it only if the device still has the warm headroom afterwards.
static VerifyRuntime* get_verify_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                         int rows,
                                         const planner::KvCacheSession& session) {
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  VerifySet* set = get_verify_set(m, n_ctx, session);
  if (!set) return nullptr;
  if (VerifyRuntime* rt = set->rows[size_t(bucket)].get()) return rt;
  // A capturable set was built whole at load; a null slot there means the
  // width was trimmed for memory and must not be rebuilt inside a request.
  if (verify_capturable(m)) return nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    if (set->failed[size_t(bucket)]) return nullptr;
  }
  // What the build may draw on, not what the driver happens to hold: the
  // blocks the pool parked (a previous turn's verify widths, a grown cache's
  // old extent) are handed back to the driver when a request does not fit.
  uint64_t avail_b = 0;
  if (planner::device::available_bytes(&avail_b) &&
      avail_b < kVerifyWarmHeadroomBytes)
    return nullptr;
  auto built = build_verify_runtime(m, n_ctx, bucket, session);
  if (!built) return nullptr;
  // The build claims a backend's buffers for the life of the process. Keep it
  // only when the device still has the headroom a later prefill needs; the
  // discarded runtime's buffers are parked in the pool, so trim them back to
  // the driver rather than leaving the device that short, and record the
  // width so this request does not rebuild it just to discard it again.
  if (planner::device::available_bytes(&avail_b) &&
      avail_b < kVerifyWarmHeadroomBytes) {
    built.reset();
    planner::device::trim();
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    set->failed[size_t(bucket)] = true;
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto& slot = set->rows[size_t(bucket)];
  if (!slot) slot = std::move(built);
  return slot.get();
}


// The widest width the session's set will serve, without building it. 0 when
// no set exists: a mode that never verifies, or one whose load has not run.
int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
                              const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return 0;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it == g_verify_runtimes.end() ? 0 : it->second->limit;
}


// Whether the session's set already holds this width's runtime, without
// building anything. A resident runtime has claimed its buffers: running it
// asks the device for nothing, so the warm headroom below is a build-time
// requirement, not a standing one. (A lazy set's widths are built by the
// warm-up that prices the curve; checking the free bytes alone would then
// price every measured width unusable and the gate would starve itself.)
bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
                            const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return false;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return false;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it != g_verify_runtimes.end() &&
         it->second->rows[size_t(bucket)] != nullptr;
}


// Whether this width was built once and discarded for lack of headroom. Such a
// width is not rebuilt inside the same request (another attempt would be
// discarded the same way); a narrower width is offered instead.
bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
                           const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return false;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return false;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it != g_verify_runtimes.end() && it->second->failed[size_t(bucket)];
}


bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
                             const planner::KvCacheSession& session) {
  VerifyRuntime* rt = get_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return false;
  if (rt->prog) return true;
  // A width that was already built needs no headroom to run; only a width
  // this call just built did (get_verify_runtime enforced it there).
  if (verify_resident(m, n_ctx, rows, session)) return true;
  uint64_t free_b = 0;
  return !planner::device::free_bytes(&free_b) ||
         free_b >= kVerifyWarmHeadroomBytes;
}


// The same row-invariant graph for the opt-in prefill path
// (SONICBOOM_REPRO_PREFILL=decode). The spec verify set is mode-gated — it is
// built only when speculation runs — but prefix-reuse identity holds regardless
// of the spec mode, so this path keeps its own set, keyed the same way and
// built lazily for the widths it actually visits (16 rows and a remainder).
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t, int>,
                std::unique_ptr<VerifyRuntime>>
    g_repro_verify_runtimes;


// The non-greedy one-row runtime the repro prefill's last prompt token runs
// through. Built once per session cache and reused across requests; unlike the
// verify set it has no capture, so each call stages its own token and position.
// Keeping it here rather than building one per prefill keeps the pp number a
// measurement of the arithmetic, not of a graph build.
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<DecodeRuntime>>
    g_repro_eval_runtimes;


VerifyRuntime* get_repro_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session), rows);
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_repro_verify_runtimes.find(key);
    if (it != g_repro_verify_runtimes.end()) return it->second.get();
  }
  auto rt = build_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return nullptr;
  if (tune_resolution_failed("repro verify runtime")) return nullptr;
  // Warm and capture like the spec set. The warm-up's KV writes are suppressed,
  // so no live row of the session cache is touched before the first chunk. A
  // recipe with recurrent state pays no warm run (§10) — it would advance the
  // state — and its runtime is left uncaptured; the first real batch allocates
  // its buffers. Routed experts are warmed but never captured.
  if (!model_has_recurrent_state(m))
    (void)warm_verify_runtime(*rt, n_ctx, rows,
                              cuda_graph_decode_enabled() &&
                                  !model_has_routed_experts(m));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_repro_verify_runtimes.find(key);
  if (it != g_repro_verify_runtimes.end()) return it->second.get();
  VerifyRuntime* raw = rt.get();
  g_repro_verify_runtimes.emplace(key, std::move(rt));
  return raw;
}


// Forced-token runs: a grammar step with exactly one allowed token runs as one
// verify batch, whose row i is the plain decode at position start_pos+i. The
// spec set exists only for modes that speculate, and a forced run is
// grammar-driven and independent of speculation, so this set is its own, keyed
// like the others and built for every reachable width on first use (the first
// batch pays the replay, not the build).
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_forced_verify_runtimes;


static VerifyRuntime* get_forced_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_forced_verify_runtimes.find(key);
    if (it != g_forced_verify_runtimes.end())
      return it->second->rows[size_t(bucket)].get();
  }
  auto built = build_verify_set(m, n_ctx, session, planner::kMaxVerifyRows);
  if (!built) return nullptr;
  if (tune_resolution_failed("forced verify set")) return nullptr;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_forced_verify_runtimes.find(key);
  if (it != g_forced_verify_runtimes.end())
    return it->second->rows[size_t(bucket)].get();
  VerifySet* raw = built.get();
  g_forced_verify_runtimes.emplace(key, std::move(built));
  return raw->rows[size_t(bucket)].get();
}


// V2: the startup probe behind an unset SONICBOOM_SPEC. One plain decode step
// and one k=1 verify step are timed on this GPU (after untimed warm replays);
// their ratio decides the generation loop, because it is the price of a verify
// row relative to a plain step. A k=1 iteration emits at most 2 tokens
// (E(1,a) = 1 + a) for `ratio` plain steps, so even perfect acceptance is
// unprofitable once the ratio exceeds 2. The probe only rules out the GPU
// where speculation cannot pay at any workload; which workload pays is the
// length policy's decision, made from measured acceptance, not from the
// startup probe. A ratio below kSpecProbeAutoRatio therefore selects auto.
//
// The result is cached per SM in the Q1 autotune file under
// ("spec_verify_ratio", "decode"), so only the first process on a GPU pays the
// probe. SONICBOOM_SPEC_PROBE_MS="<plain_ms>,<verify_ms>" replaces the measured
// pair (the test seam; measurement only, no kernel changes).
constexpr double kSpecProbeAutoRatio = 2.0;


// The probe measures whole replays: the captured plain step (position staging,
// graph replay, token readback) against the captured 2-row verify step (token
// + position staging, replay, sync). Both include the same host round-trip, so
// the ratio compares the device work, not the launch overhead.
static bool spec_probe_measure(const Gemma4Model& m, DecodeRuntime* rt,
                               uint64_t n_ctx, uint64_t pos,
                               const planner::KvCacheSession* session,
                               uint64_t& verify_cache_id, double& plain_ms,
                               double& verify_ms) {
  // §10: the probe replays a plain step and a verify step on the live cache;
  // a recipe with recurrent state is never measured.
  if (model_has_recurrent_state(m)) return false;
  if (!cuda_graph_decode_enabled() || !rt || !rt->prog) return false;
  if (pos + 2 > n_ctx) return false;  // the k=1 verify appends 2 rows
  // The probe's verify runtime is bound to the same cache as the decode runtime
  // it measures: the caller's session cache when there is one, otherwise the
  // anonymous runtime's own (published into a local identity).
  planner::KvCacheSession local;
  const planner::KvCacheSession* kv = session;
  if (!kv || !kv->caches || kv->cache_id == 0) {
    rt->cuda->publish_cache(local);
    kv = &local;
  }
  if (!kv->caches || kv->cache_id == 0) return false;
  verify_cache_id = kv->cache_id;
  VerifyRuntime* vrt = get_verify_runtime(m, n_ctx, 2, *kv);
  if (!vrt || !vrt->prog) return false;
  // Built after the verify runtime: its construction may have grown the global
  // scratch, and the plain step's capture must still be replayable.
  if (!rt->cuda->capture_resources_ok(kv->cache_id)) return false;

  auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
  };
  auto plain = [&](uint64_t p) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    float tok = -1.0f;
    hal::StepProgram* step_prog = rt->step_at(p);
    if (!step_prog || !rt->cuda->set_pos(p) || !step_prog->replay() ||
        !rt->cuda->read_token(&tok))
      return -1.0;
    return ms_since(t0);
  };
  const uint64_t ids[2] = {1, 1};
  auto verify = [&](uint64_t p) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    if (!vrt->cuda->stage_prefill_tokens(
            *vrt->prog, std::span<const uint64_t>(ids, 2)) ||
        !vrt->cuda->stage_verify_pos(*vrt->prog, p, 2) ||
        !vrt->prog->replay() || !vrt->prog->sync())
      return -1.0;
    return ms_since(t0);
  };
  // Warm both replays untimed (the verify capture's first replay included),
  // then time one of each at the same position. The rows the probe writes are
  // rows the caller is about to overwrite: prefill/decode writes every
  // position before any attention extent can read it.
  if (plain(pos) < 0.0 || verify(pos) < 0.0) return false;
  const double p_ms = plain(pos);
  const double v_ms = verify(pos);
  if (!(p_ms > 0.0) || !(v_ms > 0.0)) return false;
  plain_ms = p_ms;
  verify_ms = v_ms;
  return true;
}


static bool spec_probe_injected(double& plain_ms, double& verify_ms) {
  const char* e = std::getenv("SONICBOOM_SPEC_PROBE_MS");
  if (!e || !*e) return false;
  char* end = nullptr;
  const double p = std::strtod(e, &end);
  if (end == e || *end != ',') return false;
  const char* v = end + 1;
  char* end2 = nullptr;
  const double q = std::strtod(v, &end2);
  if (end2 == v || *end2 != '\0' || !(p > 0.0) || !(q > 0.0)) return false;
  plain_ms = p;
  verify_ms = q;
  return true;
}


// Resolve the mode when SONICBOOM_SPEC was unset: load the cached ratio, or
// measure it once and store it. Returns the runtime to decode with — always
// `rt` itself: runtimes built under an undecided mode already carry the
// speculative program, and the loop dispatch only runs it when spec_enabled()
// is true, so the decision is a process-wide flag rather than a rebuild of the
// runtimes other sessions already hold.
DecodeRuntime* spec_resolve_probe(
    const Gemma4Model& m, DecodeRuntime* rt, uint64_t n_ctx, uint64_t pos,
    const planner::KvCacheSession* session) {
  // A recipe with recurrent state has no load-time probe: the probe measures
  // by decoding on the live session, which a recurrent state cannot repeat.
  // Its undecided mode resolves per model to auto instead (spec_mode_for): the
  // loop's shadow gate prices each length from measured verifies and keeps
  // k = 0 whenever a verify does not beat the plain step. Resolving per model
  // rather than into g_spec_mode keeps a dense model in the same process free
  // to probe.
  if (model_has_recurrent_state(m)) return rt;
  // A session's explicit gkvgc config disables speculation for its own probe
  // (dispatch also gates on the backend's kv_gc_ state); without one the env
  // decides, so the session default stays bit-identical to the env path.
  if ((session && session->kv_gc_cfg_explicit ? session->kv_gc_cfg.enabled
                                              : planner::kv_gc_config_from_env()
                                                    .enabled))
    return rt;
  if (!rt || env_spec_mode() != SpecMode::Undecided ||
      g_spec_mode != SpecMode::Undecided)
    return rt;
  double ratio = 0.0;
  bool measured = false;
  uint64_t verify_cache_id = 0;
  // P0: the probe's ratio is as much a property of the verify kernel as c(k)
  // is, so its key carries the same kernel/dispatch fingerprint. A rebuild or a
  // dispatch switch no longer reuses a ratio measured before it.
  const std::string ratio_key = std::string("decode/") + spec_kernel_fingerprint();
  if (const auto cached =
          mlir_tune::lookup_ratio("spec_verify_ratio", ratio_key)) {
    ratio = *cached;
  } else {
    double plain_ms = 0.0, verify_ms = 0.0;
    if (spec_probe_injected(plain_ms, verify_ms)) {
      ratio = verify_ms / plain_ms;
    } else {
      if (!spec_probe_measure(m, rt, n_ctx, pos, session, verify_cache_id,
                              plain_ms, verify_ms))
        return rt;  // no captured step (or no room): stay greedy, retry later
      ratio = ::sonicboom::tune::jitter_measured_ms(verify_ms) /
              ::sonicboom::tune::jitter_measured_ms(plain_ms);
      measured = true;
    }
    (void)mlir_tune::store_ratio("spec_verify_ratio", ratio_key, ratio);
  }
  const SpecMode mode = ratio < kSpecProbeAutoRatio ? SpecMode::Auto
                                                    : SpecMode::Off;
  g_spec_mode = mode;
  char line[80];
  std::snprintf(line, sizeof(line), "spec probe: ratio=%.2f → %s\n", ratio,
                mode == SpecMode::Auto ? "auto" : "off");
  std::cerr << line;
  if (measured) {
    // The probe's verify set is only a measurement; drop it so a decision for
    // off does not keep a second set of device buffers alive.
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    g_verify_runtimes.erase(std::make_tuple(&m, n_ctx, verify_cache_id,
                                            session_style_id(session)));
  }
  // No runtime is rebuilt here. Runtimes built while the mode was undecided
  // already carry the speculative program (build_decode_runtime), and the
  // dispatch gate decides whether it runs speculatively, so resolving auto
  // applies to every session — including one already bound to another cache —
  // without rebuilding anything it owns.
  return rt;
}


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, int>,
                std::unique_ptr<RecklessVerifyRuntime>>
    g_reckless_verify_runtimes;


static RecklessVerifyRuntime* get_reckless_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id, rows);
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_reckless_verify_runtimes.find(key);
    if (it != g_reckless_verify_runtimes.end()) return it->second.get();
  }
  auto rt = build_reckless_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return nullptr;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_reckless_verify_runtimes.find(key);
  if (it != g_reckless_verify_runtimes.end()) return it->second.get();
  RecklessVerifyRuntime* raw = rt.get();
  g_reckless_verify_runtimes.emplace(key, std::move(rt));
  return raw;
}


static bool verify_step_reckless(const Gemma4Model& m,
                                 std::span<const uint64_t> tokens,
                                 uint64_t start_pos,
                                 planner::KvCacheSession& session,
                                 std::span<int64_t> out) {
  const int rows = int(tokens.size());
  // A batch segment must be a wrap-free run inside the sliding-window ring
  // (generation's prefill splits there). A verify that would straddle a ring
  // boundary runs the plain decode steps instead: same rows, same positions,
  // the strict path's arithmetic. A steered session likewise stays on the
  // strict path: the reckless prefill graph carries no Steer node (and its
  // runtime registry is not keyed by the steering digest), while the decode
  // graph the strict steps run is.
  const uint64_t chunk = m.config.sliding_window > 0
                             ? m.config.sliding_window
                             : kDefaultPrefillChunk;
  if (session.style_layer >= 0 && !session.style_vector.empty())
    return decode_steps_spine_cuda(m, tokens, start_pos, session, out);
  if (m.config.sliding_window > 0 &&
      (start_pos % chunk) + uint64_t(rows) > chunk)
    return decode_steps_spine_cuda(m, tokens, start_pos, session, out);

  RecklessVerifyRuntime* rt =
      get_reckless_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return false;
  if (!rt->cuda->set_prefill_tokens(tokens) ||
      !rt->cuda->set_pos(start_pos))
    return false;
  const std::vector<sx::Bytes> in{encode_tokens(tokens),
                                  encode_i64(start_pos)};
  auto res = rt->exec->execute(rt->plan, rt->snap, in);
  if (!res || res->outputs.empty()) return false;
  const uint64_t d = m.config.embedding_length;
  const sx::Bytes& hidden_b = res->outputs[0];
  if (hidden_b.size() < uint64_t(d) * uint64_t(rows) * sizeof(float))
    return false;
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true))
    std::cerr << "[spec] reckless mode: output may differ between speculative "
                 "and plain decoding\n";
  const float* hf = reinterpret_cast<const float*>(hidden_b.data());
  const quant::QuantizedTensor& lm =
      m.weights.output.numel() == 0 ? m.weights.token_embd : m.weights.output;
  std::vector<float> h(d);
  std::vector<float> logits(m.config.vocab_size);
  for (int i = 0; i < rows; ++i) {
    const std::span<const float> row(hf + size_t(i) * d, d);
    // lm_head without its final softcap: the softcap is monotone, so the
    // argmax is unchanged, and its [vocab] tanh pass would dominate a row.
#ifdef SONICBOOM_USE_CUDA
    if (!nn::cuda::rms_norm(row, m.weights.output_norm,
                            m.config.rms_epsilon, h) ||
        !quant::matvec(lm, h, logits, quant::MatmulBackend::Cuda))
      return false;
#else
    if (!lm_head(m, row, logits, quant::MatmulBackend::CpuQ8K)) return false;
#endif
    out[size_t(i)] = int64_t(nn::argmax(logits));
  }
  return true;
}


// One verify width, run against an already-resolved runtime: replay the
// capture when it is still bound to this session's resources, otherwise run
// the same graph through the uncaptured executor, then read the per-row argmax
// back. `tag` prefixes the diagnostic, so a failure names the caller's path.
bool run_verify_step(const Gemma4Model& m,
                            planner::KvCacheSession& session,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos, VerifyRuntime* rt,
                            std::span<int64_t> out, const char* tag,
                            bool tentative_states) {
  auto fail = [tag](const char* why) {
    std::cerr << tag << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  const int capacity = rt->rows_capacity;
  if (capacity < rows) return fail("runtime is narrower than the feed");
  // Pad the feed up to the bucket the graph was built for: the extra rows
  // repeat the last draft token. Their logits are read back and discarded,
  // and their KV entries lie past the accepted length, where the next steps
  // overwrite them in order (the same rollback rejected drafts take).
  std::vector<uint64_t> padded;
  std::span<const uint64_t> staged = tokens;
  if (capacity > rows) {
    padded.assign(tokens.begin(), tokens.end());
    padded.resize(size_t(capacity), tokens.empty() ? 0 : tokens.back());
    staged = padded;
  }
  // A cache rebind (KV growth) dropped this width's recording: take it again
  // now, from the runtime's warmed buffers, so the width replays as it did
  // before the growth. The warm run is not repeated — its pooled buffers and
  // uploaded weights are still the runtime's. A tentative verify never
  // records: a recording bakes the commit form of a GdnScan.
  if (!tentative_states && rt->recapture && rt->warmed && !rt->capture_failed) {
    std::vector<uint64_t> warm(size_t(capacity), 0);
    std::vector<sx::Bytes> in{encode_i64(0), encode_i64(0)};
    rt->add_steer(in);
    auto run = [&]() {
      return bool(rt->exec->execute(rt->plan, rt->snap, in));
    };
    rt->cuda->synchronize();
    if (!rt->cuda->set_prefill_tokens(warm) ||
        !rt->cuda->set_verify_pos(0, capacity) ||
        !(rt->prog = rt->cuda->record_step(run)))
      rt->capture_failed = true;
    rt->recapture = false;
  }
  // Replay only while the capture's recorded resources are still this
  // session's; otherwise run the same graph through the uncaptured executor.
  // A tentative-state verify never replays: a capture records the commit form
  // of a GdnScan, and the flag cannot change what a recorded graph does.
  const bool replay_ok =
      !tentative_states && rt->prog &&
      rt->cuda->capture_resources_ok(session.cache_id);
  if (rt->prog && !replay_ok)
    log_capture_refusal("verify", m, session.n_ctx, session.cache_id);
  if (replay_ok) {
    // Stage the row token ids and the base position on the captured graph's
    // stream, then one replay: the whole verify step is one graph launch.
    if (!rt->cuda->stage_prefill_tokens(*rt->prog, staged) ||
        !rt->cuda->stage_verify_pos(*rt->prog, start_pos, capacity))
      return fail("staging failed");
    // The replay is async on the graph stream; the token readback must see the
    // completed step (the readback copy orders against the graph's stream).
    // The timing events bracket only the replay, so the curve prices device
    // work, not the staging or the host round-trip.
    (void)rt->prog->timing_begin();
    const bool replayed = rt->prog->replay();
    (void)rt->prog->timing_end();
    if (!replayed || !rt->prog->sync())
      return fail("graph replay failed");
  } else {
    // A tentative verify scans the session's recurrent state set. The set
    // belongs to the decode runtime the session's prefill/decode steps
    // advanced; a session caller never had it published into
    // KvCacheSession::states, so take it from the decode runtime (already
    // built by the steps that led here). A verify backend built without it
    // would scan a fresh zeroed state at position 0. Captures are never
    // replayed for a tentative verify, so adopting cannot disturb a recorded
    // graph.
    if (tentative_states) {
      kv_session_publish_states(m, session);
      const bool states_diff = session.states &&
          rt->cuda->states().get() != session.states.get();
      const bool hidden_diff = session.mtp_hidden &&
          rt->cuda->mtp_hidden().get() != session.mtp_hidden.get();
      if (states_diff || hidden_diff) rt->cuda->share_caches(session);
    }
    if (!rt->cuda->set_prefill_tokens(staged) ||
        !rt->cuda->set_verify_pos(start_pos, capacity))
      return fail("staging failed");
    std::vector<sx::Bytes> in{encode_i64(0), encode_i64(start_pos)};
    rt->add_steer(in);
    rt->cuda->set_recurrent_tentative(tentative_states);
    auto res = rt->exec->execute(rt->plan, rt->snap, in);
    rt->cuda->set_recurrent_tentative(false);
    if (!res) {
      std::cerr << tag << "execute failed: " << res.error().message << "\n";
      // A failed allocation has latched an out-of-memory error; the caller
      // handles the failure, so do not leave it for the next launch to abort
      // on (a real device fault stays latched).
      clear_cuda_oom();
      return false;
    }
  }
  float host[planner::kMaxVerifyRows];
  if (!rt->cuda->read_verify_tokens(host, capacity))
    return fail("token readback failed");
  for (int i = 0; i < rows; ++i) out[i] = int64_t(host[i]);
  return true;
}


bool verify_step_spine_cuda(const Gemma4Model& m,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos,
                            planner::KvCacheSession& session,
                            std::span<int64_t> out) {
  auto fail = [](const char* why) {
    std::cerr << "[spec] verify: " << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  if (rows <= 0 || rows > planner::kMaxVerifyRows || out.size() < tokens.size())
    return fail("bad row count");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  if (start_pos + uint64_t(rows) > kv_position_limit(session))
    return fail("positions exceed the session cache");
  if (spec_reckless_unsupported())
    return fail("reckless mode is unsupported under the strict numerics "
                "profile");
  // Reckless verifies through the prefill path instead of the decode-dealt
  // verify set; the per-row argmax is the prefill graph's hidden state
  // projected through the lm-head.
  if (spec_mode() == SpecMode::Reckless) {
    // The reckless path's GdnScan commits every row of the batch. A recurrent
    // model needs the tentative form and a rollback after the draft decision,
    // which only the decode-dealt verify set provides.
    if (model_has_recurrent_state(m))
      return fail("reckless verify needs the tentative state path, which the "
                  "prefill graph does not carry");
    if (!verify_step_reckless(m, tokens, start_pos, session, out))
      return fail("reckless prefill verify failed");
    return true;
  }
  VerifyRuntime* rt = get_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return fail("verify runtime build failed");
  // The whole bucket's rows are written, padding included, so the cache must
  // hold the bucket, not just the feed.
  if (start_pos + uint64_t(rt->rows_capacity) > kv_position_limit(session))
    return fail("the verify bucket exceeds the session cache");
  // A recurrent model's verify scans each GdnScan node tentatively: the
  // committed state stands until the caller resolves the batch with
  // verify_resolve_states (or discards it).
  return run_verify_step(m, session, tokens, start_pos, rt, out,
                         "[spec] verify: ", model_has_recurrent_state(m));
}


bool verify_resolve_states(const Gemma4Model& m,
                           planner::KvCacheSession& session, uint64_t keep) {
  if (!model_has_recurrent_state(m) || !session.states) return true;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  auto* set = static_cast<planner::StateSetDev*>(session.states.get());
  for (size_t i = 0; i < set->size(); ++i) {
    if (set->pending(i) == 0) continue;
    if (keep == 0) {
      set->discard(i);
      continue;
    }
    auto r = set->accept(i, keep);
    if (!r) {
      std::cerr << "[spec] state commit: " << r.error() << "\n";
      return false;
    }
  }
  return true;
}


// One batch of forced tokens: rows 2..15, the same per-row arithmetic as plain
// decode, through the set that does not depend on the speculation mode.
bool verify_step_forced_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out) {
  auto fail = [](const char* why) {
    std::cerr << "[grammar] verify: " << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  if (rows < 2 || rows > planner::kMaxVerifyRows || out.size() < tokens.size())
    return fail("bad row count");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  if (start_pos + uint64_t(rows) > kv_position_limit(session))
    return fail("positions exceed the session cache");
  if (spec_reckless_unsupported())
    return fail("reckless mode is unsupported under the strict numerics "
                "profile");
  VerifyRuntime* rt =
      get_forced_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return fail("verify runtime build failed");
  if (start_pos + uint64_t(rt->rows_capacity) > kv_position_limit(session))
    return fail("the verify bucket exceeds the session cache");
  // The caller takes every fed row of a forced batch, so the batch commits
  // whole; a recurrent model still scans tentatively so the padding rows the
  // bucket writes past the feed are dropped, not committed.
  const bool tentative = model_has_recurrent_state(m);
  if (!run_verify_step(m, session, tokens, start_pos, rt, out,
                       "[grammar] verify: ", tentative))
    return false;
  if (tentative && !verify_resolve_states(m, session, uint64_t(rows)))
    return fail("state commit failed");
  return true;
}

#endif


}  // namespace sonicboom::model
