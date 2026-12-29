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


// Internal to core/src/model: shared declarations for the gemma4 plan
// translation units (physical split of gemma4_plan.cpp). Not part of the
// Layer 2 surface; do not include from public headers.

#pragma once


#include <sonicboom/model/plan.h>
#include <sonicboom/model/recipe.h>

#include <sonicboom/runtime_features.h>
#include <sonicboom/compiler/BoomAnalysis.h>
#include <sonicboom/compiler/BoomBuilder.h>
#include <sonicboom/compiler/BoomConversion.h>
#include <sonicboom/compiler/BoomPasses.h>
#include <sonicboom/compiler/BoomStage.h>
#include <sonicboom/model/exec.h>
#include <sonicboom/nn/embedding.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/norm.h>
#include <sonicboom/nn/sampling.h>
#include <sonicboom/numerics.h>
#include <sonicboom/planner/cost_model.h>
#include <sonicboom/planner/draft_model.h>
#include <sonicboom/planner/ir_passes.h>
#include <sonicboom/planner/pipeline.h>
#include <sonicboom/planner/resource.h>
#include <sonicboom/planner/runtime_executor.h>
#include <sonicboom/planner/sonic_backend.h>
#include <sonicboom/planner/sonic_cuda_backend.h>
#include <sonicboom/sx/exec.h>

#include "emit.h"  // the recipe emitters
#include "prefill_split.h"  // the final-segment split policy
#include "../planner/autotune.h"        // B7 draft-length cost cache
#include "../planner/decision_registry.h"  // the plan-cache decision fingerprint
#include "../planner/device_pool.h"      // the sampled state's device logits buffer
#include "../planner/mlir_autotune.h"    // V2 spec probe ratio cache (Q1 file)
#include "../planner/reduce_mode.h"      // the per-device reduction mode
#include "../planner/expert_pool.h"       // the live gate's routing summary
#include "../planner/memory_budget.h"      // the one device-memory budget planner
#include "mlir/IR/BuiltinTypes.h"

#ifdef SONICBOOM_USE_CUDA
#include <cuda_runtime.h>  // cudaGetDeviceProperties (record device line)
#include <nvtx3/nvToolsExt.h>  // header-only NVTX (no libnvtx link)
#include <sonicboom/nn/cuda_elementwise.h>
#include <sonicboom/planner/gdn_state_dev.h>  // state checkpoints (section 11)
#include <sonicboom/quant/quantized_matmul_cuda.h>
#include "../nn/cuda_resident.h"  // attn_decode_plan_chunk (split-KV schedule)
#include "../quant/cuda_resident.h"  // warm_verify_gemv_wp (verify gemv split)
#include "../quant/mmq_upstream.h"   // mmq_up_warm (decode/verify MMQ pins)
#include "../spec_diag_counters.h"   // in-request first-use counters (SPEC_DIAG)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::model {


// Device-prefill segment size for a model with no sliding window. The chunk
// exists to keep a prefill segment a wrap-free run inside the KV ring; with no
// window there is no ring to stay inside, so any positive value is correct and
// the choice is a pure capacity/launch-geometry one (it only bounds the prefill
// graph's token buffer). 512 matches the segment size the windowed models use.
inline constexpr uint64_t kDefaultPrefillChunk = 512;


// B6/B7/B3: the largest draft budget one speculative step verifies. One step
// runs at most kSpecMaxDrafts + 1 = 64 rows, the envelope the row-invariant
// verify step is built and tested for and the row headroom the decode backend
// reserves (planner::kMaxVerifyRows).
inline constexpr int64_t kSpecMaxDrafts = 63;


// SONICBOOM_SPEC selects the generation loop:
//   off      the plain greedy loop (B1's program, step per token);
//   on       the speculative program: draft, verify, accept;
//   auto     the same program with the draft length decided by policy (B7);
//   reckless auto's policy, but the verify rows run through the batch prefill
//            kernels instead of the decode graph dealt over rows. That is
//            faster on the batched matmuls and gives up the row-invariance
//            guarantee: a speculative run may emit a different token stream
//            than plain decoding would (the mode logs this once).
// Unset is V2's probe: the first generation call measures one plain decode
// step against one k=1 verify step on this GPU (cached per SM in the Q1
// autotune file) and picks auto below the threshold, off at or above it. The
// probe is a startup cost, once per GPU; an explicit SONICBOOM_SPEC bypasses
// it. Until the probe has decided, Undecided answers like Off, so the greedy
// runtime is built (and the probe then rebuilds it if it selects auto).
enum class SpecMode { Undecided, Off, On, Auto, Reckless };

sx::Bytes encode_i64(uint64_t v);
sx::Bytes encode_tokens(std::span<const uint64_t> tokens);
uint64_t prefill_chunk_for(const Gemma4Config& cfg);
uint64_t prefill_chunk_for_session(const Gemma4Config& cfg,
                                   const planner::KvCacheSession* session);
planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg);
planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg, uint64_t chunk);
planner::Graph lower_graph(mlir::ModuleOp module,
                           uint64_t dynamic_extent = 0);
planner::Graph lower_graph(GraphIr& ir, planner::IrPassPhase phase, bool rewrite,
                           uint64_t dynamic_extent = 0,
                           bool skip_kv_append_fusion = false,
                           bool fuse_silu_mul = false,
                           bool rows_mmq = false);
planner::Graph build_gemma4_graph(const Gemma4Model& m, bool greedy);
planner::Graph build_decode_graph(const Recipe& recipe,
                                  const DecodeGraphSpec& spec);
planner::Graph build_decode_graph(const Gemma4Model& m,
                                  const DecodeGraphSpec& spec);
DecodeGraphSpec device_decode_spec(DecodeConsumer consumer,
                                          uint64_t rows = 1,
                                          bool allowed_list = false);
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic);
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic, int64_t steer_layer,
                                          int64_t stop_layer);
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n);
std::string spec_kernel_fingerprint();
extern std::recursive_mutex g_exec_mutex;
SpecMode env_spec_mode();
SpecMode spec_mode();
bool spec_reckless_unsupported();

#ifdef SONICBOOM_USE_CUDA


// ---------------------------------------------------------------------------
// Persistent CUDA spine decode runtime (Section C.2). The greedy decode
// graph/plan/backends and the captured decode-step program persist across
// generate/prefill calls so a later call only stages device-resident params
// (pos / token / start_pos) and replays — no plan rebuild or re-capture per
// call. Keyed by (model, n_ctx); the model must outlive the cache (the
// backends hold a raw model pointer). The decode cache self-corrects across
// reuse (each step overwrites the slot the next step reads), so caching it is
// safe.
//
// Prefill segments are cached the same way, minus their CUDA-graph capture:
// a capture is ~0.8% neutral (see "prefill-cuda-graph-neutral") but a
// captured 512-token segment graph costs ~190 MiB that is never freed when
// cached, and replaying a stale capture would write through the device pointers
// it baked in. So the plan side of a segment — graph, rewrites, execution plan,
// backends, executor, all a pure function of (model, n_ctx, segment length,
// planner environment) — is cached, and the capture stays per call.
// ---------------------------------------------------------------------------

// A prefill segment's build product. `cuda` is bound to the decode runtime's
// KV cache set at construction (same shared_ptr and cache identity; B0.2: no
// allocate-then-share_caches) plus three small persistent slots (token 4 B,
// pos 8 B, segment token ids chunk*8 = 4096 B at the SWA chunk); the plan
// itself owns no device memory — its buffers are logical and the device pool
// allocates them per execute. So the retained device cost of a cache entry is
// those 4 KiB.
struct PrefillSegment {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  std::unique_ptr<planner::SonicBackend> cpu;
  std::unique_ptr<planner::SonicCudaBackend> cuda;
  std::unique_ptr<planner::RuntimeExecutor> exec;
  // The captured full-chunk CUDA graph, kept with the segment so a later call
  // can replay it instead of paying the capture again. A capture bakes in the
  // KV cache's device pointers, so it is reused only while `cuda` shares the
  // very cache vector it was recorded against — stated by `chunk_prog_cache`
  // (the cache_identity() at capture time). The segment's token/pos staging
  // buffers are carried by `cuda` and re-staged per call, so the captured
  // values themselves are not part of the capture.
  std::unique_ptr<hal::StepProgram> chunk_prog;
  std::shared_ptr<void> chunk_prog_cache;
};


// The planner environment a plan is a function of. Everything else the prefill
// segment build reads — the model, n_ctx, the resource snapshot, the cost
// model, the segment length — is fixed per decode runtime except the segment
// length, which is the cache key. A change in any of these switches changes the
// graph the plan is derived from (the q8_1/mmq gates decide whether the mmq
// fusions run at all), so they are part of the key rather than assumed constant
// for the process.
struct PlannerEnv {
  bool q8_1;
  bool mmq;
  int mmq_min_n;
  // MMQ1's dispatch switch (compiler/BoomPasses.h): the prefill graph differs
  // between the generated tensor-core kernel and the ggml mmq path, so a
  // segment planned under one is stale under the other.
  compiler::MmqTcMode mmq_tc;
  int mmq_tc_max_mb;
  // VS1's prefetch switch (compiler/BoomPasses.h): the markers the pass inserts
  // are part of the graph, and the threshold decides whether they appear, so a
  // segment planned under one setting is stale under another.
  compiler::AsyncPrefetchMode async_prefetch;
  int vram_threshold_mb;
  // The norm kernels' reduction mode (compiler/ReduceMode.h). The graph is the
  // same, but a cached segment's launches and captured graph belong to the
  // mode they were built under, so a mode change invalidates the cache.
  compiler::ReduceMode reduce;
  // The numerics profile (sonicboom/numerics.h). It selects the KV-cache
  // element type, which is part of the graphs' buffers, so a segment planned
  // under one profile is stale under the other.
  NumericsProfile numerics;
  // Fingerprint of every automatic decision recorded so far
  // (planner/decision_registry.h). A cached segment's launches encode the
  // decisions they were built under; when a later decision changes the set,
  // the fingerprint changes and the entries above are dropped.
  uint64_t decisions;
  friend bool operator==(const PlannerEnv&, const PlannerEnv&) = default;
};


// Cache cap. A symbolic plan serves its whole shape class, and a class has two
// variants (the final segment's, whose output is read, and an interior
// segment's, which runs for its cache writes), so a session needs at most four
// entries per model (the full-chunk and one-token classes in both variants) no
// matter how many distinct segment lengths it visits. The cap still bounds
// entries across models and planner environments; the entry holds the plan and
// the segment backends, whose device activations come from the global device
// pool, so the cap bounds host-side planning state rather than VRAM.
inline constexpr std::size_t kMaxCachedSegments = 8;


// The greedy generation program (§10), read out of the `boom.program` the
// module's decode graph lifts into. It is the loop's structure — a prefill
// call, then a body of step / sample / emit / stop_check and a pos_inc
// continuation — not a second plan: the step's device work stays the captured
// StepProgram the plan produced, and the executor below walks the program to
// decide when to replay it, which token to emit, and when to stop.
//
// The desc is plain data so the runtime never holds an MLIR module alive; the
// lift runs once at plan-build time and its diagnostics fail the plan there.
struct GreedyProgramDesc {
  bool valid = false;
  // A speculative program (boom.draft / verify / accept in place of the
  // sample). The step node is still present: it is the drafter's k == 0
  // fallback, replayed as the captured decode step.
  bool speculative = false;
  // The plain loop draws from the distribution instead of taking the mode
  // (boom.sample's stochastic attribute).
  bool stochastic = false;
  std::string prefill_graph;
  // Whether the loop reads the prefill call's result (boom.prefill's result
  // count). The emitter's prefill call has no results today, so this is always
  // false: nothing in the loop reads a prefill segment's output, and the
  // segment loop itself reads only the final segment's last hidden row.
  bool prefill_has_results = false;
  std::string verify_graph;    // the graph the verify node deals over rows
  int64_t max_rows = 0;        // its row budget (max_drafts + 1)
  std::string draft_strategy;  // "ngram"
  int64_t max_drafts = 0;      // the drafter's proposal cap
  std::vector<int64_t> eos_tokens;
  int64_t max_tokens = 0;  // 0 = the caller's token span is the bound
};


struct DecodeRuntime {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  planner::ResourceSnapshot snap;
  std::unique_ptr<planner::SonicBackend> cpu;         // host boundary tasks
  std::unique_ptr<planner::SonicCudaBackend> cuda;    // device-resident compute
  std::unique_ptr<planner::RuntimeExecutor> exec;
  std::unique_ptr<hal::StepProgram> prog;             // captured greedy decode step
  // Multi-tier capture (SONICBOOM_DECODE_MULTIGRAPH): one captured graph per
  // depth tier, so the per-node launch geometry follows the tier. `prog` is
  // tier 0; prog_tier[1..tier_count-1] are the later tiers. tier_cap is
  // ascending and the last entry is n_ctx, so a position selects exactly one
  // graph and no replay can use a grid sized below its key count.
  std::unique_ptr<hal::StepProgram> prog_tier[nn::cuda::kDecodeTierCount];
  uint64_t tier_cap[nn::cuda::kDecodeTierCount] = {};
  int tier_count = 0;  // <= 1: the single `prog`
  hal::StepProgram* step_at(uint64_t pos) {
    if (tier_count <= 1) return prog.get();
    const uint64_t n_keys = pos + 1;
    // The smallest tier whose capacity covers the key count; tier 0 is `prog`.
    if (n_keys <= tier_cap[0]) return prog.get();
    for (int t = 1; t < tier_count; ++t)
      if (n_keys <= tier_cap[t]) return prog_tier[t].get();
    return prog_tier[tier_count - 1].get();
  }
  // One-step capture on the same chunked backend, used only by constrained
  // decoding: the chunk graph replays k steps from device-side feedback, so a
  // host-computed grammar mask can only be applied between replays, while this
  // program reads the staged carry token and position slot 0 and writes token
  // slot 0 — one mask upload, one step. Null when chunking is off (the plain
  // `prog` already is one step).
  std::unique_ptr<hal::StepProgram> prog_one;
  std::shared_ptr<void> prog_one_cache;
  // The cache vector `prog` was recorded against. A capture bakes the KV cache's
  // device pointers in, and a prefill session can adopt a different vector; a
  // caller that replays `prog` must state that the cache it shares is this one
  // (decode_steps_spine_cuda does; B3's reference).
  std::shared_ptr<void> prog_cache;
  GreedyProgramDesc program;                          // the lowered loop (§10)
  // Style steering: whether the graph steers, and the [width] f32 bytes every
  // execute of a steering graph supplies as its last `steer` input.
  bool steers = false;
  sx::Bytes steer_in;
  // Append the steering input to a step's input list (a no-op when off).
  void add_steer(std::vector<sx::Bytes>& in) const {
    if (steers) in.push_back(steer_in);
  }
  // Prefill segments by shape-class sizing extent and variant
  // (`extent << 1 | interior`), most-recently used first, capped at
  // kMaxCachedSegments.
  std::list<std::pair<uint64_t, std::unique_ptr<PrefillSegment>>> prefills;
  // The planner environment `prefills` was built under; a change clears it.
  PlannerEnv prefill_env{};
  bool prefill_env_set = false;
};


// The runtime registry key: every execution runtime is bound to exactly one KV
// cache set, identified by the session's monotonic cache_id (0 = the anonymous
// runtime-owned cache of the non-session tooling paths), and to the session's
// style steering (0 = none): a steering graph carries an extra Steer node and
// input, so a runtime built for one vector must not serve another.
using DecodeKey = std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>;


// One plain greedy decode step over a fed (token, pos): stage the position,
// launch the step — one replay of the captured step graph, or the same graph
// through the executor when the capture is not replayable — run `after_launch`
// while the launch is still in flight, then read back the argmax the step
// wrote. Returns -1 on failure (with the executor's message in `err` when it
// failed there). Both loops run this one step: the spec-off loop feeds the
// previous step's argmax (the device token slot already holds it), the
// speculative loop feeds the token it accepted and seeds it first. The
// speculative loop passes its host-side drafter update as `after_launch`, so
// that work overlaps the GPU instead of delaying the launch.
template <class AfterLaunch>
static int64_t greedy_step(DecodeRuntime& rt, uint64_t token, uint64_t pos,
                           bool replay_ok, AfterLaunch&& after_launch,
                           std::string* err = nullptr,
                           bool time_step = false,
                           hal::StepProgram** timed_prog = nullptr) {
  if (!rt.cuda->set_pos(pos)) return -1;
  if (replay_ok) {
    if (!rt.cuda->state_position_ok(pos)) return -1;
    hal::StepProgram* step_prog = rt.step_at(pos);
    // Timing is opt-in (the speculative loop's cost refinement): the default
    // decode path records no events, so it pays nothing for the measurement.
    // A failed measurement never fails the step; it just leaves it unpriced.
    // When `timed_prog` is given, the pair is not read here: the caller reads
    // it on its next iteration, after this step's own token readback has
    // drained the stream, so the sample never introduces a wait.
    if (!step_prog) return -1;
    if (time_step && timed_prog) *timed_prog = step_prog;
    const bool timed = time_step && step_prog->timing_begin();
    if (!step_prog->replay()) return -1;
    rt.cuda->advance_replayed_state(1);
    if (timed) step_prog->timing_end();
    after_launch();
    float next_f = -1.0f;
    if (!rt.cuda->read_token(&next_f)) return -1;
    return int64_t(next_f);
  }
  std::vector<sx::Bytes> in;
  in.push_back(encode_i64(token));
  in.push_back(encode_i64(pos));
  rt.add_steer(in);
  auto res = rt.exec->execute(rt.plan, rt.snap, in);
  after_launch();
  if (!res) {
    if (err) *err = res.error().message;
    return -1;
  }
  if (res->outputs.empty()) {
    if (err) *err = "no outputs";
    return -1;
  }
  if (res->outputs[0].size() < sizeof(float)) {
    if (err) *err = "argmax too small";
    return -1;
  }
  return int64_t(*reinterpret_cast<const float*>(res->outputs[0].data()));
}


// Decode-loop helpers shared by the decode and prefill translation units (the
// physical split of gemma4_plan.cpp). Defined in cuda_plan_decode.cpp.
bool nvtx_enabled();
bool ir_program_enabled();
void log_plain_loop(const Gemma4Model& m);
uint64_t run_program_steps(
    const Gemma4Model& m, uint64_t n_ctx, DecodeRuntime& rt,
    const GreedyProgramDesc& p, uint64_t token, uint64_t pos,
    std::span<int64_t> tokens, uint64_t step,
    std::chrono::steady_clock::time_point* first_out = nullptr,
    const EmitHook* on_emit = nullptr);


// ---------------------------------------------------------------------------
// r7: sampled decode on the session path.
//
// The sampled decode graph is the non-greedy decode graph (Softcap kept, so the
// distribution is the model's own) with a terminal SampleSelect node appended
// after lowering. The optimized body is therefore exactly the greedy graph's;
// only the tail differs. The terminal node selects the kSampleCandidates best
// (id, z) pairs on the device, so the [vocab] logits never reach the host —
// only 256 candidate pairs do, once per step.
// ---------------------------------------------------------------------------

struct SampledRuntime {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  planner::ResourceSnapshot snap;
  std::unique_ptr<planner::SonicBackend> cpu;
  std::unique_ptr<planner::SonicCudaBackend> cuda;
  std::unique_ptr<planner::RuntimeExecutor> exec;
  std::unique_ptr<hal::StepProgram> prog;  // captured sampled decode step
  GreedyProgramDesc program;               // the lowered loop around the step
  // Style steering, as in DecodeRuntime.
  bool steers = false;
  sx::Bytes steer_in;
  void add_steer(std::vector<sx::Bytes>& in) const {
    if (steers) in.push_back(steer_in);
  }
  // The session cache this runtime (and its capture) is bound to.
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
};


struct VerifyRuntime {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  planner::ResourceSnapshot snap;
  std::unique_ptr<planner::SonicBackend> cpu;
  std::unique_ptr<planner::SonicCudaBackend> cuda;
  std::unique_ptr<planner::RuntimeExecutor> exec;
  std::unique_ptr<hal::StepProgram> prog;  // captured verify step
  // The session cache the runtime (and therefore the capture) is bound to from
  // construction. The shared_ptr keeps those buffers alive for as long as the
  // capture can be replayed; the id is the registry and capture-check identity.
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
  // The bucket this graph was built for: the widest run it serves. A call with
  // `rows` <= rows_capacity stages `rows` tokens padded to this many.
  int rows_capacity = 0;
  // Style steering, as in DecodeRuntime: a verify must see the same injection
  // as the plain decode it is checked against.
  bool steers = false;
  sx::Bytes steer_in;
  // Its warm-up ran: the executor's pooled buffers are allocated and the
  // weights it uploads are resident, so a recording can be taken again
  // without repeating the warm run (a KV growth rebinds the cache and drops
  // the old recording; see rebind_verify_set).
  bool warmed = false;
  // The recording was dropped by a cache rebind. The next non-tentative call
  // re-records it (a recording bakes the cache's device pointers and its slot
  // count, both changed by the growth) and replays it from then on.
  bool recapture = false;
  // A re-recording failed once: run through the executor rather than retry
  // the recording on every step.
  bool capture_failed = false;
  void add_steer(std::vector<sx::Bytes>& in) const {
    if (steers) in.push_back(steer_in);
  }
};


// One entry per (model, context size, cache set). Index 0/1 are unused: a
// verify has at least two rows (the fed token and one draft). Only bucket
// sizes (kVerifyBuckets) are populated.
struct VerifySet {
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
  std::array<std::unique_ptr<VerifyRuntime>, planner::kMaxVerifyRows + 1> rows;
  // The widest row count this set will serve. It starts at the built envelope
  // and shrinks when a warm cannot run (see build_verify_set): the policy must
  // not choose a width whose runtime this device cannot afford, because a
  // verify that fails ends the generation. 0 when no width is servable.
  int limit = 0;
  // Widths a lazy build made once and then discarded for lack of headroom
  // (get_verify_runtime). Recorded so the width is not rebuilt inside the
  // same request only to be discarded again: the capturable set treats a
  // trimmed slot the same way.
  std::array<bool, planner::kMaxVerifyRows + 1> failed{};
};


// One executable graph for the MTP tower: a single-step draft, a single-step
// trunk capture, or an n-row hidden batch. Each is a complete plan + device
// backend bound to the session cache and its published recurrent state set.
struct MtpStepRuntime {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  planner::ResourceSnapshot snap;
  std::unique_ptr<planner::SonicBackend> cpu;
  std::unique_ptr<planner::SonicCudaBackend> cuda;
  std::unique_ptr<planner::RuntimeExecutor> exec;
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
};


// The MTP tower's runtimes for one (model, n_ctx, cache identity): the draft
// step, the one-token trunk capture step (used before the first draft when no
// trunk hidden exists yet), the hidden-batch graphs keyed by row count, and
// the verify buckets with hidden capture enabled.
struct MtpRuntime {
  std::unique_ptr<MtpStepRuntime> draft;
  std::unique_ptr<MtpStepRuntime> capture1;
  std::map<uint64_t, std::unique_ptr<MtpStepRuntime>> batches;
  std::map<int, std::unique_ptr<VerifyRuntime>> verifies;
  PlannerEnv batch_env{};
  bool batch_env_set = false;
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
};


// ---------------------------------------------------------------------------
// Reckless verification: the verify rows through the prefill path.
//
// The default verify runs the decode graph dealt over rows, so every row is
// bit-identical to a plain decode step at that position (the row-invariance
// contract). Reckless mode instead runs the same k+1 tokens through the batched
// prefill graph — the block matmuls, batched flash attention and deferred KV
// append generation uses for a prompt — and projects every row's hidden state
// through the lm-head. The KV rows land at the same positions in the same
// order; only the arithmetic differs, and that is what the mode trades away:
// a speculative run may emit a different stream than plain decoding.
//
// One runtime per row count, bound to the session's cache, built on first use:
// no decode-style capture is involved because every row's hidden state must
// reach the host.
struct RecklessVerifyRuntime {
  planner::Graph graph;
  planner::ExecutionPlan plan;
  planner::ResourceSnapshot snap;
  std::unique_ptr<planner::SonicBackend> cpu;
  std::unique_ptr<planner::SonicCudaBackend> cuda;
  std::unique_ptr<planner::RuntimeExecutor> exec;
  std::shared_ptr<void> cache;
  uint64_t cache_id = 0;
};

void ledger_first_decode();

struct LedgerTurn {
  explicit LedgerTurn(const planner::KvCacheSession* kv) : kv_(kv) {
    ledger_first_decode();
  }
  ~LedgerTurn() {
    device_ledger_report("turn-end");
    // The pool table says what the KV set holds; this says how much of it the
    // turn touched. `capacity` is in positions (pages of 256), and the filled
    // count is the positions the session's memory describes.
    if (kv_ && planner::device::ledger_on())
      std::fprintf(stderr,
                   "[mem-ledger] kv session n_ctx=%llu capacity=%llu "
                   "used_positions=%zu\n",
                   (unsigned long long)kv_->n_ctx,
                   (unsigned long long)kv_->capacity,
                   kv_->filled_tokens.size());
  }
  const planner::KvCacheSession* kv_;
};

PlannerEnv planner_env();
uint64_t session_style_id(const planner::KvCacheSession* s);
sx::Bytes encode_steer(std::span<const float> v);
void log_capture_refusal(const char* where, const Gemma4Model& m,
                                uint64_t n_ctx, uint64_t cache_id);
bool kv_pages_enabled();
bool model_has_routed_experts(const Gemma4Model& m);
bool model_has_recurrent_state(const Gemma4Model& m);
// A routed-expert recipe whose pool is resident and whose expert geometry the
// fixed-launch resident decode kernels serve; false for streaming pools.
bool model_resident_moe_capturable(const Gemma4Model& m);
bool model_has_shared_kv(const Gemma4Model& m);
void rebalance_pool_at_request(const Gemma4Model& m,
                                      const planner::KvCacheSession* session,
                                      uint64_t start_pos);
bool spec_enabled_for(const Gemma4Model& m);
uint32_t mtp_draft_count();
bool mtp_diag_enabled();
bool model_has_mtp(const Gemma4Model& m);
bool mtp_enabled(const Gemma4Model& m);
bool program_stop(const GreedyProgramDesc& p, int64_t token,
                         uint64_t emitted_before);
size_t emit_take(const EmitHook* on_emit, const int64_t* toks, size_t n);
void spec_flush_refined_costs(const Gemma4Model& m);
uint64_t kv_position_limit(const planner::KvCacheSession& session);
void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                            const planner::KvCacheSession& session);
void spec_measure_cost_curve(const Gemma4Model& m, uint64_t n_ctx,
                                    DecodeRuntime& rt,
                                    planner::KvCacheSession& session);
void spec_session_decay(planner::KvCacheSession& session);
void draft_prefetch_layer0(const Gemma4Model& m,
                                  std::span<const uint64_t> drafts);
uint64_t run_spec_program_steps(
    const Gemma4Model& m, DecodeRuntime& rt, const GreedyProgramDesc& p,
    uint64_t token, uint64_t pos, std::span<int64_t> tokens, uint64_t step,
    planner::KvCacheSession& session, std::span<const uint64_t> history,
    std::chrono::steady_clock::time_point* first_out = nullptr,
    const char* strategy_override = nullptr, const EmitHook* on_emit = nullptr);
extern std::mutex g_registry_mutex;
bool cuda_graph_decode_enabled();
void route_host_tasks(planner::RuntimeExecutor& exec,
                             const planner::ExecutionPlan& plan,
                             planner::SonicBackend& cpu);
bool tune_resolution_failed(const char* where);
std::unique_ptr<DecodeRuntime> build_decode_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const GraphTransform* transform = nullptr,
    const planner::KvCacheSession* session = nullptr, bool gather = false);
DecodeRuntime* get_decode_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                         const planner::KvCacheSession* session,
                                         bool gather = false);
bool kv_session_publish_states(const Gemma4Model& m,
                               planner::KvCacheSession& session);
std::unique_ptr<SampledRuntime> build_sampled_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, bool gather = false);
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_verify_runtimes;
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<MtpRuntime>>
    g_mtp_runtimes;
std::unique_ptr<VerifyRuntime>
build_verify_runtime(const Gemma4Model& m, uint64_t n_ctx, int rows,
                     const planner::KvCacheSession& session,
                     bool capture_hidden = false);
std::unique_ptr<VerifySet> take_verify_set(
    const Gemma4Model& m, uint64_t n_ctx, uint64_t cache_id,
    uint64_t style_id);
void rebind_verify_set(VerifySet& set,
                              const planner::KvCacheSession& session);
void register_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                                const planner::KvCacheSession& session,
                                std::unique_ptr<VerifySet> set);
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t, int>,
                std::unique_ptr<VerifyRuntime>>
    g_repro_verify_runtimes;
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<DecodeRuntime>>
    g_repro_eval_runtimes;
VerifyRuntime* get_repro_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session);
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_forced_verify_runtimes;
DecodeRuntime* spec_resolve_probe(
    const Gemma4Model& m, DecodeRuntime* rt, uint64_t n_ctx, uint64_t pos,
    const planner::KvCacheSession* session);
bool kv_session_allocate(const Gemma4Model& m, planner::KvCacheSession& session,
                         uint64_t n_ctx);
bool kv_session_allocate_capacity(const Gemma4Model& m,
                                  planner::KvCacheSession& session,
                                  uint64_t n_ctx, uint64_t capacity,
                                  bool copy_prefix);
bool decode_steps_spine_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out);
extern std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, int>,
                std::unique_ptr<RecklessVerifyRuntime>>
    g_reckless_verify_runtimes;
std::unique_ptr<RecklessVerifyRuntime> build_reckless_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session);
bool verify_step_spine_cuda(const Gemma4Model& m,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos,
                            planner::KvCacheSession& session,
                            std::span<int64_t> out);
bool verify_resolve_states(const Gemma4Model& m,
                           planner::KvCacheSession& session, uint64_t keep);
bool mtp_cfg_ok(const Gemma4Model& m);
bool mtp_session_boot_ok(const Gemma4Model& m,
                                const planner::KvCacheSession& session);
bool mtp_session_ready(const Gemma4Model& m,
                              const planner::KvCacheSession& session,
                              uint64_t trunk_pos, uint64_t mtp_pos);
std::unique_ptr<MtpStepRuntime> build_mtp_step_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, planner::Graph graph);
planner::Graph lower_mtp_draft_graph(const Gemma4Model& m);
planner::Graph lower_mtp_batch_graph(const Gemma4Model& m,
                                            uint64_t rows);
MtpRuntime* get_mtp_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                   planner::KvCacheSession& session);
bool mtp_prompt_catchup(const Gemma4Model& m,
                               planner::KvCacheSession& session,
                               MtpRuntime& mtp, uint64_t n_ctx,
                               std::span<const uint64_t> prompt, uint64_t off,
                               uint64_t nseg, uint64_t pos);
uint64_t run_mtp_greedy_steps(const Gemma4Model& m,
                                     planner::KvCacheSession& session,
                                     MtpRuntime& mtp, uint64_t n_ctx,
                                     uint64_t token, uint64_t pos,
                                     std::span<int64_t> tokens, uint64_t step,
                                     const EmitHook* on_emit,
                                     std::chrono::steady_clock::time_point*
                                         t_first);
bool verify_step_forced_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out);
bool spec_step_spine_cuda(const Gemma4Model& m, uint64_t last_token,
                          std::span<const uint64_t> drafts,
                          planner::KvCacheSession& session,
                          std::span<int64_t> out, uint64_t* accepted_out);
bool ensure_device_ready(const Gemma4Model& m);
uint64_t spec_generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                                  uint64_t start_pos, std::span<int64_t> tokens,
                                  uint64_t n_ctx, const char* draft_strategy,
                                  planner::KvCacheSession* session);
std::unique_ptr<DecodeRuntime> build_eval_runtime(
    const Gemma4Model& m, uint64_t n_ctx, bool raw_logits,
    const planner::KvCacheSession* session = nullptr);

#endif  // SONICBOOM_USE_CUDA

}  // namespace sonicboom::model
