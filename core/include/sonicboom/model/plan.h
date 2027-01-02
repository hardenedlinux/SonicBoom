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

// Gemma 4 plan emitter (Phase 6). Expands the single-token decode forward pass
// into a static, acyclic planner::Graph of transformer OpKind nodes, so model
// inference runs on the shared spine (planner + SonicBackend) rather than the
// bespoke loop in exec.cpp. Weights are NOT graph tensors: the emitter bakes a
// (layer, slot) attribute pair onto each node and the SonicBackend reads the
// bound weights straight from the model. This keeps the ~500 MB of quantized
// weights out of the planner's tensor/buffer model (which is sized for host
// float32 activations).

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include <sonicboom/model/loader.h>
#include <sonicboom/nn/sampling.h>
#include <sonicboom/planner/graph.h>
#include <sonicboom/planner/kv_cache.h>
#include <sonicboom/planner/plan_record.h>

namespace sonicboom::model {

// Expand the 42-block Gemma 4 single-token decode (mirrors forward()/lm_head in
// exec.cpp, whose arithmetic is bit-exact against the llama.cpp baseline) into a
// static, acyclic planner::Graph. Every node is pinned to BackendTag::Sonic
// (including the shared `Add` residual nodes, which route_op would otherwise
// send to Mlir). Graph inputs are `token_id` and `pos` (Int64). The graph output
// depends on `greedy`: greedy=true (CUDA spine) emits an `Argmax` node producing
// a single float32 token index, deleting the Softcap (monotonic, so it does not
// affect argmax) and the 1 MiB logits download; greedy=false (CPU oracle spine)
// emits the softcapped logits (vocab float32), leaving argmax to the caller's
// generate loop so the oracle arithmetic stays bit-identical.
planner::Graph build_gemma4_graph(const Gemma4Model& m, bool greedy);

// What reads a decode step's output. The step is the same computation for every
// consumer; the consumer decides what of it has to leave the device.
enum class DecodeConsumer : uint8_t {
  // The model's logits (softcapped when the model caps them), whole: the logit
  // dump and the CPU oracle.
  Logits,
  // The logits before the softcap: a consumer that applies the cap itself (the
  // perplexity scorer, in f32 on the host).
  PrecapLogits,
  // The index of the largest logit, reduced on the device: greedy decode and
  // the verify step.
  Argmax,
  // The best candidate (id, z) pairs, selected on the device: sampled decode.
  SampleSelect,
};

// One decode graph: what reads it, over how many positions, and how it is
// lowered.
struct DecodeGraphSpec {
  DecodeConsumer consumer = DecodeConsumer::Argmax;
  // Query positions the step covers. 1 is the decode step; more is the
  // row-invariant verify step (row i bit-identical to a decode step at pos+i).
  uint64_t rows = 1;
  // Only a runtime list of token ids is eligible (a grammar's allowed set):
  // the lm head computes just those rows and the consumer selects among them.
  // Argmax and SampleSelect only.
  bool allowed_list = false;
  // Run the phase's Boom IR passes (Verify when rows > 1, Decode otherwise).
  // False lowers the graph as the emitter wrote it.
  bool rewrite = false;
  // With `rewrite`: the decode matmuls run on the mmq kernel, so the mmq
  // producer fusions apply (compiler/BoomPasses.h).
  bool rows_mmq = false;
  // The graph is going to be lifted into a generation program, whose loop says
  // what reads the step (compiler/BoomBuilder.h ProgramSpec). The emitter then
  // leaves the consumer undeclared: the declaration is what a graph-first
  // lowering needs, and the loop is the declaration once the step is its body.
  bool for_program = false;
  // Style steering: the block whose output receives the session's vector, or
  // -1 for none. When set, the graph declares an extra `steer` input (a
  // [width] f32 vector) and emits a Steer node after that block; -1 leaves the
  // graph exactly as it was.
  int64_t steer_layer = -1;
  // MTP (model has a `mtp` recipe section): after the residual stream is
  // complete, write it to the MTP hidden buffer (hcap) as the draft block's
  // input. The graph's output is unchanged; a model without `mtp` ignores it.
  bool capture_hidden = false;
};

// The decode graph for `spec`: the one entry every decode, verify, sampled and
// evaluation plan site builds its graph through. An empty graph on failure.
planner::Graph build_decode_graph(const Gemma4Model& m,
                                  const DecodeGraphSpec& spec);

// Build the model-agnostic KV-cache geometry spec from the Gemma 4 config
// (Section C de-Gemma decoupling). Keeps the Gemma-specific per-layer mapping
// (layer_config / kv_donor_layer) inside the model layer; the CUDA backend only
// ever sees the resulting planner::KvCacheSpec, never Gemma4Config.
planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg);

// The same spec with the prefill segment forced to `chunk` tokens (a session's
// planned size). `chunk` 0 keeps the configuration's default policy. A
// windowed model still takes its ring size: the window is a correctness
// boundary.
planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg, uint64_t chunk);

// The device-memory plan for `m` at `n_ctx`, one line per tier (round 31,
// part 1). `free_bytes_known` supplies a hypothetical free-VRAM figure (a
// capacity query for another card); false reads the live device. Plans with
// the same planner the pool and every session use, so the text is what the
// runtime decided, not an estimate of it. No allocation and no context: a
// build without a device can answer with an explicit figure.
std::string memory_plan_text(const Gemma4Model& m, uint64_t n_ctx,
                             bool free_bytes_known, uint64_t free_bytes);

// Expand the whole-prompt prefill (mirrors build_gemma4_graph per block) into a
// static, acyclic planner::Graph over [n, dim] position-major batched tensors,
// where n is the prompt length and dim is innermost. Every node is pinned to
// BackendTag::Sonic; the per-token OpKinds carry a `batch` attribute and are
// dispatched by the SonicBackend looping the same per-token kernels the decode
// graph uses, so the prefill is bit-identical to n single-token decode steps.
// Graph inputs are `tokens` (Int64 [n]) and `start_pos` (Int64); the graph
// output is the final residual [n, dim] (the caller extracts row n-1 and runs
// lm_head).
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n);

// The same graph with the token dimension emitted as the Boom dynamic extent
// (`?`) and bound to `n` at lowering: every tensor that carries the segment
// length is marked with TensorDesc::dynamic_stride_bytes, so one plan can
// execute a smaller segment by binding the actual length. `n` is the extent
// the plan is planned and its buffers sized at; run no larger than it.
//
// `steer_layer` >= 0 emits the session's steering vector after that block (see
// DecodeGraphSpec::steer_layer); `stop_layer` >= 0 ends the graph at that
// block's output, which is how the style tooling reads a layer's residual
// stream. Both default to -1, which is the graph described above.
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic);
planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic, int64_t steer_layer,
                                          int64_t stop_layer);

// The residual stream after block `layer`, for every position of `tokens`, as
// one prefill pass on a throwaway KV cache: `out` receives n * embedding_length
// floats, position-major. `layer` may be the last block (the final hidden state
// the lm head reads) or any earlier one. This is the read side of style
// steering: the tooling averages these rows to build a vector, and scores an
// output by the one it produces. It is measurement/tooling surface, not a
// serving path: it builds and releases its own caches, never touches a
// session's, and returns false without CUDA support, on an empty model, or for
// a layer past the last block.
bool capture_residual_spine_cuda(const Gemma4Model& m,
                                 std::span<const uint64_t> tokens,
                                 int64_t layer, std::span<float> out);

// The same residual capture through the CPU spine (CpuQ8K kernels), for a
// machine without a device or for the reference arithmetic. Same contract.
bool capture_residual_spine(const Gemma4Model& m,
                            std::span<const uint64_t> tokens, int64_t layer,
                            std::span<float> out);

// Autoregressive greedy decode through the spine: build the graph once, plan it
// once (StaticPlanner + MemoryPlanner + TransferScheduler + PlanValidator), then
// run each step through the RuntimeExecutor with a SonicBackend (CpuQ8K, the
// bit-exact oracle backend). The decode is multi-token: the backend holds a
// per-KV-layer cache and each step attends over the accumulated keys (the same
// KV-cache semantics as llama.cpp's incremental decode). Same token-stream
// contract as generate(): writes each step's sampled token id into `tokens` and
// returns the number of steps actually run (stops early on model-empty,
// out-of-vocab seed, or a plan/execute failure).
//
// `n_ctx` sizes the KV cache (global layers allocate `n_ctx` slots; sliding-window
// layers a fixed `sliding_window` ring). 0 defaults to `start_pos + tokens.size()`
// (the exact decode length). The cache is cleared at session start.
//
// `sample_mask` (constrained decoding, optional): a token bitmap of
// ceil(vocab_size / 8) bytes, bit i of byte i / 8 (LSB first), where a set bit
// means "token i may be sampled". When non-empty, every sample in the call is
// the argmax over the allowed ids only, and the call produces at most ONE
// token — the mask is the allowed set for the next position, which the caller
// recomputes after accepting the token it gets back. An empty mask is the
// plain greedy path, byte for byte.
//
// `kv_gc` (optional): explicit generational KV GC config; null resolves
// SONICBOOM_KV_GC* from the environment. A disabled config is strict mode.
// `report` (optional): CPU spine diagnostics filled on return (GC config and
// counters, GC pause total, KV cache bytes, wire/prefill/decode timings).
struct CpuSpineReport {
  planner::KvGcConfig kv_gc_cfg{};
  planner::KvGcStats kv_gc_stats{};
  double kv_gc_ms = 0.0;
  uint64_t kv_cache_bytes = 0;
  uint64_t kv_len = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};
uint64_t generate_spine(const Gemma4Model& m, uint64_t start_token,
                        uint64_t start_pos, std::span<int64_t> tokens,
                        uint64_t n_ctx = 0,
                        std::span<const uint8_t> sample_mask = {},
                        const nn::SamplingParams* sampling = nullptr,
                        const planner::KvGcConfig* kv_gc = nullptr,
                        CpuSpineReport* report = nullptr);

// CUDA spine: the same greedy decode as generate_spine, but planned against a
// CUDA-aware snapshot so Sonic nodes with *_dev kernels run on the GPU and only
// Embedding/Softcap stay on the CPU (mirrors cuda_forward_resident's placement).
// The RuntimeExecutor runs both the SonicCudaBackend (device-resident) and the
// CPU SonicBackend (host boundary) with explicit H2D/D2H transfer tasks between
// them. Returns the number of steps actually run; 0 when the build has no CUDA
// support (SONICBOOM_USE_CUDA off), so callers gate on quant::cuda_available().
// `sample_mask` is generate_spine's constrained-decoding bitmap (one token per
// call when set).
// `session`, when non-null, is the KV cache the decode runtime is bound to from
// construction; a null session keeps the non-session tooling behavior (one
// anonymous runtime owning its own cache per (model, n_ctx)).
//
// `on_emit` (optional) sees each step's tokens, in order, before that step is
// committed to the session, and returns how many of them the caller took. A
// return of 0 stops the run before the step is committed; a return below the
// batch size commits only that prefix and stops (the rows past it are dead,
// like a rejected draft's). The hook is how a caller that owns session state
// outside the core (the C ABI's token history and KV row record) keeps that
// state in step with a run that emits more than one token per step.
using EmitHook = std::function<size_t(const int64_t* toks, size_t n)>;
uint64_t generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                             uint64_t start_pos, std::span<int64_t> tokens,
                             uint64_t n_ctx = 0,
                             std::span<const uint8_t> sample_mask = {},
                             planner::KvCacheSession* session = nullptr,
                             const EmitHook* on_emit = nullptr);

// --- sampled decode on the session path (r7) -------------------------------
//
// A sampled turn runs on the same persistent session path as greedy decoding:
// the prefill fills the session's KV cache, the first token is drawn from the
// prefill's own final logits, and every later token is one replay of a sampled
// decode graph on the session's cache. That graph is the greedy decode graph
// with a terminal SampleSelect node instead of Argmax: the [vocab] pass and the
// candidate selection stay on the device, the host reads only the
// nn::kSampleCandidates candidate pairs, and draws with
// nn::sample_from_candidates at the token's absolute position. Prefix reuse is
// therefore identical to the greedy path's.
//
// SampledState is the per-session device copy of the last prefill's final
// logits ([vocab] f32, the values the greedy argmax reads). It is created by
// the caller and has no constructor arguments; it is opaque so the C API never
// sees a device handle.
struct SampledState;
SampledState* sampled_state_new();
void sampled_state_free(SampledState*);

// Copy the prefill's final host logits into the state's device buffer,
// allocating it on the first call (the width is fixed by that call).
bool sampled_state_store_logits(SampledState& state,
                                std::span<const float> logits);

// The first token of a sampled turn: select candidates from the stored prefill
// logits with nn::cuda::sample_select_dev, then draw at `position` (the prompt
// length). Requires the session's cache to be populated by a prefill.
// Temperature must be > 0. Returns -1 on failure (including no stored logits).
int64_t sampled_first_token_cuda(const Gemma4Model& m, SampledState& state,
                                 planner::KvCacheSession& session,
                                 uint64_t position,
                                 const nn::SamplingParams& sampling,
                                 std::span<const int64_t> history,
                                 std::span<const uint8_t> sample_mask = {});

// One sampled decode step on the session's persistent KV cache: feed `token`
// at `position` through the sampled decode graph, then draw the token at
// `position + 1` from its candidates. `history` is the accepted sequence
// (prompt + generated so far, `token` included) and feeds the penalty window.
// Returns the token, or -1 on failure. The first call for a (model, n_ctx,
// session cache) builds, plans and captures the sampled step; later calls
// replay it.
int64_t sampled_step_cuda(const Gemma4Model& m, uint64_t token,
                          uint64_t position, planner::KvCacheSession& session,
                          const nn::SamplingParams& sampling,
                          std::span<const int64_t> history,
                          std::span<const uint8_t> sample_mask = {});

// Pay the one-time decode-runtime construction for (model, n_ctx) up front.
//
// The first CUDA prefill call for an n_ctx builds the decode graph, plans it,
// constructs the backends, and captures one decode step — ~1 s on Gemma 4 E4B,
// of which the capture (warm-up + record) is most. That cost belongs to
// load/serve setup, not to the first request: a caller that knows its session's
// n_ctx (the CLI, the server, boom_llm_session_new) can pay it here and keep the
// first token's time-to-first-token at the steady-state value. The runtime is
// exactly the one the first generate call would build and is cached under the
// same (model, n_ctx) key, so a later call is a map hit. Returns false when the
// build has no CUDA support or no weights; the caller may ignore the result and
// fall back to the lazy path.
// `session`, when non-null, supplies the cache every warmed runtime is bound to
// from construction (decode and sampled; the verify step has no pre-warm and is
// built on first use, still bound to the session). Null is the non-session
// tooling path: the anonymous runtime-owned cache, as before.
bool warmup_spine_cuda(const Gemma4Model& m, uint64_t n_ctx,
                       planner::KvCacheSession* session = nullptr);

// Resolve every numerics-affecting device choice the loaded model can use —
// the decode/verify family per projection shape, the MMQ split-K and tile,
// the verify gemv width, and the decode-attention class (schedule family and
// chunk) — into the per-device tune tables, at load. The choices are measured
// on synthetic shapes before any cache or graph exists, so every later
// runtime (decode, verify, session creation, tier capture, tools) reads one
// immutable table. Closes the resolution epoch when it returns; a miss after
// that is a bug, not a measurement: the lookup reports it and the runtime build
// fails. Called by ensure_device_ready(), which every entry point that builds a
// CUDA runtime, session or plan runs first.
bool resolve_tune_for_model(const Gemma4Model& m);

// Initialize the device for `m` on first device use and resolve the model's
// numerics-affecting choices: the load itself is host-side only, so a caller
// that forks before touching CUDA forks a process with no device state. The
// first call initializes the CUDA context, uploads any weight the load left on
// the host, and runs resolve_tune_for_model(); later calls are a no-op for the
// same model. Every function that builds a CUDA runtime, session or plan calls
// this first, as does the C API model load. After it returns the resolution
// epoch is closed: a numerics-affecting lookup miss or write is a [tune] BUG
// and fails the runtime build. Returns true when the build has no CUDA support.
bool ensure_device_ready(const Gemma4Model& m);

// --- Device-resource ownership (device_pool.h) ------------------------------
//
// The device pool retains a freed block for reuse, which is what makes a
// second session on the same model cheap and a second, different model OOM.
// Every model therefore has an owner id; its load and each of its session calls
// run inside a DeviceOwnerScope, so every block (and cached device weight) they
// allocate is tagged with that id. release_device_owner() returns everything
// the owner accumulated to the driver and must run only after its last session
// is gone. The C API ties it to the model bundle's last reference.

// A fresh, never-reused owner id (0 without CUDA).
uint64_t device_owner_create();

// Set the thread's current owner and return the previous one.
uint64_t device_set_current_owner(uint64_t owner) noexcept;

// Installs `owner` for its lifetime; nesting restores the previous owner.
class DeviceOwnerScope {
 public:
  explicit DeviceOwnerScope(uint64_t owner) noexcept
      : prev_(device_set_current_owner(owner)) {}
  ~DeviceOwnerScope() { device_set_current_owner(prev_); }
  DeviceOwnerScope(const DeviceOwnerScope &) = delete;
  DeviceOwnerScope &operator=(const DeviceOwnerScope &) = delete;

 private:
  uint64_t prev_;
};

// Return every pool block and cached device weight tagged with `owner` to the
// driver (live or retained); when it was the process's last owner, also drop
// the shared kernel scratch, the resident activation pool and the cuBLAS
// workspace. Serialized against execution by the core's execution lock.
void release_device_owner(uint64_t owner);

// Return every retained (free-list) pool block to the driver now. Live blocks
// are untouched. This is boom_device_trim().
void device_trim();

// One memory-ledger report (SONICBOOM_MEM_LEDGER, Part 2a): the device pool's
// per-purpose table and driver counts, followed by the vendored allocator's
// own view (the bytes native-torch tensors, cuBLAS workspaces and captured
// CUDA-graph private pools hold, and the slack it keeps for reuse). A no-op
// unless the ledger is on.
void device_ledger_report(const char *phase);

// ---------------------------------------------------------------------------
// Speculative verification (Part B). A draft of k tokens is checked by running
// the model over the k+1 query positions 0..k at once and taking each row's
// argmax. The verify step is the decode graph dealt over rows (the verify phase
// of BoomPasses): every op runs its decode kernel per row, except the quantized
// matmul, which runs the row-invariant batched mmvq — so row i is bit-identical
// to a plain decode step at pos+i, and the KV cache after the step holds exactly
// what k+1 chained decode steps would have written. That bit-identity is the
// lossless contract: the accepted tokens are the same tokens greedy decoding
// would have produced, not close to them.
// ---------------------------------------------------------------------------

// Allocate `session` a device KV cache of the model's geometry at decode length
// `n_ctx`, so two sessions on the same model/runtime have independent caches.
// The set gets a fresh, never-reused identity (KvCacheSession::cache_id) and
// every runtime bound to it is keyed by that id. On failure the session is left
// unchanged (no cache, no id): no half-initialized session. Clears the session's
// filled-token history. Returns false without CUDA.
bool kv_session_allocate(const Gemma4Model& m, planner::KvCacheSession& session,
                         uint64_t n_ctx);

// The same set, sized to `capacity` positions for the global layers instead of
// `n_ctx` (a windowed layer keeps its ring either way). `capacity` bounds
// memory only: the launch geometry and every runtime/capture key stay on
// `n_ctx`, and since no position may reach `capacity` a slot is the position
// itself, exactly as in the full set. capacity == 0 means n_ctx (a full set).
// The admission path grows a page-sized set at a request boundary; a caller
// that knows its whole request extent may pass it here instead.
//
// `copy_prefix` carries the rows the session already holds into the new set and
// keeps its filled-token history, so a grown session keeps its prefix instead
// of restarting cold. It is only meaningful when the session already owns a set
// whose capacity this call increases; the slot layout below the old capacity is
// unchanged, which is what makes the copy exact. Without it the new set starts
// empty and the history is cleared, as before.
bool kv_session_allocate_capacity(const Gemma4Model& m,
                                  planner::KvCacheSession& session,
                                  uint64_t n_ctx, uint64_t capacity,
                                  bool copy_prefix = false);

// Release every runtime bound to `cache_id` (decode, sampled, verify, fed) for
// `m`, including the prefill segments and captures those runtimes own. Blocks
// until an in-flight operation on any session finishes (the global execution
// lock spans a complete operation, not a token). `n_ctx == 0` releases the key
// for every context size of that cache. Call with the cache still alive; the
// runtimes' references drop, then the caller releases the set itself.
void release_session_runtimes(const Gemma4Model& m, uint64_t n_ctx,
                              uint64_t cache_id);

// Lifetime tie between one cache set and the runtimes bound to it.
// kv_session_allocate stores one in KvCacheSession::runtime_owner, next to
// `caches`: the owner records the model and the set's identity, and its
// destructor calls release_session_runtimes(m, 0, cache_id). A session that
// goes away without the explicit release — a CLI, a tool, a binding that frees
// in no particular order — therefore still drops its runtimes, their captures
// and (once the session's own reference goes) the set, instead of pinning
// device memory for the life of the process. The model must outlive every
// session holding its caches (the C API keeps the bundle in the session; tools
// declare the model first), and the owner is destroyed before `caches` because
// it is declared after it. Release is idempotent, so the explicit call and the
// destructor may both run.
struct SessionRuntimeOwner {
  SessionRuntimeOwner(const Gemma4Model& m, uint64_t cache_id) noexcept;
  ~SessionRuntimeOwner();
  SessionRuntimeOwner(const SessionRuntimeOwner&) = delete;
  SessionRuntimeOwner& operator=(const SessionRuntimeOwner&) = delete;

  const Gemma4Model* model = nullptr;
  uint64_t cache_id = 0;
};

// The execution lock every CUDA spine entry point holds for a complete
// operation (prefill, decode step, verify, session-runtime release). A caller
// that must make a spine call plus its own state update one indivisible
// mutation — the C API does — holds this lock around the whole sequence. It is
// recursive: the spine entry points lock it again internally, so a caller may
// hold it across them. Lock order: this lock (outer), then the runtime registry
// mutex (inner); no path takes them in the other order.
std::recursive_mutex& execution_mutex();

// Device-pool accounting for the B0.2 memory measurements. Live bytes are
// currently held (a session's KV, captures' staging, activations); retained
// bytes were released back to the pool and are reusable by a new session
// without another cudaMalloc. Zero without CUDA.
struct DevicePoolStats {
  uint64_t live_bytes = 0;
  uint64_t live_blocks = 0;
  uint64_t retained_bytes = 0;
  uint64_t retained_blocks = 0;
};
DevicePoolStats device_pool_stats();

// The verify step: feed `tokens` at positions `start_pos .. start_pos+rows-1`
// through the row-invariant verify graph on `session`'s cache and write each
// row's argmax into `out` (out.size() >= tokens.size(), rows <=
// planner::kMaxVerifyRows). The step runs the smallest row bucket >= rows, so
// the cache must hold start_pos + bucket <= session.n_ctx; the padded rows
// repeat the last draft token and their outputs are discarded. The cache is
// left holding the whole bucket, as a bucket's worth of plain decode steps
// would leave it.
// Returns false on a build/step failure. The first call for a (model, n_ctx,
// bucket, cache) builds, plans and captures the step; later calls replay it.
//
// A model with recurrent state (recipe.states > 0) runs the batch's scans
// tentatively: the committed state stands until the caller resolves the batch
// after deciding how many rows it keeps — a partial accept re-runs the kept
// prefix from the same committed state (the scan is row-serial, so the result
// is bit-identical to plain decoding those rows). The spec program loop,
// spec_step_spine_cuda and verify_step_forced_cuda resolve their own batches;
// a direct caller resolves with verify_resolve_states before the next step.
bool verify_step_spine_cuda(const Gemma4Model& m,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos,
                            planner::KvCacheSession& session,
                            std::span<int64_t> out);

// Resolve a verify's tentative recurrent scans: commit the first `keep` rows of
// each state's pending scan (the rows the sequence keeps, at most the batch) or
// drop the whole batch when `keep` is 0. A committed row is re-run from the
// same committed state over the journaled inputs, so the state matches plain
// decoding those rows. A model with no recurrent state, or a session with
// nothing pending, is a no-op; returns false only on a kernel failure.
bool verify_resolve_states(const Gemma4Model& m,
                           planner::KvCacheSession& session, uint64_t keep);

// The same step for a forced-token run: a grammar step with exactly one allowed
// token continues through the next ones the same way, so a whole run of them
// (2..kMaxVerifyRows tokens) runs as one batch whose row i is the plain decode
// at start_pos+i. Independent of the speculation mode; the cache is left
// holding the rows, as that many plain decode steps would leave it. The first
// call builds, plans and captures the widths; later calls replay. Returns false
// on a build/step failure.
bool verify_step_forced_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out);

// The plain-decode reference for the verify step: feed `tokens[i]` at
// `start_pos + i` through the captured single-token decode step on `session`'s
// cache, without chaining each step's argmax into the next, and write each
// step's argmax into `out`. Used to test that verify_step_spine_cuda is
// bit-identical to k+1 decode steps. Returns false without a captured decode
// step bound to `session`'s cache (a session whose cache the decode runtime did
// not publish or adopt first).
bool decode_steps_spine_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out);

// Test seam (A6.4): the address of the cached decode runtime a session's cache
// is bound to, or 0 when none has been built. Does not build one. A test uses
// it to observe that one session's mode decision (the probe resolving auto)
// does not replace a runtime another session already holds.
uintptr_t decode_runtime_identity(const Gemma4Model& m, uint64_t n_ctx,
                                  const planner::KvCacheSession& session);

// Publish the committed recurrent state set of `session`'s decode runtime into
// the session (KvCacheSession::states) — the same adoption a tentative verify
// performs, so a caller can snapshot it (planner::StateSetDev::save()) or
// measure it. A session that has decoded on a model with recurrent state keeps
// that set behind its decode runtime; this hands it out without running a scan
// or committing anything. Resolves the session's decode runtime, building it
// if the session has not reached one yet. Returns false for a model with no
// recurrent state, a session with no cache, or a runtime build failure.
bool kv_session_publish_states(const Gemma4Model& m,
                               planner::KvCacheSession& session);

// SONICBOOM_SPEC=reckless runs the verify rows through the batch prefill
// kernels instead of the decode graph dealt over rows, so a speculative run is
// no longer bit-identical to plain decoding (the mode logs that once). Under
// the strict numerics profile that trade is not available — strict promises the
// decode path as a fixed reference — and the combination is refused: callers
// report BOOM_ERR_UNSUPPORTED and the generation entry points return 0. True
// exactly when reckless is selected and the active numerics profile is strict.
bool spec_reckless_unsupported();

// B4: one speculative step — draft, verify, accept, and roll the session back to
// the accepted run. `last_token` is the token the previous step sampled (it sits
// at position L = session.filled_tokens.size(), not yet in the cache); `drafts`
// are the drafter's proposals for positions L+1 .. L+k. The step feeds
// [last_token, drafts...] through the verify graph at positions L .. L+k and
// accepts the longest prefix a of `drafts` whose i-th entry equals row i's
// argmax (row i's context ends at drafts[i-1], so its argmax is exactly the
// plain-decode greedy token at position L+i+1). The verifier's own next token,
// row a's argmax, follows the accepted drafts. `out` receives accepted+1 tokens
// (out.size() >= drafts.size()+1) and *accepted_out the count a.
//
// The verify step wrote KV for all k+1 rows, but only positions L .. L+a belong
// to the accepted run: rows L+a+1 .. L+k were computed with rejected draft
// tokens. Those entries are left in place (they are past the valid length) —
// no later attention extent reaches them, and the next steps overwrite them in
// order. The session's token history records exactly the accepted run
// (last_token and drafts[0..a-1]), so prefix reuse after a speculative session
// matches only KV that belongs to accepted tokens.
//
// A model with recurrent state rolls its state back the same way: the verify's
// tentative scans are committed for exactly the fed rows of the accepted run
// (last_token and drafts[0..a-1]) and the rejected ones are dropped, so the
// state the next step continues from is the state plain decoding the accepted
// tokens would have produced. The session's state position therefore always
// matches its token history.
bool spec_step_spine_cuda(const Gemma4Model& m, uint64_t last_token,
                          std::span<const uint64_t> drafts,
                          planner::KvCacheSession& session,
                          std::span<int64_t> out, uint64_t* accepted_out);

// Test seam (B4): copy one KV layer's K (is_k) or V rows for absolute positions
// [first, first+count) into `out` (count * n_heads_kv * head_dim floats). The
// speculative rollback test compares a verify step's valid KV region bit-for-bit
// against plain decode; nothing in the runtime reads a cache back to the host.
bool kv_read_rows_cuda(const planner::KvCacheSession& session, uint32_t layer,
                       bool is_k, uint64_t first, uint64_t count,
                       std::span<float> out);

// B6: the accept/emit decision of one speculative iteration, factored out of
// the loop so its truncation rules are testable without a model or a device.
//   accepted = the longest prefix with row_argmax[i] == drafts[i]
//   out      = drafts[0..accepted-1], then row_argmax[accepted], cut after the
//              first stop token (the stop token is emitted, exactly as the plain
//              loop emits it before breaking) or once emitted_before + emitted
//              reaches `limit`.
// `row_argmax` and `out` must have room for drafts.size() + 1 entries.
struct SpecAccept {
  uint64_t accepted = 0;  // drafts the verifier confirmed
  uint64_t emitted = 0;   // run tokens to emit (drafts + the verifier token)
  bool stopped = false;   // a stop token ended the run
};
SpecAccept spec_accept_run(std::span<const uint64_t> drafts,
                           std::span<const int64_t> row_argmax,
                           std::span<const int64_t> eos_tokens,
                           uint64_t emitted_before, uint64_t limit,
                           std::span<uint64_t> out);

// B6/B8 diagnostic counters for the speculative loop. Process-wide (the decode
// path is single-threaded); reset them before a run whose α — accepted_tokens /
// draft_tokens — is being reported.
struct SpecCounters {
  uint64_t iterations = 0;       // loop iterations
  uint64_t plain_steps = 0;      // iterations that took the captured plain step
  uint64_t verify_steps = 0;     // iterations that ran a verify (k > 0)
  uint64_t draft_tokens = 0;     // tokens proposed and verified
  uint64_t accepted_tokens = 0;  // drafts the verifier accepted
  uint64_t emitted_tokens = 0;   // tokens emitted
  // SONICBOOM_SPEC=auto bootstrap: iterations after the cost warm-up that
  // asked the drafter's real proposals (so the policy sees realistic n-gram
  // matches before it starts choosing), how many of those ran a verify, and
  // iterations in which the drafter proposed nothing at all. Only real
  // verifications are charged: SONICBOOM_SPEC_BOOTSTRAP counts the verifies the
  // bootstrap may spend, and a look with no proposal costs the drafter lookup
  // alone (it is also counted in proposal_misses). The bootstrap hands over
  // after kSpecBootstrapObs real verifications, is aborted after
  // SONICBOOM_SPEC_BOOTSTRAP_ABORT consecutive real verifications that accept
  // nothing, and a workload the drafter never matches hands over after the
  // shadow's dense look window (256 looks). Warm-up iterations are none of
  // these.
  uint64_t bootstrap_steps = 0;
  uint64_t bootstrap_verifies = 0;
  uint64_t proposal_misses = 0;
  // Policy iterations that verified beyond the policy's own budget to gather
  // evidence (bounded by the exploration credit; see the loop).
  uint64_t explore_verifies = 0;
  // Policy iterations that probed the full allowed depth after a run of fully
  // accepted rounds, so a policy settled on a short k can discover that deeper
  // proposals are worth verifying after all.
  uint64_t probe_verifies = 0;
  uint64_t policy_steps = 0;
  // Part 2: the break-even gate's transitions and its open/closed split. Every
  // policy iteration is either a decision with the gate open (it may order a
  // verify) or a shadow iteration with it closed (it scores the proposal and
  // takes the plain step).
  uint64_t gate_opens = 0;
  uint64_t gate_closes = 0;
  uint64_t gate_open_steps = 0;
  uint64_t shadow_steps = 0;
  // The policy's chosen draft budget per policy iteration (k = 0..63, one bin
  // per reachable length). This is the decision, not the number of drafts a
  // particular proposal contained.
  uint64_t k_hist[64] = {};
};
SpecCounters spec_counters();
void spec_counters_reset();

// B7 v2: expected emitted tokens of one verification round that proposes `k`
// drafts, including the verifier's bonus token: 1 + E[A_k].
//
// `proposed[i]` / `accepted[i]` are parallel observations of one round each:
// how many drafts the drafter offered and how many the verifier accepted (a
// rejected proposal is accepted < proposed; accepted == proposed means the
// whole proposal was accepted). Acceptance is bursty — a copy is accepted as
// a block — so the estimate is built from per-position reach
// P(accepted >= j | proposed >= j), not from a single per-token acceptance
// rate: E[A_k] = Σ_{j=1..k} reach_j. Each reach gets a weak Beta prior (one
// pseudo-opportunity, half a pseudo-acceptance) so a position with no
// observation is neutral (0.5) and one with observations tracks them. Reach
// is non-increasing in j; an unobserved position carries the previous
// estimate forward and an observed one is clipped to it, so a handful of
// deep samples cannot claim more than the shallower positions they sit on.
// Deterministic for a given observation set.
double spec_expected_run(std::span<const uint32_t> proposed,
                         std::span<const uint32_t> accepted, int64_t k);

// B7 v2: choose the draft budget maximizing expected emitted tokens per unit
// of iteration cost:
//
//   S(k) = expected_run[k] / (cost_us[k]/cost_us[0] + draft_us[k]/cost_us[0])
//
// with S(0) = 1 (a plain step). `expected_run[k]` comes from spec_expected_run;
// `cost_us` and `draft_us` are microseconds, 0 meaning unmeasured (that k is
// not considered). When nothing is measured the fixed cap is returned, so the
// policy degrades to `on`'s behavior without a cost model.
//
// `current_k` is the previous decision (negative for none): switching away
// from it requires `margin` relative improvement, which is what keeps a
// workload whose estimate straddles break-even from oscillating between k = 0
// and a verify every iteration.
int64_t spec_choose_budget(std::span<const double> cost_us,
                           std::span<const double> draft_us,
                           std::span<const double> expected_run,
                           int64_t max_k, int64_t current_k,
                           double margin = 0.03);

// Part 1b: the live cost model and gate. The load anchors are a prior, not the
// gate's price: every step contributes its own device time, and for a
// mixture-of-experts recipe the experts a verify will fetch are priced too.
//
// `spec_ewma` folds one sample into an average with the given weight on the new
// sample (0.25 for the live timings); the first sample seeds the average.
//
// `spec_live_costs` turns the per-length anchors and the expected expert bytes
// of a length into the price the gate uses:
//
//   c_pred(k) = anchor_us[k] + move_bytes[k] / bw
//   c(k)      = c_pred(k) * clamp(ratio[k], 0.5, 8)
//
// with `bw` the measured upload bytes/s (0 when nothing has moved yet, when the
// byte term is skipped) and `ratio[k]` the measured-over-predicted ratio (0
// meaning unmeasured, which prices at c_pred). Deterministic for the inputs.
double spec_ewma(double avg, double sample, double alpha);
void spec_live_costs(std::span<const double> anchor_us,
                     std::span<const double> move_bytes, double bw,
                     std::span<const double> ratio,
                     std::span<double> out);

// The gate: choose the length whose expected emitted tokens per plain-step
// equivalent is highest,
//
//   gain(k) = expected_run[k] * plain_us / cost_us[k]
//
// and return it only when gain(k) > 1 + margin; otherwise 0, the plain step.
// `current_k` (negative for none) is kept when its gain is within the margin of
// the best, so adjacent lengths do not alternate on noise. A length with no
// positive cost is not considered; when no length has a price the fixed cap
// `max_k` is returned (the policy degrades to speculative decoding at the cap).
int64_t spec_live_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k,
                         double margin = 0.05);

// Part 2: the break-even gate. A verify of length k costs c(k) and replaces one
// plain step (c(0) = `plain_us`), so it pays only when it adds more accepted
// tokens than the price difference:
//
//   L*(k) = c(k) / c(0) - 1
//
// — the accepted-token count a verify of length k must exceed. Returns the
// load-time table's entry for a measured c(k), -1 for an unpriced length.
double spec_break_even(std::span<const double> cost_us, double plain_us,
                       int64_t k);

// The gate's choice: among lengths with a price, the one whose expected
// accepted tokens E[A_k] = expected_run[k] - 1 most exceed
// (1 + margin) * L*(k), or 0 (the plain step) when none does. `current_k`
// (negative for none) is kept when its advantage is within the margin of the
// best, so adjacent lengths do not alternate on noise. An unpriced length is
// not considered and an unpriced curve keeps the gate closed: the gate opens
// only on a price it can compare with the plain step.
int64_t spec_gate_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k,
                         double margin = 0.05);

// The best length's proximity to opening: max over priced lengths of
// E[A_k] / ((1 + margin) * L*(k)). 0 when no length is priced, infinite when a
// priced length adds an accepted token at no extra cost. The closed gate uses
// it to decide that its shadow drafting has no chance of opening soon and can
// run sparsely; it never orders a verify.
double spec_break_even_near(std::span<const double> cost_us,
                            std::span<const double> expected_run,
                            double plain_us, int64_t max_k,
                            double margin = 0.05);

// Right-censored geometric continuation estimator for speculative decoding.
// `a` accumulates accepted draft tokens; `r` accumulates rounds that ended
// in a rejection (accepted < k). A full run (accepted == k) is right-censored
// and adds 0 to `r`. Both `a` and `r` multiply by `forget` on each observed
// k > 0 round so the estimate tracks workload changes over a bounded window.
//
// Per-token continuation probability:
//   q = a / (a + r + 1.0)
// Expected emitted run at draft length k:
//   expected_run(k) = 1.0 + sum_{i=1..k} q^i
// Notice: when a == 0 (no accepted draft observed yet, or all proposals
// rejected at position 0), q == 0 and expected_run(k) == 1.0 (never opens on
// a prior pseudocount alone); as k -> inf, sum q^i -> a / (r + 1).
struct SpecCensorEst {
  double a = 0.0;
  double r = 0.0;
  uint64_t obs = 0;

  void observe(size_t k, size_t accepted, double forget) noexcept {
    if (k == 0) return;
    a = a * forget + double(accepted);
    r = r * forget + (accepted < k ? 1.0 : 0.0);
    ++obs;
  }

  void decay(double factor = 0.5) noexcept {
    a *= factor;
    r *= factor;
  }

  double q() const noexcept {
    return a > 0.0 ? a / (a + r + 1.0) : 0.0;
  }

  double expected_run(int64_t k) const noexcept {
    if (k <= 0 || !(a > 0.0)) return 1.0;
    const double p_cont = q();
    double sum = 0.0;
    double p = 1.0;
    for (int64_t i = 1; i <= k; ++i) {
      p *= p_cont;
      sum += p;
    }
    return 1.0 + sum;
  }
};


// The realized-gain stop loss: a verify's gain is the emitted tokens times the
// plain-step time divided by the verify's own time. Each verified round is fed
// in; once the mean of the last `window` gains is below 1.0 the gate closes for
// `budget` plain steps. `budget` starts at 32 and doubles on each consecutive
// close (to a ceiling of 1024); a window whose mean is at least 1.1 reopens the
// budget at 32. Counting and closure are deterministic functions of the gains
// fed, never of wall time.
struct SpecStopLoss {
  static constexpr size_t kMaxN = 64;
  static constexpr size_t kDefaultN = 8;
  static constexpr uint64_t kBudgetStart = 32;
  static constexpr uint64_t kBudgetMax = 1024;
  static constexpr double kCloseBelow = 1.0;
  static constexpr double kKeepAbove = 1.1;
  std::array<double, kMaxN> gain{};
  // The window is a round-20 tuning knob (SONICBOOM_SPEC_STOPLOSS_WINDOW,
  // 8 or 16); the arithmetic is identical for any window.
  size_t window = kDefaultN;
  size_t n = 0;
  size_t next = 0;
  uint64_t closed_left = 0;
  uint64_t streak = 0;   // consecutive closes
  uint64_t budget = kBudgetStart;

  // Feed one verify's realized gain; returns true when this window closed the
  // gate (a closure is reported once, on the closing sample).
  bool observe(double g);
  // One iteration: true when the gate is closed and this plain step consumes
  // one of the closure's budget.
  bool consume();
  bool closed() const { return closed_left > 0; }
  void clear_window();
};

// Decay a KV session's speculative acceptance evidence on a non-continuing
// request (topic/file change on a reused KV slot), without discarding its
// measured step timings or forcing a full cold start.
void spec_session_decay(planner::KvCacheSession& session);

// P0: the cost-cache record key and its plausibility check, exposed so a test
// can prove that a record written by an older binary (or under a different
// verify-kernel dispatch) cannot be consumed by the current policy.
//
// The key is `v3|<arch>|e<embedding>|ctx=<s|m|l>|k=<fingerprint>`. The
// fingerprint covers the cost-model schema, the verify dispatch switches, and
// the running libsonicboom.so's size + mtime, so a kernel change invalidates
// every record without a manual bump. `n_ctx` selects the context class.
std::string spec_cost_cache_key(const char* arch, int64_t embedding_length,
                                uint64_t n_ctx);

// True when a cost vector is structurally plausible: c(0) measured and in a
// sane microsecond range, every measured c(k) < 64 * c(0). An unmeasured entry
// (0) is skipped. Monotonicity is not required: a noisy median may dip, and
// spec_costs_isotonic repairs the curve instead of discarding the record.
bool spec_cost_record_valid(std::span<const double> cost_us);

// Make the measured entries of a cost vector non-decreasing in place (pool
// adjacent violators): the least-squares projection onto the monotone cone.
// Entries <= 0 are unmeasured and left untouched. A noisy sample then never
// prices a longer verify below a shorter one, and the projection keeps the
// points it does not have to move. Exposed for the monotonicity test.
void spec_costs_isotonic(std::span<double> cost_us);

// Test seam (B6): run the speculative loop over `tokens` on the model's decode
// runtime with a chosen drafter strategy, bypassing SONICBOOM_SPEC's program.
// "ngram" is the runtime's prompt-lookup drafter; "repeat" proposes the last
// accepted token `max_drafts` times, so every iteration runs a verify — the
// deterministic way for the B6 test to exercise the verify/accept/emit path.
// Because the drafter only proposes and the verifier decides, the token stream
// must still be the plain greedy stream. Returns the number of tokens written.
uint64_t spec_generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                                  uint64_t start_pos, std::span<int64_t> tokens,
                                  uint64_t n_ctx, const char* draft_strategy,
                                  planner::KvCacheSession* session = nullptr);

// Prefill + decode through the CPU spine. Processes the whole `prompt` in one
// batched graph pass (build_gemma4_prefill_graph → plan_execution →
// RuntimeExecutor with the batched OpKinds), samples `tokens[0]` from the final
// hidden column's lm-head logits, then decodes the remaining tokens with the
// same planner/backend/cache as generate_spine. `use_prefill` is a dev-test
// knob: false feeds the prompt one token at a time through the per-token spine
// (the pre-Phase-7 reference), so tests can assert the two paths produce the
// identical token stream.
//
// `prompt` must be non-empty. `n_ctx` sizes the KV cache (0 defaults to
// `start_pos + prompt.size() + tokens.size()`); the prompt must fit each KV
// layer without ring wrap (n <= sliding_window for SWA layers, start_pos + n <=
// n_ctx for global layers). Returns the number of tokens written.
// `sample_mask` is generate_spine's constrained-decoding bitmap (one token per
// call when set), applied to the token sampled from the prompt's final column
// and to any decode step.
uint64_t generate_prefill_spine(const Gemma4Model& m,
                                std::span<const uint64_t> prompt,
                                uint64_t start_pos, std::span<int64_t> tokens,
                                uint64_t n_ctx = 0, bool use_prefill = true,
                                std::span<const uint8_t> sample_mask = {},
                                const nn::SamplingParams* sampling = nullptr,
                                const planner::KvGcConfig* kv_gc = nullptr,
                                CpuSpineReport* report = nullptr);

// CUDA prefill + decode: the same prompt-prefill contract as
// generate_prefill_spine, but on the device — SonicCudaBackend::prefill (batched
// f32-activation matmul + flash attention) fills the device KV caches, lm_head
// samples tokens[0] on the device, and the remaining tokens decode through the
// CUDA spine (generate_spine_cuda's per-token loop over the same backend/cache).
// `use_prefill` is a dev-test knob: false feeds the prompt one token at a time
// through the CUDA spine (the per-token reference), so tests can assert the two
// paths produce the identical token stream. Returns 0 when the build has no CUDA
// support (SONICBOOM_USE_CUDA off), so callers gate on quant::cuda_available().
uint64_t generate_prefill_spine_cuda(const Gemma4Model& m,
                                     std::span<const uint64_t> prompt,
                                     uint64_t start_pos, std::span<int64_t> tokens,
                                     uint64_t n_ctx = 0, bool use_prefill = true);

// Teacher-forced scoring on the CUDA decode spine (test seam for the
// numerics-profile acceptance gate, tools/sb-numerics). Every token is fed at
// its own position through the non-greedy decode graph, whose raw [vocab]
// logits reach the host. The model's logit softcap is then applied to them on
// the host (models without one, e.g. Qwen2, score the raw logits), so the
// scored distribution is the model's own — the one HF and llama.cpp also fold
// into their perplexity — not a sharper uncapped one. `sum_nll` accumulates the
// negative log-likelihood of
// each next token under those logits and `n_scored` is the number of scored
// positions (tokens.size() - 1 on success). `n_ctx` sizes the KV cache and is
// raised to tokens.size() when smaller. Returns false without CUDA support, on
// a runtime/execute failure, or for an out-of-vocabulary token id. This is
// measurement only: it runs a throwaway runtime, not the cached greedy one, so
// it never disturbs a session.
bool score_spine_cuda(const Gemma4Model& m, std::span<const uint64_t> tokens,
                      uint64_t n_ctx, double& sum_nll, uint64_t& n_scored);

// The per-position distribution trace for the standard-profile KL gate
// (boom-r5 M1). One row per scored position, in corpus order:
//   target  the teacher-forced next token (what NLL scores)
//   top     the argmax token of the scored distribution
//   log_z   logsumexp of the full scored distribution (softcap applied)
//   logits  the `top_k` largest scored logits, descending; `ids` are their
//           token ids, so a reader can reconstruct the head exactly and treat
//           the unlisted tail as bounded by the k-th logit.
// The rows are written by the same loop and the same kernels as
// score_spine_cuda, so a trace and a plain score of the same input agree
// bit-for-bit on sum_nll. Measurement only, same throwaway runtime.
struct ScoreTrace {
  size_t top_k = 0;
  uint64_t vocab = 0;
  std::vector<uint32_t> target;
  std::vector<uint32_t> top;
  std::vector<float> log_z;
  std::vector<float> logits;  // rows * top_k, descending
  std::vector<uint32_t> ids;  // rows * top_k, parallel to `logits`
};

bool score_spine_cuda_trace(const Gemma4Model& m,
                            std::span<const uint64_t> tokens, uint64_t n_ctx,
                            size_t top_k, ScoreTrace& trace, double& sum_nll,
                            uint64_t& n_scored);

// The same score/trace through the chunked prefill path instead of the
// per-token decode graph (gate v2's corpus pass). Every corpus position is
// computed by the profile's prefill kernels — batched matmul, prefill
// attention, fused prefill glue — so a kernel change that only affects prefill
// (e.g. the d128 attention arm) moves the scored distribution. Each segment's
// hidden columns are projected through the lm-head; the row for position p
// predicts tokens[p + 1], so the final corpus column is not scored and the row
// count matches score_spine_cuda_trace. The prefill KV append is the normal
// one (shared decode-runtime cache, segment boundaries aligned to the ring).
// Measurement only, same throwaway-runtime contract.
bool score_spine_cuda_prefill_trace(const Gemma4Model& m,
                                    std::span<const uint64_t> tokens,
                                    uint64_t n_ctx, size_t top_k,
                                    ScoreTrace& trace, double& sum_nll,
                                    uint64_t& n_scored);

// CUDA prefill + decode with prefix-cache reuse: the same token-stream contract
// as generate_prefill_spine_cuda, but the KV cache persists in `session` across
// calls. On each call it matches `prompt` against the session's token history
// and reuses the shared prefix's KV slots, prefilling only the new suffix
// (`prompt[prefix_len:]`). Prefix reuse requires `start_pos == 0` (the cache is
// a contiguous history anchored at position 0); a non-zero start_pos disables
// reuse and prefills the whole prompt. The cache size is `session.n_ctx`: set it
// (once, before the first call) to the largest `start_pos + prompt.size() +
// tokens.size()` the session will serve; a zero `session.n_ctx` sizes it from
// the first call's own prompt. A request larger than `session.n_ctx` is rejected
// (returns 0). The capability is generic — it knows nothing about Gemma's layer
// structure, only the session's token history and the backend-owned slot
// geometry.
//
// A prompt that the session already holds in full has no new suffix to prefill,
// and prefilling nothing yields no logits. The last token is therefore always
// processed: the reuse is capped at prompt.size()-1 and that token is prefilled
// as a one-token suffix, which produces exactly the logits a full prefill would.
// `n_reused_out` (optional) reports the prefix actually reused, so the count is
// prompt.size()-1 in that case and the matched prefix length otherwise.
// `sample_mask` is generate_spine's constrained-decoding bitmap (one token per
// call when set). `logits_out`, when non-empty, receives the final prompt
// position's full logits (the values the first token's argmax is taken over;
// vocab_size floats), which is what a sampled turn draws its first token from.
// The prefill path fills it; the one-token-at-a-time reference path has no
// logits to report and rejects the request.
uint64_t generate_prefill_spine_cuda_prefix(const Gemma4Model& m,
                                            std::span<const uint64_t> prompt,
                                            uint64_t start_pos,
                                            std::span<int64_t> tokens,
                                            planner::KvCacheSession& session,
                                            bool use_prefill = true,
                                            uint64_t* n_reused_out = nullptr,
                                            std::span<const uint8_t> sample_mask = {},
                                            std::span<float> logits_out = {});

// The continuation policy for a session with recurrent state, selected by
// SONICBOOM_REPRO_CONTINUE or by boom_llm_model_load_ex(BOOM_LLM_LOAD_CONTINUE_REPLAY):
//
//   live    (default) a request that extends the whole recorded session
//           continues from the live state after it, prefilling from the
//           session's end; nothing is restored. A request that falls back
//           within it, or that is not longer than it, follows the checkpoint
//           rule of replay.
//   replay  a continuation resumes only at a state checkpoint, and only when
//           the session ends on a prefill segment boundary; otherwise the
//           highest accepted checkpoint at or below the KV reuse length is
//           restored (at most one segment is recomputed).
//
// Models without recurrent state behave identically in both modes. Either the
// environment or the load option asking for replay makes the policy replay.
bool repro_continue_replay();
void set_repro_continue_replay(bool on);

// Build the model's plan and record what executing it does, step by step.
//
// These are the producers behind the plan dump: given a loaded model and a
// mode, they return a deterministic, serializable description of the executed
// plan (see planner/plan_record.h). They deliberately build a *non-captured*
// runtime: a CUDA-graph-captured decode step replays as a single graph launch
// and never walks the executor, so nothing per-step would be observable.
//
// `record_decode_plan` runs `steps` greedy decode steps at positions 0.. steps-1
// (position == step; only the shapes matter, not the tokens). `record_prefill_plan`
// runs one batched pass over `n` tokens. Both return nullopt when the build has no
// CUDA support, the model carries no weights, or the plan fails to build.
//
// `transform`, when given, is applied to the graph the emitter built — after the
// graph-level fusion passes, before the execution plan is derived from it. It is
// the seam for putting the planned graph through another representation and back
// (the Boom IR round trip, docs/boom-ir.md) and requiring the plan
// that follows to be the same plan; it is not a place to change what runs.
//
// The overloads are overloads rather than one function with a defaulted
// parameter because libsonicboom.so is consumed through its symbol table
// (the plan dump tool): a defaulted parameter would silently drop the existing
// entry point.
using GraphTransform = std::function<void(planner::Graph&)>;

std::optional<planner::PlanRunRecord> record_decode_plan(const Gemma4Model& m,
                                                         uint64_t n_ctx,
                                                         uint64_t steps);
std::optional<planner::PlanRunRecord> record_decode_plan(
    const Gemma4Model& m, uint64_t n_ctx, uint64_t steps,
    const GraphTransform& transform);
std::optional<planner::PlanRunRecord> record_prefill_plan(const Gemma4Model& m,
                                                          uint64_t n);
std::optional<planner::PlanRunRecord> record_prefill_plan(
    const Gemma4Model& m, uint64_t n, const GraphTransform& transform);

// The device identity string the plan record's `device` line carries, e.g.
// "NVIDIA GeForce RTX 3050 sm 20 cc 8.6"; "unknown" when the build has no CUDA
// support or no device is present. Exposed because part of the device path is
// device-dependent (the decode-attention split-KV grid is sized from the SM
// count), so anything that pins a device-produced artifact — a plan record, a
// token-stream golden — has to be able to name the device it was taken on.
std::string cuda_device_identity();

} // namespace sonicboom::model
