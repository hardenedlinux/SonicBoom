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

// SonicCudaBackend (Phase 6 M3): the device-resident sibling of SonicBackend.
// It executes Sonic-routed compute tasks whose activations are already resident
// in device buffers (TensorValue::on_device == true) by dispatching to the
// SonicBoom-owned *_dev kernels in core/src/nn/cuda_resident.h and
// core/src/quant/cuda_resident.h. Outputs are allocated from the internal device
// pool (core/src/planner/device_pool.h) and returned as device TensorValues, so
// activations stay on the device between tasks; the executor emits explicit
// H2D/D2H Transfer tasks only at the host/device boundary.
//
// Like SonicBackend it reads weights straight from the bound model via the
// (layer, slot) attributes; weights are never graph tensors. Softcap is placed
// on the CPU SonicBackend for the prefill graph; the sampled decode graph (r7)
// runs it here (softcap_dev) ahead of its terminal SampleSelect node, so a
// sampled step never moves the [vocab] logits to the host.

#include <sonicboom/hal/buffer.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/sampling.h>
#include <sonicboom/planner/backend.h>
#include <sonicboom/planner/gdn_state_dev.h>
#include <sonicboom/planner/graph.h>
#include <sonicboom/planner/kv_cache.h>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace sonicboom::planner {

// The verify step's widest row set: a draft length of at most 63 gives k+1 = 64
// query rows. Row counts are grouped into buckets (2..16 by one, then 24, 32,
// 48, 64): a step with r rows runs the smallest bucket >= r, and the token slot
// is sized for the widest bucket's argmax results.
inline constexpr int kMaxVerifyRows = 64;

class NodeDump; // node_dump.h: optional per-node output dump (debug only)
struct KvGcState; // generational KV GC runtime state (defined in the backend)

class SonicCudaBackend : public Backend {
public:
  // `spec` describes the KV-cache geometry (copied into the backend) and `graph`
  // must outlive the backend. `n_ctx` sizes the per-KV-layer decode cache (see
  // SonicBackend). The compute model is bound separately via bind_model() — the
  // constructor no longer reads a Gemma4Model for cache geometry (Section C).
  SonicCudaBackend(const KvCacheSpec& spec, const Graph& graph,
                   uint64_t n_ctx = 0);

  // Construct bound to an existing KV cache set instead of allocating one.
  // Every execution backend is constructed this way in the session path: a
  // runtime must never allocate its own full KV set and then have it replaced.
  // `caches` must describe the same geometry as `spec`; the backend takes a
  // reference and never allocates KV storage. `cache_id` is the set's identity
  // (KvCacheSession::cache_id); 0 asks for a fresh one (a set whose owner has no
  // identity yet). A null set leaves the backend unusable (has_caches() ==
  // false); callers must check.
  SonicCudaBackend(const KvCacheSpec& spec, const Graph& graph, uint64_t n_ctx,
                   std::shared_ptr<std::vector<KvCacheDev>> caches,
                   uint64_t cache_id = 0);

  // Bind the compute model the backend reads weights / per-layer config from.
  // Required before execute(); the pointer is stored (the model must outlive the
  // backend). Decoupled from the constructor so cache geometry (KvCacheSpec) and
  // compute (model) are independent inputs. Also allocates the recurrent state
  // set, whose geometry comes from the model's config.
  void bind_model(const model::Gemma4Model& model);

  ~SonicCudaBackend() override;

  DeviceKind kind() const noexcept override { return DeviceKind::GPU; }

  // Non-const: the backend holds per-session state (the device-resident KV
  // cache) that an Attention task appends to / reads across decode steps.
  std::expected<std::vector<TensorValue>, RuntimeError> execute(
      const TaskDesc& task, const std::vector<TensorValue>& inputs) override;

  // The prefill segment length this execution runs with (Backend::
  // bind_segment_extent). On a plan lowered from a symbolic IR it replaces the
  // planned `batch` of every batched node and sizes every dynamic tensor's
  // buffer, so one plan serves every segment of its shape class.
  void bind_segment_extent(uint64_t extent) override;

  // Seed the device-resident token-id buffer (Phase 3.2 B4): uploads `token` as
  // a float index so the first decode step's Embedding gather reads it from the
  // device. The decode loop calls this once before stepping; thereafter Argmax
  // overwrites the buffer in place and no host round-trip carries the token id.
  bool seed_token(uint64_t token);

  // Stage the current decode position into the device-resident `pos_buf_` slot
  // (uint64_t). The decode loop calls this once per step before execute(); the
  // RoPE, KV-append and attention kernels read it in-kernel, so the position is
  // an input to a capturable graph rather than a per-kernel launch argument.
  // The prefill path stages the chunk's absolute start position the same way.
  bool set_pos(uint64_t pos);

  // Stage a chunk's token ids into the persistent device-resident `tokens_buf_`
  // slot (n <= sliding_window, [n] uint64). The batched embedding gather reads
  // them in-kernel, so the chunk's ids are a graph input rather than a host
  // value baked into a synchronous H2D memcpy at capture time (CUDA Graphs for
  // chunked prefill).
  bool set_prefill_tokens(std::span<const uint64_t> tokens);

  // Async staging of a chunk's token ids / start position onto a StepProgram's
  // own stream (ordered before its next replay). These are the host-non-blocking
  // forms of set_prefill_tokens / set_pos, used by the chunked-prefill replay
  // loop so the host enqueues staging + replay for every segment without waiting
  // on the device between segments. Returns false on failure.
  bool stage_prefill_tokens(hal::StepProgram& prog,
                            std::span<const uint64_t> tokens);
  bool stage_pos(hal::StepProgram& prog, uint64_t pos);

  // Verify step: stage the absolute position of each query row into the
  // per-row position slot. The attention dispatch hands row r a pointer to
  // element r, and the decode kernels read the position from the device slot,
  // so row r appends/attends at start_pos + r while the captured graph stays
  // position-agnostic. Decode reads element 0 only (set_pos).
  bool set_verify_pos(uint64_t start_pos, int rows);
  bool stage_verify_pos(hal::StepProgram& prog, uint64_t start_pos, int rows);

  // --- generational KV GC (gkvgc) ------------------------------------------
  //
  // Opt-in via SONICBOOM_KV_GC=1. Strict mode (the default) leaves kv_gc_
  // null, so every method below is a no-op and no buffer is allocated: zero
  // extra VRAM, zero extra launches, zero hot-path work. When enabled, global
  // (non-windowed) layers share one bounded physical length `kv_pos` while
  // RoPE keeps reading the logical position slot. SWA layers are skipped.
  bool kv_gc_enabled() const noexcept { return static_cast<bool>(kv_gc_); }
  KvGcConfig kv_gc_config() const;
  // Apply an explicit per-session gkvgc config (set through the C ABI / CLI,
  // not the environment). The constructor's env-driven init already ran; this
  // overrides it for a session that owns a config. Enabling allocates the
  // physical-position slot and the runtime state; disabling releases them back
  // to strict mode. Must run before bind_model (workspaces are sized from the
  // config at first bind).
  void apply_kv_gc_config(const KvGcConfig& cfg);
  KvGcStats kv_gc_stats() const;
  uint64_t kv_gc_kv_position() const noexcept;
  // Reset the physical length/counters for a new request starting at position 0.
  void kv_gc_reset_request() noexcept;
  // Before appending `incoming_rows` at logical `logical_pos`: if the bounded
  // cache would overflow, score the old generation against the recent-query
  // ring, select survivors per layer, and compact K and V rows in place.
  // Returns false only on a device failure. No-op when gkvgc is off.
  bool kv_gc_begin(uint64_t logical_pos, uint64_t incoming_rows);
  // Record that `rows` were appended at `logical_pos` (advances kv_pos).
  void kv_gc_commit_rows(uint64_t rows, uint64_t logical_pos) noexcept;
  // Stage the physical shorter KV position slot (kernels read it for append,
  // attention and the flash-attn prior range; logical pos stays for RoPE).
  bool set_kv_pos(uint64_t kv_pos);
  bool stage_kv_pos(hal::StepProgram& prog, uint64_t kv_pos);

  // Style steering: stage the session's [width] steering vector into a
  // persistent device slot. A steering graph's Steer node adds that slot to the
  // residual (add_bias_ptr_dev), so the vector is backend state like the
  // position slot rather than a graph input — a captured step stays valid for a
  // vector that never changes under one runtime. The vector must be staged
  // before capture; `set_steer` also sizes (and grows) the slot, so the first
  // call must come before a steering graph is recorded.
  bool set_steer(std::span<const float> v);
  bool stage_steer(hal::StepProgram& prog, std::span<const float> v);

  // Download the current token id from the persistent device-resident `token_buf_`
  // slot (one float) into `host`. Used after a CUDA Graph replay to recover the
  // argmax result without the executor's host-output path (which is a synchronous
  // cudaMemcpy and therefore not capturable). The synchronous D2H also serves as
  // the replay's completion barrier.
  bool read_token(float* host) const;

  // Download the verify step's per-row argmax results (rows <= kMaxVerifyRows)
  // from the persistent token slot. The synchronous D2H is the replay barrier.
  bool read_verify_tokens(float* host, int rows) const;

  // --- sampled decode (r7) --------------------------------------------------
  //
  // A sampled decode graph ends in OpKind::SampleSelect instead of Argmax: that
  // node runs nn::cuda::sample_select_dev_dyn over its [vocab] f32 input and
  // writes the top nn::kSampleCandidates (id, z) pairs into a persistent device
  // candidate buffer (its graph output is only the 4-byte candidate count). The
  // sampler parameters and the penalty window are persistent device buffers
  // too, staged per step before replay, so a captured step neither moves the
  // [vocab] vector to the host nor bakes a sampling setting into the launch.
  // The host then draws from the downloaded candidates with
  // nn::sample_from_candidates.
  //
  // Allocate with sample_select_init() before capture (it also initializes the
  // argmax_mask_ bitmap with ceil(vocab / 8) bytes, so the sampled node can
  // apply a grammar mask exactly like the greedy Argmax node). `vocab` fixes
  // the candidate geometry; the SampleSelect node rejects a different width.
  bool sample_select_init(int vocab);
  bool sample_select_ready() const { return static_cast<bool>(sample_cands_); }
  int sample_vocab() const { return sample_vocab_; }

  // Stage this step's sampler parameters and the trailing penalty window onto
  // `prog` (async H2D ordered before its next replay). `history` is the full
  // accepted sequence (prompt + generated); only its last repeat_last_n
  // tokens are staged. A window longer than kSampleSelectMaxWindow is rejected.
  bool stage_sample(hal::StepProgram& prog, const nn::SamplingParams& p,
                    std::span<const int64_t> history);

  // The synchronous form of stage_sample, for the uncaptured fallback (CUDA
  // graphs disabled): the executor then runs the sampled graph per step.
  bool upload_sample(const nn::SamplingParams& p,
                     std::span<const int64_t> history);

  // Download the last step's candidate list and count (synchronous D2H; also
  // the replay's completion barrier, like read_token). `out` receives at most
  // nn::kSampleCandidates entries.
  bool read_sample_candidates(nn::Candidate* out, int* out_count) const;

  // --- constrained decoding ------------------------------------------------
  //
  // The mask the Argmax node applies before selecting its token (constrained
  // decoding). The bitmap is `mask.size()` bytes, bit i of byte i / 8 (LSB
  // first), covering ceil(vocab / 8) bytes. Once this buffer exists the Argmax
  // node always runs the masked kernel — the captured decode graph bakes the
  // kernel choice in — so a decode runtime that may ever be constrained must
  // allocate it before capture with argmax_mask_init(); all-ones is then
  // bit-identical to the unmasked kernel, and an unconstrained replay must
  // argmax_mask_clear() first so a previous constrained replay's mask cannot
  // leak. A backend whose mask was never initialized keeps the unmasked
  // kernel.
  bool argmax_mask_init(size_t bytes);
  bool argmax_mask_ready() const { return static_cast<bool>(argmax_mask_); }
  // Upload the current allowed-token bitmap (bit i of byte i / 8). Size must
  // equal the size the mask was initialized with.
  bool set_argmax_mask(std::span<const uint8_t> mask);
  // Fill the mask with all-ones = every token allowed.
  bool clear_argmax_mask();

  // --- row-gathered lm head ------------------------------------------------
  //
  // A decode graph emitted with the `gather` attribute computes the lm head
  // over a compact [nn::kGrammarGatherCap] output whose entry j is vocabulary
  // row ids[j], and selects from that list (gathered Argmax / SampleSelect).
  // The ids table and the live entry count live in persistent device buffers:
  // the captured step's launch geometry is the fixed cap, and the selection
  // reads the live count on the device, so one capture serves every allowed
  // list up to the cap.
  bool grammar_gather_init();
  bool grammar_gather_ready() const { return static_cast<bool>(grammar_ids_); }
  // Upload this step's allowed rows (ascending, at most kGrammarGatherCap) and
  // its count.
  bool set_grammar_ids(std::span<const int32_t> ids);

  // --- decode chunking (§10) ------------------------------------------------
  //
  // k greedy decode steps are captured into one graph: step j reads the token
  // step j-1's Argmax wrote (device-side feedback, no host round-trip), reads
  // position `pos_slots_[j]`, and writes its own token to `token_slots_[j]`. The
  // host stages one carry token and k positions, replays once, then reads the k
  // tokens in one D2H. The decode runtime captures one step per graph
  // (decode_chunk() == 1); the k > 1 machinery is reachable only through an
  // explicit enable_decode_chunking(k) call, which no default or autotune path
  // makes.
  uint32_t decode_chunk() const { return chunk_; }

  // Turn chunking on for a decode backend: allocate the k-position and
  // k-token rings. Only the decode runtime calls this — a prefill backend must
  // keep the single stageable position/token slots. Returns false when the
  // rings cannot be allocated (the caller keeps the single-step path).
  bool enable_decode_chunking(uint32_t k);

  // Which step of the chunk the next execute() belongs to. Set once before each
  // execute inside the capture (and the warm-up); at replay the recorded
  // pointers are already the per-step ones, so it is not consulted.
  bool set_step_index(uint32_t index);

  // --- multi-tier decode graphs --------------------------------------------
  //
  // The depth tier a step is being warmed/captured for (-1 = none). The decode
  // attention dispatch passes it through so each captured graph bakes in the
  // tier's launch geometry; at replay the tier is already in the graph and the
  // host only selects which program to launch. Set around the warm-up and the
  // capture of each tier by the decode runtime; never consulted at replay.
  void set_capture_tier(int tier) { capture_tier_ = tier; }
  int capture_tier() const { return capture_tier_; }

  // Stage a chunk's carry token and k positions onto the program's stream,
  // ordered before its next replay. `positions.size()` must be the chunk size.
  bool stage_chunk(hal::StepProgram& prog, float carry,
                   std::span<const uint64_t> positions);

  // Download the chunk's `count` tokens from the ring in one D2H.
  bool read_chunk_tokens(float* host, uint32_t count) const;

  // Block until all device work completes (cudaDeviceSynchronize-equivalent via
  // the device pool). Used to drain the warm-up step before capture so the
  // recorded kernels never race the warm kernels on their shared scratch.
  bool synchronize() const;

  // HAL command seam: pre-record one decode step by running `step_fn` (which
  // calls execute() for each task of the step) under CUDA Graph capture on a
  // private stream, and return a re-playable program. Returns nullptr when the
  // graph is disabled, capture fails, or the step body reports failure — the
  // caller falls back to per-step execute(). The CUDA stream / graph machinery
  // stays behind this method; the planner and executor never see it.
  std::unique_ptr<hal::StepProgram> record_step(
      const std::function<bool()> &step_fn) override;

  // Share another backend's KV cache and recurrent state (same session). The
  // prefill graph's FlashAttention nodes fill the cache that the decode graph's
  // Attention nodes then read, and a prefill segment's GdnScan nodes leave the
  // state the decode steps' scans continue from, so the two backends must
  // reference the same cache and the same StateSetDev. Both backends stay bound
  // to their own Graph (for node lookup); only the device cache and state are
  // shared. The last owner frees the device buffers.
  void share_caches(const SonicCudaBackend& other);

  // Adopt a persistent session's device cache and state (prefix reuse):
  // replaces this backend's freshly-allocated constructor cache and state with
  // the session's shared ones, so a later prefill fills the same buffers the
  // next request reads.
  void share_caches(const KvCacheSession& session);

  // Publish this backend's device cache and state into a session (first
  // prefix-cache prefill): the session takes shared ownership so they survive
  // this backend's destruction. No-op-safe when the session already owns them.
  void publish_cache(KvCacheSession& session) const;

  // Allocate a standalone cache set for `spec` at decode length `n_ctx`, with
  // the same geometry and freeing deleter as the backend's own cache. A session
  // that owns one of these has a cache independent of every other session on
  // the same runtime (the speculative test compares two decodes from identical
  // starting states). Null on allocation failure.
  //
  // `capacity` (Part 2b) is how many token slots each global (non-sliding)
  // layer is given; 0 means n_ctx. It bounds memory only: every launch argument
  // and capture stays keyed on `n_ctx`, so a set allocated at a smaller
  // capacity produces bit-identical numbers (slot j is j in both; attention
  // never reads past the position it computed). The caller must grow the set
  // before any position reaches `capacity`.
  static std::shared_ptr<std::vector<KvCacheDev>>
  allocate_cache_set(const KvCacheSpec& spec, uint64_t n_ctx,
                     uint64_t capacity = 0,
                     const KvGcConfig* gc_override = nullptr);

  // The identity of the KV cache vector this backend currently shares. A
  // recorded step (record_step) bakes the cache's device pointers into the
  // captured graph, so a capture may be replayed only while the cache this
  // backend shares is the one it was recorded against; this value is how a
  // caller states that. The shared_ptr keeps the captured-against cache alive
  // for as long as the holder keeps it, so comparing the raw pointer cannot
  // alias a different, later vector.
  std::shared_ptr<void> cache_identity() const { return caches_; }

  // The cache set this backend currently shares. A prefill segment backend is
  // constructed with this set directly (see the bind-existing constructor)
  // rather than allocating and replacing its own.
  const std::shared_ptr<std::vector<KvCacheDev>>& caches() const noexcept {
    return caches_;
  }
  bool has_caches() const noexcept { return bool(caches_); }

  // The recurrent state set this backend updates, the device twin of
  // SonicBackend::states.
  const std::shared_ptr<StateSetDev>& states() const noexcept {
    return states_;
  }

  // The MTP tower's device hidden buffers (null for a model without one).
  const std::shared_ptr<MtpHiddenDev>& mtp_hidden() const noexcept {
    return mtp_hidden_;
  }

  // The identity of the cache set this backend is bound to (see
  // KvCacheSession::cache_id). Runtime registries and capture checks compare
  // this value, never the caches pointer.
  uint64_t cache_id() const noexcept { return cache_id_; }

  // Every device resource a recorded step baked in beyond the graph's own
  // command stream, snapshotted by record_step() on a successful capture. The
  // runtime compares it before each replay: a mismatch (another session's KV,
  // a staging buffer that was reallocated, or scratch that could have moved
  // without capture retention) forbids the replay and the caller falls back to
  // the uncaptured executor. The KV cache id alone is not sufficient: the
  // capture also embeds token/position/ring/carry/mask/sample buffers.
  struct CaptureResources {
    bool valid = false;
    uint64_t cache_id = 0;
    uint64_t token = 0;
    uint64_t pos = 0;
    uint64_t kv_pos = 0;
    uint64_t tokens = 0;
    uint64_t pos_ring = 0;
    uint64_t token_ring = 0;
    uint64_t carry = 0;
    uint64_t mask = 0;
    uint64_t sample_params = 0;
    uint64_t sample_window = 0;
    uint64_t sample_cands = 0;
    uint64_t steer = 0;        // 0 when no vector was staged at capture time
    uint64_t steer_n = 0;
    uint64_t mtp_pending = 0;  // 0 when the model has no MTP tower
    uint64_t mtp_hin = 0;
    uint64_t mtp_hcap = 0;
    uint64_t scratch_epoch = 0;
    // Recurrent state buffers baked into the step (0 when the recipe has no
    // recurrent state), and the resident routed-expert pool handles: 0 when
    // the capture did not use the fixed-launch resident MoE path.
    uint64_t states_signature = 0;
    uint64_t resident_lut = 0;
    uint64_t resident_gate = 0;
    uint64_t resident_up = 0;
    uint64_t resident_down = 0;
  };
  const CaptureResources& capture_resources() const noexcept {
    return capture_res_;
  }

  // True when a replay of the recorded step against `expected_cache_id` is
  // safe: the capture resource snapshot is valid, the backend is still bound to
  // exactly that cache set, every persistent buffer still has the handle the
  // capture recorded, and the process-global kernel scratch either did not
  // change or is retained (scratch retention keeps the baked pointers valid).
  bool capture_resources_ok(uint64_t expected_cache_id) const noexcept;

  // A replayed captured step advances the recurrent state's committed device
  // buffers without running the host commit() node; advance the host position
  // twin by the replayed rows. No-op for a recipe with no state set.
  void advance_replayed_state(uint64_t rows) noexcept {
    if (states_ && states_->size() != 0) states_->advance_replayed_rows(rows);
  }
  // True when the host state positions stand at `pos` (always true without a
  // state set). A captured recurrent step checks it before replay.
  bool state_position_ok(uint64_t pos) const noexcept {
    return !states_ || states_->size() == 0 || states_->pos() == pos;
  }

  // Test seam (B4): copy one KV layer's K or V row for absolute position `pos`
  // into `out` (n_heads_kv * head_dim floats). The row's slot is `pos %
  // n_slots`, exactly what the kernels address. Used only by the speculative
  // rollback test, which compares a verify step's valid KV region bit-for-bit
  // against plain decode; production code never reads a cache back to the host.
  static bool read_cache_row(const KvCacheDev& cache, bool is_k, uint64_t pos,
                             std::span<float> out);

  // Warm-up seam: while set, execute() runs every kernel of the plan except the
  // KV cache stores. A runtime's warm-up run exists to allocate pooled buffers
  // and load the kernels its capture records; on a session cache that already
  // holds history, the row it would append lands on a live prompt row (a
  // sliding-window ring maps a tail position onto an in-window slot), so the
  // warm-up must not write. The capture is recorded with the flag cleared, so
  // the replayed graph stores normally. Warm-up only; never held across a
  // replay or a capture.
  void set_kv_write_suppressed(bool on) noexcept { kv_write_suppressed_ = on; }
  bool kv_write_suppressed() const noexcept { return kv_write_suppressed_; }

  // Verify rollback seam: while set, execute() runs a GdnScan node as a
  // tentative scan — scratch and journal, committed state untouched — instead
  // of a commit. The caller resolves the batch afterwards with
  // StateSetDev::accept(keep) or discard(). Only a verify graph sets it; a
  // decode step always commits.
  void set_recurrent_tentative(bool on) noexcept {
    recurrent_tentative_ = on;
  }
  bool recurrent_tentative() const noexcept { return recurrent_tentative_; }

private:
  const model::Gemma4Model* model_ = nullptr;  // compute model (weights/config), bound via bind_model()
  KvCacheSpec spec_;                           // KV-cache geometry (owned copy)
  const Graph& graph_;
  // index == KV layer (0 .. n_layer_kv-1). Shared across the decode backend and
  // a prefill backend bound to a different graph (see share_caches).
  std::shared_ptr<std::vector<KvCacheDev>> caches_;
  // One device state per recurrent block of the model, indexed the way a
  // GdnScan node's `state` attribute numbers them; null until bind_model(), and
  // shared with the session's other backends alongside caches_.
  std::shared_ptr<StateSetDev> states_;
  // The MTP tower's hidden buffers, allocated with the state set and shared
  // with the session alongside it; null for a model without an MTP tower.
  std::shared_ptr<MtpHiddenDev> mtp_hidden_;
  uint64_t cache_id_ = 0;           // identity of caches_ (KvCacheSession::cache_id)
  CaptureResources capture_res_;    // set by record_step() on a successful capture
  hal::Buffer token_buf_;           // persistent device buffer: current token id (float)
  hal::Buffer pos_buf_;             // persistent device buffer: current position (uint64_t)
  hal::Buffer kv_pos_buf_;          // gkvgc: physical KV position (uint64_t); null when off
  std::shared_ptr<KvGcState> kv_gc_;  // gkvgc runtime state; null in strict mode
  hal::Buffer tokens_buf_;          // persistent device buffer: prefill chunk token ids ([chunk] uint64)
  hal::Buffer steer_buf_;           // style steering: the session's [width] vector
  uint64_t steer_n_ = 0;            // its width (0: no vector staged)
  hal::Buffer pos_ring_;            // chunk mode: k positions ([k] uint64_t)
  hal::Buffer token_ring_;          // chunk mode: k emitted tokens ([k] float)
  hal::Buffer carry_buf_;           // chunk mode: the token the chunk's first step reads
  hal::Buffer argmax_mask_;         // allowed-token bitmap for the Argmax node
  size_t argmax_mask_bytes_ = 0;    // its size (ceil(vocab / 8)), 0 = never initialized
  bool argmax_mask_dirty_ = false;  // a constrained mask has been uploaded and not cleared

  // Row-gathered lm head: the allowed vocabulary rows ([cap] int32) and the
  // live entry count, both device-resident and read by the captured step.
  hal::Buffer grammar_ids_;         // int32[kGrammarGatherCap]
  hal::Buffer grammar_count_;       // int32: live entry count

  // Sampled decode (r7): the persistent device buffers the captured
  // SampleSelect node reads. They are allocated by sample_select_init() before
  // capture and filled per step by stage_sample()/upload_sample().
  hal::Buffer sample_params_;       // nn::cuda::SampleSelectParams (scalars)
  hal::Buffer sample_window_;       // int32[kSampleSelectMaxWindow] penalty window
  hal::Buffer sample_cands_;        // kSampleCandidates Candidates, then the int count
  std::vector<uint8_t> sample_params_stage_;  // host staging for sample_params_
  std::vector<int32_t> sample_window_stage_;  // host staging for sample_window_
  nn::Candidate* sample_host_ = nullptr;      // pinned candidate readback
  int sample_vocab_ = 0;            // the width the candidate buffers were sized for
  uint32_t chunk_ = 1;              // decode steps captured per graph
  uint32_t step_index_ = 0;         // which step the next execute() is
  int capture_tier_ = -1;           // depth tier being warmed/captured (-1 off)
  uint64_t n_ctx_ = 0;              // decode length (global layers' key window)
  uint64_t segment_extent_ = 0;     // bound prefill segment length (0: static)
  std::unique_ptr<NodeDump> dump_;  // null unless the debug dump is on
  bool kv_write_suppressed_ = false;  // warm-up: skip KV stores (see setter)
  bool recurrent_tentative_ = false;  // verify: GdnScan runs tentative (see setter)

  // The routed experts' per-layer views (3 x experts QuantizedTensor views and
  // the roles they bind), built once per layer and reused by every
  // MoeExperts node of that layer instead of once per node.
  struct MoeLayerViews {
    int64_t slot_up = -1;
    int64_t slot_down = -1;
    std::vector<quant::QuantizedTensor> gates;
    std::vector<quant::QuantizedTensor> ups;
    std::vector<quant::QuantizedTensor> downs;
    nn::MoeExpertWeights weights{};
  };
  std::map<uint32_t, MoeLayerViews> moe_views_;

  // Round 17 D: predicted-expert prefetch (SONICBOOM_MOE_PREFETCH). At a
  // block's output residual the next block's router runs on the device over the
  // normalized residual; the ids come back and the pool starts uploading the
  // absent ones under the block's remaining nodes. A decode residual is one row
  // and predicts that row's top-k; a prefill residual is the whole chunk and
  // predicts every expert the chunk's rows select (the union, hottest first).
  // pred_norm_/pred_ids_/pred_w_ are the device scratch the prediction uses,
  // grown to the widest [rows, *] seen and allocated once. A prediction failure
  // disables the feature for the rest of the run.
  bool moe_prefetch_ = false;
  uint32_t moe_prefetch_k_ = 8;
  uint32_t pred_rows_ = 0;  // rows the scratch holds
  uint32_t pred_k_ = 0;     // top-k the scratch holds
  hal::Buffer pred_norm_;   // [pred_rows_, embedding_length] floats
  hal::Buffer pred_ids_;    // [pred_rows_, pred_k_] int64
  hal::Buffer pred_w_;      // [pred_rows_, pred_k_] floats (route's weights)
  std::vector<int64_t> pred_host_;
  // Predict block L+1's experts from block L's residual `x` (the first output
  // of the residual node) and start uploading them. Advisory: a block that is
  // dense, or a name that is not a block residual, makes it a no-op.
  void prefetch_after_residual(std::string_view name, uint64_t x, uint64_t bytes);

  // Round 17 E: host-computed pool misses (SONICBOOM_MOE_CPU_MISSES). With the
  // setting on, a decode node's miss that finds no empty pool slot is not
  // uploaded and the host computes it. The projections are the CUDA q8_1 gemv's
  // arithmetic reproduced exactly (nn::moe_gate_up_decode_cpu and
  // nn::moe_down_decode_cpu); the activation between them runs the device
  // kernel on the uploaded gate/up, because the host cannot reproduce the
  // device expf bit for bit. The entry's result fills its slice of the node's
  // per-entry buffer, so it joins the device weighted sum at its own ascending-j
  // position: the entry is bit-identical to a device slot's.
  bool moe_cpu_misses_ = false;
  std::vector<float> cpu_x_;    // host copy of the node's one-row activation
  std::vector<float> cpu_gate_;  // host gate projections, [host entries, ff]
  std::vector<float> cpu_up_;    // host up projections, [host entries, ff]
  std::vector<float> cpu_hidden_;  // device act kernel's output, same layout
  std::vector<float> cpu_y_;       // host down projections, [host entries, dim]
  hal::Buffer cpu_gate_dev_;       // the three buffers above, on the device
  hal::Buffer cpu_up_dev_;
  hal::Buffer cpu_hidden_dev_;
  uint64_t cpu_entry_cap_ = 0;     // floats each device buffer holds

  // SONICBOOM_EXPERT_CPU=off|all|auto (default off): which experts of a decode
  // node compute on the host. "all" labels every selected expert of the node,
  // "auto" follows the placement solver's labels (none until the solver
  // assigns them), "off" leaves every expert to the pool. The mask is a
  // placement hint: a host entry's value is the device entry's bit for bit.
  // Graph capture keeps every expert on the device (the host path is not
  // capturable).
  int moe_expert_cpu_ = 0;
  std::vector<uint8_t> expert_cpu_mask(std::span<const int64_t> ids) const;

  // Round 20 2c: the movement an expert_fetch node did for the moe_experts node
  // that consumes its token — the route ids (so the experts node does not read
  // them a second time) and the pool state that decides the host misses. The
  // values belong to the next experts node of `moe_fetch_layer_`; the node
  // consumes and clears them, and a graph without a fetch (a hand-built one)
  // falls back to selecting in the experts node.
  std::vector<int64_t> moe_fetch_ids_;
  int64_t moe_fetch_layer_ = -1;
  uint64_t moe_fetch_rows_ = 0;  // ids entries the fetch selected
  bool moe_fetch_ready_ = false;

  // Round 33 2b-2: host cache of a route ids tensor's values, keyed by the
  // ids output TensorId, device handle, layer and element count. A hit lets
  // ExpertFetch (or the MoeExperts fallback without a fetch) use the host ids
  // already read once instead of paying device::download's sync again. The
  // cache is populated only after a download; it is invalidated whenever the
  // producing MoeRoute executes again, on any key/handle mismatch, and while a
  // CUDA Graph capture is in progress (capture always falls back to the
  // download path). SONICBOOM_MOE_ROUTE_HOST_CACHE=0 disables it for A/B.
  struct MoeRouteHostCache {
    bool valid = false;
    uint32_t tensor_id = 0;
    uint64_t handle = 0;
    int64_t layer = -1;
    uint64_t elements = 0;
    std::vector<int64_t> ids;
  };
  MoeRouteHostCache moe_route_cache_;
  bool moe_route_host_cache_ = true;
  bool moe_route_cache_lookup(uint32_t tensor_id, uint64_t handle,
                              int64_t layer, uint64_t elements,
                              const int64_t *&ids);
  void moe_route_cache_store(uint32_t tensor_id, uint64_t handle,
                             int64_t layer, uint64_t elements,
                             const std::vector<int64_t> &ids);
  void moe_route_cache_invalidate(uint32_t tensor_id, uint64_t handle);

  // The device address of the position / token a kernel reads or writes for the
  // current step: the single-step slots outside chunk mode, the step's own ring
  // slot inside it.
  uint64_t pos_slot() const;
  uint64_t kv_pos_slot() const;
  bool ensure_kv_gc_workspaces();
  void kv_gc_record_q(uint32_t cache_layer, const float* q_dev, uint64_t rows,
                      uint32_t n_heads_q, uint32_t head_dim) noexcept;
  uint64_t token_in_slot() const;
  uint64_t token_out_slot() const;

  void ensure_caches(uint64_t n_ctx);
  // Allocate the recurrent state set from the bound model's config (one state
  // per recurrent block); a model with no recurrent block gets an empty set.
  void ensure_states();
  void init_staging();
};

} // namespace sonicboom::planner
