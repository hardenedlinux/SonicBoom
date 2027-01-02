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

// Generic KV-cache session (C.4 prefix reuse): a persistent, model-agnostic
// handle to the device-resident KV cache plus the host-side token history used
// to match a shared prompt prefix on the next request. It knows nothing about
// any model's layer structure — the backend that allocates the cache sizes each
// layer's slots from its own model config, and prefix matching is a pure token
// comparison, so it works for any KV-cache model, not just Gemma 4.

#include <sonicboom/hal/buffer.h>
#include <sonicboom/planner/kv_gc.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sonicboom::planner {

// A process-unique identity for one device cache set. Runtime registries use it
// (instead of the caches pointer) so the address of a released set can never
// alias the key of a later one: ids are monotonic and never reused. 0 means
// "no set".
inline uint64_t next_kv_cache_id() {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

// Element type of the KV cache. Both numerics profiles store f16 (exact for
// the fp16-rounded values), or q8 once the quantization arm is enabled; f32 is
// the wide form SONICBOOM_KV=f32 selects. q8 is not a drop-in narrower dtype:
// a row is `head_dim` int8 values followed by one f32 scale (symmetric, per
// (slot, KV head), scale = max|x| / 127), so the row stride is head_dim + 4
// bytes and every reader dequantizes on load.
enum class KvDtype { F32, F16, Q8 };

// Bytes of one q8 KV row: head_dim int8 values then the f32 scale. head_dim is
// a multiple of 32, so the scale lands 4-byte aligned.
constexpr uint64_t kv_q8_row_bytes(uint64_t head_dim) noexcept {
  return head_dim + 4;
}

// Bytes of one (slot, KV head) row in `dtype`.
constexpr uint64_t kv_row_bytes(KvDtype dtype, uint64_t head_dim) noexcept {
  switch (dtype) {
    case KvDtype::F32: return head_dim * sizeof(float);
    case KvDtype::F16: return head_dim * sizeof(uint16_t);
    case KvDtype::Q8: return kv_q8_row_bytes(head_dim);
  }
  return head_dim * sizeof(float);
}

// One KV layer's persistent device-resident cache (moved here from
// SonicCudaBackend so a session can own it). K is RoPE'd + per-head-normed then
// fp16-rounded; V per-head-normed then fp16-rounded. Flat
// [n_slots, n_heads_kv, row]; slot for absolute position j is `j % n_slots`.
// Element type: f16 under both numerics profiles, or q8 when that arm is
// selected (f32 is the SONICBOOM_KV override). Reading an f16 row and widening
// is exact, since the values were fp16-rounded before either storage existed;
// q8 re-quantizes those same
// fp16-rounded values (see KvDtype).
struct KvCacheDev {
  hal::Buffer k_buf;
  hal::Buffer v_buf;
  uint64_t bytes = 0;  // per-buffer byte size (k and v equal)
  uint64_t n_slots = 0;
  uint64_t n_heads_kv = 0;
  uint64_t head_dim = 0;
  KvDtype dtype = KvDtype::F32;  // element type of k_buf/v_buf

  bool f16() const noexcept { return dtype == KvDtype::F16; }
  bool q8() const noexcept { return dtype == KvDtype::Q8; }
};

// Static KV-cache geometry the CUDA backend needs to allocate and index the
// per-layer device cache (Section C de-Gemma decoupling). The model layer builds
// this from its own model facts (see model::kv_cache_spec); the backend consumes
// only this spec, so cache allocation/indexing is model-agnostic and no longer
// reads Gemma4Config directly. Small enough to store by value in the backend.
struct KvCacheSpec {
  // One KV-cache layer's geometry (n_heads_kv / head_dim / ring window).
  struct Layer {
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint64_t window = 0;  // 0 = global (full n_ctx), else fixed ring size
  };

  uint32_t n_layers = 0;      // number of distinct KV-cache layers (n_layer_kv)
  std::vector<Layer> layers;  // indexed by KV-cache layer (0 .. n_layers-1)

  // The KV-cache layer each transformer layer reads is carried as a per-node
  // `kv_source_layer` attribute on the Attention/FlashAttention node (identity
  // for a KV layer, the donor's index for a shared-KV layer); the backend
  // reads it straight from the node, so the spec stays model-agnostic.

  // Max prefill segment. The model layer sets this to the sliding-window ring
  // size where the model has one (a segment must be a wrap-free run inside the
  // ring) and to a fixed default segment otherwise; the CUDA backend sizes its
  // prefill token buffer from it and rejects a larger segment. Never 0.
  uint64_t chunk = 0;
};

// Persistent KV-cache session for prefix reuse. `caches` owns the per-layer
// device buffers (shared across the prefill/decode backends through the
// shared_ptr); `filled_tokens` records the token id at each prefilled position
// 0 .. filled_tokens.size()-1, so the next request can match a shared prefix.
// Empty by default (null caches, no history); the first prefill through it
// allocates the cache and records the tokens.
struct KvCacheSession {
  std::shared_ptr<std::vector<KvCacheDev>> caches;
  // Identity of `caches` (see next_kv_cache_id). Set when the set is allocated
  // or published; 0 when the session holds no set or was given one whose id is
  // unknown. Registries and capture checks compare this, never the pointer.
  uint64_t cache_id = 0;
  std::vector<uint64_t> filled_tokens;  // token at each prefilled position
  uint64_t n_ctx = 0;
  // The device prefill segment this session was sized for, chosen by the
  // memory-budget planner when the set was allocated (0 = the configuration's
  // default policy) and kept for the session's lifetime. It is the grid the
  // segment boundaries and the state checkpoints are laid on: arithmetic is
  // segmentation-relative at the bit level (a batched matmul's rows depend on
  // the batch width), so a later request reuses a prefix exactly only at a
  // checkpoint this grid laid. Token streams do not move with it.
  uint64_t prefill_chunk = 0;
  // Positions the global (non-windowed) layers can address. n_ctx, or less
  // when the set was allocated in 256-token pages (storage pruning) and grows
  // at a request boundary; 0 when the session holds no set. Bounds memory
  // only: the launches and capture keys stay on n_ctx, and with capacity never
  // exceeded every position lands in the same slot a full set would use, so
  // the arithmetic is bit-identical to a full-size set.
  uint64_t capacity = 0;
  // Physical KV length under gkvgc: the number of densely packed live rows
  // after the latest compaction (0 when gkvgc is off). Logical positions stay
  // monotonic on the host (`logical_pos`); `kv_len` is what the attention and
  // append kernels address. Published by the decode runtime when a call ends.
  uint64_t kv_len = 0;
  KvGcStats kv_gc_stats{};
  // Explicit per-session gkvgc override (set through the C ABI / CLI, not the
  // environment). When `kv_gc_cfg_explicit` is true the session's config wins
  // over SONICBOOM_KV_GC* everywhere (backend init, prefill chunking, spec
  // gating); strict mode (default, disabled) is both the field default and the
  // empty environment, so a session that never overrides stays bit-identical
  // to the env-driven path.
  KvGcConfig kv_gc_cfg{};
  bool kv_gc_cfg_explicit = false;
  // Opaque, backend-owned gkvgc runtime state (shared across the backends of
  // one request so the physical kv_pos and observation rings survive the
  // prefill -> decode handoff). Null in strict mode.
  std::shared_ptr<void> kv_gc_state;
  // Speculative-policy evidence (the bounded proposal/accept window) measured
  // on this session. Owned opaquely so this model-agnostic header carries no
  // policy type; the speculative loop treats the session as the unit, so one
  // session's accept evidence never steers another's choices and the bootstrap
  // is paid once per session instead of once per call.
  std::shared_ptr<void> spec_evidence;

  // The session's recurrent-block state (one device state per recurrent block),
  // owned opaquely so this model-agnostic header carries no state type: the
  // device backend publishes its StateSetDev here and adopts it back, the same
  // way it shares `caches`. Null for a model with no recurrent block.
  std::shared_ptr<void> states;

  // The MTP tower's hidden buffers (pending/hin/hcap), owned opaquely like
  // `states`: the device backend publishes its MtpHiddenDev here and adopts it
  // back. Null for a model without an MTP tower.
  std::shared_ptr<void> mtp_hidden;

  // Host checkpoints of that state, one per prefill segment boundary
  // (position -> copy of the state set), owned opaquely for the same reason.
  // The prefill path creates and fills it; a rollback restores the highest
  // checkpoint the new prompt can still reuse. Null until the first stateful
  // prefill through this session, and always null for a model with no
  // recurrent block.
  std::shared_ptr<void> state_checkpoints;

  // Style steering: the block whose output receives `style_vector`, the
  // [embedding_width] vector itself, and a digest of (layer, vector) that keys
  // the runtimes built for it. Model-layer state — the planner never reads
  // these — kept here because they belong to the session like the cache does,
  // and because a changed vector needs a differently shaped graph (the emitter
  // adds a Steer node for the block it names). `style_layer` -1 means no
  // steering, and `style_digest` is then 0.
  int32_t style_layer = -1;
  std::vector<float> style_vector;
  uint64_t style_digest = 0;

  // Digests (layer, vector) so a runtime key can compare steering without
  // hashing the vector again (FNV-1a 64 over the bytes). Not part of the model
  // contract; 0 is never produced for a real vector.
  static uint64_t style_digest_of(int32_t layer,
                                  std::span<const float> v) noexcept {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const unsigned char* p, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
      }
    };
    const uint32_t l = static_cast<uint32_t>(layer);
    mix(reinterpret_cast<const unsigned char*>(&l), sizeof(l));
    mix(reinterpret_cast<const unsigned char*>(v.data()),
        v.size() * sizeof(float));
    return h == 0 ? 1 : h;
  }

  // RAII release for the runtimes bound to this set (a
  // model::SessionRuntimeOwner). kv_session_allocate stores one when it gives
  // the set an identity, next to `caches` and declared after it, so the owner
  // is destroyed — releasing the runtimes and their cache references — before
  // the set itself is dropped. Opaque here: this header stays model-agnostic.
  std::shared_ptr<void> runtime_owner;

  // Longest prefix of `prompt` that matches the filled token history. 0 when
  // there is no history (or the first token already differs).
  uint64_t common_prefix_len(std::span<const uint64_t> prompt) const noexcept {
    const uint64_t n =
        std::min<uint64_t>(prompt.size(), filled_tokens.size());
    uint64_t i = 0;
    while (i < n && prompt[i] == filled_tokens[i]) ++i;
    return i;
  }
};

} // namespace sonicboom::planner
