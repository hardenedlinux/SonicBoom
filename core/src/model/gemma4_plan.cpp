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
static bool nvtx_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_NVTX");
    return e && *e && std::string_view(e) != "0";
  }();
  return on;
}
#endif


// Encode a scalar graph input as a little-endian 64-bit buffer (host x86-64).
sx::Bytes encode_i64(uint64_t v) {
  sx::Bytes b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}


// Encode the prompt token ids as a little-endian 64-bit-per-token buffer (the
// prefill graph's `tokens` Int64[n] input, decoded back by the batched
// Embedding node).
sx::Bytes encode_tokens(std::span<const uint64_t> tokens) {
  sx::Bytes b(tokens.size() * sizeof(uint64_t));
  std::memcpy(b.data(), tokens.data(), b.size());
  return b;
}


static sx::Attribute attr_i(const char* name, int64_t v) { return sx::Attribute{name, v}; }

static sx::Attribute attr_f(const char* name, double v) { return sx::Attribute{name, v}; }

static sx::Attribute attr_s(const char* name, std::string v) {
  return sx::Attribute{name, std::move(v)};
}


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



// ---------------------------------------------------------------------------
// Model-agnostic KV-cache geometry (Section C). Extracts the cache-relevant
// facts from the Gemma 4 config into a planner::KvCacheSpec, keeping the
// Gemma-specific per-layer mapping (layer_config / kv_donor_layer) inside the
// model layer. The CUDA backend then allocates and indexes its cache from the
// spec alone.
// ---------------------------------------------------------------------------
planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg) {
  return kv_cache_spec(cfg, 0);
}


planner::KvCacheSpec kv_cache_spec(const Gemma4Config& cfg, uint64_t chunk) {
  planner::KvCacheSpec spec;
  spec.n_layers = cfg.n_layer_kv();
  // Max prefill segment. A windowed model uses the ring size (so a segment never
  // wraps the ring); a window-less model has no ring constraint, so it takes
  // the session's planned chunk (round 31: the memory-budget planner's tier 3)
  // or the fixed default — the backend sizes its prefill token buffer from
  // this and rejects a segment larger than it.
  spec.chunk = chunk != 0 && cfg.sliding_window == 0 ? chunk : prefill_chunk_for(cfg);
  spec.layers.reserve(spec.n_layers);
  for (uint32_t l = 0; l < spec.n_layers; ++l) {
    const LayerConfig& lc = cfg.layer_config(l);
    planner::KvCacheSpec::Layer e;
    e.kv_heads = lc.n_heads_kv;
    e.head_dim = lc.head_dim;
    e.window = lc.sliding_window;
    spec.layers.push_back(e);
  }
  return spec;
}


// The CPU residual read (plan.h): one prefill pass over a throwaway cache whose
// graph stops at `layer`, so the graph's output is that layer's residual rows.
bool capture_residual_spine(const Gemma4Model& m,
                            std::span<const uint64_t> tokens, int64_t layer,
                            std::span<float> out) {
  if (m.weights.blocks.empty() || tokens.empty()) return false;
  if (layer < 0 || uint64_t(layer) >= m.weights.blocks.size()) {
    std::cerr << "[residual] layer " << layer << " outside the model ("
              << m.weights.blocks.size() << " blocks)\n";
    return false;
  }
  const uint64_t n = tokens.size();
  const uint64_t d = m.config.embedding_length;
  if (out.size() < n * d) {
    std::cerr << "[residual] output too small: " << out.size() << " < "
              << n * d << "\n";
    return false;
  }
  for (uint64_t t : tokens)
    if (t >= m.config.vocab_size) return false;
  std::lock_guard<std::recursive_mutex> exec_lock(execution_mutex());
  planner::Graph graph =
      build_gemma4_prefill_graph(m, n, /*symbolic=*/false, /*steer_layer=*/-1,
                                 /*stop_layer=*/layer);
  if (graph.nodes.empty()) return false;
  auto snap = planner::CpuResourceProvider::snapshot({.enumerate_cuda = false});
  if (!snap) return false;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) return false;
  planner::SonicBackend backend(m, graph, n);
  planner::RuntimeExecutor exec(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, &backend}});
  const std::vector<sx::Bytes> in{encode_tokens(tokens), encode_i64(0)};
  auto res = exec.execute(*plan, *snap, in);
  if (!res || res->outputs.empty()) return false;
  const sx::Bytes& hidden = res->outputs[0];
  if (hidden.size() < n * d * sizeof(float)) return false;
  std::memcpy(out.data(), hidden.data(), n * d * sizeof(float));
  return true;
}


// ---------------------------------------------------------------------------
// Spine decode loop.
// ---------------------------------------------------------------------------
uint64_t generate_spine(const Gemma4Model& m, uint64_t start_token,
                        uint64_t start_pos, std::span<int64_t> tokens,
                        uint64_t n_ctx, std::span<const uint8_t> sample_mask,
                        const nn::SamplingParams* sampling) {
  if (m.weights.blocks.empty() || start_token >= m.config.vocab_size) return 0;
  if (n_ctx == 0) n_ctx = start_pos + tokens.size();
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[spine] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }

  planner::Graph graph = build_gemma4_graph(m, /*greedy=*/false);

  // CPU-only spine: enumerate_cuda = false keeps the snapshot host-only so the
  // planner places every Sonic node on the CPU and the transfer scheduler emits
  // no H2D/D2H tasks. The SonicBackend then reads/writes host bytes directly.
  auto snap = planner::CpuResourceProvider::snapshot({.enumerate_cuda = false});
  if (!snap) return 0;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) {
    std::cerr << "[generate_spine] plan failed: " << plan.error().message << "\n";
    return 0;
  }

  planner::SonicBackend backend(m, graph, n_ctx);
  planner::RuntimeExecutor exec(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, &backend}});

  const uint64_t vocab = m.config.vocab_size;
  const bool do_sample = sampling && sampling->temperature > 0.0f;
  // Sampling history (prompt + produced) for the repetition penalties. The
  // seed token is the single-token prompt.
  std::vector<int64_t> history;
  if (do_sample) history.push_back(int64_t(start_token));
  uint64_t token = start_token;
  uint64_t pos = start_pos;
  uint64_t step = 0;
  for (; step < tokens.size(); ++step) {
    std::vector<sx::Bytes> in;
    in.push_back(encode_i64(token));
    in.push_back(encode_i64(pos));

    auto res = exec.execute(*plan, *snap, in);
    if (!res || res->outputs.empty()) {
      if (!res)
        std::cerr << "[spine] step " << step << " execute failed: "
                  << res.error().message << "\n";
      else
        std::cerr << "[spine] step " << step << " no outputs\n";
      break;
    }
    const sx::Bytes& logits = res->outputs[0];
    if (logits.size() < vocab * sizeof(float)) {
      std::cerr << "[spine] step " << step << " logits too small: " << logits.size()
                << " < " << vocab * sizeof(float) << "\n";
      break;
    }
    std::span<const float> lf(reinterpret_cast<const float*>(logits.data()), vocab);

    const int64_t next =
        do_sample
            ? nn::sample_token(lf, *sampling, pos + 1, history, sample_mask)
            : (masked ? nn::argmax_masked(lf, sample_mask) : nn::argmax(lf));
    if (next < 0) break;
    tokens[step] = next;
    token = static_cast<uint64_t>(next);
    if (do_sample) history.push_back(next);
    ++pos;
    // A mask constrains the next position only: the caller accepts this token
    // and recomputes the mask before the next call.
    if (masked) { ++step; break; }
  }
  return step;
}


// ---------------------------------------------------------------------------
// Prefill + decode (CPU spine).
// ---------------------------------------------------------------------------
uint64_t generate_prefill_spine(const Gemma4Model& m,
                                std::span<const uint64_t> prompt,
                                uint64_t start_pos, std::span<int64_t> tokens,
                                uint64_t n_ctx, bool use_prefill,
                                std::span<const uint8_t> sample_mask,
                                const nn::SamplingParams* sampling) {
  if (m.weights.blocks.empty() || prompt.empty() || tokens.empty()) return 0;
  if (n_ctx == 0) n_ctx = start_pos + prompt.size() + tokens.size();
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[prefill-spine] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }

  planner::Graph graph = build_gemma4_graph(m, /*greedy=*/false);
  auto snap = planner::CpuResourceProvider::snapshot({.enumerate_cuda = false});
  if (!snap) return 0;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) return 0;

  planner::SonicBackend backend(m, graph, n_ctx);
  planner::RuntimeExecutor exec(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, &backend}});

  const uint64_t vocab = m.config.vocab_size;
  const uint32_t d = m.config.embedding_length;
  std::vector<float> logits(vocab);

  const bool do_sample = sampling && sampling->temperature > 0.0f;
  // Sampling history: the prompt, then each produced token, in order.
  std::vector<int64_t> history;
  if (do_sample) history.assign(prompt.begin(), prompt.end());

  uint64_t token = 0;
  uint64_t pos = start_pos;
  uint64_t step = 0;

  if (use_prefill) {
    // One batched graph pass over the prompt through the spine, then sample
    // tokens[0] from the final hidden column's lm-head logits (the same lm_head
    // arithmetic the per-token spine's tail reproduces).
    const uint64_t n = prompt.size();
    // The prompt must land in a straight, wrap-free run of each KV cache (SWA
    // ring n_slots == sliding_window, global n_slots == n_ctx).
    for (uint32_t l = 0; l < m.config.n_layer_kv(); ++l) {
      const LayerConfig& lc = m.config.layer_config(l);
      const uint64_t n_slots = (lc.sliding_window > 0) ? lc.sliding_window : n_ctx;
      if (n_slots == 0 || (start_pos % n_slots) + n > n_slots) return 0;
    }

    planner::Graph pgraph = build_gemma4_prefill_graph(m, n);
    auto pplan = planner::plan_execution(pgraph, *snap, cost);
    if (!pplan) { std::cerr << "[prefill-spine] plan failed: " << pplan.error().message << "\n"; return 0; }

    // The prefill backend is bound to the prefill graph (for node lookup) but
    // shares the decode backend's KV cache: FlashAttention fills it, and the
    // decode loop below reads it.
    planner::SonicBackend prefill_backend(m, pgraph, n_ctx);
    prefill_backend.share_caches(backend);
    planner::RuntimeExecutor prefill_exec(
        std::map<planner::BackendTag, planner::Backend*>{
            {planner::BackendTag::Sonic, &prefill_backend}});

    std::vector<sx::Bytes> in;
    in.push_back(encode_tokens(prompt));
    in.push_back(encode_i64(start_pos));
    auto res = prefill_exec.execute(*pplan, *snap, in);
    if (!res) { std::cerr << "[prefill-spine] execute failed: " << res.error().message << "\n"; return 0; }
    if (res->outputs.empty()) { std::cerr << "[prefill-spine] no outputs\n"; return 0; }
    const sx::Bytes& hidden_b = res->outputs[0];
    if (hidden_b.size() < uint64_t(d) * n * sizeof(float)) { std::cerr << "[prefill-spine] hidden too small: " << hidden_b.size() << " < " << uint64_t(d)*n*sizeof(float) << "\n"; return 0; }
    std::span<const float> hf(reinterpret_cast<const float*>(hidden_b.data()),
                              uint64_t(d) * n);
    std::vector<float> hidden(d);
    for (uint32_t k = 0; k < d; ++k) hidden[k] = hf[(n - 1) * d + k];
    if (!lm_head(m, hidden, logits, quant::MatmulBackend::CpuQ8K)) return 0;
  } else {
    // Reference: feed the prompt one token at a time through the per-token
    // spine, keeping only the final logits.
    for (uint64_t p : prompt) {
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(p));
      in.push_back(encode_i64(pos));
      auto res = exec.execute(*plan, *snap, in);
      if (!res || res->outputs.empty()) return 0;
      const sx::Bytes& lo = res->outputs[0];
      if (lo.size() < vocab * sizeof(float)) return 0;
      std::memcpy(logits.data(), lo.data(), vocab * sizeof(float));
      ++pos;
    }
  }

  const uint64_t first_pos = start_pos + prompt.size();
  int64_t first;
  if (do_sample) {
    // The CPU lm-head emits raw logits; the model's distribution is the
    // softcapped one (the same distribution the CUDA non-greedy graph emits).
    const float cap = m.config.final_logit_softcapping;
    std::vector<float> capped;
    std::span<const float> z(logits);
    if (cap > 0.0f) {
      capped.resize(vocab);
      if (nn::softcap(logits, cap, capped)) z = capped;
    }
    first = nn::sample_token(z, *sampling, first_pos, history, sample_mask);
  } else {
    first = masked ? nn::argmax_masked(logits, sample_mask) : nn::argmax(logits);
  }
  if (first < 0) return 0;
  tokens[0] = first;
  token = static_cast<uint64_t>(first);
  if (do_sample) history.push_back(first);
  pos = first_pos;
  // A mask constrains this one position (see plan.h): one token per call.
  if (masked) return 1;

  // Decode the remaining tokens with the same planner/backend/cache.
  for (step = 1; step < tokens.size(); ++step) {
    std::vector<sx::Bytes> in;
    in.push_back(encode_i64(token));
    in.push_back(encode_i64(pos));
    auto res = exec.execute(*plan, *snap, in);
    if (!res || res->outputs.empty()) {
      if (!res)
        std::cerr << "[prefill-spine] step " << step << " execute failed: "
                  << res.error().message << "\n";
      else
        std::cerr << "[prefill-spine] step " << step << " no outputs\n";
      break;
    }
    const sx::Bytes& lo = res->outputs[0];
    if (lo.size() < vocab * sizeof(float)) break;
    std::span<const float> lf(reinterpret_cast<const float*>(lo.data()), vocab);
    int64_t next;
    if (do_sample) {
      const float cap = m.config.final_logit_softcapping;
      std::vector<float> capped;
      std::span<const float> z = lf;
      if (cap > 0.0f) {
        capped.resize(vocab);
        if (nn::softcap(lf, cap, capped)) z = capped;
      }
      next = nn::sample_token(z, *sampling, pos, history, sample_mask);
    } else {
      next = nn::argmax(lf);
    }
    if (next < 0) break;
    tokens[step] = next;
    token = static_cast<uint64_t>(next);
    if (do_sample) history.push_back(next);
    ++pos;
  }
  return step;
}


// ---------------------------------------------------------------------------
// CUDA spine decode loop. Same token-stream contract as generate_spine, but the
// plan is built against a CUDA-aware snapshot so every Sonic node with a *_dev
// kernel is placed on the GPU (device-local) and only Softcap stays on the CPU
// (it has no *_dev kernel; the greedy graph never emits it). Embedding and
// Argmax also run on the device (Phase 3.2), so the per-token transfers drop to
// a single 4-byte D2H of the winning token index — no embedding H2D uploads and
// no full-logits download. The transfer scheduler inserts H2D/D2H tasks at the
// remaining host/device boundary; the executor registers the CUDA backend as the
// default for Sonic and overrides host-memory-space compute tasks back to the
// CPU SonicBackend. Greedy argmax is identical to generate_spine.
// ---------------------------------------------------------------------------

// The session execution lock (plan.h): the C ABI holds it around a whole
// session mutation, so the spine call and the caller's own session-state update
// are one unit against every other operation. Defined outside the CUDA-only
// spine section below because every build links it through the C ABI.
std::recursive_mutex g_exec_mutex;


std::recursive_mutex& execution_mutex() { return g_exec_mutex; }


// Which continuation rule a stateful session follows (see plan.h): live
// continues the whole recorded session from its live state, replay follows the
// checkpoint rule. Set by the environment or by the C API load option; either
// selecting replay makes the policy replay. The environment is read per call so
// a test can switch between the two in one process. Defined outside the
// CUDA-only section below because the C ABI calls the setter in every build.
std::atomic<bool> g_repro_continue_replay{false};


bool repro_continue_replay() {
  if (g_repro_continue_replay.load(std::memory_order_relaxed)) return true;
  const char* e = std::getenv("SONICBOOM_REPRO_CONTINUE");
  return e != nullptr && std::string_view(e) == "replay";
}


void set_repro_continue_replay(bool on) {
  if (on) g_repro_continue_replay.store(true, std::memory_order_relaxed);
}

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


// The prefill segment cache is a runtime feature (plan_cache), so it can be
// ablated with SONICBOOM_FEATURE_DISABLE=plan_cache; the historical
// SONICBOOM_PLAN_CACHE=0 remains as its alias.
static bool plan_cache_enabled() {
  return runtime::feature_enabled(runtime::Feature::PlanCache);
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
static bool ir_program_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_IR_PROGRAM");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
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


// kSpecMaxDrafts (the speculative draft cap) is defined above the policy
// functions, which need it.

static bool spec_enabled() {
  const SpecMode m = spec_mode();
  return m == SpecMode::On || m == SpecMode::Auto ||
         m == SpecMode::Reckless;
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


// One line per process, the first time a guarded recipe is generated from, so
// what the loop gives up for it is visible. A guarded recipe still speculates
// under an explicit mode or under auto; its recurrent state makes each verify
// tentative and resolved by the run, and its routed experts refuse the captured
// single step.
static void log_plain_loop(const Gemma4Model& m) {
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


static uint64_t run_program_steps(
    const Gemma4Model& m, uint64_t n_ctx, DecodeRuntime& rt,
    const GreedyProgramDesc& p, uint64_t token, uint64_t pos,
    std::span<int64_t> tokens, uint64_t step,
    std::chrono::steady_clock::time_point* first_out = nullptr,
    const EmitHook* on_emit = nullptr) {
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
  if (replay_ok && chunk > 1) {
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


static bool cuda_graph_prefill_enabled() {
  return runtime::feature_enabled(runtime::Feature::CudaGraphPrefill);
}


static bool capture_reuse_enabled() {
  return runtime::feature_enabled(runtime::Feature::CaptureReuse);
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

  for (size_t i = 0; i < tokens.size(); ++i) {
    // Feed the given token rather than the previous step's argmax: reseed the
    // device token slot and stage the row's position, then dispatch the step.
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
  }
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
  if (!masked && session &&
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
  } else if (ir_program_enabled() && rt->program.valid &&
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
  } else if (replay_ok && chunk > 1) {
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
      rt->cuda->read_token(&next_f);
      if (nvtx_enabled()) nvtxRangePop();
      const int64_t next = int64_t(next_f);
      if (next < 0) break;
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
      if (emit_take(on_emit, &next, 1) == 0) break;
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
      if (step == 0) t_first = std::chrono::steady_clock::now();
    }
  }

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


// The RAII release for one cache set (defined here, outside the CUDA guard:
// without CUDA nothing is ever registered, and the release is the no-op stub).
SessionRuntimeOwner::SessionRuntimeOwner(const Gemma4Model& m,
                                         uint64_t cache_id) noexcept
    : model(&m), cache_id(cache_id) {}


SessionRuntimeOwner::~SessionRuntimeOwner() {
  if (model && cache_id != 0) release_session_runtimes(*model, 0, cache_id);
}

#ifdef SONICBOOM_USE_CUDA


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
    if (!dump_logits && !masked && !repro_prefill && !restore_state && session &&
        session->caches && session->cache_id != 0 && rt->cuda->states() &&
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
        !model_has_shared_kv(m) && !rt->steers;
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
  const bool use_graphs = cuda_graph_prefill_enabled() &&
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
      rt->cuda->seed_token(p);
      rt->cuda->set_pos(pos);
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(p));
      in.push_back(encode_i64(pos));
      rt->add_steer(in);
      auto res = rt->exec->execute(rt->plan, snap, in);
      if (!res || res->outputs.empty()) return 0;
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
  if (masked) return step;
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
  if (!dump_logits && mtp_active && mtp_rt && session &&
      mtp_session_ready(m, *session, pos, pos - 1)) {
    step = run_mtp_greedy_steps(m, *session, *mtp_rt, n_ctx, token, pos, tokens,
                                step, nullptr, nullptr);
  } else if (!dump_logits && ir_program_enabled() && rt->program.valid &&
      rt->program.speculative && spec_enabled_for(m)) {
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
  } else if (!dump_logits && replay_ok && chunk > 1) {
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
      rt->cuda->read_token(&next_f);
      const int64_t next = int64_t(next_f);
      if (next < 0) break;
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
    }
  } else {
    for (; step < tokens.size(); ++step) {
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
      tokens[step] = next;
      token = static_cast<uint64_t>(next);
      ++pos;
    }
  }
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
  // then yields the reuse length R.
  const uint64_t common =
      (start_pos == 0) ? session.common_prefix_len(prompt) : 0;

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
  const bool mtp_path = mtp_enabled(m) && mtp_cfg_ok(m);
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
    if (!mtp_path && spec_mode() != SpecMode::Off &&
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
