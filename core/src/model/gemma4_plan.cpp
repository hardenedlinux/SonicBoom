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

#include <chrono>
#include <memory>

namespace sonicboom::model {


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
  {
    // The default (chunk == 0) path applies the env gkvgc limit to the segment
    // it just chose. An explicit chunk is already final: the caller sized it
    // against the session's config (prefill_chunk_for_session) or the memory
    // planner, and re-limiting it here against the env would shrink a session
    // segment below what the session will actually run.
    const planner::KvGcConfig gc = planner::kv_gc_config_from_env();
    if (gc.enabled && chunk == 0)
      spec.chunk = planner::kv_gc_prefill_chunk_limit(gc, spec.chunk);
  }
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
                        const nn::SamplingParams* sampling,
                        const planner::KvGcConfig* kv_gc,
                        CpuSpineReport* report) {
  if (report) *report = CpuSpineReport{};
  if (m.weights.blocks.empty() || start_token >= m.config.vocab_size) return 0;
  if (n_ctx == 0) n_ctx = start_pos + tokens.size();
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[spine] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }

  planner::KvGcConfig gc_cfg =
      kv_gc ? *kv_gc : planner::kv_gc_config_from_env();
  planner::kv_gc_sanitize(gc_cfg);
  const bool gc_on = gc_cfg.enabled;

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

  planner::SonicBackend backend(m, graph, n_ctx, &gc_cfg);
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
  const auto t_decode0 = std::chrono::steady_clock::now();
  for (; step < tokens.size(); ++step) {
    if (gc_on && !backend.kv_gc_begin(pos, 1)) {
      std::cerr << "[spine] gkvgc begin failed at pos " << pos << "\n";
      break;
    }
    std::vector<sx::Bytes> in;
    in.push_back(encode_i64(token));
    in.push_back(encode_i64(pos));

    auto res = exec.execute(*plan, *snap, in);
    if (res && !res->outputs.empty() && gc_on)
      backend.kv_gc_commit_rows(1, pos + 1);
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
  if (report) {
    report->decode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_decode0)
                            .count();
    report->kv_gc_cfg = backend.kv_gc_config();
    report->kv_gc_stats = backend.kv_gc_stats();
    report->kv_gc_ms = backend.kv_gc_total_ms();
    report->kv_cache_bytes = backend.kv_cache_bytes();
    report->kv_len = backend.kv_gc_kv_len();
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
                                const nn::SamplingParams* sampling,
                                const planner::KvGcConfig* kv_gc,
                                CpuSpineReport* report) {
  if (report) *report = CpuSpineReport{};
  if (m.weights.blocks.empty() || prompt.empty() || tokens.empty()) return 0;
  if (n_ctx == 0) n_ctx = start_pos + prompt.size() + tokens.size();
  const bool masked = !sample_mask.empty();
  if (masked && sample_mask.size() < (m.config.vocab_size + 7) / 8) {
    std::cerr << "[prefill-spine] sample mask too small: " << sample_mask.size()
              << " bytes < " << (m.config.vocab_size + 7) / 8 << "\n";
    return 0;
  }

  planner::KvGcConfig gc_cfg =
      kv_gc ? *kv_gc : planner::kv_gc_config_from_env();
  planner::kv_gc_sanitize(gc_cfg);
  const bool gc_on = gc_cfg.enabled;

  planner::Graph graph = build_gemma4_graph(m, /*greedy=*/false);
  auto snap = planner::CpuResourceProvider::snapshot({.enumerate_cuda = false});
  if (!snap) return 0;
  planner::AnalyticalCpuCostModel cost(*snap);
  auto plan = planner::plan_execution(graph, *snap, cost);
  if (!plan) return 0;

  planner::SonicBackend backend(m, graph, n_ctx, &gc_cfg);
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

  auto fill_report = [&](double decode_ms) {
    if (!report) return;
    report->decode_ms = decode_ms;
    report->kv_gc_cfg = backend.kv_gc_config();
    report->kv_gc_stats = backend.kv_gc_stats();
    report->kv_gc_ms = backend.kv_gc_total_ms();
    report->kv_cache_bytes = backend.kv_cache_bytes();
    report->kv_len = backend.kv_gc_kv_len();
  };

  const auto t_prefill0 = std::chrono::steady_clock::now();
  if (use_prefill) {
    // One batched graph pass over the prompt through the spine, then sample
    // tokens[0] from the final hidden column's lm-head logits (the same lm_head
    // arithmetic the per-token spine's tail reproduces).
    const uint64_t n = prompt.size();
    if (!gc_on) {
      // The prompt must land in a straight, wrap-free run of each KV cache (SWA
      // ring n_slots == sliding_window, global n_slots == n_ctx).
      for (uint32_t l = 0; l < m.config.n_layer_kv(); ++l) {
        const LayerConfig& lc = m.config.layer_config(l);
        const uint64_t n_slots =
            (lc.sliding_window > 0) ? lc.sliding_window : n_ctx;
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
      // gkvgc: chunk the prompt below the GC budget and run each chunk over the
      // packed prior cache plus the chunk, compacting between chunks when the
      // bounded cache fills.
      const uint64_t preferred =
          m.config.sliding_window > 0 ? m.config.sliding_window
                                      : kDefaultPrefillChunk;
      uint64_t chunk_limit =
          planner::kv_gc_prefill_chunk_limit(gc_cfg, preferred);
      if (chunk_limit == 0) chunk_limit = 1;
      struct ChunkRuntime {
        uint64_t n = 0;
        planner::Graph graph;
        planner::ExecutionPlan plan;
        std::unique_ptr<planner::SonicBackend> backend;
        std::unique_ptr<planner::RuntimeExecutor> exec;
      };
      auto build_chunk_runtime =
          [&](uint64_t n_chunk) -> std::unique_ptr<ChunkRuntime> {
        auto rt = std::make_unique<ChunkRuntime>();
        rt->n = n_chunk;
        rt->graph = build_gemma4_prefill_graph(m, n_chunk);
        auto pp = planner::plan_execution(rt->graph, *snap, cost);
        if (!pp) {
          std::cerr << "[prefill-spine] plan failed: " << pp.error().message
                    << "\n";
          return nullptr;
        }
        rt->plan = std::move(*pp);
        // The prefill backend binds its graph and shares the decode backend's
        // KV cache and GC state.
        rt->backend =
            std::make_unique<planner::SonicBackend>(m, rt->graph, 0);
        rt->backend->share_caches(backend);
        rt->exec = std::make_unique<planner::RuntimeExecutor>(
            std::map<planner::BackendTag, planner::Backend*>{
                {planner::BackendTag::Sonic, rt->backend.get()}});
        return rt;
      };
      std::vector<std::unique_ptr<ChunkRuntime>> runtimes;
      std::vector<float> hidden(d, 0.0f);
      uint64_t processed = 0;
      while (processed < n) {
        const uint64_t m_chunk = std::min(chunk_limit, n - processed);
        const uint64_t chunk_logical = start_pos + processed;
        if (!backend.kv_gc_begin(chunk_logical, m_chunk)) {
          std::cerr << "[prefill-spine] gkvgc begin failed at logical "
                    << chunk_logical << " rows " << m_chunk << "\n";
          return 0;
        }
        ChunkRuntime* rt = nullptr;
        for (auto& r : runtimes)
          if (r->n == m_chunk) { rt = r.get(); break; }
        if (!rt) {
          auto built = build_chunk_runtime(m_chunk);
          if (!built) return 0;
          rt = built.get();
          runtimes.push_back(std::move(built));
        }
        std::vector<sx::Bytes> in;
        in.push_back(encode_tokens(prompt.subspan(processed, m_chunk)));
        in.push_back(encode_i64(chunk_logical));
        auto res = rt->exec->execute(rt->plan, *snap, in);
        if (!res) { std::cerr << "[prefill-spine] execute failed: " << res.error().message << "\n"; return 0; }
        if (res->outputs.empty()) { std::cerr << "[prefill-spine] no outputs\n"; return 0; }
        const sx::Bytes& hidden_b = res->outputs[0];
        if (hidden_b.size() < uint64_t(d) * m_chunk * sizeof(float)) {
          std::cerr << "[prefill-spine] hidden too small: " << hidden_b.size()
                    << " < " << uint64_t(d) * m_chunk * sizeof(float) << "\n";
          return 0;
        }
        const std::span<const float> hf(
            reinterpret_cast<const float*>(hidden_b.data()),
            uint64_t(d) * m_chunk);
        for (uint32_t k = 0; k < d; ++k)
          hidden[k] = hf[(m_chunk - 1) * d + k];
        backend.kv_gc_commit_rows(m_chunk, chunk_logical + m_chunk);
        processed += m_chunk;
      }
      if (!lm_head(m, hidden, logits, quant::MatmulBackend::CpuQ8K)) return 0;
    }
  } else {
    // Reference: feed the prompt one token at a time through the per-token
    // spine, keeping only the final logits.
    for (uint64_t p : prompt) {
      if (gc_on && !backend.kv_gc_begin(pos, 1)) {
        std::cerr << "[prefill-spine] gkvgc begin failed at pos " << pos << "\n";
        return 0;
      }
      std::vector<sx::Bytes> in;
      in.push_back(encode_i64(p));
      in.push_back(encode_i64(pos));
      auto res = exec.execute(*plan, *snap, in);
      if (!res || res->outputs.empty()) return 0;
      if (gc_on) backend.kv_gc_commit_rows(1, pos + 1);
      const sx::Bytes& lo = res->outputs[0];
      if (lo.size() < vocab * sizeof(float)) return 0;
      std::memcpy(logits.data(), lo.data(), vocab * sizeof(float));
      ++pos;
    }
  }
  if (report)
    report->prefill_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_prefill0)
                             .count();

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
  if (masked) { fill_report(0.0); return 1; }

  // Decode the remaining tokens with the same planner/backend/cache.
  const auto t_decode0 = std::chrono::steady_clock::now();
  for (step = 1; step < tokens.size(); ++step) {
    if (gc_on && !backend.kv_gc_begin(pos, 1)) {
      std::cerr << "[prefill-spine] gkvgc begin failed at pos " << pos << "\n";
      break;
    }
    std::vector<sx::Bytes> in;
    in.push_back(encode_i64(token));
    in.push_back(encode_i64(pos));
    auto res = exec.execute(*plan, *snap, in);
    if (res && !res->outputs.empty() && gc_on)
      backend.kv_gc_commit_rows(1, pos + 1);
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
  fill_report(std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_decode0)
                  .count());
  return step;
}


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


// The RAII release for one cache set (defined here, outside the CUDA guard:
// without CUDA nothing is ever registered, and the release is the no-op stub).
SessionRuntimeOwner::SessionRuntimeOwner(const Gemma4Model& m,
                                         uint64_t cache_id) noexcept
    : model(&m), cache_id(cache_id) {}


SessionRuntimeOwner::~SessionRuntimeOwner() {
  if (model && cache_id != 0) release_session_runtimes(*model, 0, cache_id);
}



}  // namespace sonicboom::model
