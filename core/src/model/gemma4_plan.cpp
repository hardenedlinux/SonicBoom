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

namespace {

#ifdef SONICBOOM_USE_CUDA
// NVTX step markers are opt-in (see SonicCudaBackend::nvtx_enabled for why):
// they perturb host timing and shift the split-K gemv's non-deterministic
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

sx::Attribute attr_i(const char* name, int64_t v) { return sx::Attribute{name, v}; }
sx::Attribute attr_f(const char* name, double v) { return sx::Attribute{name, v}; }
sx::Attribute attr_s(const char* name, std::string v) {
  return sx::Attribute{name, std::move(v)};
}

// Device-prefill segment size for a model with no sliding window. The chunk
// exists to keep a prefill segment a wrap-free run inside the KV ring; with no
// window there is no ring to stay inside, so any positive value is correct and
// the choice is a pure capacity/launch-geometry one (it only bounds the prefill
// graph's token buffer). 512 matches the segment size the windowed models use.
constexpr uint64_t kDefaultPrefillChunk = 512;

// SONICBOOM_PREFILL_CHUNK_MOE raises the device prefill segment for a model
// with routed experts: the segment bounds the prefill graph's token buffer and
// sets how many prompt tokens one batched segment carries, so it is the lever
// for the MoE prefill measurements. Unset (or a dense model) keeps the default.
// A windowed model keeps its ring size: a segment that wraps the ring is a
// correctness boundary, not a tuning choice. A malformed value is reported and
// ignored rather than silently changing the run.
uint64_t moe_prefill_chunk_override() {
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
  if (cfg.sliding_window > 0) return cfg.sliding_window;
  if (cfg.n_expert > 0) {
    const uint64_t o = moe_prefill_chunk_override();
    if (o) return o;
  }
  return kDefaultPrefillChunk;
}

// The segment a session actually runs: an explicit SONICBOOM_PREFILL_CHUNK_MOE
// still wins (it is the manual lever), then the size the memory-budget planner
// chose when the set was allocated, then the configuration default.
uint64_t prefill_chunk_for_session(const Gemma4Config& cfg,
                                   const planner::KvCacheSession* session) {
  if (cfg.sliding_window > 0) return cfg.sliding_window;
  if (cfg.n_expert > 0) {
    const uint64_t o = moe_prefill_chunk_override();
    if (o) return o;
  }
  if (session && session->prefill_chunk != 0) return session->prefill_chunk;
  return kDefaultPrefillChunk;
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
uint64_t reuse_checkpoint_grid(const Gemma4Config& cfg) {
  return cfg.sliding_window > 0 ? cfg.sliding_window : kDefaultPrefillChunk;
}

} // namespace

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

// ---------------------------------------------------------------------------
// The emitter's IR, and the one lowering.
//
// An emitter writes Boom IR (compiler/BoomBuilder.h) and returns the module it
// lives in; the phase's passes rewrite that IR (compiler/BoomPasses.h); the
// lowering below is the only place a planner::Graph is produced from it, and it
// exists because the plan builder's input format is a graph, not a second
// construction of the graph the emitter meant. Nothing between the emitter and
// the lowering names a Graph.
// ---------------------------------------------------------------------------
namespace {


// Boom IR -> the graph the plan is derived from. A lowering that fails is
// reported and leaves an empty graph, which fails the plan — there is
// deliberately no fallback that would plan something else.
// boom-r4 F2: analysis only. With SONICBOOM_BOOM_ANALYSIS_FACTS naming a
// RangeFacts file, run the Boom range/error and liveness analyses over the
// module and append the report to SONICBOOM_BOOM_ANALYSIS_OUT (stderr when
// unset). The analyses write no attribute, so the graph the lowering returns is
// byte-identical to one built without this call; nothing here reads back into
// the plan. SONICBOOM_BOOM_ANALYSIS_UNITS restricts the site: "graph" (the
// post-pass graphs lowered here, the default) or "program" (the lifted
// boom.program, whose step carries the same node list).
bool envOn(const char *name) {
  const char *e = std::getenv(name);
  return e && *e && *e != '0';
}

void analysisReport(mlir::ModuleOp module, llvm::StringRef label,
                    const compiler::RangeFacts &facts) {
  const compiler::AnalysisResult r = compiler::analyzeBoom(module, facts);

  const char *out_path = std::getenv("SONICBOOM_BOOM_ANALYSIS_OUT");
  std::FILE *f = out_path && *out_path ? std::fopen(out_path, "a") : stderr;
  if (!f) return;
  std::fprintf(f, "unit %s values=%zu unknown=%zu reductions=%zu liveness=%zu "
                  "epsilon=%g ok=%d facts_weights=%zu facts_tensors=%zu\n",
               label.str().c_str(), r.values_analyzed, r.values_unknown,
               r.reductions.size(), r.liveness.size(), r.epsilon, int(r.ok),
               facts.weightCount(), facts.tensorCount());
  for (const auto &n : r.notes)
    std::fprintf(f, "note %s\n", n.c_str());
  for (const auto &v : r.values) {
    if (v.range.known)
      std::fprintf(f, "value %s %s %s %.9g %.9g %.9g\n", v.unit.c_str(),
                   v.node.c_str(), v.op.c_str(), v.range.lo, v.range.hi,
                   v.range.err);
    else
      std::fprintf(f, "unknown %s %s %s\n", v.unit.c_str(), v.node.c_str(),
                   v.op.c_str());
  }
  for (const auto &x : r.reductions)
    std::fprintf(f, "reduction %s %s %s %lld %.9g %.9g %.9g %d %d\n",
                 x.unit.c_str(), x.node.c_str(), x.op.c_str(), (long long)x.k,
                 x.sum_abs, x.err_seq, x.err_tree, int(x.within_seq),
                 int(x.within_tree));
  for (const auto &l : r.liveness)
    std::fprintf(f, "liveness %s %s %s %s\n", l.unit.c_str(), l.kind.c_str(),
                 l.node.c_str(), l.why.c_str());
  if (f != stderr) std::fclose(f);
}

void maybe_analyze(mlir::ModuleOp module, llvm::StringRef label) {
  const char *facts_path = std::getenv("SONICBOOM_BOOM_ANALYSIS_FACTS");
  if (!facts_path || !*facts_path) return;
  const char *scope = std::getenv("SONICBOOM_BOOM_ANALYSIS_UNITS");
  const llvm::StringRef units = scope && *scope ? llvm::StringRef(scope) : "graph";
  if (units != "all" && units != label) return;

  compiler::RangeFacts facts;
  std::string error;
  if (!facts.load(facts_path, &error)) {
    std::cerr << "[boom-analysis] " << error << "\n";
    return;
  }

  // Both clones below are discarded; the module the lowering reads is never
  // touched. SONICBOOM_BOOM_ANALYSIS_MARK runs BufferReusePass on the clone, so
  // the liveness comparison sees the marks a full pipeline would produce (the
  // CPU path lowers the emitter's IR without the phase's passes).
  const bool mark = envOn("SONICBOOM_BOOM_ANALYSIS_MARK");

  if (units == "all" || units == label) {
    if (mark) {
      mlir::OwningOpRef<mlir::ModuleOp> clone(
          mlir::cast<mlir::ModuleOp>(module->clone()));
      if (compiler::markBufferReuse(*clone))
        analysisReport(*clone, label, facts);
      else
        analysisReport(module, label, facts);
    } else {
      analysisReport(module, label, facts);
    }
  }

  // The program form: the module lower_program is lowering already holds the
  // lifted program, so it is analyzed as it is — the same module the plan's
  // graph comes from, with the same marks.
  if (envOn("SONICBOOM_BOOM_ANALYSIS_PROGRAM")) {
    bool has_program = false;
    module.walk([&](compiler::boom::ProgramOp) { has_program = true; });
    if (has_program) {
      if (mark) {
        mlir::OwningOpRef<mlir::ModuleOp> clone(
            mlir::cast<mlir::ModuleOp>(module->clone()));
        if (compiler::markBufferReuse(*clone))
          analysisReport(*clone, "boom.program", facts);
        else
          analysisReport(module, "boom.program", facts);
      } else {
        analysisReport(module, "boom.program", facts);
      }
    }
  }
}

// The lowering proper, of IR whose declared consumer (if it had one) has been
// through resolveConsumer: the consumer's remaining node is appended, and the
// graph read out.
planner::Graph lower_resolved(mlir::ModuleOp module,
                              uint64_t dynamic_extent = 0) {
  if (!compiler::finishConsumer(module)) {
    std::cerr << "[plan] resolving the graph's consumer failed (diagnostic "
                 "above)\n";
    return {};
  }
  maybe_analyze(module, "graph");
  auto graph = compiler::boomToGraph(module, dynamic_extent);
  if (!graph) {
    std::cerr << "[plan] Boom IR -> graph failed (diagnostic above)\n";
    return {};
  }
  return std::move(*graph);
}

// The emitter's IR, lowered with no phase passes. The consumer resolution is
// not one of those: it is what makes the declared graph the graph the caller
// asked for, so it runs on every path to the lowering.
planner::Graph lower_graph(mlir::ModuleOp module,
                           uint64_t dynamic_extent = 0) {
  if (!compiler::resolveConsumer(module)) {
    std::cerr << "[plan] resolving the graph's consumer failed (diagnostic "
                 "above)\n";
    return {};
  }
  // What each tensor depends on, recorded while the ops are still readable.
  (void)compiler::recordStages(module);
  return lower_resolved(module, dynamic_extent);
}

// What every plan site runs: the emitter's IR, the phase's passes, the
// lowering. `rewrite` is the caller's condition — whether the quantized path is
// available at all is a property of the device, not of the pipeline, so the
// caller keeps it. A failed pass fails the plan rather than letting an unfused
// graph be planned as if the phase had run.
planner::Graph lower_graph(GraphIr& ir, planner::IrPassPhase phase, bool rewrite,
                           uint64_t dynamic_extent = 0,
                           bool skip_kv_append_fusion = false,
                           bool fuse_silu_mul = false,
                           bool rows_mmq = false) {
  if (!ir.module)
    return {};
  if (!compiler::resolveConsumer(*ir.module)) {
    std::cerr << "[plan] resolving the graph's consumer failed (diagnostic "
                 "above)\n";
    return {};
  }
  // What each tensor depends on, recorded while the ops are still readable.
  (void)compiler::recordStages(*ir.module);
  if (rewrite &&
      !compiler::runBoomPasses(*ir.module, phase, skip_kv_append_fusion,
                               fuse_silu_mul, rows_mmq))
    return {};
  return lower_resolved(*ir.module, dynamic_extent);
}

}  // namespace

// The emitter's IR, lowered with no passes: the graph as the emitter wrote it,
// which is what a caller that runs the pipeline itself — or records what the
// emitter wrote — wants (model/plan.h).
planner::Graph build_gemma4_graph(const Gemma4Model& m, bool greedy) {
  DecodeGraphSpec spec;
  spec.consumer = greedy ? DecodeConsumer::Argmax : DecodeConsumer::Logits;
  return build_decode_graph(m, spec);
}

// The emitter's IR for `spec`, through the phase's passes when the quantized
// path is in use, to the graph the plan is derived from. The caller keeps the
// IR: the decode runtime lifts the same module into the generation program.
static planner::Graph lower_decode_graph(GraphIr& ir,
                                         const DecodeGraphSpec& spec) {
  return lower_graph(ir,
                     spec.rows > 1 ? planner::IrPassPhase::Verify
                                   : planner::IrPassPhase::Decode,
                     spec.rewrite, /*dynamic_extent=*/0,
                     /*skip_kv_append_fusion=*/false, /*fuse_silu_mul=*/false,
                     spec.rows_mmq);
}

planner::Graph build_decode_graph(const Recipe& recipe,
                                  const DecodeGraphSpec& spec) {
  GraphIr ir = emit_decode_ir(recipe, spec);
  return lower_decode_graph(ir, spec);
}

planner::Graph build_decode_graph(const Gemma4Model& m,
                                  const DecodeGraphSpec& spec) {
  return build_decode_graph(recipe_for(m), spec);
}

// The spec of a plan site on this device: the passes run when the quantized
// path is available, the decode matmuls on the mmq kernel when that is.
static DecodeGraphSpec device_decode_spec(DecodeConsumer consumer,
                                          uint64_t rows = 1,
                                          bool allowed_list = false) {
  DecodeGraphSpec spec;
  spec.consumer = consumer;
  spec.rows = rows;
  spec.allowed_list = allowed_list;
#ifdef SONICBOOM_USE_CUDA
  spec.rewrite = quant::cuda::q8_1_enabled();
#else
  spec.rewrite = false;  // CPU-only build: no quantized device path exists.
#endif
  spec.rows_mmq = decode_mmq_available();
  return spec;
}

// The prefill emitter's IR, lowered with no passes, like build_gemma4_graph.
// `symbolic` emits the token dimension as `?` and binds it to `n`, so the graph
// is the same graph a concrete `n` produces plus the dynamic extent record a
// smaller execution can bind (TensorDesc::dynamic_stride_bytes).
planner::Graph build_prefill_graph(const Recipe& recipe, uint64_t n,
                                   bool dynamic_extent, int64_t steer_layer,
                                   int64_t stop_layer) {
  GraphIr ir = emit_prefill_ir(recipe, n, dynamic_extent, steer_layer,
                               stop_layer);
  if (!ir.module)
    return {};
  return lower_graph(*ir.module, dynamic_extent ? n : 0);
}

planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic) {
  return build_prefill_graph(recipe_for(m), n, symbolic);
}

planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n,
                                          bool symbolic, int64_t steer_layer,
                                          int64_t stop_layer) {
  return build_prefill_graph(recipe_for(m), n, symbolic, steer_layer,
                             stop_layer);
}

planner::Graph build_gemma4_prefill_graph(const Gemma4Model& m, uint64_t n) {
  return build_gemma4_prefill_graph(m, n, /*symbolic=*/false);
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

// B6: the accept/emit decision (plan.h). Model- and device-independent, so it
// lives outside the CUDA section and is unit-tested directly.
SpecAccept spec_accept_run(std::span<const uint64_t> drafts,
                           std::span<const int64_t> row_argmax,
                           std::span<const int64_t> eos_tokens,
                           uint64_t emitted_before, uint64_t limit,
                           std::span<uint64_t> out) {
  SpecAccept r;
  if (drafts.empty() || row_argmax.size() < drafts.size() + 1 ||
      out.size() < drafts.size() + 1)
    return r;
  while (r.accepted < drafts.size() &&
         row_argmax[size_t(r.accepted)] == int64_t(drafts[size_t(r.accepted)]))
    ++r.accepted;
  for (uint64_t i = 0; i <= r.accepted && emitted_before + i < limit; ++i) {
    const uint64_t t =
        i < r.accepted ? drafts[size_t(i)] : uint64_t(row_argmax[size_t(r.accepted)]);
    out[size_t(r.emitted++)] = t;
    if (std::find(eos_tokens.begin(), eos_tokens.end(), int64_t(t)) !=
        eos_tokens.end()) {
      r.stopped = true;
      break;
    }
  }
  return r;
}

// B6/B7/B3: the largest draft budget one speculative step verifies. One step
// runs at most kSpecMaxDrafts + 1 = 64 rows, the envelope the row-invariant
// verify step is built and tested for and the row headroom the decode backend
// reserves (planner::kMaxVerifyRows).
constexpr int64_t kSpecMaxDrafts = 63;

// The ceiling a fixed-length process uses when SONICBOOM_SPEC_MAX_DRAFTS is
// unset: the loop verifies at one length, so its default is the length the
// policy's cost curve anchors at. A policy-driven mode reaches the whole
// envelope instead.
constexpr int64_t kSpecDefaultDrafts = 15;

// The parsed SONICBOOM_SPEC_MAX_DRAFTS, or -1 when it is unset or unusable.
static int64_t spec_env_max_drafts() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("SONICBOOM_SPEC_MAX_DRAFTS");
    if (!e || !*e) return -1;
    char* end = nullptr;
    const long n = std::strtol(e, &end, 10);
    if (end == e || *end || n < 0) {
      std::cerr << "[spec] ignoring SONICBOOM_SPEC_MAX_DRAFTS='" << e
                << "' (expected 0.." << kSpecMaxDrafts << ")\n";
      return -1;
    }
    return std::min<long>(n, kSpecMaxDrafts);
  }();
  return v;
}

// The draft ceiling this process uses. SONICBOOM_SPEC_MAX_DRAFTS, when set,
// is the ceiling for every mode; it never raises the envelope above
// kSpecMaxDrafts. When unset, a fixed-length loop uses kSpecDefaultDrafts and
// a policy-driven one (`adaptive`: auto, reckless, or an undecided mode the
// probe may resolve to auto) may choose any length up to the envelope.
static int64_t spec_max_drafts(bool adaptive) {
  const int64_t e = spec_env_max_drafts();
  if (e >= 0) return e;
  return adaptive ? kSpecMaxDrafts : kSpecDefaultDrafts;
}

// B7 v2: the bursty-acceptance model (plan.h). A per-token acceptance rate is
// the wrong statistic for prompt lookup: a copy is accepted as a block, so a
// stream whose per-draft alpha is 0.41 can still emit three tokens per verify
// (measured: Qwen 7B chat). The estimate is therefore built from per-position
// conditional hazards P(accepted >= j | proposed >= j), which keep the block
// structure: E[A_k] = sum_j prod_{i<=j} p_i, emitted = 1 + E[A_k].
//
// The hazard prior is one pseudo-opportunity with half a pseudo-acceptance, so
// a position with no observation is neutral (0.5) and one with observations
// converges to the observed rate. A deeper position that was never verified
// (the budget never reached it) inherits the last observed hazard: a copy that
// was accepted at position j usually continues, so the prior that a match
// survives deeper is the local one, not the global neutral one. The window the
// loop feeds is bounded (64 observations), so the estimate follows a workload
// whose behaviour changes and old data cannot pin it forever.
double spec_expected_run(std::span<const uint32_t> proposed,
                         std::span<const uint32_t> accepted, int64_t k) {
  const int64_t n = std::clamp<int64_t>(k, 0, kSpecMaxDrafts);
  const size_t obs = std::min(proposed.size(), accepted.size());
  double run = 0.0;
  double last = 0.5;  // no position observed yet: the neutral prior
  double ceiling = 1.0;  // reach cannot exceed the previous position's
  for (int64_t j = 1; j <= n; ++j) {
    uint64_t opportunities = 0;
    uint64_t accepted_here = 0;
    for (size_t i = 0; i < obs; ++i) {
      if (proposed[i] < uint32_t(j)) continue;
      ++opportunities;
      if (accepted[i] >= uint32_t(j)) ++accepted_here;
    }
    // Estimate the reach of position j directly, P(accepted >= j | proposed
    // >= j), with one Beta-style weak prior. Estimating the conditional
    // hazards P(A>=j | A>=j-1) and multiplying them compounds one prior per
    // position, which understates deep reach whenever the observations at
    // deep positions are few (the common case: every round that proposed k
    // supplies one sample at each position <= k, but a policy that settles on
    // a short k stops supplying deep samples at all). Reach is non-increasing
    // in j — accepting j+1 implies accepting j — so an unobserved position
    // carries the previous position's estimate forward and a noisier deep
    // estimate is clipped to it.
    double reach =
        opportunities == 0
            ? last
            : (double(accepted_here) + 0.5) / (double(opportunities) + 1.0);
    reach = std::min(reach, ceiling);
    last = reach;
    ceiling = reach;
    run += reach;
  }
  return 1.0 + run;
}

// B7 v2: the budget choice (plan.h). With c(k)/c0 the measured iteration cost
// relative to a plain step and d(k)/c0 the drafter's CPU cost, the score is
// emitted tokens per plain-step-equivalent:
//
//   S(k) = (1 + E[A_k]) / (c(k)/c0 + d(k)/c0)
//
// and S(0) = 1 (a plain step emits exactly one token for one plain step). The
// n-gram proposal cost is measured too, even though it is negligible: a future
// draft model's cost belongs in the same place, so the model has no special
// case for it.
int64_t spec_choose_budget(std::span<const double> cost_us,
                           std::span<const double> draft_us,
                           std::span<const double> expected_run,
                           int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0) return 0;
  const size_t n =
      std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  bool any = false;
  for (size_t k = 0; k < n; ++k)
    if (cost_us[k] > 0.0) { any = true; break; }
  // No cost model (autotune disabled, or no warm-up yet): the fixed cap,
  // which is `on`'s behavior.
  if (!any || !(cost_us[0] > 0.0)) return max_k;
  const auto score = [&](size_t k) -> double {
    if (k >= cost_us.size() || !(cost_us[k] > 0.0)) return -1.0;
    const double draft =
        k < draft_us.size() ? std::max(0.0, draft_us[k]) : 0.0;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k]
                         : 1.0;
    return e * cost_us[0] / (cost_us[k] + draft);
  };
  int64_t best = 0;
  double best_score = score(0);
  for (size_t k = 1; k < n; ++k) {
    const double s = score(k);
    if (s > best_score) {
      best = int64_t(k);
      best_score = s;
    }
  }
  if (current_k < 0 || current_k > max_k) {
    // The shadow gate: with no length in hand, a verify runs only when its
    // estimated tokens per plain-step-equivalent beat the plain step (score 1)
    // by more than the margin. The first decision is the one made on the least
    // evidence; a verify that merely breaks even spends a step's latency on an
    // estimate and teaches the gate nothing the plain step could not.
    return best_score > 1.0 + margin ? best : 0;
  }
  const double current = score(size_t(current_k));
  if (best == current_k && current > 1.0 + margin) return current_k;
  if (current <= 1.0 + margin) {
    // A length that no longer clears the shadow threshold does not stay
    // chosen on hysteresis. The margin exists to avoid switching on noise,
    // not to license a verify that merely breaks even: without this, a
    // marginal length is kept until its score falls below 1 - margin, and
    // every iteration in that band spends more than the plain step it
    // replaces. (Measured on a mixture-of-experts recipe: the policy sat on a
    // k = 1 verify priced at 1.01 while each such verify cost ~1.5x a plain
    // step for one token.)
    return best_score > 1.0 + margin ? best : 0;
  }
  return best_score > current * (1.0 + margin) ? best : current_k;
}

// Part 1b: the live cost model and gate (plan.h). The load anchors are a prior;
// every real step's device time and the experts it moved keep them current.
double spec_ewma(double avg, double sample, double alpha) {
  if (!(sample > 0.0)) return avg;
  return avg > 0.0 ? (1.0 - alpha) * avg + alpha * sample : sample;
}

void spec_live_costs(std::span<const double> anchor_us,
                     std::span<const double> move_bytes, double bw,
                     std::span<const double> ratio,
                     std::span<double> out) {
  const size_t n = std::min({anchor_us.size(), move_bytes.size(),
                             ratio.size(), out.size()});
  for (size_t i = 0; i < n; ++i) {
    double us = anchor_us[i];
    if (!(us > 0.0)) {
      out[i] = 0.0;
      continue;
    }
    // The movement term is seconds (bytes / bytes-per-second); the curve is in
    // microseconds. Without a measured bandwidth it is skipped: the ratio then
    // corrects whatever movement the anchor did or did not include.
    const double m = move_bytes[i];
    if (m > 0.0 && bw > 0.0) us += 1e6 * m / bw;
    const double r = ratio[i] > 0.0 ? std::clamp(ratio[i], 0.5, 8.0) : 1.0;
    out[i] = us * r;
  }
}

int64_t spec_live_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0) return 0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  if (!(plain_us > 0.0)) return 0;
  const auto gain = [&](size_t k) -> double {
    if (k >= cost_us.size() || !(cost_us[k] > 0.0)) return 0.0;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k]
                         : 1.0;
    return e * plain_us / cost_us[k];
  };
  int64_t best = 0;
  double best_gain = 1.0;  // the plain step's own gain
  bool priced = false;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    priced = true;
    const double g = gain(k);
    if (g > best_gain) {
      best = int64_t(k);
      best_gain = g;
    }
  }
  // Nothing measured: the policy has no price to gate on, so it degrades to
  // speculative decoding at the fixed cap (the pre-gate behavior) rather than
  // sit permanently plain with no verify feeding it a measurement.
  if (!priced) return max_k;
  if (best_gain <= 1.0 + margin) return 0;
  if (current_k > 0 && current_k <= max_k) {
    const double cur = gain(size_t(current_k));
    if (cur > 1.0 + margin && best_gain <= cur * (1.0 + margin))
      return current_k;
  }
  return best;
}

// Part 2: the break-even gate (plan.h). A verify's price is compared with the
// plain step it replaces, and the difference is what the verify's accepted
// tokens have to pay for. This is the same trade spec_live_choose scores as a
// ratio; stating it as an excess makes the closed gate's opening condition a
// sign test on a measured quantity (does the proposal add more than it costs?)
// rather than a margin on a ratio whose denominator moves.
double spec_break_even(std::span<const double> cost_us, double plain_us,
                       int64_t k) {
  if (k <= 0 || size_t(k) >= cost_us.size()) return 0.0;
  const double c = cost_us[size_t(k)];
  if (!(plain_us > 0.0) || !(c > 0.0)) return -1.0;
  return std::max(0.0, c / plain_us - 1.0);
}

namespace {
// The advantage of verifying k drafts: the accepted tokens the proposal is
// expected to add, less the break-even they must beat with the margin. A
// length without a price has no advantage (it is never chosen).
double spec_gate_advantage(std::span<const double> cost_us,
                           std::span<const double> expected_run,
                           double plain_us, size_t k, double margin) {
  if (k >= cost_us.size() || !(cost_us[k] > 0.0)) {
    return -std::numeric_limits<double>::infinity();
  }
  const double e = k < expected_run.size() && expected_run[k] > 0.0
                       ? expected_run[k] - 1.0
                       : 0.0;
  const double l = std::max(0.0, cost_us[k] / plain_us - 1.0);
  return e - (1.0 + margin) * l;
}
} // namespace

int64_t spec_gate_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0 || !(plain_us > 0.0)) return 0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  int64_t best = 0;
  double best_adv = 0.0;
  bool priced = false;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    priced = true;
    const double adv = spec_gate_advantage(cost_us, expected_run, plain_us, k,
                                           margin);
    if (adv > best_adv) {
      best = int64_t(k);
      best_adv = adv;
    }
  }
  if (!priced || best == 0) return 0;
  if (current_k > 0 && size_t(current_k) < n &&
      current_k <= max_k) {
    const double cur = spec_gate_advantage(cost_us, expected_run, plain_us,
                                           size_t(current_k), margin);
    if (cur > 0.0 && best_adv <= cur * (1.0 + margin)) return current_k;
  }
  return best;
}

double spec_break_even_near(std::span<const double> cost_us,
                            std::span<const double> expected_run,
                            double plain_us, int64_t max_k, double margin) {
  if (max_k < 0 || !(plain_us > 0.0)) return 0.0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  double best = 0.0;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k] - 1.0
                         : 0.0;
    if (!(e > 0.0)) continue;
    const double l = std::max(0.0, cost_us[k] / plain_us - 1.0);
    const double need = (1.0 + margin) * l;
    if (!(need > 0.0))
      return std::numeric_limits<double>::infinity();
    best = std::max(best, e / need);
  }
  return best;
}

bool SpecStopLoss::observe(double g) {
  if (!(g > 0.0)) return false;
  const size_t w = std::clamp<size_t>(window, 1, kMaxN);
  gain[next] = g;
  next = (next + 1) % w;
  if (n < w) ++n;
  if (n < w) return false;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += gain[i];
  const double mean = sum / double(n);
  if (mean < kCloseBelow) {
    closed_left = budget;
    ++streak;
    budget = std::min(kBudgetMax, budget * 2);
    clear_window();
    return true;
  }
  if (mean >= kKeepAbove) {
    streak = 0;
    budget = kBudgetStart;
    clear_window();
  }
  return false;
}

bool SpecStopLoss::consume() {
  if (closed_left == 0) return false;
  --closed_left;
  return true;
}

void SpecStopLoss::clear_window() {
  n = 0;
  next = 0;
}

namespace {

// P0: the cost-model schema version. Bump when the shape of a record or the
// meaning of its values changes; the key carries it, so old records are simply
// never looked up (the tune file is append-or-rewrite, not migrated).
// Schema 4: the record always holds all 64 lengths (c0..c63), measured at
// load and interpolated where the measurement budget did not reach; schema 3
// held c0..c15 only (schema 2 stored only the lengths the in-request warm-up
// happened to run).
constexpr int kSpecCostSchema = 4;

const char* spec_ctx_class(uint64_t n_ctx) {
  return n_ctx <= 1024 ? "s" : n_ctx <= 4096 ? "m" : "l";
}

// The verify-cost fingerprint: the record schema and the tune build
// fingerprint. It is a build identity and nothing else — every process of one
// build prices the same model the same way, so the cost records are written
// once and every later process reads them; and two builds of the same sources
// agree, as with every other tune record. Per-process switches are not part
// of it: a price is a timing estimate, not a kernel selection, and the curve
// covers the whole draft-length envelope this build can reach.
std::string spec_kernel_fingerprint() {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto add = [&h](std::string_view s) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 0x100000001b3ull;
    }
    h ^= 0xff;
    h *= 0x100000001b3ull;
  };
  add("spec-cost");
  add(std::to_string(kSpecCostSchema));
#ifdef SONICBOOM_VERSION_STRING
  add(SONICBOOM_VERSION_STRING);
#else
  add("dev");
#endif
  add(::sonicboom::tune::build_fingerprint());
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
  return buf;
}

} // namespace

std::string spec_cost_cache_key(const char* arch, int64_t embedding_length,
                                uint64_t n_ctx) {
  return std::string("v3|") + (arch ? arch : "unknown") + "|e" +
         std::to_string(embedding_length) + "|ctx=" + spec_ctx_class(n_ctx) +
         "|k=" + spec_kernel_fingerprint();
}

// The spec-length table's key pattern, for the build fingerprint. The prices
// select a dispatch length, never an arithmetic.
[[maybe_unused]] const bool spec_key_pattern_registered = [] {
  ::sonicboom::tune::register_key_pattern(
      {"spec-length.json", "v3|<arch>|e<embedding>|ctx=<s|m|l>|k=<kernel>",
       false});
  return true;
}();

bool spec_cost_record_valid(std::span<const double> cost_us) {
  if (cost_us.empty() || !(cost_us[0] > 0.0)) return false;
  // A decode step is tens of microseconds to a few hundred milliseconds. A
  // value outside that range is a unit error or a corrupt record, not a price
  // worth keeping.
  if (cost_us[0] < 100.0 || cost_us[0] > 6.0e7) return false;
  for (size_t k = 1; k < cost_us.size(); ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    // A longer verify priced above the whole range is corrupt too. A dip
    // between measured lengths is noise (the medians are independent samples),
    // not corruption: spec_costs_isotonic repairs it before the curve is used.
    if (cost_us[k] / cost_us[0] > 64.0) return false;
  }
  return true;
}

void spec_costs_isotonic(std::span<double> cost_us) {
  // Pool adjacent violators over the measured (positive) entries, in index
  // order: push each value as its own block, then merge backwards while the
  // previous block's mean exceeds the current one. Equal blocks are the
  // least-squares non-decreasing fit, so an isolated noisy dip is averaged
  // into its neighbours instead of being overwritten by a hard clamp.
  struct Block {
    size_t first;  // first position in the measured sequence
    size_t count;
    double sum;
  };
  std::vector<size_t> pos;  // measured positions, in index order
  pos.reserve(cost_us.size());
  for (size_t k = 0; k < cost_us.size(); ++k)
    if (cost_us[k] > 0.0) pos.push_back(k);
  if (pos.size() < 2) return;
  std::vector<Block> blocks;
  blocks.reserve(pos.size());
  for (size_t i = 0; i < pos.size(); ++i) {
    blocks.push_back(Block{i, 1, cost_us[pos[i]]});
    while (blocks.size() >= 2) {
      const Block& prev = blocks[blocks.size() - 2];
      const Block& cur = blocks.back();
      if (prev.sum / double(prev.count) <= cur.sum / double(cur.count)) break;
      Block merged{prev.first, prev.count + cur.count, prev.sum + cur.sum};
      blocks.pop_back();
      blocks.back() = merged;
    }
  }
  for (const Block& b : blocks) {
    const double mean = b.sum / double(b.count);
    for (size_t i = 0; i < b.count; ++i) cost_us[pos[b.first + i]] = mean;
  }
}

namespace {
SpecCounters g_spec_counters;
} // namespace

SpecCounters spec_counters() { return g_spec_counters; }
void spec_counters_reset() { g_spec_counters = SpecCounters{}; }

// ---------------------------------------------------------------------------
// S4: per-step speculative diagnostics. SONICBOOM_SPEC_DIAG=1 records every
// iteration of a speculative generation call into a 1024-entry ring — the
// iteration's position, the proposal length k, how many drafts the verifier
// accepted, how many tokens were emitted, and the n-gram length that produced
// the proposal (0 for a miss, the forced bootstrap/warm-up steps and the
// repeat-drafter seam) — plus a histogram of the call's emitted tokens, and
// dumps both to stderr when the call returns. Recording is off by default and
// allocates nothing; when on it is a handful of integer stores per iteration,
// and the histogram is the only allocation (diagnostic runs are short).
//
// The point is the diagnosis the policy cannot make from its counters alone:
// did the drafter miss (match_length 0), hit a short n-gram, or hit a long one
// the policy chose not to verify? The token entropy separates a copy-heavy
// stream (low entropy: the same few tokens recur, prompt lookup should hit) from
// free-form text (high entropy: no repetition to look up).
enum class SpecDiagKind : uint8_t {
  Plain = 0,      // k == 0: the captured single-token decode step
  Bootstrap,      // B7 v2: evidence bootstrap (real drafter proposals)
  Warm,           // B7 cost warm-up (forced k)
  Policy,         // the adaptive policy chose k
  Fixed,          // spec=on: the drafter's fixed cap chose k
  Explore,        // B7 v2: a k = 0 iteration spent its exploration credit
  Probe,          // B7 v2: a fully accepted run probed the full depth
};

struct SpecDiagEntry {
  uint64_t step, pos;
  uint32_t k, accepted, emitted;
  uint8_t ngram;  // the n-gram length that hit (2..4), 0 = no proposal
  uint8_t kind;
  uint32_t alpha_milli;  // the policy's acceptance EMA at decision time
  uint64_t dt_us;        // wall time of this iteration (propose + step)
};

constexpr size_t kSpecDiagRing = 1024;

struct SpecDiagState {
  bool init = false;
  bool enabled = false;
  uint64_t total = 0;    // entries recorded this call (the ring keeps the last
  uint64_t calls = 0;    // kSpecDiagRing of them)
  SpecDiagEntry ring[kSpecDiagRing]{};
  std::map<uint64_t, uint64_t> hist;  // emitted-token counts, this call
};

SpecDiagState& spec_diag() {
  static SpecDiagState d;
  return d;
}

static bool spec_diag_enabled() {
  SpecDiagState& d = spec_diag();
  if (!d.init) {
    const char* e = std::getenv("SONICBOOM_SPEC_DIAG");
    d.enabled = e != nullptr && std::string_view(e) == "1";
    d.init = true;
  }
  return d.enabled;
}

static void spec_diag_record(uint64_t step, uint64_t pos, size_t k,
                             size_t accepted, size_t emitted, size_t ngram,
                             SpecDiagKind kind, double alpha,
                             std::chrono::steady_clock::time_point iter_start) {
  SpecDiagState& d = spec_diag();
  SpecDiagEntry& e = d.ring[size_t(d.total % kSpecDiagRing)];
  const double a = std::clamp(alpha, 0.0, 1.0);
  const uint64_t dt_us = uint64_t(std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() -
                                      iter_start)
                                      .count());
  e = SpecDiagEntry{step, pos, uint32_t(k), uint32_t(accepted),
                    uint32_t(emitted), uint8_t(ngram), uint8_t(kind),
                    uint32_t(std::lround(a * 1000.0)), dt_us};
  ++d.total;
}

static void spec_diag_emit(uint64_t token) {
  ++spec_diag().hist[token];
}

// Dump this call's ring (oldest first) and summary. The entropy is Shannon
// entropy in bits over the call's emitted token ids.
static void spec_diag_dump(const char* strategy) {
  SpecDiagState& d = spec_diag();
  if (!d.enabled) return;
  const char* kinds[] = {"plain", "bootstrap", "warm", "policy", "fixed",
                         "explore", "probe"};
  const uint64_t shown = std::min<uint64_t>(d.total, kSpecDiagRing);
  const uint64_t first = d.total - shown;
  std::fprintf(stderr, "[spec-diag] call=%llu strategy=%s steps=%llu shown=%llu\n",
               (unsigned long long)++d.calls, strategy,
               (unsigned long long)d.total, (unsigned long long)shown);
  for (uint64_t i = first; i < d.total; ++i) {
    const SpecDiagEntry& e = d.ring[size_t(i % kSpecDiagRing)];
    std::fprintf(stderr,
                 "[spec-diag] step=%llu pos=%llu k=%u acc=%u emit=%u n=%u "
                 "alpha=%.3f dt_us=%llu kind=%s\n",
                 (unsigned long long)e.step, (unsigned long long)e.pos, e.k,
                 e.accepted, e.emitted, unsigned(e.ngram),
                 double(e.alpha_milli) / 1000.0, (unsigned long long)e.dt_us,
                 kinds[e.kind]);
  }
  uint64_t tokens = 0;
  for (const auto& [id, count] : d.hist) tokens += count;
  double entropy = 0.0;
  if (tokens > 0) {
    for (const auto& [id, count] : d.hist) {
      const double p = double(count) / double(tokens);
      entropy -= p * std::log2(p);
    }
  }
  std::fprintf(stderr,
               "[spec-diag] summary tokens=%llu distinct=%zu entropy_bits=%.3f "
               "dropped=%llu\n",
               (unsigned long long)tokens, d.hist.size(), entropy,
               (unsigned long long)(d.total - shown));
  d.total = 0;
  d.hist.clear();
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
static std::recursive_mutex g_exec_mutex;

std::recursive_mutex& execution_mutex() { return g_exec_mutex; }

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

// The explicit environment choice. Undecided means "no override": the probe
// decides, once, and stores the result in g_spec_mode.
static SpecMode env_spec_mode() {
  static const SpecMode mode = [] {
    const char* e = std::getenv("SONICBOOM_SPEC");
    if (!e || !*e) return SpecMode::Undecided;
    if (std::string_view(e) == "off") return SpecMode::Off;
    if (std::string_view(e) == "on") return SpecMode::On;
    if (std::string_view(e) == "auto") return SpecMode::Auto;
    if (std::string_view(e) == "reckless") return SpecMode::Reckless;
    std::cerr << "[spec] unknown SONICBOOM_SPEC='" << e
              << "' (expected off|on|auto|reckless); using off\n";
    return SpecMode::Off;
  }();
  return mode;
}

// V2's resolved choice (see spec_resolve_probe). Only read after the
// environment left the mode undecided.
static SpecMode g_spec_mode = SpecMode::Undecided;

static SpecMode spec_mode() {
  const SpecMode env = env_spec_mode();
  return env != SpecMode::Undecided ? env : g_spec_mode;
}

// Whether the mode's verify length is chosen by the policy rather than fixed.
// Off and a fixed "on" never reach a length the policy picked; auto, reckless,
// and an undecided mode (the probe may resolve to auto) do.
static bool spec_adaptive() {
  const SpecMode m = spec_mode();
  return m == SpecMode::Auto || m == SpecMode::Reckless ||
         m == SpecMode::Undecided;
}

// Reckless verify rows run through the batch prefill kernels, whose arithmetic
// is not the decode step's. The strict numerics profile is a promise that the
// decode path is a fixed reference, so the combination is refused instead of
// silently picking one contract over the other. The C ABI applies the same
// check in every build, so this lives outside the CUDA-only section.
bool spec_reckless_unsupported() {
  return spec_mode() == SpecMode::Reckless &&
         numerics_profile() == NumericsProfile::Strict;
}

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
  uint64_t bytes = 0;
  for (const planner::KvCacheSpec::Layer& l : spec.layers) {
    const uint64_t slots =
        l.window > 0 ? l.window + uint64_t(planner::kMaxVerifyRows) : capacity;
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

static PlannerEnv planner_env() {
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

// Cache cap. A symbolic plan serves its whole shape class, and a class has two
// variants (the final segment's, whose output is read, and an interior
// segment's, which runs for its cache writes), so a session needs at most four
// entries per model (the full-chunk and one-token classes in both variants) no
// matter how many distinct segment lengths it visits. The cap still bounds
// entries across models and planner environments; the entry holds the plan and
// the segment backends, whose device activations come from the global device
// pool, so the cap bounds host-side planning state rather than VRAM.
static constexpr std::size_t kMaxCachedSegments = 8;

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

// The style identity a session's runtimes are keyed by (0: off).
static uint64_t session_style_id(const planner::KvCacheSession* s) {
  return s ? s->style_digest : 0;
}

// The graph-input bytes of a steering vector, as the executor's `steer` input.
// A steering graph's input list ends with this one; the device backend ignores
// it (it reads its own staged slot), the host backend adds it.
static sx::Bytes encode_steer(std::span<const float> v) {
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

static void log_capture_refusal(const char* where, const Gemma4Model& m,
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
static bool kv_pages_enabled() {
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

// §10's entry guards read these two recipe predicates. A recipe has one entry
// per block and never changes after load, so the recipe is rebuilt here rather
// than cached; the call sites are load-time or once per generation call.
static bool model_has_routed_experts(const Gemma4Model& m) {
  return has_routed_experts(recipe_for(m));
}

static bool model_has_recurrent_state(const Gemma4Model& m) {
  return has_recurrent_state(recipe_for(m));
}

// A layer that attends over another layer's cache (KV sharing, Gemma 4's
// shared attention). A layer-major graph runs one block alone and has no
// donor's K/V for its own positions, so such a recipe stays chunk-major.
static bool model_has_shared_kv(const Gemma4Model& m) {
  for (const Block& blk : recipe_for(m).blocks)
    if (const auto* at = std::get_if<SelfAttention>(&blk.mixer);
        at && !at->owns_cache)
      return true;
  return false;
}

// Prefill a prompt longer than one chunk by completing one layer for every
// chunk before the next layer starts, activations passing through a host
// residual buffer. The expert pool then sees one layer's routing at a time, so
// the union of its experts is fetched once per layer instead of once per
// chunk. Chunk-major stays the reference: it is the fallback (dense recipes,
// shared K/V, steering, reproduction mode) and the comparison in the tests.
// The switch defaults on for routed recipes (round 21, 4d): the reused-turn
// code-edit TTFT measured 4465 ms against chunk-major's 5767 ms (−22.6%) and
// cold whole-call pp2048 290.2 tok/s against 174.3 (1.67×), so both 4d
// criteria hold with margin. SONICBOOM_CLO_LAYER_MAJOR=0 turns it off.
static bool layer_major_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_CLO_LAYER_MAJOR");
    return !(e && *e && std::strcmp(e, "0") == 0);
  }();
  return v;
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
static void rebalance_pool_at_request(const Gemma4Model& m,
                                      const planner::KvCacheSession* session,
                                      uint64_t start_pos) {
  if (model_has_routed_experts(m))
    planner::rebalance_expert_pool(m.weights,
                                   predicted_kv_growth(m, session, start_pos));
}

// The mode a particular model runs under. A recipe with recurrent state has no
// load-time probe (spec_resolve_probe), so its undecided mode resolves to auto
// here: the loop's shadow gate prices every draft length from measured verifies
// and keeps k = 0 whenever a verify does not beat the plain step. Resolving per
// model, not into g_spec_mode, keeps the process-wide resolved mode of one
// model from deciding another model's loop shape.
static SpecMode spec_mode_for(const Gemma4Model& m) {
  // A recipe with PLE or QSA state commits those states in place, so a
  // tentative verify could not be rewound to its accepted prefix: speculation
  // stays off for it whatever the requested mode.
  if (has_extended_state(recipe_for(m))) return SpecMode::Off;
  const SpecMode mode = spec_mode();
  if (mode == SpecMode::Undecided && model_has_recurrent_state(m))
    return SpecMode::Auto;
  return mode;
}

static bool spec_enabled_for(const Gemma4Model& m) {
  const SpecMode mode = spec_mode_for(m);
  return mode == SpecMode::On || mode == SpecMode::Auto ||
         mode == SpecMode::Reckless;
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

static uint32_t mtp_draft_count() {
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

static bool mtp_diag_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_MTP_DIAG");
    return e && *e && std::string_view(e) != "0";
  }();
  return v;
}

static bool model_has_mtp(const Gemma4Model& m) {
  return recipe_for(m).mtp.has_value();
}

static bool mtp_enabled(const Gemma4Model& m) {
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

// One line per process, the first time a guarded recipe is generated from, so
// what the loop gives up for it is visible. A guarded recipe still speculates
// under an explicit mode or under auto; its recurrent state makes each verify
// tentative and resolved by the run, and its routed experts refuse the captured
// single step.
static void log_plain_loop(const Gemma4Model& m) {
  static std::atomic<bool> logged{false};
  if (logged.exchange(true, std::memory_order_relaxed)) return;
  std::cerr << "[loop] guarded recipe (model=" << &m << "):";
  if (model_has_routed_experts(m))
    std::cerr << " no captured steps (routed experts)";
  if (model_has_recurrent_state(m))
    std::cerr << (spec_enabled_for(m) ? " tentative verifies (recurrent state)"
                                      : " no speculation (recurrent state)");
  std::cerr << "\n";
}

// Read the program back out of the lifted module. The program verifier has
// already checked the shape; this only recovers the attributes the executor
// needs (the prefill call's name, the stop set and the emitted-count bound, the
// plain loop's draw, and the speculation pipeline's drafter/verify description)
// and confirms that one of each loop op is present.
static GreedyProgramDesc read_program(mlir::ModuleOp module) {
  namespace boom = compiler::boom;
  GreedyProgramDesc desc;
  boom::ProgramOp program;
  for (mlir::Operation& op : module.getBody()->getOperations()) {
    if (auto p = llvm::dyn_cast<boom::ProgramOp>(&op)) {
      if (program) return desc;  // more than one program: not a generation
      program = p;
    }
  }
  if (!program) return desc;

  int prefills = 0, steps = 0, samples = 0, drafts = 0, verifies = 0;
  int accepts = 0, emits = 0, stops = 0, incs = 0, dynamic_incs = 0;
  int64_t delta = 0;
  program.walk([&](mlir::Operation* op) {
    if (auto p = llvm::dyn_cast<boom::PrefillOp>(op)) {
      ++prefills;
      desc.prefill_graph = p.getGraphName().str();
      desc.prefill_has_results = p->getNumResults() > 0;
    } else if (llvm::isa<boom::StepOp>(op)) {
      ++steps;
    } else if (auto s = llvm::dyn_cast<boom::SampleOp>(op)) {
      ++samples;
      desc.stochastic = s.getStochastic();
    } else if (auto d = llvm::dyn_cast<boom::DraftOp>(op)) {
      ++drafts;
      desc.draft_strategy = d.getStrategy().str();
      desc.max_drafts = int64_t(d.getMaxDrafts());
    } else if (auto v = llvm::dyn_cast<boom::VerifyOp>(op)) {
      ++verifies;
      desc.verify_graph = v.getGraphName().str();
      desc.max_rows = int64_t(v.getMaxRows());
    } else if (llvm::isa<boom::AcceptOp>(op)) {
      ++accepts;
    } else if (llvm::isa<boom::EmitOp>(op)) {
      ++emits;
    } else if (auto s = llvm::dyn_cast<boom::StopCheckOp>(op)) {
      ++stops;
      desc.eos_tokens.assign(s.getEosTokens().begin(), s.getEosTokens().end());
      desc.max_tokens = int64_t(s.getMaxTokens());
    } else if (auto p = llvm::dyn_cast<boom::PosIncOp>(op)) {
      ++incs;
      delta = int64_t(p.getDelta());
      if (p.getBy()) ++dynamic_incs;
    }
  });
  const bool spec = drafts == 1 && verifies == 1 && accepts == 1 &&
                    samples == 0 && dynamic_incs == 1 && desc.max_drafts > 0 &&
                    desc.max_rows == desc.max_drafts + 1;
  const bool greedy = drafts == 0 && verifies == 0 && accepts == 0 &&
                      samples == 1 && dynamic_incs == 0 && delta == 1;
  desc.valid = prefills == 1 && steps == 1 && emits == 1 && stops == 1 &&
               incs == 1 && (spec || greedy);
  desc.speculative = desc.valid && spec;
  return desc;
}

// What the program-first lowering produces: the plan its step lowers to, and
// the loop read back from the program around it.
struct ProgramLowering {
  planner::Graph graph;
  GreedyProgramDesc program;
};

// The program-first lowering (design §2): the emitter's graph is lifted into
// the loop before anything reads it, so the step's consumer comes from the loop
// that reads it and not from a declaration the emitter wrote (§2.1). The phase's
// passes then run on the module — they reach the step — and the consumer is
// finished there. A failed lift, pass, consumer resolution or lowering returns
// an empty graph and an invalid desc.
static ProgramLowering lower_program(GraphIr& ir, const compiler::ProgramSpec& p,
                                     planner::IrPassPhase phase, bool rewrite,
                                     bool skip_kv_append_fusion = false,
                                     bool fuse_silu_mul = false,
                                     bool rows_mmq = false) {
  ProgramLowering out;
  if (!ir.module)
    return out;
  // A step carries no graph name of its own (boomToGraph names it "step"), but
  // the plan's graph name is part of the model identity the plan record hashes
  // (planner::model_fingerprint) and of the plan it is derived into. The
  // emitter's name is kept, so the program-first lowering plans the same graph
  // the graph-first lowering did.
  std::string graph_name;
  ir.module->walk([&](compiler::boom::GraphOp g) {
    if (graph_name.empty()) graph_name = g.getGraphName().str();
  });
  if (mlir::failed(compiler::addProgram(*ir.module, p))) {
    std::cerr << "[plan] lowering boom.program failed (diagnostic above)\n";
    return out;
  }
  // What each tensor depends on, recorded while the ops are still readable.
  (void)compiler::recordStages(*ir.module);
  if (!compiler::resolveConsumer(*ir.module)) {
    std::cerr << "[plan] resolving the step's consumer failed (diagnostic "
                 "above)\n";
    return out;
  }
  if (rewrite &&
      !compiler::runBoomPasses(*ir.module, phase, skip_kv_append_fusion,
                               fuse_silu_mul, rows_mmq))
    return out;
  if (!compiler::finishConsumer(*ir.module)) {
    std::cerr << "[plan] resolving the step's consumer failed (diagnostic "
                 "above)\n";
    return out;
  }
  maybe_analyze(*ir.module, "program");
  mlir::Operation* step = nullptr;
  ir.module->walk([&](compiler::boom::StepOp s) { step = s.getOperation(); });
  if (!step) {
    std::cerr << "[plan] the program holds no boom.step\n";
    return out;
  }
  auto graph = compiler::boomToGraph(step, 0);
  if (!graph) {
    std::cerr << "[plan] Boom IR -> graph failed (diagnostic above)\n";
    return out;
  }
  out.graph = std::move(*graph);
  if (!graph_name.empty()) out.graph.name = graph_name;
  out.program = read_program(*ir.module);
  if (!out.program.valid) {
    std::cerr << "[plan] boom.program did not read back as a generation loop\n";
    return {};
  }
  return out;
}

// The stop_check node: EOS membership, and the emitted-count bound. The count
// the program carries is the number of tokens emitted before this one, so the
// bound is tested against it.
static bool program_stop(const GreedyProgramDesc& p, int64_t token,
                         uint64_t emitted_before) {
  if (p.max_tokens > 0 && emitted_before >= uint64_t(p.max_tokens))
    return true;
  return std::find(p.eos_tokens.begin(), p.eos_tokens.end(), token) !=
         p.eos_tokens.end();
}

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

// Execute the program's decode loop from `step` (the caller has already emitted
// `step` tokens and `token` is the next input, at `pos`). The step node is one
// StepProgram replay — k chained steps per replay in chunk mode — the sample
// node is the argmax the replay wrote, emit writes the host token, stop_check
// tests the program's stop set and pos_inc advances the position. Returns the
// number of tokens written.
// How many of a step's `n` tokens the caller's emit hook took. A null hook
// takes the whole batch; the clamp keeps a misbehaving hook from committing
// past the step.
static size_t emit_take(const EmitHook* on_emit, const int64_t* toks, size_t n) {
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
      const bool ok = rt.cuda->stage_chunk(*rt.prog, carry, positions) &&
                      rt.prog->replay() &&
                      rt.cuda->read_chunk_tokens(out.data(), chunk);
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

// B7 v2: state of the adaptive draft-length policy for one generation call.
// `cost_us[k]` is the measured cost of an iteration that verifies k drafts
// (0 = unmeasured), `draft_us[k]` the measured CPU cost of proposing k drafts,
// and `warm_next` the next draft length the warm-up still has to measure
// (negative when it is done). Without a cost cache (autotune disabled) every
// cost stays unmeasured and the policy reduces to the fixed cap, i.e. `on`'s
// behavior.
//
// Acceptance is recorded as bounded (proposed, accepted) pairs rather than a
// scalar rate: `spec_expected_run` reads per-position hazards from the window,
// which is what keeps a copy block (accept 3 of 3, then reject) from pricing
// like independent coin flips. The window is a ring of 64, so the estimate
// follows a workload whose behaviour changes.
struct SpecLengthPolicy {
  static constexpr int kMax = int(kSpecMaxDrafts);
  static constexpr size_t kWindow = 64;
  std::string key;
  std::array<double, kMax + 1> cost_us{};
  std::array<double, kMax + 1> draft_us{};
  std::array<uint32_t, kWindow> proposed{};
  std::array<uint32_t, kWindow> accepted{};
  size_t obs_count = 0;
  size_t obs_next = 0;
  double alpha = 0.5;          // diagnostics only: accepted/drafted EMA
  // Censoring-aware continuation estimate (plan.h: SpecCensorEst). A full run
  // (accepted == k) is right-censored, not a sample of length k, so the gate
  // must not price deep lengths from the window mean. This session-wide
  // estimate replaces the reach curve's window-mean cap. The per-bucket array
  // below answers proposals of one match length from their own rounds.
  SpecCensorEst censor;
  int64_t warm_next = -1;      // next k to warm up, < 0 when done
  bool warm_primed = false;    // the first pass at warm_next has run
  // B7 v2 bootstrap: real drafter proposals (at the affordable depth) until
  // enough evidence exists to choose a budget, or until the workload shows it
  // has nothing to match. The old synthetic last-token probe is gone: it
  // measured the drafter's rejection, not its availability, and steered the
  // policy to k = 0 for whole calls on copy-heavy workloads.
  uint64_t bootstrap_left = 0;   // verifications the bootstrap may still spend
  uint64_t bootstrap_obs = 0;    // real-proposal verifications observed
  uint64_t bootstrap_looks = 0;  // iterations the drafter had nothing for
  uint64_t bootstrap_streak = 0; // consecutive verifications that accepted nothing
  // k = 0 recovery: a workload can start repetitive later (code edit: prose
  // then a patch). Credit accrues every k = 0 iteration (in thousandths, so
  // the decision is integer-exact); spending one unit proposes for real and,
  // if the drafter has a match, verifies at a shallow depth. Bounded and
  // deterministic, so it cannot oscillate.
  uint64_t explore_credit = 0;
  uint64_t since_explore = 0;
  int64_t current_k = -1;  // the last verified length (hysteresis reference)
  // Deep-probe evidence: a run of fully accepted rounds at current_k means the
  // policy has not seen a rejection there, but it has also not sampled deeper
  // positions (a round proposing k only supplies evidence at positions <= k).
  // After kSpecProbeRun such rounds, one round every kSpecProbeEvery verifies
  // at the full allowed depth so reach at deep positions is refreshed rather
  // than carried forward forever.
  uint64_t full_run = 0;    // consecutive rounds with accepted == k (k > 0)
  uint64_t since_probe = 0; // policy iterations since the last deep probe
  // Part 1b: the live gate's state. Timings are EWMAs (alpha 0.25) of the
  // device time each step's own event pair reports, per 1024-token depth band;
  // `ratio[k]` is measured/predicted for a verify of length k (0 unmeasured);
  // `bw_live`/`expert_bytes` come from the expert pool (0 for a dense recipe);
  // `live_cost[k]` is the price the gate used for its last decision.
  static constexpr size_t kBands = 8;
  static constexpr uint64_t kBandTokens = 1024;
  std::array<double, kBands> t_plain_us{};
  std::array<std::array<double, kBands>, size_t(kMax) + 1> t_verify_us{};
  std::array<double, size_t(kMax) + 1> ratio{};
  // The session-wide measured-over-predicted ratio: every verify's sample,
  // whatever its length, against the movement model. The load anchors are
  // measured with synthetic drafts (one token repeated), whose rows route to a
  // handful of experts; a real draft's rows route to more, so the anchor curve
  // under-prices a real verify — by about 2x on the mixture-of-experts chat
  // trace — and the error is a slope error, not an offset. r[k] alone corrects
  // only the lengths the gate actually revisits, and a gate that wanders never
  // revisits any length often enough. r_all carries the same correction to
  // every length until that length has a sample of its own.
  double ratio_all = 0.0;
  std::array<double, size_t(kMax) + 1> live_cost{};
  double bw_live = 0.0;
  double expert_bytes = 0.0;
  double hit_rate = 0.0;
  // u(w): the EWMAs of distinct experts selected by the newest w plain-decode
  // rows, for w = 1, 2, 4, 8, 16 (the pool's routing summary), and how many
  // routed blocks the per-layer movement is summed over.
  std::array<double, 5> distinct{};
  uint32_t moe_blocks = 0;
  // Drafter-confidence buckets by match length (0, 1-2, 3-4, 5-8, 9-16, 17+):
  // each real verify is recorded in the bucket of its match, and a bucket with
  // enough rounds answers for proposals like it from its own hazards. A short
  // n-gram match that extrapolates a long continuation and a long copied block
  // are different drafts; one hazard window over both mixes them, and a scalar
  // rescale of that window cannot separate them (the rounds that always fail
  // give a zero rate, and a rate of zero is exactly the evidence a rescale
  // cannot express: the whole reach must collapse, not halve).
  static constexpr size_t kBuckets = 6;
  static constexpr size_t kBucketWindow = 16;
  std::array<double, kBuckets> bucket_rate{};  // diagnostics only
  std::array<uint64_t, kBuckets> bucket_n{};
  std::array<std::array<uint32_t, kBucketWindow>, kBuckets> b_proposed{};
  std::array<std::array<uint32_t, kBucketWindow>, kBuckets> b_accepted{};
  std::array<size_t, kBuckets> b_count{};
  // Per-bucket censoring-aware estimates: a bucket with enough observations
  // answers proposals like it from its own accepted/rejected rounds, the same
  // way b_proposed/b_accepted do for the reach curve.
  std::array<SpecCensorEst, kBuckets> b_censor{};
  // Each bucket's realized gain: the tokens its verifies emitted times this
  // band's plain step, over the verify's own time, EWMA'd. The hazards say
  // whether a proposal's positions are accepted; the gain says whether
  // ordering the verify was worth the plain steps it cost — on a mixture of
  // experts a short match can be accepted and still not pay for the movement.
  std::array<double, kBuckets> bucket_gain{};
  std::array<uint64_t, kBuckets> bucket_gain_n{};
  // The realized-gain stop loss and its shadowed decisions while closed.
  SpecStopLoss loss;
  uint64_t shadow_decisions = 0;
  uint64_t shadow_verify = 0;
  // Part 2: the gate's host-wall ledger and the closed-gate shadow. A verify's
  // realized gain is host wall — the tokens it emitted times the plain step's
  // host wall over the verify iteration's own host wall — so the stop loss sees
  // the CPU the device counters leave out (the round-20 gate compared device
  // time and kept a verify whose host side did not pay).
  double w_plain_us = 0.0;
  std::array<double, size_t(kMax) + 1> w_verify_us{};
  // The gate starts closed every call: it opens only when a shadow proposal's
  // expected accepted tokens clear the live break-even with the margin. Once
  // open it chooses with spec_gate_choose; the stop loss closes it again.
  bool gate_open = false;
  // Closed-gate shadow: iterations since this closed period began, whether the
  // drafting is sparse (every kShadowSparseEvery-th step), the best near-ratio
  // this period has seen, and the drafter CPU spent per token measured during
  // it.
  uint64_t shadow_steps = 0;
  bool shadow_sparse = false;
  double shadow_near_max = 0.0;
  double shadow_draft_us = 0.0;
  uint64_t shadow_emitted = 0;
  // Call-level totals for the host-CPU-per-token report. The period counters
  // above reset when the gate opens (their cadence is per closed period);
  // these never reset, so the end-of-call line covers the whole call.
  double shadow_draft_us_total = 0.0;
  uint64_t shadow_emitted_total = 0;
  // Part 2b shadow scoring: the proposal the closed gate holds against the
  // tokens the plain path emits. A round ends at its first miss (or when all
  // its drafts matched), and its accepted prefix is a real observation —
  // exactly what a verify of the same proposal would have recorded — so the
  // gate opens on measured availability without spending a pre-gate verify.
  // One round in flight at a time; its drafts are the proposal's own.
  bool sh_pending = false;
  uint64_t sh_base = 0;   // proposal-time position: drafts predict L+1..
  size_t sh_bucket = 0;   // the proposal's drafter-confidence bucket
  uint32_t sh_len = 0;
  uint32_t sh_pos = 0;
  std::array<uint64_t, size_t(kMax)> sh_drafts{};
  // Diagnostics: looks made while the gate was closed, proposals found, and
  // rounds scored (an observation's worth of evidence each).
  uint64_t shadow_looks = 0;
  uint64_t shadow_hits = 0;
  uint64_t shadow_rounds = 0;
  double dec_us = 0.0;  // diagnostics: decision-section wall, whole call
};

// The depth band a position falls in, and the drafter-confidence bucket a match
// length falls in.
static size_t spec_band_of(uint64_t L) {
  return std::min<size_t>(size_t(L / SpecLengthPolicy::kBandTokens),
                          SpecLengthPolicy::kBands - 1);
}

static size_t spec_bucket_of(size_t match_n) {
  if (match_n == 0) return 0;
  if (match_n <= 2) return 1;
  if (match_n <= 4) return 2;
  if (match_n <= 8) return 3;
  if (match_n <= 16) return 4;
  return 5;
}

// The plain-step time the gate divides a verify's price by: this depth band's
// live EWMA, the nearest band with a measurement, then the anchor c(0).
static double spec_plain_us(const SpecLengthPolicy& p, uint64_t L) {
  const size_t band = spec_band_of(L);
  if (p.t_plain_us[band] > 0.0) return p.t_plain_us[band];
  for (size_t d = 1; d < SpecLengthPolicy::kBands; ++d) {
    if (band >= d && p.t_plain_us[band - d] > 0.0)
      return p.t_plain_us[band - d];
    if (band + d < SpecLengthPolicy::kBands && p.t_plain_us[band + d] > 0.0)
      return p.t_plain_us[band + d];
  }
  return p.cost_us[0];
}

// Refresh the pool facts the byte term prices from (a no-op for a dense
// recipe). `max_k` bounds the curve; callers price lengths through it.
static void spec_policy_refresh_live(const Gemma4Model& m, SpecLengthPolicy& p) {
  if (!model_has_routed_experts(m)) return;
  const planner::PoolRouting pr = planner::routing_for(m.weights);
  if (!pr.valid) return;
  p.bw_live = pr.routing.upload_bw;
  p.expert_bytes = double(pr.expert_bytes);
  p.hit_rate = std::clamp(pr.routing.hit_rate, 0.0, 1.0);
  p.distinct = pr.routing.distinct;
  p.moe_blocks = pr.routing.blocks;
}

// u(rows): the expected distinct experts `rows` consecutive decode positions
// select, interpolated over the pool's trailing-window EWMAs (w = 1, 2, 4, 8,
// 16) and extrapolated linearly past the measured window. Before any plain
// decode node has run there is no history, and every row's `used` experts are
// priced separately (the no-dedup upper bound).
static double spec_distinct_rows(const SpecLengthPolicy& p, uint64_t rows,
                                 double used) {
  const double r = double(std::max<uint64_t>(rows, 1));
  const std::array<double, 5>& d = p.distinct;
  double u;
  if (!(d[0] > 0.0)) {
    u = r * used;
  } else if (r <= 1.0) {
    u = d[0];
  } else if (r <= 2.0) {
    u = d[0] + (d[1] - d[0]) * (r - 1.0);
  } else if (r <= 4.0) {
    u = d[1] + (d[2] - d[1]) * (r - 2.0) / 2.0;
  } else if (r <= 8.0) {
    u = d[2] + (d[3] - d[2]) * (r - 4.0) / 4.0;
  } else if (r <= 16.0) {
    u = d[3] + (d[4] - d[3]) * (r - 8.0) / 8.0;
  } else {
    u = d[4] * r / 16.0;
  }
  return std::clamp(u, 0.0, r * used);
}

// The verify price from this session's own measurements: a least-squares line
// through the (length, iteration time) samples this depth band has recorded.
// The stored anchors are measured with synthetic drafts (one token repeated),
// whose rows route to a single expert set; a real draft's rows route to more,
// so the anchor curve's slope under-prices a real verify — about 2x on the
// mixture-of-experts chat trace — and no movement term the anchors did not see
// can recover it. A real verify's own time carries the movement it paid.
// Returns false until two distinct lengths have been sampled.
static bool spec_measured_fit(const SpecLengthPolicy& p, size_t band,
                              double* out_a, double* out_b) {
  double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
  size_t sampled = 0;
  for (size_t i = 0; i <= size_t(SpecLengthPolicy::kMax); ++i) {
    const double t = p.t_verify_us[i][band];
    if (!(t > 0.0)) continue;
    const double x = double(i);
    ++sampled;
    n += 1.0;
    sx += x;
    sy += t;
    sxx += x * x;
    sxy += x * t;
  }
  if (sampled < 2) return false;
  const double den = n * sxx - sx * sx;
  if (!(den > 0.0)) return false;
  *out_b = std::max(0.0, (n * sxy - sx * sy) / den);
  *out_a = (sy - *out_b * sx) / n;
  return true;
}

// The live price of each length up to max_k, and the plain-step time it is
// compared with. The movement term prices a verify's expected expert uploads:
// (k+1) rows times the experts each row uses, less the resident fraction.
static void spec_policy_prices(const Gemma4Model& m, const SpecLengthPolicy& p,
                               size_t band, int64_t max_k,
                               std::array<double, size_t(SpecLengthPolicy::kMax) + 1>* cost,
                               bool apply_ratio = true) {
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> move{};
  const double used = double(std::max<uint32_t>(1, m.config.n_expert_used));
  const double blocks = double(std::max<uint32_t>(1, p.moe_blocks));
  if (p.expert_bytes > 0.0) {
    // A k-draft verify runs k+1 rows. Per routed block the pool uploads the
    // union of the experts those rows select (u(k+1), measured on plain
    // decode), less the resident fraction, and the union sums over blocks:
    // E[upload_bytes] = blocks * u(k+1) * slot_bytes * (1 - h). With no block
    // count (no pool summary yet) the per-row no-dedup bound is priced.
    const bool summed = p.moe_blocks > 0;
    for (int64_t k = 0; k <= max_k && k <= SpecLengthPolicy::kMax; ++k) {
      const double u = spec_distinct_rows(p, uint64_t(k) + 1, used);
      move[size_t(k)] = u * p.expert_bytes * (1.0 - p.hit_rate) *
                        (summed ? blocks : 1.0);
    }
  }
  // c_pred(k) (anchors + movement) is the predicted cost r[k] is defined
  // against: a verify's measured time divided by a price that already carried
  // r[k] would fold the correction into itself and converge to its square
  // root.
  static const std::array<double, size_t(SpecLengthPolicy::kMax) + 1> kOnes = [] {
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1> a{};
    a.fill(1.0);
    return a;
  }();
  // A length with no sample of its own inherits the session-wide ratio: the
  // anchor curve's error is a slope error (real drafts route to more experts
  // than the synthetic warm-up drafts did), so one sample at any length
  // corrects every length's price better than the uncorrected anchor does.
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> r{};
  for (size_t i = 0; i < r.size(); ++i)
    r[i] = p.ratio[i] > 0.0 ? p.ratio[i] : p.ratio_all;
  if (!apply_ratio) r.fill(1.0);
  // The plain step is not a verify: its anchor is a measured plain-iteration
  // wall that already includes that row's own expert movement, and it is what
  // every length's break-even is divided by (L*(k) = c(k)/c(0) - 1). The
  // ratio corrects a *verify's* price against the synthetic-draft anchors, so
  // applying it (or the movement term again) to k = 0 multiplies the gate's
  // denominator by the verify's slope error and collapses the bar: measured
  // on the qwen36 novel, c0 was priced at 155 ms against an 86 ms plain step,
  // so L*(3) read 1.0 instead of 2.6 and the gate reopened at a losing
  // length.
  r[0] = 1.0;
  move[0] = 0.0;
  spec_live_costs(
      std::span<const double>(p.cost_us.data(), p.cost_us.size()),
      std::span<const double>(move.data(), move.size()), p.bw_live,
      std::span<const double>(r.data(), r.size()),
      std::span<double>(cost->data(), cost->size()));
  // Once this band has measured two lengths, its own line prices every length
  // (the measured movement, the real union of experts the anchors could not
  // see). The anchor price stays the prior until then, and is the quantity
  // the ratio is defined against: computing the ratio from a measured price
  // would make the correction measure itself.
  if (!apply_ratio) return;
  double a = 0.0, b = 0.0;
  if (!spec_measured_fit(p, band, &a, &b)) return;
  // Only the verify lengths take the fitted line: the samples are verify
  // iterations, and the line's intercept is not a plain step. k = 0 keeps its
  // own measured price, the denominator every break-even is stated against.
  for (int64_t k = 1; k <= max_k && k <= int64_t(SpecLengthPolicy::kMax); ++k) {
    const double t = a + b * double(k);
    if (t > 0.0) (*cost)[size_t(k)] = t;
  }
}

// SONICBOOM_SPEC_BOOTSTRAP (default 0): the most verifications the evidence
// bootstrap may spend after the cost warm-up; 0 disables it. Part 2b replaced
// it as the way evidence is gathered: the closed gate's proposals are scored
// against the plain path's own emissions, so a proposal's accepted prefix is
// measured without a verify and the gate opens on that measurement. A
// non-zero value here is an experiment knob only — pre-gate verifies are real
// speculative steps, and on a workload that does not repeat they are pure
// cost (measured: Gemma novel −3.6% with 9 bootstrap verifies and no open).
// SONICBOOM_SPEC_BOOTSTRAP_ABORT (default 5, 0 disables): consecutive real
// verifications whose proposal was rejected entirely before the bootstrap
// gives up and the policy takes over.
static uint64_t spec_bootstrap_steps() {
  static const uint64_t n = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_BOOTSTRAP");
    if (!e || !*e) return uint64_t(0);
    const long v = std::strtol(e, nullptr, 10);
    return v > 0 ? uint64_t(v) : uint64_t(0);
  }();
  return n;
}

// Observations after which the bootstrap hands over to the policy: the hazard
// estimate needs a few real verifications, not a fixed iteration count.
constexpr uint64_t kSpecBootstrapObs = 3;

// SONICBOOM_SPEC_BOOTSTRAP_ABORT (default 5, 0 disables): consecutive
// bootstrap verifications that accept nothing before the bootstrap gives up
// and the policy takes over (it will choose k = 0). An iteration that
// proposes nothing is not a rejection: it is not counted here.
static uint64_t spec_bootstrap_abort() {
  static const uint64_t n = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_BOOTSTRAP_ABORT");
    if (!e || !*e) return uint64_t(5);
    const long v = std::strtol(e, nullptr, 10);
    return v > 0 ? uint64_t(v) : uint64_t(0);
  }();
  return n;
}

// Exploration cadence: 20 thousandths of credit per k = 0 iteration (one
// lookup per 50 iterations once the credit is full), spent only after at least
// 8 iterations without one. A match is verified at no more than
// kSpecExploreDepth drafts (the cheapest verify that can accept a block); a
// miss costs only the drafter lookup, no verify.
constexpr uint64_t kSpecExploreRateMilli = 20;
constexpr uint64_t kSpecExploreCreditMilli = 1000;
constexpr uint64_t kSpecExploreSpacing = 8;
constexpr int64_t kSpecExploreDepth = 2;

// Deep-probe cadence: after kSpecProbeRun consecutive fully accepted rounds,
// one round every kSpecProbeEvery verifies at the full allowed depth. A round
// that proposes k only informs positions 1..k, so a policy that settles on a
// short k stops learning whether deeper drafts are still accepted; the probe
// refreshes that evidence. It is a real verify (its drafts can be accepted),
// requires a run with no rejection at all, and fires at k < max_k only, so a
// workload the policy already runs at full depth never pays it.
constexpr uint64_t kSpecProbeRun = 8;
constexpr uint64_t kSpecProbeEvery = 32;

// The live gate's switching margin: a verify runs only when its expected
// emitted tokens per plain-step-equivalent beat the plain step by this fraction
// (Part 1b; 0.05 by default, SONICBOOM_SPEC_GATE_MARGIN overrides for the
// round's tuning pass). The margin tunes only when a verify is ordered; the
// greedy stream is identical at any value.
static double spec_gate_margin() {
  static const double v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_GATE_MARGIN");
    if (e && *e) {
      char* end = nullptr;
      const double d = std::strtod(e, &end);
      if (end != e && d >= 0.0 && d <= 1.0) return d;
    }
    return 0.05;
  }();
  return v;
}

// The stop loss's window (gains averaged before the gate may close):
// SONICBOOM_SPEC_STOPLOSS_WINDOW, 2..64, default 8. Tuning knob only; the
// realized gain it averages is unchanged.
static size_t spec_stoploss_window() {
  static const size_t v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_STOPLOSS_WINDOW");
    if (e && *e) {
      const long n = std::strtol(e, nullptr, 10);
      if (n >= 2 && n <= long(SpecStopLoss::kMaxN)) return size_t(n);
    }
    return SpecStopLoss::kDefaultN;
  }();
  return v;
}

// Part 2: the closed gate's shadow cadence. Every closed iteration asks the
// drafter and scores the proposal, which is a host table read in front of the
// plain step; a workload whose proposals are nowhere near the break-even pays
// that read for nothing. After kShadowSteps iterations without reaching
// kShadowSparseBelow of the opening threshold, the shadow asks only every
// kShadowSparseEvery-th step, and returns to asking every step as soon as a
// sampled proposal reaches kShadowDenseAbove (three quarters of the way to
// opening). A forced-closed measurement run skips the shadow entirely, so its
// cell is the plain path.
constexpr uint64_t kShadowSteps = 256;
constexpr uint64_t kShadowSparseEvery = 8;
constexpr double kShadowSparseBelow = 0.5;
constexpr double kShadowDenseAbove = 0.75;

// The closed gate scores a held proposal against the plain path's own emitted
// tokens, one position per plain step. A long proposal (up to the full cap)
// would hold the round open for that many steps and record a call-end
// cut-short, so only the first kShadowEvalCap positions are scored: a prefix
// that matches all of them is a right-censored full run of kShadowEvalCap (the
// continuation reached at least that far), recorded as (cap, cap). This bounds
// the shadow horizon without biasing the estimate — the censoring-aware
// estimator reads a full run as "at least this long", not "rejected here".
constexpr uint32_t kShadowEvalCap = 8;

// SONICBOOM_SPEC_FORCE_CLOSED=1 (test seam): keep the gate closed for the whole
// process and take the plain step. The cell must equal `off` within noise; the
// shadow is skipped (no proposal, no price, no device timing), so a
// forced-closed run pays nothing for the policy.
static bool spec_force_closed() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_FORCE_CLOSED");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}

// The realized-gain stop loss is SpecStopLoss (plan.h): the mean of the last
// eight verifies' measured gain closes the gate for B plain steps (32, doubling
// per consecutive close to 1024), and a window at or above 1.1 reopens it on
// the 32-step budget. The gate also never prices from load-time anchors alone:
// every step's own device time and the pool's movement keep the curve current.

// Cross-call evidence is capped to the most recent verified rounds: enough to
// carry a workload's hazards from one turn to the next, small enough that a
// different workload in the same process (a coding request followed by chat)
// is corrected within a few verifies instead of only after the whole 64-round
// window has turned over.
constexpr size_t kSpecEvidenceCarry = 16;

// The first rounds of a session verify shallow. With no observation at all
// the gate has only the neutral hazard prior (every position half a token),
// which on a mixture-of-experts recipe prices the deepest length as the best
// buy; the first verify then pays the deepest price to learn a lesson that a
// shallow verify teaches as well (whether these proposals survive, and what a
// verify really costs against the movement model). Once three rounds exist
// the drafter-confidence buckets price the lengths they know.
constexpr int64_t kSpecFirstDepth = 5;

// Online refinement of the verify cost curve.
//
// The load anchors price five lengths once; every real step then contributes a
// measured device time for its own k. A reading is taken with events recorded
// around the captured replay on the program's own stream and read back without
// waiting — the step's own token readback has already drained it — so
// refinement adds no synchronization. Readings are kept per cost-record
// identity (model shape, context class, verify kernel build) in a ring of the
// last 16; once a ring holds three observations its median replaces the anchor
// for that k, and the medians are written back to the cost record when the
// session is freed.
struct SpecCostRing {
  static constexpr int kN = 16;
  std::array<double, kN> v{};
  int n = 0;
  int next = 0;
  void push(double ms) {
    v[size_t(next)] = ms;
    next = (next + 1) % kN;
    if (n < kN) ++n;
  }
  bool median(double* out) const {
    if (n < 3) return false;
    std::array<double, kN> c = v;
    std::sort(c.begin(), c.begin() + n);
    *out = c[size_t(n / 2)];
    return true;
  }
};

static std::mutex g_spec_cost_mutex;
// Keyed by the cost record's identity, so a refined median is applied to
// exactly the record (and the calls) it was measured for.
static std::map<std::string,
                std::array<SpecCostRing, size_t(SpecLengthPolicy::kMax) + 1>>
    g_spec_cost_rings;

static std::string spec_cost_identity(const Gemma4Model& m, uint64_t n_ctx) {
  std::string key = spec_cost_cache_key(
      m.config.arch == ModelArch::Gemma4 ? "gemma4" : "qwen2",
      m.config.embedding_length, n_ctx);
  // The verify path is part of what a price means: reckless prices the prefill
  // kernels, every other mode the decode-dealt verify set. Sharing one record
  // would price one path from the other's timings, so the mode is in the key.
  if (spec_mode() == SpecMode::Reckless) key += "|vm=reckless";
  return key;
}

// One observed step time (ms) for length k.
static void spec_note_step_ms(const Gemma4Model& m, uint64_t n_ctx, int k,
                              double ms) {
  if (!(ms > 0.0) || k < 0 || k > SpecLengthPolicy::kMax) return;
  std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
  g_spec_cost_rings[spec_cost_identity(m, n_ctx)][size_t(k)].push(ms);
}

// The refined median for k in µs, when the ring holds enough observations.
static bool spec_refined_cost_us(const Gemma4Model& m, uint64_t n_ctx, int k,
                                 double* us) {
  std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
  const auto it = g_spec_cost_rings.find(spec_cost_identity(m, n_ctx));
  if (it == g_spec_cost_rings.end()) return false;
  double ms = 0.0;
  if (!it->second[size_t(k)].median(&ms)) return false;
  *us = ms * 1000.0;
  return true;
}

// Replace k's anchor/interpolated price with the refined median, if any, for
// one length (called after each real step it prices).
static void spec_refine_cost(const Gemma4Model& m, uint64_t n_ctx,
                             SpecLengthPolicy& p, int k) {
  double us = 0.0;
  if (spec_refined_cost_us(m, n_ctx, k, &us)) p.cost_us[size_t(k)] = us;
  // One freshly measured point, one re-projection: the live curve the policy
  // prices from is always non-decreasing.
  spec_costs_isotonic(p.cost_us);
}

// Fold every refined median into a whole curve (call start).
static void spec_apply_refined_costs(
    const Gemma4Model& m, uint64_t n_ctx,
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& cost_us) {
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    double us = 0.0;
    if (spec_refined_cost_us(m, n_ctx, k, &us)) cost_us[size_t(k)] = us;
  }
  // Medians are independent samples; the merged curve must still be
  // non-decreasing before the policy prices lengths from it.
  spec_costs_isotonic(cost_us);
}

// The warm-up measures c(k) once per (model shape, context class, verify
// kernel identity) on this GPU: k = 0..min(7, room) in turn, each iteration
// timed whole (the second pass at each k: the first absorbs that row count's
// runtime construction and capture). The costs are cached in the autotune cache
// under "spec-length"; later runs load them and skip the warm-up. The key
// carries the context class and the kernel/dispatch fingerprint, so a record is
// only reused by the same verify implementation at the same KV scale; a
// structurally invalid record (unit error, corrupt) is discarded instead of
// priced, while a noisy dip inside an otherwise plausible record is projected
// onto the monotone cone instead of discarding the whole measurement.
// Part 2: the load-time break-even table, one diagnostic line per curve. The
// numbers are c(k)/c(0) - 1: the accepted tokens each length must add before
// it pays for itself. They are what the closed gate's opening is measured
// against, so a diagnostic run can read the bar the workload had to clear.
static void spec_log_breakeven(const SpecLengthPolicy& p) {
  if (!spec_diag_enabled() || !(p.cost_us[0] > 0.0)) return;
  std::fprintf(stderr, "[spec-breakeven] c0=%.0f", p.cost_us[0]);
  for (int k = 1; k <= SpecLengthPolicy::kMax; ++k) {
    if (!(p.cost_us[size_t(k)] > 0.0)) continue;
    std::fprintf(stderr, " L%d=%.2f", k,
                 spec_break_even(std::span<const double>(p.cost_us.data(),
                                                        p.cost_us.size()),
                                 p.cost_us[0], k));
  }
  std::fprintf(stderr, "\n");
}

// Defined with the set below (fill the lengths a budget did not reach).
std::array<double, size_t(SpecLengthPolicy::kMax) + 1> spec_interpolate_costs(
    const std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& known);

static void spec_policy_init(const Gemma4Model& m, uint64_t n_ctx,
                             SpecLengthPolicy& p) {
  if (!tune::enabled()) return;
  p.key = spec_cost_identity(m, n_ctx);
  const std::map<std::string, int> cached =
      tune::lookup("spec-length", p.key, tune::build_fingerprint_key());
  std::array<double, SpecLengthPolicy::kMax + 1> read{};
  size_t measured = 0;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    const auto it = cached.find("c" + std::to_string(k));
    if (it != cached.end() && it->second > 0) {
      read[size_t(k)] = double(it->second);
      ++measured;
    }
  }
  // A record written by a call that ran out of room holds only the anchors
  // its warm-up reached. The store interpolates the curve before writing, but
  // an older record predates that, and the write-once rule then refuses to
  // complete it — so the complete-record test here re-measured the band on
  // every call from such a record. Two measured anchors are as much as the
  // store itself needs to price every length (linear between anchors, the
  // last segment's slope past the deepest), so the record is used as it
  // stands; only a record that cannot form a curve, or one whose curve is
  // implausible (unit error, corrupt), is measured again.
  std::array<double, SpecLengthPolicy::kMax + 1> curve =
      spec_interpolate_costs(read);
  if (measured < 2 || !(read[0] > 0.0) || !spec_cost_record_valid(curve)) {
    p.warm_next = 0;
    return;
  }
  p.cost_us = curve;
  if (measured < size_t(SpecLengthPolicy::kMax) + 1 && spec_diag_enabled())
    std::fprintf(stderr, "[spec-cost] anchors=%zu of %zu (interpolated)\n",
                 measured, size_t(SpecLengthPolicy::kMax) + 1);
  // Measurements this process already refined override their anchors.
  spec_apply_refined_costs(m, n_ctx, p.cost_us);
  spec_log_breakeven(p);
}

static void spec_policy_store(const SpecLengthPolicy& p) {
  std::map<std::string, int> values;
  // The warm-up measures the anchor band only; the lengths between anchors are
  // filled by interpolation and the whole curve projected onto the monotone
  // cone, so the stored record is complete on its measured anchors. A run that
  // ended mid warm-up stores what it reached the same way. (The live policy
  // keeps refining its measured anchors from each request's own verifies —
  // spec_refine_cost — so a stored anchor is a starting point, not a verdict.)
  auto cost_us = spec_interpolate_costs(p.cost_us);
  if (!(cost_us[0] > 0.0)) return;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    if (cost_us[size_t(k)] > 0.0) {
      values["c" + std::to_string(k)] =
          std::max(1, int(std::lround(cost_us[size_t(k)])));
    }
  }
  if (values.empty()) return;
  const long long fp = tune::build_fingerprint_key();
  values["k"] = int(fp);
  tune::store("spec-length", p.key, values, fp);
}

// Fold the process's refined medians into the stored cost records. Called
// when a session is freed, so the next process starts from the curve this one
// measured. The record identity carries the kernel fingerprint, so a rebuilt
// verify kernel never inherits a price; every context class of this model shape
// is flushed (the refined value exists only where this process really ran that
// length at that class).
static void spec_flush_refined_costs(const Gemma4Model& m) {
  if (!tune::enabled()) return;
  const std::string prefix =
      std::string("v3|") +
      (m.config.arch == ModelArch::Gemma4 ? "gemma4" : "qwen2") + "|e" +
      std::to_string(m.config.embedding_length) + "|ctx=";
  std::vector<std::pair<std::string,
                        std::array<double, size_t(SpecLengthPolicy::kMax) + 1>>>
      ready;
  {
    std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
    for (const auto& [key, rings] : g_spec_cost_rings) {
      if (key.compare(0, prefix.size(), prefix) != 0) continue;
      std::array<double, size_t(SpecLengthPolicy::kMax) + 1> us{};
      bool any = false;
      for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
        double ms = 0.0;
        if (rings[size_t(k)].median(&ms)) {
          us[size_t(k)] = ms * 1000.0;
          any = true;
        }
      }
      if (any) ready.emplace_back(key, us);
    }
  }
  for (const auto& [key, us] : ready) {
    const std::map<std::string, int> cached =
        tune::lookup("spec-length", key, tune::build_fingerprint_key());
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1> curve{};
    bool any = false;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
      double v = us[size_t(k)];
      if (!(v > 0.0)) {
        const auto it = cached.find("c" + std::to_string(k));
        if (it != cached.end() && it->second > 0) v = double(it->second);
      }
      if (v > 0.0) {
        curve[size_t(k)] = v;
        any = true;
      }
    }
    if (!any) continue;
    // Refined medians and the record's own anchors are independent samples:
    // project the merged curve before it becomes the next process's anchor.
    spec_costs_isotonic(curve);
    std::map<std::string, int> values;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
      if (curve[size_t(k)] > 0.0)
        values["c" + std::to_string(k)] =
            std::max(1, int(std::lround(curve[size_t(k)])));
    }
    if (values.empty()) continue;
    // Refinement never replaces the build's first record: the file the first
    // process wrote is the record every later process reads.
    const long long fp = tune::build_fingerprint_key();
    values["k"] = int(fp);
    tune::store("spec-length", key, values, fp);
  }
}

// 4b: the load-time cost curve.
//
// The curve used to be measured inside the first generation call: every draft
// length it prices cost two timed iterations at the head of the stream, so the
// first request's first token carried the whole warm-up and its early iterations
// ran forced drafts. It is measured here instead — at load, on synthetic rows,
// before any request — and stored under the same "spec-length" record the
// policy already reads, so a generation call starts with every length priced.
//
// One iteration is timed whole (staging, launch, sync, readback), exactly the
// span the policy's own measurement covers. Each length gets kWarmCostReps
// untimed passes (the first absorbs the row count's graph build and capture)
// and kWarmTimedReps timed ones; the median is the price. The whole measurement
// runs inside the load budget (a length is not entered when its repetitions
// cannot fit), so the lengths it does not reach are interpolated (see
// spec_interpolate_costs) — which is why the order below matters: a budget stop
// must leave a curve that is usable at both ends, not one anchored where the
// measurement happened to stop.
constexpr int kWarmCostReps = 1;
constexpr int kWarmTimedReps = 3;
constexpr double kSpecCostLoadBudgetMs = 4000.0;
// A routed-expert verify streams the union of the experts its rows select, so
// c(k) grows toward 10-25x a plain step and the band's deep knots cost far more
// than a dense recipe's. Those are exactly the prices the gate weighs against
// the plain-step cost, so a routed recipe's measurement gets a larger budget
// and is priced through the range where a deep verify could still pay; the
// record is cached per build, so this is a once-per-build cost, never a
// per-request one. (Measured on Qwen3.6 35B-A3B, pool 2048 MB: the full band
// needs ~15 s, the decision-relevant part through k = 31 ~7.7 s.)
constexpr double kSpecCostLoadBudgetMoeMs = 8000.0;
// The verify set's share of that budget: its graph builds and its
// warm-ups/captures are paid within this share, the rest belongs to the cost
// curve. Every row count the verify step can reach (2..kMaxVerifyRows) is
// warmed and captured here, so no build and no capture can move into a request.
constexpr double kSpecVerifySetBudgetMs = 4000.0;
// The load anchors: one plain step and the widths that put a knot at the head,
// at both ends of the useful range, and on every verify row bucket the policy
// can reach. The lengths between anchors are interpolated here and refined
// online from real steps (spec_note_step_ms), so the load measurement pays for
// shape, not coverage.
//   - 0 and 1 anchor the head. A 2-row verify costs more than twice a plain
//     step (the fixed per-verify cost dominates), so interpolating the head
//     from c(0) underprices k = 1 and makes the policy spend verifies that
//     cannot pay.
//   - 3 sits on the head's flat stretch, 7 on the linear part, 15 at the first
//     bucket boundary.
//   - 23, 31, 47 and 63 end the 24/32/48/64-row buckets. Verify cost is not
//     linear across the bucket boundaries (the 24-row bucket costs more than
//     the 7..15 slope extrapolates), so the tail is measured rather than
//     extrapolated.
constexpr int64_t kSpecCostBand[] = {0, 1, 3, 7, 15, 23, 31, 47, 63};

// The next anchor length the request-side warm-up still has to measure, or -1
// when the band is done. The warm-up measures the anchors and interpolation
// prices the lengths between them: measuring every integer length put 64
// builds and 128 verify iterations in one request — more than a request's
// token budget — so on a mixture-of-experts recipe the warm-up never finished,
// its partial record never read as complete, and every call paid it again at
// 10-25 plain steps per verify (Part 1a, measured).
static int64_t spec_warm_step(int64_t k) {
  for (int64_t b : kSpecCostBand)
    if (b > k) return b;
  return -1;
}
// Allowance for a length whose row count has not been built yet: the first
// pass builds the graph and captures it before it can be timed.
constexpr double kSpecCostCaptureMs = 300.0;
// The device memory the load's verify-set warm-up leaves free. Warming every
// width claims pooled buffers for the life of the process; with a large session
// cache resident (e.g. a 32k-token prefill) the whole envelope can leave less
// free memory than one prefill segment needs, and the prefill then fails to
// allocate its own scratch. The warm stops at this floor, and a price pass that
// would execute an unwarmed width waits for a later call instead.
constexpr uint64_t kVerifyWarmHeadroomBytes = 512ull << 20;

// The highest position the session's set can hold. A pruned set (storage
// pruning: `capacity` pages) stops below n_ctx; a full set reaches it. Writes
// are bounded here; the launches and capture keys stay on n_ctx, so a position
// below the limit lands in the same slot a full set would use.
static uint64_t kv_position_limit(const planner::KvCacheSession& session) {
  return session.capacity == 0
             ? session.n_ctx
             : std::min(session.n_ctx, session.capacity);
}

// The row buckets and the two bucket lookups are defined with the verify
// runtime below; the cost curve and the speculative loop ask which bucket a
// length's launch takes before that definition is in scope.
static int verify_bucket_of(int rows);
static int verify_bucket_at_most(int rows);
// The widest width the session's verify set will serve (0 when no set exists).
// Defined with the set below; the pricing loop and the speculative loop read it
// so neither asks for a width the load had to trim under memory pressure.
static int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
                              const planner::KvCacheSession& session);
// Whether the session's set already holds a width's runtime (no build).
static bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
                            const planner::KvCacheSession& session);
// Whether a width was built and discarded for lack of headroom (no rebuild).
static bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
                           const planner::KvCacheSession& session);
// Whether a price pass may execute a step of `rows` rows right now: true when
// the load warmed its runtime (a replay allocates nothing) or the device has
// the headroom an unwarmed runtime would claim.
static bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
                             const planner::KvCacheSession& session);
// Whether this recipe's verify widths are warmed and captured at load (see the
// definition with the set below). A recipe that cannot be warmed builds each
// width lazily, when a verify first reaches it.
static bool verify_capturable(const Gemma4Model& m);

// Fill the lengths the budget did not reach from the ones it did: linear
// between measured points, and past the deepest measured point the last
// segment's slope. Verify cost is close to linear in row count (every row
// repeats the same weight read), so an extrapolated tail is a good estimate
// rather than a guess. The filled curve is then projected onto the monotone
// cone: a noisy median must not price a longer verify below a shorter one.
std::array<double, size_t(SpecLengthPolicy::kMax) + 1> spec_interpolate_costs(
    const std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& known) {
  constexpr int n = int(SpecLengthPolicy::kMax) + 1;
  auto c = known;
  std::vector<int> idx;
  idx.reserve(size_t(n));
  for (int k = 0; k < n; ++k)
    if (known[size_t(k)] > 0.0) idx.push_back(k);
  if (idx.size() >= 2) {
    size_t lo = 0;
    for (int k = 0; k < n; ++k) {
      if (known[size_t(k)] > 0.0) continue;
      while (lo + 1 < idx.size() && idx[lo + 1] < k) ++lo;
      if (idx[lo] > k) {
        c[size_t(k)] = known[size_t(idx[lo])];  // below the first measured
      } else if (lo + 1 == idx.size()) {
        const int a2 = idx[idx.size() - 2];
        const int a1 = idx[idx.size() - 1];
        const double slope =
            (known[size_t(a1)] - known[size_t(a2)]) / double(a1 - a2);
        c[size_t(k)] = known[size_t(a1)] + slope * double(k - a1);
      } else {
        const int a = idx[lo];
        const int b = idx[lo + 1];
        const double t = double(k - a) / double(b - a);
        c[size_t(k)] = known[size_t(a)] + t * (known[size_t(b)] - known[size_t(a)]);
      }
    }
  }
  // The independent medians at the knots are noisy in both directions; the
  // projection makes the whole curve non-decreasing without moving a point
  // that already is.
  spec_costs_isotonic(c);
  return c;
}

// The curve is measured from the verify runtimes, which are otherwise built
// only for modes that verify. Pricing sets this for the duration of the
// measurement, so a process whose mode never verifies can still seed the
// record: the curve is written once per build and every later process, of any
// mode, reads it as is.
static thread_local bool g_spec_pricing = false;
static void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                            const planner::KvCacheSession& session);

// Measure c(k) for k = 0..kSpecMaxDrafts on synthetic rows and store the curve.
// Reckless verifies through the prefill path, so it is never priced here. Every
// other mode prices an incomplete record, including the off mode, whose verify
// runtimes exist only for the measurement: the record belongs to the build, so
// it must not matter which process happens to write it first. A complete,
// structurally valid record is reused as-is, but the runtime warm-up below
// runs either way: it is what keeps the first request free of a first-use
// graph build, not part of pricing.
static void spec_measure_cost_curve(const Gemma4Model& m, uint64_t n_ctx,
                                    DecodeRuntime& rt,
                                    planner::KvCacheSession& session) {
  if (!tune::enabled()) return;
  // Reckless verifies through the prefill path, whose price is a different
  // measurement; the decode-dealt curve is not used there.
  if (spec_mode() == SpecMode::Reckless) return;
  if (!session.caches || session.cache_id == 0) return;

  // A recipe with recurrent state is priced too, and nothing it prices may
  // advance the state: a verify runs tentatively and is resolved (dropped)
  // after each pass, and every k = 0 pass snapshots the committed state first
  // and restores it after, so a price leaves the session where it found it.
  const bool recurrent = model_has_recurrent_state(m);
  std::shared_ptr<planner::StateSetDev> price_states;
  std::vector<planner::GdnStateSnapshot> price_snap;
  if (recurrent) {
    price_states = rt.cuda->states();
    if (!price_states || price_states->size() == 0) return;
  }

  // The depth the curve is measured at: bounded, so the whole curve fits the
  // load budget. What the policy compares across lengths is the curve's shape,
  // and the attention term grows with depth for c(0) and c(k) alike. The rows
  // the measurement writes are rows the first prefill overwrites before any
  // attention extent reaches them (the same argument as the V2 probe's rows).
  // A recurrent verify scans from its state's committed position, so that is
  // where the curve is measured; at load it is the prompt's boundary.
  uint64_t pos =
      n_ctx > uint64_t(planner::kMaxVerifyRows)
          ? std::min<uint64_t>(n_ctx - uint64_t(planner::kMaxVerifyRows), 512)
          : 0;
  if (recurrent) pos = price_states->pos();
  // A real verify feeds distinct tokens, and on a mixture-of-experts recipe the
  // union of the experts those rows route to — not the row count alone — is
  // what its weight streaming pays for. Identical rows would route every row
  // to the same experts and price c(k) far below what the first real verify
  // costs (measured: a 46-row verify priced at 1.9x the plain step cost 70x
  // it). The synthetic rows are spread deterministically over the vocabulary
  // so the union grows with k, the way an accepted draft run's does.
  std::vector<uint64_t> feed(size_t(planner::kMaxVerifyRows));
  {
    const uint64_t span =
        m.config.vocab_size > 2 ? uint64_t(m.config.vocab_size) - 1 : 1;
    for (size_t i = 0; i < feed.size(); ++i)
      feed[i] = 1 + (uint64_t(i) * 997 + 13) % span;
  }
  std::vector<int64_t> out(size_t(planner::kMaxVerifyRows), -1);

  // Warm-up: build every verify row count the policy can reach and capture the
  // anchors, so the first request's bootstrap and any later length choice find
  // their graph already built. Paying that in a request would put 100-300 ms of
  // graph work inside decode steps (the bootstrap's verify runs before the
  // first token). Load owns that one-time cost instead; the set is keyed by the
  // session cache, so later calls at the same context size reuse it.

  SpecLengthPolicy p;
  p.key = spec_cost_identity(m, n_ctx);
  const std::map<std::string, int> cached =
      tune::lookup("spec-length", p.key, tune::build_fingerprint_key());
  bool complete = true;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    const auto it = cached.find("c" + std::to_string(k));
    if (it != cached.end() && it->second > 0)
      p.cost_us[size_t(k)] = double(it->second);
    else
      complete = false;
  }
  if (complete && spec_cost_record_valid(p.cost_us)) return;

  struct PricingScope {
    bool prev = g_spec_pricing;
    PricingScope() { g_spec_pricing = true; }
    ~PricingScope() { g_spec_pricing = prev; }
  } pricing_scope;
  tune::trace_event("measure", "spec-length", p.key,
                    spec_kernel_fingerprint(), __builtin_FUNCTION());

  // Build the verify runtimes the curve is measured on outside the cost budget,
  // exactly as a verifying mode's load does. In the verifying modes the load
  // warm-up has already built them (a no-op here); this call covers the off
  // mode, whose set exists only because the record has to be priced once per
  // build, and any caller that did not warm. It is a one-time session cost, not
  // a curve measurement: inside the budget below, a mixture-of-experts recipe's
  // ~19 graph builds spend most of it and the tail is priced by extrapolation
  // from a two-point curve.
  //
  // A recipe whose widths are built lazily (routed experts, recurrent state,
  // decode graph disabled) is not priced here at all: building the envelope at
  // load costs device memory this load cannot give back, and the policy prices
  // those widths from the verifies a request actually runs.
  const bool capturable = verify_capturable(m);
  if (capturable)
    (void)verify_priceable(m, n_ctx, int(SpecLengthPolicy::kMax) + 1, session);

  const bool replay_ok =
      rt.prog && rt.cuda->capture_resources_ok(session.cache_id);
  const auto plain_us = [&]() -> double {
    // A plain step commits a recurrent state; the price must not, so the
    // committed states are saved first and restored after (outside the timer).
    if (recurrent) {
      price_snap.clear();
      for (size_t i = 0; i < price_states->size(); ++i)
        price_snap.push_back(price_states->save_slot(i));
    }
    // The embedding reads its token from the persistent device slot (not the
    // host graph input), and a runtime without a captured graph has not seeded
    // that slot yet: a fresh runtime's slot is fresh zeroed memory, a rebuilt
    // session's is recycled pool memory. Seed it before the step so the price
    // feeds the same first token on every session.
    if (!rt.cuda->seed_token(feed[0])) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    double us = -1.0;
    // The plain step is priced on the same first token the verify's first row
    // feeds, so the two prices route to the same expert set.
    if (greedy_step(rt, feed[0], pos, replay_ok, [] {}) >= 0)
      us = std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - t0)
               .count();
    if (recurrent) {
      for (size_t i = 0; i < price_states->size(); ++i)
        if (!price_states->restore_slot(i, price_snap[i])) return -1.0;
    }
    return us;
  };
  // The decode runtime builds some of its machinery on the first step; pay that
  // once here, before the clock, so the budget measures prices. The step writes
  // one KV row at `pos`, which is a row the prefill overwrites (same argument
  // as `pos` above), and a recurrent state is restored around it.
  (void)plain_us();

  const double budget_ms = model_has_routed_experts(m)
                               ? kSpecCostLoadBudgetMoeMs
                               : kSpecCostLoadBudgetMs;
  const auto t_load = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t_load)
        .count();
  };
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> known{};
  int measured = 0;
  double last_us = 0.0;  // the previous knot's median (projection input)
  for (int64_t k : kSpecCostBand) {
    if (k > int64_t(SpecLengthPolicy::kMax)) continue;
    // The whole envelope is priced, not only the lengths this process's cap
    // can reach: the record belongs to the build, and a later process with a
    // different cap must read it rather than price the lengths it adds.
    // No room for this length's bucket (its rows plus the padding the graph
    // writes).
    const int bucket = verify_bucket_of(int(k) + 1);
    if (bucket == 0 || pos + uint64_t(bucket) > n_ctx) continue;
    // A length whose runtime the load did not warm allocates its buffers on
    // this pass. When the warm stopped at the memory floor, that is exactly
    // the allocation that must not happen: leave the knot to interpolation.
    // A recipe whose widths are built lazily is not priced past k = 0 here.
    if (k != 0 &&
        (!capturable || !verify_priceable(m, n_ctx, int(k) + 1, session)))
      continue;
    // The budget is checked before a length is started and before its timed
    // passes: a length whose build would overrun it is abandoned rather than
    // priced from a partial sample. The projection stops a whole length from
    // being entered when its repetitions cannot fit; the in-loop check below
    // covers the case where the estimate was too optimistic.
    if (measured >= 2) {
      const double est_ms =
          double(kWarmCostReps + kWarmTimedReps) * last_us / 1000.0 +
          kSpecCostCaptureMs;
      if (elapsed_ms() + est_ms > budget_ms) break;
    }
    const size_t rows = size_t(k) + 1;
    std::vector<double> samples;
    samples.reserve(size_t(kWarmTimedReps));
    bool ok = true;
    for (int i = 0; i < kWarmCostReps + kWarmTimedReps; ++i) {
      if (i == kWarmCostReps && measured >= 2 &&
          elapsed_ms() >= budget_ms) {
        ok = false;
        break;
      }
      double us = -1.0;
      if (k == 0) {
        us = plain_us();
      } else {
        const auto t0 = std::chrono::steady_clock::now();
        if (verify_step_spine_cuda(
                m, std::span<const uint64_t>(feed.data(), rows), pos, session,
                std::span<int64_t>(out.data(), rows)))
          us = std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
        // A price is a repeat of the same rows at the same position: the
        // tentative recurrent scans are dropped, never committed.
        if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      }
      if (us < 0.0) {
        ok = false;
        break;
      }
      if (i >= kWarmCostReps) samples.push_back(us);
    }
    if (!ok) continue;  // this length cannot run: leave it to interpolation
    std::sort(samples.begin(), samples.end());
    known[size_t(k)] = samples[samples.size() / 2];
    last_us = known[size_t(k)];
    ++measured;
    if (spec_diag_enabled())
      std::fprintf(stderr, "[spec-cost] knot k=%lld us=%.0f elapsed=%.0fms\n",
                   (long long)k, known[size_t(k)], elapsed_ms());
  }
  if (spec_diag_enabled()) {
    // The measured points and the budget they consumed, so a diagnostic run can
    // tell a priced length from an interpolated one.
    std::fprintf(stderr, "[spec-cost] n=%d load=%.0fms budget=%.0fms",
                 measured, elapsed_ms(), budget_ms);
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k)
      if (known[size_t(k)] > 0.0)
        std::fprintf(stderr, " c%d=%.0f", k, known[size_t(k)]);
    std::fprintf(stderr, "\n");
  }
  if (measured < 2) return;  // nothing to anchor a curve on: warm up as before
  p.cost_us = spec_interpolate_costs(known);
  if (!spec_cost_record_valid(p.cost_us)) return;
  spec_policy_store(p);
}

// Per-session evidence store. The cost model is cached per (model shape,
// context class, verify kernel identity); the acceptance evidence is a
// property of one conversation's workload, so it lives on the session that
// measured it. Every generation call on the same session then starts from the
// hazards that session already observed instead of paying the bootstrap again
// (on a multi-turn trace that is three extra verifies per turn), while a
// different session — a concurrent conversation — is never steered by another
// conversation's acceptance. The store keeps the same bounded window the
// policy uses and only holds rounds this session actually verified.
struct SpecEvidenceSlot {
  std::array<uint32_t, SpecLengthPolicy::kWindow> proposed{};
  std::array<uint32_t, SpecLengthPolicy::kWindow> accepted{};
  size_t next = 0;
  size_t count = 0;
  // The rest of what the live gate learned on this session: the per-bucket
  // hazard windows, the measured-over-predicted cost ratios, the per-band
  // plain and verify timings, and the realized-gain stop loss. A turn verifies
  // a handful of times, so a stop loss that reset every call could never see
  // its eight-sample window; carried on the session it watches the requests
  // the way the cache and the hazards already do. The plain/verify timings are
  // measurements of this conversation's own steps at this depth, not the
  // stored anchors, so carrying them carries no load-time price.
  std::array<std::array<uint32_t, SpecLengthPolicy::kBucketWindow>,
             SpecLengthPolicy::kBuckets> b_proposed{};
  std::array<std::array<uint32_t, SpecLengthPolicy::kBucketWindow>,
             SpecLengthPolicy::kBuckets> b_accepted{};
  std::array<size_t, SpecLengthPolicy::kBuckets> b_count{};
  std::array<double, SpecLengthPolicy::kBuckets> bucket_gain{};
  std::array<uint64_t, SpecLengthPolicy::kBuckets> bucket_gain_n{};
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> ratio{};
  double ratio_all = 0.0;
  std::array<double, SpecLengthPolicy::kBands> t_plain_us{};
  std::array<std::array<double, SpecLengthPolicy::kBands>,
             size_t(SpecLengthPolicy::kMax) + 1> t_verify_us{};
  // Part 2's host-wall ledger: the plain-step wall a verify's gain is measured
  // against and the per-length verify walls. Measurements of this
  // conversation's own steps, so they carry like the band timings.
  double w_plain_us = 0.0;
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> w_verify_us{};
  SpecStopLoss loss;
  // The censoring-aware continuation evidence and the gate's open state. Carried
  // so a reused KV slot serves consecutive stateless turns (code-edit) without
  // re-paying cold start; decayed, not dropped, on a non-continuing request.
  SpecCensorEst censor;
  std::array<SpecCensorEst, SpecLengthPolicy::kBuckets> b_censor{};
  bool gate_open = false;
};

// The session's slot, created on first use.
static SpecEvidenceSlot& spec_evidence_slot(planner::KvCacheSession& session) {
  if (!session.spec_evidence)
    session.spec_evidence = std::make_shared<SpecEvidenceSlot>();
  return *static_cast<SpecEvidenceSlot*>(session.spec_evidence.get());
}

// Load this session's observations from earlier calls. Returns true when the
// window already holds enough verified rounds to skip the bootstrap.
static bool spec_evidence_load(planner::KvCacheSession& session,
                               SpecLengthPolicy& p) {
  if (!session.spec_evidence) return false;
  const SpecEvidenceSlot& s =
      *static_cast<const SpecEvidenceSlot*>(session.spec_evidence.get());
  // Copy the most recent rounds in chronological order, capped.
  const size_t n = std::min(s.count, kSpecEvidenceCarry);
  const size_t begin =
      (s.next + SpecLengthPolicy::kWindow - n) % SpecLengthPolicy::kWindow;
  p.obs_count = 0;
  p.obs_next = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t idx = (begin + i) % SpecLengthPolicy::kWindow;
    p.proposed[p.obs_next] = s.proposed[idx];
    p.accepted[p.obs_next] = s.accepted[idx];
    p.obs_next = (p.obs_next + 1) % SpecLengthPolicy::kWindow;
  }
  p.obs_count = n;
  p.b_proposed = s.b_proposed;
  p.b_accepted = s.b_accepted;
  p.b_count = s.b_count;
  p.bucket_gain = s.bucket_gain;
  p.bucket_gain_n = s.bucket_gain_n;
  p.ratio = s.ratio;
  p.ratio_all = s.ratio_all;
  p.t_plain_us = s.t_plain_us;
  p.t_verify_us = s.t_verify_us;
  p.w_plain_us = s.w_plain_us;
  p.w_verify_us = s.w_verify_us;
  p.censor = s.censor;
  p.b_censor = s.b_censor;
  // The stop-loss window is the session's; its tuning (the window length) is
  // this process's.
  const size_t window = p.loss.window;
  p.loss = s.loss;
  p.loss.window = window;
  // The gate's open state carries only while the stop loss is not closed and
  // the forced-closed knob is off.
  p.gate_open = s.gate_open && !p.loss.closed() && !spec_force_closed();
  return s.count >= kSpecBootstrapObs || s.censor.obs >= kSpecBootstrapObs;
}

static void spec_evidence_store(planner::KvCacheSession& session,
                                const SpecLengthPolicy& p) {
  SpecEvidenceSlot& s = spec_evidence_slot(session);
  s.proposed = p.proposed;
  s.accepted = p.accepted;
  s.next = p.obs_next;
  s.count = p.obs_count;
  s.b_proposed = p.b_proposed;
  s.b_accepted = p.b_accepted;
  s.b_count = p.b_count;
  s.bucket_gain = p.bucket_gain;
  s.bucket_gain_n = p.bucket_gain_n;
  s.ratio = p.ratio;
  s.ratio_all = p.ratio_all;
  s.t_plain_us = p.t_plain_us;
  s.t_verify_us = p.t_verify_us;
  s.w_plain_us = p.w_plain_us;
  s.w_verify_us = p.w_verify_us;
  s.loss = p.loss;
  s.censor = p.censor;
  s.b_censor = p.b_censor;
  s.gate_open = p.gate_open && !p.loss.closed();
}

// Decay a KV session's speculative acceptance evidence on a non-continuing
// request (topic/file change on a reused KV slot), without discarding its
// measured step timings or forcing a full cold start. The continuation
// estimate halves, the per-bucket estimates halve with their sample counts,
// and the stop-loss window clears. `gate_open` survives unless the stop loss
// has closed, so a reused slot serves consecutive stateless code-edit turns
// without re-paying cold start while old-topic evidence fades.
void spec_session_decay(planner::KvCacheSession& session) {
  if (!session.spec_evidence) return;
  auto& s = *static_cast<SpecEvidenceSlot*>(session.spec_evidence.get());
  s.censor.decay(0.5);
  for (size_t b = 0; b < SpecLengthPolicy::kBuckets; ++b) {
    s.b_censor[b].decay(0.5);
    s.bucket_gain_n[b] /= 2;
  }
  s.loss.clear_window();
  if (s.loss.closed()) s.gate_open = false;
  // Keep s.gate_open (when not closed by stop-loss), s.ratio, s.ratio_all,
  // s.t_plain_us, s.t_verify_us, s.w_plain_us, s.w_verify_us intact: timings
  // belong to the model/device shape, and keeping gate_open lets a reused KV
  // slot serve consecutive stateless code-edit turns without re-paying cold
  // start while halving old topic evidence (a, r).
}

// Window forgetting constants for the censoring-aware estimate, sized to match
// the existing windows: the session-wide estimate forgets over the 64-round
// ring (kWindow), a bucket over its 16-round ring (kBucketWindow).
constexpr double kSpecCensorForget = 63.0 / 64.0;
constexpr double kSpecBucketForget = 15.0 / 16.0;

// Record one proposal's proposal/accept outcome into the bounded window and
// refresh the diagnostic EMA. The outcome is a real verify's, or a closed
// gate's shadow round scored against the plain path's own emissions — the
// same proposal checked against the same verifier.
static void spec_policy_observe(SpecLengthPolicy& p, size_t k, size_t accepted) {
  p.proposed[p.obs_next] = uint32_t(k);
  p.accepted[p.obs_next] = uint32_t(accepted);
  p.obs_next = (p.obs_next + 1) % SpecLengthPolicy::kWindow;
  if (p.obs_count < SpecLengthPolicy::kWindow) ++p.obs_count;
  if (k > 0) {
    p.alpha = 0.5 * p.alpha + 0.5 * (double(accepted) / double(k));
  }
  p.current_k = int64_t(k);
  // A fully accepted round extends the run that earns a deep probe; any
  // rejection (or a plain step, which never reaches here) ends it.
  if (k > 0 && accepted == k)
    ++p.full_run;
  else
    p.full_run = 0;
  ++p.since_probe;
  p.censor.observe(k, accepted, kSpecCensorForget);
}

// The expected emitted tokens at draft length k: the censoring-aware
// continuation estimate (plan.h: SpecCensorEst). A fully accepted short run is
// right-censored — it says the continuation reached at least k — and the old
// window mean read it as a sample of length k, so the gate could never learn
// that a deeper verify pays (round 22: all 32 k=3 verifies were full runs and
// the veto priced k=63 at E=4).
static double spec_policy_expected(const SpecLengthPolicy& p, int64_t k) {
  return p.censor.expected_run(k);
}

// The drafter-confidence window: a bucket with enough rounds answers for a
// proposal whose match is this long from its own rounds. The hazards are
// computed over exactly those rounds, so a bucket in which matches never
// survive yields the plain step's one token (no verify) while a bucket of
// copied blocks reaches as deep as the copy did — the mixed window's reach
// curve is used only until a bucket has evidence of its own.
static constexpr size_t kSpecBucketMin = 3;

static double spec_bucket_expected(const SpecLengthPolicy& p, int64_t k,
                                   size_t bucket) {
  const double e = spec_policy_expected(p, k);
  if (k <= 0 || bucket >= SpecLengthPolicy::kBuckets) return e;
  // A bucket whose own verifies have not paid the gate's margin keeps the
  // plain step's value: with E = 1 no length prices above breaking even, so
  // the bucket is closed even when its hazards look deep. The explore path
  // still asks the drafter at the cheapest depth, so a workload that starts
  // repeating again reopens the bucket by measuring it.
  if (p.bucket_gain_n[bucket] >= kSpecBucketMin &&
      p.bucket_gain[bucket] < 1.0 + spec_gate_margin())
    return 1.0;
  if (p.b_censor[bucket].obs < kSpecBucketMin) return e;
  return p.b_censor[bucket].expected_run(k);
}

// Record one proposal (a real verify, or a shadow-scored round) in its
// match-length bucket's window.
static void spec_bucket_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
                                size_t accepted) {
  if (bucket >= SpecLengthPolicy::kBuckets) return;
  const size_t slot = p.b_count[bucket] % SpecLengthPolicy::kBucketWindow;
  p.b_proposed[bucket][slot] = uint32_t(k);
  p.b_accepted[bucket][slot] = uint32_t(accepted);
  ++p.b_count[bucket];
  p.b_censor[bucket].observe(k, accepted, kSpecBucketForget);
}

// A closed gate's scored round is evidence like a verify's, but it chose no
// length: the open gate's hysteresis must start from a plain step, not from
// the proposal's own length.
static void spec_shadow_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
                                size_t accepted) {
  spec_policy_observe(p, k, accepted);
  spec_bucket_observe(p, bucket, k, accepted);
  p.current_k = 0;
  ++p.shadow_rounds;
}

// S4: one line per live-gate decision, so a diagnostic run can say what was
// priced and why the gate chose what it chose.
static void spec_diag_live_choice(int64_t max_k, int64_t chosen,
                                  int64_t current, double plain_us,
                                  const SpecLengthPolicy& p,
                                  std::span<const double> prices,
                                  std::span<const double> expected) {
  if (!spec_diag_enabled()) return;
  std::fprintf(stderr,
               "[spec-choice] max_k=%lld chosen=%lld current=%lld obs=%zu "
               "full_run=%llu a=%.2f r=%.2f q=%.4f t_plain=%.0f bw=%.0f "
               "hit=%.3f closed=%llu E=",
               (long long)max_k, (long long)chosen, (long long)current,
               p.obs_count, (unsigned long long)p.full_run, p.censor.a,
               p.censor.r, p.censor.q(), plain_us, p.bw_live, p.hit_rate,
               (unsigned long long)p.loss.closed_left);
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.2f", k ? "," : "", expected[size_t(k)]);
  std::fprintf(stderr, " c=");
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.0f", k ? "," : "", prices[size_t(k)]);
  std::fprintf(stderr, " r=");
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.2f", k ? "," : "", p.ratio[size_t(k)]);
  std::fprintf(stderr, "\n");
}

// Execute the program's speculative loop from (token, pos, step). One
// iteration is the program body: draft up to max_drafts tokens from the
// accepted history, then either replay the captured single decode step (the
// drafter proposed nothing) or run the row-invariant verify step over
// [last token, drafts...]; accept keeps the longest draft prefix that matches
// the verifier's per-row argmax plus the verifier's own next token; emit writes
// the accepted run, truncated at the first stop token exactly as the plain
// loop truncates; the position advances by the run's length.
//
// The sequence is bit-identical to the plain loop: by the verify step's row
// invariance, row i's argmax is the token the plain decode step at position
// L+i+1 produces, so the accepted run is the plain continuation and a rejected
// draft only discards work. `history` is the accepted token history known to
// the caller (the prompt, or empty when the prefill was not seen here); it
// seeds the drafter, and the drafter only ever proposes — acceptance is the
// verifier's decision. In `auto` mode the policy above chooses each
// iteration's draft length.
// spec-r3 measurement knobs. Both are read once; unset keeps today's
// behaviour, so neither changes the engine unless explicitly set.
static bool spec_force_plain() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_FORCE_PLAIN");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}

// Part 2a prices the policy from host wall time; the device event pair is a
// diagnostic input only, so no pair is recorded unless a diagnostic run asks
// for one. Unset keeps the diagnostic off.
static bool spec_time_steps() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_TIME_STEPS");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}

// A device buffer the pool could not serve latches CUDA's last error. The
// GGML-derived kernels return the previous error from cudaFuncSetAttribute and
// abort on it, so after a handled out-of-memory failure the error is consumed
// here. Any other error stays latched: a real fault must still be reported by
// the launch that hits it.
static void clear_cuda_oom() {
  if (cudaPeekAtLastError() == cudaErrorMemoryAllocation)
    (void)cudaGetLastError();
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

namespace {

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

} // namespace

static void draft_prefetch_layer0(const Gemma4Model& m,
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

static uint64_t run_spec_program_steps(
    const Gemma4Model& m, DecodeRuntime& rt, const GreedyProgramDesc& p,
    uint64_t token, uint64_t pos, std::span<int64_t> tokens, uint64_t step,
    planner::KvCacheSession& session, std::span<const uint64_t> history,
    std::chrono::steady_clock::time_point* first_out = nullptr,
    const char* strategy_override = nullptr, const EmitHook* on_emit = nullptr) {
  // First-use counters move only while this scope is live (see
  // spec_diag_counters.h); the values are printed, as a per-call delta, at the
  // end of the call below.
  diag::SpecDiagRequestScope diag_scope;
  const bool diag_on = spec_diag_enabled();
  const diag::SpecDiagSnapshot diag_entry =
      diag_on ? diag::spec_diag_snapshot() : diag::SpecDiagSnapshot{};
  struct VerifyWall {
    size_t iter = 0;
    size_t k = 0;
    double wall_ms = 0.0;
    diag::SpecDiagSnapshot before;
    diag::SpecDiagSnapshot after;
  };
  std::vector<VerifyWall> verify_walls;
  const uint64_t limit = p.max_tokens > 0
                             ? std::min<uint64_t>(uint64_t(p.max_tokens),
                                                  tokens.size())
                             : tokens.size();
  const size_t cap =
      size_t(std::min<int64_t>({p.max_drafts, kSpecMaxDrafts,
                                spec_max_drafts(spec_adaptive())}));
  if (cap == 0 || !session.caches || session.n_ctx == 0) {
    std::cerr << "[spec] the speculative loop needs a drafter cap and a "
                 "session cache\n";
    return step;
  }
  // The k == 0 path replays the captured single decode step. That capture is
  // usable only while the resources it recorded still have their identities;
  // otherwise the same step runs as an executor dispatch (same graph, same
  // kernels).
  const uint64_t cache_id = session.cache_id;
  const bool replay_ok = rt.prog && rt.cuda->capture_resources_ok(cache_id);
  if (rt.prog && !replay_ok)
    log_capture_refusal("spec", m, session.n_ctx, cache_id);
  // "ngram" is the program's prompt-lookup drafter; "repeat" is the test seam's
  // always-proposing drafter (the last token, cap times). Either way the
  // verifier decides, so the accepted stream is the plain greedy stream.
  // Own the string: the ternary between a const char* and a std::string
  // materializes a temporary, so a string_view here would dangle as soon as the
  // declaration ends. (The old code only read it in the next two lines, which
  // hid the bug; the S4 diagnostic dump reads it at function end.)
  const std::string strategy =
      strategy_override ? strategy_override : p.draft_strategy;
  const bool repeat = strategy == "repeat";
  if (!repeat && strategy != "ngram") {
    std::cerr << "[spec] unknown draft strategy '" << strategy << "'\n";
    return step;
  }
  // Drafter selection: the long-match n-gram drafter by default (the original
  // 2..4-gram drafter with SONICBOOM_SPEC_DRAFTER=legacy), or the model-backed
  // drafter named by SONICBOOM_DRAFT_MODEL (SD1). Everything below is
  // drafter-agnostic: the verify graph, the accept rule and the emitted stream
  // depend only on the proposals, so a different drafter plugs in here with the
  // verification path reused unchanged. LlmDraftModel still throws
  // "LlmDraftModel not yet implemented" from its constructor, so asking for it
  // fails loudly instead of silently running n-gram.
  std::unique_ptr<planner::DraftModel> drafter =
      planner::make_draft_model(cap);
  drafter->push(history);
  // SONICBOOM_SPEC=auto picks k per iteration (B7). The forced-strategy seam
  // keeps the fixed cap so a test can pin every iteration's shape. A recipe
  // with recurrent state resolves to auto when its mode is undecided
  // (spec_mode_for).
  const bool adaptive =
      !strategy_override && (spec_mode_for(m) == SpecMode::Auto ||
                             spec_mode_for(m) == SpecMode::Reckless);
  SpecLengthPolicy policy;
  policy.loss.window = spec_stoploss_window();
  if (adaptive) {
    spec_policy_init(m, session.n_ctx, policy);
    // Evidence from an earlier call on this session replaces the bootstrap:
    // the policy starts this call with the hazards this session already
    // measured. A fresh session learns its own.
    policy.bootstrap_left =
        spec_evidence_load(session, policy) ? 0 : spec_bootstrap_steps();
    // No bootstrap where the shadow gate decides. The bootstrap spends its
    // verifies to identify a workload that repeats; on a recipe with recurrent
    // state the load already priced every length and the gate compares each
    // verify against the plain step, so an exploration round buys information
    // the gate measures directly from any verify it orders, at that verify's
    // own cost. The first verify is still an exploration of its length by the
    // accept evidence it leaves behind. A forced-closed run spends no verify
    // at all: it is the plain-path cell of the gate's measurement.
    if (model_has_recurrent_state(m) || spec_force_closed())
      policy.bootstrap_left = 0;
  }
  // The valid KV length: everything before `pos` the caller prefilled is
  // resident, and every later step appends exactly the tokens it feeds.
  uint64_t L = pos;
  uint64_t drafts[kSpecMaxDrafts];
  std::vector<uint64_t> feed;
  std::vector<int64_t> rows;
  if (spec_diag_enabled()) {
    spec_diag().total = 0;
    spec_diag().hist.clear();
  }
  const uint64_t first_step = step;
  // A plain step's argmax leaves the sampled token in the device token slot the
  // next step's embedding reads, so a plain step that follows a plain step has
  // its token already staged. A verify writes one row per position and the
  // first iteration starts from whatever the caller left in the slot, so those
  // still stage the token here.
  bool prev_plain = false;
  // Part 1b: the live gate's deferred plain-step timing. A plain step's event
  // pair is read on the following iteration, after that step's own token
  // readback (and any verify's sync) has drained the stream, so reading never
  // waits. A sample that is still not ready is dropped; the next one covers it.
  hal::StepProgram* pending_plain_timed = nullptr;
  size_t pending_plain_band = 0;
  const auto drain_plain_timing = [&] {
    hal::StepProgram* sp = pending_plain_timed;
    if (!sp) return;
    pending_plain_timed = nullptr;
    if (!adaptive) return;
    double ms = 0.0;
    if (!sp->timing_read(&ms) || !(ms > 0.0)) return;
    double& t = policy.t_plain_us[pending_plain_band];
    t = spec_ewma(t, ms * 1000.0, 0.25);
    // The same sample also refines the persisted c(0) ring, which is what a
    // later process starts from (the live gate still prices from the band).
    spec_note_step_ms(m, session.n_ctx, 0, ms);
    spec_refine_cost(m, session.n_ctx, policy, 0);
  };
  // A verify that cannot execute (its buffers do not fit the device pool)
  // costs the call its speculation, not its tokens: from then on the loop
  // takes the plain step and never orders another verify. The failed verify
  // had already pushed the fed token into the drafter's index, so the next
  // iteration must not push the same token twice.
  bool verify_unavailable = false;
  bool push_skip = false;

  while (step < limit) {
    ++g_spec_counters.iterations;
    // The previous plain step's device time, read now that its readback (or a
    // verify's sync) has completed the stream. Never waits: a pair that is
    // still not ready is dropped.
    drain_plain_timing();
    const auto iter_start = std::chrono::steady_clock::now();
    // A page-sized set stops at its capacity, a full one at n_ctx.
    const uint64_t pos_limit = kv_position_limit(session);
    if (L + 1 > pos_limit) {
      std::cerr << "[spec] the session cache is full at position " << L << "\n";
      break;
    }
    // The drafter may propose at most what the cache can verify in one step:
    // k+1 rows at positions L..L+k must fit.
    //
    // The drafter learns the fed token once per iteration, but the update is
    // deferred: an iteration that proposes flushes it first (the proposal must
    // see it), and a plain step — which proposes nothing — runs it after the
    // launch, overlapping the GPU. A k = 0 iteration therefore costs exactly
    // the spec-off one-decode-step function plus the n-gram index write the
    // next proposal needs, never host table work in front of a launch.
    bool pushed = push_skip;
    push_skip = false;
    const auto ensure_pushed = [&] {
      if (!pushed) {
        drafter->push(token);
        pushed = true;
      }
    };
    // A verify with k drafts runs the smallest row bucket >= k+1 at positions
    // L..L+bucket-1, padding included, so the cache must hold the bucket and
    // not just the k+1 positions the drafts occupy.
    const uint64_t max_rows = std::min<uint64_t>(
        pos_limit - L, uint64_t(planner::kMaxVerifyRows));
    // The cache's room and the set's servable limit both bound the bucket: a
    // set trimmed under memory pressure has no runtime above its limit, and a
    // verify there would fail inside the request.
    int usable_bucket = verify_bucket_at_most(int(max_rows));
    const int width_limit = verify_width_limit(m, session.n_ctx, session);
    if (width_limit > 0 && width_limit < usable_bucket)
      usable_bucket = verify_bucket_at_most(width_limit);
    // A width is usable only if its verify can run now. A captured width has
    // its buffers resident and is always usable. A recipe with no captured
    // step builds the width inside the verify, at the width the proposal needs;
    // with the device below the warm headroom that build cannot succeed, so the
    // loop prices the width unusable here and takes the plain step instead —
    // its floor — rather than attempting a verify (and a build) that must fail.
    // A width the set already holds needs no headroom: its buffers are claimed,
    // and the warm-up that priced the curve built them for exactly this use.
    // A width that was built and discarded once is not attempted again here.
    // The availability a new build may draw on includes the bytes the pool has
    // parked: growing or reallocating a session's cache parks the old runtimes'
    // buffers, and acquire() hands them back when a request does not fit.
    while (usable_bucket >= 2) {
      if (verify_capturable(m)) {
        if (verify_priceable(m, session.n_ctx, usable_bucket, session)) break;
      } else if (verify_resident(m, session.n_ctx, usable_bucket, session)) {
        break;
      } else if (verify_trimmed(m, session.n_ctx, usable_bucket, session)) {
        // Stepped over: see the width it falls back to.
      } else {
        uint64_t avail_b = 0;
        const bool ok = planner::device::available_bytes(&avail_b);
        if (!ok || avail_b >= kVerifyWarmHeadroomBytes) break;
      }
      usable_bucket = verify_bucket_at_most(usable_bucket - 1);
    }
    const uint64_t room =
        usable_bucket >= 2
            ? std::min<uint64_t>(uint64_t(cap), uint64_t(usable_bucket - 1))
            : 0;
    size_t k = 0;
    bool warm = false;         // a warm-up iteration (forced k drafts)
    bool measure = false;      // ... whose time is c(k) (its second pass)
    bool finish_warm = false;  // the last measurement: persist after timing
    bool bootstrap_iter = false;  // a bootstrap verify (evidence input)
    bool loss_plain = false;      // a plain step ordered by the stop loss
    bool closed_iter = false;     // a plain step decided with the gate closed
    size_t match_n = 0;        // S4: n-gram length behind this proposal
    SpecDiagKind diag_kind = SpecDiagKind::Fixed;
    // Ask the drafter for at most `budget` drafts and price the lookup. The
    // CPU cost is measured so the objective charges proposal work explicitly
    // (today it is negligible; a draft model's cost belongs in the same slot).
    const auto propose_with = [&](size_t budget) -> size_t {
      ensure_pushed();
      const auto t0 = std::chrono::steady_clock::now();
      const size_t got = drafter->propose(std::span<uint64_t>(drafts, budget),
                                          &match_n);
      if (adaptive && got > 0 && got <= size_t(SpecLengthPolicy::kMax)) {
        const double dt = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        double& avg = policy.draft_us[got];
        avg = avg > 0.0 ? 0.7 * avg + 0.3 * dt : dt;
      }
      return got;
    };
    if (repeat) {
      k = size_t(room);
      for (uint64_t i = 0; i < room; ++i) drafts[i] = token;
    } else if (adaptive) {
      if (policy.warm_next >= 0) {
        if (uint64_t(policy.warm_next) <= room) {
          // Warm-up: force k drafts so the iteration's cost is c(k). Each k is
          // run twice: the first pass absorbs the one-time cost of building and
          // capturing that row-count's verify runtime, the second is timed.
          // Forced drafts are proposals only; the verifier decides the run.
          if (policy.warm_next == 0 && !policy.warm_primed)
            tune::trace_event("measure", "spec-length", policy.key,
                              spec_kernel_fingerprint(),
                              __builtin_FUNCTION());
          k = size_t(policy.warm_next);
          warm = true;
          diag_kind = SpecDiagKind::Warm;
          measure = policy.warm_primed;
          if (policy.warm_primed) {
            policy.warm_primed = false;
            const int64_t next = spec_warm_step(policy.warm_next);
            if (next < 0)
              finish_warm = true;
            else
              policy.warm_next = next;
          } else {
            policy.warm_primed = true;
          }
          for (size_t i = 0; i < k; ++i) drafts[i] = token;
        } else {
          // No room left for the next length: finish with what is measured.
          spec_policy_store(policy);
          policy.warm_next = -1;
        }
      }
      if (!warm) {
        const uint64_t max_k = std::min<uint64_t>(uint64_t(cap), room);
        if (adaptive && policy.loss.closed()) {
          // The realized-gain stop loss closed the gate: a plain step spending
          // one of the closure's budget. The cooldown is a plain stretch, not
          // exploration — no proposal, no verify — so it costs nothing beyond
          // the plain step it is. The closed-gate shadow resumes when the
          // budget runs out, with a fresh evidence period.
          ++g_spec_counters.shadow_steps;
          ++policy.shadow_steps;
          ++policy.shadow_decisions;
          policy.loss.consume();
          loss_plain = true;
          closed_iter = true;
          policy.current_k = 0;
          k = 0;
          diag_kind = SpecDiagKind::Plain;
        } else if (adaptive && step == first_step) {
          // The first generated token must not wait on a verify: an adaptive
          // call starts with one plain step (exactly the spec-off step), so a
          // request's time to first token does not depend on the policy's
          // choice. The bootstrap and the exploration start at the second
          // iteration, where their cost is amortized over the decode.
          k = 0;
        } else if (policy.bootstrap_left > 0) {
          // B7 v2 bootstrap: real drafter proposals at the affordable depth.
          // No synthetic last-token draft — that probe measured the drafter's
          // rejection, not its availability. A proposal verifies (and teaches
          // the per-position hazards); a miss costs only the lookup, so it
          // spends no verification budget and starts no rejection streak — the
          // first match of a code-edit turn arrives at step 6..17, after a
          // fixed-size iteration budget would already have expired. The
          // bootstrap ends after kSpecBootstrapObs real verifications or the
          // abort streak; a call that never matches within the shadow's dense
          // look window hands over to the closed gate.
          ++g_spec_counters.bootstrap_steps;
          bootstrap_iter = true;
          diag_kind = SpecDiagKind::Bootstrap;
          k = max_k > 0 ? propose_with(size_t(max_k)) : 0;
          if (k == 0) {
            ++g_spec_counters.proposal_misses;
            if (++policy.bootstrap_looks >= kShadowSteps)
              policy.bootstrap_left = 0;
          } else {
            ++g_spec_counters.bootstrap_verifies;
            --policy.bootstrap_left;
          }
        } else if (!policy.gate_open) {
          // Part 2: the gate starts closed and opens only on a measurement.
          // A proposal is shadow-scored — its drafts compared with the tokens
          // the plain path emits — and its expected accepted tokens are priced
          // against the live break-even L*(k) = c(k)/c(0) - 1. When they clear
          // that bar with the margin, the gate opens and this iteration
          // verifies the proposal. Until then the plain step runs.
          // After kShadowSteps closed iterations with no proposal within half
          // of opening, the shadow drafts sparsely (every kShadowSparseEvery-th
          // step) until a sample reaches three quarters; a workload with no
          // repetitions then pays one table read per eight steps.
          ++g_spec_counters.shadow_steps;
          ++g_spec_counters.policy_steps;
          ++policy.shadow_steps;
          ++policy.shadow_decisions;
          closed_iter = true;
          const bool forced = spec_force_closed();
          const bool due = !forced && max_k > 0 &&
                           (!policy.shadow_sparse ||
                            policy.shadow_steps % kShadowSparseEvery == 0);
          // A round in flight is being scored against the plain tokens this
          // step emits; a second proposal now would throw its evidence away.
          // Wait for it to end, then look again on the next due step.
          const bool look = due && !policy.sh_pending;
          size_t got = 0;
          int64_t chosen = 0;
          double c0 = 0.0;
          std::array<double, SpecLengthPolicy::kMax + 1> prices{};
          std::array<double, SpecLengthPolicy::kMax + 1> e_b{};
          if (look) {
            ++policy.shadow_looks;
            const auto t_draft = std::chrono::steady_clock::now();
            got = propose_with(size_t(max_k));
            const double draft_us =
                std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_draft)
                    .count();
            policy.shadow_draft_us += draft_us;
            policy.shadow_draft_us_total += draft_us;
            if (spec_diag_enabled())
              std::fprintf(stderr,
                           "[spec-look] L=%llu max_k=%llu got=%zu match_n=%zu "
                           "pending=%d\n",
                           (unsigned long long)L,
                           (unsigned long long)max_k, got, match_n,
                           policy.sh_pending ? 1 : 0);
          }
          if (got > 0) {
            ++policy.shadow_hits;
            // Hold the proposal for scoring: the plain path's next emissions
            // decide its accepted prefix, and that prefix is the observation
            // the gate's next decision reads (Part 2b). The comparison is one
            // integer per emitted token after the token is in hand, so the
            // shadow never adds work in front of a launch.
            policy.sh_pending = true;
            policy.sh_base = L;
            policy.sh_bucket = spec_bucket_of(match_n);
            policy.sh_len = uint32_t(got);
            policy.sh_pos = 0;
            for (size_t i = 0; i < got; ++i)
              policy.sh_drafts[i] = drafts[i];
            // Price only a proposal. A shadow iteration with nothing to
            // decide must cost the plain step and the drafter's table read,
            // not the price table: the closed cell's overhead is what decides
            // whether `auto` generalizes (Part 2b). A forced-closed run never
            // proposes, so it pays nothing here either.
            spec_policy_refresh_live(m, policy);
            spec_policy_prices(m, policy, spec_band_of(L), int64_t(max_k),
                               &prices);
            policy.live_cost = prices;
            const double plain_us = spec_plain_us(policy, L);
            // c(0) is the same priced curve's plain step, so L* is defined
            // against the price the lengths are priced by.
            c0 = prices[0] > 0.0 ? prices[0] : plain_us;
            // The proposal's match length picks the confidence bucket the
            // open gate's veto prices with, so both paths score a proposal
            // by the same evidence.
            const size_t b = spec_bucket_of(match_n);
            for (int64_t kk = 0; kk <= int64_t(got); ++kk)
              e_b[size_t(kk)] = spec_bucket_expected(policy, kk, b);
            chosen = spec_gate_choose(
                std::span<const double>(prices.data(), got + 1),
                std::span<const double>(e_b.data(), got + 1), c0,
                int64_t(got), -1, spec_gate_margin());
            // No evidence at all: learn shallow, exactly as the open path
            // does, so the opening verify cannot buy a deep price for a
            // shallow lesson.
            if (chosen > 0 && policy.obs_count < kSpecBucketMin)
              chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
            // A curve with no real verify sample prices every length above it
            // from the synthetic anchors, whose slope under-prices a real
            // draft's expert movement on the guarded expert recipes. The first
            // verify is the slope lesson: any length measures it, so it is
            // taken at the shortest length rather than at a depth only the
            // unvalidated anchors license. (Measured on the qwen3.6 novel: one
            // blind k=5 opening verify cost 435 ms for two tokens, ~1% of the
            // run, against anchors that had promised 123 ms.)
            if (chosen > 0 && !(policy.ratio_all > 0.0))
              chosen = std::min<int64_t>(chosen, 1);
            const double near = spec_break_even_near(
                std::span<const double>(prices.data(), got + 1),
                std::span<const double>(e_b.data(), got + 1), c0,
                int64_t(got), spec_gate_margin());
            policy.shadow_near_max = std::max(policy.shadow_near_max, near);
            if (policy.shadow_sparse && near >= kShadowDenseAbove) {
              policy.shadow_sparse = false;
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-shadow] sparse=0 steps=%llu near=%.2f\n",
                             (unsigned long long)policy.shadow_steps, near);
            }
          } else if (look) {
            ++g_spec_counters.proposal_misses;
          }
          if (chosen > 0) {
            // The gate opens on this iteration's verify: the scored round it
            // would otherwise start is superseded by the real one.
            policy.sh_pending = false;
            const uint64_t closed_for = policy.shadow_steps;
            policy.gate_open = true;
            policy.shadow_sparse = false;
            policy.shadow_steps = 0;
            policy.shadow_near_max = 0.0;
            policy.shadow_draft_us = 0.0;
            policy.shadow_emitted = 0;
            // A reopened gate starts its stop loss from a fresh window. The
            // budget and the consecutive-close streak are not reset: they are
            // what escalates a workload that keeps oscillating (a close, a
            // reopen, another close doubles the next plain stretch).
            policy.loss.clear_window();
            k = std::min<size_t>(size_t(chosen), got);
            policy.current_k = int64_t(k);
            ++g_spec_counters.gate_opens;
            diag_kind = SpecDiagKind::Policy;
            if (spec_diag_enabled())
              std::fprintf(stderr,
                           "[spec-gate] open k=%lld got=%zu c0=%.0f c=%.0f "
                           "L*=%.2f E=%.2f closed_steps=%llu\n",
                           (long long)k, got, c0, prices[k],
                           c0 > 0 ? prices[k] / c0 - 1.0 : 0.0, e_b[k],
                           (unsigned long long)closed_for);
          } else {
            if (!policy.shadow_sparse && !forced &&
                policy.shadow_steps >= kShadowSteps &&
                policy.shadow_near_max < kShadowSparseBelow) {
              policy.shadow_sparse = true;
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-shadow] sparse=1 steps=%llu near_max=%.2f\n",
                             (unsigned long long)policy.shadow_steps,
                             policy.shadow_near_max);
            }
            policy.current_k = 0;
            k = 0;
            diag_kind = SpecDiagKind::Plain;
          }
        } else {
          // Part 1b: the live gate. Prices come from the refined curve plus
          // this recipe's expected expert movement at the measured upload
          // bandwidth, corrected by the measured-over-predicted ratio; the
          // reference is this depth band's measured plain-step time, not the
          // load anchor.
          spec_policy_refresh_live(m, policy);
          std::array<double, SpecLengthPolicy::kMax + 1> prices{};
          spec_policy_prices(m, policy, spec_band_of(L), int64_t(max_k),
                             &prices);
          policy.live_cost = prices;
          const double plain_us = spec_plain_us(policy, L);
          const double c0 = prices[0] > 0.0 ? prices[0] : plain_us;
          ++g_spec_counters.gate_open_steps;
          std::array<double, SpecLengthPolicy::kMax + 1> e{};
          for (int64_t kk = 0; kk <= int64_t(max_k); ++kk)
            e[size_t(kk)] = spec_policy_expected(policy, kk);
          const int64_t current_before = policy.current_k;
          int64_t chosen = spec_gate_choose(
              std::span<const double>(prices.data(), size_t(max_k) + 1),
              std::span<const double>(e.data(), size_t(max_k) + 1), c0,
              int64_t(max_k), policy.current_k, spec_gate_margin());
          // No evidence at all: learn shallow (kSpecFirstDepth). Every bucket
          // is empty here, so no bucket's own hazards could license a deep
          // length either; only the neutral prior could.
          if (chosen > 0 && policy.obs_count < kSpecBucketMin)
            chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
          // The first verify of a curve with no real sample is the slope
          // lesson (see the closed-gate path): take it at the shortest length.
          if (chosen > 0 && !(policy.ratio_all > 0.0))
            chosen = std::min<int64_t>(chosen, 1);
          bool probe = false;
          // Deep-probe: the policy is verifying and has not seen a rejection in
          // a while, but rounds at k < max_k only supply evidence at positions
          // <= k. Refresh the deep reach by verifying at the full allowed depth
          // once per cadence.
          if (chosen > 0 && policy.current_k > 0 &&
              policy.current_k < int64_t(max_k) &&
              policy.full_run >= kSpecProbeRun &&
              policy.since_probe >= kSpecProbeEvery) {
            chosen = int64_t(max_k);
            probe = true;
          }
          ++g_spec_counters.policy_steps;
          diag_kind = probe ? SpecDiagKind::Probe : SpecDiagKind::Policy;
          if (probe) {
            policy.since_probe = 0;
            ++g_spec_counters.probe_verifies;
          }
          if (chosen > 0) {
            k = propose_with(size_t(chosen));
            if (k == 0) {
              ++g_spec_counters.proposal_misses;
              policy.current_k = 0;
            } else {
              // The match length buckets this proposal's confidence: a bucket
              // in which matches this long have survived less often than the
              // window at large re-prices the lengths actually drafted, and a
              // cheaper shorter length may survive the veto the chosen one
              // does not. The veto applies to deep probes too: a probe is
              // evidence gathering, and the evidence a bucket already holds
              // says whether this proposal's match is worth the deep price.
              const size_t b = spec_bucket_of(match_n);
              std::array<double, SpecLengthPolicy::kMax + 1> e_b{};
              for (int64_t kk = 0; kk <= int64_t(k); ++kk)
                e_b[size_t(kk)] = spec_bucket_expected(policy, kk, b);
              const int64_t again = spec_gate_choose(
                  std::span<const double>(prices.data(), size_t(k) + 1),
                  std::span<const double>(e_b.data(), size_t(k) + 1), c0,
                  int64_t(k), policy.current_k, spec_gate_margin());
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-veto] n=%zu b=%zu rounds=%zu gain=%.2f/%llu "
                             "a=%.2f r=%.2f q=%.4f b_a=%.2f b_r=%.2f "
                             "b_q=%.4f chosen=%lld got=%lld E_b=%.2f c=%.0f "
                             "again=%lld\n",
                             match_n, b, policy.b_count[b],
                             policy.bucket_gain[b],
                             (unsigned long long)policy.bucket_gain_n[b],
                             policy.censor.a, policy.censor.r, policy.censor.q(),
                             policy.b_censor[b].a, policy.b_censor[b].r,
                             policy.b_censor[b].q(), (long long)chosen,
                             (long long)k, e_b[size_t(k)],
                             prices[size_t(k)], (long long)again);
              if (again > 0) {
                policy.current_k = again;
                k = size_t(again);
              } else {
                policy.current_k = 0;
                k = 0;
                diag_kind = SpecDiagKind::Plain;
              }
            }
          } else {
            policy.current_k = 0;
            if (max_k > 0 && policy.since_explore >= kSpecExploreSpacing) {
              // k = 0 but the recovery lookup is due: ask the drafter, at the
              // cheapest verify depth, whether this workload has started to
              // repeat. The lookup is a table read and costs nothing; only a
              // match *and* a full credit unit spends a verify, so a
              // non-repetitive workload never pays for the recovery path.
              const uint64_t depth = std::min<uint64_t>(
                  uint64_t(kSpecExploreDepth), max_k);
              const size_t got = propose_with(size_t(depth));
              policy.since_explore = 0;
              if (got > 0) {
                if (policy.explore_credit >= kSpecExploreCreditMilli) {
                  k = got;
                  policy.explore_credit = 0;
                  ++g_spec_counters.explore_verifies;
                  diag_kind = SpecDiagKind::Explore;
                }
              } else {
                ++g_spec_counters.proposal_misses;
              }
            }
          }
          spec_diag_live_choice(int64_t(max_k), chosen, current_before,
                                plain_us, policy, prices, e);
        }
        // A k = 0 policy iteration earns explore credit (rate-limited), and a
        // plain iteration advances the spacing counter. A stop-loss step earns
        // nothing: the cooldown is a plain stretch, not exploration.
        if (k == 0 && !bootstrap_iter && !loss_plain) {
          policy.explore_credit = std::min(
              kSpecExploreCreditMilli,
              policy.explore_credit + kSpecExploreRateMilli);
          ++policy.since_explore;
        }
      }
    } else {
      ensure_pushed();
      k = drafter->propose(std::span<uint64_t>(drafts, size_t(room)),
                           &match_n);
    }

    // S4: when the policy chooses k = 0 it never asks the drafter, which leaves
    // "the tables had no match" and "a match existed but was not worth a
    // verify" indistinguishable in the record. Probe anyway: propose reads the
    // tables and does not mutate them, so the shadow lookup changes nothing.
    if (spec_diag_enabled() && k == 0 && !repeat) {
      ensure_pushed();
      uint64_t probe[kSpecMaxDrafts];
      const size_t probe_room =
          size_t(std::min<uint64_t>(uint64_t(cap), room));
      (void)drafter->propose(std::span<uint64_t>(probe, probe_room),
                             &match_n);
    }

    if (spec_diag_enabled() && adaptive)
      policy.dec_us += std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - iter_start)
                           .count();
    // spec-r3: force every adaptive iteration to the plain path.
    if (adaptive && spec_force_plain()) {
      k = 0;
      warm = false;
      measure = false;
      finish_warm = false;
      bootstrap_iter = false;
    }
    // A verify that failed to execute is not retried under the same memory
    // pressure: the plain step is the floor this loop can always run.
    if (verify_unavailable) {
      k = 0;
      warm = false;
      measure = false;
      finish_warm = false;
      bootstrap_iter = false;
      if (adaptive) policy.warm_next = -1;
    }

    if (k == 0) {
      // The plain step is exactly the spec-off loop's one-decode-step
      // function. The fed token is seeded into the device slot unless the
      // previous iteration was also a plain step: its argmax wrote exactly
      // this token into the slot the embedding reads, so the upload would be
      // the same value again. The drafter's index update rides the launch.
      const bool staged = prev_plain && rt.cuda->decode_chunk() == 1;
      if (!staged && !rt.cuda->seed_token(token)) {
        std::cerr << "[spec] the k == 0 decode step failed to stage the token "
                     "at position " << L << "\n";
        break;
      }
      prev_plain = true;
      // Every adaptive plain step records its own event pair; the pair is read
      // on the next iteration (drain_plain_timing), so no step waits for it.
      const bool time_step = adaptive && spec_time_steps() && rt.prog != nullptr;
      pending_plain_band = spec_band_of(L);
      const int64_t next = greedy_step(rt, token, L, replay_ok, ensure_pushed,
                                       nullptr, time_step,
                                       time_step ? &pending_plain_timed
                                                 : nullptr);
      if (next < 0) {
        std::cerr << "[spec] the k == 0 decode step failed at position " << L
                  << "\n";
        break;
      }
      // Every real plain step feeds the host-wall reference the realized-gain
      // ledger divides by (Part 2a), and its depth band's live plain time —
      // the only plain-step time the policy prices with; the device event pair
      // is diagnostic. It is measured around the launch and the token
      // readback, so it includes the host side the device time leaves out.
      // The same sample refines the persisted c(0) ring a later process
      // starts from.
      if (adaptive && !warm) {
        const double wall_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - iter_start)
                                   .count();
        if (wall_us > 0.0) {
          policy.w_plain_us = spec_ewma(policy.w_plain_us, wall_us, 0.25);
          double& t = policy.t_plain_us[spec_band_of(L)];
          t = spec_ewma(t, wall_us, 0.25);
          spec_note_step_ms(m, session.n_ctx, 0, wall_us / 1000.0);
          spec_refine_cost(m, session.n_ctx, policy, 0);
        }
      }
      // S4: a plain step is a proposal of length 0 (the drafter missed or the
      // policy chose k = 0) that emits the verifier's own token.
      if (spec_diag_enabled()) {
        spec_diag_record(step, L, /*k=*/0, /*accepted=*/0, /*emitted=*/1,
                         match_n,
                         diag_kind == SpecDiagKind::Explore
                             ? SpecDiagKind::Explore
                             : SpecDiagKind::Plain,
                         policy.alpha, iter_start);
        spec_diag_emit(uint64_t(next));
      }
      // A bootstrap iteration the drafter had nothing for never reaches here:
      // it took the plain step above without spending budget or streak (the
      // branch counted its look). Only a rejected proposal is a rejection.
      // The emit hook sees the token before it is committed. A plain step
      // commits as one token or not at all, so a take of 0 stops the run with
      // the session exactly where the step found it.
      if (emit_take(on_emit, &next, 1) == 0) break;
      // Part 2b shadow scoring: the token the plain path just emitted is the
      // verifier's own answer at this position, so comparing the held
      // proposal's draft here measures exactly what verifying it would have.
      // The round ends at the first miss — its accepted prefix is then known
      // — or when every draft matched; either way the observation is recorded
      // for the gate's next decision and for the bucket the proposal came
      // from. A position that passed without a plain emission (a verify took
      // over) ends the round unscored rather than guessing.
      // The draft indexes the token following its preceding position: the
      // proposal was made with the fed token at sh_base, so its drafts[0] is
      // the token this very step samples (the verifier's row 0, the same
      // comparison its accept loop makes), drafts[1] the next step's, and so
      // on.
      if (policy.sh_pending) {
        const bool expected = L == policy.sh_base + policy.sh_pos;
        if (expected && policy.sh_pos < policy.sh_len &&
            policy.sh_drafts[policy.sh_pos] == uint64_t(next)) {
          // Score only the first kShadowEvalCap positions: a prefix that
          // matches all of them is a right-censored full run (the continuation
          // reached at least that far), recorded as (cap, cap) — not a run that
          // ended in a rejection.
          const uint32_t target =
              std::min<uint32_t>(policy.sh_len, kShadowEvalCap);
          if (++policy.sh_pos >= target) {
            spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos,
                                policy.sh_pos);
            policy.sh_pending = false;
          }
        } else if (expected) {
          // A miss inside the scored horizon: accepted < k is an uncensored
          // rejection, recorded against the same k the full-run branch would
          // have used.
          spec_shadow_observe(policy, policy.sh_bucket,
                              std::min<uint32_t>(policy.sh_len, kShadowEvalCap),
                              policy.sh_pos);
          policy.sh_pending = false;
        } else if (L > policy.sh_base + policy.sh_pos) {
          // The round's positions passed without plain steps to score them
          // (a verify took over); it is not evidence.
          policy.sh_pending = false;
        }
      }
      // The closed gate's host ledger: the drafter CPU this period spent per
      // emitted token. A forced-closed run never drafts, so its ratio is 0.
      if (closed_iter) {
        ++policy.shadow_emitted;
        ++policy.shadow_emitted_total;
      }
      // The fed token is now resident; the sampled one is emitted but not fed.
      ++L;
      tokens[step] = next;
      if (first_out && step == 1)
        *first_out = std::chrono::steady_clock::now();
      const bool stop = program_stop(p, next, step);
      token = static_cast<uint64_t>(next);
      ++step;
      ++g_spec_counters.plain_steps;
      ++g_spec_counters.k_hist[0];
      ++g_spec_counters.emitted_tokens;
      if (measure) {
        policy.cost_us[0] = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - iter_start).count();
        if (finish_warm) {
          policy.warm_next = -1;
          spec_policy_store(policy);
          spec_log_breakeven(policy);
        }
      }
      if (stop) break;
      continue;
    }

    // A verify writes one token per row, so the next iteration stages its own.
    prev_plain = false;
    // verify: [last token, drafts...] at L..L+k, one row per position.
    feed.assign(size_t(k) + 1, 0);
    feed[0] = token;
    std::copy_n(drafts, k, feed.begin() + 1);
    rows.assign(size_t(k) + 1, -1);
    // 2g: lead the verify's layer-0 fetch with the drafts' predicted experts.
    // Before the launch, so the uploads overlap the verify's own GPU work; the
    // verify's fetch then finds the slots resident. Advisory only (see
    // draft_prefetch_layer0).
    if (k > 0)
      draft_prefetch_layer0(m, std::span<const uint64_t>(feed.data(),
                                                         feed.size()));
    const diag::SpecDiagSnapshot diag_before =
        diag_on ? diag::spec_diag_snapshot() : diag::SpecDiagSnapshot{};
    const bool verify_ok = verify_step_spine_cuda(m, feed, L, session, rows);
    if (!verify_ok) {
      std::cerr << "[spec] the verify step failed at position " << L
                << "; falling back to plain steps\n";
      // A failed verify may have left some scans tentative; drop them so the
      // session's states are back at their committed position. The rows it
      // did write lie at and past L, where the plain steps that follow
      // overwrite them in order (the same rollback rejected drafts take).
      if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      // A buffer the device pool could not serve (e.g. under a pool that has
      // taken all free VRAM) latches CUDA's last error; the GGML-derived
      // kernels return the previous error from cudaFuncSetAttribute and would
      // abort on it. The failure is handled here, so consume the error before
      // the next launch.
      clear_cuda_oom();
      verify_unavailable = true;
      push_skip = pushed;
      continue;
    }
    if (diag_on) {
      VerifyWall w;
      w.iter = size_t(g_spec_counters.iterations);
      w.k = k;
      w.wall_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - iter_start)
                      .count();
      w.before = diag_before;
      w.after = diag::spec_diag_snapshot();
      verify_walls.push_back(w);
    }

    // accept + emit: the run is the accepted drafts plus the verifier's token,
    // truncated at a stop token or the caller's bound (spec_accept_run). The
    // valid KV length advances by the emitted count: the verify appended k+1
    // rows, but only `token` and the emitted run's fed tokens are live (the
    // last emitted token is sampled, not fed). Rows past them are dead entries
    // no later attention extent reaches (an extent at p reads only positions
    // <= p) and the next steps overwrite in order — the same rollback the
    // rejected drafts take.
    uint64_t run[kSpecMaxDrafts + 1];
    const SpecAccept decision =
        spec_accept_run(std::span<const uint64_t>(drafts, k),
                        std::span<const int64_t>(rows.data(), rows.size()),
                        p.eos_tokens, step, limit,
                        std::span<uint64_t>(run, size_t(k) + 1));
    if (spec_diag_enabled()) {
      spec_diag_record(step, L, k, decision.accepted, decision.emitted,
                       match_n, diag_kind, policy.alpha, iter_start);
      for (size_t i = 0; i < decision.emitted; ++i) spec_diag_emit(run[i]);
    }
    ++g_spec_counters.verify_steps;
    ++g_spec_counters.k_hist[size_t(k)];
    g_spec_counters.draft_tokens += k;
    g_spec_counters.accepted_tokens += decision.accepted;
    g_spec_counters.emitted_tokens += decision.emitted;
    // B7 v2 bookkeeping: a warm-up iteration prices c(k); every other one is
    // real evidence and feeds the bounded (proposed, accepted) window
    // (warm-up drafts are forced, so their acceptance says nothing).
    if (measure) {
      policy.cost_us[k] = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - iter_start).count();
      if (finish_warm) {
        policy.warm_next = -1;
        spec_policy_store(policy);
        spec_log_breakeven(policy);
      }
    } else if (adaptive && !warm) {
      spec_policy_observe(policy, k, decision.accepted);
      ++policy.since_explore;
      if (bootstrap_iter) {
        ++policy.bootstrap_obs;
        const uint64_t abort_after = spec_bootstrap_abort();
        policy.bootstrap_streak =
            decision.accepted == 0 ? policy.bootstrap_streak + 1 : 0;
        // Handover: enough real verifications to choose, or the workload is
        // not matching (a run of empty/zero-accept proposals).
        if (policy.bootstrap_obs >= kSpecBootstrapObs ||
            (abort_after > 0 && policy.bootstrap_streak >= abort_after))
          policy.bootstrap_left = 0;
      }
    }
    if (decision.emitted == 0) {  // the bound was already reached
      if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      break;
    }
    // The emit hook sees the run in order before it is committed. A stop
    // inside the batch commits only the tokens it took; the verify rows past
    // them are dead (the same rollback a rejected draft takes), so the
    // session stops at exactly the token the caller stopped on.
    size_t emit_n = size_t(decision.emitted);
    if (on_emit) {
      const std::vector<int64_t> batch(run, run + decision.emitted);
      emit_n = emit_take(on_emit, batch.data(), batch.size());
      if (emit_n < decision.emitted)
        g_spec_counters.emitted_tokens -= decision.emitted - emit_n;
    }
    // Resolve the verify's tentative recurrent scans: exactly the rows this
    // run keeps are committed (the same kernel over the journaled inputs, so
    // the state matches plain decoding them) and the rest are dropped.
    if (model_has_recurrent_state(m) &&
        !verify_resolve_states(m, session, uint64_t(emit_n)))
      break;
    if (emit_n == 0) break;
    // Realized gain (Part 1b): the tokens this verify emitted times this depth
    // band's plain step, over the verify's own device time, charged after the
    // resolve so a recurrent commit is on the verify's side of the ledger. The
    // stop loss closes the gate once the mean of the last eight is under 1.0.
    // The same round feeds the drafter-confidence bucket of its match length.
    if (adaptive && !warm) {
      const size_t b = spec_bucket_of(match_n);
      if (k > 0) {
        spec_bucket_observe(policy, b, k, decision.accepted);
        const double r = double(decision.accepted) / double(k);
        ++policy.bucket_n[b];
        policy.bucket_rate[b] =
            policy.bucket_n[b] > 1
                ? 0.75 * policy.bucket_rate[b] + 0.25 * r
                : r;
      }
      // Part 2: the realized gain is host wall on both sides. A verify that
      // the device counters price under its host cost (the round-20 finding)
      // must not keep the gate open on the device number alone: the verify
      // iteration's own wall — proposal, launch, readback and the recurrent
      // resolve — is what the plain steps it replaced would have paid.
      const double iter_wall_us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() -
                                      iter_start)
                                      .count();
      if (iter_wall_us > 0.0)
        policy.w_verify_us[k] =
            spec_ewma(policy.w_verify_us[k], iter_wall_us, 0.25);
      // The live price of this verify is the same whole-iteration wall the
      // realized gain is measured with (Part 2a): a verify step's proposal,
      // launch, readback, recurrent resolve and emission are all work the
      // plain steps it replaced would have paid, and the plain step's own
      // price is measured over its whole iteration too. Pricing the verify
      // kernel's call alone leaves the resolve and the host bookkeeping out
      // of the curve the gate buys at — on the mixture-of-experts guarded
      // recipe that resolve is tens of ms, enough to make a break-even length
      // look profitable (the qwen36 novel cell opened and lost ~1%). The
      // band's measured verify time and the ratio against the predicted
      // anchors are correction terms to the same curve, so they take the same
      // basis. The ratio is clamped where it is used, not where stored.
      if (iter_wall_us > 0.0) {
        spec_note_step_ms(m, session.n_ctx, int(k), iter_wall_us / 1000.0);
        spec_refine_cost(m, session.n_ctx, policy, int(k));
        const size_t vband = spec_band_of(L);
        policy.t_verify_us[size_t(k)][vband] =
            spec_ewma(policy.t_verify_us[size_t(k)][vband], iter_wall_us, 0.25);
        spec_policy_refresh_live(m, policy);
        std::array<double, SpecLengthPolicy::kMax + 1> pred{};
        spec_policy_prices(m, policy, vband, int64_t(k), &pred,
                          /*apply_ratio=*/false);
        if (pred[size_t(k)] > 0.0) {
          const double r = policy.t_verify_us[size_t(k)][vband] /
                           pred[size_t(k)];
          policy.ratio[k] = spec_ewma(policy.ratio[k], r, 0.25);
          policy.ratio_all = spec_ewma(policy.ratio_all, r, 0.25);
        }
      }
      if (iter_wall_us > 0.0 && policy.w_plain_us > 0.0) {
        const double gain =
            double(decision.accepted + 1) * policy.w_plain_us / iter_wall_us;
        // The bucket's own ledger: what a verify of a proposal this well
        // matched actually paid. It is the same quantity the stop loss
        // watches, bucketed by drafter confidence rather than averaged over
        // all of them — a copy-heavy bucket that pays must not be closed along
        // with a short-match bucket that does not.
        if (k > 0) {
          ++policy.bucket_gain_n[b];
          policy.bucket_gain[b] =
              policy.bucket_gain_n[b] > 1
                  ? 0.75 * policy.bucket_gain[b] + 0.25 * gain
                  : gain;
        }
        if (policy.loss.observe(gain)) {
          policy.gate_open = false;
          policy.shadow_steps = 0;
          policy.shadow_sparse = false;
          policy.shadow_near_max = 0.0;
          policy.shadow_draft_us = 0.0;
          policy.shadow_emitted = 0;
          ++g_spec_counters.gate_closes;
          if (spec_diag_enabled())
            std::fprintf(stderr,
                         "[spec-loss] realized=%.3f plain=%.0f verify=%.0f "
                         "closed=%llu budget=%llu streak=%llu\n",
                         gain, policy.w_plain_us, iter_wall_us,
                         (unsigned long long)policy.loss.closed_left,
                         (unsigned long long)policy.loss.budget,
                         (unsigned long long)policy.loss.streak);
        }
      }
    }
    for (size_t i = 0; i < emit_n; ++i) {
      tokens[step + i] = int64_t(run[i]);
      if (first_out && step + i == 1)
        *first_out = std::chrono::steady_clock::now();
    }
    step += emit_n;
    L += emit_n;
    for (size_t i = 0; i + 1 < emit_n; ++i) drafter->push(run[i]);
    token = run[emit_n - 1];
    if (decision.stopped || emit_n < decision.emitted) break;
  }
  // A shadow round the call ended inside is evidence too: the plain path
  // confirmed the round's first sh_pos drafts in order — a miss would have
  // ended the round — so a verify of the same proposal would have accepted at
  // least that many. It is right-censored at sh_pos, so record (sh_pos,
  // sh_pos): a full run of sh_pos, not a rejection of sh_len. Recording the
  // lower bound carries the call's measurement to the next call instead of
  // discarding it; a round cut short is not a mis-measurement, it is an
  // unfinished one.
  if (adaptive && policy.sh_pending && policy.sh_pos > 0) {
    spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos, policy.sh_pos);
    policy.sh_pending = false;
  }
  // A run that ended before the warm-up finished stores what it measured; the
  // policy then compares only the lengths it has prices for.
  if (adaptive && policy.warm_next >= 0) spec_policy_store(policy);
  if (adaptive) spec_evidence_store(session, policy);
  if (spec_diag_enabled() && adaptive) {
    // The policy's end-of-call view: what it priced, what it observed, and
    // what it believed each length would emit. The per-decision scores are in
    // the [spec-choice] lines; this pins the state at the end of the call.
    const double shadow_us_per_token =
        policy.shadow_emitted_total > 0
            ? policy.shadow_draft_us_total /
                  double(policy.shadow_emitted_total)
            : 0.0;
    std::fprintf(stderr,
                 "[spec-policy] obs=%llu alpha=%.3f warm_next=%lld "
                 "bootstrap_obs=%llu gate=%d opens=%llu closes=%llu "
                 "open_steps=%llu shadow_steps=%llu sparse=%d "
                 "shadow_us_per_token=%.2f looks=%llu hits=%llu rounds=%llu "
                 "call_steps=%llu dec_us=%.0f E=",
                 (unsigned long long)policy.obs_count, policy.alpha,
                 (long long)policy.warm_next,
                 (unsigned long long)policy.bootstrap_obs,
                 policy.gate_open ? 1 : 0,
                 (unsigned long long)g_spec_counters.gate_opens,
                 (unsigned long long)g_spec_counters.gate_closes,
                 (unsigned long long)g_spec_counters.gate_open_steps,
                 (unsigned long long)g_spec_counters.shadow_steps,
                 policy.shadow_sparse ? 1 : 0, shadow_us_per_token,
                 (unsigned long long)policy.shadow_looks,
                 (unsigned long long)policy.shadow_hits,
                 (unsigned long long)policy.shadow_rounds,
                 (unsigned long long)policy.shadow_steps,
                 policy.dec_us);
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.2f", k ? "," : "",
                   spec_policy_expected(policy, k));
    std::fprintf(stderr, " c=");
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.0f", k ? "," : "",
                   policy.cost_us[size_t(k)]);
    std::fprintf(stderr, " d=");
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.2f", k ? "," : "",
                   policy.draft_us[size_t(k)]);
    std::fprintf(stderr, "\n");
  }
  if (diag_on) {
    // One line for the whole call: what first-use work moved while the request
    // ran, and which verify iterations were outliers against their own median.
    const diag::SpecDiagSnapshot diag_exit = diag::spec_diag_snapshot();
    std::fprintf(stderr,
                 "[spec-diag] runtime_builds=%llu graph_captures=%llu "
                 "jit_compiles=%llu jit_loads=%llu",
                 (unsigned long long)diag_exit.d_runtime(diag_entry),
                 (unsigned long long)diag_exit.d_captures(diag_entry),
                 (unsigned long long)diag_exit.d_compiles(diag_entry),
                 (unsigned long long)diag_exit.d_loads(diag_entry));
    if (verify_walls.empty()) {
      std::fprintf(stderr, " verify_ms_median=na slow=none\n");
    } else {
      std::vector<double> walls;
      walls.reserve(verify_walls.size());
      for (const VerifyWall& w : verify_walls) walls.push_back(w.wall_ms);
      std::sort(walls.begin(), walls.end());
      const double median = walls[walls.size() / 2];
      std::fprintf(stderr, " verify_ms_median=%.3f slow=", median);
      bool first = true;
      for (const VerifyWall& w : verify_walls) {
        if (!(w.wall_ms > 5.0 * median)) continue;
        std::fprintf(stderr, "%s{iter=%zu k=%zu wall_ms=%.3f moved=",
                     first ? "" : ";", w.iter, w.k, w.wall_ms);
        first = false;
        bool moved = false;
        const auto add = [&](const char* name, uint64_t n) {
          if (n == 0) return;
          std::fprintf(stderr, "%s%s+%llu", moved ? "," : "", name,
                       (unsigned long long)n);
          moved = true;
        };
        add("runtime_builds", w.after.d_runtime(w.before));
        add("graph_captures", w.after.d_captures(w.before));
        add("jit_compiles", w.after.d_compiles(w.before));
        add("jit_loads", w.after.d_loads(w.before));
        if (!moved) std::fprintf(stderr, "none");
        std::fprintf(stderr, "}");
      }
      if (first) std::fprintf(stderr, "none");
      std::fprintf(stderr, "\n");
    }
  }
  spec_diag_dump(strategy.c_str());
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
static std::mutex g_registry_mutex;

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
static void log_capture_refusal(const char* where, const Gemma4Model& m,
                                uint64_t n_ctx, uint64_t cache_id) {
  static std::atomic<unsigned> logged{0};
  if (logged.fetch_add(1, std::memory_order_relaxed) >= 8) return;
  std::cerr << "[capture] " << where << ": replay refused (model=" << &m
            << " n_ctx=" << n_ctx << " cache_id=" << cache_id
            << "); using the uncaptured executor\n";
}

// Decode and prefill captures are separate features so an ablation can turn
// off either one; SONICBOOM_CUDA_GRAPHS=0 still disables both.
static bool cuda_graph_decode_enabled() {
  return runtime::feature_enabled(runtime::Feature::CudaGraphDecode);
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

// Route host-memory-space compute tasks (Embedding / Softcap) to the CPU backend
// and leave device-memory-space tasks on the CUDA backend. Shared by the decode
// and prefill runtimes so each executor gets the same placement overrides.
static void route_host_tasks(planner::RuntimeExecutor& exec,
                             const planner::ExecutionPlan& plan,
                             planner::SonicBackend& cpu) {
  for (const auto& task : plan.tasks) {
    if (task.kind != planner::TaskKind::Compute)
      continue;
    const planner::MemorySpace* ms = nullptr;
    if (task.memory_space)
      ms = plan.find_memory_space(*task.memory_space);
    if (!ms || ms->kind == planner::MemoryKind::Host)
      exec.set_task_backend(task.id, &cpu);
  }
}

// Build the greedy decode graph, plan it, and wire up its backends — everything
// a decode runtime is except the captured step. Split out of
// get_decode_runtime so the plan recorder can run the very same plan *without*
// A numerics-affecting lookup that missed while the model-load resolution
// epoch was closed (or never ran) is a bug: the runtime build fails instead of
// measuring a choice the loaded model did not resolve. The lookup itself
// already printed the `[tune] BUG unresolved` line with the key.
static bool tune_resolution_failed(const char* where) {
  if (!tune::sealed_missed()) return false;
  std::cerr << "[tune] runtime build: unresolved numerics choice key="
            << tune::sealed_miss_key() << " (" << where << ")\n";
  return true;
}

// capture: a captured step replays as one graph launch and bypasses the
// executor, so no per-step launches would be visible to record. Returns nullptr
// on a build/plan failure (the caller falls back to 0).
// `session`, when non-null, is the cache this runtime must be bound to from
// construction. Every execution backend takes the bind-existing constructor:
// allocating a full KV set and replacing it later is what B0.2 removes. A null
// session builds the anonymous runtime-owned cache the non-session APIs need.
static std::unique_ptr<DecodeRuntime> build_decode_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const GraphTransform* transform = nullptr,
    const planner::KvCacheSession* session = nullptr, bool gather = false) {
  diag::spec_diag_note_runtime_build();
  auto rt = std::make_unique<DecodeRuntime>();
  DecodeGraphSpec spec =
      device_decode_spec(DecodeConsumer::Argmax, /*rows=*/1, gather);
  // The program is the declaration: the emitted graph carries none.
  spec.for_program = true;
  // A session with a style vector steers after its block: the step graph then
  // declares the extra `steer` input and the runtime supplies its bytes on
  // every execute (the device backend reads its own staged slot instead).
  const bool steers = session && session->style_layer >= 0 &&
                      !session->style_vector.empty();
  if (steers) spec.steer_layer = session->style_layer;
  // §10: the loop's shape follows SONICBOOM_SPEC — the plain greedy program
  // under an explicit "off", the draft/verify/accept program otherwise. An
  // undecided mode may still become auto at the probe, and the loop shape is
  // fixed when the runtime is built, so it is built speculative and the
  // dispatch gate (spec_enabled()) picks the plain loop if the probe selects
  // off. The program is lifted first, so the passes below see its step and the
  // step's consumer comes from the loop. A program that does not construct
  // fails the runtime: the loop's structure is not an optional decoration of
  // the step, and silently running something else would make the default path
  // the hand-written loop again.
  compiler::ProgramSpec ps;
  const bool spec_loop = env_spec_mode() != SpecMode::Off;
  ps.loop = spec_loop ? compiler::ProgramSpec::Loop::Speculative
                      : compiler::ProgramSpec::Loop::Plain;
  ps.listed = gather;
  ps.list_capacity = decode_list_capacity(spec);
  ps.name = spec_loop ? "speculative" : "greedy";
  ps.prefill_graph = "prefill";
  ps.prompt_shape = {1};
  if (spec_loop) {
    ps.max_drafts = kSpecMaxDrafts;
    ps.draft_strategy = "ngram";
  }
  GraphIr ir = emit_decode_ir(recipe_for(m), spec);
  ProgramLowering lowered =
      lower_program(ir, ps,
                    spec.rows > 1 ? planner::IrPassPhase::Verify
                                  : planner::IrPassPhase::Decode,
                    spec.rewrite, /*skip_kv_append_fusion=*/false,
                    /*fuse_silu_mul=*/false, spec.rows_mmq);
  rt->graph = std::move(lowered.graph);
  rt->program = std::move(lowered.program);
  if (rt->graph.nodes.empty())
    return nullptr;
  // After every graph-level pass, so the transform sees the graph the plan is
  // actually derived from (plan.h: GraphTransform).
  if (transform && *transform) (*transform)(rt->graph);
  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap)
    return nullptr;
  rt->snap = std::move(*snap);
  {
    planner::AnalyticalCpuCostModel cost(rt->snap);
    auto plan = planner::plan_execution(rt->graph, rt->snap, cost);
    if (!plan)
      return nullptr;
    rt->plan = std::move(*plan);
  }
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  if (session) {
    if (!session->caches) return nullptr;
    const uint64_t spec_chunk = prefill_chunk_for_session(m.config, session);
    rt->cuda = std::make_unique<planner::SonicCudaBackend>(
        kv_cache_spec(m.config, spec_chunk), rt->graph, n_ctx, session->caches,
        session->cache_id);
    if (!rt->cuda->has_caches()) return nullptr;
  } else {
    rt->cuda = std::make_unique<planner::SonicCudaBackend>(
        kv_cache_spec(m.config), rt->graph, n_ctx);
  }
  // A session that already published its recurrent state set hands it to the
  // runtime being built. The state set is the session's memory, not a
  // runtime's: it outlives a KV growth, which replaces the cache identity and
  // with it every bound runtime. Sharing before bind_model keeps it in place
  // (bind_model only allocates when none was adopted).
  if (session && (session->states || session->mtp_hidden))
    rt->cuda->share_caches(*session);
  rt->cuda->bind_model(m);
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  if (steers) {
    // Stage the vector before any capture or execute: the device Steer node
    // reads the backend's own slot, and a captured step bakes its address in.
    // The runtime is keyed by the vector's digest, so it never changes under
    // the capture.
    if (!rt->cuda->set_steer(session->style_vector)) return nullptr;
    rt->steers = true;
    rt->steer_in = encode_steer(session->style_vector);
  }
  return rt;
}

// Build (or fetch) the cached greedy decode runtime for (m, n_ctx, cache). The
// first call builds the graph + quantize passes + plan + backends and captures
// one decode step (HAL record_step); later calls return the same runtime. The
// capture reads token/pos from the device slots, so it is replay-agnostic to the
// real start token/position (the caller re-seeds/re-stages before each replay).
// A non-null `session` binds the runtime to that session's cache from
// construction; null builds the anonymous runtime-owned runtime (non-session
// callers, keyed by cache_id 0). Returns nullptr on a build/plan failure.
static DecodeRuntime* get_decode_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                         const planner::KvCacheSession* session,
                                         bool gather = false) {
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
  // device buffer and weight-upload so the capture pass only records). A recipe
  // with routed experts or recurrent state is never captured (§10): the pool
  // needs the host between the router and the experts, and the warm-up run
  // would advance a recurrent state.
  if (cuda_graph_decode_enabled() && !model_has_routed_experts(m) &&
      !model_has_recurrent_state(m)) {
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
    auto run_steps = [&]() {
      for (uint32_t j = 0; j < k; ++j) {
        if (!rt->cuda->set_step_index(j)) return false;
        std::vector<sx::Bytes> in;
        in.push_back(encode_i64(0));
        in.push_back(encode_i64(0));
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
    bool captured = false;
    if (k == 1 && nn::cuda::decode_multigraph_enabled()) {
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
        ok = rt->cuda->seed_token(0) && rt->cuda->set_pos(warm_pos) && run_steps();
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
          progs[t] = rt->cuda->record_step([&]() { return run_steps(); });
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

    if (!captured) {
      // The single-graph path (unchanged default): one capture covering every
      // position, with the class schedule. Also the fallback when a tier
      // capture failed.
      rt->cuda->set_kv_write_suppressed(true);
      rt->cuda->seed_token(0);
      rt->cuda->set_pos(warm_pos);
      const bool warmed = run_steps();
      rt->cuda->set_kv_write_suppressed(false);
      if (warmed) {
        rt->cuda->synchronize();
        rt->cuda->seed_token(0);
        rt->prog = rt->cuda->record_step([&]() { return run_steps(); });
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

static std::map<DecodeKey, std::unique_ptr<SampledRuntime>> g_sampled_runtimes;
// The same, with the row-gathered lm head and the compacted-list selection
// (grammar-constrained steps).
static std::map<DecodeKey, std::unique_ptr<SampledRuntime>>
    g_sampled_grammar_runtimes;

static std::unique_ptr<SampledRuntime> build_sampled_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, bool gather = false) {
  diag::spec_diag_note_runtime_build();
  auto rt = std::make_unique<SampledRuntime>();
  // The same program-first lowering as the greedy runtime, with the plain loop
  // drawing instead of taking the mode: the step's consumer is the loop's
  // stochastic sample, and finishConsumer appends the selection node to the
  // step after the passes.
  DecodeGraphSpec spec =
      device_decode_spec(DecodeConsumer::SampleSelect, /*rows=*/1, gather);
  // The program is the declaration: the emitted graph carries none.
  spec.for_program = true;
  const bool steers = session.style_layer >= 0 && !session.style_vector.empty();
  if (steers) spec.steer_layer = session.style_layer;
  compiler::ProgramSpec ps;
  ps.loop = compiler::ProgramSpec::Loop::Plain;
  ps.stochastic = true;
  ps.listed = gather;
  ps.list_capacity = decode_list_capacity(spec);
  ps.name = "sampled";
  ps.prefill_graph = "prefill";
  ps.prompt_shape = {1};
  GraphIr ir = emit_decode_ir(recipe_for(m), spec);
  ProgramLowering lowered = lower_program(
      ir, ps, planner::IrPassPhase::Decode, spec.rewrite,
      /*skip_kv_append_fusion=*/false, /*fuse_silu_mul=*/false, spec.rows_mmq);
  rt->graph = std::move(lowered.graph);
  rt->program = std::move(lowered.program);
  if (rt->graph.nodes.empty()) return nullptr;
  auto s = planner::CpuResourceProvider::snapshot();
  if (!s) return nullptr;
  rt->snap = std::move(*s);
  {
    planner::AnalyticalCpuCostModel cost(rt->snap);
    auto p = planner::plan_execution(rt->graph, rt->snap, cost);
    if (!p) return nullptr;
    rt->plan = std::move(*p);
  }
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  rt->cuda = std::make_unique<planner::SonicCudaBackend>(
      kv_cache_spec(m.config), rt->graph, n_ctx, session.caches,
      session.cache_id);
  if (!rt->cuda->has_caches()) return nullptr;
  rt->cuda->bind_model(m);
  // Adopt a session's published recurrent state set (see build_decode_runtime).
  if (session.states) rt->cuda->share_caches(session);
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  if (steers) {
    if (!rt->cuda->set_steer(session.style_vector)) return nullptr;
    rt->steers = true;
    rt->steer_in = encode_steer(session.style_vector);
  }
  return rt;
}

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
  // Routed experts and recurrent state are never captured (§10, see
  // build_decode_runtime above).
  if (cuda_graph_decode_enabled() && !model_has_routed_experts(m) &&
      !model_has_recurrent_state(m)) {
    const uint64_t warm_pos = n_ctx > 0 ? n_ctx - 1 : 0;
    std::vector<sx::Bytes> warm_in{encode_i64(0), encode_i64(warm_pos)};
    rt->add_steer(warm_in);
    auto warm_run = [&]() -> bool {
      return bool(rt->exec->execute(rt->plan, rt->snap, warm_in));
    };
    rt->cuda->set_kv_write_suppressed(true);
    const bool warmed =
        rt->cuda->seed_token(0) && rt->cuda->set_pos(warm_pos) && warm_run();
    rt->cuda->set_kv_write_suppressed(false);
    if (warmed) {
      rt->cuda->synchronize();
      std::vector<sx::Bytes> in{encode_i64(0), encode_i64(0)};
      rt->add_steer(in);
      auto run = [&]() -> bool {
        return bool(rt->exec->execute(rt->plan, rt->snap, in));
      };
      if (rt->cuda->seed_token(0) && rt->cuda->set_pos(0))
        rt->prog = rt->cuda->record_step(run);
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
    if (!rt->cuda->stage_sample(*rt->prog, sampling, history) ||
        !rt->prog->replay())
      return -1;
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
static int verify_bucket_of(int rows) {
  for (int b : kVerifyBuckets)
    if (b >= rows) return b;
  return 0;
}

// The largest bucket that fits in `rows` positions, or 0 when none does. This
// is the widest step whose whole launch (its own rows plus the bucket's
// padding) stays inside the requested span.
static int verify_bucket_at_most(int rows) {
  int b = 0;
  for (int x : kVerifyBuckets)
    if (x <= rows) b = x;
  return b;
}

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

static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_verify_runtimes;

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

static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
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
static bool verify_capturable(const Gemma4Model& m) {
  return cuda_graph_decode_enabled() && !model_has_routed_experts(m) &&
         !model_has_recurrent_state(m);
}

static std::unique_ptr<VerifyRuntime>
build_verify_runtime(const Gemma4Model& m, uint64_t n_ctx, int rows,
                     const planner::KvCacheSession& session,
                     bool capture_hidden = false) {
  diag::spec_diag_note_runtime_build();
  auto rt = std::make_unique<VerifyRuntime>();
  DecodeGraphSpec spec =
      device_decode_spec(DecodeConsumer::Argmax, uint64_t(rows));
  spec.capture_hidden = capture_hidden;
  const bool steers = session.style_layer >= 0 && !session.style_vector.empty();
  if (steers) spec.steer_layer = session.style_layer;
  rt->graph = build_decode_graph(m, spec);
  if (rt->graph.nodes.empty()) return nullptr;

  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap) return nullptr;
  rt->snap = std::move(*snap);
  {
    planner::AnalyticalCpuCostModel cost(rt->snap);
    auto plan = planner::plan_execution(rt->graph, rt->snap, cost);
    if (!plan) return nullptr;
    rt->plan = std::move(*plan);
  }
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  rt->cuda = std::make_unique<planner::SonicCudaBackend>(
      kv_cache_spec(m.config, prefill_chunk_for_session(m.config, &session)),
      rt->graph, n_ctx, session.caches, session.cache_id);
  if (!rt->cuda->has_caches()) return nullptr;
  if ((session.states || session.mtp_hidden) && session.caches)
    rt->cuda->share_caches(session);
  rt->cuda->bind_model(m);
  // Bound to the session cache from construction. The capture records its
  // device pointers; the warm-up (in get_verify_runtime) runs with KV stores
  // suppressed, so no session row is touched.
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  rt->rows_capacity = rows;
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  if (steers) {
    if (!rt->cuda->set_steer(session.style_vector)) return nullptr;
    rt->steers = true;
    rt->steer_in = encode_steer(session.style_vector);
  }
  return rt;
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

static void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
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
static std::unique_ptr<VerifySet> take_verify_set(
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
static void rebind_verify_set(VerifySet& set,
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
static void register_verify_set(const Gemma4Model& m, uint64_t n_ctx,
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
static int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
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
static bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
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
static bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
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

static bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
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
static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t, int>,
                std::unique_ptr<VerifyRuntime>>
    g_repro_verify_runtimes;

// The non-greedy one-row runtime the repro prefill's last prompt token runs
// through. Built once per session cache and reused across requests; unlike the
// verify set it has no capture, so each call stages its own token and position.
// Keeping it here rather than building one per prefill keeps the pp number a
// measurement of the arithmetic, not of a graph build.
static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<DecodeRuntime>>
    g_repro_eval_runtimes;

static VerifyRuntime* get_repro_verify_runtime(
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
static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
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
static DecodeRuntime* spec_resolve_probe(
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
                                       yield_need + chunk_bytes);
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
                                       yield_need + chunk_bytes);
      }
    }
  }
  const planner::KvCacheSpec spec = kv_cache_spec(m.config, chunk);
  auto caches = planner::SonicCudaBackend::allocate_cache_set(spec, n_ctx,
                                                              capacity);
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
  uint64_t reach = n_ctx;
  for (const planner::KvCacheSpec::Layer& l : spec.layers)
    if (l.window == 0) reach = std::min(reach, capacity);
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

static std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, int>,
                std::unique_ptr<RecklessVerifyRuntime>>
    g_reckless_verify_runtimes;

static std::unique_ptr<RecklessVerifyRuntime> build_reckless_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  diag::spec_diag_note_runtime_build();
  auto rt = std::make_unique<RecklessVerifyRuntime>();
  GraphIr ir = emit_prefill_ir(recipe_for(m), uint64_t(rows));
  const bool mmq = quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
                   uint64_t(rows) >= quant::cuda::mmq_min_n();
  rt->graph = lower_graph(
      ir, planner::IrPassPhase::Prefill, mmq, /*dynamic_extent=*/0,
      /*skip_kv_append_fusion=*/false,
      /*fuse_silu_mul=*/numerics_profile() == NumericsProfile::Standard);
  if (rt->graph.nodes.empty()) return nullptr;
  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap) return nullptr;
  rt->snap = std::move(*snap);
  {
    planner::AnalyticalCpuCostModel cost(rt->snap);
    auto plan = planner::plan_execution(rt->graph, rt->snap, cost);
    if (!plan) return nullptr;
    rt->plan = std::move(*plan);
  }
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  rt->cuda = std::make_unique<planner::SonicCudaBackend>(
      kv_cache_spec(m.config), rt->graph, n_ctx, session.caches,
      session.cache_id);
  if (!rt->cuda->has_caches()) return nullptr;
  rt->cuda->bind_model(m);
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  return rt;
}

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
static bool run_verify_step(const Gemma4Model& m,
                            planner::KvCacheSession& session,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos, VerifyRuntime* rt,
                            std::span<int64_t> out, const char* tag,
                            bool tentative_states = false) {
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

// ---------------------------------------------------------------------------
// MTP speculative decoding (Qwen4 blk.40): the tower drafts k tokens, the
// trunk's verify step confirms the longest matching prefix, and the tower's
// hidden batch catches its KV/QSA state up to the accepted rows.
// ---------------------------------------------------------------------------

// Whether the model's MTP tower is usable: the recipe carries the tower and its
// block is full attention with a QSA indexer (the tower's own state slot).
static bool mtp_cfg_ok(const Gemma4Model& m) {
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
static bool mtp_session_boot_ok(const Gemma4Model& m,
                                const planner::KvCacheSession& session) {
  return mtp_session_check(m, session, 0, 0);
}

// Live invariant after any prompt catch-up or decode iteration: the trunk
// stands at `trunk_pos` with the last hidden row pending, the tower's KV/QSA
// stand one row behind it (`mtp_pos = trunk_pos - 1`).
static bool mtp_session_ready(const Gemma4Model& m,
                              const planner::KvCacheSession& session,
                              uint64_t trunk_pos, uint64_t mtp_pos) {
  return trunk_pos > 0 && mtp_pos + 1 == trunk_pos &&
         mtp_session_check(m, session, trunk_pos, mtp_pos);
}

// Build one executable tower graph bound to the session's cache, state set and
// hidden buffers. The backend adopts the session state set before bind_model so
// it stays in place (bind_model only allocates when none was adopted).
static std::unique_ptr<MtpStepRuntime> build_mtp_step_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, planner::Graph graph) {
  if (graph.nodes.empty()) return nullptr;
  auto rt = std::make_unique<MtpStepRuntime>();
  rt->graph = std::move(graph);
  auto snap = planner::CpuResourceProvider::snapshot();
  if (!snap) return nullptr;
  rt->snap = std::move(*snap);
  {
    planner::AnalyticalCpuCostModel cost(rt->snap);
    auto plan = planner::plan_execution(rt->graph, rt->snap, cost);
    if (!plan) return nullptr;
    rt->plan = std::move(*plan);
  }
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  rt->cuda = std::make_unique<planner::SonicCudaBackend>(
      kv_cache_spec(m.config, prefill_chunk_for_session(m.config, &session)),
      rt->graph, n_ctx, session.caches, session.cache_id);
  if (!rt->cuda->has_caches()) return nullptr;
  if (session.states || session.mtp_hidden) rt->cuda->share_caches(session);
  rt->cuda->bind_model(m);
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  return rt;
}

static planner::Graph lower_mtp_draft_graph(const Gemma4Model& m) {
  GraphIr ir = emit_mtp_draft_ir(recipe_for(m));
  DecodeGraphSpec spec = device_decode_spec(DecodeConsumer::Argmax, 1);
  return lower_decode_graph(ir, spec);
}

static planner::Graph lower_mtp_batch_graph(const Gemma4Model& m,
                                            uint64_t rows) {
  GraphIr ir = emit_mtp_batch_ir(recipe_for(m), rows, /*dynamic_extent=*/false);
  const uint64_t mmq_min_n =
      std::max<uint64_t>(uint64_t(quant::cuda::mmq_min_n()), 1);
  return lower_graph(
      ir, planner::IrPassPhase::Prefill,
      quant::cuda::q8_1_enabled() && quant::cuda::mmq_enabled() &&
          rows >= mmq_min_n,
      /*dynamic_extent=*/0, /*skip_kv_append_fusion=*/false,
      /*fuse_silu_mul=*/numerics_profile() == NumericsProfile::Standard);
}

static MtpRuntime* get_mtp_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                   planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!mtp_enabled(m) || !mtp_cfg_ok(m)) return nullptr;
  if (!session.caches || session.cache_id == 0 || session.n_ctx == 0)
    return nullptr;
  if (!kv_session_publish_states(m, session)) return nullptr;
  if (!session.states || !session.mtp_hidden) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id, uint64_t(0));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_mtp_runtimes.find(key);
    if (it != g_mtp_runtimes.end()) return it->second.get();
  }
  auto rt = std::make_unique<MtpRuntime>();
  {
    planner::Graph draft = lower_mtp_draft_graph(m);
    rt->draft = build_mtp_step_runtime(m, n_ctx, session, std::move(draft));
    if (!rt->draft) {
      std::cerr << "[mtp] draft runtime build failed\n";
      return nullptr;
    }
  }
  {
    // The one-token trunk capture: the full decode graph with hidden capture,
    // run once when the session has no pending hidden row yet.
    DecodeGraphSpec spec = device_decode_spec(DecodeConsumer::Argmax, 1);
    spec.capture_hidden = true;
    planner::Graph g = build_decode_graph(m, spec);
    rt->capture1 = build_mtp_step_runtime(m, n_ctx, session, std::move(g));
    if (!rt->capture1) {
      std::cerr << "[mtp] capture runtime build failed\n";
      return nullptr;
    }
  }
  if (tune_resolution_failed("mtp runtime")) return nullptr;
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_mtp_runtimes.find(key);
  if (it != g_mtp_runtimes.end()) return it->second.get();
  MtpRuntime* raw = rt.get();
  g_mtp_runtimes.emplace(key, std::move(rt));
  return raw;
}

static MtpStepRuntime* get_mtp_batch_runtime(MtpRuntime& mtp,
                                             const Gemma4Model& m,
                                             uint64_t n_ctx,
                                             planner::KvCacheSession& session,
                                             uint64_t rows) {
  if (rows == 0) return nullptr;
  const PlannerEnv env_now = planner_env();
  if (!mtp.batch_env_set || !(mtp.batch_env == env_now)) {
    mtp.batches.clear();
    mtp.batch_env = env_now;
    mtp.batch_env_set = true;
  }
  auto it = mtp.batches.find(rows);
  if (it != mtp.batches.end()) return it->second.get();
  planner::Graph g = lower_mtp_batch_graph(m, rows);
  auto rt = build_mtp_step_runtime(m, n_ctx, session, std::move(g));
  if (!rt || tune_resolution_failed("mtp batch runtime")) {
    std::cerr << "[mtp] batch runtime build failed (rows=" << rows << ")\n";
    return nullptr;
  }
  MtpStepRuntime* raw = rt.get();
  mtp.batches.emplace(rows, std::move(rt));
  return raw;
}

static VerifyRuntime* get_mtp_verify(MtpRuntime& mtp, const Gemma4Model& m,
                                     uint64_t n_ctx,
                                     planner::KvCacheSession& session,
                                     int rows) {
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  auto it = mtp.verifies.find(bucket);
  if (it != mtp.verifies.end()) return it->second.get();
  auto rt = build_verify_runtime(m, n_ctx, bucket, session,
                                 /*capture_hidden=*/true);
  if (!rt || tune_resolution_failed("mtp verify runtime")) {
    std::cerr << "[mtp] verify runtime build failed (rows=" << bucket << ")\n";
    mtp.verifies.emplace(bucket, nullptr);
    return nullptr;
  }
  VerifyRuntime* raw = rt.get();
  mtp.verifies.emplace(bucket, std::move(rt));
  return raw;
}

// One single-row tower step (capture1 or draft): seed the token and position
// slots, execute, and read the float result.
static bool mtp_exec1(MtpStepRuntime& rt, uint64_t token, uint64_t pos,
                      float* out, const char* tag) {
  if (!rt.cuda->seed_token(token) || !rt.cuda->set_pos(pos)) {
    std::cerr << tag << "staging failed\n";
    return false;
  }
  std::vector<sx::Bytes> in{encode_i64(token), encode_i64(pos)};
  auto res = rt.exec->execute(rt.plan, rt.snap, in);
  if (!res) {
    std::cerr << tag << "execute failed: " << res.error().message << "\n";
    clear_cuda_oom();
    return false;
  }
  if (res->outputs.empty() || res->outputs[0].size() < sizeof(float)) {
    std::cerr << tag << "no outputs\n";
    return false;
  }
  *out = *reinterpret_cast<const float*>(res->outputs[0].data());
  return true;
}

// Run the tower's hidden batch over `feed` at `start_pos`: advances the
// tower's KV/QSA and captures the tower's residual rows into hcap.
static bool mtp_run_batch(const Gemma4Model& m, planner::KvCacheSession& session,
                          MtpRuntime& mtp, uint64_t n_ctx,
                          std::span<const uint64_t> feed, uint64_t start_pos,
                          const char* tag) {
  const uint64_t rows = feed.size();
  if (rows == 0) return true;
  MtpStepRuntime* rt =
      get_mtp_batch_runtime(mtp, m, n_ctx, session, rows);
  if (!rt) {
    std::cerr << tag << "no runtime (rows=" << rows << ")\n";
    return false;
  }
  if (!rt->cuda->set_prefill_tokens(feed) || !rt->cuda->set_pos(start_pos)) {
    std::cerr << tag << "staging failed\n";
    return false;
  }
  std::vector<sx::Bytes> in{encode_tokens(feed), encode_i64(start_pos)};
  auto res = rt->exec->execute(rt->plan, rt->snap, in,
                               /*segment_extent=*/rows);
  if (!res) {
    std::cerr << tag << "execute failed: " << res.error().message << "\n";
    clear_cuda_oom();
    return false;
  }
  return true;
}

// Advance the tower through one prompt segment's captured trunk hidden rows.
// The hidden-buffer invariant of the tower: row r of the tower's KV pairs H_r
// (the trunk hidden at position r) with the embedding of token r+1, so a
// segment ending at `pos + nseg` with the trunk now standing there leaves the
// tower at `pos + nseg - 1` with the segment's last trunk hidden pending.
static bool mtp_prompt_catchup(const Gemma4Model& m,
                               planner::KvCacheSession& session,
                               MtpRuntime& mtp, uint64_t n_ctx,
                               std::span<const uint64_t> prompt, uint64_t off,
                               uint64_t nseg, uint64_t pos) {
  if (!session.mtp_hidden) {
    std::cerr << "[mtp] catch-up: no hidden buffers\n";
    return false;
  }
  auto* hid = static_cast<planner::MtpHiddenDev*>(session.mtp_hidden.get());
  auto copy_err = [](const char* what,
                     const std::expected<void, std::string>& r) {
    if (r) return true;
    std::cerr << "[mtp] catch-up copy failed (" << what << "): " << r.error()
              << "\n";
    return false;
  };
  const bool first_segment = (pos == 0 && off == 0);
  if (first_segment) {
    // Positions 0..nseg-1 were captured into hcap rows 0..nseg-1 by the trunk
    // segment. The tower consumes pairs (H_r, t_{r+1}) for r = 0..nseg-2; row
    // nseg-1 stays pending for the next step.
    const uint64_t rows = nseg > 1 ? nseg - 1 : 0;
    if (rows > 0 &&
        !copy_err("hcap->hin", hid->copy_hcap_to_hin(0, 0, rows)))
      return false;
    if (!copy_err("hcap->pending",
                  hid->copy_hcap_to_pending(nseg - 1)))
      return false;
    if (rows > 0 &&
        !mtp_run_batch(m, session, mtp, n_ctx,
                       prompt.subspan(off + 1, rows), /*start_pos=*/0,
                       "[mtp] prompt batch: "))
      return false;
    return true;
  }
  // A later segment continues from the pending row (H_{pos-1}) and the rows
  // the trunk segment just captured into hcap[0..nseg-1].
  if (!copy_err("pending->hin", hid->copy_pending_to_hin())) return false;
  if (nseg > 1 && !copy_err("hcap->hin", hid->copy_hcap_to_hin(1, 0, nseg - 1)))
    return false;
  if (!copy_err("hcap->pending", hid->copy_hcap_to_pending(nseg - 1)))
    return false;
  if (!mtp_run_batch(m, session, mtp, n_ctx, prompt.subspan(off, nseg),
                     pos - 1, "[mtp] prompt batch: "))
    return false;
  return true;
}

// Greedy MTP decode loop. `token` is the next input at position `pos`, and
// `step` tokens have already been emitted; the loop emits into `tokens` until
// full. Returns the number of tokens emitted.
static uint64_t run_mtp_greedy_steps(const Gemma4Model& m,
                                     planner::KvCacheSession& session,
                                     MtpRuntime& mtp, uint64_t n_ctx,
                                     uint64_t token, uint64_t pos,
                                     std::span<int64_t> tokens, uint64_t step,
                                     const EmitHook* on_emit,
                                     std::chrono::steady_clock::time_point*
                                         t_first) {
  if (!session.states || !session.mtp_hidden) return step;
  auto* set = static_cast<planner::StateSetDev*>(session.states.get());
  auto* hid = static_cast<planner::MtpHiddenDev*>(session.mtp_hidden.get());
  const uint32_t mtp_layer = uint32_t(recipe_for(m).blocks.size());
  const uint32_t k_max = mtp_draft_count();
  const uint64_t limit = kv_position_limit(session);
  uint64_t steps = 0, emitted = 0, drafts_n = 0, accepted_n = 0;
  auto fail = [](const char* what, const std::string& err) {
    std::cerr << "[mtp] " << what << ": " << err << "\n";
    return false;
  };
  while (step < tokens.size()) {
    // Boot (no prompt): one trunk capture at position 0 produces the first
    // token and the first trunk hidden row, which becomes the pending row.
    if (pos == 0 && step == 0) {
      if (!mtp.capture1) break;
      float next_f = -1.0f;
      if (!mtp_exec1(*mtp.capture1, token, 0, &next_f, "[mtp] capture: "))
        break;
      if (next_f < 0.0f) break;
      const int64_t next = int64_t(next_f);
      auto cr = hid->copy_hcap_to_pending(0);
      if (!cr) {
        fail("boot pending copy failed", cr.error());
        break;
      }
      const size_t took = emit_take(on_emit, &next, 1);
      if (took == 0) break;
      if (t_first && step == 0) *t_first = std::chrono::steady_clock::now();
      tokens[step] = next;
      token = uint64_t(next);
      pos = 1;
      step += 1;
      emitted += 1;
      ++steps;
      continue;
    }
    if (!mtp_session_ready(m, session, pos, pos - 1)) {
      std::cerr << "[mtp] tower state out of step (pos=" << pos
                << "); stopping\n";
      break;
    }
    // Pick the largest draft count whose verify bucket fits the cache and
    // whose verify runtime can be built.
    uint32_t k = k_max;
    VerifyRuntime* vrt = nullptr;
    while (k > 0) {
      const int bucket = verify_bucket_of(int(k) + 1);
      if (bucket == 0 || pos + uint64_t(bucket) > limit) {
        --k;
        continue;
      }
      if (mtp.verifies.count(bucket) && !mtp.verifies[bucket]) {
        --k;
        continue;
      }
      vrt = get_mtp_verify(mtp, m, n_ctx, session, int(k) + 1);
      if (vrt) break;
      --k;
    }
    bool draft_failed = false;
    std::vector<int64_t> drafts;
    if (k > 0) {
      if (!mtp.draft) break;
      planner::QsaStateDev& qs =
          set->qsa(std::get<SelfAttention>(recipe_for(m).mtp->block.mixer)
                       .indexer->state);
      auto mr = qs.mark(mtp_layer);
      if (!mr) {
        if (fail("mark failed", mr.error())) break;
        break;
      }
      bool marked = true;
      auto rw = [&]() {
        if (!marked) return true;
        marked = false;
        auto r = qs.rewind(mtp_layer, 0);
        if (!r) {
          fail("rewind failed", r.error());
          return false;
        }
        return true;
      };
      auto cr = hid->copy_pending_to_hin();
      if (!cr) {
        fail("pending->hin failed", cr.error());
        rw();
        break;
      }
      uint64_t cur = token;
      drafts.reserve(k);
      for (uint32_t j = 0; j < k; ++j) {
        float d_f = -1.0f;
        if (!mtp_exec1(*mtp.draft, cur, pos - 1 + j, &d_f,
                       "[mtp] draft: ")) {
          draft_failed = true;
          break;
        }
        if (d_f < 0.0f) {
          draft_failed = true;
          break;
        }
        const int64_t d = int64_t(d_f);
        drafts.push_back(d);
        cur = uint64_t(d);
        ++drafts_n;
      }
      if (!rw()) break;
      if (draft_failed || drafts.size() != k) {
        clear_cuda_oom();
        drafts.clear();
        k = 0;
      }
    }
    if (k == 0) {
      // Single plain step: capture the trunk hidden row, advance the tower
      // through the one pending pair, emit the token.
      if (!mtp.capture1) break;
      float next_f = -1.0f;
      if (!mtp_exec1(*mtp.capture1, token, pos, &next_f, "[mtp] step: "))
        break;
      if (next_f < 0.0f) break;
      const int64_t next = int64_t(next_f);
      auto cr = hid->copy_pending_to_hin();
      if (!cr) {
        fail("pending->hin failed", cr.error());
        break;
      }
      cr = hid->copy_hcap_to_pending(0);
      if (!cr) {
        fail("hcap->pending failed", cr.error());
        break;
      }
      const uint64_t feed1 = token;
      if (!mtp_run_batch(m, session, mtp, n_ctx,
                         std::span<const uint64_t>(&feed1, 1), pos - 1,
                         "[mtp] step batch: "))
        break;
      if (emit_take(on_emit, &next, 1) == 0) break;
      if (t_first && step == 0) *t_first = std::chrono::steady_clock::now();
      tokens[step] = next;
      token = uint64_t(next);
      pos += 1;
      step += 1;
      emitted += 1;
      ++steps;
      continue;
    }
    // Verify the feed [token, drafts...] through the trunk, tentatively.
    std::vector<uint64_t> feed(k + 1);
    feed[0] = token;
    for (uint32_t j = 0; j < k; ++j) feed[1 + j] = uint64_t(drafts[j]);
    std::vector<int64_t> out_v(k + 1, -1);
    if (!run_verify_step(m, session, feed, pos, vrt, out_v,
                         "[mtp] verify: ", /*tentative_states=*/true)) {
      (void)verify_resolve_states(m, session, 0);
      break;
    }
    uint32_t a = 0;
    while (a < k && out_v[a] == drafts[a]) ++a;
    if (a > 0) accepted_n += a;
    if (mtp_diag_enabled()) {
      std::fprintf(stderr, "[mtp] step pos=%llu step=%llu k=%u a=%u drafts=",
                   (unsigned long long)pos, (unsigned long long)step,
                   unsigned(k), unsigned(a));
      for (uint32_t j = 0; j < drafts.size(); ++j)
        std::fprintf(stderr, "%s%lld", j ? "," : "", (long long)drafts[j]);
      std::fprintf(stderr, " out=");
      for (uint32_t j = 0; j < out_v.size(); ++j)
        std::fprintf(stderr, "%s%lld", j ? "," : "", (long long)out_v[j]);
      std::fprintf(stderr, "\n");
    }
    std::vector<int64_t> E;
    E.reserve(a + 1);
    for (uint32_t j = 0; j < a; ++j) E.push_back(drafts[j]);
    E.push_back(out_v[a]);
    const uint64_t remaining = tokens.size() - step;
    const size_t e = size_t(std::min<uint64_t>(a + 1, remaining));
    const size_t m_emit = emit_take(on_emit, E.data(), e);
    // The trunk state must stand where the last emitted token is pending:
    // `m_emit` rows consumed from the verify feed.
    const uint64_t rows_keep = uint64_t(m_emit);
    if (!verify_resolve_states(m, session, rows_keep)) break;
    for (size_t j = 0; j < m_emit; ++j) tokens[step + j] = E[j];
    if (m_emit > 0 && t_first && step == 0)
      *t_first = std::chrono::steady_clock::now();
    if (rows_keep == 0) break;
    // Catch the tower up through the accepted rows: row 0 uses the previous
    // pending hidden, rows 1.. use the verify's captured trunk hidden rows.
    auto cr = hid->copy_pending_to_hin();
    if (!cr) {
      fail("pending->hin failed", cr.error());
      break;
    }
    if (rows_keep > 1) {
      cr = hid->copy_hcap_to_hin(1, 0, rows_keep - 1);
      if (!cr) {
        fail("hcap->hin failed", cr.error());
        break;
      }
    }
    cr = hid->copy_hcap_to_pending(rows_keep - 1);
    if (!cr) {
      fail("hcap->pending failed", cr.error());
      break;
    }
    if (!mtp_run_batch(m, session, mtp, n_ctx,
                       std::span<const uint64_t>(feed.data(), rows_keep),
                       pos - 1, "[mtp] catch-up: "))
      break;
    token = uint64_t(E[rows_keep - 1]);
    pos += rows_keep;
    step += m_emit;
    emitted += m_emit;
    ++steps;
    if (m_emit < e) break;
  }
  if (mtp_diag_enabled()) {
    std::fprintf(stderr,
                 "[mtp] steps=%llu emitted=%llu drafts=%llu accepted=%llu "
                 "avg_emit_per_step=%.3f avg_accept=%.3f\n",
                 (unsigned long long)steps, (unsigned long long)emitted,
                 (unsigned long long)drafts_n,
                 (unsigned long long)accepted_n,
                 steps ? double(emitted) / double(steps) : 0.0,
                 drafts_n ? double(accepted_n) / double(drafts_n) : 0.0);
  }
  return step;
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

bool spec_step_spine_cuda(const Gemma4Model& m, uint64_t last_token,
                          std::span<const uint64_t> drafts,
                          planner::KvCacheSession& session,
                          std::span<int64_t> out, uint64_t* accepted_out) {
  auto fail = [](const char* why) {
    std::cerr << "[spec] spec_step: " << why << "\n";
    return false;
  };
  if (drafts.empty() || drafts.size() + 1 > size_t(planner::kMaxVerifyRows))
    return fail("bad draft length");
  if (out.size() < drafts.size() + 1) return fail("output too small");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  // The valid length: the history is exactly the tokens whose KV is resident,
  // so the token the previous step sampled (last_token) goes at start_pos and
  // the drafts at start_pos+1 .. start_pos+k.
  const uint64_t start_pos = uint64_t(session.filled_tokens.size());
  const size_t rows = drafts.size() + 1;
  if (start_pos + rows > kv_position_limit(session))
    return fail("positions exceed the session cache");

  // Row i's context ends at drafts[i-1] (row 0 at last_token), so its argmax is
  // the plain-decode greedy token at position start_pos+i+1.
  std::vector<uint64_t> feed(rows);
  feed[0] = last_token;
  for (size_t i = 0; i < drafts.size(); ++i) feed[i + 1] = drafts[i];
  std::vector<int64_t> row_argmax(rows, -1);
  if (!verify_step_spine_cuda(m, feed, start_pos, session, row_argmax)) {
    if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
    return fail("verify step failed");
  }

  uint64_t accepted = 0;
  while (accepted < drafts.size() &&
         row_argmax[size_t(accepted)] == int64_t(drafts[size_t(accepted)]))
    ++accepted;
  // The committed run is the fed rows 0..accepted (last_token plus the
  // accepted drafts); the verifier's own token is sampled, not fed.
  if (model_has_recurrent_state(m) &&
      !verify_resolve_states(m, session, accepted + 1))
    return fail("state commit failed");
  for (uint64_t i = 0; i < accepted; ++i) out[i] = int64_t(drafts[size_t(i)]);
  out[accepted] = row_argmax[size_t(accepted)];
  if (accepted_out) *accepted_out = accepted;

  // Rollback: the verify wrote all rows, but only start_pos .. start_pos+accepted
  // belong to the accepted run. The rest are dead entries past the valid length:
  // no later attention extent reaches them (an extent at position p reads only
  // positions <= p), and the next steps overwrite them in order. The session
  // history records the accepted tokens only, so a later prefix match cannot
  // reuse a KV row computed from a rejected draft.
  session.filled_tokens.push_back(last_token);
  for (uint64_t i = 0; i < accepted; ++i)
    session.filled_tokens.push_back(drafts[size_t(i)]);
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
namespace {
void ledger_first_decode() {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true, std::memory_order_relaxed))
    device_ledger_report("first-decode");
}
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
}  // namespace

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
      ok = rt->cuda->stage_chunk(*rt->prog_one, float(token), positions) &&
           rt->prog_one->replay() &&
           rt->cuda->read_chunk_tokens(&next_f, 1);
    } else if (replay_ok && rt->step_at(pos)) {
      hal::StepProgram* step_prog = rt->step_at(pos);
      ok = rt->cuda->set_pos(pos) && step_prog->replay() &&
           rt->cuda->read_token(&next_f);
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
      if (!rt->cuda->stage_chunk(*rt->prog, carry, positions) ||
          !rt->prog->replay() ||
          !rt->cuda->read_chunk_tokens(out.data(), chunk)) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] chunk at step " << step << " failed\n";
        break;
      }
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
      if (!step_prog || !step_prog->replay()) {
        if (nvtx_enabled()) nvtxRangePop();
        std::cerr << "[spine] step " << step << " graph replay failed\n";
        break;
      }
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

uint64_t spec_generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                                  uint64_t start_pos, std::span<int64_t> tokens,
                                  uint64_t n_ctx, const char* draft_strategy,
                                  planner::KvCacheSession* session) {
  const LedgerTurn ledger_turn(session);
  if (m.weights.blocks.empty() || start_token >= m.config.vocab_size) return 0;
  if (n_ctx == 0) n_ctx = start_pos + tokens.size();
  rebalance_pool_at_request(m, session, start_pos);
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  DecodeRuntime* rt = get_decode_runtime(m, n_ctx, session);
  if (!rt || !rt->program.valid || !rt->program.speculative) return 0;
  rt->cuda->seed_token(start_token);
  planner::KvCacheSession local;
  planner::KvCacheSession* kv = session;
  if (!kv) {
    rt->cuda->publish_cache(local);
    kv = &local;
  }
  return run_spec_program_steps(m, *rt, rt->program, start_token, start_pos,
                                tokens, 0, *kv, {}, nullptr,
                                draft_strategy);
}

// RAII: install `rec` as this thread's plan recorder for the scope, so an early
// return cannot leave a dangling recorder installed.
namespace {
struct RecorderScope {
  explicit RecorderScope(planner::PlanRecorder* rec) { planner::set_thread_recorder(rec); }
  ~RecorderScope() { planner::set_thread_recorder(nullptr); }
  RecorderScope(const RecorderScope&) = delete;
  RecorderScope& operator=(const RecorderScope&) = delete;
};

const char* arch_name(ModelArch a) {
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
std::string device_identity() {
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
bool decode_step_through_executor(DecodeRuntime& rt, uint64_t token, uint64_t pos,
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
}  // namespace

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
#else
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

// ---------------------------------------------------------------------------
// Prefill + decode (CUDA spine). Same token-stream contract as the CPU
// generate_prefill_spine, but the prefill fills the device-resident KV caches
// (SonicCudaBackend::prefill: batched f32 matmul + flash attention) and the
// decode runs through the CUDA spine loop. lm_head uses the CUDA backend so the
// first-token logits match the device spine's lm-head arithmetic.
// ---------------------------------------------------------------------------
#ifdef SONICBOOM_USE_CUDA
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

// A non-greedy CUDA decode runtime: the full [vocab] logits reach the host each
// step, where the greedy graph reduces them to an argmax on the device. Built
// per call — a throwaway runtime, not the cached greedy one. `raw_logits` keeps
// the model's logit softcap off the output path: the logit dump wants the
// softcapped distribution from the graph, the perplexity scorer wants the raw
// one so it can apply the cap itself (f32, host) before the softmax.
static std::unique_ptr<DecodeRuntime> build_eval_runtime(
    const Gemma4Model& m, uint64_t n_ctx, bool raw_logits,
    const planner::KvCacheSession* session = nullptr) {
  auto rt = std::make_unique<DecodeRuntime>();
  DecodeGraphSpec spec = device_decode_spec(
      raw_logits ? DecodeConsumer::PrecapLogits : DecodeConsumer::Logits);
  const bool steers = session && session->style_layer >= 0 &&
                      !session->style_vector.empty();
  if (steers) spec.steer_layer = session->style_layer;
  rt->graph = build_decode_graph(m, spec);
  auto s = planner::CpuResourceProvider::snapshot();
  if (!s) return nullptr;
  rt->snap = std::move(*s);
  planner::AnalyticalCpuCostModel cost(rt->snap);
  auto p = planner::plan_execution(rt->graph, rt->snap, cost);
  if (!p) return nullptr;
  rt->plan = std::move(*p);
  rt->cpu = std::make_unique<planner::SonicBackend>(m, rt->graph);
  if (session) {
    if (!session->caches) return nullptr;
    rt->cuda = std::make_unique<planner::SonicCudaBackend>(
        kv_cache_spec(m.config), rt->graph, n_ctx, session->caches,
        session->cache_id);
    if (!rt->cuda->has_caches()) return nullptr;
  } else {
    rt->cuda = std::make_unique<planner::SonicCudaBackend>(
        kv_cache_spec(m.config), rt->graph, n_ctx);
  }
  rt->cuda->bind_model(m);
  // Adopt a session's published recurrent state set (see build_decode_runtime):
  // the prefill segments share this backend's state set, so a reuse that starts
  // past 0 must find the state where the KV rows are.
  if (session && session->states) rt->cuda->share_caches(*session);
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  if (steers) {
    if (!rt->cuda->set_steer(session->style_vector)) return nullptr;
    rt->steers = true;
    rt->steer_in = encode_steer(session->style_vector);
  }
  return rt;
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
    const bool layer_major =
        layer_major_enabled() && n > chunk && !repro_prefill && !mtp_active &&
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
      const bool ok = rt->cuda->stage_chunk(*rt->prog, carry, positions) &&
                      rt->prog->replay() &&
                      rt->cuda->read_chunk_tokens(out.data(), chunk);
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
      if (!step_prog || !step_prog->replay()) {
        std::cerr << "[prefill-spine-cuda] step " << step
                  << " graph replay failed\n";
        break;
      }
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

namespace {

// Shared teacher-forced scoring loop. Fills `trace` when non-null (top_k > 0):
// one row per scored position with the full-distribution logsumexp, the argmax
// and the k largest scored logits. A min-heap keeps the head without sorting
// the vocabulary; the rows are then emitted descending.
bool score_spine_cuda_impl(const Gemma4Model& m,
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

}  // namespace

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

namespace {

// Prefill-path corpus scoring (gate v2). The corpus is run through the same
// chunked prefill segments generation uses — same IR, same lowering phase, same
// planner and kernels — and every segment's hidden columns are projected
// through the lm-head, so prefill-only kernel choices are visible in the scored
// distribution. Segment boundaries follow prefill_decode_cuda_impl exactly
// (absolute multiples of the ring/chunk), and the deferred KV append of each
// segment is what the next segment attends over. No CUDA-graph replay: this
// path needs each segment's hidden output on the host, and a replay does not
// surface it.
bool score_spine_cuda_prefill_impl(const Gemma4Model& m,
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

}  // namespace

bool score_spine_cuda_prefill_trace(const Gemma4Model& m,
                                    std::span<const uint64_t> tokens,
                                    uint64_t n_ctx, size_t top_k,
                                    ScoreTrace& trace, double& sum_nll,
                                    uint64_t& n_scored) {
  return score_spine_cuda_prefill_impl(m, tokens, n_ctx, top_k, &trace,
                                       sum_nll, n_scored);
}

namespace {

// Whether the reuse boundary is held back onto a prefill chunk boundary when a
// seeded prefix would otherwise end with a one-token final segment.
// SONICBOOM_PREFIX_ALIGN=0 restores the old boundary (divergence analysis).
bool prefix_align_enabled() {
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
uint64_t accepted_reuse_len(const Gemma4Model& m,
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

} // namespace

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
#else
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

} // namespace sonicboom::model
