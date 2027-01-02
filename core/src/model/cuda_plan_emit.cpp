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
static bool envOn(const char *name) {
  const char *e = std::getenv(name);
  return e && *e && *e != '0';
}


static void analysisReport(mlir::ModuleOp module, llvm::StringRef label,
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


static void maybe_analyze(mlir::ModuleOp module, llvm::StringRef label) {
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
static planner::Graph lower_resolved(mlir::ModuleOp module,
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
                           uint64_t dynamic_extent) {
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
                           uint64_t dynamic_extent,
                           bool skip_kv_append_fusion,
                           bool fuse_silu_mul,
                           bool rows_mmq) {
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
DecodeGraphSpec device_decode_spec(DecodeConsumer consumer,
                                          uint64_t rows,
                                          bool allowed_list) {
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

#ifdef SONICBOOM_USE_CUDA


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


// Route host-memory-space compute tasks (Embedding / Softcap) to the CPU backend
// and leave device-memory-space tasks on the CUDA backend. Shared by the decode
// and prefill runtimes so each executor gets the same placement overrides.
void route_host_tasks(planner::RuntimeExecutor& exec,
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
bool tune_resolution_failed(const char* where) {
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
std::unique_ptr<DecodeRuntime> build_decode_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const GraphTransform* transform,
    const planner::KvCacheSession* session, bool gather) {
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
    // An explicit per-session gkvgc config wins over the environment for this
    // runtime (the cache set was allocated against it by
    // kv_session_allocate_capacity). Must run before bind_model: workspaces
    // are sized from the config at first bind, and the prefill segment
    // backends inherit kv_gc_ through share_caches below.
    if (session->kv_gc_cfg_explicit)
      rt->cuda->apply_kv_gc_config(session->kv_gc_cfg);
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


std::unique_ptr<SampledRuntime> build_sampled_runtime(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, bool gather) {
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
  if (session.kv_gc_cfg_explicit)
    rt->cuda->apply_kv_gc_config(session.kv_gc_cfg);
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


std::unique_ptr<VerifyRuntime>
build_verify_runtime(const Gemma4Model& m, uint64_t n_ctx, int rows,
                     const planner::KvCacheSession& session,
                     bool capture_hidden) {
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
  if (session.kv_gc_cfg_explicit)
    rt->cuda->apply_kv_gc_config(session.kv_gc_cfg);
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


std::unique_ptr<RecklessVerifyRuntime> build_reckless_verify_runtime(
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
  if (session.kv_gc_cfg_explicit)
    rt->cuda->apply_kv_gc_config(session.kv_gc_cfg);
  rt->cuda->bind_model(m);
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  rt->exec = std::make_unique<planner::RuntimeExecutor>(
      std::map<planner::BackendTag, planner::Backend*>{
          {planner::BackendTag::Sonic, rt->cuda.get()}});
  route_host_tasks(*rt->exec, rt->plan, *rt->cpu);
  return rt;
}


// Build one executable tower graph bound to the session's cache, state set and
// hidden buffers. The backend adopts the session state set before bind_model so
// it stays in place (bind_model only allocates when none was adopted).
std::unique_ptr<MtpStepRuntime> build_mtp_step_runtime(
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
  if (session.kv_gc_cfg_explicit)
    rt->cuda->apply_kv_gc_config(session.kv_gc_cfg);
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


planner::Graph lower_mtp_draft_graph(const Gemma4Model& m) {
  GraphIr ir = emit_mtp_draft_ir(recipe_for(m));
  DecodeGraphSpec spec = device_decode_spec(DecodeConsumer::Argmax, 1);
  return lower_decode_graph(ir, spec);
}


planner::Graph lower_mtp_batch_graph(const Gemma4Model& m,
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


// A non-greedy CUDA decode runtime: the full [vocab] logits reach the host each
// step, where the greedy graph reduces them to an argmax on the device. Built
// per call — a throwaway runtime, not the cached greedy one. `raw_logits` keeps
// the model's logit softcap off the output path: the logit dump wants the
// softcapped distribution from the graph, the perplexity scorer wants the raw
// one so it can apply the cap itself (f32, host) before the softmax.
std::unique_ptr<DecodeRuntime> build_eval_runtime(
    const Gemma4Model& m, uint64_t n_ctx, bool raw_logits,
    const planner::KvCacheSession* session) {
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
    if (session->kv_gc_cfg_explicit)
      rt->cuda->apply_kv_gc_config(session->kv_gc_cfg);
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

#endif


}  // namespace sonicboom::model
