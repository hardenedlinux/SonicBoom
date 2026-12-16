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

// Round 32 Part 1a: the unified CLO front half on a DeviceGraph-shaped unit.
//
// A traced graph carries no consumer declaration. resolveConsumer still runs
// the demand analysis over it (whole and exact), prunes what nothing reads and
// records the semantic-neutral demand/liveness annotations; recordStages
// records the stage and barrier facts; the Training/Forward phases run
// dead-node elimination ahead of buffer reuse. Every expectation is checked by
// hand on tiny graphs, including the SONICBOOM_IR_PASS_DISABLE switch.

#include "sonicboom/compiler/BoomBuilder.h"
#include "sonicboom/compiler/BoomConversion.h"
#include "sonicboom/compiler/BoomDemand.h"
#include "sonicboom/compiler/BoomOps.h"
#include "sonicboom/compiler/BoomPasses.h"
#include "sonicboom/compiler/BoomStage.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"

#include "sonicboom/planner/ir_passes.h"
#include "sonicboom/sx/ir.h"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace boom = sonicboom::compiler::boom;
namespace compiler = sonicboom::compiler;
namespace planner = sonicboom::planner;
namespace sx = sonicboom::sx;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

struct Built {
  std::unique_ptr<mlir::MLIRContext> context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};

Built build(std::function<void(compiler::BoomBuilder &)> body) {
  Built b;
  b.context = std::make_unique<mlir::MLIRContext>();
  b.context->getOrLoadDialect<boom::BoomDialect>();
  compiler::BoomBuilder builder(b.context.get(), "clo_test", 0);
  body(builder);
  b.module = builder.finish();
  return b;
}

boom::GraphOp graphOf(mlir::ModuleOp module) {
  for (mlir::Operation &op : module.getBody()->getOperations())
    if (auto g = llvm::dyn_cast<boom::GraphOp>(&op))
      return g;
  return {};
}

// Node ops in body order: those carrying a result_ids record.
std::vector<mlir::Operation *> nodesOf(boom::GraphOp graph) {
  std::vector<mlir::Operation *> nodes;
  for (mlir::Operation &op : graph.getBody().front().getOperations())
    if (op.hasAttr("result_ids"))
      nodes.push_back(&op);
  return nodes;
}

// A graph with one dead Add (not read) and one live Add (the output).
Built deadAndLive() {
  return build([](compiler::BoomBuilder &b) {
    auto x = b.input("x", {8}, sx::DType::Float32);
    auto y = b.input("y", {8}, sx::DType::Float32);
    (void)b.node(planner::OpKind::Add, {x, y}, "dead_add", {8}, {});
    auto live = b.node(planner::OpKind::Add, {x, x}, "live_add", {8}, {});
    b.set_output(live);
  });
}

// A graph using pos (Schedule) then token_id (Token).
Built staged() {
  return build([](compiler::BoomBuilder &b) {
    auto token = b.input("token_id", {1}, sx::DType::Float32);
    auto pos = b.input("pos", {1}, sx::DType::Float32);
    auto sched = b.node(planner::OpKind::Add, {pos, pos}, "sched", {1}, {});
    auto tok = b.node(planner::OpKind::Add, {sched, token}, "tok", {1}, {});
    b.set_output(tok);
  });
}

void testDemandPruningAndAnnotations() {
  Built b = deadAndLive();
  check(b.module.get() != nullptr, "deadAndLive builds");
  if (!b.module) return;
  check(compiler::resolveConsumer(*b.module),
        "resolveConsumer resolves an undeclared graph");
  boom::GraphOp g = graphOf(*b.module);
  auto nodes = nodesOf(g);
  check(nodes.size() == 1, "PruneByDemandPass removes the dead node");
  if (nodes.size() == 1) {
    mlir::Operation *live = nodes[0];
    auto obs = live->getAttrOfType<mlir::IntegerAttr>("demand_obs");
    check(obs && obs.getInt() == 2,
          "live output node carries demand_obs = Exact (2)");
    auto begin = live->getAttrOfType<mlir::IntegerAttr>("live_begin");
    check(begin && begin.getInt() == 0,
          "live output node carries live_begin = 0");
    auto end = live->getAttrOfType<mlir::IntegerAttr>("live_end");
    check(end && end.getInt() == INT64_MAX,
          "live output node carries live_end = INT64_MAX");
  }
  auto intervals = g->getAttrOfType<mlir::DenseI64ArrayAttr>("live_intervals");
  check(intervals && intervals.size() % 3 == 0,
        "unit carries live_intervals triples");
  bool sawOutput = false;
  if (intervals) {
    auto arr = intervals.asArrayRef();
    // Tensor ids: x=0, y=1, dead_add=2, live_add=3; the dead entry is gone
    // from the table, so the live result is present and marked output.
    for (size_t i = 0; i + 2 < arr.size(); i += 3)
      if (arr[i + 2] == INT64_MAX && arr[i + 1] == 0) sawOutput = true;
  }
  check(sawOutput, "live_intervals marks the output with INT64_MAX");
}

void testDisablePrune() {
  {
    Built b = deadAndLive();
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "PruneByDemandPass", 1);
    bool ok = compiler::resolveConsumer(*b.module);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "resolveConsumer with PruneByDemandPass disabled returns true");
    check(nodesOf(graphOf(*b.module)).size() == 2,
          "disabled PruneByDemandPass keeps the dead node");
  }
  {
    Built b = deadAndLive();
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "NoSuchPassName", 1);
    bool ok = compiler::resolveConsumer(*b.module);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "unknown disabled pass name still resolves");
    check(nodesOf(graphOf(*b.module)).size() == 1,
          "unknown disabled pass name disables nothing");
  }
}

void testStageMetadata() {
  Built b = staged();
  check(b.module.get() != nullptr, "staged builds");
  if (!b.module) return;
  check(compiler::recordStages((*b.module).getOperation()),
        "recordStages succeeds on an undeclared graph");
  boom::GraphOp g = graphOf(*b.module);
  auto nodes = nodesOf(g);
  check(nodes.size() == 2, "staged graph keeps two nodes");
  if (nodes.size() == 2) {
    auto s0 = nodes[0]->getAttrOfType<mlir::IntegerAttr>("stage");
    auto b0 = nodes[0]->getAttrOfType<mlir::IntegerAttr>("stage_barrier");
    check(s0 && s0.getInt() == 2, "pos-derived node stage = Schedule (2)");
    check(b0 && b0.getInt() == 0, "effect-free node stage_barrier = 0");
    auto s1 = nodes[1]->getAttrOfType<mlir::IntegerAttr>("stage");
    check(s1 && s1.getInt() == 3, "token-derived node stage = Token (3)");
  }
  auto stages = g->getAttrOfType<mlir::DenseI64ArrayAttr>("stages");
  check(stages && stages.size() >= 2, "unit carries its stages attribute");
}

void testTrainingDce() {
  {
    Built b = deadAndLive();
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Training),
          "Training passes run on the traced graph");
    boom::GraphOp g = graphOf(*b.module);
    auto nodes = nodesOf(g);
    check(nodes.size() == 1,
          "Training phase DeadNodeElimination removes the dead node");
    check(!g.getOutputs().empty(), "Training preserves the graph output");
  }
  {
    Built b = deadAndLive();
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "DeadNodeEliminationPass", 1);
    bool ok = compiler::runBoomPasses(*b.module, planner::IrPassPhase::Training);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "Training passes with DeadNodeElimination disabled succeed");
    check(nodesOf(graphOf(*b.module)).size() == 2,
          "disabled DeadNodeElimination keeps the dead node");
  }
}

void testUnifiedPipeline() {
  Built b = deadAndLive();
  if (!b.module) return;
  check(compiler::resolveConsumer(*b.module), "pipeline: resolveConsumer");
  check(compiler::recordStages((*b.module).getOperation()), "pipeline: recordStages");
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Training),
        "pipeline: runBoomPasses(Training)");
  check(compiler::finishConsumer(*b.module), "pipeline: finishConsumer");
  boom::GraphOp g = graphOf(*b.module);
  auto nodes = nodesOf(g);
  check(nodes.size() == 1, "pipeline: dead node pruned, live node kept");
  if (!nodes.empty()) {
    check(nodes[0]->hasAttr("demand_obs") && nodes[0]->hasAttr("live_begin") &&
              nodes[0]->hasAttr("live_end"),
          "pipeline: demand/liveness annotations survive the passes");
    check(nodes[0]->hasAttr("stage") && nodes[0]->hasAttr("stage_barrier"),
          "pipeline: stage facts survive the passes");
  }
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "pipeline: boomToGraph lowers the result");
  if (lowered) check(lowered->nodes.size() == 1, "pipeline: one node lowered");
}


// --- Round 32 Part 1b: semantic-neutral glue fusion -------------------------

std::optional<std::string> attrString(const planner::GraphNodeDesc &n,
                                      const std::string &name) {
  for (const sx::Attribute &a : n.attributes)
    if (a.name == name)
      if (const auto *v = std::get_if<std::string>(&a.value)) return *v;
  return std::nullopt;
}

std::optional<std::vector<int64_t>> attrInts(const planner::GraphNodeDesc &n,
                                             const std::string &name) {
  for (const sx::Attribute &a : n.attributes)
    if (a.name == name)
      if (const auto *v = std::get_if<std::vector<int64_t>>(&a.value))
        return *v;
  return std::nullopt;
}

const planner::GraphNodeDesc *fusedOf(const planner::Graph &g) {
  for (const planner::GraphNodeDesc &n : g.nodes)
    if (n.op == planner::OpKind::FusedRegion) return &n;
  return nullptr;
}

Built addRmsNorm() {
  return build([](compiler::BoomBuilder &b) {
    auto x = b.input("x", {2, 8}, sx::DType::Float32);
    auto y = b.input("y", {2, 8}, sx::DType::Float32);
    auto w = b.input("w", {8}, sx::DType::Float32);
    auto add = b.node(planner::OpKind::Add, {x, y}, "residual", {2, 8}, {});
    auto norm = b.node(planner::OpKind::RmsNorm, {add, w}, "norm", {2, 8},
                       {sx::Attribute{"eps", 1e-6}});
    b.set_output(norm);
  });
}

Built addLayerNorm(bool affine, bool keep_sum) {
  return build([&](compiler::BoomBuilder &b) {
    auto x = b.input("x", {4, 8}, sx::DType::Float32);
    auto y = b.input("y", {4, 8}, sx::DType::Float32);
    auto add = b.node(planner::OpKind::Add, {x, y}, "residual", {4, 8}, {});
    mlir::Value norm;
    if (affine) {
      auto w = b.input("w", {8}, sx::DType::Float32);
      auto bias = b.input("bias", {8}, sx::DType::Float32);
      norm = b.node(planner::OpKind::LayerNorm, {add, w, bias}, "norm",
                    {4, 8},
                    {sx::Attribute{"axis", int64_t(-1)},
                     sx::Attribute{"eps", 1e-5}});
    } else {
      norm = b.node(planner::OpKind::LayerNorm, {add}, "norm", {4, 8},
                    {sx::Attribute{"axis", int64_t(-1)},
                     sx::Attribute{"eps", 1e-5}});
    }
    if (keep_sum) {
      auto out = b.node(planner::OpKind::Add, {norm, add}, "out", {4, 8}, {});
      b.set_output(out);
    } else {
      b.set_output(norm);
    }
  });
}

Built elementwiseChain() {
  return build([](compiler::BoomBuilder &b) {
    auto x = b.input("x", {2, 8}, sx::DType::Float32);
    auto y = b.input("y", {2, 8}, sx::DType::Float32);
    auto s = b.node(planner::OpKind::Add, {x, y}, "s", {2, 8}, {});
    auto m = b.node(planner::OpKind::Mul, {s, y}, "m", {2, 8}, {});
    auto g = b.node(planner::OpKind::Gelu, {m}, "g", {2, 8},
                    {sx::Attribute{"approximate", std::string("tanh")}});
    b.set_output(g);
  });
}

Built softmaxChain() {
  return build([](compiler::BoomBuilder &b) {
    auto x = b.input("x", {2, 8}, sx::DType::Float32);
    auto y = b.input("y", {2, 8}, sx::DType::Float32);
    auto a = b.node(planner::OpKind::Add, {x, y}, "a", {2, 8}, {});
    auto m = b.node(planner::OpKind::Mul, {a, y}, "m", {2, 8}, {});
    auto s = b.node(planner::OpKind::Softmax, {m}, "s", {2, 8}, {});
    b.set_output(s);
  });
}

void testAddRmsNormFusion() {
  Built b = addRmsNorm();
  check(b.module.get() != nullptr, "add_rms_norm graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward, false,
                                false, false, /*fuse_device_glue=*/true),
        "Forward glue passes succeed on add->rms_norm");
  check(nodesOf(graphOf(*b.module)).size() == 1,
        "add->rms_norm fuses to one node");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "add_rms_norm lowers");
  if (!lowered) return;
  const planner::GraphNodeDesc *f = fusedOf(*lowered);
  check(f != nullptr, "add_rms_norm node is FusedRegion");
  if (f) {
    check(attrString(*f, "fused_region") == "add_rms_norm",
          "add_rms_norm region name");
    check(f->inputs.size() == 3, "add_rms_norm has 3 operands (a, b, w)");
    check(f->outputs.size() == 1, "add_rms_norm drops the dead sum result");
    if (f->inputs.size() == 3) {
      check(f->inputs[0].value == 0 && f->inputs[1].value == 1 &&
                f->inputs[2].value == 2,
            "add_rms_norm operand order is (a, b, w)");
    }
  }
  // Training phase with glue enabled fuses too.
  Built t = addRmsNorm();
  if (t.module) {
    check(compiler::runBoomPasses(*t.module, planner::IrPassPhase::Training,
                                  false, false, false, true),
          "Training glue passes succeed on add->rms_norm");
    check(nodesOf(graphOf(*t.module)).size() == 1,
          "Training add->rms_norm fuses to one node");
  }
}

void testAddLayerNormFusion() {
  // Affine with a retained sum result (the residual add is read again).
  {
    Built b = addLayerNorm(/*affine=*/true, /*keep_sum=*/true);
    check(b.module.get() != nullptr, "add_layer_norm graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                  false, false, false, true),
          "Forward glue passes succeed on add->layer_norm");
    auto lowered = compiler::boomToGraph(*b.module);
    check(lowered.has_value(), "add_layer_norm lowers");
    if (!lowered) return;
    const planner::GraphNodeDesc *f = fusedOf(*lowered);
    check(f != nullptr, "add_layer_norm node is FusedRegion");
    if (f) {
      check(attrString(*f, "fused_region") == "add_layer_norm",
            "add_layer_norm region name");
      check(f->inputs.size() == 4,
            "add_layer_norm affine has 4 operands (a, b, w, bias)");
      check(f->outputs.size() == 2,
            "add_layer_norm keeps the sum as the second result");
    }
    check(lowered->nodes.size() == 2,
          "add_layer_norm keeps the second residual add");
  }
  // Non-affine LayerNorm: operands (a, b), sum dropped.
  {
    Built b = addLayerNorm(/*affine=*/false, /*keep_sum=*/false);
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                  false, false, false, true),
          "glue passes succeed on non-affine add->layer_norm");
    auto lowered = compiler::boomToGraph(*b.module);
    check(lowered.has_value(), "non-affine add_layer_norm lowers");
    if (!lowered) return;
    const planner::GraphNodeDesc *f = fusedOf(*lowered);
    check(f != nullptr, "non-affine add_layer_norm node is FusedRegion");
    if (f) {
      check(attrString(*f, "fused_region") == "add_layer_norm",
            "non-affine add_layer_norm region name");
      check(f->inputs.size() == 2 && f->outputs.size() == 1,
            "non-affine add_layer_norm has (a, b) and one result");
    }
  }
}

Built snakeGraph() {
  return build([](compiler::BoomBuilder &b) {
    auto x = b.input("x", {1, 4, 8}, sx::DType::Float32);
    auto a = b.input("a", {1}, sx::DType::Float32);
    auto ai = b.input("ai", {1}, sx::DType::Float32);
    auto t = b.node(planner::OpKind::Mul, {x, a}, "t", {1, 4, 8}, {});
    auto s = b.node(planner::OpKind::Sin, {t}, "s", {1, 4, 8}, {});
    auto sq = b.node(planner::OpKind::Mul, {s, s}, "sq", {1, 4, 8}, {});
    auto m = b.node(planner::OpKind::Mul, {sq, ai}, "m", {1, 4, 8}, {});
    auto out = b.node(planner::OpKind::Add, {x, m}, "snake", {1, 4, 8}, {});
    b.set_output(out);
  });
}

Built addLayerNormModulateGraph(bool keep_sum) {
  return build([&](compiler::BoomBuilder &b) {
    auto x = b.input("x", {2, 4, 8}, sx::DType::Float32);
    auto y = b.input("y", {2, 4, 8}, sx::DType::Float32);
    auto scale = b.input("scale", {2, 1, 8}, sx::DType::Float32);
    auto one = b.input("one", {1}, sx::DType::Float32);
    auto shift = b.input("shift", {2, 1, 8}, sx::DType::Float32);
    auto sum = b.node(planner::OpKind::Add, {x, y}, "sum", {2, 4, 8}, {});
    auto norm = b.node(planner::OpKind::LayerNorm, {sum}, "norm", {2, 4, 8},
                       {sx::Attribute{"axis", int64_t(-1)},
                        sx::Attribute{"epsilon", 1e-6}});
    auto sp = b.node(planner::OpKind::Add, {scale, one}, "scale_one",
                     {2, 1, 8}, {});
    auto prod = b.node(planner::OpKind::Mul, {norm, sp}, "prod", {2, 4, 8},
                       {});
    auto tl = b.node(planner::OpKind::Add, {prod, shift}, "modulate",
                     {2, 4, 8}, {});
    if (keep_sum) {
      auto out = b.node(planner::OpKind::Add, {sum, tl}, "tail", {2, 4, 8},
                        {});
      b.set_output(out);
    } else {
      b.set_output(tl);
    }
  });
}

void testSnakeFusion() {
  Built b = snakeGraph();
  check(b.module.get() != nullptr, "snake graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                false, false, false, true),
        "Forward glue passes succeed on snake");
  check(nodesOf(graphOf(*b.module)).size() == 1,
        "snake fuses to one node");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "snake lowers");
  if (!lowered) return;
  const planner::GraphNodeDesc *f = fusedOf(*lowered);
  check(f != nullptr, "snake node is FusedRegion");
  if (f) {
    check(attrString(*f, "fused_region") == "snake", "snake region name");
    check(f->inputs.size() == 3 && f->outputs.size() == 1,
          "snake has (x, a, ai) and one result");
    if (f->inputs.size() == 3) {
      check(f->inputs[0].value == 0 && f->inputs[1].value == 1 &&
                f->inputs[2].value == 2,
            "snake operand order is (x, a, ai)");
    }
  }
}

void testAddLayerNormModulateFusion() {
  {
    Built b = addLayerNormModulateGraph(/*keep_sum=*/false);
    check(b.module.get() != nullptr, "add_layer_norm_modulate graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                  false, false, false, true),
          "Forward glue passes succeed on add+norm+modulate");
    check(nodesOf(graphOf(*b.module)).size() == 1,
          "add+norm+modulate fuses to one node");
    auto lowered = compiler::boomToGraph(*b.module);
    check(lowered.has_value(), "add_layer_norm_modulate lowers");
    if (!lowered) return;
    const planner::GraphNodeDesc *f = fusedOf(*lowered);
    check(f != nullptr, "add_layer_norm_modulate node is FusedRegion");
    if (f) {
      check(attrString(*f, "fused_region") == "add_layer_norm_modulate",
            "add_layer_norm_modulate region name");
      check(f->inputs.size() == 5 && f->outputs.size() == 1,
            "add_layer_norm_modulate has 5 operands and one result");
    }
  }
  {
    Built b = addLayerNormModulateGraph(/*keep_sum=*/true);
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                  false, false, false, true),
          "Forward glue passes succeed on retained-sum modulate");
    check(nodesOf(graphOf(*b.module)).size() == 2,
          "retained-sum modulate keeps the tail add");
    auto lowered = compiler::boomToGraph(*b.module);
    check(lowered.has_value(), "retained-sum modulate lowers");
    if (!lowered) return;
    const planner::GraphNodeDesc *f = fusedOf(*lowered);
    check(f != nullptr, "retained-sum modulate is FusedRegion");
    if (f) {
      check(attrString(*f, "fused_region") == "add_layer_norm_modulate",
            "retained-sum modulate region name");
      check(f->inputs.size() == 5 && f->outputs.size() == 2,
            "retained-sum modulate carries the sum as result 1");
    }
    const planner::GraphNodeDesc *tail = nullptr;
    for (const planner::GraphNodeDesc &n : lowered->nodes)
      if (n.op != planner::OpKind::FusedRegion) tail = &n;
    bool consumes_sum = false;
    if (f && tail && f->outputs.size() == 2)
      for (const planner::TensorId id : tail->inputs)
        if (id == f->outputs[1]) consumes_sum = true;
    check(lowered->nodes.size() == 2 && tail != nullptr && consumes_sum,
          "tail add consumes the fused sum result");
  }
}

void testElementwiseChainFusion() {
  Built b = elementwiseChain();
  check(b.module.get() != nullptr, "elementwise chain graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward, false,
                                false, false, true),
        "glue passes succeed on elementwise chain");
  check(nodesOf(graphOf(*b.module)).size() == 1,
        "elementwise chain fuses to one node");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "elementwise chain lowers");
  if (!lowered) return;
  const planner::GraphNodeDesc *f = fusedOf(*lowered);
  check(f != nullptr, "elementwise chain node is FusedRegion");
  if (f) {
    check(attrString(*f, "fused_region") == "elementwise_chain",
          "elementwise chain region name");
    check(f->inputs.size() == 2, "chain leaves are x and y (deduplicated)");
    auto chain = attrInts(*f, "chain");
    check(chain.has_value(), "chain program attribute present");
    if (chain) {
      const std::vector<int64_t> expect{0, 0, 1, 1, -1, 1, 12, -2, 0};
      check(*chain == expect,
            "chain program is add(x,y), mul(-1,y), gelu_tanh(-2)");
    }
  }
}

void testSoftmaxAncestorsProtected() {
  Built b = softmaxChain();
  check(b.module.get() != nullptr, "softmax chain graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward, false,
                                false, false, true),
        "glue passes succeed on softmax chain");
  check(nodesOf(graphOf(*b.module)).size() == 3,
        "softmax and its elementwise ancestors are not fused");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value() && fusedOf(*lowered) == nullptr,
        "softmax chain has no fused_region node");
}

void testDisableGlue() {
  {
    Built b = elementwiseChain();
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "FuseDeviceGluePass", 1);
    bool ok = compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                      false, false, false, true);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "glue passes with FuseDeviceGluePass disabled succeed");
    check(nodesOf(graphOf(*b.module)).size() == 3,
          "disabled FuseDeviceGluePass keeps the reference node set");
  }
  {
    // The glue flag defaults off (strict profile).
    Built b = elementwiseChain();
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward),
          "Forward passes without the glue flag succeed");
    check(nodesOf(graphOf(*b.module)).size() == 3,
          "glue flag off keeps the reference node set");
  }
  {
    Built b = snakeGraph();
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "FuseDeviceGluePass", 1);
    bool ok = compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                      false, false, false, true);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "snake passes with FuseDeviceGluePass disabled succeed");
    check(nodesOf(graphOf(*b.module)).size() == 5,
          "disabled FuseDeviceGluePass keeps the raw snake chain");
  }
  {
    Built b = addLayerNormModulateGraph(/*keep_sum=*/false);
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "FuseDeviceGluePass", 1);
    bool ok = compiler::runBoomPasses(*b.module, planner::IrPassPhase::Forward,
                                      false, false, false, true);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "modulate passes with FuseDeviceGluePass disabled succeed");
    check(nodesOf(graphOf(*b.module)).size() == 5,
          "disabled FuseDeviceGluePass keeps the raw modulate chain");
  }
}

} // namespace

int main() {
  testDemandPruningAndAnnotations();
  testDisablePrune();
  testStageMetadata();
  testTrainingDce();
  testUnifiedPipeline();
  testAddRmsNormFusion();
  testAddLayerNormFusion();
  testSnakeFusion();
  testAddLayerNormModulateFusion();
  testElementwiseChainFusion();
  testSoftmaxAncestorsProtected();
  testDisableGlue();
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_boom_clo_pipeline: all checks passed\n";
  return 0;
}
