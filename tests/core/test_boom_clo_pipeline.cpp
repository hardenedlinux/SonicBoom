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

} // namespace

int main() {
  testDemandPruningAndAnnotations();
  testDisablePrune();
  testStageMetadata();
  testTrainingDce();
  testUnifiedPipeline();
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_boom_clo_pipeline: all checks passed\n";
  return 0;
}
