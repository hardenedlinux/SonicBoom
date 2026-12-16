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

// Round 33 Part 2b-1: ScheduleExpertOverlapPass.
//
// A MoE layer emitted as MoeRoute -> ExpertFetch -> MoeExperts -> shared
// expert chain -> Add(moe, sg) is scheduled so the shared expert chain runs
// between ExpertFetch and MoeExperts. The merge Add keeps operand order, every
// moved node is a pure forward op, and SONICBOOM_IR_PASS_DISABLE can turn the
// pass off.

#include "sonicboom/compiler/BoomBuilder.h"
#include "sonicboom/compiler/BoomConversion.h"
#include "sonicboom/compiler/BoomOps.h"
#include "sonicboom/compiler/BoomPasses.h"

#include "mlir/IR/MLIRContext.h"

#include "sonicboom/planner/ir_passes.h"
#include "sonicboom/sx/ir.h"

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
  compiler::BoomBuilder builder(b.context.get(), "overlap_test", 0);
  body(builder);
  b.module = builder.finish();
  return b;
}

boom::GraphOp graphOf(mlir::ModuleOp module) {
  for (mlir::Operation &op : module.getBody()->getOperations())
    if (auto g = llvm::dyn_cast<boom::GraphOp>(&op)) return g;
  return {};
}

std::vector<mlir::Operation *> nodesOf(boom::GraphOp graph) {
  std::vector<mlir::Operation *> nodes;
  for (mlir::Operation &op : graph.getBody().front().getOperations())
    if (op.hasAttr("result_ids")) nodes.push_back(&op);
  return nodes;
}

int indexOf(std::vector<mlir::Operation *> nodes, llvm::StringRef name,
            llvm::StringRef node_name = {}) {
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i]->getName().getStringRef() != name) continue;
    if (node_name.empty()) return int(i);
    if (auto n = nodes[i]->getAttrOfType<mlir::StringAttr>("node_name"))
      if (n.getValue() == node_name) return int(i);
  }
  return -1;
}

// MoeRoute -> ExpertFetch -> MoeExperts -> shared chain -> Add(moe, sg).
// `verify_rows` > 0 emits the row-dealt verify graph; `dup_fetch` emits a
// second fetch for the same layer and ids operand, with MoeExperts taking the
// second — the transfer-CSE case MergeExpertFetchPass resolves before this pass.
Built moeLayer(int verify_rows = 0, bool dup_fetch = false) {
  return build([verify_rows, dup_fetch](compiler::BoomBuilder &b) {
    if (verify_rows > 0) b.set_row_scale(int64_t(verify_rows), "verify");
    auto f = b.input("f", {8}, sx::DType::Float32);
    std::vector<sx::Attribute> route_a = {
        sx::Attribute{"layer", int64_t(0)},
        sx::Attribute{"experts", int64_t(4)},
        sx::Attribute{"used", int64_t(2)}};
    auto routed = b.nodes(planner::OpKind::MoeRoute, {f},
                          {"moe_ids", "moe_w"}, {{2}, {2}},
                          {sx::DType::Int64, sx::DType::Float32}, route_a);
    std::vector<sx::Attribute> fetch_a = {
        sx::Attribute{"layer", int64_t(0)},
        sx::Attribute{"slot_bytes", int64_t(1024)},
        sx::Attribute{"experts", int64_t(4)},
        sx::Attribute{"used", int64_t(2)}};
    auto fetched = b.node(planner::OpKind::ExpertFetch, {routed[0]},
                          "moe_fetch", {1}, fetch_a);
    if (dup_fetch)
      fetched = b.node(planner::OpKind::ExpertFetch, {routed[0]},
                       "moe_fetch_dup", {1}, fetch_a);
    std::vector<sx::Attribute> expert_a = {
        sx::Attribute{"layer", int64_t(0)},
        sx::Attribute{"slot", int64_t(1)},
        sx::Attribute{"slot_up", int64_t(2)},
        sx::Attribute{"slot_down", int64_t(3)},
        sx::Attribute{"experts", int64_t(4)},
        sx::Attribute{"used", int64_t(2)},
        sx::Attribute{"activation", std::string("silu")}};
    auto moe = b.node(planner::OpKind::MoeExperts,
                      {f, routed[0], routed[1], fetched}, "moe", {8},
                      expert_a);

    std::vector<sx::Attribute> layer_a = {
        sx::Attribute{"layer", int64_t(0)}};
    std::vector<sx::Attribute> slot_a = {
        sx::Attribute{"layer", int64_t(0)}, sx::Attribute{"slot", int64_t(4)}};
    auto sup = b.node(planner::OpKind::MatvecF32, {f}, "sup", {8}, slot_a);
    auto sgate =
        b.node(planner::OpKind::MatvecF32, {f}, "sgate", {8}, slot_a);
    auto act = b.node(planner::OpKind::Silu, {sgate}, "silu", {8}, layer_a);
    auto sfh = b.node(planner::OpKind::Mul, {act, sup}, "sfh", {8}, layer_a);
    auto sfo = b.node(planner::OpKind::MatvecF32, {sfh}, "sfo", {8}, slot_a);
    auto sgi = b.node(planner::OpKind::MatvecF32, {f}, "sgi", {1}, slot_a);
    auto sgs = b.node(planner::OpKind::Sigmoid, {sgi}, "sgs", {1}, layer_a);
    auto sg = b.node(planner::OpKind::ScaleBy, {sfo, sgs}, "sg", {8}, layer_a);
    auto out = b.node(planner::OpKind::Add, {moe, sg}, "ffo", {8}, layer_a);
    b.set_output(out);
  });
}

void testReordered() {
  Built b = moeLayer();
  check(b.module.get() != nullptr, "moe layer builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
        "Decode passes succeed on the MoE layer");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "reordered graph lowers");
  if (!lowered) return;
  auto tensorName = [&](const planner::GraphNodeDesc &n) -> std::string {
    if (n.outputs.empty()) return {};
    const planner::TensorDesc *td = lowered->find_tensor(n.outputs[0]);
    return td ? td->name : std::string();
  };
  auto indexOfName = [&](const std::string &name) -> int {
    for (size_t i = 0; i < lowered->nodes.size(); ++i)
      if (tensorName(lowered->nodes[i]) == name) return int(i);
    return -1;
  };
  const int fetch = indexOfName("moe_fetch");
  const int experts = indexOfName("moe");
  const int add = indexOfName("ffo");
  const std::vector<std::string> chain = {"sup", "sgate", "silu", "sfh",
                                          "sfo", "sgi",    "sgs",  "sg"};
  bool between = fetch >= 0 && experts > fetch;
  bool ordered = true;
  int last = fetch;
  for (const auto &name : chain) {
    const int at = indexOfName(name);
    if (at <= last || at >= experts) ordered = false;
    last = at;
  }
  check(between && ordered,
        "shared expert chain sits between ExpertFetch and MoeExperts in order");

  check(add > experts, "merge Add stays after MoeExperts");
  const auto *moe_n = &lowered->nodes[size_t(indexOfName("moe"))];
  const auto *sg_n = &lowered->nodes[size_t(indexOfName("sg"))];
  const auto *add_n = &lowered->nodes[size_t(indexOfName("ffo"))];
  check(add, "lowered graph has merge Add");
  if (add >= 0 && moe_n && sg_n && add_n) {
    check(add_n->inputs.size() == 2 && add_n->inputs[0] == moe_n->outputs[0] &&
              add_n->inputs[1] == sg_n->outputs[0],
          "merge Add keeps (moe, sg) operand order");
  }
  // Topological legality: every node's inputs are produced before it.
  std::vector<planner::TensorId> produced(lowered->inputs.begin(),
                                          lowered->inputs.end());
  bool legal = true;
  for (const auto &n : lowered->nodes) {
    for (planner::TensorId id : n.inputs) {
      bool seen = false;
      for (planner::TensorId p : produced)
        if (p == id) {
          seen = true;
          break;
        }
      if (!seen) legal = false;
    }
    for (planner::TensorId id : n.outputs) produced.push_back(id);
  }
  check(legal, "reordered graph is topologically legal");
}

void testDisabled() {
  Built b = moeLayer();
  if (!b.module) return;
  ::setenv("SONICBOOM_IR_PASS_DISABLE", "ScheduleExpertOverlapPass", 1);
  const bool ok =
      compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode);
  ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
  check(ok, "Decode passes succeed with ScheduleExpertOverlapPass disabled");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "disabled graph lowers");
  if (!lowered) return;
  auto atOp = [&](planner::OpKind op) -> int {
    for (size_t i = 0; i < lowered->nodes.size(); ++i)
      if (lowered->nodes[i].op == op) return int(i);
    return -1;
  };
  const int experts = atOp(planner::OpKind::MoeExperts);
  const int sup = atOp(planner::OpKind::MatvecF32);
  const int sg = atOp(planner::OpKind::ScaleBy);
  check(experts >= 0 && sup > experts && sg > experts,
        "disabled pass leaves the shared chain after MoeExperts");
}

void testVerifyPhaseSchedules() {
  Built b = moeLayer(4);
  check(b.module.get() != nullptr, "verify MoE layer builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Verify),
        "Verify passes succeed on the MoE layer");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "verify graph lowers");
  if (!lowered) return;
  auto tensorName = [&](const planner::GraphNodeDesc &n) -> std::string {
    if (n.outputs.empty()) return {};
    const planner::TensorDesc *td = lowered->find_tensor(n.outputs[0]);
    return td ? td->name : std::string();
  };
  auto indexOfName = [&](const std::string &name) -> int {
    for (size_t i = 0; i < lowered->nodes.size(); ++i)
      if (tensorName(lowered->nodes[i]) == name) return int(i);
    return -1;
  };
  const int fetch = indexOfName("moe_fetch");
  const int experts = indexOfName("moe");
  bool ordered = fetch >= 0 && experts > fetch;
  int last = fetch;
  for (const auto &name : {std::string("sup"), std::string("sgate"),
                           std::string("silu"), std::string("sfh"),
                           std::string("sfo"), std::string("sgi"),
                           std::string("sgs"), std::string("sg")}) {
    const int at = indexOfName(name);
    if (at <= last || at >= experts) ordered = false;
    last = at;
  }
  check(ordered,
        "verify phase schedules the shared chain between ExpertFetch and "
        "MoeExperts");
}

void testDuplicateFetchMergedThenScheduled() {
  Built b = moeLayer(0, true);
  check(b.module.get() != nullptr, "duplicate-fetch MoE layer builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
        "Decode passes succeed on duplicate fetch");
  auto lowered = compiler::boomToGraph(*b.module);
  check(lowered.has_value(), "merged graph lowers");
  if (!lowered) return;
  int fetches = 0;
  for (const auto &n : lowered->nodes)
    if (n.op == planner::OpKind::ExpertFetch) ++fetches;
  check(fetches == 1, "MergeExpertFetchPass merges the duplicate fetch");
  auto tensorName = [&](const planner::GraphNodeDesc &n) -> std::string {
    if (n.outputs.empty()) return {};
    const planner::TensorDesc *td = lowered->find_tensor(n.outputs[0]);
    return td ? td->name : std::string();
  };
  auto indexOfName = [&](const std::string &name) -> int {
    for (size_t i = 0; i < lowered->nodes.size(); ++i)
      if (tensorName(lowered->nodes[i]) == name) return int(i);
    return -1;
  };
  const int fetch = indexOfName("moe_fetch");
  const int experts = indexOfName("moe");
  const int sup = indexOfName("sup");
  check(fetch >= 0 && experts > fetch && sup > fetch && sup < experts,
        "ScheduleExpertOverlapPass still schedules after the fetch merge");
}

} // namespace

int main() {
  testReordered();
  testDisabled();
  testVerifyPhaseSchedules();
  testDuplicateFetchMergedThenScheduled();
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_schedule_expert_overlap: all checks passed\n";
  return 0;
}
