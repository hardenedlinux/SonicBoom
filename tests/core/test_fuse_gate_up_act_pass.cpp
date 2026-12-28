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

// Round 63 Track 3: FuseGateUpActQuantPass (CLO Level 2).
//
// A gated FFN (two shared-activation projections feeding silu*up or
// gelu_fp16*up -> q8_1 quantize) is rewritten through the normal CLO pipeline:
// QuantizeOncePass inserts the shared q8_1 quantize, Silu/GeluMulQuantizePass
// forms the activation-quantize node, FuseSiblingGemvPass merges the two
// projections, and FuseGateUpActQuantPass fuses the merged pair with the
// activation into one gate_up_act_q8_1 fused_region. Checked: both activation
// flavours, both projection emission orders (gate/up result mapping), the
// verify-row form, the environment ablation switch, the pass-disable switch,
// and that an extra reader of an intermediate tensor blocks the fusion.

#include "sonicboom/compiler/BoomBuilder.h"
#include "sonicboom/compiler/BoomConversion.h"
#include "sonicboom/compiler/BoomOps.h"
#include "sonicboom/compiler/BoomPasses.h"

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

std::string attrString(mlir::Operation *op, llvm::StringRef name) {
  auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return {};
  for (mlir::Attribute entry : attrs) {
    auto na = mlir::dyn_cast<boom::NodeAttr>(entry);
    if (!na || na.getName() != name) continue;
    if (auto s = mlir::dyn_cast<mlir::StringAttr>(na.getValue()))
      return s.getValue().str();
  }
  return {};
}

std::optional<int64_t> attrInt(mlir::Operation *op, llvm::StringRef name) {
  auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return std::nullopt;
  for (mlir::Attribute entry : attrs) {
    auto na = mlir::dyn_cast<boom::NodeAttr>(entry);
    if (!na || na.getName() != name) continue;
    if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(na.getValue()))
      return i.getInt();
  }
  return std::nullopt;
}

int countOp(const std::vector<mlir::Operation *> &nodes, llvm::StringRef name) {
  int n = 0;
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == name) ++n;
  return n;
}

mlir::Operation *findOp(const std::vector<mlir::Operation *> &nodes,
                        llvm::StringRef name) {
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == name) return op;
  return nullptr;
}

struct Opts {
  bool gelu = false;
  bool upFirst = false;
  int64_t verifyRows = 0;
  bool extraGateReader = false;
};

// x -> gate/up (shared QuantizedMatmul activation) -> act(gate) * up ->
// down projection. The projection emission order can be gate-then-up (the
// sibling result order of most emitters) or up-then-gate (the emitter order
// the LLaMA/Qwen emitters use).
Built gatedFfn(const Opts &o) {
  Built b;
  b.context = std::make_unique<mlir::MLIRContext>();
  b.context->getOrLoadDialect<boom::BoomDialect>();
  compiler::BoomBuilder builder(b.context.get(), "ffn_test", 0);
  if (o.verifyRows > 0) builder.set_row_scale(o.verifyRows, "verify");
  auto x = builder.input("x", {4096}, sx::DType::Float32);
  auto matmul = [&](mlir::Value in, const char *name, int64_t slot) {
    return builder.node(planner::OpKind::QuantizedMatmul, {in}, name, {32},
                        {sx::Attribute{"slot", slot}});
  };
  mlir::Value up, gate;
  if (o.upFirst) {
    up = matmul(x, "up", 11);
    gate = matmul(x, "gate", 10);
  } else {
    gate = matmul(x, "gate", 10);
    up = matmul(x, "up", 11);
  }
  mlir::Value copy;
  if (o.extraGateReader)
    copy = builder.node(planner::OpKind::Add, {gate, gate}, "gate_copy", {32},
                        {});
  mlir::Value act;
  if (o.gelu)
    act = builder.node(planner::OpKind::GeluFp16, {gate}, "act_gate", {32}, {});
  else
    act = builder.node(planner::OpKind::Silu, {gate}, "act_gate", {32}, {});
  auto prod = builder.node(planner::OpKind::Mul, {act, up}, "act_mul", {32}, {});
  auto down = matmul(prod, "down", 12);
  if (o.extraGateReader) {
    auto out = builder.node(planner::OpKind::Add, {down, copy}, "out", {32}, {});
    builder.set_output(out);
  } else {
    builder.set_output(down);
  }
  b.module = builder.finish();
  return b;
}

void testFuses(const Opts &o, const std::string &tag) {
  Built b = gatedFfn(o);
  check(b.module.get() != nullptr, tag + ": graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
        tag + ": Decode passes succeed");
  auto nodes = nodesOf(graphOf(*b.module));
  mlir::Operation *fused = findOp(nodes, "boom.fused_region");
  check(fused != nullptr, tag + ": fused_region created");
  if (!fused) return;
  check(attrString(fused, "fused_region") == "gate_up_act_q8_1",
        tag + ": fused_region is gate_up_act_q8_1");
  check(attrString(fused, "act") == (o.gelu ? "gelu" : "silu"),
        tag + ": act attr matches");
  const auto slot = attrInt(fused, "slot");
  const auto s1slot = attrInt(fused, "s1_slot");
  check(slot && *slot == 10, tag + ": slot is the gate projection slot");
  check(s1slot && *s1slot == 11, tag + ": s1_slot is the up projection slot");
  check(fused->getNumOperands() == 1 && fused->getNumResults() == 1,
        tag + ": fused node has the shared activation operand and q8 result");
  check(countOp(nodes, "boom.silu_mul_quantize") == 0 &&
            countOp(nodes, "boom.gelu_mul_quantize") == 0,
        tag + ": activation-quantize node folded away");
  // Only the down projection remains as a q8 matmul.
  check(countOp(nodes, "boom.quantized_matmul_q8") == 1,
        tag + ": gate/up merged node folded into the region");
  if (o.verifyRows > 0) {
    const auto vr = attrInt(fused, "verify");
    check(vr && *vr == o.verifyRows, tag + ": verify row count carried");
  }
}

void testBlockedStates() {
  // The ablation switch leaves the unfused graph.
  {
    Built b = gatedFfn({});
    check(b.module.get() != nullptr, "disable env: graph builds");
    if (!b.module) return;
    ::setenv("SONICBOOM_CLO_FUSED_GATE_UP_ACT", "0", 1);
    const bool ok =
        compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode);
    ::unsetenv("SONICBOOM_CLO_FUSED_GATE_UP_ACT");
    check(ok, "disable env: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countOp(nodes, "boom.fused_region") == 0,
          "disable env: no fused region");
    check(countOp(nodes, "boom.silu_mul_quantize") == 1,
          "disable env: silu_mul_quantize stays");
    check(countOp(nodes, "boom.quantized_matmul_q8") == 2,
          "disable env: merged sibling and down projections remain");
  }
  // The named pass-disable switch leaves the same unfused graph.
  {
    Built b = gatedFfn({});
    check(b.module.get() != nullptr, "pass-disable: graph builds");
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "FuseGateUpActQuantPass", 1);
    const bool ok =
        compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "pass-disable: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countOp(nodes, "boom.fused_region") == 0,
          "pass-disable: no fused region");
    check(countOp(nodes, "boom.silu_mul_quantize") == 1,
          "pass-disable: silu_mul_quantize stays");
  }
  // An intermediate tensor with another reader blocks the fusion.
  {
    Built b = gatedFfn({.extraGateReader = true});
    check(b.module.get() != nullptr, "extra reader: graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
          "extra reader: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countOp(nodes, "boom.fused_region") == 0,
          "extra reader: no fused region");
    check(countOp(nodes, "boom.silu_mul_quantize") == 1,
          "extra reader: silu_mul_quantize stays");
  }
}

}  // namespace

int main() {
  testFuses({}, "silu gate-first");
  testFuses({.gelu = true}, "gelu gate-first");
  testFuses({.upFirst = true}, "silu up-first");
  testFuses({.gelu = true, .upFirst = true}, "gelu up-first");
  testFuses({.verifyRows = 3}, "silu verify rows");
  testBlockedStates();
  if (failures != 0) {
    std::cout << "fuse gate_up act pass: " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "fuse gate_up act pass: all checks passed\n";
  return 0;
}
