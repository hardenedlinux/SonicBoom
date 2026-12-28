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

// Round 64 Track 2: FuseProjResidualNormPass (CLO Level 3).
//
// A decode projection (QuantizedMatmulQ8) whose residual Add has been folded
// into its epilogue, followed by the next RmsNorm + q8_1 quantize, is rewritten
// into one two-result `proj_residual_norm_q8_1` fused_region: result 0 is the
// quantized activation, result 1 the f32 residual stream. Checked: projection
// with and without bias, both Add operand orders, an extra reader of the
// residual stream (the two-result wiring), the verify form (excluded), the
// environment ablation switch, and the named pass-disable switch.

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

int countRegion(const std::vector<mlir::Operation *> &nodes,
                llvm::StringRef region) {
  int n = 0;
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == "boom.fused_region" &&
        attrString(op, "fused_region") == region)
      ++n;
  return n;
}

mlir::Operation *findRegion(const std::vector<mlir::Operation *> &nodes,
                            llvm::StringRef region) {
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == "boom.fused_region" &&
        attrString(op, "fused_region") == region)
      return op;
  return nullptr;
}

struct Opts {
  bool bias = false;
  bool residualFirst = false;
  bool extraReader = false;
  int64_t verifyRows = 0;
};

// x -> o_proj (q8 gemv) [+AddBias] -> Add(proj, residual) -> RmsNorm ->
// down (q8 gemv). With `extraReader`, the next residual Add(down, residual)
// keeps the residual stream live, so the fusion's second result has a reader.
Built projResidualNorm(const Opts &o) {
  Built b;
  b.context = std::make_unique<mlir::MLIRContext>();
  b.context->getOrLoadDialect<boom::BoomDialect>();
  compiler::BoomBuilder builder(b.context.get(), "proj_norm_test", 0);
  if (o.verifyRows > 0) builder.set_row_scale(o.verifyRows, "verify");
  const int64_t width = 32;
  const int64_t in_width = 4096;
  const int64_t rshape = width * (o.verifyRows > 0 ? o.verifyRows : 1);
  auto x = builder.input("x", {in_width}, sx::DType::Float32);
  auto residual = builder.input("residual", {rshape}, sx::DType::Float32);
  mlir::Value proj = builder.node(planner::OpKind::QuantizedMatmul, {x},
                                  "o_proj", {width},
                                  {sx::Attribute{"slot", int64_t(10)}});
  if (o.bias)
    proj = builder.node(planner::OpKind::AddBias, {proj}, "o_proj_bias",
                        {width}, {sx::Attribute{"slot", int64_t(7)}});
  mlir::Value res1;
  if (o.residualFirst)
    res1 = builder.node(planner::OpKind::Add, {residual, proj}, "residual_add",
                        {width}, {});
  else
    res1 = builder.node(planner::OpKind::Add, {proj, residual}, "residual_add",
                        {width}, {});
  auto normed = builder.node(planner::OpKind::RmsNorm, {res1}, "next_norm",
                             {width}, {sx::Attribute{"slot", int64_t(5)}});
  auto down = builder.node(planner::OpKind::QuantizedMatmul, {normed}, "down",
                           {width}, {sx::Attribute{"slot", int64_t(12)}});
  if (o.extraReader) {
    auto out = builder.node(planner::OpKind::Add, {down, res1}, "out",
                            {width}, {});
    builder.set_output(out);
  } else {
    builder.set_output(down);
  }
  b.module = builder.finish();
  return b;
}

void testFuses(const Opts &o, const std::string &tag) {
  Built b = projResidualNorm(o);
  check(b.module.get() != nullptr, tag + ": graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
        tag + ": Decode passes succeed");
  auto nodes = nodesOf(graphOf(*b.module));
  mlir::Operation *fused = findRegion(nodes, "proj_residual_norm_q8_1");
  check(fused != nullptr, tag + ": proj_residual_norm_q8_1 region created");
  if (!fused) return;
  check(countRegion(nodes, "proj_residual_norm_q8_1") == 1,
        tag + ": exactly one fused region");
  check(countRegion(nodes, "rms_norm_quantize_q8_1") == 0,
        tag + ": the norm+quantize node folded into the epilogue");
  check(countOp(nodes, "boom.rms_norm_quantize") == 0,
        tag + ": no rms_norm_quantize node remains");
  // Only the down projection remains as a q8 matmul.
  check(countOp(nodes, "boom.quantized_matmul_q8") == 1,
        tag + ": the projection folded into the region");
  const auto slot = attrInt(fused, "slot");
  const auto normSlot = attrInt(fused, "norm_slot");
  const auto addInput = attrInt(fused, "add_input");
  check(slot && *slot == 10, tag + ": slot is the projection slot");
  check(normSlot && *normSlot == 5, tag + ": norm_slot is the norm slot");
  check(addInput && *addInput == 1,
        tag + ": add_input names the folded residual operand");
  if (o.bias) {
    const auto biasSlot = attrInt(fused, "bias_slot");
    check(biasSlot && *biasSlot == 7, tag + ": bias_slot preserved");
  } else {
    check(!attrInt(fused, "bias_slot").has_value(),
          tag + ": no bias_slot without a bias");
  }
  check(fused->getNumOperands() == 2 && fused->getNumResults() == 2,
        tag + ": fused node has two operands and two results");
  check(fused->getResult(0).getType() != fused->getResult(1).getType(),
        tag + ": q8 activation and f32 residual stream have distinct types");

  // The down matmul consumes result 0 (the quantized activation).
  mlir::Operation *down = nullptr;
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == "boom.quantized_matmul_q8") down = op;
  check(down != nullptr, tag + ": down projection present");
  if (down) {
    check(down->getOperand(0).getDefiningOp() == fused,
          tag + ": down reads the fused quantized activation");
    if (o.extraReader) {
      check(down->getNumOperands() == 2 &&
                down->getOperand(1).getDefiningOp() == fused,
            tag + ": residual-stream reader rewired to result 1");
    }
  }
  if (o.verifyRows > 0) {
    const auto vr = attrInt(fused, "verify");
    check(vr && *vr == o.verifyRows, tag + ": verify row count carried");
  }
}


// Batched MMQ decode form (the shape the default decode plan emits):
// x -> QuantizedMatmul(batch=1, mmq_rows=1, dim, ds, slot) [+AddBias]
//   -> Add(proj, residual) -> RmsNorm(slot) -> QuantizedMatmul(batch=1,
//      mmq_rows=1, dim=width, ds) -> ...
// RmsNormMmqPass converts the norm and its batched consumer to
// RmsNormQuantize + QuantizedMatmulQ8 carrying batch/dim/ds; the residual and
// bias folds put add_input/bias_slot on the projection. FuseProjResidualNormPass
// then folds the projection and the norm into one two-result region carrying
// norm_dim and norm_ds.
struct MmqOpts {
  bool bias = false;
  bool residualFirst = false;
  bool extraReader = false;
  int64_t normDs = 1;
  int64_t normBatch = 1;
  int64_t normDim = 256;
  bool noMmqRows = false;
  std::optional<int64_t> projLayer = std::nullopt;
  std::optional<int64_t> normLayer = std::nullopt;
};

Built projResidualNormMmq(const MmqOpts &o) {
  Built b;
  b.context = std::make_unique<mlir::MLIRContext>();
  b.context->getOrLoadDialect<boom::BoomDialect>();
  compiler::BoomBuilder builder(b.context.get(), "proj_norm_mmq_test", 0);
  const int64_t width = o.normDim;
  const int64_t in_width = 4096;
  auto x = builder.input("x", {in_width}, sx::DType::Float32);
  auto residual = builder.input("residual", {width}, sx::DType::Float32);
  std::vector<sx::Attribute> pattrs = {
      sx::Attribute{"slot", int64_t(10)},
      sx::Attribute{"batch", int64_t(1)},
      sx::Attribute{"dim", in_width},
      sx::Attribute{"ds", int64_t(1)}};
  if (!o.noMmqRows) pattrs.push_back(sx::Attribute{"mmq_rows", int64_t(1)});
  if (o.projLayer)
    pattrs.push_back(sx::Attribute{"layer", *o.projLayer});
  mlir::Value proj = builder.node(planner::OpKind::QuantizedMatmul, {x},
                                  "attn_out", {width}, pattrs);
  if (o.bias)
    proj = builder.node(planner::OpKind::AddBias, {proj}, "attn_out_bias",
                        {width}, {sx::Attribute{"slot", int64_t(7)}});
  mlir::Value res1;
  if (o.residualFirst)
    res1 = builder.node(planner::OpKind::Add, {residual, proj}, "residual_add",
                        {width}, {});
  else
    res1 = builder.node(planner::OpKind::Add, {proj, residual}, "residual_add",
                        {width}, {});
  std::vector<sx::Attribute> nmAttrs = {
      sx::Attribute{"slot", int64_t(5)}};
  if (o.normLayer)
    nmAttrs.push_back(sx::Attribute{"layer", *o.normLayer});
  auto normed = builder.node(planner::OpKind::RmsNorm, {res1}, "next_norm",
                             {width}, nmAttrs);
  mlir::Value down = builder.node(
      planner::OpKind::QuantizedMatmul, {normed}, "down", {width},
      {sx::Attribute{"slot", int64_t(12)},
       sx::Attribute{"batch", o.normBatch},
       sx::Attribute{"dim", width},
       sx::Attribute{"ds", o.normDs},
       sx::Attribute{"mmq_rows", int64_t(1)}});
  if (o.extraReader) {
    auto out = builder.node(planner::OpKind::Add, {down, res1}, "out",
                            {width}, {});
    builder.set_output(out);
  } else {
    builder.set_output(down);
  }
  b.module = builder.finish();
  return b;
}

void testFusesMmq(const MmqOpts &o, const std::string &tag) {
  Built b = projResidualNormMmq(o);
  check(b.module.get() != nullptr, tag + ": graph builds");
  if (!b.module) return;
  check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode, false,
                                false, /*rows_mmq=*/true),
        tag + ": Decode passes succeed");
  auto nodes = nodesOf(graphOf(*b.module));
  mlir::Operation *fused = findRegion(nodes, "proj_residual_norm_q8_1");
  check(fused != nullptr, tag + ": proj_residual_norm_q8_1 region created");
  if (!fused) return;
  check(countRegion(nodes, "proj_residual_norm_q8_1") == 1,
        tag + ": exactly one fused region");
  check(countOp(nodes, "boom.rms_norm_quantize") == 0,
        tag + ": no rms_norm_quantize node remains");
  check(countOp(nodes, "boom.quantized_matmul") == 0,
        tag + ": the batched projection folded into the region");
  check(countOp(nodes, "boom.quantized_matmul_q8") == 1,
        tag + ": the downstream consumer remains");
  const auto slot = attrInt(fused, "slot");
  const auto normSlot = attrInt(fused, "norm_slot");
  const auto addInput = attrInt(fused, "add_input");
  const auto normDim = attrInt(fused, "norm_dim");
  const auto normDs = attrInt(fused, "norm_ds");
  check(slot && *slot == 10, tag + ": slot is the projection slot");
  check(normSlot && *normSlot == 5, tag + ": norm_slot is the norm slot");
  check(addInput && *addInput == 1,
        tag + ": add_input names the folded residual operand");
  check(normDim && *normDim == o.normDim, tag + ": norm_dim carried");
  check(normDs && *normDs == o.normDs, tag + ": norm_ds carried");
  check(attrInt(fused, "batch") && *attrInt(fused, "batch") == 1,
        tag + ": batch preserved");
  check(attrInt(fused, "dim") && *attrInt(fused, "dim") == 4096,
        tag + ": projection dim preserved");
  if (o.normLayer) {
    // A down_proj fusion merges the next layer's AttnNorm; the fused node keeps
    // the projection layer and carries the norm's layer explicitly.
    if (o.projLayer)
      check(attrInt(fused, "layer") &&
                *attrInt(fused, "layer") == *o.projLayer,
            tag + ": projection layer preserved");
    const auto normLayer = attrInt(fused, "norm_layer");
    check(normLayer && *normLayer == *o.normLayer,
          tag + ": norm_layer carried for the next-layer norm");
  } else {
    check(!attrInt(fused, "norm_layer").has_value(),
          tag + ": no norm_layer without a norm layer attr");
  }
  if (o.bias) {
    const auto biasSlot = attrInt(fused, "bias_slot");
    check(biasSlot && *biasSlot == 7, tag + ": bias_slot preserved");
  } else {
    check(!attrInt(fused, "bias_slot").has_value(),
          tag + ": no bias_slot without a bias");
  }
  check(fused->getNumOperands() == 2 && fused->getNumResults() == 2,
        tag + ": fused node has two operands and two results");
  check(fused->getResult(0).getType() != fused->getResult(1).getType(),
        tag + ": q8 activation and f32 residual stream have distinct types");
  mlir::Operation *down = nullptr;
  for (mlir::Operation *op : nodes)
    if (op->getName().getStringRef() == "boom.quantized_matmul_q8") down = op;
  check(down != nullptr, tag + ": downstream projection present");
  if (down) {
    check(down->getOperand(0).getDefiningOp() == fused,
          tag + ": downstream reads the fused quantized activation");
    if (o.extraReader) {
      check(down->getNumOperands() == 2 &&
                down->getOperand(1).getDefiningOp() == fused,
            tag + ": residual-stream reader rewired to result 1");
    }
  }
}

void testBlockedStatesMmq() {
  // batch > 1 is the prefill form: not the single-row mega-kernel.
  {
    Built b = projResidualNormMmq({.normBatch = 2});
    check(b.module.get() != nullptr, "mmq batch>1: graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode,
                                  false, false, true),
          "mmq batch>1: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "mmq batch>1: no proj_residual_norm region");
  }
  // Norm dimension must be a whole number of 128-element mmq blocks.
  {
    Built b = projResidualNormMmq({.normDim = 96});
    check(b.module.get() != nullptr, "mmq norm dim: graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode,
                                  false, false, true),
          "mmq norm dim: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "mmq norm dim: no proj_residual_norm region");
  }
  // A batched projection without mmq_rows is not the decode mmq form.
  {
    Built b = projResidualNormMmq({.noMmqRows = true});
    check(b.module.get() != nullptr, "mmq no mmq_rows: graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode,
                                  false, false, true),
          "mmq no mmq_rows: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "mmq no mmq_rows: no proj_residual_norm region");
  }
  // Ablation env disables the batched form too.
  {
    Built b = projResidualNormMmq({});
    check(b.module.get() != nullptr, "mmq disable env: graph builds");
    if (!b.module) return;
    ::setenv("SONICBOOM_CLO_FUSED_EPILOGUE", "0", 1);
    const bool ok = compiler::runBoomPasses(*b.module,
                                            planner::IrPassPhase::Decode, false,
                                            false, true);
    ::unsetenv("SONICBOOM_CLO_FUSED_EPILOGUE");
    check(ok, "mmq disable env: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "mmq disable env: no proj_residual_norm region");
    check(countOp(nodes, "boom.quantized_matmul") == 1,
          "mmq disable env: projection stays batched matmul");
    check(countOp(nodes, "boom.rms_norm_quantize") == 1,
          "mmq disable env: norm+quantize node stays separate");
  }
}

void testBlockedStates() {
  // Verify-row form is outside the single-row mega-kernel: no fusion.
  {
    Built b = projResidualNorm({.verifyRows = 3});
    check(b.module.get() != nullptr, "verify rows: graph builds");
    if (!b.module) return;
    check(compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode),
          "verify rows: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "verify rows: no proj_residual_norm region");
    check(countOp(nodes, "boom.quantized_matmul_q8") == 2,
          "verify rows: both q8 matmuls remain");
  }
  // The ablation switch leaves the unfused epilogue sequence.
  {
    Built b = projResidualNorm({});
    check(b.module.get() != nullptr, "disable env: graph builds");
    if (!b.module) return;
    ::setenv("SONICBOOM_CLO_FUSED_EPILOGUE", "0", 1);
    const bool ok =
        compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode);
    ::unsetenv("SONICBOOM_CLO_FUSED_EPILOGUE");
    check(ok, "disable env: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "disable env: no proj_residual_norm region");
    check(countOp(nodes, "boom.quantized_matmul_q8") == 2,
          "disable env: both q8 matmuls remain");
    check(countRegion(nodes, "rms_norm_quantize_q8_1") == 1 ||
              countOp(nodes, "boom.rms_norm_quantize") == 1,
          "disable env: the norm+quantize node stays separate");
  }
  // The named pass-disable switch leaves the same unfused graph.
  {
    Built b = projResidualNorm({});
    check(b.module.get() != nullptr, "pass-disable: graph builds");
    if (!b.module) return;
    ::setenv("SONICBOOM_IR_PASS_DISABLE", "FuseProjResidualNormPass", 1);
    const bool ok =
        compiler::runBoomPasses(*b.module, planner::IrPassPhase::Decode);
    ::unsetenv("SONICBOOM_IR_PASS_DISABLE");
    check(ok, "pass-disable: Decode passes succeed");
    auto nodes = nodesOf(graphOf(*b.module));
    check(countRegion(nodes, "proj_residual_norm_q8_1") == 0,
          "pass-disable: no proj_residual_norm region");
    check(countOp(nodes, "boom.quantized_matmul_q8") == 2,
          "pass-disable: both q8 matmuls remain");
  }
}

}  // namespace

int main() {
  testFuses({}, "no bias");
  testFuses({.bias = true}, "bias");
  testFuses({.residualFirst = true}, "residual first");
  testFuses({.bias = true, .residualFirst = true}, "bias residual first");
  testFuses({.extraReader = true}, "extra residual reader");
  testFuses({.bias = true, .extraReader = true}, "bias extra residual reader");
  testFusesMmq({}, "mmq ds1");
  testFusesMmq({.normDs = 0}, "mmq ds0");
  testFusesMmq({.bias = true}, "mmq bias");
  testFusesMmq({.residualFirst = true}, "mmq residual first");
  testFusesMmq({.extraReader = true}, "mmq extra residual reader");
  testFusesMmq({.bias = true, .extraReader = true},
               "mmq bias extra residual reader");
  testFusesMmq({.projLayer = 2, .normLayer = 3},
               "mmq cross-layer norm weight");
  testBlockedStates();
  testBlockedStatesMmq();
  if (failures != 0) {
    std::cout << "fuse proj residual norm pass: " << failures
              << " failure(s)\n";
    return 1;
  }
  std::cout << "fuse proj residual norm pass: all checks passed\n";
  return 0;
}
