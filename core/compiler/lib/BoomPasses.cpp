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

// The planner's fusion passes, as MLIR passes over Boom IR (docs/boom-ir.md).
//
// Every pass here is the port of one pass in the planner's deleted Graph
// rewrites (core/src/planner/rewrites.cpp), in that pass's place in its phase's
// order, with the same preconditions; the `rewrites.cpp:NNN` references below
// are to that file and are kept as the port's provenance. What was never copied
// is how a pass reads the graph: a pass here works through Boom IR — ops, SSA
// values, the tensor table — and not through planner::Graph, which is why it can
// be a pass at all. What was copied exactly is the result: the graph this
// pipeline produces is the graph the Graph rewrites produced, tensor for tensor
// and attribute for attribute, which was the whole acceptance criterion for the
// port (BoomConversion.h) and what the plan goldens pin. The rewrites and
// the switch between the two paths were removed once the port was complete; this
// pipeline is now the only rewrite path.

#include "BoomUnit.h"

#include <sonicboom/compiler/BoomOps.h>
#include <sonicboom/compiler/BoomPasses.h>
#include <sonicboom/compiler/BoomArena.h>
#include <sonicboom/compiler/BoomDemand.h>
#include <sonicboom/compiler/BoomTypes.h>
#include <sonicboom/compiler/CostModel.h>
#include <sonicboom/planner/device_glue.h>
#include <sonicboom/planner/ir_passes.h>
#include <sonicboom/planner/op_kind.h>
#include <sonicboom/planner/partition.h>
#include <sonicboom/runtime_features.h>

#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonicboom::compiler {
namespace {

//--- the IR view a pass works through ---------------------------------------

// A graph, as a pass sees it. The graph *is* one op (BoomVerify.cpp:22), and
// what a pass needs from it is the two directions of one relation: a tensor id
// — what the graph names and what `result_ids` records — to its SSA value, and
// back. The value is a block argument when the tensor is a free variable and a
// node result otherwise, which is the only difference the relation carries.
//
// The tensor table is the other half, and it is ordered: the order is meaning
// (boomToGraph reads it in order, and so does the planner's tensor list), so a
// pass adds at the end and never sorts. Both the table and the value relation
// are edited only here, so a pass cannot restate the encoding and get it
// subtly wrong — the rules are stated once, in BoomConversion.cpp.
//
// A pass edits a unit (BoomUnit.h): a standalone boom.graph or the boom.step a
// lifted program carries. The two differ only in how the output set is spelled
// and in what declares the inputs, which is what unit::Unit absorbs.
class GraphEditor {
public:
  explicit GraphEditor(unit::Unit u) : unit_(u), ctx_(u.context()) {
    for (mlir::Attribute entry : unit_.tensors()) {
      auto desc = mlir::cast<boom::TensorDescAttr>(entry);
      ids_.push_back(desc.getId());
      descs_.insert({desc.getId(), desc});
      maxTensorId_ = std::max(maxTensorId_, desc.getId());
    }

    mlir::Block &body = unit_.body();
    llvm::DenseSet<int64_t> produced;
    for (mlir::Operation &node : body) {
      maxNodeId_ = std::max(maxNodeId_, nodeId(node));
      for (auto [index, id] : llvm::enumerate(resultIds(node))) {
        produced.insert(id);
        note(id, node.getResult(index));
      }
    }

    // The block arguments are the free variables: every tensor the table holds
    // that no node produces, in ascending id order (BoomVerify.cpp:276-282).
    // graphToBoom built them that way, and a pass that keeps the table and the
    // nodes consistent keeps them that way.
    llvm::SmallVector<int64_t> freeIds;
    for (int64_t id : ids_)
      if (!produced.count(id))
        freeIds.push_back(id);
    llvm::sort(freeIds);
    for (auto [index, id] : llvm::enumerate(freeIds))
      note(id, body.getArgument(index));
  }

  // The second constructor keeps the graph-only callers (resolveConsumer and
  // finishConsumer, and their helpers) spelled as they were.
  explicit GraphEditor(boom::GraphOp g)
      : GraphEditor(unit::Unit::from(g.getOperation())) {}

  unit::Unit unit() const { return unit_; }
  mlir::MLIRContext *ctx() const { return ctx_; }
  // Not const: the generated region accessors are not (a region is editable
  // through its op), and a pass's whole job is to edit this one.
  mlir::Block &body() { return unit_.body(); }

  // The SSA value of tensor `id`, and the id of a value.
  mlir::Value value(int64_t id) const { return valueOf_.lookup(id); }
  int64_t idOf(mlir::Value v) const { return idOfValue_.lookup(v); }
  bool hasTensor(int64_t id) const { return descs_.count(id) != 0; }

  const boom::TensorDescAttr desc(int64_t id) const { return descs_.lookup(id); }

  // Ids above every id in use, handed out one per call: the Graph passes size
  // their new ids from max(id)+1 for the same reason (rewrites.cpp:93-94).
  int64_t nextTensorId() { return ++maxTensorId_; }
  int64_t nextNodeId() { return ++maxNodeId_; }

  // Append a tensor to the table (the end, so the order the planner reads is
  // the order the Graph passes' g.tensors.push_back produced).
  void appendTensor(boom::TensorDescAttr desc) {
    ids_.push_back(desc.getId());
    descs_.insert({desc.getId(), desc});
    maxTensorId_ = std::max(maxTensorId_, desc.getId());
  }

  // Replace a tensor's declared byte size (and the fixed part of its affine
  // size in the graph's dynamic extent), keeping every other field. A fused op
  // writes a compact quantized activation into a buffer the emitter declared as
  // the f32 tensor it was derived from; once every reader of that buffer takes
  // the quantized view, the declaration can be the quantized size. `sizeBytes`
  // is the size at the extent this pass binds.
  void setTensorSize(int64_t id, uint64_t sizeBytes,
                     uint64_t dynamicBaseBytes = 0) {
    const boom::TensorDescAttr d = descs_.lookup(id);
    descs_[id] = boom::TensorDescAttr::get(
        ctx_, id, d.getShape(), d.getDtype(), sizeBytes, dynamicBaseBytes,
        d.getIsInput(), d.getIsOutput(), d.getIsConstant(), d.getIsExternal(),
        d.getName());
  }

  // Replace a tensor's shape and its declared byte size, keeping every other
  // field: a result some reader narrowed to the part of it that is read.
  void setTensorShape(int64_t id, llvm::ArrayRef<int64_t> shape,
                      uint64_t sizeBytes) {
    const boom::TensorDescAttr d = descs_.lookup(id);
    descs_[id] = boom::TensorDescAttr::get(
        ctx_, id, shape, d.getDtype(), sizeBytes, d.getDynamicBaseBytes(),
        d.getIsInput(), d.getIsOutput(), d.getIsConstant(), d.getIsExternal(),
        d.getName());
  }

  // Mark a tensor as the graph's output, or clear the mark.
  void setTensorOutput(int64_t id, bool isOutput) {
    const boom::TensorDescAttr d = descs_.lookup(id);
    descs_[id] = boom::TensorDescAttr::get(
        ctx_, id, d.getShape(), d.getDtype(), d.getByteSize(),
        d.getDynamicBaseBytes(), d.getIsInput(), isOutput, d.getIsConstant(),
        d.getIsExternal(), d.getName());
  }

  // Drop a tensor from the table. Only for a tensor nothing references any more:
  // a table entry with no producer that is still read would turn into a block
  // argument, and the graph's arity would change under it (the verifier catches
  // exactly that, per pass — rewrites.cpp drops the same tensors at the same
  // points).
  void dropTensor(int64_t id) {
    descs_.erase(id);
    ids_.erase(std::remove(ids_.begin(), ids_.end(), id), ids_.end());
    valueOf_.erase(id);
  }

  // `oldNode`'s results now come from `newNode`: the id → value direction has to
  // follow the op before the old one is erased, or a later node reading the
  // tensor would resolve to a value that no longer exists.
  void noteReplaced(mlir::Operation *oldNode, mlir::Operation *newNode) {
    for (auto [index, id] : llvm::enumerate(resultIds(*oldNode)))
      note(id, newNode->getResult(index));
  }

  // Point one tensor id at `v`. For a fusion whose results are not the old
  // node's in order (a region that keeps the producer's output as a second
  // result, say), where noteReplaced's index-wise mapping would be wrong.
  void noteValue(int64_t id, mlir::Value v) { note(id, v); }

  // Write the table back. Until this is called the op still holds the one it
  // came with, so a pass that fails part-way leaves the IR alone.
  void commitTable() {
    llvm::SmallVector<mlir::Attribute> table;
    table.reserve(ids_.size());
    for (int64_t id : ids_)
      table.push_back(descs_.lookup(id));
    unit_.setTensors(mlir::ArrayAttr::get(ctx_, table));
  }

  // The generated attribute accessors are not const, so neither are these.
  static std::optional<int64_t> nodeIdOpt(mlir::Operation &node) {
    if (auto id = node.getAttrOfType<mlir::IntegerAttr>("node_id"))
      return id.getInt();
    return std::nullopt;
  }
  static int64_t nodeId(mlir::Operation &node) {
    return nodeIdOpt(node).value_or(0);
  }
  static llvm::ArrayRef<int64_t> resultIds(mlir::Operation &node) {
    return node.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids").asArrayRef();
  }

private:
  void note(int64_t id, mlir::Value v) {
    valueOf_[id] = v;
    idOfValue_[v] = id;
  }

  unit::Unit unit_;
  mlir::MLIRContext *ctx_;
  llvm::SmallVector<int64_t> ids_;                       // table order
  llvm::DenseMap<int64_t, boom::TensorDescAttr> descs_;  // by id
  llvm::DenseMap<int64_t, mlir::Value> valueOf_;
  llvm::DenseMap<mlir::Value, int64_t> idOfValue_;
  int64_t maxTensorId_ = 0;
  int64_t maxNodeId_ = 0;
};

//--- building a node op -----------------------------------------------------

// Build one Boom node op the way the conversion builds one
// (BoomConversion.cpp:365-393): the identity attributes, the authoritative
// attribute record, the optional backend, and the typed attributes ODS declares
// as a view of that record — which the verifier requires to be its int/float
// subset (BoomVerify.cpp:362-366). A pass creates nodes through here for the
// same reason the conversion does: so that what it hands over is an op the
// verifier accepts, and so that the rule has one implementation.
mlir::Operation *buildNode(mlir::OpBuilder &builder, mlir::Location loc,
                           llvm::StringRef opName, int64_t nodeId,
                           llvm::StringRef nodeName, mlir::ArrayAttr nodeAttrs,
                           llvm::ArrayRef<int64_t> resultIds,
                           mlir::ValueRange operands, mlir::TypeRange results,
                           mlir::StringAttr backend) {
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.emplace_back("node_name", builder.getStringAttr(nodeName));
  attrs.emplace_back("node_id", builder.getI64IntegerAttr(nodeId));
  attrs.emplace_back("result_ids", builder.getDenseI64ArrayAttr(resultIds));
  attrs.emplace_back("node_attrs", nodeAttrs);
  if (backend)
    attrs.emplace_back("backend", backend);

  for (llvm::StringRef name : boom::boomTypedAttrNames()) {
    for (mlir::Attribute entry : nodeAttrs) {
      auto attr = mlir::cast<boom::NodeAttr>(entry);
      if (attr.getName() != name)
        continue;
      // Only an integer or a float has a typed view; a list-valued attribute
      // under a vocabulary name (conv2d's stride) stays in node_attrs alone.
      if (llvm::isa<mlir::IntegerAttr>(attr.getValue()) ||
          llvm::isa<mlir::FloatAttr>(attr.getValue()))
        attrs.emplace_back(name, attr.getValue());
      break;
    }
  }

  mlir::OperationState state(loc, ("boom." + opName).str());
  state.addOperands(operands);
  state.addTypes(results);
  state.propertiesAttr = mlir::DictionaryAttr::get(builder.getContext(), attrs);
  return builder.create(state);
}

// The integer a node's attribute record carries for `name`, or nullopt. This is
// the IR-side counterpart of attr_i() (rewrites.cpp:49): the passes read the
// same attributes the Graph passes read, out of the same record.
std::optional<int64_t> nodeAttrInt(mlir::ArrayAttr nodeAttrs, llvm::StringRef name) {
  for (mlir::Attribute entry : nodeAttrs) {
    auto attr = mlir::cast<boom::NodeAttr>(entry);
    if (attr.getName() != name)
      continue;
    if (auto value = mlir::dyn_cast<mlir::IntegerAttr>(attr.getValue()))
      return value.getInt();
    return std::nullopt;
  }
  return std::nullopt;
}

// The float a node's attribute record carries for `name`, or nullopt. Attribute
// records come from the planner as doubles, which the Boom dialect carries as
// f64 attributes.
std::optional<double> nodeAttrFloat(mlir::ArrayAttr nodeAttrs,
                                    llvm::StringRef name) {
  for (mlir::Attribute entry : nodeAttrs) {
    auto attr = mlir::cast<boom::NodeAttr>(entry);
    if (attr.getName() != name)
      continue;
    if (auto value = mlir::dyn_cast<mlir::FloatAttr>(attr.getValue()))
      return value.getValueAsDouble();
    return std::nullopt;
  }
  return std::nullopt;
}

// The shape the hardware cost model compares for a node's result: the last
// dimension is the projection's row count and `batch` is the position count
// from the node's `batch` attribute (1 for the decode form). A node whose
// result tensor is not in the table yields rows = 0, which the model treats as
// unprofitable.
CostModelShape costModelShape(GraphEditor &view, mlir::Operation *node,
                              int64_t batch = 1) {
  CostModelShape shape;
  if (!node || node->getNumResults() == 0) return shape;
  const llvm::ArrayRef<int64_t> ids = GraphEditor::resultIds(*node);
  if (ids.empty() || !view.hasTensor(ids[0])) return shape;
  const llvm::ArrayRef<int64_t> dims = view.desc(ids[0]).getShape();
  if (!dims.empty()) shape.rows = static_cast<int>(dims.back());
  shape.batch = batch > 0 ? static_cast<int>(batch) : 1;
  return shape;
}

// The string a node's attribute record carries for `name`, or nullopt. The
// string-valued counterpart of nodeAttrInt/nodeAttrFloat (the region name and
// the dense layout are the strings passes read).
std::optional<llvm::StringRef> nodeAttrString(mlir::ArrayAttr nodeAttrs,
                                             llvm::StringRef name) {
  for (mlir::Attribute entry : nodeAttrs) {
    auto attr = mlir::cast<boom::NodeAttr>(entry);
    if (attr.getName() != name)
      continue;
    if (auto value = mlir::dyn_cast<mlir::StringAttr>(attr.getValue()))
      return value.getValue();
    return std::nullopt;
  }
  return std::nullopt;
}

// The IR name of an op kind's node. `buildNode` adds the dialect prefix (an op
// is `boom.quantize`, not `quantize`), so a pass that matches a node by name
// spells it through here rather than by hand — the Graph passes match on the
// op kind, and the one thing a name match can get wrong is its spelling.
std::string boomOpName(planner::OpKind kind) {
  std::string name = "boom.";
  name += planner::op_kind_name(kind);
  return name;
}

// block_q8_1_mmq size in bytes (144: a 16-byte scale union + 128 int8 quants)
// and the mmq matmul's J_max (= I == 128) tail over-read guard — the two
// constants mmq_q8_fits is stated over (rewrites.cpp:58-63).
constexpr uint64_t kMmqBlockBytes = 144;
constexpr uint64_t kMmqTailGuardBlocks = 128;

// Whether the f32 buffer a norm output occupies covers the mmq activation
// buffer for a [n, dim] position-major input: (dim/128, rounded up to an even
// plane count)*n blocks of data + the J_max tail guard, 144 bytes each. The
// even rounding is the zero pad plane the kernel's last 256-value K-iteration
// reads when dim is not a multiple of 256 (mmq::mmq_q8_planes; a no-op for
// K-quant weights). dim must be a multiple of 128 (the kernels enforce it).
// Same arithmetic as rewrites.cpp:71, over the byte size the tensor table
// records.
bool mmqQ8Fits(int64_t dim, int64_t n, uint64_t sizeBytes) {
  const uint64_t planes = uint64_t(dim) / 128 + ((uint64_t(dim) / 128) & 1);
  const uint64_t blocks = planes * uint64_t(n) + kMmqTailGuardBlocks;
  return sizeBytes >= blocks * kMmqBlockBytes;
}

// The one q8_1 block the decode-side activation quantizer writes: an fp32
// scale and 32 int8 quants (quant/cuda_resident.h BlockQ8_1; the compiler does
// not include the CUDA headers, so the two constants are restated here).
constexpr uint64_t kQ8_1BlockBytes = 36;

// The bytes a q8_1 activation of `shape` occupies: 32-element blocks, 36 bytes
// each. Every dimension the emitters produce is a multiple of 32.
uint64_t q8_1ActivationBytes(llvm::ArrayRef<int64_t> shape) {
  uint64_t elements = 1;
  for (int64_t d : shape)
    elements *= uint64_t(d);
  return (elements / 32) * kQ8_1BlockBytes;
}

// The bytes an mmq q8_1 activation for [n, dim] occupies: the same blocks
// mmqQ8Fits requires, guard included.
uint64_t mmqActivationBytes(int64_t dim, int64_t n) {
  const uint64_t planes = uint64_t(dim) / 128 + ((uint64_t(dim) / 128) & 1);
  return (planes * uint64_t(n) + kMmqTailGuardBlocks) * kMmqBlockBytes;
}

// The fixed part of mmqActivationBytes: the tail guard does not scale with the
// batch, so a symbolic (extent-parameterized) plan records it separately.
constexpr uint64_t mmqActivationBaseBytes() {
  return kMmqTailGuardBlocks * kMmqBlockBytes;
}

// The passes' shared base: one that can run on either unit op. A unit is a
// standalone boom.graph or the boom.step a lifted program carries (BoomUnit.h);
// the two hold the same node list and tensor table, so the same pass applies to
// both and is scheduled on whichever the module holds.
template <class P>
struct UnitPass : mlir::PassWrapper<P, mlir::OperationPass<>> {
private:
  // Only the derived pass constructs one.
  friend P;
  UnitPass() = default;

public:
  bool canScheduleOn(mlir::RegisteredOperationName name) const override {
    return name.getStringRef() == "boom.graph" ||
           name.getStringRef() == "boom.step";
  }
};

//--- the passes -------------------------------------------------------------

// quantize_once_pass (rewrites.cpp:79), as a Boom IR pass.
//
// The rewrite, unchanged: a Quantize node is inserted immediately before the
// first QuantizedMatmul consumer of an activation, that matmul becomes the
// q8_1-consuming QuantizedMatmulQ8, and every later matmul over the same
// activation shares the one Quantize node.
class QuantizeOncePass
    : public UnitPass<QuantizeOncePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(QuantizeOncePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    // The activations already quantized, by tensor id: two Quantize nodes are
    // identical iff their input tensor is — the quantization is a pure function
    // of the activation — so one q8 tensor per distinct input is enough
    // (rewrites.cpp:87-91).
    llvm::DenseMap<int64_t, mlir::Value> q8Of;

    // The nodes as they came in. The walk rewrites them, and a rewrite must not
    // be matched again: the replacement is a quantized_matmul_q8, which is not
    // what this pass matches, but fixing the list up front says so.
    llvm::SmallVector<mlir::Operation *> nodes;
    for (mlir::Operation &node : view.body())
      nodes.push_back(&node);

    for (mlir::Operation *node : nodes) {
      if (node->getName().getStringRef() !=
              boomOpName(planner::OpKind::QuantizedMatmul) ||
          node->getNumOperands() != 1)
        continue;
      // A `batch` matmul takes the mmq lowering: its activation is produced in
      // the mmq layout by a fused producer (or quantized inside the matmul), so
      // this pass's 32-element q8_1 activation is not what it reads.
      if (nodeAttrInt(node->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
                      "batch"))
        continue;

      const int64_t x = view.idOf(node->getOperand(0));
      mlir::Value q8;
      auto seen = q8Of.find(x);
      if (seen == q8Of.end()) {
        // First use of this activation: the shared Quantize node. Its output
        // keeps the input's shape and dtype (the CUDA kernels read the buffer
        // as q8_1; nothing else reads it), and is sized as the q8_1 blocks it
        // holds rather than as its f32 superset (rewrites.cpp:105-120).
        const boom::TensorDescAttr xt = view.desc(x);
        const int64_t qid = view.nextTensorId();
        view.appendTensor(boom::TensorDescAttr::get(
            view.ctx(), qid, xt.getShape(), xt.getDtype(),
            q8_1ActivationBytes(xt.getShape()),
            /*dynamic_base_bytes=*/0, /*is_input=*/false, /*is_output=*/false,
            /*is_constant=*/false, /*is_external=*/false,
            ("q8_" + xt.getName()).str()));

        // The value type of the buffer the kernels read as q8_1: the Q8_1Type
        // of its (f32, block-multiple) shape, which is also what the graph
        // verifier will recompute for it once a matmul consumes it.
        auto q8Type = boom::Q8_1Type::getChecked(
            mlir::detail::getDefaultDiagnosticEmitFn(loc), view.ctx(),
            xt.getShape());
        if (!q8Type) {
          signalPassFailure();
          return;
        }

        builder.setInsertionPoint(node);
        mlir::Operation *quantize =
            buildNode(builder, loc, planner::op_kind_name(planner::OpKind::Quantize),
                      view.nextNodeId(),
                      planner::op_kind_name(planner::OpKind::Quantize),
                      builder.getArrayAttr({}), {qid}, {node->getOperand(0)},
                      {q8Type},
                      builder.getStringAttr(
                          planner::backend_tag_name(planner::BackendTag::Sonic)));
        q8 = quantize->getResult(0);
        q8Of.insert({x, q8});
      } else {
        q8 = seen->second;
      }

      // The matmul now consumes the q8_1 activation: the same node — the same
      // id, the same attributes, the same results — under a different operator
      // (rewrites.cpp:134-137). It takes the old node's place in the body, which
      // is after the Quantize node just inserted before it.
      builder.setInsertionPoint(node);
      mlir::Operation *q8node = buildNode(
          builder, loc,
          planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
          GraphEditor::nodeId(*node),
          planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
          node->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
          GraphEditor::resultIds(*node), {q8}, node->getResultTypes(),
          node->getAttrOfType<mlir::StringAttr>("backend"));
      node->replaceAllUsesWith(q8node);
      view.noteReplaced(node, q8node);
      node->erase();
    }

    view.commitTable();
  }
};

// fuse_rms_norm_quantize_pass (rewrites.cpp:143), as a Boom IR pass.
//
// The rewrite, unchanged: an RmsNorm whose normalized output has exactly one
// reader, a Quantize node, becomes one rms_norm_quantize act — the Quantize
// folds into its producer, and the f32 activation the pair carried between them
// stops being a tensor of the graph. The fused node keeps the RmsNorm's
// identity (its id, its attributes, its operands, its backend) and takes the
// Quantize's output, so the matmuls that read the q8_1 activation read on.
class RmsNormQuantizePass
    : public UnitPass<RmsNormQuantizePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RmsNormQuantizePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    // The producer of each tensor, and how many operands read it: the two
    // relations the match is stated in (rewrites.cpp:146-157). Every tensor in
    // the graph has at most one producer; a graph input has none.
    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    // The (RmsNorm, Quantize) pairs. A match needs the reader count on the
    // RmsNorm's output to be exactly one: the fusion removes that f32 activation
    // from the graph, so a second reader would need it to still exist
    // (rewrites.cpp:159-176). Two Quantize nodes on one output cannot both match
    // for the same reason.
    llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> pairs;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::Quantize) ||
          node.getNumOperands() != 1)
        continue;
      const int64_t x = view.idOf(node.getOperand(0));
      auto producedBy = producer.find(x);
      if (producedBy == producer.end())
        continue;
      if (producedBy->second->getName().getStringRef() !=
          boomOpName(planner::OpKind::RmsNorm))
        continue;
      if (consumers[x] != 1)
        continue;
      pairs.emplace_back(producedBy->second, &node);
    }

    if (pairs.empty())
      return;

    for (auto [rmsNorm, quantize] : pairs) {
      // The fused node, built where the RmsNorm was: the same node id, the same
      // attribute record, the same operands and backend, and the Quantize's
      // result — the q8_1 activation, whose type and ids carry over
      // (rewrites.cpp:198-205).
      builder.setInsertionPoint(rmsNorm);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::RmsNormQuantize),
          GraphEditor::nodeId(*rmsNorm),
          planner::op_kind_name(planner::OpKind::RmsNormQuantize),
          rmsNorm->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
          GraphEditor::resultIds(*quantize), rmsNorm->getOperands(),
          quantize->getResultTypes(),
          rmsNorm->getAttrOfType<mlir::StringAttr>("backend"));

      // The activation's readers — the matmuls — now read the fused node, and
      // the Quantize node goes away, folded into its producer. The id → value
      // direction follows before the old node is erased.
      quantize->replaceAllUsesWith(fused);
      view.noteReplaced(quantize, fused);
      quantize->erase();

      // The f32 activation the pair carried is no longer a tensor of the graph:
      // nothing reads it any more (its reader count was one, and that reader was
      // the Quantize node just erased), and a table entry with no producer would
      // turn it into a graph input (rewrites.cpp:212-217).
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*rmsNorm));
      for (int64_t id : dead)
        view.dropTensor(id);
      rmsNorm->erase();
    }

    view.commitTable();
  }
};

// fuse_act_mul_quantize_pass (rewrites.cpp:224), as a Boom IR pass: the shared
// body of the gated-FFN activation×up → q8_1 fusions. The two activation
// flavours (GeluFp16 for Gemma, Silu for SwiGLU models) differ only in which
// activation op is matched and which fused op is emitted; the rewrite is
// otherwise identical, so it is written once and parameterized — as it is on the
// Graph side.
//
// The rewrite, unchanged: where a Quantize reads the product of a Mul whose
// first operand is a single-reader activation node, the activation node becomes
// one fused act_mul_quantize(gate, up) taking over the Quantize's output; the
// activation's output and the act×up product stop being tensors of the graph.
void fuseActMulQuantize(unit::Unit unit, planner::OpKind act,
                        planner::OpKind fused) {
  GraphEditor view(unit);
  mlir::OpBuilder builder(view.ctx());
  const mlir::Location loc = unit.loc();

  llvm::DenseMap<int64_t, mlir::Operation *> producer;
  llvm::DenseMap<int64_t, unsigned> consumers;
  for (mlir::Operation &node : view.body()) {
    for (int64_t id : GraphEditor::resultIds(node))
      producer.insert({id, &node});
    for (mlir::Value operand : node.getOperands())
      ++consumers[view.idOf(operand)];
  }

  // The op kind's node name and its IR name differ by the dialect prefix, which
  // is exactly the difference a name match has to get right: match on the
  // latter, hand the former to buildNode (which adds the prefix itself).
  const std::string actNode = boomOpName(act);
  const llvm::StringRef fusedName = planner::op_kind_name(fused);

  // The matches, keyed by the activation op: both reader counts have to be one,
  // because the fusion removes both intermediate tensors (rewrites.cpp:235-269).
  llvm::SmallVector<mlir::Operation *> acts;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> mulOfAct;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> quantizeOfAct;
  for (mlir::Operation &node : view.body()) {
    if (node.getName().getStringRef() != boomOpName(planner::OpKind::Quantize) ||
        node.getNumOperands() != 1)
      continue;
    const int64_t fh = view.idOf(node.getOperand(0));
    auto producedBy = producer.find(fh);
    if (producedBy == producer.end())
      continue;
    mlir::Operation *mul = producedBy->second;
    if (mul->getName().getStringRef() != boomOpName(planner::OpKind::Mul) ||
        mul->getNumOperands() != 2)
      continue;
    if (consumers[fh] != 1)
      continue; // the act*up product has another reader
    const int64_t actT = view.idOf(mul->getOperand(0));
    auto actProducer = producer.find(actT);
    if (actProducer == producer.end())
      continue;
    mlir::Operation *a = actProducer->second;
    if (a->getName().getStringRef() != actNode || a->getNumOperands() != 1)
      continue;
    if (consumers[actT] != 1)
      continue; // the activation output has another reader
    acts.push_back(a);
    mulOfAct.insert({a, mul});
    quantizeOfAct.insert({a, &node});
  }

  if (acts.empty())
    return;

  for (mlir::Operation *a : acts) {
    mlir::Operation *mul = mulOfAct.lookup(a);
    mlir::Operation *quantize = quantizeOfAct.lookup(a);

    // The fused node, built where the activation was: the activation's id,
    // attribute record and backend, the gate plus the Mul's up operand as
    // inputs, and the Quantize's output (rewrites.cpp:296-301).
    builder.setInsertionPoint(a);
    mlir::Operation *node = buildNode(
        builder, loc, fusedName, GraphEditor::nodeId(*a), fusedName,
        a->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
        GraphEditor::resultIds(*quantize),
        {a->getOperand(0), mul->getOperand(1)}, quantize->getResultTypes(),
        a->getAttrOfType<mlir::StringAttr>("backend"));

    // The tensors folded away: the activation's output and the act*up product.
    // Their ids are read before their ops go.
    llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*a));
    for (int64_t id : GraphEditor::resultIds(*mul))
      dead.push_back(id);

    // The product's only reader, the Quantize, is gone; then the Mul that made
    // it, then the activation, whose output the Mul was the last reader of.
    quantize->replaceAllUsesWith(node);
    view.noteReplaced(quantize, node);
    quantize->erase();
    mul->erase();
    for (int64_t id : dead)
      view.dropTensor(id);
    a->erase();
  }

  view.commitTable();
}

// fuse_gelu_mul_quantize_pass (rewrites.cpp:315), as a Boom IR pass.
class GeluMulQuantizePass
    : public UnitPass<GeluMulQuantizePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GeluMulQuantizePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    fuseActMulQuantize(unit, planner::OpKind::GeluFp16,
                       planner::OpKind::GeluMulQuantize);
  }
};

// fuse_silu_mul_quantize_pass (rewrites.cpp:319), as a Boom IR pass: the same
// rewrite over the SwiGLU activation.
class SiluMulQuantizePass
    : public UnitPass<SiluMulQuantizePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SiluMulQuantizePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    fuseActMulQuantize(unit, planner::OpKind::Silu,
                       planner::OpKind::SiluMulQuantize);
  }
};

// fuse_bias_into_gemv_pass (rewrites.cpp:539), as a Boom IR pass.
//
// The rewrite, unchanged: where an AddBias reads the single output of a
// QuantizedMatmulQ8 and is itself the only reader of it, the projection takes
// the AddBias's output tensor over and gains a `bias_slot` attribute naming the
// bias to apply — the bias becomes an epilogue of the gemv instead of a
// separate elementwise pass. The decode form only: a `batch` attribute on
// either node means the batched (prefill) shape, and the mmq path has no
// epilogue for it.
class BiasIntoGemvPass
    : public UnitPass<BiasIntoGemvPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BiasIntoGemvPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    const CostModel cost_model = cost_model_from_env();

    // A projection whose output feeds anything besides the AddBias cannot take
    // the bias over: that reader would read the fused node's output instead
    // (rewrites.cpp:540-551).
    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    // AddBias op -> (matmul op, bias slot). These AddBias ops are exactly the
    // nodes the rewrite removes.
    llvm::SmallVector<mlir::Operation *> biases;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> matmulOfBias;
    llvm::DenseMap<mlir::Operation *, int64_t> slotOfBias;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::AddBias) ||
          node.getNumOperands() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      auto biasSlot = nodeAttrInt(attrs, "slot");
      if (!biasSlot)
        continue;
      if (nodeAttrInt(attrs, "batch"))
        continue; // batched (prefill) form
      const int64_t proj = view.idOf(node.getOperand(0));
      auto producedBy = producer.find(proj);
      if (producedBy == producer.end())
        continue;
      mlir::Operation *m = producedBy->second;
      const mlir::StringRef mop = m->getName().getStringRef();
      if ((mop != boomOpName(planner::OpKind::QuantizedMatmulQ8) &&
           mop != boomOpName(planner::OpKind::QuantizedMatmul)) ||
          m->getNumResults() != 1)
        continue;
      // A batched node is the prefill form unless the emitter stamped
      // `mmq_rows`: that is the decode/verify step on the mmq matmul, whose
      // write-back carries the same bias epilogue.
      const mlir::ArrayAttr mattrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (nodeAttrInt(mattrs, "batch") && !nodeAttrInt(mattrs, "mmq_rows"))
        continue;
      if (consumers[proj] != 1)
        continue; // the projection has another reader
      // Cost model gate: the epilogue keeps the projection output on-chip
      // and removes its launch barrier.
      const CostModelShape cost_shape = costModelShape(
          view, &node, nodeAttrInt(mattrs, "batch").value_or(1));
      if (!cost_model.should_fuse_epilogue(cost_shape)) continue;
      biases.push_back(&node);
      matmulOfBias.insert({&node, m});
      slotOfBias.insert({&node, *biasSlot});
    }

    if (biases.empty())
      return;

    for (mlir::Operation *addBias : biases) {
      mlir::Operation *m = matmulOfBias.lookup(addBias);

      // The matmul's attributes plus the bias it now applies, appended — the
      // Graph pass push_backs onto the same ordered record (rewrites.cpp:601).
      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          m->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      nodeAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "bias_slot",
          builder.getI64IntegerAttr(slotOfBias.lookup(addBias))));

      // The matmul keeps its identity and place and takes the AddBias's output;
      // its own f32 output tensor — same shape, one buffer either way — stops
      // being a tensor of the graph (rewrites.cpp:580-585).
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*m));
      builder.setInsertionPoint(m);
      // buildNode adds the dialect prefix, so hand it the kind without one.
      const mlir::StringRef mop = m->getName().getStringRef();
      const llvm::StringRef kind =
          mop.starts_with("boom.") ? mop.drop_front(5) : mop;
      mlir::Operation *node = buildNode(
          builder, loc, kind, GraphEditor::nodeId(*m),
          m->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*addBias),
          m->getOperands(), addBias->getResultTypes(),
          m->getAttrOfType<mlir::StringAttr>("backend"));

      addBias->replaceAllUsesWith(node);
      view.noteReplaced(addBias, node);
      addBias->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      m->erase();
    }

    view.commitTable();
  }
};

// fuse_residual_add_into_gemv_pass (rewrites.cpp:614), as a Boom IR pass.
//
// The rewrite, unchanged: `Add(proj, residual)` where `proj` is the single-reader
// output of a QuantizedMatmulQ8 becomes a projection of two inputs — the
// residual appended as the last one, so the executor hands it to the backend —
// taking over the Add's output. The residual keeps its buffer (the graph reads
// it one node earlier, at the projection), so liveness only shortens. Either
// operand may be the projection. Decode form only, as above.
class ResidualAddIntoGemvPass
    : public UnitPass<ResidualAddIntoGemvPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ResidualAddIntoGemvPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    const CostModel cost_model = cost_model_from_env();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    // Add op -> (matmul op, the operand index the residual sits at). These Add
    // ops are exactly the nodes the rewrite removes.
    llvm::SmallVector<mlir::Operation *> adds;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> matmulOfAdd;
    llvm::DenseMap<mlir::Operation *, unsigned> residualOfAdd;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::Add) ||
          node.getNumOperands() != 2)
        continue;
      if (nodeAttrInt(node.getAttrOfType<mlir::ArrayAttr>("node_attrs"), "batch"))
        continue; // batched (prefill) form
      for (unsigned s = 0; s < 2; ++s) {
        const int64_t proj = view.idOf(node.getOperand(s));
        auto producedBy = producer.find(proj);
        if (producedBy == producer.end())
          continue;
        mlir::Operation *m = producedBy->second;
        const mlir::StringRef mop = m->getName().getStringRef();
        if ((mop != boomOpName(planner::OpKind::QuantizedMatmulQ8) &&
             mop != boomOpName(planner::OpKind::QuantizedMatmul)) ||
            m->getNumResults() != 1)
          continue;
        // As in BiasIntoGemvPass: only a decode/verify mmq node (`mmq_rows`)
        // has the write-back residual epilogue; `batch` alone is prefill.
        const mlir::ArrayAttr mattrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (nodeAttrInt(mattrs, "batch") && !nodeAttrInt(mattrs, "mmq_rows"))
          continue;
        if (consumers[proj] != 1)
          continue; // the projection has another reader
        // Cost model gate (same epilogue class as BiasIntoGemvPass).
        const CostModelShape cost_shape = costModelShape(
            view, &node, nodeAttrInt(mattrs, "batch").value_or(1));
        if (!cost_model.should_fuse_epilogue(cost_shape)) continue;
        adds.push_back(&node);
        matmulOfAdd.insert({&node, m});
        residualOfAdd.insert({&node, 1 - s});
        break;
      }
    }

    if (adds.empty())
      return;

    for (mlir::Operation *add : adds) {
      mlir::Operation *m = matmulOfAdd.lookup(add);
      const unsigned residual = residualOfAdd.lookup(add);

      // The residual becomes the last input, so the executor hands it to the
      // backend; the attribute names its index for backends that want it
      // explicitly (rewrites.cpp:682-687).
      llvm::SmallVector<mlir::Value> operands;
      for (mlir::Value operand : m->getOperands())
        operands.push_back(operand);
      operands.push_back(add->getOperand(residual));

      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          m->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      nodeAttrs.push_back(boom::NodeAttr::get(view.ctx(), "add_input",
                                              builder.getI64IntegerAttr(
                                                  m->getNumOperands())));

      // The matmul keeps its identity and place and takes the Add's output; its
      // own f32 output tensor becomes dead (rewrites.cpp:660-665).
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*m));
      builder.setInsertionPoint(m);
      const mlir::StringRef mop = m->getName().getStringRef();
      const llvm::StringRef kind =
          mop.starts_with("boom.") ? mop.drop_front(5) : mop;
      mlir::Operation *node = buildNode(
          builder, loc, kind, GraphEditor::nodeId(*m),
          m->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*add), operands,
          add->getResultTypes(),
          m->getAttrOfType<mlir::StringAttr>("backend"));

      add->replaceAllUsesWith(node);
      view.noteReplaced(add, node);
      add->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      m->erase();
    }

    view.commitTable();
  }
};

// FuseResidualEpiloguePass — the decode residual add whose producer is a norm,
// folded into the norm's apply loop (the gemv form is
// ResidualAddIntoGemvPass above; between them, a decode graph has no
// standalone residual add left).
//
// This is the shape the Gemma sandwich norm leaves in the decode graph:
// `Add(rms_norm(proj), residual)` for the attn and FFN post-norms, and
// `Add(rms_norm_heads(x), scaled_embedding)` for the PLE path — 127 add_kernel
// launches per decode step at 42 layers. The norm writes the add's tensor and
// takes the residual as an appended input, marked `add_input` (the same
// attribute and index convention the gemv epilogue uses). The kernel applies
// `y = norm(x) + residual` in one launch; the f32 value is the one the pair
// produced (the add of the stored norm value, with no multiply contraction).
//
// The verify form folds the same way: its norm runs one row-invariant block
// per position (row r reads residual row r), so the single-row add the pair
// produced is exactly the per-row apply the multi-row kernel does. That leaves
// the verify step without the 127 standalone add launches a decode step no
// longer has.
//
// Batched (prefill) nodes are left alone: prefill has the generated
// rms_norm_add region instead.
class FuseResidualEpiloguePass
    : public UnitPass<FuseResidualEpiloguePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseResidualEpiloguePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    const CostModel cost_model = cost_model_from_env();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    // Add op -> (norm op, operand index the residual sits at).
    llvm::SmallVector<mlir::Operation *> adds;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> normOfAdd;
    llvm::DenseMap<mlir::Operation *, unsigned> residualOfAdd;
    // std::string, not StringRef: boomOpName returns by value, and a StringRef
    // to the temporary would dangle.
    const std::string rmsNorm = boomOpName(planner::OpKind::RmsNorm);
    const std::string rmsHeads = boomOpName(planner::OpKind::RmsNormHeads);
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::Add) ||
          node.getNumOperands() != 2 || node.getNumResults() != 1)
        continue;
      // A decode Add may carry no node_attrs at all (the PLE post-norm add);
      // only the batched (prefill) form is excluded.
      auto addAttrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (addAttrs && nodeAttrInt(addAttrs, "batch"))
        continue;
      for (unsigned s = 0; s < 2; ++s) {
        const int64_t proj = view.idOf(node.getOperand(s));
        auto producedBy = producer.find(proj);
        if (producedBy == producer.end())
          continue;
        mlir::Operation *m = producedBy->second;
        const llvm::StringRef name = m->getName().getStringRef();
        if ((name != rmsNorm && name != rmsHeads) || m->getNumResults() != 1 ||
            m->getNumOperands() != 1)
          continue;
        auto attrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (!attrs || nodeAttrInt(attrs, "batch"))
          continue; // batched (prefill) form: no residual epilogue
        if (consumers[proj] != 1)
          continue; // the norm has another reader
        // Cost model gate (decode form: batch = 1, batched nodes excluded above).
        const CostModelShape cost_shape = costModelShape(view, &node, 1);
        if (!cost_model.should_fuse_epilogue(cost_shape)) continue;
        adds.push_back(&node);
        normOfAdd.insert({&node, m});
        residualOfAdd.insert({&node, 1 - s});
        break;
      }
    }

    if (adds.empty())
      return;

    for (mlir::Operation *add : adds) {
      mlir::Operation *m = normOfAdd.lookup(add);
      const unsigned residual = residualOfAdd.lookup(add);

      llvm::SmallVector<mlir::Value> operands;
      for (mlir::Value operand : m->getOperands())
        operands.push_back(operand);
      operands.push_back(add->getOperand(residual));

      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          m->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      // The residual's input index, as for the gemv epilogue.
      nodeAttrs.push_back(boom::NodeAttr::get(view.ctx(), "add_input",
                                              builder.getI64IntegerAttr(
                                                  m->getNumOperands())));

      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*m));
      // buildNode takes the bare op name and adds the dialect prefix.
      const char *opName =
          m->getName().getStringRef() == rmsNorm
              ? planner::op_kind_name(planner::OpKind::RmsNorm)
              : planner::op_kind_name(planner::OpKind::RmsNormHeads);
      // At the Add's place, not the norm's: the residual is only guaranteed to
      // dominate the Add (the PLE chain's scale runs between the norm and the
      // add), and the norm's output has no reader but this add.
      builder.setInsertionPoint(add);
      mlir::Operation *node = buildNode(
          builder, loc, opName,
          GraphEditor::nodeId(*add),
          add->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*add),
          operands, add->getResultTypes(),
          m->getAttrOfType<mlir::StringAttr>("backend"));

      add->replaceAllUsesWith(node);
      view.noteReplaced(add, node);
      add->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      m->erase();
    }

    view.commitTable();
  }
};

// fuse_sibling_gemv_pass (D1): projections that read the same quantized
// activation — the q/k/v trio of one attention, the gate/up pair of one FFN —
// become one node, and the CUDA backend runs them as one launch.
//
// The decode graph quantizes an activation once and feeds every projection that
// consumes it, so those projections are separate nodes and separate kernel
// launches. At decode shape each launch is small enough that its ramp/tail
// dominates its memory time (nsys on Qwen2.5 0.5B: the same q5_0 gemv kernel
// reaches 203 GB/s at 48640 rows, 181 at 4864, 132 at 896), so one launch over
// the members' rows laid end to end pays that cost once. Every row keeps its own
// lane-to-block walk and 32-lane reduction in the merged kernel, so the outputs
// are bit-identical to the separate launches.
//
// Attribute form: the first projection keeps the node and its identity, gains
// `s1_slot` (`s2_slot`) naming the members' weights and `s1_bias_slot`
// (`s2_bias_slot`) for their folded biases, and carries the members' output
// tensors as extra results. A backend that cannot run the merged form falls
// back to the members' separate launches in order, so this is a scheduling
// change only. A gemv-form node carrying `add_input` is left alone (the merged
// gemv kernel has no residual epilogue). A `verify` node is merged too: its
// group shares the same activation row for row, and the batched sibling kernel
// runs the position loop inside the one launch, every (row, position) value
// again identical to the member's separate batched launch.
//
// The mmq form of the same merge: nodes that take the mmq matmul (`batch`
// attributes from the prefill lowering or from the decode/verify family) and
// read one shared block_q8_1_mmq activation become one node the backend runs as
// a grouped mmq launch. Members must agree on the extent and on the activation's
// scale layout (`ds`). The operator already says the activation is quantized: a
// projection that quantizes inside the matmul stays `quantized_matmul` and never
// enters this group. A member's residual input, when it has one, is
// appended to the merged node's operands and named by `s1_add_input` /
// `s2_add_input`, so the group applies it with that member's output. The merged
// node's results are in member order, as for the gemv form.
class FuseSiblingGemvPass
    : public UnitPass<FuseSiblingGemvPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiblingGemvPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    // Projections grouped by the activation tensor they read (operand 0 — the
    // only operand of a decode gemv), in body order.
    llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *>> groups;
    llvm::SmallVector<int64_t> order;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() !=
          boomOpName(planner::OpKind::QuantizedMatmulQ8))
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (nodeAttrInt(attrs, "batch")) continue;
      if (nodeAttrInt(attrs, "add_input")) continue;
      if (!nodeAttrInt(attrs, "slot")) continue;
      if (node.getNumResults() != 1 || node.getNumOperands() != 1) continue;
      const int64_t act = view.idOf(node.getOperand(0));
      auto [it, inserted] = groups.try_emplace(act);
      if (inserted) order.push_back(act);
      it->second.push_back(&node);
    }

    for (int64_t act : order) {
      llvm::SmallVector<mlir::Operation *> &g = groups.find(act)->second;
      if (g.size() < 2) continue;
      const std::size_t members = std::min<std::size_t>(g.size(), 3);
      mlir::Operation *head = g[0];

      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          head->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      llvm::SmallVector<int64_t> resultIds;
      llvm::SmallVector<mlir::Type> resultTypes;
      for (std::size_t k = 0; k < members; ++k) {
        mlir::Operation *m = g[k];
        auto attrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (k > 0) {
          // The member's weight and its folded bias (when it has one), named
          // after its position in the merged launch. Members are grouped only
          // when they carry a slot.
          const auto slot = nodeAttrInt(attrs, "slot");
          if (!slot)
            continue;
          const std::string prefix = k == 1 ? "s1_" : "s2_";
          const std::string slotName = prefix + "slot";
          nodeAttrs.push_back(boom::NodeAttr::get(
              view.ctx(), slotName, builder.getI64IntegerAttr(*slot)));
          if (auto bias = nodeAttrInt(attrs, "bias_slot")) {
            const std::string biasName = prefix + "bias_slot";
            nodeAttrs.push_back(boom::NodeAttr::get(
                view.ctx(), biasName, builder.getI64IntegerAttr(*bias)));
          }
        }
        resultIds.push_back(GraphEditor::resultIds(*m).front());
        resultTypes.push_back(m->getResult(0).getType());
      }

      // The head keeps its id, name, place and activation; the members' outputs
      // become the node's additional results.
      builder.setInsertionPoint(head);
      mlir::Operation *node = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
          GraphEditor::nodeId(*head),
          head->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), resultIds, head->getOperands(),
          resultTypes, head->getAttrOfType<mlir::StringAttr>("backend"));

      for (std::size_t k = 0; k < members; ++k) {
        view.noteValue(resultIds[k], node->getResult(k));
        g[k]->getResult(0).replaceAllUsesWith(node->getResult(k));
      }
      for (std::size_t k = 0; k < members; ++k) g[k]->erase();
    }

    // The mmq-form groups, formed after the gemv ones so the nodes the merges
    // above produced are already in their final form.
    llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *>> mmq_groups;
    llvm::SmallVector<int64_t> mmq_order;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() !=
          boomOpName(planner::OpKind::QuantizedMatmulQ8))
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      const auto nb = nodeAttrInt(attrs, "batch");
      if (!nb) continue;
      if (!nodeAttrInt(attrs, "slot")) continue;
      if (node.getNumResults() != 1 || node.getNumOperands() < 1) continue;
      const auto ds = nodeAttrInt(attrs, "ds");
      const int64_t act = view.idOf(node.getOperand(0));
      auto it = mmq_groups.find(act);
      if (it == mmq_groups.end()) {
        mmq_groups.try_emplace(act).first->second.push_back(&node);
        mmq_order.push_back(act);
        continue;
      }
      if (!it->second.empty()) {
        auto headAttrs =
            it->second.front()->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (nodeAttrInt(headAttrs, "batch") != nb ||
            nodeAttrInt(headAttrs, "ds") != ds)
          continue;
      }
      it->second.push_back(&node);
    }

    for (int64_t act : mmq_order) {
      llvm::SmallVector<mlir::Operation *> &g = mmq_groups.find(act)->second;
      if (g.size() < 2) continue;
      const std::size_t members = std::min<std::size_t>(g.size(), 3);
      mlir::Operation *head = g[0];

      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          head->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      llvm::SmallVector<mlir::Value> operands(head->getOperands());
      llvm::SmallVector<int64_t> resultIds;
      llvm::SmallVector<mlir::Type> resultTypes;
      for (std::size_t k = 0; k < members; ++k) {
        mlir::Operation *m = g[k];
        auto attrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (k > 0) {
          // Members are grouped only when they carry a slot.
          const auto slot = nodeAttrInt(attrs, "slot");
          if (!slot)
            continue;
          const std::string prefix = k == 1 ? "s1_" : "s2_";
          nodeAttrs.push_back(boom::NodeAttr::get(
              view.ctx(), prefix + "slot",
              builder.getI64IntegerAttr(*slot)));
          if (auto bias = nodeAttrInt(attrs, "bias_slot")) {
            nodeAttrs.push_back(boom::NodeAttr::get(
                view.ctx(), prefix + "bias_slot",
                builder.getI64IntegerAttr(*bias)));
          }
          // The member's residual input goes after the head's operands; the
          // merged node names its position for that member's epilogue.
          if (auto add = nodeAttrInt(attrs, "add_input")) {
            operands.push_back(m->getOperand(*add));
            nodeAttrs.push_back(boom::NodeAttr::get(
                view.ctx(), prefix + "add_input",
                builder.getI64IntegerAttr(int64_t(operands.size() - 1))));
          }
        }
        resultIds.push_back(GraphEditor::resultIds(*m).front());
        resultTypes.push_back(m->getResult(0).getType());
      }

      builder.setInsertionPoint(head);
      mlir::Operation *node = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
          GraphEditor::nodeId(*head),
          head->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), resultIds, operands, resultTypes,
          head->getAttrOfType<mlir::StringAttr>("backend"));

      for (std::size_t k = 0; k < members; ++k) {
        view.noteValue(resultIds[k], node->getResult(k));
        g[k]->getResult(0).replaceAllUsesWith(node->getResult(k));
      }
      for (std::size_t k = 0; k < members; ++k) g[k]->erase();
    }
    view.commitTable();
  }
};

// fuse_gate_up_act_quant_pass (CLO Level 2), as a Boom IR pass: a merged
// gate/up projection (two results, from FuseSiblingGemvPass) whose outputs both
// feed only one gated activation+quantize node (`silu_mul_quantize` for SwiGLU
// or `gelu_mul_quantize` for GeGLU) becomes one `fused_region`
// (gate_up_act_q8_1) that computes both projections, the activation product
// and the q8_1 quantization in a single dedicated CUDA kernel — no f32 gate/up
// intermediate and one launch instead of the sibling gemv plus the activation
// quantize launch.
//
// Only the clean decode/verify shape is fused: either the no-`batch` legacy
// gemv form, or the batched MMQ form (`batch` 1..8 with dim/ds on both the act
// and the sibling node), with no folded bias slots, no residual add inputs and
// no gather on the merged node, exactly two members, and the act node's result
// feeding only q8_1 matmuls as their first operand. Anything else is left as
// the sibling plus the separate activation-quantize launch (the graph the pass
// before it produced).
class FuseGateUpActQuantPass
    : public UnitPass<FuseGateUpActQuantPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseGateUpActQuantPass)

  void runOnOperation() override {
    // Ablation switch, read on every call: auto (unset) enables the fusion,
    // 0/off disables it. An unrecognized value warns and reads as auto.
    const char *clo_env = std::getenv("SONICBOOM_CLO_FUSED_GATE_UP_ACT");
    if (clo_env != nullptr && *clo_env != '\0') {
      const std::string_view v(clo_env);
      if (v == "0" || v == "off") return;
      if (v != "auto" && v != "1" && v != "on")
        std::fprintf(stderr,
                     "SONICBOOM_CLO_FUSED_GATE_UP_ACT: '%s' is not "
                     "auto/0/1; reading it as auto\n",
                     clo_env);
    }

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    // Hardware cost model consulted for every candidate (read per call, like
    // the ablation switch above).
    const CostModel cost_model = cost_model_from_env();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    struct Match {
      mlir::Operation *act;
      mlir::Operation *sib;
      int64_t gate_slot;
      int64_t up_slot;
      bool gelu;
    };
    llvm::SmallVector<Match> matches;
    for (mlir::Operation &node : view.body()) {
      const llvm::StringRef name = node.getName().getStringRef();
      const bool silu = name == boomOpName(planner::OpKind::SiluMulQuantize);
      const bool gelu = name == boomOpName(planner::OpKind::GeluMulQuantize);
      if (!silu && !gelu) continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs) continue;
      // Two supported forms:
      //  - legacy decode: no `batch` (the sibling gemv + q8_1 act kernel);
      //  - batched mmq decode/verify: `batch` 1..8 with the act output's
      //    `dim` (multiple of 128) and `ds` (D4/DS4), matching the sibling
      //    quantized mmq node's `batch`, `dim` (multiple of 256) and `ds`.
      const auto act_batch = nodeAttrInt(attrs, "batch");
      const bool batched = act_batch.has_value();
      if (batched) {
        if (*act_batch < 1 || *act_batch > 8) continue;
        const auto act_dim = nodeAttrInt(attrs, "dim");
        const auto act_ds = nodeAttrInt(attrs, "ds");
        if (!act_dim || *act_dim <= 0 || *act_dim % 128 != 0) continue;
        if (!act_ds || *act_ds < 0 || *act_ds > 1) continue;
      }
      if (node.getNumOperands() != 2 || node.getNumResults() != 1) continue;
      const int64_t gate_id = view.idOf(node.getOperand(0));
      const int64_t up_id = view.idOf(node.getOperand(1));
      auto gp = producer.find(gate_id);
      auto up_p = producer.find(up_id);
      if (gp == producer.end() || up_p == producer.end()) continue;
      mlir::Operation *sib = gp->second;
      if (sib != up_p->second) continue;  // not the two outputs of one merge
      if (sib->getName().getStringRef() !=
          boomOpName(planner::OpKind::QuantizedMatmulQ8))
        continue;
      if (sib->getNumResults() != 2 || sib->getNumOperands() != 1) continue;
      auto sib_attrs = sib->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!sib_attrs) continue;
      const auto sib_batch = nodeAttrInt(sib_attrs, "batch");
      // The unsupported epilogue forms stay unfused: biases and residuals.
      if (nodeAttrInt(sib_attrs, "bias_slot") ||
          nodeAttrInt(sib_attrs, "add_input") ||
          nodeAttrInt(sib_attrs, "s1_bias_slot") ||
          nodeAttrInt(sib_attrs, "s1_add_input") ||
          nodeAttrInt(sib_attrs, "s2_slot") ||
          nodeAttrInt(sib_attrs, "s2_bias_slot") ||
          nodeAttrInt(sib_attrs, "s2_add_input"))
        continue;
      if (batched) {
        if (!sib_batch || *sib_batch != *act_batch) continue;
        if (auto gather = nodeAttrInt(sib_attrs, "gather");
            gather && *gather != 0)
          continue;
        const auto sib_dim = nodeAttrInt(sib_attrs, "dim");
        const auto sib_ds = nodeAttrInt(sib_attrs, "ds");
        if (!sib_dim || *sib_dim <= 0 || *sib_dim % 256 != 0) continue;
        if (!sib_ds || *sib_ds < 0 || *sib_ds > 1) continue;
      } else if (sib_batch) {
        continue;
      }
      const auto slot0 = nodeAttrInt(sib_attrs, "slot");
      const auto slot1 = nodeAttrInt(sib_attrs, "s1_slot");
      if (!slot0 || !slot1) continue;
      // Both intermediate f32 tensors must have the act node as their only
      // reader, so replacing them removes no other use.
      const int64_t r0 = GraphEditor::resultIds(*sib)[0];
      const int64_t r1 = GraphEditor::resultIds(*sib)[1];
      if (consumers[r0] != 1 || consumers[r1] != 1) continue;
      // Operand 0 of the act op is the gate output, operand 1 the up output.
      int64_t gate_slot = 0, up_slot = 0;
      if (gate_id == r0 && up_id == r1) {
        gate_slot = *slot0;
        up_slot = *slot1;
      } else if (gate_id == r1 && up_id == r0) {
        gate_slot = *slot1;
        up_slot = *slot0;
      } else {
        continue;
      }
      // The activation's q8_1 output must feed only q8_1 matmuls as their
      // first operand (the down projection), the same typing the unfused
      // activation quantize had.
      const mlir::Value out_val = node.getResult(0);
      bool consumers_ok = true;
      for (mlir::Operation *user : out_val.getUsers()) {
        if (user->getName().getStringRef() !=
                boomOpName(planner::OpKind::QuantizedMatmulQ8) ||
            user->getNumOperands() < 1 || user->getOperand(0) != out_val) {
          consumers_ok = false;
          break;
        }
      }
      if (!consumers_ok) continue;
      // Cost model gate: profit = eliminated DRAM traffic plus the removed
      // sibling+activation barrier over the shape (rows = output width,
      // batch = position count).
      const CostModelShape cost_shape =
          costModelShape(view, &node, batched ? *act_batch : 1);
      if (!cost_model.should_fuse_gate_up_act(cost_shape)) continue;
      matches.push_back(Match{&node, sib, gate_slot, up_slot, gelu});
    }

    for (const Match &m : matches) {
      mlir::Operation *a = m.act;
      mlir::Operation *sib = m.sib;
      auto a_attrs = a->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      llvm::SmallVector<mlir::Attribute> attrs;
      if (a_attrs)
        attrs.assign(a_attrs.getValue().begin(), a_attrs.getValue().end());
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region",
          builder.getStringAttr("gate_up_act_q8_1")));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "act",
          builder.getStringAttr(m.gelu ? "gelu" : "silu")));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "slot", builder.getI64IntegerAttr(m.gate_slot)));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "s1_slot", builder.getI64IntegerAttr(m.up_slot)));

      auto name = a->getAttrOfType<mlir::StringAttr>("node_name");
      builder.setInsertionPoint(a);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*a),
          name ? name.getValue() : llvm::StringRef("fused_region"),
          builder.getArrayAttr(attrs), GraphEditor::resultIds(*a),
          sib->getOperands(), a->getResultTypes(),
          sib->getAttrOfType<mlir::StringAttr>("backend"));

      a->replaceAllUsesWith(fused);
      view.noteReplaced(a, fused);
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*sib));
      a->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      sib->erase();
    }

    view.commitTable();
  }
};

// fuse_sibling_linear_pass: merge linear projections that share one input
// activation into a single `gemm` node with one result per projection. A
// traced forward graph writes each linear over a flattened activation as a
// `reshape` followed by a `gemm`; the pass resolves the gemm's A operand
// through those reshape views, groups the gemms by the tensor whose bytes they
// read, and merges each group of up to three (the DiT q/k/v projections, for
// example) into one node. The device executor launches one tile union for all
// of the group's N tiles, so the activation is read by one kernel and the
// small projections no longer each start one. The reshape views feeding the
// merged members become dead and are dropped with their tensors.
class FuseSiblingLinearPass
    : public UnitPass<FuseSiblingLinearPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiblingLinearPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    const std::string gemmName = boomOpName(planner::OpKind::Gemm);
    const std::string reshapeName = boomOpName(planner::OpKind::Reshape);

    auto is_reshape = [&](mlir::Operation *op) {
      if (!op || op->getName().getStringRef() != reshapeName) return false;
      return op->getNumOperands() == 1 && op->getNumResults() == 1;
    };
    auto root_of = [&](mlir::Value v) {
      for (int guard = 0; guard < 32; ++guard) {
        mlir::Operation *op = v.getDefiningOp();
        if (!is_reshape(op)) break;
        v = op->getOperand(0);
      }
      return v;
    };
    auto desc_of = [&](mlir::Value v) -> std::optional<boom::TensorDescAttr> {
      if (!v) return std::nullopt;
      const int64_t id = view.idOf(v);
      if (!view.hasTensor(id)) return std::nullopt;
      return view.desc(id);
    };
    auto numel = [](llvm::ArrayRef<int64_t> sh) -> int64_t {
      int64_t n = 1;
      for (int64_t d : sh) {
        if (d < 0) return -1;
        n *= d;
      }
      return n;
    };

    // A member is a plain NT float32 gemm whose A bytes the reshape chain
    // resolves to `a_root`; returns its (M, K) when it matches, nullopt when
    // the node is not a plain sibling candidate.
    auto member_mk = [&](mlir::Operation *node,
                         mlir::Value a_root)
        -> std::optional<std::pair<int64_t, int64_t>> {
      if (node->getNumOperands() < 2 || node->getNumOperands() > 3)
        return std::nullopt;
      if (node->getNumResults() != 1) return std::nullopt;
      auto attrs = node->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs) return std::nullopt;
      if (nodeAttrInt(attrs, "sibling_count")) return std::nullopt;
      if (nodeAttrInt(attrs, "transA").value_or(0) != 0) return std::nullopt;
      if (nodeAttrInt(attrs, "transB").value_or(0) != 1) return std::nullopt;
      if (nodeAttrFloat(attrs, "alpha").value_or(1.0) != 1.0)
        return std::nullopt;
      if (nodeAttrFloat(attrs, "beta").value_or(1.0) != 1.0)
        return std::nullopt;
      // Only the plain attribute record is carried into the merged node; any
      // attribute that names an operand or result position is not safe to
      // copy over unchanged.
      for (mlir::Attribute entry : attrs) {
        auto na = mlir::cast<boom::NodeAttr>(entry);
        const llvm::StringRef name = na.getName();
        if (name == "transA" || name == "transB" || name == "alpha" ||
            name == "beta")
          continue;
        return std::nullopt;
      }
      const auto a_desc = desc_of(a_root);
      const auto w_desc = desc_of(node->getOperand(1));
      const auto o_desc = desc_of(node->getResult(0));
      if (!a_desc || !w_desc || !o_desc) return std::nullopt;
      if (a_desc->getDtype() != "float32" ||
          w_desc->getDtype() != "float32" || o_desc->getDtype() != "float32")
        return std::nullopt;
      const auto w_shape = w_desc->getShape();
      const auto o_shape = o_desc->getShape();
      if (w_shape.size() != 2 || o_shape.size() != 2) return std::nullopt;
      const int64_t M = o_shape[0];
      const int64_t N = o_shape[1];
      const int64_t K = w_shape[1];
      if (w_shape[0] != N || M <= 0 || N <= 0 || K <= 0)
        return std::nullopt;
      if (numel(a_desc->getShape()) != M * K) return std::nullopt;
      if (node->getNumOperands() == 3) {
        const auto b_desc = desc_of(node->getOperand(2));
        if (!b_desc || b_desc->getDtype() != "float32") return std::nullopt;
        if (numel(b_desc->getShape()) != N) return std::nullopt;
      }
      return std::make_pair(M, K);
    };

    // Body positions and, per candidate, the latest position of an operand's
    // producer (so a member whose weight is not yet defined at the head is
    // never moved ahead of its producer).
    llvm::DenseMap<mlir::Operation *, int64_t> pos;
    llvm::DenseMap<mlir::Operation *, int64_t> need_pos;
    {
      int64_t i = 0;
      for (mlir::Operation &node : view.body()) {
        pos[&node] = i;
        int64_t need = -1;
        for (mlir::Value opnd : node.getOperands()) {
          if (mlir::Operation *d = opnd.getDefiningOp()) {
            auto it = pos.find(d);
            if (it != pos.end()) need = std::max(need, it->second);
          }
        }
        need_pos[&node] = need;
        ++i;
      }
    }

    // Group the gemm candidates by the activation tensor they read, in body
    // order, and within a root by (M, K) so only compatible members merge.
    llvm::SmallVector<mlir::Value> roots;
    llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *>> by_root;
    llvm::DenseMap<mlir::Operation *, int64_t> root_last_operand;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != gemmName) continue;
      if (node.getNumOperands() < 2 || node.getNumResults() != 1) continue;
      mlir::Value root = root_of(node.getOperand(0));
      if (!desc_of(root)) continue;
      const int64_t rid = view.idOf(root);
      auto [it, inserted] = by_root.try_emplace(rid);
      if (inserted) roots.push_back(root);
      it->second.push_back(&node);
      // Latest producer position among the member's non-A operands: a member
      // can only move to the head if its weight/bias is already defined there.
      int64_t latest = -1;
      for (std::size_t oi = 1; oi < node.getNumOperands(); ++oi) {
        if (mlir::Operation *d = node.getOperand(oi).getDefiningOp()) {
          auto p = pos.find(d);
          if (p != pos.end()) latest = std::max(latest, p->second);
        }
      }
      root_last_operand[&node] = latest;
    }

    llvm::DenseSet<mlir::Operation *> consumed;
    for (mlir::Value root : roots) {
      const int64_t rid = view.idOf(root);
      auto &all = by_root.find(rid)->second;
      struct Bucket {
        int64_t m;
        int64_t k;
        llvm::SmallVector<mlir::Operation *> ops;
      };
      llvm::SmallVector<Bucket> buckets;
      for (mlir::Operation *node : all) {
        auto mk = member_mk(node, root);
        if (!mk) continue;
        Bucket *b = nullptr;
        for (Bucket &cand : buckets)
          if (cand.m == mk->first && cand.k == mk->second) {
            b = &cand;
            break;
          }
        if (!b) {
          buckets.push_back({mk->first, mk->second, {}});
          b = &buckets.back();
        }
        b->ops.push_back(node);
      }

      for (Bucket &b : buckets) {
        for (std::size_t start = 0; start + 1 < b.ops.size(); ++start) {
          mlir::Operation *head = b.ops[start];
          if (consumed.count(head)) continue;
          const int64_t head_pos = pos.lookup(head);
          llvm::SmallVector<mlir::Operation *> members{head};
          for (std::size_t probe = start + 1;
               probe < b.ops.size() && members.size() < 3; ++probe) {
            mlir::Operation *cand = b.ops[probe];
            if (consumed.count(cand)) continue;
            if (root_last_operand.lookup(cand) >= head_pos) continue;
            members.push_back(cand);
          }
          if (members.size() < 2) continue;

          // The views feeding the merged members become dead once the fused
          // node reads the root directly; record them before erasing.
          struct DeadView {
            mlir::Operation *op;
            mlir::Value result;
            mlir::Value src;
          };
          llvm::SmallVector<DeadView> dead_views;
          llvm::DenseSet<mlir::Operation *> seen_views;
          for (mlir::Operation *m : members) {
            mlir::Value v = m->getOperand(0);
            for (int guard = 0; guard < 32; ++guard) {
              mlir::Operation *d = v.getDefiningOp();
              if (!is_reshape(d)) break;
              if (seen_views.insert(d).second)
                dead_views.push_back({d, d->getResult(0), d->getOperand(0)});
              v = d->getOperand(0);
            }
          }

          auto headAttrs = head->getAttrOfType<mlir::ArrayAttr>("node_attrs");
          llvm::SmallVector<mlir::Attribute> nodeAttrs(headAttrs.getValue());
          llvm::SmallVector<mlir::Value> operands;
          operands.push_back(root);
          for (mlir::Operation *m : members)
            operands.push_back(m->getOperand(1));
          llvm::SmallVector<int64_t> bias_index(members.size(), -1);
          for (std::size_t k = 0; k < members.size(); ++k) {
            if (members[k]->getNumOperands() == 3) {
              bias_index[k] = static_cast<int64_t>(operands.size());
              operands.push_back(members[k]->getOperand(2));
            }
          }
          nodeAttrs.push_back(boom::NodeAttr::get(
              view.ctx(), "sibling_count",
              builder.getI64IntegerAttr(int64_t(members.size()))));
          for (std::size_t k = 0; k < members.size(); ++k)
            nodeAttrs.push_back(boom::NodeAttr::get(
                view.ctx(), "sbias" + std::to_string(k),
                builder.getI64IntegerAttr(bias_index[k])));

          llvm::SmallVector<int64_t> resultIds;
          llvm::SmallVector<mlir::Type> resultTypes;
          for (mlir::Operation *m : members) {
            resultIds.push_back(GraphEditor::resultIds(*m).front());
            resultTypes.push_back(m->getResult(0).getType());
          }

          builder.setInsertionPoint(head);
          mlir::Operation *node = buildNode(
              builder, loc, planner::op_kind_name(planner::OpKind::Gemm),
              GraphEditor::nodeId(*head),
              head->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
              builder.getArrayAttr(nodeAttrs), resultIds, operands,
              resultTypes,
              head->getAttrOfType<mlir::StringAttr>("backend"));

          for (std::size_t k = 0; k < members.size(); ++k) {
            view.noteValue(resultIds[k], node->getResult(k));
            members[k]->getResult(0).replaceAllUsesWith(node->getResult(k));
            consumed.insert(members[k]);
          }
          for (mlir::Operation *m : members) m->erase();

          llvm::DenseSet<mlir::Operation *> dropped;
          for (const DeadView &dv : dead_views) {
            if (dropped.count(dv.op)) continue;
            if (!dv.op->getResult(0).use_empty()) continue;
            const int64_t tid = view.idOf(dv.result);
            if (!view.hasTensor(tid)) continue;
            const auto desc = view.desc(tid);
            if (desc.getIsOutput() || desc.getIsInput() ||
                desc.getIsConstant())
              continue;
            // An ancestor view is only dead if this one is gone; the list is
            // ordered nearest first per member.
            view.dropTensor(tid);
            dv.op->erase();
            dropped.insert(dv.op);
          }
        }
      }
    }
    view.commitTable();
  }
};

// FuseProjResidualNormPass — the cross-layer decode epilogue (CLO Level 3):
// a projection that took a residual epilogue (`add_input`, from
// FuseResidualAddIntoGemvPass) and whose result feeds a decode
// `RmsNormQuantize` become one two-result fused region
// `proj_residual_norm_q8_1`:
//   y[row] = proj(row) [+ bias[row]] + residual[row]     (f32, result 1)
//   yq     = quantize_q8_1(rms_norm(y, norm_slot, eps))  (result 0)
// One kernel produces both outputs instead of the projection + norm +
// quantize launches. The f32 stream y keeps the projection's tensor id and
// remains a result of the region, so the next residual add reads it unchanged.
//
// Two projection forms are matched:
//  - the single-row q8_1 GEMV (`QuantizedMatmulQ8`, no `batch`), and
//  - the batched MMQ decode projection (`QuantizedMatmul` with `batch == 1`
//    and `mmq_rows`, the form the default decode plan emits). The fused
//    region then carries the norm's `norm_dim` and `norm_ds` so the MMQ
//    epilogue kernel writes the output block_q8_1_mmq layout directly.
// Verify (`verify`, row-stamped), non-single batched (`batch > 1`),
// sibling-merged (`s1_slot`/`s2_slot`) and gather projections keep their own
// nodes. The hardware cost model gates the fusion.
class FuseProjResidualNormPass
    : public UnitPass<FuseProjResidualNormPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseProjResidualNormPass)

  void runOnOperation() override {
    // Ablation switch, read on every call: auto (unset) enables the fusion,
    // 0/off disables it. An unrecognized value warns and reads as auto.
    const char *clo_env = std::getenv("SONICBOOM_CLO_FUSED_EPILOGUE");
    if (clo_env != nullptr && *clo_env != '\0') {
      const std::string_view v(clo_env);
      if (v == "0" || v == "off") return;
      if (v != "auto" && v != "1" && v != "on")
        std::fprintf(stderr,
                     "SONICBOOM_CLO_FUSED_EPILOGUE: '%s' is not "
                     "auto/0/1; reading it as auto\n",
                     clo_env);
    }

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    const CostModel cost_model = cost_model_from_env();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    for (mlir::Operation &node : view.body())
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});

    struct Match {
      mlir::Operation *proj;
      mlir::Operation *norm;
      int64_t norm_slot;
      bool mmq;
      int64_t norm_dim;
      int64_t norm_ds;
      int64_t norm_layer;
      bool has_norm_layer;
    };
    llvm::SmallVector<Match> matches;
    // std::string, not StringRef: boomOpName returns by value.
    const std::string projName =
        boomOpName(planner::OpKind::QuantizedMatmulQ8);
    const std::string mmqProjName =
        boomOpName(planner::OpKind::QuantizedMatmul);
    const std::string normName = boomOpName(planner::OpKind::RmsNormQuantize);
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != normName ||
          node.getNumOperands() != 1 || node.getNumResults() != 1)
        continue;
      auto nattrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!nattrs || nodeAttrInt(nattrs, "verify"))
        continue; // verify form: the epilogue kernel is single-row decode only
      const auto norm_slot = nodeAttrInt(nattrs, "slot");
      if (!norm_slot) continue;
      // The norm's own layer: a down_proj fusion merges the *next* layer's
      // AttnNorm, whose weight sits in a different layer than the projection's.
      const auto norm_layer = nodeAttrInt(nattrs, "layer");
      // The batched MMQ decode form carries `batch == 1` plus the norm's
      // dimension and output block layout; the legacy GEMV form carries none.
      const auto norm_batch = nodeAttrInt(nattrs, "batch");
      bool mmq = false;
      int64_t norm_dim = 0, norm_ds = 0;
      if (norm_batch) {
        if (*norm_batch != 1) continue;
        const auto d = nodeAttrInt(nattrs, "dim");
        const auto ds = nodeAttrInt(nattrs, "ds");
        if (!d || *d <= 0 || (*d & 127) != 0) continue;
        if (!ds || (*ds != 0 && *ds != 1)) continue;
        norm_dim = *d;
        norm_ds = *ds;
        mmq = true;
      }
      auto it = producer.find(view.idOf(node.getOperand(0)));
      if (it == producer.end()) continue;
      mlir::Operation *m = it->second;
      if (m->getNumOperands() < 2 || m->getNumResults() != 1) continue;
      if (mmq) {
        if (m->getName().getStringRef() != mmqProjName) continue;
      } else {
        if (m->getName().getStringRef() != projName) continue;
      }
      auto mattrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!mattrs) continue;
      if (nodeAttrInt(mattrs, "verify")) continue;
      if (nodeAttrInt(mattrs, "s1_slot") || nodeAttrInt(mattrs, "s2_slot") ||
          nodeAttrInt(mattrs, "gather"))
        continue; // merged sibling or gathered head: not this mega-kernel
      if (mmq) {
        const auto mbatch = nodeAttrInt(mattrs, "batch");
        const auto mmq_rows = nodeAttrInt(mattrs, "mmq_rows");
        if (!mbatch || *mbatch != 1 || !mmq_rows || *mmq_rows <= 0) continue;
      } else if (nodeAttrInt(mattrs, "batch")) {
        continue;
      }
      const auto add_idx = nodeAttrInt(mattrs, "add_input");
      const auto slot = nodeAttrInt(mattrs, "slot");
      if (!add_idx || !slot) continue;
      if (*add_idx <= 0 || *add_idx >= int64_t(m->getNumOperands()))
        continue;
      const CostModelShape cost_shape = costModelShape(view, m, 1);
      if (!cost_model.should_fuse_epilogue(cost_shape)) continue;
      matches.push_back({m, &node, *norm_slot, mmq, norm_dim, norm_ds,
                         norm_layer ? *norm_layer : 0, norm_layer.has_value()});
    }

    for (const Match &mt : matches) {
      mlir::Operation *proj = mt.proj;
      mlir::Operation *norm = mt.norm;
      auto pattrs = proj->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      llvm::SmallVector<mlir::Attribute> attrs(pattrs.getValue().begin(),
                                               pattrs.getValue().end());
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region",
          builder.getStringAttr("proj_residual_norm_q8_1")));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "norm_slot",
          builder.getI64IntegerAttr(mt.norm_slot)));
      if (mt.has_norm_layer)
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "norm_layer",
            builder.getI64IntegerAttr(mt.norm_layer)));
      if (mt.mmq) {
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "norm_dim",
            builder.getI64IntegerAttr(mt.norm_dim)));
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "norm_ds",
            builder.getI64IntegerAttr(mt.norm_ds)));
      }
      auto name = norm->getAttrOfType<mlir::StringAttr>("node_name");

      // Result order is the norm's first (the quantized activation), the
      // projection's second (the f32 residual stream).
      const int64_t normId = GraphEditor::resultIds(*norm)[0];
      const int64_t projId = GraphEditor::resultIds(*proj)[0];
      llvm::SmallVector<int64_t> resultIds{normId, projId};
      llvm::SmallVector<mlir::Type> types{norm->getResult(0).getType(),
                                         proj->getResult(0).getType()};

      builder.setInsertionPoint(norm);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*norm),
          name ? name.getValue() : llvm::StringRef("proj_residual_norm"),
          builder.getArrayAttr(attrs), resultIds, proj->getOperands(), types,
          proj->getAttrOfType<mlir::StringAttr>("backend"));

      // Index-wise, not norm->replaceAllUsesWith(fused): the fused node has two
      // results and the norm's is only the first.
      norm->getResult(0).replaceAllUsesWith(fused->getResult(0));
      proj->getResult(0).replaceAllUsesWith(fused->getResult(1));
      view.noteValue(normId, fused->getResult(0));
      view.noteValue(projId, fused->getResult(1));
      norm->erase();
      proj->erase();
    }

    view.commitTable();
  }
};

// fuse_glue_regions_pass (Stage 5): a maximal glue region becomes one node the
// compiler lowers to a device kernel through MLIR (linalg/gpu -> NVVM -> PTX;
// see compiler/GlueCodegen.h).
//
// The earlier decode passes have already done the region formation the design
// calls for: the residual Add is folded into the gemv epilogue and rms_norm +
// q8_1 quantize are one node. So the region this pass recognizes is the decode
// `rms_norm_quantize` node itself (85 per Gemma decode step: the two norms of
// each of the 42 layers plus the final norm; 49 for Qwen2.5 0.5B). The node is rewritten in place as
// `boom.fused_region`, with the region's name in the `fused_region` attribute;
// node id, name, attributes, operands, results and backend all carry over, so
// the resulting plan differs only in the op kind (and in the kernel the CUDA
// backend dispatches).
//
// The switch is the GlueCodegen runtime feature: with it off the pass does not
// run, so the ablation arm plans exactly the hand-written kernel's graph.
// SONICBOOM_IR_PASS_DISABLE=FuseGlueRegionsPass does the same from the pass side.
class FuseGlueRegionsPass
    : public UnitPass<FuseGlueRegionsPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseGlueRegionsPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    llvm::SmallVector<mlir::Operation *> regions;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() !=
          boomOpName(planner::OpKind::RmsNormQuantize))
        continue;
      // The prefill (batched, mmq-layout) form is Stage 5b; this pass runs in
      // the decode pipeline, where the absence of `batch` is what selects the
      // q8_1 (32-element block) region shape.
      if (node.hasAttr("batch"))
        continue;
      regions.push_back(&node);
    }

    for (mlir::Operation *node : regions) {
      auto attrs =
          llvm::to_vector(node->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region",
          builder.getStringAttr("rms_norm_quantize_q8_1")));
      auto name = node->getAttrOfType<mlir::StringAttr>("node_name");

      builder.setInsertionPoint(node);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*node),
          name ? name.getValue() : llvm::StringRef("fused_region"),
          builder.getArrayAttr(attrs), GraphEditor::resultIds(*node),
          node->getOperands(), node->getResultTypes(),
          node->getAttrOfType<mlir::StringAttr>("backend"));

      node->replaceAllUsesWith(fused);
      view.noteReplaced(node, fused);
      node->erase();
    }

    // The region keeps its result tensor ids, so the table is unchanged; the
    // commit is still the one place the (unchanged) view is written back.
    view.commitTable();
  }
};

// FuseAddRmsNormMmqPass — the prefill glue region (Stage 5b): a residual add
// whose output a batched RmsNormMmq quantizer reads, and the quantizer itself,
// become one GPU-dialect region. `add -> rms_norm_quantize` is the prefill
// twin of the decode pair FuseGlueRegionsPass fuses; unlike that one, the sum
// cannot be dropped.
//
// The add's output has two readers — this norm and the next residual add — so
// the fused region keeps it: its second result is the residual sum, written by
// the same kernel that normalizes it. The norm's reader then sees the add's
// tensor id and the next add sees the same id; only the two nodes disappear.
// The kernel is emitted per [dim] row with a 256-thread block, phase A writing
// the sum and computing inv, phase B quantizing in the mmq geometry (see
// GlueCodegen.cpp). Runs after RmsNormMmqPass: that is what creates the
// batched quantizer this matches.
//
// The region is still a glue region in the codegen sense, so it is gated by the
// same `glue_codegen` feature and has its own entry in the pass-disable list.
class FuseAddRmsNormMmqPass
    : public UnitPass<FuseAddRmsNormMmqPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseAddRmsNormMmqPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    for (mlir::Operation &node : view.body())
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});

    struct Match {
      mlir::Operation *add;
      mlir::Operation *norm;
    };
    llvm::SmallVector<Match> matches;
    llvm::DenseSet<mlir::Operation *> usedAdds;
    const std::string normName = boomOpName(planner::OpKind::RmsNormQuantize);
    const std::string addName = boomOpName(planner::OpKind::Add);
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != normName || node.getNumOperands() != 1 ||
          node.getNumResults() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs || !nodeAttrInt(attrs, "batch"))
        continue; // the decode form is not this region
      const int64_t ds = nodeAttrInt(attrs, "ds").value_or(-1);
      if (ds != 0 && ds != 1)
        continue; // D4_Q8_1 (-1/2) is not in this region's quantize
      const int64_t dim = nodeAttrInt(attrs, "dim").value_or(0);
      if (dim <= 0 || dim % 128 != 0)
        continue; // the reference quantizer requires whole 128-element blocks
      auto it = producer.find(view.idOf(node.getOperand(0)));
      if (it == producer.end())
        continue;
      mlir::Operation *add = it->second;
      if (add->getName().getStringRef() != addName ||
          add->getNumOperands() != 2 || add->getNumResults() != 1)
        continue;
      if (!usedAdds.insert(add).second)
        continue;
      matches.push_back({add, &node});
    }

    for (const Match &m : matches) {
      mlir::Operation *add = m.add;
      mlir::Operation *norm = m.norm;
      auto attrs =
          llvm::to_vector(norm->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region",
          builder.getStringAttr("add_rms_norm_quantize_mmq_q8_1")));
      auto name = add->getAttrOfType<mlir::StringAttr>("node_name");

      // Result order is the norm's first, so the ordinary index-wise id mapping
      // below stays right for it, and the add's second.
      llvm::SmallVector<int64_t> resultIds{
          GraphEditor::resultIds(*norm)[0], GraphEditor::resultIds(*add)[0]};
      llvm::SmallVector<mlir::Type> types{norm->getResult(0).getType(),
                                         add->getResult(0).getType()};
      const int64_t addId = GraphEditor::resultIds(*add)[0];
      const int64_t normId = GraphEditor::resultIds(*norm)[0];

      builder.setInsertionPoint(add);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*add),
          name ? name.getValue() : llvm::StringRef("add_rms_norm_quantize"),
          builder.getArrayAttr(attrs), resultIds, add->getOperands(), types,
          add->getAttrOfType<mlir::StringAttr>("backend"));

      // Index-wise, not norm->replaceAllUsesWith(fused): the fused node has two
      // results and the norm's is only the first.
      norm->getResult(0).replaceAllUsesWith(fused->getResult(0));
      add->getResult(0).replaceAllUsesWith(fused->getResult(1));
      view.noteValue(normId, fused->getResult(0));
      view.noteValue(addId, fused->getResult(1));
      norm->erase();
      add->erase();
    }

    view.commitTable();
  }
};

// FuseRmsNormAddPass — the prefill glue region (Stage 5c): a batched RMS-norm
// whose only reader is a residual add, and that add, become one GPU-dialect
// region `rms_norm_add`. The kernel computes the row's inverse RMS with
// rms_heads_fused_kernel's reduction, then writes `residual + x * inv * w` —
// the pair's exact fp32 sequence.
//
// Unlike FuseAddRmsNormMmqPass the norm's result is private to the region (it
// has one reader, the add), so the region has one result, under the add's
// tensor id, and the norm's tensor leaves the table. The norm's attrs
// (batch/dim/layer/slot) are the region's: the kernel needs the row width and
// the weight; only the node id and name come from the add.
//
// Runs after FuseAddRmsNormMmqPass. That pass owns the `norm -> add ->
// norm+quantize` chain; by the time this one runs, the adds it did not take
// (the post-FF norm and the PLE post-norm) are the ones left with a
// single-reader norm in front of them.
//
// Gated by the `glue_codegen` feature like the other regions, with its own
// entry in the pass-disable list.
class FuseRmsNormAddPass
    : public UnitPass<FuseRmsNormAddPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseRmsNormAddPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    struct Match {
      mlir::Operation *norm;
      mlir::Operation *add;
    };
    llvm::SmallVector<Match> matches;
    llvm::DenseSet<mlir::Operation *> usedAdds;
    const std::string normName = boomOpName(planner::OpKind::RmsNorm);
    const std::string addName = boomOpName(planner::OpKind::Add);
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != normName || node.getNumOperands() != 1 ||
          node.getNumResults() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs || !nodeAttrInt(attrs, "batch"))
        continue; // the decode form is not this region
      if (nodeAttrInt(attrs, "dim").value_or(0) <= 0)
        continue;
      if (nodeAttrInt(attrs, "slot").value_or(0) <= 0)
        continue; // the generated kernel applies a norm weight (slot 0 = none)
      if (!node.getResult(0).hasOneUse())
        continue;
      mlir::Operation *add = node.getResult(0).use_begin()->getOwner();
      if (add->getName().getStringRef() != addName || add->getNumOperands() != 2 ||
          add->getNumResults() != 1)
        continue;
      if (!usedAdds.insert(add).second)
        continue; // both operands are single-reader norms; one region per add
      matches.push_back({&node, add});
    }

    for (const Match &m : matches) {
      // Re-read the operands here, not at match time: an earlier rewrite in
      // this same pass may have replaced the add this norm feeds into (x2 is
      // the post-FF region's result and later the PLE x3 add's residual), and
      // a Value captured before that rewrite would point at the erased op.
      mlir::Value x = m.norm->getOperand(0);
      // The other add operand is the residual stream; operand order is not
      // fixed by the emitter (the post-FF chain puts the norm first, the PLE
      // post-norm chain puts the residual first).
      mlir::Value residual = m.add->getOperand(0) == m.norm->getResult(0)
                                 ? m.add->getOperand(1)
                                 : m.add->getOperand(0);
      auto attrs = llvm::to_vector(
          m.norm->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region", builder.getStringAttr("rms_norm_add")));
      auto name = m.add->getAttrOfType<mlir::StringAttr>("node_name");
      const int64_t addId = GraphEditor::resultIds(*m.add)[0];
      const int64_t normId = GraphEditor::resultIds(*m.norm)[0];
      // Kernel ABI: (x, residual, w, y, dim, eps).
      llvm::SmallVector<mlir::Value> operands{x, residual};

      builder.setInsertionPoint(m.add);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*m.add),
          name ? name.getValue() : llvm::StringRef("rms_norm_add"),
          builder.getArrayAttr(attrs), GraphEditor::resultIds(*m.add), operands,
          m.add->getResultTypes(),
          m.add->getAttrOfType<mlir::StringAttr>("backend"));

      m.add->getResult(0).replaceAllUsesWith(fused->getResult(0));
      view.noteValue(addId, fused->getResult(0));
      // The norm's tensor is now unreferenced. Drop it before the table is
      // written back: an entry with no producer and no reader would otherwise
      // turn into a free block argument when the graph is read again.
      view.dropTensor(normId);
      // The add holds the norm result's only use, so it has to go first: an op
      // with a live use cannot be erased.
      m.add->erase();
      m.norm->erase();
    }

    view.commitTable();
  }
};

// FuseSliceScalePass — the PLE column extraction (Stage 5e). The per-layer
// embedding column is a strided Slice whose result is immediately scaled (the
// Gemma PLE scale) before the layer combine:
//
//   slice(stride>0) -> scale   =>   fused_region "slice_scale"
//
// The slice's result has no other reader, so the chain is one launch instead of
// two. The fused node keeps the scale's tensor ids (its result is the graph
// value) and the slice's offset/length/stride, and carries the scale factor as
// the `scale` attribute. The generated kernel is slice_strided_kernel's index
// arithmetic with scale_kernel's multiply folded in, so the output is
// byte-identical to the pair.
class FuseSliceScalePass
    : public UnitPass<FuseSliceScalePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSliceScalePass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    const std::string sliceName = boomOpName(planner::OpKind::Slice);
    const std::string scaleName = boomOpName(planner::OpKind::Scale);
    struct Match {
      mlir::Operation *slice;
      mlir::Operation *scale;
    };
    llvm::SmallVector<Match> matches;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != sliceName ||
          node.getNumOperands() != 1 || node.getNumResults() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs || nodeAttrInt(attrs, "stride").value_or(0) <= 0)
        continue; // the contiguous span form is not this region
      if (!node.getResult(0).hasOneUse())
        continue;
      mlir::Operation *scale = node.getResult(0).use_begin()->getOwner();
      if (scale->getName().getStringRef() != scaleName ||
          scale->getNumOperands() != 1 || scale->getNumResults() != 1)
        continue;
      matches.push_back({&node, scale});
    }

    for (const Match &m : matches) {
      // Re-read the operands now, not at match time (see FuseRmsNormAddPass).
      mlir::Value x = m.slice->getOperand(0);
      auto sliceAttrs =
          llvm::to_vector(m.slice->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      auto scaleAttrs = m.scale->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      auto scaleValue = scaleAttrs ? nodeAttrFloat(scaleAttrs, "scale")
                                   : std::nullopt;
      if (!scaleValue) continue; // no scale factor to fold in
      llvm::SmallVector<mlir::Attribute> attrs(sliceAttrs.begin(),
                                               sliceAttrs.end());
      // Keep the planner's exact f64 value (buildNode re-emits the typed attr).
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "scale", builder.getF64FloatAttr(*scaleValue)));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region", builder.getStringAttr("slice_scale")));
      auto name = m.scale->getAttrOfType<mlir::StringAttr>("node_name");
      const int64_t scaleId = GraphEditor::resultIds(*m.scale)[0];
      const int64_t sliceId = GraphEditor::resultIds(*m.slice)[0];

      builder.setInsertionPoint(m.scale);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*m.scale),
          name ? name.getValue() : llvm::StringRef("slice_scale"),
          builder.getArrayAttr(attrs), GraphEditor::resultIds(*m.scale), {x},
          m.scale->getResultTypes(),
          m.scale->getAttrOfType<mlir::StringAttr>("backend"));

      m.scale->getResult(0).replaceAllUsesWith(fused->getResult(0));
      view.noteValue(scaleId, fused->getResult(0));
      view.dropTensor(sliceId);
      m.scale->erase();
      m.slice->erase();
    }

    view.commitTable();
  }
};

// The gated activation (Stage 5f): an activation followed by the gate*up
// multiply is one region when the product feeds a dense projection. Both forms
// share the match and the rewrite; only the activation op and the region name
// differ.
//
//   gelu_fp16(gate) -> mul(_, up)   =>   fused_region "gelu_mul"
//   silu(gate)      -> mul(_, up)   =>   fused_region "silu_mul"
//
// The generated kernel is the two reference kernels' arithmetic in one launch,
// and the activation result has no other reader, so the intermediate tensor is
// dropped. The passes run after the mmq activation folds, which take the chains
// that feed a quantized matmul; what remains here feeds a dense projection.
namespace {

void fuseActivationMul(unit::Unit unit, planner::OpKind actKind,
                       llvm::StringRef region) {
  GraphEditor view(unit);
  mlir::OpBuilder builder(view.ctx());
  const mlir::Location loc = unit.loc();

  const std::string actName = boomOpName(actKind);
  const std::string mulName = boomOpName(planner::OpKind::Mul);
  struct Match {
    mlir::Operation *act;
    mlir::Operation *mul;
  };
  llvm::SmallVector<Match> matches;
  for (mlir::Operation &node : view.body()) {
    if (node.getName().getStringRef() != actName ||
        node.getNumOperands() != 1 || node.getNumResults() != 1)
      continue;
    if (!node.getResult(0).hasOneUse())
      continue;
    mlir::Operation *mul = node.getResult(0).use_begin()->getOwner();
    if (mul->getName().getStringRef() != mulName || mul->getNumOperands() != 2 ||
        mul->getNumResults() != 1)
      continue;
    matches.push_back({&node, mul});
  }

  for (const Match &m : matches) {
    // Re-read the operands now, not at match time (see FuseRmsNormAddPass).
    mlir::Value gate = m.act->getOperand(0);
    mlir::Value up = m.mul->getOperand(0) == m.act->getResult(0)
                         ? m.mul->getOperand(1)
                         : m.mul->getOperand(0);
    auto attrs =
        llvm::to_vector(m.mul->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
    attrs.push_back(boom::NodeAttr::get(
        view.ctx(), "fused_region", builder.getStringAttr(region)));
    auto name = m.mul->getAttrOfType<mlir::StringAttr>("node_name");
    const int64_t mulId = GraphEditor::resultIds(*m.mul)[0];
    const int64_t actId = GraphEditor::resultIds(*m.act)[0];

    builder.setInsertionPoint(m.mul);
    mlir::Operation *fused = buildNode(
        builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
        GraphEditor::nodeId(*m.mul),
        name ? name.getValue() : region,
        builder.getArrayAttr(attrs), GraphEditor::resultIds(*m.mul),
        {gate, up}, m.mul->getResultTypes(),
        m.mul->getAttrOfType<mlir::StringAttr>("backend"));

    m.mul->getResult(0).replaceAllUsesWith(fused->getResult(0));
    view.noteValue(mulId, fused->getResult(0));
    view.dropTensor(actId);
    m.mul->erase();
    m.act->erase();
  }

  view.commitTable();
}

}  // namespace

// FuseGeluMulPass — the GELU form (Gemma's FFN and PLE gate).
class FuseGeluMulPass
    : public UnitPass<FuseGeluMulPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseGeluMulPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    fuseActivationMul(unit, planner::OpKind::GeluFp16, "gelu_mul");
  }
};

// FuseSiluMulPass — the SwiGLU form. Same chain and same rewrite as the GELU
// pass; it is separate because its numerics profile decides whether it runs
// (the caller adds the pass only under the standard profile, whose acceptance
// gate covers the generated exp, where the strict profile's plan goldens are
// the historical contract). What it takes here is the Qwen2-class FFN whose
// down projection has no mmq activation layout (Q6_K): SiluMulMmqPass has
// already folded every chain that feeds an mmq matmul.
class FuseSiluMulPass
    : public UnitPass<FuseSiluMulPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiluMulPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    fuseActivationMul(unit, planner::OpKind::Silu, "silu_mul");
  }
};

// FuseHeadsNormRopeCastPass — the attention-prep glue region (Stage 5d). The
// per-head RMS-norm that starts each of Q/K/V, the NeoX RoPE on Q/K, and the
// fp16 rounding on K/V are one region per chain:
//
//   rope=1, cast=0   Q: rms_norm_heads -> rope
//   rope=1, cast=1   K: rms_norm_heads -> rope -> cast_fp16
//   rope=0, cast=1   V: rms_norm_heads -> cast_fp16
//
// The norm's attribute record carries layer/slot (and `batch` in prefill), the
// rope contributes its position operand, and the chain's last node names the
// region and keeps its tensor ids. The intermediate tensors have no other
// reader and are dropped with their producers. One generated kernel replaces
// the chain's 2-3 launches, so a layer's attention prep is 3 launches instead
// of 7 in decode.
//
// The KV-cache append stays inside OpKind::Attention: the cache buffers are
// backend resources, not graph tensors, so no graph region can reach them
// (recorded as a Stage 5d blocker in the run report).
//
// Runs last in both pipelines. The earlier folds take norms that feed a
// quantizer or a matmul; the attention-prep norms feed rope/cast, which none of
// them match, so the ordering is by construction and not by luck.
class FuseHeadsNormRopeCastPass
    : public UnitPass<FuseHeadsNormRopeCastPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseHeadsNormRopeCastPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    struct Match {
      mlir::Operation *norm;
      mlir::Operation *rope; // null for the V chain
      mlir::Operation *cast; // null for the Q chain
    };
    llvm::SmallVector<Match> matches;
    const std::string normName = boomOpName(planner::OpKind::RmsNormHeads);
    const std::string ropeName = boomOpName(planner::OpKind::Rope);
    const std::string castName = boomOpName(planner::OpKind::CastFp16);
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != normName ||
          node.getNumOperands() != 1 || node.getNumResults() != 1 ||
          !node.getResult(0).hasOneUse())
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs)
        continue;
      // A segment-width norm (the per-layer projection norm) is not a head
      // norm: the region's geometry is one block per head, dim = head_dim.
      if (nodeAttrInt(attrs, "dim").value_or(0) > 0)
        continue;
      if (!nodeAttrInt(attrs, "layer").has_value())
        continue;

      mlir::Operation *use = node.getResult(0).use_begin()->getOwner();
      mlir::Operation *rope = nullptr, *cast = nullptr;
      if (use->getName().getStringRef() == ropeName) {
        // The rope reads the norm and the position: (x, pos).
        if (use->getNumOperands() != 2 || use->getNumResults() != 1 ||
            use->getOperand(0) != node.getResult(0))
          continue;
        rope = use;
        if (!rope->getResult(0).hasOneUse())
          continue;
        mlir::Operation *ruse = rope->getResult(0).use_begin()->getOwner();
        if (ruse->getName().getStringRef() == castName &&
            ruse->getNumOperands() == 1 && ruse->getNumResults() == 1 &&
            ruse->getOperand(0) == rope->getResult(0))
          cast = ruse;
      } else if (use->getName().getStringRef() == castName) {
        if (use->getNumOperands() != 1 || use->getNumResults() != 1 ||
            use->getOperand(0) != node.getResult(0))
          continue;
        cast = use;
      } else {
        continue;
      }
      mlir::Operation *last = cast ? cast : rope;
      if (!last)
        continue;
      matches.push_back({&node, rope, cast});
    }

    for (const Match &m : matches) {
      mlir::Operation *last = m.cast ? m.cast : m.rope;
      if (!last)
        continue;
      auto attrs = llvm::to_vector(
          m.norm->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "rope",
          builder.getI32IntegerAttr(m.rope ? 1 : 0)));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "cast",
          builder.getI32IntegerAttr(m.cast ? 1 : 0)));
      // A rope that rotates only part of each head carries `rot_dims`; the
      // fused node keeps it so the backend can run the reference chain (the
      // generated kernel rotates whole heads).
      if (m.rope)
        if (auto rd = nodeAttrInt(
                m.rope->getAttrOfType<mlir::ArrayAttr>("node_attrs"), "rot_dims"))
          attrs.push_back(boom::NodeAttr::get(
              view.ctx(), "rot_dims", builder.getI32IntegerAttr(int32_t(*rd))));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region",
          builder.getStringAttr("heads_norm_rope_cast")));
      auto name = last->getAttrOfType<mlir::StringAttr>("node_name");
      const int64_t lastId = GraphEditor::resultIds(*last)[0];
      const int64_t normId = GraphEditor::resultIds(*m.norm)[0];
      // Kernel ABI: (x, w, has_w, y, pos, head_dim, eps, freq_scale, log_base,
      // ff, heads_per_pos, do_rope, do_cast). `x` is the norm's input; `pos`
      // is the rope's position operand (the position is a backend buffer; the
      // operand keeps the graph dependency).
      llvm::SmallVector<mlir::Value> operands{m.norm->getOperand(0)};
      if (m.rope) operands.push_back(m.rope->getOperand(1));

      builder.setInsertionPoint(last);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*last),
          name ? name.getValue() : llvm::StringRef("heads_norm_rope_cast"),
          builder.getArrayAttr(attrs), GraphEditor::resultIds(*last), operands,
          last->getResultTypes(),
          last->getAttrOfType<mlir::StringAttr>("backend"));

      last->getResult(0).replaceAllUsesWith(fused->getResult(0));
      view.noteValue(lastId, fused->getResult(0));
      view.dropTensor(normId);
      // The rope's tensor is an intermediate only when a cast follows it; when
      // the rope is the chain's last node its id is the region's result id.
      if (m.rope && m.cast)
        view.dropTensor(GraphEditor::resultIds(*m.rope)[0]);
      // The chain is linear, so erase from the last node back.
      last->erase();
      if (m.rope && m.cast) m.rope->erase();
      m.norm->erase();
    }

    view.commitTable();
  }
};

// FuseKvAppendIntoPrepPass — the KV-cache append into the attention-prep region
// (Stage 6d). The cache used to be a backend resource no graph region could
// reach, which is why the append stayed inside OpKind::Attention through Stage
// 5d; Stage 6a made it a graph resource (the `!boom.kv` handle), so the K and V
// prep regions can carry the handle and the append becomes a store the
// generated kernel performs on values it already has in registers.
//
//   K prep (heads_norm_rope_cast, rope=1, cast=1): kv_store = 1
//   V prep (heads_norm_rope_cast, rope=0, cast=1): kv_store = 2
//
// Both region nodes take the position and then the layer's handle as their last
// two operands (the V chain has no rope to carry the position), and the
// attention node is marked `kv_appended` so the backend skips its two
// kv_append launches. The cache content is unchanged: the stored values are the
// fp16-rounded values the region already writes to its output, which is what
// Attention appended before.
//
// Decode only: the prefill graph appends a whole segment with
// kv_append_batched, and has no OpKind::Attention node to match.
class FuseKvAppendIntoPrepPass
    : public UnitPass<FuseKvAppendIntoPrepPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseKvAppendIntoPrepPass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step, so `from` always
    // finds the op; the check states that invariant.
    if (!unit) {
      signalPassFailure();
      return;
    }
    mlir::OpBuilder builder(unit.context());
    const std::string attnName = boomOpName(planner::OpKind::Attention);

    // The region `op` is a heads_norm_rope_cast chain with `rope` and a cast:
    // the K chain (rope=1) and the V chain (rope=0) are the two that append.
    auto is_prep = [](mlir::Operation *op, int64_t rope) {
      if (op == nullptr ||
          op->getName().getStringRef() != "boom.fused_region")
        return false;
      auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs) return false;
      auto region = nodeAttrString(attrs, "fused_region");
      return region && *region == "heads_norm_rope_cast" &&
             nodeAttrInt(attrs, "rope").value_or(0) == rope &&
             nodeAttrInt(attrs, "cast").value_or(0) == 1;
    };
    auto add_int_attr = [&](mlir::Operation *op, llvm::StringRef name,
                            int32_t value) {
      auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      llvm::SmallVector<mlir::Attribute> entries(attrs.getValue());
      entries.push_back(boom::NodeAttr::get(unit.context(), name,
                                            builder.getI32IntegerAttr(value)));
      op->setAttr("node_attrs", builder.getArrayAttr(entries));
    };

    for (mlir::Operation &node : unit.body()) {
      if (node.getName().getStringRef() != attnName) continue;
      // {q, kc, vc, pos, handle}: only a KV layer has K/V to append. A shared
      // layer reads its donor's cache and has nothing to write.
      if (node.getNumOperands() < 5) continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs || nodeAttrInt(attrs, "kv_appended").value_or(0) != 0)
        continue;
      mlir::Value handle = node.getOperand(node.getNumOperands() - 1);
      auto kv = llvm::dyn_cast<boom::KvType>(handle.getType());
      if (!kv) continue;
      mlir::Operation *k = node.getOperand(1).getDefiningOp();
      mlir::Operation *v = node.getOperand(2).getDefiningOp();
      if (!is_prep(k, 1) || !is_prep(v, 0)) continue;
      // The handle must be the layer the prep regions write (the verifier
      // states the same rule for the attention node).
      auto kattrs = k->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (nodeAttrInt(kattrs, "layer").value_or(-1) != (int64_t)kv.getLayer() ||
          nodeAttrInt(v->getAttrOfType<mlir::ArrayAttr>("node_attrs"), "layer")
                  .value_or(-1) != (int64_t)kv.getLayer())
        continue;

      mlir::Value pos = node.getOperand(3);
      // The K chain is {x, pos}; the V chain is {x}. Both take the handle last.
      llvm::SmallVector<mlir::Value> kop{k->getOperand(0), k->getOperand(1),
                                         handle};
      llvm::SmallVector<mlir::Value> vop{v->getOperand(0), pos, handle};
      k->setOperands(kop);
      v->setOperands(vop);
      add_int_attr(k, "kv_store", 1);
      add_int_attr(v, "kv_store", 2);
      add_int_attr(&node, "kv_appended", 1);
    }
  }
};

// DeadNodeEliminationPass — remove what nothing reads (the forward phase).
//
// A graph the tracer emitted can hold a node whose result no node reads and
// which is not a graph output: a branch the traced function computed and did
// not use, or the operand side of a fold that was not applied. The node
// executes a kernel and its result takes a buffer slot, so it is both time and
// memory the graph does not need.
//
// This is PruneByDemandPass's second loop without a demand analysis: reverse
// order, so a dead chain is removed from its end inward, dropping an
// effect-free or read-only node (unit::removableWhenUnread) with no users whose
// results are none of them graph outputs. Nothing is bypassed and no shape is
// narrowed — that inference needs the consumer the demand analysis is built
// from, and the forward phase has no consumer.
class DeadNodeEliminationPass
    : public UnitPass<DeadNodeEliminationPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DeadNodeEliminationPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);

    llvm::SmallVector<mlir::Operation *> nodes;
    for (mlir::Operation &node : view.body())
      nodes.push_back(&node);
    const llvm::ArrayRef<int64_t> outputs = unit.outputs();
    for (mlir::Operation *node : llvm::reverse(nodes)) {
      if (!unit::removableWhenUnread(node) || !node->use_empty())
        continue;
      if (node->getNumResults() == 0)
        continue;
      bool isOutput = false;
      for (mlir::Value result : node->getResults())
        if (llvm::is_contained(outputs, view.idOf(result)))
          isOutput = true;
      if (isOutput)
        continue;
      llvm::SmallVector<int64_t> ids(GraphEditor::resultIds(*node));
      node->erase();
      for (int64_t id : ids)
        view.dropTensor(id);
    }
    view.commitTable();
  }
};

//--- semantic-neutral device glue fusion (Round 32 Part 1b) -----------------

namespace device_glue_pass_detail {

using namespace sonicboom::planner::device_glue;

bool hasNodeAttr(mlir::ArrayAttr attrs, llvm::StringRef name) {
  if (!attrs) return false;
  for (mlir::Attribute entry : attrs) {
    auto attr = llvm::dyn_cast<boom::NodeAttr>(entry);
    if (attr && attr.getName() == name) return true;
  }
  return false;
}

std::optional<llvm::SmallVector<int64_t, 4>> staticShape(mlir::Value v) {
  auto type = llvm::dyn_cast<boom::TensorType>(v.getType());
  if (!type) return std::nullopt;
  if (type.getShape().size() > static_cast<std::size_t>(kMaxRank))
    return std::nullopt;
  for (int64_t d : type.getShape())
    if (d <= 0) return std::nullopt;
  return llvm::SmallVector<int64_t, 4>(type.getShape().begin(),
                                       type.getShape().end());
}

bool isF32Static(mlir::Value v) {
  auto type = llvm::dyn_cast<boom::TensorType>(v.getType());
  if (!type || type.getDtype() != llvm::StringRef("float32")) return false;
  return staticShape(v).has_value();
}

std::optional<llvm::SmallVector<int64_t, 4>>
broadcastShape(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b) {
  if (a.size() > static_cast<std::size_t>(kMaxRank) ||
      b.size() > static_cast<std::size_t>(kMaxRank))
    return std::nullopt;
  const std::size_t rank = std::max(a.size(), b.size());
  llvm::SmallVector<int64_t, 4> out(rank, 1);
  for (std::size_t i = 0; i < rank; ++i) {
    const int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    const int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    if (da <= 0 || db <= 0) return std::nullopt;
    if (da == db)
      out[i] = da;
    else if (da == 1)
      out[i] = db;
    else if (db == 1)
      out[i] = da;
    else
      return std::nullopt;
  }
  return out;
}

bool broadcastsTo(llvm::ArrayRef<int64_t> src, llvm::ArrayRef<int64_t> out) {
  if (src.size() > out.size()) return false;
  const std::size_t lead = out.size() - src.size();
  for (std::size_t i = 0; i < src.size(); ++i)
    if (src[i] != 1 && src[i] != out[lead + i]) return false;
  return true;
}

bool geluTanhApprox(mlir::Operation *op) {
  auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return false;
  for (mlir::Attribute entry : attrs) {
    auto attr = llvm::dyn_cast<boom::NodeAttr>(entry);
    if (!attr || attr.getName() != "approximate") continue;
    if (auto s = llvm::dyn_cast<mlir::StringAttr>(attr.getValue()))
      return s.getValue() == "tanh";
    if (auto b = llvm::dyn_cast<mlir::BoolAttr>(attr.getValue()))
      return b.getValue();
    return false;
  }
  return false;
}

struct EwInfo {
  int32_t opcode = 0;
  bool binary = false;
};

std::optional<EwInfo> classifyElementwise(mlir::Operation *op) {
  if (!op || op->getNumResults() != 1) return std::nullopt;
  const llvm::StringRef name = op->getName().getStringRef();
  EwInfo info;
  if (name == "boom.add") {
    info = {kOpAdd, true};
  } else if (name == "boom.mul") {
    info = {kOpMul, true};
  } else if (name == "boom.sub") {
    info = {kOpSub, true};
  } else if (name == "boom.div") {
    info = {kOpDiv, true};
  } else if (name == "boom.relu") {
    info = {kOpRelu, false};
  } else if (name == "boom.sin") {
    info = {static_cast<int32_t>(Opcode::Sin), false};
  } else if (name == "boom.cos") {
    info = {static_cast<int32_t>(Opcode::Cos), false};
  } else if (name == "boom.tanh") {
    info = {static_cast<int32_t>(Opcode::Tanh), false};
  } else if (name == "boom.exp") {
    info = {static_cast<int32_t>(Opcode::Exp), false};
  } else if (name == "boom.sqrt") {
    info = {static_cast<int32_t>(Opcode::Sqrt), false};
  } else if (name == "boom.mish") {
    info = {static_cast<int32_t>(Opcode::Mish), false};
  } else if (name == "boom.gelu") {
    info = {static_cast<int32_t>(geluTanhApprox(op) ? Opcode::GeluTanh
                                                   : Opcode::GeluExact),
            false};
  } else if (name == "boom.sigmoid") {
    info = {static_cast<int32_t>(Opcode::Sigmoid), false};
  } else if (name == "boom.silu") {
    info = {static_cast<int32_t>(Opcode::Silu), false};
  } else if (name == "boom.elu") {
    info = {static_cast<int32_t>(Opcode::Elu), false};
  } else {
    return std::nullopt;
  }

  auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return std::nullopt;
  if (hasNodeAttr(attrs, "batch") || hasNodeAttr(attrs, "fused_region") ||
      hasNodeAttr(attrs, "chain"))
    return std::nullopt;
  if (op->hasAttr("batch")) return std::nullopt;

  if (info.binary) {
    if (op->getNumOperands() != 2) return std::nullopt;
    auto a = staticShape(op->getOperand(0));
    auto b = staticShape(op->getOperand(1));
    auto r = staticShape(op->getResult(0));
    if (!a || !b || !r) return std::nullopt;
    if (!isF32Static(op->getOperand(0)) || !isF32Static(op->getOperand(1)) ||
        !isF32Static(op->getResult(0)))
      return std::nullopt;
    auto out = broadcastShape(*a, *b);
    if (!out || llvm::ArrayRef<int64_t>(*out) != llvm::ArrayRef<int64_t>(*r))
      return std::nullopt;
  } else {
    if (op->getNumOperands() != 1) return std::nullopt;
    auto a = staticShape(op->getOperand(0));
    auto r = staticShape(op->getResult(0));
    if (!a || !r) return std::nullopt;
    if (!isF32Static(op->getOperand(0)) || !isF32Static(op->getResult(0)))
      return std::nullopt;
    if (llvm::ArrayRef<int64_t>(*a) != llvm::ArrayRef<int64_t>(*r))
      return std::nullopt;
  }
  return info;
}

bool dominatesAt(mlir::Value v, mlir::Operation *before, mlir::Block &body) {
  mlir::Operation *def = v.getDefiningOp();
  if (!def) return true; // a block argument dominates everything in the body
  if (def->getBlock() != &body) return false;
  for (mlir::Operation &op : body) {
    if (&op == def) return true;
    if (&op == before) return false;
  }
  return false;
}

// Whether `a` appears before `b` in `body` (a and b distinct).
bool opBefore(mlir::Operation *a, mlir::Operation *b, mlir::Block &body) {
  bool seen = false;
  for (mlir::Operation &op : body) {
    if (&op == a) seen = true;
    else if (&op == b) return seen;
  }
  return false;
}

// A node the glue rewrites leave alone: protected (feed a softmax), already a
// fused region or chain, or an mmq-packed activation.
bool glueRejected(mlir::Operation *op, mlir::ArrayAttr attrs,
                  const llvm::DenseSet<mlir::Operation *> &protectedNodes) {
  if (protectedNodes.contains(op)) return true;
  if (!attrs) return true;
  return hasNodeAttr(attrs, "batch") || hasNodeAttr(attrs, "fused_region") ||
         hasNodeAttr(attrs, "chain") || op->hasAttr("batch");
}

llvm::SmallVector<mlir::Attribute>
copyAttrsMinus(mlir::ArrayAttr attrs, llvm::ArrayRef<llvm::StringRef> drop) {
  llvm::SmallVector<mlir::Attribute> out;
  if (!attrs) return out;
  for (mlir::Attribute entry : attrs) {
    auto attr = llvm::dyn_cast<boom::NodeAttr>(entry);
    if (!attr) continue;
    bool skip = false;
    for (llvm::StringRef name : drop)
      if (attr.getName() == name) skip = true;
    if (!skip) out.push_back(entry);
  }
  return out;
}

} // namespace device_glue_pass_detail

// FuseDeviceGluePass (Round 32 Part 1b): semantic-neutral glue fusion for a
// traced device graph (Training / Forward phases).
//
// Two rewrites, both preserving every operand's value in the reference op
// order (the kernels use explicit non-contracting f32 operations, and the CPU
// executor evaluates the same sequence):
//
//   add -> rms_norm    -> fused_region "add_rms_norm"   operands (a, b, w)
//   add -> layer_norm  -> fused_region "add_layer_norm" operands (a, b[, w[, bias]])
//   elementwise chain  -> fused_region "elementwise_chain"
//                         operands = broadcast leaves, attr `chain` = flattened
//                         (opcode, lhs_ref, rhs_ref) triplets
//
// The sum of the add feeding a norm is kept as the region's second result when
// the add is a graph output or has another reader; otherwise only the norm's
// result remains and the add's tensor leaves the table.
//
// Nodes that feed a softmax (directly or through an elementwise chain) are
// protected: the Forward mode's flash-attention span matcher expects the
// exact mul -> add -> softmax sequence. A node carrying `batch` (an mmq-packed
// activation) is left alone. The pass runs only when the caller enables it
// (the opt-in tf32/standard profiles); the strict profile keeps its reference
// node set.
class FuseDeviceGluePass : public UnitPass<FuseDeviceGluePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseDeviceGluePass)

  void runOnOperation() override {
    using namespace device_glue_pass_detail;

    const unit::Unit unit = unit::Unit::from(getOperation());
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();
    mlir::Block &body = view.body();

    // The elementwise ancestors of a softmax (the flash-attention span).
    llvm::DenseSet<mlir::Operation *> protectedNodes;
    const std::string softmaxName = boomOpName(planner::OpKind::Softmax);
    llvm::SmallVector<mlir::Operation *> worklist;
    for (mlir::Operation &node : body) {
      if (node.getName().getStringRef() != softmaxName) continue;
      for (mlir::Value operand : node.getOperands())
        if (mlir::Operation *def = operand.getDefiningOp())
          worklist.push_back(def);
    }
    while (!worklist.empty()) {
      mlir::Operation *op = worklist.pop_back_val();
      if (!protectedNodes.insert(op).second) continue;
      if (!classifyElementwise(op)) continue;
      for (mlir::Value operand : op->getOperands())
        if (mlir::Operation *def = operand.getDefiningOp())
          worklist.push_back(def);
    }

    // --- add -> norm ---------------------------------------------------------
    const std::string addName = boomOpName(planner::OpKind::Add);
    const std::string rmsName = boomOpName(planner::OpKind::RmsNorm);
    const std::string lnName = boomOpName(planner::OpKind::LayerNorm);

    // --- MOSS-Image DiT Forward regions (Round 33 Part 3b-2) ---------------
    //
    // Three traceable glue chains, matched before add -> norm so the three-op
    // gated-add + norm + modulate chain wins over both its halves:
    //
    //   Add(Mul(RmsNorm(Add(x, Mul(proj, gate))), scale), shift)
    //       -> fused_region "gated_add_rms_modulate"
    //          operands (x, proj, gate, w, scale, shift)
    //          results (updated x, modulated y)
    //   Add(Mul(RmsNorm(x, w), scale), shift)
    //       -> fused_region "rms_modulate" operands (x, w, scale, shift)
    //          (the norm may read fewer rows than x holds: the final head
    //          normalizes the hw video rows of the [tokens, dim] stream)
    //   Rope_3(RmsNormHeads(x, w), rcos, rsin)
    //       -> fused_region "rms_rope" operands (x, w, rcos, rsin)
    //
    // Every fused result keeps the value expression and order of the
    // reference kernels; a result id that survives keeps its table entry, the
    // erased intermediates leave the table.
    const std::string mulName = boomOpName(planner::OpKind::Mul);
    const std::string rmsHeadsName =
        boomOpName(planner::OpKind::RmsNormHeads);
    const std::string ropeName = boomOpName(planner::OpKind::Rope);
    auto sameShape = [](const llvm::SmallVectorImpl<int64_t> &a,
                        const llvm::SmallVectorImpl<int64_t> &b) {
      return llvm::ArrayRef<int64_t>(a) == llvm::ArrayRef<int64_t>(b);
    };

    // (2) gated_add + rms_norm + modulate.
    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *outer = &node;
        if (outer->getName().getStringRef() != addName ||
            outer->getNumOperands() != 2 || outer->getNumResults() != 1)
          continue;
        auto outerAttrs = outer->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(outer, outerAttrs, protectedNodes)) continue;

        mlir::Operation *mul = outer->getOperand(0).getDefiningOp();
        if (!mul || mul->getBlock() != &body ||
            mul->getName().getStringRef() != mulName ||
            mul->getNumOperands() != 2 || mul->getNumResults() != 1)
          continue;
        auto mulAttrs = mul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(mul, mulAttrs, protectedNodes)) continue;

        mlir::Operation *norm = mul->getOperand(0).getDefiningOp();
        mlir::Value scale = mul->getOperand(1);
        if (!norm || norm->getName().getStringRef() != rmsName) {
          norm = mul->getOperand(1).getDefiningOp();
          scale = mul->getOperand(0);
        }
        if (!norm || norm->getBlock() != &body ||
            norm->getName().getStringRef() != rmsName ||
            norm->getNumOperands() != 2 || norm->getNumResults() != 1)
          continue;
        auto normAttrs = norm->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(norm, normAttrs, protectedNodes)) continue;
        if (!nodeAttrFloat(normAttrs, "eps")) continue;

        mlir::Operation *xmid = norm->getOperand(0).getDefiningOp();
        if (!xmid || xmid->getBlock() != &body ||
            xmid->getName().getStringRef() != addName ||
            xmid->getNumOperands() != 2 || xmid->getNumResults() != 1)
          continue;
        auto xmidAttrs = xmid->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(xmid, xmidAttrs, protectedNodes)) continue;

        mlir::Operation *gmul = xmid->getOperand(1).getDefiningOp();
        if (!gmul || gmul->getBlock() != &body ||
            gmul->getName().getStringRef() != mulName ||
            gmul->getNumOperands() != 2 || gmul->getNumResults() != 1)
          continue;
        auto gmulAttrs = gmul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(gmul, gmulAttrs, protectedNodes)) continue;

        mlir::Value a = xmid->getOperand(0);
        mlir::Value proj = gmul->getOperand(0);
        mlir::Value gate = gmul->getOperand(1);
        mlir::Value shift = outer->getOperand(1);
        mlir::Value w = norm->getOperand(1);

        auto sOut = staticShape(outer->getResult(0));
        auto sNorm = staticShape(norm->getResult(0));
        auto sMul = staticShape(mul->getResult(0));
        auto sXmid = staticShape(xmid->getResult(0));
        auto sGmul = staticShape(gmul->getResult(0));
        auto sA = staticShape(a);
        auto sProj = staticShape(proj);
        auto sGate = staticShape(gate);
        auto sW = staticShape(w);
        auto sScale = staticShape(scale);
        auto sShift = staticShape(shift);
        if (!sOut || !sNorm || !sMul || !sXmid || !sGmul || !sA || !sProj ||
            !sGate || !sW || !sScale || !sShift)
          continue;
        if (sOut->empty()) continue;
        if (!isF32Static(a) || !isF32Static(proj) || !isF32Static(gate) ||
            !isF32Static(w) || !isF32Static(scale) ||
            !isF32Static(shift) || !isF32Static(norm->getResult(0)) ||
            !isF32Static(mul->getResult(0)) ||
            !isF32Static(xmid->getResult(0)) ||
            !isF32Static(gmul->getResult(0)) ||
            !isF32Static(outer->getResult(0)))
          continue;
        if (!sameShape(*sNorm, *sOut) || !sameShape(*sMul, *sOut) ||
            !sameShape(*sXmid, *sOut) || !sameShape(*sA, *sOut) ||
            !sameShape(*sGmul, *sOut) || !sameShape(*sProj, *sOut))
          continue;
        const int64_t dim = sOut->back();
        if (sW->size() != 1 || (*sW)[0] != dim) continue;
        if (!broadcastsTo(*sGate, *sOut) || !broadcastsTo(*sScale, *sOut) ||
            !broadcastsTo(*sShift, *sOut))
          continue;

        if (!norm->getResult(0).hasOneUse() ||
            !mul->getResult(0).hasOneUse() ||
            !gmul->getResult(0).hasOneUse())
          continue;
        const int64_t normId = GraphEditor::resultIds(*norm)[0];
        const int64_t mulId = GraphEditor::resultIds(*mul)[0];
        const int64_t gmulId = GraphEditor::resultIds(*gmul)[0];
        const int64_t xmidId = GraphEditor::resultIds(*xmid)[0];
        const int64_t yId = GraphEditor::resultIds(*outer)[0];
        if (llvm::is_contained(unit.outputs(), normId) ||
            llvm::is_contained(unit.outputs(), mulId) ||
            llvm::is_contained(unit.outputs(), gmulId))
          continue;

        bool domOk = dominatesAt(a, outer, body) &&
                     dominatesAt(proj, outer, body) &&
                     dominatesAt(gate, outer, body) &&
                     dominatesAt(w, outer, body) &&
                     dominatesAt(scale, outer, body) &&
                     dominatesAt(shift, outer, body);
        if (!domOk) continue;
        // x_mid's other readers must come after the region the fused node is
        // inserted at; norm is the only in-chain reader and is erased.
        for (mlir::OpOperand &use : xmid->getResult(0).getUses()) {
          if (use.getOwner() == norm) continue;
          if (use.getOwner() == outer || use.getOwner() == mul ||
              use.getOwner() == gmul ||
              !opBefore(outer, use.getOwner(), body)) {
            domOk = false;
            break;
          }
        }
        if (!domOk) continue;

        llvm::SmallVector<mlir::Attribute> attrs = copyAttrsMinus(
            normAttrs,
            {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region",
            builder.getStringAttr(kGatedAddRmsModulate)));
        auto name = outer->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = outer->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend) backend = norm->getAttrOfType<mlir::StringAttr>("backend");

        llvm::SmallVector<mlir::Value, 6> fusedOperands{a,    proj, gate,
                                                        w,    scale, shift};
        llvm::SmallVector<int64_t, 2> resultIds{xmidId, yId};
        llvm::SmallVector<mlir::Type, 2> resultTypes{
            xmid->getResult(0).getType(), outer->getResult(0).getType()};

        builder.setInsertionPoint(outer);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*outer),
            name ? name.getValue() : llvm::StringRef(kGatedAddRmsModulate),
            builder.getArrayAttr(attrs), resultIds, fusedOperands, resultTypes,
            backend);

        xmid->getResult(0).replaceAllUsesWith(fused->getResult(0));
        outer->getResult(0).replaceAllUsesWith(fused->getResult(1));
        view.noteValue(xmidId, fused->getResult(0));
        view.noteValue(yId, fused->getResult(1));
        outer->erase();
        mul->erase();
        norm->erase();
        xmid->erase();
        gmul->erase();
        view.dropTensor(normId);
        view.dropTensor(mulId);
        view.dropTensor(gmulId);
        changed = true;
        break;
      }
    }

    // (1) rms_norm + modulate.
    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *outer = &node;
        if (outer->getName().getStringRef() != addName ||
            outer->getNumOperands() != 2 || outer->getNumResults() != 1)
          continue;
        auto outerAttrs = outer->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(outer, outerAttrs, protectedNodes)) continue;

        mlir::Operation *mul = outer->getOperand(0).getDefiningOp();
        if (!mul || mul->getBlock() != &body ||
            mul->getName().getStringRef() != mulName ||
            mul->getNumOperands() != 2 || mul->getNumResults() != 1)
          continue;
        auto mulAttrs = mul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(mul, mulAttrs, protectedNodes)) continue;

        mlir::Operation *norm = mul->getOperand(0).getDefiningOp();
        mlir::Value scale = mul->getOperand(1);
        if (!norm || norm->getName().getStringRef() != rmsName) {
          norm = mul->getOperand(1).getDefiningOp();
          scale = mul->getOperand(0);
        }
        if (!norm || norm->getBlock() != &body ||
            norm->getName().getStringRef() != rmsName ||
            norm->getNumOperands() != 2 || norm->getNumResults() != 1)
          continue;
        auto normAttrs = norm->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(norm, normAttrs, protectedNodes)) continue;
        if (!nodeAttrFloat(normAttrs, "eps")) continue;

        mlir::Value x = norm->getOperand(0);
        mlir::Value w = norm->getOperand(1);
        mlir::Value shift = outer->getOperand(1);

        auto sOut = staticShape(outer->getResult(0));
        auto sNorm = staticShape(norm->getResult(0));
        auto sMul = staticShape(mul->getResult(0));
        auto sX = staticShape(x);
        auto sW = staticShape(w);
        auto sScale = staticShape(scale);
        auto sShift = staticShape(shift);
        if (!sOut || !sNorm || !sMul || !sX || !sW || !sScale || !sShift)
          continue;
        if (sOut->empty()) continue;
        if (!isF32Static(x) || !isF32Static(w) || !isF32Static(scale) ||
            !isF32Static(shift) || !isF32Static(norm->getResult(0)) ||
            !isF32Static(mul->getResult(0)) ||
            !isF32Static(outer->getResult(0)))
          continue;
        if (!sameShape(*sNorm, *sOut) || !sameShape(*sMul, *sOut)) continue;
        // The norm may produce fewer rows than x holds (the DiT final head
        // normalizes the first hw rows of the [tokens, dim] stream).
        if (sX->size() != sOut->size()) continue;
        bool trailing = true;
        for (std::size_t i = 1; i < sOut->size(); ++i)
          if ((*sX)[i] != (*sOut)[i]) trailing = false;
        if (!trailing || (*sX)[0] < (*sOut)[0]) continue;
        const int64_t dim = sOut->back();
        if (sW->size() != 1 || (*sW)[0] != dim) continue;
        if (!broadcastsTo(*sScale, *sOut) || !broadcastsTo(*sShift, *sOut))
          continue;

        if (!norm->getResult(0).hasOneUse() ||
            !mul->getResult(0).hasOneUse())
          continue;
        const int64_t normId = GraphEditor::resultIds(*norm)[0];
        const int64_t mulId = GraphEditor::resultIds(*mul)[0];
        const int64_t outId = GraphEditor::resultIds(*outer)[0];
        if (llvm::is_contained(unit.outputs(), normId) ||
            llvm::is_contained(unit.outputs(), mulId))
          continue;
        if (!dominatesAt(x, outer, body) || !dominatesAt(w, outer, body) ||
            !dominatesAt(scale, outer, body) ||
            !dominatesAt(shift, outer, body))
          continue;

        llvm::SmallVector<mlir::Attribute> attrs = copyAttrsMinus(
            normAttrs,
            {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region", builder.getStringAttr(kRmsModulate)));
        auto name = outer->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = outer->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend) backend = norm->getAttrOfType<mlir::StringAttr>("backend");

        llvm::SmallVector<mlir::Value, 4> fusedOperands{x, w, scale, shift};
        builder.setInsertionPoint(outer);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*outer),
            name ? name.getValue() : llvm::StringRef(kRmsModulate),
            builder.getArrayAttr(attrs), llvm::ArrayRef<int64_t>{outId},
            fusedOperands, outer->getResultTypes(), backend);

        outer->getResult(0).replaceAllUsesWith(fused->getResult(0));
        view.noteValue(outId, fused->getResult(0));
        outer->erase();
        mul->erase();
        norm->erase();
        view.dropTensor(normId);
        view.dropTensor(mulId);
        changed = true;
        break;
      }
    }

    // (3) rms_norm_heads + table RoPE.
    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *rope = &node;
        if (rope->getName().getStringRef() != ropeName ||
            rope->getNumOperands() != 3 || rope->getNumResults() != 1)
          continue;
        auto ropeAttrs = rope->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(rope, ropeAttrs, protectedNodes)) continue;
        {
          auto mode = nodeAttrString(ropeAttrs, "rope_mode");
          if (!mode || *mode != "table") continue;
        }
        auto headsAttr = nodeAttrInt(ropeAttrs, "heads");
        auto hdAttr = nodeAttrInt(ropeAttrs, "head_dim");
        if (!headsAttr || !hdAttr || *headsAttr <= 0 || *hdAttr <= 0 ||
            (*hdAttr % 2) != 0)
          continue;
        const int64_t heads = *headsAttr;
        const int64_t hd = *hdAttr;

        mlir::Operation *norm = rope->getOperand(0).getDefiningOp();
        if (!norm || norm->getBlock() != &body ||
            norm->getName().getStringRef() != rmsHeadsName ||
            norm->getNumOperands() != 2 || norm->getNumResults() != 1)
          continue;
        auto normAttrs = norm->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(norm, normAttrs, protectedNodes)) continue;
        if (!nodeAttrFloat(normAttrs, "eps")) continue;
        if (auto nhd = nodeAttrInt(normAttrs, "head_dim"))
          if (*nhd != hd) continue;

        mlir::Value x = norm->getOperand(0);
        mlir::Value w = norm->getOperand(1);
        mlir::Value rcos = rope->getOperand(1);
        mlir::Value rsin = rope->getOperand(2);

        auto sOut = staticShape(rope->getResult(0));
        auto sNorm = staticShape(norm->getResult(0));
        auto sX = staticShape(x);
        auto sW = staticShape(w);
        auto sCos = staticShape(rcos);
        auto sSin = staticShape(rsin);
        if (!sOut || !sNorm || !sX || !sW || !sCos || !sSin) continue;
        if (sOut->size() != 2) continue;
        if (!isF32Static(x) || !isF32Static(w) || !isF32Static(rcos) ||
            !isF32Static(rsin) || !isF32Static(norm->getResult(0)) ||
            !isF32Static(rope->getResult(0)))
          continue;
        if (!sameShape(*sNorm, *sOut) || !sameShape(*sX, *sOut)) continue;
        if ((*sOut)[1] != heads * hd) continue;
        if (sW->size() != 1 || (*sW)[0] != hd) continue;
        const int64_t tokens = (*sOut)[0];
        if (sCos->size() != 2 || (*sCos)[0] != tokens ||
            (*sCos)[1] != hd / 2)
          continue;
        if (sSin->size() != 2 || (*sSin)[0] != tokens ||
            (*sSin)[1] != hd / 2)
          continue;

        if (!norm->getResult(0).hasOneUse()) continue;
        const int64_t normId = GraphEditor::resultIds(*norm)[0];
        const int64_t ropeId = GraphEditor::resultIds(*rope)[0];
        if (llvm::is_contained(unit.outputs(), normId)) continue;
        if (!dominatesAt(x, rope, body) || !dominatesAt(w, rope, body) ||
            !dominatesAt(rcos, rope, body) || !dominatesAt(rsin, rope, body))
          continue;

        auto dropName = [](llvm::StringRef n) {
          return n == "fused_region" || n == "chain";
        };
        llvm::SmallVector<mlir::Attribute, 10> attrs;
        llvm::SmallVector<llvm::StringRef, 10> names;
        auto addAttrs = [&](mlir::ArrayAttr src) {
          if (!src) return;
          for (mlir::Attribute entry : src) {
            auto na = llvm::dyn_cast<boom::NodeAttr>(entry);
            if (!na || dropName(na.getName())) continue;
            bool dup = false;
            for (llvm::StringRef n : names)
              if (n == na.getName()) dup = true;
            if (dup) continue;
            names.push_back(na.getName());
            attrs.push_back(entry);
          }
        };
        addAttrs(normAttrs);
        addAttrs(ropeAttrs);
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region", builder.getStringAttr(kRmsRope)));
        auto name = rope->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = rope->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend) backend = norm->getAttrOfType<mlir::StringAttr>("backend");

        llvm::SmallVector<mlir::Value, 4> fusedOperands{x, w, rcos, rsin};
        builder.setInsertionPoint(rope);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*rope),
            name ? name.getValue() : llvm::StringRef(kRmsRope),
            builder.getArrayAttr(attrs), llvm::ArrayRef<int64_t>{ropeId},
            fusedOperands, rope->getResultTypes(), backend);

        rope->getResult(0).replaceAllUsesWith(fused->getResult(0));
        view.noteValue(ropeId, fused->getResult(0));
        rope->erase();
        norm->erase();
        view.dropTensor(normId);
        changed = true;
        break;
      }
    }

    // --- CosyVoice3 Flow: layer_norm + modulate (Round 34 Part 3b) ----------
    //
    //   Add(Mul(LayerNorm(Add(a, b)), Add(scale, one)), shift)
    //       -> fused_region "add_layer_norm_modulate"
    //          operands (a, b, scale, one, shift)
    //          results (modulated y[, sum])
    //
    // LayerNorm is the non-affine forward form Flow uses. The raw residual Add
    // feeding the norm stays in the graph (with its operand updated to the
    // fused sum result), so the next residual add->norm chain keeps matching
    // the same Add node as it does after the add->norm pass.
    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *outer = &node;
        if (outer->getName().getStringRef() != addName ||
            outer->getNumOperands() != 2 || outer->getNumResults() != 1)
          continue;
        auto outerAttrs = outer->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(outer, outerAttrs, protectedNodes)) continue;

        mlir::Operation *mul = outer->getOperand(0).getDefiningOp();
        mlir::Value shift = outer->getOperand(1);
        if (!mul || mul->getBlock() != &body ||
            mul->getName().getStringRef() != mulName) {
          mul = outer->getOperand(1).getDefiningOp();
          shift = outer->getOperand(0);
        }
        if (!mul || mul->getBlock() != &body ||
            mul->getName().getStringRef() != mulName ||
            mul->getNumOperands() != 2 || mul->getNumResults() != 1)
          continue;
        auto mulAttrs = mul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(mul, mulAttrs, protectedNodes)) continue;

        mlir::Operation *scaleAdd = mul->getOperand(0).getDefiningOp();
        mlir::Operation *norm = mul->getOperand(1).getDefiningOp();
        if (!scaleAdd || scaleAdd->getBlock() != &body ||
            scaleAdd->getName().getStringRef() != addName) {
          scaleAdd = mul->getOperand(1).getDefiningOp();
          norm = mul->getOperand(0).getDefiningOp();
        }
        if (!scaleAdd || scaleAdd->getBlock() != &body ||
            scaleAdd->getName().getStringRef() != addName ||
            scaleAdd->getNumOperands() != 2 ||
            scaleAdd->getNumResults() != 1 || !norm ||
            norm->getBlock() != &body ||
            norm->getName().getStringRef() != lnName ||
            norm->getNumOperands() != 1 || norm->getNumResults() != 1)
          continue;
        auto scaleAttrs =
            scaleAdd->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(scaleAdd, scaleAttrs, protectedNodes)) continue;
        auto normAttrs = norm->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(norm, normAttrs, protectedNodes)) continue;
        if (!nodeAttrFloat(normAttrs, "epsilon") &&
            !nodeAttrFloat(normAttrs, "eps"))
          continue;

        mlir::Operation *xmid = norm->getOperand(0).getDefiningOp();
        if (!xmid || xmid->getBlock() != &body ||
            xmid->getName().getStringRef() != addName ||
            xmid->getNumOperands() != 2 || xmid->getNumResults() != 1)
          continue;
        auto xmidAttrs = xmid->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(xmid, xmidAttrs, protectedNodes)) continue;

        mlir::Value a = xmid->getOperand(0);
        mlir::Value b = xmid->getOperand(1);
        mlir::Value scale = scaleAdd->getOperand(0);
        mlir::Value one = scaleAdd->getOperand(1);

        auto sOut = staticShape(outer->getResult(0));
        auto sNorm = staticShape(norm->getResult(0));
        auto sMul = staticShape(mul->getResult(0));
        auto sScaleAdd = staticShape(scaleAdd->getResult(0));
        auto sXmid = staticShape(xmid->getResult(0));
        auto sA = staticShape(a);
        auto sB = staticShape(b);
        auto sScale = staticShape(scale);
        auto sOne = staticShape(one);
        auto sShift = staticShape(shift);
        if (!sOut || !sNorm || !sMul || !sScaleAdd || !sXmid || !sA ||
            !sB || !sScale || !sOne || !sShift)
          continue;
        if (sOut->empty()) continue;
        if (!isF32Static(a) || !isF32Static(b) || !isF32Static(scale) ||
            !isF32Static(one) || !isF32Static(shift) ||
            !isF32Static(norm->getResult(0)) ||
            !isF32Static(mul->getResult(0)) ||
            !isF32Static(scaleAdd->getResult(0)) ||
            !isF32Static(xmid->getResult(0)) ||
            !isF32Static(outer->getResult(0)))
          continue;
        if (!sameShape(*sNorm, *sOut) || !sameShape(*sMul, *sOut) ||
            !sameShape(*sXmid, *sOut) || !broadcastsTo(*sScaleAdd, *sOut))
          continue;
        if (!broadcastsTo(*sA, *sOut) || !broadcastsTo(*sB, *sOut) ||
            !broadcastsTo(*sScale, *sOut) || !broadcastsTo(*sOne, *sOut) ||
            !broadcastsTo(*sShift, *sOut))
          continue;
        int64_t axis = nodeAttrInt(normAttrs, "axis").value_or(-1);
        if (axis < 0) axis += static_cast<int64_t>(sOut->size());
        if (axis < 0 || static_cast<std::size_t>(axis) >= sOut->size())
          continue;

        if (!norm->getResult(0).hasOneUse() ||
            !mul->getResult(0).hasOneUse() ||
            !scaleAdd->getResult(0).hasOneUse())
          continue;
        const int64_t normId = GraphEditor::resultIds(*norm)[0];
        const int64_t mulId = GraphEditor::resultIds(*mul)[0];
        const int64_t scaleAddId = GraphEditor::resultIds(*scaleAdd)[0];
        const int64_t xmidId = GraphEditor::resultIds(*xmid)[0];
        const int64_t yId = GraphEditor::resultIds(*outer)[0];
        if (llvm::is_contained(unit.outputs(), normId) ||
            llvm::is_contained(unit.outputs(), mulId) ||
            llvm::is_contained(unit.outputs(), scaleAddId))
          continue;

        bool domOk = dominatesAt(a, outer, body) &&
                     dominatesAt(b, outer, body) &&
                     dominatesAt(scale, outer, body) &&
                     dominatesAt(one, outer, body) &&
                     dominatesAt(shift, outer, body);
        if (!domOk) continue;
        // x_mid's other readers must come after the fused region; norm is the
        // only in-chain reader and is erased.
        for (mlir::OpOperand &use : xmid->getResult(0).getUses()) {
          if (use.getOwner() == norm) continue;
          if (use.getOwner() == outer || use.getOwner() == mul ||
              use.getOwner() == scaleAdd ||
              !opBefore(outer, use.getOwner(), body)) {
            domOk = false;
            break;
          }
        }
        if (!domOk) continue;

        const bool xmidIsOutput =
            llvm::is_contained(unit.outputs(), xmidId);
        const bool keepSum = xmidIsOutput || !xmid->getResult(0).hasOneUse();
        llvm::SmallVector<mlir::Attribute> attrs = copyAttrsMinus(
            normAttrs,
            {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region",
            builder.getStringAttr(kAddLayerNormModulate)));
        auto name = outer->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = outer->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend) backend = norm->getAttrOfType<mlir::StringAttr>("backend");

        llvm::SmallVector<mlir::Value, 5> fusedOperands{a, b, scale, one,
                                                       shift};
        llvm::SmallVector<int64_t, 2> resultIds{yId};
        llvm::SmallVector<mlir::Type, 2> resultTypes{
            outer->getResult(0).getType()};
        if (keepSum) {
          resultIds.push_back(xmidId);
          resultTypes.push_back(xmid->getResult(0).getType());
        }

        builder.setInsertionPoint(outer);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*outer),
            name ? name.getValue()
                 : llvm::StringRef(kAddLayerNormModulate),
            builder.getArrayAttr(attrs), resultIds, fusedOperands, resultTypes,
            backend);

        outer->getResult(0).replaceAllUsesWith(fused->getResult(0));
        view.noteValue(yId, fused->getResult(0));
        if (keepSum) {
          xmid->getResult(0).replaceAllUsesWith(fused->getResult(1));
          view.noteValue(xmidId, fused->getResult(1));
        } else {
          view.dropTensor(xmidId);
        }
        outer->erase();
        mul->erase();
        scaleAdd->erase();
        norm->erase();
        xmid->erase();
        view.dropTensor(normId);
        view.dropTensor(mulId);
        view.dropTensor(scaleAddId);
        changed = true;
        break;
      }
    }

    // --- CosyVoice3 HiFT: Snake activation (Round 34 Part 3b) ---------------
    //
    //   Add(x, Mul(Mul(s, s), ai)),  s = Sin(Mul(x, a))
    //       -> fused_region "snake" operands (x, a, ai) -> y
    //
    // One fused kernel per Snake replaces the mul/sin/mul/mul/add chain. The
    // pass runs before the elementwise chain pass so the raw nodes are matched
    // here instead of being absorbed into chains around the outer add.
    const std::string sinName = boomOpName(planner::OpKind::Sin);
    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *outer = &node;
        if (outer->getName().getStringRef() != addName ||
            outer->getNumOperands() != 2 || outer->getNumResults() != 1)
          continue;
        auto outerAttrs = outer->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(outer, outerAttrs, protectedNodes)) continue;

        mlir::Operation *omul = outer->getOperand(1).getDefiningOp();
        mlir::Value x = outer->getOperand(0);
        if (!omul || omul->getBlock() != &body ||
            omul->getName().getStringRef() != mulName) {
          omul = outer->getOperand(0).getDefiningOp();
          x = outer->getOperand(1);
        }
        if (!omul || omul->getBlock() != &body ||
            omul->getName().getStringRef() != mulName ||
            omul->getNumOperands() != 2 || omul->getNumResults() != 1)
          continue;
        auto omulAttrs = omul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(omul, omulAttrs, protectedNodes)) continue;

        mlir::Operation *square = omul->getOperand(0).getDefiningOp();
        mlir::Value ai = omul->getOperand(1);
        if (!square || square->getBlock() != &body ||
            square->getName().getStringRef() != mulName) {
          square = omul->getOperand(1).getDefiningOp();
          ai = omul->getOperand(0);
        }
        if (!square || square->getBlock() != &body ||
            square->getName().getStringRef() != mulName ||
            square->getNumOperands() != 2 || square->getNumResults() != 1)
          continue;
        auto sqAttrs = square->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(square, sqAttrs, protectedNodes)) continue;
        if (square->getOperand(0) != square->getOperand(1)) continue;
        mlir::Value s = square->getOperand(0);

        mlir::Operation *sinNode = s.getDefiningOp();
        if (!sinNode || sinNode->getBlock() != &body ||
            sinNode->getName().getStringRef() != sinName ||
            sinNode->getNumOperands() != 1 || sinNode->getNumResults() != 1)
          continue;
        auto sinAttrs = sinNode->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(sinNode, sinAttrs, protectedNodes)) continue;

        mlir::Operation *imul = sinNode->getOperand(0).getDefiningOp();
        if (!imul || imul->getBlock() != &body ||
            imul->getName().getStringRef() != mulName ||
            imul->getNumOperands() != 2 || imul->getNumResults() != 1)
          continue;
        auto imulAttrs = imul->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (glueRejected(imul, imulAttrs, protectedNodes)) continue;

        mlir::Value a;
        if (imul->getOperand(0) == x)
          a = imul->getOperand(1);
        else if (imul->getOperand(1) == x)
          a = imul->getOperand(0);
        else
          continue;

        if (!omul->getResult(0).hasOneUse() ||
            !square->getResult(0).hasOneUse() ||
            !imul->getResult(0).hasOneUse())
          continue;
        bool sUsesOk = true;
        for (mlir::OpOperand &use : s.getUses())
          if (use.getOwner() != square) {
            sUsesOk = false;
            break;
          }
        if (!sUsesOk) continue;

        auto sOut = staticShape(outer->getResult(0));
        auto sX = staticShape(x);
        auto sA = staticShape(a);
        auto sAi = staticShape(ai);
        auto sT = staticShape(imul->getResult(0));
        auto sS = staticShape(sinNode->getResult(0));
        auto sSq = staticShape(square->getResult(0));
        auto sOm = staticShape(omul->getResult(0));
        if (!sOut || !sX || !sA || !sAi || !sT || !sS || !sSq || !sOm)
          continue;
        if (sOut->empty()) continue;
        if (!isF32Static(x) || !isF32Static(a) || !isF32Static(ai) ||
            !isF32Static(imul->getResult(0)) ||
            !isF32Static(sinNode->getResult(0)) ||
            !isF32Static(square->getResult(0)) ||
            !isF32Static(omul->getResult(0)) ||
            !isF32Static(outer->getResult(0)))
          continue;
        if (!sameShape(*sT, *sOut) || !sameShape(*sS, *sOut) ||
            !sameShape(*sSq, *sOut) || !sameShape(*sOm, *sOut))
          continue;
        if (!broadcastsTo(*sX, *sOut) || !broadcastsTo(*sA, *sOut) ||
            !broadcastsTo(*sAi, *sOut))
          continue;

        const int64_t sinId = GraphEditor::resultIds(*sinNode)[0];
        const int64_t sqId = GraphEditor::resultIds(*square)[0];
        const int64_t omulId = GraphEditor::resultIds(*omul)[0];
        const int64_t imulId = GraphEditor::resultIds(*imul)[0];
        const int64_t yId = GraphEditor::resultIds(*outer)[0];
        if (llvm::is_contained(unit.outputs(), sinId) ||
            llvm::is_contained(unit.outputs(), sqId) ||
            llvm::is_contained(unit.outputs(), omulId) ||
            llvm::is_contained(unit.outputs(), imulId))
          continue;
        if (!dominatesAt(x, outer, body) || !dominatesAt(a, outer, body) ||
            !dominatesAt(ai, outer, body))
          continue;

        llvm::SmallVector<mlir::Attribute> attrs = copyAttrsMinus(
            outerAttrs,
            {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region", builder.getStringAttr(kSnake)));
        auto name = outer->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = outer->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend)
          backend = sinNode->getAttrOfType<mlir::StringAttr>("backend");

        llvm::SmallVector<mlir::Value, 3> fusedOperands{x, a, ai};
        builder.setInsertionPoint(outer);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*outer),
            name ? name.getValue() : llvm::StringRef(kSnake),
            builder.getArrayAttr(attrs), llvm::ArrayRef<int64_t>{yId},
            fusedOperands, outer->getResultTypes(), backend);

        outer->getResult(0).replaceAllUsesWith(fused->getResult(0));
        view.noteValue(yId, fused->getResult(0));
        outer->erase();
        omul->erase();
        square->erase();
        sinNode->erase();
        imul->erase();
        view.dropTensor(sinId);
        view.dropTensor(sqId);
        view.dropTensor(omulId);
        view.dropTensor(imulId);
        changed = true;
        break;
      }
    }

    for (bool changed = true; changed;) {
      changed = false;
      for (mlir::Operation &node : body) {
        mlir::Operation *norm = &node;
        const llvm::StringRef normName = norm->getName().getStringRef();
        const bool isRms = normName == rmsName;
        const bool isLn = normName == lnName;
        if (!isRms && !isLn) continue;
        if (norm->getNumResults() != 1) continue;
        if (protectedNodes.contains(norm)) continue;
        auto normAttrs = norm->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (!normAttrs) continue;
        if (hasNodeAttr(normAttrs, "batch") || hasNodeAttr(normAttrs, "fused_region") ||
            hasNodeAttr(normAttrs, "chain") || norm->hasAttr("batch"))
          continue;
        if ((isRms && norm->getNumOperands() != 2) ||
            (isLn && (norm->getNumOperands() < 1 ||
                      norm->getNumOperands() > 3)))
          continue;
        mlir::Value x = norm->getOperand(0);
        mlir::Operation *add = x.getDefiningOp();
        if (add == nullptr || add->getBlock() != &body) continue;
        if (add->getName().getStringRef() != addName ||
            add->getNumOperands() != 2 || add->getNumResults() != 1)
          continue;
        if (protectedNodes.contains(add)) continue;
        auto addAttrs = add->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        if (!addAttrs) continue;
        if (hasNodeAttr(addAttrs, "batch") || hasNodeAttr(addAttrs, "fused_region") ||
            hasNodeAttr(addAttrs, "chain") || add->hasAttr("batch"))
          continue;
        mlir::Value a = add->getOperand(0);
        mlir::Value b = add->getOperand(1);
        auto sa = staticShape(a);
        auto sb = staticShape(b);
        auto sx = staticShape(x);
        if (!sa || !sb || !sx) continue;
        if (!isF32Static(a) || !isF32Static(b) || !isF32Static(x) ||
            !isF32Static(norm->getResult(0)))
          continue;
        auto bcast = broadcastShape(*sa, *sb);
        if (!bcast || llvm::ArrayRef<int64_t>(*bcast) !=
                          llvm::ArrayRef<int64_t>(*sx))
          continue;
        auto sn = staticShape(norm->getResult(0));
        if (!sn || llvm::ArrayRef<int64_t>(*sn) != llvm::ArrayRef<int64_t>(*sx))
          continue;
        if (sx->empty()) continue;
        if (isRms) {
          if (!isF32Static(norm->getOperand(1))) continue;
          auto sw = staticShape(norm->getOperand(1));
          if (!sw || sw->size() != 1 || (*sw)[0] != sx->back()) continue;
        } else {
          int64_t axis = nodeAttrInt(normAttrs, "axis").value_or(-1);
          if (axis < 0) axis += static_cast<int64_t>(sx->size());
          if (axis < 0 || static_cast<std::size_t>(axis) >= sx->size())
            continue;
          int64_t dim = 1;
          for (std::size_t d = static_cast<std::size_t>(axis); d < sx->size();
               ++d)
            dim *= (*sx)[d];
          if (norm->getNumOperands() > 1) {
            if (!isF32Static(norm->getOperand(1))) continue;
            auto sw = staticShape(norm->getOperand(1));
            if (!sw || sw->size() != 1 || (*sw)[0] != dim) continue;
          }
          if (norm->getNumOperands() > 2) {
            if (!isF32Static(norm->getOperand(2))) continue;
            auto sbias = staticShape(norm->getOperand(2));
            if (!sbias || sbias->size() != 1 || (*sbias)[0] != dim) continue;
          }
        }
        llvm::SmallVector<mlir::Value> fusedOperands{a, b};
        bool dominates = true;
        for (unsigned i = 1; i < norm->getNumOperands(); ++i) {
          mlir::Value wv = norm->getOperand(i);
          if (!isF32Static(wv) || !dominatesAt(wv, add, body)) {
            dominates = false;
            break;
          }
          fusedOperands.push_back(wv);
        }
        if (!dominates) continue;

        const int64_t addId = GraphEditor::resultIds(*add)[0];
        const int64_t normId = GraphEditor::resultIds(*norm)[0];
        const bool addIsOutput =
            llvm::is_contained(unit.outputs(), addId);
        const bool keepSum = addIsOutput || !x.hasOneUse();

        llvm::SmallVector<int64_t> resultIds{normId};
        llvm::SmallVector<mlir::Type> resultTypes{norm->getResult(0).getType()};
        if (keepSum) {
          resultIds.push_back(addId);
          resultTypes.push_back(add->getResult(0).getType());
        }
        auto attrs = copyAttrsMinus(
            normAttrs, {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
        attrs.push_back(boom::NodeAttr::get(
            view.ctx(), "fused_region",
            builder.getStringAttr(isRms ? kAddRmsNorm : kAddLayerNorm)));
        auto name = add->getAttrOfType<mlir::StringAttr>("node_name");
        auto backend = add->getAttrOfType<mlir::StringAttr>("backend");
        if (!backend) backend = norm->getAttrOfType<mlir::StringAttr>("backend");

        builder.setInsertionPoint(add);
        mlir::Operation *fused = buildNode(
            builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
            GraphEditor::nodeId(*add),
            name ? name.getValue()
                 : llvm::StringRef(isRms ? kAddRmsNorm : kAddLayerNorm),
            builder.getArrayAttr(attrs), resultIds, fusedOperands, resultTypes,
            backend);

        norm->getResult(0).replaceAllUsesWith(fused->getResult(0));
        view.noteValue(normId, fused->getResult(0));
        norm->erase();
        if (keepSum) {
          view.noteValue(addId, fused->getResult(1));
          add->getResult(0).replaceAllUsesWith(fused->getResult(1));
          add->erase();
        } else {
          view.dropTensor(addId);
          add->erase();
        }
        changed = true;
        break;
      }
    }

    // --- elementwise chains --------------------------------------------------
    llvm::DenseSet<int64_t> rejectedRootIds;
    for (;;) {
      // The candidate roots, latest first: fusing the last node of a chain
      // absorbs the whole producer tree in one region.
      llvm::SmallVector<mlir::Operation *> candidates;
      for (mlir::Operation &node : body) {
        if (node.getName().getStringRef() == addName ||
            node.getName().getStringRef() == rmsName ||
            node.getName().getStringRef() == lnName)
          continue;
        candidates.push_back(&node);
      }
      mlir::Operation *root = nullptr;
      EwInfo rootInfo;
      for (mlir::Operation *cand : llvm::reverse(candidates)) {
        if (protectedNodes.contains(cand)) continue;
        auto info = classifyElementwise(cand);
        if (!info) continue;
        const int64_t nid = GraphEditor::nodeId(*cand);
        if (rejectedRootIds.contains(nid)) continue;
        root = cand;
        rootInfo = *info;
        break;
      }
      if (root == nullptr) break;

      auto rootShapeOpt = staticShape(root->getResult(0));
      if (!rootShapeOpt) {
        rejectedRootIds.insert(GraphEditor::nodeId(*root));
        continue;
      }
      const llvm::SmallVector<int64_t, 4>& outShape = *rootShapeOpt;

      llvm::SmallVector<int64_t> program;      // (opcode, lhs, rhs) triplets
      llvm::SmallVector<mlir::Value> leaves;   // operand values, leaf order
      llvm::DenseMap<mlir::Value, int64_t> leafIndex;
      llvm::DenseSet<mlir::Operation *> tentative;
      llvm::SmallVector<mlir::Operation *> absorbed;
      bool aborted = false;

      std::function<bool(mlir::Value, int32_t &)> emitValue =
          [&](mlir::Value v, int32_t &ref) -> bool {
        mlir::Operation *def = v.getDefiningOp();
        bool absorb = false;
        auto defInfo = def ? classifyElementwise(def) : std::nullopt;
        if (def && defInfo && def->getBlock() == &body && !protectedNodes.contains(def) &&
            !tentative.contains(def) && v.hasOneUse()) {
          const int64_t pid = view.idOf(v);
          if (!llvm::is_contained(unit.outputs(), pid)) absorb = true;
        }
        if (absorb) {
          if (static_cast<int>(program.size() / 3) >= kMaxInstructions - 1)
            return false;
          int32_t lhsRef = 0, rhsRef = 0;
          tentative.insert(def);
          if (defInfo->binary) {
            if (!emitValue(def->getOperand(0), lhsRef)) return false;
            if (!emitValue(def->getOperand(1), rhsRef)) return false;
          } else {
            if (!emitValue(def->getOperand(0), lhsRef)) return false;
          }
          const int32_t index = static_cast<int32_t>(program.size() / 3);
          program.push_back(defInfo->opcode);
          program.push_back(lhsRef);
          program.push_back(defInfo->binary ? rhsRef : 0);
          absorbed.push_back(def);
          ref = -(index + 1);
          return true;
        }
        auto it = leafIndex.find(v);
        if (it != leafIndex.end()) {
          ref = static_cast<int32_t>(it->second);
          return true;
        }
        if (static_cast<int>(leaves.size()) >= kMaxOperands) return false;
        auto sh = staticShape(v);
        if (!sh || !isF32Static(v) || !broadcastsTo(*sh, outShape))
          return false;
        const int32_t index = static_cast<int32_t>(leaves.size());
        leafIndex[v] = index;
        leaves.push_back(v);
        ref = index;
        return true;
      };

      int32_t lhsRef = 0, rhsRef = 0;
      if (rootInfo.binary) {
        if (!emitValue(root->getOperand(0), lhsRef) ||
            !emitValue(root->getOperand(1), rhsRef))
          aborted = true;
      } else {
        if (!emitValue(root->getOperand(0), lhsRef)) aborted = true;
      }
      if (!aborted) {
        if (static_cast<int>(program.size() / 3) >= kMaxInstructions)
          aborted = true;
        else {
          program.push_back(rootInfo.opcode);
          program.push_back(lhsRef);
          program.push_back(rootInfo.binary ? rhsRef : 0);
        }
      }
      if (aborted || program.size() / 3 < 2) {
        rejectedRootIds.insert(GraphEditor::nodeId(*root));
        continue;
      }

      auto rootAttrs = root->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      auto attrs = copyAttrsMinus(
          rootAttrs, {llvm::StringRef("fused_region"), llvm::StringRef("chain")});
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "fused_region", builder.getStringAttr(kElementwiseChain)));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "chain", builder.getDenseI64ArrayAttr(program)));
      auto name = root->getAttrOfType<mlir::StringAttr>("node_name");
      auto backend = root->getAttrOfType<mlir::StringAttr>("backend");
      const int64_t rootId = GraphEditor::resultIds(*root)[0];

      builder.setInsertionPoint(root);
      mlir::Operation *fused = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*root),
          name ? name.getValue() : llvm::StringRef(kElementwiseChain),
          builder.getArrayAttr(attrs), llvm::ArrayRef<int64_t>{rootId}, leaves,
          root->getResultTypes(), backend);

      root->getResult(0).replaceAllUsesWith(fused->getResult(0));
      view.noteValue(rootId, fused->getResult(0));
      llvm::SmallVector<int64_t> absorbedIds;
      for (mlir::Operation *op : absorbed)
        absorbedIds.push_back(GraphEditor::resultIds(*op)[0]);
      root->erase();
      for (mlir::Operation *op : llvm::reverse(absorbed)) op->erase();
      for (int64_t id : absorbedIds) view.dropTensor(id);
    }

    view.commitTable();
  }
};

// BufferReusePass — liveness-based buffer assignment (Stage 7).
//
// The planner's memory assignment used to give every activation its own buffer.
// This pass computes, over the final node set of the phase, which activations
// can share one, and records the assignment on the nodes so it survives the
// Graph round trip:
//
//   inplace=1  the node's result may be written into operand 0's device
//              buffer. Only a same-type elementwise op qualifies (Scale, Add,
//              Mul, Silu), and only when operand 0 is a node result with no
//              use but this node and the result is not a graph output. The
//              CUDA backend borrows the buffer; the executor moves ownership
//              to the result value.
//   buf=N      the node's result belongs to buffer class N. A class is reused
//              by a later result of the same byte size once every earlier
//              member's last use is behind it; an in-place result joins its
//              operand's class.
//
// Both are facts about the graph (uses, sizes, the output list), not about a
// backend: a backend that ignores the attributes keeps its per-tensor
// allocation, so a mark can make a backend refuse an optimization but cannot
// make it compute a wrong value.
class BufferReusePass
    : public UnitPass<BufferReusePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferReusePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());

    llvm::DenseSet<int64_t> outputs;
    for (int64_t id : unit.outputs()) outputs.insert(id);

    // Liveness over the flat node list, from the shared analysis: the last
    // node position that reads a tensor (a graph output is live through the
    // whole graph), and the position that produces each node result.
    const LivenessFacts live = analyzeLiveness(unit.op());
    if (!live.ok) {
      unit.emitError() << "liveness analysis failed";
      signalPassFailure();
      return;
    }

    struct BufferClass {
      uint64_t bytes = 0;
      int64_t lastLive = -1;
    };
    std::vector<BufferClass> classes;
    llvm::DenseMap<int64_t, int64_t> tensorClass;  // tensor id -> class id

    auto add_attr = [&](mlir::Operation *op, llvm::StringRef name,
                        int64_t value) {
      // Replace an entry of the same name rather than appending: a node that
      // already carries the mark (the pass run twice, or over a graph a caller
      // marked) must not end with a duplicate, which the verifier rejects.
      llvm::SmallVector<mlir::Attribute> entries;
      const mlir::Attribute replacement = boom::NodeAttr::get(
          view.ctx(), name, builder.getI32IntegerAttr(int32_t(value)));
      bool replaced = false;
      if (auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs"))
        for (mlir::Attribute a : attrs) {
          const auto na = mlir::dyn_cast<boom::NodeAttr>(a);
          if (na && na.getName() == name) {
            if (!replaced) entries.push_back(replacement);
            replaced = true;
            continue;
          }
          entries.push_back(a);
        }
      if (!replaced) entries.push_back(replacement);
      op->setAttr("node_attrs", builder.getArrayAttr(entries));
    };

    auto is_inplace_candidate = [&](mlir::Operation &node) -> bool {
      const llvm::StringRef name = node.getName().getStringRef();
      if (name != boomOpName(planner::OpKind::Scale) &&
          name != boomOpName(planner::OpKind::Add) &&
          name != boomOpName(planner::OpKind::Mul) &&
          name != boomOpName(planner::OpKind::Silu))
        return false;
      if (node.getNumResults() != 1 || node.getNumOperands() < 1) return false;
      if (GraphEditor::resultIds(node).size() != 1) return false;
      mlir::Value src = node.getOperand(0);
      // A block argument is a graph input, a weight or a constant: none of
      // them is the node's to overwrite.
      if (src.getDefiningOp() == nullptr) return false;
      if (src.getType() != node.getResult(0).getType()) return false;
      if (!src.hasOneUse()) return false;
      return !outputs.contains(GraphEditor::resultIds(node)[0]);
    };

    int64_t pos = 0;
    for (mlir::Operation &node : view.body()) {
      const bool inplace = is_inplace_candidate(node);
      if (inplace) add_attr(&node, "inplace", 1);

      // Buffer classes are per result. `buf` names the first result; a
      // node with several results (a fused add+norm keeps its sum) names the
      // rest `buf_1`, `buf_2`, ... Each interval starts at this node, so two
      // results of one node never share a slot even when one is dead at once.
      const auto rids = GraphEditor::resultIds(node);
      // Only the fused glue regions need per-result classes. Other
      // multi-result nodes keep the planner's per-tensor assignment: leave them
      // untouched so their printed plans and slot allocation stay identical.
      // The MOSS-Image and CosyVoice3 Flow Forward glue regions carry their
      // own second result (the updated residual); every earlier fused region
      // keeps the planner's per-tensor assignment so dense plans stay
      // byte-identical.
      bool is_moss_glue = false;
      if (node.getName().getStringRef() ==
          boomOpName(planner::OpKind::FusedRegion)) {
        if (auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs")) {
          const auto region = nodeAttrString(attrs, "fused_region");
          is_moss_glue =
              region &&
              (*region == planner::device_glue::kRmsModulate ||
               *region == planner::device_glue::kGatedAddRmsModulate ||
               *region == planner::device_glue::kRmsRope ||
               *region == planner::device_glue::kAddLayerNormModulate);
        }
      }
      if (!is_moss_glue && (node.getNumResults() != 1 || rids.size() != 1)) {
        ++pos;
        continue;
      }
      for (std::size_t r = 0; r < rids.size(); ++r) {
        const int64_t rid = rids[r];
        const boom::TensorDescAttr desc = view.desc(rid);
        if (!desc) continue;
        const uint64_t bytes = desc.getByteSize();

        int64_t cls = -1;
        if (inplace && r == 0) {
          auto it = tensorClass.find(view.idOf(node.getOperand(0)));
          if (it != tensorClass.end()) cls = it->second;
        }
        if (cls < 0) {
          // Reuse by size class: a buffer of this byte size whose members are
          // all dead before this node.
          for (std::size_t c = 0; c < classes.size(); ++c)
            if (classes[c].bytes == bytes && classes[c].lastLive < pos) {
              cls = int64_t(c);
              break;
            }
          if (cls < 0) {
            cls = int64_t(classes.size());
            classes.push_back(BufferClass{bytes, -1});
          }
        }
        tensorClass[rid] = cls;
        const std::string attrName =
            r == 0 ? std::string("buf") : ("buf_" + std::to_string(r));
        add_attr(&node, attrName, cls);
        const LiveInterval interval = live.of(view.value(rid));
        const int64_t end = interval.last_consumer >= 0
                                ? interval.last_consumer
                                : interval.producer >= 0 ? interval.producer
                                                         : pos;
        classes[cls].lastLive = std::max(classes[cls].lastLive, end);
      }
      ++pos;
    }

    // Pack the classes into one static-offset activation arena. The offsets
    // are recorded as `buf_offset` / `buf_offset_<r>` so the planner and the
    // executors read the same layout this pass computed.
    const ArenaPlan arena = analyzeArena(unit.op(), 256);
    if (!arena.ok) {
      unit.emitError() << "arena liveness analysis failed";
      signalPassFailure();
      return;
    }
    recordArenaPlan(unit.op(), arena);
  }
};

// fuse_rms_norm_mmq_pass (rewrites.cpp:323), as a Boom IR pass — the first pass
// of the prefill pipeline.
//
// The rewrite, unchanged, and the one prefill pass that adds no node and drops
// no tensor: a batched RmsNorm whose every consumer is a batched QuantizedMatmul
// sharing one `ds` becomes a rms_norm_quantize carrying that `ds`, and those
// matmuls become the q8_1-consuming quantized_matmul_q8 — the norm writes its
// q8_1 activation straight into its own f32 output buffer, which is why the
// tensor table (and the buffer it names) is untouched.
//
// A mixed-precision norm — say attn_norm feeding q/k/D4 and v/DS4 — is left
// alone, as is a weight type with no mmq activation layout at all.
//
// TODO(weight-format): `ds` is an emitter-baked integer, the format predicate
// is a private one here as it is in rewrites.cpp, and a `ds < 0` weight type is
// a hard-coded "no mmq layout" answer. When weight formats enter the type
// system these become type properties and the predicate goes away (see the
// weight-format design note, docs/weight-quant-format.md).
class RmsNormMmqPass
    : public UnitPass<RmsNormMmqPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RmsNormMmqPass)

  // `allow_grow`: the f32 activation buffer need not already cover the mmq
  // layout; the pass resizes it. Prefill's [n, dim] f32 buffers do cover it, so
  // the prefill pipeline keeps the fit as a precondition (a plan that needs
  // more memory than the emitter declared is a change to the memory plan the
  // caller asked for). The decode/verify graph's activation is one row, whose
  // f32 buffer is smaller than the mmq form's tail guard, and the mmq form is
  // what that graph is asking for.
  explicit RmsNormMmqPass(bool allow_grow = false) : allow_grow_(allow_grow) {}

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step, so `from` always
    // finds the op; the check states that invariant.
    if (!unit) {
      signalPassFailure();
      return;
    }
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    // The consumers of each tensor, as ops (rewrites.cpp:324-328).
    llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *>> consumers;
    for (mlir::Operation &node : view.body())
      for (mlir::Value operand : node.getOperands())
        consumers[view.idOf(operand)].push_back(&node);

    // The norm ops that fuse, with the shared `ds` and the matmuls they fuse
    // with.
    llvm::SmallVector<mlir::Operation *> norms;
    llvm::DenseMap<mlir::Operation *, int64_t> dsOfNorm;
    llvm::DenseMap<mlir::Operation *, int64_t> batchOfNorm;
    llvm::DenseMap<mlir::Operation *, int64_t> dimOfNorm;
    llvm::DenseMap<mlir::Operation *, bool> ownExtentOfNorm;
    llvm::DenseMap<mlir::Operation *, int64_t> outOfNorm;
    llvm::DenseMap<mlir::Operation *, uint64_t> q8BytesOfNorm;
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *>>
        matmulsOfNorm;

    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::RmsNorm) ||
          node.getNumOperands() != 1 || node.getNumResults() == 0)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      // The prefill graph states the extent on the norm itself; the
      // decode/verify graph states it on the matmuls it feeds (the emitter
      // stamps the matmuls). Either way the norm and its consumers must agree.
      const auto nb = nodeAttrInt(attrs, "batch");
      const auto dim = nodeAttrInt(attrs, "dim");
      const bool haveOwn = nb && dim && *nb > 0 && *dim > 0;
      const int64_t out = GraphEditor::resultIds(node)[0];
      auto found = consumers.find(out);
      if (found == consumers.end() || found->second.empty())
        continue;

      int64_t batch = haveOwn ? *nb : 0;
      int64_t width = haveOwn ? *dim : 0;
      int64_t ds = -1;
      llvm::SmallVector<mlir::Operation *> matmuls;
      bool ok = true;
      for (mlir::Operation *consumer : found->second) {
        if (consumer->getName().getStringRef() !=
                boomOpName(planner::OpKind::QuantizedMatmul) ||
            consumer->getNumOperands() != 1) {
          ok = false;
          break;
        }
        auto cAttrs = consumer->getAttrOfType<mlir::ArrayAttr>("node_attrs");
        auto cnb = nodeAttrInt(cAttrs, "batch");
        auto cdim = nodeAttrInt(cAttrs, "dim");
        auto cds = nodeAttrInt(cAttrs, "ds");
        if (!cnb || *cnb <= 0 || !cdim || *cdim <= 0 || !cds) {
          ok = false;
          break;
        }
        if (batch == 0)
          batch = *cnb;
        else if (batch != *cnb) {
          ok = false;
          break;
        }
        if (width == 0)
          width = *cdim;
        else if (width != *cdim) {
          ok = false;
          break;
        }
        // ds < 0 marks a weight type with no mmq activation layout (Q6_K, whose
        // mmq weight kernel is disabled); such a matmul never fuses into mmq.
        if (*cds < 0) {
          ok = false;
          break;
        }
        if (ds == -1)
          ds = *cds;
        else if (ds != *cds) {
          ok = false;
          break;
        }
        matmuls.push_back(consumer);
      }
      if (!ok || batch <= 0 || width <= 0)
        continue;
      // The reference quantizer writes whole 128-element blocks.
      if (width % 128 != 0)
        continue;

      // The f32 norm output has to cover the mmq activation buffer, tail guard
      // included (rewrites.cpp:383-385), unless the caller allowed the pass to
      // grow it.
      const boom::TensorDescAttr desc = view.desc(out);
      if (!allow_grow_ && !mmqQ8Fits(width, batch, desc.getByteSize()))
        continue;

      norms.push_back(&node);
      dsOfNorm.insert({&node, ds});
      batchOfNorm.insert({&node, batch});
      dimOfNorm.insert({&node, width});
      ownExtentOfNorm.insert({&node, haveOwn});
      outOfNorm.insert({&node, out});
      q8BytesOfNorm.insert({&node, mmqActivationBytes(width, batch)});
      matmulsOfNorm.insert({&node, std::move(matmuls)});
    }

    if (norms.empty())
      return;

    // The norms first, so the matmuls below read the retyped activation.
    for (mlir::Operation *norm : norms) {
      const auto outType =
          mlir::cast<boom::TensorType>(norm->getResult(0).getType());

      // The extent and the `ds` the mmq activation layout is selected by,
      // appended to the attribute record (rewrites.cpp:407). A graph that
      // stated the extent on the norm itself already carries batch/dim; the
      // decode/verify graph states it on the matmuls, so the fused producer
      // takes the extent resolved from them — the producer has to write the
      // same mmq activation its consumers read.
      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          norm->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      if (!ownExtentOfNorm.lookup(norm)) {
        nodeAttrs.push_back(boom::NodeAttr::get(
            view.ctx(), "batch",
            builder.getI64IntegerAttr(batchOfNorm.lookup(norm))));
        nodeAttrs.push_back(boom::NodeAttr::get(
            view.ctx(), "dim", builder.getI64IntegerAttr(dimOfNorm.lookup(norm))));
      }
      nodeAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "ds",
          builder.getI64IntegerAttr(dsOfNorm.lookup(norm))));

      // The norm's output is the q8_1 activation now: the same buffer, the same
      // shape, read as q8_1 — so the value is retyped with it.
      auto q8Type = boom::Q8_1Type::getChecked(
          mlir::detail::getDefaultDiagnosticEmitFn(loc), view.ctx(),
          outType.getShape());
      if (!q8Type) {
        signalPassFailure();
        return;
      }

      builder.setInsertionPoint(norm);
      mlir::Operation *fused = buildNode(
          builder, loc,
          planner::op_kind_name(planner::OpKind::RmsNormQuantize),
          GraphEditor::nodeId(*norm),
          planner::op_kind_name(planner::OpKind::RmsNormQuantize),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*norm),
          norm->getOperands(), {q8Type},
          norm->getAttrOfType<mlir::StringAttr>("backend"));

      norm->replaceAllUsesWith(fused);
      view.noteReplaced(norm, fused);
      norm->erase();

      // The buffer now holds q8_1 blocks only: declare the mmq activation size
      // (the f32 superset is no longer read by anyone).
      view.setTensorSize(outOfNorm.lookup(norm), q8BytesOfNorm.lookup(norm),
                         mmqActivationBaseBytes());
    }

    // Then the consumers: the same nodes under the operator that reads the
    // activation as q8_1 (rewrites.cpp:408-411).
    for (auto &entry : matmulsOfNorm) {
      for (mlir::Operation *consumer : entry.second) {
        builder.setInsertionPoint(consumer);
        mlir::Operation *q8 = buildNode(
            builder, loc,
            planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
            GraphEditor::nodeId(*consumer),
            planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
            consumer->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
            GraphEditor::resultIds(*consumer), consumer->getOperands(),
            consumer->getResultTypes(),
            consumer->getAttrOfType<mlir::StringAttr>("backend"));
        consumer->replaceAllUsesWith(q8);
        view.noteReplaced(consumer, q8);
        consumer->erase();
      }
    }

    // No tensor changed: no append, no drop, and the table is written back
    // unchanged. The pass changes what the graph *says*, not what it holds.
    view.commitTable();
  }

private:
  bool allow_grow_;
};

// fuse_act_mul_mmq_pass (rewrites.cpp:421), as a Boom IR pass: the shared body
// of the C.4 prefill activation×up → mmq fusions, parameterized by (activation
// op, fused op) as it is on the Graph side.
//
// The rewrite, unchanged: where a batched QuantizedMatmul (the FFN down
// projection) reads an fh produced by Mul(act, up) with a single-use activation
// node, the activation becomes `fused`(gate, up) — taking over the Mul's f32
// output buffer, which the kernel reads as q8_1 — carrying the batch/dim/ds the
// matmul needs to select its kernel, and the matmul becomes the q8_1-consuming
// quantized_matmul_q8. The activation's own output stops being a tensor of the
// graph; the Mul's output stays, reused.
//
// TODO(weight-format): the `ds < 0` predicate, as in the rms_norm mmq pass.
//
// Returns false when a value cannot be retyped, which is a failure to report
// rather than something to work around: the shared body has no pass to signal
// through, so the wrapper does (an empty shape should not be reachable — it
// would mean the graph cannot be represented as Boom IR at all).
bool fuseActMulMmq(unit::Unit unit, planner::OpKind act,
                   planner::OpKind fused, bool allow_grow = false) {
  GraphEditor view(unit);
  mlir::OpBuilder builder(view.ctx());
  const mlir::Location loc = unit.loc();

  const std::string actNode = boomOpName(act);
  const llvm::StringRef fusedName = planner::op_kind_name(fused);

  llvm::DenseMap<int64_t, mlir::Operation *> producer;
  llvm::DenseMap<int64_t, unsigned> consumers;
  for (mlir::Operation &node : view.body()) {
    for (int64_t id : GraphEditor::resultIds(node))
      producer.insert({id, &node});
    for (mlir::Value operand : node.getOperands())
      ++consumers[view.idOf(operand)];
  }

  // The matches, keyed by the activation op. The matmul is the batched
  // QuantizedMatmul the fusion turns into its q8_1 form.
  llvm::SmallVector<mlir::Operation *> acts;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> matmulOfAct;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> mulOfAct;
  llvm::DenseMap<mlir::Operation *, int64_t> batchOfAct;
  llvm::DenseMap<mlir::Operation *, int64_t> dimOfAct;
  llvm::DenseMap<mlir::Operation *, int64_t> dsOfAct;

  for (mlir::Operation &node : view.body()) {
    if (node.getName().getStringRef() !=
            boomOpName(planner::OpKind::QuantizedMatmul) ||
        node.getNumOperands() != 1)
      continue;
    auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
    auto nb = nodeAttrInt(attrs, "batch");
    auto dim = nodeAttrInt(attrs, "dim");
    auto ds = nodeAttrInt(attrs, "ds");
    if (!nb || !dim || !ds || *nb <= 0 || *dim <= 0)
      continue;
    // ds < 0 marks a weight type with no mmq activation layout (Q6_K, whose mmq
    // weight kernel is disabled); its activation must not be quantized, so the
    // matmul keeps its internal (dequant + cuBLAS) path and never fuses.
    if (*ds < 0)
      continue;
    const int64_t fh = view.idOf(node.getOperand(0));
    auto mulOf = producer.find(fh);
    if (mulOf == producer.end())
      continue;
    mlir::Operation *mul = mulOf->second;
    if (mul->getName().getStringRef() != boomOpName(planner::OpKind::Mul) ||
        mul->getNumOperands() != 2)
      continue;
    if (consumers[fh] != 1)
      continue; // the act*up product has another reader
    const int64_t actT = view.idOf(mul->getOperand(0));
    auto actProducer = producer.find(actT);
    if (actProducer == producer.end())
      continue;
    mlir::Operation *a = actProducer->second;
    if (a->getName().getStringRef() != actNode || a->getNumOperands() != 1)
      continue;
    if (consumers[actT] != 1)
      continue; // the activation output has another reader
    // The Mul's f32 output is the buffer the fused node reuses as the q8_1
    // activation, so it is that buffer the fit is checked against
    // (rewrites.cpp:475-477).
    if (*dim % 128 != 0)
      continue;  // the reference quantizer writes whole 128-element blocks
    const boom::TensorDescAttr ft = view.desc(GraphEditor::resultIds(*mul)[0]);
    if (!allow_grow && !mmqQ8Fits(*dim, *nb, ft.getByteSize()))
      continue;

    acts.push_back(a);
    matmulOfAct.insert({a, &node});
    mulOfAct.insert({a, mul});
    batchOfAct.insert({a, *nb});
    dimOfAct.insert({a, *dim});
    dsOfAct.insert({a, *ds});
  }

  if (acts.empty())
    return true;

  llvm::SmallVector<mlir::Operation *> matmuls;
  for (mlir::Operation *a : acts) {
    mlir::Operation *mul = mulOfAct.lookup(a);

    // The fused node, built where the activation was: its id and backend, the
    // gate plus the Mul's up operand as inputs, and the Mul's output tensor —
    // reused as the q8_1 activation buffer, so its shape is the value's and its
    // table entry (f32, that shape) is what the verifier wants behind a q8_1
    // value. The batch/dim/ds the matmul's kernel selection reads are appended
    // in that order (rewrites.cpp:509-515).
    llvm::SmallVector<mlir::Attribute> nodeAttrs(
        a->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
    nodeAttrs.push_back(boom::NodeAttr::get(
        view.ctx(), "batch", builder.getI64IntegerAttr(batchOfAct.lookup(a))));
    nodeAttrs.push_back(boom::NodeAttr::get(
        view.ctx(), "dim", builder.getI64IntegerAttr(dimOfAct.lookup(a))));
    nodeAttrs.push_back(boom::NodeAttr::get(
        view.ctx(), "ds", builder.getI64IntegerAttr(dsOfAct.lookup(a))));

    const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*a));
    const int64_t fhId = GraphEditor::resultIds(*mul)[0];
    const auto mulType = mlir::cast<boom::TensorType>(mul->getResult(0).getType());
    auto q8Type = boom::Q8_1Type::getChecked(
        mlir::detail::getDefaultDiagnosticEmitFn(loc), view.ctx(),
        mulType.getShape());
    if (!q8Type)
      return false;

    builder.setInsertionPoint(a);
    mlir::Operation *fusedNode = buildNode(
        builder, loc, fusedName, GraphEditor::nodeId(*a), fusedName,
        builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*mul),
        {a->getOperand(0), mul->getOperand(1)}, {q8Type},
        a->getAttrOfType<mlir::StringAttr>("backend"));

    // The Mul goes away: its readers — the matmul below — read the fused node,
    // and its output tensor is that node's now. Then the activation goes too:
    // the Mul was its only reader.
    mul->replaceAllUsesWith(fusedNode);
    view.noteReplaced(mul, fusedNode);
    mul->erase();
    for (int64_t id : dead)
      view.dropTensor(id);
    a->erase();

    // The Mul's buffer holds q8_1 blocks only now: declare the mmq activation
    // size in place of the f32 superset.
    view.setTensorSize(fhId,
                       mmqActivationBytes(dimOfAct.lookup(a),
                                          batchOfAct.lookup(a)),
                       mmqActivationBaseBytes());

    matmuls.push_back(matmulOfAct.lookup(a));
  }

  // The consumers last, so they read the retyped activation: the same nodes
  // under the operator that reads it as q8_1 (rewrites.cpp:516-519).
  for (mlir::Operation *consumer : matmuls) {
    builder.setInsertionPoint(consumer);
    mlir::Operation *q8 = buildNode(
        builder, loc,
        planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
        GraphEditor::nodeId(*consumer),
        planner::op_kind_name(planner::OpKind::QuantizedMatmulQ8),
        consumer->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
        GraphEditor::resultIds(*consumer), consumer->getOperands(),
        consumer->getResultTypes(),
        consumer->getAttrOfType<mlir::StringAttr>("backend"));
    consumer->replaceAllUsesWith(q8);
    view.noteReplaced(consumer, q8);
    consumer->erase();
  }

  view.commitTable();
  return true;
}

// fuse_gelu_mul_mmq_pass (rewrites.cpp:531), as a Boom IR pass.
class GeluMulMmqPass
    : public UnitPass<GeluMulMmqPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GeluMulMmqPass)

  // See RmsNormMmqPass's `allow_grow`: the decode/verify graph's activation
  // buffer is smaller than the mmq layout and the pass resizes it.
  explicit GeluMulMmqPass(bool allow_grow = false) : allow_grow_(allow_grow) {}

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    if (!fuseActMulMmq(unit, planner::OpKind::GeluFp16,
                       planner::OpKind::GeluMulQuantize, allow_grow_))
      signalPassFailure();
  }

private:
  bool allow_grow_;
};

// fuse_silu_mul_mmq_pass (rewrites.cpp:535), as a Boom IR pass: the same
// rewrite over the SwiGLU activation.
class SiluMulMmqPass
    : public UnitPass<SiluMulMmqPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SiluMulMmqPass)

  explicit SiluMulMmqPass(bool allow_grow = false) : allow_grow_(allow_grow) {}

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    if (!fuseActMulMmq(unit, planner::OpKind::Silu,
                       planner::OpKind::SiluMulQuantize, allow_grow_))
      signalPassFailure();
  }

private:
  bool allow_grow_;
};

// scale_into_dense_pass (step 10c): a scalar `scale` that reads the only output
// of a batched dense projection becomes an epilogue of the projection:
//
//   matvec_bf16 -> scale   =>   matvec_bf16 (epilogue_scale = s)
//
// In both models this is the per-layer model scaling applied to the projection
// of per_layer_model_proj (42 sites per Gemma prefill, 1 per decode step — the
// decode form is not matched). The projection keeps its identity, operands and
// place, takes the scale's output tensor over (the scale writes the projection's
// buffer in place) and carries the factor as `epilogue_scale`.
//
// The epilogue applies the factor in the projection's own store when the
// generated dense GEMM is selected — one f32 multiply, the same operation and
// rounding the separate scale kernel did — and as a scale pass after the
// cuBLASLt loop or the gemv fallback otherwise, so the ablation arm (generated
// GEMM off) has exactly the semantics it had before. Prefill only: the batched
// form, as dense_layout_propagation is.
class ScaleIntoDensePass
    : public UnitPass<ScaleIntoDensePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScaleIntoDensePass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step, so `from` always
    // finds the op; the check states that invariant.
    if (!unit) {
      signalPassFailure();
      return;
    }
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    // Scale op -> (dense projection, the factor). These Scale nodes are exactly
    // the nodes the rewrite removes.
    llvm::SmallVector<mlir::Operation *> scales;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> denseOf;
    llvm::DenseMap<mlir::Operation *, double> factorOf;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::Scale) ||
          node.getNumOperands() != 1 || node.getNumResults() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      const std::optional<double> factor =
          attrs ? nodeAttrFloat(attrs, "scale") : std::nullopt;
      if (!factor)
        continue; // no scalar to fold in
      const int64_t src = view.idOf(node.getOperand(0));
      auto producedBy = producer.find(src);
      if (producedBy == producer.end())
        continue;
      mlir::Operation *m = producedBy->second;
      if (m->getName().getStringRef() !=
              boomOpName(planner::OpKind::MatvecBf16) ||
          m->getNumResults() != 1)
        continue;
      auto matvecAttrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!matvecAttrs || !nodeAttrInt(matvecAttrs, "batch"))
        continue; // decode form: the gemv has no epilogue
      bool already = false;
      for (mlir::Attribute entry : matvecAttrs) {
        auto attr = mlir::cast<boom::NodeAttr>(entry);
        if (attr.getName() == "epilogue_scale") already = true;
      }
      if (already)
        continue;
      if (consumers[src] != 1)
        continue; // the projection has another reader
      scales.push_back(&node);
      denseOf.insert({&node, m});
      factorOf.insert({&node, *factor});
    }

    if (scales.empty())
      return;

    for (mlir::Operation *scale : scales) {
      mlir::Operation *m = denseOf.lookup(scale);

      // The projection's attributes plus the factor it now applies, appended —
      // the same ordered record the other folds use.
      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          m->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      nodeAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "epilogue_scale",
          builder.getF64FloatAttr(factorOf.lookup(scale))));

      // The projection keeps its identity and place and takes the scale's
      // output; its own f32 output tensor stops being a tensor of the graph.
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*m));
      builder.setInsertionPoint(m);
      mlir::Operation *node = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::MatvecBf16),
          GraphEditor::nodeId(*m),
          m->getAttrOfType<mlir::StringAttr>("node_name").getValue(),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*scale),
          m->getOperands(), scale->getResultTypes(),
          m->getAttrOfType<mlir::StringAttr>("backend"));

      scale->replaceAllUsesWith(node);
      view.noteReplaced(scale, node);
      scale->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      m->erase();
    }

    view.commitTable();
  }
};

// fold_scale_into_glue_pass (step 11): a scalar `scale` that reads the only
// output of a generated glue region becomes an epilogue of that region:
//
//   fused_region "rms_norm_add" -> scale   =>   fused_region (+ epilogue_scale)
//
// This is the glue-region counterpart of ScaleIntoDensePass. The generated
// dense GEMM's epilogue takes the scale of the projection beside it; the region
// that reads the GEMM's output in the Gemma PLE chain is `rms_norm_add`, and the
// scale that follows it is a chain of its own:
//
//   matvec_bf16 -> rms_norm_add -> scale
//
// The norm itself cannot be an epilogue of the GEMM: its reduction spans the
// projection's whole output row (256 wide in the PLE chain, 2560 in the
// post-FF one), while the dense GEMM's M tile partitions that row across blocks
// — the norm's row tile and the GEMM's output tile are different partitions.
// The scale, however, is elementwise on the region's own store, so
// the region absorbs it exactly: one fp32 multiply after the apply, the same
// operation and rounding the separate scale kernel did. The post-FF chain
// (matvec_f32 -> rms_norm_add -> scale) has the same shape and folds by the
// same rule; the pass matches the producer's region kind, not its input
// operator, so both chains are covered (42 + 42 sites per Gemma prefill).
//
// The region keeps its identity, operands and place, takes the scale's output
// tensor over (its own output tensor stops being a graph tensor) and carries
// the factor as `epilogue_scale`; the CUDA backend passes it to the generated
// kernel, whose apply multiplies by it. With the generated region off
// (GlueCodegen disabled) this pass does not run, so the ablation arm plans the
// separate scale kernel it always had.
class FoldScaleIntoGluePass
    : public UnitPass<FoldScaleIntoGluePass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldScaleIntoGluePass)

  void runOnOperation() override {
    if (runtime::feature_disabled(runtime::Feature::GlueCodegen))
      return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    llvm::DenseMap<int64_t, mlir::Operation *> producer;
    llvm::DenseMap<int64_t, unsigned> consumers;
    for (mlir::Operation &node : view.body()) {
      for (int64_t id : GraphEditor::resultIds(node))
        producer.insert({id, &node});
      for (mlir::Value operand : node.getOperands())
        ++consumers[view.idOf(operand)];
    }

    llvm::SmallVector<mlir::Operation *> scales;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> regionOf;
    llvm::DenseMap<mlir::Operation *, double> factorOf;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != boomOpName(planner::OpKind::Scale) ||
          node.getNumOperands() != 1 || node.getNumResults() != 1)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      const std::optional<double> factor =
          attrs ? nodeAttrFloat(attrs, "scale") : std::nullopt;
      if (!factor)
        continue; // no scalar to fold in
      const int64_t src = view.idOf(node.getOperand(0));
      auto producedBy = producer.find(src);
      if (producedBy == producer.end())
        continue;
      mlir::Operation *m = producedBy->second;
      if (m->getName().getStringRef() !=
              boomOpName(planner::OpKind::FusedRegion) ||
          m->getNumResults() != 1)
        continue;
      auto regionAttrs = m->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      auto region =
          regionAttrs ? nodeAttrString(regionAttrs, "fused_region") : std::nullopt;
      // Only the region kind whose generated kernel has the epilogue multiply.
      if (!region || *region != "rms_norm_add")
        continue;
      if (nodeAttrFloat(regionAttrs, "epilogue_scale"))
        continue;
      if (consumers[src] != 1)
        continue; // the region has another reader
      scales.push_back(&node);
      regionOf.insert({&node, m});
      factorOf.insert({&node, *factor});
    }

    if (scales.empty())
      return;

    for (mlir::Operation *scale : scales) {
      mlir::Operation *m = regionOf.lookup(scale);

      // The region's attributes plus the factor it now applies, appended — the
      // same ordered record the other folds use.
      llvm::SmallVector<mlir::Attribute> nodeAttrs(
          m->getAttrOfType<mlir::ArrayAttr>("node_attrs").getValue());
      nodeAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "epilogue_scale",
          builder.getF64FloatAttr(factorOf.lookup(scale))));

      // The region keeps its identity and place and takes the scale's output;
      // its own f32 output tensor stops being a tensor of the graph.
      const llvm::SmallVector<int64_t> dead(GraphEditor::resultIds(*m));
      auto name = m->getAttrOfType<mlir::StringAttr>("node_name");
      builder.setInsertionPoint(m);
      mlir::Operation *node = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::FusedRegion),
          GraphEditor::nodeId(*m),
          name ? name.getValue() : llvm::StringRef("fused_region"),
          builder.getArrayAttr(nodeAttrs), GraphEditor::resultIds(*scale),
          m->getOperands(), scale->getResultTypes(),
          m->getAttrOfType<mlir::StringAttr>("backend"));

      scale->replaceAllUsesWith(node);
      view.noteReplaced(scale, node);
      scale->erase();
      for (int64_t id : dead)
        view.dropTensor(id);
      m->erase();
    }

    view.commitTable();
  }
};

// dense_layout_propagation_pass: the dense projections consume the activation
// in the layout its producer already writes (position-major) instead of the
// executor repacking it into fixed-width blocks and copying the result back.
// The rewrite marks every batched `matvec_f32` / `matvec_bf16` node with
// `dense_layout = "strided"`; the CUDA backend reads that attribute at
// execution time (sonic_cuda_backend.cpp, MatvecF32 / MatvecBf16). Prefill
// only: the batched form is the prefill form. Pure data movement — the GEMM
// keeps its fixed 128-position block width, so per-position numerics stay
// independent of batch size and offset (prefix-cache reuse).
class DenseLayoutPropagationPass
    : public UnitPass<DenseLayoutPropagationPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DenseLayoutPropagationPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step, so `from` always
    // finds the op; the check states that invariant.
    if (!unit) {
      signalPassFailure();
      return;
    }
    mlir::OpBuilder builder(unit.context());

    for (mlir::Operation &node : unit.body()) {
      const llvm::StringRef name = node.getName().getStringRef();
      if (name != boomOpName(planner::OpKind::MatvecF32) &&
          name != boomOpName(planner::OpKind::MatvecBf16))
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!attrs || !nodeAttrInt(attrs, "batch"))
        continue; // decode form: the per-row gemv has no packed layout
      bool already = false;
      for (mlir::Attribute entry : attrs) {
        auto attr = mlir::cast<boom::NodeAttr>(entry);
        if (attr.getName() == "dense_layout") already = true;
      }
      if (already) continue;
      llvm::SmallVector<mlir::Attribute> entries(attrs.getValue());
      entries.push_back(boom::NodeAttr::get(
          unit.context(), "dense_layout", builder.getStringAttr("strided")));
      node.setAttr("node_attrs", builder.getArrayAttr(entries));
    }
  }
};

// prefill_dispatch_pass (MMQ1): the batched prefill projections run on the q8_1
// tensor-core kernel the compiler generates (MmqTcCodegen), or on the ggml mmq
// kernel they ran on before. The choice is structural on the IR plus one
// device-independent number:
//
//   * eligible — a batched quantized_matmul_q8 (a fused q8_1 quantizer feeds
//     it, so the activation layout is the one the generated kernel takes), with
//     a fixed K that is a multiple of 128 (the mmq activation block and the
//     kernel's 32-value mma chunks) and a non-empty output width;
//   * affordable — the per-weight q8_1 copies the eligible nodes need (K int8
//     values + K/32 f32 scales per output row, i.e. rows*K*9/8 bytes each)
//     fit SONICBOOM_MMQ_TC_MAX_MB. The copies are additional to the K-quant
//     weights that stay resident, so a model whose q8_1 copy alone exceeds the
//     budget keeps the ggml path: Gemma 4 E4B's eligible prefill projections
//     alone measure 3662 MiB (the whole model's quantized tensors would be
//     7.79 GiB), against a 2048 MiB default budget on an 8 GiB device. The
//     runtime builds each copy lazily on first use, so the budget is what the
//     pass may spend, not what it allocates up front.
//
// `SONICBOOM_MMQ_TC=on` bypasses the budget for a machine with headroom to
// verify the path; `=off` is the pre-MMQ1 behavior (and the unset default). A
// node keeps every attribute it had (the runtime dispatches on `slot`/`ds`/
// `batch` exactly as it does for quantized_matmul_q8) — only the operator name
// changes.
//
// Status: experimental and default off (boom-fix1 C5). Output is not
// bit-identical to the ggml mmq path (first divergence at step 19 of 30 on two
// prompts) and the q8_1 weight copies cost 8.5 bit/weight against Q4_K's 4.5.
// The path exists for the fused prologue/epilogue seam the generated kernel
// gives us, not for standalone matmul speed.
class PrefillDispatchPass
    : public UnitPass<PrefillDispatchPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrefillDispatchPass)

  void runOnOperation() override {
    const MmqTcMode mode = mmq_tc_mode();
    if (mode == MmqTcMode::Off) return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    llvm::SmallVector<mlir::Operation *> eligible;
    uint64_t copy_bytes = 0;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() !=
              boomOpName(planner::OpKind::QuantizedMatmulQ8) ||
          node.getNumOperands() == 0 || node.getNumResults() == 0)
        continue;
      auto attrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      auto nb = nodeAttrInt(attrs, "batch");
      auto ds = nodeAttrInt(attrs, "ds");
      if (!nb || *nb <= 0 || !ds || *ds < 0 || *ds > 2)
        continue;  // a decode node, or a weight type with no mmq layout
      const int64_t in_id = view.idOf(node.getOperand(0));
      const int64_t out_id = GraphEditor::resultIds(node)[0];
      if (!view.hasTensor(in_id) || !view.hasTensor(out_id)) continue;
      const auto in_shape = view.desc(in_id).getShape();
      const auto out_shape = view.desc(out_id).getShape();
      if (in_shape.size() != 2 || out_shape.size() != 2) continue;
      const int64_t k = in_shape[1], rows = out_shape[1];
      if (k <= 0 || rows <= 0 || k % 128 != 0) continue;
      eligible.push_back(&node);
      copy_bytes += uint64_t(rows) * (uint64_t(k) + 4 * (uint64_t(k) / 32));
    }
    if (eligible.empty()) return;

    // One line per process: a plan build runs this pass once per segment class,
    // and the decision is the same for every one of them.
    static bool reported = false;
    const uint64_t budget = uint64_t(mmq_tc_max_mb()) * 1024 * 1024;
    if (mode == MmqTcMode::Auto && copy_bytes > budget) {
      if (!reported) {
        std::fprintf(stderr,
                     "[mmq-tc] %zu batched projections need a %.0f MiB q8_1 "
                     "weight copy, over the %d MiB budget: keeping the ggml "
                     "mmq path (SONICBOOM_MMQ_TC=on overrides)\n",
                     eligible.size(), double(copy_bytes) / (1024.0 * 1024.0),
                     mmq_tc_max_mb());
        reported = true;
      }
      return;
    }
    if (!reported) {
      std::fprintf(stderr,
                   "[mmq-tc] %zu batched projections on the generated "
                   "tensor-core kernel (%.0f MiB q8_1 weight copy)\n",
                   eligible.size(), double(copy_bytes) / (1024.0 * 1024.0));
      reported = true;
    }

    for (mlir::Operation *node : eligible) {
      builder.setInsertionPoint(node);
      mlir::Operation *tc = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::MatmulQ8Tc),
          GraphEditor::nodeId(*node),
          planner::op_kind_name(planner::OpKind::MatmulQ8Tc),
          node->getAttrOfType<mlir::ArrayAttr>("node_attrs"),
          GraphEditor::resultIds(*node), node->getOperands(),
          node->getResultTypes(),
          node->getAttrOfType<mlir::StringAttr>("backend"));
      node->replaceAllUsesWith(tc);
      view.noteReplaced(node, tc);
      node->erase();
    }
    // Attribute-only: no tensor is added, dropped or resized.
    view.commitTable();
  }
};

//--- VS1: layer-wise async weight prefetch ----------------------------------

// Insert the prefetch markers a graph runs under the async-prefetch switch.
//
// The decision is the model-bound weight footprint: the byte sizes of the
// tensor table's constant tensors (the IR's model-bound weights; they are the
// block arguments no node produces). When that footprint does not exceed
// SONICBOOM_VRAM_THRESHOLD_MB there is nothing to stream and the pass is a
// no-op. `SONICBOOM_ASYNC_PREFETCH=on` is the switch; unset/off leaves the
// graph untouched.
//
// Placement, per distinct `layer` attribute on the nodes (ascending):
//
//   async(layer 0)                       at the graph start
//   before layer L's first node:         sync(L), async(next layer)
//
// so a layer's weights are requested one layer ahead and waited for at that
// layer's boundary. The async marker's operands are the layer's constant
// weight tensors (deduplicated); its `prefetch_bytes` attribute records their
// total. The markers have no results: the runtime executes them as
// prefetch-stream bookkeeping (planner/async_prefetch.h).
//
// A graph with fewer than two layers has no boundary to overlap and is left
// alone. Idempotence: markers already present are skipped, so running the
// phase twice would not stack two prefetch schedules.
class AsyncPrefetchPass
    : public UnitPass<AsyncPrefetchPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AsyncPrefetchPass)

  void runOnOperation() override {
    if (async_prefetch_mode() == AsyncPrefetchMode::Off) return;

    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);

    // The resident model-bound weight footprint.
    uint64_t footprint = 0;
    for (mlir::BlockArgument arg : view.body().getArguments()) {
      if (boom::isBoomHandleType(arg.getType())) continue;  // a handle
      const auto id = view.idOf(arg);
      if (!view.hasTensor(id)) continue;
      const boom::TensorDescAttr desc = view.desc(id);
      if (desc.getIsConstant()) footprint += desc.getByteSize();
    }
    const uint64_t threshold = uint64_t(vram_threshold_mb()) * 1024 * 1024;
    if (footprint <= threshold) return;

    // The layers, in first-appearance order, and each one's first node.
    llvm::SmallVector<int64_t> layers;
    llvm::DenseMap<int64_t, mlir::Operation *> firstOfLayer;
    for (mlir::Operation &node : view.body()) {
      const llvm::StringRef name = node.getName().getStringRef();
      if (name == "boom.async_weight_prefetch" ||
          name == "boom.sync_prefetch")
        return;  // already scheduled
      auto layer = node.getAttrOfType<mlir::IntegerAttr>("layer");
      if (!layer || layer.getInt() < 0) continue;
      auto [it, inserted] = firstOfLayer.try_emplace(layer.getInt(), &node);
      if (inserted) layers.push_back(layer.getInt());
    }
    if (layers.size() < 2) return;

    struct LayerWeights {
      llvm::SmallVector<mlir::Value> operands;
      uint64_t bytes = 0;
    };
    llvm::DenseMap<int64_t, LayerWeights> weights;
    llvm::DenseMap<int64_t, llvm::DenseSet<int64_t>> seen;
    for (mlir::Operation &node : view.body()) {
      auto layer = node.getAttrOfType<mlir::IntegerAttr>("layer");
      if (!layer || layer.getInt() < 0) continue;
      const int64_t l = layer.getInt();
      for (mlir::Value operand : node.getOperands()) {
        if (boom::isBoomHandleType(operand.getType())) continue;
        const auto id = view.idOf(operand);
        if (!view.hasTensor(id) || !view.desc(id).getIsConstant()) continue;
        if (!seen[l].insert(id).second) continue;
        weights[l].operands.push_back(operand);
        weights[l].bytes += view.desc(id).getByteSize();
      }
    }

    const mlir::Location loc = unit.loc();
    mlir::OpBuilder builder(view.ctx());
    auto insertMarker = [&](llvm::StringRef opName, int64_t layer,
                            uint64_t bytes,
                            mlir::ValueRange operands) -> mlir::Operation * {
      llvm::SmallVector<mlir::Attribute> attrs;
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "layer", builder.getI64IntegerAttr(layer)));
      attrs.push_back(boom::NodeAttr::get(
          view.ctx(), "prefetch_bytes",
          builder.getI64IntegerAttr(int64_t(bytes))));
      const std::string nodeName =
          (opName + "_" + std::to_string(layer)).str();
      return buildNode(builder, loc, opName, view.nextNodeId(), nodeName,
                       builder.getArrayAttr(attrs), llvm::ArrayRef<int64_t>(),
                       operands, mlir::TypeRange(), nullptr);
    };

    // The first layer's weights are requested before the graph's first node;
    // there is no earlier work to overlap them with.
    const int64_t first = layers.front();
    builder.setInsertionPointToStart(&view.body());
    insertMarker(planner::op_kind_name(planner::OpKind::AsyncWeightPrefetch),
                 first, weights[first].bytes, weights[first].operands);

    for (size_t i = 0; i < layers.size(); ++i) {
      const int64_t l = layers[i];
      builder.setInsertionPoint(firstOfLayer.lookup(l));
      insertMarker(planner::op_kind_name(planner::OpKind::SyncPrefetch), l, 0,
                   mlir::ValueRange());
      if (i + 1 < layers.size()) {
        const int64_t next = layers[i + 1];
        insertMarker(
            planner::op_kind_name(planner::OpKind::AsyncWeightPrefetch), next,
            weights[next].bytes, weights[next].operands);
      }
    }

    // Marker-only: no tensor is added, dropped or resized.
    view.commitTable();
  }
};

// MergeExpertFetchPass (round 20, 2e.1): transfer CSE within one graph. Two
// expert_fetch nodes that fetch for the same layer over the same ids operand
// describe one movement; the later node's ordering token is replaced by the
// first's — so every experts node that took it is ordered by the same
// selection — and the later node is erased. Two fetches for one layer over
// different ids would need a union of id lists and the dialect has no node for
// one; they are left alone, where the pool's residency already makes the
// second fetch pay only its misses. The graph's arithmetic and the bytes it
// asks for are unchanged either way: the token is an ordering edge.
class MergeExpertFetchPass : public UnitPass<MergeExpertFetchPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MergeExpertFetchPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    const std::string fetch_name = boomOpName(planner::OpKind::ExpertFetch);
    llvm::DenseMap<int64_t, mlir::Operation *> first_of_layer;
    llvm::SmallVector<mlir::Operation *> merged;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != fetch_name) continue;
      const auto layer = node.getAttrOfType<mlir::IntegerAttr>("layer");
      if (!layer || node.getNumOperands() != 1 || node.getNumResults() != 1)
        continue;
      auto [it, inserted] = first_of_layer.try_emplace(layer.getInt(), &node);
      if (inserted) continue;
      mlir::Operation *first = it->second;
      if (first->getOperand(0) != node.getOperand(0)) continue;
      node.getResult(0).replaceAllUsesWith(first->getResult(0));
      merged.push_back(&node);
    }
    for (mlir::Operation *node : merged) {
      llvm::SmallVector<int64_t> ids(GraphEditor::resultIds(*node));
      node->erase();
      for (int64_t id : ids)
        view.dropTensor(id);
    }
    view.commitTable();
  }
};

// ScheduleExpertOverlapPass (round 33, 2b-1): schedule the shared-expert chain
// between the expert fetch and the routed experts. The emitter lays a MoE
// layer out as
//
//   moe_route -> expert_fetch -> moe_experts -> shared expert chain -> add(moe, sg)
//
// where the shared-expert chain reads the layer's normalized input (not the
// route, fetch or routed-experts results) and is pure forward arithmetic. The
// fetch moves the routed experts asynchronously on the copy stream; leaving the
// shared-expert chain after moe_experts makes it wait behind the compute
// stream's experts node. Moving the chain between the fetch and moe_experts
// lets it run while the fetch is in flight. The merge add keeps its operand
// order and every moved node keeps its relative order and arithmetic, so the
// plan is bit-identical with or without the pass.
class ScheduleExpertOverlapPass
    : public UnitPass<ScheduleExpertOverlapPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleExpertOverlapPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::Block &body = view.body();

    const std::string fetch_name =
        std::string("boom.") + planner::op_kind_name(planner::OpKind::ExpertFetch);
    const std::string route_name =
        std::string("boom.") + planner::op_kind_name(planner::OpKind::MoeRoute);
    const std::string experts_name =
        std::string("boom.") + planner::op_kind_name(planner::OpKind::MoeExperts);
    const std::string add_name =
        std::string("boom.") + planner::op_kind_name(planner::OpKind::Add);

    // The pass never moves a stateful, ordered or route-dependent node, and
    // only moves pure forward compute. Ops with the memory-effect interfaces
    // are classified by unit::removableWhenUnread; the explicit forward ops
    // below carry no interface but are pure compute kernels.
    auto pure_forward = [&](mlir::Operation *op) {
      const llvm::StringRef name = op->getName().getStringRef();
      if (name == "boom.expert_fetch" || name == "boom.moe_route" ||
          name == "boom.moe_experts" || name == "boom.kv_append" ||
          name == "boom.flash_attention" ||
          name == "boom.flash_masked_attention" ||
          name == "boom.gdn_scan" || name == "boom.ple_layer" ||
          name == "boom.qsa_attention" || name == "boom.mtp_prelude" ||
          name == "boom.mtp_capture" ||
          name == "boom.async_weight_prefetch" ||
          name == "boom.sync_prefetch" || name == "boom.sample_select" ||
          name == "boom.sample" || name == "boom.argmax" ||
          name == "boom.pos_inc" || name == "boom.stop_check" ||
          name == "boom.steer")
        return false;
      if (unit::removableWhenUnread(op)) return true;
      return name == "boom.quantize" ||
             name == "boom.quantized_matmul" ||
             name == "boom.quantized_matmul_q8" ||
             name == "boom.matmul_q8_tc" ||
             name == "boom.rms_norm_quantize" ||
             name == "boom.gelu_mul_quantize" ||
             name == "boom.silu_mul_quantize" ||
             name == "boom.matvec_f32" ||
             name == "boom.matvec_bf16" ||
             name == "boom.scale_by" ||
             name == "boom.add_bias" ||
             name == "boom.scale" ||
             name == "boom.cast_fp16" ||
             name == "boom.fused_region";
    };

    auto node_layer = [](mlir::Operation *op) -> std::optional<int64_t> {
      if (auto a = op->getAttrOfType<mlir::IntegerAttr>("layer"))
        return a.getInt();
      return std::nullopt;
    };

    // The experts nodes present when the pass starts. Moving the shared chain
    // adds no experts node and leaves every expert node in the body.
    llvm::SmallVector<mlir::Operation *> experts_ops;
    for (mlir::Operation &node : body)
      if (node.getName().getStringRef() == experts_name)
        experts_ops.push_back(&node);

    for (mlir::Operation *experts : experts_ops) {
      const auto layer = node_layer(experts);
      if (!layer) continue;

      // The expert_fetch this experts node is ordered after: the token operand
      // (the fetch result) names the fetch. Skip graphs without a fetch; the
      // pass only schedules work around an actual movement.
      mlir::Operation *fetch = nullptr;
      for (mlir::Value operand : experts->getOperands()) {
        mlir::Operation *def = operand.getDefiningOp();
        if (!def || def->getName().getStringRef() != fetch_name) continue;
        const auto fetch_layer = node_layer(def);
        if (!fetch_layer || *fetch_layer != *layer) continue;
        fetch = def;
        break;
      }
      if (!fetch) continue;

      // Positions in the current body order: an operand is available at the
      // insertion point if its producer is a block argument, lies before the
      // experts node, or is itself in the set being moved.
      llvm::DenseMap<mlir::Operation *, int64_t> pos;
      int64_t index = 0;
      for (mlir::Operation &node : body) pos[&node] = index++;
      if (!pos.count(experts) || !pos.count(fetch)) continue;
      if (pos.lookup(fetch) > pos.lookup(experts)) continue;
      const int64_t experts_pos = pos.lookup(experts);

      // The merge Add: the first add after the experts node reading its
      // result. Everything between the two is the candidate forward work.
      mlir::Operation *merge = nullptr;
      for (mlir::Operation *n = experts->getNextNode(); n;
           n = n->getNextNode()) {
        if (n->getName().getStringRef() != add_name) continue;
        for (mlir::Value operand : n->getOperands())
          if (operand.getDefiningOp() == experts) {
            merge = n;
            break;
          }
        if (merge) break;
      }
      if (!merge) continue;

      llvm::DenseSet<mlir::Operation *> moved;
      llvm::SmallVector<mlir::Operation *> to_move;
      for (mlir::Operation *n = experts->getNextNode(); n && n != merge;
           n = n->getNextNode()) {
        if (!n->hasAttr("result_ids")) continue;
        const llvm::StringRef name = n->getName().getStringRef();
        if (name == route_name || name == fetch_name || name == experts_name)
          continue;
        if (!pure_forward(n)) continue;
        bool available = true;
        for (mlir::Value operand : n->getOperands()) {
          mlir::Operation *def = operand.getDefiningOp();
          if (!def) continue;  // block argument
          const llvm::StringRef dname = def->getName().getStringRef();
          if (dname == route_name || dname == fetch_name ||
              dname == experts_name) {
            available = false;
            break;
          }
          auto it = pos.find(def);
          if (it == pos.end() ||
              (it->second > experts_pos && !moved.count(def))) {
            available = false;
            break;
          }
        }
        if (!available) continue;
        moved.insert(n);
        to_move.push_back(n);
      }

      // Move in original relative order: each moveBefore inserts immediately
      // before the experts node, so forward order preserves the chain's order.
      for (mlir::Operation *n : to_move) n->moveBefore(experts);
    }

    view.commitTable();
  }
};

// FuseHyperConnectionPass — Qwen4 hyper-connections: a combine feeding the
// next mixer's grouped RMSNorm.
//
// The residual streams are [streams, dim] f32 (4 x 2048 per block, twice per
// block). Between an HcCombine and the HcMix that reads its result lies the
// mixer's per-stream grouped RMSNorm:
//
//   x1 = hc_combine(residual, mixed, inject)
//   h    = hc_mix(x1, ...)        =>   x1, x1_norm = hc_combine(residual,
//                                                        mixed, inject, norm)
//                                       h          = hc_mix(x1_norm, ..., pre_norm)
//
// The rewrite keeps the combine's tensor id as its first result (the residual
// the next block and the second combine read) and adds the normalized streams
// as its second result; the mix takes those streams directly (`pre_norm`), so
// the mixer's norm step is fused into the combine's epilogue instead of being
// a separate kernel that re-reads the 4-stream residual from global memory.
//
// The combine carries the norm weight the next mixer would have used:
// `norm_slot` is the mixer's norm weight slot and `norm_layer` the layer it
// addresses (-1 for the head mixer's model-wide weight), because the combine's
// own `layer` is the layer of the block that produced its input — the x2
// combine of layer l feeds layer l+1's mixer.
//
// The mixed input of an HcMix is only rewritten when the combine's result has
// exactly one HcMix consumer reading it as operand 0 and that mixer is not
// already folded; nothing else in the graph reads the normalized streams.
class FuseHyperConnectionPass
    : public UnitPass<FuseHyperConnectionPass> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseHyperConnectionPass)

  void runOnOperation() override {
    const unit::Unit unit = unit::Unit::from(getOperation());
    // canScheduleOn admits only boom.graph and boom.step; a null unit never
    // reaches a pass.
    if (!unit) return signalPassFailure();
    GraphEditor view(unit);
    mlir::OpBuilder builder(view.ctx());
    const mlir::Location loc = unit.loc();

    const std::string combineName = boomOpName(planner::OpKind::HcCombine);
    const std::string mixName = boomOpName(planner::OpKind::HcMix);
    struct Match {
      mlir::Operation *combine;
      mlir::Operation *mix;
      int64_t normSlot;
      int64_t normLayer;
    };
    llvm::SmallVector<Match> matches;
    for (mlir::Operation &node : view.body()) {
      if (node.getName().getStringRef() != combineName ||
          node.getNumOperands() != 3 || node.getNumResults() != 1)
        continue;
      auto cAttrs = node.getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!cAttrs) continue;
      const auto cDim = nodeAttrInt(cAttrs, "dim");
      const auto cStreams = nodeAttrInt(cAttrs, "streams");
      if (!cDim || !cStreams || *cDim <= 0 || *cStreams <= 0) continue;
      if (nodeAttrInt(cAttrs, "norm_slot")) continue;

      mlir::Operation *mix = nullptr;
      bool ambiguous = false;
      for (mlir::OpOperand &use : node.getResult(0).getUses()) {
        if (use.getOperandNumber() != 0) continue;
        mlir::Operation *owner = use.getOwner();
        if (owner->getName().getStringRef() != mixName) continue;
        if (mix && mix != owner) {
          ambiguous = true;
          break;
        }
        mix = owner;
      }
      if (ambiguous || !mix || mix->getNumOperands() != 1 ||
          mix->getNumResults() < 1 || mix->getNumResults() > 2)
        continue;
      auto mAttrs = mix->getAttrOfType<mlir::ArrayAttr>("node_attrs");
      if (!mAttrs) continue;
      if (nodeAttrInt(mAttrs, "pre_norm")) continue;
      const auto mDim = nodeAttrInt(mAttrs, "dim");
      const auto mStreams = nodeAttrInt(mAttrs, "streams");
      const auto normSlot = nodeAttrInt(mAttrs, "slot");
      if (!mDim || !mStreams || !normSlot || *mDim != *cDim ||
          *mStreams != *cStreams)
        continue;
      const int64_t normLayer = nodeAttrInt(mAttrs, "layer").value_or(-1);
      matches.push_back({&node, mix, *normSlot, normLayer});
    }

    for (const Match &m : matches) {
      mlir::Operation *combine = m.combine;
      mlir::Operation *mix = m.mix;
      const int64_t yId = GraphEditor::resultIds(*combine)[0];
      const boom::TensorDescAttr yd = view.desc(yId);
      if (!yd) continue;
      const int64_t xnId = view.nextTensorId();
      view.appendTensor(boom::TensorDescAttr::get(
          view.ctx(), xnId, yd.getShape(), yd.getDtype(), yd.getByteSize(),
          yd.getDynamicBaseBytes(), /*is_input=*/false, /*is_output=*/false,
          /*is_constant=*/false, /*is_external=*/false,
          yd.getName().str() + ".xn"));

      // The combine gains the norm weight's identity and the normalized
      // streams as its second result; its own result keeps its id.
      auto cAttrs = llvm::to_vector(
          combine->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      cAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "norm_slot", builder.getI64IntegerAttr(m.normSlot)));
      cAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "norm_layer", builder.getI64IntegerAttr(m.normLayer)));
      auto cName = combine->getAttrOfType<mlir::StringAttr>("node_name");
      auto cBackend = combine->getAttrOfType<mlir::StringAttr>("backend");
      const mlir::Type yType = combine->getResult(0).getType();
      builder.setInsertionPoint(combine);
      mlir::Operation *newCombine = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::HcCombine),
          GraphEditor::nodeId(*combine),
          cName ? cName.getValue() : llvm::StringRef("hc_combine"),
          builder.getArrayAttr(cAttrs), {yId, xnId}, combine->getOperands(),
          {yType, yType}, cBackend);
      combine->getResult(0).replaceAllUsesWith(newCombine->getResult(0));
      view.noteValue(yId, newCombine->getResult(0));
      view.noteValue(xnId, newCombine->getResult(1));
      combine->erase();

      // The mixer reads the normalized streams directly (`pre_norm`).
      auto mAttrs = llvm::to_vector(
          mix->getAttrOfType<mlir::ArrayAttr>("node_attrs"));
      mAttrs.push_back(boom::NodeAttr::get(
          view.ctx(), "pre_norm", builder.getI64IntegerAttr(1)));
      auto mName = mix->getAttrOfType<mlir::StringAttr>("node_name");
      auto mBackend = mix->getAttrOfType<mlir::StringAttr>("backend");
      builder.setInsertionPoint(mix);
      mlir::Operation *newMix = buildNode(
          builder, loc, planner::op_kind_name(planner::OpKind::HcMix),
          GraphEditor::nodeId(*mix),
          mName ? mName.getValue() : llvm::StringRef("hc_mix"),
          builder.getArrayAttr(mAttrs), GraphEditor::resultIds(*mix),
          {newCombine->getResult(1)}, mix->getResultTypes(), mBackend);
      mix->replaceAllUsesWith(newMix);
      view.noteReplaced(mix, newMix);
      mix->erase();
    }

    view.commitTable();
  }
};

//--- the per-pass disable switch --------------------------------------------

// Ablation for one fusion at a time: the passes a run skips, named on the
// command line (SONICBOOM_IR_PASS_DISABLE, documented on planner::IrPassPhase in
// planner/ir_passes.h, and read here, where the passes and their names live).
//
// Skipping a pass leaves the graph as the pass before it would, so a later pass
// sees what it is written to see. That is not the same as the later pass being
// unaffected: the pipeline is a sequence over one graph, and QuantizeOncePass
// inserts the Quantize nodes RmsNormQuantizePass and GeluMulQuantizePass fold
// into their producer, so skipping it also removes those two folds (measured —
// see the plan deltas in the run that landed this). A disabled pass is read as
// "this pass and the folds it feeds", which is what the plan diff records.
struct DisabledPasses {
  bool prefill_dispatch = false;
  bool quantize_once = false;
  bool rms_norm_quantize = false;
  bool gelu_mul_quantize = false;
  bool silu_mul_quantize = false;
  bool bias_into_gemv = false;
  bool residual_add_into_gemv = false;
  bool residual_epilogue = false;
  bool sibling_gemv = false;
  bool gate_up_act_quant = false;
  bool proj_residual_norm = false;
  bool sibling_linear = false;
  bool rms_norm_mmq = false;
  bool gelu_mul_mmq = false;
  bool silu_mul_mmq = false;
  bool fuse_glue_regions = false;
  bool fuse_add_rms_norm_mmq = false;
  bool fuse_rms_norm_add = false;
  bool fuse_heads_norm_rope_cast = false;
  bool fuse_kv_append_into_prep = false;
  bool fuse_slice_scale = false;
  bool fuse_gelu_mul = false;
  bool fuse_silu_mul = false;
  bool scale_into_dense = false;
  bool fold_scale_into_glue = false;
  bool dense_layout_propagation = false;
  bool buffer_reuse = false;
  bool async_prefetch = false;
  bool prune_by_demand = false;
  bool dead_node_elimination = false;
  bool merge_expert_fetch = false;
  bool schedule_expert_overlap = false;
  bool fuse_device_glue = false;
  bool fuse_hyper_connection = false;
};

// The names the switch accepts: the pass class names, one table so the parser
// and the error message cannot disagree about them.
struct PassName {
  const char *name;
  bool DisabledPasses::*flag;
};
constexpr PassName kPassNames[] = {
    {"PrefillDispatchPass", &DisabledPasses::prefill_dispatch},
    {"QuantizeOncePass", &DisabledPasses::quantize_once},
    {"RmsNormQuantizePass", &DisabledPasses::rms_norm_quantize},
    {"GeluMulQuantizePass", &DisabledPasses::gelu_mul_quantize},
    {"SiluMulQuantizePass", &DisabledPasses::silu_mul_quantize},
    {"BiasIntoGemvPass", &DisabledPasses::bias_into_gemv},
    {"ResidualAddIntoGemvPass", &DisabledPasses::residual_add_into_gemv},
    {"FuseResidualEpiloguePass", &DisabledPasses::residual_epilogue},
    {"FuseSiblingGemvPass", &DisabledPasses::sibling_gemv},
    {"FuseGateUpActQuantPass", &DisabledPasses::gate_up_act_quant},
    {"FuseProjResidualNormPass", &DisabledPasses::proj_residual_norm},
    {"FuseSiblingLinearPass", &DisabledPasses::sibling_linear},
    {"FuseGlueRegionsPass", &DisabledPasses::fuse_glue_regions},
    {"FuseAddRmsNormMmqPass", &DisabledPasses::fuse_add_rms_norm_mmq},
    {"FuseRmsNormAddPass", &DisabledPasses::fuse_rms_norm_add},
    {"FuseHeadsNormRopeCastPass", &DisabledPasses::fuse_heads_norm_rope_cast},
    {"FuseKvAppendIntoPrepPass", &DisabledPasses::fuse_kv_append_into_prep},
    {"FuseSliceScalePass", &DisabledPasses::fuse_slice_scale},
    {"FuseGeluMulPass", &DisabledPasses::fuse_gelu_mul},
    {"FuseSiluMulPass", &DisabledPasses::fuse_silu_mul},
    {"ScaleIntoDensePass", &DisabledPasses::scale_into_dense},
    {"FoldScaleIntoGluePass", &DisabledPasses::fold_scale_into_glue},
    {"RmsNormMmqPass", &DisabledPasses::rms_norm_mmq},
    {"GeluMulMmqPass", &DisabledPasses::gelu_mul_mmq},
    {"SiluMulMmqPass", &DisabledPasses::silu_mul_mmq},
    {"DenseLayoutPropagationPass", &DisabledPasses::dense_layout_propagation},
    {"BufferReusePass", &DisabledPasses::buffer_reuse},
    {"AsyncPrefetchPass", &DisabledPasses::async_prefetch},
    {"PruneByDemandPass", &DisabledPasses::prune_by_demand},
    {"DeadNodeEliminationPass", &DisabledPasses::dead_node_elimination},
    {"MergeExpertFetchPass", &DisabledPasses::merge_expert_fetch},
    {"ScheduleExpertOverlapPass", &DisabledPasses::schedule_expert_overlap},
    {"FuseDeviceGluePass", &DisabledPasses::fuse_device_glue},
    {"FuseHyperConnectionPass", &DisabledPasses::fuse_hyper_connection},
};

// Read SONICBOOM_IR_PASS_DISABLE into `out`. Returns false, having named both
// the offending entry and the valid names, when the list is not a list of
// passes — an unknown name is reported rather than ignored so a typo cannot
// pass for an ablation.
bool parseDisabledPasses(DisabledPasses &out) {
  const char *env = std::getenv("SONICBOOM_IR_PASS_DISABLE");
  if (env == nullptr || *env == '\0') return true;
  const std::string_view list(env);
  std::string unknown;
  for (std::size_t pos = 0;;) {
    const std::size_t comma = list.find(',', pos);
    std::string_view name =
        list.substr(pos, comma == std::string_view::npos ? comma : comma - pos);
    while (!name.empty() && (name.front() == ' ' || name.front() == '\t'))
      name.remove_prefix(1);
    while (!name.empty() && (name.back() == ' ' || name.back() == '\t'))
      name.remove_suffix(1);
    if (!name.empty()) {
      bool matched = false;
      for (const PassName &p : kPassNames) {
        if (name == p.name) {
          out.*(p.flag) = true;
          matched = true;
          break;
        }
      }
      if (!matched && unknown.empty()) unknown = std::string(name);
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (unknown.empty()) return true;
  std::fprintf(stderr,
               "SONICBOOM_IR_PASS_DISABLE: unknown pass '%s'; valid names are:",
               unknown.c_str());
  for (const PassName &p : kPassNames) std::fprintf(stderr, " %s", p.name);
  std::fprintf(stderr, "\n");
  return false;
}

//--- the pipeline -----------------------------------------------------------

// A phase's passes, in the phase's execution order (docs/boom-ir.md): the port
// of each Graph rewrite in planner/rewrites.cpp, in that pass's
// place in the order and with its preconditions. Both phases run entirely here,
// and the Graph rewrites are gone, so this is the emitter's only rewrite path.
void addPasses(mlir::PassManager &pm, planner::IrPassPhase phase,
               bool skip_kv_append_fusion, bool fuse_silu_mul,
               bool rows_mmq, bool fuse_device_glue) {
  DisabledPasses off;
  // A rejected list disables nothing: running the phase with no passes would
  // leave the graph unfused, and an ablation run would then report that as the
  // effect of the pass it meant to skip.
  if (!parseDisabledPasses(off)) off = DisabledPasses{};
  // The caller's explicit skip is a correctness requirement (verify), not an
  // ablation: it applies regardless of the environment list.
  if (skip_kv_append_fusion) off.fuse_kv_append_into_prep = true;
  switch (phase) {
  case planner::IrPassPhase::Verify:
    // The decode pipeline, except the KV append stays on the attention node: the
    // verify graph appends one row per query position, which a prep region that
    // stores a single row at the base position cannot express.
    off.fuse_kv_append_into_prep = true;
    [[fallthrough]];
  case planner::IrPassPhase::Decode:
    // The decode/verify graph's matmuls carry the prefill lowering's attributes
    // (the emitter writes them when the step runs on the mmq matmul): the same
    // producer fusions run first, at this step's row count, and the decode
    // passes below then leave those nodes alone (`batch` is their marker).
    if (rows_mmq) {
      if (!off.rms_norm_mmq)
        pm.addPass(std::make_unique<RmsNormMmqPass>(/*allow_grow=*/true));
      if (!off.gelu_mul_mmq)
        pm.addPass(std::make_unique<GeluMulMmqPass>(/*allow_grow=*/true));
      if (!off.silu_mul_mmq)
        pm.addPass(std::make_unique<SiluMulMmqPass>(/*allow_grow=*/true));
    }
    if (!off.quantize_once) pm.addPass(std::make_unique<QuantizeOncePass>());
    if (!off.rms_norm_quantize) pm.addPass(std::make_unique<RmsNormQuantizePass>());
    if (!off.gelu_mul_quantize) pm.addPass(std::make_unique<GeluMulQuantizePass>());
    if (!off.silu_mul_quantize) pm.addPass(std::make_unique<SiluMulQuantizePass>());
    // The gated activation that feeds a dense projection (Gemma's PLE gate:
    // gelu_fp16 -> mul -> matvec_f32) is the same chain FuseGeluMulPass folds
    // in prefill. The mmq fold above already took the chains that feed a
    // quantized matmul, so what remains here is the dense form.
    if (!off.fuse_gelu_mul) pm.addPass(std::make_unique<FuseGeluMulPass>());
    if (!off.bias_into_gemv) pm.addPass(std::make_unique<BiasIntoGemvPass>());
    if (!off.residual_add_into_gemv)
      pm.addPass(std::make_unique<ResidualAddIntoGemvPass>());
    // The norm-produced residual adds (the Gemma sandwich norm and the PLE
    // post-norm) take the same epilogue treatment on the norm side.
    if (!off.residual_epilogue)
      pm.addPass(std::make_unique<FuseResidualEpiloguePass>());
    // After the epilogue folds: those decide which projections take a bias or
    // residual. Groups are formed by shared activation, not adjacency, so a
    // projection may be lifted across an unrelated node's position.
    if (!off.sibling_gemv) pm.addPass(std::make_unique<FuseSiblingGemvPass>());
    // After the sibling merge, whose two-result gate/up node it matches; it
    // turns the merged gemv plus activation quantize into one mega-kernel.
    if (!off.gate_up_act_quant)
      pm.addPass(std::make_unique<FuseGateUpActQuantPass>());
    // Cross-layer epilogue: after the residual epilogue folds (the projection
    // carries `add_input`) and before FuseGlueRegionsPass (the norm is still an
    // RmsNormQuantize node). A projection + residual + next norm+quantize
    // becomes one two-result mega-kernel.
    if (!off.proj_residual_norm)
      pm.addPass(std::make_unique<FuseProjResidualNormPass>());
    // Last: it consumes the nodes the folds above produce.
    if (!off.fuse_glue_regions)
      pm.addPass(std::make_unique<FuseGlueRegionsPass>());
    // The attention prep (norm/rope/cast) is independent of the folds above:
    // none of them match those chains.
    if (!off.fuse_heads_norm_rope_cast)
      pm.addPass(std::make_unique<FuseHeadsNormRopeCastPass>());
    // After the prep fusion: this pass marks the K/V prep regions it built and
    // the attention node that consumed them.
    if (!off.fuse_kv_append_into_prep)
      pm.addPass(std::make_unique<FuseKvAppendIntoPrepPass>());
    // Transfer CSE: the fetches no fold above touched, merged per layer. It
    // only removes an ordering edge (2e.1), so it runs before buffer
    // assignment rather than as part of any fold.
    if (!off.merge_expert_fetch)
      pm.addPass(std::make_unique<MergeExpertFetchPass>());
    // MoE overlap: the shared-expert chain is independent of the routed
    // experts and runs while the fetch's movement is in flight.
    if (!off.schedule_expert_overlap)
      pm.addPass(std::make_unique<ScheduleExpertOverlapPass>());
    // The Qwen4 hyper-connection combine+norm fold: independent of the folds
    // above (they do not match Hc ops), before buffer assignment so the new
    // second result is part of the tensor set buffer reuse sees.
    if (!off.fuse_hyper_connection)
      pm.addPass(std::make_unique<FuseHyperConnectionPass>());
    // Last: buffer assignment reads the final node set's uses and sizes.
    if (!off.buffer_reuse) pm.addPass(std::make_unique<BufferReusePass>());
    // VS1: the prefetch markers annotate the final node set's layer
    // boundaries; no pass before this one reads them and no pass after does.
    if (!off.async_prefetch) pm.addPass(std::make_unique<AsyncPrefetchPass>());
    return;
  case planner::IrPassPhase::Prefill:
    if (!off.rms_norm_mmq) pm.addPass(std::make_unique<RmsNormMmqPass>());
    // After RmsNormMmqPass: that is what creates the batched quantizer this
    // region consumes.
    if (!off.fuse_add_rms_norm_mmq)
      pm.addPass(std::make_unique<FuseAddRmsNormMmqPass>());
    // After the mmq fusion: the norm+add chains it did not take are this
    // region's.
    if (!off.fuse_rms_norm_add)
      pm.addPass(std::make_unique<FuseRmsNormAddPass>());
    // After the region exists: the scalar scale a single-reader chain runs after
    // it is the region's epilogue (attribute-only: the node keeps its place and
    // gets `epilogue_scale`).
    if (!off.fold_scale_into_glue)
      pm.addPass(std::make_unique<FoldScaleIntoGluePass>());
    if (!off.gelu_mul_mmq) pm.addPass(std::make_unique<GeluMulMmqPass>());
    if (!off.silu_mul_mmq) pm.addPass(std::make_unique<SiluMulMmqPass>());
    // The PLE column extraction is an elementwise chain of its own: none of the
    // region folds above match a strided slice, and the pass only reads the
    // nodes it replaces.
    if (!off.fuse_slice_scale) pm.addPass(std::make_unique<FuseSliceScalePass>());
    // After the mmq activation fold: only the gelu->mul chains that feed a
    // dense projection are left.
    if (!off.fuse_gelu_mul) pm.addPass(std::make_unique<FuseGeluMulPass>());
    // The SwiGLU counterpart, same place in the order and the same leftover
    // chains (a silu->mul feeding a dense projection). The caller enables it
    // under the standard numerics profile only; strict keeps the two-kernel
    // form its plan goldens record.
    if (fuse_silu_mul && !off.fuse_silu_mul)
      pm.addPass(std::make_unique<FuseSiluMulPass>());
    // The scalar scale after a dense projection is the projection's epilogue
    // (attribute-only: the node keeps its place and gets `epilogue_scale`).
    if (!off.scale_into_dense) pm.addPass(std::make_unique<ScaleIntoDensePass>());
    // Attention prep: same shape as decode (norm -> rope [-> cast] / norm ->
    // cast), the batched form selected by the norm's `batch` attribute.
    if (!off.fuse_heads_norm_rope_cast)
      pm.addPass(std::make_unique<FuseHeadsNormRopeCastPass>());
    // After the mmq fusions: only the batched quantized_matmul_q8 nodes they
    // produced are candidates for the tensor-core dispatch.
    if (!off.prefill_dispatch)
      pm.addPass(std::make_unique<PrefillDispatchPass>());
    // Last: marks the projections the folds above left, so it sees the final
    // node set (attribute-only, no node replacement).
    if (!off.dense_layout_propagation)
      pm.addPass(std::make_unique<DenseLayoutPropagationPass>());
    // Transfer CSE: a chunk's fetches merged per layer (2e.1).
    if (!off.merge_expert_fetch)
      pm.addPass(std::make_unique<MergeExpertFetchPass>());
    // MoE overlap: the shared-expert chain is independent of the routed
    // experts and runs while the fetch's movement is in flight.
    if (!off.schedule_expert_overlap)
      pm.addPass(std::make_unique<ScheduleExpertOverlapPass>());
    // The Qwen4 hyper-connection combine+norm fold (before buffer assignment,
    // like the decode pipeline's).
    if (!off.fuse_hyper_connection)
      pm.addPass(std::make_unique<FuseHyperConnectionPass>());
    // Last: buffer assignment reads the final node set's uses and sizes.
    if (!off.buffer_reuse) pm.addPass(std::make_unique<BufferReusePass>());
    if (!off.async_prefetch) pm.addPass(std::make_unique<AsyncPrefetchPass>());
    return;
  case planner::IrPassPhase::Training:
    // A traced training graph: the forward matmul/norm/activation vocabulary
    // plus the explicit adjoint nodes. None of the inference folds above apply
    // (no quantized weights, no KV cache, no decode/serve split), so the phase
    // runs only what is semantic-neutral here: dead-node elimination first
    // (only effect-free/read-only nodes no one reads, never a loss, gradient,
    // optimizer-state or other graph output), then buffer reuse, whose marks
    // the device executor may honour but need not.
    if (!off.dead_node_elimination)
      pm.addPass(std::make_unique<DeadNodeEliminationPass>());
    // The DeviceGraph glue fusion is opt-in (the caller's numerics decision:
    // under the tf32/training profile, not strict).
    if (fuse_device_glue && !off.fuse_device_glue)
      pm.addPass(std::make_unique<FuseDeviceGluePass>());
    if (!off.buffer_reuse) pm.addPass(std::make_unique<BufferReusePass>());
    return;
  case planner::IrPassPhase::Forward:
    // A traced inference graph (the TTS forward mode, and the MOSS-Image DiT):
    // the same vocabulary as training minus the adjoints. Dead-node
    // elimination first, so a node nothing reads is not given a buffer; then
    // the opt-in device glue fusion, the sibling single-quantization fold over
    // what it left, and buffer reuse over the final node set.
    if (!off.dead_node_elimination)
      pm.addPass(std::make_unique<DeadNodeEliminationPass>());
    if (fuse_device_glue && !off.fuse_device_glue)
      pm.addPass(std::make_unique<FuseDeviceGluePass>());
    if (!off.quantize_once) pm.addPass(std::make_unique<QuantizeOncePass>());
    if (!off.sibling_linear)
      pm.addPass(std::make_unique<FuseSiblingLinearPass>());
    if (!off.buffer_reuse) pm.addPass(std::make_unique<BufferReusePass>());
    return;
  }
}

const char *phaseName(planner::IrPassPhase phase) {
  switch (phase) {
  case planner::IrPassPhase::Decode:
    return "decode";
  case planner::IrPassPhase::Prefill:
    return "prefill";
  case planner::IrPassPhase::Verify:
    return "verify";
  case planner::IrPassPhase::Training:
    return "training";
  case planner::IrPassPhase::Forward:
    return "forward";
  }
  return "?";
}

} // namespace

bool markBufferReuse(mlir::ModuleOp module) {
  // The pass anchors on boom.graph, so it is scheduled on the nested op: a
  // module-level addPass is rejected as an unsupported schedule.
  mlir::PassManager pm(module.getContext());
  pm.addNestedPass<boom::GraphOp>(std::make_unique<BufferReusePass>());
  return mlir::succeeded(pm.run(module));
}

MmqTcMode mmq_tc_mode() {
  // Read on every call (not cached): the switch is an ablation input, and a
  // caller that changes it between runs must see the new value. Unset means
  // off: the ggml mmq path, which the reference GPU measured faster.
  const char *env = std::getenv("SONICBOOM_MMQ_TC");
  if (env == nullptr || *env == '\0') return MmqTcMode::Off;
  const std::string_view v(env);
  if (v == "on") return MmqTcMode::On;
  if (v == "auto") return MmqTcMode::Auto;
  if (v != "off" && v != "0")
    std::fprintf(stderr,
                 "SONICBOOM_MMQ_TC: '%s' is not on/off/auto; reading it as "
                 "off\n",
                 env);
  return MmqTcMode::Off;
}

int mmq_tc_max_mb() {
  const char *env = std::getenv("SONICBOOM_MMQ_TC_MAX_MB");
  if (env == nullptr || *env == '\0') return 2048;
  const long v = std::strtol(env, nullptr, 10);
  return v > 0 ? int(std::min<long>(v, 1L << 20)) : 2048;
}

AsyncPrefetchMode async_prefetch_mode() {
  // Read on every call, like the other ablation switches: a caller that changes
  // it between runs must see the new value. Unset means off — the skeleton
  // inserts nothing until a run opts in.
  const char *env = std::getenv("SONICBOOM_ASYNC_PREFETCH");
  if (env == nullptr || *env == '\0') return AsyncPrefetchMode::Off;
  const std::string_view v(env);
  if (v == "on") return AsyncPrefetchMode::On;
  if (v != "off" && v != "0")
    std::fprintf(stderr,
                 "SONICBOOM_ASYNC_PREFETCH: '%s' is not on/off; reading it as "
                 "off\n",
                 env);
  return AsyncPrefetchMode::Off;
}

int vram_threshold_mb() {
  const char *env = std::getenv("SONICBOOM_VRAM_THRESHOLD_MB");
  if (env == nullptr || *env == '\0') return 6000;
  const long v = std::strtol(env, nullptr, 10);
  return v > 0 ? int(std::min<long>(v, 1L << 20)) : 6000;
}

//--- consumer resolution -----------------------------------------------------
//
// An emitter writes one decode graph — the model's own computation, ending in
// its logits — and declares what reads the output (GraphOp::consumer, and
// consumer_list when only a runtime list of indices is eligible). What that
// reader needs of the graph is not written by the emitter: it is the demand
// the reader places on the output, propagated backward (BoomDemand.h), and the
// graph is cut to it here.
//
//   * A node whose result is only ranked, and which is a non-decreasing map of
//     its operand, is not computed: its readers take the operand. (The logit
//     softcap under an argmax.)
//   * A node nothing reads, with no effect of its own, is removed.
//   * A result read only on a runtime index list along its innermost dimension
//     is narrowed to the list's capacity, and the weight matmul that produces
//     such a result reads only those weight rows (`gather`).
//
// The first two are optimizations and carry the pass switch PruneByDemandPass.
// The third is not: the list is part of what the consumer asked for — the
// runtime uploads a compacted list and reads a compacted result — so a graph
// that declares one is always narrowed.
//
// The consumer itself then becomes nodes. A reduction the phase's passes are
// written to see as the graph's tail (the argmax) is appended here, before
// them. The candidate selection of a sampling consumer is appended by
// finishConsumer after them: it reads the finished logits buffer and takes no
// part in buffer assignment, which is the graph the sampled plans are built
// from. Either way a graph that reaches the lowering declares nothing.

namespace {

// The row count a row-dealt graph stamps on every node (the verify step). A
// node appended to such a graph carries it as the emitter's nodes do.
constexpr llvm::StringLiteral kRowsAttr = "verify";
constexpr llvm::StringLiteral kGatherAttr = "gather";

mlir::ArrayAttr nodeAttrsOf(mlir::Operation *node) {
  return node->getAttrOfType<mlir::ArrayAttr>("node_attrs");
}

int64_t rowsOf(mlir::Operation *node) {
  mlir::ArrayAttr attrs = node ? nodeAttrsOf(node) : mlir::ArrayAttr();
  return attrs ? nodeAttrInt(attrs, kRowsAttr).value_or(1) : 1;
}

// The graph's single output: its tensor id, its value and the node that
// produces it (null when the output is a free variable).
struct GraphOutput {
  int64_t id = 0;
  mlir::Value value;
  mlir::Operation *producer = nullptr;
};

std::optional<GraphOutput> singleOutput(GraphEditor &view) {
  const llvm::ArrayRef<int64_t> outputs = view.unit().outputs();
  if (outputs.size() != 1)
    return std::nullopt;
  GraphOutput out;
  out.id = outputs[0];
  out.value = view.value(out.id);
  if (!out.value)
    return std::nullopt;
  out.producer = out.value.getDefiningOp();
  return out;
}

// Make `to` the graph's output in place of `from`.
void moveOutput(GraphEditor &view, int64_t from, int64_t to) {
  if (view.hasTensor(from))
    view.setTensorOutput(from, false);
  view.setTensorOutput(to, true);
  mlir::Builder builder(view.ctx());
  view.unit().setOutputs(
      builder.getDenseI64ArrayAttr(llvm::ArrayRef<int64_t>{to}));
}

// Remove a one-operand node whose readers take its operand instead.
void bypassNode(GraphEditor &view, mlir::Operation *node) {
  mlir::Value operand = node->getOperand(0);
  mlir::Value result = node->getResult(0);
  const int64_t resultId = view.idOf(result);
  const int64_t operandId = view.idOf(operand);
  const llvm::ArrayRef<int64_t> outputs = view.unit().outputs();
  const bool wasOutput = llvm::is_contained(outputs, resultId);
  result.replaceAllUsesWith(operand);
  node->erase();
  view.dropTensor(resultId);
  if (wasOutput)
    moveOutput(view, resultId, operandId);
}

// A node the demand analysis may bypass under a ranking observer: it declares
// itself a non-decreasing elementwise map of one tensor operand of its own
// shape, and has no effect.
bool isMonotoneMap(mlir::Operation *node) {
  return node->hasTrait<boom::OpTrait::Monotone>() &&
         node->getNumOperands() == 1 && node->getNumResults() == 1 &&
         node->getOperand(0).getType() == node->getResult(0).getType() &&
         mlir::isMemoryEffectFree(node);
}

// Cut the graph to its demand: bypass the monotone maps that are only ranked,
// then remove what nothing reads. Returns the number of nodes removed.
unsigned pruneByDemand(GraphEditor &view, const DemandFacts &facts) {
  unsigned removed = 0;
  llvm::SmallVector<mlir::Operation *> nodes;
  for (mlir::Operation &node : view.body())
    nodes.push_back(&node);

  for (mlir::Operation *node : nodes) {
    if (!isMonotoneMap(node))
      continue;
    if (facts.of(node->getResult(0)).obs != Observation::Order)
      continue;
    bypassNode(view, node);
    ++removed;
  }

  // Reverse order, so a chain nothing reads goes from its end. Outputs are
  // recognized from the shared liveness facts rather than re-listing them.
  nodes.clear();
  for (mlir::Operation &node : view.body())
    nodes.push_back(&node);
  const LivenessFacts live = analyzeLiveness(view.unit().op());
  for (mlir::Operation *node : llvm::reverse(nodes)) {
    if (!unit::removableWhenUnread(node) || !node->use_empty())
      continue;
    bool dead = node->getNumResults() > 0;
    for (mlir::Value result : node->getResults())
      if (!facts.of(result).isNone() || live.of(result).isOutput)
        dead = false;
    if (!dead)
      continue;
    llvm::SmallVector<int64_t> ids(GraphEditor::resultIds(*node));
    node->erase();
    for (int64_t id : ids)
      view.dropTensor(id);
    ++removed;
  }
  return removed;
}

// Narrow every result that is read only on a runtime index list to the list's
// capacity. False, with a diagnostic, when a listed result cannot be narrowed.
bool narrowToLists(GraphEditor &view, const DemandFacts &facts) {
  mlir::Builder builder(view.ctx());
  for (mlir::Operation &node : view.body()) {
    if (node.getNumResults() != 1)
      continue;
    mlir::Value result = node.getResult(0);
    const Demand demand = facts.of(result);
    if (demand.dims.empty() || !demand.dims.back().isList())
      continue;
    const int64_t capacity = demand.dims.back().capacity;

    auto type = llvm::dyn_cast<boom::TensorType>(result.getType());
    if (!type || type.getShape().empty()) {
      node.emitOpError() << "is read on an index list of " << capacity
                         << " but its result is not a plain tensor";
      return false;
    }
    if (rowsOf(&node) != 1) {
      node.emitOpError() << "is read on an index list of " << capacity
                         << " in a row-dealt graph, which has no list form";
      return false;
    }

    const int64_t id = view.idOf(result);
    const boom::TensorDescAttr desc = view.desc(id);
    llvm::SmallVector<int64_t, 4> shape(type.getShape());
    const int64_t inner = shape.back();
    if (inner != capacity) {
      if (inner <= 0 || desc.getByteSize() % uint64_t(inner) != 0) {
        node.emitOpError() << "result of innermost extent " << inner
                           << " cannot be narrowed to " << capacity;
        return false;
      }
      shape.back() = capacity;
      view.setTensorShape(id, shape,
                          desc.getByteSize() / uint64_t(inner) *
                              uint64_t(capacity));
      result.setType(boom::TensorType::get(view.ctx(), shape, type.getDtype()));
    }

    // The weight matmul reads only the listed weight rows.
    if (facts.weightRows(&node).isList()) {
      mlir::ArrayAttr attrs = nodeAttrsOf(&node);
      if (!nodeAttrInt(attrs, kGatherAttr)) {
        llvm::SmallVector<mlir::Attribute> entries(attrs.begin(), attrs.end());
        entries.push_back(boom::NodeAttr::get(view.ctx(), kGatherAttr,
                                              builder.getI64IntegerAttr(1)));
        node.setAttr("node_attrs", builder.getArrayAttr(entries));
      }
    }
  }
  return true;
}

// Append the consumer's own node, reading the unit's output and producing a
// new one: `rows` values of `width` f32 each.
bool appendConsumerNode(unit::Unit u, planner::OpKind kind,
                        llvm::StringRef tensorName, bool listed) {
  // The callers pass a unit from collectUnits(), which yields only the two
  // unit ops; the check states that invariant.
  if (!u) return false;
  GraphEditor view(u);
  const std::optional<GraphOutput> out = singleOutput(view);
  if (!out) {
    u.emitError() << "a consumer reads exactly one output";
    return false;
  }
  mlir::MLIRContext *ctx = view.ctx();
  mlir::OpBuilder builder(ctx);
  const mlir::Location loc = u.loc();
  const int64_t rows = rowsOf(out->producer);

  // The emitter's order: the node's own attributes, then the row count.
  llvm::SmallVector<mlir::Attribute> attrs;
  if (listed)
    attrs.push_back(boom::NodeAttr::get(ctx, kGatherAttr,
                                        builder.getI64IntegerAttr(1)));
  if (rows > 1)
    attrs.push_back(boom::NodeAttr::get(ctx, kRowsAttr,
                                        builder.getI64IntegerAttr(rows)));

  const llvm::SmallVector<int64_t, 1> shape{rows};
  const llvm::StringRef dtype = sx::dtype_name(sx::DType::Float32);
  const int64_t tensorId = view.nextTensorId();
  view.appendTensor(boom::TensorDescAttr::get(
      ctx, tensorId, shape, dtype, uint64_t(rows) * sizeof(float),
      /*dynamic_base_bytes=*/0, /*is_input=*/false, /*is_output=*/false,
      /*is_constant=*/false, /*is_external=*/false, tensorName));

  builder.setInsertionPointToEnd(&view.body());
  mlir::Operation *node = buildNode(
      builder, loc, planner::op_kind_name(kind), view.nextNodeId(),
      planner::op_kind_name(kind), builder.getArrayAttr(attrs), {tensorId},
      {out->value}, {boom::TensorType::get(ctx, shape, dtype)},
      builder.getStringAttr(
          planner::backend_tag_name(planner::BackendTag::Sonic)));
  view.noteValue(tensorId, node->getResult(0));
  moveOutput(view, out->id, tensorId);
  view.commitTable();
  return true;
}

void clearConsumer(boom::GraphOp graph) {
  graph.removeConsumerAttr();
  graph.removeConsumerListAttr();
}

// A step's results are its output tensors, in order, and the step verifier
// compares each result's type with its table entry. The consumer resolution
// moves the output id onto the consumer's node and narrows the output's shape,
// so the result types are brought back in line here; a graph has no results of
// its own and needs nothing.
void syncStepResults(unit::Unit u) {
  if (!u.isStep())
    return;
  auto step = llvm::cast<boom::StepOp>(u.op());
  const llvm::ArrayRef<int64_t> outputs = u.outputs();
  const unsigned n = std::min<unsigned>(unsigned(outputs.size()),
                                        unsigned(step.getNumResults()));
  for (unsigned i = 0; i < n; ++i) {
    boom::TensorDescAttr desc;
    for (mlir::Attribute entry : u.tensors())
      if (auto d = llvm::dyn_cast<boom::TensorDescAttr>(entry))
        if (d.getId() == outputs[i]) {
          desc = d;
          break;
        }
    if (!desc)
      continue;
    step.getResult(i).setType(boom::TensorType::get(
        u.context(), desc.getShape(), desc.getDtype()));
  }
}

bool verifyResolved(mlir::ModuleOp module, const char *what) {
  if (mlir::succeeded(mlir::verify(module.getOperation())))
    return true;
  std::fprintf(stderr, "%s: the resolved graph does not verify (diagnostic "
                       "above)\n",
               what);
  return false;
}

// Every boom.graph and boom.step in the module, in walk order.
llvm::SmallVector<mlir::Operation *> collectUnits(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Operation *> units;
  module->walk([&](mlir::Operation *op) {
    if (unit::Unit::from(op))
      units.push_back(op);
  });
  return units;
}

const char *observation_name(Observation o) {
  switch (o) {
    case Observation::None:
      return "none";
    case Observation::Order:
      return "order";
    case Observation::Exact:
      return "exact";
  }
  return "?";
}

// SONICBOOM_DUMP_DEMAND: write what the demand analysis computed for every
// node of each unit the consumer resolution handles, before any pruning acts
// on it — the observation, the index set per dimension, the node's row count
// and, for a weight matmul, the weight rows its readers need. The value names
// the file, or "1" for stderr. Reporting only: nothing here changes the IR.
void dumpDemand(unit::Unit u, const DemandFacts &facts) {
  const char *path = std::getenv("SONICBOOM_DUMP_DEMAND");
  if (path == nullptr || *path == '\0') return;
  static FILE *file = nullptr;
  static bool opened = false;
  if (!opened) {
    opened = true;
    file = std::strcmp(path, "1") == 0 ? stderr : std::fopen(path, "w");
  }
  if (file == nullptr) return;
  std::string unit_name = "step";
  if (auto g = llvm::dyn_cast<boom::GraphOp>(u.op()))
    unit_name = g.getGraphName().str();
  GraphEditor view(u);
  for (mlir::Operation &node : view.body()) {
    if (node.getNumResults() != 1) continue;
    const Demand demand = facts.of(node.getResult(0));
    std::string dims;
    llvm::raw_string_ostream os(dims);
    os << "[";
    for (size_t i = 0; i < demand.dims.size(); ++i) {
      if (i != 0) os << ",";
      demand.dims[i].print(os);
    }
    os << "]";
    os.flush();
    std::string wrows;
    llvm::raw_string_ostream wos(wrows);
    facts.weightRows(&node).print(wos);
    wos.flush();
    std::fprintf(file, "demand %s %lld %s rows=%lld obs=%s dims=%s wrows=%s\n",
                 unit_name.c_str(), (long long)view.idOf(node.getResult(0)),
                 node.getName().getStringRef().str().c_str(),
                 (long long)rowsOf(&node), observation_name(demand.obs),
                 dims.c_str(), wrows.c_str());
  }
  std::fflush(file);
}

} // namespace

bool declareGraphConsumer(mlir::ModuleOp module, llvm::StringRef consumer) {
  boom::GraphOp graph;
  for (boom::GraphOp candidate : module.getOps<boom::GraphOp>()) {
    if (graph) {
      module.emitError() << "the module holds more than one boom.graph op";
      return false;
    }
    graph = candidate;
  }
  if (!graph) {
    module.emitError() << "the module holds no boom.graph op";
    return false;
  }
  if (!boom::isBoomConsumerName(consumer)) {
    graph.emitOpError() << "consumer '" << consumer
                        << "' is not a known consumer kind";
    return false;
  }
  if (auto declared = graph.getConsumer()) {
    graph.emitOpError() << "already declares the consumer '" << *declared
                        << "'";
    return false;
  }
  graph.setConsumerAttr(mlir::StringAttr::get(module.getContext(), consumer));
  return true;
}

bool resolveConsumer(mlir::ModuleOp module) {
  DisabledPasses off;
  if (!parseDisabledPasses(off)) off = DisabledPasses{};

  bool resolved = false;
  for (mlir::Operation *op : collectUnits(module)) {
    const unit::Unit u = unit::Unit::from(op);

    std::string consumer;
    bool listed = false;
    const bool undeclaredGraph =
        llvm::isa<boom::GraphOp>(op) &&
        !llvm::cast<boom::GraphOp>(op).getConsumer().has_value();
    if (auto graph = llvm::dyn_cast<boom::GraphOp>(op)) {
      if (const std::optional<llvm::StringRef> declared = graph.getConsumer()) {
        consumer = declared->str();
        listed = graph.getConsumerList().has_value();
      }
      // An undeclared graph is a whole-graph request (the DeviceGraph and CPU
      // executor vocabulary): its outputs are observed whole and exact, so it
      // still gets demand pruning, list narrowing and annotations below.
    } else {
      // The loop op that reads the step is the step's declaration (§2.1). Once
      // resolution has recorded where it stands, it is not derived again.
      const std::optional<llvm::StringRef> state =
          llvm::cast<boom::StepOp>(op).getConsumerResolved();
      if (state)
        continue;
      const ConsumerDecl decl = consumerOf(op);
      if (!decl.kind)
        continue;
      consumer = decl.kind->str();
      listed = decl.listed;
    }
    resolved = true;

    // An effects-only graph is run for what it writes, not for what it
    // returns. Its outputs are cleared before the demand analysis, so the only
    // observers left are the nodes their effects keep (KV appends, state
    // scans, markers); whatever nothing reads is then pruned below.
    const bool effects = consumer == "effects";
    if (effects) {
      GraphEditor view(u);
      const llvm::SmallVector<int64_t> outputs(view.unit().outputs().begin(),
                                               view.unit().outputs().end());
      for (int64_t id : outputs)
        view.setTensorOutput(id, false);
      view.unit().setOutputs({});
      view.commitTable();
    }

    const DemandFacts facts = analyzeDemand(op);
    if (!facts.ok) {
      op->emitOpError() << "the demand analysis did not converge";
      return false;
    }
    dumpDemand(u, facts);

    {
      GraphEditor view(u);
      if (!off.prune_by_demand)
        pruneByDemand(view, facts);
      if (!narrowToLists(view, facts))
        return false;
      // A consumer that applies the trailing monotone map itself takes the
      // graph without it. This is the consumer's statement, not an inference.
      if (consumer == "precap_logits") {
        while (true) {
          const std::optional<GraphOutput> out = singleOutput(view);
          if (!out || !out->producer || !isMonotoneMap(out->producer))
            break;
          bypassNode(view, out->producer);
        }
      }
      view.commitTable();
    }

    if (auto graph = llvm::dyn_cast<boom::GraphOp>(op)) {
      if (undeclaredGraph) {
        recordDemandLiveness(op, facts, analyzeLiveness(op));
        continue;
      }
      if (effects) {
        // Nothing is appended for a graph run for its effects: the writes the
        // demand analysis found are the graph.
        clearConsumer(graph);
      } else if (consumer == "argmax") {
        if (!appendConsumerNode(u, planner::OpKind::Argmax, "argmax", listed))
          return false;
        clearConsumer(graph);
      } else if (consumer != "sample_select") {
        clearConsumer(graph);
      }
      continue;
    }

    // A step's results are its output tensors; pruning, narrowing and the
    // consumer node changed them.
    syncStepResults(u);
    if (consumer == "argmax") {
      if (!appendConsumerNode(u, planner::OpKind::Argmax, "argmax", listed))
        return false;
      syncStepResults(u);
    }
    llvm::cast<boom::StepOp>(op).setConsumerResolvedAttr(mlir::StringAttr::get(
        op->getContext(), consumer == "sample_select" ? "pre" : "done"));
  }
  return !resolved || verifyResolved(module, "resolveConsumer");
}

bool finishConsumer(mlir::ModuleOp module) {
  bool resolved = false;
  for (mlir::Operation *op : collectUnits(module)) {
    const unit::Unit u = unit::Unit::from(op);
    // collectUnits yields only the two unit ops.
    if (!u) continue;
    if (auto graph = llvm::dyn_cast<boom::GraphOp>(op)) {
      const std::optional<llvm::StringRef> declared = graph.getConsumer();
      if (!declared)
        continue;
      resolved = true;
      if (*declared != "sample_select") {
        graph.emitOpError() << "consumer '" << *declared
                            << "' was not resolved before the phase's passes";
        return false;
      }
      const bool listed = graph.getConsumerList().has_value();
      {
        GraphEditor view(u);
        const std::optional<GraphOutput> out = singleOutput(view);
        if (out && rowsOf(out->producer) != 1) {
          graph.emitOpError() << "a row-dealt graph has no sampling consumer";
          return false;
        }
      }
      if (!appendConsumerNode(u, planner::OpKind::SampleSelect,
                              "sample_count", listed))
        return false;
      clearConsumer(graph);
      continue;
    }

    auto step = llvm::cast<boom::StepOp>(op);
    const std::optional<llvm::StringRef> state = step.getConsumerResolved();
    if (!state || *state != "pre")
      continue;
    resolved = true;
    const ConsumerDecl decl = consumerOf(op);
    if (!decl.kind || *decl.kind != "sample_select") {
      step.emitOpError() << "consumer_resolved is \"pre\", but the loop reads '"
                         << (decl.kind ? decl.kind->str() : "nothing")
                         << "'; only a sampling consumer is finished here";
      return false;
    }
    {
      GraphEditor view(u);
      const std::optional<GraphOutput> out = singleOutput(view);
      if (out && rowsOf(out->producer) != 1) {
        step.emitOpError() << "a row-dealt graph has no sampling consumer";
        return false;
      }
    }
    if (!appendConsumerNode(u, planner::OpKind::SampleSelect,
                            "sample_count", decl.listed))
      return false;
    syncStepResults(u);
    step.setConsumerResolvedAttr(
        mlir::StringAttr::get(op->getContext(), "done"));
  }
  return !resolved || verifyResolved(module, "finishConsumer");
}

// The phase's passes over the IR a caller built (compiler/BoomPasses.h).
bool runBoomPasses(mlir::ModuleOp module, planner::IrPassPhase phase,
                   bool skip_kv_append_fusion, bool fuse_silu_mul,
                   bool rows_mmq, bool fuse_device_glue) {
  // The unit of meaning in this IR is the graph or the step, not the module
  // that holds it (BoomVerify.cpp:21-24), and that is where the passes run:
  // both ops are IsolatedFromAbove, which is what makes them a pass anchor at
  // all. A module holds one or the other — the step is the graph's lifted form
  // (BoomBuilder.h) — and the same pipeline runs on whichever it finds.
  llvm::SmallVector<mlir::Operation *> units;
  module->walk([&](mlir::Operation *op) {
    if (unit::Unit::from(op))
      units.push_back(op);
  });
  if (units.empty()) {
    std::fprintf(stderr,
                 "runBoomPasses(%s): the module holds no boom.graph or "
                 "boom.step\n",
                 phaseName(phase));
    return false;
  }

  // The pass manager verifies after every pass, so a pass that leaves the IR in
  // a state the dialect rejects fails here, naming that pass, rather than three
  // passes later.
  for (mlir::Operation *op : units) {
    mlir::PassManager pm(op->getName());
    addPasses(pm, phase, skip_kv_append_fusion, fuse_silu_mul, rows_mmq,
              fuse_device_glue);
    if (mlir::failed(pm.run(op))) {
      std::fprintf(stderr,
                   "runBoomPasses(%s): a Boom IR pass failed (diagnostic "
                   "above); the IR is not a phase output\n",
                   phaseName(phase));
      return false;
    }
  }
  return true;
}

} // namespace sonicboom::compiler
