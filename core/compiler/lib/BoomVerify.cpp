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

// Boom IR verification (docs/boom-ir.md): shape/dtype/quant consistency.
//
// The dialect's ops already reject a value of a foreign type: every operand and
// result is constrained by Boom_ValueType, which ODS turns into an
// verifyInvariants check. What is left is everything that needs the graph as a
// whole, and that is what boom.graph's verifier checks — the unit of meaning in
// this IR is the graph, not the node:
//
//   * the tensor table is well formed, and every id the graph or a node names
//     is in it and is defined exactly once;
//   * the body's block arguments are the graph's free variables — every tensor
//     the graph references but does not produce, in ascending id order — each
//     agreeing with its tensor's table entry, followed by one `!boom.kv` handle
//     per cache layer in ascending layer order;
//   * the three cache-touching ops carry their layer's handle as the last
//     operand, and no other op carries one;
//   * a node's results carry `result_ids` (right arity, unique ids, in the
//     table) and its operands resolve to tensor ids, so every SSA value has
//     exactly one tensor id — the mapping the round trip relies on;
//   * every operand/result type agrees with its tensor table entry (shape and
//     dtype), which is the shape/dtype consistency check;
//   * the typed attributes and the `node_attrs` record are the same set — that
//     is what makes `node_attrs` the authoritative serialization and the typed
//     attributes a checked view of it;
//   * the quantized-type rules: what a q8_1 value is, who may produce one, who
//     may consume one, and the legal values of `ds`;
//   * the elementwise ops' shapes.
//
// Quant consistency is the reason the quantized formats are type-system
// citizens (§6.2). `ds` is the mmq activation layout a weight format selects —
// today an emitter-baked integer that fuse_rms_norm_mmq_pass reads
// (planner/rewrites.cpp:362-377) — so its legality is stated here rather than
// left implicit in whatever the emitter happened to write.

#include "sonicboom/compiler/BoomOps.h"
#include "sonicboom/compiler/BoomTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <optional>
#include <string>

namespace sonicboom::compiler::boom {

using mlir::Attribute;
using mlir::NamedAttribute;
using mlir::Operation;
using mlir::Type;
using mlir::Value;

//--- the typed attribute vocabulary -----------------------------------------

namespace {

const llvm::StringRef kBoomTypedAttrNames[] = {
    "slot",    "layer", "kv_source_layer", "ds",     "batch", "dim",
    "offset",  "rows",  "length",          "stride", "scale",
};

} // namespace

llvm::ArrayRef<llvm::StringRef> boomTypedAttrNames() {
  return kBoomTypedAttrNames;
}

bool isBoomTypedAttrName(llvm::StringRef name) {
  return llvm::is_contained(kBoomTypedAttrNames, name);
}

bool isBoomConsumerName(llvm::StringRef name) {
  return name == "logits" || name == "precap_logits" || name == "argmax" ||
         name == "sample_select" || name == "effects";
}

llvm::SmallVector<NamedAttribute> typedNodeAttributes(Operation *op) {
  llvm::SmallVector<NamedAttribute> out;
  for (llvm::StringRef name : kBoomTypedAttrNames)
    if (Attribute value = op->getAttr(name))
      out.push_back(NamedAttribute(llvm::StringRef(name), value));
  return out;
}

//--- op classes the quant/shape rules below are stated over ------------------

namespace {

// The ops whose result is `!boom.q8_1`: the activation quantizers. Whether a
// given one of their results is a q8_1 layout is decided by its consumer, not by
// the op — the same quantize output could in principle feed a f32 path.
bool isQ8_1Producer(llvm::StringRef opName) {
  return opName == "boom.quantize" || opName == "boom.rms_norm_quantize" ||
         opName == "boom.gelu_mul_quantize" ||
         opName == "boom.silu_mul_quantize" ||
         opName == "boom.fused_region";
}

// The ops whose first operand is the pre-quantized (q8_1) activation, and whose
// second is the weight: the mmq matmuls, one of which the prefill dispatch pass
// may pick over the other. Both read the same two layouts, so the q8_1 typing
// rule below names both.
bool readsQ8_1FirstOperand(llvm::StringRef opName) {
  return opName == "quantized_matmul_q8" || opName == "matmul_q8_tc";
}

// The CLO fused decode regions that read the pre-quantized q8_1 activation as
// their first operand and produce a q8_1 activation: the Level 2 gate/up mega-
// kernel (FuseGateUpActQuantPass) and the Level 3 projection + residual + norm
// + quantize epilogue (FuseProjResidualNormPass, which also returns the f32
// residual stream). Recognized by region name, the same string the CUDA backend
// dispatches on. The Level 3 MMQ form carries `batch` and reads an f32
// activation (it quantizes inside the kernel), so only its legacy GEMV form
// consumes q8_1.
bool isQ8ActivationRegion(Operation *op) {
  if (op->getName().getStringRef() != "boom.fused_region") return false;
  auto attrs = op->getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return false;
  std::optional<llvm::StringRef> region;
  bool has_batch = false;
  for (Attribute entry : attrs) {
    auto nodeAttr = mlir::dyn_cast<NodeAttr>(entry);
    if (!nodeAttr) continue;
    if (nodeAttr.getName() == "fused_region")
      if (auto name = mlir::dyn_cast<mlir::StringAttr>(nodeAttr.getValue()))
        region = name.getValue();
    if (nodeAttr.getName() == "batch" &&
        mlir::isa<mlir::IntegerAttr>(nodeAttr.getValue()))
      has_batch = true;
  }
  if (!region) return false;
  if (*region == "gate_up_act_q8_1") return true;
  return *region == "proj_residual_norm_q8_1" && !has_batch;
}

// The ops that carry `ds`: the mmq matmuls it selects the activation layout for,
// and the fused quantizers that produce that layout.
bool carriesDs(llvm::StringRef opName) {
  return opName == "boom.quantized_matmul" ||
         opName == "boom.quantized_matmul_q8" ||
         opName == "boom.matmul_q8_tc" ||
         opName == "boom.rms_norm_quantize" ||
         opName == "boom.gelu_mul_quantize" ||
         opName == "boom.silu_mul_quantize" ||
         // The prefill add+norm+quantize region carries the norm's ds.
         opName == "boom.fused_region";
}

// Elementwise ops whose result has the shape of their first operand. `add_bias`
// is included deliberately: it adds a [width] bias to a [.., width] activation,
// so the broadcast lands on the later dimensions and the result keeps the
// activation's shape. Ops that change shape (argmax collapses, reshape, the
// gathers, the matmuls) are absent; add and mul are broadcast ops, checked
// against the broadcast shape below.
bool isShapePreserving(llvm::StringRef opName) {
  return opName == "boom.relu" || opName == "boom.scale" ||
         opName == "boom.gelu_fp16" || opName == "boom.silu" ||
         opName == "boom.sigmoid" ||
         opName == "boom.cast_fp16" || opName == "boom.softcap" ||
         opName == "boom.add_bias";
}

// Add and mul broadcast their operands numpy-style (right-aligned; a missing
// leading dimension or a dimension of 1 spreads). The result therefore has the
// broadcast shape, which is not necessarily the first operand's: `mul` of an
// activation by a [D] scale, and `add` of [S,S] logits by a [S] mask.
bool isBroadcastShapeOp(llvm::StringRef opName) {
  return opName == "boom.add" || opName == "boom.mul";
}

// The numpy broadcast of two shapes; nullopt when two concrete dimensions
// disagree. A dynamic dimension takes the other operand's extent.
std::optional<llvm::SmallVector<int64_t, 4>>
broadcastShapes(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b) {
  const size_t rank = std::max(a.size(), b.size());
  llvm::SmallVector<int64_t, 4> out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    const int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    const bool dynA = mlir::ShapedType::isDynamic(da);
    const bool dynB = mlir::ShapedType::isDynamic(db);
    if (da == db)
      out[i] = da;
    else if (da == 1)
      out[i] = db;
    else if (db == 1)
      out[i] = da;
    else if (dynA)
      out[i] = db;
    else if (dynB)
      out[i] = da;
    else
      return std::nullopt;
  }
  return out;
}

// The ops whose cache access is stated on the KVCacheResource (BoomDialect.td):
// they carry the layer's `!boom.kv` handle as their last operand. A
// `boom.fused_region` is a cache op exactly when it performs the append itself
// (`kv_store`: 1 = K, 2 = V), which FuseKvAppendIntoPrepPass writes on the
// attention-prep region and the backend reads to store instead of running
// kv_append (Stage 6d).
bool carriesKvHandle(Operation &op) {
  const llvm::StringRef opName = op.getName().getStringRef();
  if (opName == "boom.attention" || opName == "boom.flash_attention" ||
      opName == "boom.kv_append" || opName == "boom.qsa_attention")
    return true;
  if (opName != "boom.fused_region") return false;
  auto attrs = op.getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return false;
  for (Attribute entry : attrs) {
    auto nodeAttr = mlir::dyn_cast<NodeAttr>(entry);
    if (nodeAttr && nodeAttr.getName() == "kv_store") return true;
  }
  return false;
}

// The ops whose state access is stated on the StateResource (BoomDialect.td):
// they carry the block's `!boom.state` handle as their last operand. Today the
// scan is the only such op.
bool carriesStateHandle(Operation &op) {
  const llvm::StringRef opName = op.getName().getStringRef();
  return opName == "boom.gdn_scan" || opName == "boom.ple_layer" ||
         opName == "boom.qsa_attention";
}

// The integer a node's attribute record carries for `name`, or nullopt. The
// state index is a node attribute, not one of the typed vocabulary entries, so
// it is read from `node_attrs`.
std::optional<int64_t> nodeAttrInt(Operation &op, llvm::StringRef name) {
  auto attrs = op.getAttrOfType<mlir::ArrayAttr>("node_attrs");
  if (!attrs) return std::nullopt;
  for (Attribute entry : attrs) {
    auto nodeAttr = mlir::dyn_cast<NodeAttr>(entry);
    if (!nodeAttr || nodeAttr.getName() != name) continue;
    if (auto value = mlir::dyn_cast<mlir::IntegerAttr>(nodeAttr.getValue()))
      return value.getInt();
    return std::nullopt;
  }
  return std::nullopt;
}

// The logical dimensions of any Boom value type. Every one of them carries a
// shape, but they are separate TypeDefs (not builtin ShapedTypes), so this is
// how the shape is reached without a cast that would be invalid for the
// quantized ones.
llvm::ArrayRef<int64_t> boomValueShape(Type type) {
  return llvm::TypeSwitch<Type, llvm::ArrayRef<int64_t>>(type)
      .Case<TensorType, Q3KType, Q4KType, Q5KType, Q6KType, Q5_0Type, Q8_0Type,
            Q8_1Type>([](auto shaped) { return shaped.getShape(); })
      .Default([](Type) { return llvm::ArrayRef<int64_t>(); });
}

// A tensors id -> its table entry, keyed by the id the table has been checked to
// define exactly once.
using TensorTable = llvm::DenseMap<int64_t, TensorDescAttr>;

// "(slot = 3 : i64, rows = 4 : i64)" — for the attribute-mismatch message.
std::string describeAttrs(llvm::ArrayRef<NamedAttribute> attrs) {
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::interleaveComma(attrs, os, [&](const NamedAttribute &a) {
    os << a.getName() << " = " << a.getValue();
  });
  os.flush();
  return text;
}

} // namespace

//--- boom.graph --------------------------------------------------------------

// The recorded stages: (tensor id, source bits) pairs, the ids ascending and
// so unique, the bits within the four sources. An id the table does not have
// is allowed — a pass may have removed the tensor — and is ignored by readers.
static mlir::LogicalResult
verifyStages(mlir::Operation *op, std::optional<llvm::ArrayRef<int64_t>> stages) {
  if (!stages)
    return mlir::success();
  if (stages->size() % 2 != 0)
    return op->emitOpError() << "stages must hold (tensor id, source bits) "
                                "pairs, but has an odd number of entries";
  int64_t previous = -1;
  for (size_t i = 0; i < stages->size(); i += 2) {
    const int64_t id = (*stages)[i];
    const int64_t bits = (*stages)[i + 1];
    if (id <= previous)
      return op->emitOpError()
             << "stages must list each tensor id once, ascending, but id " << id
             << " follows " << previous;
    if (bits < 0 || bits > 0x0f)
      return op->emitOpError() << "stages entry for tensor id " << id
                               << " has source bits " << bits
                               << " outside the four sources";
    previous = id;
  }
  return mlir::success();
}

mlir::LogicalResult GraphOp::verify() {
  if (mlir::failed(verifyStages(getOperation(), getStages())))
    return mlir::failure();
  const llvm::StringRef graphName = getGraphName();

  // 0. The declared consumer, if the graph still has one: a known kind, over
  //    exactly one output, and an index list only where a consumer selects
  //    (a list narrows what a selection ranges over; a consumer that takes the
  //    whole output has nothing for it to narrow).
  if (auto consumer = getConsumer()) {
    if (!isBoomConsumerName(*consumer))
      return emitOpError() << "graph '" << graphName << "': consumer '"
                           << *consumer << "' is not a known consumer kind";
    // An effects-only graph has no reader at all, so it may keep any number of
    // outputs (including none). Every other consumer reads exactly one.
    if (*consumer != "effects" && getOutputs().size() != 1)
      return emitOpError() << "graph '" << graphName
                           << "': a consumer reads exactly one output, the "
                              "graph has "
                           << getOutputs().size();
  }
  if (auto list = getConsumerList()) {
    const auto consumer = getConsumer();
    if (!consumer || (*consumer != "argmax" && *consumer != "sample_select"))
      return emitOpError() << "graph '" << graphName
                           << "': consumer_list needs a selecting consumer "
                              "(argmax or sample_select)";
    if (*list <= 0)
      return emitOpError() << "graph '" << graphName
                           << "': consumer_list must be positive";
  }

  // 1. The tensor table: every entry is a #boom.tensor_desc and the ids are
  //    unique, so an id identifies exactly one tensor.
  TensorTable table;
  for (Attribute entry : getTensors()) {
    auto desc = llvm::dyn_cast<TensorDescAttr>(entry);
    if (!desc)
      return emitOpError() << "graph '" << graphName
                           << "': tensor table entry " << entry
                           << " is not a #boom.tensor_desc";
    if (!table.try_emplace(desc.getId(), desc).second)
      return emitOpError() << "graph '" << graphName << "': tensor id "
                           << desc.getId() << " appears twice in the table";
  }

  auto lookup = [&](int64_t id) -> std::optional<TensorDescAttr> {
    auto it = table.find(id);
    if (it == table.end())
      return std::nullopt;
    return it->second;
  };

  // 2. The graph's input/output id lists name tensors in the table, and those
  //    tensors carry the matching flag. That flag is what the memory planner
  //    reads (planner/memory_planner.cpp:103), so a list entry without it would
  //    be a disagreement about whether the buffer is externally owned.
  for (int64_t id : getInputs()) {
    auto desc = lookup(id);
    if (!desc)
      return emitOpError() << "graph '" << graphName << "': input tensor id "
                           << id << " is not in the tensor table";
    if (!desc->getIsInput())
      return emitOpError()
             << "graph '" << graphName << "': id " << id
             << " is listed as a graph input but its table entry does not set "
                "is_input";
  }
  for (int64_t id : getOutputs()) {
    auto desc = lookup(id);
    if (!desc)
      return emitOpError() << "graph '" << graphName << "': output tensor id "
                           << id << " is not in the tensor table";
    if (!desc->getIsOutput())
      return emitOpError()
             << "graph '" << graphName << "': id " << id
             << " is listed as a graph output but its table entry does not set "
                "is_output";
  }

  mlir::Block &entry = getBody().front();

  // A value's type against its tensor table entry. This is the shape/dtype
  // consistency check; the entry is authoritative for everything a type cannot
  // say.
  auto checkAgainstTable = [&](Type type, int64_t id,
                               const TensorDescAttr &desc) -> mlir::LogicalResult {
    if (auto tensor = llvm::dyn_cast<TensorType>(type)) {
      if (tensor.getShape() != desc.getShape())
        return emitOpError() << "graph '" << graphName << "': tensor id " << id
                             << " is typed " << type
                             << " but the tensor table records the shape "
                             << desc.getShape();
      if (tensor.getDtype() != desc.getDtype())
        return emitOpError() << "graph '" << graphName << "': tensor id " << id
                             << " is typed " << type
                             << " but the tensor table records the dtype "
                             << desc.getDtype();
      return mlir::success();
    }
    // A quantized layout. Its table entry describes the buffer that holds it,
    // whose element type is float32 and whose shape is the logical shape (see
    // quantize_once_pass, planner/rewrites.cpp:111-120: the q8_1 tensor is
    // declared as an f32 intermediate of the input's shape and only the CUDA
    // kernels interpret the bytes as q8_1).
    if (!isBoomValueType(type))
      return emitOpError() << "graph '" << graphName << "': tensor id " << id
                           << " has the type " << type
                           << ", which is not a Boom value type";
    if (desc.getDtype() != "float32")
      return emitOpError() << "graph '" << graphName << "': tensor id " << id
                           << " holds a " << boomQuantFormatName(type)
                           << " layout, but its tensor table entry has dtype "
                           << desc.getDtype() << " (expected float32)";
    if (desc.getShape() != boomValueShape(type))
      return emitOpError() << "graph '" << graphName << "': tensor id " << id
                           << " holds a " << boomQuantFormatName(type)
                           << " layout of shape " << boomValueShape(type)
                           << ", but the tensor table records the shape "
                           << desc.getShape();
    return mlir::success();
  };

  // 3. The nodes' results, first: a tensor produced by a node cannot be a free
  //    variable, so the block arguments cannot be checked until every
  //    `result_ids` has been read.
  llvm::DenseSet<int64_t> produced;
  for (Operation &op : entry) {
    if (op.getName().getDialectNamespace() != "boom")
      return op.emitOpError() << "graph '" << graphName
                              << "' contains a non-Boom operation";
    auto resultIds = op.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    if (!resultIds)
      return op.emitOpError() << "has no result_ids";
    if (resultIds.size() != op.getNumResults())
      return op.emitOpError()
             << "has " << op.getNumResults() << " results but result_ids lists "
             << resultIds.size() << " tensor ids";
    for (int64_t id : resultIds.asArrayRef()) {
      if (!table.count(id))
        return op.emitOpError() << "result id " << id
                                << " is not in the tensor table";
      if (!produced.insert(id).second)
        return op.emitOpError() << "tensor id " << id
                                << " is a result of two nodes";
    }
  }

  // 4. The block arguments are the free variables in ascending id order,
  //    followed by one `!boom.kv` handle per cache layer the graph touches, in
  //    ascending layer order, then one `!boom.state` handle per recurrent state
  //    the graph updates, in ascending index order. A handle is not a tensor —
  //    it has no table entry — so a block argument is the only place it can be
  //    defined.
  llvm::SmallVector<int64_t> freeIds;
  for (const auto &[id, desc] : table)
    if (!produced.count(id))
      freeIds.push_back(id);
  llvm::sort(freeIds);

  if (entry.getNumArguments() < freeIds.size())
    return emitOpError() << "graph '" << graphName << "': the body has "
                         << entry.getNumArguments() << " block arguments but "
                         << freeIds.size()
                         << " tensors in the table are not produced by a node";

  llvm::DenseMap<Value, int64_t> tensorOf;
  for (auto [index, id] : llvm::enumerate(freeIds)) {
    Value arg = entry.getArgument(index);
    if (llvm::isa<KvType, StateType>(arg.getType()))
      return emitOpError()
             << "graph '" << graphName << "': block argument " << index
             << " is a handle, but the first " << freeIds.size()
             << " arguments must be the graph's free tensor variables";
    if (llvm::failed(checkAgainstTable(arg.getType(), id, table[id])))
      return mlir::failure();
    tensorOf[arg] = id;
  }

  llvm::DenseMap<Value, int64_t> kvLayerOf;
  llvm::DenseMap<Value, int64_t> stateIndexOf;
  int64_t previousLayer = -1;
  int64_t previousState = -1;
  bool sawStateHandle = false;
  for (size_t index = freeIds.size(); index < entry.getNumArguments();
       ++index) {
    Value arg = entry.getArgument(index);
    if (auto kv = llvm::dyn_cast<KvType>(arg.getType())) {
      if (sawStateHandle)
        return emitOpError()
               << "graph '" << graphName << "': block argument " << index
               << " is a KV cache handle after a state handle; the cache "
                  "handles come first";
      if (kv.getLayer() <= previousLayer)
        return emitOpError()
               << "graph '" << graphName << "': the KV cache handles are in "
               << "strict ascending layer order, but layer " << kv.getLayer()
               << " follows layer " << previousLayer;
      previousLayer = kv.getLayer();
      kvLayerOf[arg] = kv.getLayer();
      continue;
    }
    auto state = llvm::dyn_cast<StateType>(arg.getType());
    if (!state)
      return emitOpError()
             << "graph '" << graphName << "': block argument " << index
             << " is typed " << arg.getType() << ", but every argument after "
             << "the " << freeIds.size()
             << " free tensor variables must be a !boom.kv or !boom.state "
                "handle";
    sawStateHandle = true;
    if (state.getIndex() <= previousState)
      return emitOpError()
             << "graph '" << graphName << "': the state handles are in strict "
                "ascending index order, but state "
             << state.getIndex() << " follows state " << previousState;
    previousState = state.getIndex();
    stateIndexOf[arg] = state.getIndex();
  }

  // A graph input is fed from outside, so no node may produce it.
  for (int64_t id : getInputs())
    if (produced.count(id))
      return emitOpError() << "graph '" << graphName << "': tensor id " << id
                           << " is a graph input but is also a node's result";

  // 5. Walk the nodes in body order: operands, attributes, quant, shapes.
  for (Operation &op : entry) {
    const llvm::StringRef opName =
        op.getName().getStringRef().drop_front(llvm::StringRef("boom.").size());

    // 5a. Operands resolve to tensor ids, and their types agree with the table.
    //     A `!boom.kv` operand is the cache handle: only the three
    //     cache-touching ops may carry one, it is their last operand, and it
    //     names exactly the layer the op's attributes select. A `!boom.state`
    //     operand follows the same three rules, with the node's `state`
    //     attribute as the key.
    bool sawKvHandle = false;
    bool sawStateHandle = false;
    for (auto [index, operand] : llvm::enumerate(op.getOperands())) {
      if (auto kv = llvm::dyn_cast<KvType>(operand.getType())) {
        if (!carriesKvHandle(op))
          return op.emitOpError()
                 << "reads a " << kv << " cache handle, but it does not access "
                    "the KV cache";
        if (sawKvHandle)
          return op.emitOpError() << "reads more than one KV cache handle";
        if (index + 1 != op.getNumOperands() &&
            !(index + 2 == op.getNumOperands() &&
              llvm::isa<StateType>(op.getOperand(index + 1).getType())))
          return op.emitOpError()
                 << "carries its KV cache handle at operand " << index
                 << ", but it must be the last operand (or precede the "
                    "trailing state handle)";
        sawKvHandle = true;
        auto layerIt = kvLayerOf.find(operand);
        if (layerIt == kvLayerOf.end())
          return op.emitOpError()
                 << "reads a KV cache handle that is not one of the graph's "
                    "block arguments";
        auto sourceAttr = op.getAttrOfType<mlir::IntegerAttr>("kv_source_layer");
        const llvm::StringRef layerAttr = sourceAttr ? "kv_source_layer" : "layer";
        auto named = sourceAttr ? sourceAttr
                                : op.getAttrOfType<mlir::IntegerAttr>("layer");
        if (!named)
          return op.emitOpError()
                 << "reads a KV cache handle without a `layer` or "
                    "`kv_source_layer` attribute to check it against";
        if (layerIt->second != named.getInt())
          return op.emitOpError()
                 << "reads layer " << layerIt->second
                 << "'s KV cache handle, but its `" << layerAttr
                 << "` attribute names layer " << named.getInt();
        continue;
      }
      if (auto state = llvm::dyn_cast<StateType>(operand.getType())) {
        if (!carriesStateHandle(op))
          return op.emitOpError()
                 << "reads a " << state
                 << " state handle, but it does not update a recurrent state";
        if (sawStateHandle)
          return op.emitOpError() << "reads more than one state handle";
        if (index + 1 != op.getNumOperands())
          return op.emitOpError()
                 << "carries its state handle at operand " << index
                 << ", but it must be the last operand";
        sawStateHandle = true;
        auto stateIt = stateIndexOf.find(operand);
        if (stateIt == stateIndexOf.end())
          return op.emitOpError()
                 << "reads a state handle that is not one of the graph's "
                    "block arguments";
        auto named = nodeAttrInt(op, "state");
        if (!named)
          return op.emitOpError()
                 << "reads a state handle without a `state` attribute to check "
                    "it against";
        if (stateIt->second != *named)
          return op.emitOpError()
                 << "reads state " << stateIt->second
                 << "'s handle, but its `state` attribute names state "
                 << *named;
        continue;
      }
      auto it = tensorOf.find(operand);
      if (it == tensorOf.end())
        return op.emitOpError()
               << "reads a value that is neither a block argument nor a result "
                  "of an earlier node";
      if (llvm::failed(checkAgainstTable(operand.getType(), it->second,
                                         table[it->second])))
        return mlir::failure();
    }
    if (carriesKvHandle(op) && !sawKvHandle)
      return op.emitOpError()
             << "accesses the KV cache but carries no !boom.kv handle operand";
    if (carriesStateHandle(op) && !sawStateHandle)
      return op.emitOpError()
             << "updates a recurrent state but carries no !boom.state handle "
                "operand";

    // 5b. `node_attrs` is an ordered list of #boom.attr with unique names, and
    //     the typed attributes are exactly its int/float subset.
    llvm::SmallVector<NamedAttribute> recorded;
    for (Attribute entryAttr : op.getAttrOfType<mlir::ArrayAttr>("node_attrs")) {
      auto nodeAttr = llvm::dyn_cast<NodeAttr>(entryAttr);
      if (!nodeAttr)
        return op.emitOpError() << "node_attrs entry " << entryAttr
                                << " is not a #boom.attr";
      for (const NamedAttribute &prior : recorded)
        if (prior.getName() == nodeAttr.getName())
          return op.emitOpError()
                 << "node_attrs carries '" << nodeAttr.getName() << "' twice";
      recorded.push_back(
          NamedAttribute(mlir::StringAttr::get(op.getContext(),
                                               nodeAttr.getName()),
                         nodeAttr.getValue()));
    }

    llvm::SmallVector<NamedAttribute> expected;
    for (const NamedAttribute &attr : recorded) {
      if (!isBoomTypedAttrName(attr.getName()))
        continue;
      const bool isInteger = llvm::isa<mlir::IntegerAttr>(attr.getValue());
      const bool isFloat = llvm::isa<mlir::FloatAttr>(attr.getValue());
      if (!isInteger && !isFloat)
        return op.emitOpError()
               << "attribute '" << attr.getName()
               << "' is in the dialect's typed vocabulary but its value "
               << attr.getValue() << " is neither an integer nor a float";
      expected.push_back(attr);
    }

    llvm::SmallVector<NamedAttribute> typed = typedNodeAttributes(&op);
    auto byName = [](llvm::SmallVector<NamedAttribute> attrs) {
      llvm::sort(attrs, [](const NamedAttribute &a, const NamedAttribute &b) {
        return a.getName().getValue() < b.getName().getValue();
      });
      return attrs;
    };
    if (byName(expected) != byName(typed))
      return op.emitOpError()
             << "the typed attributes (" << describeAttrs(typed)
             << ") are not the int/float subset of node_attrs ("
             << describeAttrs(expected) << ")";

    // 5c. `ds`: only where a pass reads it, and only as one of the three mmq
    //     activation layouts (rewrites.cpp:564-568, gemma4_plan.cpp:564-568).
    if (auto ds = op.getAttrOfType<mlir::IntegerAttr>("ds")) {
      if (!carriesDs(op.getName().getStringRef()))
        return op.emitOpError() << "carries `ds`, but no `ds`-dependent pass "
                                   "reads it on this op";
      const int64_t value = ds.getInt();
      if (value != -1 && value != 0 && value != 1)
        return op.emitOpError()
               << "has ds = " << value
               << ", which is not one of the three mmq activation layouts "
                  "(-1 none, 0 the 32-element formats, 1 the K-quants)";
    }

    // 5d. Quantized values: one consumer, one kind of producer.
    const bool producesQ8_1 = isQ8_1Producer(op.getName().getStringRef());
    for (Value operand : op.getOperands()) {
      if (llvm::isa<TensorType>(operand.getType()))
        continue;
      // A handle, checked in 5a.
      if (llvm::isa<KvType, StateType>(operand.getType()))
        continue;
      // The ops whose point is a pre-quantized activation.
      if ((readsQ8_1FirstOperand(opName) || isQ8ActivationRegion(&op)) &&
          operand == op.getOperand(0))
        continue;
      return op.emitOpError()
             << "reads a " << boomQuantFormatName(operand.getType())
             << " value; only the first operand of boom.quantized_matmul_q8, "
                "boom.matmul_q8_tc or the gate_up_act_q8_1 fused_region may "
                "be quantized";
    }
    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      bool consumedAsQ8_1 = false;
      for (Operation *user : op.getResult(index).getUsers()) {
        const llvm::StringRef userName =
            user->getName().getStringRef().drop_front(
                llvm::StringRef("boom.").size());
        // Only the graph ops carry node operands; a builtin op that happens to
        // read the value (e.g. a terminator) has no operand 0 to compare.
        if ((readsQ8_1FirstOperand(userName) || isQ8ActivationRegion(user)) &&
            user->getNumOperands() > 0 &&
            user->getOperand(0) == op.getResult(index))
          consumedAsQ8_1 = true;
      }

      if (consumedAsQ8_1 && !llvm::isa<Q8_1Type>(type))
        return op.emitOpError()
               << "result " << index << " feeds a q8_1-consuming matmul "
               << "but is typed " << type << " instead of !boom.q8_1";
      if (consumedAsQ8_1 && !producesQ8_1)
        return op.emitOpError() << "produces the q8_1 activation a q8_1-consuming "
                                   "matmul consumes, but is not an activation "
                                   "quantizer";
      if (!llvm::isa<TensorType>(type) && !producesQ8_1)
        return op.emitOpError()
               << "produces a " << boomQuantFormatName(type)
               << " value, which none of the ops that produce a quantized "
                  "activation is";
    }

    // 5e. Split-KV decode schedule. A decode attention op may state its split
    //     schedule explicitly: `decode_chunk` (keys per split) and
    //     `decode_combine` (how the per-split partials are merged). The only
    //     schedule whose reduction tree is a function of absolute key
    //     positions is a fixed chunk size over absolute boundaries
    //     (chunk index = key position / chunk) merged in ascending chunk index;
    //     the split count then follows the depth. Anything that would make the
    //     tree depend on the total length or the cache capacity — which change
    //     with n_ctx and prefix reuse, and would break batch invariance — is
    //     rejected here rather than left to the backend's discretion.
    auto recordedValue = [&](llvm::StringRef name) -> mlir::Attribute {
      for (const NamedAttribute &attr : recorded)
        if (attr.getName().getValue() == name)
          return attr.getValue();
      return {};
    };
    auto chunkAttr = llvm::dyn_cast_or_null<mlir::IntegerAttr>(
        recordedValue("decode_chunk"));
    auto combineAttr = llvm::dyn_cast_or_null<mlir::StringAttr>(
        recordedValue("decode_combine"));
    if (chunkAttr || combineAttr) {
      if (opName != "attention")
        return op.emitOpError()
               << "carries a split-KV decode schedule, but is not a "
                  "boom.attention";
      if (!chunkAttr || !combineAttr)
        return op.emitOpError()
               << "carries a split-KV decode schedule without both "
                  "`decode_chunk` and `decode_combine`";
      if (chunkAttr.getInt() < 1 || chunkAttr.getInt() > 256)
        return op.emitOpError()
               << "has decode_chunk = " << chunkAttr.getInt()
               << ", which is outside 1..256 keys per split";
      if (combineAttr.getValue() != "chunk_index_asc")
        return op.emitOpError()
               << "has decode_combine = '" << combineAttr.getValue()
               << "', but the only schedule whose reduction tree depends on "
                  "absolute key positions alone is 'chunk_index_asc'";
      for (const NamedAttribute &attr : recorded) {
        const llvm::StringRef name = attr.getName().getValue();
        if (name.starts_with("decode_") && name != "decode_chunk" &&
            name != "decode_combine")
          return op.emitOpError()
                 << "carries the schedule attribute '" << name
                 << "', which the verifier cannot prove position-only";
        if (name == "n_ctx" || name == "capacity" || name == "n_keys" ||
            name == "seq_len" || name == "total_length" ||
            name == "n_chunks" || name == "prefix_length")
          return op.emitOpError()
                 << "carries '" << name
                 << "', which would make the split-KV reduction tree depend "
                    "on the total length or the cache capacity";
      }
    }

    // 5f. Elementwise shapes.
    const llvm::StringRef shapeOpName = op.getName().getStringRef();
    if (isShapePreserving(shapeOpName) && op.getNumOperands() &&
        op.getNumResults() && boomValueShape(op.getOperand(0).getType()) !=
                                  boomValueShape(op.getResult(0).getType()))
      return op.emitOpError()
             << "is shape-preserving but its result is "
             << boomValueShape(op.getResult(0).getType())
             << " while its first operand is "
             << boomValueShape(op.getOperand(0).getType());
    if (isBroadcastShapeOp(shapeOpName) && op.getNumOperands() &&
        op.getNumResults()) {
      std::optional<llvm::SmallVector<int64_t, 4>> shape =
          llvm::to_vector<4>(boomValueShape(op.getOperand(0).getType()));
      for (Value operand : llvm::drop_begin(op.getOperands())) {
        shape = broadcastShapes(*shape, boomValueShape(operand.getType()));
        if (!shape)
          return op.emitOpError()
                 << "has operands whose shapes do not broadcast ("
                 << boomValueShape(op.getOperand(0).getType()) << " vs "
                 << boomValueShape(operand.getType()) << ")";
      }
      if (llvm::ArrayRef<int64_t>(*shape) !=
          boomValueShape(op.getResult(0).getType()))
        return op.emitOpError()
               << "broadcasts its operands to " << *shape
               << " but its result is "
               << boomValueShape(op.getResult(0).getType());
    }

    // 5g. Register this op's results, so the next op's operands resolve.
    auto resultIds = op.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    for (auto [index, id] : llvm::enumerate(resultIds.asArrayRef()))
      tensorOf[op.getResult(index)] = id;
  }

  // 6. The graph's outputs are produced by this graph (or are its inputs).
  for (int64_t id : getOutputs())
    if (!llvm::is_contained(getInputs(), id) && !produced.count(id))
      return emitOpError() << "graph '" << graphName << "': output tensor id "
                           << id << " is produced by no node";

  return mlir::success();
}

//--- the generation program (§10) -------------------------------------------

namespace {

// A value's type against its tensor table entry, for the step's own table. The
// graph verifier states the same rule; this is the same check without the
// graph's free-variable machinery, reported with the step's diagnostics.
mlir::LogicalResult checkStepValue(Operation *step, int64_t id, Type type,
                                   const TensorDescAttr &desc) {
  if (auto tensor = llvm::dyn_cast<TensorType>(type)) {
    if (tensor.getShape() != desc.getShape())
      return step->emitOpError()
             << "tensor id " << id << " is typed " << type
             << " but the tensor table records the shape " << desc.getShape();
    if (tensor.getDtype() != desc.getDtype())
      return step->emitOpError()
             << "tensor id " << id << " is typed " << type
             << " but the tensor table records the dtype " << desc.getDtype();
    return mlir::success();
  }
  if (!isBoomValueType(type))
    return step->emitOpError() << "tensor id " << id << " has the type " << type
                               << ", which is not a Boom value type";
  return mlir::success();
}

bool isArithOp(Operation &op) {
  return op.getName().getDialectNamespace() == "arith";
}

} // namespace

// One decode step: the decode graph's node list inside a region, with the
// position/token/cache as operands instead of an isolated graph's free
// variables. The node-level attribute and quant rules are the graph verifier's;
// a step is checked here for the table/SSA structure the execution needs.
mlir::LogicalResult StepOp::verify() {
  if (mlir::failed(verifyStages(getOperation(), getStages())))
    return mlir::failure();
  // The resolution state, when the step has one: resolveConsumer writes "pre"
  // (a sample_select step still owes finishConsumer's nodes) and "done" marks
  // a step whose loop reader is complete.
  if (auto resolved = getConsumerResolved())
    if (*resolved != "pre" && *resolved != "done")
      return emitOpError() << "consumer_resolved is '" << *resolved
                           << "', which is neither \"pre\" nor \"done\"";
  // 1. The tensor table: unique ids, every entry a #boom.tensor_desc.
  TensorTable table;
  for (Attribute entry : getTensors()) {
    auto desc = llvm::dyn_cast<TensorDescAttr>(entry);
    if (!desc)
      return emitOpError() << "tensor table entry " << entry
                           << " is not a #boom.tensor_desc";
    if (!table.try_emplace(desc.getId(), desc).second)
      return emitOpError() << "tensor id " << desc.getId()
                           << " appears twice in the table";
  }
  auto lookup = [&](int64_t id) -> std::optional<TensorDescAttr> {
    auto it = table.find(id);
    if (it == table.end())
      return std::nullopt;
    return it->second;
  };

  // 2. The input/output id lists name table entries that carry the matching
  //    flag (the memory planner reads those flags).
  for (int64_t id : getInputIds()) {
    auto desc = lookup(id);
    if (!desc)
      return emitOpError() << "input tensor id " << id
                           << " is not in the tensor table";
    if (!desc->getIsInput())
      return emitOpError() << "id " << id
                           << " is listed as an input but its table entry does "
                              "not set is_input";
  }
  for (int64_t id : getOutputIds()) {
    auto desc = lookup(id);
    if (!desc)
      return emitOpError() << "output tensor id " << id
                           << " is not in the tensor table";
    if (!desc->getIsOutput())
      return emitOpError() << "id " << id
                           << " is listed as an output but its table entry does "
                              "not set is_output";
  }

  // 3. One result per output, typed as the output's table entry.
  if (getNumResults() != getOutputIds().size())
    return emitOpError() << "has " << getNumResults() << " results but "
                         << getOutputIds().size() << " outputs";
  for (auto [index, id] : llvm::enumerate(getOutputIds())) {
    const auto desc = lookup(id);
    if (!desc)
      return emitOpError() << "output tensor id " << id
                           << " is not in the tensor table";
    if (llvm::failed(
            checkStepValue(getOperation(), id, getResult(index).getType(), *desc)))
      return mlir::failure();
  }

  if (!llvm::hasSingleElement(getBody()))
    return emitOpError() << "must have exactly one block";
  mlir::Block &block = getBody().front();

  // 4. The body's block arguments repeat the graph convention: the free tensor
  //    variables in ascending id order, then one handle per cache layer in
  //    ascending layer order. The block arguments and the step's operands are
  //    the same values — the step is not an isolated graph.
  llvm::DenseSet<int64_t> produced;
  for (Operation &op : block) {
    if (op.getName().getDialectNamespace() != "boom")
      return op.emitOpError() << "step contains a non-Boom operation";
    auto resultIds = op.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    if (!resultIds)
      return op.emitOpError() << "has no result_ids";
    if (resultIds.size() != op.getNumResults())
      return op.emitOpError() << "has " << op.getNumResults()
                              << " results but result_ids lists "
                              << resultIds.size() << " tensor ids";
    for (int64_t id : resultIds.asArrayRef()) {
      if (!table.count(id))
        return op.emitOpError() << "result id " << id
                                << " is not in the tensor table";
      if (!produced.insert(id).second)
        return op.emitOpError() << "tensor id " << id
                                << " is a result of two nodes";
    }
  }

  llvm::SmallVector<int64_t> freeIds;
  for (const auto &[id, desc] : table)
    if (!produced.count(id))
      freeIds.push_back(id);
  llvm::sort(freeIds);

  if (block.getNumArguments() < freeIds.size())
    return emitOpError() << "the body has " << block.getNumArguments()
                         << " block arguments but " << freeIds.size()
                         << " tensors in the table are not produced by a node";
  if (block.getNumArguments() != getNumOperands())
    return emitOpError()
           << "has " << getNumOperands() << " operands but its body has "
           << block.getNumArguments()
           << " block arguments; a step's operands are its block arguments";

  llvm::DenseMap<Value, int64_t> tensorOf;
  for (auto [index, id] : llvm::enumerate(freeIds)) {
    Value arg = block.getArgument(index);
    if (llvm::isa<KvType, StateType>(arg.getType()))
      return emitOpError() << "block argument " << index
                           << " is a handle, but the first " << freeIds.size()
                           << " arguments must be the free tensor variables";
    if (llvm::failed(checkStepValue(getOperation(), id, arg.getType(), table[id])))
      return mlir::failure();
    tensorOf[arg] = id;
  }

  llvm::DenseMap<Value, int64_t> kvLayerOf;
  llvm::DenseMap<Value, int64_t> stateIndexOf;
  int64_t previousLayer = -1;
  int64_t previousState = -1;
  bool sawStateHandle = false;
  for (size_t index = freeIds.size(); index < block.getNumArguments();
       ++index) {
    Value arg = block.getArgument(index);
    if (auto kv = llvm::dyn_cast<KvType>(arg.getType())) {
      if (sawStateHandle)
        return emitOpError()
               << "block argument " << index
               << " is a KV cache handle after a state handle; the cache "
                  "handles come first";
      if (kv.getLayer() <= previousLayer)
        return emitOpError() << "the KV cache handles are in strict ascending "
                                "layer order, but layer "
                             << kv.getLayer() << " follows layer "
                             << previousLayer;
      previousLayer = kv.getLayer();
      kvLayerOf[arg] = kv.getLayer();
      continue;
    }
    auto state = llvm::dyn_cast<StateType>(arg.getType());
    if (!state)
      return emitOpError() << "block argument " << index << " is typed "
                           << arg.getType() << ", but every argument after the "
                           << freeIds.size()
                           << " free tensor variables must be a !boom.kv or "
                              "!boom.state handle";
    sawStateHandle = true;
    if (state.getIndex() <= previousState)
      return emitOpError() << "the state handles are in strict ascending index "
                              "order, but state "
                           << state.getIndex() << " follows state "
                           << previousState;
    previousState = state.getIndex();
    stateIndexOf[arg] = state.getIndex();
  }

  // The operands and the block arguments agree, one for one: a step's body is
  // bound to the loop's SSA values, not to anything outside.
  for (auto [index, arg] : llvm::enumerate(block.getArguments()))
    if (arg.getType() != getOperand(index).getType())
      return emitOpError() << "block argument " << index << " is typed "
                           << arg.getType() << " but operand " << index
                           << " is typed " << getOperand(index).getType();

  // 5. Walk the nodes: every operand resolves to a block argument or an earlier
  //    node's result, and a handle operand obeys its op's handle rule.
  for (Operation &op : block) {
    bool sawKvHandle = false;
    bool sawStateHandle = false;
    for (auto [index, operand] : llvm::enumerate(op.getOperands())) {
      if (auto kv = llvm::dyn_cast<KvType>(operand.getType())) {
        if (!carriesKvHandle(op))
          return op.emitOpError()
                 << "reads a " << kv
                 << " cache handle, but it does not access the KV cache";
        if (sawKvHandle)
          return op.emitOpError() << "reads more than one KV cache handle";
        if (index + 1 != op.getNumOperands() &&
            !(index + 2 == op.getNumOperands() &&
              llvm::isa<StateType>(op.getOperand(index + 1).getType())))
          return op.emitOpError() << "carries its KV cache handle at operand "
                                  << index
                                  << ", but it must be the last operand (or "
                                     "precede the trailing state handle)";
        sawKvHandle = true;
        auto layerIt = kvLayerOf.find(operand);
        if (layerIt == kvLayerOf.end())
          return op.emitOpError()
                 << "reads a KV cache handle that is not one of the step's "
                    "block arguments";
        auto sourceAttr = op.getAttrOfType<mlir::IntegerAttr>("kv_source_layer");
        auto named = sourceAttr ? sourceAttr
                                : op.getAttrOfType<mlir::IntegerAttr>("layer");
        if (!named)
          return op.emitOpError()
                 << "reads a KV cache handle without a `layer` or "
                    "`kv_source_layer` attribute to check it against";
        if (layerIt->second != named.getInt())
          return op.emitOpError() << "reads layer " << layerIt->second
                                  << "'s KV cache handle, but its attribute "
                                     "names layer "
                                  << named.getInt();
        continue;
      }
      if (auto state = llvm::dyn_cast<StateType>(operand.getType())) {
        if (!carriesStateHandle(op))
          return op.emitOpError()
                 << "reads a " << state
                 << " state handle, but it does not update a recurrent state";
        if (sawStateHandle)
          return op.emitOpError() << "reads more than one state handle";
        if (index + 1 != op.getNumOperands())
          return op.emitOpError() << "carries its state handle at operand "
                                  << index << ", but it must be the last operand";
        sawStateHandle = true;
        auto stateIt = stateIndexOf.find(operand);
        if (stateIt == stateIndexOf.end())
          return op.emitOpError()
                 << "reads a state handle that is not one of the step's block "
                    "arguments";
        auto named = nodeAttrInt(op, "state");
        if (!named)
          return op.emitOpError()
                 << "reads a state handle without a `state` attribute to check "
                    "it against";
        if (stateIt->second != *named)
          return op.emitOpError() << "reads state " << stateIt->second
                                  << "'s handle, but its `state` attribute "
                                     "names state "
                                  << *named;
        continue;
      }
      auto it = tensorOf.find(operand);
      if (it == tensorOf.end())
        return op.emitOpError()
               << "reads a value that is neither a block argument nor a result "
                  "of an earlier node";
      if (llvm::failed(checkStepValue(&op, it->second, operand.getType(),
                                      table[it->second])))
        return mlir::failure();
    }
    if (carriesKvHandle(op) && !sawKvHandle)
      return op.emitOpError()
             << "accesses the KV cache but carries no !boom.kv handle operand";
    if (carriesStateHandle(op) && !sawStateHandle)
      return op.emitOpError()
             << "updates a recurrent state but carries no !boom.state handle "
                "operand";

    auto resultIds = op.getAttrOfType<mlir::DenseI64ArrayAttr>("result_ids");
    for (auto [index, id] : llvm::enumerate(resultIds.asArrayRef()))
      tensorOf[op.getResult(index)] = id;
  }

  // 6. The outputs are computed by this step: a loop that yields its own input
  //    would be a decode step that decoded nothing.
  for (int64_t id : getOutputIds())
    if (!produced.count(id))
      return emitOpError() << "output tensor id " << id
                           << " is produced by no node";

  return mlir::success();
}

// The prefill call: value operands, then the cache handles it fills, then the
// recurrent state handles it updates — the graph body's block-argument order.
mlir::LogicalResult PrefillOp::verify() {
  if (getGraphName().empty())
    return emitOpError() << "names no prefill graph";
  bool sawKvHandle = false;
  bool sawStateHandle = false;
  int64_t previousLayer = -1;
  int64_t previousState = -1;
  for (auto [index, operand] : llvm::enumerate(getInputs())) {
    if (auto kv = llvm::dyn_cast<KvType>(operand.getType())) {
      if (sawStateHandle)
        return emitOpError()
               << "operand " << index
               << " is a KV cache handle after a state handle; the cache "
                  "handles come first";
      if (kv.getLayer() <= previousLayer)
        return emitOpError() << "the KV cache handles are in strict ascending "
                                "layer order, but layer "
                             << kv.getLayer() << " follows layer "
                             << previousLayer;
      previousLayer = kv.getLayer();
      sawKvHandle = true;
      continue;
    }
    if (auto state = llvm::dyn_cast<StateType>(operand.getType())) {
      sawStateHandle = true;
      if (state.getIndex() <= previousState)
        return emitOpError() << "the state handles are in strict ascending "
                                "index order, but state "
                             << state.getIndex() << " follows state "
                             << previousState;
      previousState = state.getIndex();
      continue;
    }
    if (!isBoomValueType(operand.getType()))
      return emitOpError() << "operand " << index << " is typed "
                           << operand.getType() << ", which is neither a Boom "
                           << "value nor a cache or state handle";
    if (sawKvHandle || sawStateHandle)
      return emitOpError()
             << "operand " << index
             << " is a value after a handle; the handles come last";
  }
  return mlir::success();
}

// The sampling op: the logits and the chosen token are Boom values, and the
// sampling attributes (when present) are in range. The result's shape is the
// sampler's — the argmax collapses it — so only the value kind is checked.
mlir::LogicalResult SampleOp::verify() {
  if (!isBoomValueType(getLogits().getType()))
    return emitOpError() << "logits are typed " << getLogits().getType()
                         << ", which is not a Boom value";
  if (!isBoomValueType(getToken().getType()))
    return emitOpError() << "the token is typed " << getToken().getType()
                         << ", which is not a Boom value";
  if (auto t = getTemperature())
    if (!(t->convertToDouble() > 0.0))
      return emitOpError() << "temperature must be positive";
  if (auto k = getTopK())
    if (*k == 0)
      return emitOpError() << "top_k must be positive";
  if (auto p = getTopP())
    if (!(p->convertToDouble() > 0.0) || p->convertToDouble() > 1.0)
      return emitOpError() << "top_p must be in (0, 1]";
  if (auto n = getAllowedList())
    if (*n <= 0)
      return emitOpError() << "allowed_list must be positive";
  return mlir::success();
}

// The verify step's row budget. The planner's resident verify kernels are
// built for at most this many query rows (planner::kMaxVerifyRows, the device
// token slot's size); a draft of k tokens needs k+1 rows.
constexpr int64_t kVerifyRowCap = 64;

// The draft node: a named strategy and a proposal cap inside the verify step's
// row budget. The draft array's last dimension is the cap — that is what the
// executor allocates for a proposal.
mlir::LogicalResult DraftOp::verify() {
  if (getStrategy().empty())
    return emitOpError() << "names no drafting strategy";
  const int64_t k = getMaxDrafts();
  if (k <= 0 || k + 1 > kVerifyRowCap)
    return emitOpError() << "max_drafts must be in [1, " << (kVerifyRowCap - 1)
                         << "]: k drafts take k+1 verify rows, at most "
                         << kVerifyRowCap;
  if (getDrafts().size() != 1)
    return emitOpError() << "produces one draft array, but has "
                         << getDrafts().size() << " draft results";
  const auto shape = boomValueShape(getDrafts().front().getType());
  if (!shape.empty() && shape.back() != k)
    return emitOpError() << "the draft array is shaped " << shape
                         << " but max_drafts is " << k;
  return mlir::success();
}

// The verify node: a named graph, a row budget at least two (one row is the
// plain step) and a row array sized to it. Its operands are the feed's Boom
// values and then the cache handles, in ascending layer order — the same
// convention the prefill call follows.
mlir::LogicalResult VerifyOp::verify() {
  if (getGraphName().empty())
    return emitOpError() << "names no verify graph";
  const int64_t rows = getMaxRows();
  if (rows <= 1 || rows > kVerifyRowCap)
    return emitOpError() << "max_rows must be in [2, " << kVerifyRowCap << "]";
  if (getRows().size() != 1)
    return emitOpError() << "produces one row array, but has "
                         << getRows().size() << " row results";
  const auto shape = boomValueShape(getRows().front().getType());
  if (!shape.empty() && shape.back() != rows)
    return emitOpError() << "the row array is shaped " << shape
                         << " but max_rows is " << rows;

  bool sawKvHandle = false;
  bool sawStateHandle = false;
  int64_t previousLayer = -1;
  int64_t previousState = -1;
  for (auto [index, operand] : llvm::enumerate(getInputs())) {
    if (auto kv = llvm::dyn_cast<KvType>(operand.getType())) {
      if (sawStateHandle)
        return emitOpError()
               << "operand " << index
               << " is a KV cache handle after a state handle; the cache "
                  "handles come first";
      if (kv.getLayer() <= previousLayer)
        return emitOpError() << "the KV cache handles are in strict ascending "
                                "layer order, but layer "
                             << kv.getLayer() << " follows layer "
                             << previousLayer;
      previousLayer = kv.getLayer();
      sawKvHandle = true;
      continue;
    }
    if (auto state = llvm::dyn_cast<StateType>(operand.getType())) {
      sawStateHandle = true;
      if (state.getIndex() <= previousState)
        return emitOpError() << "the state handles are in strict ascending "
                                "index order, but state "
                             << state.getIndex() << " follows state "
                             << previousState;
      previousState = state.getIndex();
      continue;
    }
    if (!isBoomValueType(operand.getType()))
      return emitOpError() << "operand " << index << " is typed "
                           << operand.getType()
                           << ", which is neither a Boom value nor a cache or "
                              "state handle";
    if (sawKvHandle || sawStateHandle)
      return emitOpError()
             << "operand " << index
             << " is a value after a handle; the handles come last";
  }
  if (!sawKvHandle)
    return emitOpError() << "takes no KV cache handle, but a verify step "
                            "appends its rows to the cache";
  return mlir::success();
}

// The accept node: the draft array, the plain step's token and the verifier
// rows in, the accepted run and its accepted count out. It touches no cache
// handle itself (the verify step wrote the rows; accept only decides how many
// are live), so every operand is a Boom value and the run is non-empty. The
// operand record is one variadic group, so the arity check is the structure
// check: at least the draft array and the rows.
mlir::LogicalResult AcceptOp::verify() {
  if (getInputs().size() < 2)
    return emitOpError() << "takes a draft array and verifier rows";
  if (getTokens().empty())
    return emitOpError() << "produces no accepted tokens";
  for (auto [index, operand] : llvm::enumerate(getOperands()))
    if (!isBoomValueType(operand.getType()))
      return emitOpError() << "operand " << index << " is typed "
                           << operand.getType()
                           << ", which is not a Boom value";
  if (auto n = getAllowedList())
    if (*n <= 0)
      return emitOpError() << "allowed_list must be positive";
  return mlir::success();
}

// The position increment: `delta` is the per-iteration advance when no dynamic
// `by` operand is given.
mlir::LogicalResult PosIncOp::verify() {
  if (getDelta() < 1)
    return emitOpError() << "delta must be positive";
  return mlir::success();
}

// What a loop op that reads a step result says the step's consumer is
// (design §2.1): the consumer kind the reader implies and the runtime list it
// ranges over, when it carries one.
struct StepReaderDesc {
  mlir::Operation *op = nullptr;
  llvm::StringRef consumer;
  std::optional<int64_t> list;
};

static std::optional<StepReaderDesc> stepReaderOf(mlir::Operation *op) {
  if (auto sample = llvm::dyn_cast<SampleOp>(op)) {
    StepReaderDesc reader;
    reader.op = op;
    reader.consumer = sample.getStochastic() ? "sample_select" : "argmax";
    if (auto list = sample.getAllowedList())
      reader.list = *list;
    return reader;
  }
  if (auto accept = llvm::dyn_cast<AcceptOp>(op)) {
    StepReaderDesc reader;
    reader.op = op;
    reader.consumer = "argmax";
    if (auto list = accept.getAllowedList())
      reader.list = *list;
    return reader;
  }
  return std::nullopt;
}

static std::string stepReaderListText(std::optional<int64_t> list) {
  if (!list)
    return "no runtime list";
  return "a runtime list of " + std::to_string(*list) + " ids";
}

// The program: a prefill call, then a while loop carrying (token, position,
// emitted count) whose body is exactly one step, one sample, one emit and one
// stop check, and whose continuation advances the position. The speculative
// form replaces the sample with draft / verify / accept and advances by the
// accepted run's length.
mlir::LogicalResult ProgramOp::verify() {
  if (!llvm::hasSingleElement(getBody()))
    return emitOpError() << "must have exactly one block";
  mlir::Block &block = getBody().front();

  // The body's arguments: Boom values, then the cache handles in ascending
  // layer order, then the state handles in ascending index order (the same
  // convention the graph body follows).
  bool sawKvHandle = false;
  bool sawStateHandle = false;
  int64_t previousLayer = -1;
  int64_t previousState = -1;
  for (auto [index, arg] : llvm::enumerate(block.getArguments())) {
    if (auto kv = llvm::dyn_cast<KvType>(arg.getType())) {
      if (sawStateHandle)
        return emitOpError()
               << "block argument " << index
               << " is a KV cache handle after a state handle; the cache "
                  "handles come first";
      if (kv.getLayer() <= previousLayer)
        return emitOpError() << "the KV cache handles are in strict ascending "
                                "layer order, but layer "
                             << kv.getLayer() << " follows layer "
                             << previousLayer;
      previousLayer = kv.getLayer();
      sawKvHandle = true;
      continue;
    }
    if (auto state = llvm::dyn_cast<StateType>(arg.getType())) {
      sawStateHandle = true;
      if (state.getIndex() <= previousState)
        return emitOpError() << "the state handles are in strict ascending "
                                "index order, but state "
                             << state.getIndex() << " follows state "
                             << previousState;
      previousState = state.getIndex();
      continue;
    }
    if (!isBoomValueType(arg.getType()))
      return emitOpError() << "block argument " << index << " is typed "
                           << arg.getType()
                           << ", which is neither a Boom value nor a cache or "
                              "state handle";
    if (sawKvHandle || sawStateHandle)
      return emitOpError() << "block argument " << index
                           << " is a value after a handle; the handles come "
                              "last";
  }

  Operation *prefill = nullptr;
  mlir::scf::WhileOp loop;
  bool sawLoop = false;
  for (Operation &op : block) {
    if (auto p = llvm::dyn_cast<PrefillOp>(&op)) {
      if (prefill)
        return emitOpError() << "holds more than one boom.prefill";
      if (sawLoop)
        return emitOpError() << "its boom.prefill follows the decode loop";
      prefill = &op;
      continue;
    }
    if (auto w = llvm::dyn_cast<mlir::scf::WhileOp>(&op)) {
      if (sawLoop)
        return emitOpError() << "holds more than one decode loop";
      sawLoop = true;
      loop = w;
      continue;
    }
    // The loop's initial counter, and whatever else arith state the program
    // threads into it.
    if (isArithOp(op))
      continue;
    return op.emitOpError()
           << "a boom.program body holds one boom.prefill and one scf.while";
  }
  if (!prefill)
    return emitOpError() << "holds no boom.prefill";
  if (!loop)
    return emitOpError() << "holds no decode loop (scf.while)";

  if (!llvm::hasSingleElement(loop.getBefore()) ||
      !llvm::hasSingleElement(loop.getAfter()))
    return loop.emitOpError() << "must have one block in each region";

  // The loop body: one step, then the sample/emit/stop-check chain (the plain
  // loop) or the draft/verify/accept chain (the speculative one); the
  // continuation advances the position.
  StepOp step;
  SampleOp sample;
  DraftOp draft;
  VerifyOp verify;
  AcceptOp accept;
  EmitOp emit;
  StopCheckOp stop;
  int64_t atDraft = -1, atStep = -1, atSample = -1, atVerify = -1;
  int64_t atAccept = -1, atEmit = -1, atStop = -1;
  for (auto [index, op] : llvm::enumerate(loop.getBeforeBody()->getOperations())) {
    const int64_t at = int64_t(index);
    if (auto s = llvm::dyn_cast<DraftOp>(&op)) {
      if (draft) return op.emitOpError() << "the loop body holds more than one draft";
      draft = s;
      atDraft = at;
    } else if (auto s = llvm::dyn_cast<StepOp>(&op)) {
      if (step) return op.emitOpError() << "the loop body holds more than one step";
      step = s;
      atStep = at;
    } else if (auto s = llvm::dyn_cast<SampleOp>(&op)) {
      if (sample) return op.emitOpError() << "the loop body holds more than one sample";
      sample = s;
      atSample = at;
    } else if (auto s = llvm::dyn_cast<VerifyOp>(&op)) {
      if (verify) return op.emitOpError() << "the loop body holds more than one verify";
      verify = s;
      atVerify = at;
    } else if (auto s = llvm::dyn_cast<AcceptOp>(&op)) {
      if (accept) return op.emitOpError() << "the loop body holds more than one accept";
      accept = s;
      atAccept = at;
    } else if (auto e = llvm::dyn_cast<EmitOp>(&op)) {
      if (emit) return op.emitOpError() << "the loop body holds more than one emit";
      emit = e;
      atEmit = at;
    } else if (auto s = llvm::dyn_cast<StopCheckOp>(&op)) {
      if (stop) return op.emitOpError() << "the loop body holds more than one stop check";
      stop = s;
      atStop = at;
    } else if (op.getName().getDialectNamespace() == "boom") {
      return op.emitOpError()
             << "a decode loop body holds a step, a sample, an emit and a stop "
                "check (or, speculatively, a draft, a verify and an accept in "
                "place of the sample), and no other Boom op";
    }
  }
  if (!step)
    return loop.emitOpError() << "its body holds no boom.step";
  if (!emit)
    return loop.emitOpError() << "its body holds no boom.emit";
  if (!stop)
    return loop.emitOpError() << "its body holds no boom.stop_check";

  // The speculative body is all of draft, verify and accept or none of them:
  // the step it keeps is the k == 0 fallback the executor runs instead of a
  // zero-row verify.
  const bool speculative = draft || verify || accept;
  if (speculative) {
    if (!draft || !verify || !accept)
      return loop.emitOpError()
             << "its speculative body holds a draft, a verify, an accept and "
                "the plain step they fall back to, not a subset";
    if (sample)
      return loop.emitOpError()
             << "its speculative body samples nothing; accept keeps the "
                "verifier's token";
    if (!(atDraft < atStep && atStep < atVerify && atVerify < atAccept &&
          atAccept < atEmit && atEmit < atStop))
      return loop.emitOpError()
             << "the draft, step, verify, accept, emit and stop check are out "
                "of order";
  } else {
    if (!sample)
      return loop.emitOpError() << "its body holds no boom.sample";
    if (!(atStep < atSample && atSample < atEmit && atEmit < atStop))
      return loop.emitOpError()
             << "the step, sample, emit and stop check are out of order";
  }

  // The step's consumer is what its loop reader says it is (design §2.1). A
  // step result read by two readers that imply different consumers, or the
  // same consumer over different runtime lists, has no single answer and is
  // rejected here rather than resolved by an arbitrary choice later.
  for (auto [index, result] : llvm::enumerate(step.getResults())) {
    std::optional<StepReaderDesc> first;
    for (mlir::Operation *user : result.getUsers()) {
      const std::optional<StepReaderDesc> reader = stepReaderOf(user);
      if (!reader)
        continue;
      if (!first) {
        first = reader;
        continue;
      }
      if (reader->consumer != first->consumer)
        return step.emitOpError()
               << "result " << index << " is read by "
               << first->op->getName() << " as '" << first->consumer
               << "' and by " << reader->op->getName() << " as '"
               << reader->consumer << "'; the two readings disagree";
      if (reader->list != first->list)
        return step.emitOpError()
               << "result " << index << " is read by "
               << first->op->getName() << " over "
               << stepReaderListText(first->list) << " and by "
               << reader->op->getName() << " over "
               << stepReaderListText(reader->list)
               << "; the two readings disagree";
    }
  }

  PosIncOp posInc;
  for (Operation &op : loop.getAfterBody()->getOperations()) {
    if (auto p = llvm::dyn_cast<PosIncOp>(&op)) {
      if (posInc)
        return op.emitOpError()
               << "the loop body holds more than one position increment";
      posInc = p;
    } else if (op.getName().getDialectNamespace() == "boom" &&
               !llvm::isa<mlir::scf::YieldOp>(&op)) {
      return op.emitOpError()
             << "a decode loop's continuation advances the position and yields "
                "the next iteration";
    }
  }
  if (!posInc)
    return loop.emitOpError()
           << "its continuation does not advance the position (boom.pos_inc)";
  if (speculative && !posInc.getBy())
    return loop.emitOpError()
           << "its speculative continuation advances by the accept node's run "
              "length (boom.pos_inc with `by`), not a fixed delta";
  if (!speculative && posInc.getBy())
    return loop.emitOpError()
           << "a plain decode loop advances one position per iteration "
              "(boom.pos_inc delta), but its pos_inc takes a dynamic `by`";

  return mlir::success();
}

} // namespace sonicboom::compiler::boom
