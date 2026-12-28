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

#pragma once

// Planner-facing graph IR. This is a *view* over the frozen S-Expr v0.1 IR
// (sx::Document), not a replacement: the adapter (adapt_graph) preserves node
// identity, producer/consumer relationships, attributes, and static shape/dtype
// information while assigning stable strongly-typed IDs for planning. The
// frozen sx IR is never mutated.

#include <sonicboom/planner/errors.h>
#include <sonicboom/planner/facts.h>
#include <sonicboom/planner/ids.h>
#include <sonicboom/planner/op_kind.h>
#include <sonicboom/planner/partition.h>
#include <sonicboom/sx/ir.h>

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <vector>

namespace sonicboom::planner {

// A tensor in the planner vocabulary, identified by a stable TensorId. Identity
// and byte size are computed from the source sx type (checked for overflow).
struct TensorDesc {
  TensorId id;
  std::vector<int64_t> shape;
  sx::DType dtype;
  uint64_t size_bytes = 0;

  // Non-zero when the tensor's leading dimension is the graph's *dynamic
  // extent* (the prefill segment length): the tensor's byte size is affine in
  // that extent,
  //
  //   size(N) = dynamic_stride_bytes * N + dynamic_base_bytes
  //
  // and an execution bound to extent N occupies exactly that. `shape` and
  // `size_bytes` remain the concretization at the extent the plan was built for
  // (the shape class's maximum), so every consumer that only needs a bound is
  // unchanged and the plan's buffers are sized for the largest member of the
  // class. The base is non-zero for a buffer whose packed layout carries a
  // fixed tail (the mmq q8_1 activation tail guard); a plain activation has a
  // pure stride. Zero for every static tensor — the decode graph included.
  uint64_t dynamic_stride_bytes = 0;
  uint64_t dynamic_base_bytes = 0;

  bool is_graph_input = false;
  bool is_graph_output = false;
  bool is_constant = false;  // a parameter (weight or inline constant)
  bool is_external = false;  // an external weight-sidecar parameter

  std::string name;  // original sx value name (identity/diagnostics)
};

// A single operator node. Attributes are preserved verbatim so the lowering
// path (conv pads/strides, gemm transA/transB, …) loses no information.
struct GraphNodeDesc {
  GraphNodeId id;
  OpKind op;
  std::vector<TensorId> inputs;
  std::vector<TensorId> outputs;
  std::vector<sx::Attribute> attributes;
  std::string name;  // original sx op name (identity/diagnostics)

  // Optional per-node backend override. When set, the planner routes this node
  // to `backend` regardless of `route_op(op)`. The Gemma 4 plan emitter pins
  // every node to BackendTag::Sonic (its `Add` residual nodes would otherwise
  // route to Mlir, the frozen S-Expr default for the shared `Add` operator).
  // The sx::Document → adapt_graph path leaves this unset, so route_op applies.
  std::optional<BackendTag> backend;
};

struct Graph {
  std::string name;
  std::vector<TensorDesc> tensors;
  std::vector<GraphNodeDesc> nodes;
  std::vector<TensorId> inputs;
  std::vector<TensorId> outputs;

  // What the compiler proved about the tensors (facts.h). Not part of the
  // graph's identity: the fingerprint and the plan do not read it.
  GraphFacts facts;

  const TensorDesc* find_tensor(TensorId id) const noexcept;
  const GraphNodeDesc* find_node(GraphNodeId id) const noexcept;
};

// The node-aware q8_1-consumer rule (Boom's `!boom.q8_1` activation layout):
// the K-quant matmuls, plus the gate_up_act_q8_1 and legacy GEMV
// proj_residual_norm_q8_1 fused_regions that FuseGateUpActQuantPass and
// FuseProjResidualNormPass build. Each fused region reads the pre-quantized
// activation its first operand's matmul consumed and produces the q8_1
// activation the next projection reads, so it must mark both as q8_1 —
// BoomVerify recognizes it by the `fused_region` node attribute, and the
// lowerings (graphToBoom's q8_1Ids, bladeToBoom) must mark the same tensors
// or a fused decode graph fails verification (BoomVerify.cpp:715-726).
// The MMQ form (identified by the `batch` the pass inherits) takes an f32
// activation and quantizes it inside the kernel, so its first operand is not
// q8_1.
inline bool node_consumes_q8_1(const GraphNodeDesc& n) noexcept {
  if (op_consumes_q8_1(n.op))
    return true;
  if (n.op != OpKind::FusedRegion || n.inputs.empty())
    return false;
  bool mmq_form = false;
  for (const sx::Attribute& a : n.attributes)
    if (a.name == "batch" && a.kind() == sx::AttrValueKind::Int)
      mmq_form = true;
  for (const sx::Attribute& a : n.attributes)
    if (a.name == "fused_region" && a.kind() == sx::AttrValueKind::String) {
      const std::string& region = std::get<std::string>(a.value);
      if (region == "gate_up_act_q8_1") return true;
      if (region == "proj_residual_norm_q8_1" && !mmq_form) return true;
    }
  return false;
}

// Deterministic 64-bit model fingerprint (FNV-1a over tensors, nodes, and
// attributes). Non-cryptographic; documented as such.
uint64_t model_fingerprint(const Graph& g) noexcept;

// Adapt a parsed sx::Document into a planner-facing Graph. Assigns deterministic
// TensorIds (inputs, then parameters, then node outputs, in document order) and
// GraphNodeIds (node order). Rejects (with a PlannerError):
//   - an operator outside the planner vocabulary (UnsupportedOperator);
//   - a tensor whose byte size overflows (ArithmeticOverflow);
//   - an unresolved input/output reference or duplicate definition
//     (InvalidGraph), as a defensive re-check over a hand-built Document.
std::expected<Graph, PlannerError> adapt_graph(const sx::Document& doc);

} // namespace sonicboom::planner
