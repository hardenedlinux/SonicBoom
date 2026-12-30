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

// Device executor of a traced training step or an inference forward graph
// (sonicboom/device/graph.h).
//
// The pipeline is the one the planner uses, minus the plan: the Blade document
// is lowered with bladeToBoom, the mode's pass phase rewrites it (Training for
// a training step, Forward — semantic-neutral passes only — for inference), and
// boomToGraph hands the node list back. Every tensor then gets one device
// buffer (the BufferReusePass marks in-place and buffer-class sharing, which
// this executor may ignore — per-tensor buffers are the correct fallback it
// documents), constants are uploaded once, and a step is: upload the bound
// inputs, run the nodes in order, synchronize, download the outputs.
//
// Inference mode's weights are not constants of the document: each is a
// `(data :bound ...)` parameter, left unallocated at compile and bound to a
// device buffer the weight store owns (bind_weight), so one resident copy
// serves every executable that names it.
//
// Backward nodes call the training module's existing fused kernels
// (backward_internal.h) rather than re-implementing them, so a traced step uses
// the same adjoint arithmetic as tests/trace/test-backward.scm. The forward
// vocabulary and AdamW are new and live in device_graph_kernels.cu.
//
// Buffer handles are the training module's opaque uint64_t, so this file is
// compiled without CUDA headers; the CUDA entry points below are selected at
// build time. A library built without CUDA compiles a graph only to report that
// the device is unavailable — the graph is still lowered and verified, so a
// bad graph is diagnosed the same way on either build.

#include <sonicboom/device/graph.h>

#include <sonicboom/device/activation_arena.h>

#include "../training/backward_internal.h"
#include "../training/device_graph_kernels.h"

// The executor's private CUDA stream: work that belongs to one graph is
// ordered on one stream (see training/device_graph_kernels.h).
#include "../planner/device_pool.h"

#include "sonicboom/compiler/BladeToBoom.h"
#include "sonicboom/compiler/BoomArena.h"
#include "sonicboom/compiler/BoomConversion.h"
#include "sonicboom/compiler/BoomPasses.h"
#include "sonicboom/compiler/BoomStage.h"
#include "sonicboom/planner/device_glue.h"
#include "sonicboom/planner/ir_passes.h"

#include <mlir/IR/MLIRContext.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace sonicboom::device {

// The fused forward/backward kernels and the runtime entry points above them
// are the training module's (core/src/training/); the alias keeps their call
// sites spelled `detail::` here as they are there.
namespace detail = training::detail;

namespace {

using planner::Graph;
using planner::GraphNodeDesc;
using planner::OpKind;
using planner::TensorDesc;
using planner::TensorId;

// --- shape helpers ----------------------------------------------------------

std::int64_t numel_of(const std::vector<std::int64_t>& shape) {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

std::vector<std::int64_t> row_major_strides(
    const std::vector<std::int64_t>& shape) {
  std::vector<std::int64_t> s(shape.size(), 1);
  for (std::size_t i = shape.size(); i-- > 1;)
    s[i - 1] = s[i] * shape[i];
  return s;
}

// The source's stride along each output axis: right-aligned, 0 where the
// source has a 1 that the output expands (numpy broadcasting).
std::vector<std::int64_t> broadcast_strides(
    const std::vector<std::int64_t>& out_shape,
    const std::vector<std::int64_t>& src_shape) {
  std::vector<std::int64_t> out(out_shape.size(), 0);
  if (src_shape.size() > out_shape.size()) return out;
  const auto src = row_major_strides(src_shape);
  const std::size_t lead = out_shape.size() - src_shape.size();
  for (std::size_t i = 0; i < src_shape.size(); ++i) {
    const std::size_t oi = lead + i;
    out[oi] = src_shape[i] == 1 && out_shape[oi] != 1 ? 0 : src[i];
  }
  return out;
}

// --- node attributes --------------------------------------------------------

const sx::Attribute* find_attr(const GraphNodeDesc& node,
                               std::string_view name) {
  for (const sx::Attribute& a : node.attributes)
    if (a.name == name) return &a;
  return nullptr;
}

std::int64_t int_attr(const GraphNodeDesc& node, std::string_view name,
                      std::int64_t fallback) {
  const sx::Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<std::int64_t>(&a->value)) return *v;
  if (const auto* v = std::get_if<double>(&a->value))
    return static_cast<std::int64_t>(*v);
  if (const auto* v = std::get_if<bool>(&a->value)) return *v ? 1 : 0;
  return fallback;
}

float float_attr(const GraphNodeDesc& node, std::string_view name,
                 float fallback) {
  const sx::Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<double>(&a->value))
    return static_cast<float>(*v);
  if (const auto* v = std::get_if<std::int64_t>(&a->value))
    return static_cast<float>(*v);
  return fallback;
}

std::optional<std::string> string_attr(const GraphNodeDesc& node,
                                       std::string_view name) {
  const sx::Attribute* a = find_attr(node, name);
  if (a == nullptr) return std::nullopt;
  if (const auto* v = std::get_if<std::string>(&a->value)) return *v;
  return std::nullopt;
}

std::vector<std::int64_t> ints_attr(const GraphNodeDesc& node,
                                    std::string_view name) {
  const sx::Attribute* a = find_attr(node, name);
  if (a == nullptr) return {};
  if (const auto* v = std::get_if<std::vector<std::int64_t>>(&a->value))
    return *v;
  if (const auto* v = std::get_if<std::int64_t>(&a->value))
    return {*v};
  return {};
}

// A spatial attribute: one integer broadcast to both axes or a two-integer
// `(H W)` list.
std::pair<std::int64_t, std::int64_t>
int_pair_attr(const GraphNodeDesc& node, std::string_view name,
              std::int64_t fallback_h, std::int64_t fallback_w) {
  const auto v = ints_attr(node, name);
  if (v.empty()) return {fallback_h, fallback_w};
  if (v.size() == 1) return {v[0], v[0]};
  if (v.size() == 2) return {v[0], v[1]};
  return {fallback_h, fallback_w};
}

std::string op_text(const GraphNodeDesc& node) {
  return std::string(planner::op_kind_name(node.op));
}

// --- inference graph rewrites ----------------------------------------------

bool is_f32(const Graph& g, TensorId id) {
  return g.tensors[id.value].dtype == sx::DType::Float32;
}

const std::vector<std::int64_t>& shape_of(const Graph& g, TensorId id) {
  return g.tensors[id.value].shape;
}

// Fuse a masked self-attention span of a forward graph into one online-softmax
// node. The span is exactly
//
//   sc  = bmm(q3, permute(k3, [0,2,1]))     q3, k3, v3 all [H, T, 64]
//   mo  = mul(sc, scale)                    scale one element
//   sm  = add(mo, mask)                     mask [T], broadcast over keys
//   pr  = softmax(sm, last axis)
//   cx  = bmm(pr, v3)
//
// with every intermediate read exactly once, float32 throughout, and the
// permute consumed only by the first bmm. The replacement (OpKind::
// FlashMaskedAttention) reads q3/k3/v3 contiguously and writes only cx: the
// T x T score and probability tensors are never produced, and the permute and
// the four elementwise/normalising nodes disappear. Anything that deviates
// from the exact span is left alone; the executor then runs the unfused nodes.
// The rewrite is deterministic (first match in node order, repeated to a fixed
// point) and only ever runs on an inference graph.
void fuse_flash_attention(Graph& g) {
  const std::vector<std::int64_t> kPermDims = {0, 2, 1};
  for (;;) {
    std::vector<std::vector<std::size_t>> uses(g.tensors.size());
    std::vector<std::size_t> producer(g.tensors.size(), 0);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
      for (TensorId in : g.nodes[i].inputs) uses[in.value].push_back(i);
      for (TensorId out : g.nodes[i].outputs) producer[out.value] = i;
    }
    auto single_use = [&](TensorId t) { return uses[t.value].size() == 1; };

    bool fused = false;
    for (std::size_t i = 0; i < g.nodes.size() && !fused; ++i) {
      const GraphNodeDesc& b1 = g.nodes[i];
      if (b1.op != OpKind::Bmm || b1.inputs.size() != 2 ||
          b1.outputs.size() != 1)
        continue;
      const TensorId q3 = b1.inputs[0];
      const TensorId kt = b1.inputs[1];
      const TensorId sc = b1.outputs[0];
      const auto& qs = shape_of(g, q3);
      const auto& ks = shape_of(g, kt);
      if (qs.size() != 3 || ks.size() != 3) continue;
      if (ks[0] != qs[0] || ks[1] != qs[2] || ks[2] != qs[1]) continue;
      const std::int64_t heads = qs[0];
      const std::int64_t seq = qs[1];
      if (qs[2] != 64 || heads <= 0 || seq <= 0) continue;
      if (!is_f32(g, q3) || !is_f32(g, kt) || !is_f32(g, sc)) continue;
      if (!single_use(sc)) continue;

      const std::size_t j = uses[sc.value][0];
      const GraphNodeDesc& mul = g.nodes[j];
      if (mul.op != OpKind::Mul || mul.inputs.size() != 2 ||
          mul.outputs.size() != 1)
        continue;
      TensorId scale;
      if (mul.inputs[0] == sc) scale = mul.inputs[1];
      else if (mul.inputs[1] == sc) scale = mul.inputs[0];
      else continue;
      if (numel_of(shape_of(g, scale)) != 1 || !is_f32(g, scale)) continue;
      const TensorId mout = mul.outputs[0];
      if (!single_use(mout)) continue;

      const std::size_t l = uses[mout.value][0];
      const GraphNodeDesc& add = g.nodes[l];
      if (add.op != OpKind::Add || add.inputs.size() != 2 ||
          add.outputs.size() != 1)
        continue;
      TensorId mask;
      if (add.inputs[0] == mout) mask = add.inputs[1];
      else if (add.inputs[1] == mout) mask = add.inputs[0];
      else continue;
      const auto& msh = shape_of(g, mask);
      if (msh.size() != 1 || msh[0] != seq || !is_f32(g, mask)) continue;
      const TensorId aout = add.outputs[0];
      if (!single_use(aout)) continue;

      const std::size_t s = uses[aout.value][0];
      const GraphNodeDesc& soft = g.nodes[s];
      if (soft.op != OpKind::Softmax || soft.inputs.size() != 1 ||
          soft.outputs.size() != 1)
        continue;
      // The kernel softmaxes the key axis (the last one); accept the model's
      // `axis 2` (or its negative/absent spelling) only.
      const std::int64_t axis = int_attr(soft, "axis", 2);
      if (axis != 2 && axis != -1) continue;
      const TensorId pr = soft.outputs[0];
      if (!single_use(pr)) continue;

      const std::size_t m = uses[pr.value][0];
      const GraphNodeDesc& b2 = g.nodes[m];
      if (b2.op != OpKind::Bmm || b2.inputs.size() != 2 ||
          b2.outputs.size() != 1 || b2.inputs[0] != pr)
        continue;
      const TensorId v3 = b2.inputs[1];
      const TensorId cx = b2.outputs[0];
      if (shape_of(g, v3) != qs || shape_of(g, cx) != qs) continue;
      if (!is_f32(g, v3) || !is_f32(g, cx)) continue;

      // K must be the transpose of a [H, T, 64] tensor that only this
      // permute produces and only the first bmm consumes: then the fused
      // kernel reads keys contiguously and the permute is dead.
      if (!single_use(kt)) continue;
      const std::size_t p = producer[kt.value];
      const GraphNodeDesc& perm = g.nodes[p];
      if (perm.op != OpKind::Permute || perm.inputs.size() != 1 ||
          perm.outputs.size() != 1 || perm.outputs[0] != kt)
        continue;
      if (ints_attr(perm, "dims") != kPermDims) continue;
      const TensorId k3 = perm.inputs[0];
      if (shape_of(g, k3) != qs || !is_f32(g, k3)) continue;
      if (uses[k3.value].size() != 1) continue;

      GraphNodeDesc f = b2;
      f.op = OpKind::FlashMaskedAttention;
      f.inputs = {q3, k3, v3, mask, scale};
      f.attributes.clear();

      std::vector<GraphNodeDesc> nodes;
      nodes.reserve(g.nodes.size() - 5);
      for (std::size_t x = 0; x < g.nodes.size(); ++x) {
        if (x == i || x == j || x == l || x == s || x == p) continue;
        // f is built once; copy it so the move never sits in the loop.
        if (x == m)
          nodes.push_back(f);
        else
          nodes.push_back(std::move(g.nodes[x]));
      }
      g.nodes = std::move(nodes);
      fused = true;
    }
    if (!fused) break;
  }
}

// Rewrite `gemm(A, permute(B), transB=0)` into `gemm(A, B, transB=1)`, and the
// transA mirror, when the permute is a rank-2 transpose consumed only by that
// operand. The value is unchanged — the contraction runs over the same
// elements in the same order — but the materialised transpose disappears and
// the contraction becomes a transposed-operand shape the TF32 tile
// accelerates. The traced `matmul` takes the same fold (it becomes a `gemm`
// node with the flag), which is how the adjoint `matmul(permute(w), dY)` loses
// its weight-sized transpose.
//
// The second idiom is the one every projection of the training graph is
// written in: `permute(matmul(W, permute(X)))`, i.e. (W @ X^T)^T, which is
// X @ W^T. With all three nodes single-use it becomes one `gemm(X, W,
// transB=1)` writing the outer permute's result: two transposes and their
// buffers disappear and the base product runs on the tensor-core tile.
//
// Only the training fast profile reaches here; strict graphs are the golden
// and keep their node set.
void set_int_attr(GraphNodeDesc& node, std::string_view name,
                  std::int64_t value) {
  for (sx::Attribute& a : node.attributes) {
    if (a.name == name) {
      a.value = value;
      return;
    }
  }
  node.attributes.push_back(sx::Attribute{std::string(name), value});
}

void set_float_attr(GraphNodeDesc& node, std::string_view name, float value) {
  for (sx::Attribute& a : node.attributes) {
    if (a.name == name) {
      a.value = static_cast<double>(value);
      return;
    }
  }
  node.attributes.push_back(
      sx::Attribute{std::string(name), static_cast<double>(value)});
}

void fold_gemm_transposes(Graph& g) {
  std::vector<std::size_t> uses(g.tensors.size(), 0);
  std::vector<std::size_t> producer(g.tensors.size(), 0);
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    for (TensorId in : g.nodes[i].inputs) ++uses[in.value];
    for (TensorId out : g.nodes[i].outputs) producer[out.value] = i;
  }
  std::vector<bool> is_output(g.tensors.size(), false);
  for (TensorId id : g.outputs) is_output[id.value] = true;

  std::vector<char> drop(g.nodes.size(), 0);

  // permute(matmul(w, permute(x))) -> gemm(x, w, transB=1), all single-use.
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    if (drop[i]) continue;
    GraphNodeDesc& p2 = g.nodes[i];
    if (p2.op != OpKind::Permute || p2.inputs.size() != 1 ||
        p2.outputs.size() != 1 || p2.outputs[0].value >= g.tensors.size())
      continue;
    if (ints_attr(p2, "dims") != std::vector<std::int64_t>{1, 0}) continue;
    const TensorId t = p2.inputs[0];
    if (is_output[t.value] || uses[t.value] != 1) continue;
    const std::size_t m = producer[t.value];
    if (drop[m]) continue;
    const GraphNodeDesc& mm = g.nodes[m];
    if (mm.op != OpKind::Matmul || mm.inputs.size() != 2 ||
        mm.outputs.size() != 1 || mm.outputs[0] != t)
      continue;
    const TensorId bt = mm.inputs[1];
    if (is_output[bt.value] || uses[bt.value] != 1) continue;
    const std::size_t p = producer[bt.value];
    if (drop[p]) continue;
    const GraphNodeDesc& perm = g.nodes[p];
    if (perm.op != OpKind::Permute || perm.inputs.size() != 1 ||
        perm.outputs.size() != 1 || perm.outputs[0] != bt)
      continue;
    if (ints_attr(perm, "dims") != std::vector<std::int64_t>{1, 0}) continue;
    const TensorId x = perm.inputs[0];
    const TensorId w = mm.inputs[0];
    const TensorId y = p2.outputs[0];
    if (x.value >= g.tensors.size() || w.value >= g.tensors.size()) continue;
    const auto& xs = g.tensors[x.value].shape;
    const auto& ws = g.tensors[w.value].shape;
    const auto& ys = g.tensors[y.value].shape;
    if (xs.size() != 2 || ws.size() != 2 || ys.size() != 2) continue;
    // (W[o,i] @ X[n,i]^T)^T = X[n,i] @ W[o,i]^T
    if (ys[0] != xs[0] || ys[1] != ws[0] || xs[1] != ws[1]) continue;
    if (g.tensors[x.value].dtype != sx::DType::Float32 ||
        g.tensors[w.value].dtype != sx::DType::Float32 ||
        g.tensors[y.value].dtype != sx::DType::Float32)
      continue;
    p2.op = OpKind::Gemm;
    p2.inputs = {x, w};
    {
      // The output tensor and its buffer-reuse marks stay; the permute's
      // semantic attributes do not apply to the fused GEMM.
      std::vector<sx::Attribute> kept;
      for (sx::Attribute& a : p2.attributes)
        if (a.name == "buf" || a.name.rfind("buf_", 0) == 0 ||
            a.name == "inplace")
          kept.push_back(std::move(a));
      p2.attributes = std::move(kept);
    }
    set_int_attr(p2, "transB", 1);
    drop[m] = 1;
    drop[p] = 1;
  }

  // Fold a single-use transposed operand into a `gemm` or `matmul` node; a
  // `matmul` takes the flag by becoming a `gemm` node. A permute folded into
  // an already-transposed operand un-folds that flag instead (the double
  // transpose is the source itself), and the rules alternate, so the walk
  // repeats per operand until the chain is gone. This is how the tied head's
  // adjoint `matmul(dlogits, permute(permute(emb)))` ends on `emb` without
  // materialising its [hidden, vocab] transpose.
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    if (drop[i]) continue;
    GraphNodeDesc& n = g.nodes[i];
    if ((n.op != OpKind::Gemm && n.op != OpKind::Matmul) ||
        n.inputs.size() < 2)
      continue;
    const char* names[2] = {"transA", "transB"};
    bool folded = false;
    bool changed = true;
    while (changed) {
      changed = false;
      for (int w = 0; w < 2; ++w) {
        const TensorId t = n.inputs[static_cast<std::size_t>(w)];
        if (is_output[t.value] || uses[t.value] != 1) continue;
        const std::size_t p = producer[t.value];
        if (drop[p]) continue;
        const GraphNodeDesc& perm = g.nodes[p];
        if (perm.op != OpKind::Permute || perm.inputs.size() != 1 ||
            perm.outputs.size() != 1 || perm.outputs[0] != t) continue;
        if (ints_attr(perm, "dims") !=
            std::vector<std::int64_t>{1, 0}) continue;
        if (g.tensors[t.value].shape.size() != 2 ||
            g.tensors[perm.inputs[0].value].shape.size() != 2)
          continue;
        if (g.tensors[perm.inputs[0].value].dtype != sx::DType::Float32 ||
            g.tensors[t.value].dtype != sx::DType::Float32)
          continue;
        const bool was = int_attr(n, names[w], 0) != 0;
        n.inputs[static_cast<std::size_t>(w)] = perm.inputs[0];
        set_int_attr(n, names[w], was ? 0 : 1);
        drop[p] = 1;
        folded = true;
        changed = true;
      }
    }
    if (folded && n.op == OpKind::Matmul) n.op = OpKind::Gemm;
  }

  // A transpose shared by several GEMM operands. Once the adjoint folds the
  // reverse transpose onto the same tensor, the forward head's
  // `matmul(sel, permute(emb))` is no longer single-use even though every use
  // is a matrix operand that can carry the flag itself. Rewriting each use
  // reads the source through the flag -- the same contraction over the same
  // K-order, so the value is unchanged -- and the materialised transpose
  // disappears. Repeat to closure: un-folding one operand can expose the
  // tensor below a double transpose as another candidate.
  for (bool changed = true; changed;) {
    changed = false;
    std::vector<std::size_t> live_uses(g.tensors.size(), 0);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
      if (!drop[i])
        for (TensorId in : g.nodes[i].inputs) ++live_uses[in.value];
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
      if (drop[i]) continue;
      GraphNodeDesc& p = g.nodes[i];
      if (p.op != OpKind::Permute || p.inputs.size() != 1 ||
          p.outputs.size() != 1)
        continue;
      const TensorId t = p.outputs[0];
      if (t.value >= g.tensors.size() || is_output[t.value] ||
          live_uses[t.value] == 0)
        continue;
      if (ints_attr(p, "dims") != std::vector<std::int64_t>{1, 0}) continue;
      const TensorId u = p.inputs[0];
      if (u.value >= g.tensors.size()) continue;
      if (g.tensors[t.value].shape.size() != 2 ||
          g.tensors[u.value].shape.size() != 2)
        continue;
      if (g.tensors[u.value].dtype != sx::DType::Float32 ||
          g.tensors[t.value].dtype != sx::DType::Float32)
        continue;
      // Every live use must be the A or B operand of a GEMM; a bias or any
      // later operand cannot take the flag.
      std::vector<std::pair<std::size_t, int>> consumers;
      bool ok = true;
      for (std::size_t j = 0; j < g.nodes.size() && ok; ++j) {
        if (drop[j] || j == i) continue;
        const GraphNodeDesc& n = g.nodes[j];
        for (int w = 0; w < 2; ++w) {
          if (n.inputs.size() <= static_cast<std::size_t>(w)) continue;
          if (n.inputs[static_cast<std::size_t>(w)] != t) continue;
          if (n.op != OpKind::Gemm && n.op != OpKind::Matmul) {
            ok = false;
            break;
          }
          consumers.emplace_back(j, w);
        }
        for (std::size_t in = 2; in < n.inputs.size() && ok; ++in)
          if (n.inputs[in] == t) ok = false;
      }
      if (!ok || consumers.empty()) continue;
      for (const auto& [j, w] : consumers) {
        GraphNodeDesc& n = g.nodes[j];
        const char* flag = w == 0 ? "transA" : "transB";
        const bool was = int_attr(n, flag, 0) != 0;
        n.inputs[static_cast<std::size_t>(w)] = u;
        set_int_attr(n, flag, was ? 0 : 1);
        if (n.op == OpKind::Matmul) n.op = OpKind::Gemm;
      }
      drop[i] = 1;
      changed = true;
    }
  }
  if (std::none_of(drop.begin(), drop.end(), [](char c) { return c != 0; }))
    return;
  std::vector<GraphNodeDesc> kept;
  kept.reserve(g.nodes.size());
  for (std::size_t i = 0; i < g.nodes.size(); ++i)
    if (!drop[i]) kept.push_back(std::move(g.nodes[i]));
  g.nodes = std::move(kept);
}

// The float value of a one-element inline constant tensor, if T is one.
bool constant_scalar(const Graph& g,
                     const std::map<std::string, const sx::Parameter*>& params,
                     TensorId t, float* out) {
  if (t.value >= g.tensors.size()) return false;
  const TensorDesc& d = g.tensors[t.value];
  const bool scalar_shape =
      d.shape.empty() || (d.shape.size() == 1 && d.shape[0] == 1);
  if (!d.is_constant || !scalar_shape || d.dtype != sx::DType::Float32)
    return false;
  auto it = params.find(d.name);
  if (it == params.end()) return false;
  const auto* values = std::get_if<sx::ValuesData>(&it->second->data);
  if (values == nullptr || values->values.size() != 1) return false;
  if (const auto* dv = std::get_if<double>(&values->values[0])) {
    *out = static_cast<float>(*dv);
    return true;
  }
  if (const auto* iv = std::get_if<std::int64_t>(&values->values[0])) {
    *out = static_cast<float>(*iv);
    return true;
  }
  return false;
}

// `add(gemm(A,B), U)` and `add(gemm(A,B), mul(U, s))` become `gemm(A,B,U)`
// with beta = s: the sum joins the GEMM's bias epilogue, which computes it as
// alpha*acc + beta*U — the same multiply and add the Mul and Add kernels
// perform, in the same order — so the arithmetic is unchanged while the
// adapter product is written and read once instead of three times. This is
// the LoRA epilogue of every projection.
void fold_gemm_epilogue(
    Graph& g, const std::map<std::string, const sx::Parameter*>& params) {
  std::vector<std::size_t> uses(g.tensors.size(), 0);
  std::vector<std::size_t> producer(g.tensors.size(), 0);
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    for (TensorId in : g.nodes[i].inputs) ++uses[in.value];
    for (TensorId out : g.nodes[i].outputs) producer[out.value] = i;
  }
  std::vector<bool> is_output(g.tensors.size(), false);
  for (TensorId id : g.outputs) is_output[id.value] = true;

  std::vector<char> drop(g.nodes.size(), 0);
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    GraphNodeDesc& add = g.nodes[i];
    if (add.op != OpKind::Add || add.inputs.size() != 2 ||
        add.outputs.size() != 1)
      continue;
    const TensorId y = add.outputs[0];
    const auto& ys = g.tensors[y.value].shape;
    if (ys.size() != 2 || g.tensors[y.value].dtype != sx::DType::Float32)
      continue;
    for (int w = 0; w < 2; ++w) {
      const TensorId gt = add.inputs[static_cast<std::size_t>(w)];
      const TensorId ot = add.inputs[static_cast<std::size_t>(1 - w)];
      if (gt.value >= g.tensors.size() || ot.value >= g.tensors.size())
        continue;
      if (is_output[gt.value] || uses[gt.value] != 1) continue;
      const std::size_t gi = producer[gt.value];
      if (drop[gi]) continue;
      const GraphNodeDesc& gn = g.nodes[gi];
      if (gn.op != OpKind::Gemm || gn.inputs.size() != 2 ||
          gn.outputs.size() != 1 || gn.outputs[0] != gt)
        continue;
      if (g.tensors[gt.value].shape != ys) continue;
      // The other operand is the adapter product, optionally scaled by an
      // inline constant.
      TensorId u = ot;
      float beta = 1.0f;
      std::size_t mi = g.nodes.size();
      if (g.tensors[u.value].shape != ys) {
        if (is_output[u.value] || uses[u.value] != 1) continue;
        mi = producer[u.value];
        if (drop[mi]) continue;
        const GraphNodeDesc& mul = g.nodes[mi];
        if (mul.op != OpKind::Mul || mul.inputs.size() != 2 ||
            mul.outputs.size() != 1 || mul.outputs[0] != u)
          continue;
        if (!constant_scalar(g, params, mul.inputs[0], &beta)) {
          if (!constant_scalar(g, params, mul.inputs[1], &beta)) continue;
          u = mul.inputs[0];
        } else {
          u = mul.inputs[1];
        }
        if (g.tensors[u.value].shape != ys) continue;
      }
      if (g.tensors[u.value].dtype != sx::DType::Float32) continue;
      GraphNodeDesc fused = gn;
      fused.inputs = {gn.inputs[0], gn.inputs[1], u};
      fused.outputs = add.outputs;
      if (beta != 1.0f) set_float_attr(fused, "beta", beta);
      add = std::move(fused);
      drop[gi] = 1;
      if (mi < g.nodes.size()) drop[mi] = 1;
      break;
    }
  }
  if (std::none_of(drop.begin(), drop.end(), [](char c) { return c != 0; }))
    return;
  std::vector<GraphNodeDesc> kept;
  kept.reserve(g.nodes.size());
  for (std::size_t i = 0; i < g.nodes.size(); ++i)
    if (!drop[i]) kept.push_back(std::move(g.nodes[i]));
  g.nodes = std::move(kept);
}

// `mul(dY, s)` whose every live use is the gradient operand of a matrix
// adjoint. Both adjoint products are linear in dY, so the scale joins each
// contraction as `alpha` -- one float multiply per loaded element, the same
// product the Mul kernel would have written -- and the scaled temporary
// disappears. This is the LoRA backward: the scale that formed the adapter's
// forward update rides on the adjoint that dA and dB share, so one Mul per
// projection is folded into the nodes that already read its result.
void fold_scaled_vjp(
    Graph& g, const std::map<std::string, const sx::Parameter*>& params) {
  std::vector<std::size_t> uses(g.tensors.size(), 0);
  for (std::size_t i = 0; i < g.nodes.size(); ++i)
    for (TensorId in : g.nodes[i].inputs) ++uses[in.value];
  std::vector<bool> is_output(g.tensors.size(), false);
  for (TensorId id : g.outputs) is_output[id.value] = true;

  std::vector<char> drop(g.nodes.size(), 0);
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    GraphNodeDesc& m = g.nodes[i];
    if (m.op != OpKind::Mul || m.inputs.size() != 2 || m.outputs.size() != 1)
      continue;
    const TensorId y = m.outputs[0];
    if (y.value >= g.tensors.size() || is_output[y.value] ||
        uses[y.value] == 0)
      continue;
    if (g.tensors[y.value].shape.size() != 2 ||
        g.tensors[y.value].dtype != sx::DType::Float32)
      continue;
    float beta = 1.0f;
    TensorId t;
    if (constant_scalar(g, params, m.inputs[0], &beta))
      t = m.inputs[1];
    else if (constant_scalar(g, params, m.inputs[1], &beta))
      t = m.inputs[0];
    else
      continue;
    if (t.value >= g.tensors.size() ||
        g.tensors[t.value].shape != g.tensors[y.value].shape)
      continue;
    // Every live use must be the gradient operand of an adjoint; a use as a
    // matrix operand or any output is not foldable.
    std::vector<std::size_t> consumers;
    bool ok = true;
    for (std::size_t j = 0; j < g.nodes.size() && ok; ++j) {
      if (drop[j] || j == i) continue;
      const GraphNodeDesc& n = g.nodes[j];
      bool used_here = false;
      for (std::size_t w = 0; w < n.inputs.size() && ok; ++w) {
        if (n.inputs[w] != y) continue;
        if (n.op != OpKind::MatmulBwd || w != 2 || used_here) {
          ok = false;
          break;
        }
        used_here = true;
      }
      if (used_here) consumers.push_back(j);
    }
    if (!ok || consumers.empty()) continue;
    for (std::size_t j : consumers) {
      GraphNodeDesc& n = g.nodes[j];
      n.inputs[2] = t;
      set_float_attr(n, "alpha", float_attr(n, "alpha", 1.0f) * beta);
    }
    drop[i] = 1;
  }
  if (std::none_of(drop.begin(), drop.end(), [](char c) { return c != 0; }))
    return;
  std::vector<GraphNodeDesc> kept;
  kept.reserve(g.nodes.size());
  for (std::size_t i = 0; i < g.nodes.size(); ++i)
    if (!drop[i]) kept.push_back(std::move(g.nodes[i]));
  g.nodes = std::move(kept);
}

// --- constants --------------------------------------------------------------

// Host bytes of an inline parameter, in the tensor's own element layout.
// External sidecars are rejected: a training graph is small and its constants
// (the causal mask, the literal scalars the adjoint rules introduce) are
// inline.
bool parameter_bytes(const sx::Parameter& p, std::vector<std::byte>* out,
                     std::string* error) {
  const auto* values = std::get_if<sx::ValuesData>(&p.data);
  if (values == nullptr) {
    *error = "parameter '" + p.name +
             "' is not inline data; the device training graph takes inline "
             "parameters only";
    return false;
  }
  const std::int64_t n = sx::numel(p.type);
  if (static_cast<std::int64_t>(values->values.size()) != n) {
    *error = "parameter '" + p.name + "' holds " +
             std::to_string(values->values.size()) + " values but its type has " +
             std::to_string(n);
    return false;
  }

  switch (p.type.dtype) {
  case sx::DType::Float32: {
    out->resize(static_cast<std::size_t>(n) * sizeof(float));
    auto* dst = reinterpret_cast<float*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* d = std::get_if<double>(&values->values[i]))
        dst[i] = static_cast<float>(*d);
      else
        dst[i] = static_cast<float>(
            std::get<std::int64_t>(values->values[i]));
    }
    return true;
  }
  case sx::DType::Int32: {
    out->resize(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    auto* dst = reinterpret_cast<std::int32_t*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* v = std::get_if<std::int64_t>(&values->values[i]))
        dst[i] = static_cast<std::int32_t>(*v);
      else
        dst[i] = static_cast<std::int32_t>(
            std::get<double>(values->values[i]));
    }
    return true;
  }
  case sx::DType::Int64: {
    out->resize(static_cast<std::size_t>(n) * sizeof(std::int64_t));
    auto* dst = reinterpret_cast<std::int64_t*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* v = std::get_if<std::int64_t>(&values->values[i]))
        dst[i] = *v;
      else
        dst[i] = static_cast<std::int64_t>(
            std::get<double>(values->values[i]));
    }
    return true;
  }
  default:
    *error = "parameter '" + p.name + "' has dtype " +
             sx::dtype_name(p.type.dtype) +
             ", which the device training graph cannot upload";
    return false;
  }
}

} // namespace

// --- the compiled graph -----------------------------------------------------

struct DeviceGraph::Impl {
  Mode mode = Mode::Training;
  Graph graph;
  std::vector<std::uint64_t> buffers;  // by tensor id (planner ids are dense)
  // One device allocation per buffer slot. A slot is shared by the tensors the
  // Training phase's BufferReusePass put in one buffer class (or by an
  // in-place mark), and by an optimizer update's operand and result, so this is
  // where memory is released.
  std::vector<std::uint64_t> slot_buffers;
  // The bytes each slot was allocated with, parallel to slot_buffers. Binding
  // an input to an external buffer releases the slot's own allocation, and its
  // size is what leaves activation_bytes.
  std::vector<std::uint64_t> slot_sizes;
  // The shared activation arena, when the graph was compiled with one. A slot
  // in the arena is a view (base + offset), not an allocation: another graph
  // of the model may own the same bytes, because only one runs at a time.
  std::shared_ptr<ActivationArena> arena;
  static constexpr std::uint64_t kNoArena = ~std::uint64_t{0};
  std::vector<bool> slot_in_arena;             // parallel to slot_buffers
  std::vector<std::uint64_t> slot_arena_offset; // parallel to slot_buffers
  std::vector<std::uint64_t> tensor_arena_offset; // by tensor id, or kNoArena
  std::uint64_t arena_generation = 0;

  // Re-resolve the arena views after the arena grew (its base moved), and
  // drop a captured launch sequence that baked the old addresses.
  bool refresh_arena() {
    if (!arena || arena->generation() == arena_generation) return true;
    const std::uint64_t base = arena->base();
    for (std::size_t k = 0; k < slot_buffers.size(); ++k)
      if (slot_in_arena[k]) slot_buffers[k] = base + slot_arena_offset[k];
    for (std::size_t t = 0; t < buffers.size(); ++t)
      if (tensor_arena_offset[t] != kNoArena)
        buffers[t] = base + tensor_arena_offset[t];
    arena_generation = arena->generation();
#ifdef SONICBOOM_USE_CUDA
    if (graph_exec != nullptr) {
      detail::dev_graph_free(graph_exec);
      graph_exec = nullptr;
      captured_key.clear();
    }
#endif
    return true;
  }
  std::vector<TensorId> input_ids;
  std::vector<TensorId> output_ids;
  std::vector<DeviceTensorInfo> input_info;
  std::vector<DeviceTensorInfo> output_info;

  // The planner's slot each tensor belongs to (the compile-time index, not a
  // position in slot_buffers; -1 when the tensor has no slot), and the bytes
  // each slot was planned with. An input's slot is planned but not allocated:
  // its buffer arrives with the bind, or on the first run when the caller
  // uploads instead. A frozen base is why: the compile-time float32 copy of a
  // 1.5B model's weights would double peak memory until the bind frees it.
  std::vector<std::int64_t> tensor_slot;
  std::vector<std::uint64_t> slot_plan_bytes;
  std::vector<bool> slot_deferred;

  // The dtype each tensor's device buffer holds. Float32 throughout except a
  // frozen operand bound in its stored bfloat16 form; the matmul/gemm B and
  // embedding-table loaders widen it on read, which is exact, so the arithmetic
  // is the one the float32 buffer would give. Bound per tensor id.
  std::vector<sx::DType> storage;
  // By input index: the compiled graph reads this input only where a bf16
  // buffer can be widened in the kernel.
  std::vector<bool> input_bf16_ok;

  // Allocate any deferred input slots no bind claimed. Called at the start of
  // a run, before the uploads that address them.
  bool ensure_input_buffers(std::string* error) {
#ifdef SONICBOOM_USE_CUDA
    for (std::size_t six = 0; six < slot_deferred.size(); ++six) {
      if (!slot_deferred[six]) continue;
      const std::uint64_t bytes = slot_plan_bytes[six];
      const std::uint64_t b = detail::dev_alloc(bytes);
      if (b == 0) {
        if (error)
          *error = "cannot allocate " + std::to_string(bytes) +
                   " bytes for a graph input";
        return false;
      }
      slot_deferred[six] = false;
      slot_buffers.push_back(b);
      slot_sizes.push_back(bytes);
      slot_in_arena.push_back(false);
      slot_arena_offset.push_back(0);
      for (std::size_t t = 0; t < tensor_slot.size(); ++t)
        if (tensor_slot[t] == static_cast<std::int64_t>(six))
          buffers[t] = b;
    }
    return true;
#else
    (void)error;
    return true;
#endif
  }

  // Inference weights: the external tensors the document leaves to a store,
  // and the tensor id each buffer feeds. A bound weight's buffer is owned by
  // the store, so it is not in slot_buffers.
  std::vector<DeviceWeightInfo> weight_info;
  std::vector<TensorId> weight_ids;
  // By weight index: the graph reads this weight only where a bf16 storage
  // buffer can be widened in the kernel (same reader rule as input_bf16_ok).
  std::vector<bool> weight_bf16_ok;
  std::uint64_t activation_bytes = 0;

  MemoryStats stats() const {
    MemoryStats m;
    m.activation_bytes = activation_bytes;
    m.scratch_bytes = ce_bytes + lm_bytes + gdn_bytes;
    m.weight_bytes = bound_input_bytes;
    for (std::size_t i = 0; i < weight_info.size(); ++i) {
      const DeviceWeightInfo& w = weight_info[i];
      if (!w.bound) continue;
      const bool bf16 = i < weight_ids.size() &&
                        weight_ids[i].value < storage.size() &&
                        storage[weight_ids[i].value] == sx::DType::BFloat16;
      m.weight_bytes += bf16 ? w.num_bytes / 2 : w.num_bytes;
    }
    m.total_bytes = m.activation_bytes + m.weight_bytes + m.scratch_bytes;
    return m;
  }

  // Resident inputs: the graph writes the next value of these back into their
  // own device buffers (the optimizer update), so their host bytes are needed
  // once. `state_uploaded` says a run has already filled them.
  std::vector<bool> resident_input;
  // Pinned inputs: frozen operands (the LoRA base weights) uploaded on the
  // first successful run and then never again. `state_uploaded` gates that,
  // exactly as it does for a resident input.
  std::vector<bool> pinned_input;
  // Bound inputs: frozen training operands whose device buffer is the weight
  // store's, registered before the first run. They are never uploaded, and the
  // slot allocation compile made for them is gone.
  std::vector<bool> bound_input;
  // The storage dtype of each bound input's buffer, by input index; float32
  // unless the caller kept a frozen operand in its stored bfloat16 form.
  std::vector<sx::DType> bound_storage;
  std::uint64_t bound_input_bytes = 0;
  // State outputs: output index -> device buffer owned by a state store. After
  // each run the output bytes are copied there on the device.
  std::vector<std::pair<std::size_t, std::uint64_t>> bound_outputs;
  bool state_uploaded = false;

  // The training arithmetic profile; inference reads SONICBOOM_FIDELITY
  // instead.
  Precision precision = Precision::Strict;

  // Scratch for the cross-entropy reduction, sized at compile; a kernel that
  // allocated here would make the step uncapturable.
  std::uint64_t ce_scratch = 0;
  std::uint64_t ce_bytes = 0;
  // Chunked LM-head loss scratch: [valid_count int32, pad][row_loss floats]
  // [chunk logits] laid out once at compile for the largest LM-head node.
  std::uint64_t lm_scratch = 0;
  std::uint64_t lm_bytes = 0;
  std::uint64_t lm_row_loss_off = 16;
  std::uint64_t lm_logits_off = 16;
  // Gated DeltaNet backward workspace: per-head carry [dk,dv], one chunk of
  // saved states [16,dk,dv] and chunk checkpoints [ceil(T/16),dk,dv].
  std::uint64_t gdn_scratch = 0;
  std::uint64_t gdn_bytes = 0;

  // CUDA-graph capture of the node launches (SONICBOOM_TRAIN_GRAPH).
  bool capture_enabled = false;
  bool capture_failed = false;
  void* graph_exec = nullptr;
  // The switch values the captured graph was recorded with. A captured launch
  // bakes in the per-execution switches it read (which adamw rate operand, and
  // which kernel provider), so a run under a different configuration must
  // invalidate the graph instead of replaying it.
  std::string captured_key;

  // The training step's own stream (0 when the build has no CUDA).
  std::uint64_t stream = 0;

  ~Impl() {
#ifdef SONICBOOM_USE_CUDA
    if (graph_exec != nullptr) detail::dev_graph_free(graph_exec);
    for (std::size_t k = 0; k < slot_buffers.size(); ++k)
      if (slot_buffers[k] != 0 && !slot_in_arena[k])
        detail::dev_free(slot_buffers[k]);
    if (ce_scratch != 0) detail::dev_free(ce_scratch);
    if (lm_scratch != 0) detail::dev_free(lm_scratch);
    if (gdn_scratch != 0) detail::dev_free(gdn_scratch);
    if (stream != 0) detail::dev_stream_destroy(stream);
#endif
  }

  const TensorDesc& tensor(TensorId id) const {
    return graph.tensors[id.value];
  }
  std::uint64_t buffer(TensorId id) const { return buffers[id.value]; }
};

DeviceGraph::DeviceGraph() : impl_(std::make_unique<Impl>()) {}
DeviceGraph::~DeviceGraph() = default;
DeviceGraph::DeviceGraph(DeviceGraph&&) noexcept =
    default;
DeviceGraph& DeviceGraph::operator=(
    DeviceGraph&&) noexcept = default;

const std::vector<DeviceTensorInfo>& DeviceGraph::inputs()
    const noexcept {
  return impl_->input_info;
}

const std::vector<DeviceTensorInfo>& DeviceGraph::outputs()
    const noexcept {
  return impl_->output_info;
}

DeviceGraph::Mode DeviceGraph::mode() const noexcept { return impl_->mode; }

const std::vector<DeviceWeightInfo>& DeviceGraph::weights() const noexcept {
  return impl_->weight_info;
}

bool DeviceGraph::weights_bound() const noexcept {
  for (const DeviceWeightInfo& w : impl_->weight_info)
    if (!w.bound) return false;
  return true;
}

bool DeviceGraph::bind_weight(std::size_t index, std::uint64_t device_buffer,
                              std::string* error) {
  return bind_weight(index, device_buffer, sx::DType::Float32, error);
}

bool DeviceGraph::weight_supports_storage_bf16(std::size_t index) const noexcept {
  return index < impl_->weight_bf16_ok.size() && impl_->weight_bf16_ok[index];
}

bool DeviceGraph::bind_weight(std::size_t index, std::uint64_t device_buffer,
                              sx::DType storage_dtype, std::string* error) {
  Impl& s = *impl_;
  if (index >= s.weight_info.size()) {
    if (error)
      *error = "weight index " + std::to_string(index) + " is out of range (" +
               std::to_string(s.weight_info.size()) + " external weight(s))";
    return false;
  }
  const std::string& name = s.weight_info[index].name;
  if (storage_dtype != sx::DType::Float32 &&
      storage_dtype != sx::DType::BFloat16) {
    if (error)
      *error = "bind_weight: weight " + std::to_string(index) + " ('" + name +
               "') cannot be supplied as " + sx::dtype_name(storage_dtype) +
               " (float32 or bfloat16 storage)";
    return false;
  }
  if (storage_dtype == sx::DType::BFloat16 &&
      (index >= s.weight_bf16_ok.size() || !s.weight_bf16_ok[index])) {
    if (error)
      *error = "bind_weight: weight " + std::to_string(index) + " ('" + name +
               "') is read where a bfloat16 buffer cannot be widened in the "
               "kernel (only a matmul/gemm B operand or an embedding table)";
    return false;
  }
  if (device_buffer == 0) {
    if (error)
      *error = "the buffer for weight '" + name + "' is null";
    return false;
  }
  // The launches recorded so far baked in the previous buffer address.
#ifdef SONICBOOM_USE_CUDA
  if (s.graph_exec != nullptr) {
    detail::dev_graph_free(s.graph_exec);
    s.graph_exec = nullptr;
    s.captured_key.clear();
  }
#endif
  const TensorId id = s.weight_ids[index];
  s.buffers[id.value] = device_buffer;
  s.storage[id.value] = storage_dtype;
  s.weight_info[index].bound = true;
  return true;
}

bool DeviceGraph::bind_output_state(std::size_t index,
                                    std::uint64_t device_buffer,
                                    std::string* error) {
  Impl& s = *impl_;
  if (index >= s.output_info.size()) {
    if (error)
      *error = "bind_output_state: output index " + std::to_string(index) +
               " is out of range (" + std::to_string(s.output_info.size()) +
               " output(s))";
    return false;
  }
  const std::string& name = s.output_info[index].name;
  if (s.output_info[index].dtype != sx::DType::Float32) {
    if (error)
      *error = "bind_output_state: output " + std::to_string(index) + " ('" +
               name + "') is not float32";
    return false;
  }
  if (device_buffer == 0) {
    if (error)
      *error = "bind_output_state: the buffer for output " +
               std::to_string(index) + " ('" + name + "') is null";
    return false;
  }
  // When the output owns a private non-arena slot, make the state store's
  // buffer the output buffer directly: the graph writes the new state there,
  // so no private copy of the output or per-run device copy is needed. The
  // copy fallback stays for outputs that share a slot or live in an arena.
  if (index < s.output_ids.size() &&
      s.output_ids[index].value < s.buffers.size() &&
      s.output_ids[index].value < s.tensor_slot.size()) {
    const TensorId oid = s.output_ids[index];
    const std::int64_t six = s.tensor_slot[oid.value];
    if (six >= 0 && static_cast<std::size_t>(six) < s.slot_deferred.size()) {
      const std::size_t cs = static_cast<std::size_t>(six);
      // The output may be a reshape of a same-slot operand (flat
      // reinterpretation, no copy). Those reshape aliases must share the
      // output buffer; every other tensor in the slot is an unrelated
      // temporary whose live range ended earlier (class reuse). If only the
      // reshape alias chain occupies the slot, the state store buffer can be
      // the chain's buffer directly. A slot with unrelated temporaries keeps
      // the copy fallback: redirecting them to the state store buffer would
      // clobber the bound input state before the graph finishes reading it.
      std::vector<bool> alias(s.tensor_slot.size(), false);
      alias[oid.value] = true;
      bool alias_changed = true;
      while (alias_changed) {
        alias_changed = false;
        for (const GraphNodeDesc& n : s.graph.nodes) {
          if (n.op != OpKind::Reshape || n.inputs.size() != 1 ||
              n.outputs.size() != 1)
            continue;
          const TensorId rin = n.inputs[0];
          const TensorId rout = n.outputs[0];
          if (rout.value < alias.size() && rin.value < alias.size() &&
              alias[rout.value] && !alias[rin.value] &&
              s.tensor_slot[rin.value] == six) {
            alias[rin.value] = true;
            alias_changed = true;
          }
        }
      }
      bool blocked = false;
      for (std::size_t t = 0; t < s.tensor_slot.size(); ++t)
        if (t != oid.value && s.tensor_slot[t] == six && !alias[t]) {
          blocked = true;
          break;
        }
      // A deferred output slot has no buffer yet; claim it directly for the
      // state store. Otherwise find its private allocated slot buffer.
      bool direct = false;
      if (!blocked && s.slot_deferred[cs]) {
        s.slot_deferred[cs] = false;
        const std::uint64_t planned = s.slot_plan_bytes[cs];
        s.activation_bytes =
            s.activation_bytes > planned ? s.activation_bytes - planned : 0;
        direct = true;
      } else if (!blocked && !s.slot_in_arena.empty()) {
        const std::uint64_t current = s.buffers[oid.value];
        for (std::size_t k = 0; k < s.slot_buffers.size(); ++k) {
          if (s.slot_buffers[k] == 0 || s.slot_in_arena[k] ||
              s.slot_buffers[k] != current)
            continue;
          const std::uint64_t old = s.slot_buffers[k];
#ifdef SONICBOOM_USE_CUDA
          if (old != 0) detail::dev_free(old);
#else
          (void)old;
#endif
          s.slot_buffers[k] = 0;
          const std::uint64_t planned = s.slot_sizes[k];
          s.activation_bytes =
              s.activation_bytes > planned ? s.activation_bytes - planned : 0;
          direct = true;
          break;
        }
      }
      if (direct) {
#ifdef SONICBOOM_USE_CUDA
        if (s.graph_exec != nullptr) {
          detail::dev_graph_free(s.graph_exec);
          s.graph_exec = nullptr;
          s.captured_key.clear();
        }
#endif
        for (std::size_t t = 0; t < s.tensor_slot.size(); ++t)
          if (t < alias.size() && alias[t]) {
            s.buffers[t] = device_buffer;
            s.storage[t] = sx::DType::Float32;
          }
        s.bound_outputs.erase(
            std::remove_if(s.bound_outputs.begin(), s.bound_outputs.end(),
                           [index](const auto& entry) {
                             return entry.first == index;
                           }),
            s.bound_outputs.end());
        return true;
      }
    }
  }
  for (auto& entry : s.bound_outputs)
    if (entry.first == index) {
      entry.second = device_buffer;
      return true;
    }
  s.bound_outputs.emplace_back(index, device_buffer);
  return true;
}

bool DeviceGraph::input_is_bound(std::size_t index) const noexcept {
  return index < impl_->bound_input.size() && impl_->bound_input[index];
}

bool DeviceGraph::input_supports_storage_bf16(std::size_t index) const noexcept {
  return index < impl_->input_bf16_ok.size() && impl_->input_bf16_ok[index];
}

bool DeviceGraph::bind_input(std::size_t index, std::uint64_t device_buffer,
                             std::string* error) {
  return bind_input(index, device_buffer, sx::DType::Float32, error);
}

bool DeviceGraph::bind_input(std::size_t index, std::uint64_t device_buffer,
                             sx::DType storage_dtype, std::string* error) {
  Impl& s = *impl_;
  if (index >= s.input_ids.size()) {
    if (error)
      *error = "bind_input: input index " + std::to_string(index) +
               " is out of range (" + std::to_string(s.input_ids.size()) +
               " input(s))";
    return false;
  }
  const std::string& name = s.input_info[index].name;
  if (storage_dtype != sx::DType::Float32 &&
      storage_dtype != sx::DType::BFloat16) {
    if (error)
      *error = "bind_input: input " + std::to_string(index) + " ('" + name +
               "') cannot be supplied as " + sx::dtype_name(storage_dtype) +
               " (float32 or bfloat16 storage)";
    return false;
  }
  if (storage_dtype == sx::DType::BFloat16 &&
      (index >= s.input_bf16_ok.size() || !s.input_bf16_ok[index])) {
    if (error)
      *error = "bind_input: input " + std::to_string(index) + " ('" + name +
               "') is read where a bfloat16 buffer cannot be widened in the "
               "kernel (only a matmul/gemm B operand or an embedding table)";
    return false;
  }
  if (s.state_uploaded) {
    if (error)
      *error = "bind_input: bind input " + std::to_string(index) + " ('" +
               name + "') before the first run";
    return false;
  }
  if (device_buffer == 0) {
    if (error)
      *error = "bind_input: the buffer for input " + std::to_string(index) +
               " ('" + name + "') is null";
    return false;
  }
  // The launches recorded so far baked in the previous buffer address.
#ifdef SONICBOOM_USE_CUDA
  if (s.graph_exec != nullptr) {
    detail::dev_graph_free(s.graph_exec);
    s.graph_exec = nullptr;
    s.captured_key.clear();
  }
#endif
  const TensorId id = s.input_ids[index];
  const std::uint64_t old = s.buffers[id.value];
  auto stored_bytes = [&](sx::DType d) {
    return (s.input_info[index].num_bytes / sizeof(float)) * sx::dtype_size(d);
  };
  s.bound_input.resize(s.input_ids.size(), false);
  s.bound_storage.resize(s.input_ids.size(), sx::DType::Float32);
  if (s.bound_input[index])
    s.bound_input_bytes -= stored_bytes(s.bound_storage[index]);
  s.bound_input[index] = true;
  s.bound_storage[index] = storage_dtype;
  s.bound_input_bytes += stored_bytes(storage_dtype);
  if (index < s.pinned_input.size()) s.pinned_input[index] = false;
  s.buffers[id.value] = device_buffer;
  s.storage[id.value] = storage_dtype;
  // A deferred slot (see compile) has no allocation yet: the bound buffer is
  // the slot now, and every tensor the planner put in it addresses it. For a
  // frozen weight that is the weight alone, since an input's slot is private.
  const std::int64_t six =
      id.value < s.tensor_slot.size() ? s.tensor_slot[id.value] : -1;
  if (six >= 0 && static_cast<std::size_t>(six) < s.slot_deferred.size() &&
      s.slot_deferred[static_cast<std::size_t>(six)]) {
    s.slot_deferred[static_cast<std::size_t>(six)] = false;
    s.activation_bytes -= s.slot_plan_bytes[static_cast<std::size_t>(six)];
    for (std::size_t t = 0; t < s.buffers.size(); ++t)
      if (t != id.value && s.tensor_slot[t] == six)
        s.buffers[t] = device_buffer;
  }
  // A resident input's slot is aliased by the in-place results the graph
  // writes through it (the AdamW carry, the accumulator update). They must
  // address the bound buffer too, exactly as the input does, so the graph's
  // next-value writes land in the store; the old slot's allocation is then
  // unreferenced and released below.
  if (old != 0 && old != device_buffer)
    for (std::size_t t = 0; t < s.buffers.size(); ++t)
      if (t != id.value && s.buffers[t] == old) s.buffers[t] = device_buffer;
  // Release the slot copy compile made for this input. The reuse pass never
  // lends an input's slot to another tensor and any resident carry has been
  // moved to the bound buffer above, so the slot is the input's own; the scan
  // is kept as a guard.
  if (old != 0 && old != device_buffer) {
    bool shared = false;
    for (std::size_t t = 0; t < s.buffers.size(); ++t)
      if (t != id.value && s.buffers[t] == old) {
        shared = true;
        break;
      }
    if (!shared)
      for (std::size_t k = 0; k < s.slot_buffers.size(); ++k)
        if (s.slot_buffers[k] == old) {
          // An input's slot is private by construction (inputs are persistent
          // tensors and never arena views), so its allocation is released.
          const bool was_arena = s.slot_in_arena[k];
          s.activation_bytes -= s.slot_sizes[k];
          s.slot_buffers.erase(s.slot_buffers.begin() +
                               static_cast<std::ptrdiff_t>(k));
          s.slot_sizes.erase(s.slot_sizes.begin() +
                             static_cast<std::ptrdiff_t>(k));
          s.slot_in_arena.erase(s.slot_in_arena.begin() +
                                static_cast<std::ptrdiff_t>(k));
          s.slot_arena_offset.erase(s.slot_arena_offset.begin() +
                                    static_cast<std::ptrdiff_t>(k));
#ifdef SONICBOOM_USE_CUDA
          if (!was_arena) detail::dev_free(old);
#else
          (void)was_arena;
          (void)old;
#endif
          break;
        }
  }
  return true;
}

void DeviceGraph::set_capture(bool on) noexcept {
  impl_->capture_enabled = on;
#ifndef SONICBOOM_USE_CUDA
  (void)on;
#else
  if (!on && impl_->graph_exec != nullptr) {
    detail::dev_graph_free(impl_->graph_exec);
    impl_->graph_exec = nullptr;
    impl_->captured_key.clear();
  }
#endif
}

bool DeviceGraph::capture_enabled() const noexcept {
  return impl_->capture_enabled;
}

DeviceGraph::MemoryStats DeviceGraph::memory_stats() const noexcept {
  return impl_->stats();
}

// --- node dispatch ----------------------------------------------------------

namespace {

// What a node launch reads: the graph (shapes, dtypes) and the one device
// buffer per tensor id. Small enough to rebuild per step.
struct NodeContext {
  const Graph& graph;
  const std::vector<std::uint64_t>& buffers;
  // The dtype each tensor's buffer holds, by tensor id: float32 except a
  // frozen operand bound in its stored bf16 form (see bind_input).
  const std::vector<sx::DType>& storage;
  std::uint64_t ce_scratch = 0;
  std::uint64_t lm_scratch = 0;
  std::uint64_t lm_row_loss_off = 16;
  std::uint64_t lm_logits_off = 16;
  std::uint64_t gdn_scratch = 0;
  bool inference = false;
  // The contraction ops may use the TF32 tensor-core kernels. Inference: the
  // default fidelity profile (SONICBOOM_FIDELITY=strict turns it off).
  // Training: only under the opt-in Precision::Tf32 profile.
  bool tf32 = false;
};

// SONICBOOM_ADAMW_LR_ATTR=1 restores the pre-lr-tensor behaviour: a sixth
// (learning-rate) operand is ignored and the node's `lr` attribute is used
// instead. It is the ablation switch for the lr-input form; unset or 0 leaves
// the operand in charge. Read per execution so a test can toggle it.
bool adamw_lr_attr_mode() {
  const char* e = std::getenv("SONICBOOM_ADAMW_LR_ATTR");
  return e && *e && !(e[0] == '0' && e[1] == '\0');
}

// The inference numerics profile. SONICBOOM_FIDELITY=strict keeps plain FP32
// FMA; unset (or any other value) is the default TF32 profile. Read per
// execution because a test drives both profiles from one process.
bool tf32_fidelity() {
  const char* e = std::getenv("SONICBOOM_FIDELITY");
  return !(e && std::strcmp(e, "strict") == 0);
}

#ifdef SONICBOOM_USE_CUDA
bool dispatch_node(const NodeContext& s, const GraphNodeDesc& n,
                   std::string* error) {
  auto buf = [&](TensorId id) { return s.buffers[id.value]; };
  auto shape = [&](TensorId id) { return s.graph.tensors[id.value].shape; };
  auto numel = [&](TensorId id) { return numel_of(s.graph.tensors[id.value].shape); };
  auto dtype = [&](TensorId id) { return s.graph.tensors[id.value].dtype; };
  auto tensor = [&](TensorId id) -> const TensorDesc& {
    return s.graph.tensors[id.value];
  };
  auto fail = [&](const std::string& why) {
    *error = "node '" + n.name + "' (" + op_text(n) + "): " + why;
    return false;
  };
  auto arity = [&](std::size_t in, std::size_t out) {
    if (n.inputs.size() != in || n.outputs.size() != out)
      return fail("expected " + std::to_string(in) + " input(s) and " +
                  std::to_string(out) + " result(s), got " +
                  std::to_string(n.inputs.size()) + " and " +
                  std::to_string(n.outputs.size()));
    return true;
  };

  // Every kernel below reads float32; the graph's dtypes are the tracer's, and
  // a backward graph is float32 throughout.
  auto is_f32 = [&](TensorId id) {
    return tensor(id).dtype == sx::DType::Float32;
  };
  // A frozen weight bound in its storage dtype (float32 or bfloat16); only the
  // B operand of a matmul/gemm and an embedding table can be stored bf16, and
  // their loaders widen it exactly.
  auto b_bf16 = [&](TensorId id) {
    return id.value < s.storage.size() &&
           s.storage[id.value] == sx::DType::BFloat16;
  };

  try {
    switch (n.op) {
    case OpKind::Matmul: {
      if (!arity(2, 1)) return false;
      const auto a = shape(n.inputs[0]);
      const auto b = shape(n.inputs[1]);
      if (a.size() != 2 || b.size() != 2) return fail("expects rank-2 operands");
      // The fast profile takes the same contraction as an NN GEMM; it is the
      // TF32/tiled kernel when eligible and the f32 tiled kernel otherwise.
      // Strict keeps the reference kernel (double accumulation, one thread per
      // output).
      const bool ok =
          s.tf32
              ? detail::graph_gemm(buf(n.outputs[0]), buf(n.inputs[0]),
                                   buf(n.inputs[1]), 0, a[0], a[1], b[1],
                                   /*trans_a=*/false, /*trans_b=*/false, 1.0f,
                                   1.0f, false, true, b_bf16(n.inputs[1]))
              : detail::graph_matmul(buf(n.outputs[0]), buf(n.inputs[0]),
                                     buf(n.inputs[1]), a[0], a[1], b[1],
                                     b_bf16(n.inputs[1]));
      if (!ok) return fail("kernel launch failed");
      return true;
    }
    case OpKind::Bmm: {
      if (!arity(2, 1)) return false;
      const auto a = shape(n.inputs[0]);
      const auto b = shape(n.inputs[1]);
      if (a.size() != 3 || b.size() != 3)
        return fail("expects rank-3 operands");
      // A Forward-mode graph gets the tiled f32 kernel: the training kernel
      // (double accumulation, one thread per output) is far too slow for an
      // inference estimator, and would dominate a Flow decode. The training
      // fast profile takes the same tiled kernel; strict keeps the reference.
      const bool ok =
          (s.inference || s.tf32)
              ? detail::graph_bmm_f32(buf(n.outputs[0]), buf(n.inputs[0]),
                                      buf(n.inputs[1]), a[0], a[1], a[2], b[2],
                                      false)
              : detail::graph_bmm(buf(n.outputs[0]), buf(n.inputs[0]),
                                  buf(n.inputs[1]), a[0], a[1], a[2], b[2]);
      if (!ok) return fail("kernel launch failed");
      return true;
    }
    case OpKind::FlashMaskedAttention: {
      if (n.inputs.size() != 5 || n.outputs.size() != 1)
        return fail("attention expects q, k, v, mask and scale operands");
      const auto q = shape(n.inputs[0]);
      if (q.size() != 3 || q[2] != 64)
        return fail("attention computes a 64-wide head");
      if (shape(n.inputs[1]) != q || shape(n.inputs[2]) != q)
        return fail("q, k and v must share their shape");
      const auto m = shape(n.inputs[3]);
      if (m.size() != 1 || m[0] != q[1])
        return fail("the mask must be one vector of the key positions");
      if (numel(n.inputs[4]) != 1)
        return fail("the scale must hold one element");
      if (!detail::graph_attention(buf(n.outputs[0]), buf(n.inputs[0]),
                                   buf(n.inputs[1]), buf(n.inputs[2]),
                                   buf(n.inputs[3]), buf(n.inputs[4]), q[0],
                                   q[1], q[2], s.tf32))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Gemm: {
      const std::int64_t sibling = int_attr(n, "sibling_count", 1);
      if (sibling > 1) {
        if (sibling > 3)
          return fail("gemm sibling_count supports at most 3");
        if (n.outputs.size() != static_cast<std::size_t>(sibling))
          return fail("gemm sibling result count does not match");
        if (n.inputs.size() < 1 + static_cast<std::size_t>(sibling))
          return fail("gemm sibling inputs are missing weights");
        const auto out0 = shape(n.outputs[0]);
        if (out0.size() != 2)
          return fail("gemm requires a rank-2 output");
        const auto w0 = shape(n.inputs[1]);
        if (w0.size() != 2)
          return fail("gemm requires a rank-2 weight");
        const std::int64_t M = out0[0];
        const std::int64_t K = w0[1];
        const float alpha = float_attr(n, "alpha", 1.0f);
        const float beta = float_attr(n, "beta", 1.0f);
        std::int64_t N[3] = {0, 0, 0};
        std::uint64_t C[3] = {0, 0, 0};
        std::uint64_t B[3] = {0, 0, 0};
        std::uint64_t bias[3] = {0, 0, 0};
        bool bias_full[3] = {false, false, false};
        bool all_f32 = true;
        for (std::int64_t k = 0; k < sibling; ++k) {
          const auto w = shape(n.inputs[static_cast<std::size_t>(1 + k)]);
          const auto out = shape(n.outputs[static_cast<std::size_t>(k)]);
          if (w.size() != 2 || out.size() != 2 || w[1] != K ||
              out[0] != M || out[1] != w[0])
            return fail("gemm sibling shapes do not match");
          N[k] = out[1];
          C[k] = buf(n.outputs[static_cast<std::size_t>(k)]);
          B[k] = buf(n.inputs[static_cast<std::size_t>(1 + k)]);
          all_f32 = all_f32 &&
                    !b_bf16(n.inputs[static_cast<std::size_t>(1 + k)]);
          const std::int64_t bi =
              int_attr(n, "sbias" + std::to_string(k), -1);
          if (bi >= 0 && static_cast<std::size_t>(bi) < n.inputs.size()) {
            bias[k] = buf(n.inputs[static_cast<std::size_t>(bi)]);
            const std::int64_t bn =
                numel(n.inputs[static_cast<std::size_t>(bi)]);
            bias_full[k] = bn == M * N[k];
          }
        }
        if (all_f32 && s.tf32) {
          if (!detail::graph_gemm_sibling(
                  static_cast<int>(sibling), C[0], C[1], C[2], buf(n.inputs[0]),
                  B[0], B[1], B[2], bias[0], bias[1], bias[2], M, K, N[0],
                  N[1], N[2], alpha, beta, bias_full[0] ? 1 : 0,
                  bias_full[1] ? 1 : 0, bias_full[2] ? 1 : 0, true))
            return fail("kernel launch failed");
          return true;
        }
        for (std::int64_t k = 0; k < sibling; ++k) {
          if (!detail::graph_gemm(C[k], buf(n.inputs[0]), B[k], bias[k], M, K,
                                  N[k], false, true, alpha, beta,
                                  bias_full[k], s.tf32,
                                  b_bf16(n.inputs[static_cast<std::size_t>(1 + k)])))
            return fail("kernel launch failed");
        }
        return true;
      }
      if (n.inputs.size() < 2 || n.inputs.size() > 3)
        return fail("gemm expects 2 or 3 inputs");
      const auto a = shape(n.inputs[0]);
      const auto b = shape(n.inputs[1]);
      const auto out = shape(n.outputs[0]);
      if (a.empty() || b.size() != 2 || out.size() != 2)
        return fail("gemm requires a ranked A, rank-2 B and output");
      const bool trans_a = int_attr(n, "transA", 0) != 0;
      const bool trans_b = int_attr(n, "transB", 0) != 0;
      const std::int64_t M = out[0], N = out[1];
      const std::int64_t K = a.size() == 2 ? (trans_a ? a[0] : a[1])
                                           : (trans_b ? b[1] : b[0]);
      if (numel(n.inputs[0]) != M * K)
        return fail("gemm A element count does not match M*K");
      std::uint64_t bias = 0;
      bool bias_full = false;
      if (n.inputs.size() == 3) {
        bias = buf(n.inputs[2]);
        const std::int64_t bn = numel(n.inputs[2]);
        if (bn == M * N)
          bias_full = true;
        else if (bn != N)
          return fail("gemm bias must have N or M*N elements");
      }
      if (!detail::graph_gemm(buf(n.outputs[0]), buf(n.inputs[0]),
                              buf(n.inputs[1]), bias, M, K, N, trans_a,
                              trans_b, float_attr(n, "alpha", 1.0f),
                              float_attr(n, "beta", 1.0f), bias_full,
                              s.tf32, b_bf16(n.inputs[1])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Embedding: {
      if (!arity(2, 1)) return false;
      if (tensor(n.inputs[0]).dtype != sx::DType::Int32)
        return fail("indices must be int32");
      const auto table = shape(n.inputs[1]);
      if (table.size() != 2) return fail("expects a [rows, dim] table");
      if (!detail::graph_embedding(buf(n.outputs[0]), buf(n.inputs[0]),
                                   buf(n.inputs[1]), numel(n.inputs[0]),
                                   table[1], b_bf16(n.inputs[1])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Permute: {
      if (!arity(1, 1)) return false;
      const auto dims = ints_attr(n, "dims");
      const auto in = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      if (dims.size() != in.size() || out.size() != in.size())
        return fail("`dims` does not describe a permutation of the operand");
      const auto src = row_major_strides(in);
      std::vector<std::int64_t> src_strides;
      src_strides.reserve(dims.size());
      for (std::int64_t d : dims) {
        if (d < 0 || static_cast<std::size_t>(d) >= in.size())
          return fail("`dims` axis out of range");
        src_strides.push_back(src[static_cast<std::size_t>(d)]);
      }
      if (!detail::graph_permute(buf(n.outputs[0]), buf(n.inputs[0]),
                                 src_strides.data(),
                                 static_cast<std::int64_t>(out.size()),
                                 numel(n.outputs[0]), out.data()))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::IndexSelect: {
      if (!arity(2, 1)) return false;
      if (int_attr(n, "axis", 0) != 0)
        return fail("only axis 0 is supported on the device");
      const auto table = shape(n.inputs[0]);
      const auto ids = shape(n.inputs[1]);
      if (table.size() != 2 || ids.size() != 1)
        return fail("expects a [rows, dim] table and 1-D indices");
      if (tensor(n.inputs[1]).dtype != sx::DType::Int32)
        return fail("indices must be int32");
      const bool table_bf16 = b_bf16(n.inputs[0]);
      if (!detail::graph_index_select(buf(n.outputs[0]), buf(n.inputs[0]),
                                      buf(n.inputs[1]), ids[0], table[1],
                                      table_bf16))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::ReduceSum: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      std::uint64_t mask = 0;
      for (std::int64_t a : ints_attr(n, "axes")) {
        if (a < 0) a += static_cast<std::int64_t>(in.size());
        if (a < 0 || static_cast<std::size_t>(a) >= in.size())
          return fail("`axes` out of range");
        mask |= std::uint64_t(1) << static_cast<unsigned>(a);
      }
      const auto out = shape(n.outputs[0]);
      const auto in_strides = row_major_strides(in);
      if (!detail::graph_reduce_sum(buf(n.outputs[0]), buf(n.inputs[0]),
                                    in.data(), in_strides.data(), out.data(),
                                    static_cast<std::int64_t>(in.size()), mask,
                                    numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Reshape: {
      if (!arity(1, 1)) return false;
      if (numel(n.inputs[0]) != numel(n.outputs[0]))
        return fail("element count differs");
      // A row-major reshape is a flat reinterpretation: when the compiler
      // aliased the result onto its operand's buffer there is nothing to copy.
      if (buf(n.outputs[0]) == buf(n.inputs[0])) return true;
      if (!detail::dev_copy(buf(n.outputs[0]), buf(n.inputs[0]),
                            numel(n.inputs[0])))
        return fail("copy failed");
      return true;
    }
    case OpKind::Add:
    case OpKind::Mul: {
      if (!arity(2, 1)) return false;
      const auto out = shape(n.outputs[0]);
      const auto sa = broadcast_strides(out, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out, shape(n.inputs[1]));
      const std::int64_t n_out = numel(n.outputs[0]);
      const bool ok =
          n.op == OpKind::Add
              ? detail::graph_add(buf(n.outputs[0]), buf(n.inputs[0]),
                                  buf(n.inputs[1]), sa.data(), sb.data(),
                                  out.data(),
                                  static_cast<std::int64_t>(out.size()), n_out)
              : detail::graph_mul(buf(n.outputs[0]), buf(n.inputs[0]),
                                  buf(n.inputs[1]), sa.data(), sb.data(),
                                  out.data(),
                                  static_cast<std::int64_t>(out.size()), n_out);
      return ok ? true : fail("kernel launch failed");
    }
    case OpKind::Relu: {
      if (!arity(1, 1)) return false;
      const bool ok = detail::graph_relu(buf(n.outputs[0]), buf(n.inputs[0]),
                                         numel(n.outputs[0]));
      return ok ? true : fail("kernel launch failed");
    }
    case OpKind::Softmax: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      const std::int64_t cols = in.empty() ? 1 : in.back();
      if (!detail::graph_softmax(buf(n.outputs[0]), buf(n.inputs[0]),
                                 numel(n.inputs[0]) / cols, cols))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::RmsNorm: {
      if (!arity(2, 1)) return false;
      const auto x = shape(n.inputs[0]);
      const std::int64_t dim = x.empty() ? 1 : x.back();
      if (!is_f32(n.inputs[1])) return fail("the weight must be float32");
      if (!detail::graph_rms_norm(buf(n.outputs[0]), buf(n.inputs[0]),
                                  buf(n.inputs[1]), numel(n.inputs[0]) / dim,
                                  dim, float_attr(n, "eps", 1e-6f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Rope: {
      if (!arity(1, 1)) return false;
      const auto x = shape(n.inputs[0]);
      const std::int64_t head_dim = int_attr(n, "head_dim", 0);
      if (head_dim <= 0 || x.empty() || x.back() % head_dim != 0)
        return fail("`head_dim` does not divide the last dimension");
      const std::int64_t heads = x.back() / head_dim;
      const std::int64_t rows = numel(n.inputs[0]) / x.back();
      // The rotation is in place, and a graph result cannot overwrite its
      // operand (another node may read it): rotate a copy.
      if (!detail::dev_copy(buf(n.outputs[0]), buf(n.inputs[0]),
                            numel(n.inputs[0])))
        return fail("copy failed");
      if (!detail::graph_rope_inplace(
              buf(n.outputs[0]), rows, heads, head_dim,
              static_cast<std::uint64_t>(int_attr(n, "pos0", 0)),
              float_attr(n, "theta_base", 10000.0f),
              float_attr(n, "freq_scale", 1.0f),
              int_attr(n, "rot_dims", 0)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::SiluMul: {
      if (!arity(2, 1)) return false;
      if (!detail::graph_silu_mul(buf(n.outputs[0]), buf(n.inputs[0]),
                                  buf(n.inputs[1]), numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::CrossEntropy: {
      if (!arity(2, 1)) return false;
      const auto logits = shape(n.inputs[0]);
      if (logits.size() != 2) return fail("expects [rows, cols] logits");
      if (tensor(n.inputs[1]).dtype != sx::DType::Int32)
        return fail("targets must be int32");
      if (!detail::graph_cross_entropy(buf(n.outputs[0]), buf(n.inputs[0]),
                                       buf(n.inputs[1]), logits[0], logits[1],
                                       s.ce_scratch))
        return fail("kernel launch failed");
      return true;
    }

    case OpKind::LmHeadLoss: {
      if (!arity(3, 1)) return false;
      const auto hidden = shape(n.inputs[0]);
      const auto emb = shape(n.inputs[1]);
      if (hidden.size() != 2 || emb.size() != 2)
        return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
      if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
      if (tensor(n.inputs[2]).dtype != sx::DType::Int32)
        return fail("targets must be int32");
      if (numel(n.inputs[2]) != hidden[0])
        return fail("targets must have one entry per hidden row");
      const std::int64_t chunk_t = int_attr(n, "chunk_t", 64);
      if (!detail::graph_lm_head_loss(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              buf(n.inputs[2]), hidden[0], hidden[1], emb[0], chunk_t,
              s.lm_scratch, s.lm_row_loss_off, s.lm_logits_off,
              s.tf32 && !s.inference, b_bf16(n.inputs[1])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::LmHeadLossBwd: {
      if (!arity(4, 1)) return false;
      const auto hidden = shape(n.inputs[0]);
      const auto emb = shape(n.inputs[1]);
      if (hidden.size() != 2 || emb.size() != 2)
        return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
      if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
      if (tensor(n.inputs[2]).dtype != sx::DType::Int32)
        return fail("targets must be int32");
      if (numel(n.inputs[2]) != hidden[0])
        return fail("targets must have one entry per hidden row");
      if (numel(n.inputs[3]) != 1 || !is_f32(n.inputs[3]))
        return fail("seed must be a one-element float32 tensor");
      const std::int64_t chunk_t = int_attr(n, "chunk_t", 64);
      if (!detail::graph_lm_head_loss_bwd(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              buf(n.inputs[2]), buf(n.inputs[3]), hidden[0], hidden[1],
              emb[0], chunk_t, s.lm_scratch, s.lm_logits_off,
              s.tf32 && !s.inference, b_bf16(n.inputs[1])))
        return fail("kernel launch failed");
      return true;
    }

    // --- fused adjoints (backward_internal.h) ------------------------------
    case OpKind::MatmulBwd: {
      if (!arity(3, 2)) return false;
      const auto a = shape(n.inputs[0]);
      const auto b = shape(n.inputs[1]);
      if (a.size() != 2 || b.size() != 2)
        return fail("expects rank-2 operands");
      // Fast profiles take the VJP as two GEMMs: dA = dY @ B^T is NT and
      // dB = A^T @ dY is TN; the TF32 tile reads both transposed layouts, so
      // both products run on the tensor cores. Strict keeps the reference
      // double-accumulation kernels. ALPHA is the scale the folding pass
      // moved here from a `mul(dY, s)`; it is 1 unless that fold fired.
      const float alpha = float_attr(n, "alpha", 1.0f);
      const bool ok =
          s.tf32 && !s.inference
              ? (detail::graph_gemm(buf(n.outputs[0]), buf(n.inputs[2]),
                                    buf(n.inputs[1]), 0, a[0], b[1], a[1],
                                    /*trans_a=*/false, /*trans_b=*/true, alpha,
                                    1.0f, false, true) &&
                 detail::graph_gemm(buf(n.outputs[1]), buf(n.inputs[0]),
                                    buf(n.inputs[2]), 0, a[1], a[0], b[1],
                                    /*trans_a=*/true, /*trans_b=*/false, alpha,
                                    1.0f, false, true))
              : detail::matmul_bwd_dev(buf(n.outputs[0]), buf(n.outputs[1]),
                                       buf(n.inputs[0]), buf(n.inputs[1]),
                                       buf(n.inputs[2]), a[0], a[1], b[1],
                                       alpha);
      if (!ok) return fail("kernel launch failed");
      return true;
    }
    case OpKind::SoftmaxBwd: {
      if (!arity(2, 1)) return false;
      const auto y = shape(n.inputs[0]);
      const std::int64_t cols = y.empty() ? 1 : y.back();
      if (!detail::softmax_bwd_dev(buf(n.outputs[0]), buf(n.inputs[0]),
                                   buf(n.inputs[1]),
                                   numel(n.inputs[0]) / cols, cols))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::CrossEntropyBwd: {
      if (!arity(2, 2)) return false;
      const auto logits = shape(n.inputs[0]);
      if (logits.size() != 2) return fail("expects [rows, cols] logits");
      if (tensor(n.inputs[1]).dtype != sx::DType::Int32)
        return fail("targets must be int32");
      if (!detail::cross_entropy_bwd_dev(
              buf(n.outputs[0]), buf(n.outputs[1]), buf(n.inputs[0]),
              buf(n.inputs[1]), logits[0], logits[1]))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::RmsNormBwd: {
      if (!arity(3, 2)) return false;
      const auto x = shape(n.inputs[0]);
      const std::int64_t dim = x.empty() ? 1 : x.back();
      if (!detail::rmsnorm_bwd_dev(
              buf(n.outputs[0]), buf(n.outputs[1]), buf(n.inputs[0]),
              buf(n.inputs[1]), buf(n.inputs[2]), numel(n.inputs[0]) / dim,
              dim, float_attr(n, "eps", 1e-6f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::RopeBwd: {
      if (!arity(1, 1)) return false;
      const auto x = shape(n.inputs[0]);
      const std::int64_t head_dim = int_attr(n, "head_dim", 0);
      if (head_dim <= 0 || x.empty() || x.back() % head_dim != 0)
        return fail("`head_dim` does not divide the last dimension");
      const std::int64_t heads = x.back() / head_dim;
      const std::int64_t rows = numel(n.inputs[0]) / x.back();
      if (!detail::rope_bwd_dev(
              buf(n.outputs[0]), buf(n.inputs[0]), rows, heads, head_dim,
              static_cast<std::uint64_t>(int_attr(n, "pos0", 0)),
              float_attr(n, "theta_base", 10000.0f),
              float_attr(n, "freq_scale", 1.0f),
              int_attr(n, "rot_dims", 0)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::SiluMulBwd: {
      if (!arity(3, 2)) return false;
      if (!detail::silu_mul_bwd_dev(buf(n.outputs[0]), buf(n.outputs[1]),
                                    buf(n.inputs[0]), buf(n.inputs[1]),
                                    buf(n.inputs[2]), numel(n.inputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::EmbeddingBwd: {
      if (!arity(2, 1)) return false;
      if (tensor(n.inputs[0]).dtype != sx::DType::Int32)
        return fail("token ids must be int32");
      const auto dy = shape(n.inputs[1]);
      if (dy.size() != 2) return fail("expects [rows, dim] gradients");
      const std::int64_t vocab = int_attr(n, "vocab", 0);
      if (vocab <= 0) return fail("`vocab` must be positive");
      if (!detail::embedding_bwd_dev(buf(n.outputs[0]), buf(n.inputs[0]),
                                     buf(n.inputs[1]), dy[0], dy[1], vocab))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::AdamW: {
      if (n.outputs.size() != 3 ||
          (n.inputs.size() != 5 && n.inputs.size() != 6))
        return fail("expected 5 or 6 inputs and 3 results, got " +
                    std::to_string(n.inputs.size()) + " and " +
                    std::to_string(n.outputs.size()));
      if (tensor(n.inputs[4]).dtype != sx::DType::Int32)
        return fail("the step counter must be int32");
      const std::int64_t n_elem = numel(n.inputs[0]);
      const bool lr_operand =
          n.inputs.size() == 6 && !adamw_lr_attr_mode();
      const bool ok =
          lr_operand
              ? detail::graph_adamw_step_lr(
                    buf(n.outputs[0]), buf(n.outputs[1]), buf(n.outputs[2]),
                    buf(n.inputs[0]), buf(n.inputs[1]), buf(n.inputs[2]),
                    buf(n.inputs[3]), n_elem, buf(n.inputs[4]),
                    buf(n.inputs[5]), float_attr(n, "beta1", 0.9f),
                    float_attr(n, "beta2", 0.999f),
                    float_attr(n, "eps", 1e-8f),
                    float_attr(n, "weight_decay", 0.01f))
              : detail::graph_adamw_step(
                    buf(n.outputs[0]), buf(n.outputs[1]), buf(n.outputs[2]),
                    buf(n.inputs[0]), buf(n.inputs[1]), buf(n.inputs[2]),
                    buf(n.inputs[3]), n_elem, buf(n.inputs[4]),
                    float_attr(n, "lr", 1e-3f),
                    float_attr(n, "beta1", 0.9f),
                    float_attr(n, "beta2", 0.999f),
                    float_attr(n, "eps", 1e-8f),
                    float_attr(n, "weight_decay", 0.01f));
      if (!ok) return fail("kernel launch failed");
      return true;
    }
    case OpKind::Conv1d: {
      if (n.inputs.size() != 2 && n.inputs.size() != 3)
        return fail("conv1d expects 2 or 3 inputs");
      if (n.outputs.size() != 1) return fail("conv1d expects one result");
      const auto x = shape(n.inputs[0]);
      const auto w = shape(n.inputs[1]);
      const auto out = shape(n.outputs[0]);
      if (!detail::graph_conv1d(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              n.inputs.size() == 3 ? buf(n.inputs[2]) : 0, x[0], x[1], x[2],
              out[1], w[2], out[2], int_attr(n, "stride", 1),
              int_attr(n, "padding", 0), int_attr(n, "dilation", 1),
              int_attr(n, "groups", 1), s.tf32,
              int_attr(n, "compensated", 0) != 0))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Conv2d: {
      if (n.inputs.size() != 2 && n.inputs.size() != 3)
        return fail("conv2d expects 2 or 3 inputs");
      if (n.outputs.size() != 1) return fail("conv2d expects one result");
      const auto x = shape(n.inputs[0]);
      const auto w = shape(n.inputs[1]);
      const auto out = shape(n.outputs[0]);
      const auto st = int_pair_attr(n, "stride", 1, 1);
      const auto p = int_pair_attr(n, "padding", 0, 0);
      const auto d = int_pair_attr(n, "dilation", 1, 1);
      if (!detail::graph_conv2d(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              n.inputs.size() == 3 ? buf(n.inputs[2]) : 0, x[0], x[1], x[2],
              x[3], out[1], w[2], w[3], out[2], out[3], st.first, st.second,
              p.first, p.second, d.first, d.second, int_attr(n, "groups", 1),
              s.tf32))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::ConvTranspose2d: {
      if (n.inputs.size() != 2 && n.inputs.size() != 3)
        return fail("conv_transpose2d expects 2 or 3 inputs");
      if (n.outputs.size() != 1)
        return fail("conv_transpose2d expects one result");
      const auto x = shape(n.inputs[0]);
      const auto w = shape(n.inputs[1]);
      const auto out = shape(n.outputs[0]);
      const auto st = int_pair_attr(n, "stride", 1, 1);
      const auto p = int_pair_attr(n, "padding", 0, 0);
      if (!detail::graph_conv_transpose2d(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              n.inputs.size() == 3 ? buf(n.inputs[2]) : 0, x[0], x[1], x[2],
              x[3], out[1], w[2], w[3], out[2], out[3], st.first, st.second,
              p.first, p.second, int_attr(n, "groups", 1), s.tf32))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Conv1dBwd: {
      if (!arity(3, 1)) return false;
      const auto x = shape(n.inputs[0]);
      const auto w = shape(n.inputs[1]);
      const auto dy = shape(n.inputs[2]);
      if (!detail::graph_conv1d_bwd(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              buf(n.inputs[2]), x[0], x[1], x[2], w[0], w[2], dy[2],
              int_attr(n, "stride", 1), int_attr(n, "padding", 0),
              int_attr(n, "dilation", 1), int_attr(n, "groups", 1)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::L2NormBwd: {
      if (!arity(2, 1)) return false;
      const auto in = shape(n.inputs[0]);
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      const std::int64_t inner =
          row_major_strides(in)[static_cast<std::size_t>(axis)];
      if (!detail::graph_l2norm_bwd(buf(n.outputs[0]), buf(n.inputs[0]),
                                    buf(n.inputs[1]), numel(n.inputs[0]) /
                                                               (in[axis] * inner),
                                    in[axis], inner,
                                    float_attr(n, "epsilon", 1e-12f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::GdnRecurrence: {
      if (!arity(7, 1)) return false;
      const auto qn = shape(n.inputs[0]);
      const auto v = shape(n.inputs[2]);
      const std::int64_t hk = int_attr(n, "key_heads", 0);
      const std::int64_t hv = int_attr(n, "value_heads", 0);
      const std::int64_t dk = int_attr(n, "key_dim", 0);
      const std::int64_t dv = int_attr(n, "value_dim", 0);
      if (!detail::graph_gdn_recurrence(
              buf(n.outputs[0]), buf(n.inputs[0]), buf(n.inputs[1]),
              buf(n.inputs[2]), buf(n.inputs[3]), buf(n.inputs[4]),
              buf(n.inputs[5]), buf(n.inputs[6]), qn[0], hk, hv, dk, dv))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::GdnRecurrenceBwd: {
      if (!arity(8, 5)) return false;
      const auto qn = shape(n.inputs[0]);
      const std::int64_t hk = int_attr(n, "key_heads", 0);
      const std::int64_t hv = int_attr(n, "value_heads", 0);
      const std::int64_t dk = int_attr(n, "key_dim", 0);
      const std::int64_t dv = int_attr(n, "value_dim", 0);
      if (!detail::graph_gdn_recurrence_bwd(
              buf(n.outputs[0]), buf(n.outputs[1]), buf(n.outputs[2]),
              buf(n.outputs[3]), buf(n.outputs[4]), buf(n.inputs[0]),
              buf(n.inputs[1]), buf(n.inputs[2]), buf(n.inputs[3]),
              buf(n.inputs[4]), buf(n.inputs[5]), buf(n.inputs[6]),
              buf(n.inputs[7]), qn[0], hk, hv, dk, dv, s.gdn_scratch))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Cumsum: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      std::int64_t outer = 1, inner = 1;
      for (std::int64_t d = 0; d < axis; ++d) outer *= in[d];
      for (std::size_t d = axis + 1; d < in.size(); ++d) inner *= in[d];
      if (!detail::graph_cumsum(buf(n.outputs[0]), buf(n.inputs[0]), outer,
                                in[axis], inner))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Greater: {
      if (!arity(2, 1)) return false;
      const auto out = shape(n.outputs[0]);
      const auto sa = broadcast_strides(out, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out, shape(n.inputs[1]));
      if (!detail::graph_greater(buf(n.outputs[0]), buf(n.inputs[0]),
                                 buf(n.inputs[1]), sa.data(), sb.data(),
                                 out.data(),
                                 static_cast<std::int64_t>(out.size()),
                                 numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Remainder: {
      if (!arity(2, 1)) return false;
      const auto out = shape(n.outputs[0]);
      const auto sa = broadcast_strides(out, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out, shape(n.inputs[1]));
      if (!detail::graph_remainder(buf(n.outputs[0]), buf(n.inputs[0]),
                                   buf(n.inputs[1]), sa.data(), sb.data(),
                                   out.data(),
                                   static_cast<std::int64_t>(out.size()),
                                   numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Sub: {
      if (!arity(2, 1)) return false;
      const auto out = shape(n.outputs[0]);
      const auto sa = broadcast_strides(out, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out, shape(n.inputs[1]));
      if (!detail::graph_sub(buf(n.outputs[0]), buf(n.inputs[0]),
                             buf(n.inputs[1]), sa.data(), sb.data(),
                             out.data(),
                             static_cast<std::int64_t>(out.size()),
                             numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Div: {
      if (!arity(2, 1)) return false;
      const auto out = shape(n.outputs[0]);
      const auto sa = broadcast_strides(out, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out, shape(n.inputs[1]));
      if (!detail::graph_div(buf(n.outputs[0]), buf(n.inputs[0]),
                             buf(n.inputs[1]), sa.data(), sb.data(),
                             out.data(),
                             static_cast<std::int64_t>(out.size()),
                             numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Clamp: {
      if (!arity(1, 1)) return false;
      if (!detail::graph_clamp(buf(n.outputs[0]), buf(n.inputs[0]),
                               numel(n.outputs[0]),
                               float_attr(n, "min", -1e38f),
                               float_attr(n, "max", 1e38f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Stft: {
      if (!arity(2, 1)) return false;
      const auto x = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      if (!detail::graph_stft(buf(n.outputs[0]), buf(n.inputs[0]),
                              buf(n.inputs[1]), x[0], x[1],
                              int_attr(n, "n_fft", 0),
                              int_attr(n, "hop", 1), out[2]))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::OverlapAdd: {
      if (!arity(2, 1)) return false;
      const auto fr = shape(n.inputs[0]);
      const auto win = shape(n.inputs[1]);
      const auto out = shape(n.outputs[0]);
      if (!detail::graph_overlap_add(buf(n.outputs[0]), buf(n.inputs[0]),
                                     buf(n.inputs[1]), fr[0], fr[1],
                                     win[0], int_attr(n, "hop", 0), out[2]))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Pad: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      const auto pads = ints_attr(n, "pads");
      if (pads.size() != 2 * in.size())
        return fail("`pads` must hold a begin and an end per axis");
      const std::vector<std::int64_t> begins(pads.begin(),
                                             pads.begin() + in.size());
      if (!detail::graph_pad(buf(n.outputs[0]), buf(n.inputs[0]), out.data(),
                             in.data(), begins.data(),
                             static_cast<std::int64_t>(in.size()),
                             numel(n.outputs[0]),
                             float_attr(n, "value", 0.0f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::RepeatInterleave: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      auto axis = int_attr(n, "axis", 0);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      if (!detail::graph_repeat_interleave(
              buf(n.outputs[0]), buf(n.inputs[0]), out.data(), in.data(),
              static_cast<std::int64_t>(in.size()), axis,
              int_attr(n, "repeats", 1), numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Chunk: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      auto axis = int_attr(n, "axis", 0);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      const std::int64_t chunks = int_attr(n, "chunks", 1);
      const std::int64_t per = (in[axis] + chunks - 1) / chunks;
      std::vector<std::int64_t> starts(in.size(), 0);
      starts[axis] = int_attr(n, "index", 0) * per;
      const auto src = row_major_strides(in);
      if (!detail::graph_slice_copy(buf(n.outputs[0]), buf(n.inputs[0]),
                                    out.data(), src.data(), starts.data(),
                                    static_cast<std::int64_t>(in.size()),
                                    numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Slice: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      const auto out = shape(n.outputs[0]);
      const auto src = row_major_strides(in);
      std::vector<std::int64_t> starts(in.size(), 0);
      std::vector<std::int64_t> strides(src);
      if (find_attr(n, "starts") != nullptr) {
        const auto s_attr = ints_attr(n, "starts");
        const auto axes_attr = ints_attr(n, "axes");
        const bool has_axes = find_attr(n, "axes") != nullptr;
        for (std::size_t k = 0; k < s_attr.size(); ++k) {
          std::int64_t a = has_axes ? axes_attr[k]
                                    : static_cast<std::int64_t>(k);
          if (a < 0) a += static_cast<std::int64_t>(in.size());
          std::int64_t s = s_attr[k];
          if (s < 0) s += in[a];
          starts[static_cast<std::size_t>(a)] = s;
        }
      } else if (find_attr(n, "start") != nullptr) {
        auto axis = int_attr(n, "axis", -1);
        if (axis < 0) axis += static_cast<std::int64_t>(in.size());
        starts[static_cast<std::size_t>(axis)] = int_attr(n, "start", 0);
      } else {
        starts.back() = int_attr(n, "offset", 0);
        strides.back() = int_attr(n, "stride", 1);
      }
      if (!detail::graph_slice_copy(buf(n.outputs[0]), buf(n.inputs[0]),
                                    out.data(), strides.data(), starts.data(),
                                    static_cast<std::int64_t>(in.size()),
                                    numel(n.outputs[0])))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Concat: {
      if (n.inputs.empty() || n.outputs.size() != 1)
        return fail("concat expects at least one operand and one result");
      const auto out = shape(n.outputs[0]);
      auto axis = int_attr(n, "axis", 0);
      if (axis < 0) axis += static_cast<std::int64_t>(out.size());
      std::int64_t offset = 0;
      for (TensorId id : n.inputs) {
        const auto in = shape(id);
        if (!detail::graph_concat_part(
                buf(n.outputs[0]), buf(id), in.data(), out.data(),
                static_cast<std::int64_t>(out.size()), axis, offset,
                numel_of(in)))
          return fail("kernel launch failed");
        offset += in[static_cast<std::size_t>(axis)];
      }
      return true;
    }
    case OpKind::LayerNorm: {
      if (n.inputs.empty() || n.inputs.size() > 3)
        return fail("layer_norm expects 1 to 3 inputs");
      if (n.outputs.size() != 1) return fail("layer_norm expects one result");
      const auto in = shape(n.inputs[0]);
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      std::int64_t dim = 1;
      for (std::size_t d = static_cast<std::size_t>(axis); d < in.size(); ++d)
        dim *= in[d];
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      if (!detail::graph_layer_norm(
              buf(n.outputs[0]), buf(n.inputs[0]),
              n.inputs.size() > 1 ? buf(n.inputs[1]) : 0,
              n.inputs.size() > 2 ? buf(n.inputs[2]) : 0,
              numel(n.inputs[0]) / dim, dim, eps))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::L2Normalize: {
      if (!arity(1, 1)) return false;
      const auto in = shape(n.inputs[0]);
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      const std::int64_t inner =
          row_major_strides(in)[static_cast<std::size_t>(axis)];
      if (!detail::graph_l2_normalize(buf(n.outputs[0]), buf(n.inputs[0]),
                                      numel(n.inputs[0]), in[axis], inner,
                                      float_attr(n, "epsilon", 1e-12f)))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::Sin:
    case OpKind::Cos:
    case OpKind::Tanh:
    case OpKind::Exp:
    case OpKind::Sqrt:
    case OpKind::Mish:
    case OpKind::Gelu:
    case OpKind::Sigmoid:
    case OpKind::Silu:
    case OpKind::Elu: {
      if (!arity(1, 1)) return false;
      detail::UnaryKind kind = detail::UnaryKind::Sin;
      switch (n.op) {
      case OpKind::Sin: kind = detail::UnaryKind::Sin; break;
      case OpKind::Cos: kind = detail::UnaryKind::Cos; break;
      case OpKind::Tanh: kind = detail::UnaryKind::Tanh; break;
      case OpKind::Exp: kind = detail::UnaryKind::Exp; break;
      case OpKind::Sqrt: kind = detail::UnaryKind::Sqrt; break;
      case OpKind::Mish: kind = detail::UnaryKind::Mish; break;
      case OpKind::Sigmoid: kind = detail::UnaryKind::Sigmoid; break;
      case OpKind::Silu: kind = detail::UnaryKind::Silu; break;
      case OpKind::Elu: kind = detail::UnaryKind::Elu; break;
      case OpKind::Gelu: {
        bool tanh_approx = false;
        if (const sx::Attribute* a = find_attr(n, "approximate")) {
          if (const auto* v = std::get_if<std::string>(&a->value))
            tanh_approx = *v == "tanh";
          else if (const auto* v = std::get_if<bool>(&a->value))
            tanh_approx = *v;
        }
        kind = tanh_approx ? detail::UnaryKind::GeluTanh
                           : detail::UnaryKind::GeluExact;
        break;
      }
      default: break;
      }
      if (!detail::graph_unary(buf(n.outputs[0]), buf(n.inputs[0]),
                               numel(n.outputs[0]), kind))
        return fail("kernel launch failed");
      return true;
    }
    case OpKind::ClipGradNorm: {
      if (n.inputs.empty() || n.outputs.size() != n.inputs.size())
        return fail("expects one result per gradient operand");
      const double max_norm = double(float_attr(n, "max_norm", 1.0f));
      // One double accumulator for the whole set: every tensor contributes in
      // one pass (graph_sumsq_acc), then the scale decision is made once.
      const detail::DevBuf acc = detail::dev_alloc(sizeof(double));
      if (acc == 0) return fail("cannot allocate the norm accumulator");
      bool ok = detail::dev_zero(acc, sizeof(double));
      for (std::size_t i = 0; ok && i < n.inputs.size(); ++i)
        ok = detail::graph_sumsq_acc(acc, buf(n.inputs[i]),
                                     numel(n.inputs[i]));
      double sumsq = 0.0;
      if (ok)
        ok = detail::dev_sync() &&
             detail::dev_download(acc, &sumsq, sizeof(sumsq));
      detail::dev_free(acc);
      if (!ok) return fail("kernel launch failed");
      const double norm = std::sqrt(sumsq);
      const double scale =
          norm > max_norm ? max_norm / (norm + 1e-6) : 1.0;
      for (std::size_t i = 0; i < n.inputs.size(); ++i)
        if (!detail::graph_scale_copy(buf(n.outputs[i]), buf(n.inputs[i]),
                                      numel(n.inputs[i]), scale))
          return fail("kernel launch failed");
      return true;
    }
    case OpKind::FusedRegion: {
      const auto region = string_attr(n, "fused_region");
      if (!region)
        return fail("fused_region node has no `fused_region` attribute");
      using namespace planner::device_glue;
      if (*region == kAddRmsNorm) {
        if (n.inputs.size() != 3 || n.outputs.empty() || n.outputs.size() > 2)
          return fail("add_rms_norm expects 3 inputs and 1 or 2 results");
        const auto out = shape(n.outputs[0]);
        if (out.empty()) return fail("add_rms_norm expects a ranked result");
        const std::int64_t dim = out.back();
        const std::int64_t rows = numel(n.outputs[0]) / dim;
        const auto sa = broadcast_strides(out, shape(n.inputs[0]));
        const auto sb = broadcast_strides(out, shape(n.inputs[1]));
        const detail::DevBuf sum =
            n.outputs.size() > 1 ? buf(n.outputs[1]) : 0;
        if (!detail::graph_add_rms_norm(
                buf(n.outputs[0]), sum, buf(n.inputs[0]), buf(n.inputs[1]),
                buf(n.inputs[2]), sa.data(), sb.data(), out.data(),
                static_cast<std::int64_t>(out.size()), rows, dim,
                float_attr(n, "eps", 1e-6f)))
          return fail("kernel launch failed");
        return true;
      }
      if (*region == kAddLayerNorm) {
        if (n.inputs.size() < 2 || n.inputs.size() > 4 ||
            n.outputs.empty() || n.outputs.size() > 2)
          return fail("add_layer_norm expects 2 to 4 inputs and 1 or 2 results");
        const auto out = shape(n.outputs[0]);
        if (out.empty()) return fail("add_layer_norm expects a ranked result");
        auto axis = int_attr(n, "axis", -1);
        if (axis < 0) axis += static_cast<std::int64_t>(out.size());
        std::int64_t dim = 1;
        for (std::size_t d = static_cast<std::size_t>(axis); d < out.size();
             ++d)
          dim *= out[d];
        const float eps = find_attr(n, "epsilon") != nullptr
                              ? float_attr(n, "epsilon", 1e-5f)
                              : float_attr(n, "eps", 1e-5f);
        const auto sa = broadcast_strides(out, shape(n.inputs[0]));
        const auto sb = broadcast_strides(out, shape(n.inputs[1]));
        const detail::DevBuf sum =
            n.outputs.size() > 1 ? buf(n.outputs[1]) : 0;
        if (!detail::graph_add_layer_norm(
                buf(n.outputs[0]), sum, buf(n.inputs[0]), buf(n.inputs[1]),
                n.inputs.size() > 2 ? buf(n.inputs[2]) : 0,
                n.inputs.size() > 3 ? buf(n.inputs[3]) : 0, sa.data(),
                sb.data(), out.data(),
                static_cast<std::int64_t>(out.size()),
                numel(n.outputs[0]) / dim, dim, eps))
          return fail("kernel launch failed");
        return true;
      }
      if (*region == kElementwiseChain) {
        if (n.outputs.size() != 1)
          return fail("elementwise_chain expects one result");
        if (n.inputs.empty() || n.inputs.size() > kMaxOperands)
          return fail("elementwise_chain expects 1..kMaxOperands operands");
        const auto chain = ints_attr(n, "chain");
        if (chain.empty() || chain.size() % 3 != 0)
          return fail("elementwise_chain has a malformed `chain` program");
        const auto out = shape(n.outputs[0]);
        std::vector<detail::DevBuf> ins;
        ins.reserve(n.inputs.size());
        std::vector<std::int64_t> strides;
        strides.reserve(n.inputs.size() * out.size());
        for (TensorId id : n.inputs) {
          ins.push_back(buf(id));
          const auto st = broadcast_strides(out, shape(id));
          strides.insert(strides.end(), st.begin(), st.end());
        }
        std::vector<std::int32_t> program(chain.begin(), chain.end());
        if (!detail::graph_elementwise_chain(
                buf(n.outputs[0]), ins.data(),
                static_cast<std::int64_t>(n.inputs.size()), strides.data(),
                out.data(), static_cast<std::int64_t>(out.size()),
                program.data(), static_cast<std::int64_t>(chain.size() / 3),
                numel(n.outputs[0])))
          return fail("kernel launch failed");
        return true;
      }
      if (*region == kSnake) {
        if (n.inputs.size() != 3 || n.outputs.size() != 1)
          return fail("snake expects 3 inputs and 1 result");
        const auto out = shape(n.outputs[0]);
        if (out.empty()) return fail("snake expects a ranked result");
        std::vector<detail::DevBuf> ins;
        ins.reserve(n.inputs.size());
        std::vector<std::int64_t> strides;
        strides.reserve(n.inputs.size() * out.size());
        for (TensorId id : n.inputs) {
          ins.push_back(buf(id));
          const auto st = broadcast_strides(out, shape(id));
          strides.insert(strides.end(), st.begin(), st.end());
        }
        if (!detail::graph_snake(buf(n.outputs[0]), ins.data(),
                                 strides.data(), out.data(),
                                 static_cast<std::int64_t>(out.size()),
                                 numel(n.outputs[0])))
          return fail("kernel launch failed");
        return true;
      }
      if (*region == kAddLayerNormModulate) {
        if (n.inputs.size() != 5 || n.outputs.empty() ||
            n.outputs.size() > 2)
          return fail(
              "add_layer_norm_modulate expects 5 inputs and 1 or 2 results");
        const auto out = shape(n.outputs[0]);
        if (out.empty())
          return fail("add_layer_norm_modulate expects a ranked result");
        auto axis = int_attr(n, "axis", -1);
        if (axis < 0) axis += static_cast<std::int64_t>(out.size());
        std::int64_t dim = 1;
        for (std::size_t d = static_cast<std::size_t>(axis); d < out.size();
             ++d)
          dim *= out[d];
        const float eps = find_attr(n, "epsilon") != nullptr
                              ? float_attr(n, "epsilon", 1e-5f)
                              : float_attr(n, "eps", 1e-5f);
        std::vector<detail::DevBuf> ins;
        ins.reserve(n.inputs.size());
        std::vector<std::int64_t> strides;
        strides.reserve(n.inputs.size() * out.size());
        for (TensorId id : n.inputs) {
          ins.push_back(buf(id));
          const auto st = broadcast_strides(out, shape(id));
          strides.insert(strides.end(), st.begin(), st.end());
        }
        const detail::DevBuf sum =
            n.outputs.size() > 1 ? buf(n.outputs[1]) : 0;
        if (!detail::graph_add_layer_norm_modulate(
                buf(n.outputs[0]), sum, ins.data(), strides.data(),
                out.data(), static_cast<std::int64_t>(out.size()),
                numel(n.outputs[0]) / dim, dim, eps))
          return fail("kernel launch failed");
        return true;
      }
      return fail("unknown fused_region kind '" + *region + "'");
    }
    default:
      *error = "node '" + n.name + "' (" + op_text(n) +
               "): not supported by the device training executor";
      return false;
    }
  } catch (const std::exception& e) {
    *error = "node '" + n.name + "' (" + op_text(n) + "): " + e.what();
    return false;
  }
}
#else
// The kernels live in the CUDA-only translation unit; a library without CUDA
// never reaches this (compile() refuses first), and the stub keeps the
// unconditional graph checks link-clean.
bool dispatch_node(const NodeContext&, const GraphNodeDesc&,
                   std::string* error) {
  if (error) *error = "SonicBoom was built without CUDA";
  return false;
}
#endif

// The graph-level half of a node's checks: what the executor supports at all,
// and the properties of shapes, attributes and dtypes its kernels assume. These
// are facts about the compiled graph, so they are rejected at compile rather
// than on the first step.
bool validate_node(const Graph& g, const GraphNodeDesc& n, std::string* error) {
  auto shape = [&](TensorId id) -> const std::vector<std::int64_t>& {
    return g.tensors[id.value].shape;
  };
  auto dtype = [&](TensorId id) { return g.tensors[id.value].dtype; };
  auto numel = [&](TensorId id) { return numel_of(shape(id)); };
  auto fail = [&](const std::string& why) {
    *error = "node '" + n.name + "' (" + op_text(n) + "): " + why;
    return false;
  };
  auto arity = [&](std::size_t in, std::size_t out) {
    if (n.inputs.size() != in || n.outputs.size() != out)
      return fail("expected " + std::to_string(in) + " input(s) and " +
                  std::to_string(out) + " result(s), got " +
                  std::to_string(n.inputs.size()) + " and " +
                  std::to_string(n.outputs.size()));
    return true;
  };
  auto rope_ok = [&]() {
    const auto& x = shape(n.inputs[0]);
    const std::int64_t head_dim = int_attr(n, "head_dim", 0);
    if (head_dim <= 0) return fail("`head_dim` is missing");
    if (x.empty() || x.back() % head_dim != 0)
      return fail("`head_dim` does not divide the last dimension");
    const std::int64_t rot_dims = int_attr(n, "rot_dims", 0);
    if (rot_dims < 0 || rot_dims > head_dim || (rot_dims != 0 && rot_dims % 2))
      return fail("`rot_dims` must be even, non-negative and <= head_dim");
    return true;
  };

  switch (n.op) {
  case OpKind::Matmul:
  case OpKind::MatmulBwd: {
    if (!arity(n.op == OpKind::Matmul ? 2 : 3,
               n.op == OpKind::Matmul ? 1 : 2))
      return false;
    if (shape(n.inputs[0]).size() != 2 || shape(n.inputs[1]).size() != 2)
      return fail("expects rank-2 operands");
    return true;
  }
  case OpKind::Bmm:
    return arity(2, 1) &&
           (shape(n.inputs[0]).size() == 3 && shape(n.inputs[1]).size() == 3
                ? true
                : fail("expects rank-3 operands"));
  case OpKind::FlashMaskedAttention: {
    if (n.inputs.size() != 5 || n.outputs.size() != 1)
      return fail("attention expects q, k, v, mask and scale operands");
    const auto& q = shape(n.inputs[0]);
    if (q.size() != 3 || q[2] != 64)
      return fail("attention computes a 64-wide head");
    if (shape(n.inputs[1]) != q || shape(n.inputs[2]) != q)
      return fail("q, k and v must share their shape");
    const auto& m = shape(n.inputs[3]);
    if (m.size() != 1 || m[0] != q[1])
      return fail("the mask must be one vector of the key positions");
    if (numel(n.inputs[4]) != 1)
      return fail("the scale must hold one element");
    if (shape(n.outputs[0]) != q)
      return fail("the result must have the q shape");
    for (std::size_t x = 0; x < 5; ++x)
      if (dtype(n.inputs[x]) != sx::DType::Float32)
        return fail("attention operands must be float32");
    return true;
  }
  case OpKind::Gemm: {
    const std::int64_t sibling = int_attr(n, "sibling_count", 1);
    if (sibling > 1) {
      if (sibling > 3)
        return fail("gemm sibling_count supports at most 3");
      if (n.outputs.size() != static_cast<std::size_t>(sibling))
        return fail("gemm sibling result count does not match sibling_count");
      if (n.inputs.size() < 1 + static_cast<std::size_t>(sibling))
        return fail("gemm sibling inputs are missing their weights");
      if (shape(n.inputs[0]).empty())
        return fail("gemm requires a ranked A");
      if (shape(n.inputs[1]).size() != 2)
        return fail("gemm requires rank-2 B");
      if (int_attr(n, "transA", 0) != 0 || int_attr(n, "transB", 0) == 0)
        return fail("fused sibling gemm requires transA=0 and transB=1");
      const auto& b0 = shape(n.inputs[1]);
      const std::int64_t K = b0[1];
      const auto& out0 = shape(n.outputs[0]);
      if (out0.size() != 2)
        return fail("gemm requires a rank-2 output");
      const std::int64_t M = out0[0];
      if (M <= 0 || K <= 0)
        return fail("gemm dimensions must be positive");
      for (std::int64_t k = 0; k < sibling; ++k) {
        const auto& w = shape(n.inputs[static_cast<std::size_t>(1 + k)]);
        const auto& out = shape(n.outputs[static_cast<std::size_t>(k)]);
        if (w.size() != 2 || w[1] != K)
          return fail("gemm sibling weights must share their K");
        if (out.size() != 2 || out[0] != M || out[1] != w[0])
          return fail(
              "gemm sibling output shape does not match its weight");
      }
      if (numel(n.inputs[0]) != M * K)
        return fail("gemm A element count does not match M*K");
      for (std::int64_t k = 0; k < sibling; ++k) {
        const std::int64_t bi =
            int_attr(n, "sbias" + std::to_string(k), -1);
        if (bi < 0) continue;
        if (static_cast<std::size_t>(bi) >= n.inputs.size())
          return fail("gemm sibling bias index out of range");
        const std::int64_t bn = numel(n.inputs[static_cast<std::size_t>(bi)]);
        const std::int64_t N =
            shape(n.outputs[static_cast<std::size_t>(k)])[1];
        if (bn != N && bn != M * N)
          return fail("gemm bias must have N or M*N elements");
      }
      return true;
    }
    if (n.inputs.size() < 2 || n.inputs.size() > 3)
      return fail("gemm expects 2 or 3 inputs");
    if (shape(n.inputs[0]).empty() || shape(n.inputs[1]).size() != 2)
      return fail("gemm requires a ranked A and rank-2 B");
    const auto& a = shape(n.inputs[0]);
    const auto& b = shape(n.inputs[1]);
    const bool trans_a = int_attr(n, "transA", 0) != 0;
    const bool trans_b = int_attr(n, "transB", 0) != 0;
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 2) return fail("gemm requires a rank-2 output");
    const std::int64_t M = out[0];
    const std::int64_t N = out[1];
    std::int64_t K;
    if (a.size() == 2) {
      K = trans_a ? a[0] : a[1];
      if (M != (trans_a ? a[1] : a[0]))
        return fail("gemm output M does not match A");
    } else {
      if (trans_a)
        return fail("gemm requires rank-2 A when transA is set");
      K = trans_b ? b[1] : b[0];
      if (numel(n.inputs[0]) != M * K)
        return fail("gemm A element count does not match M*K");
    }
    if (K != (trans_b ? b[1] : b[0]))
      return fail("gemm inner dimensions do not match");
    if (N != (trans_b ? b[0] : b[1]))
      return fail("gemm output shape does not match A x B");
    if (n.inputs.size() == 3) {
      const std::int64_t bn = numel(n.inputs[2]);
      if (bn != N && bn != M * N)
        return fail("gemm bias must have N or M*N elements");
    }
    return true;
  }
  case OpKind::Embedding:
    if (!arity(2, 1)) return false;
    if (dtype(n.inputs[0]) != sx::DType::Int32)
      return fail("indices must be int32");
    if (shape(n.inputs[1]).size() != 2)
      return fail("expects a [rows, dim] table");
    if (shape(n.outputs[0]).size() != shape(n.inputs[0]).size() + 1 ||
        shape(n.outputs[0]).back() != shape(n.inputs[1]).back())
      return fail("output must extend the indices' shape with the table dim");
    return true;
  case OpKind::Permute: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    const auto dims = ints_attr(n, "dims");
    if (dims.size() != in.size())
      return fail("`dims` does not describe a permutation of the operand");
    for (std::int64_t d : dims)
      if (d < 0 || static_cast<std::size_t>(d) >= in.size())
        return fail("`dims` axis out of range");
    return true;
  }
  case OpKind::IndexSelect:
    if (!arity(2, 1)) return false;
    if (int_attr(n, "axis", 0) != 0)
      return fail("only axis 0 is supported on the device");
    if (shape(n.inputs[0]).size() != 2 || shape(n.inputs[1]).size() != 1)
      return fail("expects a [rows, dim] table and 1-D indices");
    if (dtype(n.inputs[1]) != sx::DType::Int32)
      return fail("indices must be int32");
    return true;
  case OpKind::ReduceSum: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    for (std::int64_t a : ints_attr(n, "axes")) {
      if (a < 0) a += static_cast<std::int64_t>(in.size());
      if (a < 0 || static_cast<std::size_t>(a) >= in.size())
        return fail("`axes` out of range");
    }
    return true;
  }
  case OpKind::Reshape:
    return arity(1, 1) &&
           (numel(n.inputs[0]) == numel(n.outputs[0])
                ? true
                : fail("element count differs"));
  case OpKind::Add:
  case OpKind::Mul: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return true;
  }
  case OpKind::Relu:
    return arity(1, 1);
  case OpKind::Softmax:
    return arity(1, 1) && (!shape(n.inputs[0]).empty()
                               ? true
                               : fail("expects a ranked tensor"));
  case OpKind::RmsNorm:
    if (!arity(2, 1)) return false;
    if (dtype(n.inputs[1]) != sx::DType::Float32)
      return fail("the weight must be float32");
    return shape(n.inputs[0]).empty() ? fail("expects a ranked tensor") : true;
  case OpKind::Rope:
    return arity(1, 1) && rope_ok();
  case OpKind::RopeBwd:
    return arity(1, 1) && rope_ok();
  case OpKind::SiluMul:
    return arity(2, 1);
  case OpKind::CrossEntropy:
  case OpKind::CrossEntropyBwd: {
    if (!arity(2, n.op == OpKind::CrossEntropy ? 1 : 2)) return false;
    if (shape(n.inputs[0]).size() != 2)
      return fail("expects [rows, cols] logits");
    if (dtype(n.inputs[1]) != sx::DType::Int32)
      return fail("targets must be int32");
    return true;
  }
  case OpKind::LmHeadLoss:
  case OpKind::LmHeadLossBwd: {
    if (!arity(n.op == OpKind::LmHeadLoss ? 3 : 4, 1)) return false;
    const auto& hidden = shape(n.inputs[0]);
    const auto& emb = shape(n.inputs[1]);
    if (hidden.size() != 2 || emb.size() != 2)
      return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
    if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
    if (dtype(n.inputs[2]) != sx::DType::Int32)
      return fail("targets must be int32");
    if (numel(n.inputs[2]) != hidden[0])
      return fail("targets must have one entry per hidden row");
    if (n.op == OpKind::LmHeadLossBwd &&
        (numel(n.inputs[3]) != 1 || dtype(n.inputs[3]) != sx::DType::Float32))
      return fail("seed must be a one-element float32 tensor");
    return true;
  }
  case OpKind::SoftmaxBwd:
    return arity(2, 1) && (!shape(n.inputs[0]).empty()
                               ? true
                               : fail("expects a ranked tensor"));
  case OpKind::RmsNormBwd:
    if (!arity(3, 2)) return false;
    return shape(n.inputs[0]).empty() ? fail("expects a ranked tensor") : true;
  case OpKind::SiluMulBwd:
    return arity(3, 2);
  case OpKind::EmbeddingBwd: {
    if (!arity(2, 1)) return false;
    if (dtype(n.inputs[0]) != sx::DType::Int32)
      return fail("token ids must be int32");
    if (shape(n.inputs[1]).size() != 2)
      return fail("expects [rows, dim] gradients");
    if (int_attr(n, "vocab", 0) <= 0) return fail("`vocab` must be positive");
    return true;
  }
  case OpKind::AdamW: {
    if (n.outputs.size() != 3 ||
        (n.inputs.size() != 5 && n.inputs.size() != 6))
      return fail("expected 5 or 6 inputs and 3 results, got " +
                  std::to_string(n.inputs.size()) + " and " +
                  std::to_string(n.outputs.size()));
    if (dtype(n.inputs[4]) != sx::DType::Int32)
      return fail("the step counter must be int32");
    // The optional sixth operand is the learning rate: one float32 element.
    if (n.inputs.size() == 6) {
      if (dtype(n.inputs[5]) != sx::DType::Float32)
        return fail("the learning-rate input must be float32");
      if (numel(n.inputs[5]) != 1)
        return fail("the learning-rate input must hold exactly one element");
    }
    if (numel(n.inputs[1]) != numel(n.inputs[0]))
      return fail("gradient and parameter differ in size");
    return true;
  }
  case OpKind::ClipGradNorm: {
    if (n.inputs.empty() || n.outputs.size() != n.inputs.size())
      return fail("expects one result per gradient operand");
    const double max_norm = double(float_attr(n, "max_norm", 1.0f));
    if (!std::isfinite(max_norm) || max_norm < 0.0)
      return fail("`max_norm` must be finite and non-negative");
    for (std::size_t i = 0; i < n.inputs.size(); ++i) {
      if (dtype(n.inputs[i]) != sx::DType::Float32)
        return fail("every gradient must be float32");
      if (shape(n.outputs[i]) != shape(n.inputs[i]))
        return fail("a result has a different shape from its gradient");
    }
    return true;
  }

  // --- forward-mode primitives (round 25) ---------------------------------
  case OpKind::Conv1d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv1d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv1d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 3 || w.size() != 3)
      return fail("conv1d expects [B, C, L] input and [O, C/groups, K] weight");
    const std::int64_t stride = int_attr(n, "stride", 1);
    const std::int64_t padding = int_attr(n, "padding", 0);
    const std::int64_t dilation = int_attr(n, "dilation", 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (stride <= 0 || dilation <= 0 || groups <= 0 || padding < 0)
      return fail("conv1d stride/dilation/groups must be positive, padding "
                  "non-negative");
    if (w[0] % groups != 0 || x[1] % groups != 0 || w[1] * groups != x[1])
      return fail("conv1d groups do not divide the channels");
    const std::int64_t lout =
        (x[2] + 2 * padding - dilation * (w[2] - 1) - 1) / stride + 1;
    if (lout <= 0) return fail("conv1d kernel is larger than the input");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 3 || out[0] != x[0] || out[1] != w[0] || out[2] != lout)
      return fail("conv1d result shape does not match the convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != w[0])
        return fail("conv1d bias must be one vector of the output channels");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("conv1d operates on float32");
  }
  case OpKind::Conv2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv2d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 4 || w.size() != 4)
      return fail("conv2d expects [B, C, H, W] input and [O, C/groups, kH, kW] "
                  "weight");
    for (const char* name : {"stride", "padding", "dilation"}) {
      const auto v = ints_attr(n, name);
      if (!v.empty() && v.size() != 1 && v.size() != 2)
        return fail("conv2d spatial attributes must be integers or (H W) "
                    "pairs");
    }
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    const auto d = int_pair_attr(n, "dilation", 1, 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (s.first <= 0 || s.second <= 0 || d.first <= 0 || d.second <= 0 ||
        groups <= 0 || p.first < 0 || p.second < 0)
      return fail("conv2d stride/dilation/groups must be positive, padding "
                  "non-negative");
    if (w[0] % groups != 0 || x[1] != w[1] * groups)
      return fail("conv2d groups do not match the channels");
    const std::int64_t hout =
        (x[2] + 2 * p.first - d.first * (w[2] - 1) - 1) / s.first + 1;
    const std::int64_t wout =
        (x[3] + 2 * p.second - d.second * (w[3] - 1) - 1) / s.second + 1;
    if (hout <= 0 || wout <= 0)
      return fail("conv2d kernel is larger than the input");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 4 || out[0] != x[0] || out[1] != w[0] ||
        out[2] != hout || out[3] != wout)
      return fail("conv2d result shape does not match the convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != w[0])
        return fail("conv2d bias must be one vector of the output channels");
    if (dtype(n.inputs[0]) != sx::DType::Float32 ||
        dtype(n.inputs[1]) != sx::DType::Float32 ||
        dtype(n.outputs[0]) != sx::DType::Float32 ||
        (n.inputs.size() == 3 && dtype(n.inputs[2]) != sx::DType::Float32))
      return fail("conv2d operates on float32");
    return true;
  }
  case OpKind::ConvTranspose2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv_transpose2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1)
      return fail("conv_transpose2d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 4 || w.size() != 4)
      return fail("conv_transpose2d expects [B, C, H, W] input and "
                  "[C, O/groups, kH, kW] weight");
    for (const char* name : {"stride", "padding", "output_padding"}) {
      const auto v = ints_attr(n, name);
      if (!v.empty() && v.size() != 1 && v.size() != 2)
        return fail("conv_transpose2d spatial attributes must be integers or "
                    "(H W) pairs");
    }
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    const auto op = int_pair_attr(n, "output_padding", 0, 0);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (s.first <= 0 || s.second <= 0 || groups <= 0 || p.first < 0 ||
        p.second < 0 || op.first < 0 || op.second < 0)
      return fail("conv_transpose2d stride/groups must be positive, padding "
                  "non-negative");
    if (op.first >= s.first || op.second >= s.second)
      return fail("conv_transpose2d output_padding must be smaller than "
                  "stride");
    if (w[0] != x[1] || x[1] % groups != 0)
      return fail("conv_transpose2d groups do not match the channels");
    const std::int64_t cout = w[1] * groups;
    const std::int64_t hout =
        (x[2] - 1) * s.first - 2 * p.first + (w[2] - 1) + op.first + 1;
    const std::int64_t wout =
        (x[3] - 1) * s.second - 2 * p.second + (w[3] - 1) + op.second + 1;
    if (hout <= 0 || wout <= 0)
      return fail("conv_transpose2d output spatial dims are not positive");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 4 || out[0] != x[0] || out[1] != cout ||
        out[2] != hout || out[3] != wout)
      return fail("conv_transpose2d result shape does not match the "
                  "convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != cout)
        return fail("conv_transpose2d bias must be one vector of the output "
                    "channels");
    if (dtype(n.inputs[0]) != sx::DType::Float32 ||
        dtype(n.inputs[1]) != sx::DType::Float32 ||
        dtype(n.outputs[0]) != sx::DType::Float32 ||
        (n.inputs.size() == 3 && dtype(n.inputs[2]) != sx::DType::Float32))
      return fail("conv_transpose2d operates on float32");
    return true;
  }
  case OpKind::Cumsum: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("cumsum expects a ranked tensor");
    if (dtype(n.inputs[0]) != sx::DType::Float32 ||
        dtype(n.outputs[0]) != sx::DType::Float32)
      return fail("cumsum operates on float32");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("cumsum `axis` out of range");
    if (shape(n.outputs[0]) != in)
      return fail("cumsum keeps the operand shape");
    return true;
  }
  case OpKind::Greater: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("greater operates on float32");
  }
  case OpKind::Remainder: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("remainder operates on float32");
  }
  case OpKind::Sub:
  case OpKind::Div: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail(std::string(op_kind_name(n.op)) +
                      " operates on float32");
  }
  case OpKind::Clamp: {
    if (!arity(1, 1)) return false;
    if (shape(n.outputs[0]) != shape(n.inputs[0]))
      return fail("clamp keeps the operand shape");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("clamp operates on float32");
  }
  case OpKind::Stft: {
    if (!arity(2, 1)) return false;
    const auto& x = shape(n.inputs[0]);
    const auto& basis = shape(n.inputs[1]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t n_fft = int_attr(n, "n_fft", 0);
    const std::int64_t hop = int_attr(n, "hop", 0);
    if (x.size() != 2 || basis.size() != 2 || out.size() != 3)
      return fail("stft expects a [B, L] signal, a [2F, n_fft] basis and a "
                  "[B, 2F, frames] result");
    if (n_fft < 2 || n_fft % 2 != 0 || hop <= 0)
      return fail("stft needs an even `n_fft` >= 2 and a positive `hop`");
    if (basis[0] != n_fft + 2 || basis[1] != n_fft)
      return fail("the stft basis must be [n_fft + 2, n_fft]");
    if (out[0] != x[0] || out[1] != basis[0] ||
        out[2] != 1 + x[1] / hop)
      return fail("stft result shape does not match the transform");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("stft operates on float32");
  }
  case OpKind::OverlapAdd: {
    if (!arity(2, 1)) return false;
    const auto& fr = shape(n.inputs[0]);
    const auto& win = shape(n.inputs[1]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t hop = int_attr(n, "hop", 0);
    if (fr.size() != 3 || win.size() != 1 || out.size() != 3)
      return fail("overlap_add expects [B, TT, n] frames, an [n] window and "
                  "a [B, 1, hop*(TT-1)] result");
    if (hop <= 0 || fr[1] < 1 || fr[2] < 2 || win[0] != fr[2])
      return fail("overlap_add needs positive `hop`, TT >= 1, n >= 2 and a "
                  "window of n taps");
    if (out[0] != fr[0] || out[1] != 1 || out[2] != hop * (fr[1] - 1))
      return fail("overlap_add result shape does not match the geometry");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.inputs[1]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("overlap_add operates on float32");
  }
  case OpKind::Pad: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("pad expects a non-scalar input");
    if (in.size() > 8) return fail("pad supports at most rank 8");
    const auto pads = ints_attr(n, "pads");
    if (pads.size() != 2 * in.size())
      return fail("`pads` must hold a begin and an end per axis");
    for (std::int64_t p : pads)
      if (p < 0) return fail("only non-negative constant padding is supported");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size()) return fail("pad kept the rank but not the shape");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (out[d] != in[d] + pads[d] + pads[d + in.size()])
        return fail("pad result shape does not match `pads`");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("pad operates on float32");
  }
  case OpKind::RepeatInterleave: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("repeat_interleave expects a non-scalar input");
    if (in.size() > 8) return fail("repeat_interleave supports at most rank 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    const std::int64_t repeats = int_attr(n, "repeats", 1);
    if (repeats <= 0) return fail("`repeats` must be positive");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size() || out[axis] != in[axis] * repeats)
      return fail("repeat_interleave result shape does not match `repeats`");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
        return fail("repeat_interleave changed an unselected axis");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("repeat_interleave operates on float32");
  }
  case OpKind::Chunk: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("chunk expects a non-scalar input");
    if (in.size() > 8) return fail("chunk supports at most rank 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    const std::int64_t chunks = int_attr(n, "chunks", 0);
    const std::int64_t index = int_attr(n, "index", 0);
    if (chunks <= 0) return fail("`chunks` must be positive");
    if (index < 0 || index >= chunks) return fail("`index` out of range");
    const std::int64_t per = (in[axis] + chunks - 1) / chunks;
    const std::int64_t want =
        std::min(per, std::max<std::int64_t>(in[axis] - index * per, 0));
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size() || out[axis] != want)
      return fail("chunk result shape does not match the split");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
        return fail("chunk changed an unsplit axis");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("chunk operates on float32");
  }
  case OpKind::Slice: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    const auto& out = shape(n.outputs[0]);
    if (in.empty() || out.size() != in.size())
      return fail("slice expects a non-scalar input and a same-rank result");
    if (in.size() > 8) return fail("slice supports at most rank 8");
    if (find_attr(n, "starts") != nullptr) {
      const auto starts = ints_attr(n, "starts");
      const auto ends = ints_attr(n, "ends");
      if (starts.size() != ends.size())
        return fail("`starts` and `ends` must have the same length");
      const auto axes_attr = ints_attr(n, "axes");
      const bool has_axes = find_attr(n, "axes") != nullptr;
      if (has_axes && axes_attr.size() != starts.size())
        return fail("`axes` must have the same length as `starts`");
      for (std::size_t k = 0; k < starts.size(); ++k) {
        std::int64_t a = has_axes ? axes_attr[k] : static_cast<std::int64_t>(k);
        if (a < 0) a += static_cast<std::int64_t>(in.size());
        if (a < 0 || static_cast<std::size_t>(a) >= in.size())
          return fail("`axes` out of range");
        std::int64_t s = starts[k];
        std::int64_t e = ends[k];
        if (s < 0) s += in[a];
        if (e < 0) e += in[a];
        if (s < 0 || e < s || e > in[a])
          return fail("slice bounds out of range");
        if (out[a] != e - s)
          return fail("slice result length does not match the bounds");
      }
      for (std::size_t d = 0; d < in.size(); ++d) {
        bool touched = false;
        for (std::size_t k = 0; k < starts.size(); ++k) {
          std::int64_t a = has_axes ? axes_attr[k] : static_cast<std::int64_t>(k);
          if (a < 0) a += static_cast<std::int64_t>(in.size());
          if (static_cast<std::size_t>(a) == d) touched = true;
        }
        if (!touched && out[d] != in[d])
          return fail("slice changed an unlisted axis");
      }
    } else if (find_attr(n, "start") != nullptr) {
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
        return fail("`axis` out of range");
      std::int64_t s = int_attr(n, "start", 0);
      std::int64_t e = int_attr(n, "end", in[static_cast<std::size_t>(axis)]);
      if (s < 0) s += in[static_cast<std::size_t>(axis)];
      if (e < 0) e += in[static_cast<std::size_t>(axis)];
      if (s < 0 || e < s || e > in[static_cast<std::size_t>(axis)])
        return fail("slice bounds out of range");
      if (out[static_cast<std::size_t>(axis)] != e - s)
        return fail("slice result length does not match the bounds");
      for (std::size_t d = 0; d < in.size(); ++d)
        if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
          return fail("slice changed an unlisted axis");
    } else {
      const std::int64_t offset = int_attr(n, "offset", 0);
      const std::int64_t length = int_attr(n, "length", 0);
      const std::int64_t stride = int_attr(n, "stride", 1);
      if (offset < 0 || length < 0 || stride <= 0)
        return fail("slice offset/length/stride out of range");
      const std::int64_t last =
          length == 0 ? offset : offset + (length - 1) * stride;
      if (length == 0 ? offset > in.back() : last >= in.back())
        return fail("slice span leaves the last axis");
      if (out.back() != length)
        return fail("slice result length does not match `length`");
      for (std::size_t d = 0; d + 1 < in.size(); ++d)
        if (out[d] != in[d])
          return fail("slice changed a leading axis");
    }
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("slice operates on float32");
  }
  case OpKind::Concat: {
    if (n.inputs.empty()) return fail("concat expects at least one operand");
    if (n.outputs.size() != 1) return fail("concat expects one result");
    const auto& out = shape(n.outputs[0]);
    if (out.empty() || out.size() > 8)
      return fail("concat supports ranks 1 to 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(out.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
      return fail("`axis` out of range");
    std::int64_t sum = 0;
    for (TensorId id : n.inputs) {
      const auto& in = shape(id);
      if (in.size() != out.size())
        return fail("concat operands must share the result's rank");
      for (std::size_t d = 0; d < in.size(); ++d)
        if (d != static_cast<std::size_t>(axis) && in[d] != out[d])
          return fail("concat operands differ on a non-concatenated axis");
      if (dtype(id) != sx::DType::Float32)
        return fail("concat operands must be float32");
      sum += in[axis];
    }
    if (sum != out[axis])
      return fail("concat result length does not match the operands");
    return dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("concat results must be float32");
  }
  case OpKind::LayerNorm: {
    if (n.inputs.empty() || n.inputs.size() > 3)
      return fail("layer_norm expects 1 to 3 inputs");
    if (n.outputs.size() != 1) return fail("layer_norm expects one result");
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("layer_norm expects a non-scalar input");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    std::int64_t dim = 1;
    for (std::size_t d = static_cast<std::size_t>(axis); d < in.size(); ++d)
      dim *= in[d];
    if (shape(n.outputs[0]) != in)
      return fail("layer_norm keeps the operand shape");
    if (n.inputs.size() > 1)
      if (shape(n.inputs[1]).size() != 1 || shape(n.inputs[1])[0] != dim)
        return fail("layer_norm weight must be one vector of the normalised span");
    if (n.inputs.size() > 2)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != dim)
        return fail("layer_norm bias must be one vector of the normalised span");
    for (TensorId id : n.inputs)
      if (dtype(id) != sx::DType::Float32)
        return fail("layer_norm operates on float32");
    return dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("layer_norm results must be float32");
  }
  case OpKind::L2Normalize: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("l2_normalize expects a non-scalar input");
    if (in.size() > 8) return fail("l2_normalize supports at most rank 8");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    if (shape(n.outputs[0]) != in) return fail("l2_normalize keeps the shape");
    if (float_attr(n, "epsilon", 1e-12f) < 0.0f)
      return fail("`epsilon` must be non-negative");
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("l2_normalize operates on float32");
  }
  case OpKind::Conv1dBwd: {
    if (!arity(3, 1)) return false;
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    const auto& dy = shape(n.inputs[2]);
    if (x.size() != 3 || w.size() != 3 || dy.size() != 3)
      return fail("conv1d_bwd expects x/w/dY with rank 3");
    const std::int64_t stride = int_attr(n, "stride", 1);
    const std::int64_t padding = int_attr(n, "padding", 0);
    const std::int64_t dilation = int_attr(n, "dilation", 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (stride <= 0 || dilation <= 0 || groups <= 0 || padding < 0)
      return fail("conv1d_bwd stride/dilation/groups must be positive");
    if (w[0] % groups != 0 || x[1] % groups != 0 || w[1] * groups != x[1])
      return fail("conv1d_bwd groups do not divide the channels");
    if (dy[0] != x[0] || dy[1] != w[0])
      return fail("conv1d_bwd dY batch/channel mismatch");
    if (shape(n.outputs[0]) != x)
      return fail("conv1d_bwd result must have the input shape");
    if (dtype(n.inputs[0]) != sx::DType::Float32 ||
        dtype(n.inputs[1]) != sx::DType::Float32 ||
        dtype(n.inputs[2]) != sx::DType::Float32 ||
        dtype(n.outputs[0]) != sx::DType::Float32)
      return fail("conv1d_bwd operates on float32");
    return true;
  }
  case OpKind::L2NormBwd: {
    if (!arity(2, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("l2norm_bwd expects a non-scalar input");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    if (shape(n.inputs[1]) != in || shape(n.outputs[0]) != in)
      return fail("l2norm_bwd keeps the shape");
    if (float_attr(n, "epsilon", 1e-12f) < 0.0f)
      return fail("`epsilon` must be non-negative");
    if (dtype(n.inputs[0]) != sx::DType::Float32 ||
        dtype(n.inputs[1]) != sx::DType::Float32 ||
        dtype(n.outputs[0]) != sx::DType::Float32)
      return fail("l2norm_bwd operates on float32");
    return true;
  }
  case OpKind::GdnRecurrence: {
    if (!arity(7, 1)) return false;
    const auto& qn = shape(n.inputs[0]);
    const auto& kn = shape(n.inputs[1]);
    const auto& v = shape(n.inputs[2]);
    const auto& br = shape(n.inputs[3]);
    const auto& ar = shape(n.inputs[4]);
    const auto& al = shape(n.inputs[5]);
    const auto& db = shape(n.inputs[6]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t hk = int_attr(n, "key_heads", 0);
    const std::int64_t hv = int_attr(n, "value_heads", 0);
    const std::int64_t dk = int_attr(n, "key_dim", 0);
    const std::int64_t dv = int_attr(n, "value_dim", 0);
    if (hk <= 0 || hv <= 0 || dk <= 0 || dv <= 0 || hv % hk != 0)
      return fail("gdn_recurrence head attributes are invalid");
    if (qn.size() != 2 || kn.size() != 2 || v.size() != 2 || br.size() != 2 ||
        ar.size() != 2 || al.size() != 1 || db.size() != 1 || out.size() != 2)
      return fail("gdn_recurrence rank mismatch");
    const std::int64_t T = qn[0];
    if (T <= 0 || qn[1] != hk * dk || kn[0] != T || kn[1] != hk * dk ||
        v[0] != T || v[1] != hv * dv || br[0] != T || br[1] != hv ||
        ar[0] != T || ar[1] != hv || al[0] != hv || db[0] != hv ||
        out[0] != T || out[1] != hv * dv)
      return fail("gdn_recurrence shape mismatch");
    for (TensorId id : n.inputs)
      if (dtype(id) != sx::DType::Float32)
        return fail("gdn_recurrence operates on float32");
    return dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("gdn_recurrence operates on float32");
  }
  case OpKind::GdnRecurrenceBwd: {
    if (!arity(8, 5)) return false;
    const auto& qn = shape(n.inputs[0]);
    const auto& kn = shape(n.inputs[1]);
    const auto& v = shape(n.inputs[2]);
    const auto& br = shape(n.inputs[3]);
    const auto& ar = shape(n.inputs[4]);
    const auto& al = shape(n.inputs[5]);
    const auto& db = shape(n.inputs[6]);
    const auto& dO = shape(n.inputs[7]);
    const std::int64_t hk = int_attr(n, "key_heads", 0);
    const std::int64_t hv = int_attr(n, "value_heads", 0);
    const std::int64_t dk = int_attr(n, "key_dim", 0);
    const std::int64_t dv = int_attr(n, "value_dim", 0);
    if (hk <= 0 || hv <= 0 || dk <= 0 || dv <= 0 || hv % hk != 0)
      return fail("gdn_recurrence_bwd head attributes are invalid");
    if (qn.size() != 2 || kn.size() != 2 || v.size() != 2 || br.size() != 2 ||
        ar.size() != 2 || al.size() != 1 || db.size() != 1 || dO.size() != 2)
      return fail("gdn_recurrence_bwd rank mismatch");
    const std::int64_t T = qn[0];
    if (T <= 0 || qn[1] != hk * dk || kn[0] != T || kn[1] != hk * dk ||
        v[0] != T || v[1] != hv * dv || br[0] != T || br[1] != hv ||
        ar[0] != T || ar[1] != hv || al[0] != hv || db[0] != hv ||
        dO[0] != T || dO[1] != hv * dv)
      return fail("gdn_recurrence_bwd shape mismatch");
    if (shape(n.outputs[0]) != qn || shape(n.outputs[1]) != kn ||
        shape(n.outputs[2]) != v || shape(n.outputs[3]) != br ||
        shape(n.outputs[4]) != ar)
      return fail("gdn_recurrence_bwd result shape mismatch");
    for (TensorId id : n.inputs)
      if (dtype(id) != sx::DType::Float32)
        return fail("gdn_recurrence_bwd operates on float32");
    for (TensorId id : n.outputs)
      if (dtype(id) != sx::DType::Float32)
        return fail("gdn_recurrence_bwd operates on float32");
    return true;
  }
  case OpKind::Sin:
  case OpKind::Cos:
  case OpKind::Tanh:
  case OpKind::Exp:
  case OpKind::Sqrt:
  case OpKind::Mish:
  case OpKind::Gelu:
  case OpKind::Sigmoid:
  case OpKind::Silu:
  case OpKind::Elu: {
    if (!arity(1, 1)) return false;
    if (shape(n.outputs[0]) != shape(n.inputs[0]))
      return fail("an elementwise activation keeps the operand shape");
    if (n.op == OpKind::Gelu) {
      if (const sx::Attribute* a = find_attr(n, "approximate")) {
        if (const auto* v = std::get_if<std::string>(&a->value)) {
          if (*v != "none" && *v != "tanh")
            return fail("`approximate` must be \"none\" or \"tanh\"");
        } else if (std::get_if<bool>(&a->value) == nullptr) {
          return fail("`approximate` must be a string or a boolean");
        }
      }
    }
    return dtype(n.inputs[0]) == sx::DType::Float32 &&
           dtype(n.outputs[0]) == sx::DType::Float32
               ? true
               : fail("activations operate on float32");
  }

  case OpKind::FusedRegion: {
    const auto region = string_attr(n, "fused_region");
    if (!region) return fail("fused_region node has no `fused_region` attribute");
    using namespace planner::device_glue;
    auto f32 = [&](TensorId id) { return dtype(id) == sx::DType::Float32; };
    auto static_positive = [&](const std::vector<std::int64_t>& sh) {
      if (sh.size() > static_cast<std::size_t>(kMaxRank)) return false;
      for (std::int64_t d : sh)
        if (d <= 0) return false;
      return true;
    };
    auto broadcasts_to = [&](const std::vector<std::int64_t>& src,
                             const std::vector<std::int64_t>& out) {
      if (src.size() > out.size()) return false;
      const std::size_t lead = out.size() - src.size();
      for (std::size_t i = 0; i < src.size(); ++i)
        if (src[i] != 1 && src[i] != out[lead + i]) return false;
      return true;
    };
    if (*region == kAddRmsNorm) {
      if (n.inputs.size() != 3 || n.outputs.empty() || n.outputs.size() > 2)
        return fail("add_rms_norm expects 3 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32(id)) return fail("add_rms_norm operates on float32");
      for (TensorId id : n.outputs)
        if (!f32(id)) return fail("add_rms_norm results must be float32");
      const auto& out = shape(n.outputs[0]);
      if (out.empty()) return fail("add_rms_norm expects a ranked result");
      if (!static_positive(out)) return fail("shape dimensions must be positive");
      if (!static_positive(shape(n.inputs[0])) ||
          !static_positive(shape(n.inputs[1])) ||
          !static_positive(shape(n.inputs[2])))
        return fail("shape dimensions must be positive");
      if (!broadcasts_to(shape(n.inputs[0]), out) ||
          !broadcasts_to(shape(n.inputs[1]), out))
        return fail("add operands do not broadcast to the result shape");
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != out.back())
        return fail("add_rms_norm weight must be one vector of the last axis");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_rms_norm sum must keep the result shape");
      return float_attr(n, "eps", 1e-6f) >= 0.0f
                 ? true
                 : fail("`eps` must be non-negative");
    }
    if (*region == kAddLayerNorm) {
      if (n.inputs.size() < 2 || n.inputs.size() > 4 || n.outputs.empty() ||
          n.outputs.size() > 2)
        return fail("add_layer_norm expects 2 to 4 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32(id)) return fail("add_layer_norm operates on float32");
      for (TensorId id : n.outputs)
        if (!f32(id)) return fail("add_layer_norm results must be float32");
      const auto& out = shape(n.outputs[0]);
      if (out.empty()) return fail("add_layer_norm expects a non-scalar result");
      if (!static_positive(out)) return fail("shape dimensions must be positive");
      if (!static_positive(shape(n.inputs[0])) ||
          !static_positive(shape(n.inputs[1])))
        return fail("shape dimensions must be positive");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
        return fail("`axis` out of range");
      std::int64_t dim = 1;
      for (std::size_t d = static_cast<std::size_t>(axis); d < out.size(); ++d)
        dim *= out[d];
      if (!broadcasts_to(shape(n.inputs[0]), out) ||
          !broadcasts_to(shape(n.inputs[1]), out))
        return fail("add operands do not broadcast to the result shape");
      if (n.inputs.size() > 2 &&
          (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != dim))
        return fail("add_layer_norm weight must be one vector of the normalised span");
      if (n.inputs.size() > 3 &&
          (shape(n.inputs[3]).size() != 1 || shape(n.inputs[3])[0] != dim))
        return fail("add_layer_norm bias must be one vector of the normalised span");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_layer_norm sum must keep the result shape");
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      return eps >= 0.0f ? true : fail("`epsilon` must be non-negative");
    }
    if (*region == kElementwiseChain) {
      if (n.outputs.size() != 1)
        return fail("elementwise_chain expects one result");
      if (n.inputs.empty() || n.inputs.size() > kMaxOperands)
        return fail("elementwise_chain expects 1..kMaxOperands operands");
      const auto chain = ints_attr(n, "chain");
      if (chain.empty() || chain.size() % 3 != 0)
        return fail("elementwise_chain has a malformed `chain` program");
      const std::int64_t n_instr = static_cast<std::int64_t>(chain.size() / 3);
      if (n_instr > kMaxInstructions)
        return fail("elementwise_chain exceeds kMaxInstructions");
      for (TensorId id : n.inputs)
        if (!f32(id)) return fail("elementwise_chain operates on float32");
      if (!f32(n.outputs[0])) return fail("elementwise_chain results must be float32");
      const auto& out = shape(n.outputs[0]);
      if (!static_positive(out))
        return fail("elementwise_chain result shape must be static positive "
                    "of rank at most kMaxRank");
      for (TensorId id : n.inputs) {
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("elementwise_chain operand does not broadcast to the result shape");
      }
      auto ref_ok = [&](int64_t ref, std::int64_t instr) {
        if (ref >= 0) return ref < static_cast<int64_t>(n.inputs.size());
        const std::int64_t target = -ref - 1;
        return target >= 0 && target < instr;
      };
      for (std::int64_t i = 0; i < n_instr; ++i) {
        const int64_t opcode = chain[static_cast<std::size_t>(i * 3)];
        const int64_t lhs = chain[static_cast<std::size_t>(i * 3 + 1)];
        const int64_t rhs = chain[static_cast<std::size_t>(i * 3 + 2)];
        if (!validOpcode(static_cast<int32_t>(opcode)))
          return fail("elementwise_chain instruction has an invalid opcode");
        if (!ref_ok(lhs, i))
          return fail("elementwise_chain lhs reference is out of range");
        if (isBinaryOpcode(static_cast<int32_t>(opcode))) {
          if (!ref_ok(rhs, i))
            return fail("elementwise_chain rhs reference is out of range");
        } else if (isUnaryOpcode(static_cast<int32_t>(opcode))) {
          if (rhs != 0)
            return fail("elementwise_chain unary instruction has a rhs reference");
        } else {
          return fail("elementwise_chain instruction has an invalid opcode");
        }
      }
      return true;
    }
    if (*region == kSnake) {
      if (n.inputs.size() != 3 || n.outputs.size() != 1)
        return fail("snake expects 3 inputs and 1 result");
      for (TensorId id : n.inputs)
        if (!f32(id)) return fail("snake operates on float32");
      if (!f32(n.outputs[0])) return fail("snake result must be float32");
      const auto& out = shape(n.outputs[0]);
      if (out.empty() || !static_positive(out))
        return fail("snake result shape must be static positive of rank at "
                    "most kMaxRank");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("snake operand does not broadcast to the result shape");
      return true;
    }
    if (*region == kAddLayerNormModulate) {
      if (n.inputs.size() != 5 || n.outputs.empty() || n.outputs.size() > 2)
        return fail(
            "add_layer_norm_modulate expects 5 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32(id)) return fail("add_layer_norm_modulate operates on float32");
      for (TensorId id : n.outputs)
        if (!f32(id))
          return fail("add_layer_norm_modulate results must be float32");
      const auto& out = shape(n.outputs[0]);
      if (out.empty() || !static_positive(out))
        return fail("add_layer_norm_modulate result shape must be static "
                    "positive of rank at most kMaxRank");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("add_layer_norm_modulate operand does not broadcast to "
                      "the result shape");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
        return fail("`axis` out of range");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_layer_norm_modulate sum must keep the result shape");
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      return eps >= 0.0f ? true : fail("`epsilon` must be non-negative");
    }
    return fail("unknown fused_region kind '" + *region + "'");
  }
  default:
    return fail("not supported by the device graph executor");
  }
}

#ifdef SONICBOOM_USE_CUDA
// Point the calling thread at the graph's own stream for a run, so an upload,
// the node launches and a download are ordered together and the launches can
// be captured.
class StreamGuard {
public:
  explicit StreamGuard(std::uint64_t stream)
      : previous_(detail::dev_stream_push(stream)) {}
  ~StreamGuard() { detail::dev_stream_pop(previous_); }
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;

private:
  std::uint64_t previous_;
};

// Launch every node of one step. Capture is enabled and the graph is not yet
// instantiated: record the launches, instantiate once, and replay. After that
// the instantiated graph is launched directly. With capture off, or when the
// runtime refuses to capture this stream, the nodes launch one by one.
// The per-execution switches a node launch reads. The AdamW and TF32 modes
// change which arithmetic the step performs, so a graph captured under one
// configuration must not be replayed under another.
std::string launch_config_key(bool training_tf32) {
  std::string key;
  key += adamw_lr_attr_mode() ? '1' : '0';
  key += '|';
  key += tf32_fidelity() ? '1' : '0';
  key += '|';
  key += training_tf32 ? '1' : '0';
  return key;
}

bool execute_nodes(const Graph& graph,
                   const std::vector<std::uint64_t>& buffers,
                   const std::vector<sx::DType>& storage,
                   std::uint64_t ce_scratch, std::uint64_t lm_scratch,
                   std::uint64_t lm_row_loss_off,
                   std::uint64_t lm_logits_off, std::uint64_t gdn_scratch,
                   bool capture_enabled, bool inference, bool training_tf32,
                   bool* capture_failed, void** graph_exec,
                   std::string* captured_key, std::string* error) {
  const NodeContext ctx{graph, buffers, storage, ce_scratch, lm_scratch,
                        lm_row_loss_off, lm_logits_off, gdn_scratch, inference,
                        inference ? tf32_fidelity() : training_tf32};
  auto launch_all = [&]() {
    for (const GraphNodeDesc& n : graph.nodes) {
      std::string why;
      if (!dispatch_node(ctx, n, &why)) {
        if (error) *error = why;
        return false;
      }
    }
    return true;
  };

  const std::string key = launch_config_key(training_tf32);
  if (*graph_exec != nullptr) {
    if (*captured_key == key) return detail::dev_graph_launch(*graph_exec);
    // Re-record under the new configuration; the old launches are not valid.
    detail::dev_graph_free(*graph_exec);
    *graph_exec = nullptr;
    captured_key->clear();
  }
  if (!capture_enabled || *capture_failed) return launch_all();

  if (!detail::dev_capture_begin()) {
    *capture_failed = true;
    return launch_all();
  }
  if (!launch_all()) {
    // Close the recording so the stream is usable again, then discard it.
    void* discarded = nullptr;
    detail::dev_capture_end(&discarded);
    detail::dev_graph_free(discarded);
    return false;
  }
  if (!detail::dev_capture_end(graph_exec)) {
    *capture_failed = true;
    return launch_all();
  }
  *captured_key = key;
  return detail::dev_graph_launch(*graph_exec);
}
#endif

// Boom IR keeps its tensor table in order and passes drop entries for tensors
// a fusion replaced (the table stays ordered but ids may then skip). The
// device executor indexes its per-tensor arrays by TensorId, so compact the
// ids densely here: every tensor, node reference, graph edge and stage fact
// moves to its position in the table.
void compact_tensor_ids(Graph &g) {
  std::vector<TensorId> remap;
  for (std::size_t i = 0; i < g.tensors.size(); ++i) {
    const uint32_t old = g.tensors[i].id.value;
    if (old >= remap.size()) {
      const std::size_t old_size = remap.size();
      remap.resize(static_cast<std::size_t>(old) + 1, TensorId{0});
      for (std::size_t k = old_size; k < remap.size(); ++k)
        remap[k] = TensorId{0xffffffffu};
    }
    remap[old] = TensorId{static_cast<uint32_t>(i)};
  }
  auto map_id = [&](TensorId id) {
    if (id.value < remap.size() && remap[id.value].value != 0xffffffffu)
      return remap[id.value];
    return id;
  };
  for (std::size_t i = 0; i < g.tensors.size(); ++i)
    g.tensors[i].id = TensorId{static_cast<uint32_t>(i)};
  for (GraphNodeDesc &n : g.nodes) {
    for (TensorId &in : n.inputs) in = map_id(in);
    for (TensorId &out : n.outputs) out = map_id(out);
  }
  for (TensorId &id : g.inputs) id = map_id(id);
  for (TensorId &id : g.outputs) id = map_id(id);
  for (planner::TensorSources &e : g.facts.stages) e.tensor = map_id(e.tensor);
}

} // namespace

// --- compile ----------------------------------------------------------------

std::expected<std::unique_ptr<DeviceGraph>, std::string>
DeviceGraph::compile(const sx::Document& doc, Mode mode,
                     [[maybe_unused]] Precision precision,
                     std::shared_ptr<ActivationArena> arena) {
  const bool inference = mode == Mode::Inference;
#ifndef SONICBOOM_USE_CUDA
  // A CPU-only build has no device buffers for the arena to back. Drop the
  // reference instead of ignoring it: the CUDA build below moves it into the
  // executor, and both builds consume the parameter the same way.
  arena.reset();
#endif
  // Lower and pass first, on every build: a graph the IR rejects must be
  // rejected for that reason, not for the device's.
  mlir::MLIRContext context;
  auto module = compiler::bladeToBoom(doc, &context);
  if (!module)
    return std::unexpected("Blade -> Boom lowering failed (diagnostic above)");
  // The same front half as the planner's lowering: resolve the consumer's
  // demand (a DeviceGraph has no declaration, so the whole graph is observed
  // exact), record stage facts, then run the mode's phase passes.
  if (!compiler::resolveConsumer(*module))
    return std::unexpected("Boom IR consumer resolution failed (diagnostic "
                           "above)");
  (void)compiler::recordStages(*module);
  const bool device_glue =
      inference ? tf32_fidelity() : precision == Precision::Tf32;
  if (!compiler::runBoomPasses(*module, inference ? planner::IrPassPhase::Forward
                                                  : planner::IrPassPhase::Training,
                               false, false, false, device_glue))
    return std::unexpected("Boom IR " +
                           std::string(inference ? "Forward" : "Training") +
                           " passes failed (diagnostic above)");
  if (!compiler::finishConsumer(*module))
    return std::unexpected("Boom IR consumer finish failed (diagnostic above)");
  auto lowered = compiler::boomToGraph(*module);
  if (!lowered)
    return std::unexpected("Boom IR -> graph lowering failed (diagnostic above)");
  compact_tensor_ids(*lowered);

#ifndef SONICBOOM_USE_CUDA
  return std::unexpected(
      std::string("SonicBoom was built without CUDA; the device ") +
      (inference ? "inference graph needs it" : "training graph needs it"));
#else
  // Configure the tensor-core tiles once, here and not on the launch path:
  // their shared-memory opt-in is illegal while a stream is capturing.
  detail::graph_forward_init();
  auto out = std::unique_ptr<DeviceGraph>(new DeviceGraph());
  Impl& s = *out->impl_;
  s.arena = inference ? nullptr : std::move(arena);
  s.mode = mode;
  s.precision = inference ? Precision::Strict : precision;
  s.graph = std::move(*lowered);

  // The Forward phase's semantic-neutral passes leave the attention span as
  // five nodes; fuse it so the T x T score tensor is never produced.
  if (inference) fuse_flash_attention(s.graph);
  // Training folds a single-use transpose operand into the GEMM's trans flag,
  // in the fast (tf32) profile only. The strict profile is the reference and
  // keeps its traced node set: its `matmul` accumulates the contraction in
  // double (see `matmul_kernel`), while the folded graph runs the f32 tile.
  // The two tiled forms the fold chooses between are themselves bit-identical
  // (same K-ascending FMA order), so the fast profile's product is exactly
  // what its tile computes -- but the fold does move the sum off the double
  // accumulator, which is why the strict graph stays unfolded. The fold also
  // stops the graph materializing the transpose -- the 544 MB f32 transposed
  // embedding a tied head would otherwise build -- and its NT form is the
  // TF32-eligible one. The LoRA epilogue then joins the GEMM's bias term, and
  // the parameters are indexed here for the constant lookup it needs (the
  // constant-upload path below reuses it).
  std::map<std::string, const sx::Parameter*> params;
  for (const sx::Parameter& p : doc.graph.parameters) params[p.name] = &p;
  if (!inference && s.precision == Precision::Tf32) {
    fold_gemm_transposes(s.graph);
    fold_gemm_epilogue(s.graph, params);
    fold_scaled_vjp(s.graph, params);
  }

  const Graph& g = s.graph;

  // An inference weight is a `(data :bound "<name>")` parameter: a constant
  // whose bytes the document does not hold. The store supplies them, by name,
  // after compile. Everything else constant is inline data and is uploaded
  // here. A sidecar reference to a file is that file format's business, not a
  // weight store's, so it is rejected with the form to use instead.
  std::vector<bool> external(g.tensors.size(), false);
  if (inference) {
    for (const TensorDesc& t : g.tensors) {
      if (!t.is_constant) continue;
      auto it = params.find(t.name);
      if (it == params.end())
        return std::unexpected("constant tensor '" + t.name +
                               "' has no parameter in the document");
      if (std::holds_alternative<sx::BoundData>(it->second->data)) {
        if (t.dtype != sx::DType::Float32)
          return std::unexpected(
              "weight '" + t.name + "' has dtype " + sx::dtype_name(t.dtype) +
              "; the inference graph reads float32 weights (the store "
              "converts at upload)");
        external[t.id.value] = true;
        s.weight_ids.push_back(t.id);
        DeviceWeightInfo w;
        w.name = t.name;
        w.bound_name =
            std::get<sx::BoundData>(it->second->data).name;
        w.dtype = t.dtype;
        w.shape = t.shape;
        w.num_bytes = t.size_bytes;
        s.weight_info.push_back(std::move(w));
      } else if (std::holds_alternative<sx::ExternalData>(it->second->data)) {
        return std::unexpected(
            "weight '" + t.name +
            "' is an external file sidecar; an inference graph takes weights "
            "from a weight store as (data :bound \"<name>\") parameters");
      }
    }
  }

  // --- buffer slots ---------------------------------------------------------
  //
  // The Training phase's BufferReusePass records, on each single-result node,
  // the buffer class its result belongs to (`buf`) and whether it may be
  // written over operand 0 (`inplace`). Class members are never live at the
  // same time, so they share one allocation; a tensor with no mark (an input,
  // a constant, one of a multi-result node's results) gets its own.
  //
  // An optimizer update is a pure function of (param, grad, m1, m2) written to
  // three results, and its kernel reads an element's operands before writing
  // that element, so a result may target its operand's buffer. When that
  // operand is a graph input whose last use is this update, the result is
  // written into the input in place: the parameter and moments then survive on
  // the device from step to step and need no upload.
  std::vector<int64_t> slot_of(g.tensors.size(), -1);
  std::vector<std::uint64_t> slot_bytes;
  std::vector<int64_t> slot_live_until;  // the latest live_until in the slot
  auto new_slot = [&](std::uint64_t bytes) {
    slot_bytes.push_back(bytes);
    slot_live_until.push_back(-1);
    return static_cast<int64_t>(slot_bytes.size()) - 1;
  };
  std::map<int64_t, std::vector<int64_t>> class_slots;
  std::map<std::uint64_t, std::vector<int64_t>> unmarked_slots;

  std::vector<int64_t> last_use(g.tensors.size(), -1);
  for (std::size_t i = 0; i < g.nodes.size(); ++i)
    for (TensorId in : g.nodes[i].inputs) last_use[in.value] = int64_t(i);

  // A rewrite (the attention fusion) lengthens a tensor's live range past the
  // last use the pass that assigned the buffer classes saw. Class reuse is
  // therefore checked against *this* graph's liveness: a node only takes a
  // class slot once every tensor already in it is dead at that node, and it
  // takes a private slot otherwise. A graph output lives to the end.
  std::vector<bool> is_output(g.tensors.size(), false);
  for (TensorId id : g.outputs) is_output[id.value] = true;
  auto live_until = [&](TensorId id) {
    return is_output[id.value] ? std::numeric_limits<int64_t>::max()
                               : last_use[id.value];
  };

  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    const GraphNodeDesc& n = g.nodes[i];
    const int64_t here = int64_t(i);
    for (std::size_t r = 0; r < n.outputs.size(); ++r) {
      const TensorId rid = n.outputs[r];
      const std::uint64_t bytes = g.tensors[rid.value].size_bytes;
      if (bytes == 0)
        return std::unexpected("tensor '" + g.tensors[rid.value].name +
                               "' has no storage");
      int64_t slot = -1;
      if (r == 0 && n.op == OpKind::Reshape && n.inputs.size() == 1 &&
          n.outputs.size() == 1) {
        // Every tensor in a Forward graph is row-major contiguous, so a
        // reshape is a flat reinterpretation of the same bytes. Aliasing the
        // result onto the operand's slot removes the device-to-device copy;
        // the liveness update below keeps the slot reserved for both.
        const TensorId in = n.inputs[0];
        if (slot_of[in.value] >= 0 && !external[in.value] &&
            !g.tensors[in.value].is_constant &&
            g.tensors[in.value].size_bytes == bytes)
          slot = slot_of[in.value];
      }
      if (slot < 0 && r == 0 && int_attr(n, "inplace", 0) == 1 &&
          !n.inputs.empty() && slot_of[n.inputs[0].value] >= 0 &&
          slot_live_until[slot_of[n.inputs[0].value]] <= here)
        slot = slot_of[n.inputs[0].value];
      auto take_free = [&](std::vector<int64_t>& pool) -> int64_t {
        for (int64_t sl : pool)
          if (slot_live_until[sl] < here) return sl;
        const int64_t sl = new_slot(bytes);
        pool.push_back(sl);
        return sl;
      };
      if (slot < 0) {
        const int64_t cls =
            r == 0 ? int_attr(n, "buf", -1)
                   : int_attr(n, "buf_" + std::to_string(r), -1);
        if (cls >= 0) {
          slot = take_free(class_slots[cls]);
        } else if (!is_output[rid.value] &&
                   !g.tensors[rid.value].is_constant) {
          // A lowered result the planner left unmarked (a multi-result
          // backward output, or a result whose mark a graph rewrite did not
          // carry) still shares a device buffer with any earlier same-size
          // result whose live range has ended.
          slot = take_free(unmarked_slots[bytes]);
        }
      }
      if (slot < 0) slot = new_slot(bytes);
      slot_of[rid.value] = slot;
      slot_bytes[slot] = std::max(slot_bytes[slot], bytes);
      const int64_t end = std::max(live_until(rid), here);
      slot_live_until[slot] = std::max(slot_live_until[slot], end);
    }
  }
  // A rewrite can leave a tensor with no producer and no consumer (the fused
  // attention span's T x T intermediates). Those get no storage at all. What
  // stays live is the graph's inputs and outputs, every tensor a surviving
  // node reads, and every tensor a surviving node writes: a dispatch writes
  // all of its results, and a multi-result node's unconsumed result (the
  // cross-entropy backward's per-row scratch) is still a destination. Only a
  // tensor that no surviving node mentions loses its storage.
  std::vector<bool> live(g.tensors.size(), false);
  for (TensorId id : g.inputs) live[id.value] = true;
  for (TensorId id : g.outputs) live[id.value] = true;
  for (const GraphNodeDesc& n : g.nodes)
    for (TensorId in : n.inputs) live[in.value] = true;
  for (const GraphNodeDesc& n : g.nodes)
    for (TensorId out : n.outputs) live[out.value] = true;

  for (std::size_t t = 0; t < g.tensors.size(); ++t) {
    if (slot_of[t] >= 0) continue;
    // An external weight has no slot: its buffer is the store's, bound later.
    if (external[t] || !live[t]) continue;
    if (g.tensors[t].size_bytes == 0)
      return std::unexpected("tensor '" + g.tensors[t].name +
                             "' has no storage");
    slot_of[t] = new_slot(g.tensors[t].size_bytes);
  }

  s.resident_input.assign(g.inputs.size(), false);
  std::vector<int64_t> input_pos(g.tensors.size(), -1);
  for (std::size_t i = 0; i < g.inputs.size(); ++i)
    input_pos[g.inputs[i].value] = int64_t(i);
  if (!inference) {
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
      const GraphNodeDesc& n = g.nodes[i];
      if (n.op != OpKind::AdamW || n.outputs.size() != 3 || n.inputs.size() < 4)
        continue;
      // AdamW: (param, grad, m1, m2, step[, lr]) -> (param', m1', m2').
      static constexpr int kCarry[3][2] = {{0, 0}, {2, 1}, {3, 2}};
      for (const auto& c : kCarry) {
        const TensorId in = n.inputs[c[0]];
        const TensorId out = n.outputs[c[1]];
        if (input_pos[in.value] < 0) continue;
        if (last_use[in.value] != int64_t(i)) continue;
        if (g.tensors[in.value].size_bytes != g.tensors[out.value].size_bytes)
          continue;
        slot_of[out.value] = slot_of[in.value];
        s.resident_input[static_cast<std::size_t>(input_pos[in.value])] = true;
      }
    }

    // A gradient accumulator is updated as `acc' = acc + (grad * scale)` and
    // reset as `acc - acc`, with the updated value a graph output. When the
    // accumulator operand's last use is that elementwise node, the result may
    // be written into the input's buffer in place: the kernel reads an
    // element's operands before writing that element, the same property
    // BufferReusePass relies on for its own inplace marks. The accumulator
    // then lives on the device between microbatches, which is what lets a
    // training driver bind it to its state store. Float32 only: the
    // accumulator is the only state an elementwise update carries.
    std::vector<int64_t> producer(g.tensors.size(), -1);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
      for (TensorId out : g.nodes[i].outputs) producer[out.value] = int64_t(i);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
      const GraphNodeDesc& n = g.nodes[i];
      if ((n.op != OpKind::Add && n.op != OpKind::Sub) ||
          n.outputs.size() != 1 || n.inputs.size() != 2)
        continue;
      const TensorId in = n.inputs[0];
      const TensorId out = n.outputs[0];
      const bool reset =
          n.op == OpKind::Sub && n.inputs[0].value == n.inputs[1].value;
      if (!reset) {
        // `acc + dg`: the addend must be the scaled gradient.
        const int64_t p = producer[n.inputs[1].value];
        if (p < 0 || g.nodes[static_cast<std::size_t>(p)].op != OpKind::Mul)
          continue;
      }
      if (input_pos[in.value] < 0) continue;
      if (!is_output[out.value]) continue;
      if (last_use[in.value] != int64_t(i)) continue;
      if (g.tensors[in.value].dtype != sx::DType::Float32) continue;
      if (g.tensors[out.value].dtype != sx::DType::Float32) continue;
      if (g.tensors[in.value].size_bytes != g.tensors[out.value].size_bytes)
        continue;
      slot_of[out.value] = slot_of[in.value];
      s.resident_input[static_cast<std::size_t>(input_pos[in.value])] = true;
    }
  }

  // Persistent tensors -- the graph's inputs and outputs and its constants --
  // keep private allocations even when the graph shares an arena. The inputs
  // and outputs carry state from run to run (adapter parameters, gradients,
  // moments, logits); a constant is uploaded once at compile (the causal mask,
  // the rope tables), so an arena slot another graph aliased would hold
  // someone else's values on the next run. Both outlive a run; an arena slot
  // does not.
  std::vector<bool> persistent_slot(slot_bytes.size(), false);
  for (std::size_t t = 0; t < g.tensors.size(); ++t) {
    if (external[t]) continue;
    const int64_t sl = slot_of[t];
    if (sl >= 0 && (input_pos[t] >= 0 || is_output[t] || g.tensors[t].is_constant))
      persistent_slot[static_cast<std::size_t>(sl)] = true;
  }

  // One allocation per slot some tensor still uses. A result moved onto its
  // operand's slot above leaves its own slot unreferenced, so it is dropped.
  // With an arena, every graph views its non-persistent slots from offset 0:
  // only one graph of the model runs at a time, so each may start where the
  // previous one's plan ended. Inside a graph, the static offsets come from
  // the shared interval packer (BoomArena.h): slots whose live intervals do
  // not overlap share arena bytes, so the arena extent is the liveness-packed
  // size rather than the sum of slot sizes.
  std::vector<int64_t> slot_remap(slot_bytes.size(), -1);
  s.buffers.assign(g.tensors.size(), 0);
  s.tensor_slot.assign(g.tensors.size(), -1);
  s.tensor_arena_offset.assign(g.tensors.size(), Impl::kNoArena);
  s.slot_plan_bytes.assign(slot_bytes.size(), 0);
  s.slot_deferred.assign(slot_bytes.size(), false);
  // An input's slot is planned at compile but allocated on first use: binding
  // an input replaces the slot with an external buffer anyway, and uploading
  // needs storage only when the run arrives. Deferring it keeps a frozen
  // base's float32 slot from ever coexisting with the bf16 buffer that
  // replaces it (the bind would otherwise free it a moment later).
  // Outputs are deferred too: a bound output state aliases the store buffer
  // (bind_output_state), and an unbound output allocates on its first run.
  for (std::size_t t = 0; t < g.tensors.size(); ++t)
    if (!external[t] && slot_of[t] >= 0 &&
        (input_pos[t] >= 0 || is_output[t]))
      s.slot_deferred[static_cast<std::size_t>(slot_of[t])] = true;

  std::vector<std::uint64_t> slot_arena_offsets(slot_bytes.size(), 0);
  std::uint64_t arena_need = 0;
  if (s.arena != nullptr) {
    std::vector<int64_t> producer_pos(g.tensors.size(), -1);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
      for (TensorId out : g.nodes[i].outputs)
        producer_pos[out.value] = int64_t(i);
    std::vector<int64_t> slot_begin(slot_bytes.size(), INT64_MAX);
    std::vector<int64_t> slot_end(slot_bytes.size(), -1);
    std::vector<bool> slot_used(slot_bytes.size(), false);
    for (std::size_t t = 0; t < g.tensors.size(); ++t) {
      if (external[t]) continue;
      const int64_t sl = slot_of[t];
      if (sl < 0) continue;
      const std::size_t six = static_cast<std::size_t>(sl);
      slot_used[six] = true;
      const int64_t begin = producer_pos[t] >= 0 ? producer_pos[t] : 0;
      const int64_t end = is_output[t]
                              ? INT64_MAX
                              : std::max(last_use[t], begin);
      slot_begin[six] = std::min(slot_begin[six], begin);
      slot_end[six] = std::max(slot_end[six], end);
    }
    llvm::SmallVector<compiler::ArenaInterval, 16> intervals;
    for (std::size_t six = 0; six < slot_bytes.size(); ++six) {
      if (!slot_used[six] || persistent_slot[six] || s.slot_deferred[six] ||
          slot_bytes[six] == 0)
        continue;
      compiler::ArenaInterval iv;
      iv.key = static_cast<int64_t>(six);
      iv.bytes = slot_bytes[six];
      iv.live_begin = slot_begin[six] == INT64_MAX ? 0 : slot_begin[six];
      iv.live_end = slot_end[six] < 0 ? iv.live_begin : slot_end[six];
      intervals.push_back(iv);
    }
    const compiler::ArenaPacking packing =
        compiler::packArenaIntervals(intervals, 256);
    if (!packing.ok)
      return std::unexpected("activation arena packing overflow");
    arena_need = packing.total_bytes;
    for (std::size_t six = 0; six < slot_bytes.size(); ++six) {
      auto it = packing.offsets.find(static_cast<int64_t>(six));
      if (it != packing.offsets.end()) slot_arena_offsets[six] = it->second;
    }
  }

  std::vector<bool> slot_seen(slot_bytes.size(), false);
  for (std::size_t t = 0; t < g.tensors.size(); ++t) {
    if (external[t]) continue;
    const int64_t sl = slot_of[t];
    if (sl < 0) continue;  // left without storage by the rewrite
    const std::size_t six = static_cast<std::size_t>(sl);
    s.tensor_slot[t] = sl;
    if (!slot_seen[six]) {
      slot_seen[six] = true;
      s.slot_plan_bytes[six] = slot_bytes[six];
      if (s.slot_deferred[six]) {
        // No allocation here; bind_input() or the first run supplies the
        // buffer. The bytes stay counted (sized but deferred) until then.
        slot_remap[six] = -2;
        s.activation_bytes += slot_bytes[six];
      } else {
        const bool in_arena = s.arena != nullptr && !persistent_slot[six];
        std::uint64_t b = 0;
        std::uint64_t offset = 0;
        if (in_arena) {
          offset = slot_arena_offsets[six];
        } else {
          b = detail::dev_alloc(slot_bytes[six]);
          if (b == 0)
            return std::unexpected("cannot allocate " +
                                   std::to_string(slot_bytes[six]) +
                                   " bytes for tensor '" + g.tensors[t].name +
                                   "'");
        }
        slot_remap[six] = int64_t(s.slot_buffers.size());
        s.slot_buffers.push_back(b);
        s.slot_sizes.push_back(slot_bytes[six]);
        s.slot_in_arena.push_back(in_arena);
        s.slot_arena_offset.push_back(offset);
        s.activation_bytes += slot_bytes[six];
      }
    }
    if (slot_remap[six] < 0) continue;  // deferred: no buffer yet
    const std::size_t k = static_cast<std::size_t>(slot_remap[six]);
    s.buffers[t] = s.slot_buffers[k];
    if (s.slot_in_arena[k])
      s.tensor_arena_offset[t] = s.slot_arena_offset[k];
  }
  if (s.arena && arena_need > 0) {
    std::string arena_error;
    if (!s.arena->reserve(arena_need, &arena_error))
      return std::unexpected(arena_error);
    s.arena_generation = s.arena->generation();
    for (std::size_t k = 0; k < s.slot_buffers.size(); ++k)
      if (s.slot_in_arena[k])
        s.slot_buffers[k] = s.arena->base() + s.slot_arena_offset[k];
    for (std::size_t t = 0; t < g.tensors.size(); ++t)
      if (s.tensor_arena_offset[t] != Impl::kNoArena)
        s.buffers[t] = s.arena->base() + s.tensor_arena_offset[t];
  }

  // Cross-entropy reads its whole row set before reducing; the scratch is a
  // compile-time allocation so that a step allocates nothing (CUDA graphs).
  std::int64_t ce_rows = 0;
  bool has_clip = false;
  for (const GraphNodeDesc& n : g.nodes) {
    if (n.op == OpKind::CrossEntropy && !n.inputs.empty()) {
      const auto& shape = g.tensors[n.inputs[0].value].shape;
      if (shape.size() == 2) ce_rows = std::max(ce_rows, shape[0]);
    }
    if (n.op == OpKind::ClipGradNorm) has_clip = true;
  }
  if (ce_rows > 0) {
    s.ce_bytes = static_cast<std::uint64_t>(ce_rows) * sizeof(float);
    s.ce_scratch = detail::dev_alloc(s.ce_bytes);
    if (s.ce_scratch == 0)
      return std::unexpected("cannot allocate the cross-entropy scratch");
  }
  // Chunked LM-head loss scratch, sized for the largest such node: a 16-byte
  // header (valid-row count plus alignment), one row loss per row, then the
  // largest single-chunk logits buffer. Fixed at compile so a captured step
  // allocates nothing.
  std::int64_t lm_rows = 0;
  std::int64_t lm_chunk_elems = 0;
  for (const GraphNodeDesc& n : g.nodes) {
    if ((n.op != OpKind::LmHeadLoss && n.op != OpKind::LmHeadLossBwd) ||
        n.inputs.size() < 2)
      continue;
    const auto& hs = g.tensors[n.inputs[0].value].shape;
    const auto& es = g.tensors[n.inputs[1].value].shape;
    if (hs.size() != 2 || es.size() != 2) continue;
    const std::int64_t rows = hs[0];
    std::int64_t chunk = int_attr(n, "chunk_t", 64);
    if (chunk < 1) chunk = 1;
    chunk = std::min(rows, chunk);
    lm_rows = std::max(lm_rows, rows);
    lm_chunk_elems = std::max(lm_chunk_elems, chunk * es[0]);
  }
  if (lm_rows > 0 && lm_chunk_elems > 0) {
    s.lm_row_loss_off = 16;
    std::uint64_t off = s.lm_row_loss_off +
                        static_cast<std::uint64_t>(lm_rows) * sizeof(float);
    off = (off + 15) & ~std::uint64_t{15};
    s.lm_logits_off = off;
    const std::uint64_t logits_bytes =
        static_cast<std::uint64_t>(lm_chunk_elems) * sizeof(float);
    s.lm_bytes = off + logits_bytes;
    s.lm_scratch = detail::dev_alloc(s.lm_bytes);
    if (s.lm_scratch == 0)
      return std::unexpected("cannot allocate the LM-head loss scratch");
  }
  // Gated DeltaNet backward workspace, sized for the largest recurrence node.
  std::uint64_t gdn_need = 0;
  for (const GraphNodeDesc& n : g.nodes) {
    if (n.op != OpKind::GdnRecurrenceBwd || n.inputs.size() < 3) continue;
    const auto& qn = g.tensors[n.inputs[0].value].shape;
    const auto& v = g.tensors[n.inputs[2].value].shape;
    if (qn.size() != 2 || v.size() != 2) continue;
    const std::int64_t T = qn[0];
    const std::int64_t hv = int_attr(n, "value_heads", 0);
    const std::int64_t dk = int_attr(n, "key_dim", 0);
    const std::int64_t dv = int_attr(n, "value_dim", 0);
    if (T <= 0 || hv <= 0 || dk <= 0 || dv <= 0) continue;
    const std::uint64_t sd = static_cast<std::uint64_t>(dk) *
                             static_cast<std::uint64_t>(dv);
    const std::uint64_t nchunks =
        static_cast<std::uint64_t>((T + 15) / 16);
    const std::uint64_t elems =
        static_cast<std::uint64_t>(hv) * (sd + 16 * sd + nchunks * sd);
    gdn_need = std::max(gdn_need, elems * sizeof(float));
  }
  if (gdn_need > 0) {
    s.gdn_bytes = gdn_need;
    s.gdn_scratch = detail::dev_alloc(s.gdn_bytes);
    if (s.gdn_scratch == 0)
      return std::unexpected("cannot allocate the Gated DeltaNet scratch");
  }
  // A few backward kernels take row scratch from the planner's device pool,
  // whose first acquire for a size is a cudaMalloc. A captured step may not
  // allocate, so every size those kernels will ask for is warmed here (the
  // release leaves the handle in the pool).
  for (const GraphNodeDesc& n : g.nodes) {
    if (n.inputs.empty()) continue;
    const auto& sh = g.tensors[n.inputs[0].value].shape;
    std::int64_t rows = 0;
    if (n.op == OpKind::CrossEntropyBwd && sh.size() == 2) {
      rows = sh[0];
    } else if (n.op == OpKind::RmsNormBwd && !sh.empty()) {
      std::int64_t total = 1;
      for (std::int64_t d : sh) total *= d;
      if (sh.back() > 0) rows = total / sh.back();
    }
    if (rows <= 0) continue;
    // cross_entropy_bwd_dev asks for the row losses plus a 16-byte tail that
    // holds the labelled-row count; the other kernels ask for rows floats.
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(rows) * sizeof(float) +
        (n.op == OpKind::CrossEntropyBwd ? 16 : 0);
    const std::uint64_t h = planner::device::acquire(bytes);
    if (h != 0) planner::device::release(h, bytes);
  }
  // A global-norm clip allocates its accumulator per execution, which a
  // captured step cannot do; its graph keeps the direct path. Inference has no
  // such op, and captures by default: a forward graph is the case capture
  // exists for.
  const char* graph_env =
      std::getenv(inference ? "SONICBOOM_FORWARD_GRAPH"
                            : "SONICBOOM_TRAIN_GRAPH");
  s.capture_enabled = !(inference ? false : has_clip) &&
                      !(graph_env != nullptr && graph_env[0] == '0' &&
                        graph_env[1] == '\0');

#ifdef SONICBOOM_USE_CUDA
  // The step's stream. Constants are uploaded on it (synchronously, before the
  // first run), so nothing is left in flight on another stream.
  s.stream = detail::dev_stream_create();
  if (s.stream == 0)
    return std::unexpected("cannot create the training step's CUDA stream");
#endif
  for (const TensorDesc& t : g.tensors) {
    if (!t.is_constant || external[t.id.value] || !live[t.id.value]) continue;
    auto it = params.find(t.name);
    if (it == params.end())
      return std::unexpected("constant tensor '" + t.name +
                             "' has no parameter in the document");
    std::vector<std::byte> bytes;
    std::string error;
    if (!parameter_bytes(*it->second, &bytes, &error))
      return std::unexpected(error);
    if (bytes.size() != t.size_bytes)
      return std::unexpected("constant tensor '" + t.name + "' is " +
                             std::to_string(t.size_bytes) + " bytes but its " +
                             "parameter holds " +
                             std::to_string(bytes.size()));
#ifdef SONICBOOM_USE_CUDA
    StreamGuard guard(s.stream);
    if (!detail::dev_upload(s.buffers[t.id.value], bytes.data(), bytes.size()) ||
        !detail::dev_sync())
      return std::unexpected("cannot upload constant '" + t.name + "'");
#else
    (void)bytes;
#endif
  }

  auto info_of = [&](TensorId id) {
    const TensorDesc& t = g.tensors[id.value];
    DeviceTensorInfo info;
    info.name = t.name;
    info.dtype = t.dtype;
    info.shape = t.shape;
    info.num_bytes = t.size_bytes;
    return info;
  };
  s.input_ids = g.inputs;
  s.output_ids = g.outputs;
  for (TensorId id : g.inputs) s.input_info.push_back(info_of(id));
  for (TensorId id : g.outputs) s.output_info.push_back(info_of(id));

  // Which inputs the graph reads only where a bf16 storage buffer can be
  // widened in the kernel. The case is a frozen base: the forward transposed
  // weight (a matmul/gemm B operand) and the embedding table are exactly the
  // uses a LoRA/adaptor graph leaves to the base, and every one of them reads
  // the operand as bf16-or-f32 without changing the arithmetic.
  s.storage.assign(g.tensors.size(), sx::DType::Float32);
  s.input_bf16_ok.assign(s.input_ids.size(), false);
  {
    std::vector<int> uses(g.tensors.size(), 0);
    std::vector<int> bad(g.tensors.size(), 0);
    std::vector<int> written(g.tensors.size(), 0);
    for (const GraphNodeDesc& n : g.nodes) {
      for (std::size_t p = 0; p < n.inputs.size(); ++p) {
        const std::size_t ti = n.inputs[p].value;
        if (ti >= uses.size()) continue;
        ++uses[ti];
        bool reader_ok = false;
        if (!n.outputs.empty() &&
            g.tensors[n.outputs[0].value].dtype == sx::DType::Float32) {
          // B of a contraction; the table of a gather (Embedding takes ids
          // first, index-select takes them second).
          if (n.op == OpKind::Gemm) {
            const std::int64_t sib = int_attr(n, "sibling_count", 1);
            if (p >= 1 && static_cast<std::int64_t>(p) <= (sib > 1 ? sib : 1))
              reader_ok = true;
          } else if (p == 1 &&
                     (n.op == OpKind::Matmul || n.op == OpKind::Embedding ||
                      n.op == OpKind::LmHeadLoss ||
                      n.op == OpKind::LmHeadLossBwd)) {
            reader_ok = true;
          } else if (p == 0 && n.op == OpKind::IndexSelect &&
                     int_attr(n, "axis", 0) == 0) {
            reader_ok = true;
          }
        }
        if (!reader_ok) ++bad[ti];
      }
      for (TensorId out : n.outputs)
        if (out.value < written.size()) ++written[out.value];
    }
    for (std::size_t i = 0; i < s.input_ids.size(); ++i) {
      const TensorId id = s.input_ids[i];
      s.input_bf16_ok[i] =
          g.tensors[id.value].dtype == sx::DType::Float32 &&
          uses[id.value] > 0 && bad[id.value] == 0 && written[id.value] == 0 &&
          !(i < s.resident_input.size() && s.resident_input[i]);
    }
    s.weight_bf16_ok.assign(s.weight_ids.size(), false);
    for (std::size_t i = 0; i < s.weight_ids.size(); ++i) {
      const TensorId id = s.weight_ids[i];
      s.weight_bf16_ok[i] =
          g.tensors[id.value].dtype == sx::DType::Float32 &&
          uses[id.value] > 0 && bad[id.value] == 0 && written[id.value] == 0;
    }
  }

  // The graph is lowered; its nodes must be ones this executor runs, with the
  // dtypes their kernels read. Checked once here so a step never fails for a
  // reason that is a property of the graph.
  for (const GraphNodeDesc& n : g.nodes) {
    std::string error;
    if (!validate_node(g, n, &error)) return std::unexpected(error);
  }

  return std::expected<std::unique_ptr<DeviceGraph>, std::string>(
      std::move(out));
#endif
}

// --- run --------------------------------------------------------------------

bool DeviceGraph::run(const std::byte* const* input_data,
                              const std::size_t* input_sizes,
                              std::vector<std::vector<std::byte>>* outputs,
                              std::string* error) {
#ifndef SONICBOOM_USE_CUDA
  (void)input_data;
  (void)input_sizes;
  (void)outputs;
  if (error) *error = "SonicBoom was built without CUDA";
  return false;
#else
  Impl& s = *impl_;
  if (input_data == nullptr || input_sizes == nullptr || outputs == nullptr) {
    if (error) *error = "run: null argument";
    return false;
  }
  if (s.input_info.size() != s.input_ids.size()) {
    if (error) *error = "run: malformed compiled graph";
    return false;
  }
  s.refresh_arena();
  for (const DeviceWeightInfo& w : s.weight_info) {
    if (!w.bound) {
      if (error)
        *error = "weight '" + w.name +
                 "' is not bound; bind every weight from a weight store "
                 "before the first run";
      return false;
    }
  }
  if (!s.ensure_input_buffers(error)) return false;

  for (std::size_t i = 0; i < s.input_ids.size(); ++i) {
    const std::uint64_t want = s.input_info[i].num_bytes;
    if (input_sizes[i] != want) {
      if (error)
        *error = "input " + std::to_string(i) + " ('" +
                 s.input_info[i].name + "') is " +
                 std::to_string(input_sizes[i]) + " bytes, expected " +
                 std::to_string(want);
      return false;
    }
    const bool pinned =
        i < s.pinned_input.size() && s.pinned_input[i] && s.state_uploaded;
    const bool bound = input_is_bound(i);
    if (!pinned && !bound && input_data[i] == nullptr && want != 0) {
      if (error)
        *error = "input " + std::to_string(i) + " ('" +
                 s.input_info[i].name + "') is null";
      return false;
    }
  }

  StreamGuard guard(s.stream);
  for (std::size_t i = 0; i < s.input_ids.size(); ++i) {
    // A bound input reads the store's resident buffer; nothing is uploaded.
    if (input_is_bound(i)) continue;
    // A pinned input's device copy was made by the first run and is held.
    if (i < s.pinned_input.size() && s.pinned_input[i] && s.state_uploaded)
      continue;
    if (!detail::dev_upload(s.buffers[s.input_ids[i].value], input_data[i],
                            s.input_info[i].num_bytes)) {
      if (error) *error = "cannot upload input " + std::to_string(i);
      return false;
    }
  }

  if (!execute_nodes(s.graph, s.buffers, s.storage, s.ce_scratch,
                     s.lm_scratch, s.lm_row_loss_off, s.lm_logits_off,
                     s.gdn_scratch, s.capture_enabled,
                     s.mode == Mode::Inference,
                     s.precision == Precision::Tf32, &s.capture_failed,
                     &s.graph_exec, &s.captured_key, error))
    return false;

  if (!detail::dev_sync()) {
    if (error) *error = "device synchronization failed";
    return false;
  }
  s.state_uploaded = true;
  for (const auto& [out_index, dst] : s.bound_outputs) {
    if (out_index >= s.output_ids.size()) continue;
    const std::uint64_t bytes = s.output_info[out_index].num_bytes;
    if (!detail::dev_copy(dst, s.buffers[s.output_ids[out_index].value],
                          static_cast<std::int64_t>(bytes / sizeof(float)))) {
      if (error)
        *error = "cannot copy output " + std::to_string(out_index) + " ('" +
                 s.output_info[out_index].name + "') into its state buffer";
      return false;
    }
  }

  std::vector<std::vector<std::byte>> result(s.output_ids.size());
  for (std::size_t i = 0; i < s.output_ids.size(); ++i) {
    const std::uint64_t bytes = s.output_info[i].num_bytes;
    result[i].resize(bytes);
    if (!detail::dev_download(s.buffers[s.output_ids[i].value], result[i].data(),
                              bytes)) {
      if (error)
        *error = "cannot download output " + std::to_string(i) + " ('" +
                 s.output_info[i].name + "')";
      return false;
    }
  }
  if (!detail::dev_sync()) {
    if (error) *error = "device synchronization failed";
    return false;
  }

  *outputs = std::move(result);
  return true;
#endif
}

bool DeviceGraph::input_is_resident(std::size_t index) const noexcept {
  return index < impl_->resident_input.size() && impl_->resident_input[index];
}

bool DeviceGraph::pin_input(std::size_t index, std::string* error) {
  Impl& s = *impl_;
  if (index >= s.input_ids.size()) {
    if (error)
      *error = "pin_input: input index " + std::to_string(index) +
               " is out of range";
    return false;
  }
  if (input_is_resident(index)) {
    if (error)
      *error = "pin_input: input " + std::to_string(index) + " ('" +
               s.input_info[index].name +
               "') is resident (the graph writes its next value); it cannot "
               "be pinned";
    return false;
  }
  if (input_is_bound(index)) {
    if (error)
      *error = "pin_input: input " + std::to_string(index) + " ('" +
               s.input_info[index].name +
               "') is already bound to an external buffer";
    return false;
  }
  if (s.state_uploaded) {
    if (error)
      *error = "pin_input: pin input " + std::to_string(index) + " ('" +
               s.input_info[index].name +
               "') before the first run, while the device copy is still the "
               "caller's to define";
    return false;
  }
  s.pinned_input.resize(s.input_ids.size(), false);
  s.pinned_input[index] = true;
  return true;
}

bool DeviceGraph::input_is_pinned(std::size_t index) const noexcept {
  return index < impl_->pinned_input.size() && impl_->pinned_input[index];
}

bool DeviceGraph::run_resident(
    const std::byte* const* input_data, const std::size_t* input_sizes,
    const std::size_t* download, std::size_t num_download,
    std::vector<std::vector<std::byte>>* outputs, std::string* error) {
#ifndef SONICBOOM_USE_CUDA
  (void)input_data;
  (void)input_sizes;
  (void)download;
  (void)num_download;
  (void)outputs;
  if (error) *error = "SonicBoom was built without CUDA";
  return false;
#else
  Impl& s = *impl_;
  if (input_data == nullptr || input_sizes == nullptr || outputs == nullptr ||
      (num_download != 0 && download == nullptr)) {
    if (error) *error = "run_resident: null argument";
    return false;
  }
  if (s.input_info.size() != s.input_ids.size()) {
    if (error) *error = "run_resident: malformed compiled graph";
    return false;
  }
  s.refresh_arena();
  for (const DeviceWeightInfo& w : s.weight_info) {
    if (!w.bound) {
      if (error)
        *error = "weight '" + w.name +
                 "' is not bound; bind every weight from a weight store "
                 "before the first run";
      return false;
    }
  }
  if (!s.ensure_input_buffers(error)) return false;
  for (std::size_t j = 0; j < num_download; ++j) {
    if (download[j] >= s.output_ids.size()) {
      if (error)
        *error = "run_resident: output index " +
                 std::to_string(download[j]) + " is out of range";
      return false;
    }
  }
  for (std::size_t i = 0; i < s.input_ids.size(); ++i) {
    const std::uint64_t want = s.input_info[i].num_bytes;
    if (input_sizes[i] != want) {
      if (error)
        *error = "input " + std::to_string(i) + " ('" +
                 s.input_info[i].name + "') is " +
                 std::to_string(input_sizes[i]) + " bytes, expected " +
                 std::to_string(want);
      return false;
    }
    const bool held =
        i < s.resident_input.size() && s.resident_input[i] && s.state_uploaded;
    const bool pinned =
        i < s.pinned_input.size() && s.pinned_input[i] && s.state_uploaded;
    const bool bound = input_is_bound(i);
    if (!held && !pinned && !bound && input_data[i] == nullptr && want != 0) {
      if (error)
        *error = "input " + std::to_string(i) + " ('" +
                 s.input_info[i].name + "') is null and not resident";
      return false;
    }
  }

  StreamGuard guard(s.stream);
  for (std::size_t i = 0; i < s.input_ids.size(); ++i) {
    if (input_is_bound(i)) continue;  // the store's resident buffer
    if (i < s.resident_input.size() && s.resident_input[i] &&
        s.state_uploaded && input_data[i] == nullptr)
      continue;  // the previous step's update is already on the device
    // A caller that supplies a resident input's bytes overwrites the device
    // copy: its values are the truth, and uploading them is the only way the
    // device learns a mode change (a restored checkpoint, a rebuilt leaf).
    if (i < s.pinned_input.size() && s.pinned_input[i] && s.state_uploaded)
      continue;  // a frozen operand: its one upload already happened
    if (!detail::dev_upload(s.buffers[s.input_ids[i].value], input_data[i],
                            s.input_info[i].num_bytes)) {
      if (error) *error = "cannot upload input " + std::to_string(i);
      return false;
    }
  }

  if (!execute_nodes(s.graph, s.buffers, s.storage, s.ce_scratch,
                     s.lm_scratch, s.lm_row_loss_off, s.lm_logits_off,
                     s.gdn_scratch, s.capture_enabled,
                     s.mode == Mode::Inference,
                     s.precision == Precision::Tf32, &s.capture_failed,
                     &s.graph_exec, &s.captured_key, error))
    return false;

  if (!detail::dev_sync()) {
    if (error) *error = "device synchronization failed";
    return false;
  }
  s.state_uploaded = true;
  for (const auto& [out_index, dst] : s.bound_outputs) {
    if (out_index >= s.output_ids.size()) continue;
    const std::uint64_t bytes = s.output_info[out_index].num_bytes;
    if (!detail::dev_copy(dst, s.buffers[s.output_ids[out_index].value],
                          static_cast<std::int64_t>(bytes / sizeof(float)))) {
      if (error)
        *error = "cannot copy output " + std::to_string(out_index) + " ('" +
                 s.output_info[out_index].name + "') into its state buffer";
      return false;
    }
  }

  std::vector<std::vector<std::byte>> result(num_download);
  for (std::size_t j = 0; j < num_download; ++j) {
    const std::size_t i = download[j];
    const std::uint64_t bytes = s.output_info[i].num_bytes;
    result[j].resize(bytes);
    if (!detail::dev_download(s.buffers[s.output_ids[i].value], result[j].data(),
                              bytes)) {
      if (error)
        *error = "cannot download output " + std::to_string(i) + " ('" +
                 s.output_info[i].name + "')";
      return false;
    }
  }
  if (!detail::dev_sync()) {
    if (error) *error = "device synchronization failed";
    return false;
  }

  *outputs = std::move(result);
  return true;
#endif
}

} // namespace sonicboom::device
