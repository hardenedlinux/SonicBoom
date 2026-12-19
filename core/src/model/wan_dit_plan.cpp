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

#include "wan_dit_plan.h"

#include <sonicboom/compiler/BoomBuilder.h>
#include <sonicboom/compiler/BoomConversion.h>
#include <sonicboom/compiler/BoomPasses.h>

#include "mlir/IR/MLIRContext.h"

#include <sonicboom/planner/device_glue.h>
#include <sonicboom/planner/ir_passes.h>
#include <sonicboom/planner/op_kind.h>
#include <sonicboom/sx/ir.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace sonicboom::wan {
namespace {

sx::Attribute attr_i(const char* name, int64_t v) {
  return sx::Attribute{name, v};
}
sx::Attribute attr_f(const char* name, double v) {
  return sx::Attribute{name, v};
}
sx::Attribute attr_s(const char* name, std::string v) {
  return sx::Attribute{name, std::move(v)};
}

const sx::Attribute* find_attr(const planner::GraphNodeDesc& n,
                               std::string_view name) {
  for (const sx::Attribute& a : n.attributes)
    if (a.name == name) return &a;
  return nullptr;
}

bool attr_integer(const planner::GraphNodeDesc& n, std::string_view name,
                  int64_t* out) {
  const sx::Attribute* a = find_attr(n, name);
  if (!a) return false;
  if (const auto* v = std::get_if<int64_t>(&a->value)) {
    *out = *v;
    return true;
  }
  return false;
}

std::string attr_string(const planner::GraphNodeDesc& n, std::string_view name) {
  const sx::Attribute* a = find_attr(n, name);
  if (!a) return {};
  if (const auto* v = std::get_if<std::string>(&a->value)) return *v;
  return {};
}

struct LayerInputs {
  mlir::Value qn, kn, ca_qn, ca_kn, norm3_w, norm3_b;
  mlir::Value shift1, scale1, gate1, shift2, scale2, gate2;
};

mlir::Value emit_node(compiler::BoomBuilder& b, planner::OpKind op,
                      llvm::ArrayRef<mlir::Value> operands,
                      const std::string& name,
                      llvm::ArrayRef<int64_t> shape,
                      llvm::ArrayRef<sx::Attribute> attrs) {
  return b.node(op, operands, name, shape, attrs);
}

}  // namespace

std::expected<planner::Graph, std::string> build_wan_dit_plan(
    const WanPlanConfig& cfg, int64_t f_lat, int64_t h_lat, int64_t w_lat,
    int64_t text_len, int64_t groups, int64_t group_split,
    WanPlanStats* stats, int64_t batch) {
  if (f_lat <= 0 || h_lat <= 0 || w_lat <= 0)
    return std::unexpected("Wan plan: bad latent geometry");
  if (cfg.patch_t <= 0 || cfg.patch_h <= 0 || cfg.patch_w <= 0)
    return std::unexpected("Wan plan: bad patch size");
  if (h_lat % cfg.patch_h != 0 || w_lat % cfg.patch_w != 0)
    return std::unexpected("Wan plan: latent grid does not divide by the patch");
  if (text_len <= 0) return std::unexpected("Wan plan: empty text sequence");
  if (cfg.dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_heads <= 0 ||
      cfg.num_layers <= 0 || cfg.out_dim <= 0)
    return std::unexpected("Wan plan: invalid model geometry");
  if (cfg.dim % cfg.num_heads != 0)
    return std::unexpected("Wan plan: dim does not divide by num_heads");
  const int64_t dim = cfg.dim, ffn = cfg.ffn_dim;
  const int64_t heads = cfg.num_heads, hd = dim / heads;
  if (hd < 6 || hd % 2 != 0)
    return std::unexpected("Wan plan: head_dim must be even and at least 6");
  if (groups < 1 || groups > 2)
    return std::unexpected("Wan plan: groups must be 1 or 2");
  if (batch < 1 || batch > 2)
    return std::unexpected("Wan plan: batch must be 1 or 2");
  const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
  const int64_t tokens = f_lat * hp * wp;
  const int64_t rows = tokens * batch;
  if (group_split < 0 || group_split > tokens)
    return std::unexpected("Wan plan: group_split out of range");
  if (groups == 1 && group_split != tokens)
    return std::unexpected("Wan plan: single group must split at tokens");

  const int64_t half = hd / 2;
  const int64_t head_out =
      cfg.out_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
  const double eps = cfg.eps;
  const double attn_scale = double(1.0f / std::sqrt(float(hd)));

  mlir::MLIRContext context;
  context.getOrLoadDialect<compiler::boom::BoomDialect>();
  compiler::BoomBuilder b(&context, "wan_dit", 0);

  const std::vector<int64_t> vec_dim = {dim};
  const std::vector<int64_t> mod_dim = {groups, dim};
  const std::vector<int64_t> tok_dim = {rows, dim};
  const std::vector<int64_t> tok_ffn = {rows, ffn};
  const std::vector<int64_t> ctx_dim = {text_len * batch, dim};
  const std::vector<int64_t> tok_half = {rows, half};
  const std::vector<int64_t> out_shape = {rows, head_out};

  mlir::Value x = b.input("x", tok_dim, sx::DType::Float32);
  mlir::Value context_in = b.input("context", ctx_dim, sx::DType::Float32);
  mlir::Value rcos = b.input("rcos", tok_half, sx::DType::Float32);
  mlir::Value rsin = b.input("rsin", tok_half, sx::DType::Float32);

  std::vector<LayerInputs> li(static_cast<size_t>(cfg.num_layers));
  for (int64_t l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "l" + std::to_string(l) + ".";
    LayerInputs& v = li[static_cast<size_t>(l)];
    v.qn = b.input(p + "qn", vec_dim, sx::DType::Float32);
    v.kn = b.input(p + "kn", vec_dim, sx::DType::Float32);
    v.ca_qn = b.input(p + "ca_qn", vec_dim, sx::DType::Float32);
    v.ca_kn = b.input(p + "ca_kn", vec_dim, sx::DType::Float32);
    v.norm3_w = b.input(p + "norm3_w", vec_dim, sx::DType::Float32);
    v.norm3_b = b.input(p + "norm3_b", vec_dim, sx::DType::Float32);
    v.shift1 = b.input(p + "shift1", mod_dim, sx::DType::Float32);
    v.scale1 = b.input(p + "scale1", mod_dim, sx::DType::Float32);
    v.gate1 = b.input(p + "gate1", mod_dim, sx::DType::Float32);
    v.shift2 = b.input(p + "shift2", mod_dim, sx::DType::Float32);
    v.scale2 = b.input(p + "scale2", mod_dim, sx::DType::Float32);
    v.gate2 = b.input(p + "gate2", mod_dim, sx::DType::Float32);
  }
  mlir::Value head_shift = b.input("head_shift", mod_dim, sx::DType::Float32);
  mlir::Value head_scale = b.input("head_scale", mod_dim, sx::DType::Float32);

  auto emit_layer = [&](mlir::Value x_in, int64_t l,
                        const LayerInputs& v) -> mlir::Value {
    const std::string p = "l" + std::to_string(l) + ".";
    const std::vector<sx::Attribute> layer_a = {attr_i("layer", l)};

    // --- self-attention ---------------------------------------------------
    mlir::Value ln1 = emit_node(
        b, planner::OpKind::FusedRegion, {x_in, v.shift1, v.scale1},
        p + "ln1.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanLnModulate),
         attr_f("eps", eps), attr_i("groups", groups),
         attr_i("group_split", group_split)});
    // Q/K/V share one q8_1 quantization (QuantizeOncePass): no `batch` attr.
    mlir::Value q = emit_node(
        b, planner::OpKind::QuantizedMatmul, {ln1}, p + "q", tok_dim,
        {attr_i("layer", l), attr_s("weight", "q")});
    mlir::Value k = emit_node(
        b, planner::OpKind::QuantizedMatmul, {ln1}, p + "k", tok_dim,
        {attr_i("layer", l), attr_s("weight", "k")});
    mlir::Value vv = emit_node(
        b, planner::OpKind::QuantizedMatmul, {ln1}, p + "v", tok_dim,
        {attr_i("layer", l), attr_s("weight", "v")});
    mlir::Value qr = emit_node(
        b, planner::OpKind::FusedRegion, {q, v.qn, rcos, rsin},
        p + "qr.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanRmsRope),
         attr_f("eps", eps), attr_i("heads", heads), attr_i("head_dim", hd)});
    mlir::Value kr = emit_node(
        b, planner::OpKind::FusedRegion, {k, v.kn, rcos, rsin},
        p + "kr.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanRmsRope),
         attr_f("eps", eps), attr_i("heads", heads), attr_i("head_dim", hd)});
    mlir::Value attn = emit_node(
        b, planner::OpKind::FusedRegion, {qr, kr, vv}, p + "attn.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanSdpa),
         attr_i("heads", heads), attr_i("head_dim", hd),
         attr_f("scale", attn_scale), attr_i("kv_rows", tokens)});
    mlir::Value proj = emit_node(
        b, planner::OpKind::QuantizedMatmul, {attn}, p + "sa_o", tok_dim,
        {attr_i("layer", l), attr_s("weight", "o"), attr_i("batch", rows)});
    mlir::Value xmid = emit_node(
        b, planner::OpKind::FusedRegion, {x_in, proj, v.gate1}, p + "xmid",
        tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanGatedAdd),
         attr_i("groups", groups), attr_i("group_split", group_split)});

    // --- cross-attention --------------------------------------------------
    mlir::Value cn = emit_node(
        b, planner::OpKind::FusedRegion, {xmid, v.norm3_w, v.norm3_b},
        p + "norm3.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanLnAffine),
         attr_f("eps", eps)});
    mlir::Value caq = emit_node(
        b, planner::OpKind::QuantizedMatmul, {cn}, p + "ca_q", tok_dim,
        {attr_i("layer", l), attr_s("weight", "ca_q"),
         attr_i("batch", rows)});
    mlir::Value caqr = emit_node(
        b, planner::OpKind::FusedRegion, {caq, v.ca_qn}, p + "ca_qr.out",
        tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanRmsNorm),
         attr_f("eps", eps)});
    // Cross-attention K/V project the text context; the two share the
    // context's q8_1 quantization and are step-invariant (LICM-cached by the
    // executor across denoising steps).
    mlir::Value cak = emit_node(
        b, planner::OpKind::QuantizedMatmul, {context_in}, p + "ca_k", ctx_dim,
        {attr_i("layer", l), attr_s("weight", "ca_k")});
    mlir::Value cakr = emit_node(
        b, planner::OpKind::FusedRegion, {cak, v.ca_kn}, p + "ca_kr.out",
        ctx_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanRmsNorm),
         attr_f("eps", eps)});
    mlir::Value cav = emit_node(
        b, planner::OpKind::QuantizedMatmul, {context_in}, p + "ca_v", ctx_dim,
        {attr_i("layer", l), attr_s("weight", "ca_v")});
    mlir::Value cattn = emit_node(
        b, planner::OpKind::FusedRegion, {caqr, cakr, cav}, p + "ca_attn.out",
        tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanSdpa),
         attr_i("heads", heads), attr_i("head_dim", hd),
         attr_f("scale", attn_scale), attr_i("kv_rows", text_len)});
    mlir::Value caproj = emit_node(
        b, planner::OpKind::QuantizedMatmul, {cattn}, p + "ca_o", tok_dim,
        {attr_i("layer", l), attr_s("weight", "ca_o"),
         attr_i("batch", rows)});
    mlir::Value xca = emit_node(
        b, planner::OpKind::FusedRegion, {xmid, caproj}, p + "xca", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanAdd)});

    // --- ffn: non-affine LN -> modulate -> GELU-tanh MLP -> gate -----------
    mlir::Value ln2 = emit_node(
        b, planner::OpKind::FusedRegion, {xca, v.shift2, v.scale2},
        p + "ln2.out", tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanLnModulate),
         attr_f("eps", eps), attr_i("groups", groups),
         attr_i("group_split", group_split)});
    mlir::Value up = emit_node(
        b, planner::OpKind::QuantizedMatmul, {ln2}, p + "ffn0.out", tok_ffn,
        {attr_i("layer", l), attr_s("weight", "ffn0"),
         attr_i("batch", rows)});
    mlir::Value act = emit_node(
        b, planner::OpKind::FusedRegion, {up}, p + "act", tok_ffn,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanGelu)});
    mlir::Value down = emit_node(
        b, planner::OpKind::QuantizedMatmul, {act}, p + "ffn2.out", tok_dim,
        {attr_i("layer", l), attr_s("weight", "ffn2"),
         attr_i("batch", rows)});
    return emit_node(
        b, planner::OpKind::FusedRegion, {xca, down, v.gate2}, p + "xout",
        tok_dim,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kWanGatedAdd),
         attr_i("groups", groups), attr_i("group_split", group_split)});
  };

  mlir::Value xv = x;
  for (int64_t l = 0; l < cfg.num_layers; ++l)
    xv = emit_layer(xv, l, li[static_cast<size_t>(l)]);

  // Final head: non-affine LN * (1 + scale) + shift -> linear.
  mlir::Value hm = emit_node(
      b, planner::OpKind::FusedRegion, {xv, head_shift, head_scale},
      "head_norm.out", tok_dim,
      {attr_s("fused_region", planner::device_glue::kWanLnModulate),
       attr_f("eps", eps), attr_i("groups", groups),
       attr_i("group_split", group_split)});
  mlir::Value out = emit_node(
      b, planner::OpKind::QuantizedMatmul, {hm}, "head.out", out_shape,
      {attr_s("weight", "head"), attr_i("batch", rows)});
  b.set_output(out);

  mlir::OwningOpRef<mlir::ModuleOp> module = b.finish();
  if (!module)
    return std::unexpected("Wan plan: Boom IR emission failed verification");
  if (!compiler::runBoomPasses(*module, planner::IrPassPhase::Forward,
                               /*skip_kv_append_fusion=*/false,
                               /*fuse_silu_mul=*/false,
                               /*rows_mmq=*/false,
                               /*fuse_device_glue=*/true))
    return std::unexpected("Wan plan: Forward passes failed");
  if (!compiler::finishConsumer(*module))
    return std::unexpected("Wan plan: finishConsumer failed");

  auto graph = compiler::boomToGraph(*module, 0);
  if (!graph) return std::unexpected("Wan plan: Boom IR -> graph failed");

  WanPlanStats st;
  st.tokens = rows;
  st.latent_h = h_lat;
  st.latent_w = w_lat;
  st.text_len = text_len;
  st.groups = groups;
  st.group_split = group_split;
  st.layers = cfg.num_layers;
  st.ir_nodes = int64_t(graph->nodes.size());
  std::map<int64_t, uint64_t> class_bytes;
  for (const planner::GraphNodeDesc& n : graph->nodes) {
    const std::string op = planner::op_kind_name(n.op);
    if (op == "quantize") ++st.quantize_nodes;
    else if (op == "quantized_matmul_q8") ++st.quantized_matmul_q8;
    else if (op == "quantized_matmul") ++st.quantized_matmul;
    if (n.op == planner::OpKind::FusedRegion) {
      ++st.fused_regions;
      const std::string region = attr_string(n, "fused_region");
      if (region == planner::device_glue::kWanLnModulate) ++st.ln_modulate;
      else if (region == planner::device_glue::kWanLnAffine) ++st.ln_affine;
      else if (region == planner::device_glue::kWanRmsNorm) ++st.rms_norm;
      else if (region == planner::device_glue::kWanRmsRope) ++st.rms_rope;
      else if (region == planner::device_glue::kWanSdpa) {
        ++st.sdpa;
        int64_t kv = 0;
        if (attr_integer(n, "kv_rows", &kv) && kv != tokens)
          ++st.sdpa_cross;
      } else if (region == planner::device_glue::kWanGatedAdd)
        ++st.gated_add;
      else if (region == planner::device_glue::kWanAdd) ++st.add;
      else if (region == planner::device_glue::kWanGelu) ++st.gelu;
    }
    for (size_t r = 0; r < n.outputs.size(); ++r) {
      const planner::TensorDesc* td = graph->find_tensor(n.outputs[r]);
      if (!td) continue;
      st.activation_bytes += td->size_bytes;
      const std::string attr_name =
          r == 0 ? std::string("buf") : ("buf_" + std::to_string(r));
      int64_t cls = -1;
      if (attr_integer(n, attr_name.c_str(), &cls) && cls >= 0) {
        auto it = class_bytes.find(cls);
        if (it == class_bytes.end())
          class_bytes.emplace(cls, td->size_bytes);
        else
          it->second = std::max(it->second, td->size_bytes);
      } else {
        const int64_t unique =
            int64_t(1'000'000'000 + int64_t(n.id.value) * 16 + int64_t(r));
        class_bytes[unique] = td->size_bytes;
      }
    }
  }
  st.buffer_classes = int64_t(class_bytes.size());
  for (const auto& [cls, bytes] : class_bytes) {
    (void)cls;
    st.buffer_class_bytes += bytes;
  }
  if (stats != nullptr) *stats = st;
  return std::move(*graph);
}

}  // namespace sonicboom::wan
