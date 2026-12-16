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

#include "moss_dit_plan.h"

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
#include <unordered_set>
#include <utility>
#include <vector>

namespace sonicboom::moss {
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

std::vector<int64_t> normalize_skips(const std::vector<int64_t>& skip_layers,
                                     int64_t num_layers,
                                     std::expected<void, std::string>* err) {
  std::vector<int64_t> out;
  for (int64_t l : skip_layers) {
    if (l < 0 || l >= num_layers) {
      *err = std::unexpected("skip_layers entry " + std::to_string(l) +
                             " is outside [0, " + std::to_string(num_layers) +
                             ")");
      return {};
    }
    out.push_back(l);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  *err = {};
  return out;
}

struct LayerInputs {
  mlir::Value norm1, scale1, shift1, qn, kn, gate1;
  mlir::Value norm2, scale2, shift2, gate2;
};

mlir::Value emit_node(compiler::BoomBuilder& b, planner::OpKind op,
                      llvm::ArrayRef<mlir::Value> operands,
                      const std::string& name,
                      llvm::ArrayRef<int64_t> shape,
                      llvm::ArrayRef<sx::Attribute> attrs) {
  return b.node(op, operands, name, shape, attrs);
}

std::expected<planner::Graph, std::string> build_plan_impl(
    const DitPlanConfig& cfg, int64_t height, int64_t width, int64_t cond_len,
    int64_t uncond_len, const std::vector<int64_t>& skip_layers,
    const std::vector<int64_t>& cond_only_layers, bool cfg_batch,
    DitPlanStats* stats) {
  if (height <= 0 || width <= 0)
    return std::unexpected("MOSS plan: bad latent grid");
  if (cond_len <= 0) return std::unexpected("MOSS plan: empty text sequence");
  if (cfg_batch && uncond_len <= 0)
    return std::unexpected("MOSS plan: empty uncond text sequence");
  if (cfg.dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_heads <= 0 ||
      cfg.head_dim <= 0 || cfg.num_layers <= 0 || cfg.latent_channels <= 0)
    return std::unexpected("MOSS plan: invalid model geometry");
  if (cfg.dim % cfg.num_heads != 0 ||
      cfg.head_dim != cfg.dim / cfg.num_heads)
    return std::unexpected("MOSS plan: head geometry does not match dim");
  if (cfg.head_dim % 2 != 0 || cfg.head_dim % 8 != 0)
    return std::unexpected("MOSS plan: head_dim must be a multiple of 8");

  std::expected<void, std::string> skip_err;
  const std::vector<int64_t> skips =
      cfg_batch ? std::vector<int64_t>{}
                : normalize_skips(skip_layers, cfg.num_layers, &skip_err);
  if (!cfg_batch && !skip_err) return std::unexpected(skip_err.error());
  const std::vector<int64_t> cond_only =
      cfg_batch ? normalize_skips(cond_only_layers, cfg.num_layers, &skip_err)
                : std::vector<int64_t>{};
  if (cfg_batch && !skip_err) return std::unexpected(skip_err.error());
  std::unordered_set<int64_t> skip_set(skips.begin(), skips.end());
  std::unordered_set<int64_t> cond_only_set(cond_only.begin(), cond_only.end());

  const int64_t dim = cfg.dim, ffn = cfg.ffn_dim;
  const int64_t heads = cfg.num_heads, hd = cfg.head_dim;
  const int64_t channels = cfg.latent_channels;
  const int64_t hw = height * width;
  const int64_t cond_tokens = hw + cond_len;
  const int64_t uncond_tokens = cfg_batch ? hw + uncond_len : 0;
  const int64_t tokens = cfg_batch ? cond_tokens + uncond_tokens : cond_tokens;
  const int64_t head_rows = cfg_batch ? 2 * hw : hw;
  const double eps = cfg.eps;
  const double attn_scale = double(1.0f / std::sqrt(float(hd)));
  const int64_t half = hd / 2;

  mlir::MLIRContext context;
  context.getOrLoadDialect<compiler::boom::BoomDialect>();
  compiler::BoomBuilder b(&context, "moss_dit", 0);

  const std::vector<int64_t> vec_dim = {dim};
  const std::vector<int64_t> vec_hd = {hd};
  const std::vector<int64_t> vec_half = {half};
  const std::vector<int64_t> tok_dim = {tokens, dim};
  const std::vector<int64_t> tok_ffn2 = {tokens, 2 * ffn};
  const std::vector<int64_t> tok_ffn = {tokens, ffn};
  const std::vector<int64_t> cond_dim = {cond_tokens, dim};
  const std::vector<int64_t> cond_ffn2 = {cond_tokens, 2 * ffn};
  const std::vector<int64_t> cond_ffn = {cond_tokens, ffn};
  const std::vector<int64_t> head_dim = {head_rows, dim};
  const std::vector<int64_t> out_shape = {head_rows, channels};
  const std::vector<int64_t> tok_half = {tokens, half};
  const std::vector<int64_t> cond_half = {cond_tokens, half};

  mlir::Value x = b.input("x", tok_dim, sx::DType::Float32);
  mlir::Value rcos = b.input("rcos", tok_half, sx::DType::Float32);
  mlir::Value rsin = b.input("rsin", tok_half, sx::DType::Float32);
  // Cond-only blocks run on the cond slice of the combined stream, whose RoPE
  // rows are the ones of the cond table; bind aliases with the cond shape so
  // the rms_rope fusion pattern sees matching row counts.
  mlir::Value rcos_cond = rcos, rsin_cond = rsin;
  if (cfg_batch && !cond_only.empty()) {
    rcos_cond = b.input("rcos_cond", cond_half, sx::DType::Float32);
    rsin_cond = b.input("rsin_cond", cond_half, sx::DType::Float32);
  }

  std::vector<LayerInputs> li(static_cast<size_t>(cfg.num_layers));
  std::vector<bool> active(static_cast<size_t>(cfg.num_layers), false);
  for (int64_t l = 0; l < cfg.num_layers; ++l) {
    if (!cfg_batch && skip_set.count(l)) continue;
    active[static_cast<size_t>(l)] = true;
    const std::string p = "l" + std::to_string(l) + ".";
    LayerInputs& v = li[static_cast<size_t>(l)];
    v.norm1 = b.input(p + "norm1", vec_dim, sx::DType::Float32);
    v.scale1 = b.input(p + "scale1", vec_dim, sx::DType::Float32);
    v.shift1 = b.input(p + "shift1", vec_dim, sx::DType::Float32);
    v.qn = b.input(p + "qn", vec_hd, sx::DType::Float32);
    v.kn = b.input(p + "kn", vec_hd, sx::DType::Float32);
    v.gate1 = b.input(p + "gate1", vec_dim, sx::DType::Float32);
    v.norm2 = b.input(p + "norm2", vec_dim, sx::DType::Float32);
    v.scale2 = b.input(p + "scale2", vec_dim, sx::DType::Float32);
    v.shift2 = b.input(p + "shift2", vec_dim, sx::DType::Float32);
    v.gate2 = b.input(p + "gate2", vec_dim, sx::DType::Float32);
  }
  mlir::Value final_norm = b.input("final_norm", vec_dim, sx::DType::Float32);
  mlir::Value head_scale = b.input("head_scale", vec_dim, sx::DType::Float32);
  mlir::Value head_shift = b.input("head_shift", vec_dim, sx::DType::Float32);

  // Emit one video block over `rows` token rows. In the CFG plan, a shared
  // layer runs over the full [cond | uncond] stream and splits SDPA at
  // `cfg_split` (the cond token count); a cond-only block runs over the cond
  // slice with a standard SDPA.
  auto emit_layer = [&](mlir::Value x_in, int64_t rows, int64_t l,
                        const LayerInputs& v, bool cfg_shared,
                        int64_t cfg_split) -> mlir::Value {
    const std::string p = "l" + std::to_string(l) + ".";
    const std::vector<sx::Attribute> layer_a = {attr_i("layer", l)};
    const bool is_cond = rows == cond_tokens && cfg_batch;
    const std::vector<int64_t> l_dim = is_cond ? cond_dim : tok_dim;
    const std::vector<int64_t> l_ffn2 = is_cond ? cond_ffn2 : tok_ffn2;
    const std::vector<int64_t> l_ffn = is_cond ? cond_ffn : tok_ffn;
    const std::vector<int64_t> qkv_shape = {rows, dim};
    const mlir::Value lrcos = is_cond ? rcos_cond : rcos;
    const mlir::Value lrsin = is_cond ? rsin_cond : rsin;

    // Module 1: rms_norm_rows -> modulate; the two ops fuse into rms_modulate.
    mlir::Value n1 = emit_node(
        b, planner::OpKind::RmsNorm, {x_in, v.norm1}, p + "norm1.out", l_dim,
        {attr_i("layer", l), attr_f("eps", eps)});
    mlir::Value m1 = emit_node(b, planner::OpKind::Mul, {n1, v.scale1},
                               p + "scale1.out", l_dim, layer_a);
    mlir::Value y1 = emit_node(b, planner::OpKind::Add, {m1, v.shift1},
                               p + "shift1.out", l_dim, layer_a);

    // Q/K/V projections share one q8_1 quantization (QuantizeOncePass): the
    // matmuls deliberately carry no `batch` attribute.
    mlir::Value q = emit_node(
        b, planner::OpKind::QuantizedMatmul, {y1}, p + "q", qkv_shape,
        {attr_i("layer", l), attr_s("weight", "q")});
    mlir::Value k = emit_node(
        b, planner::OpKind::QuantizedMatmul, {y1}, p + "k", qkv_shape,
        {attr_i("layer", l), attr_s("weight", "k")});
    mlir::Value vv = emit_node(
        b, planner::OpKind::QuantizedMatmul, {y1}, p + "v", qkv_shape,
        {attr_i("layer", l), attr_s("weight", "v")});

    // Per-head norm + 4-axis RoPE table on Q and K; each pair fuses into
    // rms_rope.
    mlir::Value qn = emit_node(
        b, planner::OpKind::RmsNormHeads, {q, v.qn}, p + "qn.out", qkv_shape,
        {attr_i("layer", l), attr_f("eps", eps), attr_i("head_dim", hd)});
    mlir::Value qr = emit_node(
        b, planner::OpKind::Rope, {qn, lrcos, lrsin}, p + "qr.out", qkv_shape,
        {attr_i("layer", l), attr_s("rope_mode", "table"),
         attr_i("heads", heads), attr_i("head_dim", hd)});
    mlir::Value kn = emit_node(
        b, planner::OpKind::RmsNormHeads, {k, v.kn}, p + "kn.out", qkv_shape,
        {attr_i("layer", l), attr_f("eps", eps), attr_i("head_dim", hd)});
    mlir::Value kr = emit_node(
        b, planner::OpKind::Rope, {kn, lrcos, lrsin}, p + "kr.out", qkv_shape,
        {attr_i("layer", l), attr_s("rope_mode", "table"),
         attr_i("heads", heads), attr_i("head_dim", hd)});

    std::vector<sx::Attribute> sdpa_attrs = {
        attr_i("layer", l),
        attr_s("fused_region", planner::device_glue::kMossSdpa),
        attr_i("heads", heads), attr_i("head_dim", hd),
        attr_f("scale", attn_scale)};
    if (cfg_shared) sdpa_attrs.push_back(attr_i("cfg_split", cfg_split));
    mlir::Value attn = emit_node(b, planner::OpKind::FusedRegion, {qr, kr, vv},
                                 p + "attn.out", qkv_shape, sdpa_attrs);

    mlir::Value proj = emit_node(
        b, planner::OpKind::QuantizedMatmul, {attn}, p + "proj", qkv_shape,
        {attr_i("layer", l), attr_s("weight", "o"), attr_i("batch", rows)});

    // x_mid = x + proj * gate1; then norm2 -> modulate fuses the residual add,
    // the norm and the modulation into gated_add_rms_modulate.
    mlir::Value gmul = emit_node(b, planner::OpKind::Mul, {proj, v.gate1},
                                 p + "gate1.out", l_dim, layer_a);
    mlir::Value xmid = emit_node(b, planner::OpKind::Add, {x_in, gmul},
                                 p + "xmid", l_dim, layer_a);
    mlir::Value n2 = emit_node(
        b, planner::OpKind::RmsNorm, {xmid, v.norm2}, p + "norm2.out", l_dim,
        {attr_i("layer", l), attr_f("eps", eps)});
    mlir::Value m2 = emit_node(b, planner::OpKind::Mul, {n2, v.scale2},
                               p + "scale2.out", l_dim, layer_a);
    mlir::Value y2 = emit_node(b, planner::OpKind::Add, {m2, v.shift2},
                               p + "shift2.out", l_dim, layer_a);

    mlir::Value ug = emit_node(
        b, planner::OpKind::QuantizedMatmul, {y2}, p + "ffn_up_gate", l_ffn2,
        {attr_i("layer", l), attr_s("weight", "ffn_up_gate"),
         attr_i("batch", rows)});
    mlir::Value act = emit_node(
        b, planner::OpKind::FusedRegion, {ug}, p + "act", l_ffn,
        {attr_i("layer", l),
         attr_s("fused_region", planner::device_glue::kMossSituGlu),
         attr_i("ffn", ffn)});
    mlir::Value proj2 = emit_node(
        b, planner::OpKind::QuantizedMatmul, {act}, p + "proj2", l_dim,
        {attr_i("layer", l), attr_s("weight", "ffn_down"),
         attr_i("batch", rows)});
    return emit_node(b, planner::OpKind::FusedRegion, {xmid, proj2, v.gate2},
                     p + "xnext", l_dim,
                     {attr_i("layer", l),
                      attr_s("fused_region", planner::device_glue::kMossGatedAdd)});
  };

  mlir::Value xv = x;
  for (int64_t l = 0; l < cfg.num_layers; ++l) {
    if (!active[static_cast<size_t>(l)]) continue;
    const LayerInputs& v = li[static_cast<size_t>(l)];
    const std::string p = "l" + std::to_string(l) + ".";
    if (cfg_batch && cond_only_set.count(l)) {
      mlir::Value cond_rows = emit_node(
          b, planner::OpKind::FusedRegion, {xv}, p + "cond_rows", cond_dim,
          {attr_i("layer", l),
           attr_s("fused_region", planner::device_glue::kMossCopyRows)});
      mlir::Value next_cond =
          emit_layer(cond_rows, cond_tokens, l, v, false, 0);
      xv = emit_node(
          b, planner::OpKind::FusedRegion, {next_cond, xv}, p + "xnext",
          tok_dim,
          {attr_i("layer", l),
           attr_s("fused_region", planner::device_glue::kMossMergeRows),
           attr_i("cfg_split", cond_tokens)});
    } else {
      xv = emit_layer(xv, tokens, l, v, cfg_batch, cond_tokens);
    }
  }

  // Final head: norm (the video rows) -> modulate (fuses into rms_modulate) ->
  // final projection -> [head_rows, channels]. The CFG plan first gathers the
  // two video row ranges out of the batched token stream.
  mlir::Value head_in = xv;
  if (cfg_batch) {
    head_in = emit_node(
        b, planner::OpKind::FusedRegion, {xv}, "cfg_gather", head_dim,
        {attr_s("fused_region", planner::device_glue::kMossGatherRows),
         attr_i("cfg_split", cond_tokens)});
  }
  mlir::Value fn = emit_node(
      b, planner::OpKind::RmsNorm, {head_in, final_norm}, "final_norm.out",
      head_dim, {attr_f("eps", eps)});
  mlir::Value fm = emit_node(b, planner::OpKind::Mul, {fn, head_scale},
                             "head_scale.out", head_dim, {});
  mlir::Value fy = emit_node(b, planner::OpKind::Add, {fm, head_shift},
                             "head_shift.out", head_dim, {});
  mlir::Value out = emit_node(
      b, planner::OpKind::QuantizedMatmul, {fy}, "final_out", out_shape,
      {attr_s("weight", "final_linear"), attr_i("batch", head_rows)});
  b.set_output(out);

  mlir::OwningOpRef<mlir::ModuleOp> module = b.finish();
  if (!module)
    return std::unexpected("MOSS plan: Boom IR emission failed verification");

  // The DiT graph is a closed numeric graph with every node feeding the one
  // output: it has no consumer declaration to resolve, no prompt/token/cache
  // stage facts, and no dead nodes for the demand analysis to prune. Skipping
  // those two dataflow solves keeps the first-forward plan build cheap.
  if (!compiler::runBoomPasses(*module, planner::IrPassPhase::Forward,
                               /*skip_kv_append_fusion=*/false,
                               /*fuse_silu_mul=*/false,
                               /*rows_mmq=*/false,
                               /*fuse_device_glue=*/true))
    return std::unexpected("MOSS plan: Forward passes failed");
  if (!compiler::finishConsumer(*module))
    return std::unexpected("MOSS plan: finishConsumer failed");

  auto graph = compiler::boomToGraph(*module, 0);
  if (!graph) return std::unexpected("MOSS plan: Boom IR -> graph failed");

  DitPlanStats st;
  st.tokens = tokens;
  st.hw = hw;
  st.text_len = cond_len;
  st.text_len2 = uncond_len;
  st.cond_only_layers = int64_t(cond_only.size());
  st.layers = cfg.num_layers;
  st.skipped_layers = int64_t(skips.size());
  st.ir_nodes = int64_t(graph->nodes.size());
  std::map<int64_t, uint64_t> class_bytes;
  for (const planner::GraphNodeDesc& n : graph->nodes) {
    const std::string op = planner::op_kind_name(n.op);
    if (op == "rms_norm") ++st.rms_norm;
    else if (op == "rms_norm_heads") ++st.rms_norm_heads;
    else if (op == "rope") ++st.rope;
    else if (op == "mul") ++st.mul;
    else if (op == "add") ++st.add;
    else if (op == "quantize") ++st.quantize_nodes;
    else if (op == "quantized_matmul_q8") ++st.quantized_matmul_q8;
    else if (op == "quantized_matmul") ++st.quantized_matmul;

    if (n.op == planner::OpKind::FusedRegion) {
      ++st.fused_regions;
      const std::string region = attr_string(n, "fused_region");
      if (region == planner::device_glue::kRmsModulate) ++st.rms_modulate;
      else if (region == planner::device_glue::kGatedAddRmsModulate)
        ++st.gated_add_rms_modulate;
      else if (region == planner::device_glue::kRmsRope) ++st.rms_rope;
      else if (region == planner::device_glue::kMossSdpa) ++st.moss_sdpa;
      else if (region == planner::device_glue::kMossSituGlu) ++st.situ_glu;
      else if (region == planner::device_glue::kMossGatedAdd) ++st.gated_add;
    }
    int64_t inplace = 0;
    if (attr_integer(n, "inplace", &inplace) && inplace != 0) ++st.inplace_nodes;

    for (size_t r = 0; r < n.outputs.size(); ++r) {
      const planner::TensorDesc* td = graph->find_tensor(n.outputs[r]);
      if (!td) continue;
      // Each node result contributes its bytes once to the total activation
      // traffic; the class map keeps the largest member of each reuse class.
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
        // No BufferReuse mark: a unique class per result.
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

}  // namespace

std::expected<planner::Graph, std::string> build_moss_dit_plan(
    const DitPlanConfig& cfg, int64_t height, int64_t width, int64_t text_len,
    const std::vector<int64_t>& skip_layers, DitPlanStats* stats) {
  return build_plan_impl(cfg, height, width, text_len, 0, skip_layers, {}, false,
                         stats);
}

std::expected<planner::Graph, std::string> build_moss_dit_cfg_plan(
    const DitPlanConfig& cfg, int64_t height, int64_t width, int64_t cond_len,
    int64_t uncond_len, const std::vector<int64_t>& cond_only_layers,
    DitPlanStats* stats) {
  return build_plan_impl(cfg, height, width, cond_len, uncond_len, {},
                         cond_only_layers, true, stats);
}

}  // namespace sonicboom::moss
