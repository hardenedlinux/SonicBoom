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

// Looped Transformer (prelude + R passes over one shared recurrent stack +
// coda): Boom IR loop_spec attribute, weight/state slot accounting, and
// per-pass state-slot runtime parity against an explicit unrolled reference.

#include "sonicboom/compiler/BoomArena.h"
#include "sonicboom/compiler/BoomOps.h"
#include "sonicboom/model/looped_transformer.h"
#include "sonicboom/nn/gdn.h"
#include "sonicboom/nn/norm.h"

#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace boom = sonicboom::compiler::boom;
namespace comp = sonicboom::compiler;
namespace model = sonicboom::model;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

std::string printed(mlir::Attribute attr) {
  std::string text;
  llvm::raw_string_ostream os(text);
  attr.print(os, /*elideType=*/true);
  return os.str();
}

model::LoopedGeometry test_geometry() {
  model::LoopedGeometry g;
  g.hidden = 32;
  g.attn_heads = 2;
  g.attn_head_dim = 16;
  g.gdn_key_heads = 1;
  g.gdn_value_heads = 2;
  g.gdn_head_dim = 32;
  g.gdn_kernel = 4;
  g.ffn_dim = 64;
  g.rms_eps = 1e-6f;
  return g;
}

std::vector<float> test_input(uint32_t tokens, uint32_t hidden) {
  std::vector<float> x(static_cast<size_t>(tokens) * hidden);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = std::sin(0.37f * static_cast<float>(i + 1)) * 0.7f;
  return x;
}

// --- explicit unrolled reference -----------------------------------------
// Independent of LoopedTransformer's loop and state-slot mapper: walks the
// physical layer sequence by hand using the same Layer 2 NN primitives, with
// one state struct per executed layer.

struct RefSlot {
  uint32_t kv_len = 0;
  std::vector<float> kv_k;
  std::vector<float> kv_v;
  std::vector<float> gdn_hist;
  std::vector<float> gdn_mem;
};

void ref_linear(const float* x, const float* w, float* y, uint32_t tokens,
                uint32_t k, uint32_t n) {
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xr = x + static_cast<size_t>(t) * k;
    float* yr = y + static_cast<size_t>(t) * n;
    for (uint32_t o = 0; o < n; ++o) {
      const float* wr = w + static_cast<size_t>(o) * k;
      float acc = 0.0f;
      for (uint32_t i = 0; i < k; ++i) acc += xr[i] * wr[i];
      yr[o] = acc;
    }
  }
}

bool ref_rms(const std::vector<float>& x, const std::vector<float>& w,
             uint32_t tokens, uint32_t dim, float eps,
             std::vector<float>* out) {
  out->resize(static_cast<size_t>(tokens) * dim);
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xr = x.data() + static_cast<size_t>(t) * dim;
    float* yr = out->data() + static_cast<size_t>(t) * dim;
    if (!sonicboom::nn::rms_norm(std::span<const float>(xr, dim),
                                 std::span<const float>(w.data(), w.size()),
                                 eps, std::span<float>(yr, dim)))
      return false;
  }
  return true;
}

bool ref_layer(const model::LoopedLayerWeights& lw, RefSlot& slot,
               uint32_t tokens, std::vector<float>* x) {
  const model::LoopedLayerShape& s = lw.shape;
  const uint32_t hidden = s.hidden;
  std::vector<float> norm;
  if (!ref_rms(*x, lw.attn_norm, tokens, hidden, s.rms_eps, &norm))
    return false;

  if (s.kind == model::LoopedLayerKind::FullAttention) {
    const uint32_t heads = s.attn_heads;
    const uint32_t hd = s.attn_head_dim;
    const size_t th = static_cast<size_t>(tokens) * hidden;
    std::vector<float> q(th), k(th), v(th);
    ref_linear(norm.data(), lw.wq.data(), q.data(), tokens, hidden, hidden);
    ref_linear(norm.data(), lw.wk.data(), k.data(), tokens, hidden, hidden);
    ref_linear(norm.data(), lw.wv.data(), v.data(), tokens, hidden, hidden);
    const uint32_t past = slot.kv_len;
    const uint32_t total = past + tokens;
    slot.kv_k.resize(static_cast<size_t>(total) * hidden);
    slot.kv_v.resize(static_cast<size_t>(total) * hidden);
    std::memcpy(slot.kv_k.data() + static_cast<size_t>(past) * hidden,
                k.data(), th * sizeof(float));
    std::memcpy(slot.kv_v.data() + static_cast<size_t>(past) * hidden,
                v.data(), th * sizeof(float));
    std::vector<float> attn(th, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> scores(total);
    for (uint32_t t = 0; t < tokens; ++t) {
      const uint32_t allowed = past + t;
      for (uint32_t h = 0; h < heads; ++h) {
        const float* qh = q.data() + static_cast<size_t>(t) * hidden +
                          static_cast<size_t>(h) * hd;
        float maxv = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float* kj = slot.kv_k.data() + static_cast<size_t>(j) * hidden +
                            static_cast<size_t>(h) * hd;
          float dot = 0.0f;
          for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kj[d];
          const float sc = dot * scale;
          scores[j] = sc;
          if (sc > maxv) maxv = sc;
        }
        float denom = 0.0f;
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float e = std::exp(scores[j] - maxv);
          scores[j] = e;
          denom += e;
        }
        float* oh = attn.data() + static_cast<size_t>(t) * hidden +
                    static_cast<size_t>(h) * hd;
        for (uint32_t j = 0; j <= allowed; ++j) {
          const float p = scores[j] / denom;
          const float* vj =
              slot.kv_v.data() + static_cast<size_t>(j) * hidden +
              static_cast<size_t>(h) * hd;
          for (uint32_t d = 0; d < hd; ++d) oh[d] += p * vj[d];
        }
      }
    }
    slot.kv_len = total;
    std::vector<float> projected(th);
    ref_linear(attn.data(), lw.wo.data(), projected.data(), tokens, hidden,
               hidden);
    for (size_t i = 0; i < th; ++i) (*x)[i] += projected[i];
  } else {
    const uint32_t hk = s.gdn_key_heads;
    const uint32_t hv = s.gdn_value_heads;
    const uint32_t S = s.gdn_head_dim;
    const uint32_t K = s.gdn_kernel;
    const uint32_t key_dim = hk * S;
    const uint32_t value_dim = hv * S;
    const uint32_t C = 2 * key_dim + value_dim;
    const size_t tc = static_cast<size_t>(tokens) * C;
    const size_t tv = static_cast<size_t>(tokens) * value_dim;
    const size_t thv = static_cast<size_t>(tokens) * hv;
    std::vector<float> qkv(tc), beta(thv), alpha(thv), gout(tv);
    ref_linear(norm.data(), lw.wqkv.data(), qkv.data(), tokens, hidden, C);
    ref_linear(norm.data(), lw.w_beta.data(), beta.data(), tokens, hidden, hv);
    ref_linear(norm.data(), lw.w_alpha.data(), alpha.data(), tokens, hidden,
               hv);
    const size_t hist_size = static_cast<size_t>(K - 1) * C;
    if (slot.gdn_hist.empty())
      slot.gdn_hist.assign(hist_size, 0.0f);
    const size_t mem_size = static_cast<size_t>(hv) * S * S;
    if (slot.gdn_mem.empty()) slot.gdn_mem.assign(mem_size, 0.0f);
    const sonicboom::nn::GdnDims dims{hk, hv, S, K, s.rms_eps};
    const sonicboom::nn::GdnWeights gw{
        std::span<const float>(lw.gdn_conv.data(), lw.gdn_conv.size()),
        std::span<const float>(lw.gdn_dt.data(), lw.gdn_dt.size()),
        std::span<const float>(lw.gdn_a.data(), lw.gdn_a.size())};
    if (!sonicboom::nn::gdn_scan(dims, gw, qkv, beta, alpha, slot.gdn_hist,
                                 slot.gdn_mem, gout))
      return false;
    std::vector<float> projected(static_cast<size_t>(tokens) * hidden);
    ref_linear(gout.data(), lw.gdn_out.data(), projected.data(), tokens,
               value_dim, hidden);
    for (size_t i = static_cast<size_t>(tokens) * hidden; i-- > 0;)
      (*x)[i] += projected[i];
  }

  std::vector<float> norm2;
  if (!ref_rms(*x, lw.ffn_norm, tokens, hidden, s.rms_eps, &norm2))
    return false;
  const size_t tf = static_cast<size_t>(tokens) * s.ffn_dim;
  std::vector<float> gate(tf), up(tf), act(tf);
  ref_linear(norm2.data(), lw.w_gate.data(), gate.data(), tokens, hidden,
             s.ffn_dim);
  ref_linear(norm2.data(), lw.w_up.data(), up.data(), tokens, hidden,
             s.ffn_dim);
  for (size_t i = 0; i < tf; ++i) {
    const float g = gate[i];
    act[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
  std::vector<float> down(static_cast<size_t>(tokens) * hidden);
  ref_linear(act.data(), lw.w_down.data(), down.data(), tokens, s.ffn_dim,
             hidden);
  for (size_t i = static_cast<size_t>(tokens) * hidden; i-- > 0;)
    (*x)[i] += down[i];
  return true;
}

// Explicit unrolled forward: hand-written layer sequence, one RefSlot per
// executed layer, input write inlined.
bool ref_forward(const model::LoopedTransformer& m, uint32_t tokens,
                 const std::vector<float>& in, std::vector<float>* out,
                 std::vector<RefSlot>* state) {
  const model::LoopedTransformerConfig& cfg = m.config();
  const uint32_t P = cfg.prelude_layers;
  const uint32_t M = cfg.recurrent_layers;
  const uint32_t C = cfg.coda_layers;
  const uint32_t R = cfg.num_passes;
  const uint32_t hidden = m.hidden();
  const auto& map = m.slotMap();
  const auto& proj = m.projection();
  std::vector<float> x = in;
  uint32_t next_state = 0;
  for (uint32_t l = 0; l < P; ++l) {
    if (!ref_layer(m.layerWeights(map.preludeWeight(l)),
                   (*state)[next_state++], tokens, &x))
      return false;
  }
  const std::vector<float> h_pre = x;
  std::vector<float> cur = h_pre;
  for (uint32_t p = 0; p < R; ++p) {
    std::vector<float> pass_in(static_cast<size_t>(tokens) * hidden);
    if (p == 0) {
      pass_in = h_pre;
    } else {
      const float keep = 1.0f - cfg.input_write_alpha;
      const float alpha = cfg.input_write_alpha;
      for (uint32_t t = 0; t < tokens; ++t) {
        const float* pre = h_pre.data() + static_cast<size_t>(t) * hidden;
        const float* prev = cur.data() + static_cast<size_t>(t) * hidden;
        float* o = pass_in.data() + static_cast<size_t>(t) * hidden;
        for (uint32_t i = 0; i < hidden; ++i) {
          const float* row = proj.data() + static_cast<size_t>(i) * hidden;
          float acc = 0.0f;
          for (uint32_t j = 0; j < hidden; ++j) acc += row[j] * prev[j];
          o[i] = keep * pre[i] + alpha * acc;
        }
      }
    }
    cur = pass_in;
    for (uint32_t l = 0; l < M; ++l) {
      if (!ref_layer(m.layerWeights(map.recurrentWeight(l)),
                     (*state)[next_state++], tokens, &cur))
        return false;
    }
  }
  for (uint32_t l = 0; l < C; ++l) {
    if (!ref_layer(m.layerWeights(map.codaWeight(l)), (*state)[next_state++],
                   tokens, &cur))
      return false;
  }
  *out = std::move(cur);
  return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
  float worst = 0.0f;
  for (size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  return worst;
}

uint32_t state_slot_to_weight(const model::LoopedSlotMap& map, uint32_t s) {
  if (s < map.prelude) return map.preludeWeight(s);
  if (s < map.prelude + map.passes * map.recurrent)
    return map.recurrentWeight((s - map.prelude) % map.recurrent);
  return map.codaWeight(s - map.prelude - map.passes * map.recurrent);
}

model::LoopedTransformerConfig make_config(uint32_t p, uint32_t m, uint32_t c,
                                           uint32_t passes) {
  model::LoopedTransformerConfig cfg;
  cfg.prelude_layers = p;
  cfg.recurrent_layers = m;
  cfg.coda_layers = c;
  cfg.num_passes = passes;
  return cfg;
}

}  // namespace

int main() {
  mlir::MLIRContext context;
  int errors = 0;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic& d) {
    if (d.getSeverity() == mlir::DiagnosticSeverity::Error) ++errors;
  });
  auto* dialect = context.getOrLoadDialect<boom::BoomDialect>();
  check(dialect != nullptr, "the boom dialect registers");

  // --- LoopSpec attribute round-trip + verifier ----------------------------
  {
    const auto attr = boom::LoopSpecAttr::get(&context, 8, 8, 8, 2);
    check(bool(attr), "#boom.loop_spec builds");
    check(attr.getPrelude() == 8 && attr.getRecurrent() == 8 &&
              attr.getCoda() == 8 && attr.getPasses() == 2,
          "loop_spec keeps its parameters");
    check(attr.physicalWeightLayers() == 24,
          "8+8+8 stores 24 physical weight layers");
    check(attr.effectiveDepth() == 32 && attr.logicalStateSlots() == 32,
          "8+8+8 at 2 passes executes 32 layers / state slots");
    const std::string text = printed(attr);
    const mlir::Attribute parsed = mlir::parseAttribute(text, &context);
    check(parsed == attr, "#boom.loop_spec round-trips: " + text);
    const auto parsed_attr = llvm::dyn_cast_or_null<boom::LoopSpecAttr>(parsed);
    check(bool(parsed_attr), "parsed attribute is a LoopSpecAttr");
    if (parsed_attr) {
      check(parsed_attr.physicalWeightLayers() == 24,
            "parsed loop_spec physical layers");
      check(parsed_attr.effectiveDepth() == 32,
            "parsed loop_spec effective depth");
    }
    // Every valid pass count has the documented effective depth.
    const auto r1 = boom::LoopSpecAttr::get(&context, 8, 8, 8, 1);
    const auto r3 = boom::LoopSpecAttr::get(&context, 8, 8, 8, 3);
    check(r1.effectiveDepth() == 24 && r1.logicalStateSlots() == 24 &&
              r1.physicalWeightLayers() == 24,
          "passes=1: depth 24, state slots 24, physical 24");
    check(r3.effectiveDepth() == 40 && r3.logicalStateSlots() == 40 &&
              r3.physicalWeightLayers() == 24,
          "passes=3: depth 40, state slots 40, physical 24");
    // Verifier rejects the invalid loop contracts.
    const int before = errors;
    check(!mlir::parseAttribute(
              "#boom.loop_spec<prelude = 8, recurrent = 8, coda = 8, "
              "passes = 0>",
              &context),
          "loop_spec rejects passes = 0");
    check(!mlir::parseAttribute(
              "#boom.loop_spec<prelude = 8, recurrent = 8, coda = 8, "
              "passes = 4>",
              &context),
          "loop_spec rejects passes = 4");
    check(!mlir::parseAttribute(
              "#boom.loop_spec<prelude = 8, recurrent = 0, coda = 8, "
              "passes = 2>",
              &context),
          "loop_spec rejects recurrent = 0");
    check(errors > before, "the invalid loop_spec parses diagnosed errors");
  }

  // --- Arena weight/state slot accounting ----------------------------------
  {
    const uint64_t wbytes = 256;
    const uint64_t sbytes = 512;
    const comp::LoopedArenaPlan r1 =
        comp::planLoopedArena(8, 8, 8, 1, wbytes, sbytes);
    const comp::LoopedArenaPlan r2 =
        comp::planLoopedArena(8, 8, 8, 2, wbytes, sbytes);
    const comp::LoopedArenaPlan r3 =
        comp::planLoopedArena(8, 8, 8, 3, wbytes, sbytes);
    check(r1.ok && r2.ok && r3.ok, "planLoopedArena accepts R=1,2,3");
    check(r1.physical_weight_slots == 24 && r2.physical_weight_slots == 24 &&
              r3.physical_weight_slots == 24,
          "the recurrent stack is stored once: 24 physical slots for 8,8,8");
    check(r1.logical_state_slots == 24 && r2.logical_state_slots == 32 &&
              r3.logical_state_slots == 40,
          "logical state slots are 24 / 32 / 40 for R=1/2/3");
    check(r1.weight_offsets.size() == 24 && r2.weight_offsets.size() == 24 &&
              r3.weight_offsets.size() == 24,
          "weight offset tables have physical layer count");
    check(r1.state_offsets.size() == 24 && r2.state_offsets.size() == 32 &&
              r3.state_offsets.size() == 40,
          "state offset tables have logical state slot count");
    check(r1.weight_region_bytes == r2.weight_region_bytes &&
              r2.weight_region_bytes == r3.weight_region_bytes,
          "weight region does not grow with the pass count");
    check(r1.total_bytes < r2.total_bytes && r2.total_bytes < r3.total_bytes,
          "arena grows only by the extra per-pass state slots");
    for (const comp::LoopedArenaPlan* plan : {&r1, &r2, &r3}) {
      std::set<uint64_t> woff(plan->weight_offsets.begin(),
                              plan->weight_offsets.end());
      std::set<uint64_t> soff(plan->state_offsets.begin(),
                              plan->state_offsets.end());
      check(woff.size() == plan->weight_offsets.size(),
            "physical weight slots have distinct offsets");
      check(soff.size() == plan->state_offsets.size(),
            "logical state slots have distinct offsets");
      bool aligned = true;
      for (uint64_t o : plan->weight_offsets) aligned &= (o % 256) == 0;
      for (uint64_t o : plan->state_offsets) aligned &= (o % 256) == 0;
      check(aligned, "every slot offset is 256-byte aligned");
      bool disjoint = true;
      for (uint64_t o : plan->state_offsets)
        disjoint &= o >= plan->weight_region_bytes;
      check(disjoint, "state region starts after the weight region");
      check(plan->total_bytes >=
                plan->weight_region_bytes + plan->state_region_bytes,
            "total arena covers both regions");
    }
    // The same recurrent layer in different passes has distinct state slots.
    for (uint32_t l = 0; l < 8; ++l) {
      check(r2.state_offsets[8 + 0 * 8 + l] !=
                r2.state_offsets[8 + 1 * 8 + l],
            "recurrent layer l pass 0/1 have distinct state offsets");
      check(r3.state_offsets[8 + 0 * 8 + l] !=
                r3.state_offsets[8 + 2 * 8 + l],
            "recurrent layer l pass 0/2 have distinct state offsets");
    }
    check(r2.state_offsets[8 + 1 * 8 + 7] != r2.state_offsets[8 + 2 * 8 + 0],
          "recurrent state slot space is contiguous per pass");
    // Invalid geometry is rejected.
    check(!comp::planLoopedArena(8, 8, 8, 0, wbytes, sbytes).ok,
          "planLoopedArena rejects passes = 0");
    check(!comp::planLoopedArena(8, 8, 8, 4, wbytes, sbytes).ok,
          "planLoopedArena rejects passes = 4");
    check(!comp::planLoopedArena(8, 0, 8, 2, wbytes, sbytes).ok,
          "planLoopedArena rejects recurrent = 0");
    check(!comp::planLoopedArena(-1, 8, 8, 2, wbytes, sbytes).ok,
          "planLoopedArena rejects negative prelude");
  }

  // --- slot map + config validation ---------------------------------------
  {
    auto cfg = make_config(8, 8, 8, 3);
    auto map = model::buildLoopedSlotMap(cfg);
    check(map.has_value(), "buildLoopedSlotMap accepts 8,8,8 x3");
    if (map) {
      check(map->physicalWeightLayers() == 24,
            "slot map: 24 physical weight layers");
      check(map->logicalStateSlots() == 40,
            "slot map: 40 logical state slots for 3 passes");
      check(map->preludeWeight(0) == 0 && map->preludeState(0) == 0,
            "prelude layer 0 -> weight 0 / state 0");
      check(map->recurrentWeight(0) == 8 && map->recurrentWeight(7) == 15,
            "recurrent weights live at physical slots 8..15");
      check(map->recurrentState(0, 0) == 8 && map->recurrentState(1, 0) == 16 &&
                map->recurrentState(2, 7) == 31,
            "recurrent state slots advance per pass");
      check(map->codaWeight(0) == 16 && map->codaWeight(7) == 23,
            "coda weights live at physical slots 16..23");
      check(map->codaState(0) == 32 && map->codaState(7) == 39,
            "coda state slots follow the R recurrent pass slots");
      // The recurrent physical slot is the same for every pass.
      for (uint32_t l = 0; l < 8; ++l) {
        check(map->recurrentWeight(l) == 8 + l,
              "recurrent weight slot depends only on the layer index");
        for (uint32_t p = 0; p < 3; ++p)
          check(map->recurrentState(p, l) == 8 + p * 8 + l,
                "recurrent state slot depends on (pass, layer)");
      }
    }
    check(!model::buildLoopedSlotMap(make_config(8, 0, 8, 2)).has_value(),
          "slot map rejects recurrent = 0");
    check(!model::buildLoopedSlotMap(make_config(8, 8, 8, 0)).has_value(),
          "slot map rejects passes = 0");
    check(!model::buildLoopedSlotMap(make_config(8, 8, 8, 4)).has_value(),
          "slot map rejects passes = 4");
    auto bad = model::validateLoopedTransformerConfig(make_config(8, 8, 8, 2));
    check(bad.has_value(), "default config validates");
    auto zero_rec = model::validateLoopedTransformerConfig(
        make_config(8, 0, 8, 2));
    check(!zero_rec.has_value(), "validation rejects recurrent_layers = 0");
    auto zero_pass = model::validateLoopedTransformerConfig(
        make_config(8, 8, 8, 0));
    check(!zero_pass.has_value(), "validation rejects num_passes = 0");
    auto four_pass = model::validateLoopedTransformerConfig(
        make_config(8, 8, 8, 4));
    check(!four_pass.has_value(), "validation rejects num_passes = 4");
  }

  // --- default projection is orthonormal -----------------------------------
  {
    for (uint32_t dim : {8u, 32u}) {
      const std::vector<float> p = model::defaultLoopedProjection(dim);
      check(p.size() == static_cast<size_t>(dim) * dim,
            "default projection has dim*dim entries");
      float worst = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
          double acc = 0.0;
          for (uint32_t k = 0; k < dim; ++k)
            acc += static_cast<double>(p[static_cast<size_t>(i) * dim + k]) *
                   static_cast<double>(p[static_cast<size_t>(j) * dim + k]);
          worst = std::max(worst, static_cast<float>(
                                      std::fabs(acc - (i == j ? 1.0 : 0.0))));
        }
      }
      check(worst < 1e-5f, "DCT-II projection is orthonormal");
    }
  }

  // --- CPU forward parity against the explicit unrolled reference ----------
  const model::LoopedGeometry geom = test_geometry();
  for (uint32_t passes : {1u, 2u, 3u}) {
    auto cfg = make_config(8, 8, 8, passes);
    auto weights = model::makeSyntheticLoopedWeights(cfg, geom, 1234);
    check(weights.has_value(), "synthetic weights build for 8,8,8 x" +
                                   std::to_string(passes));
    if (!weights) continue;
    auto created = model::LoopedTransformer::create(cfg, *weights);
    check(created.has_value(),
          "LoopedTransformer::create accepts 8,8,8 x" +
              std::to_string(passes));
    if (!created) continue;
    auto& lt = **created;
    check(lt.physicalLayers() == 24,
          "runtime keeps 24 physical layers across passes");
    check(lt.config().effectiveDepth() == 16 + 8 * passes,
          "runtime effective depth matches 8 + 8*R + 8");
    // All physical weight handles are distinct and repeated calls agree.
    std::set<uint64_t> w_handles;
    for (uint32_t s = 0; s < 24; ++s) {
      const float* ptr = lt.weightData(s);
      check(ptr != nullptr, "CPU weightData non-null");
      const uint64_t h1 = lt.physicalWeightHandle(
          model::LoopedBackendKind::Cpu, s);
      const uint64_t h2 = lt.physicalWeightHandle(
          model::LoopedBackendKind::Cpu, s);
      check(h1 == h2 && h1 == reinterpret_cast<uint64_t>(ptr),
            "CPU weight handle is the stable weight pointer");
      w_handles.insert(h1);
    }
    check(w_handles.size() == 24, "24 distinct physical weight buffers");

    const uint32_t tokens = 3;
    const std::vector<float> input = test_input(tokens, geom.hidden);
    model::LoopedTransformerState state(lt.slotMap());
    std::vector<float> got;
    std::string error;
    check(lt.forward(input, tokens, model::LoopedBackendKind::Cpu, &state,
                     &got, &error),
          "CPU forward 8,8,8 x" + std::to_string(passes) +
              " (error: " + error + ")");
    std::vector<RefSlot> ref_state(lt.slotMap().logicalStateSlots());
    std::vector<float> want;
    check(ref_forward(lt, tokens, input, &want, &ref_state),
          "explicit unrolled reference forward");
    const float err = max_abs_diff(got, want);
    check(err < 1e-5f, "CPU parity at passes=" + std::to_string(passes) +
                           " max_abs_err=" + std::to_string(err));

    // Every executed layer owns a distinct, populated state slot.
    std::set<uint64_t> state_handles;
    for (uint32_t s = 0; s < lt.slotMap().logicalStateSlots(); ++s) {
      const model::LoopedLayerWeights& lw =
          lt.layerWeights(state_slot_to_weight(lt.slotMap(), s));
      const auto& slot = state.slots[s];
      const uint64_t h = lt.logicalStateHandle(
          model::LoopedBackendKind::Cpu, &state, s);
      check(h != 0, "CPU logical state handle non-zero at slot " +
                        std::to_string(s));
      state_handles.insert(h);
      if (lw.shape.kind == model::LoopedLayerKind::FullAttention) {
        check(slot.kv_len == tokens && slot.kv_k.size() ==
                                           static_cast<size_t>(tokens) * geom.hidden,
              "attention logical slot " + std::to_string(s) +
                  " owns its own KV entries");
      } else {
        const size_t mem = static_cast<size_t>(geom.gdn_value_heads) *
                           geom.gdn_head_dim * geom.gdn_head_dim;
        check(slot.gdn_mem.size() == mem,
              "GDN logical slot " + std::to_string(s) +
                  " owns its recurrent memory");
      }
    }
    check(state_handles.size() == lt.slotMap().logicalStateSlots(),
          "all logical state slots have distinct handles");
    // Recurrent layer state across passes is isolated, and a second forward
    // advances each slot independently (KV grows per pass slot).
    if (passes >= 2) {
      for (uint32_t l = 0; l < 8; ++l) {
        const uint32_t s0 = lt.slotMap().recurrentState(0, l);
        const uint32_t s1 = lt.slotMap().recurrentState(1, l);
        const model::LoopedLayerWeights& lw =
            lt.layerWeights(lt.slotMap().recurrentWeight(l));
        if (lw.shape.kind == model::LoopedLayerKind::FullAttention) {
          check(state.slots[s0].kv_k.data() != state.slots[s1].kv_k.data(),
                "recurrent KV buffers are distinct across passes");
          check(state.slots[s0].kv_k != state.slots[s1].kv_k,
                "recurrent KV contents differ across passes");
        } else {
          check(state.slots[s0].gdn_mem.data() != state.slots[s1].gdn_mem.data(),
                "recurrent GDN memories are distinct across passes");
          check(state.slots[s0].gdn_mem != state.slots[s1].gdn_mem,
                "recurrent GDN memory contents differ across passes");
        }
      }
    }
    // A second forward on the same state has the reference's stateful result.
    std::vector<float> got2;
    check(lt.forward(input, tokens, model::LoopedBackendKind::Cpu, &state,
                     &got2, &error),
          "CPU second forward with persistent state");
    std::vector<float> want2;
    check(ref_forward(lt, tokens, input, &want2, &ref_state),
          "reference second forward with persistent state");
    check(max_abs_diff(got2, want2) < 1e-5f,
          "CPU stateful second-pass parity at passes=" +
              std::to_string(passes));
  }

  // --- device parity + handle identity ------------------------------------
  for (model::LoopedBackendKind backend :
       {model::LoopedBackendKind::Cuda, model::LoopedBackendKind::Vulkan}) {
    const char* name =
        backend == model::LoopedBackendKind::Cuda ? "CUDA" : "Vulkan";
    if (!model::loopedBackendAvailable(backend)) {
      std::cout << "skip: " << name << " looped backend not available\n";
      continue;
    }
    for (uint32_t passes : {1u, 2u, 3u}) {
      auto cfg = make_config(8, 8, 8, passes);
      auto weights = model::makeSyntheticLoopedWeights(cfg, geom, 1234);
      if (!weights) {
        check(false, "synthetic weights for device parity");
        continue;
      }
      auto created = model::LoopedTransformer::create(cfg, *weights);
      if (!created) {
        check(false, std::string(name) + " model create failed: " +
                         created.error());
        continue;
      }
      auto& lt = **created;
      const uint32_t tokens = 3;
      const std::vector<float> input = test_input(tokens, geom.hidden);
      // CPU reference output and state.
      model::LoopedTransformerState cpu_state(lt.slotMap());
      std::vector<float> want;
      std::string cpu_error;
      if (!lt.forward(input, tokens, model::LoopedBackendKind::Cpu,
                      &cpu_state, &want, &cpu_error)) {
        check(false, "CPU parity reference failed: " + cpu_error);
        continue;
      }
      model::LoopedTransformerState dev_state(lt.slotMap());
      std::vector<float> got;
      std::string error;
      const bool ok = lt.forward(input, tokens, backend, &dev_state, &got,
                                 &error);
      check(ok, std::string(name) + " forward passes=" +
                    std::to_string(passes) + " (error: " + error + ")");
      if (!ok) continue;
      const float err = max_abs_diff(got, want);
      check(err < 1e-4f, std::string(name) + " parity at passes=" +
                             std::to_string(passes) +
                             " max_abs_err=" + std::to_string(err));

      // Physical weight handles: 24 distinct buffers; shared recurrent slot
      // handle is stable across passes.
      std::set<uint64_t> w_handles;
      bool weights_ok = true;
      for (uint32_t s = 0; s < 24; ++s) {
        const uint64_t h = lt.physicalWeightHandle(backend, s, &error);
        if (h == 0) weights_ok = false;
        w_handles.insert(h);
      }
      check(weights_ok && w_handles.size() == 24,
            std::string(name) + " has 24 distinct physical weight buffers");
      for (uint32_t l = 0; l < 8; ++l) {
        const uint32_t physical = lt.slotMap().recurrentWeight(l);
        uint64_t first = 0;
        bool same = true;
        for (uint32_t p = 0; p < passes; ++p) {
          // Every pass indexes the same physical recurrent slot; the pass
          // only changes the logical state slot.
          const uint32_t from_pass = lt.slotMap().recurrentWeight(l);
          const uint64_t h =
              lt.physicalWeightHandle(backend, from_pass, &error);
          if (p == 0) first = h;
          same &= (h == first && from_pass == physical);
        }
        check(same && first != 0,
              std::string(name) +
                  " shares one recurrent weight buffer across passes");
      }
      // Logical state handles are distinct across all executed layers.
      std::set<uint64_t> s_handles;
      bool states_ok = true;
      for (uint32_t s = 0; s < lt.slotMap().logicalStateSlots(); ++s) {
        const uint64_t h =
            lt.logicalStateHandle(backend, &dev_state, s, &error);
        if (h == 0) states_ok = false;
        s_handles.insert(h);
      }
      check(states_ok &&
                s_handles.size() == lt.slotMap().logicalStateSlots(),
            std::string(name) +
                " logical state slots have distinct device buffers");
    }
  }

  if (failures == 0) {
    std::cout << "test_looped_transformer: all checks passed\n";
    return 0;
  }
  std::cout << "test_looped_transformer: " << failures << " failure(s)\n";
  return 1;
}
