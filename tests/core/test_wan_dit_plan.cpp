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

// Round 36 Part 2b: Wan2.2 DiT lowering into Boom IR. CPU-only plan build:
// pre-fused Wan regions, shared QKV / context quantization, buffer reuse,
// per-group modulation input shapes and the geometry validation.

#include "wan_dit_plan.h"

#include <sonicboom/planner/graph.h>

#include <iostream>
#include <string>

using sonicboom::wan::WanPlanConfig;
using sonicboom::wan::WanPlanStats;
using sonicboom::wan::build_wan_dit_plan;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

WanPlanConfig small_cfg() {
  WanPlanConfig c;
  c.dim = 64;
  c.ffn_dim = 128;
  c.num_heads = 2;
  c.num_layers = 2;
  c.out_dim = 4;
  c.patch_t = 1;
  c.patch_h = 2;
  c.patch_w = 2;
  c.eps = 1e-6;
  return c;
}

const sonicboom::planner::TensorDesc* find_named(
    const sonicboom::planner::Graph& g, const std::string& name) {
  for (const auto& td : g.tensors)
    if (td.name == name) return &td;
  return nullptr;
}

void testDefaultPlan() {
  WanPlanConfig cfg = small_cfg();
  WanPlanStats st;
  auto g = build_wan_dit_plan(cfg, /*f=*/2, /*h=*/4, /*w=*/4, /*text=*/5,
                              /*groups=*/2, /*split=*/4, &st);
  check(g.has_value(), "default plan builds");
  if (!g) {
    std::cout << "  error: " << g.error() << "\n";
    return;
  }
  check(st.tokens == 8 && st.latent_h == 4 && st.latent_w == 4,
        "geometry tokens=8");
  check(st.groups == 2 && st.group_split == 4, "two timestep groups");
  check(st.ln_modulate == 5, "ln_modulate = 2*2 layers + head (5)");
  check(st.ln_affine == 2, "ln_affine = layers (2)");
  check(st.rms_norm == 4, "rms_norm = cross q/k per layer (4)");
  check(st.rms_rope == 4, "rms_rope = self q/k per layer (4)");
  check(st.sdpa == 4 && st.sdpa_cross == 2, "sdpa 2/layer, half cross");
  check(st.gated_add == 4, "gated_add 2/layer");
  check(st.add == 2 && st.gelu == 2, "cross add + gelu per layer");
  check(st.fused_regions == 27, "27 fused regions");
  check(st.quantize_nodes == 3,
        "one QKV Quantize per layer + one shared context Quantize");
  check(st.quantized_matmul_q8 == 10, "5 q8 matmuls per layer");
  check(st.quantized_matmul == 11, "5 batched per layer + head");
  check(st.ir_nodes == 51, "51 IR nodes after lowering");
  check(st.activation_bytes > 0 && st.buffer_class_bytes > 0 &&
            st.buffer_class_bytes <= st.activation_bytes,
        "buffer class accounting");
  check(st.buffer_classes > 0 && st.buffer_classes < 52,
        "results share buffer classes");

  const auto* out = g->find_tensor(g->outputs.at(0));
  check(out && out->shape.size() == 2 && out->shape[0] == 8 &&
            out->shape[1] == 16,
        "output shape [tokens, out_dim*patch]");

  const auto* mod = find_named(*g, "l0.shift1");
  check(mod && mod->is_graph_input && mod->shape.size() == 2 &&
            mod->shape[0] == 2 && mod->shape[1] == 64,
        "modulation input shape [groups, dim]");
  const auto* rcos = find_named(*g, "rcos");
  check(rcos && rcos->shape.size() == 2 && rcos->shape[0] == 8 &&
            rcos->shape[1] == 16,
        "rcos shape [tokens, head_dim/2]");

  // Deterministic lowering: a second build fingerprints identically.
  auto g2 = build_wan_dit_plan(cfg, 2, 4, 4, 5, 2, 4);
  check(g2.has_value() &&
            sonicboom::planner::model_fingerprint(*g) ==
                sonicboom::planner::model_fingerprint(*g2),
        "plan build is deterministic");
}

void testSingleGroupAndValidation() {
  WanPlanConfig cfg = small_cfg();
  WanPlanStats st;
  auto g = build_wan_dit_plan(cfg, 1, 4, 4, 3, 1, 4, &st);
  check(g.has_value() && st.groups == 1 && st.tokens == 4,
        "single-group plan builds");
  if (g) {
    const auto* mod = find_named(*g, "l0.gate1");
    check(mod && mod->shape[0] == 1 && mod->shape[1] == 64,
          "single-group modulation shape [1, dim]");
  }
  check(!build_wan_dit_plan(cfg, 1, 3, 4, 3, 1, 4).has_value(),
        "odd latent grid rejected");
  check(!build_wan_dit_plan(cfg, 1, 4, 4, 0, 1, 4).has_value(),
        "empty text rejected");
  check(!build_wan_dit_plan(cfg, 1, 4, 4, 3, 3, 4).has_value(),
        "groups > 2 rejected");
  check(!build_wan_dit_plan(cfg, 1, 4, 4, 3, 1, 2).has_value(),
        "single group must split at tokens");
  check(!build_wan_dit_plan(cfg, 1, 4, 4, 3, 2, 9).has_value(),
        "group_split out of range rejected");
  WanPlanConfig bad = cfg;
  bad.num_heads = 5;
  check(!build_wan_dit_plan(bad, 1, 4, 4, 3, 1, 4).has_value(),
        "dim % num_heads rejected");
}

}  // namespace

int main() {
  testDefaultPlan();
  testSingleGroupAndValidation();
  if (failures) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_wan_dit_plan: ok\n";
  return 0;
}
