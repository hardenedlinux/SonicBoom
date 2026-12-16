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

// Round 33 Part 3b-2: MOSS-Image DiT lowering into Boom IR. CPU-only plan
// build: fused-glue regions, shared QKV quantization, buffer reuse and the
// SONICBOOM_IR_PASS_DISABLE ablation switch.

#include "moss_dit_plan.h"

#include <cstdlib>
#include <iostream>
#include <string>

using sonicboom::moss::DitPlanConfig;
using sonicboom::moss::DitPlanStats;
using sonicboom::moss::build_moss_dit_cfg_plan;
using sonicboom::moss::build_moss_dit_plan;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

DitPlanConfig small_cfg() {
  DitPlanConfig c;
  c.dim = 256;
  c.ffn_dim = 512;
  c.num_heads = 4;
  c.head_dim = 64;
  c.num_layers = 2;
  c.latent_channels = 8;
  c.eps = 1e-6;
  return c;
}

void testDefaultPlan() {
  DitPlanConfig cfg = small_cfg();
  DitPlanStats st;
  auto g = build_moss_dit_plan(cfg, 2, 2, 2, {}, &st);
  check(g.has_value(), "default plan builds");
  if (!g) {
    std::cout << "  error: " << g.error() << "\n";
    return;
  }
  check(st.tokens == 6 && st.hw == 4, "geometry tokens=6 hw=4");
  check(st.layers == 2 && st.skipped_layers == 0, "2 layers active");
  check(st.rms_modulate == 3, "rms_modulate = layers + final head (3)");
  check(st.gated_add_rms_modulate == 2, "gated_add_rms_modulate = layers (2)");
  check(st.rms_rope == 4, "rms_rope = 2 per layer (4)");
  check(st.moss_sdpa == 2 && st.situ_glu == 2 && st.gated_add == 2,
        "pre-emitted regions survive lowering");
  check(st.fused_regions == 15, "15 fused regions");
  check(st.quantize_nodes == 2, "one shared QKV Quantize per layer");
  check(st.quantized_matmul_q8 == 6, "Q/K/V share the q8 activation");
  check(st.quantized_matmul == 7, "o + ffn up/down per layer + final head");
  check(st.rms_norm == 0 && st.rms_norm_heads == 0 && st.rope == 0 &&
            st.mul == 0 && st.add == 0,
        "all elementwise/norm glue fused by default");
  check(st.ir_nodes == 30, "30 IR nodes after fusion");
  check(st.activation_bytes > st.buffer_class_bytes,
        "BufferReusePass saves activation bytes");
  check(st.buffer_classes > 0 && st.buffer_classes < 32,
        "results share buffer classes");

  // Skip layer 1: its nodes disappear; final head remains.
  std::vector<int64_t> skips{1};
  auto gskip = build_moss_dit_plan(cfg, 4, 4, 3, skips, &st);
  check(gskip.has_value(), "skip plan builds");
  if (gskip) {
    check(st.skipped_layers == 1, "one layer skipped");
    check(st.fused_regions == 8, "1 layer regions (7) + final (1)");
    check(st.quantize_nodes == 1 && st.quantized_matmul_q8 == 3,
          "one layer Q/K/V shared quantize");
  }
}

void testDisableSwitch() {
  DitPlanConfig cfg = small_cfg();
  DitPlanStats st;
  setenv("SONICBOOM_IR_PASS_DISABLE", "FuseDeviceGluePass", 1);
  auto g = build_moss_dit_plan(cfg, 2, 2, 2, {}, &st);
  unsetenv("SONICBOOM_IR_PASS_DISABLE");
  check(g.has_value(), "unfused plan builds");
  if (!g) {
    std::cout << "  error: " << g.error() << "\n";
    return;
  }
  check(st.rms_modulate == 0 && st.gated_add_rms_modulate == 0 &&
            st.rms_rope == 0,
        "FuseDeviceGluePass disabled: no fused glue regions");
  check(st.fused_regions == 6, "pre-emitted regions remain (6)");
  check(st.rms_norm == 5 && st.rms_norm_heads == 4 && st.rope == 4,
        "norms and rope stay unfused");
  check(st.mul == 7 && st.add == 7, "mul/add stay unfused");
  check(st.ir_nodes == 48, "48 nodes unfused");
  check(st.quantize_nodes == 2 && st.quantized_matmul_q8 == 6,
        "QuantizeOnce still fuses Q/K/V");

  setenv("SONICBOOM_IR_PASS_DISABLE", "BufferReusePass", 1);
  auto g2 = build_moss_dit_plan(cfg, 2, 2, 2, {}, &st);
  unsetenv("SONICBOOM_IR_PASS_DISABLE");
  check(g2.has_value(), "no-buffer-reuse plan builds");
  if (g2) {
    check(st.buffer_classes == 32, "every result gets its own class");
    check(st.buffer_class_bytes == st.activation_bytes,
          "no buffer bytes saved when reuse is disabled");
  }
}

void testCfgPlan() {
  DitPlanConfig cfg = small_cfg();
  DitPlanStats st;
  // hw=4, cond=2 -> 6 rows, uncond=3 -> 7 rows, CFG stream = 13 rows.
  auto g = build_moss_dit_cfg_plan(cfg, 2, 2, 2, 3, {1}, &st);
  check(g.has_value(), "CFG plan builds");
  if (!g) {
    std::cout << "  error: " << g.error() << "\n";
    return;
  }
  check(st.tokens == 13 && st.hw == 4 && st.text_len == 2 &&
            st.text_len2 == 3,
        "CFG geometry 13 tokens, cond=2, uncond=3");
  check(st.cond_only_layers == 1, "one cond-only layer");
  check(st.rms_modulate == 3, "rms_modulate = layers + final head (3)");
  check(st.gated_add_rms_modulate == 2, "gated_add_rms_modulate = layers (2)");
  check(st.rms_rope == 4, "rms_rope = 2 per layer (4)");
  check(st.moss_sdpa == 2 && st.situ_glu == 2 && st.gated_add == 2,
        "pre-emitted regions survive lowering");
  check(st.fused_regions == 18,
        "CFG fused regions: shared 7 + cond-only 9 + final 2");
  check(st.quantize_nodes == 2, "one shared QKV Quantize per layer");
  check(st.quantized_matmul_q8 == 6, "Q/K/V share the q8 activation");
  check(st.quantized_matmul == 7, "o + ffn up/down per layer + final head");
  check(st.rms_norm == 0 && st.rms_norm_heads == 0 && st.rope == 0 &&
            st.mul == 0 && st.add == 0,
        "all elementwise/norm glue fused in the CFG plan");
  check(st.ir_nodes == 33,
        "33 IR nodes: shared 14 + cond-only 16 + final 3");
  check(st.activation_bytes > st.buffer_class_bytes,
        "BufferReusePass saves activation bytes in the CFG plan");

  // Without uncond skip layers both blocks run over the full stream.
  auto g2 = build_moss_dit_cfg_plan(cfg, 2, 2, 2, 3, {}, &st);
  check(g2.has_value(), "CFG plan without cond-only layers builds");
  if (g2) {
    check(st.cond_only_layers == 0, "no cond-only layers");
    check(st.fused_regions == 16, "16 fused regions without copy/merge");
    check(st.ir_nodes == 31, "31 IR nodes without copy/merge");
  }
}

}  // namespace

int main() {
  testDefaultPlan();
  testDisableSwitch();
  testCfgPlan();
  if (failures) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all MOSS DiT plan checks passed\n";
  return 0;
}
