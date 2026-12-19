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

// The Wan2.2 TI2V-5B diffusion transformer as a Boom IR unit (Round 36
// Part 2b). The 30 blocks and the final head are emitted with BoomBuilder as
// pre-fused Wan device regions plus QuantizedMatmul projections, run through
// the Forward phase (dead-node elimination, QuantizeOncePass,
// BufferReusePass) and lowered to the planner Graph the CUDA host executes.
// No MLIR or CUDA type leaves this translation unit.

#include <sonicboom/planner/graph.h>

#include <cstdint>
#include <expected>
#include <string>

namespace sonicboom::wan {

struct WanPlanConfig {
  int64_t dim = 0;
  int64_t ffn_dim = 0;
  int64_t num_heads = 0;
  int64_t num_layers = 0;
  int64_t out_dim = 0;
  int64_t patch_t = 1;
  int64_t patch_h = 2;
  int64_t patch_w = 2;
  double eps = 1e-6;
};

struct WanPlanStats {
  int64_t tokens = 0;
  int64_t latent_h = 0;
  int64_t latent_w = 0;
  int64_t text_len = 0;
  int64_t groups = 0;
  int64_t group_split = 0;
  int64_t layers = 0;
  int64_t ir_nodes = 0;
  int64_t fused_regions = 0;
  int64_t ln_modulate = 0;
  int64_t ln_affine = 0;
  int64_t rms_norm = 0;
  int64_t rms_rope = 0;
  int64_t sdpa = 0;
  int64_t sdpa_cross = 0;
  int64_t gated_add = 0;
  int64_t add = 0;
  int64_t gelu = 0;
  int64_t quantize_nodes = 0;
  int64_t quantized_matmul_q8 = 0;
  int64_t quantized_matmul = 0;
  uint64_t activation_bytes = 0;
  uint64_t buffer_class_bytes = 0;
  int64_t buffer_classes = 0;
};

// Emit the DiT for one latent geometry (f_lat, h_lat, w_lat), a padded text
// sequence length, and the per-token timestep grouping: `groups` distinct
// timestep values (1 or 2) with the rows [0, group_split) belonging to group
// 0 and the remaining rows to group 1 (group_split == tokens when groups == 1).
std::expected<planner::Graph, std::string> build_wan_dit_plan(
    const WanPlanConfig& cfg, int64_t f_lat, int64_t h_lat, int64_t w_lat,
    int64_t text_len, int64_t groups, int64_t group_split,
    WanPlanStats* stats = nullptr, int64_t batch = 1);

}  // namespace sonicboom::wan
