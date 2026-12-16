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

// The MOSS-Image DiT as a Boom IR unit (Round 33 Part 3b-2). The 42 video
// blocks and the final head are emitted with BoomBuilder, run through the
// Forward phase (dead-node elimination, FuseDeviceGluePass, QuantizeOncePass,
// BufferReusePass) and lowered to the planner Graph the CUDA host executes.
// No MLIR or CUDA type leaves this translation unit: the caller gets the
// lowered graph and its plan statistics.

#include <sonicboom/planner/graph.h>

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace sonicboom::moss {

struct DitPlanConfig {
  int64_t dim = 0;
  int64_t ffn_dim = 0;
  int64_t num_heads = 0;
  int64_t head_dim = 0;
  int64_t num_layers = 0;
  int64_t latent_channels = 0;
  double eps = 1e-6;
};

struct DitPlanStats {
  int64_t tokens = 0;
  int64_t hw = 0;
  int64_t text_len = 0;
  int64_t layers = 0;
  int64_t skipped_layers = 0;
  int64_t ir_nodes = 0;
  int64_t fused_regions = 0;
  int64_t rms_modulate = 0;
  int64_t gated_add_rms_modulate = 0;
  int64_t rms_rope = 0;
  int64_t moss_sdpa = 0;
  int64_t situ_glu = 0;
  int64_t gated_add = 0;
  int64_t quantize_nodes = 0;
  int64_t quantized_matmul_q8 = 0;
  int64_t quantized_matmul = 0;
  int64_t rms_norm = 0;
  int64_t rms_norm_heads = 0;
  int64_t rope = 0;
  int64_t mul = 0;
  int64_t add = 0;
  int64_t inplace_nodes = 0;
  uint64_t activation_bytes = 0;
  uint64_t buffer_class_bytes = 0;
  int64_t buffer_classes = 0;
};

// Emit the DiT for one (height, width, text_len) latent/text geometry and the
// layers to run (skip_layers may be empty). On success `stats` holds the
// lowered plan's node counts and activation-buffer accounting.
std::expected<planner::Graph, std::string> build_moss_dit_plan(
    const DitPlanConfig& cfg, int64_t height, int64_t width, int64_t text_len,
    const std::vector<int64_t>& skip_layers, DitPlanStats* stats = nullptr);

}  // namespace sonicboom::moss
