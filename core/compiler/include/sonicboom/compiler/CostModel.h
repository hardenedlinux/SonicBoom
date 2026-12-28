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
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

#pragma once

// Hardware-aware cost model for CLO fusion and launch-shape decisions.
//
// The model is deliberately small and closed-form: it takes the target's
// SM count, L2 capacity, effective DRAM bandwidth and per-SM register file,
// plus the problem shape, and estimates three quantities every fusion decision
// in the compiler and the decode dispatch needs:
//
//   * DRAM bytes saved   — the intermediate traffic that an unfused sequence
//                          would write and re-read past L2, but a fused
//                          kernel keeps in registers/shared/L2;
//   * grid barriers eliminated — kernel launches / grid-wide dependencies
//                          removed by the fusion;
//   * wave occupancy     — the fraction of one wave's resident block capacity
//                          a launch fills (capped at 1), from which the
//                          warps-per-row decision for decode GEMV follows.
//
// No CUDA or MLIR types cross this header, so the planner passes and the
// CUDA dispatch can both consult the same model. The numeric choices are
// deterministic functions of the hardware facts and the shape (no clocks, no
// measurement), so every decision they drive is reproducible.

#include <cstdint>

namespace sonicboom::compiler {

// Problem geometry a decision is evaluated over. `rows` is the output-row
// count of the projection / region (the GEMM M dimension of a projection's
// output), `cols` its reduction width (0 when only the output shape matters),
// and `batch` the number of positions in the launch (decode n=1, verify n>1,
// prefill M).
struct CostModelShape {
  int rows = 0;
  int cols = 0;
  int batch = 1;
};

// Target hardware facts, defaulted to the 20-SM sm_86 reference device
// (RTX 3050: 20 SMs, 2 MiB L2, ~224 GB/s effective DRAM, 64K registers/SM).
struct CostModelHardware {
  int sm_count = 20;
  int64_t l2_bytes = 2ll << 20;
  double mem_bw_gbps = 224.0;
  int reg_limit = 65536;
};

// The fusion classes the model compares.
enum class FusionKind {
  // Merged gate/up projection + activation + q8_1 quantize.
  GateUpActQuant,
  // Bias or residual epilogue folded into a projection.
  Epilogue,
  // RMS-norm + q8_1 quantize (the normalized f32 row is never materialized).
  RmsNormQuantize,
  // Split-KV decode attention partials + merge in one cooperative launch.
  SplitKvMerge,
};

struct CostModelEstimate {
  // DRAM traffic eliminated by the fusion, in bytes.
  double dram_bytes_saved = 0.0;
  // Kernel launches / grid-wide dependencies removed by the fusion.
  int grid_barriers_eliminated = 0;
  // Fraction of one wave's resident capacity the launch fills, in [0, 1].
  double wave_occupancy = 0.0;
  // Blocks in the fused launch and the number of waves they span.
  int blocks = 0;
  int waves = 0;
  // Rough wall-clock saving at the target's DRAM bandwidth plus a fixed
  // per-launch cost, in microseconds.
  double est_saved_us = 0.0;

  bool profitable() const noexcept {
    return est_saved_us > 0.0 || grid_barriers_eliminated > 0;
  }
};

class CostModel {
public:
  CostModel(int sm_count, int64_t l2_bytes, double mem_bw_gbps, int reg_limit);
  explicit CostModel(const CostModelHardware &hw);

  const CostModelHardware &hardware() const noexcept { return hw_; }

  // Resident blocks per SM for `block_threads` threads using
  // `regs_per_thread` registers each, clamped to [1, 16].
  int blocks_per_sm(int block_threads = 256, int regs_per_thread = 64) const;

  // Estimated occupancy and wave count of a grid of `blocks` blocks.
  double wave_occupancy(int blocks, int block_threads = 256,
                        int regs_per_thread = 64) const noexcept;
  int waves_for(int blocks, int block_threads = 256,
                int regs_per_thread = 64) const noexcept;

  // Estimate the resources saved by fusing `kind` over `shape`. A shape
  // with no rows or no positions yields an all-zero estimate.
  CostModelEstimate estimate(FusionKind kind, const CostModelShape &shape) const;

  // Fusion gates consulted by the planner passes.
  bool should_fuse_gate_up_act(const CostModelShape &shape) const;
  bool should_fuse_epilogue(const CostModelShape &shape) const;

  // Decode GEMV warps-per-row split ({1, 2, 4}) for a projection shape.
  // `blocks_per_row` is the weight's block count along the reduction
  // dimension: a split below 8 blocks per row has too little work per warp.
  // Returns the smallest split that fills at least half a wave (1 when the
  // WP=1 grid already covers 4x the SM count, matching the SM-aware gate).
  int choose_decode_gemv_wp(const CostModelShape &shape,
                            int blocks_per_row) const;

private:
  CostModelHardware hw_;
};

// The model configured from the environment. SONICBOOM_COST_SM_COUNT,
// SONICBOOM_COST_L2_BYTES, SONICBOOM_COST_BW_GBPS and SONICBOOM_COST_REG_LIMIT
// override the corresponding hardware facts; unset or malformed values keep
// the 20-SM sm_86 defaults.
CostModel cost_model_from_env();

} // namespace sonicboom::compiler
