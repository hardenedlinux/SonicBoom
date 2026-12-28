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

#include <sonicboom/compiler/CostModel.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace sonicboom::compiler {
namespace {

// Fixed per-launch cost folded into est_saved_us: a small kernel launch on a
// desktop GPU is a few microseconds of ramp/tail even when its bytes fit L2.
constexpr double kKernelLaunchUs = 4.0;

// Fraction of a write-then-read intermediate's traffic that spills past L2.
// `intermediate_bytes` is the size of one intermediate buffer; the unfused
// sequence writes it and reads it back, so its total traffic is twice that.
// Traffic that fits in L2 is assumed to hit cache on the second pass.
double spill_fraction(double intermediate_bytes, int64_t l2_bytes) {
  if (intermediate_bytes <= 0.0) return 0.0;
  if (l2_bytes <= 0) return 1.0;
  const double traffic = 2.0 * intermediate_bytes;
  const double kept = std::min(traffic, static_cast<double>(l2_bytes));
  return std::max(0.0, 1.0 - kept / traffic);
}

double env_double(const char *name, double fallback) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char *end = nullptr;
  errno = 0;
  const double v = std::strtod(raw, &end);
  if (errno != 0 || end == raw || *end != '\0' || !(v > 0.0)) return fallback;
  return v;
}

long long env_int(const char *name, long long fallback) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0' || v <= 0) return fallback;
  return v;
}

} // namespace

CostModel::CostModel(int sm_count, int64_t l2_bytes, double mem_bw_gbps,
                     int reg_limit) {
  hw_.sm_count = std::max(1, sm_count);
  hw_.l2_bytes = std::max<int64_t>(0, l2_bytes);
  hw_.mem_bw_gbps = std::max(0.0, mem_bw_gbps);
  hw_.reg_limit = std::max(1, reg_limit);
}

CostModel::CostModel(const CostModelHardware &hw)
    : CostModel(hw.sm_count, hw.l2_bytes, hw.mem_bw_gbps, hw.reg_limit) {}

int CostModel::blocks_per_sm(int block_threads, int regs_per_thread) const {
  const int threads = std::max(1, block_threads);
  const int regs = std::max(1, regs_per_thread);
  const int regs_per_block = std::max(1, threads * regs);
  const int blocks = hw_.reg_limit / regs_per_block;
  return std::clamp(blocks, 1, 16);
}

double CostModel::wave_occupancy(int blocks, int block_threads,
                                 int regs_per_thread) const noexcept {
  if (blocks <= 0) return 0.0;
  const double capacity =
      static_cast<double>(hw_.sm_count) *
      static_cast<double>(blocks_per_sm(block_threads, regs_per_thread));
  return std::min(1.0, static_cast<double>(blocks) / capacity);
}

int CostModel::waves_for(int blocks, int block_threads,
                         int regs_per_thread) const noexcept {
  if (blocks <= 0) return 0;
  const int capacity =
      hw_.sm_count * blocks_per_sm(block_threads, regs_per_thread);
  return (blocks + capacity - 1) / capacity;
}

CostModelEstimate CostModel::estimate(FusionKind kind,
                                      const CostModelShape &shape) const {
  CostModelEstimate e;
  if (shape.rows <= 0 || shape.batch <= 0) return e;

  const double elems =
      static_cast<double>(shape.rows) * static_cast<double>(shape.batch);
  int block_threads = 256;
  switch (kind) {
  case FusionKind::GateUpActQuant: {
    // Gate and up f32 outputs: each is write+read in the unfused graph
    // (8 bytes per element per projection), both eliminated by the fusion.
    const double intermediate = 2.0 * elems * sizeof(float);
    const double traffic = 2.0 * intermediate;
    e.dram_bytes_saved =
        traffic * spill_fraction(intermediate, hw_.l2_bytes);
    e.grid_barriers_eliminated = 1;
    e.blocks = (shape.rows + 7) / 8;
    break;
  }
  case FusionKind::Epilogue: {
    // The projection output Y is written, then read and rewritten by the
    // separate epilogue kernel; the fusion keeps it on-chip and writes once.
    const double intermediate = elems * sizeof(float);
    e.dram_bytes_saved =
        (2.0 * intermediate) * spill_fraction(intermediate, hw_.l2_bytes);
    e.grid_barriers_eliminated = 1;
    e.blocks = (shape.rows + 7) / 8;
    break;
  }
  case FusionKind::RmsNormQuantize: {
    // The normalized f32 activation row is never materialized; dimension it
    // by rows x cols when cols is known.
    const double width = shape.cols > 0 ? static_cast<double>(shape.cols) : 0.0;
    const double intermediate = elems * width * sizeof(float);
    e.dram_bytes_saved =
        (2.0 * intermediate) * spill_fraction(intermediate, hw_.l2_bytes);
    e.grid_barriers_eliminated = 1;
    e.blocks = shape.rows;
    block_threads = 1024;
    break;
  }
  case FusionKind::SplitKvMerge: {
    // The partials still go through global/L2 memory; what the cooperative
    // launch removes is the separate merge launch and its grid barrier.
    e.dram_bytes_saved = 0.0;
    e.grid_barriers_eliminated = 1;
    e.blocks = shape.rows;
    break;
  }
  }

  e.waves = waves_for(e.blocks, block_threads, 64);
  e.wave_occupancy = wave_occupancy(e.blocks, block_threads, 64);
  const double dram_us = hw_.mem_bw_gbps > 0.0
                             ? e.dram_bytes_saved / (hw_.mem_bw_gbps * 1e9) * 1e6
                             : 0.0;
  e.est_saved_us =
      dram_us + static_cast<double>(e.grid_barriers_eliminated) * kKernelLaunchUs;
  return e;
}

bool CostModel::should_fuse_gate_up_act(const CostModelShape &shape) const {
  if (shape.rows <= 0 || shape.batch <= 0 || shape.cols < 0) return false;
  return estimate(FusionKind::GateUpActQuant, shape).profitable();
}

bool CostModel::should_fuse_epilogue(const CostModelShape &shape) const {
  if (shape.rows <= 0 || shape.batch <= 0 || shape.cols < 0) return false;
  return estimate(FusionKind::Epilogue, shape).profitable();
}

int CostModel::choose_decode_gemv_wp(const CostModelShape &shape,
                                     int blocks_per_row) const {
  if (shape.rows <= 0 || blocks_per_row < 8) return 1;
  // The SM-aware gate: when the WP=1 grid (8 rows per block) already covers
  // 4x the SM count, splitting rows cannot improve occupancy.
  if (shape.rows / 8 >= 4 * hw_.sm_count) return 1;

  constexpr int kSplits[] = {1, 2, 4};
  int best = 1;
  for (int wp : kSplits) {
    // WP warps per row: a block of 8 warps covers 8/WP rows.
    const int rows_per_block = 8 / wp;
    const int blocks = (shape.rows + rows_per_block - 1) / rows_per_block;
    const double occ = wave_occupancy(blocks, 256, 64);
    if (occ >= 0.5) return wp;
    best = wp;
  }
  return best;
}

CostModel cost_model_from_env() {
  CostModelHardware hw;
  const long long sm = env_int("SONICBOOM_COST_SM_COUNT", hw.sm_count);
  const long long l2 = env_int("SONICBOOM_COST_L2_BYTES", hw.l2_bytes);
  const double bw = env_double("SONICBOOM_COST_BW_GBPS", hw.mem_bw_gbps);
  const long long regs = env_int("SONICBOOM_COST_REG_LIMIT", hw.reg_limit);
  hw.sm_count = static_cast<int>(std::min<long long>(sm, 1 << 20));
  hw.l2_bytes = l2;
  hw.mem_bw_gbps = bw;
  hw.reg_limit = static_cast<int>(std::min<long long>(regs, 1 << 24));
  return CostModel(hw);
}

} // namespace sonicboom::compiler
