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

// Round 64 Track 1: hardware CostModel and unified CodegenTarget (PTX | SPIR-V).
//
// The cost model is checked over the 20-SM sm_86 reference device and the
// 82-SM / 188-SM configurations: DRAM bytes saved, grid barriers eliminated,
// wave occupancy and the warps-per-row split the decode dispatch derives from
// it. CodegenTarget is checked for both backends: the supports() matrix,
// region lowering through the existing PTX and SPIR-V generators, launch
// geometry, codegen version identity and unsupported-region rejection.

#include "sonicboom/compiler/CodegenTarget.h"
#include "sonicboom/compiler/CostModel.h"
#include "sonicboom/compiler/GlueCodegen.h"
#include "sonicboom/compiler/SpirvGlueCodegen.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace compiler = sonicboom::compiler;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps;
}

compiler::CostModel modelFor(int sms) {
  compiler::CostModelHardware hw;
  hw.sm_count = sms;
  return compiler::CostModel(hw);
}

void testCostModelHardware() {
  const compiler::CostModel sm20 = modelFor(20);
  const compiler::CostModel sm82 = modelFor(82);
  const compiler::CostModel sm188 = modelFor(188);
  check(sm20.hardware().sm_count == 20, "default model is 20 SMs");
  check(sm82.hardware().sm_count == 82, "82-SM model sm_count");

  // 65536 / (256 * 64) = 4 resident blocks per SM.
  check(sm20.blocks_per_sm() == 4, "blocks_per_sm 256x64");
  check(sm20.blocks_per_sm(1024, 64) == 1, "blocks_per_sm 1024x64");
  check(sm20.blocks_per_sm(128, 16) == 16, "blocks_per_sm clamped to 16");

  // Occupancy: fraction of one wave's resident capacity, capped at 1.
  check(near(sm20.wave_occupancy(40), 0.5), "20 SM occ 40/80");
  check(near(sm82.wave_occupancy(164), 0.5), "82 SM occ 164/328");
  check(near(sm188.wave_occupancy(752), 1.0), "188 SM occ full");
  check(near(sm20.wave_occupancy(160), 1.0), "20 SM occ capped at 1");
  check(sm20.waves_for(80) == 1, "20 SM waves for 80 blocks");
  check(sm20.waves_for(81) == 2, "20 SM waves for 81 blocks");
  check(sm82.waves_for(656) == 2, "82 SM waves for 656 blocks");
  check(sm188.waves_for(753) == 2, "188 SM waves for 753 blocks");
}

void testCostModelEstimates() {
  const compiler::CostModel sm20 = modelFor(20);
  const compiler::CostModel sm82 = modelFor(82);

  // Invalid shapes produce an all-zero, unprofitable estimate.
  {
    auto e = sm20.estimate(compiler::FusionKind::GateUpActQuant,
                           compiler::CostModelShape{});
    check(!e.profitable(), "empty shape not profitable");
    check(e.dram_bytes_saved == 0.0 && e.grid_barriers_eliminated == 0 &&
              e.wave_occupancy == 0.0 && e.blocks == 0 && e.waves == 0,
          "empty shape all-zero estimate");
  }

  // Decode gate_up_act: the two f32 outputs (32 KB) fit L2, so the saving is
  // the removed launch barrier; blocks = rows / 8.
  {
    const compiler::CostModelShape shape{4096, 4096, 1};
    auto e = sm20.estimate(compiler::FusionKind::GateUpActQuant, shape);
    check(e.dram_bytes_saved == 0.0,
          "decode gate_up_act fits L2 (no DRAM saving)");
    check(e.grid_barriers_eliminated == 1, "gate_up_act removes 1 barrier");
    check(e.blocks == 512, "gate_up_act blocks rows/8");
    check(e.waves == 7, "gate_up_act 512 blocks on 20 SM = 7 waves");
    check(near(e.wave_occupancy, 1.0), "gate_up_act full-wave occupancy");
    check(e.est_saved_us > 0.0, "gate_up_act positive saving");
    check(sm20.should_fuse_gate_up_act(shape), "gate_up_act fused at decode");
  }

  // Batched gate_up_act (M=64): 2 MB of f32 intermediates past the 2 MB L2
  // means half the 4 MB write+read traffic is saved.
  {
    const compiler::CostModelShape shape{4096, 4096, 64};
    auto e = sm20.estimate(compiler::FusionKind::GateUpActQuant, shape);
    check(near(e.dram_bytes_saved, 2.0 * 1024.0 * 1024.0, 1.0),
          "gate_up_act batch 64 saves 2 MiB");
    check(e.est_saved_us > 4.0, "batch 64 adds DRAM saving time");
    // A smaller L2 spills more.
    compiler::CostModel tiny(20, 1 << 10, 224.0, 65536);
    auto e2 = tiny.estimate(compiler::FusionKind::GateUpActQuant, shape);
    check(e2.dram_bytes_saved > e.dram_bytes_saved,
          "smaller L2 increases DRAM saving");
    check(near(e2.dram_bytes_saved, 4.0 * 1024.0 * 1024.0 *
                                         (1.0 - 1024.0 / (4.0 * 1024.0 * 1024.0)),
                1.0),
          "spill fraction matches L2 capacity");
  }

  // Epilogue: one f32 output (rows x batch) written+read unfused; one launch
  // barrier removed.
  {
    const compiler::CostModelShape shape{4096, 0, 1};
    auto e = sm82.estimate(compiler::FusionKind::Epilogue, shape);
    check(e.grid_barriers_eliminated == 1, "epilogue removes 1 barrier");
    check(e.blocks == 512, "epilogue blocks rows/8");
    check(e.waves == 2, "epilogue 512 blocks on 82 SM = 2 waves");
    check(near(e.wave_occupancy, 1.0),
          "epilogue occupancy capped at 1 across waves");
    check(sm82.should_fuse_epilogue(shape), "epilogue fused");
    check(!sm82.should_fuse_epilogue(compiler::CostModelShape{0, 0, 1}),
          "epilogue rejected for zero rows");
  }

  // RMS-norm + quantize: the normalized row (rows x cols f32) is the
  // intermediate; small rows fit L2.
  {
    const compiler::CostModelShape small{32, 4096, 1};
    auto e = sm20.estimate(compiler::FusionKind::RmsNormQuantize, small);
    check(e.dram_bytes_saved == 0.0, "norm 32x4096 fits L2");
    check(e.grid_barriers_eliminated == 1, "norm removes 1 barrier");
    const compiler::CostModelShape big{256, 4096, 1};
    auto eb = sm20.estimate(compiler::FusionKind::RmsNormQuantize, big);
    check(eb.dram_bytes_saved > 0.0, "norm 256x4096 spills L2");
  }

  // Split-KV + merge: no DRAM saving, one removed launch.
  {
    auto e = sm20.estimate(compiler::FusionKind::SplitKvMerge, {32, 0, 1});
    check(e.dram_bytes_saved == 0.0, "split-kv merge no DRAM saving");
    check(e.grid_barriers_eliminated == 1, "split-kv merge removes 1 barrier");
    check(e.profitable(), "split-kv merge profitable");
  }
}

void testDecodeWpChoice() {
  const compiler::CostModelShape shape{1024, 4096, 1};
  // 20 SM: rows/8 = 128 >= 4*20, the original grid already covers the device.
  check(modelFor(20).choose_decode_gemv_wp(shape, 32) == 1,
        "wp 20 SM keeps WP=1");
  // 82 SM: WP=1 blocks=128 (occ 0.39), WP=2 blocks=256 (occ 0.78).
  check(modelFor(82).choose_decode_gemv_wp(shape, 32) == 2,
        "wp 82 SM picks WP=2");
  // 188 SM: only WP=4 (blocks=512, occ 0.68) reaches half a wave.
  check(modelFor(188).choose_decode_gemv_wp(shape, 32) == 4,
        "wp 188 SM picks WP=4");

  // Small row count on 20 SM: WP=2 fills 64/80 = 0.8 of a wave.
  check(modelFor(20).choose_decode_gemv_wp({256, 4096, 1}, 32) == 2,
        "wp 20 SM rows=256 picks WP=2");
  // Fewer than 8 blocks per row: no split has enough work.
  check(modelFor(188).choose_decode_gemv_wp(shape, 4) == 1,
        "wp blocks_per_row<8 stays WP=1");
  // Large row count: WP=1 already saturates.
  check(modelFor(20).choose_decode_gemv_wp({4096, 4096, 1}, 32) == 1,
        "wp large rows stays WP=1");
  check(modelFor(20).choose_decode_gemv_wp({0, 4096, 1}, 32) == 1,
        "wp zero rows stays WP=1");
  // Tiny rows on 188 SM: even WP=4 cannot reach half a wave, picks largest.
  check(modelFor(188).choose_decode_gemv_wp({16, 4096, 1}, 32) == 4,
        "wp tiny rows picks largest split");
}

void testCostModelEnv() {
  ::unsetenv("SONICBOOM_COST_SM_COUNT");
  ::unsetenv("SONICBOOM_COST_L2_BYTES");
  ::unsetenv("SONICBOOM_COST_BW_GBPS");
  ::unsetenv("SONICBOOM_COST_REG_LIMIT");
  {
    auto m = compiler::cost_model_from_env();
    check(m.hardware().sm_count == 20, "env default sm_count");
    check(m.hardware().l2_bytes == (2ll << 20), "env default l2");
    check(near(m.hardware().mem_bw_gbps, 224.0), "env default bw");
    check(m.hardware().reg_limit == 65536, "env default regs");
  }
  ::setenv("SONICBOOM_COST_SM_COUNT", "82", 1);
  ::setenv("SONICBOOM_COST_L2_BYTES", "4194304", 1);
  ::setenv("SONICBOOM_COST_BW_GBPS", "1008.0", 1);
  ::setenv("SONICBOOM_COST_REG_LIMIT", "65536", 1);
  {
    auto m = compiler::cost_model_from_env();
    check(m.hardware().sm_count == 82, "env override sm_count");
    check(m.hardware().l2_bytes == 4194304, "env override l2");
    check(near(m.hardware().mem_bw_gbps, 1008.0), "env override bw");
  }
  ::setenv("SONICBOOM_COST_SM_COUNT", "bogus", 1);
  ::setenv("SONICBOOM_COST_BW_GBPS", "-5", 1);
  {
    auto m = compiler::cost_model_from_env();
    check(m.hardware().sm_count == 20, "env malformed sm_count falls back");
    check(near(m.hardware().mem_bw_gbps, 224.0), "env malformed bw falls back");
  }
  ::unsetenv("SONICBOOM_COST_SM_COUNT");
  ::unsetenv("SONICBOOM_COST_L2_BYTES");
  ::unsetenv("SONICBOOM_COST_BW_GBPS");
  ::unsetenv("SONICBOOM_COST_REG_LIMIT");
}

void testCodegenTargetMatrix() {
  const compiler::CodegenTarget ptx = compiler::CodegenTarget::ptx();
  const compiler::CodegenTarget spirv = compiler::CodegenTarget::spirv();

  check(ptx.backend() == compiler::CodegenBackend::PTX, "ptx backend enum");
  check(spirv.backend() == compiler::CodegenBackend::SPIRV, "spirv backend enum");
  check(std::string(ptx.name()) == "ptx", "ptx name");
  check(std::string(spirv.name()) == "spirv", "spirv name");

  check(ptx.supports(compiler::CodegenRegion::SiluMul), "ptx SiluMul");
  check(ptx.supports(compiler::CodegenRegion::GeluMul), "ptx GeluMul");
  check(ptx.supports(compiler::CodegenRegion::RmsNormQuantizeQ8_1),
        "ptx RmsNormQuantizeQ8_1");
  check(ptx.supports(compiler::CodegenRegion::AddRmsNormQuantizeMmqQ8_1),
        "ptx AddRmsNormQuantizeMmqQ8_1");
  check(ptx.supports(compiler::CodegenRegion::RmsNormAdd), "ptx RmsNormAdd");
  check(ptx.supports(compiler::CodegenRegion::HeadsNormRopeCast),
        "ptx HeadsNormRopeCast");
  check(ptx.supports(compiler::CodegenRegion::SliceScale), "ptx SliceScale");
  check(!ptx.supports(compiler::CodegenRegion::AddResidual),
        "ptx rejects AddResidual");
  check(!ptx.supports(compiler::CodegenRegion::ScaleMul),
        "ptx rejects ScaleMul");

  check(spirv.supports(compiler::CodegenRegion::SiluMul), "spirv SiluMul");
  check(spirv.supports(compiler::CodegenRegion::GeluMul), "spirv GeluMul");
  check(spirv.supports(compiler::CodegenRegion::RmsNormAdd),
        "spirv RmsNormAdd");
  check(spirv.supports(compiler::CodegenRegion::AddResidual),
        "spirv AddResidual");
  check(spirv.supports(compiler::CodegenRegion::ScaleMul),
        "spirv ScaleMul");
  check(!spirv.supports(compiler::CodegenRegion::RmsNormQuantizeQ8_1),
        "spirv rejects RmsNormQuantizeQ8_1");
  check(!spirv.supports(compiler::CodegenRegion::AddRmsNormQuantizeMmqQ8_1),
        "spirv rejects AddRmsNormQuantizeMmqQ8_1");
  check(!spirv.supports(compiler::CodegenRegion::HeadsNormRopeCast),
        "spirv rejects HeadsNormRopeCast");
  check(!spirv.supports(compiler::CodegenRegion::SliceScale),
        "spirv rejects SliceScale");

  check(std::string(compiler::codegen_region_name(
            compiler::CodegenRegion::AddResidual)) == "add_residual",
        "region name AddResidual");
  check(ptx.version() == compiler::glue_codegen_version(),
        "ptx version identity");
  check(spirv.version() == compiler::spirv_glue_codegen_version(),
        "spirv version identity");
  check(compiler::CodegenTarget(compiler::CodegenBackend::PTX).version() ==
            compiler::glue_codegen_version(),
        "explicit backend ctor");
}

void testCodegenTargetPtx() {
  const compiler::CodegenTarget ptx = compiler::CodegenTarget::ptx();

  // Decode norm+quantize region at sm_86: pinned PTX 7.8, launch geometry.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::RmsNormQuantizeQ8_1;
    req.sm_arch = 86;
    auto res = ptx.generate(req);
    check(res.has_value(), "ptx generate RmsNormQuantizeQ8_1 lowers");
    if (res) {
      check(res->ptx.has_value() && !res->ptx->empty(), "ptx text present");
      check(!res->spirv.has_value(), "ptx result has no spirv words");
      check(res->backend == compiler::CodegenBackend::PTX, "ptx result backend");
      check(res->entry ==
                std::string(compiler::glue_kernel_entry(
                    compiler::GlueRegionKind::RmsNormQuantizeQ8_1)),
            "ptx entry matches backend entry");
      check(res->block_threads == compiler::kGlueBlockThreads,
            "ptx block threads");
      check(res->dynamic_shared_bytes == compiler::kGlueDynamicSharedBytes,
            "ptx dynamic shared bytes");
      check(res->codegen_version == compiler::glue_codegen_version(),
            "ptx result version");
      if (res->ptx) {
        const std::string &text = *res->ptx;
        check(text.find(".version 7.8") != std::string::npos,
              "ptx sm_86 pins .version 7.8");
        check(text.find(".target sm_86") != std::string::npos,
              "ptx sm_86 .target sm_86");
      }
    }
  }

  // SiluMul through the unified interface matches the direct generator.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::SiluMul;
    req.sm_arch = 86;
    auto res = ptx.generate(req);
    check(res.has_value(), "ptx generate SiluMul lowers");
    if (res) {
      auto direct = compiler::generate_glue_ptx(
          compiler::GlueRegionKind::SiluMul, 86, compiler::ReduceMode::F64,
          false);
      check(direct.has_value(), "direct SiluMul lowers");
      if (direct) check(res->ptx == direct, "ptx bytes match direct generator");
      check(res->entry ==
                std::string(compiler::glue_kernel_entry(
                    compiler::GlueRegionKind::SiluMul)),
            "ptx SiluMul entry");
      check(res->block_threads == compiler::kSiluMulBlockThreads,
            "ptx SiluMul block threads");
      check(res->dynamic_shared_bytes == 0,
            "ptx SiluMul no dynamic shared");
    }
  }

  // Unsupported region: no code, no crash.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::AddResidual;
    check(!ptx.generate(req).has_value(), "ptx rejects AddResidual generate");
    compiler::CodegenRequest req2;
    req2.region = compiler::CodegenRegion::ScaleMul;
    check(!ptx.generate(req2).has_value(), "ptx rejects ScaleMul generate");
  }

  // Garbage module text fails cleanly through the unified lowering entry.
  check(!ptx.lower_module("not mlir", false, "bad").has_value(),
        "ptx lower_module rejects garbage");
}

void testCodegenTargetSpirv() {
  const compiler::CodegenTarget spirv = compiler::CodegenTarget::spirv();

  // AddResidual at the runtime's 64-thread workgroup size.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::AddResidual;
    req.local_size_x = 64;
    auto res = spirv.generate(req);
    check(res.has_value(), "spirv generate AddResidual lowers");
    if (res) {
      check(res->spirv.has_value() && !res->spirv->empty(),
            "spirv words present");
      check(!res->ptx.has_value(), "spirv result has no ptx");
      check(res->backend == compiler::CodegenBackend::SPIRV,
            "spirv result backend");
      check(res->entry == "main", "spirv entry main");
      check(res->block_threads == 64, "spirv block threads 64");
      check(res->dynamic_shared_bytes == 0, "spirv no dynamic shared");
      check(res->codegen_version == compiler::spirv_glue_codegen_version(),
            "spirv result version");
      if (res->spirv && !res->spirv->empty()) {
        check((*res->spirv)[0] == 0x07230203u, "spirv magic number");
      }
    }
  }

  // SiluMul matches the direct generator; a different workgroup size changes
  // the module.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::SiluMul;
    req.local_size_x = 256;
    auto res = spirv.generate(req);
    check(res.has_value(), "spirv generate SiluMul lowers");
    if (res) {
      auto direct = compiler::generate_glue_spirv(
          compiler::SpirvGlueKind::SiluMul, 256);
      check(direct.has_value(), "direct spirv SiluMul lowers");
      if (direct) check(res->spirv == direct, "spirv words match direct");
      compiler::CodegenRequest other = req;
      other.local_size_x = 64;
      auto res64 = spirv.generate(other);
      check(res64.has_value(), "spirv SiluMul 64 lowers");
      if (res64 && res64->spirv)
        check(res64->spirv != res->spirv, "spirv local size changes module");
    }
  }

  // GeluMul and RmsNormAdd lower through the unified target.
  for (compiler::CodegenRegion region :
       {compiler::CodegenRegion::GeluMul, compiler::CodegenRegion::RmsNormAdd,
        compiler::CodegenRegion::ScaleMul}) {
    compiler::CodegenRequest req;
    req.region = region;
    req.local_size_x = 256;
    auto res = spirv.generate(req);
    check(res.has_value(),
          std::string("spirv generate ") +
              compiler::codegen_region_name(region) + " lowers");
    if (res && res->spirv && !res->spirv->empty())
      check((*res->spirv)[0] == 0x07230203u,
            std::string("spirv magic for ") +
                compiler::codegen_region_name(region));
  }

  // Unsupported regions and out-of-range workgroup size fail cleanly.
  {
    compiler::CodegenRequest req;
    req.region = compiler::CodegenRegion::RmsNormQuantizeQ8_1;
    check(!spirv.generate(req).has_value(),
          "spirv rejects RmsNormQuantizeQ8_1 generate");
    compiler::CodegenRequest bad = req;
    bad.region = compiler::CodegenRegion::SiluMul;
    bad.local_size_x = 0;
    check(!spirv.generate(bad).has_value(),
          "spirv rejects local_size_x=0");
    bad.local_size_x = 2048;
    check(!spirv.generate(bad).has_value(),
          "spirv rejects local_size_x=2048");
  }

  check(!spirv.lower_module("not mlir", false, "bad").has_value(),
        "spirv lower_module rejects garbage");
}

}  // namespace

int main() {
  testCostModelHardware();
  testCostModelEstimates();
  testDecodeWpChoice();
  testCostModelEnv();
  testCodegenTargetMatrix();
  testCodegenTargetPtx();
  testCodegenTargetSpirv();
  if (failures != 0) {
    std::cout << "cost model / codegen target: " << failures
              << " failure(s)\n";
    return 1;
  }
  std::cout << "cost model / codegen target: all checks passed\n";
  return 0;
}
