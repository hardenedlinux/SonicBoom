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

// PTX ISA version pinning: every NVVM codegen carries an explicit `features`
// subtarget feature on its `#nvvm.target` so the emitted PTX `.version` is
// pinned per target SM (sm_86 -> 7.8, sm_89/sm_90 -> 8.0, sm_120 -> 8.7 the
// LLVM 23 minimum) instead of following the LLVM backend default. The test
// checks the shared helper's mapping and the `.version` / `.target` headers of
// the generated glue, dense GEMM, mmq_tc and attention PTX.

#include "sonicboom/compiler/AttentionCodegen.h"
#include "sonicboom/compiler/GemmCodegen.h"
#include "sonicboom/compiler/GlueCodegen.h"
#include "sonicboom/compiler/MmqTcCodegen.h"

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

// The `.version N.M` line of a PTX module, or empty when absent.
std::string ptx_version(const std::string &ptx) {
  const std::size_t at = ptx.find(".version ");
  if (at == std::string::npos) return {};
  const std::size_t end = ptx.find('\n', at);
  return ptx.substr(at + 9, end == std::string::npos ? end : end - at - 9);
}

void check_header(const std::string &ptx, const std::string &what,
                  const std::string &want_version, const std::string &chip) {
  check(!ptx.empty(), what + ": produced PTX");
  if (ptx.empty()) return;
  const std::string ver = ptx_version(ptx);
  check(ver == want_version,
        what + ": .version is " + ver + ", want " + want_version);
  check(ptx.find(".target " + chip) != std::string::npos,
        what + ": .target is " + chip);
}

}  // namespace

int main() {
  // The helper's pin per SM class. sm_86 and older keep 7.8; sm_89/sm_90 pin
  // 8.0; sm_100 pins 8.6; sm_120 needs LLVM 23's minimum 8.7.
  check(compiler::ptx_feature_for_sm(86) == "+ptx78", "ptx_feature sm_86");
  check(compiler::ptx_feature_for_sm(80) == "+ptx78", "ptx_feature sm_80");
  check(compiler::ptx_feature_for_sm(89) == "+ptx80", "ptx_feature sm_89");
  check(compiler::ptx_feature_for_sm(90) == "+ptx80", "ptx_feature sm_90");
  check(compiler::ptx_feature_for_sm(100) == "+ptx86", "ptx_feature sm_100");
  check(compiler::ptx_feature_for_sm(120) == "+ptx87", "ptx_feature sm_120");

  // The codegen version strings moved with the pinned feature, so cached PTX
  // from the unpinned generators is not reused.
  check(compiler::glue_codegen_version().find("-glue5") != std::string::npos,
        "glue_codegen_version bumped");
  check(compiler::attention_codegen_version().find("-attn23") !=
            std::string::npos,
        "attention_codegen_version bumped");
  check(compiler::dense_gemm_codegen_version().find("-gemm4") !=
            std::string::npos,
        "dense_gemm_codegen_version bumped");
  check(compiler::mmq_tc_codegen_version().find("-mmqtc2") !=
            std::string::npos,
        "mmq_tc_codegen_version bumped");

  struct Target {
    int sm;
    const char *chip;
    const char *version;
  };
  const Target targets[] = {
      {86, "sm_86", "7.8"},
      {89, "sm_89", "8.0"},
      {120, "sm_120", "8.7"},
  };

  for (const Target &t : targets) {
    // Glue region (no libdevice): rms_norm_quantize_q8_1.
    auto glue = compiler::generate_glue_ptx(
        compiler::GlueRegionKind::RmsNormQuantizeQ8_1, t.sm,
        compiler::ReduceMode::F64, false);
    check(glue.has_value(), std::string("glue sm_") + std::to_string(t.sm) +
                                " lowers");
    if (glue) {
      check_header(*glue, std::string("glue ") + t.chip, t.version, t.chip);
    }

    // Dense GEMM (no libdevice).
    compiler::DenseGemmShape gemm;  // defaults 64x64x64
    auto gemm_ptx = compiler::generate_dense_gemm_ptx(gemm, t.sm);
    check(gemm_ptx.has_value(),
          std::string("dense gemm sm_") + std::to_string(t.sm) + " lowers");
    if (gemm_ptx) {
      check_header(*gemm_ptx, std::string("gemm ") + t.chip, t.version,
                   t.chip);
    }

    // mmq_tc (no libdevice).
    compiler::MmqTcShape mmq;
    auto mmq_ptx = compiler::generate_mmq_tc_ptx(mmq, t.sm);
    check(mmq_ptx.has_value(),
          std::string("mmq_tc sm_") + std::to_string(t.sm) + " lowers");
    if (mmq_ptx) {
      check_header(*mmq_ptx, std::string("mmq_tc ") + t.chip, t.version,
                   t.chip);
    }

    // Attention needs libdevice for expf; when the toolkit is absent the
    // lowering returns nullopt and the header pin is covered by the others.
    compiler::AttentionShape attn;
    attn.head_dim = 64;
    attn.gqa = 1;
    attn.window_mask = false;
    attn.br = 64;
    attn.bc = 64;
    attn.dps = 1;
    auto attn_ptx = compiler::generate_attention_ptx(attn, t.sm);
    if (attn_ptx) {
      check_header(*attn_ptx, std::string("attention ") + t.chip, t.version,
                   t.chip);
    }
  }

  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "ptx target: all checks passed\n";
  return 0;
}
