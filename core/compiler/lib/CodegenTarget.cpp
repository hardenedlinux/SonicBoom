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

#include <sonicboom/compiler/CodegenTarget.h>

#include <sonicboom/compiler/GlueCodegen.h>
#include <sonicboom/compiler/SpirvGlueCodegen.h>

namespace sonicboom::compiler {
namespace {

std::optional<GlueRegionKind> ptx_kind(CodegenRegion region) {
  switch (region) {
  case CodegenRegion::RmsNormQuantizeQ8_1:
    return GlueRegionKind::RmsNormQuantizeQ8_1;
  case CodegenRegion::AddRmsNormQuantizeMmqQ8_1:
    return GlueRegionKind::AddRmsNormQuantizeMmqQ8_1;
  case CodegenRegion::RmsNormAdd:
    return GlueRegionKind::RmsNormAdd;
  case CodegenRegion::HeadsNormRopeCast:
    return GlueRegionKind::HeadsNormRopeCast;
  case CodegenRegion::SliceScale:
    return GlueRegionKind::SliceScale;
  case CodegenRegion::GeluMul:
    return GlueRegionKind::GeluMul;
  case CodegenRegion::SiluMul:
    return GlueRegionKind::SiluMul;
  case CodegenRegion::AddResidual:
  case CodegenRegion::ScaleMul:
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<SpirvGlueKind> spirv_kind(CodegenRegion region) {
  switch (region) {
  case CodegenRegion::SiluMul:
    return SpirvGlueKind::SiluMul;
  case CodegenRegion::GeluMul:
    return SpirvGlueKind::GeluMul;
  case CodegenRegion::RmsNormAdd:
    return SpirvGlueKind::RmsNormAdd;
  case CodegenRegion::AddResidual:
    return SpirvGlueKind::AddResidual;
  case CodegenRegion::ScaleMul:
    return SpirvGlueKind::ScaleMul;
  case CodegenRegion::RmsNormQuantizeQ8_1:
  case CodegenRegion::AddRmsNormQuantizeMmqQ8_1:
  case CodegenRegion::HeadsNormRopeCast:
  case CodegenRegion::SliceScale:
    return std::nullopt;
  }
  return std::nullopt;
}

int ptx_block_threads(GlueRegionKind kind) {
  switch (kind) {
  case GlueRegionKind::RmsNormQuantizeQ8_1:
    return kGlueBlockThreads;
  case GlueRegionKind::AddRmsNormQuantizeMmqQ8_1:
    return kAddRmsNormBlockThreads;
  case GlueRegionKind::RmsNormAdd:
    return kRmsNormAddBlockThreads;
  case GlueRegionKind::HeadsNormRopeCast:
    return kHeadsNormRopeCastBlockThreads;
  case GlueRegionKind::SliceScale:
    return kSliceScaleBlockThreads;
  case GlueRegionKind::GeluMul:
    return kGeluMulBlockThreads;
  case GlueRegionKind::SiluMul:
    return kSiluMulBlockThreads;
  }
  return 0;
}

int ptx_shared_bytes(GlueRegionKind kind) {
  switch (kind) {
  case GlueRegionKind::RmsNormQuantizeQ8_1:
    return kGlueDynamicSharedBytes;
  case GlueRegionKind::AddRmsNormQuantizeMmqQ8_1:
    return kAddRmsNormSharedBytes;
  case GlueRegionKind::RmsNormAdd:
    return kRmsNormAddSharedBytes;
  case GlueRegionKind::HeadsNormRopeCast:
    return kHeadsNormRopeCastSharedBytes;
  case GlueRegionKind::SliceScale:
  case GlueRegionKind::GeluMul:
  case GlueRegionKind::SiluMul:
    return 0;
  }
  return 0;
}

} // namespace

const char *codegen_region_name(CodegenRegion region) noexcept {
  switch (region) {
  case CodegenRegion::SiluMul:
    return "silu_mul";
  case CodegenRegion::GeluMul:
    return "gelu_mul";
  case CodegenRegion::RmsNormQuantizeQ8_1:
    return "rms_norm_quantize_q8_1";
  case CodegenRegion::AddRmsNormQuantizeMmqQ8_1:
    return "add_rms_norm_quantize_mmq_q8_1";
  case CodegenRegion::RmsNormAdd:
    return "rms_norm_add";
  case CodegenRegion::AddResidual:
    return "add_residual";
  case CodegenRegion::ScaleMul:
    return "scale_mul";
  case CodegenRegion::HeadsNormRopeCast:
    return "heads_norm_rope_cast";
  case CodegenRegion::SliceScale:
    return "slice_scale";
  }
  return "unknown";
}

const char *CodegenTarget::name() const noexcept {
  return backend_ == CodegenBackend::PTX ? "ptx" : "spirv";
}

bool CodegenTarget::supports(CodegenRegion region) const noexcept {
  if (backend_ == CodegenBackend::PTX) return ptx_kind(region).has_value();
  return spirv_kind(region).has_value();
}

std::optional<CodegenResult>
CodegenTarget::generate(const CodegenRequest &req) const {
  CodegenResult res;
  res.backend = backend_;
  res.region = req.region;
  res.codegen_version = version();
  if (backend_ == CodegenBackend::PTX) {
    const auto kind = ptx_kind(req.region);
    if (!kind) return std::nullopt;
    auto ptx = generate_glue_ptx(*kind, req.sm_arch, req.mode, req.kv_f16);
    if (!ptx) return std::nullopt;
    res.ptx = std::move(*ptx);
    res.entry = glue_kernel_entry(*kind);
    res.block_threads = ptx_block_threads(*kind);
    res.dynamic_shared_bytes = ptx_shared_bytes(*kind);
    return res;
  }
  const auto kind = spirv_kind(req.region);
  if (!kind) return std::nullopt;
  auto words = generate_glue_spirv(*kind, req.local_size_x);
  if (!words) return std::nullopt;
  res.spirv = std::move(*words);
  res.entry = "main";
  res.block_threads = static_cast<int>(req.local_size_x);
  res.dynamic_shared_bytes = 0;
  return res;
}

std::optional<CodegenResult>
CodegenTarget::lower_module(std::string_view mlir_text, bool link_libdevice,
                            std::string_view what) const {
  CodegenResult res;
  res.backend = backend_;
  res.codegen_version = version();
  if (backend_ == CodegenBackend::PTX) {
    auto ptx = lower_gpu_module_to_ptx(mlir_text, link_libdevice, what);
    if (!ptx) return std::nullopt;
    res.ptx = std::move(*ptx);
    return res;
  }
  auto words = lower_gpu_module_to_spirv(mlir_text, what);
  if (!words) return std::nullopt;
  res.spirv = std::move(*words);
  return res;
}

std::string CodegenTarget::version() const {
  return backend_ == CodegenBackend::PTX ? glue_codegen_version()
                                         : spirv_glue_codegen_version();
}

} // namespace sonicboom::compiler
