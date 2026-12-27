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

// Cross-backend CLO glue codegen: MLIR -> SPIR-V (Vulkan 1.2 compute).
//
// The same fused glue regions the CUDA path emits through NVVM/PTX are emitted
// here as a SPIR-V dialect module and serialized in-process to SPIR-V words
// (no glslc at runtime). The generated modules are portable SPIR-V 1.3 with
// the Shader capability only (plus GroupNonUniform/GroupNonUniformArithmetic
// for the reduction kernel), no warp-32 assumptions, and no 8/16-bit storage
// or cooperative matrix extensions. They match the Vulkan runtime's descriptor
// and push-constant ABI (descriptor_set 0, storage buffer bindings 0..K-1,
// push constant block at the same offsets as the embedded GLSL shaders).
//
// The runtime half (core/src/vulkan/vk_clo_glue) compiles each requested
// kernel once per process, caches the SPIR-V under
// ~/.cache/sonicboom/kernels/, and registers it with VkContext.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sonicboom::compiler {

// The Vulkan glue kernels with an MLIR SPIR-V generator. Names match the
// embedded GLSL shader names the Vulkan LLM runtime dispatches.
enum class SpirvGlueKind {
  SiluMul,      // silu_mul:     out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
  GeluMul,      // gelu_mul:     out[i] = gelu_fp16(gate[i]) * up[i]
  RmsNormAdd,   // rmsnorm_add:  fused row RMS-norm / residual / scale / two-norm
  AddResidual,  // add_residual: out[i] = a[i] + b[i]
  ScaleMul,     // scale_mul:    out[i] = a[i] * scale
};

// Build, serialize and validate one glue kernel for `local_size_x` threads per
// workgroup. Returns the SPIR-V binary words, or nullopt (after printing the
// diagnostic to stderr) when parsing/serialization fails. `local_size_x` is a
// power of two in [1, 1024]; the runtime must launch with the same value.
std::optional<std::vector<uint32_t>> generate_glue_spirv(
    SpirvGlueKind kind, uint32_t local_size_x = 256);

// Lower a `gpu.module`-style MLIR module (gpu.module with a
// `spirv.target_env` attribute on the parent module) to SPIR-V through the
// convert-gpu-to-spirv pass and the SPIR-V dialect transforms, then serialize
// it to words. Used by the generated-kernel CLO path; `what` names the region
// in diagnostics.
std::optional<std::vector<uint32_t>> lower_gpu_module_to_spirv(
    std::string_view mlir_text, std::string_view what);

// Stable version string folded into the kernel disk-cache file name.
std::string spirv_glue_codegen_version();

}  // namespace sonicboom::compiler
