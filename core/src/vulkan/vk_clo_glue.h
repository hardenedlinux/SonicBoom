// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Cross-backend CLO runtime half for the Vulkan glue kernels: compiles the
// MLIR SPIR-V glue kernels once per process (with an on-disk SPIR-V cache),
// registers them with VkContext, and maps the embedded shader names the Vulkan
// LLM runtime dispatches to the registered CLO modules when active.
//
// Env: SONICBOOM_VK_CLO=auto|on|off (default auto).
//   off  -> always use the embedded GLSL shaders.
//   auto -> use CLO SPIR-V kernels when they compile and register; silently
//           fall back per kernel to the embedded shader otherwise.
//   on   -> use CLO SPIR-V kernels, print the active kernels to stderr once,
//           and fail loudly if a requested kernel cannot compile/register.

#pragma once

#include <cstdint>
#include <string>

namespace sonicboom::vulkan {

class VkContext;

// Prepare/register the glue kernels for the current SONICBOOM_VK_CLO mode.
// Returns false (with `error` filled) only in `on` mode when a requested
// kernel failed to compile or register; `auto` never fails.
bool vk_clo_prewarm(VkContext& ctx, std::string* error);

// Resolve the shader name a dispatch should use for `shader` at `local_size`.
// Returns a registered CLO module name when active for this context, else
// `shader` unchanged.
const char* vk_clo_resolve(VkContext& ctx, const char* shader,
                           uint32_t local_size);

}  // namespace sonicboom::vulkan
