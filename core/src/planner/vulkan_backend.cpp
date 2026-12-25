// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

#include "vulkan_backend.h"

#include "vulkan/vk_context.h"

namespace sonicboom::planner {

std::expected<std::vector<TensorValue>, RuntimeError> VulkanBackend::execute(
    const TaskDesc& task, const std::vector<TensorValue>& inputs) {
  (void)task;
  (void)inputs;
  const auto& vk = sonicboom::vulkan::VkContext::get();
  if (!vk.ok()) {
    return std::unexpected(RuntimeError(
        RuntimeErrorCode::BackendFailure,
        "Vulkan backend unavailable: " + vk.last_error(),
        Phase::Execution));
  }
  // The dense LLM path drives the Vulkan compute runtime directly from the C
  // API session; planner-level operator kernels are not registered here yet.
  return std::unexpected(RuntimeError(
      RuntimeErrorCode::BackendFailure,
      "Vulkan backend compute runtime is available (" +
          vk.info().name +
          "), but no planner operator kernels are registered; route this task "
          "to the CPU reference instead",
      Phase::Execution));
}

}  // namespace sonicboom::planner
