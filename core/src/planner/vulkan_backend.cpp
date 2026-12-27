// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

#include "vulkan_backend.h"

#include <cctype>
#include <cstdlib>

#include <sonicboom/quant/quantized_matmul.h>

#include "vulkan/vk_context.h"

namespace sonicboom::vulkan {

namespace {

std::string backend_from_env() {
  const char* raw = std::getenv("SONICBOOM_BACKEND");
  if (!raw) return "auto";
  std::string s(raw);
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out.empty() ? "auto" : out;
}

bool backend_fail(std::string* error, const std::string& msg) {
  if (error) *error = msg;
  return false;
}

}  // namespace

bool vulkan_runtime_available() noexcept {
  try {
    return vulkan_available();
  } catch (...) {
    return false;
  }
}

bool selected_backend(BackendChoice* out, std::string* error) {
  if (!out) return backend_fail(error, "selected_backend: null output");
  if (error) error->clear();
  const std::string mode = backend_from_env();
  const bool cuda_ok = quant::cuda_available();
  const bool vk_ok = vulkan_runtime_available();
  if (mode == "auto") {
    if (cuda_ok) {
      *out = BackendChoice::Cuda;
    } else if (vk_ok) {
      *out = BackendChoice::Vulkan;
    } else {
      *out = BackendChoice::Cpu;
    }
    return true;
  }
  if (mode == "cuda") {
    if (!cuda_ok)
      return backend_fail(error,
                          "SONICBOOM_BACKEND=cuda but CUDA is not available in "
                          "this build or machine");
    *out = BackendChoice::Cuda;
    return true;
  }
  if (mode == "vulkan") {
    if (!vk_ok) {
      std::string why;
      try {
        why = VkContext::get().last_error();
      } catch (...) {
      }
      return backend_fail(error,
                          std::string("SONICBOOM_BACKEND=vulkan but Vulkan is "
                                      "not available") +
                              (why.empty() ? std::string() : ": " + why));
    }
    *out = BackendChoice::Vulkan;
    return true;
  }
  if (mode == "cpu") {
    *out = BackendChoice::Cpu;
    return true;
  }
  return backend_fail(error, "invalid SONICBOOM_BACKEND value '" + mode +
                                 "' (expected auto|cuda|vulkan|cpu)");
}

}  // namespace sonicboom::vulkan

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
