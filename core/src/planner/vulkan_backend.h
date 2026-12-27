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

// Vulkan backend adapter. It implements the `Backend` interface
// (core/include/sonicboom/planner/backend.h) while the dense LLM execution path
// uses the Vulkan compute runtime directly through the C API session. Planner
// operator kernels are not registered here yet, so planner tasks routed to this
// backend fail with BackendFailure and fall back to the CPU reference.
//
// It deliberately lives under core/src/ (internal), not the public Layer 2 tree;
// its declaration is not part of the stable runtime interface.

#include <sonicboom/planner/backend.h>

#include <string>

namespace sonicboom::vulkan {

// Backend selected for the dense LLM session path via SONICBOOM_BACKEND:
//   auto   -> CUDA (built and available) -> Vulkan (built and available) -> CPU
//   cuda   -> CUDA; fails if unavailable
//   vulkan -> Vulkan; fails if unavailable
//   cpu    -> CPU
enum class BackendChoice { Cpu, Cuda, Vulkan };

// True when the Vulkan compute runtime is built and usable on this machine.
// Unlike selected_backend() this does not consult SONICBOOM_BACKEND.
bool vulkan_runtime_available() noexcept;

// Resolve SONICBOOM_BACKEND. Returns false and sets *error for an invalid value
// or a forced backend that is not available in this build/machine.
bool selected_backend(BackendChoice* out, std::string* error = nullptr);

}  // namespace sonicboom::vulkan

namespace sonicboom::planner {

class VulkanBackend : public Backend {
public:
  VulkanBackend() = default;

  // Vulkan is a GPU-class accelerator, distinct from the CPU and the CUDA GPU.
  DeviceKind kind() const noexcept override { return DeviceKind::Accelerator; }

  // Zero ops: every task fails with BackendFailure, which the caller treats as
  // "not supported here" and falls back to the CPU reference (SonicBackend).
  // A real implementation would dispatch to the device kernels registered for
  // each OpKind; the stub registers none.
  std::expected<std::vector<TensorValue>, RuntimeError> execute(
      const TaskDesc& task, const std::vector<TensorValue>& inputs) override;
};

} // namespace sonicboom::planner
