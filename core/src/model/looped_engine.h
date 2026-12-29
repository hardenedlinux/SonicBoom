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

// Internal device-backend interface for the Looped Transformer. The CPU path
// lives in looped_transformer.cpp; CUDA and Vulkan implement this interface
// (looped_transformer_kernels.cu, vk_looped_transformer.cpp). No CUDA or
// Vulkan types cross this header.

#include "sonicboom/model/looped_transformer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model::detail {

class LoopedBackend {
 public:
  virtual ~LoopedBackend() = default;
  // hidden_in / hidden_out are [tokens, hidden]. Updates `state` in place.
  virtual bool forward(uint32_t tokens, const std::vector<float>& hidden_in,
                       std::vector<float>* hidden_out,
                       LoopedTransformerState* state, std::string* error) = 0;
  // Device address of the physical layer's first uploaded weight buffer.
  virtual uint64_t weight_handle(uint32_t physical_slot) const = 0;
  // Device address of a logical state slot's primary buffer (0 if unused).
  virtual uint64_t state_handle(uint32_t logical_slot) const = 0;
};

std::unique_ptr<LoopedBackend> create_cuda_looped_backend(
    const LoopedTransformerConfig& config, const LoopedSlotMap& map,
    uint32_t hidden, const std::vector<LoopedLayerWeights>& layers,
    std::string* error);

std::unique_ptr<LoopedBackend> create_vulkan_looped_backend(
    const LoopedTransformerConfig& config, const LoopedSlotMap& map,
    uint32_t hidden, const std::vector<LoopedLayerWeights>& layers,
    std::string* error);

}  // namespace sonicboom::model::detail
