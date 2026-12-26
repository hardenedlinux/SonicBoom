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

// Portable Vulkan Ming-3.0-TTS executor. Layer 2: plain C++ types only; no
// Vulkan headers are exposed here. Implementation lives in vk_ming_tts.cpp
// behind the Vulkan boundary.

#include <sonicboom/model/ming_tts.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::vulkan {

class VkMingTts {
 public:
  static std::unique_ptr<VkMingTts> load(const std::string& model_dir,
                                         std::string* error);
  ~VkMingTts();
  VkMingTts(const VkMingTts&) = delete;
  VkMingTts& operator=(const VkMingTts&) = delete;

  int sample_rate() const { return sample_rate_; }

  bool synthesize(const sonicboom::model::MingTtsOptions& options,
                  std::vector<float>* wav, std::string* error);

 private:
  struct Impl;
  explicit VkMingTts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  int sample_rate_ = 44100;
};

// True when model_dir holds a Ming-3.0-TTS dense checkpoint.
bool vk_is_ming_tts_model_dir(const std::string& model_dir);

}  // namespace sonicboom::vulkan
