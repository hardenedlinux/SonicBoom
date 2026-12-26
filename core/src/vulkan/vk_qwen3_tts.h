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

// Portable Vulkan Qwen3-TTS-12Hz CustomVoice executor. Layer 2: plain C++
// types only; no Vulkan headers are exposed here. Implementation lives in
// vk_qwen3_tts.cpp behind the Vulkan boundary.

#include <sonicboom/model/qwen3_tts.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::vulkan {

class VkQwen3Tts {
 public:
  static std::unique_ptr<VkQwen3Tts> load(const std::string& model_dir,
                                          std::string* error);
  ~VkQwen3Tts();
  VkQwen3Tts(const VkQwen3Tts&) = delete;
  VkQwen3Tts& operator=(const VkQwen3Tts&) = delete;

  int sample_rate() const { return sample_rate_; }

  bool synthesize(const sonicboom::model::Qwen3TtsOptions& options,
                  std::vector<float>* wav, std::string* error);

 private:
  struct Impl;
  explicit VkQwen3Tts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  int sample_rate_ = 24000;
};

// True when model_dir holds a Qwen3-TTS CustomVoice checkpoint.
bool vk_is_qwen3_tts_model_dir(const std::string& model_dir);

}  // namespace sonicboom::vulkan
