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

// Internal device-backend interface for the 48 kHz music audio decoder. The
// CPU reference lives in music_audio_decoder.cpp; the Vulkan implementation
// lives in src/vulkan/vk_music_audio.cpp so no Vulkan headers leak here.

#include "sonicboom/model/music_audio_decoder.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model::detail {

class MusicAudioBackend {
 public:
  virtual ~MusicAudioBackend() = default;
  // latent [frames, 128] row-major -> planar pcm [2, frames * 1920].
  virtual bool decode(const std::vector<float>& latent, uint32_t frames,
                      std::vector<float>* pcm, std::string* error) = 0;
};

std::unique_ptr<MusicAudioBackend> create_cuda_music_audio_backend(
    const MusicAudioDecoderWeights& weights, std::string* error);

std::unique_ptr<MusicAudioBackend> create_vulkan_music_audio_backend(
    const MusicAudioDecoderWeights& weights, std::string* error);

}  // namespace sonicboom::model::detail
