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

// Internal device-backend interface for the Flow-Matching music DiT. The CPU
// reference lives in music_dit.cpp; the CUDA backend lives in
// music_dit_cuda.cpp and the Vulkan backend in src/vulkan/vk_music_dit.cpp so
// no device headers leak here.

#include "sonicboom/model/music_dit.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model::detail {

class MusicDitBackend {
 public:
  virtual ~MusicDitBackend() = default;
  // latent [frames, latent_channels], cond [frames, cond_dim],
  // time_bias [hidden] -> out [frames, latent_channels].
  virtual bool velocity(const std::vector<float>& latent,
                        const std::vector<float>& cond,
                        const std::vector<float>& time_bias, uint32_t frames,
                        std::vector<float>* out, std::string* error) = 0;
};

std::unique_ptr<MusicDitBackend> create_cuda_music_dit_backend(
    const MusicDitConfig& config, const MusicDitWeights& weights,
    std::string* error);

std::unique_ptr<MusicDitBackend> create_vulkan_music_dit_backend(
    const MusicDitConfig& config, const MusicDitWeights& weights,
    std::string* error);

// Device memory accounting used by the music pipeline statistics:
// CUDA returns currently used device bytes (cudaMemGetInfo delta since the
// first call is not tracked here; the raw used value is reported), Vulkan
// returns the context allocator's peak bytes. CPU returns 0.
uint64_t music_backend_peak_bytes(
    ::sonicboom::model::MusicAudioBackend backend);

// Implemented in src/vulkan/vk_music_audio.cpp.
uint64_t vulkan_music_peak_bytes();

}  // namespace sonicboom::model::detail
