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

// Internal boundary between the host WanVae implementation (wan_vae.cpp, CPU
// reference + weight store) and the CUDA executor (wan_vae_cuda.cpp).

#include <sonicboom/model/wan_vae.h>

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "wan_vae_layout.h"

namespace sonicboom::wan::detail {

struct TensorView {
  const float* data = nullptr;
  std::vector<int64_t> shape;
};

using TensorMap = std::unordered_map<std::string, TensorView>;

struct CudaVaeState;  // opaque, defined in wan_vae_cuda.cpp

#ifdef SONICBOOM_USE_CUDA
bool cuda_vae_available() noexcept;
CudaVaeState* cuda_vae_create(const WanVaeConfig& cfg,
                              const vae_layout::Network& net,
                              const TensorMap& tensors,
                              const std::vector<float>& mean,
                              const std::vector<float>& stdv,
                              std::string* error);
void cuda_vae_destroy(CudaVaeState* st);
void cuda_vae_release_device(CudaVaeState* st);
void cuda_vae_release_workspace(CudaVaeState* st);
bool cuda_vae_device_resident(const CudaVaeState* st) noexcept;
int64_t cuda_vae_device_weight_bytes(const CudaVaeState* st) noexcept;
bool cuda_vae_ensure_device_resident(CudaVaeState* st, std::string* error);
bool cuda_vae_encode(CudaVaeState* st, std::span<const float> image,
                     int64_t height, int64_t width, std::span<float> mu,
                     WanVaeStats& stats, std::string* error);
bool cuda_vae_encode_video(CudaVaeState* st, std::span<const float> video,
                           int64_t frames, int64_t height, int64_t width,
                           std::span<float> mu, WanVaeStats& stats,
                           std::string* error);
bool cuda_vae_decode(CudaVaeState* st, std::span<const float> latent,
                     int64_t f_lat, int64_t h_lat, int64_t w_lat,
                     std::span<float> out, WanVaeStats& stats,
                     std::string* error);
#endif

}  // namespace sonicboom::wan::detail
