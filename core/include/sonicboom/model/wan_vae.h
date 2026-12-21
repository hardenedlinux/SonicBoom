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

// Causal 3D VAE for the Wan2.2 model family: the Wan2.2-TI2V-5B 48-channel
// VAE (patch 2, 16x spatial scale) and the Wan2.1 16-channel VAE used by
// Wan2.2-T2V-A14B (patch 1, 8x spatial scale). The variant is auto-detected
// from the weight shapes. The decoder is chunked temporally (one latent frame
// per chunk, causal feature caches across chunks) and tiled spatially on CUDA
// so that 480p/720p decode stays within a small device workspace. The CPU
// path is a direct f32 transcription of the references (untiled, exact
// chunk/cache semantics) and serves as the numeric reference for the fp16
// CUDA path.
//
// Latent convention: decode() takes the DiT-space (normalized) latent and
// applies z*std + mean internally; encode() returns the normalized mu,
// (raw_mu - mean)/std, matching WanVAE_::encode/decode.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::wan {

struct WanVaeConfig {
  int64_t dim = 160;   // encoder base channels (c_dim)
  int64_t dec_dim = 256;
  int64_t z_dim = 48;
  // RGB patch size: 2 (Wan2.2 5B, 12-channel patchify) or 1 (Wan2.1
  // 16-channel, direct 3-channel input). 0 = auto-detect from weights
  // (z_dim fallback: 16 -> 1, otherwise 2).
  int64_t patch = 0;
  std::vector<int64_t> dim_mult{1, 2, 4, 4};
  int64_t num_res_blocks = 2;
  // Encoder temporal downsample flags, one per encoder stage (the trailing
  // false of the reference len(dim_mult) list is implicit). The decoder's
  // temporal upsample list is this vector reversed, padded with false.
  std::vector<int32_t> temperal_downsample{0, 1, 1};
  bool use_cuda = true;
  // Spatial tiling grid, in latent cells: tile_rows x tile_cols tiles.
  // 0 = auto (smallest grid whose per-tile high-resolution cache fits
  // tile_cache_budget_bytes).
  int64_t tile_rows = 0;
  int64_t tile_cols = 0;
  int64_t tile_cache_budget_bytes = 512ll * 1024 * 1024;
  // Latent normalization. Empty: the Wan2.2 48-channel constants when
  // z_dim == 48, the Wan2.1 16-channel constants when z_dim == 16,
  // otherwise mean 0 / std 1 (synthetic tests).
  std::vector<float> latent_mean;
  std::vector<float> latent_std;
};

struct WanVaeTensor {
  std::vector<int64_t> shape;
  std::vector<float> data;  // row-major f32, PyTorch layout
};

struct WanVaeStats {
  double encode_seconds = 0.0;
  double decode_seconds = 0.0;
  int64_t tile_count = 0;    // decoder spatial tiles (1 = untiled)
  int64_t tile_frames = 0;   // frames produced by the tiled high-res path
  int64_t peak_device_bytes = 0;
  bool cuda = false;
};

// True when a usable CUDA device is present.
bool vae_cuda_available() noexcept;

class WanVae {
 public:
  static std::expected<std::unique_ptr<WanVae>, std::string> load(
      const std::filesystem::path& path, WanVaeConfig config = {});
  static std::expected<std::unique_ptr<WanVae>, std::string> from_tensors(
      std::vector<std::pair<std::string, WanVaeTensor>> tensors,
      WanVaeConfig config = {});

  WanVae(const WanVae&) = delete;
  WanVae& operator=(const WanVae&) = delete;
  ~WanVae();

  const WanVaeConfig& config() const noexcept;
  // Output pixels per latent cell: 8 (patch 1, Wan2.1) or 16 (patch 2).
  int64_t spatial_scale() const noexcept;
  bool uses_cuda() const noexcept;
  // Total f32 parameter bytes (host representation).
  int64_t weight_bytes() const noexcept;

  // Device lifecycle: release_device frees the fp16 host mirror's device
  // copies and all persistent device state; ensure_device_resident uploads
  // the high-resolution resident weights; release_workspace frees scratch.
  void release_device();
  void release_workspace();
  bool device_resident() const noexcept;
  int64_t device_weight_bytes() const noexcept;
  std::expected<void, std::string> ensure_device_resident();

  // latent: [z_dim, f_lat, h_lat, w_lat] normalized latent, row-major f32.
  // Returns the video [3, 4*f_lat - 3, spatial_scale()*h_lat,
  // spatial_scale()*w_lat] f32 clamped to [-1, 1].
  std::expected<std::vector<float>, std::string> decode(
      std::span<const float> latent, int64_t f_lat, int64_t h_lat,
      int64_t w_lat);

  // image: [3, 1, height, width] f32 in [-1, 1]; height/width must be
  // multiples of spatial_scale(). Returns the normalized mu
  // [z_dim, 1, h/spatial_scale(), w/spatial_scale()].
  std::expected<std::vector<float>, std::string> encode(
      std::span<const float> image, int64_t height, int64_t width);

  // video: [3, frames, height, width] f32 in [-1, 1] (channel-major);
  // frames must be 1 mod 4, height/width multiples of spatial_scale().
  // Encodes with the reference chunked causal flow (chunks of 1, 4, 4, ...
  // frames sharing the feature caches) and returns the normalized mu
  // [z_dim, 1 + (frames-1)/4, height/spatial_scale(),
  //  width/spatial_scale()].
  std::expected<std::vector<float>, std::string> encode_video(
      std::span<const float> video, int64_t frames, int64_t height,
      int64_t width);

  WanVaeStats last_stats() const noexcept;

 private:
  struct Impl;
  explicit WanVae(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
