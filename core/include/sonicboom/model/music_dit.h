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

// Flow-Matching DiT runtime for music latent generation (Layer 2, float32).
//
// The DiT maps a continuous latent [T_frames, 128] at 25 Hz conditioned on a
// per-frame conditioning stream [T_frames, cond_dim] and a flow time t in
// [0, 1] to a velocity field of the same latent shape. Sampling integrates
// the probability-flow ODE from t = 1 (noise) to t = 0 (data) with an Euler or
// midpoint solver, optional classifier-free guidance and sliding-window
// overlap conditioning (a prefix of the window is pinned to the previous
// window's latent after every ODE step).
//
// No CUDA/Vulkan types appear in this header: CPU is always available and
// CUDA/Vulkan are selected per call through MusicAudioBackend.

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "sonicboom/model/music_audio_decoder.h"

namespace sonicboom::model {

enum class MusicOdeSolver : uint8_t { Euler = 0, Midpoint = 1 };

struct MusicDitConfig {
  uint32_t latent_channels = 128;
  uint32_t hidden_size = 32;
  uint32_t num_layers = 2;
  uint32_t num_heads = 2;
  uint32_t head_dim = 16;
  uint32_t ffn_dim = 64;
  uint32_t cond_dim = 128;
  uint32_t time_dim = 32;
  float rms_eps = 1e-6f;
  uint32_t max_window_frames = 768;
};

std::expected<void, std::string> validateMusicDitConfig(
    const MusicDitConfig& config);

// One DiT transformer block. Linear weights are row-major [out_dim, in_dim]
// so y = x * W^T matches the shared GEMM primitives:
//   wqkv [3*hidden, hidden] = stacked [wq; wk; wv],
//   wo [hidden, hidden],
//   w_gate/w_up [ffn_dim, hidden], w_down [hidden, ffn_dim].
struct MusicDitLayerWeights {
  std::vector<float> norm1;   // [hidden]
  std::vector<float> wqkv;    // [3*hidden, hidden]
  std::vector<float> wo;      // [hidden, hidden]
  std::vector<float> norm2;   // [hidden]
  std::vector<float> w_gate;  // [ffn_dim, hidden]
  std::vector<float> w_up;    // [ffn_dim, hidden]
  std::vector<float> w_down;  // [hidden, ffn_dim]
};

struct MusicDitWeights {
  std::vector<float> x_proj;    // [hidden, latent]
  std::vector<float> cond_proj; // [hidden, cond_dim]
  std::vector<float> time_w1;   // [hidden, time_dim]
  std::vector<float> time_w2;   // [hidden, hidden]
  std::vector<float> out_norm;  // [hidden]
  std::vector<float> out_proj;  // [latent, hidden]
  std::vector<MusicDitLayerWeights> layers;
};

std::expected<void, std::string> validateMusicDitWeights(
    const MusicDitConfig& config, const MusicDitWeights& weights);

// Deterministic synthetic weights (seeded SplitMix64), for correctness tests
// and real-shape runtime timing without downloaded weights.
std::expected<MusicDitWeights, std::string> makeSyntheticMusicDitWeights(
    const MusicDitConfig& config, uint64_t seed);

// Deterministic unit-variance-ish latent noise [frames, channels] from
// SplitMix64 (Box-Muller), clamped to [-4, 4].
std::vector<float> makeMusicNoise(uint32_t frames, uint32_t channels,
                                  uint64_t seed);

class MusicDit {
 public:
  static std::expected<std::unique_ptr<MusicDit>, std::string> create(
      MusicDitConfig config, MusicDitWeights weights);

  ~MusicDit();
  MusicDit(const MusicDit&) = delete;
  MusicDit& operator=(const MusicDit&) = delete;

  const MusicDitConfig& config() const;
  const MusicDitWeights& weights() const;

  // One velocity-field evaluation at flow time t. `latent` is
  // [frames, latent_channels], `cond` is [frames, cond_dim], `out` receives
  // [frames, latent_channels].
  bool velocity(const std::vector<float>& latent,
                const std::vector<float>& cond, uint32_t frames, float t,
                MusicAudioBackend backend, std::vector<float>* out,
                std::string* error = nullptr);

  // Integrates the flow ODE from noise (t = 1) to data (t = 0).
  //  - steps in [1, 256]
  //  - overlap_frames <= frames; the first overlap_frames rows are pinned to
  //    `overlap_latent` [overlap_frames, latent_channels] after initialization
  //    and after every ODE step (empty overlap_latent means no pinning)
  //  - cfg_strength != 1 runs an unconditional branch with `uncond_cond`
  //    (empty => zeros) and combines v = v_u + cfg * (v_c - v_u).
  bool sample(const std::vector<float>& noise,
              const std::vector<float>& cond, uint32_t frames,
              uint32_t overlap_frames,
              const std::vector<float>& overlap_latent, uint32_t steps,
              MusicOdeSolver solver, float cfg_strength,
              const std::vector<float>& uncond_cond,
              MusicAudioBackend backend, std::vector<float>* out,
              std::string* error = nullptr);

 private:
  struct Impl;
  explicit MusicDit(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::model
