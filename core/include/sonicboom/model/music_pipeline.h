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

// End-to-end music generation pipeline (Layer 2, float32):
//
//   Stage A  Looped Transformer music-token planner: prelude P + recurrent M
//            executed R passes + coda C (default 8 + 8x2 + 8 = 32 effective
//            layers, 24 physical layers), hybrid Gated DeltaNet + full
//            attention geometry (Qwen3.5-2B real-shape dims), 25 Hz
//            conditioning stream from the prompt and optional lyrics / ABC.
//   Stage B  16-step Flow-Matching DiT over the 128-channel 25 Hz latent,
//            Euler or midpoint ODE, optional classifier-free guidance,
//            768-frame (30.72 s) windows with 256-frame overlap conditioning.
//   Stage C  48 kHz stereo convolutional/iSTFT decoder (1920 samples/frame),
//            raised-cosine overlap-add streaming windows and optional WAV
//            output.
//
// Weights come either from an external ACE-Music-V1-Flash-style directory
// (config.json + model.safetensors / sharded index / model.gguf with the
// documented tensor names below) or from deterministic synthetic weights
// (synthetic_weights = true) for correctness tests and real-shape runtime
// timing without downloading weights. No model weights are embedded.
//
// External directory layout:
//   config.json:
//     hidden_size, prelude_layers, recurrent_layers, coda_layers,
//     num_hidden_layers, ffn_dim, attn_heads, attn_head_dim,
//     gdn_key_heads, gdn_value_heads, gdn_head_dim, gdn_kernel,
//     latent_channels, dit_hidden_size, dit_num_layers, dit_num_heads,
//     dit_head_dim, dit_ffn_dim, dit_cond_dim, dit_time_dim,
//     dit_max_window_frames, vocab_size, rms_eps (all optional keys default
//     to the pipeline config where a value is not present).
//   tensors (F32, row-major, [out, in] linear weights):
//     planner.embed [vocab_size, hidden]
//     planner.proj [cond_dim, hidden]
//     loop.layers.{i}.{attn_norm,ffn_norm,wq,wk,wv,wo,wqkv,w_beta,w_alpha,
//                      gdn_out,gdn_conv,gdn_dt,gdn_a,w_gate,w_up,w_down}
//     dit.x_proj [hidden, latent]
//     dit.cond_proj [hidden, cond_dim]
//     dit.time_w1 [hidden, time_dim]
//     dit.time_w2 [hidden, hidden]
//     dit.out_norm [hidden]
//     dit.out_proj [latent, hidden]
//     dit.layers.{i}.{norm1,wqkv,wo,norm2,w_gate,w_up,w_down}
//     decoder.{conv_weight,conv_bias,head_l_weight,head_l_bias,
//              head_r_weight,head_r_bias}

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "sonicboom/model/looped_transformer.h"
#include "sonicboom/model/music_audio_decoder.h"
#include "sonicboom/model/music_dit.h"

namespace sonicboom::model {

struct MusicPipelineConfig {
  // External weight directory when synthetic_weights is false.
  std::string model_dir;
  bool synthetic_weights = false;
  uint64_t synthetic_seed = 0x6d75736963506970ull;

  // Stage A. Defaults are the 8 + 8x2 + 8 reference loop geometry with small
  // smoke-test hidden dimensions; makeMusicRealShapeConfig() selects the
  // Qwen3.5-2B real-shape geometry.
  LoopedTransformerConfig loop;
  LoopedGeometry geometry = {64, 2, 32, 1, 2, 32, 4, 64, 1e-6f};
  uint32_t vocab_size = 256;

  // Stage B. Defaults are the smoke-test DiT dimensions.
  MusicDitConfig dit;
  uint32_t steps = 16;
  float cfg_strength = 1.0f;
  MusicOdeSolver solver = MusicOdeSolver::Midpoint;

  // Stage C and device selection.
  MusicAudioBackend backend = MusicAudioBackend::Cpu;
};

// Smoke config with deterministic synthetic weights: 8+8+8 loop at hidden 64
// (GDN head dim 32 so CUDA and Vulkan GDN scans run at the same shape),
// 2-layer hidden-32 DiT, default 16 steps, CPU. Tests override steps/backend.
MusicPipelineConfig makeMusicSmokeConfig();

// Real-shape synthetic config: Qwen3.5-2B hybrid GDN/full-attention loop
// geometry (hidden 2048, 8 attention heads x 256, 16 GDN key/value heads x
// 128, ffn 6144, 8+8+8 layers) and an 8-layer hidden-512 DiT (8 heads x 64,
// ffn 1024, cond 128, time 64), 128-ch latent @ 25 Hz, 768-frame windows.
// The DiT dimensions are SonicBoom's real-shape choice for timing; the
// reference paper does not pin them in the task specification.
MusicPipelineConfig makeMusicRealShapeConfig();

struct MusicPipelineWeights {
  LoopedTransformerConfig loop_config;
  LoopedGeometry geometry;
  LoopedModelWeights loop_weights;
  std::vector<float> planner_embed;  // [vocab_size, hidden]
  std::vector<float> planner_proj;   // [dit.cond_dim, hidden]
  uint32_t vocab_size = 256;
  MusicDitConfig dit_config;
  MusicDitWeights dit_weights;
  MusicAudioDecoderWeights decoder_weights;
};

std::expected<MusicPipelineWeights, std::string>
makeSyntheticMusicPipelineWeights(const MusicPipelineConfig& config,
                                  uint64_t seed);

// Load an external model directory (config.json + safetensors/sharded index
// or GGUF). Missing/corrupt files, unsupported dtypes or bad shapes fail with
// a descriptive error.
std::expected<MusicPipelineWeights, std::string>
loadMusicPipelineWeights(const std::string& model_dir);

struct MusicRequest {
  std::string prompt;
  std::string lyrics;
  std::string abc;
  std::string negative_prompt;
  double duration_sec = 30.72;
  uint32_t steps = 0;       // 0 selects the pipeline config default
  float cfg_strength = -1.0f;  // < 0 selects the pipeline config default
  MusicOdeSolver solver = MusicOdeSolver::Midpoint;
  int64_t seed = 42;
};

struct MusicGenStats {
  double ttfa_ms = 0.0;
  double total_ms = 0.0;
  double audio_duration_s = 0.0;
  double rtf = 0.0;  // (total_ms / 1000) / audio_duration_s
  uint32_t loop_passes = 0;
  uint32_t effective_layers = 0;
  uint32_t physical_layers = 0;
  uint64_t peak_vram_bytes = 0;
  uint64_t sample_frames = 0;
  uint32_t sample_rate = kMusicSampleRate;
  uint32_t channels = kMusicChannels;
  MusicAudioBackend backend = MusicAudioBackend::Cpu;
};

class MusicPipeline {
 public:
  static std::expected<std::unique_ptr<MusicPipeline>, std::string> create(
      const MusicPipelineConfig& config);

  ~MusicPipeline();
  MusicPipeline(const MusicPipeline&) = delete;
  MusicPipeline& operator=(const MusicPipeline&) = delete;

  const LoopedTransformerConfig& loopConfig() const;
  const LoopedGeometry& geometry() const;
  const MusicDitConfig& ditConfig() const;
  const MusicAudioDecoderWeights& decoderWeights() const;

  // Full generation; decoded stereo-interleaved chunks are delivered to `cb`
  // (may be null to discard). `stats` may be null.
  bool generate(const MusicRequest& request, MusicPcmChunkFn cb, void* user,
                MusicGenStats* stats, std::string* error = nullptr);

  // Streaming PCM16 WAV writer with the same generation path.
  bool generateWav(const MusicRequest& request, const std::string& wav_path,
                   MusicGenStats* stats, std::string* error = nullptr);

 private:
  struct Impl;
  explicit MusicPipeline(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::model
