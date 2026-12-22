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

// Device-side execution engine for the native MMAudio Foley backend. Plain
// C++ interface shared between the CUDA implementation (mmaudio_kernels.cu,
// compiled by nvcc) and the host orchestrator (mmaudio_cuda.cpp, compiled by
// g++ with C++23). No CUDA or ATen types cross this header.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::mm {

struct GpuEngineImpl;

struct GpuWeight {
  std::string name;
  const float* data = nullptr;  // host pointer valid during upload()
  size_t numel = 0;
};

class GpuEngine {
 public:
  static std::unique_ptr<GpuEngine> create(std::string* err);
  ~GpuEngine();
  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;

  // Copy weights to device, replacing any existing weights (also releases the
  // activation pool).
  bool upload(const std::vector<GpuWeight>& weights, std::string* err);

  // Free all weights and cached activations.
  void clear_all();

  size_t peak_device_bytes() const;

  // CLIP text encoder: token ids[77] -> normalized feature [1024].
  bool clip_text_encode(const int64_t* token_ids, float* out_feat,
                        std::string* err);

  // CLIP visual encoder: normalized frames_nhwc [num_frames,384,384,3] ->
  // normalized features [num_frames,1024].
  bool clip_video_encode(const float* frames_nhwc, int num_frames, float* out,
                         std::string* err);

  // Synchformer visual feature extractor: normalized frames_nhwc
  // [num_frames,224,224,3] -> features [num_segments*8,768].
  bool sync_encode(const float* frames_nhwc, int num_frames, int num_segments,
                   float* out, std::string* err);

  // Prepare MMAudio conditioning for one generation. clip_feat [clip_len,1024]
  // and sync_feat [sync_len,768] may be NULL (use empty video features).
  // text_feat/neg_text_feat [77,1024] may be NULL (use empty_string_feat).
  bool mmaudio_prepare(int latent_len, int clip_len, int sync_len,
                       const float* clip_feat, const float* sync_feat,
                       const float* text_feat, const float* neg_text_feat,
                       std::string* err);

  // One CFG flow evaluation for latent [latent_len,40] at time t -> flow.
  bool mmaudio_flow(const float* latent, float t, float cfg, float* flow,
                    std::string* err);

  // VAE decoder: normalized latent [N,40] -> spectrogram [2N,128].
  bool vae_decode(const float* latent, int num_latents, float* spec,
                  std::string* err);

  // BigVGAN vocoder: spectrogram [T,128] -> waveform [T*512].
  bool bigvgan_vocode(const float* spec, int num_frames, float* audio,
                      std::string* err);

 private:
  explicit GpuEngine(std::unique_ptr<GpuEngineImpl> impl);
  std::unique_ptr<GpuEngineImpl> impl_;
};

}  // namespace sonicboom::mm
