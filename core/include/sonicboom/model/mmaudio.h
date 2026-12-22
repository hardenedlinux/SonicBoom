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

// Native MMAudio (medium_44k) video-to-audio and text-to-audio Foley
// synthesis: CLIP text/video conditioning, Synchformer visual sync features,
// the MMAudio flow-matching DiT, the 44.1 kHz VAE decoder and the BigVGAN
// vocoder. Layer 2: plain C++ types only; CUDA details stay behind the
// implementation.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::mm {

struct FoleyOptions {
  // Text prompt. Empty for video-to-audio with video-only conditioning uses
  // the model's empty-string feature.
  std::string prompt;
  // Classifier-free-guidance negative text prompt. The CLI default suppresses
  // speech and music. Empty uses the model's empty-string feature.
  std::string negative_prompt = "speech, talking, vocals, singing, music";
  // Requested duration in seconds. <= 0 selects 8.0 s for text-to-audio and
  // the full video duration (upstream truncation rules) for video-to-audio.
  double duration = 0.0;
  int64_t seed = 42;
  int num_steps = 25;
  float cfg_strength = 4.5f;
};

// Optional decoded RGB video input. `rgb` is num_frames consecutive frames of
// width*height*3 bytes (RGB HWC, top row first). `frame_times` holds the
// presentation timestamp in seconds for each frame and must be non-decreasing;
// NULL means frame i is at i / 25 seconds.
struct FoleyVideo {
  const uint8_t* rgb = nullptr;
  int width = 0;
  int height = 0;
  int num_frames = 0;
  const double* frame_times = nullptr;
};

struct FoleyStats {
  double seconds = 0.0;          // wall time of generate()
  size_t peak_device_bytes = 0;  // peak allocated device memory across stages
  bool cuda = false;
  int sample_rate = 44100;
  size_t samples = 0;
};

class Foley {
 public:
  static constexpr int kSampleRate = 44100;

  // Load the MMAudio model directory (clip/, ext_weights/, weights/,
  // vocoder/). Checks that the checkpoint files and CLIP tokenizer are present.
  static std::expected<std::unique_ptr<Foley>, std::string> load(
      const std::filesystem::path& dir);

  Foley(const Foley&) = delete;
  Foley& operator=(const Foley&) = delete;
  ~Foley();

  // Synthesize mono 44.1 kHz float PCM in [-1, 1]. Deterministic for a fixed
  // options.seed, prompt, negative_prompt, duration and video.
  std::expected<std::vector<float>, std::string> generate(
      const FoleyOptions& options, const FoleyVideo* video,
      FoleyStats* stats = nullptr);

  int sample_rate() const { return kSampleRate; }

 private:
  struct Impl;
  explicit Foley(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// True when the library was built with CUDA and a usable device is present.
bool foley_cuda_available();

}  // namespace sonicboom::mm
