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

// 48 kHz stereo music audio decoder and 30.72 s streaming window engine
// (Layer 2, float32).
//
// The decoder maps a continuous latent [T_frames, 128] at 25 Hz through one
// residual convolutional block and two separate L/R spectral heads into an
// inverse STFT waveform [2, T_frames * 1920] sampled at 48 kHz. Everything is
// deterministic: synthetic weights, the STFT window and the FFT summation
// order are fixed.
//
// The streaming engine consumes decoded windows of up to 768 frames (30.72 s)
// with a 256-frame overlap and a 512-frame advance, crossfades the overlap
// with a raised-cosine (Hann) ramp and hands finalized stereo-interleaved
// chunks to the caller. No model weights are embedded or downloaded.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::model {

inline constexpr uint32_t kMusicSampleRate = 48000;
inline constexpr uint32_t kMusicChannels = 2;
inline constexpr uint32_t kMusicLatentChannels = 128;
inline constexpr uint32_t kMusicLatentFps = 25;
inline constexpr uint32_t kMusicSamplesPerFrame =
    kMusicSampleRate / kMusicLatentFps;  // 1920
inline constexpr uint32_t kMusicWindowFrames = 768;
inline constexpr uint32_t kMusicOverlapFrames = 256;
inline constexpr uint32_t kMusicAdvanceFrames = 512;
inline constexpr uint32_t kMusicWindowSamples =
    kMusicWindowFrames * kMusicSamplesPerFrame;  // 1,474,560 (30.72 s)
inline constexpr uint32_t kMusicOverlapSamples =
    kMusicOverlapFrames * kMusicSamplesPerFrame;  // 491,520
inline constexpr uint32_t kMusicMaxDurationSec = 600;
inline constexpr uint32_t kMusicFftSize = 2048;
inline constexpr uint32_t kMusicFftBins = kMusicFftSize / 2 + 1;  // 1025
inline constexpr uint32_t kMusicSpectrumStride = kMusicFftBins * 2;  // 2050
inline constexpr uint32_t kMusicDecoderConvKernel = 3;

enum class MusicAudioBackend : uint8_t { Cpu = 0, Cuda = 1, Vulkan = 2 };

// Decoder weights. Layouts:
//   conv_weight [out=128][kernel=3][in=128] (row-major),
//   conv_bias   [128],
//   head_{l,r}_weight [2*bins=2050][in=128],
//   head_{l,r}_bias   [2050].
// The two spectral heads never mix channels: head_l drives the left waveform
// and head_r the right waveform.
struct MusicAudioDecoderWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> head_l_weight;
  std::vector<float> head_l_bias;
  std::vector<float> head_r_weight;
  std::vector<float> head_r_bias;
};

std::expected<void, std::string> validateMusicAudioDecoderWeights(
    const MusicAudioDecoderWeights& weights);

// Deterministic synthetic weights (seeded SplitMix64), for correctness tests
// and real-shape runtime timing without downloaded weights.
MusicAudioDecoderWeights makeSyntheticMusicAudioDecoderWeights(uint64_t seed);

// Analysis/synthesis COLA window over [0, kMusicFftSize): raised-cosine taper
// of kMusicFftSize - 1920 = 128 samples at the frame edges, flat 1 in between,
// with w[n] + w[n + 1920] == 1 on the overlapping segment.
float musicIstftWindow(uint32_t n);

bool musicAudioBackendAvailable(MusicAudioBackend backend);

// STFT analysis: `frames` rectangular frames of 2048 samples starting at
// t * 1920 (zero padded past `samples`), output interleaved complex bins
// [frames, 2050] (DC and Nyquist imaginary forced to 0).
bool musicStft(const float* pcm, uint32_t samples, uint32_t* frames_out,
               std::vector<float>* spectrum);

// Inverse STFT: spectrum [frames, 2050] -> planar waveform
// [frames * 1920], synthesis window with per-sample window-envelope
// normalization (exact round-trip with musicStft for samples < frames*1920).
bool musicIstft(const float* spectrum, uint32_t frames,
                std::vector<float>* pcm);

class MusicAudioDecoder {
 public:
  static std::expected<std::unique_ptr<MusicAudioDecoder>, std::string> create(
      MusicAudioDecoderWeights weights);

  ~MusicAudioDecoder();
  MusicAudioDecoder(const MusicAudioDecoder&) = delete;
  MusicAudioDecoder& operator=(const MusicAudioDecoder&) = delete;

  const MusicAudioDecoderWeights& weights() const;

  // latent [frames, 128] row-major -> pcm [2, frames * 1920] planar float32.
  bool decode(std::span<const float> latent, uint32_t frames,
              MusicAudioBackend backend, std::vector<float>* pcm,
              std::string* error = nullptr);

 private:
  struct Impl;
  explicit MusicAudioDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Raised-cosine overlap-add streaming engine. A new window is pushed as
// planar [2, frames * 1920]; when it overlaps the held tail of the previous
// window the first overlap region is crossfaded with a Hann ramp
// (w_new = 0.5 * (1 - cos(pi * (j + 0.5) / L))) and the finalized stereo
// interleaved [sample_frames, 2] chunk is passed to the callback.
using MusicPcmChunkFn = void (*)(const float* stereo_interleaved,
                                 size_t sample_frames, void* user);

class MusicStreamingOla {
 public:
  MusicStreamingOla(MusicPcmChunkFn cb, void* user,
                    uint32_t window_frames = kMusicWindowFrames,
                    uint32_t overlap_frames = kMusicOverlapFrames,
                    uint32_t advance_frames = kMusicAdvanceFrames);

  // Pushes one decoded window. Non-final windows must be exactly
  // window_frames long; the final window may be shorter and flushes the held
  // tail. `planar_pcm` is [2, frames * 1920].
  bool pushWindow(const float* planar_pcm, uint32_t frames, bool is_last,
                  std::string* error = nullptr);

  uint64_t total_emitted_frames() const { return emitted_frames_; }
  bool finished() const { return finished_; }
  uint32_t pendingFrames() const { return pending_frames_; }
  void reset();

 private:
  MusicPcmChunkFn cb_ = nullptr;
  void* user_ = nullptr;
  uint32_t window_frames_ = kMusicWindowFrames;
  uint32_t overlap_frames_ = kMusicOverlapFrames;
  uint32_t advance_frames_ = kMusicAdvanceFrames;
  bool started_ = false;
  bool finished_ = false;
  uint32_t pending_frames_ = 0;
  std::vector<float> pending_;  // planar [2, pending_frames_ * 1920]
  uint64_t emitted_frames_ = 0;
  std::vector<float> interleave_scratch_;
};

// RIFF/WAVE writer for 48 kHz stereo planar float32 PCM. `ieee_float=false`
// writes PCM16 with clamping to [-1, 1]; `ieee_float=true` writes IEEE float32
// (format tag 3) sample-for-sample unchanged. Zero external dependencies.
bool writeMusicWav(const std::string& path, const float* planar_pcm,
                   uint32_t sample_frames, bool ieee_float = false,
                   std::string* error = nullptr);

}  // namespace sonicboom::model
