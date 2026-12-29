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

// CUDA host orchestration for the 48 kHz stereo music audio decoder: uploads
// weights once, runs the residual conv1d kernel, FP32 GEMM spectral heads and
// cuFFT C2R iSTFT, and downloads planar stereo PCM. Compiled only with CUDA
// and excluded from the embedded runtime (the .cu kernels are excluded too).

#include "sonicboom/model/music_audio_decoder.h"

#include "music_audio_engine.h"
#include "music_audio_kernels.h"
#include "qwen3_tts_kernels.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model::detail {
namespace {

constexpr uint32_t kSpecStride = kMusicSpectrumStride;
namespace cuda_rt = sonicboom::qwen3tts::cuda;
namespace mcuda = sonicboom::music::cuda;

struct DevBuf {
  void* p = nullptr;
  size_t cap = 0;
  DevBuf() = default;
  ~DevBuf() {
    if (p) cuda_rt::device_free(p);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), cap(o.cap) {
    o.p = nullptr;
    o.cap = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (p) cuda_rt::device_free(p);
      p = o.p;
      cap = o.cap;
      o.p = nullptr;
      o.cap = 0;
    }
    return *this;
  }
  bool ensure(size_t bytes) {
    if (bytes == 0) return true;
    if (p && cap >= bytes) return true;
    if (p) {
      cuda_rt::device_free(p);
      p = nullptr;
      cap = 0;
    }
    p = cuda_rt::device_alloc(bytes);
    if (!p) return false;
    cap = bytes;
    return true;
  }
};

bool uploadVec(DevBuf& buf, const std::vector<float>& v) {
  if (!buf.ensure(v.size() * sizeof(float))) return false;
  return v.empty() || cuda_rt::upload(buf.p, v.data(), v.size() * sizeof(float));
}

class CudaMusicBackend final : public detail::MusicAudioBackend {
 public:
  ~CudaMusicBackend() override = default;

  static std::unique_ptr<MusicAudioBackend> create(
      const MusicAudioDecoderWeights& weights, std::string* error) {
    if (!cuda_rt::device_available()) {
      if (error) *error = "music audio decoder: CUDA device not available";
      return nullptr;
    }
    auto b = std::unique_ptr<CudaMusicBackend>(new CudaMusicBackend());
    if (!uploadVec(b->conv_w_, weights.conv_weight) ||
        !uploadVec(b->conv_b_, weights.conv_bias) ||
        !uploadVec(b->head_l_w_, weights.head_l_weight) ||
        !uploadVec(b->head_l_b_, weights.head_l_bias) ||
        !uploadVec(b->head_r_w_, weights.head_r_weight) ||
        !uploadVec(b->head_r_b_, weights.head_r_bias)) {
      if (error) *error = std::string("music audio decoder: CUDA weight upload "
                                      "failed: ") + cuda_rt::last_error();
      return nullptr;
    }
    std::vector<float> win;
    win.reserve(kMusicFftSize);
    for (uint32_t n = 0; n < kMusicFftSize; ++n) win.push_back(musicIstftWindow(n));
    if (!uploadVec(b->window_, win)) {
      if (error) *error = std::string("music audio decoder: CUDA window upload "
                                      "failed: ") + cuda_rt::last_error();
      return nullptr;
    }
    return b;
  }

  bool decode(const std::vector<float>& latent, uint32_t frames,
              std::vector<float>* pcm, std::string* error) override {
    if (frames == 0) {
      pcm->clear();
      return true;
    }
    const size_t n_lat = size_t(frames) * kMusicLatentChannels;
    const size_t n_spec = size_t(frames) * kSpecStride;
    const size_t n_samp = size_t(frames) * kMusicSamplesPerFrame;
    if (!x_.ensure(n_lat * sizeof(float)) ||
        !conv_.ensure(n_lat * sizeof(float)) ||
        !spec_l_.ensure(n_spec * sizeof(float)) ||
        !spec_r_.ensure(n_spec * sizeof(float)) ||
        !pcm_l_.ensure(n_samp * sizeof(float)) ||
        !pcm_r_.ensure(n_samp * sizeof(float))) {
      if (error) *error = std::string("music audio decoder: CUDA alloc failed: ") +
                          cuda_rt::last_error();
      return false;
    }
    auto* x = static_cast<float*>(x_.p);
    auto* conv = static_cast<float*>(conv_.p);
    auto* sl = static_cast<float*>(spec_l_.p);
    auto* sr = static_cast<float*>(spec_r_.p);
    auto* pl = static_cast<float*>(pcm_l_.p);
    auto* pr = static_cast<float*>(pcm_r_.p);
    auto fail = [&](const char* what) {
      if (error)
        *error = std::string("music audio decoder: ") + what + ": " +
                 (cuda_rt::last_error()[0] ? cuda_rt::last_error()
                                           : mcuda::last_error());
      return false;
    };
    if (!cuda_rt::upload(x, latent.data(), n_lat * sizeof(float))) {
      return fail("latent upload");
    }
    if (!mcuda::conv1d_silu_residual(x, static_cast<const float*>(conv_w_.p),
                                     static_cast<const float*>(conv_b_.p),
                                     conv, int(frames), int(kMusicLatentChannels)))
      return fail("conv1d");
    if (!cuda_rt::gemm_f32(conv, static_cast<const float*>(head_l_w_.p),
                           static_cast<const float*>(head_l_b_.p), sl,
                           int(frames), int(kMusicLatentChannels),
                           int(kSpecStride)))
      return fail("left spectral head");
    if (!cuda_rt::gemm_f32(conv, static_cast<const float*>(head_r_w_.p),
                           static_cast<const float*>(head_r_b_.p), sr,
                           int(frames), int(kMusicLatentChannels),
                           int(kSpecStride)))
      return fail("right spectral head");
    if (!mcuda::istft_2048(sl, static_cast<const float*>(window_.p),
                           int(frames), pl))
      return fail("left iSTFT");
    if (!mcuda::istft_2048(sr, static_cast<const float*>(window_.p),
                           int(frames), pr))
      return fail("right iSTFT");
    if (!cuda_rt::sync()) return fail("sync");
    pcm->resize(size_t(2) * n_samp);
    if (!cuda_rt::download(pcm->data(), pl, n_samp * sizeof(float)) ||
        !cuda_rt::download(pcm->data() + n_samp, pr,
                           n_samp * sizeof(float)))
      return fail("pcm download");
    return true;
  }

 private:
  CudaMusicBackend() = default;
  DevBuf conv_w_, conv_b_, head_l_w_, head_l_b_, head_r_w_, head_r_b_, window_;
  DevBuf x_, conv_, spec_l_, spec_r_, pcm_l_, pcm_r_;
};
}  // namespace

std::unique_ptr<MusicAudioBackend> create_cuda_music_audio_backend(
    const MusicAudioDecoderWeights& weights, std::string* error) {
  return CudaMusicBackend::create(weights, error);
}

}  // namespace sonicboom::model::detail
