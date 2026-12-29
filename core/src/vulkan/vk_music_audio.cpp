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

// Portable Vulkan backend for the 48 kHz stereo music audio decoder. Uses the
// shared TtsOps FP32 GEMM plus the embedded music_conv1d, music_ifft2048 and
// music_istft_fold compute shaders. No Vulkan headers leak outside
// core/src/vulkan.

#include "../model/music_audio_engine.h"

#include "vk_context.h"
#include "vk_tts_ops.h"

#include <sonicboom/model/music_audio_decoder.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::vulkan {
namespace {

using sonicboom::model::MusicAudioDecoderWeights;

void set_error(std::string* error, const std::string& msg) {
  if (error) *error = msg;
}

bool upload_vec(TtsOps* ops, TtsBuf* b, const std::vector<float>& v) {
  if (v.empty()) return true;
  if (!b->reset(v.size() * sizeof(float))) return false;
  return ops->upload(b->buf(), v.data(), v.size() * sizeof(float));
}

class VulkanMusicAudioBackend final : public model::detail::MusicAudioBackend {
 public:
  VulkanMusicAudioBackend(const MusicAudioDecoderWeights& weights,
                          std::string* error)
      : ops_() {
    if (!ops_.initialized()) {
      set_error(error, "music audio decoder: Vulkan context unavailable" +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      ok_ = false;
      return;
    }
    TtsBuf* all[] = {&conv_w_,  &conv_b_, &head_l_w_, &head_l_b_,
                     &head_r_w_, &head_r_b_, &window_, &x_,
                     &conv_,    &spec_l_, &spec_r_,   &ifft_l_,
                     &ifft_r_,  &pcm_l_,  &pcm_r_};
    for (TtsBuf* b : all) b->bind(&ops_);
    std::vector<float> win;
    win.reserve(model::kMusicFftSize);
    for (uint32_t n = 0; n < model::kMusicFftSize; ++n)
      win.push_back(model::musicIstftWindow(n));
    if (!upload_vec(&ops_, &conv_w_, weights.conv_weight) ||
        !upload_vec(&ops_, &conv_b_, weights.conv_bias) ||
        !upload_vec(&ops_, &head_l_w_, weights.head_l_weight) ||
        !upload_vec(&ops_, &head_l_b_, weights.head_l_bias) ||
        !upload_vec(&ops_, &head_r_w_, weights.head_r_weight) ||
        !upload_vec(&ops_, &head_r_b_, weights.head_r_bias) ||
        !upload_vec(&ops_, &window_, win)) {
      set_error(error, "music audio decoder: Vulkan weight upload failed" +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      ok_ = false;
      return;
    }
    ok_ = true;
  }

  bool okay() const { return ok_; }

  bool decode(const std::vector<float>& latent, uint32_t frames,
              std::vector<float>* pcm, std::string* error) override {
    if (frames == 0) {
      pcm->clear();
      return true;
    }
    const size_t n_lat = size_t(frames) * model::kMusicLatentChannels;
    const size_t n_spec = size_t(frames) * model::kMusicSpectrumStride;
    const size_t n_ifft = size_t(frames) * model::kMusicFftSize;
    const size_t n_samp = size_t(frames) * model::kMusicSamplesPerFrame;
    auto fail = [&](const char* what) {
      set_error(error, std::string("music audio decoder: Vulkan ") + what +
                           (ops_.error().empty() ? std::string()
                                                 : ": " + ops_.error()));
      return false;
    };
    if (!x_.reset(n_lat * sizeof(float)) ||
        !conv_.reset(n_lat * sizeof(float)) ||
        !spec_l_.reset(n_spec * sizeof(float)) ||
        !spec_r_.reset(n_spec * sizeof(float)) ||
        !ifft_l_.reset(n_ifft * sizeof(float)) ||
        !ifft_r_.reset(n_ifft * sizeof(float)) ||
        !pcm_l_.reset(n_samp * sizeof(float)) ||
        !pcm_r_.reset(n_samp * sizeof(float))) {
      return fail("scratch allocation failed");
    }
    if (!ops_.upload(x_.buf(), latent.data(), n_lat * sizeof(float)))
      return fail("latent upload failed");
    if (!ops_.music_conv1d(x_.buf(), conv_w_.buf(), conv_b_.buf(), conv_.buf(),
                           frames, model::kMusicLatentChannels, 3, 1))
      return fail("conv1d failed");
    if (!ops_.gemm_f32(conv_.buf(), 0, head_l_w_.buf(), 0, head_l_b_.buf(), 0,
                       spec_l_.buf(), 0, frames, model::kMusicSpectrumStride,
                       model::kMusicLatentChannels))
      return fail("left spectral head failed");
    if (!ops_.gemm_f32(conv_.buf(), 0, head_r_w_.buf(), 0, head_r_b_.buf(), 0,
                       spec_r_.buf(), 0, frames, model::kMusicSpectrumStride,
                       model::kMusicLatentChannels))
      return fail("right spectral head failed");
    if (!ops_.music_ifft2048(spec_l_.buf(), ifft_l_.buf(), frames) ||
        !ops_.music_ifft2048(spec_r_.buf(), ifft_r_.buf(), frames))
      return fail("iFFT failed");
    if (!ops_.music_istft_fold(ifft_l_.buf(), window_.buf(), pcm_l_.buf(),
                               frames, uint32_t(n_samp)) ||
        !ops_.music_istft_fold(ifft_r_.buf(), window_.buf(), pcm_r_.buf(),
                               frames, uint32_t(n_samp)))
      return fail("iSTFT fold failed");
    if (!ops_.flush()) return fail("flush failed");
    pcm->resize(size_t(2) * n_samp);
    if (!ops_.download(pcm_l_.buf(), pcm->data(), n_samp * sizeof(float)) ||
        !ops_.download(pcm_r_.buf(), pcm->data() + n_samp,
                       n_samp * sizeof(float)))
      return fail("pcm download failed");
    return true;
  }

 private:
  TtsOps ops_;
  TtsBuf conv_w_, conv_b_, head_l_w_, head_l_b_, head_r_w_, head_r_b_, window_;
  TtsBuf x_, conv_, spec_l_, spec_r_, ifft_l_, ifft_r_, pcm_l_, pcm_r_;
  bool ok_ = false;
};

}  // namespace

std::unique_ptr<model::detail::MusicAudioBackend>
create_vulkan_music_audio_backend_impl(const MusicAudioDecoderWeights& weights,
                                       std::string* error) {
  auto b = std::make_unique<VulkanMusicAudioBackend>(weights, error);
  if (!b->okay()) return nullptr;
  return b;
}

}  // namespace sonicboom::vulkan

namespace sonicboom::model::detail {

std::unique_ptr<MusicAudioBackend> create_vulkan_music_audio_backend(
    const MusicAudioDecoderWeights& weights, std::string* error) {
  return sonicboom::vulkan::create_vulkan_music_audio_backend_impl(weights,
                                                                   error);
}

uint64_t vulkan_music_peak_bytes() {
  if (!sonicboom::vulkan::vulkan_available()) return 0;
  return sonicboom::vulkan::VkContext::get().memory_stats().peak_bytes;
}

}  // namespace sonicboom::model::detail
