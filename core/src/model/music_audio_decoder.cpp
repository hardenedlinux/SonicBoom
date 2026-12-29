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

// 48 kHz stereo music audio decoder: residual conv1d + separate L/R spectral
// heads + iSTFT, with raised-cosine OLA streaming and a zero-dependency
// RIFF/WAVE writer. CPU is the reference implementation; CUDA and Vulkan run
// the same window table and arithmetic order within FP32 tolerance.

#include "sonicboom/model/music_audio_decoder.h"

#include "music_audio_engine.h"
#include "music_dit_engine.h"

#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
#include "qwen3_tts_kernels.h"
namespace cuda_rt = sonicboom::qwen3tts::cuda;
#endif

#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
#include "../planner/vulkan_backend.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <vector>

namespace sonicboom::model {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kHop = kMusicSamplesPerFrame;
constexpr uint32_t kTaper = kMusicFftSize - kMusicSamplesPerFrame;  // 128
constexpr uint32_t kSpecStride = kMusicSpectrumStride;

const std::vector<float>& windowTable() {
  static const std::vector<float> table = [] {
    std::vector<float> t(kMusicFftSize, 0.0f);
    for (uint32_t n = 0; n < kMusicFftSize; ++n) {
      double v = 1.0;
      if (n < kTaper) {
        v = 0.5 * (1.0 - std::cos(kPi * (double(n) + 0.5) / double(kTaper)));
      } else if (n >= kHop) {
        uint32_t k = n - kHop;
        v = 0.5 * (1.0 + std::cos(kPi * (double(k) + 0.5) / double(kTaper)));
      }
      t[n] = static_cast<float>(v);
    }
    return t;
  }();
  return table;
}

// Deterministic SplitMix64 stream for synthetic weights (no model weights are
// shipped or embedded).
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    double u = double(next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

bool isFiniteVec(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

uint32_t bitReverse(uint32_t v, uint32_t bits) {
  uint32_t r = 0;
  for (uint32_t i = 0; i < bits; ++i) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

// In-place radix-2 complex FFT of fixed size 2048. Forward uses exp(-2*pi*i),
// inverse uses exp(+2*pi*i); both are unnormalized (the iSTFT fold divides by
// 2048 per frame). Matches the Vulkan shader and stays close to cuFFT.
void fft2048(std::vector<float>& re, std::vector<float>& im, bool inverse) {
  constexpr uint32_t kN = kMusicFftSize;
  constexpr uint32_t kBits = 11;
  for (uint32_t i = 0; i < kN; ++i) {
    uint32_t j = bitReverse(i, kBits);
    if (j > i) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (uint32_t len = 2; len <= kN; len <<= 1) {
    float ang = (inverse ? 2.0f : -2.0f) * 3.14159265358979323846f /
                static_cast<float>(len);
    float wlen_re = std::cos(ang);
    float wlen_im = std::sin(ang);
    uint32_t half = len >> 1;
    for (uint32_t i = 0; i < kN; i += len) {
      float w_re = 1.0f;
      float w_im = 0.0f;
      for (uint32_t j = 0; j < half; ++j) {
        uint32_t a = i + j;
        uint32_t b = a + half;
        float v_re = re[b] * w_re - im[b] * w_im;
        float v_im = re[b] * w_im + im[b] * w_re;
        float u_re = re[a];
        float u_im = im[a];
        re[a] = u_re + v_re;
        im[a] = u_im + v_im;
        re[b] = u_re - v_re;
        im[b] = u_im - v_im;
        float nw_re = w_re * wlen_re - w_im * wlen_im;
        float nw_im = w_re * wlen_im + w_im * wlen_re;
        w_re = nw_re;
        w_im = nw_im;
      }
    }
  }
}

// Unnormalized inverse real FFT of one spectrum frame [2050] -> real [2048].
void inverseFrame(const float* spec, std::vector<float>& re,
                  std::vector<float>& im, std::vector<float>& out) {
  constexpr uint32_t kN = kMusicFftSize;
  constexpr uint32_t kBins = kMusicFftBins;
  constexpr uint32_t kNyq = kN / 2;
  for (uint32_t k = 0; k < kN; ++k) {
    uint32_t bin = k <= kNyq ? k : kN - k;
    float r = spec[2 * bin];
    float i = (bin == 0 || bin == kNyq) ? 0.0f : spec[2 * bin + 1];
    if (k > kNyq) i = -i;
    re[k] = r;
    im[k] = i;
  }
  fft2048(re, im, /*inverse=*/true);
  for (uint32_t n = 0; n < kN; ++n) out[n] = re[n];
  (void)kBins;
}

bool cpuDecode(const MusicAudioDecoderWeights& w, const float* latent,
               uint32_t frames, std::vector<float>* pcm,
               std::string* error) {
  constexpr uint32_t C = kMusicLatentChannels;
  if (frames == 0) {
    pcm->clear();
    return true;
  }
  const size_t n_lat = size_t(frames) * C;
  std::vector<float> conv(n_lat);
  for (uint32_t t = 0; t < frames; ++t) {
    const float* xrow = latent + size_t(t) * C;
    for (uint32_t o = 0; o < C; ++o) {
      float acc = w.conv_bias[o];
      const float* wo = w.conv_weight.data() + size_t(o) * 3 * C;
      for (uint32_t k = 0; k < 3; ++k) {
        int64_t ti = int64_t(t) + int64_t(k) - 1;
        if (ti < 0 || ti >= int64_t(frames)) continue;
        const float* xi = latent + size_t(ti) * C;
        const float* wk = wo + size_t(k) * C;
        for (uint32_t i = 0; i < C; ++i) acc += xi[i] * wk[i];
      }
      conv[size_t(t) * C + o] = xrow[o] + acc / (1.0f + std::exp(-acc));
    }
  }

  const size_t spec_elems = size_t(frames) * kSpecStride;
  std::vector<float> spec_l(spec_elems), spec_r(spec_elems);
  for (uint32_t t = 0; t < frames; ++t) {
    const float* crow = conv.data() + size_t(t) * C;
    float* sl = spec_l.data() + size_t(t) * kSpecStride;
    float* sr = spec_r.data() + size_t(t) * kSpecStride;
    for (uint32_t o = 0; o < kSpecStride; ++o) {
      const float* wl = w.head_l_weight.data() + size_t(o) * C;
      const float* wr = w.head_r_weight.data() + size_t(o) * C;
      float al = w.head_l_bias[o];
      float ar = w.head_r_bias[o];
      for (uint32_t i = 0; i < C; ++i) {
        float v = crow[i];
        al += v * wl[i];
        ar += v * wr[i];
      }
      sl[o] = al;
      sr[o] = ar;
    }
  }

  const uint32_t samples = frames * kMusicSamplesPerFrame;
  std::vector<float> pcm_l, pcm_r;
  if (!musicIstft(spec_l.data(), frames, &pcm_l) ||
      !musicIstft(spec_r.data(), frames, &pcm_r)) {
    if (error) *error = "music audio decoder: iSTFT failed";
    return false;
  }
  pcm->resize(size_t(2) * samples);
  std::memcpy(pcm->data(), pcm_l.data(), size_t(samples) * sizeof(float));
  std::memcpy(pcm->data() + samples, pcm_r.data(),
              size_t(samples) * sizeof(float));
  return true;
}


}  // namespace

std::expected<void, std::string> validateMusicAudioDecoderWeights(
    const MusicAudioDecoderWeights& w) {
  auto check = [](const std::vector<float>& v, size_t n, const char* name)
      -> std::expected<void, std::string> {
    if (v.size() != n) {
      return std::unexpected(std::string("music audio decoder: ") + name +
                             " has " + std::to_string(v.size()) +
                             " elements, expected " + std::to_string(n));
    }
    if (!isFiniteVec(v)) {
      return std::unexpected(std::string("music audio decoder: ") + name +
                             " contains non-finite values");
    }
    return {};
  };
  constexpr size_t C = kMusicLatentChannels;
  constexpr size_t S = kMusicSpectrumStride;
  if (auto r = check(w.conv_weight, C * 3 * C, "conv_weight"); !r) return r;
  if (auto r = check(w.conv_bias, C, "conv_bias"); !r) return r;
  if (auto r = check(w.head_l_weight, S * C, "head_l_weight"); !r) return r;
  if (auto r = check(w.head_l_bias, S, "head_l_bias"); !r) return r;
  if (auto r = check(w.head_r_weight, S * C, "head_r_weight"); !r) return r;
  if (auto r = check(w.head_r_bias, S, "head_r_bias"); !r) return r;
  return {};
}

MusicAudioDecoderWeights makeSyntheticMusicAudioDecoderWeights(uint64_t seed) {
  constexpr size_t C = kMusicLatentChannels;
  constexpr size_t S = kMusicSpectrumStride;
  MusicAudioDecoderWeights w;
  SplitMix64 rng(seed ^ 0x4D55534943574156ull);
  w.conv_weight.resize(C * 3 * C);
  for (float& v : w.conv_weight) v = rng.uniform(-0.05f, 0.05f);
  w.conv_bias.resize(C);
  for (float& v : w.conv_bias) v = rng.uniform(-0.05f, 0.05f);
  w.head_l_weight.resize(S * C);
  for (float& v : w.head_l_weight) v = rng.uniform(-0.05f, 0.05f);
  w.head_l_bias.resize(S);
  for (float& v : w.head_l_bias) v = rng.uniform(-0.05f, 0.05f);
  w.head_r_weight.resize(S * C);
  for (float& v : w.head_r_weight) v = rng.uniform(-0.05f, 0.05f);
  w.head_r_bias.resize(S);
  for (float& v : w.head_r_bias) v = rng.uniform(-0.05f, 0.05f);
  return w;
}

float musicIstftWindow(uint32_t n) {
  if (n >= kMusicFftSize) return 0.0f;
  return windowTable()[n];
}

namespace detail {

uint64_t music_backend_peak_bytes(
    ::sonicboom::model::MusicAudioBackend backend) {
  switch (backend) {
    case ::sonicboom::model::MusicAudioBackend::Cpu:
      return 0;
    case ::sonicboom::model::MusicAudioBackend::Cuda:
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
      return static_cast<uint64_t>(cuda_rt::device_used_bytes());
#else
      return 0;
#endif
    case ::sonicboom::model::MusicAudioBackend::Vulkan:
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
      return vulkan_music_peak_bytes();
#else
      return 0;
#endif
  }
  return 0;
}

}  // namespace detail

bool musicAudioBackendAvailable(MusicAudioBackend backend) {
  switch (backend) {
    case MusicAudioBackend::Cpu:
      return true;
    case MusicAudioBackend::Cuda:
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
      return cuda_rt::device_available();
#else
      return false;
#endif
    case MusicAudioBackend::Vulkan:
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
      return vulkan::vulkan_runtime_available();
#else
      return false;
#endif
  }
  return false;
}

bool musicStft(const float* pcm, uint32_t samples, uint32_t* frames_out,
               std::vector<float>* spectrum) {
  if (!frames_out || !spectrum) return false;
  frames_out[0] = 0;
  spectrum->clear();
  if (samples == 0) return true;
  if (!pcm) return false;
  const uint32_t frames = (samples + kHop - 1) / kHop;
  spectrum->assign(size_t(frames) * kSpecStride, 0.0f);
  std::vector<float> re(kMusicFftSize), im(kMusicFftSize);
  for (uint32_t t = 0; t < frames; ++t) {
    const uint64_t base = uint64_t(t) * kHop;
    for (uint32_t n = 0; n < kMusicFftSize; ++n) {
      uint64_t idx = base + n;
      re[n] = (idx < samples) ? pcm[idx] : 0.0f;
      im[n] = 0.0f;
    }
    fft2048(re, im, /*inverse=*/false);
    float* spec = spectrum->data() + size_t(t) * kSpecStride;
    for (uint32_t k = 0; k < kMusicFftBins; ++k) {
      spec[2 * k] = re[k];
      spec[2 * k + 1] = (k == 0 || k == kMusicFftSize / 2) ? 0.0f : im[k];
    }
  }
  frames_out[0] = frames;
  return true;
}

bool musicIstft(const float* spectrum, uint32_t frames, std::vector<float>* pcm) {
  if (!pcm) return false;
  pcm->clear();
  if (frames == 0) return true;
  if (!spectrum) return false;
  const uint64_t samples = uint64_t(frames) * kHop;
  std::vector<float> num(samples, 0.0f), den(samples, 0.0f);
  std::vector<float> re(kMusicFftSize), im(kMusicFftSize), ifft(kMusicFftSize);
  const auto& win = windowTable();
  for (uint32_t t = 0; t < frames; ++t) {
    inverseFrame(spectrum + size_t(t) * kSpecStride, re, im, ifft);
    const uint64_t base = uint64_t(t) * kHop;
    for (uint32_t n = 0; n < kMusicFftSize; ++n) {
      uint64_t s = base + n;
      if (s >= samples) break;
      float w = win[n];
      num[s] += w * ifft[n];
      den[s] += w;
    }
  }
  pcm->resize(samples);
  for (uint64_t s = 0; s < samples; ++s) {
    (*pcm)[s] = den[s] > 0.0f ? num[s] / (den[s] * float(kMusicFftSize)) : 0.0f;
  }
  return true;
}

struct MusicAudioDecoder::Impl {
  MusicAudioDecoderWeights weights;
  std::unique_ptr<detail::MusicAudioBackend> cuda;
  std::unique_ptr<detail::MusicAudioBackend> vulkan;
  std::mutex mu;
};

MusicAudioDecoder::MusicAudioDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
MusicAudioDecoder::~MusicAudioDecoder() = default;

std::expected<std::unique_ptr<MusicAudioDecoder>, std::string>
MusicAudioDecoder::create(MusicAudioDecoderWeights weights) {
  if (auto v = validateMusicAudioDecoderWeights(weights); !v)
    return std::unexpected(v.error());
  auto impl = std::make_unique<Impl>();
  impl->weights = std::move(weights);
  return std::unique_ptr<MusicAudioDecoder>(
      new MusicAudioDecoder(std::move(impl)));
}

const MusicAudioDecoderWeights& MusicAudioDecoder::weights() const {
  return impl_->weights;
}

bool MusicAudioDecoder::decode(std::span<const float> latent, uint32_t frames,
                               MusicAudioBackend backend,
                               std::vector<float>* pcm, std::string* error) {
  if (!pcm) {
    if (error) *error = "music audio decoder: null pcm output";
    return false;
  }
  if (frames > 0 &&
      latent.size() != size_t(frames) * kMusicLatentChannels) {
    if (error)
      *error = "music audio decoder: latent must be [frames, 128]";
    return false;
  }
  if (frames == 0) {
    pcm->clear();
    return true;
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (backend == MusicAudioBackend::Cpu) {
    return cpuDecode(impl_->weights, latent.data(), frames, pcm, error);
  }
  std::vector<float> lat(latent.begin(), latent.end());
  if (backend == MusicAudioBackend::Cuda) {
#if defined(SONICBOOM_USE_CUDA) && SONICBOOM_USE_CUDA
    if (!impl_->cuda) {
      impl_->cuda = detail::create_cuda_music_audio_backend(impl_->weights, error);
      if (!impl_->cuda) return false;
    }
    return impl_->cuda->decode(lat, frames, pcm, error);
#else
    if (error)
      *error = "music audio decoder: built without CUDA support";
    return false;
#endif
  }
  if (backend == MusicAudioBackend::Vulkan) {
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
    if (!impl_->vulkan) {
      impl_->vulkan = detail::create_vulkan_music_audio_backend(
          impl_->weights, error);
      if (!impl_->vulkan) return false;
    }
    return impl_->vulkan->decode(lat, frames, pcm, error);
#else
    if (error)
      *error = "music audio decoder: built without Vulkan support";
    return false;
#endif
  }
  if (error) *error = "music audio decoder: unknown backend";
  return false;
}

MusicStreamingOla::MusicStreamingOla(MusicPcmChunkFn cb, void* user,
                                     uint32_t window_frames,
                                     uint32_t overlap_frames,
                                     uint32_t advance_frames)
    : cb_(cb),
      user_(user),
      window_frames_(window_frames),
      overlap_frames_(overlap_frames),
      advance_frames_(advance_frames) {}

void MusicStreamingOla::reset() {
  started_ = false;
  finished_ = false;
  pending_frames_ = 0;
  pending_.clear();
  emitted_frames_ = 0;
  interleave_scratch_.clear();
}

namespace {

constexpr uint32_t kSamplesPerLatentFrame = kMusicSamplesPerFrame;

void interleaveSegment(const float* planar, uint64_t total_samples,
                       uint64_t start, uint64_t count, float* out) {
  const float* l = planar + start;
  const float* r = planar + total_samples + start;
  for (uint64_t i = 0; i < count; ++i) {
    out[2 * i] = l[i];
    out[2 * i + 1] = r[i];
  }
}

}  // namespace

bool MusicStreamingOla::pushWindow(const float* planar_pcm, uint32_t frames,
                                   bool is_last, std::string* error) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = msg;
    return false;
  };
  if (finished_) return fail("music streaming: window after finish");
  if (overlap_frames_ == 0 || advance_frames_ == 0 ||
      overlap_frames_ + advance_frames_ != window_frames_)
    return fail("music streaming: require overlap + advance == window");
  if (!is_last && frames != window_frames_)
    return fail("music streaming: non-final window must equal window_frames");
  if (frames == 0) {
    if (is_last && !started_) {
      finished_ = true;
      return true;
    }
    return fail("music streaming: empty window");
  }
  if (!planar_pcm) return fail("music streaming: null window");

  const uint64_t total = uint64_t(frames) * kSamplesPerLatentFrame;

  if (!started_) {
    if (is_last) {
      interleave_scratch_.resize(size_t(total) * 2);
      interleaveSegment(planar_pcm, total, 0, total,
                        interleave_scratch_.data());
      if (cb_) cb_(interleave_scratch_.data(), size_t(total), user_);
      emitted_frames_ += total;
      finished_ = true;
      return true;
    }
    // First full window: emit the first `advance_frames_` and hold the tail.
    const uint64_t emit_samples =
        uint64_t(advance_frames_) * kSamplesPerLatentFrame;
    interleave_scratch_.resize(size_t(emit_samples) * 2);
    interleaveSegment(planar_pcm, total, 0, emit_samples,
                      interleave_scratch_.data());
    if (cb_) cb_(interleave_scratch_.data(), size_t(emit_samples), user_);
    emitted_frames_ += emit_samples;
    pending_frames_ = frames - advance_frames_;
    const uint64_t pend_samples =
        uint64_t(pending_frames_) * kSamplesPerLatentFrame;
    pending_.resize(size_t(2) * pend_samples);
    std::memcpy(pending_.data(), planar_pcm + emit_samples,
                size_t(pend_samples) * sizeof(float));
    std::memcpy(pending_.data() + pend_samples,
                planar_pcm + total + emit_samples,
                size_t(pend_samples) * sizeof(float));
    started_ = true;
    return true;
  }

  // Subsequent window: crossfade the held tail with the new head.
  const uint32_t overlap_frames =
      std::min(pending_frames_, std::min(frames, overlap_frames_));
  if (pending_frames_ != overlap_frames_)
    return fail("music streaming: held tail shorter than overlap");
  if (!is_last && frames < overlap_frames_)
    return fail("music streaming: window shorter than overlap");
  if (frames < overlap_frames_)
    return fail("music streaming: final window shorter than overlap");
  const uint64_t ov_samples =
      uint64_t(overlap_frames) * kSamplesPerLatentFrame;
  const uint64_t out_frames =
      (is_last ? uint64_t(frames) : uint64_t(advance_frames_)) *
      kSamplesPerLatentFrame;
  if (out_frames < ov_samples)
    return fail("music streaming: advance shorter than overlap");
  interleave_scratch_.resize(size_t(out_frames) * 2);
  float* out = interleave_scratch_.data();
  const float* old_l = pending_.data();
  const float* old_r = pending_.data() + ov_samples;
  const uint32_t new_total_samples = frames * kSamplesPerLatentFrame;
  const float* new_l = planar_pcm;
  const float* new_r = planar_pcm + new_total_samples;
  for (uint64_t j = 0; j < ov_samples; ++j) {
    float t = (float(j) + 0.5f) / float(ov_samples);
    float w_new = 0.5f * (1.0f - std::cos(3.14159265358979323846f * t));
    float w_old = 1.0f - w_new;
    out[2 * j] = w_old * old_l[j] + w_new * new_l[j];
    out[2 * j + 1] = w_old * old_r[j] + w_new * new_r[j];
  }
  const uint64_t direct_start = ov_samples;
  if (out_frames > direct_start) {
    interleaveSegment(planar_pcm, new_total_samples, direct_start,
                      out_frames - direct_start, out + 2 * direct_start);
  }
  if (cb_) cb_(out, size_t(out_frames), user_);
  emitted_frames_ += out_frames;
  pending_frames_ = 0;
  pending_.clear();
  if (is_last) {
    finished_ = true;
    return true;
  }
  // Hold the tail of the new window for the next overlap.
  const uint64_t hold_start =
      uint64_t(advance_frames_) * kSamplesPerLatentFrame;
  if (hold_start >= new_total_samples)
    return fail("music streaming: window tail is empty");
  const uint64_t hold_samples = new_total_samples - hold_start;
  const uint32_t hold_frames =
      uint32_t(hold_samples / kSamplesPerLatentFrame);
  if (hold_samples % kSamplesPerLatentFrame != 0 ||
      hold_frames > overlap_frames_)
    return fail("music streaming: tail larger than overlap");
  pending_frames_ = hold_frames;
  pending_.resize(size_t(2) * hold_samples);
  std::memcpy(pending_.data(), planar_pcm + hold_start,
              size_t(hold_samples) * sizeof(float));
  std::memcpy(pending_.data() + hold_samples,
              planar_pcm + new_total_samples + hold_start,
              size_t(hold_samples) * sizeof(float));
  return true;
}

namespace {

void put16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(uint8_t(v & 0xff));
  b.push_back(uint8_t((v >> 8) & 0xff));
}
void put32(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back(uint8_t(v & 0xff));
  b.push_back(uint8_t((v >> 8) & 0xff));
  b.push_back(uint8_t((v >> 16) & 0xff));
  b.push_back(uint8_t((v >> 24) & 0xff));
}

}  // namespace

bool writeMusicWav(const std::string& path, const float* planar_pcm,
                   uint32_t sample_frames, bool ieee_float,
                   std::string* error) {
  if (sample_frames > 0 && !planar_pcm) {
    if (error) *error = "writeMusicWav: null pcm";
    return false;
  }
  const uint16_t channels = uint16_t(kMusicChannels);
  const uint32_t rate = kMusicSampleRate;
  const uint16_t bytes_per_sample = ieee_float ? 4 : 2;
  const uint16_t block_align = uint16_t(channels * bytes_per_sample);
  const uint32_t data_bytes = sample_frames * block_align;
  if (uint64_t(sample_frames) * block_align >
      uint64_t(std::numeric_limits<uint32_t>::max()) - 36) {
    if (error) *error = "writeMusicWav: file too large for RIFF";
    return false;
  }
  std::vector<uint8_t> header;
  header.reserve(44);
  header.insert(header.end(), {'R', 'I', 'F', 'F'});
  put32(header, 36u + data_bytes);
  header.insert(header.end(), {'W', 'A', 'V', 'E'});
  header.insert(header.end(), {'f', 'm', 't', ' '});
  put32(header, 16u);
  put16(header, ieee_float ? 3u : 1u);
  put16(header, channels);
  put32(header, rate);
  put32(header, rate * block_align);
  put16(header, block_align);
  put16(header, uint16_t(bytes_per_sample * 8));
  header.insert(header.end(), {'d', 'a', 't', 'a'});
  put32(header, data_bytes);

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    if (error) *error = "writeMusicWav: cannot open " + path;
    return false;
  }
  f.write(reinterpret_cast<const char*>(header.data()),
          std::streamsize(header.size()));
  if (ieee_float) {
    std::vector<float> inter(size_t(sample_frames) * channels);
    for (uint32_t i = 0; i < sample_frames; ++i) {
      inter[2 * i] = planar_pcm[i];
      inter[2 * i + 1] = planar_pcm[size_t(sample_frames) + i];
    }
    if (!inter.empty())
      f.write(reinterpret_cast<const char*>(inter.data()),
              std::streamsize(inter.size() * sizeof(float)));
  } else {
    std::vector<int16_t> inter(size_t(sample_frames) * channels);
    auto q = [](float v) -> int16_t {
      if (v > 1.0f) v = 1.0f;
      if (v < -1.0f) v = -1.0f;
      long s = std::lrintf(v * 32767.0f);
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      return int16_t(s);
    };
    for (uint32_t i = 0; i < sample_frames; ++i) {
      inter[2 * i] = q(planar_pcm[i]);
      inter[2 * i + 1] = q(planar_pcm[size_t(sample_frames) + i]);
    }
    if (!inter.empty())
      f.write(reinterpret_cast<const char*>(inter.data()),
              std::streamsize(inter.size() * sizeof(int16_t)));
  }
  if (!f) {
    if (error) *error = "writeMusicWav: write failed for " + path;
    return false;
  }
  return true;
}

}  // namespace sonicboom::model
