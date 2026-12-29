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

// Tests for the 48 kHz stereo music audio decoder, STFT/iSTFT round-trip,
// 30.72 s streaming overlap-add engine, WAV writer and CPU/CUDA/Vulkan parity.

#include <sonicboom/model/music_audio_decoder.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sonicboom::model;

namespace {

int g_failures = 0;

void check(bool cond, const char* what, const std::string& detail = {}) {
  if (!cond) {
    std::cerr << "FAIL: " << what;
    if (!detail.empty()) std::cerr << " (" << detail << ")";
    std::cerr << "\n";
    ++g_failures;
  } else {
    std::cout << "ok: " << what << "\n";
  }
}

bool backend_available(MusicAudioBackend b) {
  return musicAudioBackendAvailable(b);
}

const char* backend_name(MusicAudioBackend b) {
  switch (b) {
    case MusicAudioBackend::Cpu:
      return "cpu";
    case MusicAudioBackend::Cuda:
      return "cuda";
    case MusicAudioBackend::Vulkan:
      return "vulkan";
  }
  return "?";
}

std::vector<float> synth_signal(uint32_t n, double amp = 0.5) {
  std::vector<float> s(n);
  for (uint32_t i = 0; i < n; ++i) {
    double t = double(i) / 48000.0;
    double v = 0.6 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * t) +
               0.3 * std::sin(2.0 * 3.14159265358979323846 * 997.0 * t +
                             0.4) +
               0.1 * std::sin(2.0 * 3.14159265358979323846 * 3100.0 * t +
                              1.1);
    s[i] = float(amp * v);
  }
  return s;
}

void test_stft_istft_roundtrip() {
  const uint32_t samples = 4800;  // 2.5 latent frames
  auto sig = synth_signal(samples, 0.5);
  uint32_t frames = 0;
  std::vector<float> spec;
  check(musicStft(sig.data(), samples, &frames, &spec), "musicStft succeeds");
  check(frames == 3, "musicStft frame count is 3",
        "got " + std::to_string(frames));
  check(spec.size() == size_t(frames) * kMusicSpectrumStride,
        "musicStft spectrum size");
  // DC and Nyquist imaginary must be exactly zero.
  bool imag_zero = true;
  for (uint32_t t = 0; t < frames; ++t) {
    const float* s = spec.data() + size_t(t) * kMusicSpectrumStride;
    if (s[1] != 0.0f || s[2 * (kMusicFftBins - 1) + 1] != 0.0f)
      imag_zero = false;
  }
  check(imag_zero, "DC/Nyquist imaginary zero");

  std::vector<float> rec;
  check(musicIstft(spec.data(), frames, &rec), "musicIstft succeeds");
  check(rec.size() == size_t(frames) * kMusicSamplesPerFrame,
        "iSTFT output length equals frames*1920");
  double sig_pow = 0.0, err_pow = 0.0;
  float max_err = 0.0f;
  for (uint32_t i = 0; i < samples; ++i) {
    float e = rec[i] - sig[i];
    max_err = std::max(max_err, std::fabs(e));
    sig_pow += double(sig[i]) * double(sig[i]);
    err_pow += double(e) * double(e);
  }
  for (uint32_t i = samples; i < rec.size(); ++i) {
    max_err = std::max(max_err, std::fabs(rec[i]));
    err_pow += double(rec[i]) * double(rec[i]);
  }
  double snr = err_pow > 0.0 ? 10.0 * std::log10(sig_pow / err_pow) : 200.0;
  check(snr > 80.0, "STFT->iSTFT round-trip SNR > 80 dB",
        "snr=" + std::to_string(snr));
  check(max_err < 1e-4f, "STFT->iSTFT round-trip max_abs_err < 1e-4",
        "max_err=" + std::to_string(max_err));
}

void test_decoder_weights_and_channel_independence() {
  auto w = makeSyntheticMusicAudioDecoderWeights(1234);
  auto v = validateMusicAudioDecoderWeights(w);
  check(v.has_value(), "synthetic decoder weights validate");

  auto bad = w;
  bad.head_l_weight.pop_back();
  check(!validateMusicAudioDecoderWeights(bad).has_value(),
        "bad head_l_weight size rejected");
  auto nanw = w;
  nanw.conv_bias[3] = std::nanf("");
  check(!validateMusicAudioDecoderWeights(nanw).has_value(),
        "non-finite decoder weight rejected");

  const uint32_t frames = 8;
  std::vector<float> latent(size_t(frames) * kMusicLatentChannels);
  for (size_t i = 0; i < latent.size(); ++i)
    latent[i] = std::sin(0.07f * float(i)) + 0.2f * std::cos(0.031f * float(i));

  auto dec_res = MusicAudioDecoder::create(w);
  check(dec_res.has_value(), "decoder create");
  auto& dec = **dec_res;
  std::vector<float> pcm;
  std::string err;
  check(dec.decode(latent, frames, MusicAudioBackend::Cpu, &pcm, &err),
        "CPU decode succeeds", err);
  check(pcm.size() == size_t(2) * frames * kMusicSamplesPerFrame,
        "CPU decode output size");
  bool finite = true, nonzero = false;
  for (float x : pcm) {
    if (!std::isfinite(x)) finite = false;
    if (std::fabs(x) > 1e-8f) nonzero = true;
  }
  check(finite, "CPU decode finite");
  check(nonzero, "CPU decode nonzero");

  // Separate heads: zeroing the right head produces silence on the right
  // channel while the left channel remains nonzero.
  auto wr = w;
  std::fill(wr.head_r_weight.begin(), wr.head_r_weight.end(), 0.0f);
  std::fill(wr.head_r_bias.begin(), wr.head_r_bias.end(), 0.0f);
  auto dec_r = MusicAudioDecoder::create(wr);
  std::vector<float> pcm_r;
  check(dec_r.has_value() &&
            (*dec_r)->decode(latent, frames, MusicAudioBackend::Cpu, &pcm_r,
                             &err),
        "decode with zeroed right head");
  const size_t n = size_t(frames) * kMusicSamplesPerFrame;
  float rmax = 0.0f, lmax = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    rmax = std::max(rmax, std::fabs(pcm_r[n + i]));
    lmax = std::max(lmax, std::fabs(pcm_r[i]));
  }
  check(rmax == 0.0f, "zeroed right head yields silent right channel",
        "rmax=" + std::to_string(rmax));
  check(lmax > 1e-6f, "left channel unaffected by right head",
        "lmax=" + std::to_string(lmax));

  // Copying the left head into the right head must reproduce the left
  // channel bit-for-bit.
  auto wcopy = w;
  wcopy.head_r_weight = wcopy.head_l_weight;
  wcopy.head_r_bias = wcopy.head_l_bias;
  auto dec_c = MusicAudioDecoder::create(wcopy);
  std::vector<float> pcm_c;
  check(dec_c.has_value() &&
            (*dec_c)->decode(latent, frames, MusicAudioBackend::Cpu, &pcm_c,
                             &err),
        "decode with copied heads");
  bool same = pcm_c.size() == pcm.size();
  if (same) {
    for (size_t i = 0; i < n; ++i) {
      if (pcm_c[i] != pcm_c[n + i]) {
        same = false;
        break;
      }
    }
  }
  check(same, "identical L/R heads give bit-identical stereo channels");
}

void test_full_window_decode() {
  auto w = makeSyntheticMusicAudioDecoderWeights(77);
  auto dec_res = MusicAudioDecoder::create(w);
  check(dec_res.has_value(), "decoder create for full window");
  const uint32_t frames = kMusicWindowFrames;  // 768 -> 30.72 s
  std::vector<float> latent(size_t(frames) * kMusicLatentChannels);
  for (size_t i = 0; i < latent.size(); ++i)
    latent[i] = 0.3f * std::sin(0.013f * float(i)) +
                0.1f * std::cos(0.007f * float(i));
  std::vector<float> pcm;
  std::string err;
  check((*dec_res)->decode(latent, frames, MusicAudioBackend::Cpu, &pcm, &err),
        "CPU full 30.72 s window decode", err);
  check(pcm.size() == size_t(2) * kMusicWindowSamples,
        "full window output is 2 * 1,474,560 samples",
        "got " + std::to_string(pcm.size()));
  bool finite = true;
  double energy = 0.0;
  for (float x : pcm) {
    if (!std::isfinite(x)) finite = false;
    energy += double(x) * double(x);
  }
  check(finite && energy > 1e-6, "full window decode finite and nonzero");
}

void test_cpu_cuda_vulkan_parity() {
  auto w = makeSyntheticMusicAudioDecoderWeights(4242);
  auto dec_res = MusicAudioDecoder::create(w);
  check(dec_res.has_value(), "decoder create for parity");
  auto& dec = **dec_res;
  const uint32_t frames = 16;
  std::vector<float> latent(size_t(frames) * kMusicLatentChannels);
  for (size_t i = 0; i < latent.size(); ++i)
    latent[i] = 0.25f * std::sin(0.11f * float(i) + 0.3f) +
                0.15f * std::cos(0.037f * float(i));
  std::vector<float> cpu_pcm;
  std::string err;
  check(dec.decode(latent, frames, MusicAudioBackend::Cpu, &cpu_pcm, &err),
        "CPU parity decode", err);
  for (MusicAudioBackend b :
       {MusicAudioBackend::Cuda, MusicAudioBackend::Vulkan}) {
    if (!backend_available(b)) {
      std::cout << "skip: " << backend_name(b)
                << " music audio backend not available\n";
      continue;
    }
    std::vector<float> dev_pcm;
    check(dec.decode(latent, frames, b, &dev_pcm, &err),
          (std::string(backend_name(b)) + " decode").c_str(), err);
    if (dev_pcm.size() != cpu_pcm.size()) {
      check(false, (std::string(backend_name(b)) + " output size").c_str());
      continue;
    }
    float max_err = 0.0f;
    double err_pow = 0.0, sig_pow = 0.0;
    for (size_t i = 0; i < cpu_pcm.size(); ++i) {
      float d = dev_pcm[i] - cpu_pcm[i];
      max_err = std::max(max_err, std::fabs(d));
      err_pow += double(d) * double(d);
      sig_pow += double(cpu_pcm[i]) * double(cpu_pcm[i]);
    }
    double snr = err_pow > 0.0 ? 10.0 * std::log10(sig_pow / err_pow) : 200.0;
    check(max_err < 1e-4f,
          (std::string(backend_name(b)) + " vs CPU max_abs_err < 1e-4").c_str(),
          "max_err=" + std::to_string(max_err) +
              " snr=" + std::to_string(snr));
  }
}

void test_streaming_ola() {
  // Full production geometry: 768-frame windows, 256 overlap, 512 advance.
  // 1792 latent frames = 3 windows -> 1792 * 1920 = 3,440,640 sample frames
  // (71.68 s). All windows carry the same global smooth signal aligned by
  // window start, so the equal-gain Hann crossfade must reconstruct it.
  const uint32_t total_frames = 1792;
  const uint32_t win_frames = kMusicWindowFrames;       // 768
  const uint32_t adv_frames = kMusicAdvanceFrames;      // 512
  const uint32_t total_samples = total_frames * kMusicSamplesPerFrame;
  auto global_at = [](uint64_t s) -> float {
    // Smooth, continuous stereo signal with distinct L/R channels.
    double t = double(s) / 48000.0;
    double l = 0.4 * std::sin(2.0 * 3.14159265358979323846 * 110.0 * t) +
               0.2 * std::sin(2.0 * 3.14159265358979323846 * 660.0 * t + 0.7);
    double r = 0.35 * std::cos(2.0 * 3.14159265358979323846 * 165.0 * t + 0.2) +
               0.15 * std::sin(2.0 * 3.14159265358979323846 * 880.0 * t);
    (void)l;
    return float(r);
  };
  auto global_l = [](uint64_t s) -> float {
    double t = double(s) / 48000.0;
    return float(0.4 * std::sin(2.0 * 3.14159265358979323846 * 110.0 * t) +
                 0.2 * std::sin(2.0 * 3.14159265358979323846 * 660.0 * t + 0.7));
  };
  (void)global_at;

  std::vector<float> emitted;
  emitted.reserve(size_t(total_samples) * 2);
  size_t callbacks = 0;
  auto cb = [](const float* interleaved, size_t frames, void* user) {
    // Validate stereo chunk shape and append to the collected output.
    auto* ctx = static_cast<std::pair<std::vector<float>*, size_t*>*>(user);
    ctx->first->insert(ctx->first->end(), interleaved,
                       interleaved + frames * 2);
    ++(*ctx->second);
  };
  std::pair<std::vector<float>*, size_t*> user{&emitted, &callbacks};
  MusicStreamingOla ola(cb, &user);

  uint32_t start = 0;
  uint32_t pushes = 0;
  while (start < total_frames) {
    uint32_t frames = std::min(win_frames, total_frames - start);
    bool is_last = (start + frames >= total_frames);
    const uint64_t win_samples = uint64_t(frames) * kMusicSamplesPerFrame;
    std::vector<float> planar(size_t(2) * win_samples);
    const uint64_t base = uint64_t(start) * kMusicSamplesPerFrame;
    for (uint64_t i = 0; i < win_samples; ++i) {
      planar[i] = global_l(base + i);
      planar[win_samples + i] = global_at(base + i);
    }
    std::string err;
    if (!ola.pushWindow(planar.data(), frames, is_last, &err)) {
      check(false, "streaming pushWindow succeeds", err);
      return;
    }
    ++pushes;
    if (is_last) break;
    start += adv_frames;
  }
  check(pushes == 3, "3-window streaming push count",
        "got " + std::to_string(pushes));
  check(callbacks == 3, "3-window streaming callback count",
        "got " + std::to_string(callbacks));
  check(ola.finished(), "streaming engine finished");
  check(ola.total_emitted_frames() == uint64_t(total_samples),
        "streaming exact sample count 3,440,640",
        "got " + std::to_string(ola.total_emitted_frames()));
  check(emitted.size() == size_t(total_samples) * 2,
        "streaming emitted stereo buffer size",
        "got " + std::to_string(emitted.size()));

  float max_err = 0.0f;
  for (uint64_t s = 0; s < total_samples; ++s) {
    float el = emitted[2 * s] - global_l(s);
    float er = emitted[2 * s + 1] - global_at(s);
    max_err = std::max(max_err, std::max(std::fabs(el), std::fabs(er)));
  }
  check(max_err < 1e-5f, "streaming Hann crossfade reconstructs aligned signal",
        "max_err=" + std::to_string(max_err));

  // Boundary derivative continuity at the two seams (512 and 1024 latent
  // frames): the first difference across the seam must match the underlying
  // smooth signal's first difference.
  bool seam_ok = true;
  float seam_err = 0.0f;
  for (uint32_t seam_frame : {adv_frames, 2 * adv_frames}) {
    uint64_t s0 = uint64_t(seam_frame) * kMusicSamplesPerFrame;
    for (int ch = 0; ch < 2; ++ch) {
      float d_emit = emitted[2 * s0 + ch] - emitted[2 * (s0 - 1) + ch];
      float expected = ch == 0
                           ? global_l(s0) - global_l(s0 - 1)
                           : global_at(s0) - global_at(s0 - 1);
      seam_err = std::max(seam_err, std::fabs(d_emit - expected));
    }
  }
  if (seam_err >= 1e-4f) seam_ok = false;
  check(seam_ok, "streaming seam derivative continuity",
        "seam_err=" + std::to_string(seam_err));

  // A single short final window shorter than the full window is emitted
  // directly with exact frame count (single-window duration case).
  std::vector<float> short_out;
  size_t short_cb = 0;
  std::pair<std::vector<float>*, size_t*> suser{&short_out, &short_cb};
  MusicStreamingOla solo(cb, &suser);
  const uint32_t sframes = 40;
  std::vector<float> splanar(size_t(2) * sframes * kMusicSamplesPerFrame,
                             0.25f);
  std::string serr;
  check(solo.pushWindow(splanar.data(), sframes, true, &serr),
        "single short window push", serr);
  check(short_cb == 1 &&
            short_out.size() == size_t(sframes) * kMusicSamplesPerFrame * 2,
        "single short window exact output size");
}

void test_wav_writer() {
  const uint32_t frames = 600;
  std::vector<float> planar(size_t(2) * frames);
  for (uint32_t i = 0; i < frames; ++i) {
    planar[i] = std::sin(0.05f * float(i)) * 0.5f;
    planar[frames + i] = (i % 97 == 0) ? 1.7f
                                       : ((i % 89 == 0) ? -1.4f
                                                        : -0.25f * std::cos(
                                                                    0.03f * float(i)));
  }
  const std::string base = "/tmp/boom_music_wav_" +
                           std::to_string(static_cast<long long>(getpid()));
  const std::string p16 = base + "_pcm16.wav";
  const std::string pf32 = base + "_f32.wav";
  std::string err;
  check(writeMusicWav(p16, planar.data(), frames, false, &err),
        "write PCM16 WAV", err);
  check(writeMusicWav(pf32, planar.data(), frames, true, &err),
        "write IEEE float32 WAV", err);

  auto read_file = [](const std::string& path, std::vector<uint8_t>* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out->assign(std::istreambuf_iterator<char>(f), {});
    return true;
  };
  auto u16 = [](const std::vector<uint8_t>& b, size_t o) -> uint16_t {
    return uint16_t(b[o]) | (uint16_t(b[o + 1]) << 8);
  };
  auto u32 = [](const std::vector<uint8_t>& b, size_t o) -> uint32_t {
    return uint32_t(b[o]) | (uint32_t(b[o + 1]) << 8) |
           (uint32_t(b[o + 2]) << 16) | (uint32_t(b[o + 3]) << 24);
  };

  std::vector<uint8_t> b16, b32;
  check(read_file(p16, &b16) && read_file(pf32, &b32),
        "read back WAV files");
  check(b16.size() == 44 + size_t(frames) * 2 * 2, "PCM16 WAV byte size",
        "got " + std::to_string(b16.size()));
  check(std::memcmp(b16.data(), "RIFF", 4) == 0 &&
            u32(b16, 4) == b16.size() - 8 &&
            std::memcmp(b16.data() + 8, "WAVE", 4) == 0,
        "PCM16 RIFF/WAVE header and size");
  check(std::memcmp(b16.data() + 12, "fmt ", 4) == 0 && u16(b16, 16) == 16 &&
            u16(b16, 20) == 1 && u16(b16, 22) == 2 && u32(b16, 24) == 48000 &&
            u32(b16, 28) == 48000 * 4 && u16(b16, 32) == 4 && u16(b16, 34) == 16,
        "PCM16 fmt chunk fields (48 kHz stereo)");
  check(std::memcmp(b16.data() + 36, "data", 4) == 0 &&
            u32(b16, 40) == frames * 2 * 2,
        "PCM16 data chunk size");
  bool pcm_match = true;
  for (uint32_t i = 0; i < frames && pcm_match; ++i) {
    auto expect_q = [](float v) -> int16_t {
      v = std::clamp(v, -1.0f, 1.0f);
      long s = std::lrintf(v * 32767.0f);
      return int16_t(std::clamp<long>(s, -32768, 32767));
    };
    int16_t got_l = int16_t(u16(b16, 44 + i * 4));
    int16_t got_r = int16_t(u16(b16, 44 + i * 4 + 2));
    if (got_l != expect_q(planar[i]) ||
        got_r != expect_q(planar[frames + i]))
      pcm_match = false;
  }
  check(pcm_match, "PCM16 payload matches clamped/rounded planar input");

  check(b32.size() == 44 + size_t(frames) * 2 * 4 && u16(b32, 20) == 3 &&
            u16(b32, 22) == 2 && u32(b32, 24) == 48000 &&
            u32(b32, 28) == 48000 * 8 && u16(b32, 32) == 8 && u16(b32, 34) == 32,
        "IEEE float32 WAV header fields");
  bool f_match = true;
  for (uint32_t i = 0; i < frames && f_match; ++i) {
    float l, r;
    std::memcpy(&l, b32.data() + 44 + i * 8, 4);
    std::memcpy(&r, b32.data() + 44 + i * 8 + 4, 4);
    if (l != planar[i] || r != planar[frames + i]) f_match = false;
  }
  check(f_match, "IEEE float32 payload bit-exact");

  std::error_code ec;
  std::filesystem::remove(p16, ec);
  std::filesystem::remove(pf32, ec);
}

}  // namespace

int main() {
  test_stft_istft_roundtrip();
  test_decoder_weights_and_channel_independence();
  test_full_window_decode();
  test_cpu_cuda_vulkan_parity();
  test_streaming_ola();
  test_wav_writer();
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all music audio decoder tests passed\n";
  return 0;
}
