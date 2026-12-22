// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Native MMAudio Foley synthesis: boom_foley_* C ABI contracts, deterministic
// T2A WAV output (same seed twice is byte-identical), non-silent PCM and a
// small synthetic V2A generation exercising CLIP visual and Synchformer. Skips
// (exit 77) without the model directory or a CUDA device.

#include <sonicboom/capi.h>
#include <sonicboom/model/mmaudio.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++g_failures;
  }
}

void clear_err(boom_error **err) {
  if (err && *err) {
    boom_error_free(*err);
    *err = nullptr;
  }
}

std::vector<uint8_t> read_bytes(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                              std::istreambuf_iterator<char>());
}

bool wav_non_silent(const std::vector<uint8_t> &wav, size_t expect_samples) {
  if (wav.size() < 44 || std::memcmp(wav.data(), "RIFF", 4) != 0 ||
      std::memcmp(wav.data() + 8, "WAVE", 4) != 0)
    return false;
  if (wav.size() != 44 + expect_samples * 2) return false;
  const auto *pcm = reinterpret_cast<const int16_t *>(wav.data() + 44);
  size_t nonzero = 0;
  double energy = 0.0;
  for (size_t i = 0; i < expect_samples; ++i) {
    if (pcm[i] != 0) ++nonzero;
    energy += double(pcm[i]) * double(pcm[i]);
  }
  return nonzero > expect_samples / 2 &&
         std::sqrt(energy / std::max<size_t>(1, expect_samples)) > 1.0;
}

}  // namespace

int main() {
  std::string dir;
  if (const char *env = std::getenv("SONICBOOM_FOLEY_DIR")) dir = env;
  if (dir.empty()) dir = std::string(SONICBOOM_SRC_DIR) + "/models/mmaudio";
  if (!fs::is_directory(dir) ||
      !fs::exists(fs::path(dir) / "weights/mmaudio_medium_44k.pth") ||
      !fs::exists(fs::path(dir) / "clip/bpe_simple_vocab_16e6.txt")) {
    std::cout << "skip: MMAudio model not found at " << dir << "\n";
    return 77;
  }
  if (!sonicboom::mm::foley_cuda_available()) {
    std::cout << "skip: no CUDA device for MMAudio Foley\n";
    return 77;
  }

  const std::string tag =
      "/tmp/boom-test-foley-" + std::to_string(long(getpid()));
  const std::string wav1 = tag + "-a.wav";
  const std::string wav2 = tag + "-b.wav";

  // Request validation.
  boom_foley_model *model = nullptr;
  boom_error *err = nullptr;
  boom_foley_model *bad = reinterpret_cast<boom_foley_model *>(0x1);
  boom_status st = boom_foley_model_load("", &bad, &err);
  check(st == BOOM_ERR_BINDING && bad == nullptr,
        "empty model directory is rejected");
  clear_err(&err);

  bad = reinterpret_cast<boom_foley_model *>(0x1);
  st = boom_foley_model_load("/nonexistent/mmaudio-model-dir", &bad, &err);
  check(st == BOOM_ERR_UNSUPPORTED && bad == nullptr,
        "missing model directory is rejected");
  clear_err(&err);

  st = boom_foley_model_load(dir.c_str(), &model, &err);
  check(st == BOOM_OK && model != nullptr, "C ABI model load succeeds");
  if (st != BOOM_OK) clear_err(&err);
  check(model && boom_foley_model_sample_rate(model) == 44100,
        "model sample rate is 44100");
  check(boom_foley_model_sample_rate(nullptr) == 0,
        "null model reports sample rate 0");

  st = boom_foley_generate_wav(nullptr, nullptr, nullptr, wav1.c_str(), nullptr,
                               &err);
  check(st == BOOM_ERR_INTERNAL, "null model is rejected");
  clear_err(&err);

  boom_foley_options opts;
  std::memset(&opts, 0, sizeof(opts));
  opts.struct_size = sizeof(opts);
  opts.prompt = "heavy rain falling outside a window";
  opts.negative_prompt = nullptr;  // default suppression prompt
  opts.duration = 1.0;
  opts.seed = 42;
  opts.num_steps = 4;
  opts.cfg_strength = 4.5f;

  boom_foley_stats stats;
  std::memset(&stats, 0, sizeof(stats));

  boom_foley_options small_opts = opts;
  small_opts.struct_size = sizeof(size_t) / 2;
  err = nullptr;
  st = boom_foley_generate_wav(model, nullptr, &small_opts, wav1.c_str(),
                               nullptr, &err);
  check(st == BOOM_ERR_BINDING, "undersized options struct is rejected");
  clear_err(&err);

  stats.struct_size = 4;
  err = nullptr;
  st = boom_foley_generate_wav(model, nullptr, &opts, wav1.c_str(), &stats,
                               &err);
  check(st == BOOM_ERR_BINDING, "undersized stats struct is rejected");
  clear_err(&err);

  // Invalid video description.
  uint8_t dummy_px[3 * 4] = {};
  boom_foley_video bad_video;
  std::memset(&bad_video, 0, sizeof(bad_video));
  bad_video.struct_size = sizeof(bad_video);
  bad_video.rgb = dummy_px;
  bad_video.width = 0;
  bad_video.height = 2;
  bad_video.num_frames = 2;
  err = nullptr;
  st = boom_foley_generate_wav(model, &bad_video, &opts, wav1.c_str(), nullptr,
                               &err);
  check(st == BOOM_ERR_BINDING, "zero-width video is rejected");
  clear_err(&err);
  bad_video.width = 2;
  bad_video.rgb = nullptr;
  err = nullptr;
  st = boom_foley_generate_wav(model, &bad_video, &opts, wav1.c_str(), nullptr,
                               &err);
  check(st == BOOM_ERR_BINDING, "null RGB video is rejected");
  clear_err(&err);

  // Text-to-audio determinism.
  stats.struct_size = sizeof(stats);
  err = nullptr;
  st = boom_foley_generate_wav(model, nullptr, &opts, wav1.c_str(), &stats,
                               &err);
  check(st == BOOM_OK, "T2A generation succeeds");
  if (st != BOOM_OK) clear_err(&err);
  const size_t expect_samples = 44 * 1024;  // ceil(1.0*44100/1024)*1024
  check(stats.samples == expect_samples, "T2A sample count matches 1.0 s");
  check(stats.sample_rate == 44100 && stats.cuda == 1,
        "T2A stats report 44100 Hz CUDA");
  check(stats.seconds > 0.0 && stats.peak_device_bytes > 100u * 1024 * 1024,
        "T2A stats report wall time and device peak");

  err = nullptr;
  st = boom_foley_generate_wav(model, nullptr, &opts, wav2.c_str(), nullptr,
                               &err);
  check(st == BOOM_OK, "second T2A generation succeeds");
  if (st != BOOM_OK) clear_err(&err);
  const auto bytes1 = read_bytes(wav1);
  const auto bytes2 = read_bytes(wav2);
  check(!bytes1.empty() && bytes1 == bytes2,
        "same seed and inputs produce a byte-identical WAV");
  check(wav_non_silent(bytes1, expect_samples),
        "T2A WAV is valid non-silent 16-bit PCM");

  // Small synthetic V2A: 20 frames at 16 fps of 64x64 RGB.
  const int W = 64, H = 64, N = 20;
  std::vector<uint8_t> rgb(size_t(W) * H * N * 3);
  for (int f = 0; f < N; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t i = (size_t(f) * W * H + size_t(y) * W + x) * 3;
        rgb[i + 0] = uint8_t((x * 4 + f * 7) & 255);
        rgb[i + 1] = uint8_t((y * 4 + f * 3) & 255);
        rgb[i + 2] = uint8_t(((x ^ y) * 5 + f * 11) & 255);
      }
    }
  }
  std::vector<double> times(N);
  for (int i = 0; i < N; ++i) times[i] = double(i) / 16.0;
  boom_foley_video video;
  std::memset(&video, 0, sizeof(video));
  video.struct_size = sizeof(video);
  video.rgb = rgb.data();
  video.width = W;
  video.height = H;
  video.num_frames = N;
  video.frame_times = times.data();
  boom_foley_options vopts = opts;
  vopts.prompt = "";
  vopts.duration = 0.0;  // full video duration
  const std::string wav3 = tag + "-v2a.wav";
  boom_foley_stats vstats;
  std::memset(&vstats, 0, sizeof(vstats));
  vstats.struct_size = sizeof(vstats);
  err = nullptr;
  st = boom_foley_generate_wav(model, &video, &vopts, wav3.c_str(), &vstats,
                               &err);
  check(st == BOOM_OK, "V2A generation succeeds");
  if (st != BOOM_OK) clear_err(&err);
  check(st == BOOM_OK && vstats.samples > 0 && vstats.samples % 1024 == 0,
        "V2A stats report a latent-aligned sample count");
  check(st == BOOM_OK && vstats.cuda == 1 && vstats.peak_device_bytes > 0,
        "V2A stats report device execution and peak");
  const auto bytes3 = read_bytes(wav3);
  check(st == BOOM_OK &&
            wav_non_silent(bytes3, static_cast<size_t>(vstats.samples)),
        "V2A WAV is valid non-silent 16-bit PCM");

  for (const std::string &p : {wav1, wav2, wav3}) {
    std::error_code ec;
    fs::remove(p, ec);
  }
  boom_foley_model_free(model);
  boom_foley_model_free(nullptr);

  if (g_failures) {
    std::cerr << g_failures << " foley check(s) failed\n";
    return 1;
  }
  std::cout << "foley checks passed\n";
  return 0;
}
