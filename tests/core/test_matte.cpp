// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Native BiRefNet_lite matting: CPU reference determinism, threshold
// semantics, CUDA/CPU agreement at 64x64, and the boom_matte_* C ABI
// two-call RGBA contract. Skips (exit 77) without the model directory.

#include <sonicboom/capi.h>
#include <sonicboom/model/matte.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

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

std::vector<uint8_t> make_rgb(int w, int h) {
  std::vector<uint8_t> rgb(size_t(w) * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = (size_t(y) * w + x) * 3;
      rgb[i + 0] = uint8_t((x * 255) / std::max(1, w - 1));
      rgb[i + 1] = uint8_t((y * 255) / std::max(1, h - 1));
      rgb[i + 2] = uint8_t(((x ^ y) * 37) & 255);
    }
  }
  return rgb;
}

bool alpha_sane(const std::vector<float> &a, size_t expected) {
  if (a.size() != expected) return false;
  for (float v : a) {
    if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
  }
  return true;
}

double max_diff(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return 1e9;
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(double(a[i]) - double(b[i])));
  }
  return m;
}

}  // namespace

int main() {
  std::string dir;
  if (const char *env = std::getenv("SONICBOOM_MATTE_DIR")) dir = env;
  if (dir.empty()) dir = std::string(SONICBOOM_SRC_DIR) + "/models/matte";
  if (!fs::is_directory(dir) ||
      !fs::exists(fs::path(dir) / "model.safetensors") ||
      !fs::exists(fs::path(dir) / "config.json")) {
    std::cout << "skip: BiRefNet_lite model not found at " << dir << "\n";
    return 77;
  }

  const int S = 64;
  auto rgb = make_rgb(S, S);

  // CPU reference path.
  auto cpu_loaded =
      sonicboom::matte::Matte::load(dir, {int64_t(S), false});
  if (!cpu_loaded) {
    std::cerr << "FAIL: CPU load: " << cpu_loaded.error() << "\n";
    return 1;
  }
  auto &cpu = *cpu_loaded;
  check(cpu->weight_bytes() > 100 * 1024 * 1024, "CPU weights loaded");
  check(!cpu->uses_cuda(), "CPU config never reports CUDA");

  sonicboom::matte::MatteStats cstats;
  auto a1 = cpu->alpha(rgb.data(), S, S, 0.0f, &cstats);
  check(a1.has_value(), "CPU alpha succeeds");
  check(a1 && alpha_sane(*a1, size_t(S) * S), "CPU alpha in [0,1]");
  check(cstats.seconds > 0.0, "CPU stats time reported");
  check(cstats.peak_device_bytes == 0 && !cstats.cuda,
        "CPU stats report no device use");

  auto a2 = cpu->alpha(rgb.data(), S, S, 0.0f);
  check(a2.has_value() && a1 && *a1 == *a2,
        "CPU alpha is bit-identical across calls");

  auto scaled = cpu->alpha(rgb.data(), S, S, 0.25f);
  check(scaled.has_value() && a1, "CPU thresholded alpha succeeds");
  if (scaled && a1) {
    double worst = 0.0;
    for (size_t i = 0; i < a1->size(); ++i) {
      const float expected =
          std::clamp(((*a1)[i] - 0.25f) / 0.75f, 0.0f, 1.0f);
      worst = std::max(worst, std::abs(double(expected) - double((*scaled)[i])));
    }
    check(worst < 1e-5, "threshold rescale matches clamp((a-t)/(1-t))");
  }

  auto bad = cpu->alpha(rgb.data(), S, S, 1.0f);
  check(!bad.has_value(), "threshold 1.0 is rejected");
  bad = cpu->alpha(rgb.data(), S, S, -0.1f);
  check(!bad.has_value(), "negative threshold is rejected");
  bad = cpu->alpha(nullptr, S, S, 0.0f);
  check(!bad.has_value(), "null RGB pointer is rejected");

  auto bad_cfg = sonicboom::matte::Matte::load(dir, {32, false});
  check(!bad_cfg.has_value(), "input size 32 is rejected");
  bad_cfg = sonicboom::matte::Matte::load(dir, {100, false});
  check(!bad_cfg.has_value(), "non-multiple-of-64 input size is rejected");

  // CUDA path (when built with CUDA and a device is present).
  if (sonicboom::matte::matte_cuda_available()) {
    auto gpu_loaded = sonicboom::matte::Matte::load(dir, {int64_t(S), true});
    check(gpu_loaded.has_value(), "CUDA load succeeds");
    if (gpu_loaded) {
      auto &gpu = *gpu_loaded;
      check(gpu->uses_cuda(), "CUDA config selects the CUDA backend");
      sonicboom::matte::MatteStats gstats;
      auto g1 = gpu->alpha(rgb.data(), S, S, 0.0f, &gstats);
      check(g1.has_value(), "CUDA alpha succeeds");
      check(g1 && alpha_sane(*g1, size_t(S) * S), "CUDA alpha in [0,1]");
      check(gstats.cuda && gstats.seconds > 0.0,
            "CUDA stats report device execution");
      check(gstats.peak_device_bytes > 100 * 1024 * 1024,
            "CUDA device peak is reported");
      if (g1 && a1) {
        check(max_diff(*g1, *a1) < 1e-4,
              "CUDA matches the CPU reference at 64x64");
      }
      auto g2 = gpu->alpha(rgb.data(), S, S, 0.0f);
      check(g2.has_value() && g1 && *g1 == *g2,
            "CUDA alpha is bit-identical across calls");
    }
  }

  // C ABI contract.
  boom_matte_model *model = nullptr;
  boom_error *err = nullptr;
  boom_status st = boom_matte_model_load(dir.c_str(), &model, &err);
  check(st == BOOM_OK && model != nullptr, "C ABI model load succeeds");
  if (st != BOOM_OK) clear_err(&err);

  const int W = 16, H = 12;
  auto small = make_rgb(W, H);
  size_t bytes = 0;
  err = nullptr;
  st = boom_matte_process(model, small.data(), W, H, 0.0f, nullptr, 0, &bytes,
                          &err);
  check(st == BOOM_ERR_BINDING, "C ABI two-call sizing returns binding");
  check(bytes == size_t(W) * H * 4, "C ABI two-call reports RGBA byte count");
  clear_err(&err);

  err = nullptr;
  st = boom_matte_process(model, small.data(), W, H, 1.0f, nullptr, 0, &bytes,
                          &err);
  check(st == BOOM_ERR_BINDING, "C ABI rejects threshold 1.0");
  clear_err(&err);

  st = boom_matte_process(nullptr, small.data(), W, H, 0.0f, nullptr, 0, &bytes,
                          &err);
  check(st == BOOM_ERR_INTERNAL, "C ABI rejects null model");
  clear_err(&err);

  // Running the full 1024 forward through the C ABI is only done when CUDA is
  // available (the CPU reference at 1024 is intentionally unoptimized).
  if (sonicboom::matte::matte_cuda_available() && model != nullptr) {
    std::vector<uint8_t> rgba1(bytes), rgba2(bytes);
    err = nullptr;
    st = boom_matte_process(model, small.data(), W, H, 0.0f, rgba1.data(),
                            rgba1.size(), &bytes, &err);
    check(st == BOOM_OK, "C ABI process succeeds");
    if (st != BOOM_OK) clear_err(&err);
    err = nullptr;
    st = boom_matte_process(model, small.data(), W, H, 0.0f, rgba2.data(),
                            rgba2.size(), &bytes, &err);
    check(st == BOOM_OK && rgba1 == rgba2,
          "C ABI process is byte-identical across calls");
    if (st != BOOM_OK) clear_err(&err);
    bool rgb_kept = true;
    for (size_t i = 0; i < size_t(W) * H; ++i) {
      if (rgba1[i * 4 + 0] != small[i * 3 + 0] ||
          rgba1[i * 4 + 1] != small[i * 3 + 1] ||
          rgba1[i * 4 + 2] != small[i * 3 + 2]) {
        rgb_kept = false;
      }
    }
    check(rgb_kept, "C ABI RGBA keeps the input RGB channels");
  }

  boom_matte_model_free(model);
  boom_matte_model_free(nullptr);

  boom_matte_model *bad_model = reinterpret_cast<boom_matte_model *>(0x1);
  err = nullptr;
  st = boom_matte_model_load("/nonexistent/matte-model-dir", &bad_model, &err);
  check(st == BOOM_ERR_UNSUPPORTED && bad_model == nullptr,
        "C ABI rejects a missing model directory");
  clear_err(&err);

  if (g_failures) {
    std::cerr << g_failures << " matte check(s) failed\n";
    return 1;
  }
  std::cout << "matte checks passed\n";
  return 0;
}
