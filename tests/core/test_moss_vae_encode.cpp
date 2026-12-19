// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// MOSS-Image VAE encoder unit test: CPU reference vs CUDA max_abs_diff < 1e-3,
// 512x512 encode -> decode round-trip PSNR >= 28 dB, deterministic, zero OOM.
// Skips (77) when the model directory or a CUDA device is unavailable.

#include <sonicboom/model/moss_vae.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <vector>

using sonicboom::moss::VaeDecoder;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  } else {
    std::fprintf(stderr, "PASS: %s\n", what);
  }
}

// Deterministic smooth RGB test image in [-1, 1], planar CHW.
std::vector<float> make_image(int64_t h, int64_t w) {
  std::vector<float> img(static_cast<size_t>(3 * h * w));
  for (int64_t c = 0; c < 3; ++c)
    for (int64_t y = 0; y < h; ++y)
      for (int64_t x = 0; x < w; ++x) {
        const double u = static_cast<double>(x) / std::max<int64_t>(w - 1, 1);
        const double v = static_cast<double>(y) / std::max<int64_t>(h - 1, 1);
        double val = 0.5 + 0.35 * std::sin(6.28318 * (u + 0.15 * c)) *
                                std::cos(6.28318 * (v - 0.1 * c));
        val += 0.08 * std::sin(25.13 * (u + v));
        img[static_cast<size_t>((c * h + y) * w + x)] =
            static_cast<float>(std::clamp(val, 0.05, 0.95) * 2.0 - 1.0);
      }
  return img;
}

double psnr(const std::vector<float>& a, const std::vector<float>& b) {
  double mse = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    mse += d * d;
  }
  mse /= static_cast<double>(a.size());
  // Project convention: peak on [-1,1] after mapping to [0,1] is 1.0, so
  // PSNR = -10 log10(mse / 4) = 10 log10(4 / mse).
  if (mse <= 0.0) return 999.0;
  return 10.0 * std::log10(4.0 / mse);
}

}  // namespace

int main() {
  const char* env = std::getenv("SONICBOOM_MOSS_IMAGE_DIR");
  std::filesystem::path root =
      env && env[0] ? std::filesystem::path(env)
                    : std::filesystem::path("models/MOSS-Image-SFT");
  if (!std::filesystem::exists(root / "vae" /
                               "diffusion_pytorch_model.safetensors")) {
    std::fprintf(stderr, "SKIP: MOSS-Image VAE not found at %s\n",
                 root.c_str());
    return 77;
  }
  auto vae = VaeDecoder::load(root / "vae");
  if (!vae) {
    std::fprintf(stderr, "vae load failed: %s\n", vae.error().c_str());
    return 1;
  }
  const auto& cfg = (*vae)->config();

  // Small deterministic input: CPU vs CUDA comparison.
  {
    const int64_t h = 32, w = 32;
    auto img = make_image(h, w);
    auto cpu = (*vae)->encode_cpu(img, h, w);
    if (!cpu) {
      std::fprintf(stderr, "encode_cpu failed: %s\n", cpu.error().c_str());
      return 1;
    }
    auto gpu = (*vae)->encode(img, h, w);
    if (!gpu) {
      std::fprintf(stderr, "encode failed: %s\n", gpu.error().c_str());
      return 1;
    }
    auto gpu2 = (*vae)->encode(img, h, w);
    if (!gpu2) {
      std::fprintf(stderr, "encode second run failed: %s\n",
                   gpu2.error().c_str());
      return 1;
    }
    double maxdiff = 0.0;
    for (size_t i = 0; i < cpu->size(); ++i)
      maxdiff = std::max(maxdiff, std::fabs(double((*cpu)[i] - (*gpu)[i])));
    std::fprintf(stderr, "CPU vs CUDA encode max_abs_diff=%.6g\n", maxdiff);
    check(cpu->size() == static_cast<size_t>(cfg.latent_channels * h / 8 *
                                             w / 8),
          "encode output shape is [latent_channels][h/8][w/8]");
    check(maxdiff < 1e-3, "CPU vs CUDA encode max_abs_diff < 1e-3");
    check(*gpu == *gpu2, "CUDA encode is deterministic across runs");
  }

  // 512x512 round-trip PSNR.
  {
    const int64_t h = 512, w = 512;
    auto img = make_image(h, w);
    auto lat = (*vae)->encode(img, h, w);
    if (!lat) {
      std::fprintf(stderr, "512 encode failed: %s\n", lat.error().c_str());
      return 1;
    }
    auto dec = (*vae)->decode(*lat, h / 8, w / 8, nullptr);
    if (!dec) {
      std::fprintf(stderr, "512 decode failed: %s\n", dec.error().c_str());
      return 1;
    }
    double p = psnr(img, *dec);
    std::fprintf(stderr, "512x512 encode->decode PSNR=%.3f dB (project)\n", p);
    check(p >= 28.0, "512x512 encode->decode round-trip PSNR >= 28 dB");
  }

  return failures == 0 ? 0 : 1;
}
