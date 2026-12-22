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

// Native background removal (matting) with BiRefNet_lite. The model is the
// MIT-licensed BiRefNet_lite checkpoint (Swin-T backbone with multi-scale
// input concatenation, ASPPDeformable decoder and patch injection); the
// forward implementation is native f32 C++ with a CUDA backend and a CPU
// reference path. No Python, ONNX Runtime or PyTorch runtime is used.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::matte {

struct MatteConfig {
  // Square network input resolution. The reference uses 1024; values must be
  // positive multiple of 64 and at least 64.
  int64_t input_size = 1024;
  // Prefer the CUDA backend when the library was built with CUDA and a device
  // is present. Otherwise the CPU reference path runs.
  bool use_cuda = true;
};

struct MatteStats {
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool cuda = false;
};

// True when the library was built with CUDA and a device is usable.
bool matte_cuda_available() noexcept;

class Matte {
 public:
  static std::expected<std::unique_ptr<Matte>, std::string> load(
      const std::filesystem::path& dir, MatteConfig config = {});

  Matte(const Matte&) = delete;
  Matte& operator=(const Matte&) = delete;
  ~Matte();

  const MatteConfig& config() const noexcept;

  // Total f32 parameter bytes (folded host weights).
  int64_t weight_bytes() const noexcept;

  // Whether the loaded model will execute on CUDA for this config.
  bool uses_cuda() const noexcept;

  // Remove the background from an RGB image. `rgb` is width*height*3 bytes,
  // HWC, top row first. The return value is width*height alpha values in
  // [0, 1] (HWC, one channel). Threshold t in [0, 1) rescales the soft alpha
  // smoothly above t: a' = clamp((a - t) / (1 - t), 0, 1); t = 0 keeps the
  // model output unchanged.
  std::expected<std::vector<float>, std::string> alpha(
      const uint8_t* rgb, int width, int height, float threshold = 0.0f,
      MatteStats* stats = nullptr) const;

 private:
  struct Impl;
  explicit Matte(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::matte
