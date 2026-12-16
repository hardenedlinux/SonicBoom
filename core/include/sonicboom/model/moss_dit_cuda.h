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

// CUDA path for the MOSS-Image diffusion transformer.
//
// The checkpoint ships bf16 weights. This path quantizes every projection *at
// load* (the released bf16 bytes are never up-cast into storage) and runs the
// same arithmetic as DiffusionTransformer::forward with f32 activations
// resident on the device: one host call per projection, norm, elementwise glue
// and attention per block, and a single D2H copy of the final latent. The 42
// DiT body blocks use the format chosen by SONICBOOM_MOSS_QUANT=q8_0|q4_k|q4_0
// (default q8_0); the small head/tail layers stay Q8_0. Projections run through
// the shared quantized device matmul (MMQ on the int8 tensor cores / q8_1).
// The converted-weight disk cache is isolated per format.
//
// Weight loading is chunked: one reader thread preads the next tensor into one
// of two pinned staging buffers while the main thread quantizes the current
// one and starts its asynchronous H2D copy on a dedicated stream (so disk I/O,
// quantization and upload overlap). When pread is unavailable or
// SONICBOOM_MOSS_LOAD=mmap is set, the safetensors mmap is used instead and
// each tensor's pages are dropped with madvise(DONTNEED) after use. Weights
// stay quantized on the host (mirroring the device copy) for the lifetime of
// the object.

#include <sonicboom/model/moss_dit.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::moss {

// True when a usable CUDA device is present.
bool dit_cuda_available() noexcept;

// The two CFG condition branches evaluated by one forward_cfg() call. `batched`
// is true when both ran in one packed DiT pass (weights read once).
struct DitCfgSample {
  DitSample cond;
  DitSample uncond;
  bool batched = false;
};

class CudaDiffusionTransformer {
 public:
  static std::expected<std::unique_ptr<CudaDiffusionTransformer>, std::string>
  load(const std::filesystem::path& dir);

  CudaDiffusionTransformer(const CudaDiffusionTransformer&) = delete;
  CudaDiffusionTransformer& operator=(const CudaDiffusionTransformer&) = delete;
  ~CudaDiffusionTransformer();

  const DitConfig& config() const noexcept;
  // Bytes of quantized storage (host and device are both this size).
  int64_t weight_bytes() const noexcept;

  // Drop the device-resident weights and scratch buffers (the host quantized
  // mirror stays); the next forward re-uploads it. The pipeline calls this only
  // when the VAE workspace does not fit beside the resident DiT. Idempotent.
  void release_device();

  // Free only the CLO activation arena (the device-resident weights and the
  // compiled plans stay); the next forward re-allocates it. The pipeline calls
  // this before acquiring the VAE workspace so the workspace fits beside the
  // DiT instead of forcing a DiT release. Idempotent.
  void release_workspace();

  // True while the weights and scratch are resident on the device.
  bool device_resident() const noexcept;
  // Bring the device-resident weights back from the host mirror if they
  // were released; a no-op when already resident. Lets the pipeline time and
  // account the reload before the first forward after a release.
  std::expected<void, std::string> ensure_device_resident();

  // Same contract as DiffusionTransformer::forward, without the optional debug
  // dumps (the parity harness compares the returned latent).
  std::expected<DitSample, std::string> forward(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> text, int64_t text_len,
      const std::vector<int64_t>& skip_layers = {});

  // Evaluate the classifier-free-guidance pair in one batched DiT pass when
  // SONICBOOM_MOSS_CFG_BATCH is enabled, CLO is enabled and the activation
  // arena fits the device memory budget. Layers in uncond_skip_layers run on
  // the cond branch only. Falls back to two sequential forward() calls when
  // batching is disabled or the budget check rejects the batched arena
  // (DitCfgSample::batched is then false).
  std::expected<DitCfgSample, std::string> forward_cfg(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> cond_text, int64_t cond_len,
      std::span<const float> uncond_text, int64_t uncond_len,
      const std::vector<int64_t>& uncond_skip_layers = {});

  // Cross-step residual cache context (Round 34 Part 2c): the pipeline
  // announces each denoising step (index, total) before the primary forward;
  // index 0 starts a fresh sampling run and index < 0 clears the context so
  // secondary passes (SLG skip layers) bypass the cache. Only the CUDA CLO
  // path consumes it; SONICBOOM_MOSS_STEP_CACHE=off|balanced|fast selects the
  // policy.
  void set_step(int64_t index, int64_t total_steps);

 private:
  struct Impl;
  explicit CudaDiffusionTransformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::moss
