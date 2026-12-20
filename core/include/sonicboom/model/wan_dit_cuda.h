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

// CUDA path for the Wan2.2 TI2V-5B diffusion transformer.
//
// Same contract as WanDiffusionTransformer::forward, with f32 activations
// resident on the device and the linear weights quantized at load. The 30
// body blocks use SONICBOOM_WAN_QUANT=q8_0|q4_k (default q8_0); the small
// time/text/patch/head layers stay Q8_0. The converted-weight disk cache is
// isolated per format.
//
// Two forward routes compute the same graph:
//   * Boom IR Forward plan (SONICBOOM_WAN_CLO=1, default): the Wan plan
//     (wan_dit_plan.cpp) lowered through the Forward passes, executed by a
//     small CLO interpreter over the shared activation arena;
//   * hand-written C++ loop (SONICBOOM_WAN_CLO=0) for A/B and numeric checks.
// Cross-step LICM (SONICBOOM_WAN_LICM=0 disables) caches the 3D RoPE tables
// and the text conditioning projection across denoising steps.
//
// Layer 2: plain C++ types only.

#include <sonicboom/model/wan_dit.h>

#include <sonicboom/model/wan_lora.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::wan {

// True when a usable CUDA device is present.
bool dit_cuda_available() noexcept;

// Per-forward dispatch accounting for the CLO ablation: `node_dispatches` is
// the number of executor operations issued (one per graph node on the CLO
// path, one per kernel group on the hand-written path).
struct WanForwardStats {
  int64_t node_dispatches = 0;
  bool clo = false;
};

// Result of a CFG forward: the conditional and unconditional predictions are
// produced by one batch=2 pass when `batched`, otherwise by two sequential
// single passes on the same device.
struct WanCfgForwardResult {
  std::vector<float> cond;
  std::vector<float> uncond;
  bool batched = false;
};

// VRAM-adaptive residency plan for the A14B GGUF streaming path. Pure
// function: the caller supplies the measured free VRAM and model-derived
// sizes, so the same policy applies to every device without device-name
// special cases. `budget_override_mb` > 0 replaces the measured budget
// (used to simulate 8/12/16/24/32 GB budgets in unit tests). `reserve_mb`
// is the workspace + VAE/text safety margin that must stay free.
struct WanResidencyPlan {
  int64_t free_vram_mb = 0;
  int64_t budget_mb = 0;
  int64_t reserve_mb = 0;
  int64_t block_mb = 0;
  int64_t n_resident = 0;
  int64_t num_layers = 0;
  const char* mode = "stream";  // "full" | "hybrid" | "stream"
};
WanResidencyPlan plan_wan_residency(int64_t free_vram_mb,
                                    int64_t budget_override_mb,
                                    int64_t block_bytes, int64_t reserve_mb,
                                    int64_t num_layers);

// Host-resident block cache policy for the A14B streaming path. Pure
// function: `env_mode` is the SONICBOOM_WAN_HOST_CACHE value ("auto" | "on" |
// "off"; null/empty/invalid -> "auto"), `steps` is the total denoising steps
// of the run (0/negative when unknown), `total_bytes` is the size of all
// streamable blocks, and `mem_available_bytes` / `rss_bytes` are samples from
// the host/process (0 when unknown). `auto` enables the pageable cache only
// for long runs (steps >= 10) when MemAvailable >= total + 2 GiB and the
// estimated RSS (rss + total) stays below 18 GiB.
struct WanHostCachePolicy {
  bool enabled = false;
  const char* reason = "auto_few_steps";  // static string describing decision
};
WanHostCachePolicy plan_wan_host_cache(const char* env_mode, int64_t steps,
                                       uint64_t total_bytes,
                                       uint64_t mem_available_bytes,
                                       uint64_t rss_bytes);

class CudaWanDiffusionTransformer {
 public:
  static std::expected<std::unique_ptr<CudaWanDiffusionTransformer>, std::string>
  load(const std::filesystem::path& dir,
           const WanLoraAdapter* lora = nullptr);

  // Load a quantized GGUF DiT (Wan2.2-T2V-A14B expert) with VRAM-adaptive
  // layer residency: full/hybrid/stream modes share the same forward path.
  // `config_path` is the expert's config.json. Optional `lora` is applied at
  // runtime as y += scale * ((x @ down^T) @ up^T) with FP16 factors on device;
  // `expert` labels the log line (high-noise / low-noise).
  static std::expected<std::unique_ptr<CudaWanDiffusionTransformer>, std::string>
  load_gguf(const std::filesystem::path& config_path,
            const std::filesystem::path& gguf_path,
            const WanLoraSpec* lora = nullptr,
            const char* expert = "high-noise");

  // True for the GGUF layer-streaming path.
  bool streaming() const noexcept;
  // Activation workspace bytes the streaming path allocates for `tokens`.
  int64_t streaming_workspace_bytes(int64_t tokens) const noexcept;
  // Discard the cross-step residual delta cache (called at the A14B
  // HighNoise -> LowNoise expert switch so residuals never cross experts).
  void clear_step_cache();
  // True when at least one step-cache slot holds state (diagnostics/tests).
  bool step_cache_populated() const noexcept;

  CudaWanDiffusionTransformer(const CudaWanDiffusionTransformer&) = delete;
  CudaWanDiffusionTransformer& operator=(const CudaWanDiffusionTransformer&) =
      delete;
  ~CudaWanDiffusionTransformer();

  const WanDitConfig& config() const noexcept;
  // Bytes of quantized storage (host and device are both this size).
  int64_t weight_bytes() const noexcept;

  // Drop the device-resident weights and scratch buffers (the quantized host
  // mirror stays); the next forward re-uploads it. Idempotent.
  void release_device();
  // Free only the CLO activation arena; the next forward re-allocates it.
  void release_workspace();
  bool device_resident() const noexcept;
  std::expected<void, std::string> ensure_device_resident();

  // hidden: [in_dim, f_lat, h_lat, w_lat] row-major f32;
  // token_timesteps: [seq] f32 in token order; text: [text_rows, text_dim]
  // raw UMT5 states (padded with zero rows to text_len internally).
  // Returns the predicted clean latent [out_dim, f_lat, h_lat, w_lat].
  // `step_index`/`step_total` opt into the residual-delta step cache when
  // SONICBOOM_WAN_STEP_CACHE is balanced|fast; `branch` distinguishes CFG
  // branches of the same step. Defaults run the uncached single forward.
  std::expected<std::vector<float>, std::string> forward(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> token_timesteps,
      std::span<const float> text, int64_t step_index = -1,
      int64_t step_total = 0, int64_t branch = 0);

  // One CFG step: cond and uncond predictions for the same latent and
  // timesteps. Merged into a batch=2 forward when SONICBOOM_WAN_CFG_BATCH
  // allows and the device budget fits the batched plan, otherwise sequential.
  std::expected<WanCfgForwardResult, std::string> forward_cfg(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> token_timesteps,
      std::span<const float> text_cond, std::span<const float> text_uncond,
      int64_t step_index = -1, int64_t step_total = 0);

  WanForwardStats last_stats() const noexcept;

 private:
  struct Impl;
  explicit CudaWanDiffusionTransformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
