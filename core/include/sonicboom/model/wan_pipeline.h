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

// Wan2.2-TI2V-5B inference pipeline: text-to-video (T2V) and image-to-video
// (I2V) on the shared Wan DiT, UMT5-XXL text encoder, and causal 3D VAE.
//
// The reference is wan/textimage2video.py (WanTI2V) with its
// FlowUniPCMultistepScheduler (solver_order=2, predict_x0, flow_prediction,
// bh2, lower_order_final). The denoising loop runs cond/uncond CFG passes per
// step, the latent is [z, f_lat, h_lat, w_lat] with f_lat = (frames-1)/4 + 1,
// and I2V injects the encoded first frame once at the start and re-applies it
// after every step (masks_like(..., zero=True): frame 0 mask 0, rest 1; the
// frame-0 tokens also receive timestep 0).
//
// The three components are staged through planner::StageLifecycle
// (wan.text on the host, wan.dit on the device, wan.vae resident + workspace)
// so the device weights of one stage are released before the next stage's
// working set is acquired; a second generation on the same pipeline reloads
// the released stage from its host mirror instead of running out of memory.
//
// Layer 2: plain C++ types only.

#include <sonicboom/model/wan_dit.h>
#include <sonicboom/model/wan_text.h>
#include <sonicboom/model/wan_tokenizer.h>
#include <sonicboom/model/wan_lora.h>
#include <sonicboom/model/wan_vae.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonicboom::wan {

// FlowUniPCMultistepScheduler.set_timesteps in the scheduler's own units:
// `sigmas` has steps + 1 entries (the last is the terminal 0, cast to f32
// after the schedule math in double), `timesteps` has `steps` entries, each
// int64(sigma * num_train_timesteps) (truncated) stored as f32.
struct WanFlowSchedule {
  std::vector<float> sigmas;
  std::vector<float> timesteps;
};

WanFlowSchedule wan_flow_schedule(int64_t steps, float shift = 5.0f,
                                  int64_t num_train_timesteps = 1000);

// Partial FlowMatch schedule for video latent refinement: `sigmas` starts at
// `sigma_start` (= strength) and decreases linearly to the terminal 0 over
// `steps`; `timesteps[i] = int64(sigma * num_train_timesteps)` cast to f32.
// Unlike the full schedule no shift is applied, so t = strength is the
// normalized flow time directly (the default 0.45 lies below the A14B 0.875
// high/low expert threshold).
WanFlowSchedule wan_flow_refine_schedule(
    int64_t steps, float sigma_start, int64_t num_train_timesteps = 1000);

// Flow-matching forward noising at normalized time `sigma`:
//   x_t = (1 - sigma) * clean + sigma * seeded_noise(n, seed).
// The seeded standard-normal stream is splitmix64 + Box-Muller, the same stream
// used for T2V/I2V initial latents.
std::vector<float> wan_flow_noise(std::span<const float> clean, float sigma,
                                  uint64_t seed);

// True when a refine schedule stays strictly below the A14B expert switch
// threshold at every denoising step (so the low-noise expert alone suffices).
bool wan_refine_skips_high_noise(const WanFlowSchedule& schedule,
                                 float threshold);

// The FlowUniPC multistep scheduler (diffusers defaults as configured by the
// reference: solver_order 2, predict_x0, flow_prediction, solver_type bh2,
// lower_order_final, no disabled corrector steps). One step() per timestep in
// order; set_timesteps() resets the history.
class FlowUniPC {
 public:
  void set_timesteps(int64_t steps, float shift = 5.0f,
                     int64_t num_train_timesteps = 1000);
  // Partial schedule starting at sigma_start (video latent refine); the
  // solver history is reset exactly as in set_timesteps().
  void set_timesteps_from(int64_t steps, float sigma_start,
                          int64_t num_train_timesteps = 1000);
  const std::vector<float>& sigmas() const noexcept { return sigmas_; }
  const std::vector<float>& timesteps() const noexcept { return timesteps_; }
  int64_t steps() const noexcept { return steps_; }
  int64_t step_index() const noexcept { return step_index_; }

  // Convert a velocity model output to the x0 prediction at the current
  // sigma: x0 = sample - sigma * model_output.
  std::vector<float> convert(const std::vector<float>& sample,
                             const std::vector<float>& model_output) const;

  // One denoising step: raw velocity model output at the current step, the
  // current latent sample. Returns the next latent and advances step_index().
  std::vector<float> step(const std::vector<float>& model_output,
                          const std::vector<float>& sample);

 private:
  std::vector<float> uni_p(const std::vector<float>& sample, int64_t order);
  std::vector<float> uni_c(const std::vector<float>& this_output,
                           const std::vector<float>& last_sample,
                           const std::vector<float>& this_sample,
                           int64_t order) const;

  std::vector<float> sigmas_;
  std::vector<float> timesteps_;
  int64_t steps_ = 0;
  int64_t step_index_ = 0;
  // History of converted (x0) outputs; [0] is the older, [1] the latest.
  std::vector<float> outputs_[2];
  bool has_older_ = false;
  int64_t lower_order_nums_ = 0;
  int64_t this_order_ = 1;
  std::vector<float> last_sample_;
  bool has_last_sample_ = false;
};

// A latent video, [channels][frames][height][width] row-major f32.
struct WanLatent {
  int64_t channels = 0, frames = 0, height = 0, width = 0;
  std::vector<float> values;

  int64_t count() const noexcept {
    return channels * frames * height * width;
  }
};

// Bilinear spatial upsample of a latent [channels, frames, height, width] to
// (out_height, out_width), using half-pixel centers and edge clamping.
std::expected<WanLatent, std::string> wan_upsample_latent(
    const WanLatent& input, int64_t out_height, int64_t out_width);

// A decoded video, [channels][frames][height][width] row-major f32 in [-1,1].
struct WanVideo {
  int64_t channels = 0, frames = 0, height = 0, width = 0;
  std::vector<float> values;
};

// One RGB frame, [channels=3][height][width] row-major f32 in [-1,1].
struct WanImage {
  int64_t channels = 0, height = 0, width = 0;
  std::vector<float> values;
};

// The reference WanTI2V default negative prompt (config.sample_neg_prompt).
const char* wan_default_negative_prompt() noexcept;

// WanTI2V config: output geometry, sampler knobs, seed. Defaults follow the
// I2V generate() defaults of the reference.
struct WanPipelineConfig {
  int64_t frame_num = 121;  // (frames - 1) % 4 == 0; 121 -> 31 latent frames
  int64_t height = 704;     // multiples of 32
  int64_t width = 1280;
  int64_t steps = 40;       // T2V reference default is 50
  float shift = 5.0f;
  float guide_scale = 5.0f;
  uint64_t seed = 0;
  std::string negative_prompt;  // empty -> wan_default_negative_prompt()
  int64_t max_area = 704 * 1280;  // I2V output area (best_output_size)
};

struct WanSampleStats {
  int64_t forwards = 0;            // DiT evaluations (2/step CFG; 1/step at cfg=1)
  int64_t node_dispatches = 0;     // dispatch count of the last DiT forward
  bool clo = false;                // last forward ran the Boom IR CLO route
  double text_seconds = 0.0;
  double sample_seconds = 0.0;
  double decode_seconds = 0.0;
  int64_t vae_tile_count = 0;
  int64_t vae_peak_device_bytes = 0;
};

// After each denoising step: (steps done, total steps). Returning false
// cancels the run; sample() then returns the error "cancelled".
using WanProgress = std::function<bool(int64_t step, int64_t total_steps)>;

// best_output_size(w, h, dw, dh, expected_area) from the reference utils: the
// largest (ow, oh) pair with ow % dw == 0, oh % dh == 0 and ow*oh <=
// expected_area that keeps the input aspect ratio closest. For I2V the
// strides are patch_size * vae_stride = 32 x 32.
std::pair<int64_t, int64_t> wan_best_output_size(int64_t width, int64_t height,
                                                 int64_t dw = 32,
                                                 int64_t dh = 32,
                                                 int64_t expected_area =
                                                     704 * 1280);

// Reference image preparation: Lanczos-3 resize by max(ow/iw, oh/ih) to
// (round(iw*scale), round(ih*scale)), then center-crop to (ow, oh). Input and
// output are RGB f32 in [-1,1], channel-major [3, H, W].
std::expected<WanImage, std::string> wan_prepare_i2v_image(
    const WanImage& image, int64_t ow, int64_t oh);

class WanPipeline {
 public:
  // Opens the model root: DiT safetensors index, google/umt5-xxl/tokenizer.json,
  // models_t5_umt5-xxl-enc-bf16.pth (when with_text) and Wan2.2_VAE.pth.
  // With CUDA available and use_cuda, the CUDA DiT (with the
  // SONICBOOM_WAN_QUANT cache) and CUDA VAE are used; the f32 CPU DiT stays
  // mapped as the reference/fallback.
  // A Wan2.2-T2V-A14B root is detected from its metadata
  // (high_noise_model/low_noise_model configs with _class_name=WanModel and
  // model_type=t2v plus the HighNoise/LowNoise Q4_K GGUF experts): it loads
  // the high-noise GGUF expert with VRAM-adaptive residency and switches to
  // the low-noise expert when the normalized sigma drops below the threshold
  // (SONICBOOM_WAN_A14B_SWITCH, default 0.875). A14B requires CUDA.
  // LoRA: for A14B, `lora` (and optional `lora_low`) are applied at runtime
  // to the quantized experts; if `lora->path` is a directory with one
  // high-noise and one low-noise .safetensors, it is auto-paired. For the
  // TI2V-5B path, `lora` is merged offline into the F32 weights on the host.
  // With low_noise_only, an A14B root loads and runs only the LowNoise expert
  // (used by the video latent-refine path; the HighNoise GGUF is never opened).
  static std::expected<std::unique_ptr<WanPipeline>, std::string> load(
      const std::filesystem::path& root, bool with_text = true,
      bool use_cuda = true, WanVaeConfig vae_config = {},
      const WanLoraSpec* lora = nullptr,
      const WanLoraSpec* lora_low = nullptr,
      bool low_noise_only = false);

  // Component injection for tests and custom loaders (CPU DiT; an optional
  // CUDA DiT is not created here). Text/tokenizer may be null.
  static std::unique_ptr<WanPipeline> from_components(
      std::unique_ptr<WanDiffusionTransformer> dit,
      std::unique_ptr<WanVae> vae,
      std::unique_ptr<WanTextEncoder> text = nullptr,
      std::unique_ptr<WanTokenizer> tokenizer = nullptr);

  WanPipeline(const WanPipeline&) = delete;
  WanPipeline& operator=(const WanPipeline&) = delete;
  ~WanPipeline();

  const WanDitConfig& dit_config() const noexcept;
  const WanVaeConfig& vae_config() const noexcept;
  // VAE spatial downsample factor: 16 (Wan2.2 5B, patch 2) or 8 (Wan2.1,
  // patch 1). DiT token stride is patch * spatial_scale.
  int64_t spatial_scale() const noexcept;
  bool has_text() const noexcept;
  bool uses_cuda_dit() const noexcept;
  // "wan2.2-ti2v-5b", "wan2.2-t2v-a14b" or "wan2.2-i2v-a14b".
  const char* arch() const noexcept;
  bool uses_a14b() const noexcept;
  // True for the 36-channel first-frame-conditioned Wan2.2-I2V-A14B experts.
  bool uses_i2v_a14b() const noexcept;
  // The StageLifecycle accounting as text lines ("[stage-budget] ...").
  std::string stage_summary() const;

  // Tokenize + UMT5-XXL encode `text` on the host (requires with_text).
  std::expected<WanTextStates, std::string> encode_text(
      std::string_view text) const;

  // Encode one RGB frame [3, H, W] in [-1, 1] to the normalized latent
  // [z_dim, 1, H/16, W/16] (requires H, W multiples of 16).
  std::expected<WanLatent, std::string> encode_image(
      const WanImage& image) const;

  // Denoise `initial` in place (returns the final latent). `cond`/`uncond`
  // are raw UMT5 states; CFG uses the reference formula
  // uncond + guide_scale * (cond - uncond). `frame_mask` is empty (all
  // frames 1) or one 0/1 value per latent frame: masked-0 frames keep their
  // `initial` values after every step and their tokens get timestep 0.
  // `conditioning` supplies the constant DiT conditioning channels when the
  // DiT has in_dim > out_dim (Wan2.2-I2V-A14B: 20 channels = 4 mask + 16
  // encoded first frame, layout [in_dim - out_dim, F, H, W]); empty when
  // in_dim == out_dim. It is appended after the noisy `initial` channels for
  // every forward; the scheduler still advances only the `initial` channels.
  // `start_sigma` > 0 selects the partial refine schedule from t=start_sigma
  // (instead of the full shifted schedule); `low_noise_only` forces the A14B
  // low-noise expert for every step. Both default off for T2V/I2V.
  std::expected<WanLatent, std::string> sample(
      const WanLatent& initial, const WanTextStates& cond,
      const WanTextStates& uncond, const WanPipelineConfig& cfg,
      std::span<const float> frame_mask = {}, WanSampleStats* stats = nullptr,
      const WanProgress& progress = {},
      std::vector<WanLatent>* trace = nullptr,
      std::span<const float> conditioning = {},
      float start_sigma = 0.0f, bool low_noise_only = false) const;

  // Decode a final latent to [3, 4*f_lat - 3, 16*h_lat, 16*w_lat] in [-1,1].
  std::expected<WanVideo, std::string> decode(
      const WanLatent& latent, WanSampleStats* stats = nullptr) const;

  // Text-to-video: seeded initial noise, prompt/negative text encoding,
  // denoising, VAE decode.
  std::expected<WanVideo, std::string> t2v(std::string_view prompt,
                                           const WanPipelineConfig& cfg,
                                           WanSampleStats* stats = nullptr,
                                           const WanProgress& progress = {},
                                           std::vector<WanLatent>* trace =
                                               nullptr) const;

  // Image-to-video: the output geometry comes from the input aspect ratio
  // through best_output_size(..., max_area); the encoded first frame is
  // clamped through the denoising loop; seeded noise fills the rest.
  std::expected<WanVideo, std::string> i2v(
      std::string_view prompt, const WanImage& image,
      const WanPipelineConfig& cfg, WanSampleStats* stats = nullptr,
      const WanProgress& progress = {},
      std::vector<WanLatent>* trace = nullptr) const;

  // Pure-video refinement (e.g. 480p -> 720p): resamples the input frames
  // [3, frames, height, width] in [-1,1] (channel-major) to cfg.width x
  // cfg.height with separable Lanczos-3 in pixel space, encodes those pixels
  // through the chunked VAE at the output resolution, noises the latent at
  // FlowMatch t = strength (recommended 0.40-0.60 to suppress ghosting), and
  // denoises cfg.steps steps with the LowNoise expert only (high_noise skipped
  // entirely when the pipeline was loaded with low_noise_only). For I2V-A14B
  // roots the 36-channel DiT conditioning is derived from latent frame 0;
  // T2V-A14B is 16 -> 16.
  std::expected<WanVideo, std::string> refine(
      std::string_view prompt, const WanVideo& input,
      const WanPipelineConfig& cfg, float strength = 0.45f,
      WanSampleStats* stats = nullptr, const WanProgress& progress = {},
      std::vector<WanLatent>* trace = nullptr) const;

 private:
  struct Impl;
  explicit WanPipeline(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::wan
