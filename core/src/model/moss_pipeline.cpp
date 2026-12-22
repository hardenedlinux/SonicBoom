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

// MOSS-Image pipeline executor: the reference's MOSSImageScheduler and
// MOSSImagePipeline.__call__ transcribed to f32. The scheduler's grid and
// snapping are reproduced operation for operation in single precision, since
// the timesteps the DiT sees come from those snapped values.

#include <sonicboom/model/moss_pipeline.h>

#include <cstdlib>

#if defined(SONICBOOM_USE_CUDA)
#include <nvtx3/nvToolsExt.h>  // header-only NVTX (no libnvtx link)

#include <sonicboom/model/moss_dit_cuda.h>
#endif

#include "../planner/decision_registry.h"
#include "../planner/device_pool.h"
#include "../planner/memory_budget.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <utility>

namespace sonicboom::moss {

std::vector<float> seeded_noise(int64_t n, uint64_t seed) {
  // splitmix64 + Box-Muller: deterministic, but not torch's generator (parity
  // runs pass an explicit latent).
  std::vector<float> out(static_cast<size_t>(n));
  auto next = [&]() {
    seed += 0x9e3779b97f4a7c15ull;
    uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  auto uniform = [&]() {
    return (static_cast<double>(next() >> 11) + 0.5) *
           (1.0 / 9007199254740992.0);
  };
  constexpr double kTau = 6.28318530717958647692;
  for (int64_t i = 0; i + 1 < n; i += 2) {
    const double u1 = uniform(), u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    out[static_cast<size_t>(i)] =
        static_cast<float>(r * std::cos(kTau * u2));
    out[static_cast<size_t>(i + 1)] =
        static_cast<float>(r * std::sin(kTau * u2));
  }
  if (n % 2 == 1)
    out[static_cast<size_t>(n - 1)] =
        static_cast<float>(std::sqrt(-2.0 * std::log(uniform())) *
                           std::cos(kTau * uniform()));
  return out;
}

namespace {

// Stage markers for the nsys runs that produce the per-stage breakdown. Opt-in
// (SONICBOOM_NVTX), like the planner's per-node ranges: normal runs pay nothing.
#if defined(SONICBOOM_USE_CUDA)
bool nvtx_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_NVTX");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return on;
}
struct NvtxRange {
  const bool on;
  explicit NvtxRange(const char* name) : on(nvtx_enabled()) {
    if (on) nvtxRangePushA(name);
  }
  ~NvtxRange() { if (on) nvtxRangePop(); }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};
#else
struct NvtxRange {
  explicit NvtxRange(const char*) {}
};
#endif

// grid(count, shift): `count` values from 1 down to lower, warped by shift.
// The reference evaluates each row in float32 (all grid inputs are f32).
void grid_into(std::vector<float>& values, int64_t count, double shift,
               int64_t total) {
  const double lower = shift / (static_cast<double>(total) + shift - 1.0);
  values.resize(static_cast<size_t>(count));
  const float s = static_cast<float>(shift);
  for (int64_t i = 0; i < count; ++i) {
    const double v = count == 1
                         ? 1.0
                         : 1.0 + static_cast<double>(i) * (lower - 1.0) /
                                     static_cast<double>(count - 1);
    const float vf = static_cast<float>(v);
    values[static_cast<size_t>(i)] = s * vf / (1.0f + (s - 1.0f) * vf);
  }
}

}  // namespace

FlowSchedule moss_flow_schedule(int64_t steps, float shift,
                                int64_t train_steps, float training_shift) {
  FlowSchedule out;
  if (steps < 1 || train_steps < 1 || !(shift > 0.0f) ||
      !(training_shift > 0.0f))
    return out;

  std::vector<float> sigmas;
  grid_into(sigmas, steps, static_cast<double>(shift), train_steps);

  // The training grid, descending 1 -> 1/total, flipped to ascending.
  std::vector<float> training;
  grid_into(training, train_steps, static_cast<double>(training_shift),
            train_steps);
  std::reverse(training.begin(), training.end());

  // searchsorted(training, sigmas), clamped to the last index.
  auto searchsorted = [&](float v) {
    auto it = std::lower_bound(training.begin(), training.end(), v);
    int64_t idx = static_cast<int64_t>(it - training.begin());
    return std::min(idx, train_steps - 1);
  };

  std::vector<float> snapped;
  snapped.reserve(sigmas.size());
  float last = 0.0f;
  bool have_last = false;
  for (float sigma : sigmas) {
    const int64_t upper = searchsorted(sigma);
    const int64_t lower = std::max<int64_t>(upper - 1, 0);
    const float to_lower = std::fabs(sigma - training[static_cast<size_t>(lower)]);
    const float to_upper = std::fabs(training[static_cast<size_t>(upper)] - sigma);
    const float pick = to_lower <= to_upper ? training[static_cast<size_t>(lower)]
                                            : training[static_cast<size_t>(upper)];
    // unique_consecutive
    if (!have_last || pick != last) {
      snapped.push_back(pick);
      last = pick;
      have_last = true;
    }
  }

  out.timesteps.resize(snapped.size());
  for (size_t i = 0; i < snapped.size(); ++i)
    out.timesteps[i] = snapped[i] * static_cast<float>(train_steps);
  out.sigmas = snapped;
  out.sigmas.push_back(0.0f);
  return out;
}

struct MossPipeline::Impl {
  std::unique_ptr<TextEncoder> text;
  std::unique_ptr<DiffusionTransformer> dit;
#if defined(SONICBOOM_USE_CUDA)
  // The device-resident Q8_0 DiT (M2). When present it replaces the f32 CPU
  // executor for every denoising forward; the CPU transformer stays loaded as
  // the reference/fallback and for the public transformer() accessor.
  std::unique_ptr<CudaDiffusionTransformer> dit_cuda;
#endif
  std::unique_ptr<VaeDecoder> vae;
  // Unified stage lifecycle (memory_budget.h): the text encoder is host-only
  // (zero device bytes), the DiT holds its Q8_0 weights on the device, and the
  // VAE's weights stay device-resident while its decode workspace is acquired
  // and released around each decode. Release/reload decisions come from
  // StageLifecycle::plan_acquire instead of a hardcoded caller sequence.
  mutable planner::StageLifecycle stages;
  bool stages_declared = false;

  static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }

  const DitConfig& dit_config() const noexcept {
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) return dit_cuda->config();
#endif
    return dit->config();
  }

  std::expected<DitSample, std::string> forward(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> text, int64_t text_len,
      const std::vector<int64_t>& skip) const {
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      if (!stages.is_resident(planner::StageId::Dit) ||
          !dit_cuda->device_resident()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto r = dit_cuda->ensure_device_resident(); !r)
          return std::unexpected(r.error());
        const double ms = ms_since(t0);
        stages.mark_resident(planner::StageId::Dit,
                             uint64_t(dit_cuda->weight_bytes()));
        std::printf("[moss.stage] moss.dit reload_ms=%.3f state=resident "
                    "device_resident_bytes=%lld\n",
                    ms, static_cast<long long>(dit_cuda->weight_bytes()));
      }
      return dit_cuda->forward(hidden, height, width, timestep, text, text_len,
                               skip);
    }
#endif
    return dit->forward(hidden, height, width, timestep, text, text_len, skip);
  }

  std::expected<DitCfgSample, std::string> forward_cfg(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> cond_text, int64_t cond_len,
      std::span<const float> uncond_text, int64_t uncond_len,
      const std::vector<int64_t>& skip) const {
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      if (!stages.is_resident(planner::StageId::Dit) ||
          !dit_cuda->device_resident()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto r = dit_cuda->ensure_device_resident(); !r)
          return std::unexpected(r.error());
        const double ms = ms_since(t0);
        stages.mark_resident(planner::StageId::Dit,
                             uint64_t(dit_cuda->weight_bytes()));
        std::printf("[moss.stage] moss.dit reload_ms=%.3f state=resident "
                    "device_resident_bytes=%lld\n",
                    ms, static_cast<long long>(dit_cuda->weight_bytes()));
      }
      return dit_cuda->forward_cfg(hidden, height, width, timestep, cond_text,
                                   cond_len, uncond_text, uncond_len, skip);
    }
#endif
    static const std::vector<int64_t> kNoSkip;
    auto c = dit->forward(hidden, height, width, timestep, cond_text, cond_len,
                          kNoSkip);
    if (!c) return std::unexpected(c.error());
    auto u = dit->forward(hidden, height, width, timestep, uncond_text,
                          uncond_len, skip);
    if (!u) return std::unexpected(u.error());
    DitCfgSample out;
    out.cond = std::move(*c);
    out.uncond = std::move(*u);
    out.batched = false;
    return out;
  }
};

MossPipeline::MossPipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MossPipeline::~MossPipeline() = default;

const TextEncoder* MossPipeline::text_encoder() const noexcept {
  return impl_->text.get();
}
const DiffusionTransformer* MossPipeline::transformer() const noexcept {
  return impl_->dit.get();
}
const VaeDecoder* MossPipeline::vae() const noexcept { return impl_->vae.get(); }

std::expected<std::unique_ptr<MossPipeline>, std::string> MossPipeline::load(
    const std::filesystem::path& root, bool with_text,
    const std::vector<MossLoraSpec>& loras) {
  auto impl = std::make_unique<Impl>();
  if (with_text) {
    auto text = TextEncoder::load(root / "text_encoder");
    if (!text) return std::unexpected("text encoder: " + text.error());
    impl->text = std::move(*text);
  }
  auto dit = DiffusionTransformer::load(root / "transformer", loras);
  if (!dit) return std::unexpected("transformer: " + dit.error());
  impl->dit = std::move(*dit);

  // R2: the DiT executor is an automatic choice, made once per model/device
  // and recorded in the decision registry. The device path quantizes the
  // checkpoint to Q8_0 at load and keeps every activation resident; it is the
  // only one that meets the image-generation time budget, so it wins when a
  // device is present and it loads. SONICBOOM_MOSS_DIT=cpu pins the f32 CPU
  // executor, =cuda makes a device failure fatal instead of falling back.
  {
    const char* env = std::getenv("SONICBOOM_MOSS_DIT");
    const bool want_cpu = env != nullptr && std::string(env) == "cpu";
    const bool want_cuda = env != nullptr && std::string(env) == "cuda";
    planner::decisions::Entry entry;
    entry.name = "moss.dit.executor";
    entry.scope = "transformer";
    entry.env = "SONICBOOM_MOSS_DIT";
    entry.candidates = "cpu-f32-mmap|cuda-q8_0";
    entry.numerics = "cpu: f32 activations, bf16 weights; cuda: f32 "
                     "activations, Q8_0 weights";
#if defined(SONICBOOM_USE_CUDA)
    std::string cuda_error;
    if (!want_cpu && moss::dit_cuda_available()) {
      auto cuda = CudaDiffusionTransformer::load(root / "transformer", loras);
      if (cuda) {
        impl->dit_cuda = std::move(*cuda);
      } else {
        cuda_error = cuda.error();
      }
    } else if (!want_cpu) {
      cuda_error = "no CUDA device";
    }
    if (impl->dit_cuda) {
      entry.value = "cuda-q8_0";
      entry.source = want_cuda ? planner::decisions::Source::Env
                               : planner::decisions::Source::Default;
      entry.inputs = "weights=" +
                     std::to_string(impl->dit_cuda->weight_bytes()) +
                     "B device=8GiB";
      entry.reason = "Q8_0 fits the device and the per-forward cost is the "
                     "image-generation budget; the CPU executor is 14 s per "
                     "forward";
      entry.vram_bytes = impl->dit_cuda->weight_bytes();
    } else {
      if (want_cuda)
        return std::unexpected("transformer: CUDA DiT requested but " +
                               cuda_error);
      entry.value = "cpu-f32-mmap";
      entry.source = planner::decisions::Source::Default;
      entry.inputs = "weights=" + std::to_string(impl->dit->weight_bytes()) +
                     "B device=8GiB";
      entry.reason = cuda_error.empty()
                         ? "pinned by SONICBOOM_MOSS_DIT"
                         : "device path unavailable (" + cuda_error + ")";
      entry.vram_bytes = 0;
    }
#else
    (void)want_cpu;
    (void)want_cuda;
    entry.value = "cpu-f32-mmap";
    entry.source = planner::decisions::Source::Default;
    entry.reason = "built without CUDA";
    entry.vram_bytes = 0;
#endif
    planner::decisions::record(entry);
  }

  auto vae = VaeDecoder::load(root / "vae");
  if (!vae) return std::unexpected("vae: " + vae.error());
  impl->vae = std::move(*vae);

  // Declare the three pipeline stages and their initial device footprints.
  // The text encoder is host-only (its bf16 weights do not fit the device), so
  // its device-resident byte count is zero and it is never evicted.
  impl->stages.declare(planner::StageId::Text, "moss.text");
  impl->stages.declare(planner::StageId::Dit, "moss.dit");
  impl->stages.declare(planner::StageId::Vae, "moss.vae");
#if defined(SONICBOOM_USE_CUDA)
  if (impl->dit_cuda)
    impl->stages.set_release(planner::StageId::Dit,
                             [self = impl.get()] { self->dit_cuda->release_device(); });
#endif
  if (impl->vae)
    impl->stages.set_workspace_release(
        planner::StageId::Vae,
        [self = impl.get()] { self->vae->release_cached_memory(); });
  const uint64_t text_host =
      impl->text ? static_cast<uint64_t>(impl->text->weight_bytes()) : 0;
  impl->stages.mark_resident(planner::StageId::Text, 0);
  const uint64_t dit_bytes =
#if defined(SONICBOOM_USE_CUDA)
      impl->dit_cuda ? static_cast<uint64_t>(impl->dit_cuda->weight_bytes()) : 0;
#else
      0;
#endif
  if (dit_bytes != 0) impl->stages.mark_resident(planner::StageId::Dit, dit_bytes);
  const uint64_t vae_bytes =
      impl->vae ? static_cast<uint64_t>(impl->vae->weight_bytes()) : 0;
  impl->stages.mark_resident(planner::StageId::Vae, vae_bytes);
  std::printf("[moss.stage] moss.text state=resident mode=cpu "
              "device_resident_bytes=0 host_bytes=%llu\n",
              static_cast<unsigned long long>(text_host));
  std::printf("[moss.stage] moss.dit state=%s device_resident_bytes=%llu\n",
              impl->stages.is_resident(planner::StageId::Dit) ? "resident"
                                                              : "released",
              static_cast<unsigned long long>(dit_bytes));
  std::printf("[moss.stage] moss.vae state=resident device_resident_bytes=%llu\n",
              static_cast<unsigned long long>(vae_bytes));
  std::printf("%s", impl->stages.format().c_str());
  impl->stages_declared = true;
  return std::unique_ptr<MossPipeline>(new MossPipeline(std::move(impl)));
}

std::expected<HiddenStates, std::string> MossPipeline::encode(
    std::span<const int32_t> ids) const {
  if (impl_->text == nullptr)
    return std::unexpected("pipeline loaded without the text encoder");
  NvtxRange text_range("moss.text_encode");
  return impl_->text->forward(ids);
}

std::expected<MossLatent, std::string> MossPipeline::sample(
    const MossLatent& latent, const MossConditioning& cond,
    const MossPipelineConfig& cfg, std::vector<MossLatent>* trace,
    MossSampleStats* stats, const MossProgress& progress,
    int64_t image_index) const {
  const DitConfig& dit_cfg = impl_->dit_config();
  if (latent.channels != dit_cfg.latent_channels || latent.height <= 0 ||
      latent.width <= 0)
    return std::unexpected("sample: latent shape does not match the DiT");
  if (static_cast<int64_t>(latent.values.size()) != latent.count())
    return std::unexpected("sample: latent buffer size mismatch");
  const int64_t text_dim = dit_cfg.text_dim;
  if (cond.text_len < 1 ||
      static_cast<int64_t>(cond.text.size()) != cond.text_len * text_dim)
    return std::unexpected("sample: conditioning text size mismatch");
  const bool do_cfg = cfg.guidance_scale != 1.0f;
  if (do_cfg && (cond.negative_len < 1 ||
                 static_cast<int64_t>(cond.negative.size()) !=
                     cond.negative_len * text_dim))
    return std::unexpected("sample: CFG needs a negative conditioning");
  if (cfg.steps < 1)
    return std::unexpected("sample: steps must be positive");

  const FlowSchedule schedule = moss_flow_schedule(cfg.steps);
  if (schedule.timesteps.empty())
    return std::unexpected("sample: empty schedule");
  const int64_t steps = static_cast<int64_t>(schedule.timesteps.size());

  const bool has_init = !cfg.init_latent.empty();
  int64_t start_step = 0;
  float t_start = 0.0f;
  if (has_init) {
    if (static_cast<int64_t>(cfg.init_latent.size()) != latent.count())
      return std::unexpected("sample: init latent size mismatch");
    if (!std::isfinite(cfg.strength) || !(cfg.strength > 0.0f) ||
        cfg.strength > 1.0f)
      return std::unexpected("sample: strength must be in (0, 1]");
    start_step = static_cast<int64_t>(
        std::llround(static_cast<double>(steps) *
                     (1.0 - static_cast<double>(cfg.strength))));
    start_step = std::max<int64_t>(0, std::min<int64_t>(start_step, steps - 1));
    t_start = schedule.sigmas[static_cast<size_t>(start_step)];
    if (!cfg.mask.empty()) {
      const int64_t mask_count = latent.height * latent.width;
      if (static_cast<int64_t>(cfg.mask.size()) != mask_count)
        return std::unexpected("sample: mask size does not match latent grid");
      for (float m : cfg.mask)
        if (!std::isfinite(m) || m < 0.0f || m > 1.0f)
          return std::unexpected("sample: mask values must be in [0, 1]");
    }
  }

  std::vector<float> x0 = cfg.init_latent;
  MossLatent current = latent;
  // strength == 1 at step 0 is pure text-to-image: keep the input latent
  // untouched so it is bit-identical to the T2I path.
  const bool pure_t2i = !has_init || (start_step == 0 && cfg.strength >= 1.0f);
  if (!pure_t2i) {
    for (size_t i = 0; i < current.values.size(); ++i)
      current.values[i] =
          (1.0f - t_start) * x0[i] + t_start * latent.values[i];
  }
  std::vector<float> pred;
  std::vector<float> conditional;
  static const std::vector<int64_t> kNoSkip;
  const auto start = std::chrono::steady_clock::now();
  int64_t forwards = 0;
  // Cross-step residual cache (Round 34 Part 2c): the primary forward of each
  // step sees (step, steps); secondary SLG passes run with the context cleared.
  auto set_dit_step = [&](int64_t index) {
#if defined(SONICBOOM_USE_CUDA)
    if (impl_->dit_cuda)
      impl_->dit_cuda->set_step(index, index >= 0 ? steps : 0);
#else
    (void)index;
#endif
  };

  for (int64_t step = start_step; step < steps; ++step) {
    NvtxRange step_range("moss.step");
    const float timestep = schedule.timesteps[static_cast<size_t>(step)];
    const double fraction = static_cast<double>(step) / static_cast<double>(steps);
    const bool skip_active =
        cfg.slg_start <= fraction && fraction < cfg.slg_stop;

    const bool need_conditional =
        !cfg.slg_layers.empty() && cfg.slg_scale > 0.0f && skip_active;
    if (do_cfg) {
      const std::vector<int64_t>& skip =
          (skip_active && !cfg.uncond_skip_layers.empty())
              ? cfg.uncond_skip_layers
              : kNoSkip;
      set_dit_step(step);
      auto cfg_out = [&] {
        NvtxRange forward_range("moss.dit_forward");
        return impl_->forward_cfg(
            current.values, current.height, current.width, timestep,
            cond.text, cond.text_len, cond.negative, cond.negative_len, skip);
      }();
      set_dit_step(-1);
      if (!cfg_out) return std::unexpected(cfg_out.error());
      ++forwards;
      ++forwards;
      pred = cfg_out->cond.values;
      if (need_conditional) conditional = cfg_out->cond.values;
      const float scale = cfg.guidance_scale;
      for (size_t i = 0; i < pred.size(); ++i)
        pred[i] =
            cfg_out->uncond.values[i] + scale * (pred[i] - cfg_out->uncond.values[i]);
    } else {
      set_dit_step(step);
      auto cond_out = [&] {
        NvtxRange forward_range("moss.dit_forward");
        return impl_->forward(current.values, current.height, current.width,
                              timestep, cond.text, cond.text_len, kNoSkip);
      }();
      set_dit_step(-1);
      if (!cond_out) return std::unexpected(cond_out.error());
      ++forwards;
      pred = cond_out->values;
      if (need_conditional) conditional = cond_out->values;
    }

    if (need_conditional) {
      auto skipped_out = [&] {
        NvtxRange forward_range("moss.dit_forward");
        return impl_->forward(current.values, current.height, current.width,
                              timestep, cond.text, cond.text_len,
                              cfg.slg_layers);
      }();
      if (!skipped_out) return std::unexpected(skipped_out.error());
      ++forwards;
      if (!do_cfg) pred = skipped_out->values;
      const float slg = cfg.slg_scale;
      for (size_t i = 0; i < pred.size(); ++i)
        pred[i] += slg * (conditional[i] - skipped_out->values[i]);
    }

    const float dt = schedule.sigmas[static_cast<size_t>(step) + 1] -
                     schedule.sigmas[static_cast<size_t>(step)];
    for (size_t i = 0; i < current.values.size(); ++i)
      current.values[i] += dt * pred[i];

    if (has_init && !cfg.mask.empty()) {
      // Keep region follows the fixed noised original at t_next; at the
      // terminal t_next = 0 it equals x0 exactly.
      const float t_next = schedule.sigmas[static_cast<size_t>(step) + 1];
      const int64_t spatial = current.height * current.width;
      for (int64_t i = 0; i < static_cast<int64_t>(current.values.size()); ++i) {
        const float orig_t =
            (1.0f - t_next) * x0[static_cast<size_t>(i)] +
            t_next * latent.values[static_cast<size_t>(i)];
        const float m = cfg.mask[static_cast<size_t>(i % spatial)];
        current.values[static_cast<size_t>(i)] =
            m * current.values[static_cast<size_t>(i)] + (1.0f - m) * orig_t;
      }
    }

    if (trace != nullptr) trace->push_back(current);
    if (progress && !progress(image_index, step + 1, steps))
      return std::unexpected("cancelled");
  }

  if (stats != nullptr) {
    stats->forwards = forwards;
    stats->seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count();
  }
  return current;
}

std::expected<std::vector<MossLatent>, std::string> MossPipeline::sample_batch(
    std::span<const MossLatent> latents, std::span<const MossConditioning> conds,
    const MossPipelineConfig& cfg,
    std::vector<std::vector<MossLatent>>* trace,
    MossSampleStats* stats, const MossProgress& progress) const {
  if (latents.size() != conds.size())
    return std::unexpected("sample_batch: latents and conditionings differ in count");
  std::vector<MossLatent> out;
  out.reserve(latents.size());
  double seconds = 0.0;
  int64_t forwards = 0;
  for (size_t i = 0; i < latents.size(); ++i) {
    MossSampleStats one;
    auto got = sample(latents[i], conds[i], cfg,
                      trace != nullptr ? &(*trace)[i] : nullptr, &one, progress,
                      static_cast<int64_t>(i));
    if (!got) return std::unexpected(got.error());
    out.push_back(std::move(*got));
    seconds += one.seconds;
    forwards += one.forwards;
  }
  if (stats != nullptr) {
    stats->forwards = forwards;
    stats->seconds = seconds;
  }
  return out;
}

std::expected<MossLatent, std::string> MossPipeline::encode_image(
    const MossImage& image) const {
  const VaeConfig& vae_cfg = impl_->vae->config();
  const VaeBatchNorm& bn = impl_->vae->batch_norm();
  if (image.channels != vae_cfg.out_channels || image.height <= 0 ||
      image.width <= 0 || image.height % 16 != 0 || image.width % 16 != 0)
    return std::unexpected(
        "encode_image: expected 3-channel image with dimensions multiple of 16");
  if (static_cast<int64_t>(image.values.size()) !=
      image.channels * image.height * image.width)
    return std::unexpected("encode_image: image buffer size mismatch");
  const int64_t L = vae_cfg.latent_channels;
  const int64_t channels = L * 4;
  if (static_cast<int64_t>(bn.running_mean.size()) != channels ||
      static_cast<int64_t>(bn.running_var.size()) != channels)
    return std::unexpected("encode_image: VAE BatchNorm statistics unavailable");

  const int64_t h = image.height / 16, w = image.width / 16;
#if defined(SONICBOOM_USE_CUDA)
  if (impl_->dit_cuda) impl_->dit_cuda->release_workspace();
#endif
  uint64_t free_now = 0;
  const bool have_free = planner::device::free_bytes(&free_now);
  const uint64_t latent_pixels = uint64_t(h) * uint64_t(w);
  const uint64_t vae_workspace_bytes =
      (uint64_t{1} << 29) + uint64_t{3} * (uint64_t{1} << 19) * latent_pixels;
  const planner::StageAcquirePlan plan = impl_->stages.plan_acquire(
      planner::StageId::Vae, vae_workspace_bytes, have_free ? free_now : 0,
      planner::kMemorySafetyMargin);
  std::printf("[moss.stage] acquire=moss.vae_encode workspace_bytes=%llu "
              "free_bytes=%llu margin_bytes=%llu evict=%zu "
              "reclaimed_bytes=%llu fits=%s\n",
              static_cast<unsigned long long>(plan.need_bytes),
              static_cast<unsigned long long>(plan.free_bytes),
              static_cast<unsigned long long>(plan.margin_bytes),
              plan.evict.size(),
              static_cast<unsigned long long>(plan.reclaimed_bytes),
              plan.fits ? "yes" : "no");
  for (planner::StageId id : plan.evict) {
    const char* stage_name = impl_->stages.name(id);
    const auto t0 = std::chrono::steady_clock::now();
    const bool hooked = impl_->stages.release(id);
    const double ms = Impl::ms_since(t0);
    std::printf("[moss.stage] %s release_ms=%.3f state=released "
                "device_resident_bytes=0 hooked=%s\n",
                stage_name, ms, hooked ? "yes" : "no");
  }
  NvtxRange vae_range("moss.vae_encode");
  const auto encode_t0 = std::chrono::steady_clock::now();
  auto encoded = impl_->vae->encode(image.values, image.height, image.width);
  const double encode_ms = Impl::ms_since(encode_t0);
  const bool workspace_released =
      impl_->stages.release_workspace(planner::StageId::Vae);
  const uint64_t vae_bytes = static_cast<uint64_t>(impl_->vae->weight_bytes());
  impl_->stages.mark_resident(planner::StageId::Vae, vae_bytes);
  std::printf("[moss.stage] moss.vae encode_ms=%.3f "
              "state=resident device_resident_bytes=%llu workspace_released=%s\n",
              encode_ms, static_cast<unsigned long long>(vae_bytes),
              workspace_released ? "yes" : "no");
  if (!encoded) return std::unexpected(encoded.error());

  const int64_t H2 = 2 * h, W2 = 2 * w;
  if (static_cast<int64_t>(encoded->size()) != L * H2 * W2)
    return std::unexpected("encode_image: VAE encoder shape mismatch");
  MossLatent out;
  out.channels = channels;
  out.height = h;
  out.width = w;
  out.values.resize(static_cast<size_t>(channels * h * w));
  const double eps = bn.eps;
  for (int64_t c = 0; c < L; ++c) {
    for (int64_t a = 0; a < 2; ++a) {
      for (int64_t b = 0; b < 2; ++b) {
        const int64_t dst_ch = c * 4 + a * 2 + b;
        const float scale = static_cast<float>(
            std::sqrt(static_cast<double>(
                          bn.running_var[static_cast<size_t>(dst_ch)]) +
                      eps));
        const float shift = bn.running_mean[static_cast<size_t>(dst_ch)];
        const float* src = encoded->data() + c * H2 * W2;
        for (int64_t y = 0; y < h; ++y)
          for (int64_t x = 0; x < w; ++x)
            out.values[static_cast<size_t>(
                (dst_ch * h + y) * w + x)] =
                (src[(2 * y + a) * W2 + 2 * x + b] - shift) / scale;
      }
    }
  }
  return out;
}

std::expected<MossImage, std::string> MossPipeline::decode(
    const MossLatent& latent) const {
  const VaeConfig& vae_cfg = impl_->vae->config();
  const VaeBatchNorm& bn = impl_->vae->batch_norm();
  const int64_t L = latent.channels;
  if (L != vae_cfg.latent_channels * 4 || latent.height <= 0 ||
      latent.width <= 0)
    return std::unexpected("decode: latent shape does not match the VAE");
  if (static_cast<int64_t>(bn.running_mean.size()) != L ||
      static_cast<int64_t>(bn.running_var.size()) != L)
    return std::unexpected("decode: VAE BatchNorm statistics unavailable");
  if (static_cast<int64_t>(latent.values.size()) != latent.count())
    return std::unexpected("decode: latent buffer size mismatch");

  const int64_t h = latent.height, w = latent.width;
  const int64_t in_c = L / 4;
  std::vector<float> unshuffled(
      static_cast<size_t>(in_c * 2 * h * 2 * w));
  const double eps = bn.eps;
  for (int64_t c = 0; c < in_c; ++c) {
    for (int64_t a = 0; a < 2; ++a) {
      for (int64_t b = 0; b < 2; ++b) {
        const int64_t src_ch = c * 4 + a * 2 + b;
        const float scale = static_cast<float>(
            std::sqrt(static_cast<double>(bn.running_var[static_cast<size_t>(src_ch)]) + eps));
        const float shift = bn.running_mean[static_cast<size_t>(src_ch)];
        const float* src = latent.values.data() + src_ch * h * w;
        for (int64_t y = 0; y < h; ++y) {
          for (int64_t x = 0; x < w; ++x) {
            const int64_t dst = ((c * 2 * h + 2 * y + a) * 2 * w) + 2 * x + b;
            unshuffled[static_cast<size_t>(dst)] =
                src[y * w + x] * scale + shift;
          }
        }
      }
    }
  }

  // Stage lifecycle (memory_budget.h): the VAE's decode workspace is ATen
  // temporaries + cuDNN workspace + caching-allocator fragmentation, measured
  // at ~2 GiB for 512x512 and ~6.5 GiB for 1024x1024 (it scales with the
  // output area, which is 64x the latent area). The planner decides from real
  // device memory whether resident stages must be released; the DiT's host
  // quantized mirror stays, so the next sample reloads it without
  // re-quantizing. The decision is budget-driven, not hardcoded.
  const uint64_t latent_pixels = uint64_t(h) * uint64_t(w);
  const uint64_t vae_workspace_bytes =
      (uint64_t{1} << 29) + uint64_t{3} * (uint64_t{1} << 19) * latent_pixels;
  // The CLO activation arena (~2.2 GiB at 1024) is the DiT's decode-time
  // transient, not a resident weight. Release it before measuring free device
  // memory so a quantized DiT (Q4_K/Q4_0, ~2.8 GiB) stays resident beside the
  // 512x512 VAE workspace (~2 GiB + 1 GiB margin = 3 GiB); the next forward
  // re-allocates the arena. A Q8_0 DiT (~5.0 GiB) does not fit beside it, and
  // at 1024x1024 no DiT fits beside the ~6.5 GiB workspace, so the planner
  // evicts it there.
#if defined(SONICBOOM_USE_CUDA)
  if (impl_->dit_cuda) impl_->dit_cuda->release_workspace();
#endif
  uint64_t free_now = 0;
  const bool have_free = planner::device::free_bytes(&free_now);
  const planner::StageAcquirePlan plan = impl_->stages.plan_acquire(
      planner::StageId::Vae, vae_workspace_bytes, have_free ? free_now : 0,
      planner::kMemorySafetyMargin);
  std::printf("[moss.stage] acquire=moss.vae workspace_bytes=%llu "
              "free_bytes=%llu margin_bytes=%llu evict=%zu "
              "reclaimed_bytes=%llu fits=%s\n",
              static_cast<unsigned long long>(plan.need_bytes),
              static_cast<unsigned long long>(plan.free_bytes),
              static_cast<unsigned long long>(plan.margin_bytes),
              plan.evict.size(),
              static_cast<unsigned long long>(plan.reclaimed_bytes),
              plan.fits ? "yes" : "no");
  for (planner::StageId id : plan.evict) {
    const char* stage_name = impl_->stages.name(id);
    const auto t0 = std::chrono::steady_clock::now();
    const bool hooked = impl_->stages.release(id);
    const double ms = Impl::ms_since(t0);
    std::printf("[moss.stage] %s release_ms=%.3f state=released "
                "device_resident_bytes=0 hooked=%s\n",
                stage_name, ms, hooked ? "yes" : "no");
  }
  NvtxRange vae_range("moss.vae");
  const auto decode_t0 = std::chrono::steady_clock::now();
  auto decoded = impl_->vae->decode(unshuffled, 2 * h, 2 * w);
  const double decode_ms = Impl::ms_since(decode_t0);
  uint64_t free_after_decode = 0;
  (void)planner::device::free_bytes(&free_after_decode);
  // The VAE runs through ATen kernels, whose caching allocator keeps ~2 GiB of
  // decode temporaries as free cached blocks. Hand them back to the driver so
  // the DiT's next upload (raw cudaMalloc, ~5.4 GiB) fits beside them; without
  // this a second generation on the same pipeline runs out of memory.
  const auto release_t0 = std::chrono::steady_clock::now();
  const bool workspace_released =
      impl_->stages.release_workspace(planner::StageId::Vae);
  const double release_ms = Impl::ms_since(release_t0);
  uint64_t free_after_release = 0;
  (void)planner::device::free_bytes(&free_after_release);
  const uint64_t vae_bytes =
      static_cast<uint64_t>(impl_->vae->weight_bytes());
  impl_->stages.mark_resident(planner::StageId::Vae, vae_bytes);
  std::printf("[moss.stage] moss.vae decode_ms=%.3f release_ms=%.3f "
              "state=resident device_resident_bytes=%llu workspace_released=%s "
              "free_after_decode=%llu free_after_release=%llu\n",
              decode_ms, release_ms,
              static_cast<unsigned long long>(vae_bytes),
              workspace_released ? "yes" : "no",
              static_cast<unsigned long long>(free_after_decode),
              static_cast<unsigned long long>(free_after_release));
  if (!decoded) return std::unexpected(decoded.error());

  MossImage image;
  image.channels = vae_cfg.out_channels;
  image.height = 16 * h;
  image.width = 16 * w;
  image.values = std::move(*decoded);
  for (float& v : image.values) v = std::min(1.0f, std::max(-1.0f, v));
  return image;
}

std::expected<MossLatent, std::string> MossPipeline::refine(
    const MossLatent& latent) const {
  // No refiner exists in this checkpoint; the stage is an identity so the
  // pipeline shape is complete and the latent handle round-trips.
  if (latent.channels <= 0 || latent.height <= 0 || latent.width <= 0 ||
      static_cast<int64_t>(latent.values.size()) != latent.count())
    return std::unexpected("refine: malformed latent");
  return latent;
}

}  // namespace sonicboom::moss
