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

// Wan2.2-TI2V-5B pipeline executor: WanTI2V.generate (T2V / I2V) and the
// FlowUniPCMultistepScheduler transcribed operation for operation. The
// scheduler reproduces the reference's double-precision schedule grid and
// float32 latent math; the denoising loop runs the two CFG passes per step,
// the I2V first-frame re-injection after every step, and stages the three
// components through planner::StageLifecycle.

#include <sonicboom/model/wan_pipeline.h>

#include <cstdlib>

#if defined(SONICBOOM_USE_CUDA)
#include <nvtx3/nvToolsExt.h>  // header-only NVTX (no libnvtx link)

#include <sonicboom/model/wan_dit_cuda.h>
#endif

#include "../planner/device_pool.h"
#include "../planner/memory_budget.h"
#include "../safetensors/json.h"
#include <sonicboom/gguf/reader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <utility>

namespace sonicboom::wan {

namespace {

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

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

// splitmix64 + Box-Muller: deterministic seeded noise (independent of the
// torch generator; parity runs pass explicit latents).
std::vector<float> seeded_noise(int64_t n, uint64_t seed) {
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

// Reference schedule grid: the constructor builds the training grid
// (alphas linspace(1, 1/N, N) reversed, 1 - alphas cast f32, shift=1), so
// sigma_max is float32(1 - 1/N) and sigma_min is 0. set_timesteps then lays
// out linspace(sigma_max, 0, steps+1)[:-1] in double, applies the shift in
// double, truncates sigma*N to int64 for the timestep, and casts the sigmas
// (plus the terminal 0) to f32.
WanFlowSchedule build_schedule(int64_t steps, float shift,
                               int64_t num_train_timesteps) {
  WanFlowSchedule out;
  if (steps < 1 || num_train_timesteps < 2 || !std::isfinite(shift))
    return out;
  const float sigma_max_f =
      static_cast<float>(1.0 - 1.0 / static_cast<double>(num_train_timesteps));
  const double sigma_max = static_cast<double>(sigma_max_f);
  const double sigma_min = 0.0;
  const double sh = static_cast<double>(shift);
  const double step = (sigma_min - sigma_max) / static_cast<double>(steps);
  out.sigmas.resize(static_cast<size_t>(steps) + 1);
  out.timesteps.resize(static_cast<size_t>(steps));
  for (int64_t i = 0; i < steps; ++i) {
    const double s = sigma_max + step * static_cast<double>(i);
    const double shifted = sh * s / (1.0 + (sh - 1.0) * s);
    out.sigmas[static_cast<size_t>(i)] = static_cast<float>(shifted);
    out.timesteps[static_cast<size_t>(i)] = static_cast<float>(
        static_cast<int64_t>(shifted * static_cast<double>(num_train_timesteps)));
  }
  out.sigmas[static_cast<size_t>(steps)] = 0.0f;
  return out;
}

// Partial FlowMatch grid for video latent refine: t starts at sigma_start and
// descends linearly to 0, with no shift, so strength is the normalized flow
// time directly. timesteps truncate sigma*N to int64 and store f32.
WanFlowSchedule build_refine_schedule(int64_t steps, float sigma_start,
                                      int64_t num_train_timesteps) {
  WanFlowSchedule out;
  if (steps < 1 || num_train_timesteps < 2 || !std::isfinite(sigma_start) ||
      sigma_start <= 0.0f || sigma_start > 1.0f)
    return out;
  const double s0 = static_cast<double>(sigma_start);
  const double step = (0.0 - s0) / static_cast<double>(steps);
  out.sigmas.resize(static_cast<size_t>(steps) + 1);
  out.timesteps.resize(static_cast<size_t>(steps));
  for (int64_t i = 0; i < steps; ++i) {
    const double s = s0 + step * static_cast<double>(i);
    out.sigmas[static_cast<size_t>(i)] = static_cast<float>(s);
    out.timesteps[static_cast<size_t>(i)] = static_cast<float>(
        static_cast<int64_t>(s * static_cast<double>(num_train_timesteps)));
  }
  out.sigmas[static_cast<size_t>(steps)] = 0.0f;
  return out;
}

double lambda_of(double sigma) {
  return std::log(1.0 - sigma) - std::log(sigma);
}

// Lanczos-3 kernel as defined by Pillow: sinc(x) * sinc(x/3), support 3.
double sinc_pi(double x) {
  if (x == 0.0) return 1.0;
  const double p = x * 3.14159265358979323846;
  return std::sin(p) / p;
}
double lanczos3(double x) {
  if (x < 0.0) x = -x;
  if (x >= 3.0) return 0.0;
  return sinc_pi(x) * sinc_pi(x / 3.0);
}

// Pillow Resample.c precompute_coeffs for a Lanczos-3 1-D resample. Produces
// `k[xx * taps + t]` over the input range `bounds[xx] * taps + t`.
void precompute_lanczos_coeffs(int64_t in_size, int64_t out_size,
                               std::vector<int64_t>& bounds,
                               std::vector<double>& coeffs) {
  const double scale = static_cast<double>(in_size) /
                       static_cast<double>(out_size);
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = 3.0 * filterscale;
  const int64_t taps = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
  bounds.assign(static_cast<size_t>(out_size) * 2, 0);
  coeffs.assign(static_cast<size_t>(out_size) * static_cast<size_t>(taps), 0.0);
  std::vector<double> tmp(static_cast<size_t>(taps));
  for (int64_t xx = 0; xx < out_size; ++xx) {
    const double center = (static_cast<double>(xx) + 0.5) * scale;
    int64_t xmin = static_cast<int64_t>(std::floor(center - support + 0.5));
    if (xmin < 0) xmin = 0;
    int64_t xmax = static_cast<int64_t>(std::ceil(center + support + 0.5));
    if (xmax > in_size) xmax = in_size;
    const int64_t count = xmax - xmin;
    double ww = 0.0;
    for (int64_t x = 0; x < count; ++x) {
      const double w = lanczos3(
          (static_cast<double>(x + xmin) - center + 0.5) / filterscale);
      tmp[static_cast<size_t>(x)] = w;
      ww += w;
    }
    bounds[static_cast<size_t>(xx) * 2] = xmin;
    bounds[static_cast<size_t>(xx) * 2 + 1] = count;
    if (ww != 0.0) {
      for (int64_t x = 0; x < count; ++x)
        coeffs[static_cast<size_t>(xx) * static_cast<size_t>(taps) +
               static_cast<size_t>(x)] = tmp[static_cast<size_t>(x)] / ww;
    }
  }
}

// Separable Lanczos-3 resize of a planar [channels, h, w] buffer.
std::vector<float> resize_lanczos3(const std::vector<float>& src,
                                   int64_t channels, int64_t h, int64_t w,
                                   int64_t out_h, int64_t out_w) {
  std::vector<int64_t> hbounds, wbounds;
  std::vector<double> hcoeffs, wcoeffs;
  precompute_lanczos_coeffs(w, out_w, wbounds, wcoeffs);
  precompute_lanczos_coeffs(h, out_h, hbounds, hcoeffs);
  const int64_t wtaps = out_w > 0
                            ? static_cast<int64_t>(wcoeffs.size()) / out_w
                            : 0;
  const int64_t htaps = out_h > 0
                            ? static_cast<int64_t>(hcoeffs.size()) / out_h
                            : 0;
  // Horizontal pass: [channels, h, out_w].
  std::vector<float> tmp(static_cast<size_t>(channels * h * out_w));
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t y = 0; y < h; ++y) {
      const float* src_row = &src[static_cast<size_t>((c * h + y) * w)];
      float* dst_row = &tmp[static_cast<size_t>((c * h + y) * out_w)];
      for (int64_t xx = 0; xx < out_w; ++xx) {
        const int64_t xmin = wbounds[static_cast<size_t>(xx) * 2];
        const int64_t count = wbounds[static_cast<size_t>(xx) * 2 + 1];
        const double* k = &wcoeffs[static_cast<size_t>(xx) *
                                   static_cast<size_t>(wtaps)];
        double acc = 0.0;
        for (int64_t t = 0; t < count; ++t)
          acc += k[static_cast<size_t>(t)] *
                 static_cast<double>(src_row[xmin + t]);
        dst_row[xx] = static_cast<float>(std::clamp(acc, -1.0, 1.0));
      }
    }
  }
  // Vertical pass: [channels, out_h, out_w].
  std::vector<float> dst(static_cast<size_t>(channels * out_h * out_w));
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t yy = 0; yy < out_h; ++yy) {
      const int64_t ymin = hbounds[static_cast<size_t>(yy) * 2];
      const int64_t count = hbounds[static_cast<size_t>(yy) * 2 + 1];
      const double* k = &hcoeffs[static_cast<size_t>(yy) *
                                 static_cast<size_t>(htaps)];
      float* dst_row = &dst[static_cast<size_t>((c * out_h + yy) * out_w)];
      for (int64_t xx = 0; xx < out_w; ++xx) {
        double acc = 0.0;
        for (int64_t t = 0; t < count; ++t) {
          const float v =
              tmp[static_cast<size_t>((c * h + ymin + t) * out_w + xx)];
          acc += k[static_cast<size_t>(t)] * static_cast<double>(v);
        }
        dst_row[xx] = static_cast<float>(std::clamp(acc, -1.0, 1.0));
      }
    }
  }
  return dst;
}

int64_t py_round(double v) {
  // Python 3 round(): round half to even.
  return static_cast<int64_t>(std::nearbyint(v));
}

}  // namespace

WanFlowSchedule wan_flow_schedule(int64_t steps, float shift,
                                  int64_t num_train_timesteps) {
  return build_schedule(steps, shift, num_train_timesteps);
}

WanFlowSchedule wan_flow_refine_schedule(int64_t steps, float sigma_start,
                                         int64_t num_train_timesteps) {
  return build_refine_schedule(steps, sigma_start, num_train_timesteps);
}

std::vector<float> wan_flow_noise(std::span<const float> clean, float sigma,
                                  uint64_t seed) {
  const int64_t n = static_cast<int64_t>(clean.size());
  std::vector<float> noise = seeded_noise(n, seed);
  std::vector<float> out(clean.size());
  const float keep = 1.0f - sigma;
  for (size_t i = 0; i < clean.size(); ++i)
    out[i] = keep * clean[i] + sigma * noise[i];
  return out;
}

bool wan_refine_skips_high_noise(const WanFlowSchedule& schedule,
                                 float threshold) {
  if (schedule.sigmas.size() < 2 || !std::isfinite(threshold))
    return false;
  const size_t steps = schedule.sigmas.size() - 1;
  for (size_t i = 0; i < steps; ++i) {
    if (!std::isfinite(schedule.sigmas[i]) ||
        schedule.sigmas[i] >= threshold)
      return false;
  }
  return true;
}

std::expected<WanLatent, std::string> wan_upsample_latent(
    const WanLatent& input, int64_t out_height, int64_t out_width) {
  if (input.channels < 1 || input.frames < 1 || input.height < 1 ||
      input.width < 1 ||
      static_cast<int64_t>(input.values.size()) != input.count())
    return std::unexpected("wan upsample: invalid latent geometry");
  if (out_height < 1 || out_width < 1)
    return std::unexpected("wan upsample: output size must be positive");
  WanLatent out;
  out.channels = input.channels;
  out.frames = input.frames;
  out.height = out_height;
  out.width = out_width;
  const size_t out_plane =
      static_cast<size_t>(out_height) * static_cast<size_t>(out_width);
  out.values.resize(static_cast<size_t>(out.channels) *
                    static_cast<size_t>(out.frames) * out_plane);
  if (input.height == out_height && input.width == out_width) {
    out.values = input.values;
    return out;
  }
  const double sy = static_cast<double>(input.height) /
                    static_cast<double>(out_height);
  const double sx = static_cast<double>(input.width) /
                    static_cast<double>(out_width);
  auto clamp_row = [&](int64_t y) {
    return std::clamp<int64_t>(y, 0, input.height - 1);
  };
  auto clamp_col = [&](int64_t x) {
    return std::clamp<int64_t>(x, 0, input.width - 1);
  };
  const size_t in_plane =
      static_cast<size_t>(input.height) * static_cast<size_t>(input.width);
  for (int64_t c = 0; c < input.channels; ++c) {
    for (int64_t f = 0; f < input.frames; ++f) {
      const float* src = input.values.data() +
                         static_cast<size_t>(c * input.frames + f) * in_plane;
      float* dst = out.values.data() +
                   static_cast<size_t>(c * out.frames + f) * out_plane;
      for (int64_t oy = 0; oy < out_height; ++oy) {
        const double cy = (static_cast<double>(oy) + 0.5) * sy - 0.5;
        const int64_t y0 = static_cast<int64_t>(std::floor(cy));
        const double fy = cy - static_cast<double>(y0);
        const int64_t ya = clamp_row(y0);
        const int64_t yb = clamp_row(y0 + 1);
        for (int64_t ox = 0; ox < out_width; ++ox) {
          const double cx = (static_cast<double>(ox) + 0.5) * sx - 0.5;
          const int64_t x0 = static_cast<int64_t>(std::floor(cx));
          const double fx = cx - static_cast<double>(x0);
          const int64_t xa = clamp_col(x0);
          const int64_t xb = clamp_col(x0 + 1);
          const double v00 =
              static_cast<double>(src[static_cast<size_t>(ya) *
                                          static_cast<size_t>(input.width) +
                                      static_cast<size_t>(xa)]);
          const double v01 =
              static_cast<double>(src[static_cast<size_t>(ya) *
                                          static_cast<size_t>(input.width) +
                                      static_cast<size_t>(xb)]);
          const double v10 =
              static_cast<double>(src[static_cast<size_t>(yb) *
                                          static_cast<size_t>(input.width) +
                                      static_cast<size_t>(xa)]);
          const double v11 =
              static_cast<double>(src[static_cast<size_t>(yb) *
                                          static_cast<size_t>(input.width) +
                                      static_cast<size_t>(xb)]);
          const double top = v00 + (v01 - v00) * fx;
          const double bottom = v10 + (v11 - v10) * fx;
          dst[static_cast<size_t>(oy) * static_cast<size_t>(out_width) +
              static_cast<size_t>(ox)] =
              static_cast<float>(top + (bottom - top) * fy);
        }
      }
    }
  }
  return out;
}

const char* wan_default_negative_prompt() noexcept {
  return "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，"
         "静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
         "多余的手指，画得不好的手部，画得异常，画得不好的脸部，畸形的，毁容的，"
         "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
         "背景人很多，倒着走";
}

std::pair<int64_t, int64_t> wan_best_output_size(int64_t width, int64_t height,
                                                 int64_t dw, int64_t dh,
                                                 int64_t expected_area) {
  if (width <= 0 || height <= 0 || dw <= 0 || dh <= 0 || expected_area <= 0)
    return {0, 0};
  const double ratio = static_cast<double>(width) / static_cast<double>(height);
  const double area = static_cast<double>(expected_area);
  const double ow = std::sqrt(area * ratio);
  const double oh = area / ow;
  const auto floor_to = [](double v, int64_t step) {
    return static_cast<int64_t>(std::floor(v / static_cast<double>(step))) *
           step;
  };
  const int64_t ow1 = floor_to(ow, dw);
  const int64_t oh1 = floor_to(area / static_cast<double>(ow1), dh);
  const double ratio1 = static_cast<double>(ow1) / static_cast<double>(oh1);
  const int64_t oh2 = floor_to(oh, dh);
  const int64_t ow2 = floor_to(area / static_cast<double>(oh2), dw);
  const double ratio2 = static_cast<double>(ow2) / static_cast<double>(oh2);
  const double err1 = std::max(ratio / ratio1, ratio1 / ratio);
  const double err2 = std::max(ratio / ratio2, ratio2 / ratio);
  if (err1 < err2) return {ow1, oh1};
  return {ow2, oh2};
}

std::expected<WanImage, std::string> wan_prepare_i2v_image(
    const WanImage& image, int64_t ow, int64_t oh) {
  if (image.channels != 3)
    return std::unexpected("wan image: expected 3 channels");
  if (image.height <= 0 || image.width <= 0 ||
      static_cast<int64_t>(image.values.size()) !=
          image.channels * image.height * image.width)
    return std::unexpected("wan image: invalid geometry");
  if (ow <= 0 || oh <= 0)
    return std::unexpected("wan image: invalid output geometry");
  const double iw = static_cast<double>(image.width);
  const double ih = static_cast<double>(image.height);
  const double scale =
      std::max(static_cast<double>(ow) / iw, static_cast<double>(oh) / ih);
  const int64_t rw = py_round(iw * scale);
  const int64_t rh = py_round(ih * scale);
  if (rw < ow || rh < oh)
    return std::unexpected("wan image: resized frame smaller than crop");
  std::vector<float> resized;
  if (rw == image.width && rh == image.height)
    resized = image.values;
  else
    resized =
        resize_lanczos3(image.values, 3, image.height, image.width, rh, rw);
  const int64_t x1 = (rw - ow) / 2;
  const int64_t y1 = (rh - oh) / 2;
  WanImage out;
  out.channels = 3;
  out.height = oh;
  out.width = ow;
  out.values.resize(static_cast<size_t>(3 * oh * ow));
  for (int64_t c = 0; c < 3; ++c) {
    for (int64_t y = 0; y < oh; ++y) {
      const float* src_row =
          &resized[static_cast<size_t>((c * rh + (y + y1)) * rw + x1)];
      float* dst_row = &out.values[static_cast<size_t>((c * oh + y) * ow)];
      std::copy(src_row, src_row + ow, dst_row);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// FlowUniPC

void FlowUniPC::set_timesteps(int64_t steps, float shift,
                              int64_t num_train_timesteps) {
  WanFlowSchedule s = build_schedule(steps, shift, num_train_timesteps);
  sigmas_ = std::move(s.sigmas);
  timesteps_ = std::move(s.timesteps);
  steps_ = static_cast<int64_t>(timesteps_.size());
  step_index_ = 0;
  outputs_[0].clear();
  outputs_[1].clear();
  has_older_ = false;
  lower_order_nums_ = 0;
  this_order_ = 1;
  last_sample_.clear();
  has_last_sample_ = false;
}

void FlowUniPC::set_timesteps_from(int64_t steps, float sigma_start,
                                   int64_t num_train_timesteps) {
  WanFlowSchedule s =
      build_refine_schedule(steps, sigma_start, num_train_timesteps);
  sigmas_ = std::move(s.sigmas);
  timesteps_ = std::move(s.timesteps);
  steps_ = static_cast<int64_t>(timesteps_.size());
  step_index_ = 0;
  outputs_[0].clear();
  outputs_[1].clear();
  has_older_ = false;
  lower_order_nums_ = 0;
  this_order_ = 1;
  last_sample_.clear();
  has_last_sample_ = false;
}

std::vector<float> FlowUniPC::convert(
    const std::vector<float>& sample,
    const std::vector<float>& model_output) const {
  const size_t n = sample.size();
  std::vector<float> out(n);
  if (step_index_ >= steps_) return out;
  const float sigma = sigmas_[static_cast<size_t>(step_index_)];
  for (size_t i = 0; i < n; ++i)
    out[i] = sample[i] - sigma * model_output[i];
  return out;
}

std::vector<float> FlowUniPC::uni_p(const std::vector<float>& sample,
                                    int64_t order) {
  const int64_t idx = step_index_;
  const size_t n = sample.size();
  std::vector<float> out(n);
  const double sigma_s0 = sigmas_[static_cast<size_t>(idx)];
  const double sigma_t = sigmas_[static_cast<size_t>(idx + 1)];
  const double alpha_t = 1.0 - sigma_t;
  const double lambda_s0 = lambda_of(sigma_s0);
  const double lambda_t =
      sigma_t == 0.0 ? std::numeric_limits<double>::infinity()
                     : lambda_of(sigma_t);
  const double h = lambda_t - lambda_s0;
  const double hh = -h;
  const double h_phi_1 = std::expm1(hh);
  const double B_h = std::expm1(hh);  // bh2
  const std::vector<float>& m0 = outputs_[1];

  if (order >= 2) {
    const int64_t si = idx - 1;
    const double rk =
        (lambda_of(sigmas_[static_cast<size_t>(si)]) - lambda_s0) / h;
    const std::vector<float>& m_prev = outputs_[0];
    const double c_x = sigma_t / sigma_s0;
    const double c_m0 = -alpha_t * h_phi_1;
    const double c_pred = -alpha_t * B_h * 0.5;
    for (size_t i = 0; i < n; ++i) {
      const float d1 = static_cast<float>((m_prev[i] - m0[i]) / rk);
      out[i] = static_cast<float>(c_x * static_cast<double>(sample[i]) +
                                  c_m0 * static_cast<double>(m0[i]) +
                                  c_pred * static_cast<double>(d1));
    }
  } else {
    const double c_x = sigma_t / sigma_s0;
    const double c_m0 = -alpha_t * h_phi_1;
    for (size_t i = 0; i < n; ++i)
      out[i] = static_cast<float>(c_x * static_cast<double>(sample[i]) +
                                  c_m0 * static_cast<double>(m0[i]));
  }
  return out;
}

std::vector<float> FlowUniPC::uni_c(const std::vector<float>& this_output,
                                    const std::vector<float>& last_sample,
                                    const std::vector<float>& this_sample,
                                    int64_t order) const {
  const int64_t idx = step_index_;
  const size_t n = this_sample.size();
  std::vector<float> out(n);
  const double sigma_t = sigmas_[static_cast<size_t>(idx)];
  const double sigma_s0 = sigmas_[static_cast<size_t>(idx - 1)];
  const double alpha_t = 1.0 - sigma_t;
  const double lambda_s0 = lambda_of(sigma_s0);
  const double lambda_t = lambda_of(sigma_t);
  const double h = lambda_t - lambda_s0;
  const double hh = -h;
  const double h_phi_1 = std::expm1(hh);
  const double B_h = std::expm1(hh);
  const std::vector<float>& m0 = outputs_[1];
  const double c_x = sigma_t / sigma_s0;
  const double c_m0 = -alpha_t * h_phi_1;
  const double c_corr = -alpha_t * B_h;

  if (order == 1) {
    // rhos_c = [0.5]: corr = 0.5 * (model_t - m0).
    for (size_t i = 0; i < n; ++i) {
      const double d1_t =
          static_cast<double>(this_output[i]) - static_cast<double>(m0[i]);
      out[i] = static_cast<float>(
          c_x * static_cast<double>(last_sample[i]) +
          c_m0 * static_cast<double>(m0[i]) + c_corr * 0.5 * d1_t);
    }
  } else {
    const int64_t si = idx - 2;
    const double rk =
        (lambda_of(sigmas_[static_cast<size_t>(si)]) - lambda_s0) / h;
    double h_phi_k = h_phi_1 / hh - 1.0;
    double factorial_i = 1.0;
    const double b0 = h_phi_k * factorial_i / B_h;
    factorial_i *= 2.0;
    h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
    const double b1 = h_phi_k * factorial_i / B_h;
    // Solve [[1, 1], [rk, 1]] * [x0, x1] = [b0, b1].
    const double rho_d1 = (b0 - b1) / (1.0 - rk);
    const double rho_last = b0 - rho_d1;
    const std::vector<float>& m_prev = outputs_[0];
    for (size_t i = 0; i < n; ++i) {
      const double d1_t =
          static_cast<double>(this_output[i]) - static_cast<double>(m0[i]);
      const float d1 = static_cast<float>((m_prev[i] - m0[i]) / rk);
      const double corr = rho_d1 * static_cast<double>(d1) + rho_last * d1_t;
      out[i] = static_cast<float>(
          c_x * static_cast<double>(last_sample[i]) +
          c_m0 * static_cast<double>(m0[i]) + c_corr * corr);
    }
  }
  return out;
}

std::vector<float> FlowUniPC::step(const std::vector<float>& model_output,
                                   const std::vector<float>& sample) {
  if (steps_ < 1 || step_index_ >= steps_)
    return std::vector<float>(sample.size(), 0.0f);
  const int64_t idx = step_index_;
  std::vector<float> m_conv = convert(sample, model_output);
  std::vector<float> x = sample;
  if (idx > 0 && has_last_sample_)
    x = uni_c(m_conv, last_sample_, x, this_order_);
  if (!outputs_[1].empty()) {
    outputs_[0] = outputs_[1];
    has_older_ = true;
  }
  outputs_[1] = std::move(m_conv);
  if (!has_older_) outputs_[0].clear();
  const int64_t cap = steps_ - idx;
  const int64_t final_cap = cap < 2 ? cap : 2;
  const int64_t warm = lower_order_nums_ + 1;
  this_order_ = std::min(final_cap, warm);
  if (this_order_ < 1) this_order_ = 1;
  last_sample_ = x;
  has_last_sample_ = true;
  std::vector<float> prev = uni_p(x, this_order_);
  if (lower_order_nums_ < 2) ++lower_order_nums_;
  ++step_index_;
  return prev;
}

// ---------------------------------------------------------------------------
// WanPipeline

namespace {

// CPU-side result of one CFG step. The CUDA path uses its own
// WanCfgForwardResult from wan_dit_cuda.h and converts into this shape so the
// pipeline compiles without CUDA headers.
struct CfgForwardResult {
  std::vector<float> cond;
  std::vector<float> uncond;
  bool batched = false;
};

}  // namespace

namespace {

struct A14BPaths {
  std::filesystem::path high_config;
  std::filesystem::path low_config;
  std::filesystem::path high_gguf;
  std::filesystem::path low_gguf;
  bool i2v = false;
};

bool read_text_file(const std::filesystem::path& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return false;
  *out = ss.str();
  return true;
}

// Reads one A14B expert config.json: _class_name must be WanModel and
// model_type must be t2v or i2v. Fills *model_type and *in_dim when present.
bool read_wanmodel_config(const std::filesystem::path& path,
                          std::string* model_type, int64_t* in_dim) {
  std::string text;
  if (!read_text_file(path, &text)) return false;
  std::string err;
  auto root = safetensors::detail::parse_json(text, &err);
  if (!root) return false;
  const auto* cls = root->find("_class_name");
  const auto* mt = root->find("model_type");
  if (cls == nullptr ||
      cls->type != safetensors::detail::JsonValue::Type::String ||
      cls->string != "WanModel" || mt == nullptr ||
      mt->type != safetensors::detail::JsonValue::Type::String ||
      (mt->string != "t2v" && mt->string != "i2v"))
    return false;
  *model_type = mt->string;
  const auto* idim = root->find("in_dim");
  if (idim != nullptr &&
      idim->type == safetensors::detail::JsonValue::Type::Number &&
      idim->is_integer)
    *in_dim = idim->integer;
  return true;
}

// True when the GGUF patch_embedding.weight declares 5 tensor dimensions with
// an input-channel axis of 36 (Wan2.2-I2V-A14B). GGUF dims are fastest-moving
// first, so a PyTorch [dim, in_dim, pt, ph, pw] weight appears as
// [pw, ph, pt, in_dim, dim].
bool gguf_patch_in_channels_36(const std::filesystem::path& path) {
  auto rd = gguf::Reader::map(path);
  if (!rd) return false;
  const gguf::TensorInfo* ti = rd->tensor("patch_embedding.weight");
  if (ti == nullptr || ti->dims.size() != 5) return false;
  return ti->dims[3] == 36;
}

std::expected<std::optional<A14BPaths>, std::string> detect_a14b(
    const std::filesystem::path& root) {
  const auto high_cfg = root / "high_noise_model" / "config.json";
  const auto low_cfg = root / "low_noise_model" / "config.json";
  std::error_code ec;
  if (!std::filesystem::exists(high_cfg, ec) ||
      !std::filesystem::exists(low_cfg, ec))
    return std::optional<A14BPaths>{};
  std::string high_type, low_type;
  int64_t high_in_dim = 0, low_in_dim = 0;
  if (!read_wanmodel_config(high_cfg, &high_type, &high_in_dim) ||
      !read_wanmodel_config(low_cfg, &low_type, &low_in_dim))
    return std::optional<A14BPaths>{};
  if (high_type != low_type)
    return std::optional<A14BPaths>{};
  auto find_gguf = [&](const char* dir_name, const char* tag)
      -> std::expected<std::filesystem::path, std::string> {
    std::vector<std::filesystem::path> found;
    const auto dir = root / dir_name;
    if (std::filesystem::is_directory(dir, ec)) {
      for (const auto& e :
           std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() == ".gguf") found.push_back(e.path());
      }
    }
    if (found.empty()) {
      for (const auto& e : std::filesystem::recursive_directory_iterator(
               root, std::filesystem::directory_options::skip_permission_denied,
               ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() != ".gguf") continue;
        if (e.path().filename().string().find(tag) != std::string::npos)
          found.push_back(e.path());
      }
    }
    if (found.empty())
      return std::unexpected(
          std::string("Wan2.2-T2V-A14B: no ") + tag +
          " *.gguf found under " + root.string() + "/" + dir_name);
    std::sort(found.begin(), found.end());
    return found.front();
  };
  auto hg = find_gguf("HighNoise", "HighNoise");
  if (!hg) return std::unexpected(hg.error());
  auto lg = find_gguf("LowNoise", "LowNoise");
  if (!lg) return std::unexpected(lg.error());
  A14BPaths paths;
  paths.high_config = high_cfg;
  paths.low_config = low_cfg;
  paths.high_gguf = *hg;
  paths.low_gguf = *lg;
  // I2V-A14B is identified from metadata and the patch_embedding.weight
  // input-channel axis: in_dim 36 means [noisy 16 + mask 4 + cond image 16].
  paths.i2v = high_type == "i2v" || high_in_dim == 36 ||
              low_in_dim == 36 ||
              gguf_patch_in_channels_36(paths.high_gguf);
  return std::optional<A14BPaths>{std::move(paths)};
}

}  // namespace

struct WanPipeline::Impl {
  std::unique_ptr<WanDiffusionTransformer> dit;
#if defined(SONICBOOM_USE_CUDA)
  std::unique_ptr<CudaWanDiffusionTransformer> dit_cuda;
#endif
  std::unique_ptr<WanVae> vae;
  std::unique_ptr<WanTextEncoder> text;
  std::unique_ptr<WanTokenizer> tokenizer;
  WanVaeConfig vae_cfg;
  mutable planner::StageLifecycle stages;
  mutable int64_t vae_peak_seen = 0;
  int64_t vae_measured_latent_pixels = 0;
  bool a14b = false;
  bool a14b_i2v = false;
  bool low_noise_only_mode = false;
  A14BPaths a14b_paths;
  int active_expert = -1;  // 0 = high noise, 1 = low noise
  int a14b_switches = 0;
  std::optional<WanLoraSpec> lora_high;
  std::optional<WanLoraSpec> lora_low;

  const WanDitConfig& dit_config() const noexcept {
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) return dit_cuda->config();
#endif
    return dit->config();
  }

  bool cuda_dit() const noexcept {
#if defined(SONICBOOM_USE_CUDA)
    return dit_cuda != nullptr;
#else
    return false;
#endif
  }

  float a14b_threshold() const {
    const char* env = std::getenv("SONICBOOM_WAN_A14B_SWITCH");
    if (env == nullptr || *env == '\0') return 0.875f;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (end != env && *end == '\0' && std::isfinite(v) && v > 0.0 &&
        v < 1.0)
      return static_cast<float>(v);
    std::fprintf(stderr,
                 "sonicboom: SONICBOOM_WAN_A14B_SWITCH=%s invalid; using "
                 "0.875\n",
                 env);
    return 0.875f;
  }

  int64_t spatial_scale() const noexcept {
    if (vae) return vae->spatial_scale();
    return 8 * (vae_cfg.patch == 1 ? 1 : 2);
  }

  static uint64_t vae_workspace_estimate(int64_t h_lat, int64_t w_lat,
                                         int64_t scale, int64_t peak_seen) {
    const uint64_t s = static_cast<uint64_t>(scale);
    const uint64_t hout = static_cast<uint64_t>(h_lat) * s;
    const uint64_t wout = static_cast<uint64_t>(w_lat) * s;
    // Calibrated on the real 3D VAE: ~880 MiB base working set plus ~800 B per
    // output pixel; grows to the measured peak + 64 MiB headroom once observed.
    uint64_t est =
        (uint64_t{880} << 20) + hout * wout * uint64_t{800};
    if (peak_seen > 0) {
      const uint64_t measured = static_cast<uint64_t>(peak_seen) + (uint64_t{64} << 20);
      if (measured > est) est = measured;
    }
    return est;
  }

  static uint64_t dit_workspace_estimate(int64_t tokens,
                                         const WanDitConfig& c) {
    // CLO arena measured at 2,194,844,928 B for tokens=12090 (480p, f=31):
    // ~181,585 B/token with ffn_dim=14336/dim=3072. Scale by the same ratio.
    const uint64_t per_token =
        static_cast<uint64_t>(c.ffn_dim) * 4ull * 2ull +
        static_cast<uint64_t>(c.dim) * 4ull * 6ull;
    return static_cast<uint64_t>(tokens) * per_token;
  }

  void initialize_stages() {
    stages.declare(planner::StageId::Text, "wan.text");
    stages.declare(planner::StageId::Dit, "wan.dit");
    stages.declare(planner::StageId::Vae, "wan.vae");
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      stages.set_release(planner::StageId::Dit,
                         [this] { dit_cuda->release_device(); });
      stages.set_workspace_release(planner::StageId::Dit,
                                   [this] { dit_cuda->release_workspace(); });
    }
#endif
    if (vae) {
      stages.set_release(planner::StageId::Vae, [this] { vae->release_device(); });
      stages.set_workspace_release(planner::StageId::Vae,
                                   [this] { vae->release_workspace(); });
    }
    const uint64_t text_host =
        text ? static_cast<uint64_t>(text->weight_bytes()) : 0;
    stages.mark_resident(planner::StageId::Text, 0);
    uint64_t dit_bytes = 0;
    const char* dit_mode = "cpu";
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      dit_mode = "cuda";
      dit_bytes = static_cast<uint64_t>(dit_cuda->weight_bytes());
      if (dit_cuda->device_resident())
        stages.mark_resident(planner::StageId::Dit, dit_bytes);
      else
        stages.mark_released(planner::StageId::Dit);
    } else
#endif
    {
      stages.mark_resident(planner::StageId::Dit, 0);
    }
    uint64_t vae_bytes = 0;
    const char* vae_mode = "cpu";
    if (vae) {
      if (vae->uses_cuda()) {
        vae_mode = "cuda";
        if (vae->device_resident()) {
          vae_bytes =
              static_cast<uint64_t>(vae->device_weight_bytes());
          stages.mark_resident(planner::StageId::Vae, vae_bytes);
        } else {
          stages.mark_released(planner::StageId::Vae);
        }
      } else {
        stages.mark_resident(planner::StageId::Vae, 0);
      }
    }
    std::printf("[wan.stage] wan.text state=resident mode=cpu "
                "device_resident_bytes=0 host_bytes=%llu\n",
                static_cast<unsigned long long>(text_host));
    std::printf("[wan.stage] wan.dit state=%s mode=%s "
                "device_resident_bytes=%llu\n",
                stages.is_resident(planner::StageId::Dit) ? "resident"
                                                          : "released",
                dit_mode, static_cast<unsigned long long>(dit_bytes));
    std::printf("[wan.stage] wan.vae state=%s mode=%s "
                "device_resident_bytes=%llu\n",
                stages.is_resident(planner::StageId::Vae) ? "resident"
                                                          : "released",
                vae_mode, static_cast<unsigned long long>(vae_bytes));
    std::printf("%s", stages.format().c_str());
  }

  std::expected<void, std::string> acquire_dit(int64_t tokens) const {
#if defined(SONICBOOM_USE_CUDA)
    if (!dit_cuda) return {};
    const WanDitConfig& dc = dit_cuda->config();
    const uint64_t ws =
        dit_cuda->streaming()
            ? static_cast<uint64_t>(dit_cuda->streaming_workspace_bytes(tokens))
            : dit_workspace_estimate(tokens, dc);
    const uint64_t wbytes = static_cast<uint64_t>(dit_cuda->weight_bytes());
    const bool was_resident = dit_cuda->device_resident() &&
                              stages.is_resident(planner::StageId::Dit);
    const uint64_t need = ws + (was_resident ? 0 : wbytes);
    // The DiT's own activation arena is transient; release it before measuring
    // free memory so the planner sees the same baseline on every generation.
    const bool had_ws = stages.release_workspace(planner::StageId::Dit);
    (void)had_ws;
    uint64_t free_now = 0;
    const bool have_free = planner::device::free_bytes(&free_now);
    const planner::StageAcquirePlan plan = stages.plan_acquire(
        planner::StageId::Dit, need, have_free ? free_now : 0,
        planner::kMemorySafetyMargin);
    std::printf("[wan.stage] acquire=wan.dit tokens=%lld workspace_bytes=%llu "
                "free_bytes=%llu margin_bytes=%llu evict=%zu "
                "reclaimed_bytes=%llu fits=%s\n",
                static_cast<long long>(tokens),
                static_cast<unsigned long long>(plan.need_bytes),
                static_cast<unsigned long long>(plan.free_bytes),
                static_cast<unsigned long long>(plan.margin_bytes),
                plan.evict.size(),
                static_cast<unsigned long long>(plan.reclaimed_bytes),
                plan.fits ? "yes" : "no");
    for (planner::StageId id : plan.evict) {
      const char* stage_name = stages.name(id);
      const auto t0 = std::chrono::steady_clock::now();
      const bool hooked = stages.release(id);
      const double ms = ms_since(t0);
      std::printf("[wan.stage] %s release_ms=%.3f state=released "
                  "device_resident_bytes=0 hooked=%s\n",
                  stage_name, ms, hooked ? "yes" : "no");
    }
    if (!dit_cuda->device_resident()) {
      const auto t0 = std::chrono::steady_clock::now();
      if (auto r = dit_cuda->ensure_device_resident(); !r)
        return std::unexpected("wan dit reload: " + r.error());
      const double ms = ms_since(t0);
      stages.mark_resident(planner::StageId::Dit, wbytes);
      std::printf("[wan.stage] wan.dit reload_ms=%.3f state=resident "
                  "device_resident_bytes=%llu\n",
                  ms, static_cast<unsigned long long>(wbytes));
    } else {
      stages.mark_resident(planner::StageId::Dit, wbytes);
    }
#else
    (void)tokens;
#endif
    return {};
  }

  std::expected<void, std::string> acquire_vae(
      const char* op, int64_t h_lat, int64_t w_lat) {
    const uint64_t ws =
        vae_workspace_estimate(h_lat, w_lat, spatial_scale(), vae_peak_seen);
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda && stages.is_resident(planner::StageId::Dit)) {
      // Free the DiT's transient CLO arena before measuring free device
      // memory (its quantized weights stay resident unless evicted below).
      const auto t0 = std::chrono::steady_clock::now();
      const bool had = stages.release_workspace(planner::StageId::Dit);
      if (had) {
        const double ms = ms_since(t0);
        std::printf("[wan.stage] wan.dit workspace_release_ms=%.3f\n", ms);
      }
    }
#endif
    const bool vae_cuda = vae && vae->uses_cuda();
    const uint64_t vbytes =
        vae_cuda ? static_cast<uint64_t>(vae->device_weight_bytes()) : 0;
    const uint64_t need =
        ws + ((vae_cuda && !vae->device_resident()) ? (uint64_t{256} << 20) : 0);
    uint64_t free_now = 0;
    const bool have_free = planner::device::free_bytes(&free_now);
    const planner::StageAcquirePlan plan = stages.plan_acquire(
        planner::StageId::Vae, need, have_free ? free_now : 0,
        planner::kMemorySafetyMargin);
    std::printf("[wan.stage] acquire=wan.vae op=%s h_lat=%lld w_lat=%lld "
                "workspace_bytes=%llu free_bytes=%llu margin_bytes=%llu "
                "evict=%zu reclaimed_bytes=%llu fits=%s\n",
                op, static_cast<long long>(h_lat),
                static_cast<long long>(w_lat),
                static_cast<unsigned long long>(plan.need_bytes),
                static_cast<unsigned long long>(plan.free_bytes),
                static_cast<unsigned long long>(plan.margin_bytes),
                plan.evict.size(),
                static_cast<unsigned long long>(plan.reclaimed_bytes),
                plan.fits ? "yes" : "no");
    for (planner::StageId id : plan.evict) {
      const char* stage_name = stages.name(id);
      const auto t0 = std::chrono::steady_clock::now();
      const bool hooked = stages.release(id);
      const double ms = ms_since(t0);
      std::printf("[wan.stage] %s release_ms=%.3f state=released "
                  "device_resident_bytes=0 hooked=%s\n",
                  stage_name, ms, hooked ? "yes" : "no");
    }
    if (vae_cuda && !vae->device_resident()) {
      const auto t0 = std::chrono::steady_clock::now();
      if (auto r = vae->ensure_device_resident(); !r)
        return std::unexpected("wan vae reload: " + r.error());
      const double ms = ms_since(t0);
      stages.mark_resident(planner::StageId::Vae, vbytes);
      std::printf("[wan.stage] wan.vae reload_ms=%.3f state=resident "
                  "device_resident_bytes=%llu\n",
                  ms, static_cast<unsigned long long>(vbytes));
    } else if (vae) {
      stages.mark_resident(planner::StageId::Vae, vbytes);
    }
    return {};
  }

  void finish_vae_op(const char* op, double op_ms, WanVaeStats& vst,
                     WanSampleStats* stats) const {
    const auto release_t0 = std::chrono::steady_clock::now();
    const bool workspace_released =
        stages.release_workspace(planner::StageId::Vae);
    const double release_ms = ms_since(release_t0);
    if (vae && vae->uses_cuda() && vae->device_resident()) {
      stages.mark_resident(planner::StageId::Vae,
                           static_cast<uint64_t>(vae->device_weight_bytes()));
    }
    if (vst.peak_device_bytes > vae_peak_seen)
      vae_peak_seen = vst.peak_device_bytes;
    uint64_t free_after_release = 0;
    (void)planner::device::free_bytes(&free_after_release);
    const uint64_t vbytes =
        (vae && vae->uses_cuda() && vae->device_resident())
            ? static_cast<uint64_t>(vae->device_weight_bytes())
            : 0;
    std::printf("[wan.stage] wan.vae %s_ms=%.3f release_ms=%.3f "
                "state=resident device_resident_bytes=%llu "
                "workspace_released=%s free_after_release=%llu "
                "peak_device_bytes=%lld tiles=%lld\n",
                op, op_ms, release_ms,
                static_cast<unsigned long long>(vbytes),
                workspace_released ? "yes" : "no",
                static_cast<unsigned long long>(free_after_release),
                static_cast<long long>(vst.peak_device_bytes),
                static_cast<long long>(vst.tile_count));
    if (stats) {
      if (vst.tile_count > 0) stats->vae_tile_count = vst.tile_count;
      if (vst.peak_device_bytes > 0)
        stats->vae_peak_device_bytes = vst.peak_device_bytes;
    }
  }

  std::expected<void, std::string> switch_expert(int desired,
                                                 int64_t tokens) {
#if defined(SONICBOOM_USE_CUDA)
    if (!a14b || desired == active_expert) return {};
    if (low_noise_only_mode && desired == 0)
      return std::unexpected(
          "wan a14b: high-noise expert is disabled in low-noise-only mode");
    const bool to_low = desired == 1;
    const auto& cfg_path =
        to_low ? a14b_paths.low_config : a14b_paths.high_config;
    const auto& gguf_path =
        to_low ? a14b_paths.low_gguf : a14b_paths.high_gguf;
    std::printf("[wan.a14b] switch expert=%s action=release_old\n",
                to_low ? "low-noise" : "high-noise");
    std::fflush(stdout);
    if (dit_cuda && dit_cuda->step_cache_populated()) {
      dit_cuda->clear_step_cache();
      std::printf("[wan.step_cache] flush reason=expert_switch\n");
      std::fflush(stdout);
    }
    dit_cuda.reset();
    stages.mark_released(planner::StageId::Dit);
    if (to_low && text) text->drop_cache();
    const WanLoraSpec* lora_spec =
        to_low ? (lora_low ? &*lora_low : nullptr)
               : (lora_high ? &*lora_high : nullptr);
    auto dc = CudaWanDiffusionTransformer::load_gguf(
        cfg_path, gguf_path, lora_spec,
        to_low ? "low-noise" : "high-noise");
    if (!dc)
      return std::unexpected("wan a14b expert load (" +
                             gguf_path.filename().string() + "): " +
                             dc.error());
    dit_cuda = std::move(*dc);
    active_expert = desired;
    ++a14b_switches;
    if (auto r = acquire_dit(tokens); !r)
      return std::unexpected(r.error());
    std::printf("[wan.a14b] switch expert=%s state=resident\n",
                to_low ? "low-noise" : "high-noise");
    std::fflush(stdout);
#else
    (void)desired;
    (void)tokens;
#endif
    return {};
  }

  std::expected<std::vector<float>, std::string> forward(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> timesteps,
      const WanTextStates& st, WanSampleStats* stats,
      int64_t step_index = -1, int64_t step_total = 0,
      int64_t branch = 0) const {
    (void)step_index;
    (void)step_total;
    (void)branch;
    const WanDitConfig& dc = dit_config();
    const int64_t tokens = f_lat * (h_lat / dc.patch_h) * (w_lat / dc.patch_w);
    if (static_cast<int64_t>(timesteps.size()) != tokens)
      return std::unexpected("wan sample: invalid token_timesteps");
    if (st.tokens < 1 || st.tokens > dc.text_len || st.dim != dc.text_dim ||
        static_cast<int64_t>(st.values.size()) != st.tokens * st.dim)
      return std::unexpected("wan sample: invalid text states");
    const std::span<const float> text(st.values.data(), st.values.size());
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      if (!dit_cuda->device_resident() ||
          !stages.is_resident(planner::StageId::Dit)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto r = dit_cuda->ensure_device_resident(); !r)
          return std::unexpected("wan dit reload: " + r.error());
        const double ms = ms_since(t0);
        stages.mark_resident(planner::StageId::Dit,
                             static_cast<uint64_t>(dit_cuda->weight_bytes()));
        std::printf("[wan.stage] wan.dit reload_ms=%.3f state=resident "
                    "device_resident_bytes=%llu\n",
                    ms, static_cast<unsigned long long>(
                            dit_cuda->weight_bytes()));
      }
      auto out = dit_cuda->forward(hidden, f_lat, h_lat, w_lat, timesteps,
                                   text, step_index, step_total, branch);
      if (!out) return out;
      const WanForwardStats fs = dit_cuda->last_stats();
      if (stats) {
        ++stats->forwards;
        stats->node_dispatches = fs.node_dispatches;
        stats->clo = fs.clo;
      }
      return out;
    }
#endif
    if (!dit) return std::unexpected("wan: DiT is not loaded");
    auto out = dit->forward(hidden, f_lat, h_lat, w_lat, timesteps, text,
                            nullptr);
    if (!out) return out;
    if (stats) {
      ++stats->forwards;
      stats->node_dispatches = 0;
      stats->clo = false;
    }
    return out;
  }

  // One CFG step: cond and uncond for the same latent/timesteps. On the CUDA
  // DiT this asks for the merged batch=2 pass (which falls back internally to
  // sequential when disabled or over budget); the CPU DiT runs two forwards.
  std::expected<CfgForwardResult, std::string> forward_cfg(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> timesteps,
      const WanTextStates& cond, const WanTextStates& uncond,
      WanSampleStats* stats, int64_t step_index, int64_t step_total) const {
    (void)step_index;
    (void)step_total;
    const WanDitConfig& dc = dit_config();
    const int64_t tokens = f_lat * (h_lat / dc.patch_h) * (w_lat / dc.patch_w);
    if (static_cast<int64_t>(timesteps.size()) != tokens)
      return std::unexpected("wan sample: invalid token_timesteps");
    for (const WanTextStates* st : {&cond, &uncond}) {
      if (st->tokens < 1 || st->tokens > dc.text_len || st->dim != dc.text_dim ||
          static_cast<int64_t>(st->values.size()) != st->tokens * st->dim)
        return std::unexpected("wan sample: invalid text states");
    }
    const std::span<const float> text_cond(cond.values.data(),
                                           cond.values.size());
    const std::span<const float> text_uncond(uncond.values.data(),
                                             uncond.values.size());
#if defined(SONICBOOM_USE_CUDA)
    if (dit_cuda) {
      if (!dit_cuda->device_resident() ||
          !stages.is_resident(planner::StageId::Dit)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto r = dit_cuda->ensure_device_resident(); !r)
          return std::unexpected("wan dit reload: " + r.error());
        const double ms = ms_since(t0);
        stages.mark_resident(planner::StageId::Dit,
                             static_cast<uint64_t>(dit_cuda->weight_bytes()));
        std::printf("[wan.stage] wan.dit reload_ms=%.3f state=resident "
                    "device_resident_bytes=%llu\n",
                    ms, static_cast<unsigned long long>(
                            dit_cuda->weight_bytes()));
      }
      auto out = dit_cuda->forward_cfg(hidden, f_lat, h_lat, w_lat, timesteps,
                                       text_cond, text_uncond, step_index,
                                       step_total);
      if (!out) return std::unexpected(out.error());
      const WanForwardStats fs = dit_cuda->last_stats();
      if (stats) {
        stats->forwards += 2;
        stats->node_dispatches = fs.node_dispatches;
        stats->clo = fs.clo;
      }
      CfgForwardResult res;
      res.cond = std::move(out->cond);
      res.uncond = std::move(out->uncond);
      res.batched = out->batched;
      return res;
    }
#endif
    CfgForwardResult out;
    auto c = forward(hidden, f_lat, h_lat, w_lat, timesteps, cond, stats);
    if (!c) return std::unexpected("wan cond forward: " + c.error());
    auto u = forward(hidden, f_lat, h_lat, w_lat, timesteps, uncond, stats);
    if (!u) return std::unexpected("wan uncond forward: " + u.error());
    out.cond = std::move(*c);
    out.uncond = std::move(*u);
    out.batched = false;
    return out;
  }
};

WanPipeline::WanPipeline(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
WanPipeline::~WanPipeline() = default;

const WanDitConfig& WanPipeline::dit_config() const noexcept {
  return impl_->dit_config();
}

const WanVaeConfig& WanPipeline::vae_config() const noexcept {
  return impl_->vae_cfg;
}

int64_t WanPipeline::spatial_scale() const noexcept {
  return impl_->spatial_scale();
}

bool WanPipeline::has_text() const noexcept {
  return impl_->text != nullptr && impl_->tokenizer != nullptr;
}

bool WanPipeline::uses_cuda_dit() const noexcept {
  return impl_->cuda_dit();
}

const char* WanPipeline::arch() const noexcept {
  return impl_->a14b ? (impl_->a14b_i2v ? "wan2.2-i2v-a14b"
                                        : "wan2.2-t2v-a14b")
                     : "wan2.2-ti2v-5b";
}

bool WanPipeline::uses_a14b() const noexcept {
  return impl_->a14b;
}

bool WanPipeline::uses_i2v_a14b() const noexcept {
  return impl_->a14b_i2v;
}

std::string WanPipeline::stage_summary() const {
  return impl_->stages.format();
}

std::expected<std::unique_ptr<WanPipeline>, std::string> WanPipeline::load(
    const std::filesystem::path& root, bool with_text, bool use_cuda,
    WanVaeConfig vae_config, const WanLoraSpec* lora,
    const WanLoraSpec* lora_low, bool low_noise_only) {
  auto impl = std::make_unique<Impl>();
  auto a14b = detect_a14b(root);
  if (!a14b) return std::unexpected(a14b.error());
  if (*a14b) {
    if (!use_cuda)
      return std::unexpected(
          "Wan2.2-T2V-A14B requires CUDA (use_cuda=false is unsupported)");
    if (!low_noise_only && lora_low != nullptr && lora == nullptr)
      return std::unexpected(
          "wan lora: low-noise LoRA requires a high-noise LoRA");
    std::optional<WanLoraSpec> high_spec, low_spec;
    if (low_noise_only) {
      if (lora_low != nullptr) {
        low_spec = *lora_low;
      } else if (lora != nullptr) {
        if (std::filesystem::is_directory(lora->path)) {
          auto pair = find_wan_lora_pair(lora->path);
          if (!pair) return std::unexpected(pair.error());
          low_spec = WanLoraSpec{pair->low, lora->scale};
        } else {
          low_spec = *lora;
        }
      }
    } else if (lora != nullptr) {
      if (std::filesystem::is_directory(lora->path)) {
        if (lora_low != nullptr)
          return std::unexpected(
              "wan lora: a LoRA directory cannot be combined with an explicit "
              "low-noise LoRA");
        auto pair = find_wan_lora_pair(lora->path);
        if (!pair) return std::unexpected(pair.error());
        high_spec = WanLoraSpec{pair->high, lora->scale};
        low_spec = WanLoraSpec{pair->low, lora->scale};
      } else {
        high_spec = *lora;
        low_spec = lora_low != nullptr ? *lora_low : *lora;
      }
    }
    impl->lora_high = high_spec;
    impl->lora_low = low_spec;
    impl->low_noise_only_mode = low_noise_only;
#if defined(SONICBOOM_USE_CUDA)
    if (!dit_cuda_available())
      return std::unexpected("Wan2.2-T2V-A14B requires CUDA");
    const bool start_low = low_noise_only;
    const auto& cfg_path =
        start_low ? (*a14b)->low_config : (*a14b)->high_config;
    const auto& gguf_path =
        start_low ? (*a14b)->low_gguf : (*a14b)->high_gguf;
    const WanLoraSpec* start_lora =
        start_low ? (low_spec ? &*low_spec : nullptr)
                  : (high_spec ? &*high_spec : nullptr);
    auto dc = CudaWanDiffusionTransformer::load_gguf(
        cfg_path, gguf_path, start_lora,
        start_low ? "low-noise" : "high-noise");
    if (!dc) return std::unexpected("wan dit a14b: " + dc.error());
    impl->dit_cuda = std::move(*dc);
    impl->a14b = true;
    impl->a14b_i2v = (*a14b)->i2v;
    impl->a14b_paths = **a14b;
    impl->active_expert = start_low ? 1 : 0;
    std::printf("[wan.a14b] arch=%s high=%s low=%s switch=%.3f mode=%s\n",
                impl->a14b_i2v ? "wan2.2-i2v-a14b" : "wan2.2-t2v-a14b",
                impl->a14b_paths.high_gguf.filename().string().c_str(),
                impl->a14b_paths.low_gguf.filename().string().c_str(),
                double(impl->a14b_threshold()),
                low_noise_only ? "low-only" : "dual");
#else
    return std::unexpected("Wan2.2-T2V-A14B requires a CUDA build");
#endif
  } else {
    if (lora_low != nullptr)
      return std::unexpected(
          "wan lora: low-noise LoRA is only supported for Wan2.2-T2V-A14B");
    std::expected<WanLoraAdapter, std::string> lora_adapter;
    if (lora != nullptr) {
      auto loaded = load_wan_lora(lora->path, lora->scale);
      if (!loaded) return std::unexpected(loaded.error());
      lora_adapter = std::move(*loaded);
      std::fprintf(stderr, "[wan.lora] path=%s scale=%.4f targets=%zu\n",
                   lora->path.string().c_str(), double(lora->scale),
                   lora_adapter->tensors.size());
    }
    const WanLoraAdapter* adapter =
        lora != nullptr ? &*lora_adapter : nullptr;
    auto dit = WanDiffusionTransformer::load(root, adapter);
    if (!dit) return std::unexpected("wan dit: " + dit.error());
    impl->dit = std::move(*dit);
#if defined(SONICBOOM_USE_CUDA)
    if (use_cuda && dit_cuda_available()) {
      auto dc = CudaWanDiffusionTransformer::load(root, adapter);
      if (!dc) return std::unexpected("wan dit cuda: " + dc.error());
      impl->dit_cuda = std::move(*dc);
    }
#endif
  }
  if (with_text) {
    auto tok = WanTokenizer::load(root / "google" / "umt5-xxl" /
                                  "tokenizer.json");
    if (!tok) return std::unexpected("wan tokenizer: " + tok.error());
    impl->tokenizer = std::move(*tok);
    auto te =
        WanTextEncoder::load(root / "models_t5_umt5-xxl-enc-bf16.pth");
    if (!te) return std::unexpected("wan text encoder: " + te.error());
    impl->text = std::move(*te);
  }
  vae_config.use_cuda = use_cuda;
  std::filesystem::path vae_path = root / "Wan2.2_VAE.pth";
  if (!std::filesystem::exists(vae_path)) {
    const std::filesystem::path legacy = root / "Wan2.1_VAE.pth";
    if (std::filesystem::exists(legacy)) vae_path = legacy;
  }
  auto vae = WanVae::load(vae_path, vae_config);
  if (!vae) return std::unexpected("wan vae: " + vae.error());
  impl->vae = std::move(*vae);
  impl->vae_cfg = impl->vae->config();
  if (impl->vae->uses_cuda() && !impl->vae->device_resident()) {
    if (auto r = impl->vae->ensure_device_resident(); !r)
      return std::unexpected("wan vae cuda: " + r.error());
  }
  impl->initialize_stages();
  return std::unique_ptr<WanPipeline>(new WanPipeline(std::move(impl)));
}

std::unique_ptr<WanPipeline> WanPipeline::from_components(
    std::unique_ptr<WanDiffusionTransformer> dit, std::unique_ptr<WanVae> vae,
    std::unique_ptr<WanTextEncoder> text,
    std::unique_ptr<WanTokenizer> tokenizer) {
  auto impl = std::make_unique<Impl>();
  impl->dit = std::move(dit);
  impl->vae = std::move(vae);
  impl->text = std::move(text);
  impl->tokenizer = std::move(tokenizer);
  if (impl->vae) {
    impl->vae_cfg = impl->vae->config();
    if (impl->vae->uses_cuda() && !impl->vae->device_resident()) {
      // The first encode/decode retries the upload and reports any failure.
      const auto uploaded = impl->vae->ensure_device_resident();
      (void)uploaded;
    }
  }
  impl->initialize_stages();
  return std::unique_ptr<WanPipeline>(new WanPipeline(std::move(impl)));
}

std::expected<WanTextStates, std::string> WanPipeline::encode_text(
    std::string_view text) const {
  if (impl_->text == nullptr || impl_->tokenizer == nullptr)
    return std::unexpected("wan: text encoder is not loaded");
  const int64_t max_len = impl_->text->config().text_len;
  auto ids = impl_->tokenizer->encode(text, max_len);
  if (ids.empty()) return std::unexpected("wan: tokenizer returned no ids");
  auto states = impl_->text->forward(ids);
  impl_->text->drop_cache();
  return states;
}

std::expected<WanLatent, std::string> WanPipeline::encode_image(
    const WanImage& image) const {
  if (!impl_->vae) return std::unexpected("wan: vae is not loaded");
  if (image.channels != 3)
    return std::unexpected("wan encode_image: expected 3 channels");
  const int64_t scale = impl_->spatial_scale();
  if (image.height <= 0 || image.width <= 0 ||
      image.height % scale != 0 || image.width % scale != 0 ||
      static_cast<int64_t>(image.values.size()) !=
          image.channels * image.height * image.width)
    return std::unexpected(
        "wan encode_image: height/width must be positive multiples of " +
        std::to_string(scale));
  const int64_t h_lat = image.height / scale;
  const int64_t w_lat = image.width / scale;
  if (auto r = impl_->acquire_vae("encode", h_lat, w_lat); !r)
    return std::unexpected(r.error());
  NvtxRange range("wan.vae_encode");
  const auto t0 = std::chrono::steady_clock::now();
  auto mu = impl_->vae->encode(
      std::span<const float>(image.values.data(), image.values.size()),
      image.height, image.width);
  const double ms = ms_since(t0);
  auto vst = impl_->vae->last_stats();
  impl_->finish_vae_op("encode", ms, vst, nullptr);
  if (!mu) return std::unexpected("vae encode: " + mu.error());
  WanLatent out;
  out.channels = impl_->vae_cfg.z_dim;
  out.frames = 1;
  out.height = h_lat;
  out.width = w_lat;
  if (static_cast<int64_t>(mu->size()) != out.count())
    return std::unexpected("vae encode: unexpected output size");
  out.values = std::move(*mu);
  return out;
}

std::expected<WanLatent, std::string> WanPipeline::sample(
    const WanLatent& initial, const WanTextStates& cond,
    const WanTextStates& uncond, const WanPipelineConfig& cfg,
    std::span<const float> frame_mask, WanSampleStats* stats,
    const WanProgress& progress, std::vector<WanLatent>* trace,
    std::span<const float> conditioning, float start_sigma,
    bool low_noise_only) const {
  WanSampleStats local{};
  WanSampleStats* st = stats ? stats : &local;
  const WanDitConfig& dc = impl_->dit_config();
  if (cfg.steps < 1)
    return std::unexpected("wan sample: steps must be >= 1");
  if (!std::isfinite(cfg.shift) || !std::isfinite(cfg.guide_scale))
    return std::unexpected("wan sample: non-finite sampler parameter");
  if (!std::isfinite(start_sigma) || start_sigma < 0.0f ||
      start_sigma > 1.0f)
    return std::unexpected("wan sample: start_sigma must be in (0, 1]");
  if (dc.in_dim < dc.out_dim)
    return std::unexpected("wan sample: DiT in_dim < out_dim");
  if (initial.channels != dc.out_dim || initial.frames < 1 ||
      initial.height < 1 || initial.width < 1 ||
      static_cast<int64_t>(initial.values.size()) != initial.count())
    return std::unexpected("wan sample: invalid latent geometry");
  const int64_t cond_channels = dc.in_dim - dc.out_dim;
  if (cond_channels > 0) {
    const int64_t latent_voxels =
        initial.frames * initial.height * initial.width;
    if (static_cast<int64_t>(conditioning.size()) !=
        cond_channels * latent_voxels)
      return std::unexpected(
          "wan sample: conditioning channels must match DiT in_dim - out_dim");
  } else if (!conditioning.empty()) {
    return std::unexpected(
        "wan sample: conditioning is only valid when DiT in_dim > out_dim");
  }
  if (initial.height % dc.patch_h != 0 || initial.width % dc.patch_w != 0)
    return std::unexpected(
        "wan sample: latent height/width must be multiples of the patch size");
  if (!frame_mask.empty() &&
      static_cast<int64_t>(frame_mask.size()) != initial.frames)
    return std::unexpected("wan sample: frame_mask must match latent frames");
  for (float m : frame_mask)
    if (!std::isfinite(m))
      return std::unexpected("wan sample: non-finite frame_mask value");
  if (impl_->vae && impl_->vae_cfg.z_dim != initial.channels)
    return std::unexpected("wan sample: latent channels != VAE z_dim");
  const int64_t tokens =
      initial.frames * (initial.height / dc.patch_h) * (initial.width / dc.patch_w);
  if (auto r = impl_->acquire_dit(tokens); !r)
    return std::unexpected(r.error());

  FlowUniPC sched;
  if (start_sigma > 0.0f)
    sched.set_timesteps_from(cfg.steps, start_sigma);
  else
    sched.set_timesteps(cfg.steps, cfg.shift);
  if (sched.steps() != cfg.steps)
    return std::unexpected("wan sample: failed to build the flow schedule");

  st->forwards = 0;
  st->node_dispatches = 0;
  st->clo = false;
  st->sample_seconds = 0.0;

  WanLatent x = initial;
  const int64_t hp = initial.height / dc.patch_h;
  const int64_t wp = initial.width / dc.patch_w;
  const int64_t per_frame = hp * wp;
  const int64_t frame_stride = initial.height * initial.width;
  const int64_t channel_stride = initial.frames * frame_stride;
  std::vector<float> token_ts(static_cast<size_t>(tokens), 0.0f);

  const auto t0 = std::chrono::steady_clock::now();
  for (int64_t step = 0; step < cfg.steps; ++step) {
    NvtxRange step_range("wan.step");
    if (impl_->a14b) {
      const float sigma = sched.sigmas()[static_cast<size_t>(step)];
      const float thr = impl_->a14b_threshold();
      const bool force_low = low_noise_only || impl_->low_noise_only_mode;
      const int desired = force_low ? 1 : (sigma >= thr ? 0 : 1);
      if (desired != impl_->active_expert) {
        std::printf("[wan.a14b] step=%lld sigma=%.6f threshold=%.4f "
                    "expert=%s%s\n",
                    static_cast<long long>(step), double(sigma), double(thr),
                    desired == 0 ? "high-noise" : "low-noise",
                    force_low ? " forced=low-only" : "");
        std::fflush(stdout);
        if (auto r = impl_->switch_expert(desired, tokens); !r)
          return std::unexpected(r.error());
      }
    }
    const float t = sched.timesteps()[static_cast<size_t>(step)];
    for (int64_t f_i = 0; f_i < initial.frames; ++f_i) {
      const float m =
          frame_mask.empty() ? 1.0f : frame_mask[static_cast<size_t>(f_i)];
      const float v = m * t;
      std::fill(token_ts.begin() + f_i * per_frame,
                token_ts.begin() + (f_i + 1) * per_frame, v);
    }
    const size_t n = x.values.size();
    std::vector<float> pred;
    const float g = cfg.guide_scale;
    // The DiT input concatenates the noisy latent channels with the constant
    // conditioning channels (Wan2.2-I2V-A14B: [noisy 16, mask 4, cond 16]).
    std::span<const float> fwd_in(x.values.data(), x.values.size());
    std::vector<float> dit_in;
    if (cond_channels > 0) {
      dit_in.resize(n + conditioning.size());
      std::copy(x.values.begin(), x.values.end(), dit_in.begin());
      std::copy(conditioning.begin(), conditioning.end(),
                dit_in.begin() + static_cast<std::ptrdiff_t>(n));
      fwd_in = std::span<const float>(dit_in.data(), dit_in.size());
    }
    if (g == 1.0f) {
      auto one = impl_->forward(fwd_in, initial.frames, initial.height,
                                initial.width, token_ts, cond, st, step,
                                cfg.steps, 0);
      if (!one) return std::unexpected(one.error());
      if (one->size() != n)
        return std::unexpected("wan sample: DiT output size mismatch");
      pred = std::move(*one);
    } else {
      auto cfg_out = impl_->forward_cfg(fwd_in, initial.frames,
                                        initial.height, initial.width,
                                        token_ts, cond, uncond, st, step,
                                        cfg.steps);
      if (!cfg_out) return std::unexpected(cfg_out.error());
      if (cfg_out->cond.size() != n || cfg_out->uncond.size() != n)
        return std::unexpected("wan sample: DiT output size mismatch");
      pred.resize(n);
      for (size_t i = 0; i < n; ++i) {
        const float uc = cfg_out->uncond[i];
        const float c = cfg_out->cond[i];
        pred[i] = uc + g * (c - uc);
      }
    }
    std::vector<float> next = sched.step(pred, x.values);
    if (!frame_mask.empty()) {
      // Reference: latent = (1 - mask2) * z + mask2 * latent after every step;
      // with the binary masks_like mask2 this re-injects frame 0.
      for (int64_t c = 0; c < initial.channels; ++c) {
        for (int64_t f_i = 0; f_i < initial.frames; ++f_i) {
          const float m = frame_mask[static_cast<size_t>(f_i)];
          if (m == 1.0f) continue;
          const size_t base =
              static_cast<size_t>(c * channel_stride + f_i * frame_stride);
          for (int64_t i = 0; i < frame_stride; ++i)
            next[base + static_cast<size_t>(i)] =
                (1.0f - m) * initial.values[base + static_cast<size_t>(i)] +
                m * next[base + static_cast<size_t>(i)];
        }
      }
    }
    x.values = std::move(next);
    if (trace) trace->push_back(x);
    if (progress && !progress(step + 1, cfg.steps))
      return std::unexpected("cancelled");
  }
  st->sample_seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
  return x;
}

std::expected<WanVideo, std::string> WanPipeline::decode(
    const WanLatent& latent, WanSampleStats* stats) const {
  if (!impl_->vae) return std::unexpected("wan: vae is not loaded");
  if (latent.channels != impl_->vae_cfg.z_dim || latent.frames < 1 ||
      latent.height < 1 || latent.width < 1 ||
      static_cast<int64_t>(latent.values.size()) != latent.count())
    return std::unexpected("wan decode: invalid latent geometry");
  if (auto r = impl_->acquire_vae("decode", latent.height, latent.width); !r)
    return std::unexpected(r.error());
  NvtxRange range("wan.vae_decode");
  const auto t0 = std::chrono::steady_clock::now();
  auto out = impl_->vae->decode(
      std::span<const float>(latent.values.data(), latent.values.size()),
      latent.frames, latent.height, latent.width);
  const double ms = ms_since(t0);
  auto vst = impl_->vae->last_stats();
  impl_->finish_vae_op("decode", ms, vst, stats);
  if (stats) stats->decode_seconds = vst.decode_seconds;
  if (!out) return std::unexpected("vae decode: " + out.error());
  WanVideo video;
  video.channels = 3;
  video.frames = 4 * latent.frames - 3;
  const int64_t scale = impl_->spatial_scale();
  video.height = scale * latent.height;
  video.width = scale * latent.width;
  if (static_cast<int64_t>(out->size()) !=
      video.channels * video.frames * video.height * video.width)
    return std::unexpected("vae decode: unexpected output size");
  video.values = std::move(*out);
  return video;
}

std::expected<WanVideo, std::string> WanPipeline::t2v(
    std::string_view prompt, const WanPipelineConfig& cfg,
    WanSampleStats* stats, const WanProgress& progress,
    std::vector<WanLatent>* trace) const {
  if (cfg.frame_num < 1 || (cfg.frame_num - 1) % 4 != 0)
    return std::unexpected("wan t2v: frame_num must be 1 mod 4");
  const WanDitConfig& dc = impl_->dit_config();
  const int64_t scale = impl_->spatial_scale();
  const int64_t token_h = dc.patch_h * scale;
  const int64_t token_w = dc.patch_w * scale;
  if (cfg.height <= 0 || cfg.height % token_h != 0 || cfg.width <= 0 ||
      cfg.width % token_w != 0)
    return std::unexpected(
        "wan t2v: height/width must be multiples of " +
        std::to_string(token_h) + "x" + std::to_string(token_w));
  if (!has_text()) return std::unexpected("wan t2v: text encoder is not loaded");
  WanSampleStats local{};
  WanSampleStats* st = stats ? stats : &local;
  st->text_seconds = 0.0;
  const int64_t f_lat = (cfg.frame_num - 1) / 4 + 1;
  const int64_t h_lat = cfg.height / scale;
  const int64_t w_lat = cfg.width / scale;
  if (dc.in_dim != impl_->vae_cfg.z_dim)
    return std::unexpected("wan t2v: DiT in_dim != VAE z_dim");
  const std::string neg = cfg.negative_prompt.empty()
                              ? std::string(wan_default_negative_prompt())
                              : cfg.negative_prompt;
  const auto text_t0 = std::chrono::steady_clock::now();
  auto cond = encode_text(prompt);
  if (!cond) return std::unexpected("wan t2v text: " + cond.error());
  WanTextStates uncond;
  if (cfg.guide_scale != 1.0f) {
    auto u = encode_text(neg);
    if (!u) return std::unexpected("wan t2v text: " + u.error());
    uncond = std::move(*u);
  }
  st->text_seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - text_t0)
                         .count();

  WanLatent init;
  init.channels = dc.in_dim;
  init.frames = f_lat;
  init.height = h_lat;
  init.width = w_lat;
  init.values = seeded_noise(init.count(), cfg.seed);
  auto latent = sample(init, *cond, uncond, cfg, {}, st, progress, trace);
  if (!latent) return std::unexpected(latent.error());
  return decode(*latent, st);
}

std::expected<WanVideo, std::string> WanPipeline::i2v(
    std::string_view prompt, const WanImage& image,
    const WanPipelineConfig& cfg, WanSampleStats* stats,
    const WanProgress& progress, std::vector<WanLatent>* trace) const {
  if (cfg.frame_num < 1 || (cfg.frame_num - 1) % 4 != 0)
    return std::unexpected("wan i2v: frame_num must be 1 mod 4");
  if (image.channels != 3 || image.height <= 0 || image.width <= 0 ||
      static_cast<int64_t>(image.values.size()) !=
          image.channels * image.height * image.width)
    return std::unexpected("wan i2v: invalid input image");
  if (!has_text()) return std::unexpected("wan i2v: text encoder is not loaded");
  WanSampleStats local{};
  WanSampleStats* st = stats ? stats : &local;
  st->text_seconds = 0.0;
  const WanDitConfig& dc = impl_->dit_config();
  const int64_t scale = impl_->spatial_scale();
  const int64_t dh = dc.patch_h * scale;
  const int64_t dw = dc.patch_w * scale;
  int64_t ow = 0, oh = 0;
  if (impl_->a14b_i2v && cfg.width > 0 && cfg.height > 0 &&
      cfg.width % dw == 0 && cfg.height % dh == 0) {
    // Wan2.2-I2V-A14B honors an explicit requested output geometry (--size)
    // when it is valid for the token stride; otherwise it falls back to the
    // reference best_output_size(image aspect, max_area).
    ow = cfg.width;
    oh = cfg.height;
  } else {
    const auto best = wan_best_output_size(image.width, image.height, dw, dh,
                                           cfg.max_area);
    ow = best.first;
    oh = best.second;
  }
  if (ow <= 0 || oh <= 0 || ow % dw != 0 || oh % dh != 0)
    return std::unexpected("wan i2v: invalid output geometry");
  auto prepared = wan_prepare_i2v_image(image, ow, oh);
  if (!prepared) return std::unexpected("wan i2v image: " + prepared.error());
  const int64_t f_lat = (cfg.frame_num - 1) / 4 + 1;
  const int64_t h_lat = oh / scale;
  const int64_t w_lat = ow / scale;
  if (impl_->a14b_i2v) {
    const int64_t z_dim = impl_->vae_cfg.z_dim;
    if (dc.out_dim != z_dim || dc.in_dim != 2 * z_dim + 4)
      return std::unexpected(
          "wan i2v a14b: expected a 36->16 DiT on the 16-channel VAE");
    const std::string neg = cfg.negative_prompt.empty()
                                ? std::string(wan_default_negative_prompt())
                                : cfg.negative_prompt;
    const auto text_t0 = std::chrono::steady_clock::now();
    auto cond = encode_text(prompt);
    if (!cond) return std::unexpected("wan i2v text: " + cond.error());
    WanTextStates uncond;
    if (cfg.guide_scale != 1.0f) {
      auto u = encode_text(neg);
      if (!u) return std::unexpected("wan i2v text: " + u.error());
      uncond = std::move(*u);
    }
    st->text_seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - text_t0)
                           .count();
    // Reference Wan2.2 I2V conditioning: a [3, F, H, W] video whose first
    // frame is the prepared image and whose remaining frames are zero is
    // encoded by the Wan2.1 VAE to 16 channels. The 4-channel temporal mask
    // marks latent frame 0 as 1 and the rest as 0; the DiT input is
    // [noisy 16, mask 4, cond image 16].
    const size_t frame_pixels = static_cast<size_t>(oh) * ow;
    std::vector<float> video(static_cast<size_t>(3) *
                                 static_cast<size_t>(cfg.frame_num) *
                                 frame_pixels,
                             0.0f);
    for (int64_t c = 0; c < 3; ++c) {
      const size_t src = static_cast<size_t>(c) * frame_pixels;
      const size_t dst = (static_cast<size_t>(c) * cfg.frame_num) * frame_pixels;
      std::copy(prepared->values.begin() + src,
                prepared->values.begin() + src + frame_pixels,
                video.begin() + dst);
    }
    if (auto r = impl_->acquire_vae("encode_video", h_lat, w_lat); !r)
      return std::unexpected(r.error());
    NvtxRange enc_range("wan.vae_encode_video");
    const auto enc_t0 = std::chrono::steady_clock::now();
    auto mu = impl_->vae->encode_video(video, cfg.frame_num, oh, ow);
    const double enc_ms = ms_since(enc_t0);
    auto vst = impl_->vae->last_stats();
    impl_->finish_vae_op("encode_video", enc_ms, vst, nullptr);
    if (!mu) return std::unexpected("wan i2v encode_video: " + mu.error());
    const int64_t latent_plane = h_lat * w_lat;
    const int64_t cond_channels = dc.in_dim - dc.out_dim;
    if (static_cast<int64_t>(mu->size()) != z_dim * f_lat * latent_plane)
      return std::unexpected("wan i2v encode_video: unexpected latent size");
    std::vector<float> conditioning(
        static_cast<size_t>(cond_channels * f_lat * latent_plane), 0.0f);
    const size_t mask_plane = static_cast<size_t>(latent_plane);
    for (int64_t c = 0; c < 4; ++c)
      std::fill(conditioning.begin() +
                    static_cast<std::ptrdiff_t>(c * f_lat * latent_plane),
                conditioning.begin() +
                    static_cast<std::ptrdiff_t>(c * f_lat * latent_plane +
                                                mask_plane),
                1.0f);
    std::copy(mu->begin(), mu->end(),
              conditioning.begin() + static_cast<std::ptrdiff_t>(
                                         4 * f_lat * latent_plane));
    WanLatent init;
    init.channels = dc.out_dim;
    init.frames = f_lat;
    init.height = h_lat;
    init.width = w_lat;
    init.values = seeded_noise(init.count(), cfg.seed);
    WanPipelineConfig eff = cfg;
    eff.height = oh;
    eff.width = ow;
    eff.max_area = cfg.max_area;
    auto latent = sample(init, *cond, uncond, eff, {}, st, progress, trace,
                         conditioning);
    if (!latent) return std::unexpected(latent.error());
    return decode(*latent, st);
  }
  if (dc.in_dim != impl_->vae_cfg.z_dim)
    return std::unexpected("wan i2v: DiT in_dim != VAE z_dim");
  const std::string neg = cfg.negative_prompt.empty()
                              ? std::string(wan_default_negative_prompt())
                              : cfg.negative_prompt;
  const auto text_t0 = std::chrono::steady_clock::now();
  auto cond = encode_text(prompt);
  if (!cond) return std::unexpected("wan i2v text: " + cond.error());
  WanTextStates uncond;
  if (cfg.guide_scale != 1.0f) {
    auto u = encode_text(neg);
    if (!u) return std::unexpected("wan i2v text: " + u.error());
    uncond = std::move(*u);
  }
  st->text_seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - text_t0)
                         .count();

  auto z = encode_image(*prepared);
  if (!z) return std::unexpected("wan i2v encode: " + z.error());
  if (z->channels != dc.in_dim || z->height != h_lat || z->width != w_lat)
    return std::unexpected("wan i2v encode: latent geometry mismatch");

  WanLatent init;
  init.channels = z->channels;
  init.frames = f_lat;
  init.height = h_lat;
  init.width = w_lat;
  init.values = seeded_noise(init.count(), cfg.seed);
  const int64_t frame_stride = h_lat * w_lat;
  const int64_t channel_stride = f_lat * frame_stride;
  for (int64_t c = 0; c < z->channels; ++c) {
    const size_t src = static_cast<size_t>(c * frame_stride);
    const size_t dst = static_cast<size_t>(c * channel_stride);
    std::copy(z->values.begin() + src, z->values.begin() + src + frame_stride,
              init.values.begin() + dst);
  }
  std::vector<float> mask(static_cast<size_t>(f_lat), 1.0f);
  mask[0] = 0.0f;
  WanPipelineConfig eff = cfg;
  eff.height = oh;
  eff.width = ow;
  eff.max_area = cfg.max_area;
  auto latent = sample(init, *cond, uncond, eff, mask, st, progress, trace);
  if (!latent) return std::unexpected(latent.error());
  return decode(*latent, st);
}

std::expected<WanVideo, std::string> WanPipeline::refine(
    std::string_view prompt, const WanVideo& input,
    const WanPipelineConfig& cfg, float strength, WanSampleStats* stats,
    const WanProgress& progress, std::vector<WanLatent>* trace) const {
  if (cfg.frame_num < 1 || (cfg.frame_num - 1) % 4 != 0)
    return std::unexpected("wan refine: frame_num must be 1 mod 4");
  if (!std::isfinite(strength) || strength <= 0.0f || strength > 1.0f)
    return std::unexpected("wan refine: strength must be in (0, 1]");
  if (input.channels != 3 || input.height <= 0 || input.width <= 0 ||
      input.frames != cfg.frame_num ||
      static_cast<int64_t>(input.values.size()) !=
          input.channels * input.frames * input.height * input.width)
    return std::unexpected("wan refine: invalid input video");
  if (!has_text()) return std::unexpected("wan refine: text encoder is not loaded");
  const WanDitConfig& dc = impl_->dit_config();
  const int64_t scale = impl_->spatial_scale();
  const int64_t token_h = dc.patch_h * scale;
  const int64_t token_w = dc.patch_w * scale;
  if (cfg.height <= 0 || cfg.height % token_h != 0 || cfg.width <= 0 ||
      cfg.width % token_w != 0)
    return std::unexpected(
        "wan refine: height/width must be multiples of " +
        std::to_string(token_h) + "x" + std::to_string(token_w));
  const int64_t z_dim = impl_->vae_cfg.z_dim;
  if (dc.out_dim != z_dim || dc.in_dim < dc.out_dim)
    return std::unexpected("wan refine: DiT channels do not match the VAE");
  WanSampleStats local{};
  WanSampleStats* st = stats ? stats : &local;
  st->text_seconds = 0.0;
  const std::string neg = cfg.negative_prompt.empty()
                              ? std::string(wan_default_negative_prompt())
                              : cfg.negative_prompt;
  const auto text_t0 = std::chrono::steady_clock::now();
  auto cond = encode_text(prompt);
  if (!cond) return std::unexpected("wan refine text: " + cond.error());
  WanTextStates uncond;
  if (cfg.guide_scale != 1.0f) {
    auto u = encode_text(neg);
    if (!u) return std::unexpected("wan refine text: " + u.error());
    uncond = std::move(*u);
  }
  st->text_seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - text_t0)
                         .count();
  const int64_t f_lat = (cfg.frame_num - 1) / 4 + 1;
  const int64_t h_lat = cfg.height / scale;
  const int64_t w_lat = cfg.width / scale;
  WanLatent z_in;
  z_in.channels = z_dim;
  z_in.frames = f_lat;
  z_in.height = h_lat;
  z_in.width = w_lat;
  {
    // Upscale the RGB input in pixel space with separable Lanczos-3 before VAE
    // encoding. Latent-space interpolation of the lower-resolution encode
    // soften structure and caused ghosting once re-noised at an upscaled grid.
    std::vector<float> pixel_scaled;
    std::span<const float> pixels(input.values);
    if (input.height != cfg.height || input.width != cfg.width) {
      pixel_scaled = resize_lanczos3(
          input.values, input.channels * input.frames, input.height,
          input.width, cfg.height, cfg.width);
      pixels = pixel_scaled;
    }
    if (auto r = impl_->acquire_vae("encode_video", h_lat, w_lat); !r)
      return std::unexpected(r.error());
    NvtxRange enc_range("wan.vae_encode_video");
    const auto enc_t0 = std::chrono::steady_clock::now();
    auto mu =
        impl_->vae->encode_video(pixels, input.frames, cfg.height, cfg.width);
    const double enc_ms = ms_since(enc_t0);
    auto vst = impl_->vae->last_stats();
    impl_->finish_vae_op("encode_video", enc_ms, vst, nullptr);
    if (!mu) return std::unexpected("wan refine encode_video: " + mu.error());
    if (static_cast<int64_t>(mu->size()) !=
        z_dim * f_lat * h_lat * w_lat)
      return std::unexpected(
          "wan refine encode_video: unexpected latent size");
    z_in.values = std::move(*mu);
  }

  const int64_t latent_plane = h_lat * w_lat;
  const int64_t cond_channels = dc.in_dim - dc.out_dim;
  std::vector<float> conditioning;
  if (cond_channels > 0) {
    const int64_t mask_channels = cond_channels - z_dim;
    if (mask_channels < 0)
      return std::unexpected("wan refine: invalid conditioning channels");
    conditioning.assign(
        static_cast<size_t>(cond_channels * f_lat * latent_plane), 0.0f);
    for (int64_t c = 0; c < mask_channels; ++c)
      std::fill(conditioning.begin() +
                    static_cast<std::ptrdiff_t>(c * f_lat * latent_plane),
                conditioning.begin() +
                    static_cast<std::ptrdiff_t>(c * f_lat * latent_plane +
                                                latent_plane),
                1.0f);
    std::copy(z_in.values.begin(), z_in.values.end(),
              conditioning.begin() +
                  static_cast<std::ptrdiff_t>(mask_channels * f_lat *
                                              latent_plane));
  }
  WanLatent init;
  init.channels = z_dim;
  init.frames = f_lat;
  init.height = h_lat;
  init.width = w_lat;
  init.values = wan_flow_noise(z_in.values, strength, cfg.seed);
  std::printf("[wan.refine] strength=%.3f steps=%lld cfg=%.2f "
              "input_pixels=%lldx%lld target_pixels=%lldx%lld "
              "latent=%lldx%lld high_noise_skipped=%s\n",
              double(strength), static_cast<long long>(cfg.steps),
              double(cfg.guide_scale), static_cast<long long>(input.width),
              static_cast<long long>(input.height),
              static_cast<long long>(cfg.width),
              static_cast<long long>(cfg.height), static_cast<long long>(w_lat),
              static_cast<long long>(h_lat),
              impl_->low_noise_only_mode ? "yes" : "no");
  std::fflush(stdout);
  auto latent = sample(init, *cond, uncond, cfg, {}, st, progress, trace,
                       conditioning, strength, impl_->low_noise_only_mode);
  if (!latent) return std::unexpected(latent.error());
  return decode(*latent, st);
}

}  // namespace sonicboom::wan
