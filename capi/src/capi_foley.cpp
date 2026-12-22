// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Native MMAudio Foley synthesis through the stable C ABI (boom_foley_*):
// opaque model handle, versioned request structs, WAV file output and
// generation statistics. All failures are folded into boom_status/boom_error;
// no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/mmaudio.h>

#include "capi_private.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef BOOM_BUILD_CUDA_ENABLED
#define BOOM_BUILD_CUDA_ENABLED 0
#endif

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

// Keep the native layouts in sync with the Guile FFI bytevector builders
// (foley.scm). x86-64 SysV layout.
static_assert(offsetof(boom_foley_options, struct_size) == 0);
static_assert(offsetof(boom_foley_options, prompt) == 8);
static_assert(offsetof(boom_foley_options, negative_prompt) == 16);
static_assert(offsetof(boom_foley_options, duration) == 24);
static_assert(offsetof(boom_foley_options, seed) == 32);
static_assert(offsetof(boom_foley_options, num_steps) == 40);
static_assert(offsetof(boom_foley_options, cfg_strength) == 44);
static_assert(sizeof(boom_foley_options) == 48);

static_assert(offsetof(boom_foley_video, struct_size) == 0);
static_assert(offsetof(boom_foley_video, rgb) == 8);
static_assert(offsetof(boom_foley_video, width) == 16);
static_assert(offsetof(boom_foley_video, height) == 20);
static_assert(offsetof(boom_foley_video, num_frames) == 24);
static_assert(offsetof(boom_foley_video, frame_times) == 32);
static_assert(sizeof(boom_foley_video) == 40);

static_assert(offsetof(boom_foley_stats, struct_size) == 0);
static_assert(offsetof(boom_foley_stats, seconds) == 8);
static_assert(offsetof(boom_foley_stats, peak_device_bytes) == 16);
static_assert(offsetof(boom_foley_stats, sample_rate) == 24);
static_assert(offsetof(boom_foley_stats, cuda) == 28);
static_assert(offsetof(boom_foley_stats, samples) == 32);
static_assert(sizeof(boom_foley_stats) == 40);

struct boom_foley_model {
  std::unique_ptr<sonicboom::mm::Foley> foley;
  std::mutex mu;
};

namespace {

boom_status fail_arg(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "invalid argument");
  return BOOM_ERR_INTERNAL;
}

boom_status fail_unsupported(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME,
            "SonicBoom was built without CUDA; Foley synthesis needs the CUDA "
            "build");
  return BOOM_ERR_UNSUPPORTED;
}

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

boom_status fail_runtime(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
  return BOOM_ERR_RUNTIME;
}

bool write_wav(const std::string &path, const std::vector<float> &x,
               int sample_rate) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  const uint32_t data_bytes = static_cast<uint32_t>(x.size() * 2);
  const uint32_t rate = static_cast<uint32_t>(sample_rate);
  const uint32_t byte_rate = rate * 2;
  auto u32 = [&](uint32_t v) {
    const char b[4] = {char(v & 0xff), char((v >> 8) & 0xff),
                       char((v >> 16) & 0xff), char((v >> 24) & 0xff)};
    f.write(b, 4);
  };
  auto u16 = [&](uint16_t v) {
    const char b[2] = {char(v & 0xff), char((v >> 8) & 0xff)};
    f.write(b, 2);
  };
  f.write("RIFF", 4);
  u32(36 + data_bytes);
  f.write("WAVEfmt ", 8);
  u32(16);
  u16(1);
  u16(1);
  u32(rate);
  u32(byte_rate);
  u16(2);
  u16(16);
  f.write("data", 4);
  u32(data_bytes);
  for (const float v : x) {
    const float c = std::max(-1.0f, std::min(1.0f, v));
    u16(static_cast<uint16_t>(
        static_cast<int16_t>(std::lrintf(c * 32767.0f))));
  }
  return static_cast<bool>(f);
}

}  // namespace

boom_status boom_foley_model_load(const char *dir,
                                  boom_foley_model **model_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model_out == nullptr) return BOOM_ERR_INTERNAL;
        *model_out = nullptr;
        if (dir == nullptr || dir[0] == '\0')
          return fail_binding(err_out,
                              "foley model directory must not be empty");
        if (!BOOM_BUILD_CUDA_ENABLED) return fail_unsupported(err_out);
        auto loaded = sonicboom::mm::Foley::load(dir);
        if (!loaded) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, loaded.error().c_str());
          return BOOM_ERR_UNSUPPORTED;
        }
        auto model = std::make_unique<boom_foley_model>();
        model->foley = std::move(*loaded);
        *model_out = model.release();
        return BOOM_OK;
      },
      err_out);
}

void boom_foley_model_free(boom_foley_model *model) {
  if (!model) return;
  delete model;
}

int boom_foley_model_sample_rate(const boom_foley_model *model) {
  if (!model || !model->foley) return 0;
  return model->foley->sample_rate();
}

boom_status boom_foley_generate_wav(boom_foley_model *model,
                                    const boom_foley_video *video,
                                    const boom_foley_options *options,
                                    const char *wav_path,
                                    boom_foley_stats *stats,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || wav_path == nullptr) return fail_arg(err_out);
        if (wav_path[0] == '\0')
          return fail_binding(err_out, "wav_path must not be empty");
        if (!BOOM_BUILD_CUDA_ENABLED) return fail_unsupported(err_out);
        if (stats != nullptr &&
            stats->struct_size < sizeof(boom_foley_stats))
          return fail_binding(err_out,
                              "boom_foley_stats.struct_size is too small");

        sonicboom::mm::FoleyOptions opts;
        if (options != nullptr) {
          if (options->struct_size < sizeof(size_t))
            return fail_binding(err_out,
                                "boom_foley_options.struct_size is too small");
#define BOOM_FOLEY_OPT_READ(field)                                         \
  if (options->struct_size >=                                             \
      offsetof(boom_foley_options, field) + sizeof(options->field))        \
    opts.field = options->field;
          BOOM_FOLEY_OPT_READ(duration);
          BOOM_FOLEY_OPT_READ(seed);
          BOOM_FOLEY_OPT_READ(num_steps);
          BOOM_FOLEY_OPT_READ(cfg_strength);
#undef BOOM_FOLEY_OPT_READ
          if (options->struct_size >=
              offsetof(boom_foley_options, prompt) +
                  sizeof(options->prompt)) {
            if (options->prompt != nullptr) opts.prompt = options->prompt;
          }
          if (options->struct_size >=
              offsetof(boom_foley_options, negative_prompt) +
                  sizeof(options->negative_prompt)) {
            if (options->negative_prompt != nullptr)
              opts.negative_prompt = options->negative_prompt;
          }
        }
        if (!std::isfinite(opts.duration))
          return fail_binding(err_out, "foley duration must be finite");
        if (!std::isfinite(opts.cfg_strength) || opts.cfg_strength < 0.0f)
          return fail_binding(err_out,
                              "foley cfg_strength must be finite and >= 0");
        if (opts.num_steps < 1 || opts.num_steps > 256)
          return fail_binding(err_out,
                              "foley num_steps must be in [1, 256]");

        sonicboom::mm::FoleyVideo vdata;
        const sonicboom::mm::FoleyVideo *vptr = nullptr;
        if (video != nullptr) {
          if (video->struct_size < sizeof(size_t))
            return fail_binding(err_out,
                                "boom_foley_video.struct_size is too small");
          const uint8_t *rgb = video->rgb;
          uint32_t width = video->width;
          uint32_t height = video->height;
          uint32_t num_frames = video->num_frames;
          const double *frame_times = nullptr;
          if (video->struct_size >=
              offsetof(boom_foley_video, frame_times) +
                  sizeof(video->frame_times))
            frame_times = video->frame_times;
          if (width == 0 || height == 0 || num_frames == 0 ||
              rgb == nullptr)
            return fail_binding(
                err_out,
                "foley video needs non-empty rgb, width, height and "
                "num_frames");
          const size_t frame_bytes =
              size_t(width) * size_t(height) * size_t(3);
          if (frame_bytes / width / 3 != height)
            return fail_binding(err_out, "foley video frame size overflow");
          if (frame_bytes > std::numeric_limits<size_t>::max() / num_frames)
            return fail_binding(err_out, "foley video byte size overflow");
          vdata.rgb = rgb;
          vdata.width = static_cast<int>(width);
          vdata.height = static_cast<int>(height);
          vdata.num_frames = static_cast<int>(num_frames);
          vdata.frame_times = frame_times;
          vptr = &vdata;
        }

        std::vector<float> wav;
        sonicboom::mm::FoleyStats st;
        {
          std::lock_guard<std::mutex> lk(model->mu);
          auto res = model->foley->generate(opts, vptr, &st);
          if (!res) return fail_runtime(err_out, res.error());
          wav = std::move(*res);
        }
        const int rate = model->foley->sample_rate();
        if (!write_wav(wav_path, wav, rate))
          return fail_runtime(err_out,
                              "cannot write " + std::string(wav_path));
        if (stats != nullptr) {
          stats->seconds = st.seconds;
          stats->peak_device_bytes = st.peak_device_bytes;
          stats->sample_rate = static_cast<uint32_t>(rate);
          stats->cuda = st.cuda ? 1u : 0u;
          stats->samples = static_cast<uint64_t>(wav.size());
        }
        return BOOM_OK;
      },
      err_out);
}
