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

// Video generation through the stable C ABI (boom_video_*): the
// Wan2.2-TI2V-5B pipeline (text-to-video and image-to-video), a request
// struct, progress/cancellation, RGB HWC frame output and statistics. All C++
// failures are folded into boom_status/boom_error; no C++ type crosses the
// boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/plan.h>
#include <sonicboom/model/wan_pipeline.h>

#include "capi_private.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

namespace {

namespace wan = sonicboom::wan;

}  // namespace

struct boom_video_model {
  // Device-resource owner (see <sonicboom/model/plan.h>). Declared first so
  // it is destroyed last: the pipeline releases its resident tiles, then the
  // owner returns whatever else the load and generations allocated.
  struct OwnerRelease {
    uint64_t owner;
    ~OwnerRelease() { sonicboom::model::release_device_owner(owner); }
  };
  OwnerRelease owner{sonicboom::model::device_owner_create()};
  std::filesystem::path root;
  std::unique_ptr<wan::WanPipeline> pipeline;
  // Handle lifetime guard, the counterpart of boom_image_model's: a
  // generation holds a reference; free waits for the references before
  // destroying the pipeline.
  uint32_t refs = 0;
};

namespace {

std::mutex g_video_models_mu;
std::condition_variable g_video_models_cv;
std::unordered_set<boom_video_model *> g_video_models;

class VideoModelRef {
 public:
  explicit VideoModelRef(const boom_video_model *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(g_video_models_mu);
    auto it = g_video_models.find(const_cast<boom_video_model *>(h));
    if (it == g_video_models.end()) return;
    ++(*it)->refs;
    h_ = *it;
  }
  ~VideoModelRef() {
    if (!h_) return;
    std::lock_guard<std::mutex> lk(g_video_models_mu);
    if (--h_->refs == 0) g_video_models_cv.notify_all();
  }
  VideoModelRef(const VideoModelRef &) = delete;
  VideoModelRef &operator=(const VideoModelRef &) = delete;
  explicit operator bool() const { return h_ != nullptr; }
  boom_video_model *operator->() const { return h_; }

 private:
  boom_video_model *h_ = nullptr;
};

boom_status fail_freed_video(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "video model is freed");
  return BOOM_ERR_INTERNAL;
}

// A field of a versioned request struct: read only when struct_size covers it.
template <typename T>
T field(const boom_video_request *req, size_t offset, T fallback) {
  if (req->struct_size >= offset + sizeof(T)) {
    T value;
    std::memcpy(static_cast<void *>(&value),
                reinterpret_cast<const uint8_t *>(req) + offset, sizeof(T));
    return value;
  }
  return fallback;
}

boom_status cancelled(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_CANCELLED, "video generation cancelled");
  return BOOM_ERR_CANCELLED;
}

}  // namespace

// --- Model -----------------------------------------------------------------

namespace {

boom_status load_video_model_common(const char *dir, const char *lora_high_path,
                                    const char *lora_low_path, float lora_scale,
                                    boom_video_model **out,
                                    boom_error **err_out,
                                    bool low_noise_only = false) {
  return guard(
      [&]() -> boom_status {
        if (out == nullptr || dir == nullptr || dir[0] == '\0')
          return BOOM_ERR_INTERNAL;
        *out = nullptr;
        const std::filesystem::path root(dir);
        auto model = std::make_unique<boom_video_model>();
        model->root = root;
        sonicboom::model::DeviceOwnerScope owner_scope(model->owner.owner);
        wan::WanLoraSpec lora_high, lora_low;
        const wan::WanLoraSpec *high_ptr = nullptr;
        const wan::WanLoraSpec *low_ptr = nullptr;
        if (lora_high_path != nullptr) {
          lora_high.path = std::filesystem::path(lora_high_path);
          lora_high.scale = lora_scale;
          high_ptr = &lora_high;
        }
        if (lora_low_path != nullptr) {
          lora_low.path = std::filesystem::path(lora_low_path);
          lora_low.scale = lora_scale;
          low_ptr = &lora_low;
        }
        auto pipeline = wan::WanPipeline::load(
            root, /*with_text=*/true, /*use_cuda=*/true, {}, high_ptr, low_ptr,
            low_noise_only);
        if (!pipeline) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, pipeline.error().c_str());
          return BOOM_ERR_UNSUPPORTED;
        }
        model->pipeline = std::move(*pipeline);
        boom_video_model *h = model.release();
        {
          std::lock_guard<std::mutex> lk(g_video_models_mu);
          g_video_models.insert(h);
        }
        *out = h;
        return BOOM_OK;
      },
      err_out);
}

}  // namespace

boom_status boom_video_model_load(const char *dir, boom_video_model **out,
                                  boom_error **err_out) {
  return load_video_model_common(dir, nullptr, nullptr, 1.0f, out, err_out);
}

boom_status boom_video_model_load_lora(const char *dir, const char *lora_path,
                                       float lora_scale,
                                       boom_video_model **out,
                                       boom_error **err_out) {
  if (lora_path == nullptr || lora_path[0] == '\0' ||
      !std::isfinite(lora_scale)) {
    set_error(err_out, BOOM_ERRKIND_BINDING,
              "lora_path must not be empty and lora_scale must be finite");
    return BOOM_ERR_BINDING;
  }
  return load_video_model_common(dir, lora_path, nullptr, lora_scale, out,
                                 err_out);
}

boom_status boom_video_model_load_loras(const char *dir,
                                        const char *lora_high_path,
                                        const char *lora_low_path,
                                        float lora_scale,
                                        boom_video_model **out,
                                        boom_error **err_out) {
  if (lora_high_path == nullptr || lora_high_path[0] == '\0' ||
      lora_low_path == nullptr || lora_low_path[0] == '\0' ||
      !std::isfinite(lora_scale)) {
    set_error(err_out, BOOM_ERRKIND_BINDING,
              "lora_high_path and lora_low_path must not be empty and "
              "lora_scale must be finite");
    return BOOM_ERR_BINDING;
  }
  return load_video_model_common(dir, lora_high_path, lora_low_path,
                                 lora_scale, out, err_out);
}

boom_status boom_video_model_load_refine(const char *dir,
                                         const char *lora_path,
                                         float lora_scale,
                                         boom_video_model **out,
                                         boom_error **err_out) {
  if (!std::isfinite(lora_scale)) {
    set_error(err_out, BOOM_ERRKIND_BINDING, "lora_scale must be finite");
    return BOOM_ERR_BINDING;
  }
  const char *lora =
      (lora_path != nullptr && lora_path[0] != '\0') ? lora_path : nullptr;
  return load_video_model_common(dir, lora, nullptr, lora_scale, out, err_out,
                                 /*low_noise_only=*/true);
}

void boom_video_model_free(boom_video_model *model) {
  if (!model) return;
  {
    std::unique_lock<std::mutex> lk(g_video_models_mu);
    auto it = g_video_models.find(model);
    if (it == g_video_models.end()) return;  // already freed
    g_video_models.erase(it);
    g_video_models_cv.wait(lk, [&] { return model->refs == 0; });
  }
  delete model;
}

boom_status boom_video_model_arch(const boom_video_model *model, char *out,
                                  size_t cap, size_t *len_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || len_out == nullptr) return BOOM_ERR_INTERNAL;
        VideoModelRef ref(model);
        if (!ref) return fail_freed_video(err_out);
        const char *arch = ref->pipeline ? ref->pipeline->arch() : "";
        const size_t needed = std::strlen(arch);
        *len_out = needed;
        if (out == nullptr || cap <= needed) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "the buffer is too small for the architecture name");
          return BOOM_ERR_BINDING;
        }
        std::memcpy(out, arch, needed + 1);
        return BOOM_OK;
      },
      err_out);
}

// --- Generation ------------------------------------------------------------

boom_status boom_video_generate(boom_video_model *model,
                                const boom_video_request *req,
                                boom_video_progress_cb cb, void *user,
                                uint8_t *rgb_out, size_t cap, size_t *bytes_out,
                                uint32_t *out_width, uint32_t *out_height,
                                uint32_t *out_frames,
                                boom_video_stats *stats_out,
                                boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || req == nullptr || bytes_out == nullptr)
          return BOOM_ERR_INTERNAL;
        VideoModelRef ref(model);
        if (!ref) return fail_freed_video(err_out);
        sonicboom::model::DeviceOwnerScope owner_scope(model->owner.owner);

        const char *prompt =
            field<const char *>(req, offsetof(boom_video_request, prompt),
                                nullptr);
        const char *negative =
            field<const char *>(req, offsetof(boom_video_request,
                                              negative_prompt),
                                nullptr);
        const uint8_t *image_rgb =
            field<const uint8_t *>(req, offsetof(boom_video_request, image_rgb),
                                   nullptr);
        const auto image_width =
            field<uint32_t>(req, offsetof(boom_video_request, image_width), 0);
        const auto image_height =
            field<uint32_t>(req, offsetof(boom_video_request, image_height), 0);
        const auto width =
            field<uint32_t>(req, offsetof(boom_video_request, width), 0);
        const auto height =
            field<uint32_t>(req, offsetof(boom_video_request, height), 0);
        const auto frames =
            field<uint32_t>(req, offsetof(boom_video_request, frames), 0);
        const auto steps =
            field<uint32_t>(req, offsetof(boom_video_request, steps), 0);
        const auto guide =
            field<float>(req, offsetof(boom_video_request, guide_scale), 5.0f);
        const auto shift =
            field<float>(req, offsetof(boom_video_request, shift), 5.0f);
        const auto seed =
            field<uint64_t>(req, offsetof(boom_video_request, seed), 0);
        const uint8_t *refine_rgb =
            field<const uint8_t *>(req, offsetof(boom_video_request,
                                                 refine_rgb),
                                   nullptr);
        const auto refine_width =
            field<uint32_t>(req, offsetof(boom_video_request, refine_width),
                            0);
        const auto refine_height =
            field<uint32_t>(req, offsetof(boom_video_request, refine_height),
                            0);
        const auto refine_frames =
            field<uint32_t>(req, offsetof(boom_video_request, refine_frames),
                            0);
        const auto strength =
            field<float>(req, offsetof(boom_video_request, strength), 0.45f);

        if (prompt == nullptr) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "prompt must not be NULL");
          return BOOM_ERR_BINDING;
        }
        if (width == 0 || height == 0) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "width and height must be positive");
          return BOOM_ERR_BINDING;
        }
        if (frames < 1 || (frames - 1) % 4 != 0) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "frames must be >= 1 and 1 mod 4");
          return BOOM_ERR_BINDING;
        }
        if (steps < 1) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "steps must be >= 1");
          return BOOM_ERR_BINDING;
        }
        if (!std::isfinite(guide)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "guide_scale must be finite");
          return BOOM_ERR_BINDING;
        }
        if (!std::isfinite(shift) || shift <= 0.0f) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "shift must be finite and positive");
          return BOOM_ERR_BINDING;
        }
        if (stats_out != nullptr &&
            stats_out->struct_size < sizeof(boom_video_stats)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "stats struct_size is too small");
          return BOOM_ERR_BINDING;
        }

        if (!std::isfinite(strength) || strength <= 0.0f || strength > 1.0f) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "strength must be finite and in (0, 1]");
          return BOOM_ERR_BINDING;
        }
        const bool refine = refine_rgb != nullptr;
        if (refine && (image_rgb != nullptr || refine_width == 0 ||
                       refine_height == 0 || refine_frames != frames)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "refine_rgb requires positive refine dimensions, "
                    "refine_frames == frames, and excludes image_rgb");
          return BOOM_ERR_BINDING;
        }

        const bool i2v = image_rgb != nullptr;
        int64_t out_w = static_cast<int64_t>(width);
        int64_t out_h = static_cast<int64_t>(height);
        if (i2v) {
          if (image_width == 0 || image_height == 0) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "image_width and image_height must be positive for I2V");
            return BOOM_ERR_BINDING;
          }
          const auto &dc = model->pipeline->dit_config();
          const int64_t scale = model->pipeline->spatial_scale();
          const int64_t dw = dc.patch_w * scale;
          const int64_t dh = dc.patch_h * scale;
          int64_t ow = 0, oh = 0;
          if (model->pipeline->uses_i2v_a14b() && width > 0 && height > 0 &&
              width % dw == 0 && height % dh == 0) {
            ow = static_cast<int64_t>(width);
            oh = static_cast<int64_t>(height);
          } else {
            const auto best = wan::wan_best_output_size(
                static_cast<int64_t>(image_width),
                static_cast<int64_t>(image_height), dw, dh,
                static_cast<int64_t>(width) * height);
            ow = best.first;
            oh = best.second;
          }
          if (ow <= 0 || oh <= 0 || ow % dw != 0 || oh % dh != 0) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "I2V output geometry is invalid for the requested area");
            return BOOM_ERR_BINDING;
          }
          out_w = ow;
          out_h = oh;
        } else {
          const auto &dc = model->pipeline->dit_config();
          const int64_t scale = model->pipeline->spatial_scale();
          const int64_t dw = dc.patch_w * scale;
          const int64_t dh = dc.patch_h * scale;
          if (width % dw != 0 || height % dh != 0) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "width and height must be multiples of the model token "
                      "stride for T2V");
            return BOOM_ERR_BINDING;
          }
        }

        // Two-call sizing: the output geometry and byte count are known from
        // the request and the loaded model, before any device work.
        if (out_w > std::numeric_limits<uint32_t>::max() ||
            out_h > std::numeric_limits<uint32_t>::max()) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "output size overflow");
          return BOOM_ERR_INTERNAL;
        }
        const size_t frame_bytes = static_cast<size_t>(out_w) *
                                   static_cast<size_t>(out_h) * 3u;
        if (frame_bytes / static_cast<size_t>(out_h) / 3u !=
                static_cast<size_t>(out_w) ||
            frame_bytes > std::numeric_limits<size_t>::max() / frames) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "video buffer size overflow");
          return BOOM_ERR_BINDING;
        }
        const size_t needed = frame_bytes * static_cast<size_t>(frames);
        *bytes_out = needed;
        if (out_width) *out_width = static_cast<uint32_t>(out_w);
        if (out_height) *out_height = static_cast<uint32_t>(out_h);
        if (out_frames) *out_frames = frames;
        if (rgb_out == nullptr || cap < needed) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "rgb_out is NULL or too small; *bytes_out has the needed "
                    "byte count");
          return BOOM_ERR_BINDING;
        }

        wan::WanPipelineConfig cfg;
        cfg.frame_num = frames;
        cfg.height = out_h;
        cfg.width = out_w;
        cfg.steps = steps;
        cfg.shift = shift;
        cfg.guide_scale = guide;
        cfg.seed = seed;
        cfg.max_area = static_cast<int64_t>(width) * height;
        if (negative != nullptr) cfg.negative_prompt = negative;

        wan::WanProgress progress;
        bool was_cancelled = false;
        if (cb != nullptr) {
          progress = [&](int64_t step, int64_t total) -> bool {
            if (cb(user, static_cast<uint32_t>(step),
                   static_cast<uint32_t>(total)) != 0) {
              was_cancelled = true;
              return false;
            }
            return true;
          };
        }

        wan::WanSampleStats st{};
        std::expected<wan::WanVideo, std::string> result =
            std::unexpected(std::string("image conversion failed"));
        if (refine) {
          const size_t pixels =
              static_cast<size_t>(refine_width) * refine_height;
          if (pixels / refine_height != refine_width ||
              pixels > std::numeric_limits<size_t>::max() / 3u ||
              pixels * 3u >
                  std::numeric_limits<size_t>::max() / refine_frames) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "refine input size overflow");
            return BOOM_ERR_BINDING;
          }
          wan::WanVideo input;
          input.channels = 3;
          input.frames = refine_frames;
          input.height = refine_height;
          input.width = refine_width;
          input.values.resize(pixels * 3u * refine_frames);
          const size_t channel_stride =
              static_cast<size_t>(refine_frames) * pixels;
          for (uint32_t f = 0; f < refine_frames; ++f) {
            const size_t frame_base = static_cast<size_t>(f) * pixels;
            for (size_t i = 0; i < pixels; ++i) {
              const uint8_t *px =
                  refine_rgb + (frame_base + i) * 3u;
              for (int c = 0; c < 3; ++c) {
                input.values[static_cast<size_t>(c) * channel_stride +
                             frame_base + i] =
                    static_cast<float>(px[c]) / 255.0f * 2.0f - 1.0f;
              }
            }
          }
          result = model->pipeline->refine(prompt, input, cfg, strength, &st,
                                           progress);
        } else if (!i2v) {
          result = model->pipeline->t2v(prompt, cfg, &st, progress);
        } else {
          const size_t pixels =
              static_cast<size_t>(image_width) * image_height;
          if (image_width == 0 || image_height == 0 ||
              pixels / image_height != image_width ||
              pixels > std::numeric_limits<size_t>::max() / 3u) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "input image size overflow");
            return BOOM_ERR_BINDING;
          }
          wan::WanImage image;
          image.channels = 3;
          image.height = image_height;
          image.width = image_width;
          image.values.resize(pixels * 3);
          for (int64_t c = 0; c < 3; ++c) {
            for (size_t i = 0; i < pixels; ++i) {
              image.values[static_cast<size_t>(c) * pixels + i] =
                  static_cast<float>(image_rgb[i * 3 + static_cast<size_t>(c)]) /
                      255.0f * 2.0f - 1.0f;
            }
          }
          result = model->pipeline->i2v(prompt, image, cfg, &st, progress);
        }
        if (!result) {
          if (was_cancelled || result.error() == "cancelled")
            return cancelled(err_out);
          set_error(err_out, BOOM_ERRKIND_RUNTIME, result.error().c_str());
          return BOOM_ERR_RUNTIME;
        }
        const auto &video = *result;
        if (video.channels != 3 ||
            video.frames != static_cast<int64_t>(frames) ||
            video.height != out_h || video.width != out_w ||
            static_cast<int64_t>(video.values.size()) !=
                video.channels * video.frames * video.height * video.width) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "decoded video does not match the requested geometry");
          return BOOM_ERR_INTERNAL;
        }

        // [-1, 1] CHW frame-major floats -> uint8 RGB HWC per frame: clamp,
        // scale, round.
        const size_t plane = static_cast<size_t>(out_w) * out_h;
        const size_t channel_stride =
            static_cast<size_t>(frames) * plane;
        const size_t frame_stride = plane;
        for (size_t f = 0; f < frames; ++f) {
          uint8_t *dst = rgb_out + f * frame_bytes;
          for (size_t y = 0; y < static_cast<size_t>(out_h); ++y) {
            for (size_t x = 0; x < static_cast<size_t>(out_w); ++x) {
              uint8_t *px = dst +
                            (y * static_cast<size_t>(out_w) + x) * 3u;
              for (int64_t c = 0; c < 3; ++c) {
                const float v = video.values[static_cast<size_t>(c) *
                                                 channel_stride +
                                             f * frame_stride + y *
                                                 static_cast<size_t>(out_w) +
                                             x];
                const float t = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f);
                px[c] = static_cast<uint8_t>(std::lrintf(t * 255.0f));
              }
            }
          }
        }
        *bytes_out = needed;
        if (stats_out != nullptr) {
          stats_out->width = static_cast<uint32_t>(out_w);
          stats_out->height = static_cast<uint32_t>(out_h);
          stats_out->frames = frames;
          stats_out->clo = st.clo ? 1u : 0u;
          stats_out->forwards = st.forwards;
          stats_out->node_dispatches = st.node_dispatches;
          stats_out->vae_tile_count = st.vae_tile_count;
          stats_out->vae_peak_device_bytes = st.vae_peak_device_bytes;
          stats_out->text_seconds = st.text_seconds;
          stats_out->sample_seconds = st.sample_seconds;
          stats_out->decode_seconds = st.decode_seconds;
        }
        return BOOM_OK;
      },
      err_out);
}
