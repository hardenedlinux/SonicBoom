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

// Background removal through the stable C ABI (boom_matte_*): opaque model
// handle, two-call RGBA output sizing, straight RGBA bytes. All failures are
// folded into boom_status/boom_error; no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/matte.h>

#include "capi_private.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

struct boom_matte_model {
  std::unique_ptr<sonicboom::matte::Matte> matte;
  std::mutex mu;
};

boom_status boom_matte_model_load(const char *dir, boom_matte_model **model_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model_out == nullptr) return BOOM_ERR_INTERNAL;
        *model_out = nullptr;
        if (dir == nullptr || dir[0] == '\0') {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "matte model directory must not be empty");
          return BOOM_ERR_BINDING;
        }
        auto loaded = sonicboom::matte::Matte::load(dir);
        if (!loaded) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, loaded.error().c_str());
          return BOOM_ERR_UNSUPPORTED;
        }
        auto model = std::make_unique<boom_matte_model>();
        model->matte = std::move(*loaded);
        *model_out = model.release();
        return BOOM_OK;
      },
      err_out);
}

void boom_matte_model_free(boom_matte_model *model) {
  if (!model) return;
  delete model;
}

boom_status boom_matte_process(boom_matte_model *model, const uint8_t *rgb,
                               uint32_t width, uint32_t height, float threshold,
                               uint8_t *rgba_out, size_t cap, size_t *bytes_out,
                               boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || bytes_out == nullptr) return BOOM_ERR_INTERNAL;
        if (width == 0 || height == 0 || rgb == nullptr) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "matte input image must be non-empty");
          return BOOM_ERR_INTERNAL;
        }
        if (!std::isfinite(threshold) || threshold < 0.0f || threshold >= 1.0f) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "matte threshold must be finite and in [0, 1)");
          return BOOM_ERR_BINDING;
        }
        const size_t pixels = size_t(width) * size_t(height);
        if (pixels / width != height) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "matte image size overflow");
          return BOOM_ERR_BINDING;
        }
        const size_t need = pixels * 4;
        *bytes_out = need;
        if (rgba_out == nullptr || cap < need) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "matte output buffer too small (see *bytes_out)");
          return BOOM_ERR_BINDING;
        }
        std::vector<float> alpha;
        {
          std::lock_guard<std::mutex> lk(model->mu);
          auto res = model->matte->alpha(rgb, int(width), int(height), threshold);
          if (!res) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, res.error().c_str());
            return BOOM_ERR_RUNTIME;
          }
          alpha = std::move(*res);
        }
        for (size_t i = 0; i < pixels; ++i) {
          float a = alpha[i];
          if (!(a > 0.0f)) a = 0.0f;
          if (a > 1.0f) a = 1.0f;
          const uint8_t av = uint8_t(std::lround(double(a) * 255.0));
          rgba_out[i * 4 + 0] = rgb[i * 3 + 0];
          rgba_out[i * 4 + 1] = rgb[i * 3 + 1];
          rgba_out[i * 4 + 2] = rgb[i * 3 + 2];
          rgba_out[i * 4 + 3] = av;
        }
        return BOOM_OK;
      },
      err_out);
}
