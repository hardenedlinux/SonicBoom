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

// Music generation (Looped Transformer planner + Flow-Matching DiT + 48 kHz
// stereo iSTFT decoder) through the stable C ABI (boom_music_*): opaque
// session handle, versioned config/request/stats structs, streaming PCM
// callback and WAV file output. No C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/music_pipeline.h>

#include "capi_private.h"
#include "model/weight_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#ifndef BOOM_BUILD_CUDA_ENABLED
#define BOOM_BUILD_CUDA_ENABLED 0
#endif
#ifndef BOOM_BUILD_VULKAN_ENABLED
#define BOOM_BUILD_VULKAN_ENABLED 0
#endif

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;
using sonicboom::model::MusicAudioBackend;
using sonicboom::model::MusicGenStats;
using sonicboom::model::MusicOdeSolver;
using sonicboom::model::MusicPipeline;
using sonicboom::model::MusicPipelineConfig;
using sonicboom::model::MusicRequest;

// Keep the native layouts in sync with the Guile FFI bytevector builders
// (music.scm) and the C tests. x86-64 SysV layout.
static_assert(offsetof(boom_music_config_t, struct_size) == 0);
static_assert(offsetof(boom_music_config_t, model_dir) == 8);
static_assert(offsetof(boom_music_config_t, synthetic_seed) == 16);
static_assert(offsetof(boom_music_config_t, backend) == 24);
static_assert(offsetof(boom_music_config_t, synthetic_smoke) == 28);
static_assert(offsetof(boom_music_config_t, passes) == 32);
static_assert(offsetof(boom_music_config_t, steps) == 36);
static_assert(offsetof(boom_music_config_t, cfg_strength) == 40);
static_assert(offsetof(boom_music_config_t, solver) == 44);
static_assert(offsetof(boom_music_config_t, real_shape) == 48);
static_assert(offsetof(boom_music_config_t, reserved) == 52);
static_assert(sizeof(boom_music_config_t) == 56);

static_assert(offsetof(boom_music_request_t, struct_size) == 0);
static_assert(offsetof(boom_music_request_t, prompt) == 8);
static_assert(offsetof(boom_music_request_t, lyrics) == 16);
static_assert(offsetof(boom_music_request_t, abc) == 24);
static_assert(offsetof(boom_music_request_t, negative_prompt) == 32);
static_assert(offsetof(boom_music_request_t, duration_sec) == 40);
static_assert(offsetof(boom_music_request_t, seed) == 48);
static_assert(offsetof(boom_music_request_t, steps) == 56);
static_assert(offsetof(boom_music_request_t, cfg_strength) == 60);
static_assert(offsetof(boom_music_request_t, solver) == 64);
static_assert(offsetof(boom_music_request_t, reserved) == 68);
static_assert(sizeof(boom_music_request_t) == 72);

static_assert(offsetof(boom_music_stats_t, struct_size) == 0);
static_assert(offsetof(boom_music_stats_t, ttfa_ms) == 8);
static_assert(offsetof(boom_music_stats_t, total_ms) == 16);
static_assert(offsetof(boom_music_stats_t, audio_duration_s) == 24);
static_assert(offsetof(boom_music_stats_t, rtf) == 32);
static_assert(offsetof(boom_music_stats_t, peak_vram_bytes) == 40);
static_assert(offsetof(boom_music_stats_t, sample_frames) == 48);
static_assert(offsetof(boom_music_stats_t, loop_passes) == 56);
static_assert(offsetof(boom_music_stats_t, effective_layers) == 60);
static_assert(offsetof(boom_music_stats_t, physical_layers) == 64);
static_assert(offsetof(boom_music_stats_t, sample_rate) == 68);
static_assert(offsetof(boom_music_stats_t, channels) == 72);
static_assert(offsetof(boom_music_stats_t, backend) == 76);
static_assert(offsetof(boom_music_stats_t, wav_sha256) == 80);
static_assert(offsetof(boom_music_stats_t, reserved) == 145);
static_assert(sizeof(boom_music_stats_t) == 152);

struct boom_music_session {
  std::unique_ptr<MusicPipeline> pipeline;
  mutable std::mutex mu;
  MusicGenStats last;
  std::string wav_sha256;
  bool has_stats = false;
  int32_t default_solver = 1;
};

namespace {

constexpr uint64_t kDefaultSyntheticSeed = 0x6d75736963506970ull;

boom_status fail_arg(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "invalid argument");
  return BOOM_ERR_INTERNAL;
}

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

boom_status fail_weight(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_WEIGHT, msg.c_str());
  return BOOM_ERR_WEIGHT;
}

boom_status fail_runtime(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
  return BOOM_ERR_RUNTIME;
}

boom_status fail_unsupported(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
  return BOOM_ERR_UNSUPPORTED;
}

bool has_field(size_t struct_size, size_t offset, size_t size) {
  return struct_size >= offset + size;
}

MusicAudioBackend map_backend(int32_t backend, std::string *err) {
  switch (backend) {
    case 0:
      return MusicAudioBackend::Cpu;
    case 1:
      return MusicAudioBackend::Cuda;
    case 2:
      return MusicAudioBackend::Vulkan;
    default:
      if (err) *err = "music backend must be 0 (cpu), 1 (cuda) or 2 (vulkan)";
      return MusicAudioBackend::Cpu;
  }
}

bool parse_request(const boom_music_request_t *in, MusicRequest *out,
                   std::string *err) {
  *out = MusicRequest{};
  out->duration_sec = 30.72;
  out->seed = 42;
  out->solver = MusicOdeSolver::Midpoint;
  if (in == nullptr) return true;
  if (in->struct_size < sizeof(size_t)) {
    if (err) *err = "boom_music_request_t.struct_size is too small";
    return false;
  }
  const size_t sz = in->struct_size;
  if (has_field(sz, offsetof(boom_music_request_t, prompt),
                sizeof(in->prompt)) &&
      in->prompt != nullptr)
    out->prompt = in->prompt;
  if (has_field(sz, offsetof(boom_music_request_t, lyrics),
                sizeof(in->lyrics)) &&
      in->lyrics != nullptr)
    out->lyrics = in->lyrics;
  if (has_field(sz, offsetof(boom_music_request_t, abc), sizeof(in->abc)) &&
      in->abc != nullptr)
    out->abc = in->abc;
  if (has_field(sz, offsetof(boom_music_request_t, negative_prompt),
                sizeof(in->negative_prompt)) &&
      in->negative_prompt != nullptr)
    out->negative_prompt = in->negative_prompt;
  if (has_field(sz, offsetof(boom_music_request_t, duration_sec),
                sizeof(in->duration_sec))) {
    const double d = in->duration_sec;
    if (!std::isfinite(d)) {
      if (err) *err = "music duration must be finite";
      return false;
    }
    if (d > 600.0) {
      if (err) *err = "music duration must be <= 600 seconds";
      return false;
    }
    if (d > 0.0) out->duration_sec = d;
  }
  if (has_field(sz, offsetof(boom_music_request_t, seed), sizeof(in->seed)))
    out->seed = in->seed;
  if (has_field(sz, offsetof(boom_music_request_t, steps),
                sizeof(in->steps))) {
    if (in->steps < 0 || in->steps > 256) {
      if (err) *err = "music steps must be in [0, 256]";
      return false;
    }
    out->steps = static_cast<uint32_t>(in->steps);
  }
  if (has_field(sz, offsetof(boom_music_request_t, cfg_strength),
                sizeof(in->cfg_strength))) {
    const float c = in->cfg_strength;
    if (!std::isfinite(c) || c < 0.0f) {
      if (err) *err = "music cfg_strength must be finite and >= 0";
      return false;
    }
    out->cfg_strength = c > 0.0f ? c : -1.0f;
  }
  if (has_field(sz, offsetof(boom_music_request_t, solver),
                sizeof(in->solver))) {
    switch (in->solver) {
      case 0:
        break;  // session default, filled by the caller
      case 1:
        out->solver = MusicOdeSolver::Euler;
        break;
      case 2:
        out->solver = MusicOdeSolver::Midpoint;
        break;
      default:
        if (err) *err = "music request solver must be 0, 1 (euler) or 2 (midpoint)";
        return false;
    }
  }
  return true;
}

void fill_c_stats(const boom_music_session_t &s, boom_music_stats_t *out) {
  std::memset(out, 0, sizeof(*out));
  out->struct_size = sizeof(*out);
  out->ttfa_ms = s.last.ttfa_ms;
  out->total_ms = s.last.total_ms;
  out->audio_duration_s = s.last.audio_duration_s;
  out->rtf = s.last.rtf;
  out->peak_vram_bytes = s.last.peak_vram_bytes;
  out->sample_frames = s.last.sample_frames;
  out->loop_passes = s.last.loop_passes;
  out->effective_layers = s.last.effective_layers;
  out->physical_layers = s.last.physical_layers;
  out->sample_rate = s.last.sample_rate ? s.last.sample_rate : 48000u;
  out->channels = s.last.channels ? s.last.channels : 2u;
  out->backend = static_cast<int32_t>(s.last.backend);
  if (!s.wav_sha256.empty()) {
    const size_t n = std::min(s.wav_sha256.size(), size_t(64));
    std::memcpy(out->wav_sha256, s.wav_sha256.data(), n);
    out->wav_sha256[n] = '\0';
  }
}

}  // namespace

boom_status boom_music_create(const boom_music_config_t *config,
                              boom_music_session_t **session_out,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session_out == nullptr) return fail_arg(err_out);
        *session_out = nullptr;
        if (config == nullptr)
          return fail_binding(err_out,
                              "boom_music_config_t must not be null");
        if (config->struct_size < sizeof(size_t))
          return fail_binding(err_out,
                              "boom_music_config_t.struct_size is too small");
        const size_t sz = config->struct_size;

        std::string model_dir;
        if (has_field(sz, offsetof(boom_music_config_t, model_dir),
                      sizeof(config->model_dir)) &&
            config->model_dir != nullptr)
          model_dir = config->model_dir;
        uint64_t synthetic_seed = kDefaultSyntheticSeed;
        if (has_field(sz, offsetof(boom_music_config_t, synthetic_seed),
                      sizeof(config->synthetic_seed)) &&
            config->synthetic_seed != 0)
          synthetic_seed = config->synthetic_seed;
        int32_t backend_sel = 0;
        if (has_field(sz, offsetof(boom_music_config_t, backend),
                      sizeof(config->backend)))
          backend_sel = config->backend;
        int32_t synthetic = 0;
        if (has_field(sz, offsetof(boom_music_config_t, synthetic_smoke),
                      sizeof(config->synthetic_smoke)))
          synthetic = config->synthetic_smoke;
        int32_t passes = 2;
        if (has_field(sz, offsetof(boom_music_config_t, passes),
                      sizeof(config->passes)))
          passes = config->passes;
        int32_t steps = 16;
        if (has_field(sz, offsetof(boom_music_config_t, steps),
                      sizeof(config->steps))) {
          if (config->steps < 0 || config->steps > 256)
            return fail_binding(err_out,
                                "music steps must be in [1, 256]");
          if (config->steps > 0) steps = config->steps;
        }
        float cfg_default = 1.0f;
        if (has_field(sz, offsetof(boom_music_config_t, cfg_strength),
                      sizeof(config->cfg_strength))) {
          if (!std::isfinite(config->cfg_strength) ||
              config->cfg_strength < 0.0f)
            return fail_binding(err_out,
                                "music cfg_strength must be finite and >= 0");
          if (config->cfg_strength > 0.0f) cfg_default = config->cfg_strength;
        }
        int32_t solver_sel = 1;
        if (has_field(sz, offsetof(boom_music_config_t, solver),
                      sizeof(config->solver))) {
          if (config->solver != 0 && config->solver != 1)
            return fail_binding(err_out,
                                "music solver must be 0 (euler) or 1 (midpoint)");
          solver_sel = config->solver;
        }
        int32_t real_shape = 0;
        if (has_field(sz, offsetof(boom_music_config_t, real_shape),
                      sizeof(config->real_shape)))
          real_shape = config->real_shape;

        if (passes < 1 || passes > 3)
          return fail_binding(err_out, "music passes must be in {1, 2, 3}");
        if (!synthetic && model_dir.empty())
          return fail_binding(
              err_out,
              "music model_dir is required unless synthetic_smoke is set");
        std::string berr;
        const MusicAudioBackend backend = map_backend(backend_sel, &berr);
        if (!berr.empty()) return fail_binding(err_out, berr);
        if (backend == MusicAudioBackend::Cuda && !BOOM_BUILD_CUDA_ENABLED)
          return fail_unsupported(
              err_out,
              "SonicBoom was built without CUDA; --device cuda is unavailable");
        if (backend == MusicAudioBackend::Vulkan && !BOOM_BUILD_VULKAN_ENABLED)
          return fail_unsupported(
              err_out,
              "SonicBoom was built without Vulkan; --device vulkan is "
              "unavailable");
        if (!sonicboom::model::musicAudioBackendAvailable(backend) ||
            !sonicboom::model::loopedBackendAvailable(
                backend == MusicAudioBackend::Cuda
                    ? sonicboom::model::LoopedBackendKind::Cuda
                    : backend == MusicAudioBackend::Vulkan
                          ? sonicboom::model::LoopedBackendKind::Vulkan
                          : sonicboom::model::LoopedBackendKind::Cpu))
          return fail_unsupported(
              err_out,
              "selected music backend is unavailable on this device");

        MusicPipelineConfig pcfg =
            real_shape ? sonicboom::model::makeMusicRealShapeConfig()
                       : sonicboom::model::makeMusicSmokeConfig();
        pcfg.model_dir = model_dir;
        pcfg.synthetic_weights = synthetic != 0;
        pcfg.synthetic_seed = synthetic_seed;
        pcfg.loop.num_passes = static_cast<uint32_t>(passes);
        pcfg.steps = static_cast<uint32_t>(steps);
        pcfg.cfg_strength = cfg_default;
        pcfg.solver = solver_sel == 0 ? MusicOdeSolver::Euler
                                      : MusicOdeSolver::Midpoint;
        pcfg.backend = backend;

        auto created = MusicPipeline::create(pcfg);
        if (!created) {
          const std::string msg = created.error();
          if (msg.find("unavailable") != std::string::npos)
            return fail_unsupported(err_out, msg);
          return fail_weight(err_out, msg);
        }
        auto session = std::make_unique<boom_music_session>();
        session->pipeline = std::move(*created);
        session->default_solver = solver_sel;
        *session_out = session.release();
        return BOOM_OK;
      },
      err_out);
}

void boom_music_destroy(boom_music_session_t *session) {
  delete session;
}

boom_status boom_music_generate_wav(boom_music_session_t *session,
                                    const boom_music_request_t *request,
                                    const char *out_wav_path,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr || out_wav_path == nullptr)
          return fail_arg(err_out);
        if (out_wav_path[0] == '\0')
          return fail_binding(err_out, "out_wav_path must not be empty");
        MusicRequest req;
        std::string perr;
        if (!parse_request(request, &req, &perr))
          return fail_binding(err_out, perr);
        const bool req_has_solver =
            request != nullptr &&
            has_field(request->struct_size,
                      offsetof(boom_music_request_t, solver),
                      sizeof(request->solver));
        if (!req_has_solver || request->solver == 0)
          req.solver = session->default_solver == 0
                           ? MusicOdeSolver::Euler
                           : MusicOdeSolver::Midpoint;
        std::lock_guard<std::mutex> lk(session->mu);
        MusicGenStats st;
        std::string gerr;
        if (!session->pipeline->generateWav(req, out_wav_path, &st, &gerr))
          return fail_runtime(err_out, gerr);
        std::string sha;
        try {
          sha = sonicboom::model::weight_cache::sha256_file(out_wav_path);
        } catch (...) {
          sha.clear();
        }
        session->last = st;
        session->wav_sha256 = sha;
        session->has_stats = true;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_music_generate_stream(boom_music_session_t *session,
                                       const boom_music_request_t *request,
                                       boom_music_pcm_cb_t cb,
                                       void *user_data,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr) return fail_arg(err_out);
        MusicRequest req;
        std::string perr;
        if (!parse_request(request, &req, &perr))
          return fail_binding(err_out, perr);
        const bool req_has_solver =
            request != nullptr &&
            has_field(request->struct_size,
                      offsetof(boom_music_request_t, solver),
                      sizeof(request->solver));
        if (!req_has_solver || request->solver == 0)
          req.solver = session->default_solver == 0
                           ? MusicOdeSolver::Euler
                           : MusicOdeSolver::Midpoint;
        std::lock_guard<std::mutex> lk(session->mu);
        MusicGenStats st;
        std::string gerr;
        if (!session->pipeline->generate(
                req, cb ? cb : nullptr, user_data, &st, &gerr))
          return fail_runtime(err_out, gerr);
        session->last = st;
        session->wav_sha256.clear();
        session->has_stats = true;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_music_get_stats(const boom_music_session_t *session,
                                 boom_music_stats_t *stats,
                                 boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr || stats == nullptr) return fail_arg(err_out);
        if (stats->struct_size < sizeof(boom_music_stats_t))
          return fail_binding(err_out,
                              "boom_music_stats_t.struct_size is too small");
        std::lock_guard<std::mutex> lk(session->mu);
        fill_c_stats(*session, stats);
        return BOOM_OK;
      },
      err_out);
}
