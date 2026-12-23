// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Generic multi-head XLM-R classification inference through the stable C ABI
// (boom_classify_*). All failures are folded into boom_status / boom_error;
// no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/classify.h>

#include "capi_private.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <vector>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

// Keep the native layouts in sync with the Guile FFI bytevector builders
// (bindings/guile/scheme/sonicboom/classify.scm). x86-64 SysV layout.
static_assert(offsetof(boom_classify_options, struct_size) == 0);
static_assert(offsetof(boom_classify_options, batch_size) == 8);
static_assert(offsetof(boom_classify_options, top_k) == 16);
static_assert(offsetof(boom_classify_options, max_tokens) == 24);
static_assert(offsetof(boom_classify_options, reserved) == 32);
static_assert(sizeof(boom_classify_options) == 40);

static_assert(offsetof(boom_classify_stats, struct_size) == 0);
static_assert(offsetof(boom_classify_stats, items) == 8);
static_assert(offsetof(boom_classify_stats, peak_device_bytes) == 16);
static_assert(offsetof(boom_classify_stats, seconds) == 24);
static_assert(offsetof(boom_classify_stats, cuda) == 32);
static_assert(offsetof(boom_classify_stats, reserved) == 36);
static_assert(sizeof(boom_classify_stats) == 40);

struct boom_classify_model {
  std::unique_ptr<sonicboom::classify::Classifier> classifier;
};

namespace {

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

bool contains_without_cuda(const std::string &msg) {
  return msg.find("without CUDA") != std::string::npos;
}

void write_f32_le(std::ofstream &out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const char b[4] = {static_cast<char>(u & 0xFFu),
                     static_cast<char>((u >> 8) & 0xFFu),
                     static_cast<char>((u >> 16) & 0xFFu),
                     static_cast<char>((u >> 24) & 0xFFu)};
  out.write(b, 4);
}

}  // namespace

boom_status boom_classify_free_vram(int64_t *free_bytes,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (free_bytes == nullptr)
          return fail_binding(err_out, "free_bytes is NULL");
        auto r = sonicboom::classify::cuda_free_bytes();
        if (!r) {
          const std::string &msg = r.error();
          if (contains_without_cuda(msg)) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
            return BOOM_ERR_UNSUPPORTED;
          }
          set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
          return BOOM_ERR_RUNTIME;
        }
        *free_bytes = *r;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_classify_model_load(const char *model_dir,
                                     const char *labels_path,
                                     int use_cuda,
                                     boom_classify_model **model_out,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model_out == nullptr)
          return fail_binding(err_out, "model_out is NULL");
        *model_out = nullptr;
        if (model_dir == nullptr || !model_dir[0])
          return fail_binding(err_out, "model_dir must not be empty");
        auto loaded = sonicboom::classify::Classifier::load(
            std::filesystem::path(model_dir),
            (labels_path != nullptr && labels_path[0])
                ? std::filesystem::path(labels_path)
                : std::filesystem::path(),
            use_cuda != 0);
        if (!loaded) {
          const std::string &msg = loaded.error();
          if (use_cuda != 0 && contains_without_cuda(msg)) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
            return BOOM_ERR_UNSUPPORTED;
          }
          set_error(err_out, BOOM_ERRKIND_WEIGHT, msg.c_str());
          return BOOM_ERR_WEIGHT;
        }
        auto *handle = new (std::nothrow) boom_classify_model();
        if (handle == nullptr) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
          return BOOM_ERR_INTERNAL;
        }
        handle->classifier = std::move(*loaded);
        *model_out = handle;
        return BOOM_OK;
      },
      err_out);
}

void boom_classify_model_free(boom_classify_model *model) { delete model; }

boom_status boom_classify_run(boom_classify_model *model,
                              const char *input_path,
                              const char *output_path,
                              const char *embed_path,
                              const boom_classify_options *options,
                              boom_classify_stats *stats,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || !model->classifier)
          return fail_binding(err_out, "model is NULL");
        if (input_path == nullptr || !input_path[0])
          return fail_binding(err_out, "input_path must not be empty");
        if (output_path == nullptr || !output_path[0])
          return fail_binding(err_out, "output_path must not be empty");
        if (stats != nullptr &&
            stats->struct_size < sizeof(boom_classify_stats))
          return fail_binding(
              err_out, "boom_classify_stats.struct_size is too small");

        sonicboom::classify::ClassifyOptions co;
        if (options != nullptr) {
          if (options->struct_size < sizeof(size_t))
            return fail_binding(
                err_out, "boom_classify_options.struct_size is too small");
          if (options->struct_size >=
              offsetof(boom_classify_options, batch_size) +
                  sizeof(options->batch_size)) {
            if (options->batch_size < 0)
              return fail_binding(err_out, "batch_size must be >= 0");
            if (options->batch_size > 0) co.batch_size = options->batch_size;
          }
          if (options->struct_size >=
              offsetof(boom_classify_options, top_k) +
                  sizeof(options->top_k)) {
            if (options->top_k < 0)
              return fail_binding(err_out, "top_k must be >= 0");
            if (options->top_k > 0) co.top_k = options->top_k;
          }
          if (options->struct_size >=
              offsetof(boom_classify_options, max_tokens) +
                  sizeof(options->max_tokens)) {
            if (options->max_tokens < 0)
              return fail_binding(err_out, "max_tokens must be >= 0");
            co.max_tokens = options->max_tokens;
          }
        }

        auto items = sonicboom::classify::read_items_jsonl(
            std::filesystem::path(input_path));
        if (!items) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, items.error().c_str());
          return BOOM_ERR_RUNTIME;
        }
        sonicboom::classify::Stats cstats;
        auto results =
            model->classifier->classify(*items, co, stats ? &cstats : nullptr);
        if (!results) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, results.error().c_str());
          return BOOM_ERR_RUNTIME;
        }
        const auto &spec = model->classifier->labels();

        std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    (std::string("cannot open output file ") + output_path)
                        .c_str());
          return BOOM_ERR_RUNTIME;
        }
        for (const auto &res : *results) {
          out << sonicboom::classify::format_result_sexpr(res, spec, co.top_k)
              << '\n';
          if (!out) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME,
                      (std::string("cannot write output file ") + output_path)
                          .c_str());
            return BOOM_ERR_RUNTIME;
          }
        }
        out.flush();
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    (std::string("cannot write output file ") + output_path)
                        .c_str());
          return BOOM_ERR_RUNTIME;
        }
        out.close();

        if (embed_path != nullptr && embed_path[0]) {
          std::ofstream emb(embed_path,
                            std::ios::binary | std::ios::trunc);
          if (!emb) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME,
                      (std::string("cannot open embed file ") + embed_path)
                          .c_str());
            return BOOM_ERR_RUNTIME;
          }
          for (const auto &res : *results) {
            for (float v : res.embedding) write_f32_le(emb, v);
            if (!emb) {
              set_error(err_out, BOOM_ERRKIND_RUNTIME,
                        (std::string("cannot write embed file ") + embed_path)
                            .c_str());
              return BOOM_ERR_RUNTIME;
            }
          }
          emb.flush();
          if (!emb) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME,
                      (std::string("cannot write embed file ") + embed_path)
                          .c_str());
            return BOOM_ERR_RUNTIME;
          }
          emb.close();
        }

        if (stats != nullptr) {
          stats->items = static_cast<int64_t>(results->size());
          stats->peak_device_bytes = cstats.peak_device_bytes;
          stats->seconds = cstats.seconds;
          stats->cuda = cstats.cuda ? 1 : 0;
          stats->reserved = 0;
        }
        return BOOM_OK;
      },
      err_out);
}
