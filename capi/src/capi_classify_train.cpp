// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Multi-head XLM-R classification LoRA training through the stable C ABI
// (boom_classify_train_run). All failures are folded into boom_status /
// boom_error; no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/classify_train.h>

#include "capi_private.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

// Keep the native layouts in sync with the Guile FFI bytevector builder
// (cli/train.scm). x86-64 SysV layout.
static_assert(offsetof(boom_classify_train_config, struct_size) == 0);
static_assert(offsetof(boom_classify_train_config, model_dir) == 8);
static_assert(offsetof(boom_classify_train_config, labels_path) == 16);
static_assert(offsetof(boom_classify_train_config, train_data) == 24);
static_assert(offsetof(boom_classify_train_config, calib_data) == 32);
static_assert(offsetof(boom_classify_train_config, out_dir) == 40);
static_assert(offsetof(boom_classify_train_config, lora_rank) == 48);
static_assert(offsetof(boom_classify_train_config, lora_alpha) == 56);
static_assert(offsetof(boom_classify_train_config, epochs) == 64);
static_assert(offsetof(boom_classify_train_config, batch_size) == 72);
static_assert(offsetof(boom_classify_train_config, grad_accum) == 80);
static_assert(offsetof(boom_classify_train_config, lr) == 88);
static_assert(offsetof(boom_classify_train_config, weight_decay) == 96);
static_assert(offsetof(boom_classify_train_config, grad_clip) == 104);
static_assert(offsetof(boom_classify_train_config, seed) == 112);
static_assert(offsetof(boom_classify_train_config, max_tokens) == 120);
static_assert(offsetof(boom_classify_train_config, use_cuda) == 128);
static_assert(offsetof(boom_classify_train_config, reserved) == 132);
static_assert(sizeof(boom_classify_train_config) == 136);

static_assert(offsetof(boom_classify_train_stats, struct_size) == 0);
static_assert(offsetof(boom_classify_train_stats, steps) == 8);
static_assert(offsetof(boom_classify_train_stats, micro_steps) == 16);
static_assert(offsetof(boom_classify_train_stats, first_loss) == 24);
static_assert(offsetof(boom_classify_train_stats, final_loss) == 32);
static_assert(offsetof(boom_classify_train_stats, seconds) == 40);
static_assert(offsetof(boom_classify_train_stats, peak_device_bytes) == 48);
static_assert(offsetof(boom_classify_train_stats, cuda) == 56);
static_assert(offsetof(boom_classify_train_stats, reserved) == 60);
static_assert(sizeof(boom_classify_train_stats) == 64);

namespace {

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

}  // namespace

boom_status boom_classify_train_run(const boom_classify_train_config *config,
                                    boom_classify_train_stats *stats,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (config == nullptr) return fail_binding(err_out, "config is NULL");
        if (config->struct_size < sizeof(size_t))
          return fail_binding(
              err_out, "boom_classify_train_config.struct_size is too small");
        if (stats != nullptr &&
            stats->struct_size < sizeof(boom_classify_train_stats))
          return fail_binding(
              err_out, "boom_classify_train_stats.struct_size is too small");

        sonicboom::classify::TrainConfig tc;
#define BOOM_CT_READ_INT(field, dst)                                        \
  if (config->struct_size >=                                               \
      offsetof(boom_classify_train_config, field) + sizeof(config->field)) \
    dst = config->field;
#define BOOM_CT_READ_DBL(field, dst)                                        \
  if (config->struct_size >=                                               \
      offsetof(boom_classify_train_config, field) + sizeof(config->field)) \
    dst = config->field;
        BOOM_CT_READ_INT(lora_rank, tc.lora_rank);
        BOOM_CT_READ_DBL(lora_alpha, tc.lora_alpha);
        BOOM_CT_READ_INT(epochs, tc.epochs);
        BOOM_CT_READ_INT(batch_size, tc.batch_size);
        BOOM_CT_READ_INT(grad_accum, tc.grad_accum);
        BOOM_CT_READ_DBL(lr, tc.lr);
        BOOM_CT_READ_DBL(weight_decay, tc.weight_decay);
        BOOM_CT_READ_DBL(grad_clip, tc.grad_clip);
        BOOM_CT_READ_INT(seed, tc.seed);
        BOOM_CT_READ_INT(max_tokens, tc.max_tokens);
        if (config->struct_size >=
            offsetof(boom_classify_train_config, use_cuda) +
                sizeof(config->use_cuda))
          tc.use_cuda = config->use_cuda != 0;
#undef BOOM_CT_READ_INT
#undef BOOM_CT_READ_DBL
        if (tc.lora_rank <= 0) tc.lora_rank = 8;
        if (tc.lora_alpha <= 0.0) tc.lora_alpha = 16.0;
        if (tc.epochs <= 0) tc.epochs = 3;
        if (tc.batch_size <= 0) tc.batch_size = 4;
        if (tc.grad_accum <= 0) tc.grad_accum = 4;
        if (tc.lr <= 0.0) tc.lr = 2e-4;
        if (tc.weight_decay <= 0.0) tc.weight_decay = 0.01;
        if (tc.grad_clip <= 0.0) tc.grad_clip = 1.0;
        if (tc.seed == 0) tc.seed = 42;
        if (tc.max_tokens < 0) tc.max_tokens = 0;

        auto read_str = [&](size_t off, const char *&ptr) {
          ptr = nullptr;
          if (config->struct_size >= off + sizeof(const char *))
            ptr = *reinterpret_cast<const char *const *>(
                reinterpret_cast<const char *>(config) + off);
        };
        const char *model_dir = nullptr;
        const char *labels_path = nullptr;
        const char *train_data = nullptr;
        const char *calib_data = nullptr;
        const char *out_dir = nullptr;
        read_str(offsetof(boom_classify_train_config, model_dir), model_dir);
        read_str(offsetof(boom_classify_train_config, labels_path),
                 labels_path);
        read_str(offsetof(boom_classify_train_config, train_data), train_data);
        read_str(offsetof(boom_classify_train_config, calib_data), calib_data);
        read_str(offsetof(boom_classify_train_config, out_dir), out_dir);
        if (!model_dir || !model_dir[0])
          return fail_binding(err_out, "model_dir must not be empty");
        if (!train_data || !train_data[0])
          return fail_binding(err_out, "train_data must not be empty");
        if (!out_dir || !out_dir[0])
          return fail_binding(err_out, "out_dir must not be empty");
        if (!std::isfinite(tc.lora_alpha) || !std::isfinite(tc.lr) ||
            !std::isfinite(tc.weight_decay) || !std::isfinite(tc.grad_clip))
          return fail_binding(err_out, "training hyper-parameters must be "
                                       "finite");
        tc.model_dir = model_dir;
        if (labels_path && labels_path[0]) tc.labels_path = labels_path;
        tc.train_data = train_data;
        if (calib_data && calib_data[0]) tc.calib_data = calib_data;
        tc.out_dir = out_dir;
        tc.log = [](const std::string &line) {
          std::fputs(line.c_str(), stdout);
          std::fputc('\n', stdout);
          std::fflush(stdout);
        };

        auto result = sonicboom::classify::run_classify_train(tc);
        if (!result) {
          const std::string &msg = result.error();
          if (tc.use_cuda && msg.find("without CUDA") != std::string::npos) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
            return BOOM_ERR_UNSUPPORTED;
          }
          set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
          return BOOM_ERR_RUNTIME;
        }
        if (stats != nullptr) {
          stats->steps = result->steps;
          stats->micro_steps = result->micro_steps;
          stats->first_loss = result->first_loss;
          stats->final_loss = result->final_loss;
          stats->seconds = result->seconds;
          stats->peak_device_bytes = result->peak_device_bytes;
          stats->cuda = result->cuda ? 1 : 0;
          stats->reserved = 0;
        }
        return BOOM_OK;
      },
      err_out);
}
