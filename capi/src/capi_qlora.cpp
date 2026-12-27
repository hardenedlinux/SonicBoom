// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// QLoRA fine-tuning of a quantized GGUF base model through the stable C ABI
// (boom_qlora_train_run). All failures are folded into boom_status /
// boom_error; no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/training/qlora.h>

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
static_assert(offsetof(boom_qlora_train_config, struct_size) == 0);
static_assert(offsetof(boom_qlora_train_config, model_path) == 8);
static_assert(offsetof(boom_qlora_train_config, shards_dir) == 16);
static_assert(offsetof(boom_qlora_train_config, save_path) == 24);
static_assert(offsetof(boom_qlora_train_config, save_every_epoch) == 32);
static_assert(offsetof(boom_qlora_train_config, resume_path) == 40);
static_assert(offsetof(boom_qlora_train_config, export_merged) == 48);
static_assert(offsetof(boom_qlora_train_config, export_adapter) == 56);
static_assert(offsetof(boom_qlora_train_config, checkpoint_mode) == 64);
static_assert(offsetof(boom_qlora_train_config, lora_rank) == 72);
static_assert(offsetof(boom_qlora_train_config, lora_alpha) == 80);
static_assert(offsetof(boom_qlora_train_config, epochs) == 88);
static_assert(offsetof(boom_qlora_train_config, max_steps) == 96);
static_assert(offsetof(boom_qlora_train_config, grad_accum) == 104);
static_assert(offsetof(boom_qlora_train_config, lr) == 112);
static_assert(offsetof(boom_qlora_train_config, min_lr) == 120);
static_assert(offsetof(boom_qlora_train_config, warmup_fraction) == 128);
static_assert(offsetof(boom_qlora_train_config, weight_decay) == 136);
static_assert(offsetof(boom_qlora_train_config, grad_clip) == 144);
static_assert(offsetof(boom_qlora_train_config, seed) == 152);
static_assert(offsetof(boom_qlora_train_config, save_every_steps) == 160);
static_assert(offsetof(boom_qlora_train_config, use_cuda) == 168);
static_assert(offsetof(boom_qlora_train_config, backend) == 172);
static_assert(sizeof(boom_qlora_train_config) == 176);

static_assert(offsetof(boom_qlora_train_stats, struct_size) == 0);
static_assert(offsetof(boom_qlora_train_stats, steps) == 8);
static_assert(offsetof(boom_qlora_train_stats, micro_steps) == 16);
static_assert(offsetof(boom_qlora_train_stats, labelled_tokens) == 24);
static_assert(offsetof(boom_qlora_train_stats, first_loss) == 32);
static_assert(offsetof(boom_qlora_train_stats, final_loss) == 40);
static_assert(offsetof(boom_qlora_train_stats, seconds) == 48);
static_assert(offsetof(boom_qlora_train_stats, peak_device_bytes) == 56);
static_assert(offsetof(boom_qlora_train_stats, total_device_bytes) == 64);
static_assert(offsetof(boom_qlora_train_stats, final_step) == 72);
static_assert(offsetof(boom_qlora_train_stats, cuda) == 80);
static_assert(offsetof(boom_qlora_train_stats, backend) == 84);
static_assert(sizeof(boom_qlora_train_stats) == 88);

namespace {

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

}  // namespace

boom_status boom_qlora_train_run(const boom_qlora_train_config *config,
                                 boom_qlora_train_stats *stats,
                                 boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (config == nullptr) return fail_binding(err_out, "config is NULL");
        if (config->struct_size < sizeof(size_t))
          return fail_binding(
              err_out, "boom_qlora_train_config.struct_size is too small");
        if (stats != nullptr &&
            stats->struct_size < sizeof(boom_qlora_train_stats))
          return fail_binding(
              err_out, "boom_qlora_train_stats.struct_size is too small");

        sonicboom::training::QloraConfig tc;
#define BOOM_QT_READ_INT(field, dst)                                        \
  if (config->struct_size >=                                               \
      offsetof(boom_qlora_train_config, field) + sizeof(config->field))    \
    dst = config->field;
#define BOOM_QT_READ_DBL(field, dst)                                        \
  if (config->struct_size >=                                               \
      offsetof(boom_qlora_train_config, field) + sizeof(config->field))    \
    dst = config->field;
        BOOM_QT_READ_INT(lora_rank, tc.lora_rank);
        BOOM_QT_READ_DBL(lora_alpha, tc.lora_alpha);
        BOOM_QT_READ_INT(epochs, tc.epochs);
        BOOM_QT_READ_INT(max_steps, tc.max_steps);
        BOOM_QT_READ_INT(grad_accum, tc.grad_accum);
        BOOM_QT_READ_DBL(lr, tc.lr);
        BOOM_QT_READ_DBL(min_lr, tc.min_lr);
        BOOM_QT_READ_DBL(warmup_fraction, tc.warmup_fraction);
        BOOM_QT_READ_DBL(weight_decay, tc.weight_decay);
        BOOM_QT_READ_DBL(grad_clip, tc.grad_clip);
        BOOM_QT_READ_INT(seed, tc.seed);
        BOOM_QT_READ_INT(save_every_steps, tc.save_every_steps);
        if (config->struct_size >=
            offsetof(boom_qlora_train_config, use_cuda) +
                sizeof(config->use_cuda))
          tc.use_cuda = config->use_cuda != 0;
        if (config->struct_size >=
            offsetof(boom_qlora_train_config, backend) +
                sizeof(config->backend)) {
          switch (config->backend) {
            case 0: tc.backend = ""; break;
            case 1: tc.backend = "auto"; break;
            case 2: tc.backend = "cpu"; break;
            case 3: tc.backend = "cuda"; break;
            case 4: tc.backend = "vulkan"; break;
            default:
              return fail_binding(err_out,
                                  "qlora backend selector must be 0..4");
          }
        }
#undef BOOM_QT_READ_INT
#undef BOOM_QT_READ_DBL
        tc.qlora = true;
        if (tc.lora_rank <= 0) tc.lora_rank = 8;
        if (tc.lora_alpha <= 0.0) tc.lora_alpha = 16.0;
        if (tc.epochs <= 0) tc.epochs = 3;
        if (tc.max_steps < 0) tc.max_steps = 0;
        if (tc.grad_accum <= 0) tc.grad_accum = 8;
        if (tc.lr <= 0.0) tc.lr = 2e-4;
        if (tc.min_lr <= 0.0) tc.min_lr = 1e-5;
        if (tc.warmup_fraction <= 0.0) tc.warmup_fraction = 0.05;
        if (tc.weight_decay <= 0.0) tc.weight_decay = 0.01;
        if (tc.grad_clip <= 0.0) tc.grad_clip = 1.0;
        if (tc.seed == 0) tc.seed = 20261209;
        if (tc.save_every_steps < 0) tc.save_every_steps = 0;

        auto read_str = [&](size_t off, const char *&ptr) {
          ptr = nullptr;
          if (config->struct_size >= off + sizeof(const char *))
            ptr = *reinterpret_cast<const char *const *>(
                reinterpret_cast<const char *>(config) + off);
        };
        const char *model_path = nullptr;
        const char *shards_dir = nullptr;
        const char *save_path = nullptr;
        const char *save_every_epoch = nullptr;
        const char *resume_path = nullptr;
        const char *export_merged = nullptr;
        const char *export_adapter = nullptr;
        const char *checkpoint_mode = nullptr;
        read_str(offsetof(boom_qlora_train_config, model_path), model_path);
        read_str(offsetof(boom_qlora_train_config, shards_dir), shards_dir);
        read_str(offsetof(boom_qlora_train_config, save_path), save_path);
        read_str(offsetof(boom_qlora_train_config, save_every_epoch),
                 save_every_epoch);
        read_str(offsetof(boom_qlora_train_config, resume_path), resume_path);
        read_str(offsetof(boom_qlora_train_config, export_merged),
                 export_merged);
        read_str(offsetof(boom_qlora_train_config, export_adapter),
                 export_adapter);
        read_str(offsetof(boom_qlora_train_config, checkpoint_mode),
                 checkpoint_mode);
        if (!model_path || !model_path[0])
          return fail_binding(err_out, "model_path must not be empty");
        if (!shards_dir || !shards_dir[0])
          return fail_binding(err_out, "shards_dir must not be empty");
        if (!std::isfinite(tc.lora_alpha) || !std::isfinite(tc.lr) ||
            !std::isfinite(tc.min_lr) ||
            !std::isfinite(tc.warmup_fraction) ||
            !std::isfinite(tc.weight_decay) || !std::isfinite(tc.grad_clip))
          return fail_binding(err_out, "training hyper-parameters must be "
                                       "finite");
        tc.model_path = model_path;
        tc.shards_dir = shards_dir;
        tc.save_path = (save_path && save_path[0]) ? save_path
                                                   : "boom-final.ckpt";
        if (save_every_epoch && save_every_epoch[0])
          tc.save_every_epoch = save_every_epoch;
        if (resume_path && resume_path[0]) tc.resume_path = resume_path;
        if (export_merged && export_merged[0])
          tc.export_merged = export_merged;
        if (export_adapter && export_adapter[0])
          tc.export_adapter = export_adapter;
        tc.checkpoint_mode =
            (checkpoint_mode && checkpoint_mode[0]) ? checkpoint_mode : "auto";
        tc.log = [](const std::string &line) {
          std::fputs(line.c_str(), stdout);
          std::fputc('\n', stdout);
          std::fflush(stdout);
        };

        auto result = sonicboom::training::run_qlora_train(tc);
        if (!result) {
          const std::string &msg = result.error();
          if (msg.find("without CUDA") != std::string::npos ||
              msg.find("without Vulkan") != std::string::npos) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
            return BOOM_ERR_UNSUPPORTED;
          }
          set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
          return BOOM_ERR_RUNTIME;
        }
        if (stats != nullptr) {
          stats->steps = result->steps;
          stats->micro_steps = result->micro_steps;
          stats->labelled_tokens = result->labelled_tokens;
          stats->first_loss = result->first_loss;
          stats->final_loss = result->final_loss;
          stats->seconds = result->seconds;
          stats->peak_device_bytes = result->peak_device_bytes;
          stats->total_device_bytes = result->total_device_bytes;
          stats->final_step = result->final_step;
          stats->cuda = result->cuda ? 1 : 0;
          stats->backend = result->cuda ? 1 : (result->vulkan ? 2 : 0);
        }
        return BOOM_OK;
      },
      err_out);
}
