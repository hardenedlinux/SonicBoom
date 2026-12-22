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

// Image generation through the stable C ABI (boom_image_*): the MOSS-Image
// pipeline, a request struct, progress/cancellation, RGB HWC output and a
// minimal PNG writer. All C++ failures are folded into boom_status/boom_error;
// no C++ type crosses the boundary.

#include <sonicboom/capi.h>

#include <sonicboom/model/moss_pipeline.h>
#include <sonicboom/model/moss_text.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/safetensors/reader.h>
#include <sonicboom/vocab/vocab.h>

#include "capi_private.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

namespace {

namespace moss = sonicboom::moss;

}  // namespace

struct boom_image_model {
  // Device-resource owner (see <sonicboom/model/plan.h>). The guard is declared
  // first, so it is destroyed last: the pipeline's destructor unregisters its
  // resident DiT tiles (and frees its raw VAE buffers), then the guard returns
  // whatever else this model's load and generations allocated to the driver.
  // 0 without CUDA, where release is a no-op.
  struct OwnerRelease {
    uint64_t owner;
    ~OwnerRelease() { sonicboom::model::release_device_owner(owner); }
  };
  OwnerRelease owner{sonicboom::model::device_owner_create()};
  std::filesystem::path root;
  std::unique_ptr<moss::MossPipeline> pipeline;
  sonicboom::vocab::Vocab vocab;
  // Resident-session text-embedding cache: repeated prompts and the fixed
  // unconditional prompt skip re-running the 16 GiB text encoder. Bounded to
  // a few recently used entries (each embedding is a few hundred KiB).
  struct TextCacheEntry {
    std::vector<float> values;
    int64_t tokens = 0;
  };
  std::mutex text_cache_mu;
  std::unordered_map<std::string, TextCacheEntry> text_cache;
  std::deque<std::string> text_cache_order;
  // Handle lifetime guard, the image counterpart of boom_llm_model's. A
  // generation takes a reference; free removes the handle from the live set
  // and waits for the references before destroying the pipeline.
  uint32_t refs = 0;
};

namespace {

std::mutex g_image_models_mu;
std::condition_variable g_image_models_cv;
std::unordered_set<boom_image_model *> g_image_models;

class ImageModelRef {
 public:
  explicit ImageModelRef(const boom_image_model *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(g_image_models_mu);
    auto it = g_image_models.find(const_cast<boom_image_model *>(h));
    if (it == g_image_models.end()) return;
    ++(*it)->refs;
    h_ = *it;
  }
  ~ImageModelRef() {
    if (!h_) return;
    std::lock_guard<std::mutex> lk(g_image_models_mu);
    if (--h_->refs == 0) g_image_models_cv.notify_all();
  }
  ImageModelRef(const ImageModelRef &) = delete;
  ImageModelRef &operator=(const ImageModelRef &) = delete;
  explicit operator bool() const { return h_ != nullptr; }

 private:
  boom_image_model *h_ = nullptr;
};

// A non-null handle that ImageModelRef did not accept: it was freed already.
boom_status fail_freed_image(boom_error **err_out) {
  sonicboom::capi_private::set_error(
      err_out, BOOM_ERRKIND_INTERNAL, "image model is freed");
  return BOOM_ERR_INTERNAL;
}

}  // namespace

// --- PNG writer ------------------------------------------------------------

namespace {

const uint32_t *crc32_table() {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? 0xedb88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  return table.data();
}

uint32_t crc32_bytes(const uint8_t *data, size_t n) {
  const uint32_t *table = crc32_table();
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
  return c ^ 0xffffffffu;
}

uint32_t adler32_bytes(const uint8_t *data, size_t n) {
  uint32_t a = 1, b = 0;
  constexpr uint32_t kMod = 65521u;
  for (size_t i = 0; i < n; ++i) {
    a = (a + data[i]) % kMod;
    b = (b + a) % kMod;
  }
  return (b << 16) | a;
}

void put_be32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 24));
  out.push_back(static_cast<uint8_t>(v >> 16));
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v));
}

// One PNG chunk: length, type, data, CRC-32 over type+data, all big-endian.
void put_chunk(std::vector<uint8_t> &out, const char type[4],
               const uint8_t *data, size_t n) {
  put_be32(out, static_cast<uint32_t>(n));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  if (n) out.insert(out.end(), data, data + n);
  put_be32(out, crc32_bytes(out.data() + start, 4 + n));
}

// The zlib stream of stored (uncompressed) deflate blocks. Each block carries
// at most 65535 bytes; the final one sets BFINAL. The zlib header 0x78 0x01 is
// deflate/32K with its check bits, and the stream ends with Adler-32 of RAW.
std::vector<uint8_t> zlib_stored(const std::vector<uint8_t> &raw) {
  std::vector<uint8_t> z;
  z.reserve(raw.size() + raw.size() / 65535 * 5 + 16);
  z.push_back(0x78);
  z.push_back(0x01);
  size_t off = 0;
  do {
    const size_t n = std::min<size_t>(65535, raw.size() - off);
    const bool final = off + n == raw.size();
    z.push_back(final ? 1 : 0);  // BFINAL, BTYPE=00 (stored)
    z.push_back(static_cast<uint8_t>(n & 0xff));
    z.push_back(static_cast<uint8_t>(n >> 8));
    const uint16_t nlen = static_cast<uint16_t>(~n);
    z.push_back(static_cast<uint8_t>(nlen & 0xff));
    z.push_back(static_cast<uint8_t>(nlen >> 8));
    if (n) z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    off += n;
  } while (off < raw.size());
  put_be32(z, adler32_bytes(raw.data(), raw.size()));
  return z;
}

// A field of a versioned request struct: read only when struct_size covers it.
template <typename T>
T field(const boom_image_request *req, size_t offset, T fallback) {
  if (req->struct_size >= offset + sizeof(T)) {
    T value;
    std::memcpy(static_cast<void *>(&value),
                reinterpret_cast<const uint8_t *>(req) + offset, sizeof(T));
    return value;
  }
  return fallback;
}

boom_status cancelled(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_CANCELLED, "image generation cancelled");
  return BOOM_ERR_CANCELLED;
}

// Bilinear resize of an RGB8 HWC buffer to dw x dh CHW floats in [-1, 1].
std::vector<float> resize_rgb_to_chw(const uint8_t *rgb, uint32_t sw,
                                     uint32_t sh, uint32_t dw, uint32_t dh) {
  std::vector<float> out(static_cast<size_t>(3) * dw * dh);
  const size_t plane = static_cast<size_t>(dw) * dh;
  if (sw == dw && sh == dh) {
    for (uint32_t y = 0; y < dh; ++y)
      for (uint32_t x = 0; x < dw; ++x) {
        const uint8_t *px = rgb + (static_cast<size_t>(y) * sw + x) * 3;
        for (int c = 0; c < 3; ++c)
          out[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * dw + x] =
              static_cast<float>(px[c]) / 255.0f * 2.0f - 1.0f;
      }
    return out;
  }
  auto clampf = [](double v, double hi) {
    return v < 0.0 ? 0.0 : (v > hi ? hi : v);
  };
  for (uint32_t y = 0; y < dh; ++y) {
    const double fy = clampf(
        (static_cast<double>(y) + 0.5) * sh / dh - 0.5, sh - 1.0);
    const uint32_t y0 = static_cast<uint32_t>(fy);
    const uint32_t y1 = std::min<uint32_t>(y0 + 1, sh - 1);
    const double wy = fy - y0;
    for (uint32_t x = 0; x < dw; ++x) {
      const double fx = clampf(
          (static_cast<double>(x) + 0.5) * sw / dw - 0.5, sw - 1.0);
      const uint32_t x0 = static_cast<uint32_t>(fx);
      const uint32_t x1 = std::min<uint32_t>(x0 + 1, sw - 1);
      const double wx = fx - x0;
      const uint8_t *p00 = rgb + (static_cast<size_t>(y0) * sw + x0) * 3;
      const uint8_t *p01 = rgb + (static_cast<size_t>(y0) * sw + x1) * 3;
      const uint8_t *p10 = rgb + (static_cast<size_t>(y1) * sw + x0) * 3;
      const uint8_t *p11 = rgb + (static_cast<size_t>(y1) * sw + x1) * 3;
      for (int c = 0; c < 3; ++c) {
        const double top = p00[c] * (1.0 - wx) + p01[c] * wx;
        const double bot = p10[c] * (1.0 - wx) + p11[c] * wx;
        const double v = top * (1.0 - wy) + bot * wy;
        out[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * dw + x] =
            static_cast<float>(v / 255.0 * 2.0 - 1.0);
      }
    }
  }
  return out;
}

// Threshold a RGB8 mask (>= 128 white = regenerate) at the target pixel grid,
// then average every 16x16 cell into one diffusion-latent mask value in [0,1].
std::vector<float> mask_to_latent(const uint8_t *mask, uint32_t mw,
                                  uint32_t mh, uint32_t width, uint32_t height,
                                  int64_t grid_h, int64_t grid_w) {
  std::vector<float> out(static_cast<size_t>(grid_h * grid_w));
  for (int64_t gy = 0; gy < grid_h; ++gy) {
    for (int64_t gx = 0; gx < grid_w; ++gx) {
      int count = 0;
      for (uint32_t yy = 0; yy < 16; ++yy) {
        const uint32_t ty = static_cast<uint32_t>(gy * 16 + yy);
        const uint32_t my = std::min<uint32_t>(
            mh - 1, static_cast<uint32_t>(
                        (static_cast<double>(ty) + 0.5) * mh / height));
        for (uint32_t xx = 0; xx < 16; ++xx) {
          const uint32_t tx = static_cast<uint32_t>(gx * 16 + xx);
          const uint32_t mx = std::min<uint32_t>(
              mw - 1, static_cast<uint32_t>(
                          (static_cast<double>(tx) + 0.5) * mw / width));
          const uint8_t *px = mask + (static_cast<size_t>(my) * mw + mx) * 3;
          const double luma = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
          if (luma >= 128.0) ++count;
        }
      }
      out[static_cast<size_t>(gy * grid_w + gx)] =
          static_cast<float>(count) / 256.0f;
    }
  }
  return out;
}

}  // namespace

// --- Model -----------------------------------------------------------------

namespace {

boom_status load_image_model_common(const char *dir,
                                    const std::vector<moss::MossLoraSpec>& loras,
                                    boom_image_model **out,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (out == nullptr || dir == nullptr || dir[0] == '\0')
          return BOOM_ERR_INTERNAL;
        *out = nullptr;
        const auto load_t0 = std::chrono::steady_clock::now();
        const std::filesystem::path root(dir);
        auto model = std::make_unique<boom_image_model>();
        model->root = root;
        // The pipeline uploads its DiT weights (and may keep some resident);
        // those device copies belong to this image model.
        sonicboom::model::DeviceOwnerScope owner_scope(model->owner.owner);
        auto pipeline =
            moss::MossPipeline::load(root, /*with_text=*/true, loras);
        if (!pipeline) {
          const bool lora_error =
              pipeline.error().find("moss lora:") != std::string::npos;
          set_error(err_out,
                    lora_error ? BOOM_ERRKIND_BINDING : BOOM_ERRKIND_WEIGHT,
                    pipeline.error().c_str());
          return lora_error ? BOOM_ERR_BINDING : BOOM_ERR_UNSUPPORTED;
        }
        std::filesystem::path tok = root / "tokenizer" / "tokenizer.json";
        if (!std::filesystem::exists(tok)) tok = root / "tokenizer.json";
        auto vocab = sonicboom::vocab::load_tokenizer_json(tok);
        if (!vocab) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, vocab.error().c_str());
          return BOOM_ERR_UNSUPPORTED;
        }
        model->pipeline = std::move(*pipeline);
        model->vocab = std::move(*vocab);
        const double load_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - load_t0)
                                   .count();
        std::printf("[moss.profile] load_ms=%.3f\n", load_ms);
        boom_image_model *h = model.release();
        {
          std::lock_guard<std::mutex> lk(g_image_models_mu);
          g_image_models.insert(h);
        }
        *out = h;
        return BOOM_OK;
      },
      err_out);
}

}  // namespace

boom_status boom_image_model_load(const char *dir, boom_image_model **out,
                              boom_error **err_out) {
  return load_image_model_common(dir, {}, out, err_out);
}

boom_status boom_image_model_load_loras(const char *dir,
                                        const char *const *lora_paths,
                                        const float *lora_scales,
                                        size_t lora_count,
                                        boom_image_model **out,
                                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (out == nullptr) return BOOM_ERR_INTERNAL;
        *out = nullptr;
        if (dir == nullptr || dir[0] == '\0') {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "image model directory must not be empty");
          return BOOM_ERR_BINDING;
        }
        if (lora_count == 0 || lora_paths == nullptr ||
            lora_scales == nullptr) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "lora_count must be >= 1 with lora_paths and lora_scales set");
          return BOOM_ERR_BINDING;
        }
        std::vector<moss::MossLoraSpec> loras;
        loras.reserve(lora_count);
        for (size_t i = 0; i < lora_count; ++i) {
          if (lora_paths[i] == nullptr || lora_paths[i][0] == '\0') {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "every LoRA path must not be empty");
            return BOOM_ERR_BINDING;
          }
          if (!std::isfinite(lora_scales[i])) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "every LoRA scale must be finite");
            return BOOM_ERR_BINDING;
          }
          moss::MossLoraSpec spec;
          spec.path = lora_paths[i];
          spec.scale = lora_scales[i];
          loras.push_back(std::move(spec));
        }
        return load_image_model_common(dir, loras, out, err_out);
      },
      err_out);
}

void boom_image_model_free(boom_image_model *model) {
  if (!model) return;
  {
    std::unique_lock<std::mutex> lk(g_image_models_mu);
    auto it = g_image_models.find(model);
    if (it == g_image_models.end()) return;  // already freed
    g_image_models.erase(it);
    g_image_models_cv.wait(lk, [&] { return model->refs == 0; });
  }
  delete model;
}

boom_status boom_image_model_arch(const boom_image_model *model, char *out,
                              size_t cap, size_t *len_out,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || len_out == nullptr) return BOOM_ERR_INTERNAL;
        ImageModelRef ref(model);
        if (!ref) return fail_freed_image(err_out);
        static constexpr char kArch[] = "moss-image";
        // Same convention as boom_llm_model_arch: the length excludes the NUL,
        // and cap must leave room for it.
        const size_t needed = sizeof kArch - 1;
        *len_out = needed;
        if (out == nullptr || cap <= needed) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "the buffer is too small for the architecture name");
          return BOOM_ERR_BINDING;
        }
        std::memcpy(out, kArch, needed + 1);
        return BOOM_OK;
      },
      err_out);
}

// --- Model info -------------------------------------------------------------

namespace {

namespace st = sonicboom::safetensors;

// One component's (or one dtype's) share of the checkpoint.
struct WeightTotals {
  uint64_t tensors = 0;
  uint64_t weights = 0;
  uint64_t bytes = 0;
};

void note_tensor(WeightTotals &totals, const st::TensorInfo &info) {
  ++totals.tensors;
  totals.weights += info.n_elements;
  totals.bytes += info.end - info.begin;
}

std::expected<WeightTotals, std::string> sharded_totals(
    std::map<std::string_view, WeightTotals> &by_dtype,
    const std::filesystem::path &index_path) {
  auto reader = st::ShardedReader::load(index_path);
  if (!reader)
    return std::unexpected(index_path.string() + ": " + reader.error().message);
  WeightTotals totals;
  for (const st::ShardedTensor &t : reader->tensors()) {
    note_tensor(totals, t.info);
    note_tensor(by_dtype[st::dtype_name(t.info.dtype)], t.info);
  }
  return totals;
}

std::expected<WeightTotals, std::string> single_totals(
    std::map<std::string_view, WeightTotals> &by_dtype,
    const std::filesystem::path &path) {
  auto reader = st::Reader::load(path);
  if (!reader)
    return std::unexpected(path.string() + ": " + reader.error().message);
  WeightTotals totals;
  for (const st::TensorInfo &t : reader->tensors()) {
    note_tensor(totals, t);
    note_tensor(by_dtype[st::dtype_name(t.dtype)], t);
  }
  return totals;
}

// The three components are read again here, header only: the pipeline keeps
// its own readers, which do not expose their tensor directories, and the
// safetensors header is a few kilobytes per shard.
std::expected<std::string, std::string> image_model_info_json(
    const boom_image_model &model) {
  std::map<std::string_view, WeightTotals> by_dtype;

  auto text = sharded_totals(by_dtype, model.root / "text_encoder" /
                                             "model.safetensors.index.json");
  if (!text) return std::unexpected(text.error());
  auto dit = sharded_totals(
      by_dtype, model.root / "transformer" /
                    "diffusion_pytorch_model.safetensors.index.json");
  if (!dit) return std::unexpected(dit.error());
  auto vae = single_totals(by_dtype, model.root / "vae" /
                                            "diffusion_pytorch_model.safetensors");
  if (!vae) return std::unexpected(vae.error());

  const WeightTotals all{text->tensors + dit->tensors + vae->tensors,
                         text->weights + dit->weights + vae->weights,
                         text->bytes + dit->bytes + vae->bytes};

  uint64_t context_length = 0;
  if (const moss::TextEncoder *encoder = model.pipeline->text_encoder();
      encoder != nullptr)
    context_length =
        static_cast<uint64_t>(encoder->config().max_position_embeddings);

  std::string out = "{\"arch\": \"moss-image\", \"params\": ";
  out += std::to_string(all.weights);
  out += ", \"context_length\": ";
  out += std::to_string(context_length);
  out += ", \"vocab_size\": ";
  out += std::to_string(model.vocab.tokens.size());
  // The pipeline carries image components (the VAE decoder); it accepts no
  // image input, which is the same question the LLM flag answers.
  out += ", \"has_vision\": true, \"has_tool_template\": false, \"tensors\": ";
  out += std::to_string(all.tensors);
  out += ", \"quant\": [";
  bool first = true;
  for (const auto &[name, totals] : by_dtype) {
    if (!first) out += ", ";
    first = false;
    out += "{\"type\": ";
    sonicboom::capi_private::append_json_string(out, name);
    out += ", \"tensors\": ";
    out += std::to_string(totals.tensors);
    out += ", \"weights\": ";
    out += std::to_string(totals.weights);
    out += ", \"bytes\": ";
    out += std::to_string(totals.bytes);
    out += '}';
  }
  out += "], \"components\": {";
  out += "\"text_encoder\": {\"tensors\": ";
  out += std::to_string(text->tensors);
  out += ", \"weights\": ";
  out += std::to_string(text->weights);
  out += ", \"bytes\": ";
  out += std::to_string(text->bytes);
  out += "}, \"transformer\": {\"tensors\": ";
  out += std::to_string(dit->tensors);
  out += ", \"weights\": ";
  out += std::to_string(dit->weights);
  out += ", \"bytes\": ";
  out += std::to_string(dit->bytes);
  out += "}, \"vae\": {\"tensors\": ";
  out += std::to_string(vae->tensors);
  out += ", \"weights\": ";
  out += std::to_string(vae->weights);
  out += ", \"bytes\": ";
  out += std::to_string(vae->bytes);
  out += "}}}";
  return out;
}

}  // namespace

boom_status boom_image_model_info(const boom_image_model *model, char *out,
                              size_t cap, size_t *len_out,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || len_out == nullptr) return BOOM_ERR_INTERNAL;
        ImageModelRef ref(model);
        if (!ref) return fail_freed_image(err_out);
        auto json = image_model_info_json(*model);
        if (!json) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, json.error().c_str());
          return BOOM_ERR_INTERNAL;
        }
        return sonicboom::capi_private::copy_json_document(
            *json, out, cap, len_out, err_out, "boom_image_model_info");
      },
      err_out);
}

// --- Generation ------------------------------------------------------------

boom_status boom_image_generate(boom_image_model *model, const boom_image_request *req,
                            boom_image_progress_cb cb, void *user,
                            uint8_t *rgb_out, size_t cap, size_t *bytes_out,
                            boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || req == nullptr || bytes_out == nullptr)
          return BOOM_ERR_INTERNAL;
        // Held for the whole generation, so a concurrent free waits instead of
        // destroying the pipeline under the progress callback.
        ImageModelRef ref(model);
        if (!ref) return fail_freed_image(err_out);
        // A generation may lazily load resident weight tiles; they belong to
        // this image model, so its free returns them.
        sonicboom::model::DeviceOwnerScope owner_scope(model->owner.owner);
        const auto total_t0 = std::chrono::steady_clock::now();

        const char *prompt = field<const char *>(req, offsetof(boom_image_request, prompt), nullptr);
        const char *negative =
            field<const char *>(req, offsetof(boom_image_request, negative_prompt), nullptr);
        const auto width =
            field<uint32_t>(req, offsetof(boom_image_request, width), 0);
        const auto height =
            field<uint32_t>(req, offsetof(boom_image_request, height), 0);
        const auto steps =
            field<uint32_t>(req, offsetof(boom_image_request, steps), 0);
        const auto guidance =
            field<float>(req, offsetof(boom_image_request, guidance_scale), 3.0f);
        const auto seed =
            field<uint64_t>(req, offsetof(boom_image_request, seed), 0);
        const auto batch =
            field<uint32_t>(req, offsetof(boom_image_request, batch), 1);
        const auto *init_image =
            field<const uint8_t *>(req, offsetof(boom_image_request, init_image_rgb), nullptr);
        const auto init_w =
            field<uint32_t>(req, offsetof(boom_image_request, init_image_width), 0);
        const auto init_h =
            field<uint32_t>(req, offsetof(boom_image_request, init_image_height), 0);
        const auto *mask_rgb =
            field<const uint8_t *>(req, offsetof(boom_image_request, mask_rgb), nullptr);
        const auto mask_w =
            field<uint32_t>(req, offsetof(boom_image_request, mask_width), 0);
        const auto mask_h =
            field<uint32_t>(req, offsetof(boom_image_request, mask_height), 0);
        const auto strength =
            field<float>(req, offsetof(boom_image_request, strength), 0.75f);

        if (prompt == nullptr) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "prompt must not be NULL");
          return BOOM_ERR_BINDING;
        }
        if (width < 16 || height < 16 || width % 16 || height % 16) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "width and height must be multiples of 16");
          return BOOM_ERR_BINDING;
        }
        if (steps < 1) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "steps must be >= 1");
          return BOOM_ERR_BINDING;
        }
        if (batch < 1) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "batch must be >= 1");
          return BOOM_ERR_BINDING;
        }
        if (!std::isfinite(guidance)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "guidance_scale must be finite");
          return BOOM_ERR_BINDING;
        }
        if (init_image == nullptr) {
          if (mask_rgb != nullptr) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "mask requires an init image");
            return BOOM_ERR_BINDING;
          }
        } else {
          if (init_w == 0 || init_h == 0) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "init image dimensions must be positive");
            return BOOM_ERR_BINDING;
          }
          if (!std::isfinite(strength) || !(strength > 0.0f) ||
              strength > 1.0f) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "strength must be in (0, 1]");
            return BOOM_ERR_BINDING;
          }
          if (mask_rgb != nullptr && (mask_w == 0 || mask_h == 0)) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "mask dimensions must be positive");
            return BOOM_ERR_BINDING;
          }
        }

        // Two-call sizing: the byte count is known from the request, before
        // any device work.
        const size_t pixels =
            static_cast<size_t>(batch) * height * width;
        if (pixels / batch / height != width ||
            pixels > std::numeric_limits<size_t>::max() / 3) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "image buffer size overflow");
          return BOOM_ERR_INTERNAL;
        }
        const size_t needed = pixels * 3;
        *bytes_out = needed;
        if (rgb_out == nullptr || cap < needed) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "rgb_out is NULL or too small; *bytes_out has the needed "
                    "byte count");
          return BOOM_ERR_BINDING;
        }

        // Conditioning: the pipeline's chat rendering, then one encoder pass
        // per prompt (the reference does the same, with no padding). The
        // resident session caches the last few embeddings by rendered prompt,
        // so the fixed negative prompt and repeated prompts skip the encoder.
        double text_cond_ms = 0.0, text_uncond_ms = 0.0;
        bool text_cond_hit = false, text_uncond_hit = false;
        auto encode = [&](const std::string &text, std::vector<float> &dst,
                          int64_t &len, double &ms,
                          bool &hit) -> boom_status {
          const std::string rendered = moss::moss_chat_prompt(text);
          {
            std::lock_guard<std::mutex> lk(model->text_cache_mu);
            auto it = model->text_cache.find(rendered);
            if (it != model->text_cache.end()) {
              dst = it->second.values;
              len = it->second.tokens;
              hit = true;
              return BOOM_OK;
            }
          }
          hit = false;
          const auto t0 = std::chrono::steady_clock::now();
          const auto ids =
              sonicboom::vocab::tokenize(model->vocab, rendered, true, false);
          auto hidden = model->pipeline->encode(ids);
          ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
          if (!hidden) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, hidden.error().c_str());
            return BOOM_ERR_RUNTIME;
          }
          dst = std::move(hidden->values);
          len = hidden->tokens;
          std::lock_guard<std::mutex> lk(model->text_cache_mu);
          if (model->text_cache.find(rendered) == model->text_cache.end()) {
            constexpr size_t kMaxTextCache = 8;
            while (model->text_cache.size() >= kMaxTextCache &&
                   !model->text_cache_order.empty()) {
              model->text_cache.erase(model->text_cache_order.front());
              model->text_cache_order.pop_front();
            }
            model->text_cache.emplace(rendered,
                                      boom_image_model::TextCacheEntry{dst, len});
            model->text_cache_order.push_back(rendered);
          }
          return BOOM_OK;
        };
        moss::MossConditioning cond;
        if (const boom_status st =
                encode(prompt, cond.text, cond.text_len, text_cond_ms,
                       text_cond_hit);
            st != BOOM_OK)
          return st;
        const bool do_cfg = guidance != 1.0f;
        if (do_cfg) {
          const boom_status st =
              encode(negative ? negative : "", cond.negative,
                     cond.negative_len, text_uncond_ms, text_uncond_hit);
          if (st != BOOM_OK) return st;
        }

        moss::MossPipelineConfig cfg;
        cfg.steps = steps;
        cfg.guidance_scale = guidance;
        double vae_encode_ms = 0.0, vae_decode_ms = 0.0;
        const auto &dit_cfg = model->pipeline->transformer()->config();
        const int64_t grid_h = height / 16, grid_w = width / 16;
        if (init_image != nullptr) {
          moss::MossImage source;
          source.channels = 3;
          source.height = height;
          source.width = width;
          source.values = resize_rgb_to_chw(init_image, init_w, init_h, width,
                                            height);
          const auto vae_enc_t0 = std::chrono::steady_clock::now();
          auto x0 = model->pipeline->encode_image(source);
          vae_encode_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - vae_enc_t0)
                              .count();
          if (!x0) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, x0.error().c_str());
            return BOOM_ERR_RUNTIME;
          }
          if (x0->channels != dit_cfg.latent_channels ||
              x0->height != grid_h || x0->width != grid_w ||
              static_cast<int64_t>(x0->values.size()) != x0->count()) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL,
                      "encoded image latent does not match the DiT grid");
            return BOOM_ERR_INTERNAL;
          }
          cfg.init_latent = std::move(x0->values);
          cfg.strength = strength;
          if (mask_rgb != nullptr)
            cfg.mask = mask_to_latent(mask_rgb, mask_w, mask_h, width, height,
                                      grid_h, grid_w);
        }
        std::vector<moss::MossLatent> latents;
        latents.reserve(batch);
        for (uint32_t i = 0; i < batch; ++i) {
          moss::MossLatent l;
          l.channels = dit_cfg.latent_channels;
          l.height = grid_h;
          l.width = grid_w;
          l.values = moss::seeded_noise(l.count(),
                                        seed + static_cast<uint64_t>(i));
          latents.push_back(std::move(l));
        }
        std::vector<moss::MossConditioning> conds(latents.size(), cond);

        // The C callback returns non-zero to cancel; the pipeline's boolean
        // progress callback returning false stops with "cancelled".
        int64_t executed_steps = 0;
        bool was_cancelled = false;
        moss::MossProgress progress = [&](int64_t image_index, int64_t step,
                                          int64_t total) -> bool {
          (void)total;
          ++executed_steps;
          if (cb != nullptr &&
              cb(user, static_cast<uint32_t>(image_index),
                 static_cast<uint32_t>(step), static_cast<uint32_t>(total)) !=
                  0) {
            was_cancelled = true;
            return false;
          }
          return true;
        };

        moss::MossSampleStats sample_stats;
        auto sampled = model->pipeline->sample_batch(
            latents, conds, cfg, nullptr, &sample_stats, progress);
        if (!sampled) {
          if (was_cancelled || sampled.error() == "cancelled")
            return cancelled(err_out);
          set_error(err_out, BOOM_ERRKIND_RUNTIME, sampled.error().c_str());
          return BOOM_ERR_RUNTIME;
        }

        std::vector<moss::MossImage> images;
        images.reserve(sampled->size());
        const auto decode_t0 = std::chrono::steady_clock::now();
        for (const auto &latent : *sampled) {
          auto refined = model->pipeline->refine(latent);
          if (!refined) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, refined.error().c_str());
            return BOOM_ERR_RUNTIME;
          }
          auto image = model->pipeline->decode(*refined);
          if (!image) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, image.error().c_str());
            return BOOM_ERR_RUNTIME;
          }
          if (image->channels != 3 ||
              image->height != static_cast<int64_t>(height) ||
              image->width != static_cast<int64_t>(width)) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL,
                      "decoded image does not match the requested size");
            return BOOM_ERR_INTERNAL;
          }
          images.push_back(std::move(*image));
        }
        vae_decode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - decode_t0)
                            .count();

        // [-1, 1] CHW floats -> uint8 RGB HWC: clamp, scale, round.
        for (size_t i = 0; i < images.size(); ++i) {
          const auto &img = images[i];
          uint8_t *dst = rgb_out + i * static_cast<size_t>(height) * width * 3;
          const int64_t plane = img.height * img.width;
          for (int64_t y = 0; y < img.height; ++y) {
            for (int64_t x = 0; x < img.width; ++x) {
              uint8_t *px = dst + (y * static_cast<int64_t>(width) + x) * 3;
              for (int64_t c = 0; c < 3; ++c) {
                const float v = img.values[static_cast<size_t>(c * plane +
                                                               y * img.width +
                                                               x)];
                const float t = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f);
                px[c] = static_cast<uint8_t>(std::lrintf(t * 255.0f));
              }
            }
          }
        }
        *bytes_out = needed;
        const double dit_sample_ms = sample_stats.seconds * 1000.0;
        const double ms_per_step =
            executed_steps > 0 ? dit_sample_ms / double(executed_steps) : 0.0;
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - total_t0)
                                    .count();
        std::printf(
            "[moss.profile] text_encode_cond_ms=%.3f text_encode_uncond_ms=%.3f "
            "text_cache_cond=%s text_cache_uncond=%s dit_sample_ms=%.3f "
            "steps=%lld ms_per_step=%.3f forwards=%lld vae_encode_ms=%.3f "
            "vae_decode_ms=%.3f total_ms=%.3f\n",
            text_cond_ms, text_uncond_ms, text_cond_hit ? "hit" : "miss",
            do_cfg ? (text_uncond_hit ? "hit" : "miss") : "none",
            dit_sample_ms, static_cast<long long>(executed_steps), ms_per_step,
            static_cast<long long>(sample_stats.forwards), vae_encode_ms,
            vae_decode_ms, total_ms);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_image_write_png(const char *path, const uint8_t *rgb,
                             uint32_t width, uint32_t height,
                             boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (path == nullptr || rgb == nullptr || width == 0 || height == 0) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "png: path, rgb, width and height are required");
          return BOOM_ERR_INTERNAL;
        }
        const size_t row_bytes = static_cast<size_t>(width) * 3;
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(height) * (row_bytes + 1));
        for (uint32_t y = 0; y < height; ++y) {
          raw.push_back(0);  // filter type 0 (None)
          const uint8_t *row = rgb + static_cast<size_t>(y) * row_bytes;
          raw.insert(raw.end(), row, row + row_bytes);
        }

        std::vector<uint8_t> file;
        static const uint8_t kSignature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        file.insert(file.end(), kSignature, kSignature + 8);
        uint8_t ihdr[13];
        ihdr[0] = static_cast<uint8_t>(width >> 24);
        ihdr[1] = static_cast<uint8_t>(width >> 16);
        ihdr[2] = static_cast<uint8_t>(width >> 8);
        ihdr[3] = static_cast<uint8_t>(width);
        ihdr[4] = static_cast<uint8_t>(height >> 24);
        ihdr[5] = static_cast<uint8_t>(height >> 16);
        ihdr[6] = static_cast<uint8_t>(height >> 8);
        ihdr[7] = static_cast<uint8_t>(height);
        ihdr[8] = 8;   // bit depth
        ihdr[9] = 2;   // colour type: truecolour RGB
        ihdr[10] = 0;  // compression: deflate
        ihdr[11] = 0;  // filter method
        ihdr[12] = 0;  // interlace: none
        put_chunk(file, "IHDR", ihdr, sizeof ihdr);
        const std::vector<uint8_t> z = zlib_stored(raw);
        put_chunk(file, "IDAT", z.data(), z.size());
        put_chunk(file, "IEND", nullptr, 0);

        std::ofstream out(path, std::ios::binary);
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "png: cannot open the output file");
          return BOOM_ERR_RUNTIME;
        }
        out.write(reinterpret_cast<const char *>(file.data()),
                  static_cast<std::streamsize>(file.size()));
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "png: write failed");
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}
