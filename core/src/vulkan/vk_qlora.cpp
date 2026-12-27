// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan implementation of the QLoRA packed-weight context. Frozen weights
// are uploaded once as packed bytes into device/UMA memory. Forward runs the
// portable gemv_tile_* shaders (one row tile of up to eight tokens for the
// K-quants) and backward runs gemm_quant_t (transposed dX over packed rows).
// Only the activation scratch is staged per GEMM; no dequantized weight copy
// is allocated.

#include "vk_qlora.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "vk_buffer.h"
#include "vk_context.h"

namespace sonicboom::training::qlora_vk_detail {
namespace {

struct GemvPc {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t M;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t pad3;
  uint32_t pad4;
};
static_assert(sizeof(GemvPc) == 32);

struct GemmQuantTPc {
  uint32_t T;
  uint32_t K;
  uint32_t N;
  uint32_t ldc;
  uint32_t fmt;
  uint32_t a_off;
  uint32_t o_off;
  uint32_t pad0;
};
static_assert(sizeof(GemmQuantTPc) == 32);

// Runtime format codes match gemv_impl.glsl / gemm_quant_t.comp.
uint32_t format_code(quant::QuantType t) {
  switch (t) {
    case quant::QuantType::Q8_0:
      return 3;
    case quant::QuantType::Q4_0:
      return 4;
    case quant::QuantType::Q5_0:
      return 5;
    case quant::QuantType::Q4_K:
      return 6;
    case quant::QuantType::Q5_K:
      return 7;
    case quant::QuantType::Q6_K:
      return 8;
    default:
      return 0;
  }
}

bool supported_type(quant::QuantType t) { return format_code(t) != 0; }

const char* gemv_tile_shader(uint32_t fmt) {
  switch (fmt) {
    case 0: return "gemv_tile_f32";
    case 1: return "gemv_tile_f16";
    case 2: return "gemv_tile_bf16";
    case 3: return "gemv_tile_q8_0";
    case 4: return "gemv_tile_q4_0";
    case 5: return "gemv_tile_q5_0";
    case 6: return "gemv_tile_q4_k";
    case 7: return "gemv_tile_q5_k";
    case 8: return "gemv_tile_q6_k";
    default: return nullptr;
  }
}

struct WeightEntry {
  const void* host = nullptr;
  size_t bytes = 0;
  sonicboom::vulkan::VkDeviceBuffer buf;
  uint64_t rows = 0;
  uint64_t cols = 0;
  uint32_t fmt = 0;
};

bool ensure_buf(sonicboom::vulkan::VkDeviceBuffer& buf, size_t bytes,
                const char* what, std::string& err) {
  if (buf.valid() && buf.size() >= bytes) return true;
  buf.reset();
  if (!buf.create(bytes, true)) {
    err = std::string("vulkan qlora: failed to allocate ") + what;
    return false;
  }
  return true;
}

WeightEntry* find_weight(Device& dev, const quant::QuantizedTensor& W,
                         std::string& err);

}  // namespace

struct Device {
  sonicboom::vulkan::VkContext* ctx = nullptr;
  std::vector<WeightEntry> weights;
  sonicboom::vulkan::VkDeviceBuffer xbuf;
  sonicboom::vulkan::VkDeviceBuffer ybuf;
  sonicboom::vulkan::VkDeviceBuffer dybuf;
  sonicboom::vulkan::VkDeviceBuffer dxbuf;
};

namespace {

WeightEntry* find_weight(Device& dev, const quant::QuantizedTensor& W,
                         std::string& err) {
  const void* host = W.data().data();
  const size_t bytes = static_cast<size_t>(W.byte_size());
  for (auto& e : dev.weights) {
    if (e.host == host && e.bytes == bytes) return &e;
  }
  err = "vulkan qlora: quantized base weight was not uploaded to the device "
        "context";
  return nullptr;
}

}  // namespace

Device* create_device(std::string& err) {
  using sonicboom::vulkan::VkContext;
  VkContext& ctx = VkContext::get();
  if (!ctx.ok()) {
    err = "Vulkan device is not available: " + ctx.last_error();
    return nullptr;
  }
  auto* dev = new Device();
  dev->ctx = &ctx;
  return dev;
}

void destroy_device(Device* dev) {
  if (!dev) return;
  delete dev;
}

bool upload_weight(Device& dev, const quant::QuantizedTensor& W,
                   std::string& err) {
  if (!W.valid() || W.dims().size() != 2) {
    err = "invalid quantized weight";
    return false;
  }
  if (!supported_type(W.type())) {
    err = std::string("unsupported quantized type for Vulkan QLoRA: ") +
          (quant::quant_type_info(W.type())
               ? quant::quant_type_info(W.type())->name
               : "unknown");
    return false;
  }
  const void* host = W.data().data();
  const size_t bytes = static_cast<size_t>(W.byte_size());
  if (!host || bytes == 0) {
    err = "empty quantized weight";
    return false;
  }
  if (bytes > 0xffffffffull) {
    err = "vulkan qlora: packed weight exceeds 32-bit shader indexing";
    return false;
  }
  for (const auto& e : dev.weights) {
    if (e.host == host && e.bytes == bytes) return true;
  }
  WeightEntry e;
  e.host = host;
  e.bytes = bytes;
  e.rows = W.dims()[1];
  e.cols = W.dims()[0];
  e.fmt = format_code(W.type());
  if (!e.buf.create(bytes, true)) {
    err = "vulkan qlora: failed to allocate packed base weight";
    return false;
  }
  if (!e.buf.upload(host, bytes)) {
    err = "vulkan qlora: failed to upload packed base weight: " +
          dev.ctx->last_error();
    return false;
  }
  dev.weights.push_back(std::move(e));
  return true;
}

bool linear_forward(Device& dev, const quant::QuantizedTensor& W,
                    const float* X, uint64_t T, float* Y, std::string& err) {
  if (!X || !Y || T == 0) {
    err = "linear_forward: empty activation";
    return false;
  }
  WeightEntry* we = find_weight(dev, W, err);
  if (!we) return false;
  const uint64_t rows = we->rows;
  const uint64_t cols = we->cols;
  if (rows == 0 || cols == 0) {
    err = "linear_forward: empty weight";
    return false;
  }
  if (T > 0xffffffffull || rows > 0xffffffffull || cols > 0xffffffffull ||
      T * rows > 0xffffffffull || T * cols > 0xffffffffull) {
    err = "linear_forward: activation exceeds 32-bit shader indexing";
    return false;
  }
  const size_t x_bytes = size_t(T) * size_t(cols) * sizeof(float);
  const size_t y_bytes = size_t(T) * size_t(rows) * sizeof(float);
  if (!ensure_buf(dev.xbuf, x_bytes, "forward X", err) ||
      !ensure_buf(dev.ybuf, y_bytes, "forward Y", err))
    return false;
  if (!dev.xbuf.upload(X, x_bytes)) {
    err = "linear_forward: X upload failed: " + dev.ctx->last_error();
    return false;
  }
  const sonicboom::vulkan::VkContext& ctx = *dev.ctx;
  GemvPc pc{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
            static_cast<uint32_t>(T), 0u, 0u, 0u, 0u, 0u};
  const bool kquant = we->fmt == 6u || we->fmt == 7u || we->fmt == 8u;
  const bool tiled = kquant && (cols % 256u) == 0u;
  pc.pad0 = tiled ? 1u : 0u;
  const char* shader = gemv_tile_shader(we->fmt);
  if (!shader) {
    err = "linear_forward: unsupported shader format";
    return false;
  }
  uint32_t gx = 0, gy = 0, gz = 1, local = 128u;
  if (tiled) {
    const uint64_t row_tiles = (rows + 7u) / 8u;
    gx = static_cast<uint32_t>(std::min<uint64_t>(row_tiles, 65535u));
    gz = static_cast<uint32_t>((row_tiles + gx - 1u) / gx);
    gy = static_cast<uint32_t>((T + 7u) / 8u);
    const uint32_t sg = ctx.subgroup_size();
    local = sg > 0u ? 4u * sg : 128u;
  } else {
    gx = static_cast<uint32_t>(std::min<uint64_t>(rows, 65535u));
    gz = static_cast<uint32_t>((rows + gx - 1u) / gx);
    gy = static_cast<uint32_t>((T + 3u) / 4u);
  }
  if (gz > 65535u || gy > 65535u) {
    err = "linear_forward: dispatch grid exceeds device limits";
    return false;
  }
  auto batch = dev.ctx->begin_batch();
  batch->dispatch(shader,
                  {&we->buf, &we->buf, &dev.xbuf, &dev.ybuf, &we->buf}, &pc,
                  sizeof(pc), gx, gy, gz, local, 8u);
  if (!batch->submit()) {
    err = "linear_forward: Vulkan dispatch failed: " + dev.ctx->last_error();
    return false;
  }
  if (!dev.ybuf.download(Y, y_bytes)) {
    err = "linear_forward: Y download failed: " + dev.ctx->last_error();
    return false;
  }
  return true;
}

bool linear_backward(Device& dev, const quant::QuantizedTensor& W,
                     const float* dY, uint64_t T, float* dX, std::string& err) {
  if (!dY || !dX || T == 0) {
    err = "linear_backward: empty activation";
    return false;
  }
  WeightEntry* we = find_weight(dev, W, err);
  if (!we) return false;
  const uint64_t rows = we->rows;
  const uint64_t cols = we->cols;
  if (rows == 0 || cols == 0) {
    err = "linear_backward: empty weight";
    return false;
  }
  if (T > 0xffffffffull || rows > 0xffffffffull || cols > 0xffffffffull ||
      T * rows > 0xffffffffull || T * cols > 0xffffffffull) {
    err = "linear_backward: activation exceeds 32-bit shader indexing";
    return false;
  }
  const size_t dy_bytes = size_t(T) * size_t(rows) * sizeof(float);
  const size_t dx_bytes = size_t(T) * size_t(cols) * sizeof(float);
  if (!ensure_buf(dev.dybuf, dy_bytes, "backward dY", err) ||
      !ensure_buf(dev.dxbuf, dx_bytes, "backward dX", err))
    return false;
  if (!dev.dybuf.upload(dY, dy_bytes)) {
    err = "linear_backward: dY upload failed: " + dev.ctx->last_error();
    return false;
  }
  GemmQuantTPc pc{static_cast<uint32_t>(T), static_cast<uint32_t>(rows),
                  static_cast<uint32_t>(cols), static_cast<uint32_t>(cols),
                  we->fmt, 0u, 0u, 0u};
  const uint32_t gx = static_cast<uint32_t>((cols + 63u) / 64u);
  const uint32_t gy = static_cast<uint32_t>((T + 31u) / 32u);
  if (gx == 0 || gx > 65535u || gy == 0 || gy > 65535u) {
    err = "linear_backward: dispatch grid exceeds device limits";
    return false;
  }
  auto batch = dev.ctx->begin_batch();
  batch->dispatch("gemm_quant_t", {&dev.dybuf, &we->buf, &dev.dxbuf}, &pc,
                  sizeof(pc), gx, gy, 1u, 256u, 4u);
  if (!batch->submit()) {
    err = "linear_backward: Vulkan dispatch failed: " + dev.ctx->last_error();
    return false;
  }
  if (!dev.dxbuf.download(dX, dx_bytes)) {
    err = "linear_backward: dX download failed: " + dev.ctx->last_error();
    return false;
  }
  return true;
}

void sample_peak(Device& dev) {
  if (!dev.ctx) return;
  (void)dev.ctx->memory_stats();
}

int64_t peak_bytes(const Device& dev) {
  if (!dev.ctx) return 0;
  return static_cast<int64_t>(dev.ctx->memory_stats().peak_bytes);
}

int64_t total_bytes(const Device& dev) {
  if (!dev.ctx) return 0;
  const auto& info = dev.ctx->info();
  uint64_t total = info.uma_active ? info.system_ram_bytes
                                   : info.device_local_bytes;
  if (total == 0) total = info.device_local_bytes != 0
                              ? info.device_local_bytes
                              : info.system_ram_bytes;
  return static_cast<int64_t>(total);
}

}  // namespace sonicboom::training::qlora_vk_detail
