// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Device-resident packed-weight context for Vulkan QLoRA fine-tuning. The
// frozen base projections stay quantized in device/UMA memory; forward runs
// the reusable GEMV-tile shaders and backward runs gemm_quant_t over packed
// rows, so the full dequantized weight matrix is never materialized. No Vulkan
// type appears in this header.

#pragma once

#include <cstdint>
#include <string>

#include <sonicboom/quant/quantized_tensor.h>

namespace sonicboom::training::qlora_vk_detail {

struct Device;

Device* create_device(std::string& err);
void destroy_device(Device* dev);

// Upload one packed weight tensor once, keyed by its host bytes pointer.
bool upload_weight(Device& dev, const quant::QuantizedTensor& W,
                   std::string& err);

// Y[T, rows] = X[T, cols] * W^T (W logical [rows, cols]).
bool linear_forward(Device& dev, const quant::QuantizedTensor& W,
                    const float* X, uint64_t T, float* Y, std::string& err);

// dX[T, cols] = dY[T, rows] * W.
bool linear_backward(Device& dev, const quant::QuantizedTensor& W,
                     const float* dY, uint64_t T, float* dX, std::string& err);

void sample_peak(Device& dev);
int64_t peak_bytes(const Device& dev);
int64_t total_bytes(const Device& dev);

}  // namespace sonicboom::training::qlora_vk_detail
