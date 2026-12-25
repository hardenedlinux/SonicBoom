// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Device-resident packed-weight context for QLoRA fine-tuning. The frozen base
// projections stay quantized in VRAM; the forward and dX GEMMs dequantize one
// row chunk at a time into a single reusable fp16 scratch buffer and run
// cuBLAS FP16 Tensor Core GEMM with F32 accumulation. No CUDA type appears in
// this header so the host orchestration compiles in CPU-only builds too.

#pragma once

#include <cstdint>
#include <string>

#include <sonicboom/quant/quantized_tensor.h>

namespace sonicboom::training::qlora_detail {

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

}  // namespace sonicboom::training::qlora_detail
