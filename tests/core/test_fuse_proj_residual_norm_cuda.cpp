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

// Round 64 Track 2: fused_proj_residual_norm_q8_1_dev vs the unfused sequence
// (gemv_q8_1_dev with bias/residual epilogue followed by
// rms_norm_quantize_q8_1_dev).
//
// For every supported type (Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q5_0), with and
// without bias, across the decode GEMV WP=1/2/4 split and the F64/DF32/F32
// reduction modes (each in its own forked process because the environment pins
// are read once per process): the fused f32 residual stream and q8_1 output
// must be byte-identical to the unfused output, and two fused runs must be
// byte-identical (2/2 determinism). Unsupported inputs must return false
// without touching either output.

#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul_cuda.h>
#include <sonicboom/quant/quantized_tensor.h>

#include "../../core/src/quant/cuda_resident.h"
#include "../../core/src/quant/mmq_upstream.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace quant = sonicboom::quant;
namespace qcuda = sonicboom::quant::cuda;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

uint64_t splitmix(uint64_t &s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

void put_half_one(std::byte *p) {
  p[0] = std::byte{0x00};
  p[1] = std::byte{0x3c};
}

std::vector<std::byte> make_weights(quant::QuantType type, uint64_t rows,
                                    uint64_t cols, uint64_t seed) {
  const quant::QuantTypeInfo *info = quant::quant_type_info(type);
  const uint64_t nblocks = (rows * cols) / info->block_size;
  const uint64_t bpb = info->bytes_per_block;
  std::vector<std::byte> bytes(nblocks * bpb);
  for (std::byte &b : bytes) b = std::byte{uint8_t(splitmix(seed))};
  for (uint64_t b = 0; b < nblocks; ++b) {
    std::byte *p = bytes.data() + b * bpb;
    switch (type) {
      case quant::QuantType::Q3_K:
        for (int i = 96; i < 108; ++i) p[i] = std::byte{0x11};
        put_half_one(p + 108);
        break;
      case quant::QuantType::Q4_K:
      case quant::QuantType::Q5_K:
        put_half_one(p + 0);
        p[2] = p[3] = std::byte{0x00};
        for (int i = 4; i < 16; ++i) p[i] = std::byte{0x11};
        break;
      case quant::QuantType::Q6_K:
        for (int i = 192; i < 208; ++i) p[i] = std::byte{0x01};
        put_half_one(p + 208);
        break;
      case quant::QuantType::Q8_0:
      case quant::QuantType::Q5_0:
      case quant::QuantType::Q4_0:
        put_half_one(p + 0);
        break;
      default:
        break;
    }
  }
  return bytes;
}

float rand_unit(uint64_t &s) {
  return float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
         float(int64_t(1) << 23);
}

void run_case(quant::QuantType type, const char *name, bool with_bias,
              bool unit_norm, const std::string &prefix) {
  const uint64_t cols = 512;
  const uint64_t rows = 64;
  const uint64_t blocks_per_row = cols / 32;
  const std::string tag = prefix + " " + name + (with_bias ? " bias" : " nobias") +
                          (unit_norm ? " unitnorm" : "");
  std::vector<std::byte> wbytes = make_weights(type, rows, cols, 0x1111);
  quant::QuantizedTensor W(type, {cols, rows}, wbytes);
  check(W.valid(), tag + ": weight valid");
  if (!W.valid()) return;

  std::vector<float> bias, norm_w;
  std::span<const float> bias_span, norm_span;
  uint64_t s = 0x3333;
  if (with_bias) {
    bias.resize(rows);
    for (uint64_t r = 0; r < rows; ++r) bias[r] = rand_unit(s);
    bias_span = bias;
  }
  if (!unit_norm) {
    norm_w.resize(rows);
    for (uint64_t r = 0; r < rows; ++r)
      norm_w[r] = 0.5f + 0.5f * rand_unit(s);
    norm_span = norm_w;
  }
  const float eps = 1e-5f;

  std::vector<float> hx(cols), hres(rows);
  uint64_t xs = 0x4444;
  for (float &v : hx) v = rand_unit(xs);
  for (float &v : hres) v = rand_unit(xs);
  float *dx = nullptr, *dres = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr;
  float *dy_unfused = nullptr, *dy_fused = nullptr, *dy_fused2 = nullptr;
  qcuda::BlockQ8_1 *dyq_unfused = nullptr, *dyq_fused = nullptr,
                    *dyq_fused2 = nullptr;
  const size_t xq_bytes =
      size_t(blocks_per_row) * sizeof(qcuda::BlockQ8_1);
  const size_t yq_bytes = size_t(rows / 32) * sizeof(qcuda::BlockQ8_1);
  const size_t y_bytes = size_t(rows) * sizeof(float);
  bool alloc_ok =
      cudaMalloc(&dx, cols * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&dres, y_bytes) == cudaSuccess &&
      cudaMalloc(&dxq, xq_bytes) == cudaSuccess &&
      cudaMalloc(&dy_unfused, y_bytes) == cudaSuccess &&
      cudaMalloc(&dy_fused, y_bytes) == cudaSuccess &&
      cudaMalloc(&dy_fused2, y_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_unfused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused2, yq_bytes) == cudaSuccess;
  check(alloc_ok, tag + ": cudaMalloc");
  if (!alloc_ok) return;
  check(cudaMemcpy(dx, hx.data(), cols * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + ": copy x");
  check(cudaMemcpy(dres, hres.data(), y_bytes, cudaMemcpyHostToDevice) ==
            cudaSuccess,
        tag + ": copy residual");
  check(qcuda::quantize_q8_1_dev(dx, dxq, int(blocks_per_row)),
        tag + ": quantize x");

  // Unfused: projection epilogue, then rms_norm + q8_1 quantize.
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_unfused, bias_span, dres),
        tag + ": unfused gemv");
  check(qcuda::rms_norm_quantize_q8_1_dev(norm_span, dy_unfused, eps,
                                          dyq_unfused, int(rows)),
        tag + ": unfused rms_norm_quantize");

  // Fused, twice.
  check(qcuda::fused_proj_residual_norm_q8_1_dev(
            W, bias_span, dres, norm_span, eps, dxq, dy_fused, dyq_fused),
        tag + ": fused launch 0");
  check(qcuda::fused_proj_residual_norm_q8_1_dev(
            W, bias_span, dres, norm_span, eps, dxq, dy_fused2, dyq_fused2),
        tag + ": fused launch 1");
  check(cudaDeviceSynchronize() == cudaSuccess, tag + ": sync");

  std::vector<unsigned char> yf(y_bytes), yf2(y_bytes), yu(y_bytes);
  std::vector<unsigned char> qf(yq_bytes), qf2(yq_bytes), qu(yq_bytes);
  check(cudaMemcpy(yf.data(), dy_fused, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused y");
  check(cudaMemcpy(yf2.data(), dy_fused2, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused y 2");
  check(cudaMemcpy(yu.data(), dy_unfused, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused y");
  check(cudaMemcpy(qf.data(), dyq_fused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused yq");
  check(cudaMemcpy(qf2.data(), dyq_fused2, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused yq 2");
  check(cudaMemcpy(qu.data(), dyq_unfused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused yq");
  check(std::memcmp(yf.data(), yf2.data(), y_bytes) == 0,
        tag + ": fused y 2/2 bit-identical");
  check(std::memcmp(qf.data(), qf2.data(), yq_bytes) == 0,
        tag + ": fused yq 2/2 bit-identical");
  if (std::memcmp(yf.data(), yu.data(), y_bytes) != 0) {
    size_t at = 0;
    while (at < y_bytes && yf[at] == yu[at]) ++at;
    check(false, tag + ": fused y != unfused y at byte " + std::to_string(at));
  }
  if (std::memcmp(qf.data(), qu.data(), yq_bytes) != 0) {
    size_t at = 0;
    while (at < yq_bytes && qf[at] == qu[at]) ++at;
    check(false,
          tag + ": fused yq != unfused yq at byte " + std::to_string(at));
  }

  cudaFree(dyq_unfused);
  cudaFree(dyq_fused);
  cudaFree(dyq_fused2);
  cudaFree(dy_unfused);
  cudaFree(dy_fused);
  cudaFree(dy_fused2);
  cudaFree(dxq);
  cudaFree(dres);
  cudaFree(dx);
}

void testRejections() {
  const uint64_t cols = 512, rows = 64;
  std::vector<std::byte> q4k =
      make_weights(quant::QuantType::Q4_K, rows, cols, 0x5151);
  std::vector<std::byte> q40 =
      make_weights(quant::QuantType::Q4_0, rows, cols, 0x5252);
  quant::QuantizedTensor Q4K(quant::QuantType::Q4_K, {cols, rows}, q4k);
  quant::QuantizedTensor Q40(quant::QuantType::Q4_0, {cols, rows}, q40);
  std::vector<std::byte> r48 = make_weights(quant::QuantType::Q4_K, 48, cols,
                                            0x5353);
  quant::QuantizedTensor Q48(quant::QuantType::Q4_K, {cols, 48}, r48);
  // Q4_K's packed blocks require the contiguous dim to be a whole number of
  // blocks, so a 384-wide Q4_K tensor is invalid (valid() rejects it).
  std::vector<std::byte> narrow =
      make_weights(quant::QuantType::Q4_K, rows, 384, 0x5454);
  quant::QuantizedTensor QBad(quant::QuantType::Q4_K, {384, rows}, narrow);
  check(Q4K.valid() && Q40.valid() && Q48.valid() && !QBad.valid(),
        "reject: tensors valid/invalid as expected");
  if (!Q4K.valid() || !Q40.valid() || !Q48.valid()) return;

  std::vector<float> hx(cols, 0.5f), hres(rows, 0.25f), hnorm(rows, 1.0f);
  std::vector<float> hbias(rows - 1, 0.0f);
  float *dx = nullptr, *dres = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr;
  float *dy = nullptr;
  qcuda::BlockQ8_1 *dyq = nullptr;
  const size_t y_bytes = rows * sizeof(float);
  const size_t yq_bytes = (rows / 32) * sizeof(qcuda::BlockQ8_1);
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dres, y_bytes) != cudaSuccess ||
      cudaMalloc(&dxq, (cols / 32) * sizeof(qcuda::BlockQ8_1)) != cudaSuccess ||
      cudaMalloc(&dy, y_bytes) != cudaSuccess ||
      cudaMalloc(&dyq, yq_bytes) != cudaSuccess) {
    check(false, "reject: cudaMalloc");
    return;
  }
  cudaMemcpy(dx, hx.data(), cols * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dres, hres.data(), y_bytes, cudaMemcpyHostToDevice);
  qcuda::quantize_q8_1_dev(dx, dxq, int(cols / 32));
  const std::vector<unsigned char> y_sentinel(y_bytes, 0xA5);
  const std::vector<unsigned char> yq_sentinel(yq_bytes, 0x5A);

  auto rejected = [&](const quant::QuantizedTensor &w,
                      std::span<const float> bias, const float *res,
                      std::span<const float> nw, const std::string &what) {
    cudaMemcpy(dy, y_sentinel.data(), y_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dyq, yq_sentinel.data(), yq_bytes, cudaMemcpyHostToDevice);
    const bool ok = qcuda::fused_proj_residual_norm_q8_1_dev(
        w, bias, res, nw, 1e-5f, dxq, dy, dyq);
    cudaDeviceSynchronize();
    std::vector<unsigned char> ya(y_bytes), qa(yq_bytes);
    cudaMemcpy(ya.data(), dy, y_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(qa.data(), dyq, yq_bytes, cudaMemcpyDeviceToHost);
    check(!ok, what + ": rejected");
    check(ya == y_sentinel, what + ": y untouched on rejection");
    check(qa == yq_sentinel, what + ": yq untouched on rejection");
  };

  rejected(Q40, {}, dres, hnorm, "unsupported Q4_0");
  rejected(Q48, {}, dres, hnorm, "rows not multiple of 32");
  rejected(QBad, {}, dres, hnorm, "invalid weight tensor");
  rejected(Q4K, {}, dres, std::span<const float>(hnorm.data(), 32),
           "short norm_weight");
  rejected(Q4K, hbias, dres, hnorm, "short bias");
  rejected(Q4K, {}, nullptr, hnorm, "null residual");

  cudaFree(dyq);
  cudaFree(dy);
  cudaFree(dxq);
  cudaFree(dres);
  cudaFree(dx);
}

// Batched MMQ form: fused_proj_residual_norm_mmq_q8_1_dev vs the unfused
// matmul_mmq_dev + rms_norm_quantize_mmq_q8_1_dev pair. Weight types are the
// five MMQ fused-epilogue types (Q3_K/Q4_K/Q5_K/Q6_K/Q8_0), activation scale
// layout norm_ds covers D4/DS4/D4_Q8_1, and the three reduction modes run in
// separate forked processes because the planner's reduce mode is read once.
void run_case_mmq(quant::QuantType type, const char *name, uint64_t rows,
                  uint64_t cols, bool with_bias, bool unit_norm, int norm_ds,
                  const std::string &prefix) {
  const std::string tag = prefix + " " + name + " " + std::to_string(rows) +
                          "x" + std::to_string(cols) +
                          (with_bias ? " bias" : " nobias") +
                          (unit_norm ? " unitnorm" : "") + " ds=" +
                          std::to_string(norm_ds);
  std::vector<std::byte> wbytes = make_weights(type, rows, cols, 0x7111);
  quant::QuantizedTensor W(type, {cols, rows}, wbytes);
  check(W.valid(), tag + ": weight valid");
  if (!W.valid()) return;

  std::vector<float> bias, norm_w;
  std::span<const float> bias_span, norm_span;
  uint64_t s = 0x7333;
  if (with_bias) {
    bias.resize(rows);
    for (uint64_t r = 0; r < rows; ++r) bias[r] = rand_unit(s);
    bias_span = bias;
  }
  if (!unit_norm) {
    norm_w.resize(rows);
    for (uint64_t r = 0; r < rows; ++r)
      norm_w[r] = 0.5f + 0.5f * rand_unit(s);
    norm_span = norm_w;
  }
  const float eps = 1e-5f;

  std::vector<float> hx(cols), hres(rows);
  uint64_t xs = 0x7444;
  for (float &v : hx) v = rand_unit(xs);
  for (float &v : hres) v = rand_unit(xs);
  float *dx = nullptr, *dres = nullptr;
  float *dy_unfused = nullptr, *dy_fused = nullptr, *dy_fused2 = nullptr;
  qcuda::BlockQ8_1Mmq *dyq_unfused = nullptr, *dyq_fused = nullptr,
                       *dyq_fused2 = nullptr;
  const size_t y_bytes = size_t(rows) * sizeof(float);
  const size_t yq_bytes = size_t(rows / 128) * sizeof(qcuda::BlockQ8_1Mmq);
  bool alloc_ok =
      cudaMalloc(&dx, cols * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&dres, y_bytes) == cudaSuccess &&
      cudaMalloc(&dy_unfused, y_bytes) == cudaSuccess &&
      cudaMalloc(&dy_fused, y_bytes) == cudaSuccess &&
      cudaMalloc(&dy_fused2, y_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_unfused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused2, yq_bytes) == cudaSuccess;
  check(alloc_ok, tag + ": cudaMalloc");
  if (!alloc_ok) return;
  check(cudaMemcpy(dx, hx.data(), cols * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + ": copy x");
  check(cudaMemcpy(dres, hres.data(), y_bytes, cudaMemcpyHostToDevice) ==
            cudaSuccess,
        tag + ": copy residual");
  cudaMemset(dyq_unfused, 0, yq_bytes);

  check(qcuda::matmul_mmq_dev(W, dx, dy_unfused, 1, bias_span, dres),
        tag + ": unfused matmul_mmq");
  check(qcuda::rms_norm_quantize_mmq_q8_1_dev(
            norm_span, dy_unfused, eps, dyq_unfused, int(rows), 1, norm_ds),
        tag + ": unfused rms_norm_quantize_mmq");

  // Fused, twice.
  check(qcuda::fused_proj_residual_norm_mmq_q8_1_dev(
            W, bias_span, dres, norm_span, eps, dx, dy_fused, dyq_fused,
            int(rows), norm_ds),
        tag + ": fused mmq launch 0");
  check(qcuda::fused_proj_residual_norm_mmq_q8_1_dev(
            W, bias_span, dres, norm_span, eps, dx, dy_fused2, dyq_fused2,
            int(rows), norm_ds),
        tag + ": fused mmq launch 1");
  check(cudaDeviceSynchronize() == cudaSuccess, tag + ": sync");

  std::vector<unsigned char> yf(y_bytes), yf2(y_bytes), yu(y_bytes);
  std::vector<unsigned char> qf(yq_bytes), qf2(yq_bytes), qu(yq_bytes);
  check(cudaMemcpy(yf.data(), dy_fused, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused y");
  check(cudaMemcpy(yf2.data(), dy_fused2, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused y 2");
  check(cudaMemcpy(yu.data(), dy_unfused, y_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused y");
  check(cudaMemcpy(qf.data(), dyq_fused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused yq");
  check(cudaMemcpy(qf2.data(), dyq_fused2, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused yq 2");
  check(cudaMemcpy(qu.data(), dyq_unfused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused yq");
  check(std::memcmp(yf.data(), yf2.data(), y_bytes) == 0,
        tag + ": fused y 2/2 bit-identical");
  check(std::memcmp(qf.data(), qf2.data(), yq_bytes) == 0,
        tag + ": fused yq 2/2 bit-identical");
  if (std::memcmp(yf.data(), yu.data(), y_bytes) != 0) {
    size_t at = 0;
    while (at < y_bytes && yf[at] == yu[at]) ++at;
    check(false, tag + ": fused y != unfused y at byte " + std::to_string(at));
  }
  if (std::memcmp(qf.data(), qu.data(), yq_bytes) != 0) {
    size_t at = 0;
    while (at < yq_bytes && qf[at] == qu[at]) ++at;
    check(false,
          tag + ": fused yq != unfused yq at byte " + std::to_string(at));
  }

  cudaFree(dyq_fused2);
  cudaFree(dyq_fused);
  cudaFree(dyq_unfused);
  cudaFree(dy_fused2);
  cudaFree(dy_fused);
  cudaFree(dy_unfused);
  cudaFree(dres);
  cudaFree(dx);
}

void testRejectionsMmq() {
  const uint64_t cols = 512, rows = 128;
  std::vector<std::byte> q4k =
      make_weights(quant::QuantType::Q4_K, rows, cols, 0x7511);
  quant::QuantizedTensor Q4K(quant::QuantType::Q4_K, {cols, rows}, q4k);
  std::vector<std::byte> q50 =
      make_weights(quant::QuantType::Q5_0, rows, cols, 0x7512);
  quant::QuantizedTensor Q50(quant::QuantType::Q5_0, {cols, rows}, q50);
  std::vector<std::byte> r160 = make_weights(quant::QuantType::Q4_K, 160, cols,
                                             0x7513);
  quant::QuantizedTensor Q160(quant::QuantType::Q4_K, {cols, 160}, r160);
  // Q8_0 is supported by the fused kernel and its 32-value blocks divide 640,
  // so the tensor is valid while K % 256 != 0 exercises the shape rejection.
  std::vector<std::byte> c640 = make_weights(quant::QuantType::Q8_0, rows, 640,
                                             0x7514);
  quant::QuantizedTensor Q640(quant::QuantType::Q8_0, {640, rows}, c640);
  check(Q4K.valid() && Q50.valid() && Q160.valid() && Q640.valid(),
        "mmq reject: tensors valid");
  if (!Q4K.valid() || !Q50.valid() || !Q160.valid() || !Q640.valid()) return;

  std::vector<float> hx(cols, 0.5f), hres(rows, 0.25f), hnorm(rows, 1.0f);
  std::vector<float> hbias(rows - 1, 0.0f);
  float *dx = nullptr, *dres = nullptr, *dy = nullptr;
  qcuda::BlockQ8_1Mmq *dyq = nullptr;
  const size_t y_bytes = rows * sizeof(float);
  const size_t yq_bytes = (rows / 128) * sizeof(qcuda::BlockQ8_1Mmq);
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dres, y_bytes) != cudaSuccess ||
      cudaMalloc(&dy, y_bytes) != cudaSuccess ||
      cudaMalloc(&dyq, yq_bytes) != cudaSuccess) {
    check(false, "mmq reject: cudaMalloc");
    return;
  }
  cudaMemcpy(dx, hx.data(), cols * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dres, hres.data(), y_bytes, cudaMemcpyHostToDevice);
  const std::vector<unsigned char> y_sentinel(y_bytes, 0xA5);
  const std::vector<unsigned char> yq_sentinel(yq_bytes, 0x5A);

  auto rejected = [&](const quant::QuantizedTensor &w, const float *x,
                      std::span<const float> bias, const float *res,
                      std::span<const float> nw, int nd,
                      const std::string &what, int norm_dim) {
    cudaMemcpy(dy, y_sentinel.data(), y_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dyq, yq_sentinel.data(), yq_bytes, cudaMemcpyHostToDevice);
    const bool ok = qcuda::fused_proj_residual_norm_mmq_q8_1_dev(
        w, bias, res, nw, 1e-5f, x, dy, dyq, norm_dim, nd);
    cudaDeviceSynchronize();
    std::vector<unsigned char> ya(y_bytes), qa(yq_bytes);
    cudaMemcpy(ya.data(), dy, y_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(qa.data(), dyq, yq_bytes, cudaMemcpyDeviceToHost);
    check(!ok, what + ": rejected");
    check(ya == y_sentinel, what + ": y untouched on rejection");
    check(qa == yq_sentinel, what + ": yq untouched on rejection");
  };

  rejected(Q50, dx, {}, dres, hnorm, 1, "unsupported Q5_0", int(rows));
  rejected(Q160, dx, {}, dres, hnorm, 1, "rows not multiple of 128", int(rows));
  rejected(Q640, dx, {}, dres, hnorm, 1, "cols not multiple of 256", int(rows));
  rejected(Q4K, dx, {}, dres, hnorm, -1, "negative norm_ds", int(rows));
  rejected(Q4K, dx, {}, dres, hnorm, 3, "norm_ds out of range", int(rows));
  rejected(Q4K, dx, {}, dres, hnorm, 1, "norm_dim mismatch", int(rows) * 2);
  rejected(Q4K, dx, {}, dres, std::span<const float>(hnorm.data(), rows - 32),
           1, "short norm_weight", int(rows));
  rejected(Q4K, dx, hbias, dres, hnorm, 1, "short bias", int(rows));
  rejected(Q4K, dx, {}, nullptr, hnorm, 1, "null residual", int(rows));
  rejected(Q4K, nullptr, {}, dres, hnorm, 1, "null activation", int(rows));
  ::setenv("SONICBOOM_MMQ_CFG", "0", 1);
  rejected(Q4K, dx, {}, dres, hnorm, 1, "pinned mmq config env", int(rows));
  ::unsetenv("SONICBOOM_MMQ_CFG");

  cudaFree(dyq);
  cudaFree(dy);
  cudaFree(dres);
  cudaFree(dx);
}

int run_mmq_child(const char *reduce_mode) {
  failures = 0;
  ::unsetenv("SONICBOOM_DECODE_GEMV_WP");
  ::unsetenv("SONICBOOM_GEMV_F32");
  if (reduce_mode && std::string_view(reduce_mode) != "default")
    ::setenv("SONICBOOM_REDUCE", reduce_mode, 1);
  else
    ::unsetenv("SONICBOOM_REDUCE");
  if (!qcuda::available()) return 77;
  if (!qcuda::q8_1_enabled()) {
    std::printf("FAIL: q8_1 path is disabled\n");
    return 1;
  }
  // Pin the Qwen2.5-7B projection shapes at the autotuner's CFG = 2 pick
  // (I = 64, 128 threads), so the fused kernel's narrow-tile path is compared
  // byte for byte against the unfused sequence.
  qcuda::mmq_up_pin_set_for_test(qcuda::MmqUpType::Q4_K, 128, 512,
                                 qcuda::MmqUpPin{1, 2, 2});
  qcuda::mmq_up_pin_set_for_test(qcuda::MmqUpType::Q4_K, 3584, 3584,
                                 qcuda::MmqUpPin{1, 2, 2});
  qcuda::mmq_up_pin_set_for_test(qcuda::MmqUpType::Q6_K, 3584, 18944,
                                 qcuda::MmqUpPin{1, 2, 2});
  const std::string prefix =
      "mmq reduce=" + std::string(reduce_mode ? reduce_mode : "default");
  struct Case {
    quant::QuantType type;
    const char *name;
  };
  const Case cases[] = {
      {quant::QuantType::Q4_K, "q4_K"},
      {quant::QuantType::Q5_K, "q5_K"},
      {quant::QuantType::Q6_K, "q6_K"},
      {quant::QuantType::Q8_0, "q8_0"},
      {quant::QuantType::Q3_K, "q3_K"},
  };
  for (const Case &c : cases) {
    for (int ds : {0, 1, 2}) {
      for (bool bias : {false, true}) {
        run_case_mmq(c.type, c.name, 128, 512, bias, false, ds, prefix);
      }
    }
  }
  for (uint64_t rows : {256ull, 384ull}) {
    run_case_mmq(quant::QuantType::Q4_K, "q4_K", rows, 1024, false, false, 1,
                 prefix);
    run_case_mmq(quant::QuantType::Q3_K, "q3_K", rows, 1024, true, true, 0,
                 prefix);
  }
  // Real Qwen2.5-7B o_proj shape (M = K = 3584, DS4): the multi-tile,
  // multi-K-iteration case the small shapes above do not cover.
  run_case_mmq(quant::QuantType::Q4_K, "q4_K", 3584, 3584, false, false, 1,
               prefix);
  run_case_mmq(quant::QuantType::Q6_K, "q6_K", 3584, 18944, false, false, 1,
               prefix);
  if (std::string_view(reduce_mode) == "default") testRejectionsMmq();
  qcuda::clear_cache();
  if (failures != 0) {
    std::printf("%s: %d failure(s)\n", prefix.c_str(), failures);
    std::fflush(stdout);
    return 1;
  }
  std::printf("%s: parity, determinism ok\n", prefix.c_str());
  std::fflush(stdout);
  return 0;
}

int run_child(int wp, const char *reduce_mode) {
  failures = 0;
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%d", wp);
  ::setenv("SONICBOOM_DECODE_GEMV_WP", buf, 1);
  ::unsetenv("SONICBOOM_GEMV_F32");
  if (reduce_mode && std::string_view(reduce_mode) != "default")
    ::setenv("SONICBOOM_REDUCE", reduce_mode, 1);
  else
    ::unsetenv("SONICBOOM_REDUCE");
  if (!qcuda::available()) return 77;
  if (!qcuda::q8_1_enabled()) {
    std::printf("FAIL: q8_1 path is disabled\n");
    return 1;
  }
  const std::string prefix =
      "wp=" + std::to_string(wp) + " reduce=" +
      std::string(reduce_mode ? reduce_mode : "default");
  struct Case {
    quant::QuantType type;
    const char *name;
  };
  const Case cases[] = {
      {quant::QuantType::Q4_K, "q4_K"},
      {quant::QuantType::Q5_K, "q5_K"},
      {quant::QuantType::Q6_K, "q6_K"},
      {quant::QuantType::Q8_0, "q8_0"},
      {quant::QuantType::Q3_K, "q3_K"},
      {quant::QuantType::Q5_0, "q5_0"},
  };
  for (const Case &c : cases) {
    for (bool bias : {false, true})
      run_case(c.type, c.name, bias, false, prefix);
  }
  run_case(quant::QuantType::Q4_K, "q4_K", false, true, prefix);
  if (wp == 1 && std::string_view(reduce_mode) == "default") testRejections();
  qcuda::clear_cache();
  if (failures != 0) {
    std::printf("%s: %d failure(s)\n", prefix.c_str(), failures);
    std::fflush(stdout);
    return 1;
  }
  std::printf("%s: parity, determinism ok\n", prefix.c_str());
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 2) return run_child(std::atoi(argv[1]), argv[2]);
  bool skipped = false;
  for (int wp : {1, 2, 4}) {
    for (const char *reduce : {"default", "df32", "f32"}) {
      const pid_t pid = fork();
      if (pid < 0) {
        std::printf("FAIL: fork failed\n");
        return 1;
      }
      if (pid == 0) {
        std::fflush(stdout);
        _exit(run_child(wp, reduce));
      }
      int status = 0;
      if (waitpid(pid, &status, 0) < 0) {
        std::printf("FAIL: waitpid failed\n");
        return 1;
      }
      if (WIFEXITED(status)) {
        const int code = WEXITSTATUS(status);
        if (code == 77) skipped = true;
        else if (code != 0) ++failures;
      } else {
        std::printf("FAIL: wp=%d reduce=%s child terminated by signal\n", wp,
                    reduce);
        ++failures;
      }
      if (skipped) break;
    }
    if (skipped) break;
  }
  for (const char *reduce : {"default", "df32", "f32"}) {
    if (skipped) break;
    const pid_t pid = fork();
    if (pid < 0) {
      std::printf("FAIL: mmq fork failed\n");
      return 1;
    }
    if (pid == 0) {
      std::fflush(stdout);
      _exit(run_mmq_child(reduce));
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
      std::printf("FAIL: mmq waitpid failed\n");
      return 1;
    }
    if (WIFEXITED(status)) {
      const int code = WEXITSTATUS(status);
      if (code == 77) skipped = true;
      else if (code != 0) ++failures;
    } else {
      std::printf("FAIL: mmq reduce=%s child terminated by signal\n", reduce);
      ++failures;
    }
  }
  if (skipped && failures == 0) return 77;
  if (failures != 0) {
    std::printf("fuse proj residual norm cuda: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("fuse proj residual norm cuda: all checks passed\n");
  return 0;
}
