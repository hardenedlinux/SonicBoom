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

// Round 63 Track 3: fused_gate_up_act_q8_1_dev vs the unfused sequence
// (gemv_q8_1_siblings_dev / gemv_q8_1_siblings_batched_dev followed by
// silu/gelu_mul_quantize_q8_1_dev).
//
// For Q4_K, Q5_K, Q6_K, Q8_0 and Q3_K (and mixed gate/up format pairs), with
// and without biases, at npos = 1 and npos = 3, both activations: the fused
// kernel's q8_1 output must be byte-identical to the unfused output, and two
// fused runs must be byte-identical (2/2 determinism). Unsupported inputs must
// return false without touching the output.

#include <sonicboom/quant/quantized_matmul_cuda.h>
#include <sonicboom/quant/quantized_tensor.h>

#include "../../core/src/quant/cuda_resident.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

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
        put_half_one(p + 0);
        p[2] = p[3] = std::byte{0x00};
        for (int i = 4; i < 16; ++i) p[i] = std::byte{0x11};
        break;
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
        put_half_one(p + 0);
        break;
      default:
        break;
    }
  }
  return bytes;
}

struct Case {
  quant::QuantType gate;
  quant::QuantType up;
  const char *name;
};

void run_case(const Case &c, bool gelu, bool with_bias, int npos,
              const std::string &tag) {
  const uint64_t cols = 512;
  const uint64_t rows = 64;
  const uint64_t blocks_per_row = cols / 32;
  std::vector<std::byte> gbytes = make_weights(c.gate, rows, cols, 0x1111);
  std::vector<std::byte> ubytes = make_weights(c.up, rows, cols, 0x2222);
  quant::QuantizedTensor G(c.gate, {cols, rows}, gbytes);
  quant::QuantizedTensor U(c.up, {cols, rows}, ubytes);
  check(G.valid() && U.valid(), tag + ": weights valid");
  if (!G.valid() || !U.valid()) return;

  std::vector<float> gbias, ubias;
  std::span<const float> gspan, uspan;
  if (with_bias) {
    uint64_t s = 0x3333;
    gbias.resize(rows);
    ubias.resize(rows);
    for (uint64_t r = 0; r < rows; ++r) {
      gbias[r] = float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
                 float(int64_t(1) << 23);
      ubias[r] = float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
                 float(int64_t(1) << 23);
    }
    gspan = gbias;
    uspan = ubias;
  }

  // Activations: [npos, cols], deterministic in [-1, 1].
  std::vector<float> hx(size_t(npos * cols));
  uint64_t xs = 0x4444;
  for (size_t i = 0; i < hx.size(); ++i)
    hx[i] = float(int64_t(splitmix(xs) >> 40) - (int64_t(1) << 23)) /
            float(int64_t(1) << 23);
  float *dx = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr;
  float *dgate = nullptr, *dup = nullptr;
  qcuda::BlockQ8_1 *dyq_fused = nullptr, *dyq_fused2 = nullptr,
                    *dyq_unfused = nullptr;
  const size_t xq_bytes = size_t(npos) * blocks_per_row * sizeof(qcuda::BlockQ8_1);
  const size_t yq_bytes = size_t(npos) * (rows / 32) * sizeof(qcuda::BlockQ8_1);
  const size_t y_bytes = size_t(npos) * rows * sizeof(float);
  bool alloc_ok =
      cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&dxq, xq_bytes) == cudaSuccess &&
      cudaMalloc(&dgate, y_bytes) == cudaSuccess &&
      cudaMalloc(&dup, y_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused2, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_unfused, yq_bytes) == cudaSuccess;
  check(alloc_ok, tag + ": cudaMalloc");
  if (!alloc_ok) return;
  check(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + ": copy x");
  check(qcuda::quantize_q8_1_dev(dx, dxq, int(npos * blocks_per_row)),
        tag + ": quantize x");

  // Unfused: merged sibling gemv, then act*up -> q8_1.
  qcuda::GemvSibling gs{&G, gspan, dgate};
  qcuda::GemvSibling us{&U, uspan, dup};
  qcuda::GemvSibling sibs[2] = {gs, us};
  bool unfused_ok =
      npos == 1 ? qcuda::gemv_q8_1_siblings_dev(sibs, dxq)
                : qcuda::gemv_q8_1_siblings_batched_dev(sibs, dxq, npos);
  check(unfused_ok, tag + ": unfused sibling gemv");
  bool act_ok =
      gelu ? qcuda::gelu_mul_quantize_q8_1_dev(dgate, dup, dyq_unfused,
                                               int(rows), npos)
           : qcuda::silu_mul_quantize_q8_1_dev(dgate, dup, dyq_unfused,
                                               int(rows), npos);
  check(act_ok, tag + ": unfused act mul quantize");

  // Fused, twice.
  check(qcuda::fused_gate_up_act_q8_1_dev(G, gspan, U, uspan, dxq, dyq_fused,
                                          npos, gelu),
        tag + ": fused launch 0");
  check(qcuda::fused_gate_up_act_q8_1_dev(G, gspan, U, uspan, dxq, dyq_fused2,
                                          npos, gelu),
        tag + ": fused launch 1");
  check(cudaDeviceSynchronize() == cudaSuccess, tag + ": sync");

  std::vector<unsigned char> yf(yq_bytes), yf2(yq_bytes), yu(yq_bytes);
  check(cudaMemcpy(yf.data(), dyq_fused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused");
  check(cudaMemcpy(yf2.data(), dyq_fused2, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused 2");
  check(cudaMemcpy(yu.data(), dyq_unfused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused");
  check(std::memcmp(yf.data(), yf2.data(), yq_bytes) == 0,
        tag + ": fused 2/2 bit-identical");
  if (std::memcmp(yf.data(), yu.data(), yq_bytes) != 0) {
    size_t at = 0;
    while (at < yq_bytes && yf[at] == yu[at]) ++at;
    check(false, tag + ": fused != unfused at byte " + std::to_string(at));
  }

  cudaFree(dyq_unfused);
  cudaFree(dyq_fused2);
  cudaFree(dyq_fused);
  cudaFree(dup);
  cudaFree(dgate);
  cudaFree(dxq);
  cudaFree(dx);
}

void testUnsupported() {
  const uint64_t cols = 512, rows = 64;
  // Q5_0 is outside the fused kernel's supported set.
  const quant::QuantTypeInfo *info =
      quant::quant_type_info(quant::QuantType::Q5_0);
  std::vector<std::byte> gbytes((rows * cols) / info->block_size *
                                info->bytes_per_block);
  std::vector<std::byte> ubytes =
      make_weights(quant::QuantType::Q4_K, rows, cols, 0x5555);
  quant::QuantizedTensor G(quant::QuantType::Q5_0, {cols, rows}, gbytes);
  quant::QuantizedTensor U(quant::QuantType::Q4_K, {cols, rows}, ubytes);
  check(G.valid() && U.valid(), "unsupported: tensors valid");
  if (!G.valid() || !U.valid()) return;
  std::vector<float> hx(cols, 0.5f);
  float *dx = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr, *dyq = nullptr;
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dxq, (cols / 32) * sizeof(qcuda::BlockQ8_1)) != cudaSuccess ||
      cudaMalloc(&dyq, (rows / 32) * sizeof(qcuda::BlockQ8_1)) != cudaSuccess) {
    check(false, "unsupported: cudaMalloc");
    return;
  }
  cudaMemcpy(dx, hx.data(), cols * sizeof(float), cudaMemcpyHostToDevice);
  qcuda::quantize_q8_1_dev(dx, dxq, int(cols / 32));
  std::vector<unsigned char> sentinel((rows / 32) * sizeof(qcuda::BlockQ8_1),
                                      0xA5);
  cudaMemcpy(dyq, sentinel.data(), sentinel.size(), cudaMemcpyHostToDevice);
  check(!qcuda::fused_gate_up_act_q8_1_dev(G, {}, U, {}, dxq, dyq, 1, false),
        "unsupported: Q5_0 gate rejected");
  std::vector<unsigned char> after(sentinel.size());
  cudaMemcpy(after.data(), dyq, after.size(), cudaMemcpyDeviceToHost);
  check(after == sentinel, "unsupported: output untouched on rejection");
  cudaFree(dyq);
  cudaFree(dxq);
  cudaFree(dx);
}

// --- Batched MMQ form (decode/verify): fused_gate_up_act_mmq_q8_1_dev -------
//
// Fused gate/up MMQ + act + block_q8_1_mmq quantize must be byte-identical to
// matmul_mmq_q8_dev(gate/up) followed by gelu/silu_mul_quantize_mmq_q8_1_dev
// for every supported gate/up type pair, both output layouts (D4/DS4), both
// activations and n in {1, 8}; two fused launches must also be identical.

size_t mmq_blocks(int64_t K, int n) {
  int64_t planes = K / 128;
  if (planes & 1) ++planes;
  return size_t(planes) * size_t(n) + 128;  // + J_max tail guard
}

int mmq_input_ds(quant::QuantType t) {
  return (t == quant::QuantType::Q4_K || t == quant::QuantType::Q5_K)
             ? qcuda::MmqDsDS4
             : qcuda::MmqDsD4;
}

void run_mmq_case(const Case &c, bool gelu, int ds, int npos,
                  const std::string &tag) {
  const uint64_t cols = 512;
  const uint64_t rows = 128;
  std::vector<std::byte> gbytes = make_weights(c.gate, rows, cols, 0x6161);
  std::vector<std::byte> ubytes = make_weights(c.up, rows, cols, 0x6262);
  quant::QuantizedTensor G(c.gate, {cols, rows}, gbytes);
  quant::QuantizedTensor U(c.up, {cols, rows}, ubytes);
  check(G.valid() && U.valid(), tag + ": weights valid");
  if (!G.valid() || !U.valid()) return;

  std::vector<float> hx(size_t(npos * cols));
  uint64_t xs = 0x6464;
  for (size_t i = 0; i < hx.size(); ++i)
    hx[i] = float(int64_t(splitmix(xs) >> 40) - (int64_t(1) << 23)) /
            float(int64_t(1) << 23);
  float *dx = nullptr;
  qcuda::BlockQ8_1Mmq *dxq = nullptr;
  float *dgate = nullptr, *dup = nullptr;
  qcuda::BlockQ8_1Mmq *dyq_fused = nullptr, *dyq_fused2 = nullptr,
                      *dyq_unfused = nullptr;
  const size_t xq_bytes = mmq_blocks(cols, npos) * sizeof(qcuda::BlockQ8_1Mmq);
  const size_t yq_bytes = size_t(rows / 128) * npos *
                          sizeof(qcuda::BlockQ8_1Mmq);
  const size_t y_bytes = size_t(npos) * rows * sizeof(float);
  bool alloc_ok =
      cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&dxq, xq_bytes) == cudaSuccess &&
      cudaMalloc(&dgate, y_bytes) == cudaSuccess &&
      cudaMalloc(&dup, y_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_fused2, yq_bytes) == cudaSuccess &&
      cudaMalloc(&dyq_unfused, yq_bytes) == cudaSuccess;
  check(alloc_ok, tag + ": cudaMalloc");
  if (!alloc_ok) return;
  check(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + ": copy x");
  check(cudaMemset(dxq, 0, xq_bytes) == cudaSuccess, tag + ": zero xq");
  check(qcuda::quantize_mmq_q8_1_dev(dx, dxq, int(cols), npos,
                                     mmq_input_ds(c.gate)),
        tag + ": quantize xq");

  // Unfused: two MMQ matmuls into f32, then act*up -> block_q8_1_mmq.
  check(qcuda::matmul_mmq_q8_dev(G, dxq, dgate, npos,
                                 qcuda::MmqDecomp::Auto),
        tag + ": unfused gate mmq");
  check(qcuda::matmul_mmq_q8_dev(U, dxq, dup, npos, qcuda::MmqDecomp::Auto),
        tag + ": unfused up mmq");
  bool act_ok =
      gelu ? qcuda::gelu_mul_quantize_mmq_q8_1_dev(dgate, dup, dyq_unfused,
                                                   int(rows), npos, ds)
           : qcuda::silu_mul_quantize_mmq_q8_1_dev(dgate, dup, dyq_unfused,
                                                   int(rows), npos, ds);
  check(act_ok, tag + ": unfused act mul quantize mmq");

  // Fused, twice.
  check(qcuda::fused_gate_up_act_mmq_q8_1_dev(G, U, dxq, dyq_fused, npos, ds,
                                              gelu),
        tag + ": fused mmq launch 0");
  check(qcuda::fused_gate_up_act_mmq_q8_1_dev(G, U, dxq, dyq_fused2, npos, ds,
                                              gelu),
        tag + ": fused mmq launch 1");
  check(cudaDeviceSynchronize() == cudaSuccess, tag + ": sync");

  std::vector<unsigned char> yf(yq_bytes), yf2(yq_bytes), yu(yq_bytes);
  check(cudaMemcpy(yf.data(), dyq_fused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused");
  check(cudaMemcpy(yf2.data(), dyq_fused2, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy fused 2");
  check(cudaMemcpy(yu.data(), dyq_unfused, yq_bytes, cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        tag + ": copy unfused");
  check(std::memcmp(yf.data(), yf2.data(), yq_bytes) == 0,
        tag + ": fused 2/2 bit-identical");
  if (std::memcmp(yf.data(), yu.data(), yq_bytes) != 0) {
    size_t at = 0;
    while (at < yq_bytes && yf[at] == yu[at]) ++at;
    check(false, tag + ": fused != unfused at byte " + std::to_string(at));
  }

  cudaFree(dyq_unfused);
  cudaFree(dyq_fused2);
  cudaFree(dyq_fused);
  cudaFree(dup);
  cudaFree(dgate);
  cudaFree(dxq);
  cudaFree(dx);
}

void testMmqCases() {
  const Case cases[] = {
      {quant::QuantType::Q4_K, quant::QuantType::Q4_K, "mmq q4_K/q4_K"},
      {quant::QuantType::Q5_K, quant::QuantType::Q5_K, "mmq q5_K/q5_K"},
      {quant::QuantType::Q6_K, quant::QuantType::Q6_K, "mmq q6_K/q6_K"},
      {quant::QuantType::Q8_0, quant::QuantType::Q8_0, "mmq q8_0/q8_0"},
      {quant::QuantType::Q3_K, quant::QuantType::Q3_K, "mmq q3_K/q3_K"},
      {quant::QuantType::Q4_K, quant::QuantType::Q5_K, "mmq q4_K/q5_K"},
      {quant::QuantType::Q5_K, quant::QuantType::Q4_K, "mmq q5_K/q4_K"},
      {quant::QuantType::Q6_K, quant::QuantType::Q3_K, "mmq q6_K/q3_K"},
      {quant::QuantType::Q8_0, quant::QuantType::Q3_K, "mmq q8_0/q3_K"},
  };
  for (const Case &c : cases) {
    for (bool gelu : {false, true}) {
      const char *act = gelu ? "gelu" : "silu";
      for (int ds : {0, 1}) {
        for (int npos : {1, 8}) {
          const std::string tag = std::string(c.name) + " " + act + " ds=" +
                                  std::to_string(ds) + " npos=" +
                                  std::to_string(npos);
          run_mmq_case(c, gelu, ds, npos, tag);
        }
      }
    }
  }
}

void testMmqUnsupported() {
  const uint64_t cols = 512, rows = 128;
  std::vector<std::byte> q4bytes =
      make_weights(quant::QuantType::Q4_K, rows, cols, 0x7171);
  std::vector<std::byte> q5_0bytes =
      make_weights(quant::QuantType::Q5_0, rows, cols, 0x7272);
  std::vector<std::byte> q4_0bytes =
      make_weights(quant::QuantType::Q4_0, rows, cols, 0x7373);
  std::vector<std::byte> q3bytes =
      make_weights(quant::QuantType::Q3_K, rows, cols, 0x7474);
  quant::QuantizedTensor Q4(quant::QuantType::Q4_K, {cols, rows}, q4bytes);
  quant::QuantizedTensor Q50(quant::QuantType::Q5_0, {cols, rows}, q5_0bytes);
  quant::QuantizedTensor Q40(quant::QuantType::Q4_0, {cols, rows}, q4_0bytes);
  quant::QuantizedTensor Q3(quant::QuantType::Q3_K, {cols, rows}, q3bytes);
  check(Q4.valid() && Q50.valid() && Q40.valid() && Q3.valid(),
        "mmq unsupported: tensors valid");
  if (!Q4.valid() || !Q50.valid() || !Q40.valid() || !Q3.valid()) return;

  const uint64_t bad_rows = 64;
  std::vector<std::byte> short_bytes =
      make_weights(quant::QuantType::Q4_K, bad_rows, cols, 0x7575);
  quant::QuantizedTensor Q4Short(quant::QuantType::Q4_K, {cols, bad_rows},
                                 short_bytes);
  const uint64_t bad_cols = 384;
  std::vector<std::byte> narrow_bytes =
      make_weights(quant::QuantType::Q8_0, rows, bad_cols, 0x7676);
  quant::QuantizedTensor Q4Narrow(quant::QuantType::Q8_0, {bad_cols, rows},
                                  narrow_bytes);
  check(Q4Short.valid() && Q4Narrow.valid(),
        "mmq unsupported: bad-shape tensors valid");
  if (!Q4Short.valid() || !Q4Narrow.valid()) return;

  std::vector<float> hx(cols, 0.5f);
  float *dx = nullptr;
  qcuda::BlockQ8_1Mmq *dxq = nullptr;
  qcuda::BlockQ8_1Mmq *dyq = nullptr;
  const size_t xq_bytes = mmq_blocks(cols, 1) * sizeof(qcuda::BlockQ8_1Mmq);
  const size_t yq_bytes = (rows / 128) * sizeof(qcuda::BlockQ8_1Mmq);
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dxq, xq_bytes) != cudaSuccess ||
      cudaMalloc(&dyq, yq_bytes) != cudaSuccess) {
    check(false, "mmq unsupported: cudaMalloc");
    return;
  }
  cudaMemcpy(dx, hx.data(), cols * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemset(dxq, 0, xq_bytes);
  qcuda::quantize_mmq_q8_1_dev(dx, dxq, int(cols), 1, qcuda::MmqDsDS4);
  const std::vector<unsigned char> sentinel(yq_bytes, 0xA5);

  auto rejected = [&](const quant::QuantizedTensor &g,
                      const quant::QuantizedTensor &u, int n, int ds,
                      const std::string &what, const char *env_name = nullptr,
                      const char *env_val = nullptr) {
    cudaMemcpy(dyq, sentinel.data(), sentinel.size(), cudaMemcpyHostToDevice);
    if (env_name) ::setenv(env_name, env_val, 1);
    const bool ok =
        qcuda::fused_gate_up_act_mmq_q8_1_dev(g, u, dxq, dyq, n, ds, false);
    if (env_name) ::unsetenv(env_name);
    cudaDeviceSynchronize();
    std::vector<unsigned char> after(sentinel.size());
    cudaMemcpy(after.data(), dyq, after.size(), cudaMemcpyDeviceToHost);
    check(!ok, what + ": rejected");
    check(after == sentinel, what + ": output untouched on rejection");
  };

  rejected(Q50, Q4, 1, 1, "mmq unsupported Q5_0 gate");
  rejected(Q40, Q40, 1, 0, "mmq unsupported Q4_0 pair");
  rejected(Q4, Q3, 1, 1, "mmq mixed input layout");
  rejected(Q4Short, Q4Short, 1, 1, "mmq rows not multiple of 128");
  rejected(Q4Narrow, Q4Narrow, 1, 1, "mmq cols not multiple of 256");
  rejected(Q4, Q4, 9, 1, "mmq n>8");
  rejected(Q4, Q4, 1, 2, "mmq ds out of range");
  rejected(Q4, Q4, 1, 1, "mmq env MMQ_CFG", "SONICBOOM_MMQ_CFG", "0");
  rejected(Q4, Q4, 1, 1, "mmq env MMQ_J", "SONICBOOM_MMQ_J", "4");

  cudaFree(dyq);
  cudaFree(dxq);
  cudaFree(dx);
}

}  // namespace

int main() {
  // Pin the unfused sibling gemv to the reference WP = 1 arithmetic the fused
  // kernel matches bit-for-bit.
  ::setenv("SONICBOOM_DECODE_GEMV_WP", "1", 1);
  ::setenv("SONICBOOM_VERIFY_GEMV_WP", "1", 1);
  if (!qcuda::available()) return 77;
  if (!qcuda::q8_1_enabled()) {
    std::printf("FAIL: q8_1 path is disabled\n");
    return 1;
  }
  const Case cases[] = {
      {quant::QuantType::Q4_K, quant::QuantType::Q4_K, "q4_K/q4_K"},
      {quant::QuantType::Q5_K, quant::QuantType::Q5_K, "q5_K/q5_K"},
      {quant::QuantType::Q6_K, quant::QuantType::Q6_K, "q6_K/q6_K"},
      {quant::QuantType::Q8_0, quant::QuantType::Q8_0, "q8_0/q8_0"},
      {quant::QuantType::Q3_K, quant::QuantType::Q3_K, "q3_K/q3_K"},
      {quant::QuantType::Q4_K, quant::QuantType::Q6_K, "q4_K/q6_K"},
      {quant::QuantType::Q8_0, quant::QuantType::Q3_K, "q8_0/q3_K"},
  };
  for (const Case &c : cases) {
    for (bool gelu : {false, true}) {
      const char *act = gelu ? "gelu" : "silu";
      for (bool bias : {false, true}) {
        for (int npos : {1, 3}) {
          const std::string tag = std::string(c.name) + " " + act +
                                  (bias ? " bias" : " nobias") + " npos=" +
                                  std::to_string(npos);
          run_case(c, gelu, bias, npos, tag);
        }
      }
    }
  }
  testUnsupported();
  testMmqCases();
  testMmqUnsupported();
  qcuda::clear_cache();
  if (failures != 0) {
    std::printf("fuse gate_up act cuda: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("fuse gate_up act cuda: all checks passed\n");
  return 0;
}
