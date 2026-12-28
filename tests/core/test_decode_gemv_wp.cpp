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

// Round 63 Track 2: the SM-aware multi-warp-per-row n == 1 decode GEMV
// (SONICBOOM_DECODE_GEMV_WP=1|2|4) over Q4_K, Q5_K, Q6_K, Q8_0 and Q3_K.
//
// Each WP runs in its own forked process because the environment pin is read
// once per process. For every format the test checks:
//   * parity against the CPU dequantize + double-accumulated dot product
//     (quantization is accounted for on the reference side);
//   * bit-identical decode output across two runs (2/2 determinism);
//   * bit-identical decode vs the batched verify kernel at the same WP split
//     (the spec-identity guarantee: verify row p equals decode on row p).

#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul_cuda.h>
#include <sonicboom/quant/quantized_tensor.h>

#include "../../core/src/quant/cuda_resident.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
  p[1] = std::byte{0x3c};  // fp16 1.0, little-endian
}

// A deterministic, finite block stream for `type`: random payload bytes with
// the fp16 scale fields pinned to 1.0 (and dmin = 0), so dequantization is
// bounded and free of NaN/Inf.
std::vector<std::byte> make_weights(quant::QuantType type, uint64_t rows,
                                    uint64_t cols, uint64_t &seed) {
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

bool run_one(quant::QuantType type, const char *name, const std::vector<float> &x) {
  const uint64_t rows = 128;
  const uint64_t cols = 4096;
  uint64_t seed = 0x1234567890abcdefull;
  std::vector<std::byte> wbytes = make_weights(type, rows, cols, seed);
  quant::QuantizedTensor W(type, {cols, rows}, wbytes);
  check(W.valid(), std::string(name) + ": weight tensor valid");
  if (!W.valid()) return false;

  std::vector<float> wdeq(size_t(rows * cols));
  check(quant::dequantize_f32(W, wdeq.data(), wdeq.size()),
        std::string(name) + ": CPU dequant");
  for (float v : wdeq)
    if (!std::isfinite(v)) {
      check(false, std::string(name) + ": dequantized weight finite");
      return false;
    }
  check(quant::quant_type_info(type)->block_size == W.block_size(),
        std::string(name) + ": block size");

  // Upload x, quantize it on device and bring the q8_1 blocks back so the CPU
  // reference uses the exact quantized activation.
  float *dx = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr;
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess) {
    check(false, std::string(name) + ": cudaMalloc dx");
    return false;
  }
  if (cudaMalloc(&dxq, (cols / 32) * sizeof(qcuda::BlockQ8_1)) != cudaSuccess) {
    cudaFree(dx);
    check(false, std::string(name) + ": cudaMalloc dxq");
    return false;
  }
  check(cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice) ==
            cudaSuccess,
        std::string(name) + ": copy x");
  check(qcuda::quantize_q8_1_dev(dx, dxq, int(cols / 32)),
        std::string(name) + ": quantize_q8_1_dev");
  std::vector<qcuda::BlockQ8_1> hxq(cols / 32);
  check(cudaMemcpy(hxq.data(), dxq, hxq.size() * sizeof(qcuda::BlockQ8_1),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        std::string(name) + ": copy xq back");
  std::vector<double> xdeq(cols);
  for (uint64_t k = 0; k < cols; ++k) {
    const qcuda::BlockQ8_1 &blk = hxq[k / 32];
    xdeq[k] = double(blk.d) * double(blk.qs[k % 32]);
  }

  // Decode (n == 1) twice: 2/2 bit-identical determinism.
  float *dy0 = nullptr, *dy1 = nullptr;
  if (cudaMalloc(&dy0, rows * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dy1, rows * sizeof(float)) != cudaSuccess) {
    check(false, std::string(name) + ": cudaMalloc dy");
    return false;
  }
  check(qcuda::gemv_q8_1_dev(W, dxq, dy0),
        std::string(name) + ": gemv_q8_1_dev run 0");
  check(qcuda::gemv_q8_1_dev(W, dxq, dy1),
        std::string(name) + ": gemv_q8_1_dev run 1");
  std::vector<float> y0(rows), y1(rows);
  check(cudaMemcpy(y0.data(), dy0, rows * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        std::string(name) + ": copy y0");
  check(cudaMemcpy(y1.data(), dy1, rows * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        std::string(name) + ": copy y1");
  check(std::memcmp(y0.data(), y1.data(), rows * sizeof(float)) == 0,
        std::string(name) + ": decode 2/2 bit-identical");

  // Parity against the CPU reference (dequantized W and dequantized q8_1 x).
  double worst = 0.0;
  for (uint64_t r = 0; r < rows; ++r) {
    double ref = 0.0, sumabs = 0.0;
    const float *wr = wdeq.data() + r * cols;
    for (uint64_t k = 0; k < cols; ++k) {
      const double t = double(wr[k]) * xdeq[k];
      ref += t;
      sumabs += std::fabs(t);
    }
    const double got = double(y0[r]);
    const double err = std::fabs(got - ref);
    const double tol = 1e-3 * (sumabs + 1.0) + 1e-4;
    if (err > worst) worst = err;
    if (!(err <= tol)) {
      check(false, std::string(name) + ": row " + std::to_string(r) +
                       " got " + std::to_string(got) + " ref " +
                       std::to_string(ref));
      break;
    }
  }
  (void)worst;

  // Verify (n == 3) batched arithmetic vs decode, at the same WP split.
  // Positions 0..2 use x, 0.5*x and -x; decode each position separately and
  // compare bit-for-bit with the batched launch's row.
  constexpr int kN = 3;
  std::vector<float> hx3(size_t(kN * cols));
  for (int p = 0; p < kN; ++p) {
    const float scale = p == 0 ? 1.0f : (p == 1 ? 0.5f : -1.0f);
    for (uint64_t k = 0; k < cols; ++k) hx3[size_t(p) * cols + k] = x[k] * scale;
  }
  qcuda::BlockQ8_1 *dxq3 = nullptr;
  float *dy3 = nullptr;
  if (cudaMalloc(&dxq3, size_t(kN) * (cols / 32) * sizeof(qcuda::BlockQ8_1)) !=
          cudaSuccess ||
      cudaMalloc(&dy3, size_t(kN) * rows * sizeof(float)) != cudaSuccess) {
    check(false, std::string(name) + ": cudaMalloc verify buffers");
    return false;
  }
  for (int p = 0; p < kN; ++p) {
    if (cudaMemcpy(dx, hx3.data() + size_t(p) * cols, cols * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      check(false, std::string(name) + ": copy x3 row");
      break;
    }
    check(qcuda::quantize_q8_1_dev(dx, dxq3 + size_t(p) * (cols / 32),
                                   int(cols / 32)),
          std::string(name) + ": quantize x3 row");
  }
  check(qcuda::gemv_q8_1_batched_dev(W, dxq3, dy3, kN),
        std::string(name) + ": gemv_q8_1_batched_dev");
  std::vector<float> y3(size_t(kN) * rows);
  check(cudaMemcpy(y3.data(), dy3, y3.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        std::string(name) + ": copy y3");
  for (int p = 0; p < kN; ++p) {
    // Position 0's decode result is already y0; decode positions 1 and 2.
    std::vector<float> ydec(rows);
    if (p == 0) {
      ydec = y0;
    } else {
      if (cudaMemcpy(dx, hx3.data() + size_t(p) * cols, cols * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, std::string(name) + ": copy decode row");
        break;
      }
      check(qcuda::quantize_q8_1_dev(dx, dxq, int(cols / 32)),
            std::string(name) + ": quantize decode row");
      check(qcuda::gemv_q8_1_dev(W, dxq, dy0),
            std::string(name) + ": decode row");
      check(cudaMemcpy(ydec.data(), dy0, rows * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
            std::string(name) + ": copy decode row");
    }
    check(std::memcmp(ydec.data(), y3.data() + size_t(p) * rows,
                      rows * sizeof(float)) == 0,
          std::string(name) + ": verify row " + std::to_string(p) +
              " bit-identical to decode");
  }

  cudaFree(dxq3);
  cudaFree(dy3);
  cudaFree(dy1);
  cudaFree(dy0);
  cudaFree(dxq);
  cudaFree(dx);
  return true;
}

int run_child(int wp) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%d", wp);
  ::setenv("SONICBOOM_DECODE_GEMV_WP", buf, 1);
  ::unsetenv("SONICBOOM_GEMV_F32");
  if (!qcuda::available()) return 77;
  if (!qcuda::q8_1_enabled()) {
    std::printf("FAIL: q8_1 path is disabled\n");
    return 1;
  }
  std::vector<float> x(4096);
  uint64_t s = 0xfeedfacecafebeefull;
  for (size_t i = 0; i < x.size(); ++i) {
    // deterministic values in [-1, 1]
    x[i] = float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
           float(int64_t(1) << 23);
  }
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
    const std::string tag = std::string("wp=") + std::to_string(wp) + " " +
                            c.name;
    if (!run_one(c.type, tag.c_str(), x)) ++failures;
  }
  qcuda::clear_cache();
  if (failures != 0) {
    std::printf("wp=%d: %d failure(s)\n", wp, failures);
    std::fflush(stdout);
    return 1;
  }
  std::printf("wp=%d: q4_K/q5_K/q6_K/q8_0/q3_K parity, determinism, verify ok\n",
              wp);
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) return run_child(std::atoi(argv[1]));
  bool skipped = false;
  for (int wp : {1, 2, 4}) {
    const pid_t pid = fork();
    if (pid < 0) {
      std::printf("FAIL: fork failed\n");
      return 1;
    }
    if (pid == 0) {
      std::fflush(stdout);
      _exit(run_child(wp));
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
      std::printf("FAIL: wp=%d child terminated by signal\n", wp);
      ++failures;
    }
    if (skipped) break;
  }
  if (skipped && failures == 0) return 77;
  if (failures != 0) {
    std::printf("decode gemv wp: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("decode gemv wp: all checks passed\n");
  return 0;
}
