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

// Round 64 Track 3: the load-time 128B-aligned SoA128 weight repack
// (SONICBOOM_SOA128=1) for Q4_K / Q5_K decode gemv.
//
// The SoA kernel changes only weight addressing; lane decomposition,
// summation order and the WP combine are the reference kernel's, so for every
// shape/format the output must be bit-identical to the packed AoS path
// (SONICBOOM_SOA128=0). Checked over even and odd blocks_per_row (including a
// single block), rows not a multiple of the warp tile, bias/add epilogue,
// 2/2 run determinism, and WP=1/2/4 launch splits.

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

std::vector<std::byte> make_weights(quant::QuantType type, uint64_t rows,
                                    uint64_t cols, uint64_t &seed) {
  const quant::QuantTypeInfo *info = quant::quant_type_info(type);
  const uint64_t nblocks = (rows * cols) / info->block_size;
  const uint64_t bpb = info->bytes_per_block;
  std::vector<std::byte> bytes(nblocks * bpb);
  for (std::byte &b : bytes) b = std::byte{uint8_t(splitmix(seed))};
  for (uint64_t b = 0; b < nblocks; ++b) {
    std::byte *p = bytes.data() + b * bpb;
    // d = 1.0, dmin = 0, scales = 0x11, random payload for qs/qh.
    put_half_one(p + 0);
    p[2] = p[3] = std::byte{0x00};
    for (int i = 4; i < 16; ++i) p[i] = std::byte{0x11};
  }
  return bytes;
}

bool run_shape(quant::QuantType type, const char *tname, uint64_t rows,
               uint64_t cols, uint32_t seed, std::vector<float> &x,
               const char *tag) {
  uint64_t s = seed;
  std::vector<std::byte> wbytes = make_weights(type, rows, cols, s);
  quant::QuantizedTensor W(type, {cols, rows}, wbytes);
  check(W.valid(), tag + std::string(": weight valid"));
  if (!W.valid()) return false;

  const size_t nblk = size_t(cols / 32);
  float *dx = nullptr;
  qcuda::BlockQ8_1 *dxq = nullptr;
  float *dy_aos = nullptr, *dy_soa = nullptr, *dy_soa2 = nullptr;
  float *dadd = nullptr;
  if (cudaMalloc(&dx, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dxq, nblk * sizeof(qcuda::BlockQ8_1)) != cudaSuccess ||
      cudaMalloc(&dy_aos, rows * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dy_soa, rows * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dy_soa2, rows * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dadd, rows * sizeof(float)) != cudaSuccess) {
    check(false, tag + std::string(": cudaMalloc"));
    cudaFree(dx); cudaFree(dxq); cudaFree(dy_aos);
    cudaFree(dy_soa); cudaFree(dy_soa2); cudaFree(dadd);
    return false;
  }
  check(cudaMemcpy(dx, x.data(), cols * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + std::string(": copy x"));
  check(qcuda::quantize_q8_1_dev(dx, dxq, int(nblk)),
        tag + std::string(": quantize_q8_1_dev"));

  std::vector<float> bias(rows), add(rows);
  uint64_t bs = seed ^ 0xabcdef0123456789ull;
  for (uint64_t r = 0; r < rows; ++r) {
    bias[r] = float(int64_t(splitmix(bs) >> 40) - (int64_t(1) << 23)) /
              float(int64_t(1) << 23);
    add[r] = 0.25f * bias[r] - 0.5f;
  }
  check(cudaMemcpy(dadd, add.data(), rows * sizeof(float),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        tag + std::string(": copy add"));

  // Packed AoS reference.
  ::setenv("SONICBOOM_SOA128", "0", 1);
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_aos, bias, dadd),
        tag + std::string(": AoS gemv"));
  check(!qcuda::soa128_weight_active(W),
        tag + std::string(": AoS path leaves SoA copy absent"));

  // SoA128 repack path, twice for determinism.
  ::setenv("SONICBOOM_SOA128", "1", 1);
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_soa, bias, dadd),
        tag + std::string(": SoA gemv run 0"));
  check(qcuda::soa128_weight_active(W),
        tag + std::string(": SoA copy active"));
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_soa2, bias, dadd),
        tag + std::string(": SoA gemv run 1"));

  std::vector<float> yaos(rows), ysoa(rows), ysoa2(rows);
  check(cudaMemcpy(yaos.data(), dy_aos, rows * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(ysoa.data(), dy_soa, rows * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(ysoa2.data(), dy_soa2, rows * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        tag + std::string(": copy y"));
  check(std::memcmp(yaos.data(), ysoa.data(), rows * sizeof(float)) == 0,
        tag + std::string(": SoA bit-identical to AoS (with bias+add)"));
  check(std::memcmp(ysoa.data(), ysoa2.data(), rows * sizeof(float)) == 0,
        tag + std::string(": SoA 2/2 bit-identical"));

  // No-epilogue parity too (the base kernel path).
  ::setenv("SONICBOOM_SOA128", "0", 1);
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_aos),
        tag + std::string(": AoS gemv no epilogue"));
  ::setenv("SONICBOOM_SOA128", "1", 1);
  check(qcuda::gemv_q8_1_dev(W, dxq, dy_soa),
        tag + std::string(": SoA gemv no epilogue"));
  check(cudaMemcpy(yaos.data(), dy_aos, rows * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(ysoa.data(), dy_soa, rows * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        tag + std::string(": copy y no ep"));
  check(std::memcmp(yaos.data(), ysoa.data(), rows * sizeof(float)) == 0,
        tag + std::string(": SoA bit-identical to AoS (no epilogue)"));

  // Sanity: output finite and not all zero.
  bool finite = true, nonzero = false;
  for (float v : ysoa) {
    if (!std::isfinite(v)) finite = false;
    if (v != 0.0f) nonzero = true;
  }
  check(finite, tag + std::string(": finite"));
  check(nonzero, tag + std::string(": non-zero"));

  cudaFree(dadd);
  cudaFree(dy_soa2);
  cudaFree(dy_soa);
  cudaFree(dy_aos);
  cudaFree(dxq);
  cudaFree(dx);
  (void)tname;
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
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
           float(int64_t(1) << 23);

  struct Case {
    quant::QuantType type;
    const char *name;
    uint64_t rows;
    uint64_t cols;
    uint32_t seed;
  };
  const Case cases[] = {
      {quant::QuantType::Q4_K, "q4_K", 128, 4096, 0x11111111u},
      {quant::QuantType::Q5_K, "q5_K", 128, 4096, 0x22222222u},
      {quant::QuantType::Q4_K, "q4_K", 64, 768, 0x33333333u},   // odd 3 blocks
      {quant::QuantType::Q5_K, "q5_K", 64, 768, 0x44444444u},   // odd 3 blocks
      {quant::QuantType::Q4_K, "q4_K", 37, 256, 0x55555555u},   // 1 block, odd rows
      {quant::QuantType::Q5_K, "q5_K", 37, 256, 0x66666666u},
      {quant::QuantType::Q5_K, "q5_K", 19, 1280, 0x77777777u},  // odd 5 blocks
  };
  for (const Case &c : cases) {
    const std::string tag = std::string("wp=") + std::to_string(wp) + " " +
                            c.name + " " + std::to_string(c.rows) + "x" +
                            std::to_string(c.cols);
    if (!run_shape(c.type, c.name, c.rows, c.cols, c.seed, x, tag.c_str()))
      ++failures;
  }
  qcuda::clear_cache();
  if (failures != 0) {
    std::printf("wp=%d: %d failure(s)\n", wp, failures);
    std::fflush(stdout);
    return 1;
  }
  std::printf("wp=%d: soa128 Q4_K/Q5_K bit-parity, determinism ok\n", wp);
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
    std::printf("soa128 gemv: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("soa128 gemv: all checks passed\n");
  return 0;
}
