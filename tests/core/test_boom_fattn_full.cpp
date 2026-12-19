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

// Non-causal tensor-core full attention (head_dim 128): correctness against the
// scalar sdpa reference over square and cross shapes (tile multiples and tails),
// bitwise determinism across repeated calls, and a microbenchmark table against
// the scalar kernel and the DiT full-attention class.

#include <sonicboom/nn/cuda_elementwise.h>

#include <cuda_runtime.h>

#include "../../core/src/model/wan_dit_kernels.h"
#include "../../core/src/nn/cuda_resident.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kHeads = 24;
constexpr int kHeadDim = 128;
constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

int g_failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

float urand(uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return float(double((s >> 11) & ((1ull << 53) - 1)) / double(1ull << 53));
}

void fill(std::vector<float>& v, uint64_t& seed, float amp) {
  for (float& x : v) x = (urand(seed) * 2.0f - 1.0f) * amp;
}

bool alloc_upload(const std::vector<float>& h, float** d) {
  if (cudaMalloc(d, h.size() * sizeof(float)) != cudaSuccess) return false;
  return cudaMemcpy(*d, h.data(), h.size() * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

struct Stat {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  bool finite = true;
};

Stat compare(const std::vector<float>& got, const std::vector<float>& ref) {
  Stat st;
  double sum_d2 = 0.0, sum_r2 = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
    if (!std::isfinite(g)) st.finite = false;
    const double d = std::fabs(g - r);
    if (d > st.max_abs) st.max_abs = d;
    sum_d2 += d * d;
    sum_r2 += r * r;
  }
  st.rel_l2 = sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2);
  return st;
}

void set_prec(bool split) {
  setenv("SONICBOOM_FATTN_FULL_PREC", split ? "split" : "f16", 1);
}

bool run_correctness(long q_rows, long kv_rows, int batch, uint64_t seed,
                     bool split) {
  set_prec(split);
  const size_t q_n =
      (size_t)batch * (size_t)q_rows * kHeads * kHeadDim;
  const size_t kv_n =
      (size_t)batch * (size_t)kv_rows * kHeads * kHeadDim;
  std::vector<float> hq(q_n), hk(kv_n), hv(kv_n), h1(q_n), h2(q_n), href(q_n);
  fill(hq, seed, 0.5f);
  fill(hk, seed, 0.5f);
  fill(hv, seed, 0.5f);

  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *d1 = nullptr,
        *d2 = nullptr, *dref = nullptr;
  bool ok = alloc_upload(hq, &dq) && alloc_upload(hk, &dk) &&
            alloc_upload(hv, &dv) &&
            cudaMalloc(&d1, q_n * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d2, q_n * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&dref, q_n * sizeof(float)) == cudaSuccess;
  check(ok, "alloc for shape");
  if (ok) {
    const bool r1 = sonicboom::nn::cuda::boom_fattn_full_f32_dev(
        dq, dk, dv, q_rows, kv_rows, kHeads, kHeadDim, kScale, d1, batch);
    check(r1, "boom_fattn_full run 1 returned true");
    check(cudaDeviceSynchronize() == cudaSuccess, "run 1 sync");
    check(cudaGetLastError() == cudaSuccess, "run 1 cuda error");

    const bool r2 = sonicboom::nn::cuda::boom_fattn_full_f32_dev(
        dq, dk, dv, q_rows, kv_rows, kHeads, kHeadDim, kScale, d2, batch);
    check(r2, "boom_fattn_full run 2 returned true");
    check(cudaDeviceSynchronize() == cudaSuccess, "run 2 sync");

    const bool rr = sonicboom::wan::cuda_dit::sdpa(
        dq, dk, dv, q_rows, kv_rows, kHeads, kHeadDim, kScale, dref, batch);
    check(rr, "scalar sdpa reference returned true");
    check(cudaDeviceSynchronize() == cudaSuccess, "ref sync");

    check(cudaMemcpy(h1.data(), d1, q_n * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download run 1");
    check(cudaMemcpy(h2.data(), d2, q_n * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download run 2");
    check(cudaMemcpy(href.data(), dref, q_n * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download ref");

    const bool bitwise = std::memcmp(h1.data(), h2.data(),
                                     q_n * sizeof(float)) == 0;
    const Stat st = compare(h1, href);
    std::printf(
        "shape q=%ld kv=%ld b=%d prec=%s: max_abs=%.6g rel_l2=%.6g "
        "bitwise=%s\n",
        q_rows, kv_rows, batch, split ? "split" : "f16", st.max_abs,
        st.rel_l2, bitwise ? "yes" : "NO");
    check(st.finite, "output finite");
    check(st.max_abs < 5e-3, "max_abs_diff < 5e-3");
    check(st.rel_l2 < 5e-4, "rel_l2 < 5e-4");
    check(bitwise, split ? "split Run1 == Run2 bitwise"
                         : "f16 Run1 == Run2 bitwise");
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(d1);
  cudaFree(d2);
  cudaFree(dref);
  return ok;
}

void bench_shape(long q_rows, long kv_rows) {
  const size_t q_n = (size_t)q_rows * kHeads * kHeadDim;
  const size_t kv_n = (size_t)kv_rows * kHeads * kHeadDim;
  std::vector<float> hq(q_n), hk(kv_n), hv(kv_n);
  uint64_t seed = 0xbeef + (uint64_t)q_rows * 1315423911ull + kv_rows;
  fill(hq, seed, 0.5f);
  fill(hk, seed, 0.5f);
  fill(hv, seed, 0.5f);
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr,
        *dref = nullptr;
  if (!(alloc_upload(hq, &dq) && alloc_upload(hk, &dk) &&
        alloc_upload(hv, &dv) &&
        cudaMalloc(&dout, q_n * sizeof(float)) == cudaSuccess)) {
    check(false, "bench alloc");
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
    return;
  }

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);

  auto time_boom = [&](bool split) {
    set_prec(split);
    // Warm space and JIT/tune state.
    sonicboom::nn::cuda::boom_fattn_full_f32_dev(
        dq, dk, dv, q_rows, kv_rows, kHeads, kHeadDim, kScale, dout, 1);
    cudaDeviceSynchronize();
    const int reps = 3;
    cudaEventRecord(ev0);
    for (int i = 0; i < reps; ++i)
      sonicboom::nn::cuda::boom_fattn_full_f32_dev(
          dq, dk, dv, q_rows, kv_rows, kHeads, kHeadDim, kScale, dout, 1);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms / reps;
  };
  const float ms_f16 = time_boom(false);
  const float ms_split = time_boom(true);
  set_prec(false);
  sonicboom::wan::cuda_dit::sdpa(dq, dk, dv, q_rows, kv_rows, kHeads,
                                 kHeadDim, kScale, dout, 1);
  cudaDeviceSynchronize();

  cudaEventRecord(ev0);
  sonicboom::wan::cuda_dit::sdpa(dq, dk, dv, q_rows, kv_rows, kHeads,
                                 kHeadDim, kScale, dout, 1);
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float ms_scalar = 0.f;
  cudaEventElapsedTime(&ms_scalar, ev0, ev1);

  double ms_flash = -1.0;
  if (q_rows == kv_rows) {
    // The full-attention class is square-only; it shares the f32
    // [rows, heads, dim] layout and returns false for unsupported classes.
    if (cudaMalloc(&dref, q_n * sizeof(float)) == cudaSuccess) {
      const bool ok = sonicboom::nn::cuda::flash_attention_full_dev(
          dq, dk, dv, (int)q_rows, kHeads, kHeadDim, kScale, dref);
      cudaDeviceSynchronize();
      if (ok) {
        cudaEventRecord(ev0);
        sonicboom::nn::cuda::flash_attention_full_dev(
            dq, dk, dv, (int)q_rows, kHeads, kHeadDim, kScale, dref);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        ms_flash = ms;
      }
    }
  }

  std::printf(
      "bench %ldx%ld: f16=%.3f ms | split=%.3f ms | scalar=%.3f ms | "
      "flash_full=%s\n",
      q_rows, kv_rows, ms_f16, ms_split, ms_scalar,
      ms_flash >= 0.0 ? (std::to_string(ms_flash) + " ms").c_str() : "n/a");
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(dref);
}

}  // namespace

int main() {
  int devs = 0;
  if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) {
    std::printf("test_boom_fattn_full: SKIP (no CUDA device)\n");
    return 77;
  }
  // The scalar reference path stays scalar after the DiT integration switch.
  setenv("SONICBOOM_WAN_ATTN", "own", 1);

  if (std::getenv("SONICBOOM_FATTN_FULL_MEMCHECK") != nullptr) {
    // Reduced shapes for the memcheck run: tile multiples, non-multiple tails
    // in both dimensions, cross-attention and batch=2.
    run_correctness(64, 64, 1, 91, false);
    run_correctness(100, 70, 1, 92, false);
    run_correctness(512, 512, 2, 93, false);
    run_correctness(1280, 512, 2, 94, false);
    run_correctness(64, 64, 1, 91, true);
    run_correctness(100, 70, 1, 92, true);
    sonicboom::nn::cuda::boom_fattn_release_workspace();
    if (g_failures) {
      std::fprintf(stderr, "test_boom_fattn_full: %d failure(s)\n",
                   g_failures);
      return 1;
    }
    std::printf("test_boom_fattn_full (memcheck subset): PASS\n");
    return 0;
  }

  const long kShapes[][3] = {{64, 64, 1},    {512, 512, 1},  {1280, 512, 1},
                             {3510, 3510, 1}, {4113, 4113, 1}, {8190, 8190, 1},
                             {1280, 512, 2}, {64, 64, 2}};
  const uint64_t kSeeds[] = {11, 22, 33, 44, 55, 66, 77, 88};
  for (size_t i = 0; i < sizeof(kSeeds) / sizeof(kSeeds[0]); ++i) {
    run_correctness(kShapes[i][0], kShapes[i][1], (int)kShapes[i][2],
                    kSeeds[i], false);
    run_correctness(kShapes[i][0], kShapes[i][1], (int)kShapes[i][2],
                    kSeeds[i], true);
  }

  std::printf("microbench (head_dim=128 heads=24):\n");
  bench_shape(3510, 3510);
  bench_shape(4113, 4113);
  bench_shape(8190, 8190);
  bench_shape(8190, 512);

  sonicboom::nn::cuda::boom_fattn_release_workspace();
  if (g_failures) {
    std::fprintf(stderr, "test_boom_fattn_full: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_boom_fattn_full: PASS\n");
  return 0;
}
