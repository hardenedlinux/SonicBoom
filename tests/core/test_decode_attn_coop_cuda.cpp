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

// Round 64 Track 2: cooperative single-launch split-KV decode attention.
//
// With the split fitting one wave (n_chunks <= SM count), the hand-written
// split/merge pair is replaced by one cooperative launch whose last finishing
// block folds in the merge. The output must be bit-identical to the two-launch
// form (SONICBOOM_ATTN_COOP=0), across repeated launches (the completion
// counter resets in the last block, so the second launch must still merge) and
// across positions, for causal and sliding-window attention.

#include <sonicboom/quant/quantized_matmul_cuda.h>

#include "../../core/src/nn/cuda_resident.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

float rand_unit(uint64_t &s) {
  return float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
         float(int64_t(1) << 23);
}

struct Fixture {
  static constexpr int n_heads_q = 4;
  static constexpr int n_heads_kv = 2;
  static constexpr int head_dim = 64;
  static constexpr uint64_t n_slots = 256;
  static constexpr uint64_t chunk_attr = 64;
  static constexpr float scale = 0.125f;

  float *q = nullptr;
  float *k_cache = nullptr;
  float *v_cache = nullptr;
  __half *k_half = nullptr;
  __half *v_half = nullptr;
  float *out = nullptr;
  uint64_t *pos = nullptr;

  bool alloc() {
    uint64_t s = 0x900dbeefcafe1234ull;
    std::vector<float> hq(size_t(n_heads_q * head_dim));
    for (float &v : hq) v = rand_unit(s);
    std::vector<float> hk(size_t(n_slots * n_heads_kv * head_dim));
    std::vector<float> hv(hk.size());
    for (float &v : hk) v = rand_unit(s);
    for (float &v : hv) v = rand_unit(s);
    std::vector<__half> hk16(hk.size()), hv16(hv.size());
    for (size_t i = 0; i < hk.size(); ++i) {
      hk16[i] = __float2half_rn(hk[i]);
      hv16[i] = __float2half_rn(hv[i]);
    }
    bool ok =
        cudaMalloc(&q, hq.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&k_cache, hk.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&v_cache, hv.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&k_half, hk16.size() * sizeof(__half)) == cudaSuccess &&
        cudaMalloc(&v_half, hv16.size() * sizeof(__half)) == cudaSuccess &&
        cudaMalloc(&out, hq.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&pos, sizeof(uint64_t)) == cudaSuccess;
    if (!ok) return false;
    ok = cudaMemcpy(q, hq.data(), hq.size() * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(k_cache, hk.data(), hk.size() * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(v_cache, hv.data(), hv.size() * sizeof(float),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(k_half, hk16.data(), hk16.size() * sizeof(__half),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(v_half, hv16.data(), hv16.size() * sizeof(__half),
                    cudaMemcpyHostToDevice) == cudaSuccess;
    return ok;
  }

  void free() {
    cudaFree(pos);
    cudaFree(out);
    cudaFree(v_half);
    cudaFree(k_half);
    cudaFree(v_cache);
    cudaFree(k_cache);
    cudaFree(q);
  }

  bool run(uint64_t p, uint64_t window, uint64_t sliding_window, bool coop) {
    if (coop)
      ::unsetenv("SONICBOOM_ATTN_COOP");
    else
      ::setenv("SONICBOOM_ATTN_COOP", "0", 1);
    check(cudaMemcpy(pos, &p, sizeof(uint64_t), cudaMemcpyHostToDevice) ==
              cudaSuccess,
          "copy pos");
    return sonicboom::nn::cuda::decode_attention_dev(
        q, k_cache, v_cache, pos, window, n_slots, n_heads_q, n_heads_kv,
        head_dim, sliding_window, scale, out, 0, false, chunk_attr, false, -1);
  }

  bool run_fdec(uint64_t p, uint64_t window, uint64_t sliding_window,
                bool coop) {
    if (coop)
      ::unsetenv("SONICBOOM_ATTN_COOP");
    else
      ::setenv("SONICBOOM_ATTN_COOP", "0", 1);
    check(cudaMemcpy(pos, &p, sizeof(uint64_t), cudaMemcpyHostToDevice) ==
              cudaSuccess,
          "copy pos");
    return sonicboom::nn::cuda::decode_attention_dev(
        q, reinterpret_cast<const float *>(k_half),
        reinterpret_cast<const float *>(v_half), pos, window, n_slots,
        n_heads_q, n_heads_kv, head_dim, sliding_window, scale, out, 0, true,
        chunk_attr, false, -1);
  }

  std::vector<float> read_out() {
    std::vector<float> r(size_t(n_heads_q * head_dim));
    check(cudaDeviceSynchronize() == cudaSuccess, "sync");
    check(cudaMemcpy(r.data(), out, r.size() * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy out");
    return r;
  }
};

void test_shape(uint64_t window, uint64_t sliding_window, const char *tag) {
  Fixture f;
  check(f.alloc(), std::string(tag) + ": alloc");
  if (!f.q) return;
  const uint64_t p0 = 223, p1 = 180;
  check(f.run(p0, window, sliding_window, true), std::string(tag) +
                                                    ": coop launch 0");
  auto coop0 = f.read_out();
  check(f.run(p0, window, sliding_window, true),
        std::string(tag) + ": coop launch 1 (counter reset)");
  auto coop1 = f.read_out();
  check(f.run(p1, window, sliding_window, true), std::string(tag) +
                                                    ": coop launch 2");
  auto coop2 = f.read_out();
  check(f.run(p0, window, sliding_window, false),
        std::string(tag) + ": split/merge launch 0");
  auto plain0 = f.read_out();
  check(f.run(p1, window, sliding_window, false),
        std::string(tag) + ": split/merge launch 1");
  auto plain1 = f.read_out();
  check(std::memcmp(coop0.data(), coop1.data(),
                    coop0.size() * sizeof(float)) == 0,
        std::string(tag) + ": repeated coop launches bit-identical");
  check(std::memcmp(coop0.data(), plain0.data(),
                    coop0.size() * sizeof(float)) == 0,
        std::string(tag) + ": coop == split/merge at p=223");
  check(std::memcmp(coop2.data(), plain1.data(),
                    coop2.size() * sizeof(float)) == 0,
        std::string(tag) + ": coop == split/merge at p=180");
  ::unsetenv("SONICBOOM_ATTN_COOP");
  f.free();
}

void test_fdec_coop(uint64_t window, uint64_t sliding_window, const char *tag) {
  Fixture f;
  check(f.alloc(), std::string(tag) + ": alloc");
  if (!f.q) return;
  const char *prev = ::getenv("SONICBOOM_DECODE_ATTN");
  const std::string saved = prev ? prev : "";
  ::setenv("SONICBOOM_DECODE_ATTN", "fdec:c64", 1);
  const uint64_t p0 = 223, p1 = 180;
  check(f.run_fdec(p0, window, sliding_window, true),
        std::string(tag) + ": fdec coop launch 0");
  auto coop0 = f.read_out();
  check(f.run_fdec(p0, window, sliding_window, true),
        std::string(tag) + ": fdec coop launch 1");
  auto coop1 = f.read_out();
  check(f.run_fdec(p1, window, sliding_window, true),
        std::string(tag) + ": fdec coop launch 2");
  auto coop2 = f.read_out();
  check(f.run_fdec(p0, window, sliding_window, false),
        std::string(tag) + ": fdec split/merge launch 0");
  auto plain0 = f.read_out();
  check(f.run_fdec(p1, window, sliding_window, false),
        std::string(tag) + ": fdec split/merge launch 1");
  auto plain1 = f.read_out();
  bool finite = true;
  for (float v : coop0) finite = finite && std::isfinite(v);
  check(finite, std::string(tag) + ": fdec output finite");
  check(std::memcmp(coop0.data(), coop1.data(),
                    coop0.size() * sizeof(float)) == 0,
        std::string(tag) + ": fdec repeated coop bit-identical");
  check(std::memcmp(coop0.data(), plain0.data(),
                    coop0.size() * sizeof(float)) == 0,
        std::string(tag) + ": fdec coop == split/merge p0");
  check(std::memcmp(coop2.data(), plain1.data(),
                    coop2.size() * sizeof(float)) == 0,
        std::string(tag) + ": fdec coop == split/merge p1");
  if (saved.empty())
    ::unsetenv("SONICBOOM_DECODE_ATTN");
  else
    ::setenv("SONICBOOM_DECODE_ATTN", saved.c_str(), 1);
  ::unsetenv("SONICBOOM_ATTN_COOP");
  f.free();
}

}  // namespace

int main() {
  if (!sonicboom::quant::cuda::available()) return 77;
  // Force the hand-written split pair so the coop/two-launch switch is the only
  // difference between the two arms.
  ::setenv("SONICBOOM_ATTN_DECODE", "own", 1);
  ::setenv("SONICBOOM_ATTN_IMPL", "own", 1);
  ::unsetenv("SONICBOOM_ATTN_EXP2");
  ::unsetenv("SONICBOOM_ATTN_COOP");
  ::unsetenv("SONICBOOM_SPLIT_KV");
  test_shape(256, 0, "causal");
  test_shape(256, 128, "sliding window");
  test_fdec_coop(256, 0, "fdec causal");
  test_fdec_coop(256, 128, "fdec sliding window");
  if (failures != 0) {
    std::printf("decode attn coop cuda: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("decode attn coop cuda: all checks passed\n");
  return 0;
}
