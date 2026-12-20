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

#include <sonicboom/nn/matmul.h>

#include "cpu_reduce.h"

#include <sonicboom/dtype.h>
#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SONICBOOM_X86_SIMD 1
#include <immintrin.h>
#endif

namespace sonicboom::nn {

#ifdef SONICBOOM_X86_SIMD
namespace {

bool cpu_has_avx2() {
  static const bool supported = __builtin_cpu_supports("avx2") != 0;
  return supported;
}

__attribute__((target("avx2"))) inline double hsum_pd(__m256d v) {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v),
                         _mm256_extractf128_pd(v, 1));
  s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
  return _mm_cvtsd_f64(s);
}

// Same per-product rounding as cpu_dot_bf16's f64 mode (bf16 -> f32, f32
// product widened to double), with 4-row blocking and AVX2 4-wide double
// accumulation. Output rows stay independent, so the parallel partition is
// deterministic and identical for any worker count.
__attribute__((target("avx2"))) void matmul_bf16_avx2_slice(
    const uint16_t* W, uint64_t rows, uint64_t cols, const float* X,
    uint64_t n, float* Y, uint64_t gb, uint64_t ge) {
  constexpr uint64_t kGroup = 4;
  std::vector<float> wbuf(kGroup * static_cast<size_t>(cols));
  for (uint64_t g = gb; g < ge; ++g) {
    const uint64_t r0 = g * kGroup;
    const uint64_t nr = std::min<uint64_t>(kGroup, rows - r0);
    for (uint64_t r = 0; r < nr; ++r) {
      const uint16_t* wr = W + (r0 + r) * cols;
      float* dst = wbuf.data() + r * cols;
      for (uint64_t k = 0; k < cols; ++k) dst[k] = bf16_to_f32(wr[k]);
    }
    for (uint64_t t = 0; t < n; ++t) {
      const float* xt = X + t * cols;
      if (nr == 4) {
        __m256d al[4], ah[4];
        for (int r = 0; r < 4; ++r) {
          al[r] = _mm256_setzero_pd();
          ah[r] = _mm256_setzero_pd();
        }
        uint64_t k = 0;
        for (; k + 8 <= cols; k += 8) {
          const __m256 vx = _mm256_loadu_ps(xt + k);
          for (int r = 0; r < 4; ++r) {
            const __m256 vw =
                _mm256_loadu_ps(wbuf.data() + static_cast<size_t>(r) * cols + k);
            const __m256 prod = _mm256_mul_ps(vw, vx);
            al[r] = _mm256_add_pd(al[r],
                                  _mm256_cvtps_pd(_mm256_castps256_ps128(prod)));
            ah[r] = _mm256_add_pd(
                ah[r], _mm256_cvtps_pd(_mm256_extractf128_ps(prod, 1)));
          }
        }
        double tail[4] = {0.0, 0.0, 0.0, 0.0};
        for (; k < cols; ++k) {
          const float xv = xt[k];
          for (int r = 0; r < 4; ++r)
            tail[r] += double(wbuf[static_cast<size_t>(r) * cols + k] * xv);
        }
        for (int r = 0; r < 4; ++r) {
          const double acc = hsum_pd(al[r]) + hsum_pd(ah[r]) + tail[r];
          Y[t * rows + r0 + r] = float(acc);
        }
      } else {
        for (uint64_t r = 0; r < nr; ++r) {
          const float* wr = wbuf.data() + r * cols;
          __m256d al = _mm256_setzero_pd();
          __m256d ah = _mm256_setzero_pd();
          uint64_t k = 0;
          for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(xt + k);
            const __m256 vw = _mm256_loadu_ps(wr + k);
            const __m256 prod = _mm256_mul_ps(vw, vx);
            al = _mm256_add_pd(al, _mm256_cvtps_pd(_mm256_castps256_ps128(prod)));
            ah = _mm256_add_pd(
                ah, _mm256_cvtps_pd(_mm256_extractf128_ps(prod, 1)));
          }
          double tail = 0.0;
          for (; k < cols; ++k) tail += double(wr[k] * xt[k]);
          Y[t * rows + r0 + r] = float(hsum_pd(al) + hsum_pd(ah) + tail);
        }
      }
    }
  }
}

void matmul_bf16_avx2(std::span<const uint16_t> W, uint64_t rows, uint64_t cols,
                      std::span<const float> X, uint64_t n, std::span<float> Y) {
  const uint64_t groups = (rows + 3) / 4;
  ThreadPool::instance().parallel_for(0, groups, [&](uint64_t gb, uint64_t ge) {
    matmul_bf16_avx2_slice(W.data(), rows, cols, X.data(), n, Y.data(), gb, ge);
  });
}

}  // namespace
#endif

bool matvec_f32(std::span<const float> W, uint64_t cols, std::span<const float> x,
                std::span<float> y) {
  if (W.size() < cols * y.size() || x.size() < cols) return false;
  // Each output row accumulates independently into its own y[j], so the row loop
  // is split across the pool deterministically (identical to the serial path).
  ThreadPool::instance().parallel_for(0, y.size(), [&](uint64_t jb, uint64_t je) {
    for (uint64_t j = jb; j < je; ++j) {
      const uint64_t base = j * cols;
      y[j] = cpu_dot(W.subspan(base, cols), x.first(cols));
    }
  });
  return true;
}

bool matvec_bf16(std::span<const uint16_t> W, uint64_t cols,
                 std::span<const float> x, std::span<float> y) {
  if (W.size() < cols * y.size() || x.size() < cols) return false;
  // Same row-parallel structure as matvec_f32: each output row accumulates
  // independently into its own y[j]. Each raw bf16 weight half is widened to f32
  // before the (double-accumulated) product, reproducing ggml_vec_dot_bf16 with
  // the caller's already-rounded activation.
  ThreadPool::instance().parallel_for(0, y.size(), [&](uint64_t jb, uint64_t je) {
    // bf16 weights are widened to f32 before the product; the accumulator is
    // the process-wide reduction mode (f64 by default, matching ggml).
    for (uint64_t j = jb; j < je; ++j) {
      const uint64_t base = j * cols;
      y[j] = cpu_dot_bf16(W.subspan(base, cols), x.first(cols));
    }
  });
  return true;
}

bool matmul_bf16(std::span<const uint16_t> W, uint64_t cols,
                 std::span<const float> X, uint64_t n, std::span<float> Y) {
  if (cols == 0) return W.empty() && n == 0;
  const uint64_t rows = W.size() / cols;
  if (rows == 0 || W.size() < cols * rows || X.size() < n * cols ||
      Y.size() < n * rows) {
    return false;
  }
  // Row-outer, token-inner: the weight row is loaded once and reused for all n
  // tokens, and each output element is the same dot cpu_dot_bf16 computes.
#ifdef SONICBOOM_X86_SIMD
  if (n > 1 && cpu_has_avx2() &&
      planner::cpu_reduce_mode() != compiler::ReduceMode::F32) {
    matmul_bf16_avx2(W, rows, cols, X, n, Y);
    return true;
  }
#endif
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t jb, uint64_t je) {
    for (uint64_t j = jb; j < je; ++j) {
      const std::span<const uint16_t> w = W.subspan(j * cols, cols);
      for (uint64_t t = 0; t < n; ++t) {
        Y[t * rows + j] = cpu_dot_bf16(w, X.subspan(t * cols, cols));
      }
    }
  });
  return true;
}

} // namespace sonicboom::nn
