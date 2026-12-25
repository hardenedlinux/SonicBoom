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

// SonicBoom-owned CUDA + cuBLAS kernels for the VAE decoder/encoder.
//
// Every kernel launches on the default (legacy) CUDA stream, matching the
// stream the surrounding model code orders against with events. Device memory
// for the convolution im2col band is a single reusable cudaMalloc buffer; the
// release hook frees it so a decode leaves no cached temporaries behind for
// the next stage's upload.

#include "aten_vae_kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <mutex>
#include <string>

namespace sonicboom::vae::detail::cuda_impl {

namespace {

constexpr int kThreads = 256;

void debug_note(const char* what, const char* detail) {
  if (std::getenv("SONICBOOM_VAE_ATEN_DEBUG"))
    std::fprintf(stderr, "[aten-vae] %s: %s\n", what, detail);
}

bool check_cuda(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return true;
  debug_note(what, cudaGetErrorString(e));
  return false;
}

bool check_cublas(cublasStatus_t s, const char* what) {
  if (s == CUBLAS_STATUS_SUCCESS) return true;
  const std::string msg = "cuBLAS status " + std::to_string(static_cast<int>(s));
  debug_note(what, msg.c_str());
  return false;
}

// Reusable im2col band workspace. One buffer covers the im2col matrix and the
// band's GEMM output; it is released by release_cached_memory().
struct Workspace {
  std::mutex mu;
  void* ptr = nullptr;
  size_t bytes = 0;
};

Workspace& workspace() {
  static Workspace ws;
  return ws;
}

bool ensure_workspace_locked(Workspace& ws, size_t bytes, float** out) {
  if (bytes > ws.bytes) {
    if (ws.ptr) {
      cudaFree(ws.ptr);
      ws.ptr = nullptr;
      ws.bytes = 0;
    }
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
      debug_note("workspace alloc", cudaGetErrorString(e));
      return false;
    }
    ws.ptr = p;
    ws.bytes = bytes;
  }
  *out = static_cast<float*>(ws.ptr);
  return true;
}

__global__ void k_im2col(const float* __restrict__ x, float* __restrict__ col,
                         std::int64_t C, std::int64_t H, std::int64_t W,
                         std::int64_t KH, std::int64_t KW, std::int64_t SH,
                         std::int64_t SW, std::int64_t PH, std::int64_t PW,
                         std::int64_t OH, std::int64_t OW, std::int64_t row0,
                         std::int64_t rows, std::int64_t M) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = C * KH * KW * M;
  if (idx >= total) return;
  const std::int64_t m = idx % M;
  const std::int64_t k = idx / M;
  const std::int64_t kx = k % KW;
  const std::int64_t ky = (k / KW) % KH;
  const std::int64_t c = k / (KH * KW);
  const std::int64_t ox = m % OW;
  const std::int64_t oy = row0 + m / OW;
  const std::int64_t iy = oy * SH - PH + ky;
  const std::int64_t ix = ox * SW - PW + kx;
  float v = 0.0f;
  if (iy >= 0 && iy < H && ix >= 0 && ix < W)
    v = x[(c * H + iy) * W + ix];
  col[k * M + m] = v;
}

__global__ void k_scatter_band(const float* __restrict__ tmp,
                               const float* __restrict__ bias,
                               float* __restrict__ out, std::int64_t O,
                               std::int64_t M, std::int64_t ohw,
                               std::int64_t base) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= O * M) return;
  const std::int64_t o = idx / M;
  const std::int64_t m = idx % M;
  const float b = bias ? bias[o] : 0.0f;
  out[base + o * ohw + m] = tmp[idx] + b;
}

__global__ void k_pad_br(const float* __restrict__ x, float* __restrict__ out,
                         std::int64_t NC, std::int64_t H, std::int64_t W) {
  const std::int64_t W1 = W + 1, H1 = H + 1;
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= NC * H1 * W1) return;
  const std::int64_t xw = idx % W1;
  const std::int64_t t = idx / W1;
  const std::int64_t y = t % H1;
  const std::int64_t nc = t / H1;
  out[idx] = (y < H && xw < W) ? x[(nc * H + y) * W + xw] : 0.0f;
}

__global__ void k_gn_stats(const float* __restrict__ x,
                           float* __restrict__ mean, float* __restrict__ rstd,
                           std::int64_t C, std::int64_t HW,
                           std::int64_t groups, double eps) {
  const std::int64_t ng = blockIdx.x;
  const std::int64_t n = ng / groups;
  const std::int64_t g = ng % groups;
  const std::int64_t cg = C / groups;
  const std::int64_t count = cg * HW;
  const float* base = x + (n * C + g * cg) * HW;
  double sum = 0.0, sumsq = 0.0;
  for (std::int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double v = static_cast<double>(base[i]);
    sum += v;
    sumsq += v * v;
  }
  __shared__ double s_sum[kThreads];
  __shared__ double s_sq[kThreads];
  s_sum[threadIdx.x] = sum;
  s_sq[threadIdx.x] = sumsq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
      s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double inv = 1.0 / static_cast<double>(count);
    const double m = s_sum[0] * inv;
    double var = s_sq[0] * inv - m * m;
    if (var < 0.0) var = 0.0;
    mean[ng] = static_cast<float>(m);
    rstd[ng] = static_cast<float>(1.0 / std::sqrt(var + eps));
  }
}

__global__ void k_gn_apply(const float* __restrict__ x,
                           float* __restrict__ out,
                           const float* __restrict__ gamma,
                           const float* __restrict__ beta,
                           const float* __restrict__ mean,
                           const float* __restrict__ rstd, std::int64_t C,
                           std::int64_t HW, std::int64_t groups) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= C * HW) return;
  // gridDim.y carries N; idx indexes within one N slice.
  const std::int64_t n = blockIdx.y;
  const std::int64_t hw = idx % HW;
  const std::int64_t c = idx / HW;
  const std::int64_t g = c / (C / groups);
  const std::int64_t ng = n * groups + g;
  const std::int64_t off = n * C * HW + c * HW + hw;
  const float xn = (x[off] - mean[ng]) * rstd[ng];
  out[off] = xn * gamma[c] + beta[c];
}

__global__ void k_silu(const float* __restrict__ x, float* __restrict__ out,
                       std::int64_t n) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = x[idx];
  out[idx] = v / (1.0f + expf(-v));
}

__global__ void k_add_row(const float* __restrict__ a,
                          const float* __restrict__ b, float* __restrict__ out,
                          std::int64_t rows, std::int64_t cols) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  out[idx] = a[idx] + b[idx % cols];
}

__global__ void k_add(const float* __restrict__ a, const float* __restrict__ b,
                      float* __restrict__ out, std::int64_t n) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = a[idx] + b[idx];
}

__global__ void k_transpose(const float* __restrict__ src,
                            float* __restrict__ out, std::int64_t c,
                            std::int64_t s) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= s * c) return;
  const std::int64_t col = idx % c;
  const std::int64_t row = idx / c;
  out[idx] = src[col * s + row];
}

__global__ void k_upsample2x(const float* __restrict__ x,
                             float* __restrict__ out, std::int64_t C,
                             std::int64_t H, std::int64_t W) {
  const std::int64_t W2 = 2 * W, H2 = 2 * H;
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= C * H2 * W2) return;
  const std::int64_t x2 = idx % W2;
  const std::int64_t t = idx / W2;
  const std::int64_t y2 = t % H2;
  const std::int64_t c = t / H2;
  out[idx] = x[(c * H + y2 / 2) * W + x2 / 2];
}

__global__ void k_softmax(const float* __restrict__ x,
                          float* __restrict__ out, std::int64_t cols) {
  const std::int64_t r = blockIdx.x;
  const float* xr = x + r * cols;
  float* yr = out + r * cols;
  __shared__ float smem[kThreads];
  float m = -INFINITY;
  for (std::int64_t i = threadIdx.x; i < cols; i += blockDim.x)
    m = fmaxf(m, xr[i]);
  smem[threadIdx.x] = m;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x],
                                                   smem[threadIdx.x + s]);
    __syncthreads();
  }
  const float mx = smem[0];
  float sum = 0.0f;
  for (std::int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float e = expf(xr[i] - mx);
    yr[i] = e;
    sum += e;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = 1.0f / smem[0];
  for (std::int64_t i = threadIdx.x; i < cols; i += blockDim.x)
    yr[i] *= inv;
}

inline unsigned grid_for(std::int64_t n) {
  return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

} // namespace

bool conv2d(float* out, float* x, float* w, float* bias, std::int64_t N,
            std::int64_t C, std::int64_t H, std::int64_t W, std::int64_t O,
            std::int64_t KH, std::int64_t KW, std::int64_t SH, std::int64_t SW,
            std::int64_t PH, std::int64_t PW, std::int64_t OH,
            std::int64_t OW, std::int64_t max_im2col) {
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || O <= 0 || KH <= 0 || KW <= 0 ||
      SH <= 0 || SW <= 0 || OH <= 0 || OW <= 0 || max_im2col <= 0)
    return false;
  const std::int64_t K = C * KH * KW;
  const std::int64_t per_row = (K + O) * OW;
  std::int64_t bh = per_row > 0 ? max_im2col / per_row : OH;
  if (bh < 1) bh = 1;
  if (bh > OH) bh = OH;
  const size_t col_elems = static_cast<size_t>(K) * bh * OW;
  const size_t out_elems = static_cast<size_t>(O) * bh * OW;
  const size_t need_bytes = (col_elems + out_elems) * sizeof(float);

  Workspace& ws = workspace();
  std::lock_guard<std::mutex> lk(ws.mu);
  float* base = nullptr;
  if (!ensure_workspace_locked(ws, need_bytes, &base)) return false;
  float* col = base;
  float* tmp = base + col_elems;

  cublasHandle_t handle = nullptr;
  if (!check_cublas(cublasCreate(&handle), "cublasCreate")) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const std::int64_t ohw = OH * OW;
  bool ok = true;
  for (std::int64_t n = 0; n < N && ok; ++n) {
    const float* xn = x + n * C * H * W;
    for (std::int64_t r0 = 0; r0 < OH && ok; r0 += bh) {
      const std::int64_t r1 = std::min(OH, r0 + bh);
      const std::int64_t rows = r1 - r0;
      const std::int64_t M = rows * OW;
      const std::int64_t total = K * M;
      k_im2col<<<grid_for(total), kThreads>>>(
          xn, col, C, H, W, KH, KW, SH, SW, PH, PW, OH, OW, r0, rows, M);
      if (!check_cuda("im2col")) {
        ok = false;
        break;
      }
      // tmp[O][M] = w[O][K] * col[K][M], all row-major.
      const cublasStatus_t st = cublasSgemm(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(M),
          static_cast<int>(O), static_cast<int>(K), &alpha, col,
          static_cast<int>(M), w, static_cast<int>(K), &beta, tmp,
          static_cast<int>(M));
      if (!check_cublas(st, "conv gemm")) {
        ok = false;
        break;
      }
      const std::int64_t base_off = (n * O) * ohw + r0 * OW;
      k_scatter_band<<<grid_for(O * M), kThreads>>>(tmp, bias, out, O, M, ohw,
                                                    base_off);
      if (!check_cuda("conv scatter")) ok = false;
    }
  }
  cublasDestroy(handle);
  return ok;
}

bool pad_br(float* out, float* x, std::int64_t N, std::int64_t C,
            std::int64_t H, std::int64_t W) {
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return false;
  const std::int64_t total = N * C * (H + 1) * (W + 1);
  k_pad_br<<<grid_for(total), kThreads>>>(x, out, N * C, H, W);
  return check_cuda("pad_br");
}

bool group_norm(float* out, float* mean, float* rstd, float* x, float* gamma,
                float* beta, std::int64_t N, std::int64_t C, std::int64_t HxW,
                std::int64_t groups, double eps) {
  if (N <= 0 || C <= 0 || HxW <= 0 || groups <= 0 || C % groups != 0)
    return false;
  const std::int64_t ng = N * groups;
  k_gn_stats<<<static_cast<unsigned>(ng), kThreads>>>(x, mean, rstd, C, HxW,
                                                       groups, eps);
  if (!check_cuda("group_norm stats")) return false;
  dim3 grid(grid_for(C * HxW), static_cast<unsigned>(N));
  k_gn_apply<<<grid, kThreads>>>(x, out, gamma, beta, mean, rstd, C, HxW,
                                 groups);
  return check_cuda("group_norm apply");
}

bool silu(float* out, float* x, std::int64_t n) {
  if (n <= 0) return false;
  k_silu<<<grid_for(n), kThreads>>>(x, out, n);
  return check_cuda("silu");
}

bool add_row(float* out, float* a, float* b, std::int64_t rows,
             std::int64_t cols) {
  if (rows <= 0 || cols <= 0) return false;
  k_add_row<<<grid_for(rows * cols), kThreads>>>(a, b, out, rows, cols);
  return check_cuda("add_row");
}

bool add(float* out, float* a, float* b, std::int64_t n) {
  if (n <= 0) return false;
  k_add<<<grid_for(n), kThreads>>>(a, b, out, n);
  return check_cuda("add");
}

bool transpose(float* out, float* src, std::int64_t c, std::int64_t s) {
  if (c <= 0 || s <= 0) return false;
  k_transpose<<<grid_for(c * s), kThreads>>>(src, out, c, s);
  return check_cuda("transpose");
}

bool upsample2x(float* out, float* x, std::int64_t N, std::int64_t C,
                std::int64_t H, std::int64_t W) {
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return false;
  const std::int64_t total = N * C * (2 * H) * (2 * W);
  k_upsample2x<<<grid_for(total), kThreads>>>(x, out, N * C, H, W);
  return check_cuda("upsample2x");
}

bool bmm(float* out, float* a, float* b, std::int64_t B, std::int64_t M,
         std::int64_t K, std::int64_t N) {
  if (B <= 0 || M <= 0 || K <= 0 || N <= 0) return false;
  cublasHandle_t handle = nullptr;
  if (!check_cublas(cublasCreate(&handle), "cublasCreate")) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasSgemmStridedBatched(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, b, static_cast<int>(N),
      K * N, a, static_cast<int>(K), M * K, &beta, out, static_cast<int>(N),
      M * N, static_cast<int>(B));
  cublasDestroy(handle);
  return check_cublas(st, "bmm") && check_cuda("bmm");
}

bool bmm_nt(float* out, float* a, float* b, std::int64_t B, std::int64_t M,
            std::int64_t K, std::int64_t N) {
  if (B <= 0 || M <= 0 || K <= 0 || N <= 0) return false;
  cublasHandle_t handle = nullptr;
  if (!check_cublas(cublasCreate(&handle), "cublasCreate")) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasSgemmStridedBatched(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, b, static_cast<int>(K),
      N * K, a, static_cast<int>(K), M * K, &beta, out, static_cast<int>(N),
      M * N, static_cast<int>(B));
  cublasDestroy(handle);
  return check_cublas(st, "bmm_nt") && check_cuda("bmm_nt");
}

bool bmm_f16(void* out, void* a, void* b, std::int64_t B, std::int64_t M,
             std::int64_t K, std::int64_t N) {
  if (B <= 0 || M <= 0 || K <= 0 || N <= 0) return false;
  cublasHandle_t handle = nullptr;
  if (!check_cublas(cublasCreate(&handle), "cublasCreate")) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, b, CUDA_R_16F,
      static_cast<int>(N), K * N, a, CUDA_R_16F, static_cast<int>(K), M * K,
      &beta, out, CUDA_R_16F, static_cast<int>(N), M * N,
      static_cast<int>(B), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  cublasDestroy(handle);
  return check_cublas(st, "bmm_f16") && check_cuda("bmm_f16");
}

bool bmm_nt_f16(void* out, void* a, void* b, std::int64_t B, std::int64_t M,
                std::int64_t K, std::int64_t N) {
  if (B <= 0 || M <= 0 || K <= 0 || N <= 0) return false;
  cublasHandle_t handle = nullptr;
  if (!check_cublas(cublasCreate(&handle), "cublasCreate")) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, b, CUDA_R_16F,
      static_cast<int>(K), N * K, a, CUDA_R_16F, static_cast<int>(K), M * K,
      &beta, out, CUDA_R_16F, static_cast<int>(N), M * N,
      static_cast<int>(B), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  cublasDestroy(handle);
  return check_cublas(st, "bmm_nt_f16") && check_cuda("bmm_nt_f16");
}

bool softmax(float* out, float* x, std::int64_t rows, std::int64_t cols) {
  if (rows <= 0 || cols <= 0) return false;
  k_softmax<<<static_cast<unsigned>(rows), kThreads>>>(x, out, cols);
  return check_cuda("softmax");
}

void release_cached_memory() {
  Workspace& ws = workspace();
  std::lock_guard<std::mutex> lk(ws.mu);
  if (ws.ptr) {
    cudaFree(ws.ptr);
    ws.ptr = nullptr;
    ws.bytes = 0;
  }
}

} // namespace sonicboom::vae::detail::cuda_impl
