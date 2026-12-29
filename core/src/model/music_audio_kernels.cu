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

// Device kernels for the 48 kHz stereo music audio decoder. The iSTFT uses
// cuFFT C2R (unnormalized) followed by a fold kernel that applies the
// synthesis window and divides by the exact window envelope; the arithmetic
// order matches the CPU reference.

#include "music_audio_kernels.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstdio>

namespace sonicboom::music::cuda {
namespace {

constexpr int kWin = 2048;
constexpr int kHop = 1920;
constexpr int kSpecStride = 2050;

const char* g_last_error = "";

bool check(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return true;
  static char buf[256];
  std::snprintf(buf, sizeof(buf), "%s: %s", what, cudaGetErrorString(err));
  g_last_error = buf;
  return false;
}

bool check_cufft(cufftResult r, const char* what) {
  if (r == CUFFT_SUCCESS) return true;
  static char buf[256];
  std::snprintf(buf, sizeof(buf), "%s: cufftResult %d", what, (int)r);
  g_last_error = buf;
  return false;
}

__device__ __forceinline__ float silu_f(float v) {
  return v / (1.0f + expf(-v));
}

__global__ void k_conv1d_silu_residual(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y, int frames,
                                       int channels) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)frames * channels;
  if (idx >= total) return;
  int t = (int)(idx / channels);
  int o = (int)(idx % channels);
  float acc = bias[o];
  const float* wo = w + (long long)o * 3 * channels;
  for (int k = 0; k < 3; ++k) {
    int ti = t + k - 1;
    if (ti < 0 || ti >= frames) continue;
    const float* xi = x + (long long)ti * channels;
    const float* wk = wo + (long long)k * channels;
    for (int i = 0; i < channels; ++i) acc += xi[i] * wk[i];
  }
  y[idx] = x[idx] + silu_f(acc);
}

__global__ void k_istft_fold(const float* __restrict__ ifft,
                             const float* __restrict__ window, int frames,
                             float* __restrict__ pcm) {
  long long s = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)frames * kHop;
  if (s >= total) return;
  long long t0 = 0;
  if (s >= kWin - 1) t0 = (s - (kWin - 1) + kHop - 1) / kHop;
  long long t1 = s / kHop;
  if (t1 > frames - 1) t1 = frames - 1;
  float sum = 0.0f;
  float env = 0.0f;
  for (long long t = t0; t <= t1; ++t) {
    long long n = s - t * kHop;
    if (n < 0 || n >= kWin) continue;
    float win = window[n];
    sum += win * ifft[t * kWin + n];
    env += win;
  }
  pcm[s] = env > 0.0f ? sum / (env * (float)kWin) : 0.0f;
}

}  // namespace

const char* last_error() { return g_last_error; }

bool conv1d_silu_residual(const float* x, const float* w, const float* bias,
                          float* y, int frames, int channels) {
  if (frames <= 0) return true;
  long long total = (long long)frames * channels;
  long long blocks = (total + 127) / 128;
  k_conv1d_silu_residual<<<(unsigned)blocks, 128>>>(x, w, bias, y, frames,
                                                    channels);
  return check(cudaGetLastError(), "k_conv1d_silu_residual");
}

bool istft_2048(const float* spectrum, const float* window, int frames,
                float* pcm) {
  if (frames <= 0) return true;
  float* ifft = nullptr;
  if (!check(cudaMalloc(&ifft, (size_t)frames * kWin * sizeof(float)),
             "cudaMalloc istft ifft"))
    return false;
  cufftHandle plan = 0;
  int n[1] = {kWin};
  int inembed[1] = {kWin / 2 + 1};
  int onembed[1] = {kWin};
  // Complex spectrum stride for the C2R transform is kSpecStride / 2 complex
  // elements (1025), not the float stride.
  cufftResult cr = cufftPlanMany(&plan, 1, n, inembed, 1, kSpecStride / 2,
                                 onembed, 1, kWin, CUFFT_C2R, frames);
  if (!check_cufft(cr, "cufftPlanMany C2R")) {
    cudaFree(ifft);
    return false;
  }
  cr = cufftExecC2R(plan, reinterpret_cast<cufftComplex*>(
                               const_cast<float*>(spectrum)),
                    ifft);
  cufftDestroy(plan);
  if (!check_cufft(cr, "cufftExecC2R")) {
    cudaFree(ifft);
    return false;
  }
  long long total = (long long)frames * kHop;
  long long blocks = (total + 127) / 128;
  k_istft_fold<<<(unsigned)blocks, 128>>>(ifft, window, frames, pcm);
  bool ok = check(cudaGetLastError(), "k_istft_fold");
  cudaFree(ifft);
  return ok;
}

}  // namespace sonicboom::music::cuda
