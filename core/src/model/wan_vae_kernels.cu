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

// CUDA kernels for the Wan2.2 causal 3D VAE.

#include "wan_vae_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sonicboom::wan::cuda_vae {
namespace {

std::string g_last_error;

bool check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  const char* msg = cudaGetErrorString(e);
  g_last_error = std::string(what) + ": " + (msg ? msg : "unknown");
  return false;
}

__host__ __device__ inline __half h_from_float(float f) {
  return __float2half_rn(f);
}
__host__ __device__ inline float f_from_half(__half h) {
  return __half2float(h);
}

// Host-side IEEE-754 binary16 conversion.
inline uint16_t host_f2h(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x7fffffu;
  if (((bits >> 23) & 0xffu) == 0xffu) {  // inf/nan
    return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_mant = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half_mant & 1u))) ++half_mant;
    return static_cast<uint16_t>(sign | half_mant);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  uint32_t half_mant = mant >> 13;
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
    ++half_mant;
    if (half_mant == 0x400u) {
      half_mant = 0;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               half_mant);
}

inline float host_h2f(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Normalize subnormal.
      int e = -1;
      uint32_t m = mant;
      do {
        m <<= 1;
        ++e;
      } while ((m & 0x400u) == 0);
      m &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// ---------------------------------------------------------------- elementwise

__global__ void k_rmsnorm(const __half* x, const __half* gamma, __half* y,
                          int64_t C, int64_t HW, int silu) {
  int64_t p = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (p >= HW) return;
  int64_t t = blockIdx.x;
  const __half* xf = x + t * C * HW + p;
  __half* yf = y + t * C * HW + p;
  float sum = 0.f;
  for (int64_t c = 0; c < C; ++c) {
    float v = f_from_half(xf[c * HW]);
    sum += v * v;
  }
  float nrm = std::sqrt(sum);
  if (nrm < 1e-12f) nrm = 1e-12f;
  float base = std::sqrt(static_cast<float>(C)) / nrm;
  for (int64_t c = 0; c < C; ++c) {
    float v = f_from_half(xf[c * HW]);
    float g = gamma ? f_from_half(gamma[c]) : 1.f;
    float o = v * base * g;
    if (silu) o = o / (1.f + std::exp(-o));
    yf[c * HW] = h_from_float(o);
  }
}

__global__ void k_add_inplace(__half* dst, const __half* src, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = h_from_float(f_from_half(dst[i]) + f_from_half(src[i]));
}

__global__ void k_copy_half(__half* dst, const __half* src, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

__global__ void k_zero_half(__half* dst, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = h_from_float(0.f);
}

__global__ void k_scale_f32(float* x, size_t n, float s) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= s;
}

// [C][HW] half -> [HW][C] f32, tiled transpose.
__global__ void k_transpose_h2f(const __half* src, float* dst, int64_t C,
                                int64_t HW) {
  __shared__ float tile[32][33];
  int64_t c0 = static_cast<int64_t>(blockIdx.y) * 32;
  int64_t h0 = static_cast<int64_t>(blockIdx.x) * 32;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int64_t c = c0 + ty;
  int64_t h = h0 + tx;
  float v = 0.f;
  if (c < C && h < HW) v = f_from_half(src[c * HW + h]);
  tile[ty][tx] = v;
  __syncthreads();
  // store dst[h0+ty][c0+tx]
  int64_t hh = h0 + ty;
  int64_t cc = c0 + tx;
  if (hh < HW && cc < C) dst[hh * C + cc] = tile[tx][ty];
}

// [HW][C] f32 -> [C][HW] half, tiled transpose.
__global__ void k_transpose_f2h(const float* src, __half* dst, int64_t HW,
                                int64_t C) {
  __shared__ float tile[32][33];
  int64_t h0 = static_cast<int64_t>(blockIdx.y) * 32;
  int64_t c0 = static_cast<int64_t>(blockIdx.x) * 32;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  // load src[h0+ty][c0+tx] coalesced along c (tx)
  int64_t h = h0 + ty;
  int64_t c = c0 + tx;
  float v = 0.f;
  if (h < HW && c < C) v = src[h * C + c];
  tile[ty][tx] = v;
  __syncthreads();
  // store dst[c0+ty][h0+tx] coalesced along h (tx)
  int64_t cc = c0 + ty;
  int64_t hh = h0 + tx;
  if (cc < C && hh < HW) dst[cc * HW + hh] = h_from_float(tile[tx][ty]);
}

// ---------------------------------------------------------------- im2col conv

__device__ inline __half stream_get(const __half* x, const __half* cache,
                                    int64_t cache_n, int64_t prefix, int64_t T,
                                    int64_t C, int64_t H, int64_t W, int64_t f,
                                    int64_t c, int64_t ih, int64_t iw) {
  if (ih < 0 || ih >= H || iw < 0 || iw >= W) return h_from_float(0.f);
  if (f < 0) return h_from_float(0.f);
  if (f < prefix) return h_from_float(0.f);
  int64_t g = f - prefix;
  if (g < cache_n) {
    return cache[((g * C + c) * H + ih) * W + iw];
  }
  g -= cache_n;
  if (g >= T) return h_from_float(0.f);
  return x[((g * C + c) * H + ih) * W + iw];
}

// One block per output pixel; threads stride over K.
__global__ void k_conv_im2col(const __half* x, const __half* cache,
                              int64_t cache_n, __half* patch, int64_t cin,
                              int64_t T, int64_t H, int64_t W, int64_t kt,
                              int64_t kh, int64_t kw, int64_t st, int64_t sh,
                              int64_t sw, int64_t pad_top, int64_t pad_left,
                              int64_t prefix, int64_t out_frame, int64_t M,
                              int64_t out_w, int64_t band_oh0) {
  int64_t m = blockIdx.x;
  if (m >= M) return;
  int64_t row = m / out_w;
  int64_t col = m - row * out_w;
  int64_t oh = band_oh0 + row;
  int64_t ow = col;
  int64_t K = cin * kt * kh * kw;
  __half* dst = patch + m * K;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    int64_t r = k;
    int64_t wi = r % kw;
    r /= kw;
    int64_t hi = r % kh;
    r /= kh;
    int64_t ti = r % kt;
    int64_t c = r / kt;
    int64_t f = out_frame * st + ti;
    int64_t ih = oh * sh - pad_top + hi;
    int64_t iw = ow * sw - pad_left + wi;
    dst[k] = stream_get(x, cache, cache_n, prefix, T, cin, H, W, f, c, ih, iw);
  }
}

// im2col from a nearest-exact 2x upsample source.
__global__ void k_up2x_im2col(const __half* src, __half* patch, int64_t cin,
                              int64_t src_h, int64_t src_w, int64_t src_orow,
                              int64_t src_ocol, int64_t out_orow,
                              int64_t out_ocol, int64_t M, int64_t out_w,
                              int64_t src_global_h, int64_t src_global_w,
                              int64_t band_oh0) {
  int64_t m = blockIdx.x;
  if (m >= M) return;
  int64_t row = m / out_w;
  int64_t col = m - row * out_w;
  int64_t oh_g = out_orow + band_oh0 + row;
  int64_t ow_g = out_ocol + col;
  int64_t K = cin * 9;
  __half zero = h_from_float(0.f);
  int64_t ups_h = 2 * src_global_h;
  int64_t ups_w = 2 * src_global_w;
  __half* dst = patch + m * K;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    int64_t r = k;
    int64_t dw = r % 3;
    r /= 3;
    int64_t dh = r % 3;
    int64_t c = r / 3;
    int64_t u = oh_g + dh - 1;
    int64_t v = ow_g + dw - 1;
    __half val = zero;
    if (u >= 0 && u < ups_h && v >= 0 && v < ups_w) {
      int64_t sh = (u >> 1) - src_orow;
      int64_t sw = (v >> 1) - src_ocol;
      if (sh >= 0 && sh < src_h && sw >= 0 && sw < src_w) {
        val = src[(c * src_h + sh) * src_w + sw];
      }
    }
    dst[k] = val;
  }
}

// gemm [M][co] half + bias -> out_frame [co][out_hw] at pixel offset base.
__global__ void k_scatter_transpose_bias(const __half* gemm,
                                         const __half* bias, __half* out,
                                         int64_t out_hw, int64_t out_base,
                                         int64_t M, int64_t co) {
  __shared__ __half tile[32][33];
  int64_t m0 = static_cast<int64_t>(blockIdx.x) * 32;
  int64_t c0 = static_cast<int64_t>(blockIdx.y) * 32;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  // load gemm[m0+ty][c0+tx] coalesced along co (tx)
  __half v = h_from_float(0.f);
  int64_t m = m0 + ty;
  int64_t c = c0 + tx;
  if (m < M && c < co) {
    float f = f_from_half(gemm[m * co + c]);
    if (bias) f += f_from_half(bias[c]);
    v = h_from_float(f);
  }
  tile[ty][tx] = v;
  __syncthreads();
  // store out[c0+ty][out_base + m0+tx] coalesced along m (tx)
  int64_t cc = c0 + ty;
  int64_t mm = m0 + tx;
  if (cc < co && mm < M) {
    out[cc * out_hw + out_base + mm] = tile[tx][ty];
  }
}

// tc [T][2C][HW] -> out [2T][C][HW]
__global__ void k_interleave_time(const __half* tc, __half* out, int64_t C,
                                  int64_t HW) {
  int64_t fo = blockIdx.x;  // 0..2T-1
  int64_t t = fo >> 1;
  int64_t s = fo & 1;
  int64_t c = blockIdx.y;
  const __half* src = tc + (t * 2 * C + s * C + c) * HW;
  __half* dst = out + (fo * C + c) * HW;
  for (int64_t p = threadIdx.x; p < HW; p += blockDim.x) dst[p] = src[p];
}

// DupUp3D fused residual add.
template <int FT, int FS>
__global__ void k_dupup3d_add(__half* dst, const __half* src, int64_t tin,
                              int64_t cin, int64_t src_h, int64_t src_w,
                              int64_t srow, int64_t scol, int64_t cout,
                              int64_t out_h, int64_t out_w, int64_t orow,
                              int64_t ocol, int64_t repeats, int repeats_shift,
                              int first_chunk) {
  int zo = blockIdx.z;
  int64_t to = zo / cout;
  int64_t co = zo - to * cout;
  int64_t ho_l = blockIdx.y;
  int64_t wo_l = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (wo_l >= out_w) return;
  int64_t ho_g = orow + ho_l;
  int64_t wo_g = ocol + wo_l;
  int64_t hi = ho_g & (FS - 1);
  int64_t wi = wo_g & (FS - 1);
  int64_t hin = (ho_g / FS) - srow;
  int64_t win = (wo_g / FS) - scol;
  if (hin < 0 || hin >= src_h || win < 0 || win >= src_w) return;
  int64_t pre = to + (first_chunk ? (FT - 1) : 0);
  int64_t t_in = pre / FT;
  int64_t ti = pre - t_in * FT;
  if (t_in < 0 || t_in >= tin) return;
  int64_t j = ((co * FT + ti) * FS + hi) * FS + wi;
  int64_t ci = (repeats_shift >= 0) ? (j >> repeats_shift) : (j / repeats);
  if (ci < 0 || ci >= cin) return;
  float sv = f_from_half(src[((t_in * cin + ci) * src_h + hin) * src_w + win]);
  size_t di = ((static_cast<size_t>(to) * cout + co) * out_h + ho_l) * out_w +
              wo_l;
  dst[di] = h_from_float(f_from_half(dst[di]) + sv);
}

__global__ void k_avgdown3d(const __half* x, __half* out, int64_t cin,
                            int64_t cout, int64_t T, int64_t H, int64_t W,
                            int64_t ft, int64_t fs, int64_t group,
                            int64_t pad_t, int64_t Tout, int64_t Hout,
                            int64_t Wout) {
  int z = blockIdx.z;
  int64_t to = z / cout;
  int64_t oc = z - to * cout;
  int64_t ho = blockIdx.y;
  int64_t wo = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (wo >= Wout) return;
  float sum = 0.f;
  for (int64_t g = 0; g < group; ++g) {
    int64_t r = oc * group + g;
    int64_t wi = r % fs;
    r /= fs;
    int64_t hi = r % fs;
    r /= fs;
    int64_t ti = r % ft;
    int64_t ci = r / ft;
    int64_t ih_g = ho * fs + hi;
    int64_t iw_g = wo * fs + wi;
    int64_t tf = to * ft + ti - pad_t;
    if (tf >= 0 && tf < T && ih_g < H && iw_g < W) {
      sum += f_from_half(x[((tf * cin + ci) * H + ih_g) * W + iw_g]);
    }
  }
  out[((to * cout + oc) * Hout + ho) * Wout + wo] = h_from_float(sum / group);
}

}  // namespace

bool device_available() { return true; }

const char* last_error() { return g_last_error.c_str(); }

size_t device_total_bytes() {
  size_t free_b = 0, total_b = 0;
  if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo")) return 0;
  return total_b;
}

size_t device_used_bytes() {
  size_t free_b = 0, total_b = 0;
  if (!check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo")) return 0;
  return total_b - free_b;
}

void* device_alloc(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  cudaError_t e = cudaMalloc(&p, bytes);
  if (e != cudaSuccess) {
    g_last_error = std::string("cudaMalloc(") + std::to_string(bytes) +
                   "): " + cudaGetErrorString(e);
    return nullptr;
  }
  return p;
}

void device_free(void* p) { cudaFree(p); }

bool upload(void* dev, const void* host, size_t bytes) {
  if (bytes == 0) return true;
  return check(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");
}

bool download(void* host, const void* dev, size_t bytes) {
  if (bytes == 0) return true;
  return check(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H");
}

void host_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = host_f2h(src[i]);
}

bool upload_from_f32(void* dev_half, const float* host_f32, size_t n) {
  std::vector<uint16_t> tmp(n);
  host_f32_to_f16(host_f32, tmp.data(), n);
  return upload(dev_half, tmp.data(), n * sizeof(uint16_t));
}

bool download_to_f32(float* host_f32, const void* dev_half, size_t n) {
  std::vector<uint16_t> tmp(n);
  if (!download(tmp.data(), dev_half, n * sizeof(uint16_t))) return false;
  for (size_t i = 0; i < n; ++i) host_f32[i] = host_h2f(tmp[i]);
  return true;
}

bool copy_half(void* dst, const void* src, size_t n) {
  if (n == 0) return true;
  return check(cudaMemcpy(dst, src, n * sizeof(uint16_t), cudaMemcpyDeviceToDevice),
               "cudaMemcpy D2D half");
}

bool zero_half(void* dst, size_t n) {
  if (n == 0) return true;
  const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
  k_zero_half<<<blocks, 256>>>(static_cast<__half*>(dst), n);
  return check(cudaGetLastError(), "k_zero_half");
}

__global__ void k_crop_half(const __half* src, __half* dst, int64_t C,
                            int64_t src_h, int64_t src_w, int64_t r0,
                            int64_t c0, int64_t dst_h, int64_t dst_w) {
  int64_t cw = blockIdx.x * blockDim.x + threadIdx.x;
  if (cw >= dst_w) return;
  int64_t rh = blockIdx.y;
  int64_t tc = blockIdx.z;
  int64_t c = tc % C;
  int64_t t = tc / C;
  __half v = src[((t * C + c) * src_h + (r0 + rh)) * src_w + (c0 + cw)];
  dst[((t * C + c) * dst_h + rh) * dst_w + cw] = v;
}

bool crop_half(const void* src, void* dst, int64_t T, int64_t C,
               int64_t src_h, int64_t src_w, int64_t r0, int64_t c0,
               int64_t dst_h, int64_t dst_w) {
  if (T <= 0 || C <= 0 || dst_h <= 0 || dst_w <= 0) return true;
  if (r0 < 0 || c0 < 0 || r0 + dst_h > src_h || c0 + dst_w > src_w) {
    g_last_error = "crop_half: crop out of bounds";
    return false;
  }
  dim3 grid(static_cast<unsigned>((dst_w + 255) / 256),
            static_cast<unsigned>(dst_h), static_cast<unsigned>(T * C));
  k_crop_half<<<grid, 256>>>(static_cast<const __half*>(src),
                             static_cast<__half*>(dst), C, src_h, src_w, r0,
                             c0, dst_h, dst_w);
  return check(cudaGetLastError(), "k_crop_half");
}

bool rmsnorm(const void* x, const void* gamma, void* y, int64_t T, int64_t C,
             int64_t HW, int silu) {
  if (T <= 0 || C <= 0 || HW <= 0) return true;
  dim3 grid(static_cast<unsigned>(T),
            static_cast<unsigned>((HW + 255) / 256));
  k_rmsnorm<<<grid, 256>>>(static_cast<const __half*>(x),
                           static_cast<const __half*>(gamma),
                           static_cast<__half*>(y), C, HW, silu);
  return check(cudaGetLastError(), "k_rmsnorm");
}

bool add_inplace(void* dst, const void* src, size_t n) {
  if (n == 0) return true;
  k_add_inplace<<<static_cast<unsigned>((n + 255) / 256), 256>>>(
      static_cast<__half*>(dst), static_cast<const __half*>(src), n);
  return check(cudaGetLastError(), "k_add_inplace");
}

bool transpose_half_to_f32(const void* src_half, float* dst_f32, int64_t C,
                           int64_t HW) {
  dim3 grid(static_cast<unsigned>((HW + 31) / 32),
            static_cast<unsigned>((C + 31) / 32));
  k_transpose_h2f<<<grid, dim3(32, 32)>>>(static_cast<const __half*>(src_half),
                                          dst_f32, C, HW);
  return check(cudaGetLastError(), "k_transpose_h2f");
}

bool transpose_f32_to_half(const float* src_f32, void* dst_half, int64_t HW,
                           int64_t C) {
  dim3 grid(static_cast<unsigned>((C + 31) / 32),
            static_cast<unsigned>((HW + 31) / 32));
  k_transpose_f2h<<<grid, dim3(32, 32)>>>(src_f32,
                                          static_cast<__half*>(dst_half), HW, C);
  return check(cudaGetLastError(), "k_transpose_f2h");
}

bool scale_f32(float* x, size_t n, float scale) {
  if (n == 0) return true;
  k_scale_f32<<<static_cast<unsigned>((n + 255) / 256), 256>>>(x, n, scale);
  return check(cudaGetLastError(), "k_scale_f32");
}

bool conv_im2col_band(const void* x, const void* cache, int64_t cache_n,
                      void* patch, int64_t cin, int64_t T, int64_t H, int64_t W,
                      int64_t kt, int64_t kh, int64_t kw, int64_t st, int64_t sh,
                      int64_t sw, int64_t pad_top, int64_t pad_left,
                      int64_t prefix, int64_t out_frame, int64_t out_w,
                      int64_t band_oh0, int64_t band_rows) {
  int64_t M = band_rows * out_w;
  if (M <= 0) return true;
  k_conv_im2col<<<static_cast<unsigned>(M), 256>>>(
      static_cast<const __half*>(x), static_cast<const __half*>(cache), cache_n,
      static_cast<__half*>(patch), cin, T, H, W, kt, kh, kw, st, sh, sw, pad_top,
      pad_left, prefix, out_frame, M, out_w, band_oh0);
  return check(cudaGetLastError(), "k_conv_im2col");
}

bool up2x_im2col_band(const void* src_frame, void* patch, int64_t cin,
                      int64_t src_h, int64_t src_w, int64_t src_orow,
                      int64_t src_ocol, int64_t out_orow, int64_t out_ocol,
                      int64_t out_w, int64_t src_global_h, int64_t src_global_w,
                      int64_t band_oh0, int64_t band_rows) {
  int64_t M = band_rows * out_w;
  if (M <= 0) return true;
  k_up2x_im2col<<<static_cast<unsigned>(M), 256>>>(
      static_cast<const __half*>(src_frame), static_cast<__half*>(patch), cin,
      src_h, src_w, src_orow, src_ocol, out_orow, out_ocol, M, out_w,
      src_global_h, src_global_w, band_oh0);
  return check(cudaGetLastError(), "k_up2x_im2col");
}

bool scatter_transpose_bias(const void* gemm, const void* bias, void* out_frame,
                            int64_t out_hw, int64_t out_base, int64_t M,
                            int64_t co) {
  if (M <= 0 || co <= 0) return true;
  dim3 grid(static_cast<unsigned>((M + 31) / 32),
            static_cast<unsigned>((co + 31) / 32));
  k_scatter_transpose_bias<<<grid, dim3(32, 32)>>>(
      static_cast<const __half*>(gemm), static_cast<const __half*>(bias),
      static_cast<__half*>(out_frame), out_hw, out_base, M, co);
  return check(cudaGetLastError(), "k_scatter_transpose_bias");
}

bool interleave_time(const void* tc, void* out, int64_t T, int64_t C,
                     int64_t HW) {
  if (T <= 0 || C <= 0 || HW <= 0) return true;
  dim3 grid(static_cast<unsigned>(2 * T), static_cast<unsigned>(C));
  k_interleave_time<<<grid, 256>>>(static_cast<const __half*>(tc),
                                   static_cast<__half*>(out), C, HW);
  return check(cudaGetLastError(), "k_interleave_time");
}

bool dupup3d_add(void* dst, const void* src, int64_t tin, int64_t cin,
                 int64_t src_h, int64_t src_w, int64_t srow, int64_t scol,
                 int64_t cout, int64_t tout, int64_t out_h, int64_t out_w,
                 int64_t orow, int64_t ocol, int64_t ft, int64_t fs,
                 int first_chunk) {
  if (tout <= 0 || cout <= 0 || out_h <= 0 || out_w <= 0) return true;
  if (ft != 1 && ft != 2) return false;
  if (fs != 1 && fs != 2) return false;
  int64_t repeats = (cout * ft * fs * fs) / cin;
  if (repeats <= 0 || repeats * cin != cout * ft * fs * fs) {
    g_last_error = "dupup3d_add: non-integer repeats";
    return false;
  }
  int shift = -1;
  if ((repeats & (repeats - 1)) == 0) {
    shift = 0;
    int64_t r = repeats;
    while (r > 1) {
      r >>= 1;
      ++shift;
    }
  }
  unsigned gz = static_cast<unsigned>(tout * cout);
  if (gz > 65535) {
    // Grid z limit: split manually over (to, co) is unnecessary for our sizes.
    g_last_error = "dupup3d_add: grid z overflow";
    return false;
  }
  dim3 grid(static_cast<unsigned>((out_w + 255) / 256),
            static_cast<unsigned>(out_h), gz);
  const __half* s = static_cast<const __half*>(src);
  __half* d = static_cast<__half*>(dst);
  if (ft == 2 && fs == 2) {
    k_dupup3d_add<2, 2><<<grid, 256>>>(d, s, tin, cin, src_h, src_w, srow, scol,
                                       cout, out_h, out_w, orow, ocol, repeats,
                                       shift, first_chunk);
  } else if (ft == 1 && fs == 2) {
    k_dupup3d_add<1, 2><<<grid, 256>>>(d, s, tin, cin, src_h, src_w, srow, scol,
                                       cout, out_h, out_w, orow, ocol, repeats,
                                       shift, first_chunk);
  } else if (ft == 2 && fs == 1) {
    k_dupup3d_add<2, 1><<<grid, 256>>>(d, s, tin, cin, src_h, src_w, srow, scol,
                                       cout, out_h, out_w, orow, ocol, repeats,
                                       shift, first_chunk);
  } else {
    k_dupup3d_add<1, 1><<<grid, 256>>>(d, s, tin, cin, src_h, src_w, srow, scol,
                                       cout, out_h, out_w, orow, ocol, repeats,
                                       shift, first_chunk);
  }
  return check(cudaGetLastError(), "k_dupup3d_add");
}

bool avgdown3d(const void* x, void* out, int64_t cin, int64_t cout, int64_t T,
               int64_t H, int64_t W, int64_t ft, int64_t fs) {
  if (cin <= 0 || cout <= 0 || T <= 0) return true;
  int64_t group = (cin * ft * fs * fs) / cout;
  if (group * cout != cin * ft * fs * fs) {
    g_last_error = "avgdown3d: non-integer group";
    return false;
  }
  int64_t pad_t = (ft - (T % ft)) % ft;
  int64_t Tout = (T + pad_t) / ft;
  int64_t Hout = (H + fs - 1) / fs;
  int64_t Wout = (W + fs - 1) / fs;
  if (Tout * cout > 65535 || Hout > 65535) {
    g_last_error = "avgdown3d: grid overflow";
    return false;
  }
  dim3 grid(static_cast<unsigned>((Wout + 255) / 256),
            static_cast<unsigned>(Hout), static_cast<unsigned>(Tout * cout));
  k_avgdown3d<<<grid, 256>>>(static_cast<const __half*>(x),
                             static_cast<__half*>(out), cin, cout, T, H, W, ft,
                             fs, group, pad_t, Tout, Hout, Wout);
  return check(cudaGetLastError(), "k_avgdown3d");
}

}  // namespace sonicboom::wan::cuda_vae
