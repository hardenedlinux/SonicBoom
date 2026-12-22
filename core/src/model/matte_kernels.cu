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

// CUDA backend for native BiRefNet_lite matting. Compiled only when
// SONICBOOM_USE_CUDA is ON (see core/CMakeLists.txt).

#include "matte_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::matte::detail {
namespace {

// ---------------------------------------------------------------------------
// Context, buffer pool, error reporting
// ---------------------------------------------------------------------------

struct PoolBlock {
  float* p = nullptr;
  size_t cap = 0;  // in floats
};

struct Ctx {
  cublasHandle_t handle = nullptr;
  const MatteWeights* mw = nullptr;
  std::string err;
  std::unordered_map<const void*, float*> wmap;
  std::vector<PoolBlock> free_blocks;
  std::vector<PoolBlock> all_blocks;     // activation pool allocations
  std::vector<PoolBlock> weight_blocks;  // persistent weight allocations
  int32_t* rel_index_dev = nullptr;
  size_t weight_bytes = 0;
  size_t active_bytes = 0;
  size_t peak_active_bytes = 0;

  bool acquire(size_t nfloats, float** out_p, size_t* out_cap) {
    if (nfloats == 0) {
      *out_p = nullptr;
      *out_cap = 0;
      return true;
    }
    // Best-fit reuse from the free list.
    int best = -1;
    size_t best_cap = 0;
    for (size_t i = 0; i < free_blocks.size(); ++i) {
      if (free_blocks[i].cap >= nfloats &&
          (best < 0 || free_blocks[i].cap < best_cap)) {
        best = int(i);
        best_cap = free_blocks[i].cap;
      }
    }
    if (best >= 0) {
      *out_p = free_blocks[size_t(best)].p;
      *out_cap = free_blocks[size_t(best)].cap;
      free_blocks.erase(free_blocks.begin() + best);
      return true;
    }
    float* p = nullptr;
    const size_t bytes = nfloats * sizeof(float);
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
      err = std::string("cudaMalloc failed: ") + cudaGetErrorString(e);
      return false;
    }
    *out_p = p;
    *out_cap = nfloats;
    all_blocks.push_back({p, nfloats});
    return true;
  }

  void release(float* p, size_t cap) {
    if (p) free_blocks.push_back({p, cap});
  }

  void destroy() {
    if (handle) {
      cublasDestroy(handle);
      handle = nullptr;
    }
    cudaDeviceSynchronize();
    for (const auto& b : all_blocks) cudaFree(b.p);
    all_blocks.clear();
    free_blocks.clear();
    for (const auto& b : weight_blocks) cudaFree(b.p);
    weight_blocks.clear();
    wmap.clear();
    if (rel_index_dev) cudaFree(rel_index_dev);
    rel_index_dev = nullptr;
    mw = nullptr;
  }
};

struct Buf {
  Ctx* ctx = nullptr;
  float* p = nullptr;
  size_t cap = 0;
  size_t bytes = 0;

  Buf() = default;
  Buf(Ctx* c, size_t nfloats) { alloc(c, nfloats); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& o) noexcept
      : ctx(o.ctx), p(o.p), cap(o.cap), bytes(o.bytes) {
    o.ctx = nullptr;
    o.p = nullptr;
    o.cap = 0;
    o.bytes = 0;
  }
  Buf& operator=(Buf&& o) noexcept {
    if (this != &o) {
      reset();
      ctx = o.ctx;
      p = o.p;
      cap = o.cap;
      bytes = o.bytes;
      o.ctx = nullptr;
      o.p = nullptr;
      o.cap = 0;
      o.bytes = 0;
    }
    return *this;
  }
  ~Buf() { reset(); }

  bool alloc(Ctx* c, size_t nfloats) {
    reset();
    ctx = c;
    if (nfloats == 0) return true;
    float* np = nullptr;
    size_t nc = 0;
    if (!ctx->acquire(nfloats, &np, &nc)) {
      ctx = nullptr;
      return false;
    }
    p = np;
    cap = nc;
    bytes = nfloats * sizeof(float);
    ctx->active_bytes += bytes;
    if (ctx->active_bytes > ctx->peak_active_bytes) {
      ctx->peak_active_bytes = ctx->active_bytes;
    }
    return true;
  }
  void reset() {
    if (p && ctx) {
      if (ctx->active_bytes >= bytes) ctx->active_bytes -= bytes;
      else ctx->active_bytes = 0;
      ctx->release(p, cap);
    }
    ctx = nullptr;
    p = nullptr;
    cap = 0;
    bytes = 0;
  }
  bool ok() const { return p != nullptr || bytes == 0; }
};

bool set_cuda_error(Ctx& ctx, const char* what, cudaError_t e) {
  ctx.err = std::string("matte cuda: ") + what + ": " + cudaGetErrorString(e);
  return false;
}

bool set_cublas_error(Ctx& ctx, const char* what, cublasStatus_t s) {
  ctx.err = std::string("matte cuda: ") + what + ": cublas status " +
            std::to_string(int(s));
  return false;
}

#define CUDA_OK(expr)                                             \
  do {                                                            \
    cudaError_t _e = (expr);                                      \
    if (_e != cudaSuccess) return set_cuda_error(ctx, #expr, _e); \
  } while (0)

#define CUBLAS_OK(expr)                                                  \
  do {                                                                   \
    cublasStatus_t _s = (expr);                                          \
    if (_s != CUBLAS_STATUS_SUCCESS)                                     \
      return set_cublas_error(ctx, #expr, _s);                           \
  } while (0)

const float* wp(const Ctx& ctx, const std::vector<float>& v) {
  if (v.empty()) return nullptr;
  auto it = ctx.wmap.find(v.data());
  if (it == ctx.wmap.end()) {
    throw std::runtime_error("matte cuda: weight vector was not uploaded");
  }
  return it->second;
}

struct Act {
  Buf b;
  int H = 0;
  int W = 0;
  int C = 0;
};

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ float act_dev(float x, int act) {
  if (act == ACT_RELU) return x > 0.0f ? x : 0.0f;
  if (act == ACT_SIGMOID) return 1.0f / (1.0f + expf(-x));
  if (act == ACT_GELU) return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
  return x;
}

__global__ void bias_act_kernel(float* y, const float* bias, int64_t total, int C,
                                int act) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float v = y[idx];
  if (bias) v += bias[idx % C];
  y[idx] = act_dev(v, act);
}

__global__ void nchw_to_nhwc_kernel(const float* in, float* out, int S, int C) {
  const int64_t total = int64_t(S) * S * C;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const int64_t p = idx / C;
    out[idx] = in[size_t(c) * S * S + size_t(p)];
  }
}

__global__ void im2col_kernel(const float* x, float* cols, int p0, int count, int H,
                              int W, int C, int kh, int kw, int pad, int stride,
                              int HWout, int Wout) {
  const int64_t K = int64_t(C) * kh * kw;
  const int64_t total = int64_t(count) * K;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int lp = int(idx / K);
    const int64_t k = idx % K;
    const int ic = int(k / (kh * kw));
    const int tap = int(k % (kh * kw));
    const int ky = tap / kw;
    const int kx = tap % kw;
    const int p = p0 + lp;
    const int oy = p / Wout;
    const int ox = p % Wout;
    const int iy = oy * stride - pad + ky;
    const int ix = ox * stride - pad + kx;
    float v = 0.0f;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
      v = x[(size_t(iy) * W + ix) * C + ic];
    }
    cols[idx] = v;
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__global__ void layernorm_kernel(const float* x, float* y, const float* g,
                                 const float* b, int L, int C, float eps) {
  const int row = blockIdx.x;
  if (row >= L) return;
  const float* r = x + size_t(row) * C;
  float* o = y + size_t(row) * C;
  __shared__ float sh[8];
  __shared__ float sh2[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  float sum = 0.0f;
  for (int i = tid; i < C; i += blockDim.x) sum += r[i];
  sum = warp_sum(sum);
  if (lane == 0) sh[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? sh[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) sh[0] = v;
  }
  __syncthreads();
  const float mean = sh[0] / float(C);
  float var = 0.0f;
  for (int i = tid; i < C; i += blockDim.x) {
    const float d = r[i] - mean;
    var += d * d;
  }
  var = warp_sum(var);
  if (lane == 0) sh2[warp] = var;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? sh2[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) sh2[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(sh2[0] / float(C) + eps);
  for (int i = tid; i < C; i += blockDim.x) {
    o[i] = (r[i] - mean) * inv * g[i] + b[i];
  }
}

__global__ void swin_scatter_kernel(const float* x, float* padded, int H, int W, int C,
                                    int Hp, int Wp, int shift) {
  const int64_t total = int64_t(H) * W * C;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const int64_t p = idx / C;
    const int hy = int(p / W);
    const int hx = int(p % W);
    const int py = (hy + shift) % Hp;
    const int px = (hx + shift) % Wp;
    padded[(size_t(py) * Wp + px) * C + c] = x[idx];
  }
}

__global__ void swin_window_attention_kernel(
    const float* qkv, float* out, const int32_t* rel_index, const float* rel_bias,
    int Hp, int Wp, int C, int heads, int shift, float scale) {
  // One block per (window, head), head_dim is always 32 for swin_v1_t.
  const int win = blockIdx.x;
  const int h = blockIdx.y;
  const int nwx = Wp / 7;
  const int wy = win / nwx;
  const int wx = win % nwx;
  __shared__ float sq[49 * 32];
  __shared__ float sk[49 * 32];
  __shared__ float sv[49 * 32];
  __shared__ float scores[49 * 49];
  __shared__ int tok[49];
  __shared__ unsigned char reg[49];
  const int tid = threadIdx.x;
  const int hd = 32;
  if (tid < 49) {
    const int ty = tid / 7;
    const int tx = tid % 7;
    const int py = wy * 7 + ty;
    const int px = wx * 7 + tx;
    tok[tid] = py * Wp + px;
    const int h0 = Hp - 7 > 0 ? Hp - 7 : 0;
    const int h1 = Hp - 3 > 0 ? Hp - 3 : 0;
    const int w0 = Wp - 7 > 0 ? Wp - 7 : 0;
    const int w1 = Wp - 3 > 0 ? Wp - 3 : 0;
    const int zy = py < h0 ? 0 : (py < h1 ? 1 : 2);
    const int zx = px < w0 ? 0 : (px < w1 ? 1 : 2);
    reg[tid] = (unsigned char)(zy * 3 + zx);
  }
  __syncthreads();
  for (int idx = tid; idx < 49 * 32; idx += blockDim.x) {
    const int i = idx / 32;
    const int d = idx % 32;
    const size_t base = size_t(tok[i]) * 3 * C;
    sq[idx] = qkv[base + h * hd + d] * scale;
    sk[idx] = qkv[base + C + h * hd + d];
    sv[idx] = qkv[base + 2 * C + h * hd + d];
  }
  __syncthreads();
  for (int idx = tid; idx < 49 * 49; idx += blockDim.x) {
    const int i = idx / 49;
    const int j = idx % 49;
    float s = 0.0f;
    const float* qi = sq + i * hd;
    const float* kj = sk + j * hd;
    for (int d = 0; d < hd; ++d) s += qi[d] * kj[d];
    const int ridx = rel_index[idx];
    float v = s + rel_bias[size_t(ridx) * heads + h];
    if (shift > 0 && reg[i] != reg[j]) v += -100.0f;
    scores[idx] = v;
  }
  __syncthreads();
  for (int i = tid; i < 49; i += blockDim.x) {
    float* row = scores + i * 49;
    float mx = row[0];
    for (int j = 1; j < 49; ++j) mx = fmaxf(mx, row[j]);
    float sum = 0.0f;
    for (int j = 0; j < 49; ++j) {
      const float e = expf(row[j] - mx);
      row[j] = e;
      sum += e;
    }
    const float inv = 1.0f / sum;
    for (int j = 0; j < 49; ++j) row[j] *= inv;
  }
  __syncthreads();
  for (int idx = tid; idx < 49 * 32; idx += blockDim.x) {
    const int i = idx / 32;
    const int d = idx % 32;
    const float* row = scores + i * 49;
    float acc = 0.0f;
    for (int j = 0; j < 49; ++j) acc += row[j] * sv[j * hd + d];
    out[size_t(tok[i]) * C + h * hd + d] = acc;
  }
}

__global__ void swin_unroll_kernel(const float* shifted, float* out, int H, int W, int C,
                                   int Hp, int Wp, int shift) {
  const int64_t total = int64_t(H) * W * C;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % C);
    const int64_t p = idx / C;
    const int hy = int(p / W);
    const int hx = int(p % W);
    const int py = (hy + shift) % Hp;
    const int px = (hx + shift) % Wp;
    out[idx] = shifted[(size_t(py) * Wp + px) * C + c];
  }
}

__global__ void add_inplace_kernel(float* a, const float* b, int64_t total) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total) a[idx] += b[idx];
}

__global__ void patch_merge_kernel(const float* x, float* out, int H, int W, int C,
                                   int H2, int W2) {
  const int64_t C4 = int64_t(4) * C;
  const int64_t total = int64_t(H2) * W2 * C4;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int c4 = int(idx % C4);
    const int64_t tok = idx / C4;
    const int oy = int(tok / W2);
    const int ox = int(tok % W2);
    const int blk = c4 / C;
    const int c = c4 % C;
    const int iy = oy * 2 + (blk & 1);
    const int ix = ox * 2 + ((blk >> 1) & 1);
    float v = 0.0f;
    if (iy < H && ix < W) v = x[(size_t(iy) * W + ix) * C + c];
    out[idx] = v;
  }
}

__global__ void upsample_align_kernel(const float* in, float* out, int C, int H, int W,
                                      int OH, int OW) {
  const int p = blockIdx.x;
  if (p >= OH * OW) return;
  const int oy = p / OW;
  const int ox = p % OW;
  const float sy = OH > 1 ? float(oy) * float(H - 1) / float(OH - 1) : 0.0f;
  int y0 = int(floorf(sy));
  if (y0 > H - 1) y0 = H - 1;
  if (y0 < 0) y0 = 0;
  const int y1 = y0 + 1 < H ? y0 + 1 : H - 1;
  const float fy = sy - float(y0);
  const float sx = OW > 1 ? float(ox) * float(W - 1) / float(OW - 1) : 0.0f;
  int x0 = int(floorf(sx));
  if (x0 > W - 1) x0 = W - 1;
  if (x0 < 0) x0 = 0;
  const int x1 = x0 + 1 < W ? x0 + 1 : W - 1;
  const float fx = sx - float(x0);
  const float* t00 = in + (size_t(y0) * W + x0) * C;
  const float* t01 = in + (size_t(y0) * W + x1) * C;
  const float* t10 = in + (size_t(y1) * W + x0) * C;
  const float* t11 = in + (size_t(y1) * W + x1) * C;
  float* dst = out + size_t(p) * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float top = t00[c] + (t01[c] - t00[c]) * fx;
    const float bot = t10[c] + (t11[c] - t10[c]) * fx;
    dst[c] = top + (bot - top) * fy;
  }
}

__global__ void concat_copy_kernel(const float* src, float* dst, int tokens, int Cin,
                                   int Cout, int coff) {
  const int p = blockIdx.x;
  if (p >= tokens) return;
  const float* s = src + size_t(p) * Cin;
  float* d = dst + size_t(p) * Cout + coff;
  for (int c = threadIdx.x; c < Cin; c += blockDim.x) d[c] = s[c];
}

__global__ void channel_mean_kernel(const float* x, float* mean, int HW, int C) {
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  __shared__ float sh[8];
  float s = 0.0f;
  for (int p = tid; p < HW; p += blockDim.x) s += x[(size_t(p) * C) + c];
  s = warp_sum(s);
  if (lane == 0) sh[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? sh[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) mean[c] = v / float(HW);
  }
}

__global__ void global_apply_kernel(const float* global_w, const float* global_b,
                                    const float* mean, float* g, int out_n, int in_n) {
  for (int o = threadIdx.x; o < out_n; o += blockDim.x) {
    float acc = global_b[o];
    const float* wr = global_w + size_t(o) * in_n;
    for (int c = 0; c < in_n; ++c) acc += wr[c] * mean[c];
    g[o] = acc > 0.0f ? acc : 0.0f;
  }
}

__global__ void broadcast_channel_kernel(const float* g, float* out, int HW, int C) {
  const int64_t total = int64_t(HW) * C;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    out[idx] = g[idx % C];
  }
}

__global__ void deform_im2col_kernel(const float* x, const float* offset,
                                     const float* mod, float* cols, int p0, int count,
                                     int H, int W, int C, int kh, int kw, int pad,
                                     int stride, int K) {
  const int lp = blockIdx.x;
  if (lp >= count) return;
  const int p = p0 + lp;
  const int oy = p / W;
  const int ox = p % W;
  const int kk = kh * kw;
  __shared__ float soff[2 * 49];
  __shared__ float smod[49];
  for (int i = threadIdx.x; i < 2 * kk; i += blockDim.x) {
    soff[i] = offset[size_t(p) * (2 * kk) + i];
  }
  for (int i = threadIdx.x; i < kk; i += blockDim.x) {
    smod[i] = mod[size_t(p) * kk + i];
  }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    for (int ky = 0; ky < kh; ++ky) {
      for (int kx = 0; kx < kw; ++kx) {
        const int tap = ky * kw + kx;
        const float offy = soff[2 * tap];
        const float offx = soff[2 * tap + 1];
        const float m = 2.0f / (1.0f + expf(-smod[tap]));
        const float sy = float(oy * stride - pad + ky) + offy;
        const float sx = float(ox * stride - pad + kx) + offx;
        float val = 0.0f;
        if (sy > -1.0f && sy < float(H) && sx > -1.0f && sx < float(W)) {
          const int y0 = int(floorf(sy));
          const int x0 = int(floorf(sx));
          const int y1 = y0 + 1;
          const int x1 = x0 + 1;
          const float ly = sy - float(y0);
          const float lx = sx - float(x0);
          const float hy = 1.0f - ly;
          const float hx = 1.0f - lx;
          auto px = [&](int yy, int xx) -> float {
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) return 0.0f;
            return x[(size_t(yy) * W + xx) * C + c];
          };
          const float v1 = (y0 >= 0 && x0 >= 0) ? px(y0, x0) : 0.0f;
          const float v2 = (y0 >= 0 && x1 <= W - 1) ? px(y0, x1) : 0.0f;
          const float v3 = (y1 <= H - 1 && x0 >= 0) ? px(y1, x0) : 0.0f;
          const float v4 = (y1 <= H - 1 && x1 <= W - 1) ? px(y1, x1) : 0.0f;
          val = hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
        }
        cols[size_t(lp) * K + size_t(c) * kk + tap] = m * val;
      }
    }
  }
}

__global__ void gdt_multiply_kernel(float* p, const float* att, int64_t total, int C) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  p[idx] *= att[idx / C];
}

__global__ void image2patches_kernel(const float* in, float* out, int S, int ref_h,
                                     int ref_w, int gh, int gw) {
  const int outC = 3 * gh * gw;
  const int64_t total = int64_t(outC) * ref_h * ref_w;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int oc = int(idx % outC);
    const int64_t p = idx / outC;
    const int y = int(p / ref_w);
    const int xx = int(p % ref_w);
    const int c = oc / (gh * gw);
    const int rem = oc % (gh * gw);
    const int hg = rem / gw;
    const int wg = rem % gw;
    const int iy = hg * ref_h + y;
    const int ix = wg * ref_w + xx;
    out[idx] = in[(size_t(iy) * S + ix) * 3 + c];
  }
}

// ---------------------------------------------------------------------------
// Host-side operators
// ---------------------------------------------------------------------------

bool gemm_nt(Ctx& ctx, const float* X, const float* W, float* Y, int L, int out_dim,
             int in_dim) {
  // Row-major Y[L,out] = X[L,in] * W[out,in]^T.
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_OK(cublasSgemm(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, out_dim, L, in_dim,
                        &alpha, W, in_dim, X, in_dim, &beta, Y, out_dim));
  return true;
}

bool alloc_act(Ctx& ctx, Act* a, int H, int W, int C) {
  a->H = H;
  a->W = W;
  a->C = C;
  return a->b.alloc(&ctx, size_t(H) * W * C);
}

bool conv2d_gpu(Ctx& ctx, const Act& x, const ConvW& cw, Act* out) {
  if (x.C != cw.cin) {
    ctx.err = "matte cuda: conv2d channel mismatch";
    return false;
  }
  const int oh = (x.H + 2 * cw.pad - cw.kh) / cw.stride + 1;
  const int ow = (x.W + 2 * cw.pad - cw.kw) / cw.stride + 1;
  if (!alloc_act(ctx, out, oh, ow, cw.cout)) return false;
  const int HW = oh * ow;
  const float* Wp = wp(ctx, cw.w);
  if (cw.kh == 1 && cw.kw == 1 && cw.stride == 1 && cw.pad == 0) {
    if (!gemm_nt(ctx, x.b.p, Wp, out->b.p, HW, cw.cout, cw.cin)) return false;
  } else {
    const int K = cw.cin * cw.kh * cw.kw;
    const int64_t max_cols = 16ll * 1024 * 1024;  // 64 MiB tile cap
    int tile = int(max_cols / K);
    if (tile < 1) tile = 1;
    if (tile > HW) tile = HW;
    Buf cols(&ctx, size_t(tile) * K);
    if (!cols.ok()) return false;
    for (int p0 = 0; p0 < HW; p0 += tile) {
      const int count = std::min(tile, HW - p0);
      const int64_t total = int64_t(count) * K;
      const int block = 256;
      const int grid = int(std::min<int64_t>((total + block - 1) / block, 65535));
      im2col_kernel<<<grid, block>>>(x.b.p, cols.p, p0, count, x.H, x.W, x.C,
                                     cw.kh, cw.kw, cw.pad, cw.stride, HW, ow);
      CUDA_OK(cudaGetLastError());
      if (!gemm_nt(ctx, cols.p, Wp, out->b.p + size_t(p0) * cw.cout, count, cw.cout,
                   K)) {
        return false;
      }
    }
  }
  const int64_t total = int64_t(HW) * cw.cout;
  if (total > 0) {
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    bias_act_kernel<<<grid, block>>>(out->b.p, wp(ctx, cw.b), total, cw.cout, cw.act);
    CUDA_OK(cudaGetLastError());
  }
  return true;
}

bool linear_gpu(Ctx& ctx, const Act& x, const LinearW& lw, Act* out) {
  if (x.C != lw.in) {
    ctx.err = "matte cuda: linear channel mismatch";
    return false;
  }
  if (!alloc_act(ctx, out, x.H, x.W, lw.out)) return false;
  const int L = x.H * x.W;
  if (!gemm_nt(ctx, x.b.p, wp(ctx, lw.w), out->b.p, L, lw.out, lw.in)) return false;
  const int64_t total = int64_t(L) * lw.out;
  if (total > 0) {
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    bias_act_kernel<<<grid, block>>>(out->b.p, wp(ctx, lw.b), total, lw.out, lw.act);
    CUDA_OK(cudaGetLastError());
  }
  return true;
}

bool layernorm_gpu(Ctx& ctx, const Act& x, const NormW& nw, Act* out) {
  if (x.C != nw.dim) {
    ctx.err = "matte cuda: layernorm channel mismatch";
    return false;
  }
  if (!alloc_act(ctx, out, x.H, x.W, x.C)) return false;
  const int L = x.H * x.W;
  layernorm_kernel<<<L, 256>>>(x.b.p, out->b.p, wp(ctx, nw.g), wp(ctx, nw.b), L, x.C,
                               1e-5f);
  CUDA_OK(cudaGetLastError());
  return true;
}

void add_inplace_gpu(Ctx& ctx, Act& a, const Act& b) {
  const int64_t total = int64_t(a.H) * a.W * a.C;
  if (total <= 0) return;
  const int block = 256;
  const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
  add_inplace_kernel<<<grid, block>>>(a.b.p, b.b.p, total);
}

bool upsample_align_gpu(Ctx& ctx, const Act& in, int OH, int OW, Act* out) {
  if (!alloc_act(ctx, out, OH, OW, in.C)) return false;
  upsample_align_kernel<<<OH * OW, 128>>>(in.b.p, out->b.p, in.C, in.H, in.W, OH, OW);
  CUDA_OK(cudaGetLastError());
  return true;
}

bool concat_gpu(Ctx& ctx, const std::vector<const Act*>& parts, Act* out) {
  if (parts.empty()) {
    ctx.err = "matte cuda: empty concat";
    return false;
  }
  int Csum = 0, H = parts[0]->H, W = parts[0]->W;
  for (const Act* p : parts) {
    if (p->H != H || p->W != W) {
      ctx.err = "matte cuda: concat spatial mismatch";
      return false;
    }
    Csum += p->C;
  }
  if (!alloc_act(ctx, out, H, W, Csum)) return false;
  const int tokens = H * W;
  int coff = 0;
  for (const Act* p : parts) {
    concat_copy_kernel<<<tokens, 128>>>(p->b.p, out->b.p, tokens, p->C, Csum, coff);
    CUDA_OK(cudaGetLastError());
    coff += p->C;
  }
  return true;
}

bool patch_merge_gpu(Ctx& ctx, const Act& x, const StageW& st, Act* out) {
  const int H = x.H, W = x.W, C = x.C;
  const int H2 = (H + 1) / 2;
  const int W2 = (W + 1) / 2;
  Act merged;
  if (!alloc_act(ctx, &merged, H2, W2, 4 * C)) return false;
  {
    const int64_t total = int64_t(H2) * W2 * 4 * C;
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    patch_merge_kernel<<<grid, block>>>(x.b.p, merged.b.p, H, W, C, H2, W2);
    CUDA_OK(cudaGetLastError());
  }
  Act normed;
  if (!layernorm_gpu(ctx, merged, st.down_norm, &normed)) return false;
  return linear_gpu(ctx, normed, st.down_reduction, out);
}

bool swin_block_gpu(Ctx& ctx, const Act& x, int H, int W, const BlockW& blk,
                    const int32_t* rel_index, Act* out) {
  const int C = x.C;
  const int heads = blk.attn.heads;
  const int hd = C / heads;
  if (hd != 32) {
    ctx.err = "matte cuda: unexpected swin head_dim";
    return false;
  }
  Act norm1;
  if (!layernorm_gpu(ctx, x, blk.n1, &norm1)) return false;
  const int Hp = ((H + 6) / 7) * 7;
  const int Wp = ((W + 6) / 7) * 7;
  const int shift = blk.shift;
  Act padded;
  if (!alloc_act(ctx, &padded, Hp, Wp, C)) return false;
  CUDA_OK(cudaMemsetAsync(padded.b.p, 0, size_t(Hp) * Wp * C * sizeof(float)));
  {
    const int64_t total = int64_t(H) * W * C;
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    swin_scatter_kernel<<<grid, block>>>(norm1.b.p, padded.b.p, H, W, C, Hp, Wp, shift);
    CUDA_OK(cudaGetLastError());
  }
  Act qkv;
  if (!linear_gpu(ctx, padded, blk.attn.qkv, &qkv)) return false;
  Act shifted;
  if (!alloc_act(ctx, &shifted, Hp, Wp, C)) return false;
  const int nwy = Hp / 7;
  const int nwx = Wp / 7;
  const dim3 grid_att(uint32_t(nwy * nwx), uint32_t(heads));
  const float scale = 1.0f / std::sqrt(float(hd));
  swin_window_attention_kernel<<<grid_att, 128>>>(
      qkv.b.p, shifted.b.p, rel_index, wp(ctx, blk.attn.rel_bias), Hp, Wp, C, heads,
      shift, scale);
  CUDA_OK(cudaGetLastError());
  Act attn_out;
  if (!alloc_act(ctx, &attn_out, H, W, C)) return false;
  {
    const int64_t total = int64_t(H) * W * C;
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    swin_unroll_kernel<<<grid, block>>>(shifted.b.p, attn_out.b.p, H, W, C, Hp, Wp,
                                        shift);
    CUDA_OK(cudaGetLastError());
  }
  Act proj;
  if (!linear_gpu(ctx, attn_out, blk.attn.proj, &proj)) return false;
  add_inplace_gpu(ctx, proj, x);
  Act h;
  if (!layernorm_gpu(ctx, proj, blk.n2, &h)) return false;
  Act f1;
  if (!linear_gpu(ctx, h, blk.fc1, &f1)) return false;
  if (!linear_gpu(ctx, f1, blk.fc2, out)) return false;
  add_inplace_gpu(ctx, *out, proj);
  return true;
}

bool backbone_gpu(Ctx& ctx, const MatteWeights& mw, const Act& input,
                  std::vector<Act>* feats) {
  Act pe;
  if (!conv2d_gpu(ctx, input, mw.patch_proj, &pe)) return false;
  Act tokens;
  if (!layernorm_gpu(ctx, pe, mw.patch_norm, &tokens)) return false;
  int H = tokens.H;
  int W = tokens.W;
  int C = tokens.C;
  feats->clear();
  feats->resize(4);
  for (int s = 0; s < 4; ++s) {
    const StageW& st = mw.stages[s];
    for (const BlockW& blk : st.blocks) {
      Act next;
      if (!swin_block_gpu(ctx, tokens, H, W, blk, ctx.rel_index_dev, &next)) return false;
      tokens = std::move(next);
    }
    Act down;
    int H2 = H, W2 = W;
    if (st.has_down) {
      if (!patch_merge_gpu(ctx, tokens, st, &down)) return false;
      H2 = (H + 1) / 2;
      W2 = (W + 1) / 2;
    }
    Act normed;
    if (!layernorm_gpu(ctx, tokens, st.out_norm, &normed)) return false;
    (*feats)[s] = std::move(normed);
    if (st.has_down) {
      tokens = std::move(down);
      C *= 2;
      H = H2;
      W = W2;
    }
  }
  return true;
}

bool deform_conv_gpu(Ctx& ctx, const Act& x, const DeformW& dw, Act* out) {
  Act offset, mod;
  if (!conv2d_gpu(ctx, x, dw.offset, &offset)) return false;
  if (!conv2d_gpu(ctx, x, dw.mod, &mod)) return false;
  const ConvW& rw = dw.regular;
  const int H = x.H;
  const int W = x.W;
  const int kh = rw.kh;
  const int kw = rw.kw;
  const int kk = kh * kw;
  const int K = rw.cin * kk;
  if (!alloc_act(ctx, out, H, W, rw.cout)) return false;
  const int HW = H * W;
  const int64_t max_cols = 16ll * 1024 * 1024;
  int tile = int(max_cols / K);
  if (tile < 1) tile = 1;
  if (tile > HW) tile = HW;
  const float* Wp = wp(ctx, rw.w);
  {
    Buf cols(&ctx, size_t(tile) * K);
    if (!cols.ok()) return false;
    for (int p0 = 0; p0 < HW; p0 += tile) {
      const int count = std::min(tile, HW - p0);
      deform_im2col_kernel<<<count, 64>>>(x.b.p, offset.b.p, mod.b.p, cols.p, p0,
                                          count, H, W, x.C, kh, kw, rw.pad, rw.stride,
                                          K);
      CUDA_OK(cudaGetLastError());
      if (!gemm_nt(ctx, cols.p, Wp, out->b.p + size_t(p0) * rw.cout, count, rw.cout,
                   K)) {
        return false;
      }
    }
  }
  const int64_t total = int64_t(HW) * rw.cout;
  if (total > 0) {
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    bias_act_kernel<<<grid, block>>>(out->b.p, wp(ctx, rw.b), total, rw.cout, rw.act);
    CUDA_OK(cudaGetLastError());
  }
  return true;
}

bool aspp_gpu(Ctx& ctx, const Act& x, const ASPPW& a, Act* out) {
  std::vector<Act> branches(5);
  for (int i = 0; i < 4; ++i) {
    if (!deform_conv_gpu(ctx, x, a.deform[i], &branches[i])) return false;
  }
  {
    Buf mean(&ctx, size_t(a.global_in));
    if (!mean.ok()) return false;
    const int HW = x.H * x.W;
    channel_mean_kernel<<<a.global_in, 256>>>(x.b.p, mean.p, HW, x.C);
    CUDA_OK(cudaGetLastError());
    Buf g(&ctx, size_t(a.global_out));
    if (!g.ok()) return false;
    global_apply_kernel<<<1, 256>>>(wp(ctx, a.global_w), wp(ctx, a.global_b), mean.p,
                                    g.p, a.global_out, a.global_in);
    CUDA_OK(cudaGetLastError());
    Act glob;
    if (!alloc_act(ctx, &glob, x.H, x.W, a.global_out)) return false;
    const int64_t total = int64_t(HW) * a.global_out;
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    broadcast_channel_kernel<<<grid, block>>>(g.p, glob.b.p, HW, a.global_out);
    CUDA_OK(cudaGetLastError());
    branches[4] = std::move(glob);
  }
  std::vector<const Act*> ptrs;
  for (int i = 0; i < 5; ++i) ptrs.push_back(&branches[i]);
  Act cat;
  if (!concat_gpu(ctx, ptrs, &cat)) return false;
  return conv2d_gpu(ctx, cat, a.conv1, out);
}

bool decblk_gpu(Ctx& ctx, const Act& x, const DecBlkW& d, Act* out) {
  Act h;
  if (!conv2d_gpu(ctx, x, d.conv_in, &h)) return false;
  Act a;
  if (!aspp_gpu(ctx, h, d.aspp, &a)) return false;
  return conv2d_gpu(ctx, a, d.conv_out, out);
}

bool simple_gpu(Ctx& ctx, const Act& x, const SimpleW& s, Act* out) {
  Act h;
  if (!conv2d_gpu(ctx, x, s.conv1, &h)) return false;
  return conv2d_gpu(ctx, h, s.conv_out, out);
}

bool gdt_gpu(Ctx& ctx, Act* p, const GdtW& g) {
  Act a;
  if (!conv2d_gpu(ctx, *p, g.conv, &a)) return false;
  Act att;
  if (!conv2d_gpu(ctx, a, g.attn, &att)) return false;
  const int64_t total = int64_t(p->H) * p->W * p->C;
  if (total > 0) {
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    gdt_multiply_kernel<<<grid, block>>>(p->b.p, att.b.p, total, p->C);
    CUDA_OK(cudaGetLastError());
  }
  return true;
}

bool image2patches_gpu(Ctx& ctx, const Act& input, int ref_h, int ref_w, Act* out) {
  const int gh = input.H / ref_h;
  const int gw = input.W / ref_w;
  if (gh < 1 || gw < 1 || input.H % ref_h != 0 || input.W % ref_w != 0) {
    ctx.err = "matte cuda: image2patches grid mismatch";
    return false;
  }
  const int outC = 3 * gh * gw;
  if (!alloc_act(ctx, out, ref_h, ref_w, outC)) return false;
  const int64_t total = int64_t(outC) * ref_h * ref_w;
  const int block = 256;
  const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
  image2patches_kernel<<<grid, block>>>(input.b.p, out->b.p, input.H, ref_h, ref_w, gh,
                                        gw);
  CUDA_OK(cudaGetLastError());
  return true;
}

bool forward_gpu(Ctx& ctx, const MatteWeights& mw, const float* input_nchw, int S,
                 std::vector<float>* out_alpha) {
  ctx.peak_active_bytes = 0;
  Act input;
  if (!alloc_act(ctx, &input, S, S, 3)) return false;
  {
    Buf nchw(&ctx, size_t(3) * S * S);
    if (!nchw.ok()) return false;
    CUDA_OK(cudaMemcpy(nchw.p, input_nchw, size_t(3) * S * S * sizeof(float),
                       cudaMemcpyHostToDevice));
    const int64_t total = int64_t(3) * S * S;
    const int block = 256;
    const int grid = int(std::min<int64_t>((total + block - 1) / block, 2147483647ll));
    nchw_to_nhwc_kernel<<<grid, block>>>(nchw.p, input.b.p, S, 3);
    CUDA_OK(cudaGetLastError());
  }

  std::vector<Act> x(4);
  {
    std::vector<Act> full, half;
    if (!backbone_gpu(ctx, mw, input, &full)) return false;
    Act half_in;
    if (!upsample_align_gpu(ctx, input, S / 2, S / 2, &half_in)) return false;
    if (!backbone_gpu(ctx, mw, half_in, &half)) return false;
    for (int i = 0; i < 4; ++i) {
      Act up;
      if (!upsample_align_gpu(ctx, half[size_t(i)], full[size_t(i)].H, full[size_t(i)].W,
                              &up)) {
        return false;
      }
      std::vector<const Act*> pts{&full[size_t(i)], &up};
      if (!concat_gpu(ctx, pts, &x[size_t(i)])) return false;
    }
  }

  // cxt: x1,x2,x3 upsampled to x4 resolution, then x4.
  Act x4;
  {
    Act c1, c2, c3;
    if (!upsample_align_gpu(ctx, x[0], x[3].H, x[3].W, &c1)) return false;
    if (!upsample_align_gpu(ctx, x[1], x[3].H, x[3].W, &c2)) return false;
    if (!upsample_align_gpu(ctx, x[2], x[3].H, x[3].W, &c3)) return false;
    std::vector<const Act*> pts{&c1, &c2, &c3, &x[3]};
    if (!concat_gpu(ctx, pts, &x4)) return false;
    if (x4.C != 2880) {
      ctx.err = "matte cuda: cxt channel mismatch";
      return false;
    }
  }
  x[3].b.reset();
  x[3].C = 0;

  Act sq;
  if (!decblk_gpu(ctx, x4, mw.squeeze, &sq)) return false;
  x4.b.reset();
  x4.C = 0;

  // decoder block 4
  Act p4;
  {
    Act patches, ipt, cat, blk;
    if (!image2patches_gpu(ctx, input, sq.H, sq.W, &patches)) return false;
    if (!simple_gpu(ctx, patches, mw.ipt[0], &ipt)) return false;
    std::vector<const Act*> pts{&sq, &ipt};
    if (!concat_gpu(ctx, pts, &cat)) return false;
    sq.b.reset();
    sq.C = 0;
    if (!decblk_gpu(ctx, cat, mw.dec[0], &blk)) return false;
    if (!gdt_gpu(ctx, &blk, mw.gdt[0])) return false;
    p4 = std::move(blk);
  }
  // decoder block 3
  Act p3;
  {
    Act up, lat;
    if (!upsample_align_gpu(ctx, p4, x[2].H, x[2].W, &up)) return false;
    p4.b.reset();
    p4.C = 0;
    if (!conv2d_gpu(ctx, x[2], mw.lateral[0], &lat)) return false;
    add_inplace_gpu(ctx, up, lat);
    Act _p3 = std::move(up);
    Act patches, ipt, cat, blk;
    if (!image2patches_gpu(ctx, input, _p3.H, _p3.W, &patches)) return false;
    if (!simple_gpu(ctx, patches, mw.ipt[1], &ipt)) return false;
    std::vector<const Act*> pts{&_p3, &ipt};
    if (!concat_gpu(ctx, pts, &cat)) return false;
    if (!decblk_gpu(ctx, cat, mw.dec[1], &blk)) return false;
    if (!gdt_gpu(ctx, &blk, mw.gdt[1])) return false;
    p3 = std::move(blk);
  }
  x[2].b.reset();
  x[2].C = 0;
  // decoder block 2
  Act p2;
  {
    Act up, lat;
    if (!upsample_align_gpu(ctx, p3, x[1].H, x[1].W, &up)) return false;
    p3.b.reset();
    p3.C = 0;
    if (!conv2d_gpu(ctx, x[1], mw.lateral[1], &lat)) return false;
    add_inplace_gpu(ctx, up, lat);
    Act _p2 = std::move(up);
    Act patches, ipt, cat, blk;
    if (!image2patches_gpu(ctx, input, _p2.H, _p2.W, &patches)) return false;
    if (!simple_gpu(ctx, patches, mw.ipt[2], &ipt)) return false;
    std::vector<const Act*> pts{&_p2, &ipt};
    if (!concat_gpu(ctx, pts, &cat)) return false;
    if (!decblk_gpu(ctx, cat, mw.dec[2], &blk)) return false;
    if (!gdt_gpu(ctx, &blk, mw.gdt[2])) return false;
    p2 = std::move(blk);
  }
  x[1].b.reset();
  x[1].C = 0;
  // decoder block 1
  Act p1;
  {
    Act up, lat;
    if (!upsample_align_gpu(ctx, p2, x[0].H, x[0].W, &up)) return false;
    p2.b.reset();
    p2.C = 0;
    if (!conv2d_gpu(ctx, x[0], mw.lateral[2], &lat)) return false;
    add_inplace_gpu(ctx, up, lat);
    Act _p1 = std::move(up);
    Act patches, ipt, cat, blk;
    if (!image2patches_gpu(ctx, input, _p1.H, _p1.W, &patches)) return false;
    if (!simple_gpu(ctx, patches, mw.ipt[3], &ipt)) return false;
    std::vector<const Act*> pts{&_p1, &ipt};
    if (!concat_gpu(ctx, pts, &cat)) return false;
    if (!decblk_gpu(ctx, cat, mw.dec[3], &blk)) return false;
    p1 = std::move(blk);
  }
  x[0].b.reset();
  x[0].C = 0;
  // final upsample + patch injection + 1x1 logits head
  Act logits;
  {
    Act up, patches, ipt, cat;
    if (!upsample_align_gpu(ctx, p1, S, S, &up)) return false;
    p1.b.reset();
    p1.C = 0;
    if (!image2patches_gpu(ctx, input, S, S, &patches)) return false;
    if (!simple_gpu(ctx, patches, mw.ipt[4], &ipt)) return false;
    std::vector<const Act*> pts{&up, &ipt};
    if (!concat_gpu(ctx, pts, &cat)) return false;
    if (!conv2d_gpu(ctx, cat, mw.conv_out1, &logits)) return false;
  }
  const int N = S * S;
  {
    const int block = 256;
    const int grid = int(std::min<int64_t>((int64_t(N) + block - 1) / block, 2147483647ll));
    bias_act_kernel<<<grid, block>>>(logits.b.p, nullptr, int64_t(N), 1, ACT_SIGMOID);
    CUDA_OK(cudaGetLastError());
  }
  out_alpha->resize(size_t(N));
  CUDA_OK(cudaMemcpy(out_alpha->data(), logits.b.p, size_t(N) * sizeof(float),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaDeviceSynchronize());
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Backend entry points
// ---------------------------------------------------------------------------

bool matte_cuda_runtime_available() noexcept {
  int count = 0;
  const cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return count > 0;
}

void* matte_cuda_state_create(const MatteWeights* weights, std::string* err) {
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count < 1) {
    if (err) *err = std::string("matte cuda: no CUDA device: ") +
                    cudaGetErrorString(e == cudaSuccess ? cudaErrorNoDevice : e);
    cudaGetLastError();
    return nullptr;
  }
  Ctx* ctx = new Ctx();
  ctx->mw = weights;
  const cublasStatus_t cs = cublasCreate(&ctx->handle);
  if (cs != CUBLAS_STATUS_SUCCESS || ctx->handle == nullptr) {
    if (err) *err = "matte cuda: cublasCreate failed";
    ctx->destroy();
    delete ctx;
    return nullptr;
  }
  if (!weights->rel_index.empty()) {
    const size_t bytes = weights->rel_index.size() * sizeof(int32_t);
    if (cudaMalloc((void**)&ctx->rel_index_dev, bytes) != cudaSuccess ||
        cudaMemcpy(ctx->rel_index_dev, weights->rel_index.data(), bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      if (err) *err = std::string("matte cuda: rel_index upload failed: ") +
                      cudaGetErrorString(cudaGetLastError());
      ctx->destroy();
      delete ctx;
      return nullptr;
    }
    ctx->weight_bytes += bytes;
  }
  bool failed = false;
  std::string fail_msg;
  for_each_weight_vector(*weights, [&](const auto& vec) {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    if constexpr (std::is_same_v<T, float>) {
      if (failed || vec.empty()) return;
      const size_t bytes = vec.size() * sizeof(float);
      float* p = nullptr;
      cudaError_t ae = cudaMalloc((void**)&p, bytes);
      if (ae != cudaSuccess) {
        failed = true;
        fail_msg = std::string("cudaMalloc (weights): ") + cudaGetErrorString(ae);
        return;
      }
      cudaError_t ce = cudaMemcpy(p, vec.data(), bytes, cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        failed = true;
        fail_msg = std::string("cudaMemcpy (weights): ") + cudaGetErrorString(ce);
        cudaFree(p);
        return;
      }
      ctx->weight_blocks.push_back({p, vec.size()});
      ctx->wmap[vec.data()] = p;
      ctx->weight_bytes += bytes;
    }
  });
  if (failed) {
    if (err) *err = "matte cuda: " + fail_msg;
    ctx->destroy();
    delete ctx;
    return nullptr;
  }
  // Make sure weight uploads completed before returning.
  e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    if (err) *err = std::string("matte cuda: weight sync failed: ") +
                    cudaGetErrorString(e);
    ctx->destroy();
    delete ctx;
    return nullptr;
  }
  return ctx;
}

void matte_cuda_state_destroy(void* state) {
  if (!state) return;
  Ctx* ctx = static_cast<Ctx*>(state);
  ctx->destroy();
  delete ctx;
}

bool matte_cuda_forward(void* state, const float* input_nchw, int size,
                        std::vector<float>* out_alpha, int64_t* peak_bytes,
                        std::string* err) {
  if (!state || !input_nchw || !out_alpha) {
    if (err) *err = "matte cuda: invalid argument";
    return false;
  }
  Ctx* ctx = static_cast<Ctx*>(state);
  if (!ctx->mw) {
    if (err) *err = "matte cuda: missing weights";
    return false;
  }
  ctx->err.clear();
  bool ok = false;
  try {
    ok = forward_gpu(*ctx, *ctx->mw, input_nchw, size, out_alpha);
  } catch (const std::exception& ex) {
    ctx->err = std::string("matte cuda: ") + ex.what();
    ok = false;
  }
  if (ok) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
      ctx->err = std::string("matte cuda: final sync failed: ") + cudaGetErrorString(e);
      ok = false;
    }
  }
  if (ok) {
    if (peak_bytes) {
      *peak_bytes = int64_t(ctx->weight_bytes + ctx->peak_active_bytes);
    }
  } else if (err) {
    *err = ctx->err.empty() ? "matte cuda: unknown failure" : ctx->err;
  }
  return ok;
}

}  // namespace sonicboom::matte::detail
