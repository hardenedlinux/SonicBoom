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

// Wan2.2-TI2V-5B causal 3D VAE: weight store, f32 CPU reference (an exact
// transcription of the Apache-2.0 Wan2.2 reference model) and the dispatch
// to the fp16/tiled CUDA executor.

#include <sonicboom/model/wan_vae.h>

#include <sonicboom/model/wan_pth.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "wan_vae_internal.h"
#include "wan_vae_layout.h"

namespace sonicboom::wan {
namespace {

using vae_layout::Network;

constexpr float kNormEps = 1e-12f;

const std::vector<float>& builtin_mean() {
  static const std::vector<float> v = {
      -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f,
      0.1838f,  0.1557f,  -0.1382f, 0.0542f,  0.2813f,  0.0891f,
      0.1570f,  -0.0098f, 0.0375f,  -0.1825f, -0.2246f, -0.1207f,
      -0.0698f, 0.5109f,  0.2665f,  -0.2108f, -0.2158f, 0.2502f,
      -0.2055f, -0.0322f, 0.1109f,  0.1567f,  -0.0729f, 0.0899f,
      -0.2799f, -0.1230f, -0.0313f, -0.1649f, 0.0117f,  0.0723f,
      -0.2839f, -0.2083f, -0.0520f, 0.3748f,  0.0152f,  0.1957f,
      0.1433f,  -0.2944f, 0.3573f,  -0.0548f, -0.1681f, -0.0667f};
  return v;
}

const std::vector<float>& builtin_std() {
  static const std::vector<float> v = {
      0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f,
      0.4818f, 0.5013f, 0.8158f, 1.0344f, 0.5894f, 1.0901f,
      0.6885f, 0.6165f, 0.8454f, 0.4978f, 0.5759f, 0.3523f,
      0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
      0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f,
      0.6866f, 0.4093f, 0.5709f, 0.6065f, 0.6415f, 0.4944f,
      0.5726f, 1.2042f, 0.5458f, 1.6887f, 0.3971f, 1.0600f,
      0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f};
  return v;
}

const std::vector<float>& builtin_mean16() {
  static const std::vector<float> v = {
      -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f,
      -0.1517f, 1.5508f,  0.4134f,  -0.0715f, 0.5517f,  -0.3632f,
      -0.1922f, -0.9497f, 0.2503f,  -0.2921f};
  return v;
}

const std::vector<float>& builtin_std16() {
  static const std::vector<float> v = {
      2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f,
      2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f,
      1.6382f, 1.1253f, 2.8251f, 1.9160f};
  return v;
}

// Flattened Wan2.1 checkpoint names: encoder.downsamples.<flat> and
// decoder.upsamples.<flat> index the concatenated stage sequences. Map them
// onto the nested layout; already-nested names pass through unchanged.
std::string normalize_pth_name(const std::string& name, int64_t nrb) {
  auto split_flat = [&](const std::string& prefix, const std::string& inner,
                        int64_t per_stage) -> std::string {
    if (name.compare(0, prefix.size(), prefix) != 0) return {};
    const size_t p0 = prefix.size();
    size_t p1 = p0;
    while (p1 < name.size() && name[p1] >= '0' && name[p1] <= '9') ++p1;
    if (p1 == p0 || p1 >= name.size() || name[p1] != '.') return {};
    const std::string rest = name.substr(p1 + 1);
    if (rest.rfind("upsamples.", 0) == 0 || rest.rfind("downsamples.", 0) == 0)
      return {};
    int64_t flat = 0;
    for (size_t k = p0; k < p1; ++k) flat = flat * 10 + (name[k] - '0');
    const int64_t stage = flat / per_stage;
    const int64_t rem = flat % per_stage;
    return prefix + std::to_string(stage) + "." + inner + "." +
           std::to_string(rem) + "." + rest;
  };
  if (auto n = split_flat("encoder.downsamples.", "downsamples", nrb + 1);
      !n.empty())
    return n;
  if (auto n = split_flat("decoder.upsamples.", "upsamples", nrb + 2);
      !n.empty())
    return n;
  return name;
}

int64_t numel_of(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

// ---------------------------------------------------------------------------
// CPU reference (f32, exact transcription of the reference chunk/cache flow)
// ---------------------------------------------------------------------------

// Internal activation layout: [T][C][H][W] (frame-major so a single temporal
// slice is a contiguous [C][H][W] tensor).
struct Buf {
  int64_t t = 0, c = 0, h = 0, w = 0;
  std::vector<float> v;

  static Buf make(int64_t t, int64_t c, int64_t h, int64_t w) {
    Buf b;
    b.t = t;
    b.c = c;
    b.h = h;
    b.w = w;
    b.v.assign(static_cast<size_t>(t) * c * h * w, 0.f);
    return b;
  }
  size_t frame_size() const { return static_cast<size_t>(c) * h * w; }
  float* frame(int64_t f) { return v.data() + static_cast<size_t>(f) * frame_size(); }
  const float* frame(int64_t f) const {
    return v.data() + static_cast<size_t>(f) * frame_size();
  }
};

struct CpuConvCache {
  int64_t n = 0, c = 0, h = 0, w = 0;
  std::vector<float> frames;  // [n][C][H][W], oldest first
};

struct CpuResampleCache {
  int state = 0;  // 0 = None, 1 = "Rep", 2 = frame cache
  CpuConvCache frames;
};

struct ConvParams {
  int64_t kt = 1, kh = 1, kw = 1;
  int64_t st = 1, sh = 1, sw = 1;
  int64_t pad_top = 0, pad_left = 0;  // signed spatial origin offset
  int64_t prefix = 0;                 // zero frames before cache frames
  int64_t cache_n = 0;                // frames taken from the cache
  int64_t out_t = 0, out_h = 0, out_w = 0;
};

struct CpuCtx {
  const Network& net;
  const detail::TensorMap& tm;
  const float* w(const std::string& name) const { return tm.at(name).data; }
};

Buf cpu_conv3d(const Buf& x, const float* w, const float* bias, int64_t co,
               const ConvParams& p, const CpuConvCache* cache) {
  const int64_t ci = x.c, T = x.t, H = x.h, W = x.w;
  const int64_t tstream = p.prefix + p.cache_n + T;
  const int64_t out_t =
      p.out_t > 0 ? p.out_t : (tstream - p.kt) / p.st + 1;
  const int64_t out_h = p.out_h, out_w = p.out_w;
  Buf out = Buf::make(out_t, co, out_h, out_w);
  const int64_t K = ci * p.kt * p.kh * p.kw;
  std::vector<float> patch(static_cast<size_t>(K));
  const size_t frame_sz = static_cast<size_t>(ci) * H * W;
  auto stream_frame = [&](int64_t f) -> const float* {
    if (f < 0 || f >= tstream || f < p.prefix) return nullptr;
    const int64_t idx = f - p.prefix;
    if (idx < p.cache_n) {
      if (!cache || idx >= cache->n) return nullptr;
      return cache->frames.data() + static_cast<size_t>(idx) * frame_sz;
    }
    const int64_t xf = idx - p.cache_n;
    if (xf < 0 || xf >= T) return nullptr;
    return x.v.data() + static_cast<size_t>(xf) * frame_sz;
  };
  const int64_t out_hw = out_h * out_w;
  for (int64_t ot = 0; ot < out_t; ++ot) {
    float* oframe = out.frame(ot);
    for (int64_t oh = 0; oh < out_h; ++oh) {
      for (int64_t ow = 0; ow < out_w; ++ow) {
        size_t pk = 0;
        for (int64_t c = 0; c < ci; ++c) {
          for (int64_t ti = 0; ti < p.kt; ++ti) {
            const float* fr = stream_frame(ot * p.st + ti);
            for (int64_t hi = 0; hi < p.kh; ++hi) {
              const int64_t ih = oh * p.sh - p.pad_top + hi;
              for (int64_t wi = 0; wi < p.kw; ++wi) {
                const int64_t iw = ow * p.sw - p.pad_left + wi;
                float val = 0.f;
                if (fr && ih >= 0 && ih < H && iw >= 0 && iw < W) {
                  val = fr[(c * H + ih) * W + iw];
                }
                patch[pk++] = val;
              }
            }
          }
        }
        const size_t pos = static_cast<size_t>(oh) * out_w + ow;
        for (int64_t oc = 0; oc < co; ++oc) {
          const float* wr = w + static_cast<size_t>(oc) * K;
          float acc = bias[oc];
          for (int64_t k = 0; k < K; ++k) {
            acc += wr[k] * patch[static_cast<size_t>(k)];
          }
          oframe[static_cast<size_t>(oc) * out_hw + pos] = acc;
        }
      }
    }
  }
  return out;
}

// Tail-of-2 causal conv cache update (matches the reference loop: cache from
// the layer input, prepending the previous last frame when T < 2).
void cpu_cache_update(CpuConvCache& cache, const Buf& x) {
  const int64_t C = x.c, T = x.t, H = x.h, W = x.w;
  const int64_t keep = std::min<int64_t>(2, T);
  const bool prepend = keep < 2 && cache.n > 0;
  const int64_t newn = keep + (prepend ? 1 : 0);
  const size_t fsz = static_cast<size_t>(C) * H * W;
  std::vector<float> nf(static_cast<size_t>(newn) * fsz);
  size_t off = 0;
  if (prepend) {
    const float* last =
        cache.frames.data() + static_cast<size_t>(cache.n - 1) * fsz;
    std::copy(last, last + fsz, nf.data());
    off += fsz;
  }
  for (int64_t f = T - keep; f < T; ++f) {
    const float* src = x.v.data() + static_cast<size_t>(f) * fsz;
    std::copy(src, src + fsz, nf.data() + off);
    off += fsz;
  }
  cache.frames = std::move(nf);
  cache.n = newn;
  cache.c = C;
  cache.h = H;
  cache.w = W;
}

// Causal 3x3x3 conv with a persistent feature cache (kt == 3, temporal left
// padding 2 split across `prefix` zero frames and `cache.n` cached frames).
Buf conv_cached(const Buf& x, const float* w, const float* bias, int64_t co,
                int64_t pad_top, int64_t pad_left, int64_t out_h, int64_t out_w,
                CpuConvCache& cache) {
  ConvParams p;
  p.kt = 3;
  p.kh = 3;
  p.kw = 3;
  p.pad_top = pad_top;
  p.pad_left = pad_left;
  p.cache_n = cache.n;
  p.prefix = 2 - cache.n;
  p.out_h = out_h;
  p.out_w = out_w;
  Buf y = cpu_conv3d(x, w, bias, co, p, &cache);
  cpu_cache_update(cache, x);
  return y;
}

Buf cpu_rmsnorm(const Buf& x, const float* gamma) {
  Buf out = Buf::make(x.t, x.c, x.h, x.w);
  const int64_t T = x.t, C = x.c, HW = x.h * x.w;
  const float scale = std::sqrt(static_cast<float>(C));
  for (int64_t t = 0; t < T; ++t) {
    const float* xf = x.frame(t);
    float* of = out.frame(t);
    for (int64_t p = 0; p < HW; ++p) {
      float sum = 0.f;
      for (int64_t c = 0; c < C; ++c) {
        const float v = xf[c * HW + p];
        sum += v * v;
      }
      float nrm = std::sqrt(sum);
      if (nrm < kNormEps) nrm = kNormEps;
      for (int64_t c = 0; c < C; ++c) {
        of[c * HW + p] = (xf[c * HW + p] / nrm) * scale * gamma[c];
      }
    }
  }
  return out;
}

void cpu_silu_inplace(Buf& b) {
  for (float& v : b.v) v = v / (1.f + std::exp(-v));
}

Buf cpu_residual_block(const CpuCtx& ctx, const Buf& x,
                       const std::string& prefix, int64_t in_ch,
                       int64_t out_ch, CpuConvCache* cache2,
                       CpuConvCache* cache6, bool cached) {
  Buf h;
  if (in_ch != out_ch) {
    ConvParams p;
    p.kt = 1;
    p.kh = 1;
    p.kw = 1;
    p.out_h = x.h;
    p.out_w = x.w;
    h = cpu_conv3d(x, ctx.w(prefix + ".shortcut.weight"),
                   ctx.w(prefix + ".shortcut.bias"), out_ch, p, nullptr);
  } else {
    h = x;
  }
  Buf y = cpu_rmsnorm(x, ctx.w(prefix + ".residual.0.gamma"));
  cpu_silu_inplace(y);
  Buf r;
  if (cached) {
    r = conv_cached(y, ctx.w(prefix + ".residual.2.weight"),
                    ctx.w(prefix + ".residual.2.bias"), out_ch, 1, 1, y.h, y.w,
                    *cache2);
  } else {
    ConvParams p;
    p.kt = 3;
    p.kh = 3;
    p.kw = 3;
    p.pad_top = 1;
    p.pad_left = 1;
    p.prefix = 2;
    p.out_h = y.h;
    p.out_w = y.w;
    r = cpu_conv3d(y, ctx.w(prefix + ".residual.2.weight"),
                   ctx.w(prefix + ".residual.2.bias"), out_ch, p, nullptr);
  }
  Buf z = cpu_rmsnorm(r, ctx.w(prefix + ".residual.3.gamma"));
  cpu_silu_inplace(z);
  Buf r2;
  if (cached) {
    r2 = conv_cached(z, ctx.w(prefix + ".residual.6.weight"),
                     ctx.w(prefix + ".residual.6.bias"), out_ch, 1, 1, z.h, z.w,
                     *cache6);
  } else {
    ConvParams p;
    p.kt = 3;
    p.kh = 3;
    p.kw = 3;
    p.pad_top = 1;
    p.pad_left = 1;
    p.prefix = 2;
    p.out_h = z.h;
    p.out_w = z.w;
    r2 = cpu_conv3d(z, ctx.w(prefix + ".residual.6.weight"),
                    ctx.w(prefix + ".residual.6.bias"), out_ch, p, nullptr);
  }
  for (size_t i = 0; i < r2.v.size(); ++i) r2.v[i] += h.v[i];
  return r2;
}

Buf cpu_attention(const CpuCtx& ctx, const Buf& x, const std::string& prefix,
                  int64_t C) {
  const int64_t T = x.t, H = x.h, W = x.w, N = H * W;
  Buf out = Buf::make(T, C, H, W);
  const float* gamma = ctx.w(prefix + ".norm.gamma");
  const float* wq = ctx.w(prefix + ".to_qkv.weight");
  const float* bq = ctx.w(prefix + ".to_qkv.bias");
  const float* wp = ctx.w(prefix + ".proj.weight");
  const float* bp = ctx.w(prefix + ".proj.bias");
  const float scale = std::sqrt(static_cast<float>(C));
  const float inv_sqrt = 1.0f / scale;
  std::vector<float> scores(static_cast<size_t>(N) * N);
  ConvParams p1;
  p1.kt = 1;
  p1.kh = 1;
  p1.kw = 1;
  p1.out_h = H;
  p1.out_w = W;
  for (int64_t t = 0; t < T; ++t) {
    const float* xf = x.frame(t);
    Buf xb = Buf::make(1, C, H, W);
    float* nb = xb.frame(0);
    for (int64_t p = 0; p < N; ++p) {
      float sum = 0.f;
      for (int64_t c = 0; c < C; ++c) {
        const float v = xf[c * N + p];
        sum += v * v;
      }
      float nrm = std::sqrt(sum);
      if (nrm < kNormEps) nrm = kNormEps;
      for (int64_t c = 0; c < C; ++c) {
        nb[c * N + p] = (xf[c * N + p] / nrm) * scale * gamma[c];
      }
    }
    Buf qkv = cpu_conv3d(xb, wq, bq, 3 * C, p1, nullptr);
    const float* qf = qkv.frame(0);
    const float* q = qf;
    const float* k = qf + static_cast<size_t>(C) * N;
    const float* v = qf + static_cast<size_t>(2 * C) * N;
    for (int64_t i = 0; i < N; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float acc = 0.f;
        for (int64_t c = 0; c < C; ++c) {
          acc += q[c * N + i] * k[c * N + j];
        }
        scores[static_cast<size_t>(i) * N + j] = acc * inv_sqrt;
      }
      float* row = scores.data() + static_cast<size_t>(i) * N;
      float mx = -3.4e38f;
      for (int64_t j = 0; j < N; ++j) mx = std::max(mx, row[j]);
      float sum = 0.f;
      for (int64_t j = 0; j < N; ++j) {
        row[j] = std::exp(row[j] - mx);
        sum += row[j];
      }
      const float inv = 1.f / sum;
      for (int64_t j = 0; j < N; ++j) row[j] *= inv;
    }
    Buf ab = Buf::make(1, C, H, W);
    float* abf = ab.frame(0);
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t i = 0; i < N; ++i) {
        float acc = 0.f;
        const float* srow = scores.data() + static_cast<size_t>(i) * N;
        for (int64_t j = 0; j < N; ++j) {
          acc += srow[j] * v[c * N + j];
        }
        abf[c * N + i] = acc;
      }
    }
    Buf pr = cpu_conv3d(ab, wp, bp, C, p1, nullptr);
    const float* prf = pr.frame(0);
    float* of = out.frame(t);
    for (int64_t i = 0; i < C * N; ++i) of[i] = prf[i] + xf[i];
  }
  return out;
}

Buf cpu_upsample2x_conv(const CpuCtx& ctx, const Buf& x,
                        const std::string& base, int64_t out_c) {
  const int64_t T = x.t, C = x.c, H = x.h, W = x.w;
  Buf up = Buf::make(T, C, 2 * H, 2 * W);
  for (int64_t t = 0; t < T; ++t) {
    const float* xf = x.frame(t);
    float* uf = up.frame(t);
    for (int64_t c = 0; c < C; ++c) {
      const float* xs = xf + static_cast<size_t>(c) * H * W;
      float* us = uf + static_cast<size_t>(c) * (2 * H) * (2 * W);
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          const float v = xs[h * W + w];
          const int64_t hh = 2 * h, ww = 2 * w;
          us[hh * (2 * W) + ww] = v;
          us[hh * (2 * W) + ww + 1] = v;
          us[(hh + 1) * (2 * W) + ww] = v;
          us[(hh + 1) * (2 * W) + ww + 1] = v;
        }
      }
    }
  }
  ConvParams sp;
  sp.kt = 1;
  sp.kh = 3;
  sp.kw = 3;
  sp.pad_top = 1;
  sp.pad_left = 1;
  sp.out_h = 2 * H;
  sp.out_w = 2 * W;
  return cpu_conv3d(up, ctx.w(base + ".resample.1.weight"),
                    ctx.w(base + ".resample.1.bias"), out_c, sp, nullptr);
}

Buf cpu_resample_upsample3d(const CpuCtx& ctx, const Buf& x,
                            const std::string& base, CpuResampleCache& rc,
                            int64_t out_c) {
  const int64_t C = x.c, T = x.t, H = x.h, W = x.w;
  Buf y;
  if (rc.state == 0) {
    // First chunk: mark "Rep"; time_conv and the temporal interleave are
    // skipped (spatial upsample still runs).
    rc.state = 1;
    y = x;
  } else {
    const bool had_rep = (rc.state == 1);
    ConvParams tp;
    tp.kt = 3;
    tp.kh = 1;
    tp.kw = 1;
    tp.prefix = had_rep ? 2 : (2 - rc.frames.n);
    tp.cache_n = had_rep ? 0 : rc.frames.n;
    tp.out_h = H;
    tp.out_w = W;
    Buf tc = cpu_conv3d(x, ctx.w(base + ".time_conv.weight"),
                        ctx.w(base + ".time_conv.bias"), 2 * C, tp,
                        had_rep ? nullptr : &rc.frames);
    // Reference cache_x: tail-2 of the input, prepending (if tail < 2) a zero
    // frame when the old state was "Rep", else the old cache's last frame.
    CpuConvCache newc;
    const int64_t keep = std::min<int64_t>(2, T);
    const bool prepend = keep < 2;
    const int64_t newn = keep + (prepend ? 1 : 0);
    const size_t fsz = static_cast<size_t>(C) * H * W;
    std::vector<float> nf(static_cast<size_t>(newn) * fsz, 0.f);
    size_t off = 0;
    if (prepend) {
      if (!had_rep && rc.frames.n > 0) {
        const float* last =
            rc.frames.frames.data() + static_cast<size_t>(rc.frames.n - 1) * fsz;
        std::copy(last, last + fsz, nf.data());
      }
      off += fsz;
    }
    for (int64_t f = T - keep; f < T; ++f) {
      const float* src = x.v.data() + static_cast<size_t>(f) * fsz;
      std::copy(src, src + fsz, nf.data() + off);
      off += fsz;
    }
    newc.frames = std::move(nf);
    newc.n = newn;
    newc.c = C;
    newc.h = H;
    newc.w = W;
    rc.frames = std::move(newc);
    rc.state = 2;
    // Interleave the two halves of the time_conv channels along time.
    y = Buf::make(2 * T, C, H, W);
    const size_t hw = static_cast<size_t>(H) * W;
    for (int64_t ti = 0; ti < T; ++ti) {
      const float* tcf = tc.frame(ti);
      for (int64_t s = 0; s < 2; ++s) {
        float* yf = y.frame(2 * ti + s);
        for (int64_t c = 0; c < C; ++c) {
          const float* src = tcf + static_cast<size_t>(s * C + c) * hw;
          std::copy(src, src + hw, yf + static_cast<size_t>(c) * hw);
        }
      }
    }
  }
  return cpu_upsample2x_conv(ctx, y, base, out_c);
}

Buf cpu_downsample_spatial(const CpuCtx& ctx, const Buf& x,
                           const std::string& base) {
  ConvParams p;
  p.kt = 1;
  p.kh = 3;
  p.kw = 3;
  p.sh = 2;
  p.sw = 2;
  p.pad_top = 0;
  p.pad_left = 0;
  p.out_h = (x.h + 1 - 3) / 2 + 1;
  p.out_w = (x.w + 1 - 3) / 2 + 1;
  return cpu_conv3d(x, ctx.w(base + ".resample.1.weight"),
                    ctx.w(base + ".resample.1.bias"), x.c, p, nullptr);
}

Buf cpu_dupup3d(const Buf& x, int64_t out_c, int64_t ft, int64_t fs,
                bool first_chunk) {
  const int64_t repeats = out_c * ft * fs * fs / x.c;
  const int64_t t_drop = first_chunk ? (ft - 1) : 0;
  const int64_t t_out = x.t * ft - t_drop;
  const int64_t Hout = x.h * fs, Wout = x.w * fs;
  Buf out = Buf::make(t_out, out_c, Hout, Wout);
  for (int64_t to = 0; to < t_out; ++to) {
    const int64_t pre = to + t_drop;
    const int64_t ti_in = pre / ft, ti = pre % ft;
    const float* xf = x.frame(ti_in);
    float* of = out.frame(to);
    for (int64_t oc = 0; oc < out_c; ++oc) {
      for (int64_t ho = 0; ho < Hout; ++ho) {
        const int64_t hi = ho % fs, hin = ho / fs;
        for (int64_t wo = 0; wo < Wout; ++wo) {
          const int64_t wi = wo % fs, win = wo / fs;
          const int64_t j = ((oc * ft + ti) * fs + hi) * fs + wi;
          const int64_t ci = j / repeats;
          of[(oc * Hout + ho) * Wout + wo] = xf[(ci * x.h + hin) * x.w + win];
        }
      }
    }
  }
  return out;
}

Buf cpu_avgdown3d(const Buf& x, int64_t out_c, int64_t ft, int64_t fs) {
  const int64_t Cin = x.c, T = x.t, H = x.h, W = x.w;
  const int64_t pad_t = (ft - T % ft) % ft;
  const int64_t Tout = (T + pad_t) / ft, Hout = H / fs, Wout = W / fs;
  const int64_t group = Cin * ft * fs * fs / out_c;
  Buf out = Buf::make(Tout, out_c, Hout, Wout);
  for (int64_t to = 0; to < Tout; ++to) {
    for (int64_t ho = 0; ho < Hout; ++ho) {
      for (int64_t wo = 0; wo < Wout; ++wo) {
        for (int64_t oc = 0; oc < out_c; ++oc) {
          float sum = 0.f;
          for (int64_t g = 0; g < group; ++g) {
            int64_t idx = oc * group + g;
            const int64_t wi = idx % fs;
            idx /= fs;
            const int64_t hi = idx % fs;
            idx /= fs;
            const int64_t ti = idx % ft;
            idx /= ft;
            const int64_t ci = idx;
            const int64_t tf = to * ft + ti - pad_t;
            if (tf < 0 || tf >= T) continue;
            const float* xf = x.frame(tf);
            sum += xf[(ci * H + (ho * fs + hi)) * W + (wo * fs + wi)];
          }
          out.frame(to)[(oc * Hout + ho) * Wout + wo] = sum / group;
        }
      }
    }
  }
  return out;
}

Buf cpu_patchify(const float* image, int64_t H, int64_t W) {
  Buf out = Buf::make(1, 12, H / 2, W / 2);
  float* of = out.frame(0);
  const int64_t h2 = H / 2, w2 = W / 2;
  for (int64_t c = 0; c < 3; ++c) {
    for (int64_t q = 0; q < 2; ++q) {
      for (int64_t r = 0; r < 2; ++r) {
        const int64_t ch = 4 * c + 2 * r + q;
        float* dst = of + ch * h2 * w2;
        for (int64_t h = 0; h < h2; ++h) {
          for (int64_t w = 0; w < w2; ++w) {
            dst[h * w2 + w] =
                image[((c * H + (2 * h + q)) * W) + (2 * w + r)];
          }
        }
      }
    }
  }
  return out;
}

std::vector<float> cpu_encode_impl(const Network& net,
                                   const detail::TensorMap& tm, const float* image,
                                   int64_t H, int64_t W,
                                   const std::vector<float>& mean,
                                   const std::vector<float>& stdv) {
  CpuCtx ctx{net, tm};
  Buf x;
  if (net.patch == 2) {
    x = cpu_patchify(image, H, W);
  } else {
    x = Buf::make(1, 3, H, W);
    std::copy(image, image + static_cast<size_t>(3) * H * W, x.v.data());
  }
  const int64_t nb = net.nb;
  {
    ConvParams p;
    p.kt = 3;
    p.kh = 3;
    p.kw = 3;
    p.pad_top = 1;
    p.pad_left = 1;
    p.prefix = 2;
    p.out_h = x.h;
    p.out_w = x.w;
    x = cpu_conv3d(x, ctx.w("encoder.conv1.weight"), ctx.w("encoder.conv1.bias"),
                   net.enc_dims[0], p, nullptr);
  }
  for (int64_t i = 0; i < nb; ++i) {
    const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
    const bool down_flag = i != nb - 1;
    Buf x_copy;
    if (net.skip_add) x_copy = x;
    for (int64_t j = 0; j < net.num_res_blocks; ++j) {
      const int64_t rin = (j == 0) ? in : out;
      const std::string pfx = "encoder.downsamples." + std::to_string(i) +
                              ".downsamples." + std::to_string(j);
      x = cpu_residual_block(ctx, x, pfx, rin, out, nullptr, nullptr, false);
    }
    if (down_flag) {
      const std::string base = "encoder.downsamples." + std::to_string(i) +
                               ".downsamples." +
                               std::to_string(net.num_res_blocks);
      x = cpu_downsample_spatial(ctx, x, base);
    }
    if (net.skip_add) {
      Buf avg = cpu_avgdown3d(x_copy, out, net.t_down[i] ? 2 : 1,
                              down_flag ? 2 : 1);
      for (size_t k = 0; k < x.v.size(); ++k) x.v[k] += avg.v[k];
    }
  }
  const int64_t C = net.enc_dims[nb];
  x = cpu_residual_block(ctx, x, "encoder.middle.0", C, C, nullptr, nullptr,
                         false);
  x = cpu_attention(ctx, x, "encoder.middle.1", C);
  x = cpu_residual_block(ctx, x, "encoder.middle.2", C, C, nullptr, nullptr,
                         false);
  Buf h = cpu_rmsnorm(x, ctx.w("encoder.head.0.gamma"));
  cpu_silu_inplace(h);
  {
    ConvParams p;
    p.kt = 3;
    p.kh = 3;
    p.kw = 3;
    p.pad_top = 1;
    p.pad_left = 1;
    p.prefix = 2;
    p.out_h = h.h;
    p.out_w = h.w;
    h = cpu_conv3d(h, ctx.w("encoder.head.2.weight"),
                   ctx.w("encoder.head.2.bias"), net.enc_out_ch, p, nullptr);
  }
  ConvParams cp;
  cp.kt = 1;
  cp.kh = 1;
  cp.kw = 1;
  cp.out_h = h.h;
  cp.out_w = h.w;
  Buf c1 = cpu_conv3d(h, ctx.w("conv1.weight"), ctx.w("conv1.bias"),
                      net.enc_out_ch, cp, nullptr);
  const int64_t hl = h.h, wl = h.w, hw = hl * wl;
  std::vector<float> mu(static_cast<size_t>(net.z_dim) * hw);
  const float* c1f = c1.frame(0);
  for (int64_t c = 0; c < net.z_dim; ++c) {
    for (int64_t p = 0; p < hw; ++p) {
      mu[static_cast<size_t>(c) * hw + p] =
          (c1f[c * hw + p] - mean[c]) / stdv[c];
    }
  }
  return mu;
}

// Resample(mode="downsample3d") temporal path: the spatial downsample runs
// first; the first chunk only records the post-spatial frame (the reference
// stores feat_cache[idx] = x.clone() and skips time_conv), later chunks
// apply the stride-2 time_conv on cat([cached last frame, x]) and replace
// the cache with the last frame of x.
Buf cpu_downsample3d_cached(const CpuCtx& ctx, const Buf& x,
                            const std::string& base, CpuConvCache& cache) {
  Buf sp = cpu_downsample_spatial(ctx, x, base);
  const int64_t C = sp.c, T = sp.t, H = sp.h, W = sp.w;
  const size_t fsz = static_cast<size_t>(C) * H * W;
  if (cache.n == 0) {
    cache.n = 1;
    cache.c = C;
    cache.h = H;
    cache.w = W;
    cache.frames.assign(sp.frame(0), sp.frame(0) + fsz);
    return sp;
  }
  Buf cat = Buf::make(T + 1, C, H, W);
  std::copy(cache.frames.data(),
            cache.frames.data() + static_cast<size_t>(cache.n) * fsz,
            cat.v.data());
  std::copy(sp.v.begin(), sp.v.end(), cat.v.begin() + fsz);
  ConvParams p;
  p.kt = 3;
  p.kh = 1;
  p.kw = 1;
  p.st = 2;
  p.pad_top = 0;
  p.pad_left = 0;
  p.out_h = H;
  p.out_w = W;
  Buf y = cpu_conv3d(cat, ctx.w(base + ".time_conv.weight"),
                     ctx.w(base + ".time_conv.bias"), C, p, nullptr);
  // cache_x = x[:, :, -1:] (post-spatial input, before time_conv).
  const float* last = sp.frame(T - 1);
  std::copy(last, last + fsz, cache.frames.data());
  cache.n = 1;
  return y;
}

struct EncoderCachesCpu {
  CpuConvCache conv1;
  std::vector<std::vector<std::array<CpuConvCache, 2>>> blk;
  std::vector<CpuConvCache> resample3d;
  CpuConvCache mid0[2];
  CpuConvCache mid2[2];
  CpuConvCache head;

  void init(const Network& net) {
    blk.assign(net.nb, std::vector<std::array<CpuConvCache, 2>>(
                           net.num_res_blocks));
    resample3d.assign(net.nb, {});
  }
};

std::vector<float> cpu_encode_video_impl(const Network& net,
                                         const detail::TensorMap& tm,
                                         const float* video, int64_t frames,
                                         int64_t H, int64_t W,
                                         const std::vector<float>& mean,
                                         const std::vector<float>& stdv) {
  CpuCtx ctx{net, tm};
  const int64_t f_lat = 1 + (frames - 1) / 4;
  const int64_t hl = H / 8, wl = W / 8;
  const int64_t hw_out = hl * wl;
  std::vector<float> mu(
      static_cast<size_t>(net.z_dim) * f_lat * hw_out);
  EncoderCachesCpu caches;
  caches.init(net);
  const int64_t nb = net.nb;
  const int64_t plane = H * W;
  for (int64_t chunk = 0; chunk < f_lat; ++chunk) {
    const int64_t start = chunk == 0 ? 0 : 1 + 4 * (chunk - 1);
    const int64_t tlen = chunk == 0 ? 1 : 4;
    Buf x = Buf::make(tlen, 3, H, W);
    for (int64_t t = 0; t < tlen; ++t) {
      float* f = x.frame(t);
      for (int64_t c = 0; c < 3; ++c) {
        const float* src = video + (static_cast<size_t>(c) * frames +
                                    static_cast<size_t>(start + t)) *
                                       plane;
        std::copy(src, src + plane, f + static_cast<size_t>(c) * plane);
      }
    }
    x = conv_cached(x, ctx.w("encoder.conv1.weight"),
                    ctx.w("encoder.conv1.bias"), net.enc_dims[0], 1, 1, H, W,
                    caches.conv1);
    int64_t h = H, w = W;
    for (int64_t i = 0; i < nb; ++i) {
      const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
      const bool down_flag = i != nb - 1;
      for (int64_t j = 0; j < net.num_res_blocks; ++j) {
        const int64_t rin = (j == 0) ? in : out;
        const std::string pfx = "encoder.downsamples." + std::to_string(i) +
                                ".downsamples." + std::to_string(j);
        x = cpu_residual_block(ctx, x, pfx, rin, out,
                               &caches.blk[i][j][0], &caches.blk[i][j][1],
                               true);
      }
      if (down_flag) {
        const std::string base = "encoder.downsamples." + std::to_string(i) +
                                 ".downsamples." +
                                 std::to_string(net.num_res_blocks);
        if (net.t_down[i]) {
          // Spatial resample followed by the cached temporal time_conv.
          x = cpu_downsample3d_cached(ctx, x, base, caches.resample3d[i]);
        } else {
          x = cpu_downsample_spatial(ctx, x, base);
        }
        h /= 2;
        w /= 2;
      }
    }
    const int64_t C = net.enc_dims[nb];
    x = cpu_residual_block(ctx, x, "encoder.middle.0", C, C,
                           &caches.mid0[0], &caches.mid0[1], true);
    x = cpu_attention(ctx, x, "encoder.middle.1", C);
    x = cpu_residual_block(ctx, x, "encoder.middle.2", C, C,
                           &caches.mid2[0], &caches.mid2[1], true);
    Buf hd = cpu_rmsnorm(x, ctx.w("encoder.head.0.gamma"));
    cpu_silu_inplace(hd);
    hd = conv_cached(hd, ctx.w("encoder.head.2.weight"),
                     ctx.w("encoder.head.2.bias"), net.enc_out_ch, 1, 1, h, w,
                     caches.head);
    ConvParams cp;
    cp.kt = 1;
    cp.kh = 1;
    cp.kw = 1;
    cp.out_h = h;
    cp.out_w = w;
    Buf c1 = cpu_conv3d(hd, ctx.w("conv1.weight"), ctx.w("conv1.bias"),
                        net.enc_out_ch, cp, nullptr);
    const float* c1f = c1.frame(0);
    for (int64_t c = 0; c < net.z_dim; ++c) {
      for (int64_t p = 0; p < hw_out; ++p) {
        mu[(static_cast<size_t>(c) * f_lat + chunk) * hw_out + p] =
            (c1f[c * hw_out + p] - mean[c]) / stdv[c];
      }
    }
  }
  return mu;
}

struct DecoderCachesCpu {
  CpuConvCache conv1;
  CpuConvCache mid0[2];
  CpuConvCache mid2[2];
  std::vector<std::vector<std::array<CpuConvCache, 2>>> blk;
  std::vector<CpuResampleCache> res;
  CpuConvCache head;

  void init(const Network& net) {
    blk.assign(net.nb, std::vector<std::array<CpuConvCache, 2>>(
                           net.num_res_blocks + 1));
    res.assign(net.nb, {});
  }
};

std::vector<float> cpu_decode_impl(const WanVaeConfig& cfg, const Network& net,
                                   const detail::TensorMap& tm,
                                   const float* latent, int64_t T_lat,
                                   int64_t H_l, int64_t W_l,
                                   const std::vector<float>& mean,
                                   const std::vector<float>& stdv) {
  CpuCtx ctx{net, tm};
  DecoderCachesCpu dc;
  dc.init(net);
  const int64_t z_dim = net.z_dim;
  const int64_t F = 4 * T_lat - 3;
  const int64_t scale = 8 * net.patch;
  const int64_t Hout = scale * H_l, Wout = scale * W_l;
  std::vector<float> out(static_cast<size_t>(3) * F * Hout * Wout, 0.f);
  const int64_t mult = net.num_res_blocks + 1;
  int64_t next_frame = 0;
  for (int64_t ci_frame = 0; ci_frame < T_lat; ++ci_frame) {
    // Latent frame ci_frame, normalized -> raw.
    Buf zf = Buf::make(1, z_dim, H_l, W_l);
    {
      float* dst = zf.frame(0);
      const int64_t hw = H_l * W_l;
      for (int64_t c = 0; c < z_dim; ++c) {
        const float* src =
            latent + static_cast<size_t>(c * T_lat + ci_frame) * hw;
        for (int64_t p = 0; p < hw; ++p) {
          dst[c * hw + p] = src[p] * stdv[c] + mean[c];
        }
      }
    }
    ConvParams p2;
    p2.kt = 1;
    p2.kh = 1;
    p2.kw = 1;
    p2.out_h = H_l;
    p2.out_w = W_l;
    Buf x = cpu_conv3d(zf, ctx.w("conv2.weight"), ctx.w("conv2.bias"), z_dim,
                       p2, nullptr);
    x = conv_cached(x, ctx.w("decoder.conv1.weight"),
                    ctx.w("decoder.conv1.bias"), net.dec_dims[0], 1, 1, H_l,
                    W_l, dc.conv1);
    const int64_t C = net.dec_dims[0];
    x = cpu_residual_block(ctx, x, "decoder.middle.0", C, C, &dc.mid0[0],
                           &dc.mid0[1], true);
    x = cpu_attention(ctx, x, "decoder.middle.1", C);
    x = cpu_residual_block(ctx, x, "decoder.middle.2", C, C, &dc.mid2[0],
                           &dc.mid2[1], true);
    const bool first_chunk = (ci_frame == 0);
    for (int64_t i = 0; i < net.nb; ++i) {
      const int64_t in = vae_layout::dec_stage_in(net, i);
      const int64_t outc = net.dec_dims[i + 1];
      const bool up_flag = i != net.nb - 1;
      Buf x_shortcut_src;
      if (net.skip_add) x_shortcut_src = x;
      Buf xm = x;
      for (int64_t j = 0; j < mult; ++j) {
        const int64_t rin = (j == 0) ? in : outc;
        const std::string pfx = "decoder.upsamples." + std::to_string(i) +
                                ".upsamples." + std::to_string(j);
        xm = cpu_residual_block(ctx, xm, pfx, rin, outc, &dc.blk[i][j][0],
                                &dc.blk[i][j][1], true);
      }
      if (up_flag) {
        const std::string base = "decoder.upsamples." + std::to_string(i) +
                                 ".upsamples." + std::to_string(mult);
        const int64_t rout = vae_layout::dec_resample_out(net, i);
        if (net.t_up[i]) {
          xm = cpu_resample_upsample3d(ctx, xm, base, dc.res[i], rout);
        } else {
          xm = cpu_upsample2x_conv(ctx, xm, base, rout);
        }
        if (net.skip_add) {
          Buf sc = cpu_dupup3d(x_shortcut_src, rout, net.t_up[i] ? 2 : 1, 2,
                               first_chunk);
          for (size_t k = 0; k < xm.v.size(); ++k) xm.v[k] += sc.v[k];
        }
      }
      x = std::move(xm);
    }
    Buf h = cpu_rmsnorm(x, ctx.w("decoder.head.0.gamma"));
    cpu_silu_inplace(h);
    h = conv_cached(h, ctx.w("decoder.head.2.weight"),
                    ctx.w("decoder.head.2.bias"), net.dec_out_ch, 1, 1, h.h,
                    h.w, dc.head);
    // Head is [T_ch][dec_out_ch][H8][W8]: patch 2 writes a 2x2 unpatchified
    // RGB block per cell, patch 1 writes the pixel directly.
    const int64_t Tch = h.t, H8 = h.h, W8 = h.w;
    for (int64_t tc = 0; tc < Tch; ++tc) {
      const float* hf = h.frame(tc);
      const int64_t fo = next_frame + tc;
      if (net.patch == 2) {
        for (int64_t c = 0; c < 3; ++c) {
          for (int64_t q = 0; q < 2; ++q) {
            for (int64_t r = 0; r < 2; ++r) {
              const int64_t ch = 4 * c + 2 * r + q;
              const float* src = hf + static_cast<size_t>(ch) * H8 * W8;
              float* dst_ch =
                  out.data() + static_cast<size_t>(c) * F * Hout * Wout;
              for (int64_t hh = 0; hh < H8; ++hh) {
                for (int64_t ww = 0; ww < W8; ++ww) {
                  float v = src[hh * W8 + ww];
                  if (v > 1.f) v = 1.f;
                  if (v < -1.f) v = -1.f;
                  dst_ch[(static_cast<size_t>(fo) * Hout + (2 * hh + q)) *
                             Wout +
                         (2 * ww + r)] = v;
                }
              }
            }
          }
        }
      } else {
        for (int64_t c = 0; c < 3; ++c) {
          const float* src = hf + static_cast<size_t>(c) * H8 * W8;
          float* dst_ch =
              out.data() + static_cast<size_t>(c) * F * Hout * Wout;
          for (int64_t hh = 0; hh < H8; ++hh) {
            for (int64_t ww = 0; ww < W8; ++ww) {
              float v = src[hh * W8 + ww];
              if (v > 1.f) v = 1.f;
              if (v < -1.f) v = -1.f;
              dst_ch[(static_cast<size_t>(fo) * Hout + hh) * Wout + ww] = v;
            }
          }
        }
      }
    }
    next_frame += Tch;
  }
  (void)cfg;
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public class
// ---------------------------------------------------------------------------

struct WanVae::Impl {
  WanVaeConfig cfg;
  Network net;
  std::unique_ptr<PthArchive> archive;
  std::vector<WanVaeTensor> owned;
  detail::TensorMap map;
  std::vector<float> mean;
  std::vector<float> stdv;
  int64_t weight_bytes = 0;
  WanVaeStats stats;
  detail::CudaVaeState* cuda = nullptr;

  ~Impl() {
#ifdef SONICBOOM_USE_CUDA
    if (cuda) detail::cuda_vae_destroy(cuda);
#endif
  }

  bool uses_cuda() const noexcept {
    return cfg.use_cuda && vae_cuda_available();
  }

  std::expected<void, std::string> finish_init() {
    if (cfg.dim <= 0 || cfg.dec_dim <= 0 || cfg.z_dim <= 0 ||
        cfg.dim_mult.empty() || cfg.num_res_blocks <= 0) {
      return std::unexpected("wan_vae: invalid config dimensions");
    }
    for (int64_t u : cfg.dim_mult) {
      if (u <= 0) return std::unexpected("wan_vae: invalid dim_mult entry");
    }
    // Auto-detect the structural dimensions from the canonical weight shapes
    // so Wan2.1 and Wan2.2 checkpoints load without a hand-written config.
    if (auto it = map.find("conv2.weight"); it != map.end() &&
        !it->second.shape.empty() && it->second.shape[0] > 0) {
      cfg.z_dim = it->second.shape[0];
    }
    if (auto it = map.find("encoder.conv1.weight"); it != map.end() &&
        it->second.shape.size() >= 2 && it->second.shape[0] > 0) {
      cfg.dim = it->second.shape[0];
      const int64_t in_ch = it->second.shape[1];
      int64_t detected = 0;
      if (in_ch == 3) detected = 1;
      else if (in_ch == 12) detected = 2;
      if (detected == 0) {
        return std::unexpected(
            "wan_vae: encoder.conv1 input channels must be 3 or 12");
      }
      if (cfg.patch != 0 && cfg.patch != detected) {
        return std::unexpected(
            "wan_vae: configured patch does not match encoder.conv1 input");
      }
      cfg.patch = detected;
    }
    if (cfg.patch == 0) cfg.patch = cfg.z_dim == 16 ? 1 : 2;
    if (cfg.patch != 1 && cfg.patch != 2) {
      return std::unexpected("wan_vae: unsupported patch size");
    }
    if (auto it = map.find("decoder.conv1.weight"); it != map.end() &&
        it->second.shape.size() >= 1 && !cfg.dim_mult.empty()) {
      const int64_t last_mult = cfg.dim_mult.back();
      if (it->second.shape[0] > 0 && it->second.shape[0] % last_mult == 0) {
        cfg.dec_dim = it->second.shape[0] / last_mult;
      }
    }
    net = vae_layout::make_network(cfg);
    // Latent normalization constants.
    if (cfg.latent_mean.empty() && cfg.latent_std.empty()) {
      if (cfg.z_dim == 48) {
        mean = builtin_mean();
        stdv = builtin_std();
      } else if (cfg.z_dim == 16) {
        mean = builtin_mean16();
        stdv = builtin_std16();
      } else {
        mean.assign(static_cast<size_t>(cfg.z_dim), 0.f);
        stdv.assign(static_cast<size_t>(cfg.z_dim), 1.f);
      }
    } else {
      if (static_cast<int64_t>(cfg.latent_mean.size()) != cfg.z_dim ||
          static_cast<int64_t>(cfg.latent_std.size()) != cfg.z_dim) {
        return std::unexpected(
            "wan_vae: latent_mean/latent_std must both have z_dim entries");
      }
      mean = cfg.latent_mean;
      stdv = cfg.latent_std;
      for (float s : stdv) {
        if (!(s > 0.f)) return std::unexpected("wan_vae: latent_std must be > 0");
      }
    }
    const auto specs = vae_layout::required_tensors(net);
    std::unordered_set<std::string> known;
    for (const auto& s : specs) known.insert(s.name);
    // Reject unknown tensors (catches layout drift).
    for (const auto& [name, view] : map) {
      if (!known.count(name)) {
        return std::unexpected("wan_vae: unexpected tensor '" + name + "'");
      }
    }
    weight_bytes = 0;
    for (const auto& s : specs) {
      auto it = map.find(s.name);
      if (it == map.end()) {
        return std::unexpected("wan_vae: missing tensor '" + s.name + "'");
      }
      if (it->second.shape != s.shape) {
        return std::unexpected("wan_vae: shape mismatch for '" + s.name + "'");
      }
      weight_bytes += numel_of(s.shape) * 4;
    }
    return {};
  }
};

WanVae::WanVae(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WanVae::~WanVae() = default;

std::expected<std::unique_ptr<WanVae>, std::string> WanVae::from_tensors(
    std::vector<std::pair<std::string, WanVaeTensor>> tensors,
    WanVaeConfig config) {
  auto impl = std::make_unique<Impl>();
  impl->cfg = std::move(config);
  impl->owned.reserve(tensors.size());
  for (auto& [raw_name, tensor] : tensors) {
    const std::string name = normalize_pth_name(raw_name, impl->cfg.num_res_blocks);
    if (impl->map.count(name)) {
      return std::unexpected("wan_vae: duplicate tensor '" + name + "'");
    }
    const int64_t n = numel_of(tensor.shape);
    if (n <= 0 || static_cast<int64_t>(tensor.data.size()) != n) {
      return std::unexpected("wan_vae: tensor '" + name +
                             "' data size does not match shape");
    }
    const auto shape = tensor.shape;
    impl->owned.push_back(WanVaeTensor{shape, std::move(tensor.data)});
    const WanVaeTensor& stored = impl->owned.back();
    impl->map.emplace(name, detail::TensorView{stored.data.data(), shape});
  }
  if (auto r = impl->finish_init(); !r) return std::unexpected(r.error());
  return std::unique_ptr<WanVae>(new WanVae(std::move(impl)));
}

std::expected<std::unique_ptr<WanVae>, std::string> WanVae::load(
    const std::filesystem::path& path, WanVaeConfig config) {
  auto archive = PthArchive::open(path);
  if (!archive) return std::unexpected(archive.error());
  auto impl = std::make_unique<Impl>();
  impl->cfg = std::move(config);
  impl->archive = std::move(*archive);
  impl->owned.reserve(impl->archive->tensors().size());
  for (const auto& t : impl->archive->tensors()) {
    if (t.dtype != PthDType::Float32) {
      return std::unexpected("wan_vae: tensor '" + t.name +
                             "' is not float32");
    }
    if (t.byte_size != static_cast<uint64_t>(t.numel) * 4) {
      return std::unexpected("wan_vae: tensor '" + t.name +
                             "' has inconsistent byte size");
    }
    const void* raw = impl->archive->bytes(t);
    const float* ptr = static_cast<const float*>(raw);
    if (reinterpret_cast<uintptr_t>(raw) % alignof(float) != 0) {
      const float* src = static_cast<const float*>(raw);
      WanVaeTensor copy;
      copy.shape = t.shape;
      copy.data.assign(src, src + t.numel);
      impl->owned.push_back(std::move(copy));
      ptr = impl->owned.back().data.data();
    }
    const std::string key =
        normalize_pth_name(t.name, impl->cfg.num_res_blocks);
    if (impl->map.count(key)) {
      return std::unexpected("wan_vae: duplicate tensor '" + key + "'");
    }
    impl->map.emplace(key, detail::TensorView{ptr, t.shape});
  }
  if (auto r = impl->finish_init(); !r) return std::unexpected(r.error());
  return std::unique_ptr<WanVae>(new WanVae(std::move(impl)));
}

const WanVaeConfig& WanVae::config() const noexcept { return impl_->cfg; }
int64_t WanVae::spatial_scale() const noexcept {
  return 8 * impl_->net.patch;
}
bool WanVae::uses_cuda() const noexcept { return impl_->uses_cuda(); }
int64_t WanVae::weight_bytes() const noexcept { return impl_->weight_bytes; }
WanVaeStats WanVae::last_stats() const noexcept { return impl_->stats; }

void WanVae::release_device() {
#ifdef SONICBOOM_USE_CUDA
  if (impl_->cuda) detail::cuda_vae_release_device(impl_->cuda);
#endif
}

void WanVae::release_workspace() {
#ifdef SONICBOOM_USE_CUDA
  if (impl_->cuda) detail::cuda_vae_release_workspace(impl_->cuda);
#endif
}

bool WanVae::device_resident() const noexcept {
#ifdef SONICBOOM_USE_CUDA
  if (impl_->cuda) return detail::cuda_vae_device_resident(impl_->cuda);
#endif
  return false;
}

int64_t WanVae::device_weight_bytes() const noexcept {
#ifdef SONICBOOM_USE_CUDA
  if (impl_->cuda) return detail::cuda_vae_device_weight_bytes(impl_->cuda);
#endif
  return 0;
}

std::expected<void, std::string> WanVae::ensure_device_resident() {
  if (!impl_->uses_cuda()) return {};
#ifdef SONICBOOM_USE_CUDA
  if (!impl_->cuda) {
    std::string err;
    impl_->cuda = detail::cuda_vae_create(impl_->cfg, impl_->net, impl_->map,
                                          impl_->mean, impl_->stdv, &err);
    if (!impl_->cuda) {
      return std::unexpected(err.empty() ? "wan_vae: CUDA init failed" : err);
    }
  }
  std::string err;
  if (!detail::cuda_vae_ensure_device_resident(impl_->cuda, &err)) {
    return std::unexpected(err);
  }
  return {};
#else
  return {};
#endif
}

std::expected<std::vector<float>, std::string> WanVae::decode(
    std::span<const float> latent, int64_t f_lat, int64_t h_lat, int64_t w_lat) {
  if (f_lat < 1 || h_lat < 1 || w_lat < 1) {
    return std::unexpected("wan_vae: invalid latent dimensions");
  }
  const int64_t z = impl_->net.z_dim;
  if (static_cast<int64_t>(latent.size()) != z * f_lat * h_lat * w_lat) {
    return std::unexpected("wan_vae: latent size does not match shape");
  }
  const int64_t F = 4 * f_lat - 3;
  const int64_t scale = spatial_scale();
  const int64_t Hout = scale * h_lat, Wout = scale * w_lat;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<float> out(static_cast<size_t>(3) * F * Hout * Wout);
  bool cuda_ok = false;
#ifdef SONICBOOM_USE_CUDA
  if (impl_->uses_cuda()) {
    if (auto r = ensure_device_resident(); !r) {
      return std::unexpected(r.error());
    }
    std::string err;
    WanVaeStats st = impl_->stats;
    if (!detail::cuda_vae_decode(impl_->cuda, latent, f_lat, h_lat, w_lat, out,
                                 st, &err)) {
      return std::unexpected(err);
    }
    impl_->stats = st;
    impl_->stats.cuda = true;
    cuda_ok = true;
  }
#endif
  if (!cuda_ok) {
    out = cpu_decode_impl(impl_->cfg, impl_->net, impl_->map, latent.data(),
                          f_lat, h_lat, w_lat, impl_->mean, impl_->stdv);
    impl_->stats.cuda = false;
    impl_->stats.tile_count = 1;
    impl_->stats.tile_frames = F;
    impl_->stats.peak_device_bytes = 0;
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_seconds =
      std::chrono::duration<double>(t1 - t0).count();
  return out;
}

std::expected<std::vector<float>, std::string> WanVae::encode(
    std::span<const float> image, int64_t height, int64_t width) {
  const int64_t scale = spatial_scale();
  if (height <= 0 || width <= 0 || height % scale != 0 || width % scale != 0) {
    return std::unexpected(
        "wan_vae: encode height/width must be positive multiples of " +
        std::to_string(scale));
  }
  if (static_cast<int64_t>(image.size()) != 3 * height * width) {
    return std::unexpected("wan_vae: image size does not match [3,1,H,W]");
  }
  const int64_t hl = height / scale, wl = width / scale;
  std::vector<float> mu(
      static_cast<size_t>(impl_->net.z_dim) * hl * wl);
  const auto t0 = std::chrono::steady_clock::now();
  bool cuda_ok = false;
#ifdef SONICBOOM_USE_CUDA
  if (impl_->uses_cuda()) {
    if (auto r = ensure_device_resident(); !r) {
      return std::unexpected(r.error());
    }
    std::string err;
    WanVaeStats st = impl_->stats;
    if (!detail::cuda_vae_encode(impl_->cuda, image, height, width, mu, st,
                                 &err)) {
      return std::unexpected(err);
    }
    impl_->stats = st;
    impl_->stats.cuda = true;
    cuda_ok = true;
  }
#endif
  if (!cuda_ok) {
    mu = cpu_encode_impl(impl_->net, impl_->map, image.data(),
                         height, width, impl_->mean, impl_->stdv);
    impl_->stats.cuda = false;
    impl_->stats.peak_device_bytes = 0;
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.encode_seconds =
      std::chrono::duration<double>(t1 - t0).count();
  return mu;
}

std::expected<std::vector<float>, std::string> WanVae::encode_video(
    std::span<const float> video, int64_t frames, int64_t height,
    int64_t width) {
  const int64_t scale = spatial_scale();
  if (impl_->net.patch != 1) {
    return std::unexpected("wan_vae: encode_video requires the patch-1 VAE");
  }
  if (frames < 1 || (frames - 1) % 4 != 0) {
    return std::unexpected("wan_vae: video frames must be >= 1 and 1 mod 4");
  }
  if (height <= 0 || width <= 0 || height % scale != 0 || width % scale != 0) {
    return std::unexpected(
        "wan_vae: encode_video height/width must be positive multiples of " +
        std::to_string(scale));
  }
  if (static_cast<int64_t>(video.size()) != 3 * frames * height * width) {
    return std::unexpected(
        "wan_vae: video size does not match [3, frames, height, width]");
  }
  const int64_t f_lat = 1 + (frames - 1) / 4;
  const int64_t hl = height / scale, wl = width / scale;
  std::vector<float> mu(
      static_cast<size_t>(impl_->net.z_dim) * f_lat * hl * wl);
  const auto t0 = std::chrono::steady_clock::now();
  bool cuda_ok = false;
#ifdef SONICBOOM_USE_CUDA
  if (impl_->uses_cuda()) {
    if (auto r = ensure_device_resident(); !r) {
      return std::unexpected(r.error());
    }
    std::string err;
    WanVaeStats st = impl_->stats;
    if (!detail::cuda_vae_encode_video(impl_->cuda, video, frames, height,
                                       width, mu, st, &err)) {
      return std::unexpected(err);
    }
    impl_->stats = st;
    impl_->stats.cuda = true;
    cuda_ok = true;
  }
#endif
  if (!cuda_ok) {
    mu = cpu_encode_video_impl(impl_->net, impl_->map, video.data(), frames,
                               height, width, impl_->mean, impl_->stdv);
    impl_->stats.cuda = false;
    impl_->stats.tile_count = 1;
    impl_->stats.tile_frames = frames;
    impl_->stats.peak_device_bytes = 0;
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.encode_seconds =
      std::chrono::duration<double>(t1 - t0).count();
  return mu;
}

bool vae_cuda_available() noexcept {
#ifdef SONICBOOM_USE_CUDA
  return detail::cuda_vae_available();
#else
  return false;
#endif
}

}  // namespace sonicboom::wan
