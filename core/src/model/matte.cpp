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

#include <sonicboom/model/matte.h>

#include <sonicboom/safetensors/reader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "matte_internal.h"
#if defined(SONICBOOM_USE_CUDA)
#include "matte_cuda.h"
#endif

namespace sonicboom::matte {
namespace detail {
namespace {

// ---------------------------------------------------------------------------
// safetensors helpers
// ---------------------------------------------------------------------------

struct Src {
  safetensors::Reader reader;

  const safetensors::TensorInfo* info(const std::string& name) const {
    return reader.tensor(name);
  }
  bool has(const std::string& name) const { return reader.tensor(name) != nullptr; }

  bool shape(const std::string& name, std::vector<uint64_t>* sh, std::string* err) const {
    const auto* t = info(name);
    if (!t) {
      if (err) *err = "matte: missing tensor " + name;
      return false;
    }
    *sh = t->shape;
    return true;
  }

  bool f32(const std::string& name, uint64_t expect_n, std::vector<float>* out,
           std::string* err) const {
    const auto* t = info(name);
    if (!t) {
      if (err) *err = "matte: missing tensor " + name;
      return false;
    }
    if (t->dtype != safetensors::DType::F32) {
      if (err) *err = "matte: tensor " + name + " is not F32";
      return false;
    }
    if (expect_n != std::numeric_limits<uint64_t>::max() && t->n_elements != expect_n) {
      if (err) {
        *err = "matte: tensor " + name + " has " + std::to_string(t->n_elements) +
               " elements, expected " + std::to_string(expect_n);
      }
      return false;
    }
    auto bytes = reader.tensor_data(*t);
    if (!bytes || bytes->size() != t->n_elements * sizeof(float)) {
      if (err) *err = "matte: bad data range for " + name;
      return false;
    }
    out->resize(t->n_elements);
    if (!out->empty()) std::memcpy(out->data(), bytes->data(), bytes->size());
    return true;
  }

  bool i64(const std::string& name, uint64_t expect_n, std::vector<int64_t>* out,
           std::string* err) const {
    const auto* t = info(name);
    if (!t) {
      if (err) *err = "matte: missing tensor " + name;
      return false;
    }
    if (t->dtype != safetensors::DType::I64) {
      if (err) *err = "matte: tensor " + name + " is not I64";
      return false;
    }
    if (t->n_elements != expect_n) {
      if (err) *err = "matte: tensor " + name + " has wrong size";
      return false;
    }
    auto bytes = reader.tensor_data(*t);
    if (!bytes || bytes->size() != t->n_elements * sizeof(int64_t)) {
      if (err) *err = "matte: bad data range for " + name;
      return false;
    }
    out->resize(t->n_elements);
    if (!out->empty()) std::memcpy(out->data(), bytes->data(), bytes->size());
    return true;
  }
};

bool load_norm(const Src& s, const std::string& base, int dim, NormW* out, std::string* err) {
  out->dim = dim;
  return s.f32(base + ".weight", dim, &out->g, err) &&
         s.f32(base + ".bias", dim, &out->b, err);
}

bool load_linear(const Src& s, const std::string& base, int in, int out_n, int act,
                 LinearW* out, std::string* err) {
  std::vector<uint64_t> sh;
  if (!s.shape(base + ".weight", &sh, err)) return false;
  if (sh.size() != 2 || sh[0] != uint64_t(out_n) || sh[1] != uint64_t(in)) {
    if (err) *err = "matte: unexpected linear shape for " + base + ".weight";
    return false;
  }
  out->in = in;
  out->out = out_n;
  out->act = act;
  if (!s.f32(base + ".weight", uint64_t(in) * uint64_t(out_n), &out->w, err)) return false;
  if (s.has(base + ".bias")) {
    if (!s.f32(base + ".bias", uint64_t(out_n), &out->b, err)) return false;
  } else {
    out->b.clear();
  }
  return true;
}

bool load_conv(const Src& s, const std::string& base, const std::string& bn_base, int act,
               int stride_override, int pad_override, ConvW* out, std::string* err) {
  std::vector<uint64_t> sh;
  if (!s.shape(base + ".weight", &sh, err)) return false;
  if (sh.size() != 4) {
    if (err) *err = "matte: unexpected conv shape for " + base + ".weight";
    return false;
  }
  out->cout = int(sh[0]);
  out->cin = int(sh[1]);
  out->kh = int(sh[2]);
  out->kw = int(sh[3]);
  out->stride = stride_override > 0 ? stride_override : 1;
  out->pad = pad_override >= 0 ? pad_override : (out->kh / 2);
  out->act = act;
  const uint64_t nw =
      uint64_t(out->cout) * uint64_t(out->cin) * uint64_t(out->kh) * uint64_t(out->kw);
  if (!s.f32(base + ".weight", nw, &out->w, err)) return false;

  const bool has_bias = s.has(base + ".bias");
  std::vector<float> bias;
  if (has_bias && !s.f32(base + ".bias", uint64_t(out->cout), &bias, err)) return false;

  if (!bn_base.empty()) {
    std::vector<float> gamma, beta, mean, var;
    const uint64_t oc = uint64_t(out->cout);
    if (!s.f32(bn_base + ".weight", oc, &gamma, err)) return false;
    if (!s.f32(bn_base + ".bias", oc, &beta, err)) return false;
    if (!s.f32(bn_base + ".running_mean", oc, &mean, err)) return false;
    if (!s.f32(bn_base + ".running_var", oc, &var, err)) return false;
    out->b.assign(oc, 0.0f);
    const uint64_t inner = nw / oc;
    for (size_t o = 0; o < oc; ++o) {
      const float sc = gamma[o] / std::sqrt(var[o] + 1e-5f);
      float* row = out->w.data() + o * inner;
      for (size_t i = 0; i < inner; ++i) row[i] *= sc;
      const float cb = has_bias ? bias[o] : 0.0f;
      out->b[o] = (cb - mean[o]) * sc + beta[o];
    }
  } else if (has_bias) {
    out->b = std::move(bias);
  } else {
    out->b.clear();
  }
  return true;
}

bool load_deform(const Src& s, const std::string& base, const std::string& bn_base,
                 DeformW* out, std::string* err) {
  std::vector<uint64_t> sh;
  if (!s.shape(base + ".atrous_conv.regular_conv.weight", &sh, err)) return false;
  if (sh.size() != 4 || sh[2] != sh[3]) {
    if (err) *err = "matte: bad deformable conv shape for " + base;
    return false;
  }
  const int k = int(sh[2]);
  out->kernel = k;
  if (!load_conv(s, base + ".atrous_conv.regular_conv", bn_base, ACT_RELU, 1, k / 2,
                 &out->regular, err)) {
    return false;
  }
  if (!load_conv(s, base + ".atrous_conv.offset_conv", "", ACT_NONE, 1, k / 2,
                 &out->offset, err)) {
    return false;
  }
  if (!load_conv(s, base + ".atrous_conv.modulator_conv", "", ACT_NONE, 1, k / 2,
                 &out->mod, err)) {
    return false;
  }
  const int kk = k * k;
  if (out->offset.cout != 2 * kk || out->mod.cout != kk) {
    if (err) *err = "matte: unexpected deformable offset/mod channels in " + base;
    return false;
  }
  return true;
}

bool load_aspp(const Src& s, const std::string& base, ASPPW* out, std::string* err) {
  if (!load_deform(s, base + ".aspp1", base + ".aspp1.bn", &out->deform[0], err)) return false;
  for (int i = 0; i < 3; ++i) {
    const std::string d = base + ".aspp_deforms." + std::to_string(i);
    if (!load_deform(s, d, d + ".bn", &out->deform[i + 1], err)) return false;
  }
  const int expected_k[4] = {1, 1, 3, 7};
  for (int i = 0; i < 4; ++i) {
    if (out->deform[i].kernel != expected_k[i]) {
      if (err) *err = "matte: unexpected ASPP deformable kernel size in " + base;
      return false;
    }
  }
  std::vector<float> raw_gw;
  if (!s.f32(base + ".global_avg_pool.1.weight", 256ull * 64ull, &raw_gw, err)) return false;
  std::vector<float> gamma, beta, mean, var;
  const std::string gbn = base + ".global_avg_pool.2";
  if (!s.f32(gbn + ".weight", 256, &gamma, err)) return false;
  if (!s.f32(gbn + ".bias", 256, &beta, err)) return false;
  if (!s.f32(gbn + ".running_mean", 256, &mean, err)) return false;
  if (!s.f32(gbn + ".running_var", 256, &var, err)) return false;
  out->global_out = 256;
  out->global_in = 64;
  out->global_w.resize(256 * 64);
  out->global_b.resize(256);
  for (int o = 0; o < 256; ++o) {
    const float sc = gamma[o] / std::sqrt(var[o] + 1e-5f);
    for (int c = 0; c < 64; ++c) {
      out->global_w[size_t(o) * 64 + c] = raw_gw[size_t(o) * 64 + c] * sc;
    }
    out->global_b[o] = beta[o] - mean[o] * sc;
  }
  if (!load_conv(s, base + ".conv1", base + ".bn1", ACT_RELU, 1, 0, &out->conv1, err)) {
    return false;
  }
  if (out->conv1.cin != 1280 || out->conv1.cout != 64) {
    if (err) *err = "matte: unexpected ASPP conv1 shape in " + base;
    return false;
  }
  return true;
}

bool load_decblk(const Src& s, const std::string& base, DecBlkW* out, std::string* err) {
  if (!load_conv(s, base + ".conv_in", base + ".bn_in", ACT_RELU, 1, 1, &out->conv_in, err)) {
    return false;
  }
  if (!load_aspp(s, base + ".dec_att", &out->aspp, err)) return false;
  if (!load_conv(s, base + ".conv_out", base + ".bn_out", ACT_NONE, 1, 1, &out->conv_out, err)) {
    return false;
  }
  if (out->conv_in.cout != 64 || out->conv_out.cin != 64) {
    if (err) *err = "matte: unexpected decoder block channels in " + base;
    return false;
  }
  return true;
}

bool load_simple(const Src& s, const std::string& base, int cin, int cout, SimpleW* out,
                 std::string* err) {
  if (!load_conv(s, base + ".conv1", "", ACT_NONE, 1, 1, &out->conv1, err)) return false;
  if (!load_conv(s, base + ".conv_out", "", ACT_NONE, 1, 1, &out->conv_out, err)) return false;
  if (out->conv1.cin != cin || out->conv1.cout != 64 || out->conv_out.cout != cout ||
      out->conv_out.cin != 64) {
    if (err) *err = "matte: unexpected patch injection shape in " + base;
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Small tensor helpers for the CPU reference forward
// ---------------------------------------------------------------------------

struct CpuTensor {
  int c = 0;
  int h = 0;
  int w = 0;
  std::vector<float> v;

  float& at(int ch, int y, int x) { return v[(size_t(ch) * h + y) * w + x]; }
  float at(int ch, int y, int x) const { return v[(size_t(ch) * h + y) * w + x]; }
};

inline float act_value(float x, int act) {
  switch (act) {
    case ACT_RELU:
      return x > 0.0f ? x : 0.0f;
    case ACT_SIGMOID:
      return 1.0f / (1.0f + std::exp(-x));
    case ACT_GELU:
      return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
    default:
      return x;
  }
}

CpuTensor conv2d_cpu(const CpuTensor& x, const ConvW& cw) {
  CpuTensor out;
  out.c = cw.cout;
  out.h = (x.h + 2 * cw.pad - cw.kh) / cw.stride + 1;
  out.w = (x.w + 2 * cw.pad - cw.kw) / cw.stride + 1;
  out.v.assign(size_t(out.c) * out.h * out.w, 0.0f);
  const bool has_b = !cw.b.empty();
  for (int oc = 0; oc < cw.cout; ++oc) {
    const float bias = has_b ? cw.b[oc] : 0.0f;
    for (int oy = 0; oy < out.h; ++oy) {
      for (int ox = 0; ox < out.w; ++ox) {
        float acc = bias;
        for (int ic = 0; ic < cw.cin; ++ic) {
          const float* xp = x.v.data() + size_t(ic) * x.h * x.w;
          for (int ky = 0; ky < cw.kh; ++ky) {
            const int iy = oy * cw.stride - cw.pad + ky;
            if (iy < 0 || iy >= x.h) continue;
            const float* xrow = xp + size_t(iy) * x.w;
            const float* wrow = cw.w.data() +
                                (((size_t(oc) * cw.cin + ic) * cw.kh + ky) * cw.kw);
            for (int kx = 0; kx < cw.kw; ++kx) {
              const int ix = ox * cw.stride - cw.pad + kx;
              if (ix < 0 || ix >= x.w) continue;
              acc += wrow[kx] * xrow[ix];
            }
          }
        }
        out.at(oc, oy, ox) = act_value(acc, cw.act);
      }
    }
  }
  return out;
}

std::vector<float> linear_cpu(const std::vector<float>& x, int L, const LinearW& lw) {
  std::vector<float> out(size_t(L) * lw.out, 0.0f);
  const bool has_b = !lw.b.empty();
  for (int l = 0; l < L; ++l) {
    const float* xr = x.data() + size_t(l) * lw.in;
    float* yr = out.data() + size_t(l) * lw.out;
    for (int o = 0; o < lw.out; ++o) {
      const float* wr = lw.w.data() + size_t(o) * lw.in;
      float acc = has_b ? lw.b[o] : 0.0f;
      for (int i = 0; i < lw.in; ++i) acc += xr[i] * wr[i];
      yr[o] = act_value(acc, lw.act);
    }
  }
  return out;
}

void layernorm_tokens(std::vector<float>& x, int L, const NormW& nw) {
  const int C = nw.dim;
  for (int l = 0; l < L; ++l) {
    float* row = x.data() + size_t(l) * C;
    double mean = 0.0;
    for (int c = 0; c < C; ++c) mean += double(row[c]);
    mean /= double(C);
    double var = 0.0;
    for (int c = 0; c < C; ++c) {
      const double d = double(row[c]) - mean;
      var += d * d;
    }
    var /= double(C);
    const double inv = 1.0 / std::sqrt(var + 1e-5);
    for (int c = 0; c < C; ++c) {
      row[c] = float((double(row[c]) - mean) * inv * double(nw.g[c]) + double(nw.b[c]));
    }
  }
}

CpuTensor upsample_align_cpu(const CpuTensor& x, int oh, int ow) {
  if (x.h == oh && x.w == ow) return x;
  CpuTensor out;
  out.c = x.c;
  out.h = oh;
  out.w = ow;
  out.v.assign(size_t(out.c) * oh * ow, 0.0f);
  for (int oy = 0; oy < oh; ++oy) {
    const float sy = oh > 1 ? float(oy) * float(x.h - 1) / float(oh - 1) : 0.0f;
    int y0 = int(std::floor(sy));
    if (y0 > x.h - 1) y0 = x.h - 1;
    const int y1 = std::min(y0 + 1, x.h - 1);
    const float fy = sy - float(y0);
    for (int ox = 0; ox < ow; ++ox) {
      const float sx = ow > 1 ? float(ox) * float(x.w - 1) / float(ow - 1) : 0.0f;
      int x0 = int(std::floor(sx));
      if (x0 > x.w - 1) x0 = x.w - 1;
      const int x1 = std::min(x0 + 1, x.w - 1);
      const float fx = sx - float(x0);
      for (int c = 0; c < x.c; ++c) {
        const float v00 = x.at(c, y0, x0);
        const float v01 = x.at(c, y0, x1);
        const float v10 = x.at(c, y1, x0);
        const float v11 = x.at(c, y1, x1);
        const float top = v00 + (v01 - v00) * fx;
        const float bot = v10 + (v11 - v10) * fx;
        out.at(c, oy, ox) = top + (bot - top) * fy;
      }
    }
  }
  return out;
}

CpuTensor concat_channels(const std::vector<const CpuTensor*>& ts) {
  CpuTensor out;
  out.h = ts[0]->h;
  out.w = ts[0]->w;
  for (const CpuTensor* t : ts) out.c += t->c;
  const int HW = out.h * out.w;
  out.v.resize(size_t(out.c) * HW);
  int c0 = 0;
  for (const CpuTensor* t : ts) {
    std::memcpy(out.v.data() + size_t(c0) * HW, t->v.data(),
                size_t(t->c) * HW * sizeof(float));
    c0 += t->c;
  }
  return out;
}

CpuTensor add_tensors(const CpuTensor& a, const CpuTensor& b) {
  CpuTensor out = a;
  for (size_t i = 0; i < out.v.size(); ++i) out.v[i] += b.v[i];
  return out;
}

CpuTensor image_to_patches_cpu(const CpuTensor& x, int ref_h, int ref_w) {
  const int gh = x.h / ref_h;
  const int gw = x.w / ref_w;
  CpuTensor out;
  out.c = x.c * gh * gw;
  out.h = ref_h;
  out.w = ref_w;
  out.v.assign(size_t(out.c) * ref_h * ref_w, 0.0f);
  for (int c = 0; c < x.c; ++c) {
    for (int hg = 0; hg < gh; ++hg) {
      for (int wg = 0; wg < gw; ++wg) {
        const int oc = (c * gh + hg) * gw + wg;
        for (int y = 0; y < ref_h; ++y) {
          const int iy = hg * ref_h + y;
          for (int xx = 0; xx < ref_w; ++xx) {
            const int ix = wg * ref_w + xx;
            out.at(oc, y, xx) = x.at(c, iy, ix);
          }
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Deformable conv, ASPP, decoder blocks
// ---------------------------------------------------------------------------

inline void sample_bilinear(const CpuTensor& x, int c, float sy, float sx, float* val) {
  const int H = x.h;
  const int W = x.w;
  if (!(sy > -1.0f && sy < float(H) && sx > -1.0f && sx < float(W))) {
    *val = 0.0f;
    return;
  }
  const int y0 = int(std::floor(sy));
  const int x0 = int(std::floor(sx));
  const int y1 = y0 + 1;
  const int x1 = x0 + 1;
  const float ly = sy - float(y0);
  const float lx = sx - float(x0);
  const float hy = 1.0f - ly;
  const float hx = 1.0f - lx;
  const float* plane = x.v.data() + size_t(c) * H * W;
  auto px = [&](int yy, int xx) -> float {
    if (yy < 0 || yy >= H || xx < 0 || xx >= W) return 0.0f;
    return plane[size_t(yy) * W + xx];
  };
  const float v1 = (y0 >= 0 && x0 >= 0) ? px(y0, x0) : 0.0f;
  const float v2 = (y0 >= 0 && x1 <= W - 1) ? px(y0, x1) : 0.0f;
  const float v3 = (y1 <= H - 1 && x0 >= 0) ? px(y1, x0) : 0.0f;
  const float v4 = (y1 <= H - 1 && x1 <= W - 1) ? px(y1, x1) : 0.0f;
  *val = hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
}

CpuTensor deform_conv_cpu(const CpuTensor& x, const DeformW& dw) {
  const int H = x.h;
  const int W = x.w;
  CpuTensor offset = conv2d_cpu(x, dw.offset);
  CpuTensor modraw = conv2d_cpu(x, dw.mod);
  const ConvW& rw = dw.regular;
  const int kh = rw.kh;
  const int kw = rw.kw;
  const int taps = kh * kw;
  const int O = rw.cout;
  const int I = rw.cin;
  const int K = I * taps;
  const int HW = H * W;
  const int oh = (H + 2 * rw.pad - kh) / rw.stride + 1;
  const int ow = (W + 2 * rw.pad - kw) / rw.stride + 1;
  CpuTensor out;
  out.c = O;
  out.h = oh;
  out.w = ow;
  out.v.assign(size_t(O) * oh * ow, 0.0f);

  std::vector<float> cols(K);
  for (int oy = 0; oy < oh; ++oy) {
    for (int ox = 0; ox < ow; ++ox) {
      const int p = oy * ow + ox;
      for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
          const int tap = ky * kw + kx;
          const float offy = offset.v[size_t(2 * tap) * HW + p];
          const float offx = offset.v[size_t(2 * tap + 1) * HW + p];
          const float mraw = modraw.v[size_t(tap) * HW + p];
          const float m = 2.0f / (1.0f + std::exp(-mraw));
          const float sy = float(oy * rw.stride - rw.pad + ky) + offy;
          const float sx = float(ox * rw.stride - rw.pad + kx) + offx;
          for (int c = 0; c < I; ++c) {
            float val = 0.0f;
            sample_bilinear(x, c, sy, sx, &val);
            cols[size_t(c) * taps + tap] = m * val;
          }
        }
      }
      for (int oc = 0; oc < O; ++oc) {
        const float* wr = rw.w.data() + size_t(oc) * K;
        float acc = rw.b.empty() ? 0.0f : rw.b[oc];
        for (int k = 0; k < K; ++k) acc += wr[k] * cols[k];
        out.at(oc, oy, ox) = act_value(acc, rw.act);
      }
    }
  }
  return out;
}

CpuTensor aspp_cpu(const CpuTensor& x, const ASPPW& a) {
  std::vector<CpuTensor> branches(5);
  for (int i = 0; i < 4; ++i) branches[i] = deform_conv_cpu(x, a.deform[i]);
  const int HW = x.h * x.w;
  const int cin = x.c;
  std::vector<float> mean(cin, 0.0f);
  for (int c = 0; c < cin; ++c) {
    double s = 0.0;
    for (int p = 0; p < HW; ++p) s += double(x.v[size_t(c) * HW + p]);
    mean[c] = float(s / double(HW));
  }
  CpuTensor g;
  g.c = a.global_out;
  g.h = x.h;
  g.w = x.w;
  g.v.assign(size_t(g.c) * HW, 0.0f);
  for (int o = 0; o < a.global_out; ++o) {
    float acc = a.global_b[o];
    for (int c = 0; c < cin; ++c) acc += a.global_w[size_t(o) * cin + c] * mean[c];
    acc = act_value(acc, ACT_RELU);
    for (int p = 0; p < HW; ++p) g.v[size_t(o) * HW + p] = acc;
  }
  branches[4] = std::move(g);
  std::vector<const CpuTensor*> ptrs;
  for (int i = 0; i < 5; ++i) ptrs.push_back(&branches[i]);
  CpuTensor cat = concat_channels(ptrs);
  return conv2d_cpu(cat, a.conv1);
}

CpuTensor decblk_cpu(const CpuTensor& x, const DecBlkW& d) {
  CpuTensor h = conv2d_cpu(x, d.conv_in);
  CpuTensor a = aspp_cpu(h, d.aspp);
  return conv2d_cpu(a, d.conv_out);
}

CpuTensor simple_cpu(const CpuTensor& x, const SimpleW& s) {
  CpuTensor h = conv2d_cpu(x, s.conv1);
  return conv2d_cpu(h, s.conv_out);
}

CpuTensor gdt_cpu(const CpuTensor& p, const GdtW& g) {
  CpuTensor a = conv2d_cpu(p, g.conv);
  CpuTensor att = conv2d_cpu(a, g.attn);
  CpuTensor out = p;
  const int HW = p.h * p.w;
  for (int c = 0; c < p.c; ++c) {
    for (int i = 0; i < HW; ++i) out.v[size_t(c) * HW + i] *= att.v[i];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Swin-T backbone
// ---------------------------------------------------------------------------

void softmax_rows(const std::vector<float>& in, std::vector<float>* out, int n) {
  for (int i = 0; i < n; ++i) {
    const float* r = in.data() + size_t(i) * n;
    float mx = r[0];
    for (int j = 1; j < n; ++j) mx = std::max(mx, r[j]);
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
      const float e = std::exp(r[j] - mx);
      (*out)[size_t(i) * n + j] = e;
      sum += double(e);
    }
    const float inv = float(1.0 / sum);
    for (int j = 0; j < n; ++j) (*out)[size_t(i) * n + j] *= inv;
  }
}

std::vector<float> run_swin_block(const std::vector<float>& x, int H, int W,
                                  const BlockW& blk, const std::vector<int32_t>& rel_index) {
  const int C = blk.n1.dim;
  const int L = H * W;
  const std::vector<float> residual = x;
  std::vector<float> y = x;
  layernorm_tokens(y, L, blk.n1);

  const int Hp = ((H + 6) / 7) * 7;
  const int Wp = ((W + 6) / 7) * 7;
  const int Lp = Hp * Wp;
  const int shift = blk.shift;
  std::vector<float> padded(size_t(Lp) * C, 0.0f);
  for (int hy = 0; hy < H; ++hy) {
    const int py = (hy + shift) % Hp;
    for (int hx = 0; hx < W; ++hx) {
      const int px = (hx + shift) % Wp;
      std::memcpy(padded.data() + (size_t(py) * Wp + px) * C,
                  y.data() + (size_t(hy) * W + hx) * C, size_t(C) * sizeof(float));
    }
  }
  std::vector<float> qkv = linear_cpu(padded, Lp, blk.attn.qkv);
  const int heads = blk.attn.heads;
  const int hd = C / heads;
  const float scale = 1.0f / std::sqrt(float(hd));

  std::vector<int> zone_h(Hp), zone_w(Wp);
  const int h0 = std::max(0, Hp - 7);
  const int h1 = std::max(0, Hp - 3);
  const int w0 = std::max(0, Wp - 7);
  const int w1 = std::max(0, Wp - 3);
  for (int i = 0; i < Hp; ++i) zone_h[i] = i < h0 ? 0 : (i < h1 ? 1 : 2);
  for (int i = 0; i < Wp; ++i) zone_w[i] = i < w0 ? 0 : (i < w1 ? 1 : 2);

  std::vector<float> shifted_out(size_t(Lp) * C, 0.0f);
  const int nwy = Hp / 7;
  const int nwx = Wp / 7;
  std::vector<float> qwin(49 * hd), kwin(49 * hd), vwin(49 * hd);
  std::vector<float> scores(49 * 49), probs(49 * 49);

  for (int wy = 0; wy < nwy; ++wy) {
    for (int wx = 0; wx < nwx; ++wx) {
      int tok[49];
      int regions[49];
      for (int ty = 0; ty < 7; ++ty) {
        for (int tx = 0; tx < 7; ++tx) {
          const int li = ty * 7 + tx;
          const int py = wy * 7 + ty;
          const int px = wx * 7 + tx;
          tok[li] = py * Wp + px;
          regions[li] = zone_h[py] * 3 + zone_w[px];
        }
      }
      for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < 49; ++i) {
          const size_t base = size_t(tok[i]) * 3 * C;
          for (int d = 0; d < hd; ++d) {
            qwin[i * hd + d] = qkv[base + h * hd + d] * scale;
            kwin[i * hd + d] = qkv[base + C + h * hd + d];
            vwin[i * hd + d] = qkv[base + 2 * C + h * hd + d];
          }
        }
        for (int i = 0; i < 49; ++i) {
          for (int j = 0; j < 49; ++j) {
            float s = 0.0f;
            for (int d = 0; d < hd; ++d) s += qwin[i * hd + d] * kwin[j * hd + d];
            const int ridx = rel_index[size_t(i) * 49 + j];
            float v = s + blk.attn.rel_bias[size_t(ridx) * heads + h];
            if (shift > 0 && regions[i] != regions[j]) v += -100.0f;
            scores[size_t(i) * 49 + j] = v;
          }
        }
        softmax_rows(scores, &probs, 49);
        for (int i = 0; i < 49; ++i) {
          const size_t oi = size_t(tok[i]) * C + h * hd;
          for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < 49; ++j) acc += probs[size_t(i) * 49 + j] * vwin[j * hd + d];
            shifted_out[oi + d] = acc;
          }
        }
      }
    }
  }

  std::vector<float> attn_out(size_t(L) * C, 0.0f);
  for (int hy = 0; hy < H; ++hy) {
    const int py = (hy + shift) % Hp;
    for (int hx = 0; hx < W; ++hx) {
      const int px = (hx + shift) % Wp;
      std::memcpy(attn_out.data() + (size_t(hy) * W + hx) * C,
                  shifted_out.data() + (size_t(py) * Wp + px) * C,
                  size_t(C) * sizeof(float));
    }
  }
  std::vector<float> proj = linear_cpu(attn_out, L, blk.attn.proj);
  for (size_t i = 0; i < proj.size(); ++i) proj[i] += residual[i];
  std::vector<float> h = proj;
  layernorm_tokens(h, L, blk.n2);
  std::vector<float> f1 = linear_cpu(h, L, blk.fc1);
  std::vector<float> f2 = linear_cpu(f1, L, blk.fc2);
  for (size_t i = 0; i < f2.size(); ++i) f2[i] += proj[i];
  return f2;
}

std::vector<float> patch_merge_cpu(const std::vector<float>& x, int H, int W, int C,
                                   const StageW& st) {
  const int H2 = (H + 1) / 2;
  const int W2 = (W + 1) / 2;
  const int C4 = 4 * C;
  std::vector<float> merged(size_t(H2) * W2 * C4, 0.0f);
  auto get = [&](int y, int xx, int c) -> float {
    if (y < 0 || y >= H || xx < 0 || xx >= W) return 0.0f;
    return x[(size_t(y) * W + xx) * C + c];
  };
  for (int oy = 0; oy < H2; ++oy) {
    for (int ox = 0; ox < W2; ++ox) {
      float* dst = merged.data() + (size_t(oy) * W2 + ox) * C4;
      const int iy = oy * 2;
      const int ix = ox * 2;
      for (int c = 0; c < C; ++c) {
        dst[c] = get(iy, ix, c);
        dst[C + c] = get(iy + 1, ix, c);
        dst[2 * C + c] = get(iy, ix + 1, c);
        dst[3 * C + c] = get(iy + 1, ix + 1, c);
      }
    }
  }
  layernorm_tokens(merged, H2 * W2, st.down_norm);
  return linear_cpu(merged, H2 * W2, st.down_reduction);
}

void backbone_forward(const MatteWeights& mw, const CpuTensor& input,
                      std::vector<CpuTensor>* features) {
  // Patch embedding: conv then LayerNorm over channels at each token.
  CpuTensor pe = conv2d_cpu(input, mw.patch_proj);
  int C = pe.c;
  int H = pe.h;
  int W = pe.w;
  const int HW = H * W;
  std::vector<float> tokens(size_t(HW) * C);
  for (int p = 0; p < HW; ++p) {
    for (int c = 0; c < C; ++c) tokens[size_t(p) * C + c] = pe.v[size_t(c) * HW + p];
  }
  layernorm_tokens(tokens, HW, mw.patch_norm);

  features->resize(4);
  for (int s = 0; s < 4; ++s) {
    const StageW& st = mw.stages[s];
    for (const BlockW& blk : st.blocks) {
      tokens = run_swin_block(tokens, H, W, blk, mw.rel_index);
    }
    std::vector<float> down;
    int H2 = H, W2 = W;
    if (st.has_down) {
      down = patch_merge_cpu(tokens, H, W, C, st);
      H2 = (H + 1) / 2;
      W2 = (W + 1) / 2;
    }
    std::vector<float> normed = tokens;
    layernorm_tokens(normed, H * W, st.out_norm);
    CpuTensor out;
    out.c = C;
    out.h = H;
    out.w = W;
    out.v.resize(size_t(C) * H * W);
    for (int p = 0; p < H * W; ++p) {
      for (int c = 0; c < C; ++c) out.v[size_t(c) * H * W + p] = normed[size_t(p) * C + c];
    }
    (*features)[s] = std::move(out);
    if (st.has_down) {
      tokens = std::move(down);
      C *= 2;
      H = H2;
      W = W2;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

bool load_matte_weights(const std::string& dir, int input_size, MatteWeights* out,
                        std::string* err) {
  namespace fs = std::filesystem;
  fs::path path(dir);
  if (fs::is_directory(path)) path /= "model.safetensors";
  auto loaded = safetensors::Reader::load(path);
  if (!loaded) {
    if (err) *err = "matte: cannot open " + path.string() + ": " + loaded.error().message;
    return false;
  }
  Src s{std::move(*loaded)};
  out->input_size = input_size;
  out->total_weight_floats = 0;

  // Relative position index (shared by all blocks in Swin v1).
  {
    std::vector<int64_t> idx;
    if (!s.i64("bb.layers.0.blocks.0.attn.relative_position_index", 49ull * 49ull, &idx,
               err)) {
      return false;
    }
    out->rel_index.resize(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) {
      if (idx[i] < 0 || idx[i] >= 169) {
        if (err) *err = "matte: relative_position_index out of range";
        return false;
      }
      out->rel_index[i] = int32_t(idx[i]);
    }
  }

  if (!load_conv(s, "bb.patch_embed.proj", "", ACT_NONE, 4, 0, &out->patch_proj, err)) {
    return false;
  }
  if (out->patch_proj.cin != 3 || out->patch_proj.cout != 96 || out->patch_proj.kh != 4) {
    if (err) *err = "matte: unexpected patch_embed shape";
    return false;
  }
  if (!load_norm(s, "bb.patch_embed.norm", 96, &out->patch_norm, err)) return false;

  const int dims[4] = {96, 192, 384, 768};
  const int heads[4] = {3, 6, 12, 24};
  const int depths[4] = {2, 2, 6, 2};
  for (int si = 0; si < 4; ++si) {
    for (int k = 0; k < 4; ++k) {
      out->stage_dims[k] = dims[k];
      out->stage_heads[k] = heads[k];
      out->stage_depths[k] = depths[k];
    }
    StageW& st = out->stages[si];
    st.dim = dims[si];
    st.heads = heads[si];
    st.depth = depths[si];
    st.has_down = si < 3;
    st.blocks.resize(size_t(st.depth));
    for (int b = 0; b < st.depth; ++b) {
      const std::string p = "bb.layers." + std::to_string(si) + ".blocks." +
                            std::to_string(b);
      BlockW& blk = st.blocks[size_t(b)];
      blk.shift = (b % 2 == 1) ? 3 : 0;
      blk.attn.heads = st.heads;
      if (!load_norm(s, p + ".norm1", st.dim, &blk.n1, err)) return false;
      if (!load_norm(s, p + ".norm2", st.dim, &blk.n2, err)) return false;
      if (!load_linear(s, p + ".attn.qkv", st.dim, 3 * st.dim, ACT_NONE, &blk.attn.qkv,
                       err)) {
        return false;
      }
      if (!load_linear(s, p + ".attn.proj", st.dim, st.dim, ACT_NONE, &blk.attn.proj,
                       err)) {
        return false;
      }
      if (!s.f32(p + ".attn.relative_position_bias_table", 169ull * uint64_t(st.heads),
                 &blk.attn.rel_bias, err)) {
        return false;
      }
      if (!load_linear(s, p + ".mlp.fc1", st.dim, 4 * st.dim, ACT_GELU, &blk.fc1, err)) {
        return false;
      }
      if (!load_linear(s, p + ".mlp.fc2", 4 * st.dim, st.dim, ACT_NONE, &blk.fc2, err)) {
        return false;
      }
    }
    if (!load_norm(s, "bb.norm" + std::to_string(si), st.dim, &st.out_norm, err)) {
      return false;
    }
    if (st.has_down) {
      const std::string d = "bb.layers." + std::to_string(si) + ".downsample";
      if (!load_norm(s, d + ".norm", 4 * st.dim, &st.down_norm, err)) return false;
      if (!load_linear(s, d + ".reduction", 4 * st.dim, 2 * st.dim, ACT_NONE,
                       &st.down_reduction, err)) {
        return false;
      }
    }
  }

  if (!load_decblk(s, "squeeze_module.0", &out->squeeze, err)) return false;
  if (out->squeeze.conv_in.cin != 2880 || out->squeeze.conv_out.cout != 1536) {
    if (err) *err = "matte: unexpected squeeze_module shape";
    return false;
  }
  const char* dec_names[4] = {"decoder.decoder_block4", "decoder.decoder_block3",
                              "decoder.decoder_block2", "decoder.decoder_block1"};
  const int dec_in[4] = {1728, 960, 480, 240};
  const int dec_out[4] = {768, 384, 192, 96};
  for (int i = 0; i < 4; ++i) {
    if (!load_decblk(s, dec_names[i], &out->dec[i], err)) return false;
    if (out->dec[i].conv_in.cin != dec_in[i] || out->dec[i].conv_out.cout != dec_out[i]) {
      if (err) *err = std::string("matte: unexpected shape for ") + dec_names[i];
      return false;
    }
  }
  const char* lat_names[3] = {"decoder.lateral_block4", "decoder.lateral_block3",
                              "decoder.lateral_block2"};
  const int lat_ch[3] = {768, 384, 192};
  for (int i = 0; i < 3; ++i) {
    if (!load_conv(s, std::string(lat_names[i]) + ".conv", "", ACT_NONE, 1, 0,
                   &out->lateral[i], err)) {
      return false;
    }
    if (out->lateral[i].cin != lat_ch[i] || out->lateral[i].cout != lat_ch[i] ||
        out->lateral[i].kh != 1) {
      if (err) *err = std::string("matte: unexpected shape for ") + lat_names[i];
      return false;
    }
  }
  const int ipt_in[5] = {3072, 768, 192, 48, 3};
  const int ipt_out[5] = {192, 192, 96, 48, 24};
  for (int i = 0; i < 5; ++i) {
    const std::string base = "decoder.ipt_blk" + std::to_string(5 - i);
    if (!load_simple(s, base, ipt_in[i], ipt_out[i], &out->ipt[i], err)) return false;
  }
  for (int i = 0; i < 3; ++i) {
    const std::string n = std::to_string(4 - i);
    const std::string cbase = "decoder.gdt_convs_" + n + ".0";
    const std::string bn = "decoder.gdt_convs_" + n + ".1";
    if (!load_conv(s, cbase, bn, ACT_RELU, 1, 1, &out->gdt[i].conv, err)) return false;
    if (out->gdt[i].conv.cout != 16) {
      if (err) *err = "matte: unexpected GDT conv shape";
      return false;
    }
    const std::string abase = "decoder.gdt_convs_attn_" + n + ".0";
    if (!load_conv(s, abase, "", ACT_SIGMOID, 1, 0, &out->gdt[i].attn, err)) return false;
    if (out->gdt[i].attn.cin != 16 || out->gdt[i].attn.cout != 1) {
      if (err) *err = "matte: unexpected GDT attention shape";
      return false;
    }
  }
  if (!load_conv(s, "decoder.conv_out1.0", "", ACT_NONE, 1, 0, &out->conv_out1, err)) {
    return false;
  }
  if (out->conv_out1.cin != 120 || out->conv_out1.cout != 1) {
    if (err) *err = "matte: unexpected conv_out1 shape";
    return false;
  }

  int64_t count = 0;
  for_each_weight_vector(*out, [&](const auto& vec) { count += int64_t(vec.size()); });
  out->total_weight_floats = count;
  return true;
}

// ---------------------------------------------------------------------------
// CPU reference forward
// ---------------------------------------------------------------------------

bool matte_forward_cpu(const MatteWeights& mw, const float* input_nchw, int size,
                       std::vector<float>* out_alpha, std::string* err) {
  if (size < 64 || size % 64 != 0) {
    if (err) *err = "matte: input size must be a positive multiple of 64";
    return false;
  }
  CpuTensor input;
  input.c = 3;
  input.h = size;
  input.w = size;
  input.v.assign(input_nchw, input_nchw + size_t(3) * size * size);

  std::vector<CpuTensor> full_feat;
  backbone_forward(mw, input, &full_feat);
  CpuTensor half_in = upsample_align_cpu(input, size / 2, size / 2);
  std::vector<CpuTensor> half_feat;
  backbone_forward(mw, half_in, &half_feat);

  CpuTensor x[4];
  for (int i = 0; i < 4; ++i) {
    CpuTensor up =
        upsample_align_cpu(half_feat[size_t(i)], full_feat[size_t(i)].h, full_feat[size_t(i)].w);
    x[i] = concat_channels({&full_feat[size_t(i)], &up});
  }
  // cxt: concatenate x1,x2,x3 upsampled to x4 resolution, then x4.
  CpuTensor c1 = upsample_align_cpu(x[0], x[3].h, x[3].w);
  CpuTensor c2 = upsample_align_cpu(x[1], x[3].h, x[3].w);
  CpuTensor c3 = upsample_align_cpu(x[2], x[3].h, x[3].w);
  CpuTensor x4 = concat_channels({&c1, &c2, &c3, &x[3]});
  if (x4.c != 2880) {
    if (err) *err = "matte: cxt channel mismatch";
    return false;
  }
  x4 = decblk_cpu(x4, mw.squeeze);

  // block4
  CpuTensor p4;
  {
    CpuTensor patches = image_to_patches_cpu(input, x4.h, x4.w);
    CpuTensor ipt = simple_cpu(patches, mw.ipt[0]);
    CpuTensor cat = concat_channels({&x4, &ipt});
    CpuTensor p = decblk_cpu(cat, mw.dec[0]);
    p4 = gdt_cpu(p, mw.gdt[0]);
  }
  // block3
  CpuTensor _p4 = upsample_align_cpu(p4, x[2].h, x[2].w);
  CpuTensor lat4 = conv2d_cpu(x[2], mw.lateral[0]);
  CpuTensor _p3 = add_tensors(_p4, lat4);
  CpuTensor p3;
  {
    CpuTensor patches = image_to_patches_cpu(input, _p3.h, _p3.w);
    CpuTensor ipt = simple_cpu(patches, mw.ipt[1]);
    CpuTensor cat = concat_channels({&_p3, &ipt});
    CpuTensor p = decblk_cpu(cat, mw.dec[1]);
    p3 = gdt_cpu(p, mw.gdt[1]);
  }
  // block2
  CpuTensor up3 = upsample_align_cpu(p3, x[1].h, x[1].w);
  CpuTensor lat3 = conv2d_cpu(x[1], mw.lateral[1]);
  CpuTensor _p2 = add_tensors(up3, lat3);
  CpuTensor p2;
  {
    CpuTensor patches = image_to_patches_cpu(input, _p2.h, _p2.w);
    CpuTensor ipt = simple_cpu(patches, mw.ipt[2]);
    CpuTensor cat = concat_channels({&_p2, &ipt});
    CpuTensor p = decblk_cpu(cat, mw.dec[2]);
    p2 = gdt_cpu(p, mw.gdt[2]);
  }
  // block1
  CpuTensor up2 = upsample_align_cpu(p2, x[0].h, x[0].w);
  CpuTensor lat2 = conv2d_cpu(x[0], mw.lateral[2]);
  CpuTensor _p1 = add_tensors(up2, lat2);
  CpuTensor p1;
  {
    CpuTensor patches = image_to_patches_cpu(input, _p1.h, _p1.w);
    CpuTensor ipt = simple_cpu(patches, mw.ipt[3]);
    CpuTensor cat = concat_channels({&_p1, &ipt});
    p1 = decblk_cpu(cat, mw.dec[3]);
  }
  CpuTensor up1 = upsample_align_cpu(p1, size, size);
  CpuTensor patches1 = image_to_patches_cpu(input, size, size);
  CpuTensor ipt1 = simple_cpu(patches1, mw.ipt[4]);
  CpuTensor cat1 = concat_channels({&up1, &ipt1});
  CpuTensor logits = conv2d_cpu(cat1, mw.conv_out1);
  if (logits.c != 1 || logits.h != size || logits.w != size) {
    if (err) *err = "matte: unexpected final logits shape";
    return false;
  }
  out_alpha->resize(size_t(size) * size);
  const int HW = size * size;
  for (int p = 0; p < HW; ++p) {
    (*out_alpha)[size_t(p)] = act_value(logits.v[size_t(p)], ACT_SIGMOID);
  }
  return true;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Image preprocessing / mask postprocessing (shared by CPU and CUDA paths)
// ---------------------------------------------------------------------------

namespace {

std::vector<float> preprocess_rgb(const uint8_t* rgb, int w, int h, int S) {
  static const float mean[3] = {0.485f, 0.456f, 0.406f};
  static const float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
  std::vector<float> out(size_t(3) * S * S, 0.0f);
  const float scale_y = float(h) / float(S);
  const float scale_x = float(w) / float(S);
  for (int oy = 0; oy < S; ++oy) {
    float sy = (float(oy) + 0.5f) * scale_y - 0.5f;
    if (sy < 0.0f) sy = 0.0f;
    if (sy > float(h - 1)) sy = float(h - 1);
    const int y0 = int(std::floor(sy));
    const int y1 = std::min(y0 + 1, h - 1);
    const float fy = sy - float(y0);
    for (int ox = 0; ox < S; ++ox) {
      float sx = (float(ox) + 0.5f) * scale_x - 0.5f;
      if (sx < 0.0f) sx = 0.0f;
      if (sx > float(w - 1)) sx = float(w - 1);
      const int x0 = int(std::floor(sx));
      const int x1 = std::min(x0 + 1, w - 1);
      const float fx = sx - float(x0);
      const uint8_t* p00 = rgb + (size_t(y0) * w + x0) * 3;
      const uint8_t* p01 = rgb + (size_t(y0) * w + x1) * 3;
      const uint8_t* p10 = rgb + (size_t(y1) * w + x0) * 3;
      const uint8_t* p11 = rgb + (size_t(y1) * w + x1) * 3;
      const size_t dst = size_t(oy) * S + ox;
      for (int c = 0; c < 3; ++c) {
        const float top = float(p00[c]) + (float(p01[c]) - float(p00[c])) * fx;
        const float bot = float(p10[c]) + (float(p11[c]) - float(p10[c])) * fx;
        const float v = top + (bot - top) * fy;
        out[(size_t(c) * S + oy) * S + ox] = (v / 255.0f - mean[c]) * inv_std[c];
      }
    }
  }
  return out;
}

std::vector<float> postprocess_alpha(const std::vector<float>& mask, int S, int w, int h,
                                     float threshold) {
  std::vector<float> out(size_t(w) * h);
  const float scale_y = float(S) / float(h);
  const float scale_x = float(S) / float(w);
  const float denom = 1.0f - threshold;
  for (int oy = 0; oy < h; ++oy) {
    float sy = (float(oy) + 0.5f) * scale_y - 0.5f;
    if (sy < 0.0f) sy = 0.0f;
    if (sy > float(S - 1)) sy = float(S - 1);
    const int y0 = int(std::floor(sy));
    const int y1 = std::min(y0 + 1, S - 1);
    const float fy = sy - float(y0);
    for (int ox = 0; ox < w; ++ox) {
      float sx = (float(ox) + 0.5f) * scale_x - 0.5f;
      if (sx < 0.0f) sx = 0.0f;
      if (sx > float(S - 1)) sx = float(S - 1);
      const int x0 = int(std::floor(sx));
      const int x1 = std::min(x0 + 1, S - 1);
      const float fx = sx - float(x0);
      const float v00 = mask[size_t(y0) * S + x0];
      const float v01 = mask[size_t(y0) * S + x1];
      const float v10 = mask[size_t(y1) * S + x0];
      const float v11 = mask[size_t(y1) * S + x1];
      const float top = v00 + (v01 - v00) * fx;
      const float bot = v10 + (v11 - v10) * fx;
      float a = top + (bot - top) * fy;
      if (threshold > 0.0f) {
        a = (a - threshold) / denom;
        if (a < 0.0f) a = 0.0f;
        if (a > 1.0f) a = 1.0f;
      }
      out[size_t(oy) * w + ox] = a;
    }
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Matte API
// ---------------------------------------------------------------------------

struct Matte::Impl {
  MatteConfig config;
  detail::MatteWeights weights;
#if defined(SONICBOOM_USE_CUDA)
  mutable void* cuda_state = nullptr;
#endif

  ~Impl() {
#if defined(SONICBOOM_USE_CUDA)
    if (cuda_state) detail::matte_cuda_state_destroy(cuda_state);
#endif
  }
};

Matte::Matte(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Matte::~Matte() = default;
const MatteConfig& Matte::config() const noexcept { return impl_->config; }

int64_t Matte::weight_bytes() const noexcept {
  const auto& w = impl_->weights;
  return w.total_weight_floats * int64_t(sizeof(float)) +
         int64_t(w.rel_index.size()) * int64_t(sizeof(int32_t));
}

bool Matte::uses_cuda() const noexcept { return impl_->config.use_cuda && matte_cuda_available(); }

bool matte_cuda_available() noexcept {
#if defined(SONICBOOM_USE_CUDA)
  return detail::matte_cuda_runtime_available();
#else
  return false;
#endif
}

std::expected<std::unique_ptr<Matte>, std::string> Matte::load(
    const std::filesystem::path& dir, MatteConfig config) {
  if (config.input_size < 64 || config.input_size % 64 != 0) {
    return std::unexpected("matte: input_size must be a positive multiple of 64");
  }
  if (config.input_size > 4096) {
    return std::unexpected("matte: input_size too large");
  }
  auto impl = std::make_unique<Impl>();
  impl->config = config;
  std::string err;
  if (!detail::load_matte_weights(dir.string(), int(config.input_size), &impl->weights, &err)) {
    return std::unexpected(err);
  }
  return std::unique_ptr<Matte>(new Matte(std::move(impl)));
}

std::expected<std::vector<float>, std::string> Matte::alpha(const uint8_t* rgb, int width,
                                                            int height, float threshold,
                                                            MatteStats* stats) const {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  if (!rgb) return std::unexpected("matte: null image pointer");
  if (width <= 0 || height <= 0) return std::unexpected("matte: invalid image dimensions");
  if (!std::isfinite(threshold) || threshold < 0.0f || threshold >= 1.0f) {
    return std::unexpected("matte: threshold must be in [0, 1)");
  }
  const int S = int(impl_->config.input_size);
  std::vector<float> input = preprocess_rgb(rgb, width, height, S);
  std::vector<float> mask;
  MatteStats st{};
  st.cuda = uses_cuda();
#if defined(SONICBOOM_USE_CUDA)
  if (st.cuda) {
    if (!impl_->cuda_state) {
      std::string err;
      impl_->cuda_state = detail::matte_cuda_state_create(&impl_->weights, &err);
      if (!impl_->cuda_state) return std::unexpected(err);
    }
    std::string err;
    if (!detail::matte_cuda_forward(impl_->cuda_state, input.data(), S, &mask,
                                    &st.peak_device_bytes, &err)) {
      return std::unexpected(err);
    }
  } else
#endif
  {
    std::string err;
    if (!detail::matte_forward_cpu(impl_->weights, input.data(), S, &mask, &err)) {
      return std::unexpected(err);
    }
  }
  std::vector<float> out = postprocess_alpha(mask, S, width, height, threshold);
  st.seconds = std::chrono::duration<double>(clock::now() - t0).count();
  if (stats) *stats = st;
  return out;
}

}  // namespace sonicboom::matte
