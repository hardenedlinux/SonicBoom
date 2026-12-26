// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan compute shader parity and determinism tests. Each shader is compared
// against SonicBoom's CPU reference implementation, then dispatched twice and
// required to produce bit-identical output.

#include "vk_buffer.h"
#include "vk_context.h"

#include <sonicboom/nn/activation.h>
#include <sonicboom/nn/attention.h>
#include <sonicboom/nn/gdn.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/norm.h>
#include <sonicboom/nn/rope.h>
#include <sonicboom/quant/dequant.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace vk = sonicboom::vulkan;
namespace nn = sonicboom::nn;
namespace quant = sonicboom::quant;

namespace {

int g_failures = 0;
int g_checks = 0;
struct OpStat {
  std::string name;
  double max_abs = 0.0;
  double max_rel = 0.0;
  int checks = 0;
  int failures = 0;
};
std::vector<OpStat> g_stats;

OpStat& stat(const std::string& name) {
  for (auto& s : g_stats)
    if (s.name == name) return s;
  g_stats.push_back(OpStat{name});
  return g_stats.back();
}

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "[vulkan-test] FAIL: " << what << "\n";
  }
}

double max_ref_abs(const std::vector<float>& v) {
  double m = 0.0;
  for (float x : v) m = std::max(m, std::fabs(double(x)));
  return m;
}

void compare_f32(const std::string& op, const std::string& label,
                 const std::vector<float>& got, const std::vector<float>& ref,
                 double abs_tol, double rel_tol) {
  OpStat& st = stat(op);
  ++st.checks;
  bool ok = got.size() == ref.size();
  double ma = 0.0, mr = 0.0;
  const double scale = std::max(1.0, max_ref_abs(ref));
  if (ok) {
    for (size_t i = 0; i < ref.size(); ++i) {
      if (!std::isfinite(got[i])) {
        ok = false;
        ma = std::numeric_limits<double>::infinity();
        break;
      }
      const double d = std::fabs(double(got[i]) - double(ref[i]));
      ma = std::max(ma, d);
      mr = std::max(mr, d / std::max(1e-30, std::fabs(double(ref[i]))));
    }
    const double allowed = abs_tol + rel_tol * scale;
    if (ma > allowed) ok = false;
  }
  st.max_abs = std::max(st.max_abs, ma);
  st.max_rel = std::max(st.max_rel, mr);
  if (!ok) ++st.failures;
  char buf[256];
  std::snprintf(buf, sizeof(buf), "max_abs=%.9g allowed=%.9g got=%zu ref=%zu",
                ma, abs_tol + rel_tol * scale, got.size(), ref.size());
  check(ok, op + " " + label + " " + buf);
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  return a.empty() || std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

vk::VkContext& ctx() { return vk::VkContext::get(); }

template <typename T>
bool upload(vk::VkDeviceBuffer& b, const std::vector<T>& v) {
  return b.create(v.size() * sizeof(T)) &&
         b.upload(v.data(), v.size() * sizeof(T));
}
template <typename T>
bool download(const vk::VkDeviceBuffer& b, std::vector<T>& v) {
  v.resize(b.size() / sizeof(T));
  return b.download(v.data(), v.size() * sizeof(T));
}

uint16_t f16_bits(float x) {
  _Float16 h = _Float16(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, 2);
  return u;
}
void set_f16(std::vector<uint8_t>& b, size_t off, float x) {
  uint16_t u = f16_bits(x);
  b[off] = uint8_t(u & 0xFF);
  b[off + 1] = uint8_t(u >> 8);
}
void put_f16(std::vector<uint8_t>& b, size_t off, float x) {
  uint16_t u = f16_bits(x);
  b.push_back(uint8_t(u & 0xFF));
  b.push_back(uint8_t(u >> 8));
}
uint16_t bf16_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  uint32_t round = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + round) >> 16);
}

std::vector<uint8_t> gen_quant_bytes(const std::string& fmt, size_t rows,
                                     size_t cols, std::mt19937& rng) {
  std::vector<uint8_t> b;
  if (fmt == "q4_k") {
    const size_t bs = 144, nblk = rows * cols / 256;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) {
      set_f16(b, i * bs + 0, 0.001f);
      set_f16(b, i * bs + 2, 0.0005f);
    }
  } else if (fmt == "q5_k") {
    const size_t bs = 176, nblk = rows * cols / 256;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) {
      set_f16(b, i * bs + 0, 0.001f);
      set_f16(b, i * bs + 2, 0.0005f);
    }
  } else if (fmt == "q6_k") {
    const size_t bs = 210, nblk = rows * cols / 256;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) set_f16(b, i * bs + 208, 0.001f);
  } else if (fmt == "q8_0") {
    const size_t bs = 34, nblk = rows * cols / 32;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) set_f16(b, i * bs, 0.01f);
  } else if (fmt == "q4_0") {
    const size_t bs = 18, nblk = rows * cols / 32;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) set_f16(b, i * bs, 0.01f);
  } else if (fmt == "q5_0") {
    const size_t bs = 22, nblk = rows * cols / 32;
    b.resize(nblk * bs);
    for (auto& x : b) x = uint8_t(rng());
    for (size_t i = 0; i < nblk; ++i) set_f16(b, i * bs, 0.001f);
  } else if (fmt == "f16") {
    b.reserve(rows * cols * 2);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (size_t i = 0; i < rows * cols; ++i) put_f16(b, 0, dist(rng));
  } else if (fmt == "bf16") {
    b.reserve(rows * cols * 2);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (size_t i = 0; i < rows * cols; ++i) {
      uint16_t u = bf16_bits(dist(rng));
      b.push_back(uint8_t(u & 0xFF));
      b.push_back(uint8_t(u >> 8));
    }
  } else if (fmt == "f32") {
    b.reserve(rows * cols * 4);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (size_t i = 0; i < rows * cols; ++i) {
      float x = dist(rng);
      uint8_t u[4];
      std::memcpy(u, &x, 4);
      b.insert(b.end(), u, u + 4);
    }
  }
  return b;
}

std::vector<float> ref_dequant(const std::string& fmt,
                               const std::vector<uint8_t>& b, size_t elems) {
  std::vector<float> out(elems);
  auto span = std::span<const std::byte>(
      reinterpret_cast<const std::byte*>(b.data()), b.size());
  if (fmt == "q4_k") quant::dequantize_q4_K(span, elems / 256, out.data());
  else if (fmt == "q5_k") quant::dequantize_q5_K(span, elems / 256, out.data());
  else if (fmt == "q6_k") quant::dequantize_q6_K(span, elems / 256, out.data());
  else if (fmt == "q8_0") quant::dequantize_q8_0(span, elems / 32, out.data());
  else if (fmt == "q4_0") quant::dequantize_q4_0(span, elems / 32, out.data());
  else if (fmt == "q5_0") quant::dequantize_q5_0(span, elems / 32, out.data());
  else if (fmt == "f16") {
    for (size_t i = 0; i < elems; ++i) {
      _Float16 h;
      std::memcpy(&h, b.data() + i * 2, 2);
      out[i] = float(h);
    }
  } else if (fmt == "bf16") {
    for (size_t i = 0; i < elems; ++i) {
      uint16_t u = uint16_t(b[i * 2]) | (uint16_t(b[i * 2 + 1]) << 8);
      uint32_t bits = uint32_t(u) << 16;
      float x;
      std::memcpy(&x, &bits, 4);
      out[i] = x;
    }
  } else if (fmt == "f32") {
    std::memcpy(out.data(), b.data(), elems * 4);
  }
  return out;
}

struct GemvPC {
  uint32_t n_out, n_in, M, pad[5];
};
constexpr uint32_t format_code(const std::string& f) {
  if (f == "f32") return 0;
  if (f == "f16") return 1;
  if (f == "bf16") return 2;
  if (f == "q8_0") return 3;
  if (f == "q4_0") return 4;
  if (f == "q5_0") return 5;
  if (f == "q4_k") return 6;
  if (f == "q5_k") return 7;
  return 8;
}

void test_gemv(const std::string& fmt, uint32_t M, uint32_t wg,
               uint32_t n_in = 256) {
  const uint32_t n_out = 8;
  std::mt19937 rng(1234 + M + format_code(fmt) * 17);
  auto wbytes = gen_quant_bytes(fmt, n_out, n_in, rng);
  auto wref = ref_dequant(fmt, wbytes, size_t(n_out) * n_in);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(size_t(M) * n_in), ref(size_t(M) * n_out);
  for (float& v : x) v = dist(rng);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t o = 0; o < n_out; ++o) {
      double acc = 0.0;
      for (uint32_t k = 0; k < n_in; ++k)
        acc += double(wref[size_t(o) * n_in + k]) * double(x[size_t(m) * n_in + k]);
      ref[size_t(m) * n_out + o] = float(acc);
    }
  }
  vk::VkDeviceBuffer W, X, O;
  check(upload(W, wbytes), "gemv " + fmt + " upload W");
  check(upload(X, x), "gemv " + fmt + " upload X");
  std::vector<float> out(size_t(M) * n_out, 0.0f);
  check(upload(O, out), "gemv " + fmt + " upload O");
  GemvPC pc{n_out, n_in, M, {0, 0, 0, 0, 0}};
  auto run = [&]() {
    auto batch = ctx().begin_batch();
    const char* shader = nullptr;
    std::string name = (M == 1 ? "gemv_" : "gemv_tile_") + fmt;
    shader = name.c_str();
    const uint32_t gx = M == 1 ? (n_out + 3) / 4 : n_out;
    const uint32_t gy = M == 1 ? 1 : (M + 3) / 4;
    batch->dispatch(shader, {&W, &W, &X, &O, &W}, &pc, sizeof(pc), gx, gy,
                                1, wg);
    return batch->submit();
  };
  check(run(), "gemv " + fmt + " M=" + std::to_string(M) + " submit");
  check(download(O, out), "gemv " + fmt + " download");
  std::vector<float> run1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), "gemv " + fmt + " re-upload O");
  check(run(), "gemv " + fmt + " second submit");
  check(download(O, out), "gemv " + fmt + " second download");
  compare_f32("gemv_" + fmt, "M=" + std::to_string(M) + " wg=" +
                                 std::to_string(wg), run1, ref, 2e-4, 2e-4);
  check(bits_equal(run1, out), "gemv " + fmt + " determinism");
}

void test_copy() {
  std::vector<float> src(128), ref(128, 0.0f);
  for (size_t i = 0; i < src.size(); ++i) src[i] = float(i) * 0.25f;
  vk::VkDeviceBuffer S, D;
  check(upload(S, src), "copy upload S");
  std::vector<float> init(128, 0.0f);
  check(upload(D, init), "copy upload D");
  struct { uint32_t n, soff, doff, pad; } pc{100, 7, 11, 0};
  for (uint32_t i = 0; i < pc.n; ++i) ref[pc.doff + i] = src[pc.soff + i];
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("copy_slice", {&S, &D}, &pc, sizeof(pc), (pc.n + 63) / 64);
    return b->submit();
  };
  check(run(), "copy submit");
  std::vector<float> out(128);
  check(download(D, out), "copy download");
  auto r1 = out;
  check(run(), "copy submit 2");
  check(download(D, out), "copy download 2");
  compare_f32("copy_slice", "n=100", r1, ref, 0.0, 0.0);
  check(bits_equal(r1, out), "copy determinism");
}

struct RmsPC {
  uint32_t n_rows, dim, weight_offset, has_weight;
  float eps;
  uint32_t pad[3];
};

void test_rmsnorm() {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  for (int variant = 0; variant < 3; ++variant) {
    const uint32_t rows = 5, dim = 48, offset = variant == 1 ? 7 : 0;
    const bool has_w = variant != 2;
    std::vector<float> x(rows * dim), w(64), ref(rows * dim);
    for (float& v : x) v = dist(rng);
    for (float& v : w) v = dist(rng);
    for (uint32_t r = 0; r < rows; ++r) {
      std::span<const float> ww = has_w
          ? std::span<const float>(w.data() + offset, dim)
          : std::span<const float>{};
      check(nn::rms_norm(std::span<const float>(x.data() + r * dim, dim),
                         ww, 1e-5f,
                         std::span<float>(ref.data() + r * dim, dim)),
            "rmsnorm cpu ref");
    }
    vk::VkDeviceBuffer X, W, O;
    check(upload(X, x), "rmsnorm upload X");
    check(upload(W, w), "rmsnorm upload W");
    std::vector<float> out(rows * dim);
    check(upload(O, out), "rmsnorm upload O");
    RmsPC pc{rows, dim, offset, has_w ? 1u : 0u, 1e-5f, {0, 0, 0}};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("rmsnorm", {&X, &W, &O}, &pc, sizeof(pc), rows, 1, 1, 64);
      return b->submit();
    };
    check(run(), "rmsnorm submit");
    check(download(O, out), "rmsnorm download");
    auto r1 = out;
    check(run(), "rmsnorm submit 2");
    check(download(O, out), "rmsnorm download 2");
    compare_f32("rmsnorm", "variant=" + std::to_string(variant), r1, ref,
                1e-5, 1e-5);
    check(bits_equal(r1, out), "rmsnorm determinism");
  }
}

struct RopePC {
  uint32_t n_tokens, n_heads, head_dim, rotary_dim;
  float base, freq_scale, mscale;
  uint32_t flags, freqs_offset, pad[3];
};

void test_rope() {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  // variant 0: NeoX full, 1: NeoX partial + freq factors + mscale, 2: interleaved
  for (int variant = 0; variant < 3; ++variant) {
    const uint32_t n_tokens = 3, n_heads = 2, hd = 64;
    const uint32_t rot = variant == 1 ? 32 : 64;
    std::vector<float> x(n_tokens * n_heads * hd), ref;
    for (float& v : x) v = dist(rng);
    std::vector<uint32_t> pos = {0, 1, 5};
    std::vector<float> freqs(rot / 2);
    for (float& v : freqs) v = 0.5f + float(rng() % 100) / 50.0f;
    const float base = variant == 1 ? 1000000.0f : 10000.0f;
    const float fscale = variant == 1 ? 0.5f : 1.0f;
    const float mscale = variant == 1 ? 1.2f : 1.0f;
    ref = x;
    if (variant == 2) {
      // Interleaved (GPT-J): pairs (2i, 2i+1).
      for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < n_heads; ++h) {
          float* row = ref.data() + (t * n_heads + h) * hd;
          for (uint32_t i = 0; i < rot / 2; ++i) {
            float theta = fscale * float(pos[t]) *
                          std::exp(-2.0f * float(i) / float(rot) *
                                   std::log(base));
            float c = std::cos(theta) * mscale;
            float s = std::sin(theta) * mscale;
            float x0 = row[2 * i], x1 = row[2 * i + 1];
            row[2 * i] = x0 * c - x1 * s;
            row[2 * i + 1] = x0 * s + x1 * c;
          }
        }
      }
    } else {
      for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t h = 0; h < n_heads; ++h) {
          auto row = std::span<float>(ref.data() + (t * n_heads + h) * hd, hd);
          auto ff = variant == 1
              ? std::span<const float>(freqs)
              : std::span<const float>{};
          check(nn::rope_neox_heads(row, hd, pos[t], base, fscale, ff, rot,
                                    mscale),
                "rope cpu ref");
        }
      }
    }
    vk::VkDeviceBuffer X, F, P, O;
    check(upload(X, x), "rope upload X");
    check(upload(F, freqs), "rope upload F");
    check(upload(P, pos), "rope upload P");
    std::vector<float> out(x.size());
    check(upload(O, out), "rope upload O");
    RopePC pc{n_tokens, n_heads, hd, rot, base, fscale, mscale,
              variant == 1 ? 1u : (variant == 2 ? 2u : 0u), 0, {0, 0, 0}};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("rope", {&X, &O, &F, &P}, &pc, sizeof(pc), n_tokens, n_heads,
                  1, 64);
      return b->submit();
    };
    check(run(), "rope submit");
    check(download(O, out), "rope download");
    auto r1 = out;
    check(run(), "rope submit 2");
    check(download(O, out), "rope download 2");
    compare_f32("rope", "variant=" + std::to_string(variant), r1, ref, 2e-5,
                2e-5);
    check(bits_equal(r1, out), "rope determinism");
  }
}

void test_gated_ops() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  const size_t n = 257;
  std::vector<float> g(n), u(n), ref_silu(n), ref_gelu(n), tmp(n);
  for (size_t i = 0; i < n; ++i) {
    g[i] = dist(rng);
    u[i] = dist(rng);
  }
  check(nn::silu(g, tmp), "silu cpu ref");
  for (size_t i = 0; i < n; ++i) ref_silu[i] = tmp[i] * u[i];
  check(nn::gelu_fp16(g, tmp), "gelu cpu ref");
  for (size_t i = 0; i < n; ++i) ref_gelu[i] = tmp[i] * u[i];
  vk::VkDeviceBuffer G, U, O;
  check(upload(G, g), "gate upload");
  check(upload(U, u), "up upload");
  std::vector<float> out(n);
  check(upload(O, out), "gated upload O");
  struct { uint32_t n, pad[3]; } pc{uint32_t(n), {0, 0, 0}};
  auto run = [&](const char* shader) {
    auto b = ctx().begin_batch();
    b->dispatch(shader, {&G, &U, &O}, &pc, sizeof(pc), (uint32_t(n) + 63) / 64,
                1, 1, 64);
    return b->submit();
  };
  check(run("silu_mul"), "silu_mul submit");
  check(download(O, out), "silu_mul download");
  auto r1 = out;
  check(run("silu_mul"), "silu_mul submit 2");
  check(download(O, out), "silu_mul download 2");
  compare_f32("silu_mul", "n=257", r1, ref_silu, 1e-5, 1e-5);
  check(bits_equal(r1, out), "silu_mul determinism");
  check(run("gelu_mul"), "gelu_mul submit");
  check(download(O, out), "gelu_mul download");
  r1 = out;
  check(run("gelu_mul"), "gelu_mul submit 2");
  check(download(O, out), "gelu_mul download 2");
  compare_f32("gelu_mul", "n=257", r1, ref_gelu, 1e-5, 1e-5);
  check(bits_equal(r1, out), "gelu_mul determinism");
}

void test_softcap() {
  std::mt19937 rng(91);
  std::uniform_real_distribution<float> dist(-80.0f, 80.0f);
  for (float cap : {30.0f, 50.0f}) {
    const size_t n = 777;
    std::vector<float> x(n), ref(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = dist(rng);
      ref[i] = cap * std::tanh(x[i] / cap);
    }
    vk::VkDeviceBuffer X;
    check(upload(X, x), "softcap upload X");
    struct { uint32_t n; float cap; uint32_t pad0, pad1; } pc{
        uint32_t(n), cap, 0, 0};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("softcap", {&X}, &pc, sizeof(pc), (uint32_t(n) + 255) / 256,
                  1, 1, 256);
      return b->submit();
    };
    check(run(), "softcap submit");
    std::vector<float> out(n);
    check(download(X, out), "softcap download");
    auto r1 = out;
    check(upload(X, x), "softcap reupload X");
    check(run(), "softcap submit 2");
    check(download(X, out), "softcap download 2");
    compare_f32("softcap", "cap=" + std::to_string(cap), r1, ref, 1e-5, 1e-5);
    check(bits_equal(r1, out), "softcap determinism");
  }
}

void test_elementwise() {
  std::mt19937 rng(321);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const size_t n = 300;
  std::vector<float> a(n), b(n), ref(n);
  for (size_t i = 0; i < n; ++i) {
    a[i] = dist(rng);
    b[i] = dist(rng);
  }
  vk::VkDeviceBuffer A, B, O;
  check(upload(A, a), "elementwise upload A");
  check(upload(B, b), "elementwise upload B");
  std::vector<float> out(n);
  check(upload(O, out), "elementwise upload O");

  // add_residual
  for (size_t i = 0; i < n; ++i) ref[i] = a[i] + b[i];
  struct { uint32_t n, pad[3]; } pc{uint32_t(n), {0, 0, 0}};
  auto run_ab = [&](const char* shader) {
    auto bt = ctx().begin_batch();
    bt->dispatch(shader, {&A, &B, &O}, &pc, sizeof(pc),
                 (uint32_t(n) + 63) / 64, 1, 1, 64);
    return bt->submit();
  };
  check(run_ab("add_residual"), "add_residual submit");
  check(download(O, out), "add_residual download");
  compare_f32("add_residual", "n=300", out, ref, 0.0, 0.0);

  // add_bias: bias length 37
  const uint32_t dim = 37;
  struct { uint32_t n, dim, pad[2]; } pcb{uint32_t(n), dim, {0, 0}};
  for (size_t i = 0; i < n; ++i) ref[i] = a[i] + b[i % dim];
  auto run_bias = [&]() {
    auto bt = ctx().begin_batch();
    bt->dispatch("add_bias", {&A, &B, &O}, &pcb, sizeof(pcb),
                 (uint32_t(n) + 63) / 64, 1, 1, 64);
    return bt->submit();
  };
  check(run_bias(), "add_bias submit");
  check(download(O, out), "add_bias download");
  compare_f32("add_bias", "n=300 dim=37", out, ref, 0.0, 0.0);

  // scale_mul
  struct { uint32_t n; float scale; uint32_t pad[2]; } pcs{uint32_t(n), 0.375f,
                                                           {0, 0}};
  for (size_t i = 0; i < n; ++i) ref[i] = a[i] * pcs.scale;
  auto run_scale = [&]() {
    auto bt = ctx().begin_batch();
    bt->dispatch("scale_mul", {&A, &O}, &pcs, sizeof(pcs),
                 (uint32_t(n) + 63) / 64, 1, 1, 64);
    return bt->submit();
  };
  check(run_scale(), "scale_mul submit");
  check(download(O, out), "scale_mul download");
  compare_f32("scale_mul", "n=300", out, ref, 0.0, 0.0);
}

struct EmbedPC {
  uint32_t n_tokens, dim, format, pad0;
  float scale;
  uint32_t pad[3];
};

void test_embed(const std::string& fmt) {
  const uint32_t vocab = 5, dim = 256, n_tokens = 5;
  std::mt19937 rng(55 + format_code(fmt));
  auto wbytes = gen_quant_bytes(fmt, vocab, dim, rng);
  auto wref = ref_dequant(fmt, wbytes, size_t(vocab) * dim);
  std::vector<uint32_t> ids = {3, 0, 4, 1, 3};
  std::vector<float> ref(size_t(n_tokens) * dim);
  const float scale = 0.75f;
  for (uint32_t t = 0; t < n_tokens; ++t)
    for (uint32_t d = 0; d < dim; ++d)
      ref[size_t(t) * dim + d] = wref[size_t(ids[t]) * dim + d] * scale;
  vk::VkDeviceBuffer W, I, O;
  check(upload(W, wbytes), "embed upload W " + fmt);
  check(upload(I, ids), "embed upload ids " + fmt);
  std::vector<float> out(ref.size());
  check(upload(O, out), "embed upload O " + fmt);
  EmbedPC pc{n_tokens, dim, format_code(fmt), 0, scale, {0, 0, 0}};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("embed_lookup", {&W, &I, &O}, &pc, sizeof(pc),
                (n_tokens * dim + 63) / 64, 1, 1, 64);
    return b->submit();
  };
  check(run(), "embed submit " + fmt);
  check(download(O, out), "embed download " + fmt);
  auto r1 = out;
  check(run(), "embed submit 2 " + fmt);
  check(download(O, out), "embed download 2 " + fmt);
  compare_f32("embed_" + fmt, "vocab=5 dim=256", r1, ref, 1e-5, 1e-5);
  check(bits_equal(r1, out), "embed determinism " + fmt);
}

void test_kv_update() {
  std::mt19937 rng(8);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const uint32_t n_new = 3, n_heads = 2, hd = 16, slots = 5, start = 3;
  const size_t kvn = size_t(n_new) * n_heads * hd;
  std::vector<float> k(kvn), v(kvn), kc(size_t(slots) * kvn / n_new, -9.0f),
      vc(kc.size(), -8.0f);
  for (float& x : k) x = dist(rng);
  for (float& x : v) x = dist(rng);
  vk::VkDeviceBuffer K, V, KC, VC;
  check(upload(K, k), "kv upload K");
  check(upload(V, v), "kv upload V");
  check(upload(KC, kc), "kv upload KC");
  check(upload(VC, vc), "kv upload VC");
  struct { uint32_t n_new, n_heads, head_dim, cache_slots, start_pos, flags,
                     pad[2]; } pc{n_new, n_heads, hd, slots, start, 3u, {0, 0}};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("kv_update", {&K, &V, &KC, &VC}, &pc, sizeof(pc),
                (uint32_t(kvn) + 63) / 64, 1, 1, 64);
    return b->submit();
  };
  check(run(), "kv_update submit");
  std::vector<float> got_k, got_v;
  check(download(KC, got_k), "kv download KC");
  check(download(VC, got_v), "kv download VC");
  auto k1 = got_k, v1 = got_v;
  check(run(), "kv_update submit 2");
  check(download(KC, got_k), "kv download KC 2");
  check(download(VC, got_v), "kv download VC 2");
  auto ref_k = kc, ref_v = vc;
  auto f16r = [](float x) { return float(_Float16(x)); };
  for (uint32_t tok = 0; tok < n_new; ++tok) {
    uint32_t slot = (start + tok) % slots;
    for (uint32_t h = 0; h < n_heads; ++h)
      for (uint32_t d = 0; d < hd; ++d) {
        size_t src = (size_t(tok) * n_heads + h) * hd + d;
        size_t dst = (size_t(slot) * n_heads + h) * hd + d;
        ref_k[dst] = f16r(k[src]);
        ref_v[dst] = f16r(v[src]);
      }
  }
  compare_f32("kv_update", "round_kv", got_k, ref_k, 0.0, 0.0);
  compare_f32("kv_update_v", "round_kv", got_v, ref_v, 0.0, 0.0);
  check(bits_equal(k1, got_k) && bits_equal(v1, got_v), "kv determinism");
}

struct AttnPC {
  uint32_t n_heads_q, n_heads_kv, head_dim, pos;
  uint32_t n_slots, sliding_window, pad0, pad1;
  float scale, softcap;
  uint32_t pad2, pad3;
};
struct AttnPrePC {
  uint32_t n_heads_q, n_heads_kv, head_dim, start_pos;
  uint32_t n_slots, sliding_window, n_tokens, pad1;
  float scale, softcap;
  uint32_t pad2, pad3;
};

void test_attention() {
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t n_q = 4, n_kv = 2, hd = 32, slots = 12, pos = 7;
  std::vector<float> q(size_t(n_q) * hd, 0.0f);
  std::vector<float> kc(size_t(slots) * n_kv * hd, 0.0f);
  std::vector<float> vc(kc.size(), 0.0f);
  for (float& x : q) x = dist(rng);
  for (float& x : kc) x = dist(rng);
  for (float& x : vc) x = dist(rng);
  vk::VkDeviceBuffer Q, K, V, O;
  check(upload(Q, q), "attn upload Q");
  check(upload(K, kc), "attn upload K");
  check(upload(V, vc), "attn upload V");
  std::vector<float> out(q.size());
  check(upload(O, out), "attn upload O");

  for (uint32_t sliding : {0u, 4u}) {
    for (float scale : {0.125f, 0.25f}) {
      std::vector<float> ref(q.size());
      check(nn::decode_attention(q, kc, vc, pos, slots, n_q, n_kv, hd, sliding,
                                 scale, ref),
            "attn cpu ref");
      AttnPC pc{n_q, n_kv, hd, pos, slots, sliding, 0, 0, scale, 0.0f, 0, 0};
      auto run = [&]() {
        auto b = ctx().begin_batch();
        b->dispatch("attention_decode",
                    {&Q, &K, &V, &O, &Q, &K, &V}, &pc, sizeof(pc), n_q,
                    1, 1, 64);
        return b->submit();
      };
      check(run(), "attention_decode submit");
      check(download(O, out), "attention_decode download");
      auto r1 = out;
      check(run(), "attention_decode submit 2");
      check(download(O, out), "attention_decode download 2");
      compare_f32("attention_decode",
                  "sliding=" + std::to_string(sliding) + " scale=" +
                      std::to_string(scale),
                  r1, ref, 2e-5, 2e-5);
      check(bits_equal(r1, out), "attention_decode determinism");
    }
  }

  // Softcap decode reference (scaled dot-product softmax with tanh cap).
  {
    const float softcap = 2.0f;
    std::vector<float> ref(q.size(), 0.0f);
    const uint32_t group = n_q / n_kv;
    const uint32_t lower = 0;
    for (uint32_t h = 0; h < n_q; ++h) {
      std::vector<float> sc;
      for (uint32_t j = lower; j <= pos; ++j) {
        uint32_t slot = j % slots;
        uint32_t kv_h = h / group;
        float dot = 0.0f;
        for (uint32_t d = 0; d < hd; ++d)
          dot += q[h * hd + d] *
                 kc[(size_t(slot) * n_kv + kv_h) * hd + d];
        float s = dot * 0.125f;
        s = softcap * std::tanh(s / softcap);
        sc.push_back(s);
      }
      float mx = *std::max_element(sc.begin(), sc.end());
      float sum = 0.0f;
      for (float& s : sc) {
        s = std::exp(s - mx);
        sum += s;
      }
      for (uint32_t j = lower; j <= pos; ++j) {
        uint32_t slot = j % slots;
        uint32_t kv_h = h / group;
        float p = sc[j - lower] / sum;
        for (uint32_t d = 0; d < hd; ++d)
          ref[h * hd + d] +=
              p * vc[(size_t(slot) * n_kv + kv_h) * hd + d];
      }
    }
    AttnPC pc{n_q, n_kv, hd, pos, slots, 0, 0, 0, 0.125f, softcap, 0, 0};
    auto b = ctx().begin_batch();
    b->dispatch("attention_decode",
                {&Q, &K, &V, &O, &Q, &K, &V}, &pc, sizeof(pc), n_q, 1,
                1, 64);
    check(b->submit(), "attention_decode softcap submit");
    check(download(O, out), "attention_decode softcap download");
    compare_f32("attention_decode_softcap", "softcap=2", out, ref, 2e-5, 2e-5);
  }

  // Prefill (M queries, prior cache at start_pos=2, fill slots 2..6).
  {
    const uint32_t M = 5, start_pos = 2, n_slots = 12;
    std::vector<float> qp(size_t(M) * n_q * hd);
    for (float& x : qp) x = dist(rng);
    std::vector<float> kcp(size_t(n_slots) * n_kv * hd, 0.0f);
    std::vector<float> vcp(kcp.size(), 0.0f);
    for (float& x : kcp) x = dist(rng);
    for (float& x : vcp) x = dist(rng);
    vk::VkDeviceBuffer Qp, Kp, Vp, Op;
    check(upload(Qp, qp), "attn_prefill upload Q");
    check(upload(Kp, kcp), "attn_prefill upload K");
    check(upload(Vp, vcp), "attn_prefill upload V");
    std::vector<float> outp(qp.size());
    check(upload(Op, outp), "attn_prefill upload O");
    for (uint32_t sliding : {0u, 4u}) {
      std::vector<float> ref(qp.size());
      for (uint32_t i = 0; i < M; ++i) {
        auto qi = std::span<const float>(qp.data() + i * n_q * hd,
                                         size_t(n_q) * hd);
        auto oi = std::span<float>(ref.data() + i * n_q * hd,
                                   size_t(n_q) * hd);
        check(nn::decode_attention(qi, kcp, vcp, start_pos + i, n_slots, n_q,
                                   n_kv, hd, sliding, 0.125f, oi),
              "attn_prefill cpu ref");
      }
      AttnPrePC pc{n_q, n_kv, hd, start_pos, n_slots, sliding, M, 0, 0.125f,
                   0.0f, 0, 0};
      auto run = [&]() {
        auto b = ctx().begin_batch();
        b->dispatch("attention_prefill", {&Qp, &Kp, &Vp, &Op}, &pc, sizeof(pc),
                    n_q, M, 1, 64);
        return b->submit();
      };
      check(run(), "attention_prefill submit");
      check(download(Op, outp), "attention_prefill download");
      auto r1 = outp;
      check(run(), "attention_prefill submit 2");
      check(download(Op, outp), "attention_prefill download 2");
      compare_f32("attention_prefill", "M=5 sliding=" + std::to_string(sliding),
                  r1, ref, 2e-5, 2e-5);
      check(bits_equal(r1, outp), "attention_prefill determinism");
    }
  }
}

void test_argmax() {
  const uint32_t n = 513;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
  std::vector<float> x(n);
  for (float& v : x) v = dist(rng);
  // Force an exact tie; the smaller index must win.
  x[17] = 2.5f;
  x[401] = 2.5f;
  x[102] = 2.5f;
  uint32_t best = 0;
  for (uint32_t i = 1; i < n; ++i)
    if (x[i] > x[best]) best = i;
  vk::VkDeviceBuffer X, O;
  check(upload(X, x), "argmax upload X");
  std::vector<uint32_t> out(2, 0xDEADBEEFu);
  check(upload(O, out), "argmax upload O");
  struct { uint32_t n, pad[3]; } pc{n, {0, 0, 0}};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("argmax", {&X, &O}, &pc, sizeof(pc), 1, 1, 1, 64);
    return b->submit();
  };
  check(run(), "argmax submit");
  check(download(O, out), "argmax download");
  auto r1 = out;
  check(run(), "argmax submit 2");
  check(download(O, out), "argmax download 2");
  OpStat& st = stat("argmax");
  ++st.checks;
  const bool ok = out[0] == best;
  if (!ok) ++st.failures;
  check(ok, "argmax expected=" + std::to_string(best) + " got=" +
                std::to_string(out[0]));
  check(out == r1, "argmax determinism");
}

// --- Gated DeltaNet shaders ------------------------------------------------

struct GdnConvPC {
  uint32_t n_rows, channels, kernel, pad0;
};
struct GdnL2PC {
  uint32_t n_rows, heads_k, heads_v, dim;
  float eps;
  uint32_t pad0, pad1, pad2;
};
struct GdnScanPC {
  uint32_t n_rows, heads_k, heads_v, dim;
  uint32_t pad0, pad1, pad2, pad3;
};
struct GdnNormGatePC {
  uint32_t n_rows, n_heads, dim, pad0;
  float eps;
  uint32_t pad1, pad2, pad3;
};

void cpu_gdn_conv(uint32_t n_rows, uint32_t channels, uint32_t kernel,
                  std::vector<float> hist, const std::vector<float>& qkv,
                  const std::vector<float>& conv, std::vector<float>& out,
                  std::vector<float>& hist_out) {
  out.assign(size_t(n_rows) * channels, 0.0f);
  for (uint32_t t = 0; t < n_rows; ++t) {
    for (uint32_t c = 0; c < channels; ++c) {
      float sum = 0.0f;
      for (uint32_t i = 0; i < kernel; ++i) {
        const float x = (i + 1u < kernel)
                            ? hist[size_t(i) * channels + c]
                            : qkv[size_t(t) * channels + c];
        sum += x * conv[size_t(c) * kernel + i];
      }
      out[size_t(t) * channels + c] = sum / (1.0f + std::exp(-sum));
    }
    if (kernel > 1u) {
      for (uint32_t j = 0; j + 2u < kernel; ++j)
        for (uint32_t c = 0; c < channels; ++c)
          hist[size_t(j) * channels + c] =
              hist[size_t(j + 1u) * channels + c];
      for (uint32_t c = 0; c < channels; ++c)
        hist[size_t(kernel - 2u) * channels + c] =
            qkv[size_t(t) * channels + c];
    }
  }
  hist_out = std::move(hist);
}

void cpu_gdn_l2_norm(uint32_t n_rows, uint32_t hk, uint32_t hv, uint32_t S,
                     float eps, const std::vector<float>& x,
                     std::vector<float>& out) {
  const uint32_t segs = 2u * hk + hv;
  const uint32_t C = segs * S;
  const float inv_sqrt_S = 1.0f / std::sqrt(float(S));
  out.assign(x.size(), 0.0f);
  for (uint32_t r = 0; r < n_rows; ++r) {
    for (uint32_t gh = 0; gh < segs; ++gh) {
      const size_t off = size_t(r) * C + size_t(gh) * S;
      if (gh < 2u * hk) {
        double sumsq = 0.0;
        for (uint32_t i = 0; i < S; ++i) {
          const double v = double(x[off + i]);
          sumsq += v * v;
        }
        const double mean = sumsq / double(S);
        const float inv = static_cast<float>(
            1.0 / std::sqrt(mean + double(eps) / double(S)));
        for (uint32_t i = 0; i < S; ++i) {
          float v = x[off + i] * inv;
          out[off + i] = v * inv_sqrt_S;
        }
      } else {
        for (uint32_t i = 0; i < S; ++i) out[off + i] = x[off + i];
      }
    }
  }
}

void test_gdn_gdn() {
  const uint32_t hk = 2, hv = 4, S = 16, K = 4;
  const uint32_t C = (2u * hk + hv) * S;
  const uint32_t n_rows = 5;
  const float eps = 1e-6f;
  std::mt19937 rng(5301);
  std::uniform_real_distribution<float> dsmall(-0.4f, 0.4f);
  std::uniform_real_distribution<float> dmem(-0.2f, 0.2f);
  std::uniform_real_distribution<float> dmid(-1.0f, 1.0f);
  std::uniform_real_distribution<float> dbeta(-2.0f, 2.0f);
  std::uniform_real_distribution<float> dalpha(-1.0f, 1.0f);
  std::uniform_real_distribution<float> ddecay(-1.0f, -0.05f);

  std::vector<float> conv(size_t(C) * K), dt(hv), a(hv);
  for (float& v : conv) v = dsmall(rng);
  for (float& v : dt) v = dsmall(rng);
  for (float& v : a) v = ddecay(rng);
  std::vector<float> hist0(size_t(K - 1u) * C), mem0(size_t(hv) * S * S);
  for (float& v : hist0) v = dmem(rng);
  for (float& v : mem0) v = dmem(rng);
  std::vector<float> qkv(size_t(n_rows) * C), beta(size_t(n_rows) * hv),
      alpha(size_t(n_rows) * hv);
  for (float& v : qkv) v = dmid(rng);
  for (float& v : beta) v = dbeta(rng);
  for (float& v : alpha) v = dalpha(rng);

  // CPU stage references and the full nn::gdn_scan reference.
  std::vector<float> conv_ref, hist_ref;
  cpu_gdn_conv(n_rows, C, K, hist0, qkv, conv, conv_ref, hist_ref);
  std::vector<float> norm_ref;
  cpu_gdn_l2_norm(n_rows, hk, hv, S, eps, conv_ref, norm_ref);
  std::vector<float> scan_hist = hist0, scan_mem = mem0;
  std::vector<float> scan_ref(size_t(n_rows) * hv * S);
  nn::GdnDims gdims{hk, hv, S, K, eps};
  nn::GdnWeights gweights{conv, dt, a};
  check(nn::gdn_scan(gdims, gweights, qkv, beta, alpha, scan_hist, scan_mem,
                     scan_ref),
        "gdn_scan cpu ref");

  vk::VkDeviceBuffer Hist, Qkv, Conv, Oconv, Onorm, Beta, Alpha, Dt, A, Mem,
      Out;
  check(upload(Hist, hist0), "gdn upload hist");
  check(upload(Qkv, qkv), "gdn upload qkv");
  check(upload(Conv, conv), "gdn upload conv");
  std::vector<float> tconv(size_t(n_rows) * C, 0.0f);
  check(upload(Oconv, tconv), "gdn upload Oconv");
  std::vector<float> tnorm(size_t(n_rows) * C, 0.0f);
  check(upload(Onorm, tnorm), "gdn upload Onorm");
  check(upload(Beta, beta), "gdn upload beta");
  check(upload(Alpha, alpha), "gdn upload alpha");
  check(upload(Dt, dt), "gdn upload dt");
  check(upload(A, a), "gdn upload a");
  check(upload(Mem, mem0), "gdn upload mem");
  std::vector<float> tout(size_t(n_rows) * hv * S, 0.0f);
  check(upload(Out, tout), "gdn upload out");

  auto chain = [&](uint32_t rows) -> bool {
    GdnConvPC pcc{rows, C, K, 0};
    GdnL2PC pcl{rows, hk, hv, S, eps, 0, 0, 0};
    GdnScanPC pcs{rows, hk, hv, S, 0, 0, 0, 0};
    auto b = ctx().begin_batch();
    b->dispatch("gdn_conv_silu", {&Hist, &Qkv, &Conv, &Oconv}, &pcc,
                sizeof(pcc), (C + 63u) / 64u, 1, 1, 64);
    b->dispatch("gdn_l2_norm", {&Oconv, &Onorm}, &pcl, sizeof(pcl),
                (rows * (2u * hk + hv) + 63u) / 64u, 1, 1, 64);
    b->dispatch("gdn_scan", {&Onorm, &Beta, &Alpha, &Dt, &A, &Mem, &Out},
                &pcs, sizeof(pcs), hv, 1, 1, 64);
    return b->submit();
  };
  auto read_out = [&](uint32_t rows, std::vector<float>& o) {
    o.resize(size_t(rows) * hv * S);
    return Out.download(o.data(), o.size() * sizeof(float));
  };

  // n = n_rows in one batch.
  check(chain(n_rows), "gdn prefill n=5 submit");
  std::vector<float> got_conv, got_norm, got_out, got_hist, got_mem;
  got_conv.resize(tconv.size());
  got_norm.resize(tnorm.size());
  check(Oconv.download(got_conv.data(), got_conv.size() * sizeof(float)),
        "gdn download conv");
  check(Onorm.download(got_norm.data(), got_norm.size() * sizeof(float)),
        "gdn download norm");
  check(read_out(n_rows, got_out), "gdn download out n=5");
  got_hist.resize(hist0.size());
  got_mem.resize(mem0.size());
  check(Hist.download(got_hist.data(), got_hist.size() * sizeof(float)),
        "gdn download hist");
  check(Mem.download(got_mem.data(), got_mem.size() * sizeof(float)),
        "gdn download mem");
  compare_f32("gdn_conv_silu", "n=5 out", got_conv, conv_ref, 3e-4, 3e-4);
  compare_f32("gdn_conv_silu", "n=5 hist", got_hist, hist_ref, 3e-4, 3e-4);
  compare_f32("gdn_l2_norm", "n=5", got_norm, norm_ref, 3e-4, 3e-4);
  compare_f32("gdn_scan", "n=5 out", got_out, scan_ref, 3e-4, 3e-4);
  compare_f32("gdn_scan", "n=5 mem", got_mem, scan_mem, 3e-4, 3e-4);
  auto pre_conv1 = got_conv, pre_norm1 = got_norm, pre_out1 = got_out,
       pre_hist1 = got_hist, pre_mem1 = got_mem;

  // Repeat from the same initial state: identical bits.
  check(upload(Hist, hist0), "gdn re-upload hist");
  check(upload(Mem, mem0), "gdn re-upload mem");
  check(chain(n_rows), "gdn prefill n=5 submit 2");
  check(Oconv.download(got_conv.data(), got_conv.size() * sizeof(float)),
        "gdn download conv 2");
  check(Onorm.download(got_norm.data(), got_norm.size() * sizeof(float)),
        "gdn download norm 2");
  check(read_out(n_rows, got_out), "gdn download out 2");
  check(Hist.download(got_hist.data(), got_hist.size() * sizeof(float)),
        "gdn download hist 2");
  check(Mem.download(got_mem.data(), got_mem.size() * sizeof(float)),
        "gdn download mem 2");
  check(bits_equal(pre_conv1, got_conv) && bits_equal(pre_norm1, got_norm) &&
            bits_equal(pre_out1, got_out) && bits_equal(pre_hist1, got_hist) &&
            bits_equal(pre_mem1, got_mem),
        "gdn prefill determinism");

  // Multi-step n = 1 decode: five sequential rows on the persistent state.
  auto decode_run = [&](std::vector<float>& out_all) {
    check(upload(Hist, hist0), "gdn decode upload hist");
    check(upload(Mem, mem0), "gdn decode upload mem");
    out_all.assign(size_t(n_rows) * hv * S, 0.0f);
    std::vector<float> step_out;
    std::vector<float> qrow(size_t(n_rows) * C, 0.0f);
    std::vector<float> brow(size_t(n_rows) * hv, 0.0f);
    std::vector<float> arow(size_t(n_rows) * hv, 0.0f);
    for (uint32_t t = 0; t < n_rows; ++t) {
      std::copy(qkv.begin() + size_t(t) * C,
                qkv.begin() + size_t(t + 1u) * C, qrow.begin());
      std::copy(beta.begin() + size_t(t) * hv,
                beta.begin() + size_t(t + 1u) * hv, brow.begin());
      std::copy(alpha.begin() + size_t(t) * hv,
                alpha.begin() + size_t(t + 1u) * hv, arow.begin());
      check(upload(Qkv, qrow), "gdn decode upload qkv");
      check(upload(Beta, brow), "gdn decode upload beta");
      check(upload(Alpha, arow), "gdn decode upload alpha");
      check(chain(1), "gdn decode submit");
      check(read_out(1, step_out), "gdn decode download");
      std::copy(step_out.begin(), step_out.end(),
                out_all.begin() + size_t(t) * hv * S);
    }
    check(Hist.download(got_hist.data(), got_hist.size() * sizeof(float)),
          "gdn decode download hist");
    check(Mem.download(got_mem.data(), got_mem.size() * sizeof(float)),
          "gdn decode download mem");
  };
  std::vector<float> dec_out;
  decode_run(dec_out);
  compare_f32("gdn_scan", "decode n=1x5 out", dec_out, scan_ref, 3e-4, 3e-4);
  compare_f32("gdn_scan", "decode n=1x5 mem", got_mem, scan_mem, 3e-4, 3e-4);
  compare_f32("gdn_conv_silu", "decode n=1x5 hist", got_hist, hist_ref, 3e-4,
              3e-4);
  std::vector<float> dec_out2;
  decode_run(dec_out2);
  check(bits_equal(dec_out, dec_out2), "gdn decode determinism");
}

void test_gdn_norm_gate() {
  const uint32_t M = 3, hv = 4, S = 16;
  const size_t n = size_t(M) * hv * S;
  const float eps = 1e-6f;
  std::mt19937 rng(5302);
  std::uniform_real_distribution<float> dx(-1.5f, 1.5f);
  std::uniform_real_distribution<float> dg(-3.0f, 3.0f);
  std::uniform_real_distribution<float> dw(0.5f, 1.5f);
  std::vector<float> x(n), gate(n), weight(S), ref(n), tmp(S);
  for (float& v : x) v = dx(rng);
  for (float& v : gate) v = dg(rng);
  for (float& v : weight) v = dw(rng);
  for (uint32_t r = 0; r < M; ++r) {
    for (uint32_t h = 0; h < hv; ++h) {
      const size_t off = (size_t(r) * hv + h) * S;
      check(nn::rms_norm(std::span<const float>(x.data() + off, S), weight, eps,
                         tmp),
            "gdn_norm_gate cpu ref");
      for (uint32_t i = 0; i < S; ++i) {
        const float g = gate[off + i];
        const float sg = g / (1.0f + std::exp(-g));
        ref[off + i] = tmp[i] * sg;
      }
    }
  }
  vk::VkDeviceBuffer X, G, W, O;
  check(upload(X, x), "gdn_norm_gate upload X");
  check(upload(G, gate), "gdn_norm_gate upload gate");
  check(upload(W, weight), "gdn_norm_gate upload W");
  std::vector<float> out(n, 0.0f);
  check(upload(O, out), "gdn_norm_gate upload O");
  GdnNormGatePC pc{M, hv, S, 0, eps, 0, 0, 0};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("gdn_norm_gate", {&X, &G, &W, &O}, &pc, sizeof(pc),
                (uint32_t(M * hv) + 63u) / 64u, 1, 1, 64);
    return b->submit();
  };
  check(run(), "gdn_norm_gate submit");
  check(download(O, out), "gdn_norm_gate download");
  auto r1 = out;
  check(run(), "gdn_norm_gate submit 2");
  check(download(O, out), "gdn_norm_gate download 2");
  compare_f32("gdn_norm_gate", "M=3 hv=4 S=16", r1, ref, 1e-4, 1e-4);
  check(bits_equal(r1, out), "gdn_norm_gate determinism");
}

// --- Qwen3.5 full-attention shaders ----------------------------------------

void test_attn_gate_split() {
  const uint32_t tokens = 3, heads = 4, hd = 8;
  const uint32_t n = tokens * heads * hd;
  std::mt19937 rng(5303);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> raw(size_t(tokens) * heads * 2u * hd);
  for (float& v : raw) v = dist(rng);
  std::vector<float> qref(n), gref(n);
  for (uint32_t tok = 0; tok < tokens; ++tok) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t rbase = (size_t(tok) * heads + h) * 2u * hd;
      const size_t obase = (size_t(tok) * heads + h) * hd;
      for (uint32_t d = 0; d < hd; ++d) {
        qref[obase + d] = raw[rbase + d];
        gref[obase + d] = raw[rbase + hd + d];
      }
    }
  }
  vk::VkDeviceBuffer Raw, Q, G;
  check(upload(Raw, raw), "attn_q_split upload raw");
  std::vector<float> qout(n, 0.0f), gout(n, 0.0f);
  check(upload(Q, qout), "attn_q_split upload Q");
  check(upload(G, gout), "attn_q_split upload Gate");
  struct AttnSplitPC { uint32_t n_tokens, n_heads, head_dim, pad0; };
  AttnSplitPC spc{tokens, heads, hd, 0};
  auto run_split = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("attn_q_split", {&Raw, &Q, &G}, &spc, sizeof(spc),
                (n + 63u) / 64u, 1, 1, 64);
    return b->submit();
  };
  check(run_split(), "attn_q_split submit");
  check(download(Q, qout), "attn_q_split download Q");
  check(download(G, gout), "attn_q_split download Gate");
  auto q1 = qout, g1 = gout;
  check(run_split(), "attn_q_split submit 2");
  check(download(Q, qout), "attn_q_split download Q 2");
  check(download(G, gout), "attn_q_split download Gate 2");
  compare_f32("attn_q_split", "tokens=3 heads=4 hd=8 Q", q1, qref, 0.0, 0.0);
  compare_f32("attn_q_split", "tokens=3 heads=4 hd=8 Gate", g1, gref, 0.0,
              0.0);
  check(bits_equal(q1, qout) && bits_equal(g1, gout),
        "attn_q_split determinism");

  // attn_q_gate: attn * sigmoid(gate)
  std::vector<float> attn(n), gate(n), ref(n);
  for (float& v : attn) v = dist(rng);
  for (float& v : gate) v = dist(rng);
  for (uint32_t i = 0; i < n; ++i)
    ref[i] = attn[i] / (1.0f + std::exp(-gate[i]));
  vk::VkDeviceBuffer A, Gt, O;
  check(upload(A, attn), "attn_q_gate upload A");
  check(upload(Gt, gate), "attn_q_gate upload Gate");
  std::vector<float> out(n, 0.0f);
  check(upload(O, out), "attn_q_gate upload O");
  struct AttnGatePC { uint32_t n, pad0, pad1, pad2; };
  AttnGatePC gpc{n, 0, 0, 0};
  auto run_gate = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("attn_q_gate", {&A, &Gt, &O}, &gpc, sizeof(gpc),
                (n + 63u) / 64u, 1, 1, 64);
    return b->submit();
  };
  check(run_gate(), "attn_q_gate submit");
  check(download(O, out), "attn_q_gate download");
  auto a1 = out;
  check(run_gate(), "attn_q_gate submit 2");
  check(download(O, out), "attn_q_gate download 2");
  compare_f32("attn_q_gate", "n=96", a1, ref, 2e-5, 2e-5);
  check(bits_equal(a1, out), "attn_q_gate determinism");
}

// --- MoE shaders -----------------------------------------------------------

struct MoeRoutePC {
  uint32_t n_tokens, n_experts, n_used, pad0;
  float weight_scale;
  uint32_t pad1, pad2, pad3;
};

void test_moe_route_case(const std::string& label, uint32_t M,
                         uint32_t experts, uint32_t used,
                         const std::vector<float>& logits, float scale) {
  std::vector<int64_t> ids_ref(size_t(M) * used);
  std::vector<float> w_ref(size_t(M) * used);
  for (uint32_t t = 0; t < M; ++t) {
    std::vector<float> x(1, 1.0f);
    std::vector<float> router(experts);
    for (uint32_t e = 0; e < experts; ++e)
      router[e] = logits[size_t(t) * experts + e];
    check(nn::moe_route(x, nullptr, router, experts, used, scale,
                        std::span<int64_t>(ids_ref.data() + size_t(t) * used,
                                           used),
                        std::span<float>(w_ref.data() + size_t(t) * used,
                                         used)),
          "moe_route cpu ref " + label);
  }
  vk::VkDeviceBuffer L, I, W;
  check(upload(L, logits), "moe_route upload logits " + label);
  std::vector<uint32_t> ids(size_t(M) * used, 0xDEADBEEFu);
  check(upload(I, ids), "moe_route upload ids " + label);
  std::vector<float> w(size_t(M) * used, -1.0f);
  check(upload(W, w), "moe_route upload weights " + label);
  MoeRoutePC pc{M, experts, used, 0, scale, 0, 0, 0};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("moe_route", {&L, &I, &W}, &pc, sizeof(pc), M, 1, 1, 32);
    return b->submit();
  };
  check(run(), "moe_route submit " + label);
  check(download(I, ids), "moe_route download ids " + label);
  check(download(W, w), "moe_route download weights " + label);
  std::vector<uint32_t> ids1 = ids;
  std::vector<float> w1 = w;
  bool ids_ok = ids.size() == ids_ref.size();
  std::string ids_msg = "moe_route ids " + label;
  for (size_t i = 0; ids_ok && i < ids_ref.size(); ++i) {
    const uint32_t ref = uint32_t(ids_ref[i]);
    if (ids[i] != ref) {
      ids_ok = false;
      ids_msg += " idx=" + std::to_string(i) + " expected=" +
                 std::to_string(ref) + " got=" + std::to_string(ids[i]);
    }
  }
  check(ids_ok, ids_msg);
  compare_f32("moe_route", label, w1, w_ref, 2e-5, 2e-5);
  check(run(), "moe_route submit 2 " + label);
  check(download(I, ids), "moe_route download ids 2 " + label);
  check(download(W, w), "moe_route download weights 2 " + label);
  check(ids1 == ids && bits_equal(w1, w), "moe_route determinism " + label);
}

void test_moe_route() {
  std::mt19937 rng(5310);
  std::uniform_real_distribution<float> dlog(-3.0f, 3.0f);
  {
    const uint32_t M = 3, experts = 8, used = 2;
    std::vector<float> logits(size_t(M) * experts);
    for (float& v : logits) v = dlog(rng);
    test_moe_route_case("general", M, experts, used, logits, 1.25f);
  }
  {
    // Exact ties at the top select the lower expert indices.
    const uint32_t M = 2, experts = 8, used = 3;
    std::vector<float> logits = {
        1.0f, 4.0f, 4.0f, 2.0f, 4.0f, 0.0f, -1.0f, 3.0f,
        -2.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 5.0f, 1.0f};
    test_moe_route_case("tie_break", M, experts, used, logits, 1.0f);
  }
  {
    // Largest expert count the routing workgroup supports, all equal logits:
    // the selected ids ascend from zero and the weights renormalize to scale/k.
    const uint32_t M = 1, experts = 256, used = 8;
    std::vector<float> logits(experts, 0.0f);
    test_moe_route_case("equal256", M, experts, used, logits, 0.75f);
  }
}

struct MoeGemvPC {
  uint32_t n_out, n_in, M, bytes_per_expert;
  uint32_t pad0, pad1, pad2, pad3;
};
struct MoeGateUpPC {
  uint32_t n_out, n_in, M, n_used;
  uint32_t format_g, format_u, bytes_g, bytes_u;
};
struct MoeDownAccPC {
  uint32_t n_out, n_in, M, n_used;
  uint32_t format, bytes_per_expert, pad0, pad1;
};

uint32_t shader_format_code(const std::string& fmt) {
  if (fmt == "q8_0") return 3;
  if (fmt == "q4_k") return 6;
  if (fmt == "q5_k") return 7;
  return 8;
}

std::vector<uint8_t> gen_expert_stack(const std::string& fmt, size_t experts,
                                      size_t n_out, size_t n_in,
                                      std::mt19937& rng, size_t& bytes_per_expert) {
  std::vector<uint8_t> all;
  bytes_per_expert = 0;
  for (size_t e = 0; e < experts; ++e) {
    auto one = gen_quant_bytes(fmt, n_out, n_in, rng);
    if (e == 0) bytes_per_expert = one.size();
    all.insert(all.end(), one.begin(), one.end());
  }
  return all;
}

std::vector<float> ref_dequant_expert(const std::string& fmt,
                                      const std::vector<uint8_t>& all,
                                      size_t offset, size_t bytes,
                                      size_t elems) {
  std::vector<uint8_t> slice(all.begin() + offset,
                             all.begin() + offset + bytes);
  return ref_dequant(fmt, slice, elems);
}

void test_moe_gemv_indexed(const std::string& fmt) {
  const uint32_t experts = 4, n_out = 8, n_in = 256, M = 3;
  std::mt19937 rng(5400u + shader_format_code(fmt) * 13u);
  size_t bpe = 0;
  auto bytes = gen_expert_stack(fmt, experts, n_out, n_in, rng, bpe);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(size_t(M) * n_in);
  for (float& v : x) v = dist(rng);
  std::vector<uint32_t> ids = {3, 0, 2};
  std::vector<float> ref(size_t(M) * n_out, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    auto w = ref_dequant_expert(fmt, bytes, size_t(ids[m]) * bpe, bpe,
                                size_t(n_out) * n_in);
    for (uint32_t o = 0; o < n_out; ++o) {
      double acc = 0.0;
      for (uint32_t k = 0; k < n_in; ++k)
        acc += double(w[size_t(o) * n_in + k]) *
               double(x[size_t(m) * n_in + k]);
      ref[size_t(m) * n_out + o] = float(acc);
    }
  }
  vk::VkDeviceBuffer W, X, I, O;
  check(upload(W, bytes), "moe_gemv " + fmt + " upload W");
  check(upload(X, x), "moe_gemv " + fmt + " upload X");
  check(upload(I, ids), "moe_gemv " + fmt + " upload ids");
  std::vector<float> out(size_t(M) * n_out, 0.0f);
  check(upload(O, out), "moe_gemv " + fmt + " upload O");
  MoeGemvPC pc{n_out, n_in, M, uint32_t(bpe), 0, 0, 0, 0};
  std::string shader = "moe_gemv_" + fmt;
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch(shader.c_str(), {&W, &X, &I, &O}, &pc, sizeof(pc), n_out,
                (M + 3u) / 4u, 1, 64);
    return b->submit();
  };
  check(run(), "moe_gemv " + fmt + " submit");
  check(download(O, out), "moe_gemv " + fmt + " download");
  auto r1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), "moe_gemv " + fmt + " re-upload O");
  check(run(), "moe_gemv " + fmt + " submit 2");
  check(download(O, out), "moe_gemv " + fmt + " download 2");
  compare_f32("moe_gemv_" + fmt, "M=3 ids=3,0,2", r1, ref, 2e-4, 2e-4);
  check(bits_equal(r1, out), "moe_gemv " + fmt + " determinism");
}

void test_moe_gate_up(const std::string& fg, const std::string& fu,
                      uint32_t seed) {
  const uint32_t experts = 4, n_out = 8, n_in = 256, M = 3, used = 2;
  std::mt19937 rng(seed);
  size_t bg = 0, bu = 0;
  auto wg = gen_expert_stack(fg, experts, n_out, n_in, rng, bg);
  auto wu = gen_expert_stack(fu, experts, n_out, n_in, rng, bu);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(size_t(M) * n_in);
  for (float& v : x) v = dist(rng);
  std::vector<uint32_t> ids(size_t(M) * used);
  for (auto& v : ids) v = uint32_t(rng() % experts);
  std::vector<float> ref(size_t(M) * used * n_out, 0.0f);
  for (uint32_t t = 0; t < M; ++t) {
    for (uint32_t s = 0; s < used; ++s) {
      const uint32_t slot = t * used + s;
      const uint32_t e = ids[slot];
      auto g = ref_dequant_expert(fg, wg, size_t(e) * bg, bg,
                                  size_t(n_out) * n_in);
      auto u = ref_dequant_expert(fu, wu, size_t(e) * bu, bu,
                                  size_t(n_out) * n_in);
      for (uint32_t o = 0; o < n_out; ++o) {
        double ga = 0.0, ua = 0.0;
        for (uint32_t k = 0; k < n_in; ++k) {
          ga += double(g[size_t(o) * n_in + k]) *
                double(x[size_t(t) * n_in + k]);
          ua += double(u[size_t(o) * n_in + k]) *
                double(x[size_t(t) * n_in + k]);
        }
        const float gv = float(ga);
        const float uv = float(ua);
        ref[size_t(slot) * n_out + o] = (gv / (1.0f + std::exp(-gv))) * uv;
      }
    }
  }
  vk::VkDeviceBuffer Wg, Wu, X, I, O;
  check(upload(Wg, wg), "moe_gate_up upload Wg");
  check(upload(Wu, wu), "moe_gate_up upload Wu");
  check(upload(X, x), "moe_gate_up upload X");
  check(upload(I, ids), "moe_gate_up upload ids");
  std::vector<float> out(size_t(M) * used * n_out, 0.0f);
  check(upload(O, out), "moe_gate_up upload O");
  MoeGateUpPC pc{n_out, n_in, M, used, shader_format_code(fg),
                 shader_format_code(fu), uint32_t(bg), uint32_t(bu)};
  const std::string shader = "moe_gemv_gate_up_" + fg + "_" + fu;
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch(shader.c_str(), {&Wg, &Wu, &X, &I, &O}, &pc, sizeof(pc),
                n_out, (M * used + 3u) / 4u, 1, 64);
    return b->submit();
  };
  check(run(), "moe_gate_up submit");
  check(download(O, out), "moe_gate_up download");
  auto r1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), "moe_gate_up re-upload O");
  check(run(), "moe_gate_up submit 2");
  check(download(O, out), "moe_gate_up download 2");
  compare_f32(shader, fg + "/" + fu + " M=3 used=2", r1, ref, 2e-4, 2e-4);
  check(bits_equal(r1, out), "moe_gate_up " + fg + "/" + fu + " determinism");
}

void test_moe_down_acc(const std::string& fmt) {
  const uint32_t experts = 4, n_out = 8, n_in = 256, M = 3, used = 2;
  std::mt19937 rng(5600u + shader_format_code(fmt) * 11u);
  size_t bpe = 0;
  auto wbytes = gen_expert_stack(fmt, experts, n_out, n_in, rng, bpe);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> dw(0.05f, 0.95f);
  std::vector<float> h(size_t(M) * used * n_in);
  for (float& v : h) v = dist(rng);
  std::vector<float> weights(size_t(M) * used);
  for (float& v : weights) v = dw(rng);
  std::vector<uint32_t> ids(size_t(M) * used);
  for (auto& v : ids) v = uint32_t(rng() % experts);
  std::vector<float> ref(size_t(M) * n_out, 0.0f);
  for (uint32_t t = 0; t < M; ++t) {
    for (uint32_t sl = 0; sl < used; ++sl) {
      const uint32_t slot = t * used + sl;
      const uint32_t e = ids[slot];
      auto w = ref_dequant_expert(fmt, wbytes, size_t(e) * bpe, bpe,
                                  size_t(n_out) * n_in);
      for (uint32_t o = 0; o < n_out; ++o) {
        double acc = 0.0;
        for (uint32_t k = 0; k < n_in; ++k)
          acc += double(w[size_t(o) * n_in + k]) *
                 double(h[size_t(slot) * n_in + k]);
        ref[size_t(t) * n_out + o] += weights[slot] * float(acc);
      }
    }
  }
  vk::VkDeviceBuffer W, H, Wt, I, O;
  check(upload(W, wbytes), "moe_down_acc " + fmt + " upload W");
  check(upload(H, h), "moe_down_acc " + fmt + " upload H");
  check(upload(Wt, weights), "moe_down_acc " + fmt + " upload weights");
  check(upload(I, ids), "moe_down_acc " + fmt + " upload ids");
  std::vector<float> out(size_t(M) * n_out, 0.0f);
  check(upload(O, out), "moe_down_acc " + fmt + " upload O");
  MoeDownAccPC pc{n_out, n_in, M, used, shader_format_code(fmt),
                  uint32_t(bpe), 0, 0};
  const std::string shader = "moe_gemv_down_acc_" + fmt;
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch(shader.c_str(), {&W, &H, &Wt, &I, &O}, &pc, sizeof(pc),
                n_out, M, 1, 64);
    return b->submit();
  };
  check(run(), "moe_down_acc " + fmt + " submit");
  check(download(O, out), "moe_down_acc " + fmt + " download");
  auto r1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), "moe_down_acc " + fmt + " re-upload O");
  check(run(), "moe_down_acc " + fmt + " submit 2");
  check(download(O, out), "moe_down_acc " + fmt + " download 2");
  compare_f32(shader, fmt + " M=3 used=2", r1, ref, 2e-4, 2e-4);
  check(bits_equal(r1, out), "moe_down_acc " + fmt + " determinism");
}

void test_shared_expert_gate() {
  const uint32_t M = 4, dim = 37;
  std::mt19937 rng(5701);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> x(size_t(M) * dim), gate_in(dim), shared(size_t(M) * dim),
      routed(size_t(M) * dim), ref(size_t(M) * dim);
  for (float& v : x) v = dist(rng);
  for (float& v : gate_in) v = dist(rng);
  for (float& v : shared) v = dist(rng);
  for (float& v : routed) v = dist(rng);
  for (uint32_t t = 0; t < M; ++t) {
    double dot = 0.0;
    for (uint32_t i = 0; i < dim; ++i)
      dot += double(x[size_t(t) * dim + i]) * double(gate_in[i]);
    const float sig = 1.0f / (1.0f + std::exp(-float(dot)));
    for (uint32_t i = 0; i < dim; ++i) {
      const size_t o = size_t(t) * dim + i;
      ref[o] = routed[o] + sig * shared[o];
    }
  }
  vk::VkDeviceBuffer X, G, S, R, O;
  check(upload(X, x), "shared_expert_gate upload X");
  check(upload(G, gate_in), "shared_expert_gate upload gate_in");
  check(upload(S, shared), "shared_expert_gate upload shared");
  check(upload(R, routed), "shared_expert_gate upload routed");
  std::vector<float> out(size_t(M) * dim, 0.0f);
  check(upload(O, out), "shared_expert_gate upload O");
  struct SharedPC { uint32_t n_tokens, dim, pad0, pad1; };
  SharedPC pc{M, dim, 0, 0};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("shared_expert_gate", {&X, &G, &S, &R, &O}, &pc, sizeof(pc),
                M, 1, 1, 64);
    return b->submit();
  };
  check(run(), "shared_expert_gate submit");
  check(download(O, out), "shared_expert_gate download");
  auto r1 = out;
  check(run(), "shared_expert_gate submit 2");
  check(download(O, out), "shared_expert_gate download 2");
  compare_f32("shared_expert_gate", "M=4 dim=37", r1, ref, 2e-5, 2e-5);
  check(bits_equal(r1, out), "shared_expert_gate determinism");
}


}  // namespace

int main() {
  auto& c = ctx();
  if (!c.ok()) {
    std::cerr << "[vulkan-test] SKIP: Vulkan device unavailable: "
              << c.last_error() << "\n";
    return 77;
  }
  std::cout << "[vulkan-test] device=" << c.info().name
            << " subgroup=" << c.info().subgroup_size
            << " uma=" << (c.info().uma_active ? 1 : 0) << "\n";
  test_copy();
  for (const char* fmt :
       {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"}) {
    test_gemv(fmt, 1, 64);
    test_gemv(fmt, 7, 64);
  }
  // Exercise a different workgroup size for portability.
  test_gemv("q4_k", 7, 32);
  test_gemv("f16", 7, 256);
  // Exercise multi-block subgroup pair paths (full, tail, and partial-group).
  for (const char* fmt : {"q4_k", "q5_k", "q6_k"}) {
    test_gemv(fmt, 1, 128, 2048);
    test_gemv(fmt, 1, 128, 2560);
    test_gemv(fmt, 1, 128, 3584);
    test_gemv(fmt, 1, 64, 2560);
  }
  test_rmsnorm();
  test_rope();
  test_gated_ops();
  test_softcap();
  test_elementwise();
  for (const char* fmt :
       {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"})
    test_embed(fmt);
  test_kv_update();
  test_attention();
  test_argmax();
  test_gdn_gdn();
  test_gdn_norm_gate();
  test_attn_gate_split();
  test_moe_route();
  for (const char* fmt : {"q4_k", "q5_k", "q6_k", "q8_0"})
    test_moe_gemv_indexed(fmt);
  {
    const char* gu_fmts[] = {"q4_k", "q5_k", "q6_k", "q8_0"};
    uint32_t gu_seed = 5501;
    for (const char* fg : gu_fmts)
      for (const char* fu : gu_fmts)
        test_moe_gate_up(fg, fu, gu_seed++);
  }
  for (const char* fmt : {"q4_k", "q5_k", "q6_k", "q8_0"})
    test_moe_down_acc(fmt);
  test_shared_expert_gate();

  for (const auto& s : g_stats) {
    std::cout << "[vulkan-test] op=" << s.name << " checks=" << s.checks
              << " failures=" << s.failures << " max_abs=" << s.max_abs
              << " max_rel=" << s.max_rel << "\n";
  }
  std::cout << "[vulkan-test] checks=" << g_checks
            << " failures=" << g_failures << "\n";
  if (g_failures != 0) {
    std::cerr << c.last_error() << "\n";
    return 1;
  }
  return 0;
}
