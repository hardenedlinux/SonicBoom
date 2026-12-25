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

void test_gemv(const std::string& fmt, uint32_t M, uint32_t wg) {
  const uint32_t n_out = 8, n_in = 256;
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
    std::string name = "gemv_" + fmt;
    shader = name.c_str();
    batch->dispatch(shader, {&W, &X, &O}, &pc, sizeof(pc), n_out, (M + 3) / 4,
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
        b->dispatch("attention_decode", {&Q, &K, &V, &O}, &pc, sizeof(pc), n_q,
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
    b->dispatch("attention_decode", {&Q, &K, &V, &O}, &pc, sizeof(pc), n_q, 1,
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
  test_rmsnorm();
  test_rope();
  test_gated_ops();
  test_elementwise();
  for (const char* fmt :
       {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"})
    test_embed(fmt);
  test_kv_update();
  test_attention();
  test_argmax();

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
