// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan compute shader parity and determinism tests. Each shader is compared
// against SonicBoom's CPU reference implementation, then dispatched twice and
// required to produce bit-identical output.

#include "vk_buffer.h"
#include "vk_context.h"
#include "vk_tts_ops.h"

#include <sonicboom/nn/activation.h>
#include <sonicboom/nn/attention.h>
#include <sonicboom/nn/gdn.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/norm.h>
#include <sonicboom/nn/rope.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/compiler/SpirvGlueCodegen.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <unistd.h>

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
  size_t bad_idx = 0;
  bool have_bad = false;
  const double scale = std::max(1.0, max_ref_abs(ref));
  if (ok) {
    const double allowed = abs_tol + rel_tol * scale;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (!std::isfinite(got[i])) {
        ok = false;
        ma = std::numeric_limits<double>::infinity();
        bad_idx = i;
        have_bad = true;
        break;
      }
      const double d = std::fabs(double(got[i]) - double(ref[i]));
      ma = std::max(ma, d);
      mr = std::max(mr, d / std::max(1e-30, std::fabs(double(ref[i]))));
      if (!have_bad && d > allowed) {
        have_bad = true;
        bad_idx = i;
      }
    }
    if (ma > allowed) ok = false;
  }
  st.max_abs = std::max(st.max_abs, ma);
  st.max_rel = std::max(st.max_rel, mr);
  if (!ok) ++st.failures;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "max_abs=%.9g allowed=%.9g got=%zu ref=%zu first_bad=%zu "
                "got=%.9g ref=%.9g",
                ma, abs_tol + rel_tol * scale, got.size(), ref.size(),
                bad_idx, got.empty() ? 0.0f : got[bad_idx],
                ref.empty() ? 0.0f : ref[bad_idx]);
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
  std::vector<uint32_t> pos(n_new);
  for (uint32_t i = 0; i < n_new; ++i) pos[i] = start + i;
  vk::VkDeviceBuffer K, V, KC, VC, P;
  check(upload(K, k), "kv upload K");
  check(upload(V, v), "kv upload V");
  check(upload(KC, kc), "kv upload KC");
  check(upload(VC, vc), "kv upload VC");
  check(upload(P, pos), "kv upload pos");
  struct { uint32_t n_new, n_heads, head_dim, cache_slots, start_pos, flags,
                     pad[2]; } pc{n_new, n_heads, hd, slots, start, 3u, {0, 0}};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    b->dispatch("kv_update", {&K, &V, &KC, &VC, &P}, &pc, sizeof(pc),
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
  std::vector<uint32_t> posv(1, pos);
  vk::VkDeviceBuffer Q, K, V, O, P;
  check(upload(Q, q), "attn upload Q");
  check(upload(K, kc), "attn upload K");
  check(upload(V, vc), "attn upload V");
  check(upload(P, posv), "attn upload pos");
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
                    {&Q, &K, &V, &O, &Q, &K, &V, &P}, &pc, sizeof(pc), n_q,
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
                {&Q, &K, &V, &O, &Q, &K, &V, &P}, &pc, sizeof(pc), n_q, 1,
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

// --- Generational KV GC (gkvgc) shaders ------------------------------------

struct KvGcRecordPC {
  uint32_t n_heads_q, head_dim, obs_window, row_idx;
};
struct KvGcScorePC {
  uint32_t mode, kv_len, n_sink, n_young;
  uint32_t n_obs, n_heads_q, n_heads_kv, head_dim;
  float scale;
  uint32_t pad0, pad1, pad2;
};
static_assert(sizeof(KvGcScorePC) == 48, "KvGcScorePC size");
struct KvGcCompactPC {
  uint32_t new_kv_len, row_floats, mode, pad;
};

void test_kv_gc() {
  // --- kv_gc_record_q: ring-slot copy of a query row ---
  {
    const uint32_t nq = 4, hd = 16, obs_window = 4;
    const uint32_t width = nq * hd;
    std::vector<float> q(3 * width);
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = float(int(i % 97) - 48) * 0.25f;
    std::vector<uint32_t> pos = {7u, 8u, 9u};
    std::vector<float> obs(obs_window * width, -99.0f);
    vk::VkDeviceBuffer Q, Obs, Pos;
    check(upload(Q, q), "kv_gc_record_q upload Q");
    check(upload(Obs, obs), "kv_gc_record_q upload Obs");
    check(upload(Pos, pos), "kv_gc_record_q upload Pos");
    auto run = [&]() {
      auto b = ctx().begin_batch();
      for (uint32_t r = 0; r < 3; ++r) {
        KvGcRecordPC pc{nq, hd, obs_window, r};
        b->dispatch("kv_gc_record_q", {&Q, &Obs, &Pos}, &pc, sizeof(pc), 1, 1,
                    1, 64);
      }
      return b->submit();
    };
    check(run(), "kv_gc_record_q submit");
    std::vector<float> r1, r2;
    check(download(Obs, r1), "kv_gc_record_q download");
    std::vector<float> ref(obs_window * width, -99.0f);
    for (uint32_t r = 0; r < 3; ++r) {
      const uint32_t slot = pos[r] % obs_window;
      for (uint32_t i = 0; i < width; ++i)
        ref[slot * width + i] = q[r * width + i];
    }
    // slots 3,0,1 receive rows 0,1,2; slot 2 stays at the sentinel.
    OpStat& st = stat("kv_gc_record_q");
    ++st.checks;
    const bool ok = bits_equal(r1, ref);
    if (!ok) ++st.failures;
    check(ok, "kv_gc_record_q ring wrap bit-exact");
    check(run(), "kv_gc_record_q submit 2");
    check(download(Obs, r2), "kv_gc_record_q download 2");
    check(bits_equal(r1, r2), "kv_gc_record_q determinism");
  }

  // --- kv_gc_score_old: softmax probabilities and old-slot scores ---
  const uint32_t nq = 4, nkv = 2, hd = 16, obs_window = 4;
  const uint32_t kv_len = 48, n_sink = 2, n_young = 8;
  const uint32_t n_obs = obs_window;
  const uint32_t old_len = kv_len - n_sink - n_young;
  const uint32_t total_rows = n_obs * nq;
  std::mt19937 rng(7171);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> obs(n_obs * nq * hd);
  for (float& v : obs) v = dist(rng);
  std::vector<float> kc(kv_len * nkv * hd);
  for (float& v : kc) v = dist(rng);
  const float scale = 1.0f / std::sqrt(float(hd));
  vk::VkDeviceBuffer Obs, K, Probs, Scores;
  check(upload(Obs, obs), "kv_gc_score_old upload Obs");
  check(upload(K, kc), "kv_gc_score_old upload K");
  std::vector<float> probs0(total_rows * old_len, -7.0f);
  std::vector<float> scores0(old_len, -7.0f);
  check(upload(Probs, probs0), "kv_gc_score_old upload Probs");
  check(upload(Scores, scores0), "kv_gc_score_old upload Scores");
  KvGcScorePC pc0{};
  pc0.mode = 0;
  pc0.kv_len = kv_len;
  pc0.n_sink = n_sink;
  pc0.n_young = n_young;
  pc0.n_obs = n_obs;
  pc0.n_heads_q = nq;
  pc0.n_heads_kv = nkv;
  pc0.head_dim = hd;
  pc0.scale = scale;
  auto run_score = [&]() {
    {
      auto b = ctx().begin_batch();
      b->dispatch("kv_gc_score_old", {&Obs, &K, &Probs, &Scores}, &pc0,
                  sizeof(pc0), total_rows, 1, 1, 256);
      if (!b->submit()) return false;
    }
    KvGcScorePC pc1 = pc0;
    pc1.mode = 1;
    {
      auto b = ctx().begin_batch();
      b->dispatch("kv_gc_score_old", {&Obs, &K, &Probs, &Scores}, &pc1,
                  sizeof(pc1), (old_len + 63u) / 64u, 1, 1, 64);
      if (!b->submit()) return false;
    }
    return true;
  };
  std::vector<float> ref_probs(total_rows * old_len, 0.0f);
  std::vector<float> ref_scores(old_len, 0.0f);
  const uint32_t group = nq / nkv;
  for (uint32_t w = 0; w < n_obs; ++w) {
    for (uint32_t hq = 0; hq < nq; ++hq) {
      const uint32_t hkv = std::min(hq / group, nkv - 1);
      const float* qrow = obs.data() + (w * nq + hq) * hd;
      std::vector<float> logits(kv_len);
      float m = -std::numeric_limits<float>::infinity();
      for (uint32_t s = 0; s < kv_len; ++s) {
        const float* krow = kc.data() + (s * nkv + hkv) * hd;
        float dot = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
        logits[s] = dot * scale;
        m = std::max(m, logits[s]);
      }
      float sum = 0.0f;
      for (uint32_t s = 0; s < kv_len; ++s)
        sum += std::exp(logits[s] - m);
      const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
      const uint32_t row = w * nq + hq;
      for (uint32_t s = n_sink; s < kv_len - n_young; ++s)
        ref_probs[row * old_len + (s - n_sink)] =
            std::exp(logits[s] - m) * inv;
    }
  }
  for (uint32_t r = 0; r < total_rows; ++r)
    for (uint32_t i = 0; i < old_len; ++i)
      ref_scores[i] += ref_probs[r * old_len + i];

  check(run_score(), "kv_gc_score_old submit");
  std::vector<float> got_probs, got_scores;
  check(download(Probs, got_probs), "kv_gc_score_old download Probs");
  check(download(Scores, got_scores), "kv_gc_score_old download Scores");
  compare_f32("kv_gc_score_old", "probs", got_probs, ref_probs, 1e-4, 0.0);
  compare_f32("kv_gc_score_old", "scores", got_scores, ref_scores, 1e-4, 0.0);
  {
    double max_err = 0.0;
    for (size_t i = 0; i < ref_scores.size(); ++i)
      max_err = std::max(max_err,
                         std::fabs(double(got_scores[i]) - double(ref_scores[i])));
    check(max_err < 1e-4, "kv_gc_score_old scores max_abs_err < 1e-4");
  }
  std::vector<float> probs1 = got_probs, scores1 = got_scores;
  check(run_score(), "kv_gc_score_old submit 2");
  std::vector<float> probs2, scores2;
  check(download(Probs, probs2), "kv_gc_score_old download Probs 2");
  check(download(Scores, scores2), "kv_gc_score_old download Scores 2");
  check(bits_equal(probs1, probs2) && bits_equal(scores1, scores2),
        "kv_gc_score_old determinism");

  // --- kv_gc_compact: gather + copy-back, bit-exact ---
  {
    const uint32_t row_floats = nkv * hd;
    const uint32_t new_len = 19;
    std::vector<float> src(kv_len * row_floats);
    for (float& v : src) v = dist(rng);
    std::vector<uint32_t> keep(new_len);
    for (uint32_t i = 0; i < new_len; ++i) keep[i] = i * 2u;
    std::vector<float> expected(size_t(new_len) * row_floats);
    for (uint32_t i = 0; i < new_len; ++i)
      for (uint32_t j = 0; j < row_floats; ++j)
        expected[i * row_floats + j] = src[keep[i] * row_floats + j];
    const uint32_t total = new_len * row_floats;
    const uint32_t gx = (total + 63u) / 64u;
    const std::vector<float> sentinel(kv_len * row_floats, 123.25f);
    vk::VkDeviceBuffer C, S, Keep;
    check(upload(Keep, keep), "kv_gc_compact upload Keep");
    auto run_compact = [&](std::vector<float>& cache_out,
                           std::vector<float>& scratch_out) {
      check(upload(C, src), "kv_gc_compact upload C");
      check(upload(S, sentinel), "kv_gc_compact upload S");
      {
        KvGcCompactPC pc{new_len, row_floats, 0u, 0u};
        auto b = ctx().begin_batch();
        b->dispatch("kv_gc_compact", {&C, &S, &Keep}, &pc, sizeof(pc), gx, 1,
                    1, 64);
        check(b->submit(), "kv_gc_compact gather submit");
      }
      {
        KvGcCompactPC pc{new_len, row_floats, 1u, 0u};
        auto b = ctx().begin_batch();
        b->dispatch("kv_gc_compact", {&S, &C, &Keep}, &pc, sizeof(pc), gx, 1,
                    1, 64);
        check(b->submit(), "kv_gc_compact copyback submit");
      }
      check(download(C, cache_out), "kv_gc_compact download C");
      check(download(S, scratch_out), "kv_gc_compact download S");
    };
    std::vector<float> c1, s1, c2, s2;
    run_compact(c1, s1);
    run_compact(c2, s2);
    std::vector<float> cpref(c1.begin(), c1.begin() + total);
    std::vector<float> spref(s1.begin(), s1.begin() + total);
    OpStat& st = stat("kv_gc_compact");
    ++st.checks;
    const bool ok = bits_equal(cpref, expected) && bits_equal(spref, expected);
    if (!ok) ++st.failures;
    check(ok, "kv_gc_compact bit-exact");
    check(bits_equal(c1, c2) && bits_equal(s1, s2),
          "kv_gc_compact determinism");
    bool tail_ok = true;
    for (size_t i = total; i < s1.size(); ++i)
      if (s1[i] != 123.25f) {
        tail_ok = false;
        break;
      }
    check(tail_ok, "kv_gc_compact leaves scratch tail untouched");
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

// --------------------------------------------------------------------------
// Portable TTS / vocoder shader parity and determinism tests.
// --------------------------------------------------------------------------

struct TtsHarness {
  vk::TtsOps ops;
  std::mt19937 rng{0x545453u};

  float rnd(float lo = -1.0f, float hi = 1.0f) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
  }
  std::vector<float> rand_f32(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = rnd(lo, hi);
    return v;
  }
  static float bfq(float x) {
    return vk::TtsOps::bf16_bits_to_f32(vk::TtsOps::f32_to_bf16_bits(x));
  }
  static std::vector<uint8_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    vk::TtsOps::host_f32_to_bf16(v.data(), h.data(), v.size());
    std::vector<uint8_t> b(h.size() * 2);
    if (!b.empty()) std::memcpy(b.data(), h.data(), b.size());
    return b;
  }
  static std::vector<float> from_bf16(const std::vector<uint8_t>& b,
                                      size_t n = 0) {
    size_t count = n ? n : b.size() / 2;
    std::vector<uint16_t> h(count);
    if (count) std::memcpy(h.data(), b.data(), count * 2);
    std::vector<float> f(count);
    vk::TtsOps::host_bf16_to_f32(h.data(), f.data(), count);
    return f;
  }
  static std::vector<float> quant_bf16(const std::vector<float>& v) {
    return from_bf16(to_bf16(v), v.size());
  }
  static std::vector<uint8_t> to_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
  }
  std::unique_ptr<vk::TtsBuf> make(const std::vector<uint8_t>& data) {
    auto b = std::make_unique<vk::TtsBuf>(&ops);
    check(b->reset(data.size()), "tts buffer create: " + ops.error());
    if (!data.empty()) {
      check(ops.upload(b->buf(), data.data(), data.size()),
            "tts buffer upload: " + ops.error());
    }
    return b;
  }
  std::unique_ptr<vk::TtsBuf> make_zero(size_t bytes) {
    return make(std::vector<uint8_t>(bytes, 0));
  }
  void dl_f32(vk::TtsBuf& b, size_t n, std::vector<float>& out,
              const char* what) {
    out.resize(n);
    check(ops.download(b.buf(), out.data(), n * 4),
          std::string("tts download ") + what + ": " + ops.error());
  }
  void dl_bf16(vk::TtsBuf& b, size_t n, std::vector<float>& out,
               const char* what) {
    std::vector<uint8_t> bytes(n * 2);
    check(ops.download(b.buf(), bytes.data(), bytes.size()),
          std::string("tts download ") + what + ": " + ops.error());
    out = from_bf16(bytes, n);
  }
  void ok(bool ret, const char* what) {
    check(ret, std::string(what) + ": " + ops.error());
  }
};

void test_tts_elementwise(TtsHarness& h) {
  auto& ops = h.ops;
  // tts_copy + tts_copy zero fill.
  {
    std::vector<uint32_t> src(32);
    for (auto& v : src) v = h.rng();
    std::vector<uint8_t> sb(src.size() * 4);
    std::memcpy(sb.data(), src.data(), sb.size());
    auto s = h.make(sb);
    auto d1 = h.make_zero(32 * 4);
    auto d2 = h.make_zero(32 * 4);
    for (auto* d : {d1.get(), d2.get()}) {
      h.ok(ops.copy_words(s->buf(), 4, d->buf(), 2, 20), "tts_copy copy");
      h.ok(ops.zero_words(d->buf(), 0, 5), "tts_copy zero head");
      h.ok(ops.zero_words(d->buf(), 25, 5), "tts_copy zero tail");
    }
    std::vector<uint32_t> got(32);
    check(ops.download(d1->buf(), got.data(), got.size() * 4),
          "tts_copy download: " + ops.error());
    std::vector<uint32_t> ref(32, 0u);
    for (uint32_t i = 0; i < 20; ++i) ref[2 + i] = src[4 + i];
    for (uint32_t i = 0; i < 5; ++i) ref[i] = 0u;
    for (uint32_t i = 25; i < 30; ++i) ref[i] = 0u;
    bool eq = true;
    for (size_t i = 0; i < 32; ++i) eq = eq && got[i] == ref[i];
    check(eq, "tts_copy parity");
    std::vector<uint32_t> got2(32);
    check(ops.download(d2->buf(), got2.data(), got2.size() * 4),
          "tts_copy download 2: " + ops.error());
    check(got == got2, "tts_copy determinism");
  }
  // tts_bf16_ops: add (mode 0), add_inplace (mode 1), silu (2), swiglu (3),
  // gelu_tanh (4), cast_bf16_to_f32 (5), cast_f32_to_bf16 (6),
  // add_f32_bf16 in place (7).
  {
    const uint32_t n = 13;
    auto a_f = h.quant_bf16(h.rand_f32(n));
    auto b_f = h.quant_bf16(h.rand_f32(n));
    size_t pair_bytes = ((n + 1u) / 2u) * 4u;
    // mode 0 add
    {
      auto a = h.make(TtsHarness::to_bf16(a_f));
      auto b = h.make(TtsHarness::to_bf16(b_f));
      auto o1 = h.make_zero(pair_bytes);
      auto o2 = h.make_zero(pair_bytes);
      h.ok(ops.add_bf16(a->buf(), b->buf(), o1->buf(), n), "tts_bf16 add");
      h.ok(ops.add_bf16(a->buf(), b->buf(), o2->buf(), n), "tts_bf16 add 2");
      std::vector<float> g1, g2;
      h.dl_bf16(*o1, n, g1, "tts_bf16 add");
      h.dl_bf16(*o2, n, g2, "tts_bf16 add 2");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = TtsHarness::bfq(a_f[i] + b_f[i]);
      compare_f32("tts_bf16_ops", "add", g1, ref, 1e-6, 0.0);
      check(bits_equal(g1, g2), "tts_bf16_ops add determinism");
    }
    // mode 1 add_inplace
    {
      auto a1 = h.make(TtsHarness::to_bf16(a_f));
      auto a2 = h.make(TtsHarness::to_bf16(a_f));
      auto b = h.make(TtsHarness::to_bf16(b_f));
      h.ok(ops.add_bf16_inplace(a1->buf(), b->buf(), n), "tts_bf16 add_inplace");
      h.ok(ops.add_bf16_inplace(a2->buf(), b->buf(), n),
           "tts_bf16 add_inplace 2");
      std::vector<float> g1, g2;
      h.dl_bf16(*a1, n, g1, "tts_bf16 add_inplace");
      h.dl_bf16(*a2, n, g2, "tts_bf16 add_inplace 2");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = TtsHarness::bfq(a_f[i] + b_f[i]);
      compare_f32("tts_bf16_ops", "add_inplace", g1, ref, 1e-6, 0.0);
      check(bits_equal(g1, g2), "tts_bf16_ops add_inplace determinism");
    }
    // mode 2 silu
    {
      auto a = h.make(TtsHarness::to_bf16(a_f));
      auto o1 = h.make_zero(pair_bytes);
      h.ok(ops.silu_bf16(a->buf(), o1->buf(), n), "tts_bf16 silu");
      std::vector<float> g1;
      h.dl_bf16(*o1, n, g1, "tts_bf16 silu");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) {
        float v = a_f[i];
        ref[i] = TtsHarness::bfq(v / (1.0f + std::exp(-v)));
      }
      compare_f32("tts_bf16_ops", "silu", g1, ref, 0.02, 0.01);
      // repeat
      h.ok(ops.silu_bf16(a->buf(), o1->buf(), n), "tts_bf16 silu 2");
      std::vector<float> g2;
      h.dl_bf16(*o1, n, g2, "tts_bf16 silu 2");
      check(bits_equal(g1, g2), "tts_bf16_ops silu determinism");
    }
    // mode 3 swiglu
    {
      auto a = h.make(TtsHarness::to_bf16(a_f));
      auto b = h.make(TtsHarness::to_bf16(b_f));
      auto o1 = h.make_zero(pair_bytes);
      h.ok(ops.swiglu_bf16(a->buf(), b->buf(), o1->buf(), n), "tts_bf16 swiglu");
      std::vector<float> g1;
      h.dl_bf16(*o1, n, g1, "tts_bf16 swiglu");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) {
        float g = a_f[i];
        float s = TtsHarness::bfq(g / (1.0f + std::exp(-g)));
        ref[i] = TtsHarness::bfq(s * b_f[i]);
      }
      compare_f32("tts_bf16_ops", "swiglu", g1, ref, 0.02, 0.01);
      h.ok(ops.swiglu_bf16(a->buf(), b->buf(), o1->buf(), n),
           "tts_bf16 swiglu 2");
      std::vector<float> g2;
      h.dl_bf16(*o1, n, g2, "tts_bf16 swiglu 2");
      check(bits_equal(g1, g2), "tts_bf16_ops swiglu determinism");
    }
    // mode 4 gelu_tanh
    {
      auto a = h.make(TtsHarness::to_bf16(a_f));
      auto o1 = h.make_zero(pair_bytes);
      h.ok(ops.gelu_tanh_bf16(a->buf(), o1->buf(), n), "tts_bf16 gelu_tanh");
      std::vector<float> g1;
      h.dl_bf16(*o1, n, g1, "tts_bf16 gelu_tanh");
      std::vector<float> ref(n);
      const float k = 0.7978845608028654f;
      for (uint32_t i = 0; i < n; ++i) {
        float v = a_f[i];
        ref[i] = TtsHarness::bfq(
            0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v))));
      }
      compare_f32("tts_bf16_ops", "gelu_tanh", g1, ref, 0.02, 0.01);
      h.ok(ops.gelu_tanh_bf16(a->buf(), o1->buf(), n), "tts_bf16 gelu_tanh 2");
      std::vector<float> g2;
      h.dl_bf16(*o1, n, g2, "tts_bf16 gelu_tanh 2");
      check(bits_equal(g1, g2), "tts_bf16_ops gelu_tanh determinism");
    }
    // mode 5 cast_bf16_to_f32
    {
      auto a = h.make(TtsHarness::to_bf16(a_f));
      auto o1 = h.make_zero(n * 4);
      h.ok(ops.cast_bf16_to_f32(a->buf(), 0, o1->buf(), 0, n),
           "tts_bf16 cast_bf16_to_f32");
      std::vector<float> g1;
      h.dl_f32(*o1, n, g1, "cast_bf16_to_f32");
      compare_f32("tts_bf16_ops", "cast_bf16_to_f32", g1, a_f, 1e-7, 0.0);
      h.ok(ops.cast_bf16_to_f32(a->buf(), 0, o1->buf(), 0, n),
           "tts_bf16 cast_bf16_to_f32 2");
      std::vector<float> g2;
      h.dl_f32(*o1, n, g2, "cast_bf16_to_f32 2");
      check(bits_equal(g1, g2), "tts_bf16_ops cast_bf16_to_f32 determinism");
    }
    // mode 6 cast_f32_to_bf16
    {
      auto raw = h.rand_f32(n);
      auto a = h.make(TtsHarness::to_f32(raw));
      auto o1 = h.make_zero(pair_bytes);
      h.ok(ops.cast_f32_to_bf16(a->buf(), 0, o1->buf(), 0, n),
           "tts_bf16 cast_f32_to_bf16");
      std::vector<float> g1;
      h.dl_bf16(*o1, n, g1, "cast_f32_to_bf16");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = TtsHarness::bfq(raw[i]);
      compare_f32("tts_bf16_ops", "cast_f32_to_bf16", g1, ref, 1e-7, 0.0);
      h.ok(ops.cast_f32_to_bf16(a->buf(), 0, o1->buf(), 0, n),
           "tts_bf16 cast_f32_to_bf16 2");
      std::vector<float> g2;
      h.dl_bf16(*o1, n, g2, "cast_f32_to_bf16 2");
      check(bits_equal(g1, g2), "tts_bf16_ops cast_f32_to_bf16 determinism");
    }
    // mode 7 add_f32_bf16 in place
    {
      auto af = h.rand_f32(n);
      auto a1 = h.make(TtsHarness::to_f32(af));
      auto a2 = h.make(TtsHarness::to_f32(af));
      auto b = h.make(TtsHarness::to_bf16(b_f));
      h.ok(ops.add_f32_bf16_inplace(a1->buf(), 0, b->buf(), 0, n),
           "tts_bf16 add_f32_bf16");
      h.ok(ops.add_f32_bf16_inplace(a2->buf(), 0, b->buf(), 0, n),
           "tts_bf16 add_f32_bf16 2");
      std::vector<float> g1, g2;
      h.dl_f32(*a1, n, g1, "add_f32_bf16");
      h.dl_f32(*a2, n, g2, "add_f32_bf16 2");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = af[i] + b_f[i];
      compare_f32("tts_bf16_ops", "add_f32_bf16", g1, ref, 1e-7, 0.0);
      check(bits_equal(g1, g2), "tts_bf16_ops add_f32_bf16 determinism");
    }
  }
  // tts_f32_ops modes 0..5.
  {
    const uint32_t n = 17;
    auto a_f = h.rand_f32(n), b_f = h.rand_f32(n);
    // mode 0 add
    {
      auto a = h.make(TtsHarness::to_f32(a_f));
      auto b = h.make(TtsHarness::to_f32(b_f));
      auto o = h.make_zero(n * 4);
      h.ok(ops.add_f32(a->buf(), b->buf(), o->buf(), n), "tts_f32 add");
      std::vector<float> g1, g2;
      h.dl_f32(*o, n, g1, "tts_f32 add");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = a_f[i] + b_f[i];
      compare_f32("tts_f32_ops", "add", g1, ref, 1e-7, 0.0);
      h.ok(ops.add_f32(a->buf(), b->buf(), o->buf(), n), "tts_f32 add 2");
      h.dl_f32(*o, n, g2, "tts_f32 add 2");
      check(bits_equal(g1, g2), "tts_f32_ops add determinism");
    }
    // mode 1 add_inplace
    {
      auto a1 = h.make(TtsHarness::to_f32(a_f));
      auto a2 = h.make(TtsHarness::to_f32(a_f));
      auto b = h.make(TtsHarness::to_f32(b_f));
      h.ok(ops.add_f32_inplace(a1->buf(), b->buf(), n), "tts_f32 add_inplace");
      h.ok(ops.add_f32_inplace(a2->buf(), b->buf(), n),
           "tts_f32 add_inplace 2");
      std::vector<float> g1, g2;
      h.dl_f32(*a1, n, g1, "tts_f32 add_inplace");
      h.dl_f32(*a2, n, g2, "tts_f32 add_inplace 2");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) ref[i] = a_f[i] + b_f[i];
      compare_f32("tts_f32_ops", "add_inplace", g1, ref, 1e-7, 0.0);
      check(bits_equal(g1, g2), "tts_f32_ops add_inplace determinism");
    }
    // mode 2 swiglu
    {
      auto a = h.make(TtsHarness::to_f32(a_f));
      auto b = h.make(TtsHarness::to_f32(b_f));
      auto o = h.make_zero(n * 4);
      h.ok(ops.swiglu_f32(a->buf(), b->buf(), o->buf(), n), "tts_f32 swiglu");
      std::vector<float> g1, g2;
      h.dl_f32(*o, n, g1, "tts_f32 swiglu");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) {
        float g = a_f[i];
        ref[i] = (g / (1.0f + std::exp(-g))) * b_f[i];
      }
      compare_f32("tts_f32_ops", "swiglu", g1, ref, 2e-5, 2e-5);
      h.ok(ops.swiglu_f32(a->buf(), b->buf(), o->buf(), n), "tts_f32 swiglu 2");
      h.dl_f32(*o, n, g2, "tts_f32 swiglu 2");
      check(bits_equal(g1, g2), "tts_f32_ops swiglu determinism");
    }
    // mode 3 gelu
    {
      auto a = h.make(TtsHarness::to_f32(a_f));
      auto o = h.make_zero(n * 4);
      h.ok(ops.gelu_f32(a->buf(), o->buf(), n), "tts_f32 gelu");
      std::vector<float> g1, g2;
      h.dl_f32(*o, n, g1, "tts_f32 gelu");
      std::vector<float> ref(n);
      for (uint32_t i = 0; i < n; ++i) {
        float v = a_f[i];
        ref[i] = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752440f));
      }
      compare_f32("tts_f32_ops", "gelu", g1, ref, 2e-5, 2e-5);
      h.ok(ops.gelu_f32(a->buf(), o->buf(), n), "tts_f32 gelu 2");
      h.dl_f32(*o, n, g2, "tts_f32 gelu 2");
      check(bits_equal(g1, g2), "tts_f32_ops gelu determinism");
    }
    // mode 4 scale_add (rows=3, dim=5, ldc=8)
    {
      const uint32_t rows = 3, dim = 5, ldc = 8;
      auto af = h.rand_f32(rows * ldc), bf = h.rand_f32(rows * ldc);
      auto sf = h.rand_f32(dim);
      auto a = h.make(TtsHarness::to_f32(af));
      auto b = h.make(TtsHarness::to_f32(bf));
      auto s = h.make(TtsHarness::to_f32(sf));
      auto o = h.make_zero(rows * ldc * 4);
      h.ok(ops.scale_add_f32(a->buf(), b->buf(), s->buf(), o->buf(), rows, dim,
                             ldc),
           "tts_f32 scale_add");
      std::vector<float> g1, g2;
      h.dl_f32(*o, rows * ldc, g1, "tts_f32 scale_add");
      std::vector<float> ref(rows * ldc, 0.0f);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < dim; ++c)
          ref[r * ldc + c] = af[r * ldc + c] + sf[c] * bf[r * ldc + c];
      compare_f32("tts_f32_ops", "scale_add", g1, ref, 1e-6, 0.0);
      h.ok(ops.scale_add_f32(a->buf(), b->buf(), s->buf(), o->buf(), rows, dim,
                             ldc),
           "tts_f32 scale_add 2");
      h.dl_f32(*o, rows * ldc, g2, "tts_f32 scale_add 2");
      check(bits_equal(g1, g2), "tts_f32_ops scale_add determinism");
    }
    // mode 5 add_bias_rows with offsets (rows=2, dim=3, ldc=4)
    {
      const uint32_t rows = 2, dim = 3, ldc = 4, a_off = 2, s_off = 1,
                     o_off = 3;
      std::vector<float> af(a_off + rows * ldc);
      for (auto& x : af) x = h.rnd();
      std::vector<float> sf(s_off + dim);
      for (auto& x : sf) x = h.rnd();
      auto a = h.make(TtsHarness::to_f32(af));
      auto s = h.make(TtsHarness::to_f32(sf));
      auto o1 = h.make_zero((o_off + rows * ldc + 2) * 4);
      auto o2 = h.make_zero((o_off + rows * ldc + 2) * 4);
      h.ok(ops.add_bias_rows_f32(a->buf(), s->buf(), o1->buf(), rows, dim, ldc,
                                 a_off, s_off, o_off),
           "tts_f32 add_bias_rows");
      h.ok(ops.add_bias_rows_f32(a->buf(), s->buf(), o2->buf(), rows, dim, ldc,
                                 a_off, s_off, o_off),
           "tts_f32 add_bias_rows 2");
      std::vector<float> g1, g2;
      h.dl_f32(*o1, o_off + rows * ldc + 2, g1, "tts_f32 add_bias_rows");
      h.dl_f32(*o2, o_off + rows * ldc + 2, g2, "tts_f32 add_bias_rows 2");
      std::vector<float> ref(o_off + rows * ldc + 2, 0.0f);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < dim; ++c)
          ref[o_off + r * ldc + c] =
              af[a_off + r * ldc + c] + sf[s_off + c];
      compare_f32("tts_f32_ops", "add_bias_rows", g1, ref, 1e-6, 0.0);
      check(bits_equal(g1, g2), "tts_f32_ops add_bias_rows determinism");
    }
  }
}

void test_tts_gemm(TtsHarness& h) {
  auto& ops = h.ops;
  auto ref_gemm_bf16 = [&](const std::vector<float>& a,
                           const std::vector<float>& w,
                           const std::vector<float>* bias, uint32_t M,
                           uint32_t N, uint32_t K, uint32_t ldc,
                           bool out_f32) {
    std::vector<float> ref(M * ldc, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += a[m * K + k] * w[n * K + k];
        if (bias) acc += (*bias)[n];
        ref[m * ldc + n] = out_f32 ? acc : TtsHarness::bfq(acc);
      }
    return ref;
  };
  // gemv path, BF16 output.
  {
    const uint32_t M = 3, N = 8, K = 17;
    auto a = h.quant_bf16(h.rand_f32(M * K));
    auto w = h.quant_bf16(h.rand_f32(N * K));
    auto ab = h.make(TtsHarness::to_bf16(a));
    auto wb = h.make(TtsHarness::to_bf16(w));
    auto c1 = h.make_zero(M * N * 2);
    auto c2 = h.make_zero(M * N * 2);
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, nullptr, 0, c1->buf(), 0, M,
                       N, K, false, 0),
         "tts_gemv_bf16");
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, nullptr, 0, c2->buf(), 0, M,
                       N, K, false, 0),
         "tts_gemv_bf16 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*c1, M * N, g1, "tts_gemv_bf16");
    h.dl_bf16(*c2, M * N, g2, "tts_gemv_bf16 2");
    auto ref = ref_gemm_bf16(a, w, nullptr, M, N, K, N, false);
    compare_f32("tts_gemv_bf16", "bf16 out", g1, ref, 0.02, 0.008);
    check(bits_equal(g1, g2), "tts_gemv_bf16 determinism");
  }
  // gemv path, F32 output, bias and a_off.
  {
    const uint32_t M = 2, N = 6, K = 9, a_off = 2;
    auto a = h.quant_bf16(h.rand_f32(M * K));
    auto w = h.quant_bf16(h.rand_f32(N * K));
    auto bias = h.quant_bf16(h.rand_f32(N));
    std::vector<uint8_t> a_pad(4, 0);
    auto a_bytes = TtsHarness::to_bf16(a);
    a_pad.insert(a_pad.end(), a_bytes.begin(), a_bytes.end());
    auto ab = h.make(a_pad);
    auto wb = h.make(TtsHarness::to_bf16(w));
    auto bb = h.make(TtsHarness::to_bf16(bias));
    auto c1 = h.make_zero(M * N * 4);
    auto c2 = h.make_zero(M * N * 4);
    h.ok(ops.gemm_bf16(ab->buf(), a_off, wb->buf(), 0, bb->buf(), 0, c1->buf(),
                       0, M, N, K, true, 0),
         "tts_gemv_bf16 f32");
    h.ok(ops.gemm_bf16(ab->buf(), a_off, wb->buf(), 0, bb->buf(), 0, c2->buf(),
                       0, M, N, K, true, 0),
         "tts_gemv_bf16 f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*c1, M * N, g1, "tts_gemv_bf16 f32");
    h.dl_f32(*c2, M * N, g2, "tts_gemv_bf16 f32 2");
    auto ref = ref_gemm_bf16(a, w, &bias, M, N, K, N, true);
    compare_f32("tts_gemv_bf16", "f32 out bias a_off", g1, ref, 2e-4, 2e-5);
    check(bits_equal(g1, g2), "tts_gemv_bf16 f32 bias determinism");
  }
  // matmul path, BF16 output with ldc padding and bias.
  {
    const uint32_t M = 17, N = 7, K = 35, ldc = 8;
    std::vector<float> bias_raw(N);
    for (auto& x : bias_raw) x = h.rnd();
    bias_raw.push_back(0.0f);  // keep the pair read in bounds (N odd)
    auto a = h.quant_bf16(h.rand_f32(M * K));
    auto w = h.quant_bf16(h.rand_f32(N * K));
    auto bias = h.quant_bf16(bias_raw);
    auto ab = h.make(TtsHarness::to_bf16(a));
    auto wb = h.make(TtsHarness::to_bf16(w));
    auto bb = h.make(TtsHarness::to_bf16(bias));
    auto c1 = h.make_zero(M * ldc * 2);
    auto c2 = h.make_zero(M * ldc * 2);
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c1->buf(), 0,
                       M, N, K, false, ldc),
         "matmul_bf16");
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c2->buf(), 0,
                       M, N, K, false, ldc),
         "matmul_bf16 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*c1, M * ldc, g1, "matmul_bf16");
    h.dl_bf16(*c2, M * ldc, g2, "matmul_bf16 2");
    auto ref = ref_gemm_bf16(a, w, &bias, M, N, K, ldc, false);
    compare_f32("matmul_bf16", "bf16 out ldc", g1, ref, 0.02, 0.008);
    check(bits_equal(g1, g2), "matmul_bf16 determinism");
  }
  // matmul path, F32 output with bias.
  {
    const uint32_t M = 17, N = 9, K = 11;
    std::vector<float> bias_raw(N);
    for (auto& x : bias_raw) x = h.rnd();
    auto a = h.quant_bf16(h.rand_f32(M * K));
    auto w = h.quant_bf16(h.rand_f32(N * K));
    auto bias = h.quant_bf16(bias_raw);
    auto ab = h.make(TtsHarness::to_bf16(a));
    auto wb = h.make(TtsHarness::to_bf16(w));
    auto bb = h.make(TtsHarness::to_bf16(bias));
    auto c1 = h.make_zero(M * N * 4);
    auto c2 = h.make_zero(M * N * 4);
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c1->buf(), 0,
                       M, N, K, true, 0),
         "matmul_bf16 f32");
    h.ok(ops.gemm_bf16(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c2->buf(), 0,
                       M, N, K, true, 0),
         "matmul_bf16 f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*c1, M * N, g1, "matmul_bf16 f32");
    h.dl_f32(*c2, M * N, g2, "matmul_bf16 f32 2");
    auto ref = ref_gemm_bf16(a, w, &bias, M, N, K, N, true);
    compare_f32("matmul_bf16", "f32 out bias", g1, ref, 2e-4, 2e-5);
    check(bits_equal(g1, g2), "matmul_bf16 f32 determinism");
  }
  // matmul_f32 with bias and ldc.
  {
    const uint32_t M = 5, N = 7, K = 11, ldc = 10;
    auto a = h.rand_f32(M * K), w = h.rand_f32(N * K), bias = h.rand_f32(N);
    auto ab = h.make(TtsHarness::to_f32(a));
    auto wb = h.make(TtsHarness::to_f32(w));
    auto bb = h.make(TtsHarness::to_f32(bias));
    auto c1 = h.make_zero(M * ldc * 4);
    auto c2 = h.make_zero(M * ldc * 4);
    h.ok(ops.gemm_f32(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c1->buf(), 0, M,
                      N, K, ldc),
         "matmul_f32");
    h.ok(ops.gemm_f32(ab->buf(), 0, wb->buf(), 0, bb->buf(), 0, c2->buf(), 0, M,
                      N, K, ldc),
         "matmul_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*c1, M * ldc, g1, "matmul_f32");
    h.dl_f32(*c2, M * ldc, g2, "matmul_f32 2");
    std::vector<float> ref(M * ldc, 0.0f);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        float acc = bias[n];
        for (uint32_t k = 0; k < K; ++k) acc += a[m * K + k] * w[n * K + k];
        ref[m * ldc + n] = acc;
      }
    compare_f32("matmul_f32", "bias ldc", g1, ref, 2e-5, 2e-5);
    check(bits_equal(g1, g2), "matmul_f32 determinism");
  }
  // embed_gather_bf16
  {
    const uint32_t rows = 6, dim = 8;
    auto table = h.quant_bf16(h.rand_f32(rows * dim));
    std::vector<int32_t> ids = {0, 5, 2, 2, 1, 3};
    auto tb = h.make(TtsHarness::to_bf16(table));
    std::vector<uint8_t> idb(ids.size() * 4);
    std::memcpy(idb.data(), ids.data(), idb.size());
    auto ib = h.make(idb);
    auto o1 = h.make_zero(rows * dim * 2);
    auto o2 = h.make_zero(rows * dim * 2);
    h.ok(ops.embed_gather_bf16(tb->buf(), 0, ib->buf(), 0, o1->buf(), 0, rows,
                               dim),
         "embed_gather_bf16");
    h.ok(ops.embed_gather_bf16(tb->buf(), 0, ib->buf(), 0, o2->buf(), 0, rows,
                               dim),
         "embed_gather_bf16 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*o1, rows * dim, g1, "embed_gather_bf16");
    h.dl_bf16(*o2, rows * dim, g2, "embed_gather_bf16 2");
    std::vector<float> ref(rows * dim);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t d = 0; d < dim; ++d)
        ref[r * dim + d] = table[size_t(ids[r]) * dim + d];
    compare_f32("embed_gather_bf16", "rows=6 dim=8", g1, ref, 1e-7, 0.0);
    check(bits_equal(g1, g2), "embed_gather_bf16 determinism");
  }
  // codebook_lookup with trail and offsets.
  {
    const uint32_t dim = 6, cb_rows = 4;
    auto tables = h.quant_bf16(h.rand_f32(16 * cb_rows * dim));
    std::vector<int32_t> codes = {0, 3, 1, 2, 3, 0, 1, 3,
                                  2, 0, 3, 1, 2, 1, 0, 3};
    std::vector<uint8_t> cdb(codes.size() * 4);
    std::memcpy(cdb.data(), codes.data(), cdb.size());
    auto trail = h.quant_bf16(h.rand_f32(dim));
    std::vector<uint8_t> trail_pad(4, 0);
    auto trail_bytes = TtsHarness::to_bf16(trail);
    trail_pad.insert(trail_pad.end(), trail_bytes.begin(), trail_bytes.end());
    auto tb = h.make(TtsHarness::to_bf16(tables));
    auto cb = h.make(cdb);
    auto trb = h.make(trail_pad);
    const uint32_t out_off = 2;
    auto o1 = h.make_zero((out_off + dim) * 2);
    auto o2 = h.make_zero((out_off + dim) * 2);
    h.ok(ops.codebook_lookup(tb->buf(), cb->buf(), trb->buf(), o1->buf(), dim,
                             true, 0, 2, out_off, cb_rows),
         "codebook_lookup");
    h.ok(ops.codebook_lookup(tb->buf(), cb->buf(), trb->buf(), o2->buf(), dim,
                             true, 0, 2, out_off, cb_rows),
         "codebook_lookup 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*o1, out_off + dim, g1, "codebook_lookup");
    h.dl_bf16(*o2, out_off + dim, g2, "codebook_lookup 2");
    std::vector<float> ref(out_off + dim, 0.0f);
    for (uint32_t d = 0; d < dim; ++d) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < 16; ++i) {
        uint32_t row = i * cb_rows + uint32_t(codes[i]);
        acc += tables[row * dim + d];
      }
      float hval = TtsHarness::bfq(acc);
      hval = TtsHarness::bfq(hval + trail[d]);
      ref[out_off + d] = hval;
    }
    compare_f32("codebook_lookup", "trail offsets", g1, ref, 1e-6, 0.0);
    check(bits_equal(g1, g2), "codebook_lookup determinism");
    // no-trail variant
    auto o3 = h.make_zero((out_off + dim) * 2);
    h.ok(ops.codebook_lookup(tb->buf(), cb->buf(), nullptr, o3->buf(), dim,
                             false, 0, 0, out_off, cb_rows),
         "codebook_lookup no trail");
    std::vector<float> g3;
    h.dl_bf16(*o3, out_off + dim, g3, "codebook_lookup no trail");
    std::vector<float> ref3(out_off + dim, 0.0f);
    for (uint32_t d = 0; d < dim; ++d) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < 16; ++i) {
        uint32_t row = i * cb_rows + uint32_t(codes[i]);
        acc += tables[row * dim + d];
      }
      ref3[out_off + d] = TtsHarness::bfq(acc);
    }
    compare_f32("codebook_lookup", "no trail", g3, ref3, 1e-6, 0.0);
  }
  // quantizer_sum (16 codebooks x 2048 rows x 256, FP32)
  {
    const uint32_t T = 2;
    std::vector<int32_t> codes(16 * T, -1);
    codes[0 * T + 0] = 3;    // first codebook row
    codes[1 * T + 0] = 7;
    codes[2 * T + 0] = 2047;
    codes[5 * T + 0] = 19;
    codes[15 * T + 0] = 100;
    codes[0 * T + 1] = -1;   // invalid first code
    codes[3 * T + 1] = 12;
    codes[4 * T + 1] = 0;
    codes[15 * T + 1] = 2046;
    std::vector<float> cb(size_t(16) * 2048 * 256, 0.0f);
    for (uint32_t q = 0; q < 16; ++q)
      for (uint32_t t = 0; t < T; ++t) {
        int32_t c = codes[q * T + t];
        if (c < 0) continue;
        size_t base = (size_t(q) * 2048 + size_t(c)) * 256;
        for (uint32_t d = 0; d < 256; ++d) cb[base + d] = h.rnd();
      }
    std::vector<uint8_t> cdb(codes.size() * 4);
    std::memcpy(cdb.data(), codes.data(), cdb.size());
    auto cbb = h.make(TtsHarness::to_f32(cb));
    auto cdbuf = h.make(cdb);
    auto first1 = h.make_zero(T * 256 * 4);
    auto rest1 = h.make_zero(T * 256 * 4);
    auto first2 = h.make_zero(T * 256 * 4);
    auto rest2 = h.make_zero(T * 256 * 4);
    h.ok(ops.quantizer_sum(cbb->buf(), cdbuf->buf(), first1->buf(), rest1->buf(),
                           T, 0, 0, 0),
         "quantizer_sum");
    h.ok(ops.quantizer_sum(cbb->buf(), cdbuf->buf(), first2->buf(), rest2->buf(),
                           T, 0, 0, 0),
         "quantizer_sum 2");
    std::vector<float> f1, f2, r1, r2;
    h.dl_f32(*first1, T * 256, f1, "quantizer_sum first");
    h.dl_f32(*rest1, T * 256, r1, "quantizer_sum rest");
    h.dl_f32(*first2, T * 256, f2, "quantizer_sum first 2");
    h.dl_f32(*rest2, T * 256, r2, "quantizer_sum rest 2");
    std::vector<float> ref_first(T * 256, 0.0f), ref_rest(T * 256, 0.0f);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t d = 0; d < 256; ++d) {
        int32_t c0 = codes[0 * T + t];
        if (c0 >= 0)
          ref_first[t * 256 + d] = cb[(size_t(c0)) * 256 + d];
        float acc = 0.0f;
        for (uint32_t q = 1; q < 16; ++q) {
          int32_t c = codes[q * T + t];
          if (c >= 0)
            acc += cb[(size_t(q) * 2048 + size_t(c)) * 256 + d];
        }
        ref_rest[t * 256 + d] = acc;
      }
    compare_f32("quantizer_sum", "first", f1, ref_first, 1e-5, 1e-6);
    compare_f32("quantizer_sum", "rest", r1, ref_rest, 1e-4, 1e-5);
    check(bits_equal(f1, f2) && bits_equal(r1, r2),
          "quantizer_sum determinism");
  }
}

void test_tts_conv_vocoder(TtsHarness& h) {
  auto& ops = h.ops;
  // snake activation
  {
    const uint32_t n = 10, dim = 5;
    auto xf = h.rand_f32(n, -2.0f, 2.0f);
    auto alpha = h.rand_f32(dim, 0.2f, 2.0f);
    auto beta = h.rand_f32(dim, 0.2f, 2.0f);
    auto xb = h.make(TtsHarness::to_f32(xf));
    auto ab = h.make(TtsHarness::to_f32(alpha));
    auto bb = h.make(TtsHarness::to_f32(beta));
    auto o1 = h.make_zero(n * 4);
    auto o2 = h.make_zero(n * 4);
    h.ok(ops.snake(xb->buf(), ab->buf(), bb->buf(), o1->buf(), n, dim),
         "snake");
    h.ok(ops.snake(xb->buf(), ab->buf(), bb->buf(), o2->buf(), n, dim),
         "snake 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, n, g1, "snake");
    h.dl_f32(*o2, n, g2, "snake 2");
    std::vector<float> ref(n);
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t c = i % dim;
      float s = std::sin(xf[i] * alpha[c]);
      ref[i] = xf[i] + (1.0f / (beta[c] + 1e-9f)) * (s * s);
    }
    compare_f32("snake", "n=10 dim=5", g1, ref, 1e-4, 1e-5);
    check(bits_equal(g1, g2), "snake determinism");
  }
  // conv_im2col with offsets
  {
    const uint32_t T = 5, Cin = 2, K = 3, dil = 2, t0 = 1, band = 3;
    const uint32_t x_off = 2, col_off = 4;
    std::vector<float> xf(x_off + T * Cin);
    for (auto& v : xf) v = h.rnd();
    std::vector<float> x_payload(xf.begin() + x_off, xf.end());
    auto xb = h.make(TtsHarness::to_f32(xf));
    const size_t col_n = col_off + band * K * Cin;
    auto c1 = h.make_zero(col_n * 4);
    auto c2 = h.make_zero(col_n * 4);
    h.ok(ops.conv_im2col(xb->buf(), c1->buf(), t0, band, T, Cin, K, dil, x_off,
                         col_off),
         "conv_im2col");
    h.ok(ops.conv_im2col(xb->buf(), c2->buf(), t0, band, T, Cin, K, dil, x_off,
                         col_off),
         "conv_im2col 2");
    std::vector<float> g1, g2;
    h.dl_f32(*c1, col_n, g1, "conv_im2col");
    h.dl_f32(*c2, col_n, g2, "conv_im2col 2");
    std::vector<float> ref(col_n, 0.0f);
    for (uint32_t m = 0; m < band; ++m)
      for (uint32_t kk = 0; kk < K; ++kk)
        for (uint32_t ic = 0; ic < Cin; ++ic) {
          int src = int(t0 + m) + (int(kk) - int(K - 1u)) * int(dil);
          float v = 0.0f;
          if (src >= 0 && uint32_t(src) < T)
            v = x_payload[size_t(src) * Cin + ic];
          ref[col_off + (m * K + kk) * Cin + ic] = v;
        }
    compare_f32("conv_im2col", "T=5 K=3 dil=2", g1, ref, 1e-7, 0.0);
    check(bits_equal(g1, g2), "conv_im2col determinism");
  }
  // conv_depthwise causal
  {
    const uint32_t T = 6, C = 3, K = 4;
    auto xf = h.rand_f32(T * C);
    auto wf = h.rand_f32(C * K);
    auto bf = h.rand_f32(C);
    auto xb = h.make(TtsHarness::to_f32(xf));
    auto wb = h.make(TtsHarness::to_f32(wf));
    auto bb = h.make(TtsHarness::to_f32(bf));
    auto o1 = h.make_zero(T * C * 4);
    auto o2 = h.make_zero(T * C * 4);
    h.ok(ops.conv_depthwise(xb->buf(), wb->buf(), bb->buf(), o1->buf(), T, C,
                            K),
         "conv_depthwise");
    h.ok(ops.conv_depthwise(xb->buf(), wb->buf(), bb->buf(), o2->buf(), T, C,
                            K),
         "conv_depthwise 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, T * C, g1, "conv_depthwise");
    h.dl_f32(*o2, T * C, g2, "conv_depthwise 2");
    std::vector<float> ref(T * C);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t c = 0; c < C; ++c) {
        float acc = bf[c];
        for (uint32_t k = 0; k < K; ++k) {
          int src = int(t) + int(k) - int(K - 1u);
          if (src >= 0)
            acc += xf[size_t(src) * C + c] * wf[c * K + k];
        }
        ref[t * C + c] = acc;
      }
    compare_f32("conv_depthwise", "T=6 C=3 K=4", g1, ref, 1e-5, 1e-6);
    check(bits_equal(g1, g2), "conv_depthwise determinism");
  }
  // transconv_prepare with offsets
  {
    const uint32_t T = 5, Cin = 2, M = 3, band = 4, q0 = 1;
    const uint32_t x_off = 1, a_off = 2;
    std::vector<float> xf(x_off + T * Cin);
    for (auto& v : xf) v = h.rnd();
    std::vector<float> x_payload(xf.begin() + x_off, xf.end());
    auto xb = h.make(TtsHarness::to_f32(xf));
    const size_t a_n = a_off + band * M * Cin;
    auto a1 = h.make_zero(a_n * 4);
    auto a2 = h.make_zero(a_n * 4);
    h.ok(ops.transconv_prepare(xb->buf(), a1->buf(), q0, band, T, Cin, M, x_off,
                               a_off),
         "transconv_prepare");
    h.ok(ops.transconv_prepare(xb->buf(), a2->buf(), q0, band, T, Cin, M, x_off,
                               a_off),
         "transconv_prepare 2");
    std::vector<float> g1, g2;
    h.dl_f32(*a1, a_n, g1, "transconv_prepare");
    h.dl_f32(*a2, a_n, g2, "transconv_prepare 2");
    std::vector<float> ref(a_n, 0.0f);
    for (uint32_t row = 0; row < band; ++row)
      for (uint32_t m = 0; m < M; ++m)
        for (uint32_t ic = 0; ic < Cin; ++ic) {
          int src = int(q0 + row) - int(m);
          float v = 0.0f;
          if (src >= 0 && uint32_t(src) < T)
            v = x_payload[size_t(src) * Cin + ic];
          ref[a_off + (row * M + m) * Cin + ic] = v;
        }
    compare_f32("transconv_prepare", "T=5 M=3", g1, ref, 1e-7, 0.0);
    check(bits_equal(g1, g2), "transconv_prepare determinism");
  }
  // conv1d: causal, grouped/dilated/strided, same padding.
  auto run_conv1d = [&](const char* label, uint32_t T_in, uint32_t T_out,
                        uint32_t Cin, uint32_t Cout, uint32_t K,
                        uint32_t stride, uint32_t dilation, uint32_t groups,
                        uint32_t pad_mode, int32_t pad_left, int32_t pad_right,
                        bool has_bias) {
    auto xf = h.rand_f32(T_in * Cin);
    auto wf = h.rand_f32(Cout * (Cin / groups) * K);
    auto bf = h.rand_f32(Cout);
    auto xb = h.make(TtsHarness::to_f32(xf));
    auto wb = h.make(TtsHarness::to_f32(wf));
    auto bb = h.make(TtsHarness::to_f32(bf));
    const size_t out_n = T_out * Cout;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    h.ok(ops.conv1d(xb->buf(), wb->buf(), has_bias ? bb->buf() : nullptr,
                    o1->buf(), T_in, T_out, Cin, Cout, K, stride, dilation,
                    groups, pad_mode, pad_left, pad_right, has_bias),
         label);
    h.ok(ops.conv1d(xb->buf(), wb->buf(), has_bias ? bb->buf() : nullptr,
                    o2->buf(), T_in, T_out, Cin, Cout, K, stride, dilation,
                    groups, pad_mode, pad_left, pad_right, has_bias),
         label);
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, label);
    h.dl_f32(*o2, out_n, g2, label);
    std::vector<float> ref(out_n, 0.0f);
    int32_t pl = pad_left;
    if (pad_mode == 1) pl = int32_t((K - 1u) * dilation);
    else if (pad_mode == 2) pl = int32_t(((K - 1u) * dilation) / 2u);
    uint32_t cin_g = Cin / groups, cout_g = Cout / groups;
    for (uint32_t t = 0; t < T_out; ++t)
      for (uint32_t oc = 0; oc < Cout; ++oc) {
        uint32_t g = oc / cout_g;
        float acc = has_bias ? bf[oc] : 0.0f;
        for (uint32_t icg = 0; icg < cin_g; ++icg) {
          uint32_t ic = g * cin_g + icg;
          uint32_t wbase = (oc * cin_g + icg) * K;
          for (uint32_t k = 0; k < K; ++k) {
            int im = int(t * stride) + int(k * dilation) - pl;
            if (im >= 0 && im < int(T_in))
              acc += xf[size_t(im) * Cin + ic] * wf[wbase + k];
          }
        }
        ref[t * Cout + oc] = acc;
      }
    compare_f32("conv1d", label, g1, ref, 2e-5, 2e-5);
    check(bits_equal(g1, g2), std::string("conv1d ") + label + " determinism");
  };
  run_conv1d("causal", 5, 5, 3, 2, 3, 1, 1, 1, 1, 0, 0, true);
  run_conv1d("grouped dilated strided", 7, 6, 4, 4, 3, 2, 2, 2, 0, 1, 1, true);
  run_conv1d("same no bias", 4, 4, 2, 3, 5, 1, 1, 1, 2, 0, 0, false);
  // conv_transpose1d
  auto run_transconv = [&](const char* label, uint32_t T_in, uint32_t T_out,
                           uint32_t Cin, uint32_t Cout, uint32_t K,
                           uint32_t stride, uint32_t dilation,
                           uint32_t padding, uint32_t groups, bool has_bias) {
    auto xf = h.rand_f32(T_in * Cin);
    auto wf = h.rand_f32(Cin * (Cout / groups) * K);
    auto bf = h.rand_f32(Cout);
    auto xb = h.make(TtsHarness::to_f32(xf));
    auto wb = h.make(TtsHarness::to_f32(wf));
    auto bb = h.make(TtsHarness::to_f32(bf));
    const size_t out_n = T_out * Cout;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    h.ok(ops.conv_transpose1d(xb->buf(), wb->buf(),
                              has_bias ? bb->buf() : nullptr, o1->buf(), T_in,
                              T_out, Cin, Cout, K, stride, dilation, padding,
                              groups, has_bias),
         label);
    h.ok(ops.conv_transpose1d(xb->buf(), wb->buf(),
                              has_bias ? bb->buf() : nullptr, o2->buf(), T_in,
                              T_out, Cin, Cout, K, stride, dilation, padding,
                              groups, has_bias),
         label);
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, label);
    h.dl_f32(*o2, out_n, g2, label);
    std::vector<float> ref(out_n, 0.0f);
    uint32_t cin_g = Cin / groups, cout_g = Cout / groups;
    for (uint32_t t = 0; t < T_out; ++t)
      for (uint32_t oc = 0; oc < Cout; ++oc) {
        uint32_t g = oc / cout_g, ocg = oc % cout_g;
        float acc = has_bias ? bf[oc] : 0.0f;
        for (uint32_t ig = 0; ig < cin_g; ++ig) {
          uint32_t ic = g * cin_g + ig;
          uint32_t wbase = (ic * cout_g + ocg) * K;
          for (uint32_t k = 0; k < K; ++k) {
            int pos = int(t) + int(padding) - int(k * dilation);
            if (pos >= 0 && (pos % int(stride)) == 0) {
              int i = pos / int(stride);
              if (i < int(T_in))
                acc += xf[size_t(i) * Cin + ic] * wf[wbase + k];
            }
          }
        }
        ref[t * Cout + oc] = acc;
      }
    compare_f32("conv_transpose1d", label, g1, ref, 2e-5, 2e-5);
    check(bits_equal(g1, g2),
          std::string("conv_transpose1d ") + label + " determinism");
  };
  run_transconv("stride2 pad1 bias", 3, 6, 2, 3, 4, 2, 1, 1, 1, true);
  run_transconv("grouped no bias", 4, 8, 4, 4, 3, 2, 1, 1, 2, false);
  // upsample4_linear (BF16 input, F32 output)
  {
    const uint32_t in_tokens = 3, channels = 2;
    auto xf = h.quant_bf16(h.rand_f32(in_tokens * channels));
    auto xb = h.make(TtsHarness::to_bf16(xf));
    const uint32_t out_n = in_tokens * 4 * channels;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    h.ok(ops.upsample4_linear(xb->buf(), o1->buf(), in_tokens, channels),
         "upsample4_linear");
    h.ok(ops.upsample4_linear(xb->buf(), o2->buf(), in_tokens, channels),
         "upsample4_linear 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, "upsample4_linear");
    h.dl_f32(*o2, out_n, g2, "upsample4_linear 2");
    std::vector<float> ref(out_n);
    const float maxpos = float(in_tokens - 1u);
    for (uint32_t idx = 0; idx < out_n; ++idx) {
      uint32_t c = idx % channels;
      uint32_t j = idx / channels;
      float real = (float(j) + 0.5f) * 0.25f - 0.5f;
      if (real < 0.0f) real = 0.0f;
      if (real > maxpos) real = maxpos;
      uint32_t l = uint32_t(std::floor(real));
      uint32_t r = (l + 1u < in_tokens) ? (l + 1u) : (in_tokens - 1u);
      if (l >= in_tokens) l = in_tokens - 1u;
      float lam = real - float(l);
      float x0 = xf[l * channels + c];
      float x1 = xf[r * channels + c];
      ref[idx] = (1.0f - lam) * x0 + lam * x1;
    }
    compare_f32("upsample4_linear", "3x2", g1, ref, 1e-6, 0.0);
    check(bits_equal(g1, g2), "upsample4_linear determinism");
  }
  // cfg_euler_update (BF16 in place on y)
  {
    const uint32_t dim = 10;
    auto pred = h.quant_bf16(h.rand_f32(2 * dim));
    auto y0 = h.quant_bf16(h.rand_f32(dim));
    auto pb = h.make(TtsHarness::to_bf16(pred));
    auto yb1 = h.make(TtsHarness::to_bf16(y0));
    auto yb2 = h.make(TtsHarness::to_bf16(y0));
    const float dt = 0.25f, cfg_scale = 1.5f;
    h.ok(ops.cfg_euler_update(pb->buf(), yb1->buf(), dim, dt, cfg_scale),
         "cfg_euler_update");
    h.ok(ops.cfg_euler_update(pb->buf(), yb2->buf(), dim, dt, cfg_scale),
         "cfg_euler_update 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*yb1, dim, g1, "cfg_euler_update");
    h.dl_bf16(*yb2, dim, g2, "cfg_euler_update 2");
    std::vector<float> ref(dim);
    for (uint32_t i = 0; i < dim; ++i) {
      float pv = pred[i], nv = pred[dim + i], yv = y0[i];
      float d = TtsHarness::bfq(pv - nv);
      float dcfg = TtsHarness::bfq(d * cfg_scale);
      float fn = TtsHarness::bfq(pv + dcfg);
      float prod = TtsHarness::bfq(fn * dt);
      ref[i] = TtsHarness::bfq(yv + prod);
    }
    compare_f32("cfg_euler_update", "dim=10", g1, ref, 1e-6, 0.0);
    check(bits_equal(g1, g2), "cfg_euler_update determinism");
  }
  // leaky_relu with offsets
  {
    const uint32_t n = 17, x_off = 2, out_off = 3;
    std::vector<float> xf(x_off + n);
    for (auto& v : xf) v = h.rnd();
    auto xb = h.make(TtsHarness::to_f32(xf));
    const size_t out_n = out_off + n;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    const float slope = 0.1f;
    h.ok(ops.leaky_relu(xb->buf(), o1->buf(), n, x_off, out_off, slope),
         "leaky_relu");
    h.ok(ops.leaky_relu(xb->buf(), o2->buf(), n, x_off, out_off, slope),
         "leaky_relu 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, "leaky_relu");
    h.dl_f32(*o2, out_n, g2, "leaky_relu 2");
    std::vector<float> ref(out_n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
      float v = xf[x_off + i];
      ref[out_off + i] = (v < 0.0f) ? (v * slope) : v;
    }
    compare_f32("leaky_relu", "offsets", g1, ref, 1e-7, 0.0);
    check(bits_equal(g1, g2), "leaky_relu determinism");
  }
  // clamp_f32 in place with offset
  {
    const uint32_t n = 10, x_off = 2;
    std::vector<float> xf(x_off + n);
    for (auto& v : xf) v = h.rnd(-2.0f, 2.0f);
    auto x1 = h.make(TtsHarness::to_f32(xf));
    auto x2 = h.make(TtsHarness::to_f32(xf));
    h.ok(ops.clamp_f32(x1->buf(), n, x_off, -1.0f, 1.0f), "clamp_f32");
    h.ok(ops.clamp_f32(x2->buf(), n, x_off, -1.0f, 1.0f), "clamp_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*x1, x_off + n, g1, "clamp_f32");
    h.dl_f32(*x2, x_off + n, g2, "clamp_f32 2");
    std::vector<float> ref = xf;
    for (uint32_t i = 0; i < n; ++i) {
      float& v = ref[x_off + i];
      if (v < -1.0f) v = -1.0f;
      if (v > 1.0f) v = 1.0f;
    }
    compare_f32("clamp_f32", "offset", g1, ref, 1e-7, 0.0);
    check(bits_equal(g1, g2), "clamp_f32 determinism");
  }
  // tanh_f32 with offsets
  {
    const uint32_t n = 13, x_off = 1, out_off = 2;
    std::vector<float> xf(x_off + n);
    for (auto& v : xf) v = h.rnd(-3.0f, 3.0f);
    auto xb = h.make(TtsHarness::to_f32(xf));
    const size_t out_n = out_off + n;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    h.ok(ops.tanh_f32(xb->buf(), o1->buf(), n, x_off, out_off), "tanh_f32");
    h.ok(ops.tanh_f32(xb->buf(), o2->buf(), n, x_off, out_off), "tanh_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, "tanh_f32");
    h.dl_f32(*o2, out_n, g2, "tanh_f32 2");
    std::vector<float> ref(out_n, 0.0f);
    for (uint32_t i = 0; i < n; ++i)
      ref[out_off + i] = std::tanh(xf[x_off + i]);
    compare_f32("tanh_f32", "offsets", g1, ref, 1e-5, 1e-5);
    check(bits_equal(g1, g2), "tanh_f32 determinism");
  }
}

void test_tts_norm_rope_attn(TtsHarness& h) {
  auto& ops = h.ops;
  const auto bfq = [](float x) { return TtsHarness::bfq(x); };
  // rope_bf16 modes 0, 1, 2 (half-split, in place)
  for (uint32_t mode = 0; mode < 3; ++mode) {
    const uint32_t tokens = 2, heads = 2, head_dim = 8;
    const uint32_t pos_start = 1;
    const float theta = 10000.0f;
    auto x0 = h.quant_bf16(h.rand_f32(tokens * heads * head_dim));
    auto xb1 = h.make(TtsHarness::to_bf16(x0));
    auto xb2 = h.make(TtsHarness::to_bf16(x0));
    char label[48];
    std::snprintf(label, sizeof(label), "mode=%u", mode);
    h.ok(ops.rope_bf16(xb1->buf(), nullptr, tokens, heads, head_dim, pos_start,
                       theta, mode),
         (std::string("rope_bf16 ") + label).c_str());
    h.ok(ops.rope_bf16(xb2->buf(), nullptr, tokens, heads, head_dim, pos_start,
                       theta, mode),
         (std::string("rope_bf16 ") + label + " 2").c_str());
    std::vector<float> g1, g2;
    h.dl_bf16(*xb1, tokens * heads * head_dim, g1, "rope_bf16");
    h.dl_bf16(*xb2, tokens * heads * head_dim, g2, "rope_bf16 2");
    auto ref = x0;
    const uint32_t half_d = head_dim / 2;
    for (uint32_t t = 0; t < tokens; ++t)
      for (uint32_t hh = 0; hh < heads; ++hh) {
        uint32_t base = (t * heads + hh) * head_dim;
        int pos = int(pos_start + t);
        for (uint32_t pp = 0; pp < half_d / 2; ++pp) {
          uint32_t i0 = 2 * pp, i1 = i0 + 1;
          float xa0 = x0[base + i0], xa1 = x0[base + i1];
          float xb0 = x0[base + i0 + half_d], xb1 = x0[base + i1 + half_d];
          float inv0 = 1.0f / std::pow(theta, float(2 * i0) / float(head_dim));
          float inv1 = 1.0f / std::pow(theta, float(2 * i1) / float(head_dim));
          if (mode == 0 || mode == 2) {
            inv0 = bfq(inv0);
            inv1 = bfq(inv1);
          }
          float ang0 = float(pos) * inv0;
          float ang1 = float(pos) * inv1;
          if (mode == 2) {
            float co0 = std::cos(ang0), si0 = std::sin(ang0);
            float co1 = std::cos(ang1), si1 = std::sin(ang1);
            ref[base + i0] = bfq(xa0 * co0 + (-xb0) * si0);
            ref[base + i0 + half_d] = bfq(xb0 * co0 + xa0 * si0);
            ref[base + i1] = bfq(xa1 * co1 + (-xb1) * si1);
            ref[base + i1 + half_d] = bfq(xb1 * co1 + xa1 * si1);
          } else {
            float co0 = bfq(std::cos(ang0)), si0 = bfq(std::sin(ang0));
            float co1 = bfq(std::cos(ang1)), si1 = bfq(std::sin(ang1));
            float mi1 = bfq(xa0 * co0), mi2 = bfq(-xb0 * si0);
            float mj1 = bfq(xb0 * co0), mj2 = bfq(xa0 * si0);
            float ni1 = bfq(xa1 * co1), ni2 = bfq(-xb1 * si1);
            float nj1 = bfq(xb1 * co1), nj2 = bfq(xa1 * si1);
            ref[base + i0] = bfq(mi1 + mi2);
            ref[base + i0 + half_d] = bfq(mj1 + mj2);
            ref[base + i1] = bfq(ni1 + ni2);
            ref[base + i1 + half_d] = bfq(nj1 + nj2);
          }
        }
      }
    compare_f32("rope_bf16", label, g1, ref, 0.02, 0.01);
    check(bits_equal(g1, g2),
          std::string("rope_bf16 ") + label + " determinism");
  }
  // rope_bf16 mode 3 (interleaved, batched, BF16 inv table with offset)
  {
    const uint32_t batch = 2, tokens = 2, heads = 2, head_dim = 8;
    const uint32_t pos_start = 1, inv_off = 2;
    const float theta = 10000.0f;
    auto x0 = h.quant_bf16(h.rand_f32(batch * tokens * heads * head_dim));
    std::vector<float> inv_raw(inv_off + head_dim / 2, 0.0f);
    for (uint32_t i = 0; i < head_dim / 2; ++i)
      inv_raw[inv_off + i] = 1.0f / std::pow(theta, float(2 * i) / head_dim);
    inv_raw = h.quant_bf16(inv_raw);
    auto xb1 = h.make(TtsHarness::to_bf16(x0));
    auto xb2 = h.make(TtsHarness::to_bf16(x0));
    auto invb = h.make(TtsHarness::to_bf16(inv_raw));
    h.ok(ops.rope_bf16(xb1->buf(), invb->buf(), tokens, heads, head_dim,
                       pos_start, theta, 3, 0, inv_off, batch),
         "rope_bf16 mode=3");
    h.ok(ops.rope_bf16(xb2->buf(), invb->buf(), tokens, heads, head_dim,
                       pos_start, theta, 3, 0, inv_off, batch),
         "rope_bf16 mode=3 2");
    std::vector<float> g1, g2;
    h.dl_bf16(*xb1, batch * tokens * heads * head_dim, g1, "rope_bf16 mode=3");
    h.dl_bf16(*xb2, batch * tokens * heads * head_dim, g2,
              "rope_bf16 mode=3 2");
    auto ref = x0;
    for (uint32_t b = 0; b < batch; ++b)
      for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t hh = 0; hh < heads; ++hh) {
          uint32_t base =
              ((b * tokens + t) * heads + hh) * head_dim;
          int pos = int(pos_start + t);
          for (uint32_t i = 0; i < head_dim / 2; ++i) {
            float tval = bfq(float(pos));
            float inv = inv_raw[inv_off + i];
            float freq = bfq(tval * inv);
            float co = bfq(std::cos(freq));
            float si = bfq(std::sin(freq));
            float x0v = x0[base + 2 * i], x1v = x0[base + 2 * i + 1];
            float a0 = bfq(x0v * co), b0 = bfq(-x1v * si);
            float a1 = bfq(x1v * co), b1 = bfq(x0v * si);
            ref[base + 2 * i] = bfq(a0 + b0);
            ref[base + 2 * i + 1] = bfq(a1 + b1);
          }
        }
    compare_f32("rope_bf16", "mode=3", g1, ref, 0.02, 0.01);
    check(bits_equal(g1, g2), "rope_bf16 mode=3 determinism");
  }
  // rope_f32 in place
  {
    const uint32_t tokens = 2, heads = 2, head_dim = 8, pos_start = 3;
    const float theta = 10000.0f;
    auto x0 = h.rand_f32(tokens * heads * head_dim);
    auto x1 = h.make(TtsHarness::to_f32(x0));
    auto x2 = h.make(TtsHarness::to_f32(x0));
    h.ok(ops.rope_f32(x1->buf(), tokens, heads, head_dim, pos_start, theta),
         "rope_f32");
    h.ok(ops.rope_f32(x2->buf(), tokens, heads, head_dim, pos_start, theta),
         "rope_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*x1, tokens * heads * head_dim, g1, "rope_f32");
    h.dl_f32(*x2, tokens * heads * head_dim, g2, "rope_f32 2");
    auto ref = x0;
    const uint32_t half_d = head_dim / 2;
    for (uint32_t t = 0; t < tokens; ++t)
      for (uint32_t hh = 0; hh < heads; ++hh) {
        uint32_t base = (t * heads + hh) * head_dim;
        int pos = int(pos_start + t);
        for (uint32_t i = 0; i < half_d; ++i) {
          float inv =
              1.0f / std::pow(theta, float(2 * i) / float(head_dim));
          float ang = float(pos) * inv;
          float co = std::cos(ang), si = std::sin(ang);
          float xa = x0[base + i], xb = x0[base + i + half_d];
          ref[base + i] = xa * co - xb * si;
          ref[base + i + half_d] = xb * co + xa * si;
        }
      }
    compare_f32("rope_f32", "tokens=2 heads=2", g1, ref, 1e-5, 1e-5);
    check(bits_equal(g1, g2), "rope_f32 determinism");
  }
  // attention_bf16: cached (flags 1/5), batched DiT (flags 2), window (flags 0)
  auto run_attn_bf16 = [&](const char* label, uint32_t tokens,
                           uint32_t q_heads, uint32_t kv_heads,
                           uint32_t head_dim, uint32_t past, uint32_t batch,
                           uint32_t window, uint32_t flags, float scale,
                           uint32_t max_keys) {
    bool cached = (flags & 1u) != 0u;
    bool batched = (flags & 2u) != 0u;
    bool bf16q = (flags & 4u) != 0u;
    size_t q_rows = (batched ? batch * tokens : tokens) * q_heads * head_dim;
    size_t kv_rows =
        (cached ? (past + tokens)
                : (batched ? batch * tokens : tokens)) *
        kv_heads * head_dim;
    auto q = h.quant_bf16(h.rand_f32(q_rows));
    auto k = h.quant_bf16(h.rand_f32(kv_rows));
    auto v = h.quant_bf16(h.rand_f32(kv_rows));
    auto qb = h.make(TtsHarness::to_bf16(q));
    auto kb = h.make(TtsHarness::to_bf16(k));
    auto vb = h.make(TtsHarness::to_bf16(v));
    size_t out_n = q_rows;
    size_t scores_n = size_t(tokens) * q_heads * batch * max_keys;
    auto o1 = h.make_zero(out_n * 2);
    auto o2 = h.make_zero(out_n * 2);
    auto s1 = h.make_zero(scores_n * 4);
    auto s2 = h.make_zero(scores_n * 4);
    h.ok(ops.attention_bf16(qb->buf(), kb->buf(), vb->buf(), o1->buf(),
                            s1->buf(), tokens, q_heads, kv_heads, head_dim,
                            past, batch, window, flags, scale, max_keys),
         label);
    h.ok(ops.attention_bf16(qb->buf(), kb->buf(), vb->buf(), o2->buf(),
                            s2->buf(), tokens, q_heads, kv_heads, head_dim,
                            past, batch, window, flags, scale, max_keys),
         label);
    std::vector<float> g1, g2;
    h.dl_bf16(*o1, out_n, g1, label);
    h.dl_bf16(*o2, out_n, g2, label);
    std::vector<float> ref(out_n, 0.0f);
    const uint32_t group = q_heads / kv_heads;
    for (uint32_t b = 0; b < batch; ++b)
      for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t hh = 0; hh < q_heads; ++hh) {
          uint32_t kvh = hh / group;
          int start, allowed;
          if (cached) {
            start = 0;
            allowed = int(past) + int(t);
          } else if (batched) {
            start = 0;
            allowed = int(tokens) - 1;
          } else {
            start = (window > 0u && int(t) >= int(window))
                        ? (int(t) - int(window) + 1)
                        : 0;
            allowed = int(t);
          }
          int count = allowed - start + 1;
          uint32_t qbase =
              batched ? ((b * tokens + t) * q_heads + hh) * head_dim
                      : ((t * q_heads + hh) * head_dim);
          std::vector<float> sc(count);
          std::vector<float> p(count);
          for (int j = start; j <= allowed; ++j) {
            uint32_t kbase =
                batched ? ((b * tokens + uint32_t(j)) * kv_heads + kvh) *
                              head_dim
                        : (uint32_t(j) * kv_heads + kvh) * head_dim;
            float full = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d)
              full += q[qbase + d] * k[kbase + d];
            float s = full * scale;
            if (bf16q) {
              float sb = bfq(full);
              s = bfq(sb * scale);
            }
            sc[j - start] = s;
          }
          float maxv = -3.402823466e38f;
          for (int jj = 0; jj < count; ++jj)
            if (sc[jj] > maxv) maxv = sc[jj];
          float denom = 0.0f;
          for (int jj = 0; jj < count; ++jj)
            denom += std::exp(sc[jj] - maxv);
          for (int jj = 0; jj < count; ++jj) {
            float pv = std::exp(sc[jj] - maxv) / denom;
            if (bf16q) pv = bfq(pv);
            p[jj] = pv;
          }
          for (uint32_t d = 0; d < head_dim; ++d) {
            float a = 0.0f;
            for (int j = start; j <= allowed; ++j) {
              uint32_t vbase =
                  batched ? ((b * tokens + uint32_t(j)) * kv_heads + kvh) *
                                head_dim
                          : (uint32_t(j) * kv_heads + kvh) * head_dim;
              a += p[j - start] * v[vbase + d];
            }
            ref[qbase + d] = bfq(a);
          }
        }
    compare_f32("attention_bf16", label, g1, ref, 0.02, 0.01);
    check(bits_equal(g1, g2),
          std::string("attention_bf16 ") + label + " determinism");
  };
  run_attn_bf16("cached flags=1", 2, 2, 1, 8, 2, 1, 0, 1, 0.35355339f, 4);
  run_attn_bf16("cached flags=5", 2, 2, 1, 8, 2, 1, 0, 5, 0.35355339f, 4);
  run_attn_bf16("batched flags=2", 3, 2, 1, 8, 0, 2, 0, 2, 0.35355339f, 3);
  run_attn_bf16("window flags=0", 4, 1, 1, 8, 0, 1, 2, 0, 0.35355339f, 4);
  // attention_f32 with sliding window
  {
    const uint32_t tokens = 4, heads = 2, head_dim = 8, window = 3;
    const float scale = 0.35355339f;
    const uint32_t max_keys = 3;
    auto q = h.rand_f32(tokens * heads * head_dim);
    auto k = h.rand_f32(tokens * heads * head_dim);
    auto v = h.rand_f32(tokens * heads * head_dim);
    auto qb = h.make(TtsHarness::to_f32(q));
    auto kb = h.make(TtsHarness::to_f32(k));
    auto vb = h.make(TtsHarness::to_f32(v));
    const size_t out_n = tokens * heads * head_dim;
    const size_t scores_n = tokens * heads * max_keys;
    auto o1 = h.make_zero(out_n * 4);
    auto o2 = h.make_zero(out_n * 4);
    auto s1 = h.make_zero(scores_n * 4);
    auto s2 = h.make_zero(scores_n * 4);
    h.ok(ops.attention_f32(qb->buf(), kb->buf(), vb->buf(), o1->buf(),
                           s1->buf(), tokens, heads, head_dim, window, scale,
                           0, 0, 0, 0, 0, max_keys),
         "attention_f32");
    h.ok(ops.attention_f32(qb->buf(), kb->buf(), vb->buf(), o2->buf(),
                           s2->buf(), tokens, heads, head_dim, window, scale,
                           0, 0, 0, 0, 0, max_keys),
         "attention_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_n, g1, "attention_f32");
    h.dl_f32(*o2, out_n, g2, "attention_f32 2");
    std::vector<float> ref(out_n, 0.0f);
    for (uint32_t t = 0; t < tokens; ++t)
      for (uint32_t hh = 0; hh < heads; ++hh) {
        int start = (window > 0u && int(t) >= int(window))
                        ? (int(t) - int(window) + 1)
                        : 0;
        int allowed = int(t);
        int count = allowed - start + 1;
        uint32_t qbase = (t * heads + hh) * head_dim;
        std::vector<float> sc(count), p(count);
        for (int j = start; j <= allowed; ++j) {
          uint32_t kbase = (uint32_t(j) * heads + hh) * head_dim;
          float full = 0.0f;
          for (uint32_t d = 0; d < head_dim; ++d)
            full += q[qbase + d] * k[kbase + d];
          sc[j - start] = full * scale;
        }
        float maxv = -3.402823466e38f;
        for (int jj = 0; jj < count; ++jj)
          if (sc[jj] > maxv) maxv = sc[jj];
        float denom = 0.0f;
        for (int jj = 0; jj < count; ++jj)
          denom += std::exp(sc[jj] - maxv);
        for (int jj = 0; jj < count; ++jj)
          p[jj] = std::exp(sc[jj] - maxv) / denom;
        for (uint32_t d = 0; d < head_dim; ++d) {
          float a = 0.0f;
          for (int j = start; j <= allowed; ++j) {
            uint32_t vbase = (uint32_t(j) * heads + hh) * head_dim;
            a += p[j - start] * v[vbase + d];
          }
          ref[qbase + d] = a;
        }
        (void)qbase;
      }
    compare_f32("attention_f32", "window=3", g1, ref, 1e-4, 1e-5);
    check(bits_equal(g1, g2), "attention_f32 determinism");
  }
  // rmsnorm_bf16 modes 0..3
  for (uint32_t mode = 0; mode < 4; ++mode) {
    const uint32_t n_rows = 3, dim = 8;
    const float eps = 1e-5f;
    auto w = h.quant_bf16(h.rand_f32(dim));
    std::vector<float> x;
    std::unique_ptr<vk::TtsBuf> xb;
    if (mode <= 1) {
      x = h.quant_bf16(h.rand_f32(n_rows * dim));
      xb = h.make(TtsHarness::to_bf16(x));
    } else {
      x = h.rand_f32(n_rows * dim);
      xb = h.make(TtsHarness::to_f32(x));
    }
    auto wb = h.make(TtsHarness::to_bf16(w));
    const bool out_bf16 = mode <= 2;
    const size_t out_bytes = out_bf16 ? n_rows * dim * 2 : n_rows * dim * 4;
    auto o1 = h.make_zero(out_bytes);
    auto o2 = h.make_zero(out_bytes);
    char label[32];
    std::snprintf(label, sizeof(label), "mode=%u", mode);
    h.ok(ops.rmsnorm_bf16(xb->buf(), wb->buf(), o1->buf(), n_rows, dim, mode,
                          eps),
         (std::string("rmsnorm_bf16 ") + label).c_str());
    h.ok(ops.rmsnorm_bf16(xb->buf(), wb->buf(), o2->buf(), n_rows, dim, mode,
                          eps),
         (std::string("rmsnorm_bf16 ") + label + " 2").c_str());
    std::vector<float> g1, g2;
    if (out_bf16) {
      h.dl_bf16(*o1, n_rows * dim, g1, "rmsnorm_bf16");
      h.dl_bf16(*o2, n_rows * dim, g2, "rmsnorm_bf16 2");
    } else {
      h.dl_f32(*o1, n_rows * dim, g1, "rmsnorm_bf16");
      h.dl_f32(*o2, n_rows * dim, g2, "rmsnorm_bf16 2");
    }
    std::vector<float> ref(n_rows * dim, 0.0f);
    for (uint32_t r = 0; r < n_rows; ++r) {
      float sum = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) {
        float v = x[r * dim + i];
        sum += v * v;
      }
      float inv = 1.0f / std::sqrt(sum / float(dim) + eps);
      for (uint32_t i = 0; i < dim; ++i) {
        float v = x[r * dim + i] * inv;
        float wv = w[i];
        if (out_bf16) {
          if (mode == 0) {
            float hv = bfq(v);
            ref[r * dim + i] = bfq(hv * wv);
          } else {
            ref[r * dim + i] = bfq(v * wv);
          }
        } else {
          ref[r * dim + i] = v * wv;
        }
      }
    }
    if (out_bf16) {
      compare_f32("rmsnorm_bf16", label, g1, ref, 0.02, 0.01);
    } else {
      compare_f32("rmsnorm_bf16", label, g1, ref, 2e-4, 2e-4);
    }
    check(bits_equal(g1, g2),
          std::string("rmsnorm_bf16 ") + label + " determinism");
  }
  // rmsnorm_f32
  {
    const uint32_t n_rows = 2, dim = 8;
    const float eps = 1e-5f;
    auto x = h.rand_f32(n_rows * dim);
    auto w = h.rand_f32(dim);
    auto xb = h.make(TtsHarness::to_f32(x));
    auto wb = h.make(TtsHarness::to_f32(w));
    auto o1 = h.make_zero(n_rows * dim * 4);
    auto o2 = h.make_zero(n_rows * dim * 4);
    h.ok(ops.rmsnorm_f32(xb->buf(), wb->buf(), o1->buf(), n_rows, dim, eps),
         "rmsnorm_f32");
    h.ok(ops.rmsnorm_f32(xb->buf(), wb->buf(), o2->buf(), n_rows, dim, eps),
         "rmsnorm_f32 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, n_rows * dim, g1, "rmsnorm_f32");
    h.dl_f32(*o2, n_rows * dim, g2, "rmsnorm_f32 2");
    std::vector<float> ref(n_rows * dim, 0.0f);
    for (uint32_t r = 0; r < n_rows; ++r) {
      float sum = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) sum += x[r * dim + i] * x[r * dim + i];
      float inv = 1.0f / std::sqrt(sum / float(dim) + eps);
      for (uint32_t i = 0; i < dim; ++i)
        ref[r * dim + i] = w[i] * (x[r * dim + i] * inv);
    }
    compare_f32("rmsnorm_f32", "rows=2 dim=8", g1, ref, 1e-4, 1e-4);
    check(bits_equal(g1, g2), "rmsnorm_f32 determinism");
  }
  // layernorm
  {
    const uint32_t n_rows = 2, dim = 8;
    const float eps = 1e-5f;
    auto x = h.rand_f32(n_rows * dim);
    auto w = h.rand_f32(dim);
    auto b = h.rand_f32(dim);
    auto xb = h.make(TtsHarness::to_f32(x));
    auto wb = h.make(TtsHarness::to_f32(w));
    auto bb = h.make(TtsHarness::to_f32(b));
    auto o1 = h.make_zero(n_rows * dim * 4);
    auto o2 = h.make_zero(n_rows * dim * 4);
    h.ok(ops.layernorm(xb->buf(), wb->buf(), bb->buf(), o1->buf(), n_rows, dim,
                       eps),
         "layernorm");
    h.ok(ops.layernorm(xb->buf(), wb->buf(), bb->buf(), o2->buf(), n_rows, dim,
                       eps),
         "layernorm 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, n_rows * dim, g1, "layernorm");
    h.dl_f32(*o2, n_rows * dim, g2, "layernorm 2");
    std::vector<float> ref(n_rows * dim, 0.0f);
    for (uint32_t r = 0; r < n_rows; ++r) {
      float sum = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) sum += x[r * dim + i];
      float mean = sum / float(dim);
      float vs = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) {
        float d = x[r * dim + i] - mean;
        vs += d * d;
      }
      float inv = 1.0f / std::sqrt(vs / float(dim) + eps);
      for (uint32_t i = 0; i < dim; ++i)
        ref[r * dim + i] =
            (x[r * dim + i] - mean) * inv * w[i] + b[i];
    }
    compare_f32("layernorm", "rows=2 dim=8", g1, ref, 1e-4, 1e-4);
    check(bits_equal(g1, g2), "layernorm determinism");
  }
}

void test_tts_audio(TtsHarness& h) {
  auto& ops = h.ops;
  const auto bfq = [](float x) { return TtsHarness::bfq(x); };
  // head_spectrum: log-mag clamp at 100, BF16-rounded cos/sin, offsets.
  {
    const uint32_t frames = 2;
    const uint32_t head_off = 4;   // BF16 element offset
    const uint32_t spec_off = 8;   // float offset
    std::vector<float> logmag(frames * 1765);
    std::vector<float> phase(frames * 1765);
    for (size_t i = 0; i < logmag.size(); ++i) {
      logmag[i] = h.rnd(-1.0f, 4.0f);
      phase[i] = h.rnd(-3.14159f, 3.14159f);
    }
    // Force one bin over the clamp threshold with an exact phase (0) so the
    // test isolates clamping from trig rounding.
    logmag[17] = 10.0f;
    phase[17] = 0.0f;
    logmag = h.quant_bf16(logmag);
    phase = h.quant_bf16(phase);
    std::vector<float> head(frames * 3530, 0.0f);
    for (uint32_t f = 0; f < frames; ++f)
      for (uint32_t b = 0; b < 1765; ++b) {
        head[f * 3530 + b] = logmag[f * 1765 + b];
        head[f * 3530 + 1765 + b] = phase[f * 1765 + b];
      }
    std::vector<uint8_t> head_bytes(head_off * 2 + head.size() * 2, 0);
    {
      auto qb = TtsHarness::to_bf16(head);
      std::memcpy(head_bytes.data() + head_off * 2, qb.data(), qb.size());
    }
    auto hb = h.make(head_bytes);
    const size_t spec_words = spec_off + frames * 1765 * 2;
    const size_t spec_bytes = spec_words * 4;
    auto s1 = h.make_zero(spec_bytes);
    auto s2 = h.make_zero(spec_bytes);
    h.ok(ops.head_spectrum(hb->buf(), s1->buf(), frames, head_off, spec_off),
         "head_spectrum");
    h.ok(ops.head_spectrum(hb->buf(), s2->buf(), frames, head_off, spec_off),
         "head_spectrum 2");
    std::vector<float> g1, g2;
    h.dl_f32(*s1, spec_words, g1, "head_spectrum");
    h.dl_f32(*s2, spec_words, g2, "head_spectrum 2");
    std::vector<float> ref(spec_words, 0.0f);
    for (uint32_t f = 0; f < frames; ++f)
      for (uint32_t b = 0; b < 1765; ++b) {
        float mag = std::exp(logmag[f * 1765 + b]);
        if (mag > 100.0f) mag = 100.0f;
        float p = phase[f * 1765 + b];
        float co = bfq(std::cos(p));
        float si = bfq(std::sin(p));
        size_t o = spec_off + 2 * (size_t(f) * 1765 + b);
        ref[o] = mag * co;
        ref[o + 1] = mag * si;
      }
    compare_f32("head_spectrum", "frames=2 offsets", g1, ref, 1e-3, 5e-3);
    check(bits_equal(g1, g2), "head_spectrum determinism");
  }
  // audio_head_fft: two-stage N=3528 inverse real FFT (mode 0 then mode 1)
  // plus a direct DFT semantic check.
  {
    const uint32_t frames = 2;
    const int kTwComplex = 10633;
    const uint32_t tw_off = 8;    // float offset
    const uint32_t spec_off = 4;  // float offset
    const uint32_t tmp_off = 2;   // float offset
    const uint32_t out_off = 6;   // float offset
    const double kPi = 3.14159265358979323846;
    std::vector<float> tw(tw_off + 2 * kTwComplex, 0.0f);
    auto fill = [&](int base, int rows, int cols, int denom) {
      for (int n = 0; n < rows; ++n)
        for (int m = 0; m < cols; ++m) {
          double ang = 2.0 * kPi * (double(n) * m / denom);
          size_t idx = size_t(tw_off) + size_t(2 * (base + n * cols + m));
          tw[idx] = float(std::cos(ang));
          tw[idx + 1] = float(std::sin(ang));
        }
    };
    fill(0, 56, 56, 56);
    fill(3136, 63, 63, 63);
    fill(7105, 56, 63, 3528);
    const size_t spec_words = spec_off + frames * 1765 * 2;
    std::vector<float> spec(spec_words, 0.0f);
    for (uint32_t f = 0; f < frames; ++f)
      for (uint32_t i = 0; i < 1765 * 2; ++i)
        spec[spec_off + f * 1765 * 2 + i] = h.rnd(-2.0f, 2.0f);
    const size_t tmp_words = tmp_off + frames * 3528 * 2;
    const size_t out_words = out_off + frames * 3528;
    auto specb = h.make(TtsHarness::to_f32(spec));
    auto twb = h.make(TtsHarness::to_f32(tw));
    auto tmp1 = h.make_zero(tmp_words * 4);
    auto tmp2 = h.make_zero(tmp_words * 4);
    auto out1 = h.make_zero(out_words * 4);
    auto out2 = h.make_zero(out_words * 4);
    auto run_fft = [&](vk::TtsBuf& tmp, vk::TtsBuf& out, const char* tag) {
      h.ok(ops.audio_head_fft(specb->buf(), tmp.buf(), out.buf(), twb->buf(),
                              frames, 0, spec_off, tmp_off, out_off, tw_off),
           (std::string("audio_head_fft mode0 ") + tag).c_str());
      h.ok(ops.audio_head_fft(specb->buf(), tmp.buf(), out.buf(), twb->buf(),
                              frames, 1, spec_off, tmp_off, out_off, tw_off),
           (std::string("audio_head_fft mode1 ") + tag).c_str());
    };
    run_fft(*tmp1, *out1, "run1");
    run_fft(*tmp2, *out2, "run2");
    std::vector<float> g1, g2;
    h.dl_f32(*out1, out_words, g1, "audio_head_fft");
    h.dl_f32(*out2, out_words, g2, "audio_head_fft 2");
    // CPU two-stage reference mirroring the shader loops.
    std::vector<std::complex<float>> tmp_ref(frames * 3528);
    for (uint32_t f = 0; f < frames; ++f) {
      for (uint32_t rem = 0; rem < 3528; ++rem) {
        uint32_t m1 = rem / 56;
        uint32_t n2 = rem % 56;
        uint32_t spec_row = spec_off + f * 2 * 1765;
        float re = 0.0f, im = 0.0f;
        for (uint32_t m2 = 0; m2 < 56; ++m2) {
          uint32_t m = m1 + 63 * m2;
          float xr, xi;
          if (m <= 1764) {
            size_t si = spec_row + 2 * m;
            xr = spec[si];
            xi = (m == 0 || m == 1764) ? 0.0f : spec[si + 1];
          } else {
            uint32_t k = 3528 - m;
            size_t si = spec_row + 2 * k;
            xr = spec[si];
            xi = -spec[si + 1];
          }
          size_t ti = size_t(tw_off) + 2 * (n2 * 56 + m2);
          float wr = tw[ti], wi = tw[ti + 1];
          re += xr * wr - xi * wi;
          im += xr * wi + xi * wr;
        }
        tmp_ref[f * 3528 + rem] = {re, im};
      }
    }
    std::vector<float> ref(out_words, 0.0f);
    for (uint32_t f = 0; f < frames; ++f)
      for (uint32_t n1 = 0; n1 < 63; ++n1)
        for (uint32_t n2 = 0; n2 < 56; ++n2) {
          float acc_re = 0.0f, acc_im = 0.0f;
          for (uint32_t m1 = 0; m1 < 63; ++m1) {
            auto b = tmp_ref[f * 3528 + m1 * 56 + n2];
            size_t tni = size_t(tw_off) + 2 * (7105 + n2 * 63 + m1);
            float wr = tw[tni], wi = tw[tni + 1];
            float cr = b.real() * wr - b.imag() * wi;
            float ci = b.real() * wi + b.imag() * wr;
            size_t t6i = size_t(tw_off) + 2 * (3136 + n1 * 63 + m1);
            float vr = tw[t6i], vi = tw[t6i + 1];
            acc_re += cr * vr - ci * vi;
            acc_im += cr * vi + ci * vr;
          }
          ref[out_off + f * 3528 + n1 * 56 + n2] = acc_re;
          (void)acc_im;
        }
    compare_f32("audio_head_fft", "two-stage frames=2", g1, ref, 0.02, 1e-4);
    check(bits_equal(g1, g2), "audio_head_fft determinism");
    // Direct DFT check on frame 0: out[n] = Re sum_m X[m] e^{+i 2pi n m/N}.
    std::vector<double> ct(3528), st(3528);
    for (int k = 0; k < 3528; ++k) {
      double a = 2.0 * kPi * k / 3528.0;
      ct[k] = std::cos(a);
      st[k] = std::sin(a);
    }
    std::vector<float> dft_ref(3528, 0.0f);
    for (int n = 0; n < 3528; ++n) {
      double acc = 0.0;
      for (int m = 0; m < 3528; ++m) {
        float xr, xi;
        if (m <= 1764) {
          size_t si = spec_off + 2 * m;
          xr = spec[si];
          xi = (m == 0 || m == 1764) ? 0.0f : spec[si + 1];
        } else {
          int k = 3528 - m;
          size_t si = spec_off + 2 * k;
          xr = spec[si];
          xi = -spec[si + 1];
        }
        int idx = (n * m) % 3528;
        acc += double(xr) * ct[idx] - double(xi) * st[idx];
      }
      dft_ref[n] = float(acc);
    }
    std::vector<float> frame0(g1.begin() + out_off,
                              g1.begin() + out_off + 3528);
    compare_f32("audio_head_fft", "direct DFT frame0", frame0, dft_ref, 0.05,
                1e-4);
  }
  // head_istft_fold: Hann-window overlap-add with 1/3528 normalization.
  {
    const uint32_t frames = 3;
    const uint32_t window_off = 2;  // BF16 element offset
    const uint32_t ifft_off = 4;    // float offset
    const uint32_t out_off = 8;     // float offset
    const double kPi = 3.14159265358979323846;
    std::vector<float> win(3528);
    for (uint32_t s = 0; s < 3528; ++s)
      win[s] = float(0.5 - 0.5 * std::cos(2.0 * kPi * s / 3528.0));
    win = h.quant_bf16(win);
    std::vector<uint8_t> win_bytes(window_off * 2 + win.size() * 2, 0);
    {
      auto qb = TtsHarness::to_bf16(win);
      std::memcpy(win_bytes.data() + window_off * 2, qb.data(), qb.size());
    }
    auto wb = h.make(win_bytes);
    std::vector<float> ifft(ifft_off + frames * 3528, 0.0f);
    for (size_t i = 0; i < frames * 3528; ++i)
      ifft[ifft_off + i] = h.rnd(-1.0f, 1.0f);
    auto ib = h.make(TtsHarness::to_f32(ifft));
    const size_t out_words = out_off + frames * 882;
    auto o1 = h.make_zero(out_words * 4);
    auto o2 = h.make_zero(out_words * 4);
    h.ok(ops.head_istft_fold(ib->buf(), wb->buf(), o1->buf(), frames,
                             window_off, ifft_off, out_off),
         "head_istft_fold");
    h.ok(ops.head_istft_fold(ib->buf(), wb->buf(), o2->buf(), frames,
                             window_off, ifft_off, out_off),
         "head_istft_fold 2");
    std::vector<float> g1, g2;
    h.dl_f32(*o1, out_words, g1, "head_istft_fold");
    h.dl_f32(*o2, out_words, g2, "head_istft_fold 2");
    std::vector<float> ref(out_words, 0.0f);
    for (uint32_t o = 0; o < frames * 882; ++o) {
      uint32_t i = o + 1323;
      int num = int(i) - 2646;
      uint32_t t0 = (num > 0) ? (uint32_t(num) / 882u) : 0u;
      uint32_t t1 = i / 882u;
      if (t1 >= frames) t1 = frames - 1u;
      float y = 0.0f, env = 0.0f;
      if (t0 <= t1) {
        for (uint32_t t = t0; t <= t1; ++t) {
          uint32_t s = i - t * 882u;
          if (s < 3528u) {
            float w = win[s];
            float v = ifft[ifft_off + t * 3528u + s] * (1.0f / 3528.0f);
            y += v * w;
            env += w * w;
          }
        }
      }
      ref[out_off + o] = (env > 0.0f) ? (y / env) : 0.0f;
    }
    compare_f32("head_istft_fold", "frames=3 offsets", g1, ref, 2e-6, 1e-5);
    check(bits_equal(g1, g2), "head_istft_fold determinism");
  }
}

void test_tts_ops(TtsHarness& h) {
  check(h.ops.initialized(), "TtsOps initialized: " + h.ops.error());
  if (!h.ops.initialized()) return;
  test_tts_elementwise(h);
  test_tts_gemm(h);
  test_tts_conv_vocoder(h);
  test_tts_norm_rope_attn(h);
  test_tts_audio(h);
  h.ok(h.ops.flush(), "TtsOps flush");
}


// --- QLoRA backward and AdamW shaders -------------------------------------

struct MatmulGradPC {
  uint32_t M, N, K, flags, ldc, a_ld, b_ld, a_off, b_off, c_off, pad0;
  float alpha;
};
static_assert(sizeof(MatmulGradPC) == 48);

void test_matmul_f32_grad() {
  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t M = 35, N = 70, K = 19, ldc = N + 3;
  const uint32_t a_off = 3, b_off = 5, c_off = 7;
  for (uint32_t flags : {0u, 1u, 2u, 3u, 4u}) {
    const bool ta = (flags & 1u) != 0u;
    const bool tb = (flags & 2u) != 0u;
    const bool accum = (flags & 4u) != 0u;
    const uint32_t a_ld = (ta ? M : K) + 4;
    const uint32_t b_ld = (tb ? K : N) + 6;
    const size_t asz = size_t(a_off) + size_t(ta ? K : M) * a_ld;
    const size_t bsz = size_t(b_off) + size_t(tb ? N : K) * b_ld;
    const size_t csz = size_t(c_off) + size_t(M) * ldc;
    std::vector<float> a(asz), b(bsz), c0(csz), ref(csz);
    for (float& v : a) v = dist(rng);
    for (float& v : b) v = dist(rng);
    for (float& v : ref) v = dist(rng);
    c0 = ref;
    if (!accum) {
      for (size_t i = c_off; i < csz; ++i) ref[i] = 0.0f;
      // Padding columns are never written by the shader; keep them in ref.
      for (uint32_t m = 0; m < M; ++m)
        for (size_t i = c_off + size_t(m) * ldc + N;
             i < c_off + size_t(m + 1) * ldc; ++i)
          ref[i] = c0[i];
    }
    auto aval = [&](uint32_t m, uint32_t k) {
      return ta ? a[a_off + size_t(k) * a_ld + m]
                : a[a_off + size_t(m) * a_ld + k];
    };
    auto bval = [&](uint32_t k, uint32_t n) {
      return tb ? b[b_off + size_t(n) * b_ld + k]
                : b[b_off + size_t(k) * b_ld + n];
    };
    const float alpha = 0.625f;
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += double(aval(m, k)) * double(bval(k, n));
        const size_t idx = c_off + size_t(m) * ldc + n;
        const float v = float(double(alpha) * acc);
        ref[idx] = accum ? ref[idx] + v : v;
      }
    }
    vk::VkDeviceBuffer A, B, C;
    check(upload(A, a), "matmul_f32_grad upload A");
    check(upload(B, b), "matmul_f32_grad upload B");
    check(upload(C, c0), "matmul_f32_grad upload C");
    MatmulGradPC pc{M, N, K, flags, ldc, a_ld, b_ld, a_off, b_off,
                    c_off, 0, alpha};
    auto run = [&]() {
      auto batch = ctx().begin_batch();
      batch->dispatch("matmul_f32_grad", {&A, &B, &C}, &pc, sizeof(pc),
                      (N + 63) / 64, (M + 31) / 32, 1, 256, 4u);
      return batch->submit();
    };
    check(run(), "matmul_f32_grad submit flags=" + std::to_string(flags));
    std::vector<float> out(csz);
    check(download(C, out), "matmul_f32_grad download");
    auto r1 = out;
    check(upload(C, c0), "matmul_f32_grad reupload C");
    check(run(), "matmul_f32_grad submit 2");
    check(download(C, out), "matmul_f32_grad download 2");
    compare_f32("matmul_f32_grad", "flags=" + std::to_string(flags), r1, ref,
                2e-5, 2e-5);
    check(bits_equal(r1, out), "matmul_f32_grad determinism");
  }
  // Finite-difference check of the linear map: dC[m,n]/dA[m,k] = alpha*B[k,n].
  {
    const uint32_t a_ld = K + 4, b_ld = N + 6;
    std::vector<float> a(size_t(M) * a_ld, 0.0f), b(size_t(K) * b_ld, 0.0f);
    for (float& v : a) v = dist(rng);
    for (float& v : b) v = dist(rng);
    std::vector<float> c(size_t(M) * ldc, 0.0f);
    vk::VkDeviceBuffer A, B, C;
    check(upload(A, a), "matmul_f32_grad fd upload A");
    check(upload(B, b), "matmul_f32_grad fd upload B");
    check(upload(C, c), "matmul_f32_grad fd upload C");
    const float alpha = 0.75f;
    MatmulGradPC pc{M, N, K, 0, ldc, a_ld, b_ld, 0, 0, 0, 0, alpha};
    auto batch = ctx().begin_batch();
    batch->dispatch("matmul_f32_grad", {&A, &B, &C}, &pc, sizeof(pc),
                    (N + 63) / 64, (M + 31) / 32, 1, 256, 4u);
    check(batch->submit(), "matmul_f32_grad fd submit");
    std::vector<float> out(size_t(M) * ldc);
    check(download(C, out), "matmul_f32_grad fd download");
    // Interpret C = A * B as dX = dY * W for a forward linear layer
    // Y[t,k] = sum_n X[t,n] * W[k,n] and loss L = sum A[t,k] * Y[t,k].
    // Then dL/dX[m,n] = sum_k A[m,k] * B[k,n] = C[m,n], checked here by a
    // central finite difference with X = 0 perturbed at (m,n).
    const uint32_t m = 2, n = 5;
    auto f = [&](float x_mn) {
      double loss = 0.0;
      for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t kk = 0; kk < K; ++kk) {
          double y_tk = 0.0;
          if (t == m) {
            for (uint32_t nn = 0; nn < N; ++nn) {
              const float xv = (nn == n) ? x_mn : 0.0f;
              y_tk += double(xv) * double(b[size_t(kk) * b_ld + nn]);
            }
          }
          loss += double(a[size_t(t) * a_ld + kk]) * y_tk;
        }
      }
      return double(alpha) * loss;
    };
    const float eps = 1e-3f;
    const double num = (f(eps) - f(-eps)) / (2.0 * double(eps));
    compare_f32("matmul_f32_grad_fd", "m=2 n=5",
                {out[size_t(m) * ldc + n]}, {float(num)}, 2e-4, 2e-4);
  }
}

struct GemmQuantTPC {
  uint32_t T, K, N, ldc, fmt, a_off, o_off, pad0;
};
static_assert(sizeof(GemmQuantTPC) == 32);

void test_gemm_quant_t(const std::string& fmt) {
  const uint32_t rows_k = 35, T = 35;
  const bool kquant = (fmt == "q4_k" || fmt == "q5_k" || fmt == "q6_k");
  const uint32_t cols_n = kquant ? 256u : 64u;
  const uint32_t ldc = cols_n + 9;
  const uint32_t a_off = 2, o_off = 3;
  std::mt19937 rng(7000 + format_code(fmt) * 31);
  auto wbytes = gen_quant_bytes(fmt, rows_k, cols_n, rng);
  while ((wbytes.size() % 4) != 0) wbytes.push_back(0);
  auto wref = ref_dequant(fmt, wbytes, size_t(rows_k) * cols_n);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<float> dy(size_t(a_off) + size_t(T) * rows_k);
  for (float& v : dy) v = dist(rng);
  std::vector<float> dref(size_t(o_off) + size_t(T) * ldc, 0.0f);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t n = 0; n < cols_n; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < rows_k; ++k)
        acc += double(dy[a_off + size_t(t) * rows_k + k]) *
               double(wref[size_t(k) * cols_n + n]);
      dref[o_off + size_t(t) * ldc + n] = float(acc);
    }
  vk::VkDeviceBuffer A, W, O;
  check(upload(A, dy), "gemm_quant_t upload A " + fmt);
  check(W.create(wbytes.size()) && W.upload(wbytes.data(), wbytes.size()),
        "gemm_quant_t upload W " + fmt);
  std::vector<float> d0(dref.size(), 0.0f);
  check(upload(O, d0), "gemm_quant_t upload O " + fmt);
  GemmQuantTPC pc{T, rows_k, cols_n, ldc, format_code(fmt), a_off, o_off, 0};
  auto run = [&]() {
    auto batch = ctx().begin_batch();
    batch->dispatch("gemm_quant_t", {&A, &W, &O}, &pc, sizeof(pc),
                    (cols_n + 63) / 64, (T + 31) / 32, 1, 256, 4u);
    return batch->submit();
  };
  check(run(), "gemm_quant_t submit " + fmt);
  std::vector<float> out(dref.size());
  check(download(O, out), "gemm_quant_t download " + fmt);
  auto r1 = out;
  check(upload(O, d0), "gemm_quant_t reupload O " + fmt);
  check(run(), "gemm_quant_t submit 2 " + fmt);
  check(download(O, out), "gemm_quant_t download 2 " + fmt);
  compare_f32("gemm_quant_t_" + fmt, "T=35 K=35 N=" + std::to_string(cols_n),
              r1, dref, 2e-4, 2e-4);
  check(bits_equal(r1, out), "gemm_quant_t determinism " + fmt);
  // Finite-difference check: L(X)=sum(dY * X*W^T), dL/dX=shader output.
  {
    const uint32_t t = 2, n = 5;
    auto scalar = [&](float x_tn) {
      double acc = 0.0;
      for (uint32_t m = 0; m < rows_k; ++m) {
        double fwd = 0.0;
        for (uint32_t c = 0; c < cols_n; ++c) {
          const float xv = (t == t && c == n) ? x_tn : 0.0f;
          fwd += double(xv) * double(wref[size_t(m) * cols_n + c]);
        }
        acc += double(dy[a_off + size_t(t) * rows_k + m]) * fwd;
      }
      return acc;
    };
    const double eps = 1e-3;
    const double num = (scalar(float(eps)) - scalar(float(-eps))) /
                       (2.0 * eps);
    compare_f32("gemm_quant_t_fd_" + fmt, "t=2 n=5",
                {r1[o_off + size_t(t) * ldc + n]}, {float(num)}, 2e-4,
                2e-4);
  }
}

struct RmsBwdPC {
  uint32_t n_rows, dim, weight_offset, has_weight;
  float eps;
  uint32_t wlen, pad0, pad1;
};
static_assert(sizeof(RmsBwdPC) == 32);

void test_rmsnorm_bwd() {
  std::mt19937 rng(8100);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  const uint32_t rows = 5, dim = 64;
  const float eps = 1e-5f;
  for (int variant = 0; variant < 3; ++variant) {
    const bool has_w = variant != 1;
    const uint32_t offset = variant == 0 ? 7u : (variant == 2 ? 3u : 0u);
    const uint32_t wlen = variant == 2 ? dim / 2 : dim;
    std::vector<float> x(rows * dim), w(160), dy(rows * dim), ref(rows * dim);
    for (float& v : x) v = dist(rng);
    for (float& v : w) v = dist(rng);
    for (float& v : dy) v = dist(rng);
    auto w_at = [&](uint32_t c) -> float {
      if (!has_w) return 1.0f;
      uint32_t wi = c;
      if (wlen > 0u && wi >= wlen) wi = wlen - 1u;
      return w[offset + wi];
    };
    for (uint32_t r = 0; r < rows; ++r) {
      const float* xr = x.data() + size_t(r) * dim;
      const float* dyr = dy.data() + size_t(r) * dim;
      double sq = 0.0;
      for (uint32_t c = 0; c < dim; ++c) sq += double(xr[c]) * xr[c];
      const float inv = 1.0f / std::sqrt(float(sq / double(dim)) + eps);
      double dot = 0.0;
      for (uint32_t c = 0; c < dim; ++c)
        dot += double(xr[c]) * w_at(c) * dyr[c];
      const float coef = inv * inv * inv * float(dot) / float(dim);
      for (uint32_t c = 0; c < dim; ++c)
        ref[size_t(r) * dim + c] =
            inv * w_at(c) * dyr[c] - coef * xr[c];
    }
    vk::VkDeviceBuffer X, W, dY, dX;
    check(upload(X, x), "rmsnorm_bwd upload X");
    check(upload(W, w), "rmsnorm_bwd upload W");
    check(upload(dY, dy), "rmsnorm_bwd upload dY");
    std::vector<float> out(rows * dim);
    check(upload(dX, out), "rmsnorm_bwd upload dX");
    RmsBwdPC pc{rows, dim, offset, has_w ? 1u : 0u, eps, wlen, 0, 0};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("rmsnorm_bwd", {&X, &W, &dY, &dX}, &pc, sizeof(pc), rows,
                  1, 1, 64);
      return b->submit();
    };
    check(run(), "rmsnorm_bwd submit");
    check(download(dX, out), "rmsnorm_bwd download");
    auto r1 = out;
    check(run(), "rmsnorm_bwd submit 2");
    check(download(dX, out), "rmsnorm_bwd download 2");
    compare_f32("rmsnorm_bwd", "variant=" + std::to_string(variant), r1, ref,
                1e-5, 1e-5);
    check(bits_equal(r1, out), "rmsnorm_bwd determinism");
    // Finite difference of S(x)=sum(dy * rmsnorm(x)).
    const uint32_t rr = 1, cc = 4;
    auto scalar = [&](float xv) {
      double s = 0.0;
      for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
          const float v = (r == rr && c == cc)
                              ? xv : x[size_t(r) * dim + c];
          sq += double(v) * v;
        }
        const double inv = 1.0 / std::sqrt(sq / double(dim) + double(eps));
        for (uint32_t c = 0; c < dim; ++c) {
          const float v = (r == rr && c == cc)
                              ? xv : x[size_t(r) * dim + c];
          s += double(dy[size_t(r) * dim + c]) * double(v) * inv *
               double(w_at(c));
        }
      }
      return s;
    };
    const double h = 1e-3;
    const double base = x[size_t(rr) * dim + cc];
    const double num = (scalar(float(base + h)) - scalar(float(base - h))) /
                       (2.0 * h);
    compare_f32("rmsnorm_bwd_fd", "variant=" + std::to_string(variant),
                {r1[size_t(rr) * dim + cc]}, {float(num)}, 2e-4, 2e-4);
  }
}

struct RopeBwdPC {
  uint32_t n_tokens, n_heads, head_dim, rotary_dim;
  float base, freq_scale, mscale;
  uint32_t flags, freqs_offset, pad0, pad1, pad2;
};
static_assert(sizeof(RopeBwdPC) == 48);

void test_rope_bwd() {
  std::mt19937 rng(8200);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t T = 3, H = 2, hd = 64;
  std::vector<uint32_t> pos = {0, 1, 5};
  for (int variant = 0; variant < 4; ++variant) {
    const uint32_t rot = (variant == 1 || variant == 3) ? 32u : 64u;
    const bool has_freqs = (variant == 1 || variant == 3);
    const bool interleaved = (variant == 2 || variant == 3);
    const uint32_t foff = has_freqs ? 2u : 0u;
    std::vector<float> x(T * H * hd), dy(T * H * hd), ref(x.size());
    for (float& v : x) v = dist(rng);
    for (float& v : dy) v = dist(rng);
    std::vector<float> freqs((rot / 2) + foff, 1.0f);
    for (size_t i = foff; i < freqs.size(); ++i)
      freqs[i] = 0.5f + float(rng() % 100) / 50.0f;
    const float base = has_freqs ? 1000000.0f : 10000.0f;
    const float fscale = has_freqs ? 0.5f : 1.0f;
    const float mscale = has_freqs ? 1.2f : 1.0f;
    const uint32_t flags = (has_freqs ? 1u : 0u) | (interleaved ? 2u : 0u);
    auto forward = [&](const std::vector<float>& src) {
      std::vector<float> out = src;
      const uint32_t dims = rot == 0u ? hd : rot;
      const uint32_t half = dims >> 1;
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < H; ++h) {
          float* row = out.data() + size_t(t * H + h) * hd;
          for (uint32_t i = 0; i < half; ++i) {
            float theta = fscale * float(pos[t]) *
                          std::exp(-2.0f * float(i) / float(dims) *
                                   std::log(base));
            if (has_freqs) theta /= freqs[foff + i];
            const float c = std::cos(theta) * mscale;
            const float s = std::sin(theta) * mscale;
            const uint32_t i0 = interleaved ? (2u * i) : i;
            const uint32_t i1 = interleaved ? (2u * i + 1u) : (i + half);
            const float x0 = src[size_t(t * H + h) * hd + i0];
            const float x1 = src[size_t(t * H + h) * hd + i1];
            row[i0] = c * x0 - s * x1;
            row[i1] = s * x0 + c * x1;
          }
        }
      return out;
    };
    // Backward is the transpose of forward: compute analytically here and
    // verify parity, plus finite-difference against the forward function.
    {
      const uint32_t dims = rot == 0u ? hd : rot;
      const uint32_t half = dims >> 1;
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < H; ++h) {
          float* row = ref.data() + size_t(t * H + h) * hd;
          const float* src = dy.data() + size_t(t * H + h) * hd;
          for (uint32_t idx = dims; idx < hd; ++idx) row[idx] = src[idx];
          for (uint32_t i = 0; i < half; ++i) {
            float theta = fscale * float(pos[t]) *
                          std::exp(-2.0f * float(i) / float(dims) *
                                   std::log(base));
            if (has_freqs) theta /= freqs[foff + i];
            const float c = std::cos(theta) * mscale;
            const float s = std::sin(theta) * mscale;
            const uint32_t i0 = interleaved ? (2u * i) : i;
            const uint32_t i1 = interleaved ? (2u * i + 1u) : (i + half);
            const float g0 = src[i0], g1 = src[i1];
            row[i0] = c * g0 + s * g1;
            row[i1] = -s * g0 + c * g1;
          }
        }
    }
    vk::VkDeviceBuffer X, O, F, P;
    check(upload(X, dy), "rope_bwd upload X");
    check(upload(O, ref), "rope_bwd upload O");
    check(upload(F, freqs), "rope_bwd upload Freqs");
    check(upload(P, pos), "rope_bwd upload Pos");
    std::vector<float> out(ref.size());
    check(upload(O, out), "rope_bwd init O");
    RopeBwdPC pc{T, H, hd, rot, base, fscale, mscale, flags, foff, 0, 0, 0};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("rope_bwd", {&X, &O, &F, &P}, &pc, sizeof(pc), T, H, 1, 64);
      return b->submit();
    };
    check(run(), "rope_bwd submit variant=" + std::to_string(variant));
    check(download(O, out), "rope_bwd download");
    auto r1 = out;
    check(run(), "rope_bwd submit 2");
    check(download(O, out), "rope_bwd download 2");
    compare_f32("rope_bwd", "variant=" + std::to_string(variant), r1, ref,
                2e-5, 2e-5);
    check(bits_equal(r1, out), "rope_bwd determinism");
    // Finite difference of S(x)=sum(dy * forward_rope(x)).
    const uint32_t tt = 1, hh = 0, idx = 3;
    auto scalar = [&](float xv) {
      std::vector<float> xp = x;
      xp[size_t(tt * H + hh) * hd + idx] = xv;
      const auto y = forward(xp);
      double s = 0.0;
      for (size_t i = 0; i < y.size(); ++i) s += double(dy[i]) * y[i];
      return s;
    };
    const double h = 1e-3;
    const double xb = x[size_t(tt * H + hh) * hd + idx];
    const double num = (scalar(float(xb + h)) - scalar(float(xb - h))) /
                       (2.0 * h);
    compare_f32("rope_bwd_fd", "variant=" + std::to_string(variant),
                {r1[size_t(tt * H + hh) * hd + idx]}, {float(num)}, 2e-4,
                2e-4);
  }
}

void test_gated_ops_bwd() {
  std::mt19937 rng(8300);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  const size_t n = 257;
  std::vector<float> g(n), u(n), dout(n);
  for (size_t i = 0; i < n; ++i) {
    g[i] = dist(rng);
    u[i] = dist(rng);
    dout[i] = dist(rng);
  }
  const float gelu_c = 0.7978845608028654f;
  auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
  auto gelu_f = [&](float x) {
    const float x2 = x * x;
    const float uu = gelu_c * (x + 0.044715f * x2 * x);
    return 0.5f * x * (1.0f + std::tanh(uu));
  };
  for (int op = 0; op < 2; ++op) {
    std::vector<float> ref_g(n), ref_u(n);
    for (size_t i = 0; i < n; ++i) {
      const float o = dout[i];
      if (op == 0) {
        const float sig = 1.0f / (1.0f + std::exp(-g[i]));
        const float s = g[i] * sig;
        ref_u[i] = o * s;
        ref_g[i] = o * u[i] * sig * (1.0f + g[i] * (1.0f - sig));
      } else {
        const float x = g[i], x2 = x * x;
        const float uu = gelu_c * (x + 0.044715f * x2 * x);
        const float t = std::tanh(uu);
        const float act = 0.5f * x * (1.0f + t);
        const float du = gelu_c * (1.0f + 3.0f * 0.044715f * x2);
        const float deriv = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
        ref_u[i] = o * act;
        ref_g[i] = o * u[i] * deriv;
      }
    }
    vk::VkDeviceBuffer G, U, dO, dG, dU;
    check(upload(G, g), "gated_bwd upload gate");
    check(upload(U, u), "gated_bwd upload up");
    check(upload(dO, dout), "gated_bwd upload dOut");
    std::vector<float> out_g(n), out_u(n);
    check(upload(dG, out_g), "gated_bwd upload dGate");
    check(upload(dU, out_u), "gated_bwd upload dUp");
    struct { uint32_t n, pad[3]; } pc{uint32_t(n), {0, 0, 0}};
    const char* shader = op == 0 ? "silu_mul_bwd" : "gelu_mul_bwd";
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch(shader, {&G, &U, &dO, &dG, &dU}, &pc, sizeof(pc),
                  (uint32_t(n) + 63) / 64, 1, 1, 64);
      return b->submit();
    };
    check(run(), std::string(shader) + " submit");
    check(download(dG, out_g), "gated_bwd download dGate");
    check(download(dU, out_u), "gated_bwd download dUp");
    auto rg1 = out_g, ru1 = out_u;
    check(run(), std::string(shader) + " submit 2");
    check(download(dG, out_g), "gated_bwd download dGate 2");
    check(download(dU, out_u), "gated_bwd download dUp 2");
    compare_f32(shader, "n=257 dGate", rg1, ref_g, 1e-5, 1e-5);
    compare_f32(shader, "n=257 dUp", ru1, ref_u, 1e-5, 1e-5);
    check(bits_equal(rg1, out_g) && bits_equal(ru1, out_u),
          std::string(shader) + " determinism");
    // Finite difference of S(g,u)=sum(dOut * fwd(g,u)).
    for (size_t idx : {size_t(5), size_t(200)}) {
      auto scalar = [&](float gv, float uv) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) {
          const float gi = (i == idx) ? gv : g[i];
          const float ui = (i == idx) ? uv : u[i];
          const float f = op == 0 ? silu_f(gi) * ui : gelu_f(gi) * ui;
          s += double(dout[i]) * double(f);
        }
        return s;
      };
      const double h = 1e-3;
      const double ng = (scalar(float(g[idx] + h), u[idx]) -
                         scalar(float(g[idx] - h), u[idx])) /
                        (2.0 * h);
      const double nu = (scalar(g[idx], float(u[idx] + h)) -
                         scalar(g[idx], float(u[idx] - h))) /
                        (2.0 * h);
      compare_f32(std::string(shader) + "_fd",
                  "idx=" + std::to_string(idx) + " dGate",
                  {rg1[idx]}, {float(ng)}, 2e-4, 2e-4);
      compare_f32(std::string(shader) + "_fd",
                  "idx=" + std::to_string(idx) + " dUp",
                  {ru1[idx]}, {float(nu)}, 2e-4, 2e-4);
    }
  }
}

struct AttentionBwdPC {
  uint32_t T, nq, nkv, hd, window, phase, pad0;
  float scale, softcap;
};
static_assert(sizeof(AttentionBwdPC) == 36);

void test_attention_bwd() {
  std::mt19937 rng(8400);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t T = 6, nq = 4, nkv = 2, hd = 32;
  const uint32_t group = nq / nkv;
  const float scale = 1.0f / std::sqrt(float(hd));
  struct Variant { uint32_t window; float softcap; };
  for (const Variant& var : {Variant{0u, 0.0f}, Variant{4u, 2.0f}}) {
    const std::string label =
        "window=" + std::to_string(var.window) +
        " softcap=" + std::to_string(var.softcap);
    std::vector<float> Q(size_t(T) * nq * hd), K(size_t(T) * nkv * hd),
        V(K.size()), dOut(Q.size());
    for (float& v : Q) v = dist(rng);
    for (float& v : K) v = dist(rng);
    for (float& v : V) v = dist(rng);
    for (float& v : dOut) v = dist(rng);
    auto forward = [&](const std::vector<float>& q,
                       const std::vector<float>& k,
                       const std::vector<float>& v, std::vector<float>* probs,
                       std::vector<float>* out) {
      probs->assign(size_t(T) * nq * T, 0.0f);
      out->assign(q.size(), 0.0f);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < nq; ++h) {
          const uint32_t kvh = h / group;
          const uint32_t jlo =
              (var.window > 0u && t >= var.window)
                  ? (t - var.window + 1u) : 0u;
          std::vector<float> sc;
          for (uint32_t j = jlo; j <= t; ++j) {
            const size_t qb = size_t(t * nq + h) * hd;
            const size_t kb = size_t(j * nkv + kvh) * hd;
            double dot = 0.0;
            for (uint32_t d = 0; d < hd; ++d)
              dot += double(q[qb + d]) * k[kb + d];
            float raw = float(dot) * scale;
            if (var.softcap > 0.0f)
              raw = var.softcap * std::tanh(raw / var.softcap);
            sc.push_back(raw);
          }
          const float mx = *std::max_element(sc.begin(), sc.end());
          double sum = 0.0;
          for (float& s : sc) {
            s = std::exp(s - mx);
            sum += s;
          }
          const size_t task = t * nq + h;
          for (uint32_t j = jlo; j <= t; ++j) {
            const float p = float(sc[j - jlo] / sum);
            (*probs)[task * T + j] = p;
            const size_t vb = size_t(j * nkv + kvh) * hd;
            for (uint32_t d = 0; d < hd; ++d)
              (*out)[size_t(task) * hd + d] += p * v[vb + d];
          }
        }
      }
    };
    std::vector<float> probs, outfwd;
    forward(Q, K, V, &probs, &outfwd);
    std::vector<float> dsref(size_t(T) * nq * T, 0.0f);
    std::vector<float> dqref(Q.size(), 0.0f);
    std::vector<float> dkinit(K.size()), dvinit(V.size());
    std::vector<float> dkref(K.size()), dvref(V.size());
    for (float& v : dkinit) v = dist(rng) * 0.25f;
    for (float& v : dvinit) v = dist(rng) * 0.25f;
    dkref = dkinit;
    dvref = dvinit;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < nq; ++h) {
        const uint32_t kvh = h / group;
        const size_t qb = size_t(t * nq + h) * hd;
        double delta = 0.0;
        for (uint32_t d = 0; d < hd; ++d)
          delta += double(dOut[qb + d]) * outfwd[qb + d];
        const uint32_t jlo =
            (var.window > 0u && t >= var.window)
                ? (t - var.window + 1u) : 0u;
        const size_t task = t * nq + h;
        for (uint32_t j = jlo; j <= t; ++j) {
          const size_t kb = size_t(j * nkv + kvh) * hd;
          double dp = 0.0, qk = 0.0;
          for (uint32_t d = 0; d < hd; ++d) {
            dp += double(dOut[qb + d]) * V[kb + d];
            qk += double(Q[qb + d]) * K[kb + d];
          }
          float factor = 1.0f;
          if (var.softcap > 0.0f) {
            const float th =
                std::tanh(float(qk) * scale / var.softcap);
            factor = 1.0f - th * th;
          }
          const float ds = probs[task * T + j] *
                           (float(dp) - float(delta)) * scale * factor;
          dsref[task * T + j] = ds;
          for (uint32_t d = 0; d < hd; ++d)
            dqref[qb + d] += ds * K[kb + d];
        }
      }
    }
    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
      for (uint32_t j = 0; j < T; ++j) {
        const size_t kb = size_t(j * nkv + kvh) * hd;
        const uint32_t thi =
            (var.window > 0u && j + var.window < T)
                ? (j + var.window - 1u) : (T - 1u);
        for (uint32_t hi = 0; hi < group; ++hi) {
          const uint32_t h = kvh * group + hi;
          for (uint32_t t = j; t <= thi; ++t) {
            const size_t task = size_t(t) * nq + h;
            const size_t qb = task * hd;
            const float ds = dsref[task * T + j];
            const float p = probs[task * T + j];
            for (uint32_t d = 0; d < hd; ++d) {
              dkref[kb + d] += ds * Q[qb + d];
              dvref[kb + d] += p * dOut[qb + d];
            }
          }
        }
      }
    }
    vk::VkDeviceBuffer Qb, Kb, Vb, dOb, Pb, Ob, dSb, dQb, dKb, dVb;
    check(upload(Qb, Q), "attention_bwd upload Q");
    check(upload(Kb, K), "attention_bwd upload K");
    check(upload(Vb, V), "attention_bwd upload V");
    check(upload(dOb, dOut), "attention_bwd upload dOut");
    check(upload(Pb, probs), "attention_bwd upload Probs");
    check(upload(Ob, outfwd), "attention_bwd upload OutFwd");
    std::vector<float> zero_ds(size_t(T) * nq * T, 0.0f);
    std::vector<float> zero_dq(Q.size(), 0.0f);
    check(upload(dSb, zero_ds), "attention_bwd upload dS");
    check(upload(dQb, zero_dq), "attention_bwd upload dQ");
    check(upload(dKb, dkinit), "attention_bwd upload dK");
    check(upload(dVb, dvinit), "attention_bwd upload dV");
    auto run_phases = [&]() {
      {
        AttentionBwdPC pc{T, nq, nkv, hd, var.window, 0u, 0u, scale,
                          var.softcap};
        auto b = ctx().begin_batch();
        b->dispatch("attention_bwd",
                    {&Qb, &Kb, &Vb, &dOb, &Pb, &Ob, &dSb, &dQb, &dKb, &dVb},
                    &pc, sizeof(pc), nq, T, 1, 64);
        if (!b->submit()) return false;
      }
      {
        AttentionBwdPC pc{T, nq, nkv, hd, var.window, 1u, 0u, scale,
                          var.softcap};
        auto b = ctx().begin_batch();
        b->dispatch("attention_bwd",
                    {&Qb, &Kb, &Vb, &dOb, &Pb, &Ob, &dSb, &dQb, &dKb, &dVb},
                    &pc, sizeof(pc), nkv, T, 1, 64);
        if (!b->submit()) return false;
      }
      return true;
    };
    check(run_phases(), "attention_bwd submit " + label);
    std::vector<float> ds_out, dq_out, dk_out, dv_out;
    check(download(dSb, ds_out), "attention_bwd download dS");
    check(download(dQb, dq_out), "attention_bwd download dQ");
    check(download(dKb, dk_out), "attention_bwd download dK");
    check(download(dVb, dv_out), "attention_bwd download dV");
    auto dq1 = dq_out, dk1 = dk_out, dv1 = dv_out;
    // Reset accumulators and rerun for determinism.
    check(upload(dQb, zero_dq), "attention_bwd reset dQ");
    check(upload(dKb, dkinit), "attention_bwd reset dK");
    check(upload(dVb, dvinit), "attention_bwd reset dV");
    check(run_phases(), "attention_bwd submit 2 " + label);
    check(download(dQb, dq_out), "attention_bwd download dQ 2");
    check(download(dKb, dk_out), "attention_bwd download dK 2");
    check(download(dVb, dv_out), "attention_bwd download dV 2");
    compare_f32("attention_bwd", label + " dS", ds_out, dsref, 3e-5, 3e-5);
    compare_f32("attention_bwd", label + " dQ", dq1, dqref, 3e-5, 3e-5);
    compare_f32("attention_bwd", label + " dK", dk1, dkref, 3e-5, 3e-5);
    compare_f32("attention_bwd", label + " dV", dv1, dvref, 3e-5, 3e-5);
    check(bits_equal(dq1, dq_out) && bits_equal(dk1, dk_out) &&
              bits_equal(dv1, dv_out),
          "attention_bwd determinism " + label);
    // Finite difference of S(Q,K,V)=sum(dOut * attention(Q,K,V)).
    auto scalar = [&](std::vector<float> q, std::vector<float> k,
                      std::vector<float> v) {
      std::vector<float> p, o;
      forward(q, k, v, &p, &o);
      double s = 0.0;
      for (size_t i = 0; i < o.size(); ++i)
        s += double(dOut[i]) * o[i];
      return s;
    };
    const double h = 1e-3;
    {
      const size_t qi = size_t(3 * nq + 1) * hd + 5;
      auto qp = Q;
      qp[qi] = float(Q[qi] + h);
      auto qm = Q;
      qm[qi] = float(Q[qi] - h);
      const double num = (scalar(qp, K, V) - scalar(qm, K, V)) / (2.0 * h);
      compare_f32("attention_bwd_fd", label + " dQ",
                  {dq1[qi]}, {float(num)}, 1e-3, 1e-3);
    }
    {
      const size_t ki = size_t(2 * nkv + 0) * hd + 7;
      auto kp = K;
      kp[ki] = float(K[ki] + h);
      auto km = K;
      km[ki] = float(K[ki] - h);
      const double num = (scalar(Q, kp, V) - scalar(Q, km, V)) / (2.0 * h);
      compare_f32("attention_bwd_fd", label + " dK",
                  {dk1[ki] - dkinit[ki]}, {float(num)}, 1e-3, 1e-3);
    }
    {
      const size_t vi = size_t(2 * nkv + 0) * hd + 9;
      auto vp = V;
      vp[vi] = float(V[vi] + h);
      auto vm = V;
      vm[vi] = float(V[vi] - h);
      const double num = (scalar(Q, K, vp) - scalar(Q, K, vm)) / (2.0 * h);
      compare_f32("attention_bwd_fd", label + " dV",
                  {dv1[vi] - dvinit[vi]}, {float(num)}, 1e-3, 1e-3);
    }
  }
}

struct CrossEntropyBwdPC {
  uint32_t n_rows, vocab, pad0, pad1, pad2, pad3;
  float softcap, pad4;
};
static_assert(sizeof(CrossEntropyBwdPC) == 32);

void test_cross_entropy_bwd() {
  std::mt19937 rng(8500);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
  const uint32_t rows = 4, vocab = 97;
  std::vector<int32_t> labels = {3, -1, 96, 0};
  std::vector<float> logits(size_t(rows) * vocab);
  for (float& v : logits) v = dist(rng);
  for (float softcap : {0.0f, 5.0f}) {
    std::vector<float> ref_dl(logits.size(), 0.0f), ref_loss(rows, 0.0f);
    auto cap = [&](float x) {
      return softcap > 0.0f ? softcap * std::tanh(x / softcap) : x;
    };
    auto row_loss = [&](const std::vector<float>& lg, uint32_t r) {
      const int32_t lab = labels[r];
      if (lab < 0) return 0.25;  // value ignored for masked rows by caller
      double mx = -1e300;
      for (uint32_t v = 0; v < vocab; ++v)
        mx = std::max(mx, double(cap(lg[size_t(r) * vocab + v])));
      double sum = 0.0;
      for (uint32_t v = 0; v < vocab; ++v)
        sum += std::exp(double(cap(lg[size_t(r) * vocab + v])) - mx);
      return mx + std::log(sum) -
             double(cap(lg[size_t(r) * vocab + uint32_t(lab)]));
    };
    for (uint32_t r = 0; r < rows; ++r) {
      const int32_t lab = labels[r];
      const size_t base = size_t(r) * vocab;
      if (lab < 0) continue;
      const float l = float(row_loss(logits, r));
      ref_loss[r] = l;
      double mx = -1e300;
      for (uint32_t v = 0; v < vocab; ++v)
        mx = std::max(mx, double(cap(logits[base + v])));
      double sum = 0.0;
      for (uint32_t v = 0; v < vocab; ++v)
        sum += std::exp(double(cap(logits[base + v])) - mx);
      for (uint32_t v = 0; v < vocab; ++v) {
        const float c = cap(logits[base + v]);
        double d = std::exp(double(c) - mx) / sum -
                   (v == uint32_t(lab) ? 1.0 : 0.0);
        if (softcap > 0.0f) {
          const double t = double(c) / double(softcap);
          d *= 1.0 - t * t;
        }
        ref_dl[base + v] = float(d);
      }
    }
    vk::VkDeviceBuffer L, Lab, dL, Loss;
    check(upload(L, logits), "cross_entropy_bwd upload logits");
    check(upload(Lab, labels), "cross_entropy_bwd upload labels");
    std::vector<float> out_dl(logits.size(), 9.0f), out_loss(rows, 9.0f);
    check(upload(dL, out_dl), "cross_entropy_bwd upload dLogits");
    check(upload(Loss, out_loss), "cross_entropy_bwd upload Loss");
    CrossEntropyBwdPC pc{rows, vocab, 0, 0, 0, 0, softcap, 0.0f};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch("cross_entropy_bwd", {&L, &Lab, &dL, &Loss}, &pc,
                  sizeof(pc), rows, 1, 1, 64);
      return b->submit();
    };
    check(run(), "cross_entropy_bwd submit cap=" + std::to_string(softcap));
    check(download(dL, out_dl), "cross_entropy_bwd download dLogits");
    check(download(Loss, out_loss), "cross_entropy_bwd download Loss");
    auto r1 = out_dl;
    check(run(), "cross_entropy_bwd submit 2");
    check(download(dL, out_dl), "cross_entropy_bwd download dLogits 2");
    const std::string lab = "cap=" + std::to_string(softcap);
    compare_f32("cross_entropy_bwd", lab + " dLogits", r1, ref_dl, 2e-5,
                2e-5);
    compare_f32("cross_entropy_bwd", lab + " Loss", out_loss, ref_loss,
                2e-5, 2e-5);
    check(bits_equal(r1, out_dl), "cross_entropy_bwd determinism");
    // Finite-difference check on unmasked rows: label and non-label entries.
    for (auto [r, v] : {std::pair<uint32_t, uint32_t>{0, 3},
                        std::pair<uint32_t, uint32_t>{0, 10},
                        std::pair<uint32_t, uint32_t>{2, 50}}) {
      auto perturbed = logits;
      const double h = 1e-3;
      const float x0 = logits[size_t(r) * vocab + v];
      perturbed[size_t(r) * vocab + v] = float(x0 + h);
      const double lp = row_loss(perturbed, r);
      perturbed[size_t(r) * vocab + v] = float(x0 - h);
      const double lm = row_loss(perturbed, r);
      const double num = (lp - lm) / (2.0 * h);
      compare_f32("cross_entropy_bwd_fd",
                  lab + " r=" + std::to_string(r) + " v=" + std::to_string(v),
                  {r1[size_t(r) * vocab + v]}, {float(num)}, 1e-3, 1e-3);
    }
  }
}

struct AdamwPC {
  uint32_t n, step;
  float lr, beta1, beta2, eps, weight_decay, grad_scale;
};
static_assert(sizeof(AdamwPC) == 32);

void test_adamw_update() {
  std::mt19937 rng(8600);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t n = 301;
  std::vector<float> p(n), g(n), m1(n), m2(n);
  for (uint32_t i = 0; i < n; ++i) {
    p[i] = dist(rng);
    g[i] = dist(rng);
    m1[i] = dist(rng) * 0.05f;
    m2[i] = rng() % 1000 / 1000.0f;
  }
  auto p_cpu = p, m1_cpu = m1, m2_cpu = m2;
  const float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
  const float wd = 0.01f, gscale = 0.75f;
  auto cpu_step = [&](uint32_t step) {
    const double bc1 = 1.0 - std::pow(double(beta1), double(step));
    const double bc2 = 1.0 - std::pow(double(beta2), double(step));
    for (uint32_t i = 0; i < n; ++i) {
      const float gv = float(g[i] * gscale);
      const double mi = double(beta1) * m1_cpu[i] +
                        (1.0 - double(beta1)) * double(gv);
      const double vi = double(beta2) * m2_cpu[i] +
                        (1.0 - double(beta2)) * double(gv) * double(gv);
      m1_cpu[i] = float(mi);
      m2_cpu[i] = float(vi);
      const double mh = mi / bc1;
      const double vh = vi / bc2;
      const double pv = p_cpu[i];
      p_cpu[i] = float(
          pv - double(lr) *
                   (mh / (std::sqrt(vh) + double(eps)) + double(wd) * pv));
    }
  };
  vk::VkDeviceBuffer Pb, Gb, M1b, M2b;
  check(upload(Pb, p), "adamw upload Param");
  check(upload(Gb, g), "adamw upload Grad");
  check(upload(M1b, m1), "adamw upload M1");
  check(upload(M2b, m2), "adamw upload M2");
  for (uint32_t step = 1; step <= 2; ++step) {
    cpu_step(step);
    AdamwPC pc{n, step, lr, beta1, beta2, eps, wd, gscale};
    auto b = ctx().begin_batch();
    b->dispatch("adamw_update", {&Pb, &Gb, &M1b, &M2b}, &pc, sizeof(pc),
                (n + 63) / 64, 1, 1, 64);
    check(b->submit(), "adamw_update submit step=" + std::to_string(step));
    std::vector<float> p_out, m1_out, m2_out;
    check(download(Pb, p_out), "adamw download Param");
    check(download(M1b, m1_out), "adamw download M1");
    check(download(M2b, m2_out), "adamw download M2");
    compare_f32("adamw_update", "step=" + std::to_string(step) + " Param",
                p_out, p_cpu, 1e-6, 1e-6);
    compare_f32("adamw_update", "step=" + std::to_string(step) + " M1",
                m1_out, m1_cpu, 1e-6, 1e-6);
    compare_f32("adamw_update", "step=" + std::to_string(step) + " M2",
                m2_out, m2_cpu, 2e-6, 2e-6);
  }
}


}  // namespace

// --- Cross-backend CLO: MLIR SPIR-V glue kernels -----------------------------

bool spirv_val_available() {
  static int cached = -1;
  if (cached < 0) cached = std::system("command -v spirv-val >/dev/null 2>&1");
  return cached == 0;
}

bool spirv_val_words(const std::vector<uint32_t>& words, std::string* detail) {
  if (!spirv_val_available()) {
    if (detail) *detail = "spirv-val unavailable";
    return true;
  }
  char path[] = "/tmp/sb-spirv-val-XXXXXX";
  const int fd = ::mkstemp(path);
  if (fd < 0) {
    if (detail) *detail = "mkstemp failed";
    return false;
  }
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    out.flush();
    if (!out) {
      ::close(fd);
      ::unlink(path);
      if (detail) *detail = "temp write failed";
      return false;
    }
  }
  ::close(fd);
  const std::string cmd = std::string("spirv-val --target-env vulkan1.2 '") +
                          path + "' >/dev/null 2>&1";
  const int rc = std::system(cmd.c_str());
  ::unlink(path);
  if (rc != 0) {
    if (detail) *detail = "spirv-val rejected the module";
    return false;
  }
  return true;
}

void test_clo_glue() {
  using sonicboom::compiler::SpirvGlueKind;
  using sonicboom::compiler::generate_glue_spirv;

  check(!sonicboom::compiler::spirv_glue_codegen_version().empty(),
        "spirv_glue_codegen_version nonempty");

  // Every glue kernel generates in-process and validates with spirv-val.
  const std::pair<SpirvGlueKind, const char*> kinds[] = {
      {SpirvGlueKind::SiluMul, "silu_mul"},
      {SpirvGlueKind::GeluMul, "gelu_mul"},
      {SpirvGlueKind::RmsNormAdd, "rmsnorm_add"},
      {SpirvGlueKind::AddResidual, "add_residual"},
      {SpirvGlueKind::ScaleMul, "scale_mul"},
  };
  for (const auto& [kind, name] : kinds) {
    auto words = generate_glue_spirv(kind, 256);
    check(words.has_value() && words->size() >= 5 &&
              (*words)[0] == 0x07230203u,
          std::string("generate_glue_spirv ") + name);
    if (!words) continue;
    std::string detail;
    const bool ok = spirv_val_words(*words, &detail);
    if (!spirv_val_available())
      std::cerr << "[vulkan-test] SKIP spirv-val for " << name
                << ": spirv-val not installed\n";
    check(ok, std::string("spirv-val ") + name + " " + detail);
  }
  for (uint32_t ls : {64u, 256u, 512u, 1024u}) {
    auto words = generate_glue_spirv(SpirvGlueKind::RmsNormAdd, ls);
    check(words.has_value() && words->size() >= 5,
          "generate_glue_spirv rmsnorm_add ls=" + std::to_string(ls));
    if (!words) continue;
    std::string detail;
    check(spirv_val_words(*words, &detail),
          "spirv-val rmsnorm_add ls=" + std::to_string(ls) + " " + detail);
  }

  // Register and dispatch each generated kernel; parity vs CPU reference and
  // bit-identical determinism across two runs.
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  auto register_kind = [&](SpirvGlueKind kind, const std::string& reg_name,
                           uint32_t ls) {
    auto words = generate_glue_spirv(kind, ls);
    check(words.has_value(), "generate " + reg_name);
    if (!words) return false;
    check(ctx().register_spirv_shader(reg_name, *words),
          "register_spirv_shader " + reg_name);
    return true;
  };

  // silu_mul / gelu_mul: n = 257 across a workgroup tail.
  if (register_kind(SpirvGlueKind::SiluMul, "test_clo_silu_mul_ls64", 64) &&
      register_kind(SpirvGlueKind::GeluMul, "test_clo_gelu_mul_ls64", 64)) {
    const size_t n = 257;
    std::vector<float> g(n), u(n), ref_silu(n), ref_gelu(n), tmp(n);
    for (size_t i = 0; i < n; ++i) {
      g[i] = dist(rng);
      u[i] = dist(rng);
    }
    check(nn::silu(g, tmp), "clo silu cpu ref");
    for (size_t i = 0; i < n; ++i) ref_silu[i] = tmp[i] * u[i];
    check(nn::gelu_fp16(g, tmp), "clo gelu cpu ref");
    for (size_t i = 0; i < n; ++i) ref_gelu[i] = tmp[i] * u[i];
    vk::VkDeviceBuffer G, U, O;
    check(upload(G, g), "clo gate upload");
    check(upload(U, u), "clo up upload");
    std::vector<float> out(n);
    check(upload(O, out), "clo gated O upload");
    struct Elem { uint32_t n, pad[3]; } pc{uint32_t(n), {0, 0, 0}};
    auto run = [&](const char* shader) {
      auto b = ctx().begin_batch();
      b->dispatch(shader, {&G, &U, &O}, &pc, sizeof(pc),
                  (uint32_t(n) + 63) / 64, 1, 1, 64);
      return b->submit();
    };
    for (const auto& [shader, ref] :
         std::vector<std::pair<const char*, const std::vector<float>*>>{
             {"test_clo_silu_mul_ls64", &ref_silu},
             {"test_clo_gelu_mul_ls64", &ref_gelu}}) {
      check(run(shader), std::string(shader) + " submit");
      check(download(O, out), std::string(shader) + " download");
      auto r1 = out;
      check(run(shader), std::string(shader) + " submit 2");
      check(download(O, out), std::string(shader) + " download 2");
      compare_f32(std::string("clo_") + shader, "n=257", r1, *ref, 1e-5, 0.0);
      check(bits_equal(r1, out), std::string(shader) + " determinism");
    }
  }

  // add_residual / scale_mul.
  if (register_kind(SpirvGlueKind::AddResidual,
                    "test_clo_add_residual_ls64", 64) &&
      register_kind(SpirvGlueKind::ScaleMul, "test_clo_scale_mul_ls64", 64)) {
    const size_t n = 300;
    std::vector<float> a(n), b(n), ref(n);
    for (size_t i = 0; i < n; ++i) {
      a[i] = dist(rng);
      b[i] = dist(rng);
    }
    vk::VkDeviceBuffer A, B, O;
    check(upload(A, a), "clo elem upload A");
    check(upload(B, b), "clo elem upload B");
    std::vector<float> out(n);
    check(upload(O, out), "clo elem upload O");
    struct Elem { uint32_t n, pad[3]; } pc{uint32_t(n), {0, 0, 0}};
    for (size_t i = 0; i < n; ++i) ref[i] = a[i] + b[i];
    auto run_ab = [&]() {
      auto bt = ctx().begin_batch();
      bt->dispatch("test_clo_add_residual_ls64", {&A, &B, &O}, &pc,
                   sizeof(pc), (uint32_t(n) + 63) / 64, 1, 1, 64);
      return bt->submit();
    };
    check(run_ab(), "clo add_residual submit");
    check(download(O, out), "clo add_residual download");
    auto r1 = out;
    check(run_ab(), "clo add_residual submit 2");
    check(download(O, out), "clo add_residual download 2");
    compare_f32("clo_add_residual", "n=300", r1, ref, 1e-5, 0.0);
    check(bits_equal(r1, out), "clo add_residual determinism");

    struct Scale { uint32_t n; float scale; uint32_t pad[2]; } pcs{
        uint32_t(n), 0.375f, {0, 0}};
    for (size_t i = 0; i < n; ++i) ref[i] = a[i] * pcs.scale;
    auto run_s = [&]() {
      auto bt = ctx().begin_batch();
      bt->dispatch("test_clo_scale_mul_ls64", {&A, &O}, &pcs, sizeof(pcs),
                   (uint32_t(n) + 63) / 64, 1, 1, 64);
      return bt->submit();
    };
    check(run_s(), "clo scale_mul submit");
    check(download(O, out), "clo scale_mul download");
    r1 = out;
    check(run_s(), "clo scale_mul submit 2");
    check(download(O, out), "clo scale_mul download 2");
    compare_f32("clo_scale_mul", "n=300", r1, ref, 1e-5, 0.0);
    check(bits_equal(r1, out), "clo scale_mul determinism");
  }

  // rmsnorm_add: all flag branches at ls=256, plus ls=512 and ls=1024.
  struct RmsAddPc {
    uint32_t n_rows, dim, flags;
    float eps, scale_pre, scale_post;
    uint32_t pad0, pad1;
  };
  auto cpu_rmsnorm_add = [](uint32_t rows, uint32_t dim, uint32_t flags,
                            float eps, float scale_pre, float scale_post,
                            const std::vector<float>& x,
                            const std::vector<float>& w1,
                            const std::vector<float>& r,
                            const std::vector<float>& w2,
                            std::vector<float>& o1,
                            std::vector<float>& o2) {
    o1.assign(size_t(rows) * dim, 0.0f);
    o2.assign(size_t(rows) * dim, 0.0f);
    for (uint32_t row = 0; row < rows; ++row) {
      const float* xr = x.data() + size_t(row) * dim;
      const float* rr = r.data() + size_t(row) * dim;
      float* a1 = o1.data() + size_t(row) * dim;
      float* a2 = o2.data() + size_t(row) * dim;
      if (flags & 32u) {
        for (uint32_t i = 0; i < dim; ++i) {
          float v = xr[i];
          if (flags & 1u) v += rr[i];
          a1[i] = v;
        }
        if (flags & 2u) {
          float sum2 = 0.0f;
          for (uint32_t i = 0; i < dim; ++i) sum2 += a1[i] * a1[i];
          const float inv2 = 1.0f / std::sqrt(sum2 / float(dim) + eps);
          for (uint32_t i = 0; i < dim; ++i)
            a2[i] = (a1[i] * inv2) * w2[i];
        }
      } else {
        float sum = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) {
          float v = xr[i];
          if (flags & 8u) v *= scale_pre;
          sum += v * v;
        }
        const float inv = 1.0f / std::sqrt(sum / float(dim) + eps);
        for (uint32_t i = 0; i < dim; ++i) {
          float v = xr[i];
          if (flags & 8u) v *= scale_pre;
          v = (v * inv) * w1[i];
          if (flags & 1u) v += rr[i];
          if (flags & 4u) v *= scale_post;
          a1[i] = v;
        }
        if (flags & 2u) {
          float sum2 = 0.0f;
          for (uint32_t i = 0; i < dim; ++i) sum2 += a1[i] * a1[i];
          const float inv2 = 1.0f / std::sqrt(sum2 / float(dim) + eps);
          for (uint32_t i = 0; i < dim; ++i)
            a2[i] = (a1[i] * inv2) * w2[i];
        } else if (flags & 16u) {
          for (uint32_t i = 0; i < dim; ++i) a2[i] = a1[i] * scale_post;
        }
      }
    }
  };
  struct RmsCase {
    const char* name;
    uint32_t rows, dim, ls, flags;
    float eps, scale_pre, scale_post;
  };
  const RmsCase cases[] = {
      {"flags1", 3, 48, 256, 1u, 1e-5f, 1.0f, 1.0f},
      {"flags3", 3, 48, 256, 3u, 1e-5f, 1.0f, 1.0f},
      {"flags13", 3, 48, 256, 13u, 1e-5f, 0.14433756f, 0.70710677f},
      {"flags17", 3, 48, 256, 17u, 1e-5f, 1.0f, 0.375f},
      {"flags35", 3, 48, 256, 35u, 1e-5f, 1.0f, 1.0f},
      {"pre32", 3, 48, 256, 32u, 1e-5f, 1.0f, 1.0f},
      {"pre34", 3, 48, 256, 34u, 1e-5f, 1.0f, 1.0f},
      {"dim2048_ls512", 2, 2048, 512, 3u, 1e-5f, 1.0f, 1.0f},
      {"dim8192_ls1024", 1, 8192, 1024, 3u, 1e-5f, 1.0f, 1.0f},
  };
  std::vector<uint32_t> reg_ls;
  for (const RmsCase& tc : cases) {
    const std::string reg_name =
        "test_clo_rmsnorm_add_ls" + std::to_string(tc.ls);
    if (std::find(reg_ls.begin(), reg_ls.end(), tc.ls) == reg_ls.end()) {
      if (!register_kind(SpirvGlueKind::RmsNormAdd, reg_name, tc.ls))
        continue;
      reg_ls.push_back(tc.ls);
    }
    const size_t n = size_t(tc.rows) * tc.dim;
    std::vector<float> x(n), w1(tc.dim), r(n), w2(tc.dim);
    for (float& v : x) v = dist(rng);
    for (float& v : r) v = dist(rng);
    for (float& v : w1) v = 0.5f + 0.1f * dist(rng);
    for (float& v : w2) v = 0.5f + 0.1f * dist(rng);
    std::vector<float> ref1, ref2;
    cpu_rmsnorm_add(tc.rows, tc.dim, tc.flags, tc.eps, tc.scale_pre,
                    tc.scale_post, x, w1, r, w2, ref1, ref2);
    vk::VkDeviceBuffer X, W1, R, O1, W2, O2;
    check(upload(X, x), std::string("clo rmsnorm_add ") + tc.name +
                            " upload X");
    check(upload(W1, w1), std::string("clo rmsnorm_add ") + tc.name +
                              " upload W1");
    check(upload(R, r), std::string("clo rmsnorm_add ") + tc.name +
                            " upload R");
    check(upload(W2, w2), std::string("clo rmsnorm_add ") + tc.name +
                              " upload W2");
    std::vector<float> out1(n), out2(n);
    check(upload(O1, out1), std::string("clo rmsnorm_add ") + tc.name +
                                " upload O1");
    check(upload(O2, out2), std::string("clo rmsnorm_add ") + tc.name +
                                " upload O2");
    RmsAddPc pc{tc.rows, tc.dim, tc.flags, tc.eps, tc.scale_pre,
                tc.scale_post, 0, 0};
    auto run = [&]() {
      auto b = ctx().begin_batch();
      b->dispatch(reg_name.c_str(), {&X, &W1, &R, &O1, &W2, &O2}, &pc,
                  sizeof(pc), tc.rows, 1, 1, tc.ls,
                  8u | ((tc.flags & 16u) ? 32u : 0u));
      return b->submit();
    };
    check(run(), std::string("clo rmsnorm_add ") + tc.name + " submit");
    check(download(O1, out1), std::string("clo rmsnorm_add ") + tc.name +
                                  " download O1");
    check(download(O2, out2), std::string("clo rmsnorm_add ") + tc.name +
                                  " download O2");
    auto r1a = out1, r1b = out2;
    check(run(), std::string("clo rmsnorm_add ") + tc.name + " submit 2");
    check(download(O1, out1), std::string("clo rmsnorm_add ") + tc.name +
                                  " download O1 2");
    check(download(O2, out2), std::string("clo rmsnorm_add ") + tc.name +
                                  " download O2 2");
    compare_f32("clo_rmsnorm_add", std::string(tc.name) + " O1", r1a, ref1,
                1e-5, 0.0);
    if ((tc.flags & 2u) || (tc.flags & 16u)) {
      compare_f32("clo_rmsnorm_add", std::string(tc.name) + " O2", r1b, ref2,
                  1e-5, 0.0);
    }
    check(bits_equal(r1a, out1) && bits_equal(r1b, out2),
          std::string("clo rmsnorm_add ") + tc.name + " determinism");
  }
}


// --- Capability-gated prefill shaders ---------------------------------------

struct F32ToF16PC {
  uint32_t M, K, Mp, Kp, pad[4];
};
struct DequantToF16PC {
  uint32_t format, N, K, Np, Kp, pad[3];
};
struct GemmF16PC {
  uint32_t M, N, K, lda, ldb, pad[3];
};
struct GemmCoopQuantPC {
  uint32_t M, N, K, lda, format, subgroup_size, pad1, pad2;
};

bool bits_equal_u16(const std::vector<uint16_t>& a,
                    const std::vector<uint16_t>& b) {
  if (a.size() != b.size()) return false;
  return a.empty() ||
         std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0;
}

uint32_t align16(uint32_t v) { return (v + 15u) & ~15u; }
uint32_t align64(uint32_t v) { return (v + 63u) & ~63u; }

std::vector<uint16_t> make_f16_zero(size_t n) {
  return std::vector<uint16_t>(n, 0u);
}

void f32_to_f16_dispatch(vk::VkDeviceBuffer& X, vk::VkDeviceBuffer& Y,
                         uint32_t M, uint32_t K, uint32_t Mp, uint32_t Kp) {
  F32ToF16PC pc{M, K, Mp, Kp, {0, 0, 0, 0}};
  const uint64_t elems = uint64_t(Mp) * Kp;
  const uint64_t inv = (elems + 3u) / 4u;
  const uint32_t local = 512u;
  const uint32_t gx = uint32_t((inv + local - 1u) / local);
  auto b = ctx().begin_batch();
  b->dispatch("f32_to_f16", {&X, &Y}, &pc, sizeof(pc), gx, 1, 1, local, 2u);
  check(b->submit(), "f32_to_f16 submit");
}

void dequant_to_f16_dispatch(vk::VkDeviceBuffer& W, vk::VkDeviceBuffer& Y,
                             uint32_t fmt, uint32_t N, uint32_t K,
                             uint32_t Np, uint32_t Kp) {
  DequantToF16PC pc{fmt, N, K, Np, Kp, {0, 0, 0}};
  const uint64_t elems = uint64_t(Np) * Kp;
  const uint64_t inv = (elems + 3u) / 4u;
  const uint32_t local = 512u;
  const uint32_t gx = uint32_t((inv + local - 1u) / local);
  auto b = ctx().begin_batch();
  b->dispatch("dequant_to_f16", {&W, &Y}, &pc, sizeof(pc), gx, 1, 1, local,
              2u);
  check(b->submit(), "dequant_to_f16 submit");
}

void test_f32_to_f16() {
  std::mt19937 rng(601);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  for (auto [M, K] : std::vector<std::pair<uint32_t, uint32_t>>{
           {7u, 13u}, {16u, 16u}, {19u, 37u}}) {
    const uint32_t Mp = align16(M), Kp = align16(K);
    std::vector<float> x(size_t(M) * K);
    for (float& v : x) v = dist(rng);
    vk::VkDeviceBuffer X, Y;
    check(upload(X, x), "f32_to_f16 upload X");
    auto out = make_f16_zero(size_t(Mp) * Kp);
    check(upload(Y, out), "f32_to_f16 upload Y");
    f32_to_f16_dispatch(X, Y, M, K, Mp, Kp);
    check(download(Y, out), "f32_to_f16 download");
    auto run1 = out;
    // Re-run and require bit-identical output.
    std::fill(out.begin(), out.end(), uint16_t(0xFFFF));
    check(upload(Y, out), "f32_to_f16 re-upload Y");
    f32_to_f16_dispatch(X, Y, M, K, Mp, Kp);
    check(download(Y, out), "f32_to_f16 download 2");
    check(bits_equal_u16(run1, out), "f32_to_f16 determinism");

    std::vector<float> got(size_t(Mp) * Kp), ref(size_t(Mp) * Kp, 0.0f);
    for (size_t i = 0; i < run1.size(); ++i) {
      _Float16 h;
      uint16_t u = run1[i];
      std::memcpy(&h, &u, 2);
      got[i] = float(h);
    }
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t c = 0; c < K; ++c)
        ref[size_t(r) * Kp + c] = float(_Float16(x[size_t(r) * K + c]));
    const std::string label = "M=" + std::to_string(M) + " K=" +
                              std::to_string(K) + " pad=" +
                              std::to_string(Mp) + "x" + std::to_string(Kp);
    compare_f32("f32_to_f16", label, got, ref, 1e-6, 0.0);
    bool pad_zero = true;
    for (uint32_t r = 0; r < Mp; ++r)
      for (uint32_t c = 0; c < Kp; ++c)
        if ((r >= M || c >= K) && run1[size_t(r) * Kp + c] != 0u)
          pad_zero = false;
    check(pad_zero, "f32_to_f16 zero padding " + label);
  }
}

void test_dequant_to_f16() {
  const std::pair<const char*, std::pair<uint32_t, uint32_t>> cases[] = {
      {"q4_k", {33u, 256u}}, {"q5_k", {33u, 256u}},
      {"q6_k", {33u, 256u}}, {"q8_0", {33u, 256u}},
      {"f16", {33u, 256u}},  {"bf16", {17u, 37u}},
  };
  uint32_t seed = 701;
  for (const auto& [fmt, shape] : cases) {
    const uint32_t N = shape.first, K = shape.second;
    const uint32_t Np = align16(N), Kp = align16(K);
    std::mt19937 rng(seed++);
    auto wbytes = gen_quant_bytes(fmt, N, K, rng);
    auto wref = ref_dequant(fmt, wbytes, size_t(N) * K);
    vk::VkDeviceBuffer W, Y;
    check(upload(W, wbytes), std::string("dequant_to_f16 upload W ") + fmt);
    auto out = make_f16_zero(size_t(Np) * Kp);
    check(upload(Y, out), std::string("dequant_to_f16 upload Y ") + fmt);
    dequant_to_f16_dispatch(W, Y, format_code(fmt), N, K, Np, Kp);
    check(download(Y, out), std::string("dequant_to_f16 download ") + fmt);
    auto run1 = out;
    std::fill(out.begin(), out.end(), uint16_t(0xFFFF));
    check(upload(Y, out), std::string("dequant_to_f16 re-upload ") + fmt);
    dequant_to_f16_dispatch(W, Y, format_code(fmt), N, K, Np, Kp);
    check(download(Y, out), std::string("dequant_to_f16 download 2 ") + fmt);
    check(bits_equal_u16(run1, out),
          std::string("dequant_to_f16 determinism ") + fmt);
    std::vector<float> got(size_t(Np) * Kp), ref(size_t(Np) * Kp, 0.0f);
    for (size_t i = 0; i < run1.size(); ++i) {
      _Float16 h;
      uint16_t u = run1[i];
      std::memcpy(&h, &u, 2);
      got[i] = float(h);
    }
    for (uint32_t r = 0; r < N; ++r)
      for (uint32_t c = 0; c < K; ++c)
        ref[size_t(r) * Kp + c] =
            float(_Float16(wref[size_t(r) * K + c]));
    const std::string label = std::string(fmt) + " N=" + std::to_string(N) +
                              " K=" + std::to_string(K);
    compare_f32("dequant_to_f16", label, got, ref, 2e-3, 2e-3);
    bool pad_zero = true;
    for (uint32_t r = 0; r < Np; ++r)
      for (uint32_t c = 0; c < Kp; ++c)
        if ((r >= N || c >= K) && run1[size_t(r) * Kp + c] != 0u)
          pad_zero = false;
    check(pad_zero, "dequant_to_f16 zero padding " + label);
  }
}

void run_gemm_f16_case(const char* shader, bool coop, const std::string& fmt,
                       uint32_t M, uint32_t N, uint32_t K) {
  const uint32_t Mp = align16(M), Np = align16(N), Kp = align16(K);
  std::mt19937 rng(811 + M * 3 + N * 5 + K * 7 + format_code(fmt));
  auto wbytes = gen_quant_bytes(fmt, N, K, rng);
  auto wref = ref_dequant(fmt, wbytes, size_t(N) * K);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(size_t(M) * K);
  for (float& v : x) v = dist(rng);

  vk::VkDeviceBuffer X, W, X16, W16, O;
  check(upload(X, x), std::string(shader) + " upload X");
  check(upload(W, wbytes), std::string(shader) + " upload W");
  auto x16 = make_f16_zero(size_t(Mp) * Kp);
  auto w16 = make_f16_zero(size_t(Np) * Kp);
  check(upload(X16, x16), std::string(shader) + " upload X16");
  check(upload(W16, w16), std::string(shader) + " upload W16");
  f32_to_f16_dispatch(X, X16, M, K, Mp, Kp);
  dequant_to_f16_dispatch(W, W16, format_code(fmt), N, K, Np, Kp);
  std::vector<float> init(size_t(M) * N, 0.0f);
  check(upload(O, init), std::string(shader) + " upload O");

  GemmF16PC pc{M, N, coop ? Kp : K, Kp, Kp, {0, 0, 0}};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    if (coop) {
      uint32_t local = ctx().subgroup_size();
      if (local == 0u) local = 32u;
      const uint32_t gx = (N + 15u) / 16u;
      const uint32_t gy = (M + 15u) / 16u;
      b->dispatch(shader, {&X16, &W16, &O}, &pc, sizeof(pc), gx, gy, 1, local,
                  4u);
    } else {
      const uint32_t gx = (N + 63u) / 64u;
      const uint32_t gy = (M + 63u) / 64u;
      b->dispatch(shader, {&X16, &W16, &O}, &pc, sizeof(pc), gx, gy, 1, 256,
                  4u);
    }
    return b->submit();
  };
  check(run(), std::string(shader) + " submit");
  std::vector<float> out;
  check(download(O, out), std::string(shader) + " download");
  out.resize(size_t(M) * N);
  auto run1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), std::string(shader) + " re-upload O");
  check(run(), std::string(shader) + " submit 2");
  check(download(O, out), std::string(shader) + " download 2");
  out.resize(size_t(M) * N);
  check(bits_equal(run1, out), std::string(shader) + " determinism");

  std::vector<float> ref(size_t(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        const float ah = float(_Float16(x[size_t(m) * K + k]));
        const float bh = float(_Float16(wref[size_t(n) * K + k]));
        acc += double(ah) * double(bh);
      }
      ref[size_t(m) * N + n] = float(acc);
    }
  }
  const std::string label = fmt + " M=" + std::to_string(M) +
                            " N=" + std::to_string(N) + " K=" +
                            std::to_string(K);
  compare_f32(shader, label, run1, ref, 2e-2, 2e-2);
}


void run_gemm_coop_quant_case(const std::string& fmt, uint32_t M, uint32_t N,
                              uint32_t K) {
  const uint32_t Mp = align64(M), Kp = align16(K);
  uint32_t local = ctx().subgroup_size();
  if (local == 0u) local = 32u;
  std::mt19937 rng(911 + M * 3 + N * 5 + K * 7 + format_code(fmt));
  auto wbytes = gen_quant_bytes(fmt, N, K, rng);
  auto wref = ref_dequant(fmt, wbytes, size_t(N) * K);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> x(size_t(M) * K);
  for (float& v : x) v = dist(rng);

  vk::VkDeviceBuffer X, W, X16, O;
  check(upload(X, x), "gemm_coop_quant upload X");
  check(upload(W, wbytes), "gemm_coop_quant upload W");
  auto x16 = make_f16_zero(size_t(Mp) * Kp);
  check(upload(X16, x16), "gemm_coop_quant upload X16");
  f32_to_f16_dispatch(X, X16, M, K, Mp, Kp);
  std::vector<float> init(size_t(M) * N, 0.0f);
  check(upload(O, init), "gemm_coop_quant upload O");

  GemmCoopQuantPC pc{M, N, K, Kp, format_code(fmt), local, 0, 0};
  auto run = [&]() {
    auto b = ctx().begin_batch();
    const uint32_t gx = (N + 63u) / 64u;
    const uint32_t gy = (Mp + 63u) / 64u;
    b->dispatch("gemm_coop_quant", {&X16, &W, &O}, &pc, sizeof(pc), gx, gy, 1,
                16u * local, 4u);
    return b->submit();
  };
  check(run(), "gemm_coop_quant submit");
  std::vector<float> out;
  check(download(O, out), "gemm_coop_quant download");
  out.resize(size_t(M) * N);
  auto run1 = out;
  std::fill(out.begin(), out.end(), 0.0f);
  check(upload(O, out), "gemm_coop_quant re-upload O");
  check(run(), "gemm_coop_quant submit 2");
  check(download(O, out), "gemm_coop_quant download 2");
  out.resize(size_t(M) * N);
  check(bits_equal(run1, out), "gemm_coop_quant determinism");

  std::vector<float> ref(size_t(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        const float ah = float(_Float16(x[size_t(m) * K + k]));
        const float bh = float(_Float16(wref[size_t(n) * K + k]));
        acc += double(ah) * double(bh);
      }
      ref[size_t(m) * N + n] = float(acc);
    }
  }
  const std::string label = fmt + " M=" + std::to_string(M) +
                            " N=" + std::to_string(N) + " K=" +
                            std::to_string(K);
  compare_f32("gemm_coop_quant", label, run1, ref, 2e-2, 2e-2);
}

void test_capability_gemms() {
  auto& c = ctx();
  const bool have_f16 = c.caps_tier() != vk::VulkanCapsTier::Baseline &&
                        c.has_16bit_storage() && c.has_shader_f16();
  const bool have_coop = c.caps_tier() == vk::VulkanCapsTier::Coop &&
                         c.has_coop_matrix_f16_16x16x16() &&
                         c.has_16bit_storage() && c.has_shader_f16();
  if (!have_f16) {
    std::cerr << "[vulkan-test] SKIP gemm_f16_tiled: requires "
                 "VK_KHR_16bit_storage + shaderFloat16\n";
  } else {
    run_gemm_f16_case("gemm_f16_tiled", false, "f16", 19u, 37u, 64u);
    run_gemm_f16_case("gemm_f16_tiled", false, "q8_0", 19u, 37u, 64u);
    run_gemm_f16_case("gemm_f16_tiled", false, "f16", 64u, 128u, 256u);
    run_gemm_f16_case("gemm_f16_tiled", false, "q4_k", 64u, 128u, 256u);
  }
  if (!have_coop) {
    std::cerr << "[vulkan-test] SKIP gemm_coop_f16: requires "
                 "VK_KHR_cooperative_matrix 16x16x16 f16*f16+f32 + "
                 "VK_KHR_16bit_storage + shaderFloat16\n";
  } else {
    run_gemm_f16_case("gemm_coop_f16", true, "f16", 19u, 37u, 64u);
    run_gemm_f16_case("gemm_coop_f16", true, "q8_0", 19u, 37u, 64u);
    run_gemm_f16_case("gemm_coop_f16", true, "f16", 64u, 128u, 256u);
    run_gemm_f16_case("gemm_coop_f16", true, "q4_k", 64u, 128u, 256u);
    if (c.subgroup_size() <= 64u) {
      run_gemm_coop_quant_case("f16", 19u, 37u, 64u);
      run_gemm_coop_quant_case("f16", 19u, 37u, 40u);
      run_gemm_coop_quant_case("q8_0", 19u, 37u, 64u);
      run_gemm_coop_quant_case("q4_k", 19u, 37u, 256u);
      run_gemm_coop_quant_case("q5_k", 64u, 128u, 256u);
      run_gemm_coop_quant_case("q6_k", 64u, 128u, 256u);
    }
  }
}

int main() {
  auto& c = ctx();
  if (!c.ok()) {
    std::cerr << "[vulkan-test] SKIP: Vulkan device unavailable: "
              << c.last_error() << "\n";
    return 77;
  }
  std::cout << "[vulkan-test] device=" << c.info().name
            << " subgroup=" << c.info().subgroup_size
            << " uma=" << (c.info().uma_active ? 1 : 0) << "\n"
            << "[vulkan-test] " << c.device_summary() << "\n";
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
  test_clo_glue();
  test_f32_to_f16();
  test_dequant_to_f16();
  test_capability_gemms();
  for (const char* fmt :
       {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"})
    test_embed(fmt);
  test_kv_update();
  test_attention();
  test_kv_gc();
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
  test_matmul_f32_grad();
  for (const char* fmt :
       {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"})
    test_gemm_quant_t(fmt);
  test_rmsnorm_bwd();
  test_rope_bwd();
  test_gated_ops_bwd();
  test_attention_bwd();
  test_cross_entropy_bwd();
  test_adamw_update();
  {
    TtsHarness h;
    test_tts_ops(h);
  }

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
