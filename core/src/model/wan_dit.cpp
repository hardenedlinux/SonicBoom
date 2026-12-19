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

// Wan2.2 TI2V-5B DiT forward, a direct transcription of the Apache-2.0
// reference (WanModel / WanAttentionBlock / WanSelfAttention /
// WanCrossAttention / Head / rope_apply / sinusoidal_embedding_1d).
//
// Everything is f32 against the memory-mapped F32 safetensors weights. The
// pieces worth naming:
//   * patch_embedding is Conv3d(48->3072, k=(1,2,2), s=(1,2,2)); the head
//     linear emits 192 = 4*48 values per token ordered (patch_h, patch_w,
//     channel) and unpatchify scatters them back to the latent grid;
//   * WanLayerNorm is a plain LayerNorm (biased variance, eps 1e-6), without
//     affine for norm1/norm2/head.norm, with affine for norm3;
//   * q/k use WanRMSNorm over the full dim (weight [dim]) BEFORE the head
//     split, then a 3D RoPE on 128-dim heads: 64 complex pairs split 22/21/21
//     across (time, patch row, patch col) in float64, cast to f32;
//   * self-attention is full (non-causal) over the video tokens;
//     cross-attention attends to all text_len context rows;
//   * the block modulation is (block.modulation + e0) where e0 is the
//     time_projection output [6, dim]; the head modulation is
//     (head.modulation + e_pre) where e_pre is pre-projection [dim];
//   * the FFN is Linear(dim, ffn) -> GELU(tanh) -> Linear(ffn, dim), gated by
//     e[5]; cross-attention is ungated; text_embedding is the same GELU MLP
//     over 4096->3072->3072.

#include <sonicboom/model/wan_dit.h>

#include "../safetensors/json.h"

#include <sonicboom/safetensors/reader.h>
#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WAN_DIT_X86_SIMD 1
#endif

namespace sonicboom::wan {
namespace {

constexpr float kGeluCoeff = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluCubic = 0.044715f;

float gelu_tanh(float x) {
  return 0.5f * x *
         (1.0f + std::tanh(kGeluCoeff * (x + kGeluCubic * x * x * x)));
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

std::string shape_string(std::span<const uint64_t> shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

std::expected<std::string, std::string> read_text(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return std::unexpected("cannot read " + p.string());
  return ss.str();
}

bool cpu_has_avx2_fma() {
#ifdef WAN_DIT_X86_SIMD
  static const bool supported = __builtin_cpu_supports("avx2") &&
                                __builtin_cpu_supports("fma");
  return supported;
#else
  return false;
#endif
}

// --- f32 GEMM: Y[n, rows] = X[n, cols] @ W[rows, cols]^T (+ bias) ----------

void gemm_f32_scalar(const float* W, int64_t rows, int64_t cols,
                     const float* X, int64_t n, float* Y, const float* bias) {
  const uint64_t groups = static_cast<uint64_t>((rows + 3) / 4);
  ThreadPool::instance().parallel_for(0, groups, [&](uint64_t gb, uint64_t ge) {
    for (uint64_t g = gb; g < ge; ++g) {
      const int64_t r0 = static_cast<int64_t>(g) * 4;
      const int64_t nr = std::min<int64_t>(4, rows - r0);
      for (int64_t t = 0; t < n; ++t) {
        const float* xt = X + t * cols;
        for (int64_t r = 0; r < nr; ++r) {
          const float* wr = W + (r0 + r) * cols;
          float acc = 0.0f;
          for (int64_t k = 0; k < cols; ++k) acc += wr[k] * xt[k];
          if (bias) acc += bias[r0 + r];
          Y[t * rows + r0 + r] = acc;
        }
      }
    }
  });
}

#ifdef WAN_DIT_X86_SIMD
__attribute__((target("avx2,fma"))) void gemm_f32_avx2_slice(
    const float* W, int64_t rows, int64_t cols, const float* X, int64_t n,
    float* Y, const float* bias, uint64_t gb, uint64_t ge) {
  constexpr int64_t kTokenBlock = 32;
  for (uint64_t g = gb; g < ge; ++g) {
    const int64_t r0 = static_cast<int64_t>(g) * 4;
    const int64_t nr = std::min<int64_t>(4, rows - r0);
    for (int64_t tb = 0; tb < n; tb += kTokenBlock) {
      const int64_t nt = std::min(kTokenBlock, n - tb);
      for (int64_t t0 = 0; t0 < nt; t0 += 2) {
        const bool two = t0 + 1 < nt;
        const float* x0 = X + (tb + t0) * cols;
        const float* x1 = two ? X + (tb + t0 + 1) * cols : x0;
        __m256 a0[4], a1[4];
        for (int64_t r = 0; r < 4; ++r) {
          a0[r] = _mm256_setzero_ps();
          a1[r] = _mm256_setzero_ps();
        }
        int64_t k = 0;
        for (; k + 8 <= cols; k += 8) {
          const __m256 vx0 = _mm256_loadu_ps(x0 + k);
          const __m256 vx1 = _mm256_loadu_ps(x1 + k);
          for (int64_t r = 0; r < nr; ++r) {
            const __m256 vw =
                _mm256_loadu_ps(W + (r0 + r) * cols + k);
            a0[r] = _mm256_fmadd_ps(vw, vx0, a0[r]);
            a1[r] = _mm256_fmadd_ps(vw, vx1, a1[r]);
          }
        }
        alignas(32) float lanes0[8];
        alignas(32) float lanes1[8];
        for (int64_t r = 0; r < nr; ++r) {
          _mm256_store_ps(lanes0, a0[r]);
          _mm256_store_ps(lanes1, a1[r]);
          float s0 = 0.0f;
          float s1 = 0.0f;
          for (int i = 0; i < 8; ++i) {
            s0 += lanes0[i];
            s1 += lanes1[i];
          }
          for (int64_t kk = k; kk < cols; ++kk) {
            const float wv = W[(r0 + r) * cols + kk];
            s0 += wv * x0[kk];
            s1 += wv * x1[kk];
          }
          if (bias) {
            s0 += bias[r0 + r];
            s1 += bias[r0 + r];
          }
          Y[(tb + t0) * rows + r0 + r] = s0;
          if (two) Y[(tb + t0 + 1) * rows + r0 + r] = s1;
        }
      }
    }
  }
}

void gemm_f32_avx2(const float* W, int64_t rows, int64_t cols,
                   const float* X, int64_t n, float* Y, const float* bias) {
  const uint64_t groups = static_cast<uint64_t>((rows + 3) / 4);
  ThreadPool::instance().parallel_for(0, groups, [&](uint64_t gb, uint64_t ge) {
    gemm_f32_avx2_slice(W, rows, cols, X, n, Y, bias, gb, ge);
  });
}
#endif

void gemm_f32(const float* W, int64_t rows, int64_t cols, const float* X,
              int64_t n, float* Y, const float* bias = nullptr) {
  if (n == 0 || rows == 0 || cols == 0) return;
#ifdef WAN_DIT_X86_SIMD
  if (cpu_has_avx2_fma()) {
    gemm_f32_avx2(W, rows, cols, X, n, Y, bias);
    return;
  }
#endif
  gemm_f32_scalar(W, rows, cols, X, n, Y, bias);
}

// --- row-wise normalizations ------------------------------------------------

// PyTorch LayerNorm: biased variance, optional affine.
void layernorm_rows(const float* x, int64_t rows, int64_t dim, float eps,
                    const float* w, const float* b, float* y) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(rows),
                                      [&](uint64_t rb, uint64_t re) {
    for (uint64_t r = rb; r < re; ++r) {
      const float* row = x + r * dim;
      float* dst = y + r * dim;
      double sum = 0.0;
      for (int64_t i = 0; i < dim; ++i) sum += row[i];
      const double mean = sum / double(dim);
      double var = 0.0;
      for (int64_t i = 0; i < dim; ++i) {
        const double d = row[i] - mean;
        var += d * d;
      }
      var /= double(dim);
      const double inv = 1.0 / std::sqrt(var + double(eps));
      for (int64_t i = 0; i < dim; ++i) {
        double v = (row[i] - mean) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        dst[i] = float(v);
      }
    }
  });
}

// WanRMSNorm: x * rsqrt(mean(x^2) + eps) * weight over the full dim.
void rmsnorm_rows(const float* x, int64_t rows, int64_t dim, float eps,
                  const float* w, float* y) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(rows),
                                      [&](uint64_t rb, uint64_t re) {
    for (uint64_t r = rb; r < re; ++r) {
      const float* row = x + r * dim;
      float* dst = y + r * dim;
      double ss = 0.0;
      for (int64_t i = 0; i < dim; ++i) ss += double(row[i]) * row[i];
      const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
      for (int64_t i = 0; i < dim; ++i) dst[i] = row[i] * inv * w[i];
    }
  });
}

// y = norm * (1 + scale[row_group]) + shift[row_group], group per token row.
void modulate_rows(const float* normed, int64_t rows, int64_t dim,
                   const int32_t* row_group, const std::vector<float>& shift,
                   const std::vector<float>& scale, float* y) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(rows),
                                      [&](uint64_t rb, uint64_t re) {
    for (uint64_t r = rb; r < re; ++r) {
      const int32_t g = row_group ? row_group[r] : 0;
      const float* sh = shift.data() + int64_t(g) * dim;
      const float* sc = scale.data() + int64_t(g) * dim;
      const float* src = normed + r * dim;
      float* dst = y + r * dim;
      for (int64_t i = 0; i < dim; ++i)
        dst[i] = src[i] * (1.0f + sc[i]) + sh[i];
    }
  });
}

// First-order helpers keep the layout explicit: shift/scale are [groups, dim].

}  // namespace

struct WanDiffusionTransformer::Impl {
  WanDitConfig cfg;
  std::unique_ptr<safetensors::ShardedReader> reader;
  int64_t weight_bytes = 0;
  const WanLoraAdapter* lora = nullptr;
  size_t lora_applied = 0;
  std::map<std::string, std::vector<float>> lora_merged;

  struct Mat {
    const float* w = nullptr;  // [rows, cols], row-major (mmap)
    const float* b = nullptr;  // [rows], mmap
    int64_t rows = 0, cols = 0;
  };
  struct Norm {
    std::vector<float> w;  // copy (small)
  };
  struct Head {
    Mat q, k, v, o;
    Norm qn, kn;
    std::vector<float> mod;  // [6, dim]
  };
  struct Block {
    Mat sa_q, sa_k, sa_v, sa_o;
    Norm sa_qn, sa_kn;
    Mat ca_q, ca_k, ca_v, ca_o;
    Norm ca_qn, ca_kn;
    Mat ffn0, ffn2;
    Norm norm3_w;
    std::vector<float> norm3_b;
    std::vector<float> mod;  // [6, dim]
  };
  struct Core {
    Mat time0, time2, time_proj;
    Mat text0, text2;
    Mat patch_w;  // [dim, in_dim*pt*ph*pw]
    std::vector<float> patch_b;
    Mat head_w;  // [out_dim*pt*ph*pw, dim]
    std::vector<float> head_b;
    std::vector<float> head_mod;  // [2, dim]
  } core;
  std::vector<Block> blocks;

  std::expected<const float*, std::string> tensor_ptr(
      const std::string& name) const {
    const safetensors::ShardedTensor* t = reader->tensor(name);
    if (!t) return std::unexpected("missing tensor " + name);
    if (t->info.dtype != safetensors::DType::F32)
      return std::unexpected(name + ": expected F32");
    auto d = reader->tensor_data(name);
    if (!d) return std::unexpected("unreadable tensor " + name);
    return reinterpret_cast<const float*>(d->data());
  }

  std::expected<Mat, std::string> mat(const std::string& w,
                                      const std::string& b,
                                      std::vector<uint64_t> shape) {
    const safetensors::ShardedTensor* t = reader->tensor(w);
    if (!t) return std::unexpected("missing tensor " + w);
    if (t->info.dtype != safetensors::DType::F32)
      return std::unexpected(w + ": expected F32");
    if (t->info.shape.size() != shape.size())
      return std::unexpected(w + ": shape " + shape_string(t->info.shape) +
                             " != " + shape_string(shape));
    for (size_t i = 0; i < shape.size(); ++i)
      if (t->info.shape[i] != shape[i])
        return std::unexpected(w + ": shape " + shape_string(t->info.shape) +
                               " != " + shape_string(shape));
    auto d = reader->tensor_data(w);
    if (!d) return std::unexpected("unreadable tensor " + w);
    Mat m;
    m.w = reinterpret_cast<const float*>(d->data());
    m.rows = static_cast<int64_t>(shape[0]);
    m.cols = 1;
    for (size_t i = 1; i < shape.size(); ++i)
      m.cols *= static_cast<int64_t>(shape[i]);
    if (lora != nullptr) {
      auto it = lora->tensors.find(w);
      if (it != lora->tensors.end()) {
        const WanLoraTensor& lt = it->second;
        if (lt.rows != static_cast<uint64_t>(m.rows) ||
            lt.cols != static_cast<uint64_t>(m.cols))
          return std::unexpected(w + ": LoRA shape mismatch");
        auto slot = lora_merged.try_emplace(w).first;
        slot->second.assign(m.w, m.w + m.rows * m.cols);
        wan_lora_apply(lt, slot->second.data(), lt.rows, lt.cols);
        m.w = slot->second.data();
        ++lora_applied;
      }
    }
    if (!b.empty()) {
      auto bp = tensor_ptr(b);
      if (!bp) return std::unexpected(bp.error());
      m.b = *bp;
    }
    return m;
  }

  std::expected<std::vector<float>, std::string> vec(const std::string& name,
                                                     int64_t n) {
    const safetensors::ShardedTensor* t = reader->tensor(name);
    if (!t) return std::unexpected("missing tensor " + name);
    if (t->info.dtype != safetensors::DType::F32 ||
        t->info.n_elements != static_cast<uint64_t>(n))
      return std::unexpected(name + ": expected F32 [" + std::to_string(n) +
                             "]");
    auto d = reader->tensor_data(name);
    if (!d) return std::unexpected("unreadable tensor " + name);
    std::vector<float> out(static_cast<size_t>(n));
    std::memcpy(out.data(), d->data(), out.size() * sizeof(float));
    return out;
  }

  std::expected<void, std::string> load_config(const std::filesystem::path& dir) {
    auto text = read_text(dir / "config.json");
    if (!text) return std::unexpected(text.error());
    std::string error;
    auto root = safetensors::detail::parse_json(*text, &error);
    if (!root) return std::unexpected("config.json: " + error);
    auto int_of = [&](const char* key) -> std::expected<int64_t, std::string> {
      const auto* v = root->find(key);
      if (!v || !v->is_integer)
        return std::unexpected(std::string("config.json: ") + key +
                               " missing or not an integer");
      return v->integer;
    };
    for (auto [key, dest] :
         {std::pair{"dim", &cfg.dim},
          std::pair{"ffn_dim", &cfg.ffn_dim},
          std::pair{"num_heads", &cfg.num_heads},
          std::pair{"num_layers", &cfg.num_layers},
          std::pair{"in_dim", &cfg.in_dim},
          std::pair{"out_dim", &cfg.out_dim},
          std::pair{"freq_dim", &cfg.freq_dim},
          std::pair{"text_len", &cfg.text_len}}) {
      auto got = int_of(key);
      if (!got) return std::unexpected(got.error());
      *dest = *got;
    }
    const auto* td = root->find("text_dim");
    if (td && td->is_integer) cfg.text_dim = td->integer;
    const auto* eps = root->find("eps");
    if (eps && eps->type == safetensors::detail::JsonValue::Type::Number)
      cfg.eps = static_cast<float>(eps->number);
    const auto* ps = root->find("patch_size");
    if (ps && ps->type == safetensors::detail::JsonValue::Type::Array &&
        ps->array.size() == 3) {
      cfg.patch_t = static_cast<int64_t>(ps->array[0].number);
      cfg.patch_h = static_cast<int64_t>(ps->array[1].number);
      cfg.patch_w = static_cast<int64_t>(ps->array[2].number);
    }
    if (cfg.dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_heads <= 0 ||
        cfg.num_layers <= 0 || cfg.in_dim <= 0 || cfg.out_dim <= 0 ||
        cfg.freq_dim % 2 != 0 || cfg.text_dim <= 0 || cfg.text_len <= 0 ||
        cfg.dim % cfg.num_heads != 0)
      return std::unexpected("config.json: invalid Wan DiT geometry");
    if ((cfg.head_dim() % 2) != 0 || cfg.head_dim() < 6)
      return std::unexpected(
          "config.json: head_dim must be even and at least 6");
    if (cfg.patch_t != 1 || cfg.patch_h <= 0 || cfg.patch_w <= 0)
      return std::unexpected("config.json: only patch_t=1 is supported");
    return {};
  }

  std::expected<void, std::string> load() {
    const int64_t d = cfg.dim, f = cfg.ffn_dim, td = cfg.text_dim;
    const int64_t freq = cfg.freq_dim;
    const int64_t head_out = cfg.out_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
    if (auto m = mat("time_embedding.0.weight", "time_embedding.0.bias",
                     {uint64_t(d), uint64_t(freq)});
        m) core.time0 = *m; else return std::unexpected(m.error());
    if (auto m = mat("time_embedding.2.weight", "time_embedding.2.bias",
                     {uint64_t(d), uint64_t(d)});
        m) core.time2 = *m; else return std::unexpected(m.error());
    if (auto m = mat("time_projection.1.weight", "time_projection.1.bias",
                     {uint64_t(6 * d), uint64_t(d)});
        m) core.time_proj = *m; else return std::unexpected(m.error());
    if (auto m = mat("text_embedding.0.weight", "text_embedding.0.bias",
                     {uint64_t(d), uint64_t(td)});
        m) core.text0 = *m; else return std::unexpected(m.error());
    if (auto m = mat("text_embedding.2.weight", "text_embedding.2.bias",
                     {uint64_t(d), uint64_t(d)});
        m) core.text2 = *m; else return std::unexpected(m.error());
    if (auto m = mat("patch_embedding.weight", "patch_embedding.bias",
                     {uint64_t(d), uint64_t(cfg.in_dim),
                      uint64_t(cfg.patch_t), uint64_t(cfg.patch_h),
                      uint64_t(cfg.patch_w)});
        m) core.patch_w = *m; else return std::unexpected(m.error());
    if (auto b = vec("patch_embedding.bias", d); b)
      core.patch_b = std::move(*b); else return std::unexpected(b.error());
    if (auto m = mat("head.head.weight", "head.head.bias",
                     {uint64_t(head_out), uint64_t(d)});
        m) core.head_w = *m; else return std::unexpected(m.error());
    if (auto b = vec("head.head.bias", head_out); b)
      core.head_b = std::move(*b); else return std::unexpected(b.error());
    if (auto b = vec("head.modulation", 2 * d); b)
      core.head_mod = std::move(*b); else return std::unexpected(b.error());

    blocks.resize(static_cast<size_t>(cfg.num_layers));
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      Block& bl = blocks[static_cast<size_t>(l)];
      auto getm = [&](const std::string& w, const std::string& b,
                      std::vector<uint64_t> shape,
                      Mat* dst) -> std::expected<void, std::string> {
        auto m = mat(p + w, b.empty() ? "" : p + b, std::move(shape));
        if (!m) return std::unexpected(m.error());
        *dst = *m;
        return {};
      };
      const std::vector<uint64_t> sq = {uint64_t(d), uint64_t(d)};
      const std::vector<uint64_t> f0 = {uint64_t(f), uint64_t(d)};
      const std::vector<uint64_t> f2 = {uint64_t(d), uint64_t(f)};
      auto r = getm("self_attn.q.weight", "self_attn.q.bias", sq, &bl.sa_q);
      if (!r) return r;
      r = getm("self_attn.k.weight", "self_attn.k.bias", sq, &bl.sa_k);
      if (!r) return r;
      r = getm("self_attn.v.weight", "self_attn.v.bias", sq, &bl.sa_v);
      if (!r) return r;
      r = getm("self_attn.o.weight", "self_attn.o.bias", sq, &bl.sa_o);
      if (!r) return r;
      r = getm("cross_attn.q.weight", "cross_attn.q.bias", sq, &bl.ca_q);
      if (!r) return r;
      r = getm("cross_attn.k.weight", "cross_attn.k.bias", sq, &bl.ca_k);
      if (!r) return r;
      r = getm("cross_attn.v.weight", "cross_attn.v.bias", sq, &bl.ca_v);
      if (!r) return r;
      r = getm("cross_attn.o.weight", "cross_attn.o.bias", sq, &bl.ca_o);
      if (!r) return r;
      r = getm("ffn.0.weight", "ffn.0.bias", f0, &bl.ffn0);
      if (!r) return r;
      r = getm("ffn.2.weight", "ffn.2.bias", f2, &bl.ffn2);
      if (!r) return r;
      if (auto n = vec(p + "self_attn.norm_q.weight", d); n)
        bl.sa_qn.w = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "self_attn.norm_k.weight", d); n)
        bl.sa_kn.w = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "cross_attn.norm_q.weight", d); n)
        bl.ca_qn.w = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "cross_attn.norm_k.weight", d); n)
        bl.ca_kn.w = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "norm3.weight", d); n)
        bl.norm3_w.w = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "norm3.bias", d); n)
        bl.norm3_b = std::move(*n); else return std::unexpected(n.error());
      if (auto n = vec(p + "modulation", 6 * d); n)
        bl.mod = std::move(*n); else return std::unexpected(n.error());
    }
    if (lora != nullptr && lora_applied != lora->tensors.size()) {
      std::string missing;
      for (const auto& [name, lt] : lora->tensors) {
        (void)lt;
        if (lora_merged.find(name) == lora_merged.end()) {
          if (!missing.empty()) missing += ", ";
          missing += name;
        }
      }
      return std::unexpected("wan lora: target weight not found: " + missing);
    }
    return {};
  }

  // 1D sinusoidal embedding in float64, cast to f32: [cos, sin].
  void sinusoidal(double t, std::vector<float>& out) const {
    const int64_t freq = cfg.freq_dim, half = freq / 2;
    out.resize(static_cast<size_t>(freq));
    for (int64_t j = 0; j < half; ++j) {
      const double inv = std::pow(10000.0, -double(j) / double(half));
      const double arg = t * inv;
      out[static_cast<size_t>(j)] = static_cast<float>(std::cos(arg));
      out[static_cast<size_t>(half + j)] = static_cast<float>(std::sin(arg));
    }
  }

  // 3D RoPE tables for a (f, h, w) token grid: cos/sin [tokens, head_dim/2]
  // as float64, per the reference's complex128 multiply.
  struct RopeTables {
    int64_t tokens = 0;
    int64_t pairs = 0;
    std::vector<double> cos;  // tokens * pairs
    std::vector<double> sin;
  };

  void build_rope(int64_t f, int64_t h, int64_t w, RopeTables& t) const {
    const int64_t hd = cfg.head_dim();
    const int64_t c = hd / 2;
    const int64_t n1 = c / 3;
    const int64_t n0 = c - 2 * n1;
    t.tokens = f * h * w;
    t.pairs = c;
    t.cos.assign(static_cast<size_t>(t.tokens * c), 1.0);
    t.sin.assign(static_cast<size_t>(t.tokens * c), 0.0);
    std::vector<double> inv0(static_cast<size_t>(n0));
    std::vector<double> inv1(static_cast<size_t>(n1));
    for (int64_t j = 0; j < n0; ++j)
      inv0[static_cast<size_t>(j)] = std::pow(10000.0, -double(j) / double(n0));
    for (int64_t j = 0; j < n1; ++j)
      inv1[static_cast<size_t>(j)] = std::pow(10000.0, -double(j) / double(n1));
    const int64_t hw = h * w;
    for (int64_t fi = 0; fi < f; ++fi) {
      for (int64_t hi = 0; hi < h; ++hi) {
        for (int64_t wi = 0; wi < w; ++wi) {
          const int64_t tok = fi * hw + hi * w + wi;
          double* cs = t.cos.data() + tok * c;
          double* sn = t.sin.data() + tok * c;
          for (int64_t j = 0; j < n0; ++j) {
            const double a = double(fi) * inv0[static_cast<size_t>(j)];
            cs[j] = std::cos(a);
            sn[j] = std::sin(a);
          }
          for (int64_t j = 0; j < n1; ++j) {
            const double ah = double(hi) * inv1[static_cast<size_t>(j)];
            cs[n0 + j] = std::cos(ah);
            sn[n0 + j] = std::sin(ah);
            const double aw = double(wi) * inv1[static_cast<size_t>(j)];
            cs[n0 + n1 + j] = std::cos(aw);
            sn[n0 + n1 + j] = std::sin(aw);
          }
        }
      }
    }
  }

  // RoPE on q/k [tokens, dim] in place. Each head's 128 dims are 64 complex
  // pairs (consecutive dims), multiplied in float64 then stored back as f32.
  void apply_rope(float* x, int64_t tokens, const RopeTables& t) const {
    const int64_t heads = cfg.num_heads, hd = cfg.head_dim();
    const int64_t dim = heads * hd, pairs = hd / 2;
    const uint64_t total = static_cast<uint64_t>(tokens) *
                           static_cast<uint64_t>(heads);
    ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
      for (uint64_t idx = b; idx < e; ++idx) {
        const int64_t tok = static_cast<int64_t>(idx / uint64_t(heads));
        const int64_t head = static_cast<int64_t>(idx % uint64_t(heads));
        float* v = x + tok * dim + head * hd;
        const double* cs = t.cos.data() + tok * pairs;
        const double* sn = t.sin.data() + tok * pairs;
        for (int64_t j = 0; j < pairs; ++j) {
          const double x0 = v[2 * j], x1 = v[2 * j + 1];
          const double c = cs[j], s = sn[j];
          v[2 * j] = static_cast<float>(x0 * c - x1 * s);
          v[2 * j + 1] = static_cast<float>(x0 * s + x1 * c);
        }
      }
    });
  }

  // Full (non-causal) attention: out[q_rows, dim] attends to k/v[0..kv_rows).
  // q/k/v are [*, dim] laid out [row, head, head_dim].
  void attention(const float* q, const float* k, const float* v,
                 int64_t q_rows, int64_t kv_rows, float* out) const {
    const int64_t heads = cfg.num_heads, hd = cfg.head_dim();
    const int64_t dim = heads * hd;
    const float scale = 1.0f / std::sqrt(float(hd));
    const uint64_t total = static_cast<uint64_t>(q_rows) *
                           static_cast<uint64_t>(heads);
    ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
      std::vector<float> scores(static_cast<size_t>(kv_rows));
      for (uint64_t idx = b; idx < e; ++idx) {
        const int64_t qi = static_cast<int64_t>(idx / uint64_t(heads));
        const int64_t head = static_cast<int64_t>(idx % uint64_t(heads));
        const float* qv = q + qi * dim + head * hd;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int64_t ki = 0; ki < kv_rows; ++ki) {
          const float* kv = k + ki * dim + head * hd;
          float dot = 0.0f;
          for (int64_t i = 0; i < hd; ++i) dot += qv[i] * kv[i];
          dot *= scale;
          scores[static_cast<size_t>(ki)] = dot;
          max_s = std::max(max_s, dot);
        }
        double denom = 0.0;
        for (int64_t ki = 0; ki < kv_rows; ++ki) {
          const double ex = std::exp(double(scores[static_cast<size_t>(ki)] - max_s));
          scores[static_cast<size_t>(ki)] = static_cast<float>(ex);
          denom += ex;
        }
        const float inv = static_cast<float>(1.0 / denom);
        float* o = out + qi * dim + head * hd;
        for (int64_t i = 0; i < hd; ++i) o[i] = 0.0f;
        for (int64_t ki = 0; ki < kv_rows; ++ki) {
          const float wgt = scores[static_cast<size_t>(ki)] * inv;
          const float* vv = v + ki * dim + head * hd;
          for (int64_t i = 0; i < hd; ++i) o[i] += wgt * vv[i];
        }
      }
    });
  }

  void add_inplace(float* x, const float* y, int64_t n) const {
    ThreadPool::instance().parallel_for(
        0, static_cast<uint64_t>(n), [&](uint64_t begin, uint64_t end) {
          for (uint64_t i = begin; i < end; ++i) x[i] += y[i];
        });
  }
};

WanDiffusionTransformer::~WanDiffusionTransformer() = default;

std::expected<std::unique_ptr<WanDiffusionTransformer>, std::string>
WanDiffusionTransformer::load(const std::filesystem::path& dir,
                              const WanLoraAdapter* lora) {
  auto impl = std::make_unique<Impl>();
  impl->lora = lora;
  if (auto r = impl->load_config(dir); !r) return std::unexpected(r.error());
  auto reader = safetensors::ShardedReader::load(
      dir / "diffusion_pytorch_model.safetensors.index.json");
  if (!reader)
    return std::unexpected("index: " + reader.error().message);
  impl->reader =
      std::make_unique<safetensors::ShardedReader>(std::move(*reader));
  for (const auto& shard : impl->reader->shards())
    impl->weight_bytes += static_cast<int64_t>(shard.data_section().size());
  if (auto r = impl->load(); !r) return std::unexpected(r.error());
  return std::unique_ptr<WanDiffusionTransformer>(
      new WanDiffusionTransformer(std::move(impl)));
}

WanDiffusionTransformer::WanDiffusionTransformer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

const WanDitConfig& WanDiffusionTransformer::config() const noexcept {
  return impl_->cfg;
}

int64_t WanDiffusionTransformer::weight_bytes() const noexcept {
  return impl_->weight_bytes;
}

std::expected<std::vector<float>, std::string> WanDiffusionTransformer::forward(
    std::span<const float> hidden, int64_t f_lat, int64_t h_lat, int64_t w_lat,
    std::span<const float> token_timesteps, std::span<const float> text,
    WanDitDebug* debug) const {
  const WanDitConfig& cfg = impl_->cfg;
  const Impl& im = *impl_;
  if (f_lat <= 0 || h_lat <= 0 || w_lat <= 0)
    return std::unexpected("wan dit: bad latent geometry");
  if (h_lat % cfg.patch_h != 0 || w_lat % cfg.patch_w != 0)
    return std::unexpected("wan dit: latent grid must divide by the patch size");
  const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
  const int64_t tokens = f_lat * hp * wp;
  const int64_t dim = cfg.dim;
  const int64_t kern = cfg.in_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
  const int64_t head_out = cfg.out_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
  if (hidden.size() != static_cast<size_t>(cfg.in_dim * f_lat * h_lat * w_lat))
    return std::unexpected("wan dit: hidden size mismatch");
  if (token_timesteps.size() != static_cast<size_t>(tokens))
    return std::unexpected("wan dit: token_timesteps size mismatch");
  if (text.size() % static_cast<size_t>(cfg.text_dim) != 0)
    return std::unexpected("wan dit: text size mismatch");
  const int64_t text_rows = static_cast<int64_t>(text.size()) /
                            cfg.text_dim;
  if (text_rows <= 0 || text_rows > cfg.text_len)
    return std::unexpected("wan dit: text rows out of range");

  // --- per-token timestep groups -------------------------------------------
  std::map<float, int32_t> group_of;
  std::vector<int32_t> row_group(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    const float ts = token_timesteps[static_cast<size_t>(t)];
    auto [it, inserted] =
        group_of.emplace(ts, static_cast<int32_t>(group_of.size()));
    row_group[static_cast<size_t>(t)] = it->second;
  }
  const int64_t groups = static_cast<int64_t>(group_of.size());
  // time_embedding output e_pre[group, dim] and time_projection output
  // e0[group, 6, dim], already added to each block's / the head's modulation.
  std::vector<float> e_pre(static_cast<size_t>(groups * dim));
  std::vector<float> e0(static_cast<size_t>(groups * 6 * dim));
  {
    std::vector<float> sinus, h1, tproj_in;
    for (const auto& [ts, g] : group_of) {
      im.sinusoidal(double(ts), sinus);
      h1.assign(static_cast<size_t>(dim), 0.0f);
      gemm_f32(im.core.time0.w, dim, cfg.freq_dim, sinus.data(), 1, h1.data(),
               im.core.time0.b);
      for (int64_t i = 0; i < dim; ++i) h1[static_cast<size_t>(i)] = silu(h1[static_cast<size_t>(i)]);
      float* ep = e_pre.data() + int64_t(g) * dim;
      gemm_f32(im.core.time2.w, dim, dim, h1.data(), 1, ep, im.core.time2.b);
      tproj_in.resize(static_cast<size_t>(dim));
      for (int64_t i = 0; i < dim; ++i)
        tproj_in[static_cast<size_t>(i)] = silu(ep[i]);
      float* dst = e0.data() + int64_t(g) * 6 * dim;
      gemm_f32(im.core.time_proj.w, 6 * dim, dim, tproj_in.data(), 1, dst,
               im.core.time_proj.b);
    }
  }

  // --- patch embedding ------------------------------------------------------
  std::vector<float> patches(static_cast<size_t>(tokens * kern));
  for (int64_t f = 0; f < f_lat; ++f)
    for (int64_t ph = 0; ph < hp; ++ph)
      for (int64_t pw = 0; pw < wp; ++pw) {
        const int64_t tok = (f * hp + ph) * wp + pw;
        float* p = patches.data() + tok * kern;
        for (int64_t c = 0; c < cfg.in_dim; ++c)
          for (int64_t qh = 0; qh < cfg.patch_h; ++qh)
            for (int64_t qw = 0; qw < cfg.patch_w; ++qw)
              p[((c * cfg.patch_t) * cfg.patch_h + qh) * cfg.patch_w + qw] =
                  hidden[(((c * f_lat + f) * h_lat + (ph * cfg.patch_h + qh)) *
                          w_lat) +
                         (pw * cfg.patch_w + qw)];
      }
  std::vector<float> x(static_cast<size_t>(tokens * dim));
  gemm_f32(im.core.patch_w.w, dim, kern, patches.data(), tokens, x.data(),
           im.core.patch_w.b);

  // --- text conditioning: pad raw states to text_len, then text_embedding --
  std::vector<float> ctx_in(static_cast<size_t>(cfg.text_len * cfg.text_dim),
                            0.0f);
  std::memcpy(ctx_in.data(), text.data(),
              static_cast<size_t>(text_rows * cfg.text_dim) * sizeof(float));
  std::vector<float> ctx_h(static_cast<size_t>(cfg.text_len * dim));
  gemm_f32(im.core.text0.w, dim, cfg.text_dim, ctx_in.data(), cfg.text_len,
           ctx_h.data(), im.core.text0.b);
  for (float& v : ctx_h) v = gelu_tanh(v);
  std::vector<float> context(static_cast<size_t>(cfg.text_len * dim));
  gemm_f32(im.core.text2.w, dim, dim, ctx_h.data(), cfg.text_len,
           context.data(), im.core.text2.b);
  if (debug) debug->context = context;

  Impl::RopeTables rope;
  im.build_rope(f_lat, hp, wp, rope);

  std::vector<float> buf(static_cast<size_t>(tokens * dim));
  std::vector<float> qkv(static_cast<size_t>(3 * tokens * dim));
  float* q = qkv.data();
  float* k = qkv.data() + tokens * dim;
  float* v = qkv.data() + 2 * tokens * dim;
  std::vector<float> attn_out(static_cast<size_t>(tokens * dim));
  std::vector<float> proj_out(static_cast<size_t>(tokens * dim));
  std::vector<float> ctx_k(static_cast<size_t>(cfg.text_len * dim));
  std::vector<float> ctx_v(static_cast<size_t>(cfg.text_len * dim));

  // Per-block modulation vectors: shift/scale = block.modulation + e0.
  // Group layout inside e0: [group, 6, dim].
  std::vector<float> shift(static_cast<size_t>(groups * dim));
  std::vector<float> scale(static_cast<size_t>(groups * dim));

  const float eps = cfg.eps;
  for (int64_t l = 0; l < cfg.num_layers; ++l) {
    const Impl::Block& bl = im.blocks[static_cast<size_t>(l)];
    // --- self-attention: norm1 -> modulate -> qkv -> norms -> rope -> sdpa ->
    //     o -> gate
    layernorm_rows(x.data(), tokens, dim, eps, nullptr, nullptr, buf.data());
    for (int64_t g = 0; g < groups; ++g) {
      const float* eg = e0.data() + g * 6 * dim;
      float* sh = shift.data() + g * dim;
      float* sc = scale.data() + g * dim;
      for (int64_t i = 0; i < dim; ++i) {
        sh[i] = bl.mod[static_cast<size_t>(0 * dim + i)] + eg[0 * dim + i];
        sc[i] = bl.mod[static_cast<size_t>(1 * dim + i)] + eg[1 * dim + i];
      }
    }
    modulate_rows(buf.data(), tokens, dim, row_group.data(), shift, scale,
                  buf.data());
    gemm_f32(bl.sa_q.w, dim, dim, buf.data(), tokens, q, bl.sa_q.b);
    gemm_f32(bl.sa_k.w, dim, dim, buf.data(), tokens, k, bl.sa_k.b);
    gemm_f32(bl.sa_v.w, dim, dim, buf.data(), tokens, v, bl.sa_v.b);
    rmsnorm_rows(q, tokens, dim, eps, bl.sa_qn.w.data(), q);
    rmsnorm_rows(k, tokens, dim, eps, bl.sa_kn.w.data(), k);
    im.apply_rope(q, tokens, rope);
    im.apply_rope(k, tokens, rope);
    im.attention(q, k, v, tokens, tokens, attn_out.data());
    gemm_f32(bl.sa_o.w, dim, dim, attn_out.data(), tokens, proj_out.data(),
             bl.sa_o.b);
    // gate = block.modulation[2] + e0[2]
    for (int64_t t = 0; t < tokens; ++t) {
      const int32_t g = row_group[static_cast<size_t>(t)];
      const float* eg = e0.data() + int64_t(g) * 6 * dim + 2 * dim;
      const float* y = proj_out.data() + t * dim;
      float* xr = x.data() + t * dim;
      for (int64_t i = 0; i < dim; ++i) {
        const float gate = bl.mod[static_cast<size_t>(2 * dim + i)] + eg[i];
        xr[i] += y[i] * gate;
      }
    }
    if (debug && l == 0)
      debug->after_first_block.assign(x.begin(), x.end());

    // --- cross-attention: norm3 (affine LN) -> q -> RMSNorm -> heads;
    //     k/v from context (norm_k on k); full attention over text_len.
    layernorm_rows(x.data(), tokens, dim, eps, bl.norm3_w.w.data(),
                   bl.norm3_b.data(), buf.data());
    gemm_f32(bl.ca_q.w, dim, dim, buf.data(), tokens, q, bl.ca_q.b);
    rmsnorm_rows(q, tokens, dim, eps, bl.ca_qn.w.data(), q);
    gemm_f32(bl.ca_k.w, dim, dim, context.data(), cfg.text_len, ctx_k.data(),
             bl.ca_k.b);
    rmsnorm_rows(ctx_k.data(), cfg.text_len, dim, eps, bl.ca_kn.w.data(),
                 ctx_k.data());
    gemm_f32(bl.ca_v.w, dim, dim, context.data(), cfg.text_len, ctx_v.data(),
             bl.ca_v.b);
    im.attention(q, ctx_k.data(), ctx_v.data(), tokens, cfg.text_len,
                 attn_out.data());
    gemm_f32(bl.ca_o.w, dim, dim, attn_out.data(), tokens, proj_out.data(),
             bl.ca_o.b);
    im.add_inplace(x.data(), proj_out.data(), tokens * dim);

    // --- ffn: norm2 -> modulate -> GELU-tanh MLP -> gate
    layernorm_rows(x.data(), tokens, dim, eps, nullptr, nullptr, buf.data());
    for (int64_t g = 0; g < groups; ++g) {
      const float* eg = e0.data() + g * 6 * dim;
      float* sh = shift.data() + g * dim;
      float* sc = scale.data() + g * dim;
      for (int64_t i = 0; i < dim; ++i) {
        sh[i] = bl.mod[static_cast<size_t>(3 * dim + i)] + eg[3 * dim + i];
        sc[i] = bl.mod[static_cast<size_t>(4 * dim + i)] + eg[4 * dim + i];
      }
    }
    modulate_rows(buf.data(), tokens, dim, row_group.data(), shift, scale,
                  buf.data());
    std::vector<float> ffn_h(static_cast<size_t>(tokens * cfg.ffn_dim));
    gemm_f32(bl.ffn0.w, cfg.ffn_dim, dim, buf.data(), tokens, ffn_h.data(),
             bl.ffn0.b);
    for (float& val : ffn_h) val = gelu_tanh(val);
    gemm_f32(bl.ffn2.w, dim, cfg.ffn_dim, ffn_h.data(), tokens,
             proj_out.data(), bl.ffn2.b);
    for (int64_t t = 0; t < tokens; ++t) {
      const int32_t g = row_group[static_cast<size_t>(t)];
      const float* eg = e0.data() + int64_t(g) * 6 * dim + 5 * dim;
      const float* y = proj_out.data() + t * dim;
      float* xr = x.data() + t * dim;
      for (int64_t i = 0; i < dim; ++i) {
        const float gate = bl.mod[static_cast<size_t>(5 * dim + i)] + eg[i];
        xr[i] += y[i] * gate;
      }
    }
  }
  if (debug) debug->prehead.assign(x.begin(), x.end());

  // --- head: LayerNorm (no affine) * (1 + scale) + shift -> Linear -> patchify
  layernorm_rows(x.data(), tokens, dim, eps, nullptr, nullptr, buf.data());
  std::vector<float> hshift(static_cast<size_t>(groups * dim));
  std::vector<float> hscale(static_cast<size_t>(groups * dim));
  for (int64_t g = 0; g < groups; ++g) {
    const float* ep = e_pre.data() + g * dim;
    for (int64_t i = 0; i < dim; ++i) {
      hshift[static_cast<size_t>(g * dim + i)] =
          im.core.head_mod[static_cast<size_t>(i)] + ep[i];
      hscale[static_cast<size_t>(g * dim + i)] =
          im.core.head_mod[static_cast<size_t>(dim + i)] + ep[i];
    }
  }
  // modulate_rows expects shift/scale stride 6*dim; write the head form here.
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(tokens),
                                      [&](uint64_t rb, uint64_t re) {
    for (uint64_t r = rb; r < re; ++r) {
      const int32_t g = row_group[static_cast<size_t>(r)];
      const float* sh = hshift.data() + int64_t(g) * dim;
      const float* sc = hscale.data() + int64_t(g) * dim;
      const float* src = buf.data() + r * dim;
      float* dst = buf.data() + r * dim;
      for (int64_t i = 0; i < dim; ++i)
        dst[i] = src[i] * (1.0f + sc[i]) + sh[i];
    }
  });
  std::vector<float> head_pred(static_cast<size_t>(tokens * head_out));
  gemm_f32(im.core.head_w.w, head_out, dim, buf.data(), tokens,
           head_pred.data(), im.core.head_w.b);

  // --- unpatchify: [tokens, (patch_h, patch_w, c)] -> [c, f, h_lat, w_lat]
  std::vector<float> out(static_cast<size_t>(cfg.out_dim * f_lat * h_lat *
                                             w_lat));
  for (int64_t f = 0; f < f_lat; ++f)
    for (int64_t ph = 0; ph < hp; ++ph)
      for (int64_t pw = 0; pw < wp; ++pw) {
        const int64_t tok = (f * hp + ph) * wp + pw;
        const float* ho = head_pred.data() + tok * head_out;
        for (int64_t qh = 0; qh < cfg.patch_h; ++qh)
          for (int64_t qw = 0; qw < cfg.patch_w; ++qw)
            for (int64_t c = 0; c < cfg.out_dim; ++c) {
              const int64_t col =
                  ((qh * cfg.patch_w + qw) * cfg.out_dim + c);
              out[(((c * f_lat + f) * h_lat + (ph * cfg.patch_h + qh)) *
                   w_lat) +
                  (pw * cfg.patch_w + qw)] = ho[col];
            }
      }
  return out;
}

}  // namespace sonicboom::wan
