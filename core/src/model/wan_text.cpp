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

#include "sonicboom/model/wan_text.h"

#include "sonicboom/model/wan_pth.h"

#include <sonicboom/dtype.h>
#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WAN_X86_SIMD 1
#endif

namespace sonicboom::wan {
namespace {

constexpr float kGeluCoeff = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluCubic = 0.044715f;

float gelu_tanh(float x) {
  return 0.5f * x *
         (1.0f + std::tanh(kGeluCoeff * (x + kGeluCubic * x * x * x)));
}

int32_t relative_bucket(int64_t rel, int64_t num_buckets, int64_t max_dist) {
  const int64_t half = num_buckets / 2;
  const int64_t max_exact = half / 2;
  int64_t bucket = rel > 0 ? half : 0;
  const int64_t d = rel >= 0 ? rel : -rel;
  if (d < max_exact) return static_cast<int32_t>(bucket + d);
  const double scaled = std::log(static_cast<double>(d) / max_exact) /
                        std::log(static_cast<double>(max_dist) / max_exact) *
                        static_cast<double>(half - max_exact);
  int64_t large = max_exact + static_cast<int64_t>(scaled);
  if (large > half - 1) large = half - 1;
  return static_cast<int32_t>(bucket + large);
}

bool cpu_has_avx2_fma() {
#ifdef WAN_X86_SIMD
  static const bool supported = __builtin_cpu_supports("avx2") &&
                                __builtin_cpu_supports("fma");
  return supported;
#else
  return false;
#endif
}

// --- bf16 GEMM: Y[n, rows] = X[n, cols] @ W[rows, cols]^T ------------------
//
// W is raw bf16 row-major [rows, cols]; X and Y are f32. Accumulation is f32
// in a fixed k order, so the result is worker-count independent and identical
// between the AVX2 and scalar paths to float rounding.

void gemm_bf16_scalar(const uint16_t* W, int64_t rows, int64_t cols,
                      const float* X, int64_t n, float* Y) {
  const uint64_t groups = static_cast<uint64_t>((rows + 3) / 4);
  ThreadPool::instance().parallel_for(0, groups, [&](uint64_t gb, uint64_t ge) {
    std::vector<float> wbuf(4 * static_cast<size_t>(cols));
    for (uint64_t g = gb; g < ge; ++g) {
      const int64_t r0 = static_cast<int64_t>(g) * 4;
      const int64_t nr = std::min<int64_t>(4, rows - r0);
      for (int64_t r = 0; r < nr; ++r) {
        const uint16_t* wr = W + (r0 + r) * cols;
        float* dst = wbuf.data() + r * cols;
        for (int64_t k = 0; k < cols; ++k) dst[k] = bf16_to_f32(wr[k]);
      }
      for (int64_t t = 0; t < n; ++t) {
        const float* xt = X + t * cols;
        for (int64_t r = 0; r < nr; ++r) {
          const float* wr = wbuf.data() + r * cols;
          float acc = 0.0f;
          for (int64_t k = 0; k < cols; ++k) acc += wr[k] * xt[k];
          Y[t * rows + r0 + r] = acc;
        }
      }
    }
  });
}

#ifdef WAN_X86_SIMD
__attribute__((target("avx2,fma"))) void gemm_bf16_avx2_slice(
    const uint16_t* W, int64_t rows, int64_t cols, const float* X, int64_t n,
    float* Y, uint64_t gb, uint64_t ge) {
  constexpr int64_t kTokenBlock = 32;
  std::vector<float> wbuf(4 * static_cast<size_t>(cols));
  for (uint64_t g = gb; g < ge; ++g) {
    const int64_t r0 = static_cast<int64_t>(g) * 4;
    const int64_t nr = std::min<int64_t>(4, rows - r0);
    for (int64_t r = 0; r < nr; ++r) {
      const uint16_t* wr = W + (r0 + r) * cols;
      float* dst = wbuf.data() + r * cols;
      for (int64_t k = 0; k < cols; ++k) dst[k] = bf16_to_f32(wr[k]);
    }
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
            const __m256 vw = _mm256_loadu_ps(wbuf.data() + r * cols + k);
            a0[r] = _mm256_fmadd_ps(vw, vx0, a0[r]);
            a1[r] = _mm256_fmadd_ps(vw, vx1, a1[r]);
          }
        }
        float tail0[4] = {0, 0, 0, 0};
        float tail1[4] = {0, 0, 0, 0};
        for (; k < cols; ++k) {
          const float xv0 = x0[k];
          const float xv1 = x1[k];
          for (int64_t r = 0; r < nr; ++r) {
            const float wv = wbuf[static_cast<size_t>(r) * cols + k];
            tail0[r] += wv * xv0;
            tail1[r] += wv * xv1;
          }
        }
        alignas(32) float lanes0[8];
        alignas(32) float lanes1[8];
        for (int64_t r = 0; r < nr; ++r) {
          _mm256_store_ps(lanes0, a0[r]);
          _mm256_store_ps(lanes1, a1[r]);
          float s0 = tail0[r];
          float s1 = tail1[r];
          for (int i = 0; i < 8; ++i) {
            s0 += lanes0[i];
            s1 += lanes1[i];
          }
          Y[(tb + t0) * rows + r0 + r] = s0;
          if (two) Y[(tb + t0 + 1) * rows + r0 + r] = s1;
        }
      }
    }
  }
}

void gemm_bf16_avx2(const uint16_t* W, int64_t rows, int64_t cols,
                    const float* X, int64_t n, float* Y) {
  const uint64_t groups = static_cast<uint64_t>((rows + 3) / 4);
  ThreadPool::instance().parallel_for(0, groups, [&](uint64_t gb, uint64_t ge) {
    gemm_bf16_avx2_slice(W, rows, cols, X, n, Y, gb, ge);
  });
}
#endif

void gemm_bf16(const uint16_t* W, int64_t rows, int64_t cols, const float* X,
               int64_t n, float* Y) {
#ifdef WAN_X86_SIMD
  if (cpu_has_avx2_fma()) {
    gemm_bf16_avx2(W, rows, cols, X, n, Y);
    return;
  }
#endif
  gemm_bf16_scalar(W, rows, cols, X, n, Y);
}

// --- T5 attention kernel for one head --------------------------------------
//
// q, k, v are [L, dim] laid out [t, head, head_dim]; pos_bias is
// [num_buckets, num_heads] f32; bucket points at the [L, L] bucket table.

void attn_head_scalar(int64_t L, int64_t head, int64_t heads, int64_t hd,
                      const float* q, const float* k, const float* v,
                      const float* pos_bias, const int32_t* buckets, float* out,
                      std::vector<float>& scores) {
  const int64_t dim = heads * hd;
  scores.resize(static_cast<size_t>(L));
  for (int64_t qi = 0; qi < L; ++qi) {
    const float* qv = q + qi * dim + head * hd;
    const int32_t* brow = buckets + qi * L;
    float max_score = -std::numeric_limits<float>::infinity();
    for (int64_t ki = 0; ki < L; ++ki) {
      const float* kv = k + ki * dim + head * hd;
      float dot = 0.0f;
      for (int64_t i = 0; i < hd; ++i) dot += qv[i] * kv[i];
      dot += pos_bias[static_cast<size_t>(brow[ki]) * heads + head];
      scores[static_cast<size_t>(ki)] = dot;
      max_score = std::max(max_score, dot);
    }
    float denom = 0.0f;
    for (int64_t ki = 0; ki < L; ++ki) {
      const float e = std::exp(scores[static_cast<size_t>(ki)] - max_score);
      scores[static_cast<size_t>(ki)] = e;
      denom += e;
    }
    const float inv = 1.0f / denom;
    float* o = out + qi * dim + head * hd;
    for (int64_t i = 0; i < hd; ++i) o[i] = 0.0f;
    for (int64_t ki = 0; ki < L; ++ki) {
      const float wgt = scores[static_cast<size_t>(ki)] * inv;
      const float* vv = v + ki * dim + head * hd;
      for (int64_t i = 0; i < hd; ++i) o[i] += wgt * vv[i];
    }
  }
}

#ifdef WAN_X86_SIMD
__attribute__((target("avx2,fma"))) void attn_head_avx2(
    int64_t L, int64_t head, int64_t heads, int64_t hd, const float* q,
    const float* k, const float* v, const float* pos_bias,
    const int32_t* buckets, float* out, std::vector<float>& scores) {
  const int64_t dim = heads * hd;
  const int64_t steps = hd / 8;  // hd == 64 in UMT5-XXL
  scores.resize(static_cast<size_t>(L));
  for (int64_t qi = 0; qi < L; ++qi) {
    const float* qv = q + qi * dim + head * hd;
    const int32_t* brow = buckets + qi * L;
    __m256 qreg[32];
    for (int64_t s = 0; s < steps; ++s)
      qreg[s] = _mm256_loadu_ps(qv + s * 8);
    float max_score = -std::numeric_limits<float>::infinity();
    for (int64_t ki = 0; ki < L; ++ki) {
      const float* kv = k + ki * dim + head * hd;
      __m256 acc = _mm256_setzero_ps();
      for (int64_t s = 0; s < steps; ++s)
        acc = _mm256_fmadd_ps(qreg[s], _mm256_loadu_ps(kv + s * 8), acc);
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, acc);
      float dot = 0.0f;
      for (int i = 0; i < 8; ++i) dot += lanes[i];
      dot += pos_bias[static_cast<size_t>(brow[ki]) * heads + head];
      scores[static_cast<size_t>(ki)] = dot;
      max_score = std::max(max_score, dot);
    }
    float denom = 0.0f;
    for (int64_t ki = 0; ki < L; ++ki) {
      const float e = std::exp(scores[static_cast<size_t>(ki)] - max_score);
      scores[static_cast<size_t>(ki)] = e;
      denom += e;
    }
    const float inv = 1.0f / denom;
    __m256 acc[32];
    for (int64_t s = 0; s < steps; ++s) acc[s] = _mm256_setzero_ps();
    for (int64_t ki = 0; ki < L; ++ki) {
      const float wgt = scores[static_cast<size_t>(ki)] * inv;
      const __m256 vw = _mm256_set1_ps(wgt);
      const float* vv = v + ki * dim + head * hd;
      for (int64_t s = 0; s < steps; ++s)
        acc[s] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vv + s * 8), acc[s]);
    }
    float* o = out + qi * dim + head * hd;
    for (int64_t s = 0; s < steps; ++s) _mm256_storeu_ps(o + s * 8, acc[s]);
  }
}
#endif

void run_attention(int64_t L, int64_t heads, int64_t hd, const float* q,
                   const float* k, const float* v, const float* pos_bias,
                   const int32_t* buckets, float* out) {
#ifdef WAN_X86_SIMD
  if (cpu_has_avx2_fma() && hd % 8 == 0 && hd <= 256) {
    ThreadPool::instance().parallel_for(
        0, static_cast<uint64_t>(heads), [&](uint64_t hb, uint64_t he) {
          std::vector<float> scores;
          for (uint64_t h = hb; h < he; ++h)
            attn_head_avx2(L, static_cast<int64_t>(h), heads, hd, q, k, v,
                           pos_bias, buckets, out, scores);
        });
    return;
  }
#endif
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(heads), [&](uint64_t hb, uint64_t he) {
        std::vector<float> scores;
        for (uint64_t h = hb; h < he; ++h)
          attn_head_scalar(L, static_cast<int64_t>(h), heads, hd, q, k, v,
                           pos_bias, buckets, out, scores);
      });
}

void t5_layer_norm(const float* x, const float* weight, float eps, int64_t rows,
                   int64_t dim, float* out) {
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(rows), [&](uint64_t rb, uint64_t re) {
        for (uint64_t r = rb; r < re; ++r) {
          const float* src = x + r * dim;
          float* dst = out + r * dim;
          float sum_sq = 0.0f;
          for (int64_t i = 0; i < dim; ++i) sum_sq += src[i] * src[i];
          const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
          for (int64_t i = 0; i < dim; ++i)
            dst[i] = src[i] * inv * weight[i];
        }
      });
}

}  // namespace

struct WanTextEncoder::Impl {
  WanTextConfig cfg;
  std::unique_ptr<PthArchive> archive;
  int64_t weight_bytes = 0;

  const uint16_t* embed = nullptr;  // [vocab, dim]
  std::vector<float> final_norm;

  struct Layer {
    const uint16_t* q = nullptr;
    const uint16_t* k = nullptr;
    const uint16_t* v = nullptr;
    const uint16_t* o = nullptr;
    const uint16_t* fc1 = nullptr;
    const uint16_t* gate = nullptr;
    const uint16_t* fc2 = nullptr;
    std::vector<float> norm1;
    std::vector<float> norm2;
    std::vector<float> pos_bias;  // [num_buckets, num_heads]
  };
  std::vector<Layer> layers;
};

WanTextEncoder::WanTextEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
WanTextEncoder::~WanTextEncoder() = default;

void WanTextEncoder::drop_cache() const noexcept {
  if (impl_ && impl_->archive) impl_->archive->release_pages();
}

std::expected<std::unique_ptr<WanTextEncoder>, std::string> WanTextEncoder::load(
    const std::filesystem::path& pth_path) {
  auto archive = PthArchive::open(pth_path);
  if (!archive) return std::unexpected(archive.error());

  auto impl = std::make_unique<Impl>();
  impl->archive = std::move(*archive);
  const WanTextConfig& c = impl->cfg;
  const int64_t dim = c.dim;
  const int64_t ffn = c.ffn_dim;

  auto find_t = [&](const std::string& name,
                    std::initializer_list<int64_t> shape,
                    PthDType want) -> std::expected<const PthTensor*, std::string> {
    const PthTensor* t = impl->archive->find(name);
    if (!t) return std::unexpected("missing tensor " + name);
    if (t->dtype != want)
      return std::unexpected(name + ": unexpected tensor dtype");
    if (t->shape.size() != shape.size())
      return std::unexpected(name + ": unexpected tensor rank");
    size_t i = 0;
    for (int64_t d : shape) {
      if (t->shape[i++] != d)
        return std::unexpected(name + ": unexpected tensor shape");
    }
    return t;
  };
  auto find_linear = [&](const std::string& name, int64_t rows, int64_t cols)
      -> std::expected<const uint16_t*, std::string> {
    auto t = find_t(name, {rows, cols}, PthDType::BFloat16);
    if (!t) return std::unexpected(t.error());
    return static_cast<const uint16_t*>(impl->archive->bytes(**t));
  };
  auto read_f32 = [&](const std::string& name, int64_t n,
                      std::vector<float>& out) -> std::string {
    const PthTensor* t = impl->archive->find(name);
    if (!t) return "missing tensor " + name;
    if (t->numel != n) return name + ": unexpected size";
    out.resize(static_cast<size_t>(n));
    if (t->dtype == PthDType::BFloat16) {
      const auto* p = static_cast<const uint16_t*>(impl->archive->bytes(*t));
      for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (t->dtype == PthDType::Float32) {
      const auto* p = static_cast<const float*>(impl->archive->bytes(*t));
      std::memcpy(out.data(), p, sizeof(float) * n);
    } else {
      return name + ": unsupported dtype";
    }
    return {};
  };

  {
    auto t = find_linear("token_embedding.weight", c.vocab_size, dim);
    if (!t) return std::unexpected(t.error());
    impl->embed = *t;
  }
  if (auto e = read_f32("norm.weight", dim, impl->final_norm); !e.empty())
    return std::unexpected(e);

  impl->layers.resize(static_cast<size_t>(c.num_layers));
  for (int64_t l = 0; l < c.num_layers; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    auto& lay = impl->layers[static_cast<size_t>(l)];
    auto grab = [&](const std::string& name, int64_t rows, int64_t cols,
                    const uint16_t*& dst) -> std::string {
      auto t = find_linear(p + name, rows, cols);
      if (!t) return t.error();
      dst = *t;
      return {};
    };
    std::string err = grab("attn.q.weight", dim, dim, lay.q);
    if (err.empty()) err = grab("attn.k.weight", dim, dim, lay.k);
    if (err.empty()) err = grab("attn.v.weight", dim, dim, lay.v);
    if (err.empty()) err = grab("attn.o.weight", dim, dim, lay.o);
    if (err.empty()) err = grab("ffn.fc1.weight", ffn, dim, lay.fc1);
    if (err.empty()) err = grab("ffn.gate.0.weight", ffn, dim, lay.gate);
    if (err.empty()) err = grab("ffn.fc2.weight", dim, ffn, lay.fc2);
    if (!err.empty()) return std::unexpected(err);
    if (auto e = read_f32(p + "norm1.weight", dim, lay.norm1); !e.empty())
      return std::unexpected(e);
    if (auto e = read_f32(p + "norm2.weight", dim, lay.norm2); !e.empty())
      return std::unexpected(e);
    if (auto e = read_f32(p + "pos_embedding.embedding.weight",
                          c.num_buckets * c.num_heads, lay.pos_bias);
        !e.empty())
      return std::unexpected(e);
  }

  for (const auto& t : impl->archive->tensors())
    impl->weight_bytes += static_cast<int64_t>(t.byte_size);
  return std::unique_ptr<WanTextEncoder>(new WanTextEncoder(std::move(impl)));
}

WanTextStates WanTextEncoder::forward(std::span<const int32_t> ids) const {
  const WanTextConfig& c = impl_->cfg;
  WanTextStates states;
  int64_t L = static_cast<int64_t>(ids.size());
  if (L > c.text_len) L = c.text_len;
  if (L <= 0 || !impl_) return states;
  const int64_t D = c.dim;
  const int64_t FFN = c.ffn_dim;
  const int64_t heads = c.num_heads;
  const int64_t hd = D / heads;

  std::vector<float> x(static_cast<size_t>(L * D));
  for (int64_t t = 0; t < L; ++t) {
    int64_t id = ids[static_cast<size_t>(t)];
    if (id < 0 || id >= c.vocab_size) id = 0;
    const uint16_t* row = impl_->embed + id * D;
    float* dst = x.data() + t * D;
    for (int64_t i = 0; i < D; ++i) dst[i] = bf16_to_f32(row[i]);
  }

  std::vector<int32_t> buckets(static_cast<size_t>(L * L));
  for (int64_t qi = 0; qi < L; ++qi)
    for (int64_t ki = 0; ki < L; ++ki)
      buckets[static_cast<size_t>(qi * L + ki)] =
          relative_bucket(ki - qi, c.num_buckets, c.max_distance);

  std::vector<float> normed(static_cast<size_t>(L * D));
  std::vector<float> q(static_cast<size_t>(L * D));
  std::vector<float> k(static_cast<size_t>(L * D));
  std::vector<float> v(static_cast<size_t>(L * D));
  std::vector<float> attn(static_cast<size_t>(L * D));
  std::vector<float> proj(static_cast<size_t>(L * D));
  std::vector<float> hidden(static_cast<size_t>(L * FFN));
  std::vector<float> gate(static_cast<size_t>(L * FFN));

  for (const auto& lay : impl_->layers) {
    t5_layer_norm(x.data(), lay.norm1.data(), c.eps, L, D, normed.data());
    gemm_bf16(lay.q, D, D, normed.data(), L, q.data());
    gemm_bf16(lay.k, D, D, normed.data(), L, k.data());
    gemm_bf16(lay.v, D, D, normed.data(), L, v.data());
    run_attention(L, heads, hd, q.data(), k.data(), v.data(),
                  lay.pos_bias.data(), buckets.data(), attn.data());
    gemm_bf16(lay.o, D, D, attn.data(), L, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    t5_layer_norm(x.data(), lay.norm2.data(), c.eps, L, D, normed.data());
    gemm_bf16(lay.fc1, FFN, D, normed.data(), L, hidden.data());
    gemm_bf16(lay.gate, FFN, D, normed.data(), L, gate.data());
    for (size_t i = 0; i < hidden.size(); ++i)
      hidden[i] *= gelu_tanh(gate[i]);
    gemm_bf16(lay.fc2, D, FFN, hidden.data(), L, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
  }

  states.tokens = L;
  states.dim = D;
  states.values.resize(static_cast<size_t>(L * D));
  t5_layer_norm(x.data(), impl_->final_norm.data(), c.eps, L, D,
                states.values.data());
  return states;
}

const WanTextConfig& WanTextEncoder::config() const noexcept {
  return impl_->cfg;
}

int64_t WanTextEncoder::weight_bytes() const noexcept {
  return impl_->weight_bytes;
}

}  // namespace sonicboom::wan
