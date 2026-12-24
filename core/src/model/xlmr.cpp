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

#include <sonicboom/model/xlmr.h>

#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul.h>
#include <sonicboom/thread_pool.h>

#include "xlmr_internal.h"
#include "../safetensors/json.h"
#if defined(SONICBOOM_USE_CUDA)
#include "xlmr_cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <expected>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::xlmr {
namespace detail {
namespace {

using safetensors::detail::JsonValue;

std::expected<std::string, std::string> read_text_file(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + path.string());
  std::vector<char> buf((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  if (!in.good() && !in.eof()) {
    return std::unexpected("cannot read " + path.string());
  }
  return std::string(buf.begin(), buf.end());
}

const JsonValue* require_number(const JsonValue& obj, const char* key) {
  const JsonValue* v = obj.find(key);
  if (!v || v->type != JsonValue::Type::Number) return nullptr;
  return v;
}

bool shape_equal(const std::vector<uint64_t>& a,
                 const std::vector<int64_t>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != static_cast<uint64_t>(b[i])) return false;
  }
  return true;
}

bool shape_equal(const std::vector<int64_t>& a,
                 const std::vector<int64_t>& b) {
  return a == b;
}

int64_t product(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t s : shape) n *= s;
  return n;
}

bool load_vec(const WeightSource& src, const std::string& name,
              const std::vector<int64_t>& shape, std::vector<float>* out,
              std::string* err) {
  const float* p = src.tensor(name, shape, err);
  if (!p) return false;
  const int64_t n = product(shape);
  out->resize(static_cast<size_t>(n));
  if (n > 0) std::memcpy(out->data(), p, static_cast<size_t>(n) * sizeof(float));
  return true;
}

bool copy_matrix(const WeightSource& src, const std::string& name, int64_t rows,
                 int64_t cols, std::vector<float>* f32, QuantMat* q,
                 std::string* err) {
  auto mr = src.matrix(name, rows, cols);
  if (!mr) {
    if (err) *err = mr.error();
    return false;
  }
  if (mr->quantized) {
    q->qtype = mr->qtype;
    q->rows = rows;
    q->cols = cols;
    q->bytes.assign(mr->packed.begin(), mr->packed.end());
    f32->clear();
  } else {
    f32->assign(mr->f32, mr->f32 + static_cast<size_t>(rows * cols));
    q->bytes.clear();
  }
  return true;
}

bool load_dense(const WeightSource& src, const std::string& base, int64_t out,
                int64_t in, DenseW* w, std::string* err) {
  w->out = out;
  w->in = in;
  return copy_matrix(src, base + ".weight", out, in, &w->w, &w->q, err) &&
         load_vec(src, base + ".bias", {out}, &w->b, err);
}

bool load_norm(const WeightSource& src, const std::string& base, int64_t dim,
               NormW* n, std::string* err) {
  n->dim = dim;
  return load_vec(src, base + ".weight", {dim}, &n->g, err) &&
         load_vec(src, base + ".bias", {dim}, &n->b, err);
}

// ---------------------------------------------------------------------------
// CPU primitives (deterministic fixed accumulation order)
// ---------------------------------------------------------------------------

// Quantized projection: x is position-major [m][k] and y is [m][n], which is
// the layout the quantized matmul reads/writes directly (each position's row
// contiguous); add the F32 bias in place afterwards. The CPU path uses the
// q8_K (legacy: q8_0) activation-quantized kernels, matching the project's
// llama.cpp-CPU semantics and staying deterministic for any worker count.
bool linear_quant_cpu(const float* x, int64_t m, int64_t k, const DenseW& w,
                      float* y, std::vector<float>* /*xt*/,
                      std::vector<float>* /*yt*/) {
  const int64_t n = w.out;
  const auto view = w.q.view();
  const bool ok = quant::matmul_f32_q8_K(
      view, std::span<const float>(x, static_cast<size_t>(m * k)),
      std::span<float>(y, static_cast<size_t>(m * n)),
      static_cast<uint64_t>(m));
  if (!ok) return false;
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(m), [&](uint64_t begin, uint64_t end) {
        for (uint64_t row = begin; row < end; ++row) {
          float* yr = y + row * static_cast<uint64_t>(n);
          for (int64_t j = 0; j < n; ++j)
            yr[j] += w.b[static_cast<size_t>(j)];
        }
      });
  return true;
}

bool linear_cpu(const float* x, int64_t m, int64_t k, const DenseW& w,
                float* y, std::vector<float>* xt, std::vector<float>* yt) {
  const int64_t n = w.out;
  if (w.q.present()) return linear_quant_cpu(x, m, k, w, y, xt, yt);
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(m), [&](uint64_t begin, uint64_t end) {
        for (uint64_t row = begin; row < end; ++row) {
          const float* xr = x + row * static_cast<uint64_t>(k);
          float* yr = y + row * static_cast<uint64_t>(n);
          for (int64_t j = 0; j < n; ++j) {
            const float* wr = w.w.data() + j * k;
            float sum = w.b[static_cast<size_t>(j)];
            for (int64_t i = 0; i < k; ++i) sum += xr[i] * wr[i];
            yr[j] = sum;
          }
        }
      });
  return true;
}

void layer_norm_cpu(const float* x, int64_t rows, int64_t dim,
                    const NormW& norm, double eps, float* y) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(rows),
                                     [&](uint64_t begin, uint64_t end) {
    for (uint64_t r = begin; r < end; ++r) {
      const float* xr = x + r * static_cast<uint64_t>(dim);
      float* yr = y + r * static_cast<uint64_t>(dim);
      double sum = 0.0;
      for (int64_t i = 0; i < dim; ++i) sum += static_cast<double>(xr[i]);
      const double mean = sum / static_cast<double>(dim);
      double var = 0.0;
      for (int64_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(xr[i]) - mean;
        var += d * d;
      }
      const double inv = 1.0 / std::sqrt(var / static_cast<double>(dim) + eps);
      for (int64_t i = 0; i < dim; ++i) {
        const double v = (static_cast<double>(xr[i]) - mean) * inv;
        yr[i] = static_cast<float>(v * static_cast<double>(norm.g[static_cast<size_t>(i)]) +
                                   static_cast<double>(norm.b[static_cast<size_t>(i)]));
      }
    }
  });
}

void gelu_cpu(float* x, int64_t n) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(n),
                                     [&](uint64_t begin, uint64_t end) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (uint64_t i = begin; i < end; ++i) {
      const float v = x[i];
      x[i] = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
    }
  });
}

void add_inplace_cpu(float* x, const float* y, int64_t n) {
  ThreadPool::instance().parallel_for(0, static_cast<uint64_t>(n),
                                     [&](uint64_t begin, uint64_t end) {
    for (uint64_t i = begin; i < end; ++i) x[i] += y[i];
  });
}

bool attention_cpu(const float* x, const uint8_t* mask, int64_t B, int64_t S,
                   const Config& cfg, const LayerW& lw, std::vector<float>* out,
                   std::vector<float>* qkv_scratch, std::vector<float>* xt,
                   std::vector<float>* yt) {
  const int64_t H = cfg.hidden_size;
  const int64_t heads = cfg.num_attention_heads;
  const int64_t Dh = cfg.head_dim();
  const int64_t M = B * S;
  // q/k/v projections share one scratch [3][M*H].
  qkv_scratch->resize(static_cast<size_t>(3 * M * H));
  float* q = qkv_scratch->data();
  float* k = q + M * H;
  float* v = k + M * H;
  if (!linear_cpu(x, M, H, lw.q, q, xt, yt) ||
      !linear_cpu(x, M, H, lw.k, k, xt, yt) ||
      !linear_cpu(x, M, H, lw.v, v, xt, yt)) {
    return false;
  }
  out->assign(static_cast<size_t>(M * H), 0.0f);

  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(B * heads),
      [&](uint64_t begin, uint64_t end) {
        std::vector<float> probs(static_cast<size_t>(S));
        for (uint64_t bh = begin; bh < end; ++bh) {
          const int64_t b = static_cast<int64_t>(bh) / heads;
          const int64_t h = static_cast<int64_t>(bh) % heads;
          const uint8_t* mb = mask + b * S;
          for (int64_t i = 0; i < S; ++i) {
            const float* qi = q + (b * S + i) * H + h * Dh;
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) {
                probs[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity();
                continue;
              }
              const float* kj = k + (b * S + j) * H + h * Dh;
              float dot = 0.0f;
              for (int64_t d = 0; d < Dh; ++d) dot += qi[d] * kj[d];
              const float s = dot * scale;
              probs[static_cast<size_t>(j)] = s;
              if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) continue;
              const float e = std::exp(probs[static_cast<size_t>(j)] - mx);
              probs[static_cast<size_t>(j)] = e;
              sum += e;
            }
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            float* oi = out->data() + (b * S + i) * H + h * Dh;
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) continue;
              const float p = probs[static_cast<size_t>(j)] * inv;
              const float* vj = v + (b * S + j) * H + h * Dh;
              for (int64_t d = 0; d < Dh; ++d) oi[d] += p * vj[d];
            }
          }
        }
      });
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// WeightSource
// ---------------------------------------------------------------------------

std::expected<WeightSource, std::string> WeightSource::open(
    const std::filesystem::path& dir) {
  WeightSource src;
  const auto gguf_path = dir / "model.gguf";
  const auto st_path = dir / "model.safetensors";
  const auto pth_path = dir / "pytorch_model.bin";
  std::error_code ec;
  if (std::filesystem::exists(gguf_path, ec)) {
    auto r = gguf::Reader::map(gguf_path);
    if (!r) {
      return std::unexpected("xlmr: " + gguf_path.string() + ": " +
                             r.error().message);
    }
    src.gg_.emplace(std::move(*r));
    return src;
  }
  if (std::filesystem::exists(st_path, ec)) {
    auto r = safetensors::Reader::load(st_path);
    if (!r) return std::unexpected("xlmr: " + st_path.string() + ": " + r.error().message);
    src.st_.emplace(std::move(*r));
    return src;
  }
  if (std::filesystem::exists(pth_path, ec)) {
    auto r = wan::PthArchive::open(pth_path);
    if (!r) return std::unexpected("xlmr: " + r.error());
    src.pth_ = std::move(*r);
    return src;
  }
  return std::unexpected(
      "xlmr: no model.gguf, model.safetensors or pytorch_model.bin in " +
      dir.string());
}

const float* WeightSource::tensor(const std::string& name,
                                  const std::vector<int64_t>& shape,
                                  std::string* err) const {
  if (gg_) {
    const gguf::TensorInfo* t = gg_->tensor(name);
    if (!t) {
      if (err) *err = "xlmr: missing tensor " + name;
      return nullptr;
    }
    if (t->type != 0) {
      if (err) *err = "xlmr: tensor " + name + " is not F32";
      return nullptr;
    }
    if (t->dims.size() != shape.size()) {
      if (err) {
        *err = "xlmr: tensor " + name + " has unexpected shape (expected " +
               std::to_string(product(shape)) + " elements)";
      }
      return nullptr;
    }
    for (size_t i = 0; i < shape.size(); ++i) {
      if (t->dims[i] != static_cast<uint64_t>(shape[shape.size() - 1 - i])) {
        if (err) {
          *err = "xlmr: tensor " + name + " has unexpected shape (expected " +
                 std::to_string(product(shape)) + " elements)";
        }
        return nullptr;
      }
    }
    auto data = gg_->tensor_data(*t);
    if (!data ||
        data->size() != static_cast<size_t>(product(shape)) * sizeof(float)) {
      if (err) *err = "xlmr: bad data range for " + name;
      return nullptr;
    }
    return reinterpret_cast<const float*>(data->data());
  }
  if (st_) {
    const safetensors::TensorInfo* t = st_->tensor(name);
    if (!t) {
      if (err) *err = "xlmr: missing tensor " + name;
      return nullptr;
    }
    if (t->dtype != safetensors::DType::F32) {
      if (err) *err = "xlmr: tensor " + name + " is not F32";
      return nullptr;
    }
    if (!shape_equal(t->shape, shape)) {
      if (err) {
        *err = "xlmr: tensor " + name + " has unexpected shape (expected " +
               std::to_string(product(shape)) + " elements)";
      }
      return nullptr;
    }
    auto data = st_->tensor_data(*t);
    if (!data || data->size() != static_cast<size_t>(product(shape)) * sizeof(float)) {
      if (err) *err = "xlmr: bad data range for " + name;
      return nullptr;
    }
    return reinterpret_cast<const float*>(data->data());
  }
  if (pth_) {
    const wan::PthTensor* t = pth_->find(name);
    if (!t) {
      if (err) *err = "xlmr: missing tensor " + name;
      return nullptr;
    }
    if (t->dtype != wan::PthDType::Float32) {
      if (err) *err = "xlmr: tensor " + name + " is not Float32";
      return nullptr;
    }
    if (!shape_equal(t->shape, shape)) {
      if (err) {
        *err = "xlmr: tensor " + name + " has unexpected shape (expected " +
               std::to_string(product(shape)) + " elements)";
      }
      return nullptr;
    }
    return reinterpret_cast<const float*>(pth_->bytes(*t));
  }
  if (err) *err = "xlmr: empty weight source";
  return nullptr;
}

std::expected<const float*, std::string> WeightSource::optional_tensor(
    const std::string& name, const std::vector<int64_t>& shape) const {
  if (gg_) {
    if (!gg_->tensor(name)) return static_cast<const float*>(nullptr);
  } else if (st_) {
    if (!st_->tensor(name)) return static_cast<const float*>(nullptr);
  } else if (pth_) {
    if (!pth_->find(name)) return static_cast<const float*>(nullptr);
  }
  std::string err;
  const float* p = tensor(name, shape, &err);
  if (!p) return std::unexpected(err);
  return p;
}

std::expected<MatrixRef, std::string> WeightSource::matrix(
    const std::string& name, int64_t rows, int64_t cols) const {
  MatrixRef ref;
  ref.rows = rows;
  ref.cols = cols;
  if (gg_) {
    const gguf::TensorInfo* t = gg_->tensor(name);
    if (!t) return std::unexpected("xlmr: missing tensor " + name);
    if (!t->dims.empty() && t->dims.size() == 2 &&
        t->dims[0] == static_cast<uint64_t>(cols) &&
        t->dims[1] == static_cast<uint64_t>(rows)) {
      auto data = gg_->tensor_data(*t);
      if (!data) return std::unexpected("xlmr: bad data range for " + name);
      if (t->type == 0) {
        if (data->size() !=
            static_cast<size_t>(rows * cols) * sizeof(float)) {
          return std::unexpected("xlmr: bad data range for " + name);
        }
        ref.f32 = reinterpret_cast<const float*>(data->data());
        return ref;
      }
      const auto qtype = quant::quant_type_from_ggml(t->type);
      if (!qtype) {
        return std::unexpected("xlmr: tensor " + name +
                               " uses unsupported quantized type " +
                               std::to_string(t->type));
      }
      const quant::QuantizedTensor view(
          *qtype, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)},
          *data);
      if (!view.valid()) {
        return std::unexpected("xlmr: tensor " + name +
                               " is not valid for its quantized type");
      }
      ref.quantized = true;
      ref.qtype = *qtype;
      ref.packed = *data;
      return ref;
    }
    std::string err;
    const float* p = tensor(name, {rows, cols}, &err);
    if (!p) return std::unexpected(err);
    ref.f32 = p;
    return ref;
  }
  std::string err;
  const float* p = tensor(name, {rows, cols}, &err);
  if (!p) return std::unexpected(err);
  ref.f32 = p;
  return ref;
}

int64_t weight_float_count(const Config& c) {
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t L = c.num_hidden_layers;
  int64_t n = c.vocab_size * H + c.max_position_embeddings * H +
              c.type_vocab_size * H + 2 * H;
  // per layer: q,k,v,o (4*(H*H+H)) + attn LN 2H + fc1 (I*H+I) + fc2 (H*I+H)
  // + out LN 2H
  const int64_t per = 4 * (H * H + H) + 2 * H + (I * H + I) + (H * I + H) + 2 * H;
  return n + L * per;
}

std::expected<HostWeights, std::string> load_host_weights(
    const std::filesystem::path& dir) {
  auto cfg = load_config(dir);
  if (!cfg) return std::unexpected(cfg.error());
  auto src = WeightSource::open(dir);
  if (!src) return std::unexpected(src.error());

  HostWeights w;
  w.cfg = *cfg;
  const Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  std::string err;
  if (!copy_matrix(*src, "embeddings.word_embeddings.weight", c.vocab_size, H,
                   &w.word_emb, &w.word_emb_q, &err) ||
      !load_vec(*src, "embeddings.position_embeddings.weight",
                {c.max_position_embeddings, H}, &w.pos_emb, &err) ||
      !load_vec(*src, "embeddings.token_type_embeddings.weight",
                {c.type_vocab_size, H}, &w.type_emb, &err) ||
      !load_norm(*src, "embeddings.LayerNorm", H, &w.emb_ln, &err)) {
    return std::unexpected(err);
  }
  w.layers.resize(static_cast<size_t>(c.num_hidden_layers));
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    LayerW& lw = w.layers[static_cast<size_t>(l)];
    const std::string p = layer_prefix(l);
    if (!load_dense(*src, p + "attention.self.query", H, H, &lw.q, &err) ||
        !load_dense(*src, p + "attention.self.key", H, H, &lw.k, &err) ||
        !load_dense(*src, p + "attention.self.value", H, H, &lw.v, &err) ||
        !load_dense(*src, p + "attention.output.dense", H, H, &lw.o, &err) ||
        !load_norm(*src, p + "attention.output.LayerNorm", H, &lw.attn_ln, &err) ||
        !load_dense(*src, p + "intermediate.dense", I, H, &lw.fc1, &err) ||
        !load_dense(*src, p + "output.dense", H, I, &lw.fc2, &err) ||
        !load_norm(*src, p + "output.LayerNorm", H, &lw.out_ln, &err)) {
      return std::unexpected(err);
    }
  }
  w.total_floats = weight_float_count(c);
  return w;
}

std::expected<std::pair<int64_t, int64_t>, std::string> validate_batch(
    const Config& cfg, const std::vector<std::vector<int32_t>>& ids,
    const std::vector<std::vector<uint8_t>>& mask) {
  if (ids.empty()) return std::unexpected("xlmr: empty batch");
  if (ids.size() != mask.size()) {
    return std::unexpected("xlmr: ids/mask batch size mismatch");
  }
  int64_t smax = 0;
  for (size_t b = 0; b < ids.size(); ++b) {
    if (ids[b].size() != mask[b].size()) {
      return std::unexpected("xlmr: ids/mask length mismatch");
    }
    if (ids[b].empty()) return std::unexpected("xlmr: empty sequence");
    int64_t valid = 0;
    for (size_t i = 0; i < ids[b].size(); ++i) {
      if (ids[b][i] < 0 || ids[b][i] >= cfg.vocab_size) {
        return std::unexpected("xlmr: token id out of range");
      }
      if (mask[b][i] > 1) return std::unexpected("xlmr: mask must be 0 or 1");
      if (mask[b][i]) ++valid;
    }
    if (valid == 0) return std::unexpected("xlmr: sequence has no valid tokens");
    if (valid + 2 > cfg.max_position_embeddings) {
      return std::unexpected("xlmr: sequence exceeds max_position_embeddings");
    }
    smax = std::max(smax, static_cast<int64_t>(ids[b].size()));
  }
  return std::make_pair(static_cast<int64_t>(ids.size()), smax);
}

void l2_normalize(float* v, int64_t n) {
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(v[i]) * v[i];
  if (sum <= 0.0) return;
  const double inv = 1.0 / std::sqrt(sum);
  for (int64_t i = 0; i < n; ++i) v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
}

std::expected<void, std::string> forward_cpu_hidden(
    const HostWeights& w, const int32_t* ids, const uint8_t* mask, int64_t B,
    int64_t S, std::vector<float>* hidden) {
  const Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
  if (M <= 0 || H <= 0) return std::unexpected("xlmr: empty forward input");
  std::vector<float> x(static_cast<size_t>(M * H));
  std::vector<float> emb_row;
  const bool quant_emb = w.word_emb_q.present();
  if (quant_emb) {
    const auto view = w.word_emb_q.view();
    if (!view.valid()) {
      return std::unexpected("xlmr: invalid quantized word embedding tensor");
    }
  }
  // Embedding lookup + LayerNorm.
  for (int64_t b = 0; b < B; ++b) {
    int64_t running = 0;
    for (int64_t s = 0; s < S; ++s) {
      const int64_t idx = b * S + s;
      int64_t pos = c.pad_token_id;
      if (mask[idx]) {
        pos = running + 2;
        ++running;
      }
      if (pos < 0 || pos >= c.max_position_embeddings) {
        return std::unexpected("xlmr: position index out of range");
      }
      const int32_t id = ids[idx];
      if (id < 0 || id >= c.vocab_size) {
        return std::unexpected("xlmr: token id out of range");
      }
      const float* pe = w.pos_emb.data() + static_cast<size_t>(pos) * H;
      const float* te = w.type_emb.data();
      float* xr = x.data() + idx * H;
      if (quant_emb) {
        emb_row.resize(static_cast<size_t>(H));
        if (!quant::dequantize_row_f32(w.word_emb_q.view(),
                                       static_cast<uint64_t>(id),
                                       emb_row.data(), static_cast<uint64_t>(H))) {
          return std::unexpected("xlmr: quantized embedding lookup failed");
        }
        for (int64_t d = 0; d < H; ++d) xr[d] = emb_row[static_cast<size_t>(d)] + pe[d] + te[d];
      } else {
        const float* we = w.word_emb.data() + static_cast<size_t>(id) * H;
        for (int64_t d = 0; d < H; ++d) xr[d] = we[d] + pe[d] + te[d];
      }
    }
  }
  std::vector<float> tmp(static_cast<size_t>(M * H));
  layer_norm_cpu(x.data(), M, H, w.emb_ln, c.layer_norm_eps, tmp.data());
  x.swap(tmp);

  std::vector<float> attn_out;
  std::vector<float> qkv;
  std::vector<float> ffn(static_cast<size_t>(M * I));
  std::vector<float> proj(static_cast<size_t>(M * H));
  std::vector<float> xt, yt;
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const LayerW& lw = w.layers[static_cast<size_t>(l)];
    if (!attention_cpu(x.data(), mask, B, S, c, lw, &attn_out, &qkv, &xt,
                       &yt)) {
      return std::unexpected("xlmr: quantized attention projection failed");
    }
    if (!linear_cpu(attn_out.data(), M, H, lw.o, proj.data(), &xt, &yt)) {
      return std::unexpected("xlmr: quantized attention output projection failed");
    }
    add_inplace_cpu(x.data(), proj.data(), M * H);
    layer_norm_cpu(x.data(), M, H, lw.attn_ln, c.layer_norm_eps, tmp.data());
    x.swap(tmp);

    if (!linear_cpu(x.data(), M, H, lw.fc1, ffn.data(), &xt, &yt)) {
      return std::unexpected("xlmr: quantized fc1 projection failed");
    }
    gelu_cpu(ffn.data(), M * I);
    if (!linear_cpu(ffn.data(), M, I, lw.fc2, proj.data(), &xt, &yt)) {
      return std::unexpected("xlmr: quantized fc2 projection failed");
    }
    add_inplace_cpu(x.data(), proj.data(), M * H);
    layer_norm_cpu(x.data(), M, H, lw.out_ln, c.layer_norm_eps, tmp.data());
    x.swap(tmp);
  }
  *hidden = std::move(x);
  return {};
}

}  // namespace detail

std::expected<Config, std::string> load_config(
    const std::filesystem::path& dir) {
  auto text = detail::read_text_file(dir / "config.json");
  if (!text) return std::unexpected("xlmr: " + text.error());
  std::string error;
  auto root = safetensors::detail::parse_json(*text, &error);
  if (!root) return std::unexpected("xlmr: config.json: " + error);
  using JsonValue = safetensors::detail::JsonValue;
  auto get_int = [&](const char* key, int64_t def, bool required,
                     std::expected<Config, std::string>* fail) -> int64_t {
    const JsonValue* v = root->find(key);
    if (!v) {
      if (required) {
        *fail = std::unexpected(std::string("xlmr: config.json missing ") + key);
      }
      return def;
    }
    if (v->type != JsonValue::Type::Number) {
      *fail = std::unexpected(std::string("xlmr: config.json bad ") + key);
      return def;
    }
    return v->is_integer ? v->integer : static_cast<int64_t>(v->number);
  };
  std::expected<Config, std::string> fail = Config{};
  Config c;
  c.vocab_size = get_int("vocab_size", c.vocab_size, true, &fail);
  if (!fail) return fail;
  c.hidden_size = get_int("hidden_size", c.hidden_size, true, &fail);
  if (!fail) return fail;
  c.num_hidden_layers = get_int("num_hidden_layers", c.num_hidden_layers, true, &fail);
  if (!fail) return fail;
  c.num_attention_heads = get_int("num_attention_heads", c.num_attention_heads, true, &fail);
  if (!fail) return fail;
  c.intermediate_size = get_int("intermediate_size", c.intermediate_size, true, &fail);
  if (!fail) return fail;
  c.max_position_embeddings = get_int("max_position_embeddings", c.max_position_embeddings, true, &fail);
  if (!fail) return fail;
  c.type_vocab_size = get_int("type_vocab_size", c.type_vocab_size, false, &fail);
  if (!fail) return fail;
  c.pad_token_id = get_int("pad_token_id", c.pad_token_id, false, &fail);
  if (!fail) return fail;
  if (const JsonValue* eps = root->find("layer_norm_eps");
      eps && eps->type == JsonValue::Type::Number) {
    c.layer_norm_eps = eps->number;
  }
  if (const JsonValue* act = root->find("hidden_act");
      act && act->type == JsonValue::Type::String) {
    c.hidden_act = act->string;
  }
  if (c.vocab_size <= 0 || c.hidden_size <= 0 || c.num_hidden_layers <= 0 ||
      c.num_attention_heads <= 0 || c.intermediate_size <= 0 ||
      c.max_position_embeddings <= 2 || c.type_vocab_size <= 0 ||
      c.pad_token_id < 0 || c.layer_norm_eps <= 0.0) {
    return std::unexpected("xlmr: invalid config.json dimensions");
  }
  if (c.hidden_size % c.num_attention_heads != 0) {
    return std::unexpected("xlmr: hidden_size must be divisible by attention heads");
  }
  if (c.hidden_act != "gelu") {
    return std::unexpected("xlmr: unsupported hidden_act '" + c.hidden_act + "'");
  }
  return c;
}

struct XlmrEncoder::Impl {
  Config cfg;
  DType dtype = DType::F32;
  bool use_cuda = false;
  std::unique_ptr<detail::HostWeights> host;
  void* cuda_state = nullptr;

  ~Impl() {
#if defined(SONICBOOM_USE_CUDA)
    if (cuda_state) detail::xlmr_cuda_state_destroy(cuda_state);
#endif
  }
};

XlmrEncoder::XlmrEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
XlmrEncoder::~XlmrEncoder() = default;

bool cuda_available() noexcept {
#if defined(SONICBOOM_USE_CUDA)
  return detail::xlmr_cuda_available();
#else
  return false;
#endif
}

std::expected<std::unique_ptr<XlmrEncoder>, std::string> XlmrEncoder::load(
    const std::filesystem::path& model_dir, DType dtype, bool use_cuda) {
  auto cfg = load_config(model_dir);
  if (!cfg) return std::unexpected(cfg.error());
  auto impl = std::make_unique<Impl>();
  impl->cfg = *cfg;
  impl->dtype = dtype;
  impl->use_cuda = use_cuda;
  if (use_cuda) {
#if defined(SONICBOOM_USE_CUDA)
    if (!detail::xlmr_cuda_available()) {
      return std::unexpected("xlmr: CUDA requested but no usable CUDA device");
    }
    std::string err;
    impl->cuda_state =
        detail::xlmr_cuda_state_create(model_dir, impl->cfg, dtype, &err);
    if (!impl->cuda_state) return std::unexpected(err);
#else
    return std::unexpected("xlmr: CUDA requested but the library was built without CUDA");
#endif
  } else {
    if (dtype != DType::F32) {
      return std::unexpected("xlmr: CPU backend supports F32 only");
    }
    auto hw = detail::load_host_weights(model_dir);
    if (!hw) return std::unexpected(hw.error());
    impl->host = std::make_unique<detail::HostWeights>(std::move(*hw));
  }
  return std::unique_ptr<XlmrEncoder>(new XlmrEncoder(std::move(impl)));
}

const Config& XlmrEncoder::config() const noexcept { return impl_->cfg; }
DType XlmrEncoder::dtype() const noexcept { return impl_->dtype; }
bool XlmrEncoder::uses_cuda() const noexcept { return impl_->use_cuda; }
int64_t XlmrEncoder::weight_bytes() const noexcept {
  return detail::weight_float_count(impl_->cfg) * static_cast<int64_t>(sizeof(float));
}

std::expected<void, std::string> XlmrEncoder::forward_hidden(
    const std::vector<std::vector<int32_t>>& ids,
    const std::vector<std::vector<uint8_t>>& mask, std::vector<float>* hidden,
    Stats* stats) const {
  if (!hidden) return std::unexpected("xlmr: null hidden output");
  auto dims = detail::validate_batch(impl_->cfg, ids, mask);
  if (!dims) return std::unexpected(dims.error());
  const int64_t B = dims->first;
  const int64_t S = dims->second;
  std::vector<int32_t> ids_pad(static_cast<size_t>(B * S), 0);
  std::vector<uint8_t> mask_pad(static_cast<size_t>(B * S), 0);
  for (int64_t b = 0; b < B; ++b) {
    std::memcpy(ids_pad.data() + b * S, ids[static_cast<size_t>(b)].data(),
                ids[static_cast<size_t>(b)].size() * sizeof(int32_t));
    std::memcpy(mask_pad.data() + b * S, mask[static_cast<size_t>(b)].data(),
                mask[static_cast<size_t>(b)].size() * sizeof(uint8_t));
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (impl_->use_cuda) {
#if defined(SONICBOOM_USE_CUDA)
    std::string err;
    Stats local;
    if (!detail::xlmr_cuda_forward(impl_->cuda_state, ids_pad.data(),
                                   mask_pad.data(), B, S, true, hidden,
                                   nullptr, &local, &err)) {
      return std::unexpected(err);
    }
    local.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    if (stats) *stats = local;
#else
    (void)stats;
    return std::unexpected("xlmr: CUDA unavailable in this build");
#endif
  } else {
    auto r = detail::forward_cpu_hidden(*impl_->host, ids_pad.data(),
                                        mask_pad.data(), B, S, hidden);
    if (!r) return std::unexpected(r.error());
    if (stats) {
      stats->seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      stats->peak_device_bytes = 0;
      stats->cuda = false;
    }
  }
  return {};
}

std::expected<void, std::string> XlmrEncoder::forward(
    const std::vector<std::vector<int32_t>>& ids,
    const std::vector<std::vector<uint8_t>>& mask,
    std::vector<std::vector<float>>* pooled, bool normalize,
    Stats* stats) const {
  if (!pooled) return std::unexpected("xlmr: null pooled output");
  auto dims = detail::validate_batch(impl_->cfg, ids, mask);
  if (!dims) return std::unexpected(dims.error());
  const int64_t B = dims->first;
  const int64_t S = dims->second;
  const int64_t H = impl_->cfg.hidden_size;
  std::vector<int32_t> ids_pad(static_cast<size_t>(B * S), 0);
  std::vector<uint8_t> mask_pad(static_cast<size_t>(B * S), 0);
  for (int64_t b = 0; b < B; ++b) {
    std::memcpy(ids_pad.data() + b * S, ids[static_cast<size_t>(b)].data(),
                ids[static_cast<size_t>(b)].size() * sizeof(int32_t));
    std::memcpy(mask_pad.data() + b * S, mask[static_cast<size_t>(b)].data(),
                mask[static_cast<size_t>(b)].size() * sizeof(uint8_t));
  }
  pooled->assign(static_cast<size_t>(B), {});
  const auto t0 = std::chrono::steady_clock::now();
  if (impl_->use_cuda) {
#if defined(SONICBOOM_USE_CUDA)
    std::vector<float> flat;
    std::string err;
    Stats local;
    if (!detail::xlmr_cuda_forward(impl_->cuda_state, ids_pad.data(),
                                   mask_pad.data(), B, S, false, nullptr,
                                   &flat, &local, &err)) {
      return std::unexpected(err);
    }
    for (int64_t b = 0; b < B; ++b) {
      (*pooled)[static_cast<size_t>(b)].assign(
          flat.begin() + b * H, flat.begin() + (b + 1) * H);
    }
    local.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    if (stats) *stats = local;
#else
    (void)stats;
    return std::unexpected("xlmr: CUDA unavailable in this build");
#endif
  } else {
    std::vector<float> hidden;
    auto r = detail::forward_cpu_hidden(*impl_->host, ids_pad.data(),
                                        mask_pad.data(), B, S, &hidden);
    if (!r) return std::unexpected(r.error());
    for (int64_t b = 0; b < B; ++b) {
      const float* cls = hidden.data() + (b * S) * H;
      (*pooled)[static_cast<size_t>(b)].assign(cls, cls + H);
    }
    if (stats) {
      stats->seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      stats->peak_device_bytes = 0;
      stats->cuda = false;
    }
  }
  if (normalize) {
    for (auto& v : *pooled) detail::l2_normalize(v.data(), H);
  }
  return {};
}

}  // namespace sonicboom::xlmr
