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

// Host orchestration for the native XLM-R CUDA backend: weight upload (F32,
// FP16 or BF16 storage), workspace sizing, and the forward graph. Compiled by
// g++ only when SONICBOOM_USE_CUDA is ON; device code lives in
// xlmr_kernels.cu.

#include "xlmr_cuda.h"

#ifdef SONICBOOM_USE_CUDA

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "xlmr_kernels.h"

namespace sonicboom::xlmr::detail {
namespace {

struct TensorSpec {
  std::string name;
  std::vector<int64_t> shape;
  int64_t numel = 0;
  int64_t offset = 0;
};

struct LayerOffsets {
  int64_t qw = 0, qb = 0, kw = 0, kb = 0, vw = 0, vb = 0;
  int64_t ow = 0, ob = 0, alng = 0, alnb = 0;
  int64_t f1w = 0, f1b = 0, f2w = 0, f2b = 0, olng = 0, olnb = 0;
};

struct CudaState {
  Config cfg;
  DType dtype = DType::F32;
  int dtype_code = kDtypeF32;
  int elem_size = 4;
  cublasHandle_t handle = nullptr;
  void* weights = nullptr;
  size_t weights_bytes = 0;
  void* ws = nullptr;
  size_t ws_cap = 0;
  int64_t peak_bytes = 0;
  int64_t word_emb = 0, pos_emb = 0, type_emb = 0;
  int64_t emb_lng = 0, emb_lnb = 0;
  std::vector<LayerOffsets> layers;

  void* wptr(int64_t offset) const {
    return static_cast<char*>(weights) +
           static_cast<size_t>(offset) * static_cast<size_t>(elem_size);
  }
};

uint16_t f32_to_f16_bits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t mant = x & 0x007FFFFFu;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp >= -14) {
    uint32_t h = static_cast<uint32_t>(exp + 15) << 10;
    h |= mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
  }
  if (exp < -24) return static_cast<uint16_t>(sign);
  mant |= 0x00800000u;
  const int shift = -14 - exp;
  const int rshift = 13 + shift;
  uint32_t h = mant >> rshift;
  const uint32_t rem = mant & ((1u << rshift) - 1u);
  const uint32_t half = 1u << (rshift - 1);
  if (rem > half || (rem == half && (h & 1u))) ++h;
  return static_cast<uint16_t>(sign | h);
}

uint16_t f32_to_bf16_bits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, sizeof(x));
  if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((x >> 16) | 0x0040u);
  }
  const uint32_t lsb = (x >> 16) & 1u;
  const uint32_t rounded = x + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

bool upload_weights(CudaState* st, const std::filesystem::path& dir,
                    std::string* err) {
  auto src = WeightSource::open(dir);
  if (!src) {
    if (err) *err = src.error();
    return false;
  }
  const Config& c = st->cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t align_elems = std::max<int64_t>(1, 32 / st->elem_size);
  std::vector<TensorSpec> specs;
  int64_t cur = 0;
  auto add = [&](const std::string& name, std::vector<int64_t> shape) -> int64_t {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    cur = ((cur + align_elems - 1) / align_elems) * align_elems;
    const int64_t off = cur;
    cur += n;
    specs.push_back(TensorSpec{name, std::move(shape), n, off});
    return off;
  };

  st->word_emb = add("embeddings.word_embeddings.weight", {c.vocab_size, H});
  st->pos_emb =
      add("embeddings.position_embeddings.weight",
          {c.max_position_embeddings, H});
  st->type_emb =
      add("embeddings.token_type_embeddings.weight", {c.type_vocab_size, H});
  st->emb_lng = add("embeddings.LayerNorm.weight", {H});
  st->emb_lnb = add("embeddings.LayerNorm.bias", {H});
  st->layers.resize(static_cast<size_t>(c.num_hidden_layers));
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = layer_prefix(l);
    LayerOffsets& lo = st->layers[static_cast<size_t>(l)];
    lo.qw = add(p + "attention.self.query.weight", {H, H});
    lo.qb = add(p + "attention.self.query.bias", {H});
    lo.kw = add(p + "attention.self.key.weight", {H, H});
    lo.kb = add(p + "attention.self.key.bias", {H});
    lo.vw = add(p + "attention.self.value.weight", {H, H});
    lo.vb = add(p + "attention.self.value.bias", {H});
    lo.ow = add(p + "attention.output.dense.weight", {H, H});
    lo.ob = add(p + "attention.output.dense.bias", {H});
    lo.alng = add(p + "attention.output.LayerNorm.weight", {H});
    lo.alnb = add(p + "attention.output.LayerNorm.bias", {H});
    lo.f1w = add(p + "intermediate.dense.weight", {I, H});
    lo.f1b = add(p + "intermediate.dense.bias", {I});
    lo.f2w = add(p + "output.dense.weight", {H, I});
    lo.f2b = add(p + "output.dense.bias", {H});
    lo.olng = add(p + "output.LayerNorm.weight", {H});
    lo.olnb = add(p + "output.LayerNorm.bias", {H});
  }
  st->weights_bytes = static_cast<size_t>(cur) *
                      static_cast<size_t>(st->elem_size);
  cudaError_t ce = cudaMalloc(&st->weights, st->weights_bytes);
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("xlmr cuda: weight cudaMalloc failed: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  st->peak_bytes = static_cast<int64_t>(st->weights_bytes);

  constexpr int64_t kChunk = int64_t(1) << 20;
  std::vector<uint16_t> conv;
  for (const TensorSpec& spec : specs) {
    std::string serr;
    const float* sp = src->tensor(spec.name, spec.shape, &serr);
    if (!sp) {
      if (err) *err = serr;
      return false;
    }
    char* dst = static_cast<char*>(st->wptr(spec.offset));
    if (st->dtype == DType::F32) {
      ce = cudaMemcpy(dst, sp,
                      static_cast<size_t>(spec.numel) * sizeof(float),
                      cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        if (err) {
          *err = std::string("xlmr cuda: weight copy failed: ") +
                 cudaGetErrorString(ce);
        }
        return false;
      }
      continue;
    }
    for (int64_t done = 0; done < spec.numel; done += kChunk) {
      const int64_t n = std::min(kChunk, spec.numel - done);
      conv.resize(static_cast<size_t>(n));
      if (st->dtype == DType::F16) {
        for (int64_t i = 0; i < n; ++i) {
          conv[static_cast<size_t>(i)] = f32_to_f16_bits(sp[done + i]);
        }
      } else {
        for (int64_t i = 0; i < n; ++i) {
          conv[static_cast<size_t>(i)] = f32_to_bf16_bits(sp[done + i]);
        }
      }
      ce = cudaMemcpy(dst + static_cast<size_t>(done) * 2, conv.data(),
                      static_cast<size_t>(n) * 2, cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        if (err) {
          *err = std::string("xlmr cuda: weight convert copy failed: ") +
                 cudaGetErrorString(ce);
        }
        return false;
      }
    }
  }
  return true;
}

bool ensure_workspace(CudaState* st, size_t bytes, std::string* err) {
  if (bytes <= st->ws_cap) return true;
  if (st->ws) {
    cudaFree(st->ws);
    st->ws = nullptr;
    st->ws_cap = 0;
  }
  cudaError_t ce = cudaMalloc(&st->ws, bytes);
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("xlmr cuda: workspace cudaMalloc failed: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  st->ws_cap = bytes;
  const int64_t total =
      static_cast<int64_t>(st->weights_bytes + st->ws_cap);
  if (total > st->peak_bytes) st->peak_bytes = total;
  return true;
}

}  // namespace

bool xlmr_cuda_available() noexcept {
  int count = 0;
  const cudaError_t ce = cudaGetDeviceCount(&count);
  if (ce != cudaSuccess) return false;
  return count > 0;
}

void* xlmr_cuda_state_create(const std::filesystem::path& model_dir,
                             const Config& cfg, DType dtype,
                             std::string* err) {
  auto st = std::make_unique<CudaState>();
  st->cfg = cfg;
  st->dtype = dtype;
  switch (dtype) {
    case DType::F32:
      st->dtype_code = kDtypeF32;
      st->elem_size = 4;
      break;
    case DType::F16:
      st->dtype_code = kDtypeF16;
      st->elem_size = 2;
      break;
    case DType::BF16:
      st->dtype_code = kDtypeBF16;
      st->elem_size = 2;
      break;
    default:
      if (err) *err = "xlmr cuda: unsupported dtype";
      return nullptr;
  }
  const cublasStatus_t cs = cublasCreate(&st->handle);
  if (cs != CUBLAS_STATUS_SUCCESS) {
    if (err) {
      *err = "xlmr cuda: cublasCreate failed (" + std::to_string(int(cs)) + ")";
    }
    xlmr_cuda_state_destroy(st.release());
    return nullptr;
  }
  if (!upload_weights(st.get(), model_dir, err)) {
    xlmr_cuda_state_destroy(st.release());
    return nullptr;
  }
  return st.release();
}

void xlmr_cuda_state_destroy(void* state) {
  auto* st = static_cast<CudaState*>(state);
  if (!st) return;
  if (st->handle) {
    cublasDestroy(st->handle);
    st->handle = nullptr;
  }
  if (st->ws) {
    cudaFree(st->ws);
    st->ws = nullptr;
  }
  if (st->weights) {
    cudaFree(st->weights);
    st->weights = nullptr;
  }
  cudaDeviceSynchronize();
  delete st;
}

bool xlmr_cuda_forward(void* state, const int32_t* ids, const uint8_t* mask,
                       int64_t B, int64_t S, bool want_hidden,
                       std::vector<float>* hidden_out,
                       std::vector<float>* pooled_out, Stats* stats,
                       std::string* err) {
  auto* st = static_cast<CudaState*>(state);
  if (!st) {
    if (err) *err = "xlmr cuda: null state";
    return false;
  }
  const Config& c = st->cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t heads = c.num_attention_heads;
  const int64_t Dh = c.head_dim();
  if (B <= 0 || S <= 0 || S > c.max_position_embeddings ||
      B * S > int64_t(1) << 24) {
    if (err) *err = "xlmr cuda: invalid batch dimensions";
    return false;
  }
  const size_t M = static_cast<size_t>(B) * static_cast<size_t>(S);
  const size_t mh = M * static_cast<size_t>(H);
  const size_t mi = M * static_cast<size_t>(I);
  const size_t scores_n =
      static_cast<size_t>(B) * static_cast<size_t>(heads) *
      static_cast<size_t>(S) * static_cast<size_t>(S);

  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
  size_t off = 0;
  auto take = [&](size_t bytes) -> size_t {
    off = align256(off);
    const size_t r = off;
    off += bytes;
    return r;
  };
  const size_t off_x = take(mh * sizeof(float));
  const size_t off_y = take(mh * sizeof(float));
  const size_t off_q = take(mh * sizeof(float));
  const size_t off_k = take(mh * sizeof(float));
  const size_t off_v = take(mh * sizeof(float));
  const size_t off_ao = take(mh * sizeof(float));
  const size_t off_proj = take(mh * sizeof(float));
  const size_t off_ffn = take(mi * sizeof(float));
  const size_t off_scores = take(scores_n * sizeof(float));
  const size_t off_pos = take(M * sizeof(int32_t));
  const size_t off_pooled = take(static_cast<size_t>(B * H) * sizeof(float));
  size_t off_cast = 0;
  if (st->dtype != DType::F32) {
    const size_t cast_elems = M * static_cast<size_t>(std::max(H, I));
    off_cast = take(cast_elems * static_cast<size_t>(st->elem_size));
  }
  const size_t ws_bytes = align256(off);
  if (!ensure_workspace(st, ws_bytes, err)) return false;
  char* wp = static_cast<char*>(st->ws);
  auto f32p = [&](size_t o) -> float* {
    return reinterpret_cast<float*>(wp + o);
  };
  int32_t* pos_dev = reinterpret_cast<int32_t*>(wp + off_pos);
  int32_t* ids_dev = nullptr;
  uint8_t* mask_dev = nullptr;
  void* cast_dev = st->dtype != DType::F32 ? static_cast<void*>(wp + off_cast)
                                           : nullptr;

  auto fail = [&](int code, const char* what) -> bool {
    if (err) {
      *err = std::string("xlmr cuda: ") + what + " failed (" +
             std::to_string(code) + ")";
    }
    return false;
  };
  cudaError_t ce = cudaMalloc(&ids_dev, M * sizeof(int32_t));
  if (ce != cudaSuccess) return fail(static_cast<int>(ce), "ids cudaMalloc");
  ce = cudaMalloc(&mask_dev, M * sizeof(uint8_t));
  if (ce != cudaSuccess) {
    cudaFree(ids_dev);
    return fail(static_cast<int>(ce), "mask cudaMalloc");
  }
  ce = cudaMemcpy(ids_dev, ids, M * sizeof(int32_t), cudaMemcpyHostToDevice);
  if (ce != cudaSuccess) {
    cudaFree(ids_dev);
    cudaFree(mask_dev);
    return fail(static_cast<int>(ce), "ids cudaMemcpy");
  }
  ce = cudaMemcpy(mask_dev, mask, M * sizeof(uint8_t), cudaMemcpyHostToDevice);
  if (ce != cudaSuccess) {
    cudaFree(ids_dev);
    cudaFree(mask_dev);
    return fail(static_cast<int>(ce), "mask cudaMemcpy");
  }

  struct Cleanup {
    int32_t* ids;
    uint8_t* mask;
    ~Cleanup() {
      cudaFree(ids);
      cudaFree(mask);
    }
  } cleanup{ids_dev, mask_dev};

  int r = k_positions(mask_dev, static_cast<int>(B), static_cast<int>(S),
                      static_cast<int>(c.pad_token_id), pos_dev);
  if (r != 0) return fail(r, "positions");
  r = k_embed(st->dtype_code, ids_dev, pos_dev, st->wptr(st->word_emb),
              st->wptr(st->pos_emb), st->wptr(st->type_emb),
              static_cast<int>(B), static_cast<int>(S), static_cast<int>(H),
              f32p(off_x));
  if (r != 0) return fail(r, "embed");
  const int rows = static_cast<int>(M);
  r = k_layernorm(st->dtype_code, f32p(off_x), st->wptr(st->emb_lng),
                  st->wptr(st->emb_lnb), rows, static_cast<int>(H),
                  static_cast<float>(c.layer_norm_eps), f32p(off_y));
  if (r != 0) return fail(r, "embed layernorm");

  float* cur = f32p(off_y);
  float* nxt = f32p(off_x);
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const LayerOffsets& lo = st->layers[static_cast<size_t>(l)];
    r = k_linear(st->handle, st->dtype_code, cur, st->wptr(lo.qw),
                 st->wptr(lo.qb), cast_dev, rows, static_cast<int>(H),
                 static_cast<int>(H), f32p(off_q));
    if (r != 0) return fail(r, "query linear");
    r = k_linear(st->handle, st->dtype_code, cur, st->wptr(lo.kw),
                 st->wptr(lo.kb), cast_dev, rows, static_cast<int>(H),
                 static_cast<int>(H), f32p(off_k));
    if (r != 0) return fail(r, "key linear");
    r = k_linear(st->handle, st->dtype_code, cur, st->wptr(lo.vw),
                 st->wptr(lo.vb), cast_dev, rows, static_cast<int>(H),
                 static_cast<int>(H), f32p(off_v));
    if (r != 0) return fail(r, "value linear");
    r = k_attention(f32p(off_q), f32p(off_k), f32p(off_v), mask_dev,
                    static_cast<int>(B), static_cast<int>(S),
                    static_cast<int>(heads), static_cast<int>(Dh),
                    f32p(off_scores), f32p(off_ao));
    if (r != 0) return fail(r, "attention");
    r = k_linear(st->handle, st->dtype_code, f32p(off_ao), st->wptr(lo.ow),
                 st->wptr(lo.ob), cast_dev, rows, static_cast<int>(H),
                 static_cast<int>(H), f32p(off_proj));
    if (r != 0) return fail(r, "attn output linear");
    r = k_add(cur, f32p(off_proj), static_cast<int64_t>(mh));
    if (r != 0) return fail(r, "attn residual");
    r = k_layernorm(st->dtype_code, cur, st->wptr(lo.alng), st->wptr(lo.alnb),
                    rows, static_cast<int>(H),
                    static_cast<float>(c.layer_norm_eps), nxt);
    if (r != 0) return fail(r, "attn layernorm");
    std::swap(cur, nxt);
    r = k_linear(st->handle, st->dtype_code, cur, st->wptr(lo.f1w),
                 st->wptr(lo.f1b), cast_dev, rows, static_cast<int>(H),
                 static_cast<int>(I), f32p(off_ffn));
    if (r != 0) return fail(r, "fc1 linear");
    r = k_gelu(f32p(off_ffn), static_cast<int64_t>(mi));
    if (r != 0) return fail(r, "gelu");
    r = k_linear(st->handle, st->dtype_code, f32p(off_ffn), st->wptr(lo.f2w),
                 st->wptr(lo.f2b), cast_dev, rows, static_cast<int>(I),
                 static_cast<int>(H), f32p(off_proj));
    if (r != 0) return fail(r, "fc2 linear");
    r = k_add(cur, f32p(off_proj), static_cast<int64_t>(mh));
    if (r != 0) return fail(r, "ffn residual");
    r = k_layernorm(st->dtype_code, cur, st->wptr(lo.olng), st->wptr(lo.olnb),
                    rows, static_cast<int>(H),
                    static_cast<float>(c.layer_norm_eps), nxt);
    if (r != 0) return fail(r, "ffn layernorm");
    std::swap(cur, nxt);
  }
  if (want_hidden) {
    if (!hidden_out) {
      if (err) *err = "xlmr cuda: null hidden output";
      return false;
    }
    hidden_out->resize(mh);
    ce = cudaMemcpy(hidden_out->data(), cur, mh * sizeof(float),
                    cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) return fail(static_cast<int>(ce), "hidden copy");
  } else {
    if (!pooled_out) {
      if (err) *err = "xlmr cuda: null pooled output";
      return false;
    }
    r = k_pool(cur, static_cast<int>(B), static_cast<int>(S),
               static_cast<int>(H), f32p(off_pooled));
    if (r != 0) return fail(r, "pool");
    pooled_out->resize(static_cast<size_t>(B * H));
    ce = cudaMemcpy(pooled_out->data(), f32p(off_pooled),
                    static_cast<size_t>(B * H) * sizeof(float),
                    cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) return fail(static_cast<int>(ce), "pooled copy");
  }
  if (stats) {
    stats->peak_device_bytes = st->peak_bytes;
    stats->cuda = true;
    stats->seconds = 0.0;
  }
  return true;
}

}  // namespace sonicboom::xlmr::detail

#endif  // SONICBOOM_USE_CUDA
