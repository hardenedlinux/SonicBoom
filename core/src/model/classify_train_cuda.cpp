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

// Host orchestration for CUDA XLM-R LoRA training and calibration evaluation.
// The frozen encoder is kept resident in device F32; LoRA parameters and
// gradients, activations, attention probabilities and backward buffers live in
// a single growable workspace. Device kernels are in classify_train_kernels.cu
// and the reusable forward kernels in xlmr_kernels.cu.

#include "classify_train_cuda.h"

#ifdef SONICBOOM_USE_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

#include "classify_train_kernels.h"
#include "xlmr_kernels.h"

namespace sonicboom::classify::detail {
namespace {

struct DevLayer {
  int64_t qw = 0, qb = 0, kw = 0, kb = 0, vw = 0, vb = 0;
  int64_t ow = 0, ob = 0, alng = 0, alnb = 0;
  int64_t f1w = 0, f1b = 0, f2w = 0, f2b = 0, olng = 0, olnb = 0;
};

struct DevBase {
  int64_t word_emb = 0, pos_emb = 0, type_emb = 0;
  int64_t emb_lng = 0, emb_lnb = 0;
  std::vector<DevLayer> layers;
  int64_t total = 0;
};

struct WsLayout {
  size_t off_ids = 0, off_mask = 0, off_pos = 0;
  size_t off_ckpts = 0;
  size_t off_xa = 0, off_xb = 0;
  size_t off_q = 0, off_k = 0, off_v = 0, off_attn = 0, off_proj = 0;
  size_t off_tq = 0, off_tk = 0, off_tv = 0, off_to = 0;
  size_t off_probs = 0, off_dp = 0, off_rowsum = 0;
  size_t off_lp_scratch = 0;
  size_t off_x1 = 0, off_ln1 = 0, off_x2 = 0;
  size_t off_ffn_pre = 0, off_ffn_act = 0;
  size_t off_pooled = 0;
  size_t off_dout = 0, off_dx2 = 0, off_dffn_act = 0, off_dffn_pre = 0;
  size_t off_dln1 = 0, off_dx1 = 0, off_dattn = 0;
  size_t off_dq = 0, off_dk = 0, off_dv = 0, off_dt = 0;
  size_t total = 0;
};

struct CudaTrainState {
  xlmr::Config cfg;
  cublasHandle_t handle = nullptr;
  void* base = nullptr;
  size_t base_bytes = 0;
  DevBase off;
  int lowp_dtype = 0;
  cudaDataType_t lowp_ab_type = CUDA_R_32F;
  size_t lp_elem = 4;
  float* lora_params = nullptr;
  float* lora_grads = nullptr;
  int64_t lora_total = 0;
  size_t lora_bytes = 0;
  void* ws = nullptr;
  size_t ws_cap = 0;
  int64_t peak_bytes = 0;

  void reset() {
    if (handle) {
      cublasDestroy(handle);
      handle = nullptr;
    }
    if (ws) {
      cudaFree(ws);
      ws = nullptr;
    }
    if (base) {
      cudaFree(base);
      base = nullptr;
    }
    if (lora_params) {
      cudaFree(lora_params);
      lora_params = nullptr;
    }
    if (lora_grads) {
      cudaFree(lora_grads);
      lora_grads = nullptr;
    }
    cudaDeviceSynchronize();
  }
  ~CudaTrainState() { reset(); }

  const void* base_raw(int64_t offset) const {
    return static_cast<const char*>(base) + offset;
  }
  void* base_raw_mut(int64_t offset) {
    return static_cast<char*>(base) + offset;
  }
  const float* base_f(int64_t offset) const {
    return reinterpret_cast<const float*>(base_raw(offset));
  }
};

float* ws_f32(void* ws, size_t off) {
  return reinterpret_cast<float*>(static_cast<char*>(ws) + off);
}

int cublas_rc(cublasStatus_t s) {
  return s == CUBLAS_STATUS_SUCCESS ? 0 : 9000 + static_cast<int>(s);
}

struct Acts {
  float* q;
  float* k;
  float* v;
  float* attn;
  float* proj;
  float* tq;
  float* tk;
  float* tv;
  float* to;
  float* probs;
  float* x1;
  float* ln1;
  float* x2;
  float* ffn_pre;
  float* ffn_act;
  void* lp_scratch;
};

Acts make_acts(void* ws, const WsLayout& l) {
  char* b = static_cast<char*>(ws);
  return Acts{reinterpret_cast<float*>(b + l.off_q),
              reinterpret_cast<float*>(b + l.off_k),
              reinterpret_cast<float*>(b + l.off_v),
              reinterpret_cast<float*>(b + l.off_attn),
              reinterpret_cast<float*>(b + l.off_proj),
              reinterpret_cast<float*>(b + l.off_tq),
              reinterpret_cast<float*>(b + l.off_tk),
              reinterpret_cast<float*>(b + l.off_tv),
              reinterpret_cast<float*>(b + l.off_to),
              reinterpret_cast<float*>(b + l.off_probs),
              reinterpret_cast<float*>(b + l.off_x1),
              reinterpret_cast<float*>(b + l.off_ln1),
              reinterpret_cast<float*>(b + l.off_x2),
              reinterpret_cast<float*>(b + l.off_ffn_pre),
              reinterpret_cast<float*>(b + l.off_ffn_act),
              reinterpret_cast<void*>(b + l.off_lp_scratch)};
}

WsLayout make_ws_layout(const xlmr::Config& c, const ParamLayout& layout,
                        int64_t B, int64_t S, size_t lp_elem) {
  WsLayout l;
  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
  size_t off = 0;
  auto take = [&](size_t bytes) -> size_t {
    off = align256(off);
    const size_t r = off;
    off += bytes;
    return r;
  };
  const size_t M = static_cast<size_t>(B) * static_cast<size_t>(S);
  const size_t H = static_cast<size_t>(layout.hidden);
  const size_t I = static_cast<size_t>(c.intermediate_size);
  const size_t r = static_cast<size_t>(layout.rank);
  const size_t heads = static_cast<size_t>(c.num_attention_heads);
  const size_t scores =
      static_cast<size_t>(B) * heads * static_cast<size_t>(S) *
      static_cast<size_t>(S);
  const size_t L = static_cast<size_t>(c.num_hidden_layers);
  const size_t mh = M * H * sizeof(float);
  const size_t mi = M * I * sizeof(float);
  const size_t mr = M * r * sizeof(float);
  const size_t sc = scores * sizeof(float);
  l.off_ids = take(M * sizeof(int32_t));
  l.off_mask = take(M * sizeof(uint8_t));
  l.off_pos = take(M * sizeof(int32_t));
  l.off_ckpts = take(L * mh);
  l.off_xa = take(mh);
  l.off_xb = take(mh);
  l.off_q = take(mh);
  l.off_k = take(mh);
  l.off_v = take(mh);
  l.off_attn = take(mh);
  l.off_proj = take(mh);
  l.off_tq = take(mr);
  l.off_tk = take(mr);
  l.off_tv = take(mr);
  l.off_to = take(mr);
  l.off_probs = take(sc);
  l.off_dp = take(sc);
  l.off_rowsum = take(static_cast<size_t>(B) * heads *
                      static_cast<size_t>(S) * sizeof(float));
  l.off_lp_scratch =
      take(lp_elem == 2 ? M * std::max(H, I) * lp_elem : 0);
  l.off_x1 = take(mh);
  l.off_ln1 = take(mh);
  l.off_x2 = take(mh);
  l.off_ffn_pre = take(mi);
  l.off_ffn_act = take(mi);
  l.off_pooled = take(static_cast<size_t>(B) * H * sizeof(float));
  l.off_dout = take(mh);
  l.off_dx2 = take(mh);
  l.off_dffn_act = take(mi);
  l.off_dffn_pre = take(mi);
  l.off_dln1 = take(mh);
  l.off_dx1 = take(mh);
  l.off_dattn = take(mh);
  l.off_dq = take(mh);
  l.off_dk = take(mh);
  l.off_dv = take(mh);
  l.off_dt = take(mr);
  l.total = align256(off);
  return l;
}

bool ensure_workspace(CudaTrainState& st, size_t bytes, std::string* err) {
  if (bytes <= st.ws_cap) return true;
  if (st.ws) {
    cudaFree(st.ws);
    st.ws = nullptr;
    st.ws_cap = 0;
  }
  cudaError_t ce = cudaMalloc(&st.ws, bytes);
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: workspace cudaMalloc failed: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  st.ws_cap = bytes;
  const int64_t total = static_cast<int64_t>(
      st.base_bytes + st.lora_bytes + st.ws_cap);
  if (total > st.peak_bytes) st.peak_bytes = total;
  return true;
}

uint16_t f32_to_bf16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  if ((x & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((x >> 16) | 0x0040u);
  }
  x += 0x7fffu + ((x >> 16) & 1u);
  return static_cast<uint16_t>(x >> 16);
}

uint16_t f32_to_f16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xffu;
  const uint32_t mant = x & 0x7fffffu;
  if (exp == 255u) {
    return static_cast<uint16_t>(sign | 0x7c00u |
                                 (mant ? 0x0200u | (mant >> 13) : 0u));
  }
  const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    uint32_t half = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}

bool upload_host_tensor(CudaTrainState& st, int64_t offset,
                        const std::vector<float>& host, const char* name,
                        std::string* err) {
  const cudaError_t ce =
      cudaMemcpy(st.base_raw_mut(offset), host.data(),
                 host.size() * sizeof(float), cudaMemcpyHostToDevice);
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: upload ") + name +
             " failed: " + cudaGetErrorString(ce);
    }
    return false;
  }
  return true;
}

bool upload_host_tensor_lp(CudaTrainState& st, int64_t offset,
                           const std::vector<float>& host, const char* name,
                           std::string* err) {
  if (st.lp_elem == sizeof(float)) {
    return upload_host_tensor(st, offset, host, name, err);
  }
  constexpr size_t kChunk = 1u << 20;
  std::vector<uint16_t> buf;
  char* dst = static_cast<char*>(st.base_raw_mut(offset));
  for (size_t pos = 0; pos < host.size(); pos += kChunk) {
    const size_t n = std::min(kChunk, host.size() - pos);
    buf.resize(n);
    if (st.lowp_dtype == 2) {
      for (size_t i = 0; i < n; ++i) {
        buf[i] = f32_to_bf16_bits(host[pos + i]);
      }
    } else {
      for (size_t i = 0; i < n; ++i) {
        buf[i] = f32_to_f16_bits(host[pos + i]);
      }
    }
    const cudaError_t ce =
        cudaMemcpy(dst + pos * sizeof(uint16_t), buf.data(),
                   n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
      if (err) {
        *err = std::string("classify train cuda: upload ") + name +
               " failed: " + cudaGetErrorString(ce);
      }
      return false;
    }
  }
  return true;
}

int detect_lowp_dtype(CudaTrainState& st, std::string* err) {
  int dev = 0;
  cudaError_t ce = cudaGetDevice(&dev);
  if (ce == cudaSuccess) {
    int major = 0;
    ce = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (ce == cudaSuccess) {
      if (major >= 8) {
        st.lowp_dtype = 2;
        st.lowp_ab_type = CUDA_R_16BF;
        st.lp_elem = 2;
        return 0;
      }
      if (major == 7) {
        st.lowp_dtype = 1;
        st.lowp_ab_type = CUDA_R_16F;
        st.lp_elem = 2;
        return 0;
      }
      st.lowp_dtype = 0;
      st.lowp_ab_type = CUDA_R_32F;
      st.lp_elem = 4;
      return 0;
    }
  }
  if (err) {
    *err = std::string("classify train cuda: compute capability query failed: ") +
           cudaGetErrorString(ce);
  }
  return 1;
}

bool build_device_base(CudaTrainState& st,
                       const xlmr::detail::HostWeights& host,
                       const ParamLayout& layout, std::string* err) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  DevBase& b = st.off;
  int64_t cur = 0;
  auto add_bytes = [&](int64_t bytes) -> int64_t {
    cur = ((cur + 255) / 256) * 256;
    const int64_t r = cur;
    cur += bytes;
    return r;
  };
  auto add = [&](int64_t count) -> int64_t {
    return add_bytes(count * static_cast<int64_t>(sizeof(float)));
  };
  auto add_w = [&](int64_t count) -> int64_t {
    return add_bytes(count * static_cast<int64_t>(st.lp_elem));
  };
  b.word_emb = add(static_cast<int64_t>(host.word_emb.size()));
  b.pos_emb = add(static_cast<int64_t>(host.pos_emb.size()));
  b.type_emb = add(static_cast<int64_t>(host.type_emb.size()));
  b.emb_lng = add(H);
  b.emb_lnb = add(H);
  b.layers.resize(static_cast<size_t>(c.num_hidden_layers));
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    DevLayer& lo = b.layers[static_cast<size_t>(l)];
    lo.qw = add_w(H * H);
    lo.qb = add(H);
    lo.kw = add_w(H * H);
    lo.kb = add(H);
    lo.vw = add_w(H * H);
    lo.vb = add(H);
    lo.ow = add_w(H * H);
    lo.ob = add(H);
    lo.alng = add(H);
    lo.alnb = add(H);
    lo.f1w = add_w(I * H);
    lo.f1b = add(I);
    lo.f2w = add_w(H * I);
    lo.f2b = add(H);
    lo.olng = add(H);
    lo.olnb = add(H);
  }
  b.total = cur;
  st.base_bytes = static_cast<size_t>(cur);
  cudaError_t ce = cudaMalloc(&st.base, st.base_bytes);
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: base cudaMalloc failed: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  if (!upload_host_tensor(st, b.word_emb, host.word_emb, "word_emb", err) ||
      !upload_host_tensor(st, b.pos_emb, host.pos_emb, "pos_emb", err) ||
      !upload_host_tensor(st, b.type_emb, host.type_emb, "type_emb", err) ||
      !upload_host_tensor(st, b.emb_lng, host.emb_ln.g, "emb_ln.g", err) ||
      !upload_host_tensor(st, b.emb_lnb, host.emb_ln.b, "emb_ln.b", err)) {
    return false;
  }
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const xlmr::detail::LayerW& lw =
        host.layers[static_cast<size_t>(l)];
    const DevLayer& lo = b.layers[static_cast<size_t>(l)];
    const std::string p = xlmr::detail::layer_prefix(l);
    if (!upload_host_tensor_lp(st, lo.qw, lw.q.w, (p + "q.w").c_str(), err) ||
        !upload_host_tensor(st, lo.qb, lw.q.b, (p + "q.b").c_str(), err) ||
        !upload_host_tensor_lp(st, lo.kw, lw.k.w, (p + "k.w").c_str(), err) ||
        !upload_host_tensor(st, lo.kb, lw.k.b, (p + "k.b").c_str(), err) ||
        !upload_host_tensor_lp(st, lo.vw, lw.v.w, (p + "v.w").c_str(), err) ||
        !upload_host_tensor(st, lo.vb, lw.v.b, (p + "v.b").c_str(), err) ||
        !upload_host_tensor_lp(st, lo.ow, lw.o.w, (p + "o.w").c_str(), err) ||
        !upload_host_tensor(st, lo.ob, lw.o.b, (p + "o.b").c_str(), err) ||
        !upload_host_tensor(st, lo.alng, lw.attn_ln.g, (p + "aln.g").c_str(),
                            err) ||
        !upload_host_tensor(st, lo.alnb, lw.attn_ln.b, (p + "aln.b").c_str(),
                            err) ||
        !upload_host_tensor_lp(st, lo.f1w, lw.fc1.w, (p + "f1.w").c_str(),
                               err) ||
        !upload_host_tensor(st, lo.f1b, lw.fc1.b, (p + "f1.b").c_str(), err) ||
        !upload_host_tensor_lp(st, lo.f2w, lw.fc2.w, (p + "f2.w").c_str(),
                               err) ||
        !upload_host_tensor(st, lo.f2b, lw.fc2.b, (p + "f2.b").c_str(), err) ||
        !upload_host_tensor(st, lo.olng, lw.out_ln.g, (p + "oln.g").c_str(),
                            err) ||
        !upload_host_tensor(st, lo.olnb, lw.out_ln.b, (p + "oln.b").c_str(),
                            err)) {
      return false;
    }
  }
  st.lora_total = layout.lora_total;
  st.lora_bytes = static_cast<size_t>(layout.lora_total) * 2 *
                  sizeof(float);
  ce = cudaMalloc(&st.lora_params,
                  static_cast<size_t>(layout.lora_total) * sizeof(float));
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: lora params cudaMalloc: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  ce = cudaMalloc(&st.lora_grads,
                  static_cast<size_t>(layout.lora_total) * sizeof(float));
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: lora grads cudaMalloc: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  st.peak_bytes = static_cast<int64_t>(st.base_bytes + st.lora_bytes);
  return true;
}

int upload_lora(CudaTrainState& st, const std::vector<float>& params) {
  const cudaError_t ce =
      cudaMemcpy(st.lora_params, params.data(),
                 static_cast<size_t>(st.lora_total) * sizeof(float),
                 cudaMemcpyHostToDevice);
  return ce == cudaSuccess ? 0 : static_cast<int>(ce);
}

int base_gemm_fwd(CudaTrainState& st, const float* x, const void* base_w,
                  const float* base_b, void* scratch, int64_t M, int64_t K,
                  int64_t N, float* y) {
  if (st.lowp_dtype == 0) {
    return xlmr::detail::k_linear(
        st.handle, xlmr::detail::kDtypeF32, x, base_w, base_b, nullptr,
        static_cast<int>(M), static_cast<int>(K), static_cast<int>(N), y);
  }
  int rc = ct_cast_f32_to_lp(scratch, x, M * K, st.lowp_dtype);
  if (rc != 0) return rc;
  const float one = 1.0f;
  const float zero = 0.0f;
  const cublasStatus_t s = cublasGemmEx(
      st.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &one, base_w,
      st.lowp_ab_type, static_cast<int>(K), scratch, st.lowp_ab_type,
      static_cast<int>(K), &zero, y, CUDA_R_32F, static_cast<int>(N),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  return ct_add_bias(y, base_b, M, N);
}

int base_gemm_bwd_dx(CudaTrainState& st, const float* dy, const void* base_w,
                     void* scratch, int64_t M, int64_t K, int64_t N,
                     bool accumulate, float* dx) {
  const float one = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  if (st.lowp_dtype == 0) {
    const cublasStatus_t s = cublasSgemm(
        st.handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(K),
        static_cast<int>(M), static_cast<int>(N), &one,
        static_cast<const float*>(base_w), static_cast<int>(K), dy,
        static_cast<int>(N), &beta, dx, static_cast<int>(K));
    return cublas_rc(s);
  }
  int rc = ct_cast_f32_to_lp(scratch, dy, M * N, st.lowp_dtype);
  if (rc != 0) return rc;
  const cublasStatus_t s = cublasGemmEx(
      st.handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(K),
      static_cast<int>(M), static_cast<int>(N), &one, base_w,
      st.lowp_ab_type, static_cast<int>(K), scratch, st.lowp_ab_type,
      static_cast<int>(N), &beta, dx, CUDA_R_32F, static_cast<int>(K),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return cublas_rc(s);
}

int lora_fwd(CudaTrainState& st, const float* x, const void* base_w,
             const float* base_b, void* scratch, const float* A,
             const float* B, int64_t M, int64_t K, int64_t N, int64_t r,
             double scale, float* t, float* y) {
  int rc = base_gemm_fwd(st, x, base_w, base_b, scratch, M, K, N, y);
  if (rc != 0) return rc;
  const float one = 1.0f;
  const float zero = 0.0f;
  const float sc = static_cast<float>(scale);
  cublasStatus_t s =
      cublasSgemm(st.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(r),
                  static_cast<int>(M), static_cast<int>(K), &one, A,
                  static_cast<int>(K), x, static_cast<int>(K), &zero, t,
                  static_cast<int>(r));
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  s = cublasSgemm(st.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
                  static_cast<int>(M), static_cast<int>(r), &sc, B,
                  static_cast<int>(r), t, static_cast<int>(r), &one, y,
                  static_cast<int>(N));
  return cublas_rc(s);
}

int lora_bwd(CudaTrainState& st, const float* dy, const float* x,
             const float* t_fwd, const void* base_w, void* scratch,
             const float* A, const float* B, float* lora_grads, int64_t a_off,
             int64_t b_off, int64_t M, int64_t K, int64_t N, int64_t r,
             double scale, bool accumulate_dx, float* dx, float* dt) {
  const float one = 1.0f;
  const float zero = 0.0f;
  const float sc = static_cast<float>(scale);
  int rc = base_gemm_bwd_dx(st, dy, base_w, scratch, M, K, N, accumulate_dx,
                            dx);
  if (rc != 0) return rc;
  cublasStatus_t s = cublasSgemm(
      st.handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(r),
      static_cast<int>(M), static_cast<int>(N), &sc, B, static_cast<int>(r),
      dy, static_cast<int>(N), &zero, dt, static_cast<int>(r));
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  s = cublasSgemm(st.handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(K),
                  static_cast<int>(M), static_cast<int>(r), &one, A,
                  static_cast<int>(K), dt, static_cast<int>(r), &one, dx,
                  static_cast<int>(K));
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  s = cublasSgemm(st.handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(r),
                  static_cast<int>(N), static_cast<int>(M), &sc, t_fwd,
                  static_cast<int>(r), dy, static_cast<int>(N), &one,
                  lora_grads + b_off, static_cast<int>(r));
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  s = cublasSgemm(st.handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(K),
                  static_cast<int>(r), static_cast<int>(M), &one, x,
                  static_cast<int>(K), dt, static_cast<int>(r), &one,
                  lora_grads + a_off, static_cast<int>(K));
  return cublas_rc(s);
}

int layer_forward_gpu(CudaTrainState& st, const ParamLayout& layout,
                      int64_t layer, const float* x_in, const uint8_t* mask_dev,
                      int64_t B, int64_t S, const Acts& a, float* out) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
  const int64_t heads = c.num_attention_heads;
  const int64_t Dh = c.head_dim();
  const int64_t r = layout.rank;
  const double scale = layout.scale;
  const DevLayer& lo = st.off.layers[static_cast<size_t>(layer)];
  const LoRASlot& sq = layout.lora(layer, 0);
  const LoRASlot& sk = layout.lora(layer, 1);
  const LoRASlot& sv = layout.lora(layer, 2);
  const LoRASlot& so = layout.lora(layer, 3);
  const float* lp = st.lora_params;
  int rc = lora_fwd(st, x_in, st.base_raw(lo.qw), st.base_f(lo.qb),
                    a.lp_scratch, lp + sq.a_offset, lp + sq.b_offset, M, H,
                    H, r, scale, a.tq, a.q);
  if (rc != 0) return rc;
  rc = lora_fwd(st, x_in, st.base_raw(lo.kw), st.base_f(lo.kb),
                a.lp_scratch, lp + sk.a_offset, lp + sk.b_offset, M, H, H, r,
                scale, a.tk, a.k);
  if (rc != 0) return rc;
  rc = lora_fwd(st, x_in, st.base_raw(lo.vw), st.base_f(lo.vb),
                a.lp_scratch, lp + sv.a_offset, lp + sv.b_offset, M, H, H, r,
                scale, a.tv, a.v);
  if (rc != 0) return rc;
  rc = xlmr::detail::k_attention(
      a.q, a.k, a.v, mask_dev, static_cast<int>(B), static_cast<int>(S),
      static_cast<int>(heads), static_cast<int>(Dh), a.probs, a.attn);
  if (rc != 0) return rc;
  rc = lora_fwd(st, a.attn, st.base_raw(lo.ow), st.base_f(lo.ob),
                a.lp_scratch, lp + so.a_offset, lp + so.b_offset, M, H, H, r,
                scale, a.to, a.proj);
  if (rc != 0) return rc;
  rc = ct_copy(a.x1, x_in, M * H);
  if (rc != 0) return rc;
  rc = ct_add_scaled(a.x1, a.proj, 1.0f, M * H);
  if (rc != 0) return rc;
  rc = xlmr::detail::k_layernorm(
      xlmr::detail::kDtypeF32, a.x1, st.base_f(lo.alng), st.base_f(lo.alnb),
      static_cast<int>(M), static_cast<int>(H),
      static_cast<float>(c.layer_norm_eps), a.ln1);
  if (rc != 0) return rc;
  rc = base_gemm_fwd(st, a.ln1, st.base_raw(lo.f1w), st.base_f(lo.f1b),
                     a.lp_scratch, M, H, I, a.ffn_pre);
  if (rc != 0) return rc;
  rc = ct_copy(a.ffn_act, a.ffn_pre, M * I);
  if (rc != 0) return rc;
  rc = xlmr::detail::k_gelu(a.ffn_act, M * I);
  if (rc != 0) return rc;
  rc = base_gemm_fwd(st, a.ffn_act, st.base_raw(lo.f2w), st.base_f(lo.f2b),
                     a.lp_scratch, M, I, H, a.proj);
  if (rc != 0) return rc;
  rc = ct_copy(a.x2, a.ln1, M * H);
  if (rc != 0) return rc;
  rc = ct_add_scaled(a.x2, a.proj, 1.0f, M * H);
  if (rc != 0) return rc;
  return xlmr::detail::k_layernorm(
      xlmr::detail::kDtypeF32, a.x2, st.base_f(lo.olng), st.base_f(lo.olnb),
      static_cast<int>(M), static_cast<int>(H),
      static_cast<float>(c.layer_norm_eps), out);
}

int layer_backward_gpu(CudaTrainState& st, const ParamLayout& layout,
                       int64_t layer, const float* x_in, const Acts& a,
                       const float* dout, float* dp, float* row_sum,
                       float* dx2, float* dffn_act, float* dffn_pre,
                       float* dln1, float* dx1, float* dattn, float* dq,
                       float* dk, float* dv, float* dt, int64_t B, int64_t S) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
  const int64_t heads = c.num_attention_heads;
  const int64_t Dh = c.head_dim();
  const int64_t r = layout.rank;
  const double scale = layout.scale;
  const DevLayer& lo = st.off.layers[static_cast<size_t>(layer)];

  int rc = ct_layernorm_bwd(
      dout, a.x2, st.base_f(lo.olng), static_cast<int>(M),
      static_cast<int>(H), static_cast<float>(c.layer_norm_eps), dx2);
  if (rc != 0) return rc;
  rc = base_gemm_bwd_dx(st, dx2, st.base_raw(lo.f2w), a.lp_scratch, M, I, H,
                        false, dffn_act);
  if (rc != 0) return rc;
  rc = ct_gelu_bwd(dffn_pre, dffn_act, a.ffn_pre, M * I);
  if (rc != 0) return rc;
  rc = base_gemm_bwd_dx(st, dffn_pre, st.base_raw(lo.f1w), a.lp_scratch, M, H,
                        I, false, dln1);
  if (rc != 0) return rc;
  rc = ct_add_scaled(dln1, dx2, 1.0f, M * H);
  if (rc != 0) return rc;
  rc = ct_layernorm_bwd(dln1, a.x1, st.base_f(lo.alng), static_cast<int>(M),
                        static_cast<int>(H),
                        static_cast<float>(c.layer_norm_eps), dx1);
  if (rc != 0) return rc;

  const LoRASlot& so = layout.lora(layer, 3);
  rc = lora_bwd(st, dx1, a.attn, a.to, st.base_raw(lo.ow), a.lp_scratch,
                st.lora_params + so.a_offset,
                st.lora_params + so.b_offset, st.lora_grads, so.a_offset,
                so.b_offset, M, H, H, r, scale, false, dattn, dt);
  if (rc != 0) return rc;

  rc = ct_attn_bwd_dp(dp, dattn, a.v, a.probs, static_cast<int>(B),
                      static_cast<int>(S), static_cast<int>(H),
                      static_cast<int>(heads), static_cast<int>(Dh));
  if (rc != 0) return rc;
  rc = ct_attn_bwd_rowsum(row_sum, dp, a.probs, static_cast<int>(B),
                          static_cast<int>(heads), static_cast<int>(S));
  if (rc != 0) return rc;
  rc = ct_attn_bwd_dq(dq, dp, row_sum, a.probs, a.k, static_cast<int>(B),
                      static_cast<int>(S), static_cast<int>(H),
                      static_cast<int>(heads), static_cast<int>(Dh));
  if (rc != 0) return rc;
  rc = ct_attn_bwd_dkv(dk, dv, dp, row_sum, a.probs, a.q, dattn,
                       static_cast<int>(B), static_cast<int>(S),
                       static_cast<int>(H), static_cast<int>(heads),
                       static_cast<int>(Dh));
  if (rc != 0) return rc;

  const LoRASlot& sq = layout.lora(layer, 0);
  rc = lora_bwd(st, dq, x_in, a.tq, st.base_raw(lo.qw), a.lp_scratch,
                st.lora_params + sq.a_offset,
                st.lora_params + sq.b_offset, st.lora_grads, sq.a_offset,
                sq.b_offset, M, H, H, r, scale, true, dx1, dt);
  if (rc != 0) return rc;
  const LoRASlot& sk = layout.lora(layer, 1);
  rc = lora_bwd(st, dk, x_in, a.tk, st.base_raw(lo.kw), a.lp_scratch,
                st.lora_params + sk.a_offset,
                st.lora_params + sk.b_offset, st.lora_grads, sk.a_offset,
                sk.b_offset, M, H, H, r, scale, true, dx1, dt);
  if (rc != 0) return rc;
  const LoRASlot& sv = layout.lora(layer, 2);
  rc = lora_bwd(st, dv, x_in, a.tv, st.base_raw(lo.vw), a.lp_scratch,
                st.lora_params + sv.a_offset,
                st.lora_params + sv.b_offset, st.lora_grads, sv.a_offset,
                sv.b_offset, M, H, H, r, scale, true, dx1, dt);
  return rc;
}

int forward_gpu(CudaTrainState& st, const ParamLayout& layout, void* ws,
                const WsLayout& wl, int64_t B, int64_t S, bool store_ckpts) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t M = B * S;
  char* wb = static_cast<char*>(ws);
  int32_t* ids = reinterpret_cast<int32_t*>(wb + wl.off_ids);
  uint8_t* mask = reinterpret_cast<uint8_t*>(wb + wl.off_mask);
  int32_t* pos = reinterpret_cast<int32_t*>(wb + wl.off_pos);
  float* xa = reinterpret_cast<float*>(wb + wl.off_xa);
  float* xb = reinterpret_cast<float*>(wb + wl.off_xb);
  float* pooled = reinterpret_cast<float*>(wb + wl.off_pooled);
  int rc = xlmr::detail::k_positions(mask, static_cast<int>(B),
                                     static_cast<int>(S), c.pad_token_id,
                                     pos);
  if (rc != 0) return rc;
  rc = xlmr::detail::k_embed(
      xlmr::detail::kDtypeF32, ids, pos, st.base_f(st.off.word_emb),
      st.base_f(st.off.pos_emb), st.base_f(st.off.type_emb),
      static_cast<int>(B), static_cast<int>(S), static_cast<int>(H), xa);
  if (rc != 0) return rc;
  rc = xlmr::detail::k_layernorm(
      xlmr::detail::kDtypeF32, xa, st.base_f(st.off.emb_lng),
      st.base_f(st.off.emb_lnb), static_cast<int>(M), static_cast<int>(H),
      static_cast<float>(c.layer_norm_eps), xb);
  if (rc != 0) return rc;
  const Acts a = make_acts(ws, wl);
  float* cur = xb;
  float* nxt = xa;
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    if (store_ckpts) {
      float* ck = reinterpret_cast<float*>(wb + wl.off_ckpts) +
                  static_cast<size_t>(l) * static_cast<size_t>(M) *
                      static_cast<size_t>(H);
      rc = ct_copy(ck, cur, M * H);
      if (rc != 0) return rc;
    }
    rc = layer_forward_gpu(st, layout, l, cur, mask, B, S, a, nxt);
    if (rc != 0) return rc;
    std::swap(cur, nxt);
  }
  return xlmr::detail::k_pool(cur, static_cast<int>(B), static_cast<int>(S),
                              static_cast<int>(H), pooled);
}

Logits eval_cuda_logits(CudaTrainState& st, const ParamLayout& layout,
                        const xlmr::detail::HostWeights& host,
                        const std::vector<float>& params,
                        const std::vector<Sample>& samples,
                        const std::vector<TokenizedSample>& data,
                        int64_t max_tokens, int64_t batch_size,
                        std::vector<std::vector<float>>* pooled_out,
                        bool* ok) {
  (void)max_tokens;
  *ok = false;
  Logits logits;
  if (samples.empty()) {
    *ok = true;
    return logits;
  }
  const int64_t H = layout.hidden;
  std::vector<int> order(samples.size());
  for (size_t i = 0; i < samples.size(); ++i) order[i] = static_cast<int>(i);
  std::vector<float> all_pooled(
      static_cast<size_t>(samples.size()) * static_cast<size_t>(H));
  const int32_t pad_id = static_cast<int32_t>(host.cfg.pad_token_id);
  const int rc_up = upload_lora(st, params);
  if (rc_up != 0) return logits;
  for (int64_t start = 0; start < static_cast<int64_t>(samples.size());
       start += batch_size) {
    const int64_t count =
        std::min(batch_size, static_cast<int64_t>(samples.size()) - start);
    const PaddedBatch b = build_batch(data, order, start, count, pad_id);
    if (b.B <= 0 || b.S <= 0) return logits;
    const WsLayout wl = make_ws_layout(st.cfg, layout, b.B, b.S, st.lp_elem);
    std::string werr;
    if (!ensure_workspace(st, wl.total, &werr)) return logits;
    char* wb = static_cast<char*>(st.ws);
    int32_t* ids = reinterpret_cast<int32_t*>(wb + wl.off_ids);
    uint8_t* mask = reinterpret_cast<uint8_t*>(wb + wl.off_mask);
    const size_t m = static_cast<size_t>(b.B) * static_cast<size_t>(b.S);
    cudaError_t ce =
        cudaMemcpy(ids, b.ids.data(), m * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) return logits;
    ce = cudaMemcpy(mask, b.mask.data(), m * sizeof(uint8_t),
                    cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) return logits;
    const int rc = forward_gpu(st, layout, st.ws, wl, b.B, b.S, false);
    if (rc != 0) return logits;
    std::vector<float> pooled(static_cast<size_t>(b.B * H));
    ce = cudaMemcpy(pooled.data(),
                    reinterpret_cast<float*>(wb + wl.off_pooled),
                    static_cast<size_t>(b.B * H) * sizeof(float),
                    cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) return logits;
    for (int64_t i = 0; i < count; ++i) {
      const int oi = b.order_indices[static_cast<size_t>(i)];
      std::memcpy(all_pooled.data() +
                      static_cast<size_t>(oi) * static_cast<size_t>(H),
                  pooled.data() +
                      static_cast<size_t>(i) * static_cast<size_t>(H),
                  static_cast<size_t>(H) * sizeof(float));
    }
  }
  head_logits(layout, params, all_pooled,
              static_cast<int64_t>(samples.size()), &logits);
  if (pooled_out) {
    pooled_out->assign(samples.size(), {});
    for (size_t i = 0; i < samples.size(); ++i) {
      (*pooled_out)[i].assign(
          all_pooled.begin() + static_cast<std::ptrdiff_t>(i * H),
          all_pooled.begin() + static_cast<std::ptrdiff_t>((i + 1) * H));
    }
  }
  *ok = true;
  return logits;
}

}  // namespace

std::expected<CudaTrainResult, std::string> train_cuda_and_eval(
    const xlmr::detail::HostWeights& host, const ParamLayout& layout,
    const LabelsSpec& spec, const std::vector<TokenizedSample>& train_data,
    const std::vector<Sample>& calib_samples,
    const std::vector<TokenizedSample>& calib_tok, int64_t epochs,
    int64_t batch_size, int64_t grad_accum, double lr, double weight_decay,
    double grad_clip, uint64_t seed,
    const std::function<void(const std::string&)>& log) {
  (void)spec;
  auto st_ptr = std::make_unique<CudaTrainState>();
  CudaTrainState& st = *st_ptr;
  st.cfg = host.cfg;
  cublasStatus_t cs = cublasCreate(&st.handle);
  if (cs != CUBLAS_STATUS_SUCCESS) {
    return std::unexpected("classify train cuda: cublasCreate failed (" +
                           std::to_string(static_cast<int>(cs)) + ")");
  }
  std::string err;
  if (detect_lowp_dtype(st, &err) != 0) return std::unexpected(err);
  if (!build_device_base(st, host, layout, &err)) return std::unexpected(err);

  const auto t0 = std::chrono::steady_clock::now();
  CudaTrainResult result;
  result.params = init_params(layout, seed);
  int rc = upload_lora(st, result.params);
  if (rc != 0) {
    return std::unexpected("classify train cuda: upload lora failed (" +
                           std::to_string(rc) + ")");
  }
  AdamState adam = make_adam(layout);
  std::vector<float> grads(static_cast<size_t>(layout.total), 0.0f);
  std::vector<float> lora_grads_host(
      static_cast<size_t>(layout.lora_total), 0.0f);
  result.first_batch_head_grad_max.assign(layout.heads.size(), 0.0);
  result.head_update_steps.assign(layout.heads.size(), 0);
  const int64_t n = static_cast<int64_t>(train_data.size());
  if (n == 0) return result;
  const int32_t pad_id = static_cast<int32_t>(host.cfg.pad_token_id);
  int64_t accum_count = 0;
  bool captured_first = false;
  double step_loss_sum = 0.0;
  bool have_first = false;

  for (int64_t epoch = 0; epoch < epochs; ++epoch) {
    const std::vector<int> order = make_order(n, seed, epoch);
    for (int64_t start = 0; start < n; start += batch_size) {
      const int64_t count = std::min(batch_size, n - start);
      const PaddedBatch b = build_batch(train_data, order, start, count, pad_id);
      if (b.B <= 0 || b.S <= 0) continue;
      const WsLayout wl = make_ws_layout(st.cfg, layout, b.B, b.S, st.lp_elem);
      std::string werr;
      if (!ensure_workspace(st, wl.total, &werr)) return std::unexpected(werr);
      char* wb = static_cast<char*>(st.ws);
      int32_t* ids = reinterpret_cast<int32_t*>(wb + wl.off_ids);
      uint8_t* mask = reinterpret_cast<uint8_t*>(wb + wl.off_mask);
      const size_t m = static_cast<size_t>(b.B) * static_cast<size_t>(b.S);
      cudaError_t ce = cudaMemcpy(ids, b.ids.data(), m * sizeof(int32_t),
                                  cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: ids copy: ") +
            cudaGetErrorString(ce));
      }
      ce = cudaMemcpy(mask, b.mask.data(), m * sizeof(uint8_t),
                      cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: mask copy: ") +
            cudaGetErrorString(ce));
      }
      rc = ct_zero(st.lora_grads, layout.lora_total);
      if (rc != 0) {
        return std::unexpected("classify train cuda: zero lora grads (" +
                               std::to_string(rc) + ")");
      }
      rc = forward_gpu(st, layout, st.ws, wl, b.B, b.S, true);
      if (rc != 0) {
        return std::unexpected("classify train cuda: forward failed (" +
                               std::to_string(rc) + ")");
      }
      std::vector<float> pooled(static_cast<size_t>(b.B * layout.hidden));
      ce = cudaMemcpy(pooled.data(),
                      reinterpret_cast<float*>(wb + wl.off_pooled),
                      static_cast<size_t>(b.B * layout.hidden) * sizeof(float),
                      cudaMemcpyDeviceToHost);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: pooled copy: ") +
            cudaGetErrorString(ce));
      }
      std::vector<float> dpooled;
      const double loss = head_loss_backward(layout, result.params, grads,
                                             pooled, b.labels, b.B, &dpooled);
      // Build the CLS-only output gradient.
      std::vector<float> dout_host(
          static_cast<size_t>(b.B * b.S * layout.hidden), 0.0f);
      for (int64_t bi = 0; bi < b.B; ++bi) {
        std::memcpy(
            dout_host.data() +
                static_cast<size_t>(bi * b.S * layout.hidden),
            dpooled.data() + static_cast<size_t>(bi * layout.hidden),
            static_cast<size_t>(layout.hidden) * sizeof(float));
      }
      float* dout_dev = reinterpret_cast<float*>(wb + wl.off_dout);
      ce = cudaMemcpy(dout_dev, dout_host.data(),
                      dout_host.size() * sizeof(float),
                      cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: dout copy: ") +
            cudaGetErrorString(ce));
      }
      const Acts a = make_acts(st.ws, wl);
      float* ckpt_base = reinterpret_cast<float*>(wb + wl.off_ckpts);
      float* dp = reinterpret_cast<float*>(wb + wl.off_dp);
      float* row_sum = reinterpret_cast<float*>(wb + wl.off_rowsum);
      float* dx2 = reinterpret_cast<float*>(wb + wl.off_dx2);
      float* dffn_act = reinterpret_cast<float*>(wb + wl.off_dffn_act);
      float* dffn_pre = reinterpret_cast<float*>(wb + wl.off_dffn_pre);
      float* dln1 = reinterpret_cast<float*>(wb + wl.off_dln1);
      float* dx1 = reinterpret_cast<float*>(wb + wl.off_dx1);
      float* dattn = reinterpret_cast<float*>(wb + wl.off_dattn);
      float* dq = reinterpret_cast<float*>(wb + wl.off_dq);
      float* dk = reinterpret_cast<float*>(wb + wl.off_dk);
      float* dv = reinterpret_cast<float*>(wb + wl.off_dv);
      float* dt = reinterpret_cast<float*>(wb + wl.off_dt);
      float* dcur = dout_dev;
      for (int64_t l = layout.layers - 1; l >= 0; --l) {
        const float* x_in =
            ckpt_base + static_cast<size_t>(l) * m *
                            static_cast<size_t>(layout.hidden);
        rc = layer_forward_gpu(st, layout, l, x_in, mask, b.B, b.S, a, dx2);
        if (rc != 0) {
          return std::unexpected("classify train cuda: recompute failed (" +
                                 std::to_string(rc) + ")");
        }
        rc = layer_backward_gpu(st, layout, l, x_in, a, dcur, dp, row_sum,
                                dx2, dffn_act, dffn_pre, dln1, dx1, dattn,
                                dq, dk, dv, dt, b.B, b.S);
        if (rc != 0) {
          return std::unexpected("classify train cuda: backward failed (" +
                                 std::to_string(rc) + ")");
        }
        std::swap(dcur, dx1);
      }
      ce = cudaMemcpy(lora_grads_host.data(), st.lora_grads,
                      static_cast<size_t>(layout.lora_total) * sizeof(float),
                      cudaMemcpyDeviceToHost);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: lora grads copy: ") +
            cudaGetErrorString(ce));
      }
      for (int64_t i = 0; i < layout.lora_total; ++i) {
        grads[static_cast<size_t>(i)] += lora_grads_host[static_cast<size_t>(i)];
      }
      step_loss_sum += loss;
      ++result.micro_steps;
      ++accum_count;
      if (!captured_first) {
        captured_first = true;
        for (size_t h = 0; h < layout.heads.size(); ++h) {
          const HeadSlot& hs = layout.heads[h];
          double mx = 0.0;
          for (int64_t i = 0; i < hs.num_labels * hs.hidden; ++i) {
            mx = std::max(
                mx, std::fabs(static_cast<double>(
                        grads[static_cast<size_t>(hs.w_offset + i)])));
          }
          for (int64_t i = 0; i < hs.num_labels; ++i) {
            mx = std::max(
                mx, std::fabs(static_cast<double>(
                        grads[static_cast<size_t>(hs.b_offset + i)])));
          }
          result.first_batch_head_grad_max[h] = mx;
        }
      }
      if (accum_count >= grad_accum || start + batch_size >= n) {
        const double inv = 1.0 / static_cast<double>(accum_count);
        for (float& g : grads) {
          g = static_cast<float>(static_cast<double>(g) * inv);
        }
        const OptimizerStepInfo info = adamw_step(
            layout, result.params, grads, adam, lr, weight_decay, grad_clip);
        std::fill(grads.begin(), grads.end(), 0.0f);
        for (size_t h = 0; h < layout.heads.size(); ++h) {
          result.head_update_steps[h] += info.head_updates[h];
        }
        rc = upload_lora(st, result.params);
        if (rc != 0) {
          return std::unexpected("classify train cuda: upload lora after step (" +
                                 std::to_string(rc) + ")");
        }
        const double step_loss =
            step_loss_sum / static_cast<double>(accum_count);
        result.step_losses.push_back(step_loss);
        if (!have_first) {
          result.first_loss = step_loss;
          have_first = true;
        }
        result.final_loss = step_loss;
        ++result.steps;
        if (log) {
          std::ostringstream os;
          os << "train: step " << result.steps << " loss "
             << std::setprecision(6) << step_loss;
          log(os.str());
        }
        accum_count = 0;
        step_loss_sum = 0.0;
      }
    }
  }

  bool eval_ok = false;
  result.premerge_logits = eval_cuda_logits(
      st, layout, host, result.params, calib_samples, calib_tok, 0, batch_size,
      &result.premerge_pooled, &eval_ok);
  if (!eval_ok) {
    return std::unexpected("classify train cuda: calibration evaluation failed");
  }
  const auto t1 = std::chrono::steady_clock::now();
  result.seconds = std::chrono::duration<double>(t1 - t0).count();
  result.peak_device_bytes = st.peak_bytes;
  result.cuda = true;
  return result;
}

}  // namespace sonicboom::classify::detail

#else  // !SONICBOOM_USE_CUDA

namespace sonicboom::classify::detail {

std::expected<CudaTrainResult, std::string> train_cuda_and_eval(
    const xlmr::detail::HostWeights& host, const ParamLayout& layout,
    const LabelsSpec& spec, const std::vector<TokenizedSample>& train_data,
    const std::vector<Sample>& calib_samples,
    const std::vector<TokenizedSample>& calib_tok, int64_t epochs,
    int64_t batch_size, int64_t grad_accum, double lr, double weight_decay,
    double grad_clip, uint64_t seed,
    const std::function<void(const std::string&)>& log) {
  (void)host;
  (void)layout;
  (void)spec;
  (void)train_data;
  (void)calib_samples;
  (void)calib_tok;
  (void)epochs;
  (void)batch_size;
  (void)grad_accum;
  (void)lr;
  (void)weight_decay;
  (void)grad_clip;
  (void)seed;
  (void)log;
  return std::unexpected(
      "classify train cuda: SonicBoom was built without CUDA support");
}

}  // namespace sonicboom::classify::detail

#endif  // SONICBOOM_USE_CUDA
