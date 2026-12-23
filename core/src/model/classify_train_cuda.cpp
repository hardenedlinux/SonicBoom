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
  size_t off_probs = 0, off_dp = 0;
  size_t off_q_lp = 0, off_k_lp = 0, off_v_lp = 0, off_do_lp = 0;
  size_t off_probs_lp = 0, off_ds_lp = 0;
  size_t off_bhsd_f32 = 0;
  size_t off_lp_scratch = 0;
  size_t off_qkv = 0, off_dqkv_lp = 0;
  size_t off_x1 = 0, off_ln1 = 0, off_x2 = 0;
  size_t off_ffn_pre = 0, off_ffn_act = 0;
  size_t off_pooled = 0;
  size_t off_dpooled = 0;
  size_t off_dout = 0, off_dx2 = 0, off_dffn_act = 0, off_dffn_pre = 0;
  size_t off_dln1 = 0, off_dx1 = 0, off_dattn = 0;
  size_t off_dq = 0, off_dk = 0, off_dv = 0, off_dt = 0;
  bool store_saved = false;
  size_t off_saved = 0;
  size_t saved_layer_stride = 0;
  size_t saved_off_x1 = 0, saved_off_x2 = 0, saved_off_ffn_pre = 0;
  size_t saved_off_attn = 0;
  size_t saved_off_tq = 0, saved_off_tk = 0, saved_off_tv = 0;
  size_t saved_off_to = 0;
  size_t saved_off_q_lp = 0, saved_off_k_lp = 0, saved_off_v_lp = 0;
  size_t saved_off_probs_lp = 0;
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
  void* qkv_w = nullptr;
  size_t qkv_bytes = 0;
  float* lora_params = nullptr;
  float* lora_grads = nullptr;
  float* lora_accum_grads = nullptr;
  float* lora_adam_m = nullptr;
  float* lora_adam_v = nullptr;
  int64_t* lora_steps = nullptr;
  double* reduce_partial = nullptr;
  double* reduce_out = nullptr;
  int64_t lora_total = 0;
  int64_t lora_slice_elems = 0;
  int lora_n_slices = 0;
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
    if (lora_accum_grads) {
      cudaFree(lora_accum_grads);
      lora_accum_grads = nullptr;
    }
    if (lora_adam_m) {
      cudaFree(lora_adam_m);
      lora_adam_m = nullptr;
    }
    if (lora_adam_v) {
      cudaFree(lora_adam_v);
      lora_adam_v = nullptr;
    }
    if (lora_steps) {
      cudaFree(lora_steps);
      lora_steps = nullptr;
    }
    if (reduce_partial) {
      cudaFree(reduce_partial);
      reduce_partial = nullptr;
    }
    if (reduce_out) {
      cudaFree(reduce_out);
      reduce_out = nullptr;
    }
    if (qkv_w) {
      cudaFree(qkv_w);
      qkv_w = nullptr;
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
  float* qkv;
  void* dqkv_lp;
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
              reinterpret_cast<void*>(b + l.off_lp_scratch),
              reinterpret_cast<float*>(b + l.off_qkv),
              static_cast<void*>(b + l.off_dqkv_lp)};
}

struct AttnWs {
  void* q_lp;
  void* k_lp;
  void* v_lp;
  void* do_lp;
  void* probs_lp;
  void* ds_lp;
  float* scores;
  float* dp;
  float* bhsd;
};

AttnWs make_attn_ws(void* ws, const WsLayout& l) {
  char* b = static_cast<char*>(ws);
  return AttnWs{static_cast<void*>(b + l.off_q_lp),
                static_cast<void*>(b + l.off_k_lp),
                static_cast<void*>(b + l.off_v_lp),
                static_cast<void*>(b + l.off_do_lp),
                static_cast<void*>(b + l.off_probs_lp),
                static_cast<void*>(b + l.off_ds_lp),
                reinterpret_cast<float*>(b + l.off_probs),
                reinterpret_cast<float*>(b + l.off_dp),
                reinterpret_cast<float*>(b + l.off_bhsd_f32)};
}

void apply_saved_views(void* ws, const WsLayout& wl, int64_t layer, Acts& a,
                       AttnWs& aw) {
  char* base = static_cast<char*>(ws) + wl.off_saved +
               static_cast<size_t>(layer) * wl.saved_layer_stride;
  auto f = [&](size_t off) {
    return reinterpret_cast<float*>(base + off);
  };
  auto v = [&](size_t off) { return static_cast<void*>(base + off); };
  a.x1 = f(wl.saved_off_x1);
  a.x2 = f(wl.saved_off_x2);
  a.ffn_pre = f(wl.saved_off_ffn_pre);
  a.attn = f(wl.saved_off_attn);
  a.tq = f(wl.saved_off_tq);
  a.tk = f(wl.saved_off_tk);
  a.tv = f(wl.saved_off_tv);
  a.to = f(wl.saved_off_to);
  aw.q_lp = v(wl.saved_off_q_lp);
  aw.k_lp = v(wl.saved_off_k_lp);
  aw.v_lp = v(wl.saved_off_v_lp);
  aw.probs_lp = v(wl.saved_off_probs_lp);
}

size_t fill_saved_layout(WsLayout& l, const xlmr::Config& c,
                         const ParamLayout& layout, int64_t B, int64_t S,
                         size_t lp_elem) {
  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
  const size_t M = static_cast<size_t>(B) * static_cast<size_t>(S);
  const size_t H = static_cast<size_t>(layout.hidden);
  const size_t I = static_cast<size_t>(c.intermediate_size);
  const size_t r = static_cast<size_t>(layout.rank);
  const size_t heads = static_cast<size_t>(c.num_attention_heads);
  const size_t scores = static_cast<size_t>(B) * heads *
                        static_cast<size_t>(S) * static_cast<size_t>(S);
  const size_t mh = M * H * sizeof(float);
  const size_t mi = M * I * sizeof(float);
  const size_t mr = M * r * sizeof(float);
  const size_t mh_lp = M * H * lp_elem;
  const size_t sc_lp = scores * lp_elem;
  size_t so = 0;
  auto stake = [&](size_t bytes) -> size_t {
    so = align256(so);
    const size_t res = so;
    so += bytes;
    return res;
  };
  l.saved_off_x1 = stake(mh);
  l.saved_off_x2 = stake(mh);
  l.saved_off_ffn_pre = stake(mi);
  l.saved_off_attn = stake(mh);
  l.saved_off_tq = stake(mr);
  l.saved_off_tk = stake(mr);
  l.saved_off_tv = stake(mr);
  l.saved_off_to = stake(mr);
  l.saved_off_q_lp = stake(mh_lp);
  l.saved_off_k_lp = stake(mh_lp);
  l.saved_off_v_lp = stake(mh_lp);
  l.saved_off_probs_lp = stake(sc_lp);
  return align256(so);
}

WsLayout make_ws_layout(const xlmr::Config& c, const ParamLayout& layout,
                        int64_t B, int64_t S, size_t lp_elem,
                        bool store_saved = false) {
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
  const size_t mh_lp = M * H * lp_elem;
  const size_t sc_lp = scores * lp_elem;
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
  l.off_q_lp = take(mh_lp);
  l.off_k_lp = take(mh_lp);
  l.off_v_lp = take(mh_lp);
  l.off_do_lp = take(mh_lp);
  l.off_probs_lp = take(sc_lp);
  l.off_ds_lp = take(sc_lp);
  l.off_bhsd_f32 = take(mh);
  l.off_lp_scratch =
      take(lp_elem == 2 ? M * std::max(H, I) * lp_elem : 0);
  l.off_qkv = take(lp_elem == 2 ? M * 3 * H * sizeof(float) : 0);
  l.off_dqkv_lp = take(lp_elem == 2 ? M * 3 * H * lp_elem : 0);
  l.off_x1 = take(mh);
  l.off_ln1 = take(mh);
  l.off_x2 = take(mh);
  l.off_ffn_pre = take(mi);
  l.off_ffn_act = take(mi);
  l.off_pooled = take(static_cast<size_t>(B) * H * sizeof(float));
  l.off_dpooled = take(static_cast<size_t>(B) * H * sizeof(float));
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
  l.store_saved = store_saved;
  if (store_saved) {
    l.saved_layer_stride =
        fill_saved_layout(l, c, layout, B, S, lp_elem);
    l.off_saved = take(L * l.saved_layer_stride);
  }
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
      st.base_bytes + st.lora_bytes + st.qkv_bytes + st.ws_cap);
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

constexpr int kLoraReduceBlocks = 128;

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
  if (st.lowp_dtype != 0) {
    const size_t layer_qkv =
        static_cast<size_t>(3) * static_cast<size_t>(H) *
        static_cast<size_t>(H) * st.lp_elem;
    const size_t total_layers =
        static_cast<size_t>(c.num_hidden_layers);
    st.qkv_bytes = total_layers * layer_qkv;
    ce = cudaMalloc(&st.qkv_w, st.qkv_bytes);
    if (ce != cudaSuccess) {
      if (err) {
        *err = std::string("classify train cuda: qkv cudaMalloc failed: ") +
               cudaGetErrorString(ce);
      }
      return false;
    }
    const size_t layer_w = static_cast<size_t>(H) * static_cast<size_t>(H) *
                           st.lp_elem;
    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
      const DevLayer& lo = b.layers[static_cast<size_t>(l)];
      char* dst = static_cast<char*>(st.qkv_w) +
                  static_cast<size_t>(l) * layer_qkv;
      ce = cudaMemcpy(dst, st.base_raw(lo.qw), layer_w,
                      cudaMemcpyDeviceToDevice);
      if (ce == cudaSuccess) {
        ce = cudaMemcpy(dst + layer_w, st.base_raw(lo.kw), layer_w,
                        cudaMemcpyDeviceToDevice);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpy(dst + 2 * layer_w, st.base_raw(lo.vw), layer_w,
                        cudaMemcpyDeviceToDevice);
      }
      if (ce != cudaSuccess) {
        if (err) {
          *err = std::string("classify train cuda: qkv weight copy: ") +
                 cudaGetErrorString(ce);
        }
        return false;
      }
    }
  }
  st.lora_total = layout.lora_total;
  int64_t slice_elems = 0;
  int n_lora_slices = 0;
  for (const ParamSlice& sl : layout.slices) {
    if (sl.kind >= 2) continue;
    if (slice_elems == 0) slice_elems = sl.count;
    if (sl.count != slice_elems ||
        sl.offset != static_cast<int64_t>(n_lora_slices) * slice_elems) {
      if (err) *err = "classify train cuda: unsupported lora slice layout";
      return false;
    }
    ++n_lora_slices;
  }
  if (slice_elems <= 0 || n_lora_slices <= 0 ||
      static_cast<int64_t>(n_lora_slices) * slice_elems != layout.lora_total) {
    if (err) *err = "classify train cuda: invalid lora slice layout";
    return false;
  }
  st.lora_slice_elems = slice_elems;
  st.lora_n_slices = n_lora_slices;
  const size_t lora_f_bytes =
      static_cast<size_t>(layout.lora_total) * sizeof(float);
  auto alloc_lora_f = [&](float** out, const char* name) -> bool {
    const cudaError_t e = cudaMalloc(out, lora_f_bytes);
    if (e != cudaSuccess) {
      if (err) {
        *err = std::string("classify train cuda: ") + name +
               " cudaMalloc: " + cudaGetErrorString(e);
      }
      return false;
    }
    return true;
  };
  if (!alloc_lora_f(&st.lora_params, "lora params") ||
      !alloc_lora_f(&st.lora_grads, "lora grads") ||
      !alloc_lora_f(&st.lora_accum_grads, "lora accum grads") ||
      !alloc_lora_f(&st.lora_adam_m, "lora adam m") ||
      !alloc_lora_f(&st.lora_adam_v, "lora adam v")) {
    return false;
  }
  ce = cudaMalloc(&st.lora_steps,
                  static_cast<size_t>(n_lora_slices) * sizeof(int64_t));
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: lora steps cudaMalloc: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  ce = cudaMalloc(&st.reduce_partial,
                  static_cast<size_t>(kLoraReduceBlocks) * sizeof(double));
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: reduce partial cudaMalloc: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  ce = cudaMalloc(&st.reduce_out, sizeof(double));
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: reduce out cudaMalloc: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  ce = cudaMemset(st.lora_accum_grads, 0, lora_f_bytes);
  if (ce == cudaSuccess) ce = cudaMemset(st.lora_adam_m, 0, lora_f_bytes);
  if (ce == cudaSuccess) ce = cudaMemset(st.lora_adam_v, 0, lora_f_bytes);
  if (ce == cudaSuccess) {
    ce = cudaMemset(st.lora_steps, 0,
                    static_cast<size_t>(n_lora_slices) * sizeof(int64_t));
  }
  if (ce != cudaSuccess) {
    if (err) {
      *err = std::string("classify train cuda: lora state memset: ") +
             cudaGetErrorString(ce);
    }
    return false;
  }
  st.lora_bytes = lora_f_bytes * 5 +
                  static_cast<size_t>(n_lora_slices) * sizeof(int64_t) +
                  static_cast<size_t>(kLoraReduceBlocks) * sizeof(double) +
                  sizeof(double);
  st.peak_bytes = static_cast<int64_t>(
      st.base_bytes + st.lora_bytes + st.qkv_bytes);
  return true;
}

int upload_lora(CudaTrainState& st, const std::vector<float>& params) {
  const cudaError_t ce =
      cudaMemcpy(st.lora_params, params.data(),
                 static_cast<size_t>(st.lora_total) * sizeof(float),
                 cudaMemcpyHostToDevice);
  return ce == cudaSuccess ? 0 : static_cast<int>(ce);
}

int base_gemm_fwd_from_lp(CudaTrainState& st, const void* x_lp,
                          const void* base_w, const float* base_b, int64_t M,
                          int64_t K, int64_t N, float* y) {
  if (st.lowp_dtype == 0) {
    return xlmr::detail::k_linear(
        st.handle, xlmr::detail::kDtypeF32, static_cast<const float*>(x_lp),
        base_w, base_b, nullptr, static_cast<int>(M), static_cast<int>(K),
        static_cast<int>(N), y);
  }
  const float one = 1.0f;
  const float zero = 0.0f;
  const cublasStatus_t s = cublasGemmEx(
      st.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &one, base_w,
      st.lowp_ab_type, static_cast<int>(K), x_lp, st.lowp_ab_type,
      static_cast<int>(K), &zero, y, CUDA_R_32F, static_cast<int>(N),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (s != CUBLAS_STATUS_SUCCESS) return cublas_rc(s);
  if (base_b != nullptr) return ct_add_bias(y, base_b, M, N);
  return 0;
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
  return base_gemm_fwd_from_lp(st, scratch, base_w, base_b, M, K, N, y);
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

int qkv_base_fwd_from_lp(CudaTrainState& st, const void* x_lp,
                         const void* qkv_w, int64_t M, int64_t H, float* y) {
  if (st.lowp_dtype == 0) return -1;
  const float one = 1.0f;
  const float zero = 0.0f;
  const int N = static_cast<int>(3 * H);
  const cublasStatus_t s = cublasGemmEx(
      st.handle, CUBLAS_OP_T, CUBLAS_OP_N, N, static_cast<int>(M),
      static_cast<int>(H), &one, qkv_w, st.lowp_ab_type, static_cast<int>(H),
      x_lp, st.lowp_ab_type, static_cast<int>(H), &zero, y, CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return cublas_rc(s);
}

int lora_add_fwd(CudaTrainState& st, const float* x, const float* A,
                 const float* B, int64_t M, int64_t K, int64_t N, int64_t r,
                 double scale, float* t, float* y, int64_t y_ld) {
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
                  static_cast<int>(y_ld));
  return cublas_rc(s);
}

int qkv_base_bwd_dx_from_lp(CudaTrainState& st, const void* dy_lp,
                            const void* qkv_w, int64_t M, int64_t H,
                            float* dx) {
  if (st.lowp_dtype == 0) return -1;
  const float one = 1.0f;
  const float beta = 1.0f;
  const int N = static_cast<int>(3 * H);
  const cublasStatus_t s = cublasGemmEx(
      st.handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(H),
      static_cast<int>(M), N, &one, qkv_w, st.lowp_ab_type,
      static_cast<int>(H), dy_lp, st.lowp_ab_type, N, &beta, dx, CUDA_R_32F,
      static_cast<int>(H), CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return cublas_rc(s);
}

int lora_fwd(CudaTrainState& st, const float* x, const void* base_w,
             const float* base_b, void* scratch, const float* A,
             const float* B, int64_t M, int64_t K, int64_t N, int64_t r,
             double scale, float* t, float* y, const void* x_lp = nullptr) {
  int rc;
  if (x_lp != nullptr) {
    rc = base_gemm_fwd_from_lp(st, x_lp, base_w, base_b, M, K, N, y);
  } else {
    rc = base_gemm_fwd(st, x, base_w, base_b, scratch, M, K, N, y);
  }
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
             double scale, bool accumulate_dx, float* dx, float* dt,
             bool skip_base = false) {
  const float one = 1.0f;
  const float zero = 0.0f;
  const float sc = static_cast<float>(scale);
  int rc = 0;
  if (!skip_base) {
    rc = base_gemm_bwd_dx(st, dy, base_w, scratch, M, K, N, accumulate_dx, dx);
    if (rc != 0) return rc;
  }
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

int batched_gemm_lp(CudaTrainState& st, cublasOperation_t ta,
                    cublasOperation_t tb, int m, int n, int k, float alpha,
                    const void* a, int lda, long long stride_a, const void* b,
                    int ldb, long long stride_b, float beta, float* c, int ldc,
                    long long stride_c, int batch) {
  const cublasGemmAlgo_t algo = st.lowp_dtype == 0
                                    ? CUBLAS_GEMM_DEFAULT
                                    : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  const cublasStatus_t s = cublasGemmStridedBatchedEx(
      st.handle, ta, tb, m, n, k, &alpha, a, st.lowp_ab_type, lda, stride_a, b,
      st.lowp_ab_type, ldb, stride_b, &beta, c, CUDA_R_32F, ldc, stride_c,
      batch, CUBLAS_COMPUTE_32F, algo);
  return cublas_rc(s);
}

int attention_forward_lp(CudaTrainState& st, const xlmr::Config& c,
                         const Acts& a, const uint8_t* mask_dev, int64_t B,
                         int64_t S, const AttnWs& aw, const float* qb = nullptr,
                         const float* kb = nullptr, const float* vb = nullptr,
                         const float* qkv_src = nullptr) {
  const int heads = static_cast<int>(c.num_attention_heads);
  const int Dh = static_cast<int>(c.head_dim());
  const int bi = static_cast<int>(B);
  const int si = static_cast<int>(S);
  const int bh = bi * heads;
  const int H = heads * Dh;
  const long long s_dh = static_cast<long long>(si) * Dh;
  const long long s_ss = static_cast<long long>(si) * si;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  const int stride = qkv_src != nullptr ? 3 * H : H;
  const float* qbase = qkv_src != nullptr ? qkv_src : a.q;
  const float* kbase = qkv_src != nullptr ? qkv_src : a.k;
  const float* vbase = qkv_src != nullptr ? qkv_src : a.v;
  const int koff = qkv_src != nullptr ? H : 0;
  const int voff = qkv_src != nullptr ? 2 * H : 0;
  int rc = ct_transpose_bsh_to_bhsd_lp_strided(
      aw.q_lp, qbase, stride, 0, qb, bi, si, heads, Dh, st.lowp_dtype);
  if (rc != 0) return rc;
  rc = ct_transpose_bsh_to_bhsd_lp_strided(
      aw.k_lp, kbase, stride, koff, kb, bi, si, heads, Dh, st.lowp_dtype);
  if (rc != 0) return rc;
  rc = ct_transpose_bsh_to_bhsd_lp_strided(
      aw.v_lp, vbase, stride, voff, vb, bi, si, heads, Dh, st.lowp_dtype);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_T, CUBLAS_OP_N, si, si, Dh, scale, aw.k_lp,
                       Dh, s_dh, aw.q_lp, Dh, s_dh, 0.0f, aw.scores, si, s_ss,
                       bh);
  if (rc != 0) return rc;
  rc = ct_mask_softmax_f32_to_lp(aw.probs_lp, aw.scores, mask_dev, bi, heads,
                                 si, st.lowp_dtype);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_N, CUBLAS_OP_N, Dh, si, si, 1.0f,
                       aw.v_lp, Dh, s_dh, aw.probs_lp, si, s_ss, 0.0f, aw.bhsd,
                       Dh, s_dh, bh);
  if (rc != 0) return rc;
  return ct_transpose_bhsd_to_bsh_f32(a.attn, aw.bhsd, bi, si, heads, Dh);
}

int attention_backward_lp(CudaTrainState& st, const xlmr::Config& c,
                          const Acts& a, const AttnWs& aw, const float* dattn,
                          float* dq, float* dk, float* dv, int64_t B,
                          int64_t S, void* dqkv_lp = nullptr,
                          int pack_stride = 0) {
  (void)a;
  const int heads = static_cast<int>(c.num_attention_heads);
  const int Dh = static_cast<int>(c.head_dim());
  const int H = heads * Dh;
  const int bi = static_cast<int>(B);
  const int si = static_cast<int>(S);
  const int bh = bi * heads;
  const long long s_dh = static_cast<long long>(si) * Dh;
  const long long s_ss = static_cast<long long>(si) * si;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  auto transpose_out = [&](float* dst, int offset) -> int {
    if (dqkv_lp != nullptr) {
      return ct_transpose_bhsd_to_bsh_f32_pack_lp(
          dst, dqkv_lp, pack_stride, offset, aw.bhsd, bi, si, heads, Dh,
          st.lowp_dtype);
    }
    return ct_transpose_bhsd_to_bsh_f32(dst, aw.bhsd, bi, si, heads, Dh);
  };
  int rc = ct_transpose_bsh_to_bhsd_lp(aw.do_lp, dattn, bi, si, heads, Dh,
                                       st.lowp_dtype);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_N, CUBLAS_OP_T, Dh, si, si, 1.0f,
                       aw.do_lp, Dh, s_dh, aw.probs_lp, si, s_ss, 0.0f, aw.bhsd,
                       Dh, s_dh, bh);
  if (rc != 0) return rc;
  rc = transpose_out(dv, 2 * H);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_T, CUBLAS_OP_N, si, si, Dh, 1.0f, aw.v_lp,
                       Dh, s_dh, aw.do_lp, Dh, s_dh, 0.0f, aw.dp, si, s_ss, bh);
  if (rc != 0) return rc;
  rc = ct_softmax_bwd_to_lp(aw.ds_lp, aw.probs_lp, aw.dp, bi, heads, si, scale,
                            st.lowp_dtype);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_N, CUBLAS_OP_N, Dh, si, si, 1.0f, aw.k_lp,
                       Dh, s_dh, aw.ds_lp, si, s_ss, 0.0f, aw.bhsd, Dh, s_dh,
                       bh);
  if (rc != 0) return rc;
  rc = transpose_out(dq, 0);
  if (rc != 0) return rc;
  rc = batched_gemm_lp(st, CUBLAS_OP_N, CUBLAS_OP_T, Dh, si, si, 1.0f, aw.q_lp,
                       Dh, s_dh, aw.ds_lp, si, s_ss, 0.0f, aw.bhsd, Dh, s_dh,
                       bh);
  if (rc != 0) return rc;
  return transpose_out(dk, H);
}

int layer_forward_gpu(CudaTrainState& st, const ParamLayout& layout,
                      int64_t layer, const float* x_in, const uint8_t* mask_dev,
                      int64_t B, int64_t S, const Acts& a, const AttnWs& aw,
                      float* out) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
  const int64_t r = layout.rank;
  const double scale = layout.scale;
  const DevLayer& lo = st.off.layers[static_cast<size_t>(layer)];
  const LoRASlot& sq = layout.lora(layer, 0);
  const LoRASlot& sk = layout.lora(layer, 1);
  const LoRASlot& sv = layout.lora(layer, 2);
  const LoRASlot& so = layout.lora(layer, 3);
  const float* lp = st.lora_params;
  const bool fuse_bias = st.lowp_dtype != 0;
  const void* x_lp = nullptr;
  if (fuse_bias) {
    int crc = ct_cast_f32_to_lp(a.lp_scratch, x_in, M * H, st.lowp_dtype);
    if (crc != 0) return crc;
    x_lp = a.lp_scratch;
  }
  const float* qb = fuse_bias ? nullptr : st.base_f(lo.qb);
  const float* kb = fuse_bias ? nullptr : st.base_f(lo.kb);
  const float* vb = fuse_bias ? nullptr : st.base_f(lo.vb);
  const float* ob = fuse_bias ? nullptr : st.base_f(lo.ob);
  int rc = 0;
  if (fuse_bias) {
    const size_t layer_qkv_bytes =
        3u * static_cast<size_t>(H) * static_cast<size_t>(H) * st.lp_elem;
    const void* qkv_w = static_cast<const char*>(st.qkv_w) +
                        static_cast<size_t>(layer) * layer_qkv_bytes;
    rc = qkv_base_fwd_from_lp(st, x_lp, qkv_w, M, H, a.qkv);
    if (rc != 0) return rc;
    rc = lora_add_fwd(st, x_in, lp + sq.a_offset, lp + sq.b_offset, M, H, H, r,
                      scale, a.tq, a.qkv, 3 * H);
    if (rc != 0) return rc;
    rc = lora_add_fwd(st, x_in, lp + sk.a_offset, lp + sk.b_offset, M, H, H, r,
                      scale, a.tk, a.qkv + H, 3 * H);
    if (rc != 0) return rc;
    rc = lora_add_fwd(st, x_in, lp + sv.a_offset, lp + sv.b_offset, M, H, H, r,
                      scale, a.tv, a.qkv + 2 * H, 3 * H);
    if (rc != 0) return rc;
    rc = attention_forward_lp(st, c, a, mask_dev, B, S, aw,
                              st.base_f(lo.qb), st.base_f(lo.kb),
                              st.base_f(lo.vb), a.qkv);
    if (rc != 0) return rc;
  } else {
    rc = lora_fwd(st, x_in, st.base_raw(lo.qw), qb, a.lp_scratch,
                  lp + sq.a_offset, lp + sq.b_offset, M, H, H, r, scale,
                  a.tq, a.q, x_lp);
    if (rc != 0) return rc;
    rc = lora_fwd(st, x_in, st.base_raw(lo.kw), kb, a.lp_scratch,
                  lp + sk.a_offset, lp + sk.b_offset, M, H, H, r, scale, a.tk,
                  a.k, x_lp);
    if (rc != 0) return rc;
    rc = lora_fwd(st, x_in, st.base_raw(lo.vw), vb, a.lp_scratch,
                  lp + sv.a_offset, lp + sv.b_offset, M, H, H, r, scale, a.tv,
                  a.v, x_lp);
    if (rc != 0) return rc;
    rc = attention_forward_lp(st, c, a, mask_dev, B, S, aw);
    if (rc != 0) return rc;
  }
  rc = lora_fwd(st, a.attn, st.base_raw(lo.ow), ob, a.lp_scratch,
                lp + so.a_offset, lp + so.b_offset, M, H, H, r, scale, a.to,
                a.proj);
  if (rc != 0) return rc;
  if (fuse_bias) {
    rc = ct_add2_bias(a.x1, x_in, a.proj, st.base_f(lo.ob), M, H);
  } else {
    rc = ct_add2(a.x1, x_in, a.proj, M * H);
  }
  if (rc != 0) return rc;
  rc = xlmr::detail::k_layernorm(
      xlmr::detail::kDtypeF32, a.x1, st.base_f(lo.alng), st.base_f(lo.alnb),
      static_cast<int>(M), static_cast<int>(H),
      static_cast<float>(c.layer_norm_eps), a.ln1);
  if (rc != 0) return rc;
  rc = base_gemm_fwd(st, a.ln1, st.base_raw(lo.f1w),
                     fuse_bias ? nullptr : st.base_f(lo.f1b), a.lp_scratch, M,
                     H, I, a.ffn_pre);
  if (rc != 0) return rc;
  if (fuse_bias) {
    rc = ct_bias_gelu_to_lp(a.ffn_pre, st.base_f(lo.f1b), a.lp_scratch, M, I,
                            st.lowp_dtype);
    if (rc != 0) return rc;
    rc = base_gemm_fwd_from_lp(st, a.lp_scratch, st.base_raw(lo.f2w), nullptr,
                               M, I, H, a.proj);
    if (rc != 0) return rc;
  } else {
    rc = ct_copy(a.ffn_act, a.ffn_pre, M * I);
    if (rc != 0) return rc;
    rc = xlmr::detail::k_gelu(a.ffn_act, M * I);
    if (rc != 0) return rc;
    rc = base_gemm_fwd(st, a.ffn_act, st.base_raw(lo.f2w), st.base_f(lo.f2b),
                       a.lp_scratch, M, I, H, a.proj);
    if (rc != 0) return rc;
  }
  if (fuse_bias) {
    rc = ct_add2_bias(a.x2, a.ln1, a.proj, st.base_f(lo.f2b), M, H);
  } else {
    rc = ct_add2(a.x2, a.ln1, a.proj, M * H);
  }
  if (rc != 0) return rc;
  return xlmr::detail::k_layernorm(
      xlmr::detail::kDtypeF32, a.x2, st.base_f(lo.olng), st.base_f(lo.olnb),
      static_cast<int>(M), static_cast<int>(H),
      static_cast<float>(c.layer_norm_eps), out);
}

int layer_backward_gpu(CudaTrainState& st, const ParamLayout& layout,
                       int64_t layer, const float* x_in, const Acts& a,
                       const AttnWs& aw, const float* dout, float* dx2,
                       float* dffn_act, float* dffn_pre, float* dx1,
                       float* dattn, float* dq, float* dk, float* dv,
                       float* dt, int64_t B, int64_t S) {
  const xlmr::Config& c = st.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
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
                        I, true, dx2);
  if (rc != 0) return rc;
  rc = ct_layernorm_bwd(dx2, a.x1, st.base_f(lo.alng), static_cast<int>(M),
                        static_cast<int>(H),
                        static_cast<float>(c.layer_norm_eps), dx1);
  if (rc != 0) return rc;

  const LoRASlot& so = layout.lora(layer, 3);
  rc = lora_bwd(st, dx1, a.attn, a.to, st.base_raw(lo.ow), a.lp_scratch,
                st.lora_params + so.a_offset,
                st.lora_params + so.b_offset, st.lora_grads, so.a_offset,
                so.b_offset, M, H, H, r, scale, false, dattn, dt);
  if (rc != 0) return rc;

  const bool fuse_bias = st.lowp_dtype != 0;
  if (fuse_bias) {
    rc = attention_backward_lp(st, c, a, aw, dattn, dq, dk, dv, B, S,
                               a.dqkv_lp, static_cast<int>(3 * H));
    if (rc != 0) return rc;
    const size_t layer_qkv_bytes =
        3u * static_cast<size_t>(H) * static_cast<size_t>(H) * st.lp_elem;
    const void* qkv_w = static_cast<const char*>(st.qkv_w) +
                        static_cast<size_t>(layer) * layer_qkv_bytes;
    rc = qkv_base_bwd_dx_from_lp(st, a.dqkv_lp, qkv_w, M, H, dx1);
    if (rc != 0) return rc;
  } else {
    rc = attention_backward_lp(st, c, a, aw, dattn, dq, dk, dv, B, S);
    if (rc != 0) return rc;
  }

  const LoRASlot& sq = layout.lora(layer, 0);
  rc = lora_bwd(st, dq, x_in, a.tq, st.base_raw(lo.qw), a.lp_scratch,
                st.lora_params + sq.a_offset,
                st.lora_params + sq.b_offset, st.lora_grads, sq.a_offset,
                sq.b_offset, M, H, H, r, scale, true, dx1, dt, fuse_bias);
  if (rc != 0) return rc;
  const LoRASlot& sk = layout.lora(layer, 1);
  rc = lora_bwd(st, dk, x_in, a.tk, st.base_raw(lo.kw), a.lp_scratch,
                st.lora_params + sk.a_offset,
                st.lora_params + sk.b_offset, st.lora_grads, sk.a_offset,
                sk.b_offset, M, H, H, r, scale, true, dx1, dt, fuse_bias);
  if (rc != 0) return rc;
  const LoRASlot& sv = layout.lora(layer, 2);
  rc = lora_bwd(st, dv, x_in, a.tv, st.base_raw(lo.vw), a.lp_scratch,
                st.lora_params + sv.a_offset,
                st.lora_params + sv.b_offset, st.lora_grads, sv.a_offset,
                sv.b_offset, M, H, H, r, scale, true, dx1, dt, fuse_bias);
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
  const AttnWs aw = make_attn_ws(ws, wl);
  if (store_ckpts) {
    float* ckpt_base = reinterpret_cast<float*>(wb + wl.off_ckpts);
    const size_t layer_elems =
        static_cast<size_t>(M) * static_cast<size_t>(H);
    rc = ct_copy(ckpt_base, xb, M * H);
    if (rc != 0) return rc;
    float* cur = xb;
    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
      const int64_t next = l + 1;
      float* out = next < c.num_hidden_layers
                       ? ckpt_base + static_cast<size_t>(next) * layer_elems
                       : xa;
      Acts la = a;
      AttnWs law = aw;
      if (wl.store_saved) apply_saved_views(ws, wl, l, la, law);
      rc = layer_forward_gpu(st, layout, l, cur, mask, B, S, la, law, out);
      if (rc != 0) return rc;
      cur = out;
    }
    return xlmr::detail::k_pool(cur, static_cast<int>(B),
                                static_cast<int>(S), static_cast<int>(H),
                                pooled);
  }
  float* cur = xb;
  float* nxt = xa;
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    Acts la = a;
    AttnWs law = aw;
    if (wl.store_saved) apply_saved_views(ws, wl, l, la, law);
    rc = layer_forward_gpu(st, layout, l, cur, mask, B, S, la, law, nxt);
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
      WsLayout saved_probe;
      const size_t saved_stride = fill_saved_layout(
          saved_probe, st.cfg, layout, b.B, b.S, st.lp_elem);
      const size_t saved_need =
          saved_stride * static_cast<size_t>(st.cfg.num_hidden_layers);
      constexpr size_t kMaxSavedActivationBytes =
          size_t(1536) * 1024 * 1024;
      const bool store_saved = saved_need <= kMaxSavedActivationBytes;
      const WsLayout wl = make_ws_layout(st.cfg, layout, b.B, b.S, st.lp_elem,
                                         store_saved);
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
      // Scatter the CLS gradient on the device instead of uploading a
      // zero-filled [B,S,H] host buffer.
      float* dpooled_dev = reinterpret_cast<float*>(wb + wl.off_dpooled);
      ce = cudaMemcpy(dpooled_dev, dpooled.data(),
                      dpooled.size() * sizeof(float),
                      cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        return std::unexpected(
            std::string("classify train cuda: dpooled copy: ") +
            cudaGetErrorString(ce));
      }
      float* dout_dev = reinterpret_cast<float*>(wb + wl.off_dout);
      rc = ct_scatter_cls_grad(dout_dev, dpooled_dev, static_cast<int>(b.B),
                               static_cast<int>(b.S),
                               static_cast<int>(layout.hidden));
      if (rc != 0) {
        return std::unexpected("classify train cuda: scatter cls grad (" +
                               std::to_string(rc) + ")");
      }
      const Acts a = make_acts(st.ws, wl);
      const AttnWs aw = make_attn_ws(st.ws, wl);
      float* ckpt_base = reinterpret_cast<float*>(wb + wl.off_ckpts);
      float* dx2 = reinterpret_cast<float*>(wb + wl.off_dx2);
      float* dffn_act = reinterpret_cast<float*>(wb + wl.off_dffn_act);
      float* dffn_pre = reinterpret_cast<float*>(wb + wl.off_dffn_pre);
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
        Acts la = a;
        AttnWs law = aw;
        if (wl.store_saved) {
          apply_saved_views(st.ws, wl, l, la, law);
        } else {
          rc = layer_forward_gpu(st, layout, l, x_in, mask, b.B, b.S, la, law,
                                 dx2);
          if (rc != 0) {
            return std::unexpected("classify train cuda: recompute failed (" +
                                   std::to_string(rc) + ")");
          }
        }
        rc = layer_backward_gpu(st, layout, l, x_in, la, law, dcur, dx2,
                                dffn_act, dffn_pre, dx1, dattn, dq, dk, dv,
                                dt, b.B, b.S);
        if (rc != 0) {
          return std::unexpected("classify train cuda: backward failed (" +
                                 std::to_string(rc) + ")");
        }
        std::swap(dcur, dx1);
      }
      rc = ct_add_scaled(st.lora_accum_grads, st.lora_grads, 1.0f,
                         layout.lora_total);
      if (rc != 0) {
        return std::unexpected("classify train cuda: accumulate lora grads (" +
                               std::to_string(rc) + ")");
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
        double sumsq = 0.0;
        for (const ParamSlice& sl : layout.slices) {
          if (sl.kind < 2) continue;
          for (int64_t i = 0; i < sl.count; ++i) {
            float& g = grads[static_cast<size_t>(sl.offset + i)];
            g = static_cast<float>(static_cast<double>(g) * inv);
            const double gd = static_cast<double>(g);
            sumsq += gd * gd;
          }
        }
        rc = ct_lora_sumsq(st.lora_accum_grads, layout.lora_total, inv,
                           st.reduce_partial, st.reduce_out,
                           kLoraReduceBlocks);
        if (rc != 0) {
          return std::unexpected("classify train cuda: lora grad norm (" +
                                 std::to_string(rc) + ")");
        }
        double lora_ss = 0.0;
        ce = cudaMemcpy(&lora_ss, st.reduce_out, sizeof(double),
                        cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
          return std::unexpected(
              std::string("classify train cuda: grad norm copy: ") +
              cudaGetErrorString(ce));
        }
        sumsq += lora_ss;
        const double grad_norm = std::sqrt(sumsq);
        double clip_scale = 1.0;
        if (grad_clip > 0.0 && grad_norm > grad_clip) {
          clip_scale = grad_clip / (grad_norm + 1e-12);
        }
        if (clip_scale != 1.0) {
          for (const ParamSlice& sl : layout.slices) {
            if (sl.kind < 2) continue;
            for (int64_t i = 0; i < sl.count; ++i) {
              float& g = grads[static_cast<size_t>(sl.offset + i)];
              g = static_cast<float>(static_cast<double>(g) * clip_scale);
            }
          }
        }
        constexpr double b1 = 0.9;
        constexpr double b2 = 0.999;
        constexpr double eps = 1e-8;
        for (size_t si = 0; si < layout.slices.size(); ++si) {
          const ParamSlice& sl = layout.slices[si];
          if (sl.kind < 2) continue;
          bool nonzero = false;
          for (int64_t i = 0; i < sl.count; ++i) {
            if (grads[static_cast<size_t>(sl.offset + i)] != 0.0f) {
              nonzero = true;
              break;
            }
          }
          if (!nonzero) continue;
          adam.step[si] += 1;
          const double t = static_cast<double>(adam.step[si]);
          const double bc1 = 1.0 - std::pow(b1, t);
          const double bc2 = 1.0 - std::pow(b2, t);
          for (int64_t i = 0; i < sl.count; ++i) {
            const size_t idx = static_cast<size_t>(sl.offset + i);
            const double gd = static_cast<double>(grads[idx]);
            double m =
                b1 * static_cast<double>(adam.m[idx]) + (1.0 - b1) * gd;
            double v =
                b2 * static_cast<double>(adam.v[idx]) + (1.0 - b2) * gd * gd;
            adam.m[idx] = static_cast<float>(m);
            adam.v[idx] = static_cast<float>(v);
            const double mhat = m / bc1;
            const double vhat = v / bc2;
            const double p = static_cast<double>(result.params[idx]);
            const double upd = mhat / (std::sqrt(vhat) + eps);
            result.params[idx] =
                static_cast<float>(p - lr * (upd + weight_decay * p));
          }
          if (sl.kind == 2 && sl.index >= 0 &&
              static_cast<size_t>(sl.index) <
                  result.head_update_steps.size()) {
            result.head_update_steps[static_cast<size_t>(sl.index)] += 1;
          }
        }
        rc = ct_adamw_lora(st.lora_params, st.lora_accum_grads,
                           st.lora_adam_m, st.lora_adam_v, st.lora_steps,
                           st.lora_slice_elems, st.lora_n_slices, inv,
                           clip_scale, lr, weight_decay);
        if (rc != 0) {
          return std::unexpected("classify train cuda: lora adamw (" +
                                 std::to_string(rc) + ")");
        }
        rc = ct_zero(st.lora_accum_grads, layout.lora_total);
        if (rc != 0) {
          return std::unexpected("classify train cuda: zero lora accum (" +
                                 std::to_string(rc) + ")");
        }
        std::fill(grads.begin(), grads.end(), 0.0f);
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
  {
    const cudaError_t ce =
        cudaMemcpy(result.params.data(), st.lora_params,
                   static_cast<size_t>(layout.lora_total) * sizeof(float),
                   cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) {
      return std::unexpected(
          std::string("classify train cuda: lora params download: ") +
          cudaGetErrorString(ce));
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

bool cuda_attention_parity_check(std::string* err) {
  constexpr int B = 2;
  constexpr int S = 37;
  constexpr int heads = 3;
  constexpr int Dh = 8;
  constexpr int H = heads * Dh;
  const size_t n_bh = static_cast<size_t>(B) * S * H;
  const size_t n_scores = static_cast<size_t>(B) * heads * S * S;
  CudaTrainState st;
  xlmr::Config c;
  c.hidden_size = H;
  c.num_attention_heads = heads;
  c.num_hidden_layers = 1;
  c.intermediate_size = 0;
  const cublasStatus_t cs = cublasCreate(&st.handle);
  if (cs != CUBLAS_STATUS_SUCCESS) {
    if (err) *err = "parity: cublasCreate failed";
    return false;
  }
  std::string lerr;
  if (detect_lowp_dtype(st, &lerr) != 0) {
    if (err) *err = lerr;
    return false;
  }
  struct FreeList {
    std::vector<void*> p;
    ~FreeList() {
      for (void* q : p) {
        if (q) cudaFree(q);
      }
    }
  } fl;
  auto alloc = [&](size_t bytes, const char* what) -> void* {
    void* p = nullptr;
    const cudaError_t ce = cudaMalloc(&p, bytes ? bytes : 1);
    if (ce != cudaSuccess) {
      if (err) {
        *err = std::string("parity: cudaMalloc ") + what + ": " +
               cudaGetErrorString(ce);
      }
      return nullptr;
    }
    fl.p.push_back(p);
    return p;
  };
  auto alloc_f = [&](size_t n, const char* what) -> float* {
    return static_cast<float*>(alloc(n * sizeof(float), what));
  };
  auto alloc_lp = [&](size_t n, const char* what) -> void* {
    return alloc(n * st.lp_elem, what);
  };
  float* q_d = alloc_f(n_bh, "q");
  float* k_d = alloc_f(n_bh, "k");
  float* v_d = alloc_f(n_bh, "v");
  float* dattn_d = alloc_f(n_bh, "dattn");
  float* attn_d = alloc_f(n_bh, "attn");
  float* dq_d = alloc_f(n_bh, "dq");
  float* dk_d = alloc_f(n_bh, "dk");
  float* dv_d = alloc_f(n_bh, "dv");
  float* scores_d = alloc_f(n_scores, "scores");
  float* dp_d = alloc_f(n_scores, "dp");
  float* bhsd_d = alloc_f(n_bh, "bhsd");
  uint8_t* mask_d = static_cast<uint8_t*>(alloc(B * S, "mask"));
  void* q_lp = alloc_lp(n_bh, "q_lp");
  void* k_lp = alloc_lp(n_bh, "k_lp");
  void* v_lp = alloc_lp(n_bh, "v_lp");
  void* do_lp = alloc_lp(n_bh, "do_lp");
  void* probs_lp = alloc_lp(n_scores, "probs_lp");
  void* ds_lp = alloc_lp(n_scores, "ds_lp");
  if (!q_d || !k_d || !v_d || !dattn_d || !attn_d || !dq_d || !dk_d ||
      !dv_d || !scores_d || !dp_d || !bhsd_d || !mask_d || !q_lp || !k_lp ||
      !v_lp || !do_lp || !probs_lp || !ds_lp) {
    return false;
  }
  std::vector<float> q_h(n_bh), k_h(n_bh), v_h(n_bh), dattn_h(n_bh);
  auto fill_vec = [&](std::vector<float>& out, uint64_t seed) {
    uint64_t s = seed;
    auto next = [&]() {
      s += 0x9e3779b97f4a7c15ULL;
      uint64_t z = s;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
    };
    for (size_t i = 0; i < out.size(); ++i) {
      const double u =
          static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
      out[i] = static_cast<float>(u * 2.0 - 1.0);
    }
  };
  fill_vec(q_h, 0x1111ULL);
  fill_vec(k_h, 0x2222ULL);
  fill_vec(v_h, 0x3333ULL);
  fill_vec(dattn_h, 0x4444ULL);
  std::vector<uint8_t> mask_h(static_cast<size_t>(B) * S, 1);
  for (int j = 23; j < S; ++j) mask_h[static_cast<size_t>(S) + j] = 0;
  auto up = [](void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
  };
  if (!up(q_d, q_h.data(), n_bh * 4) || !up(k_d, k_h.data(), n_bh * 4) ||
      !up(v_d, v_h.data(), n_bh * 4) ||
      !up(dattn_d, dattn_h.data(), n_bh * 4) ||
      !up(mask_d, mask_h.data(), mask_h.size())) {
    if (err) *err = "parity: upload failed";
    return false;
  }
  Acts a{};
  a.q = q_d;
  a.k = k_d;
  a.v = v_d;
  a.attn = attn_d;
  AttnWs aw{};
  aw.q_lp = q_lp;
  aw.k_lp = k_lp;
  aw.v_lp = v_lp;
  aw.do_lp = do_lp;
  aw.probs_lp = probs_lp;
  aw.ds_lp = ds_lp;
  aw.scores = scores_d;
  aw.dp = dp_d;
  aw.bhsd = bhsd_d;
  int rc = attention_forward_lp(st, c, a, mask_d, B, S, aw);
  if (rc != 0) {
    if (err) *err = "parity: forward rc=" + std::to_string(rc);
    return false;
  }
  rc = attention_backward_lp(st, c, a, aw, dattn_d, dq_d, dk_d, dv_d, B, S);
  if (rc != 0) {
    if (err) *err = "parity: backward rc=" + std::to_string(rc);
    return false;
  }
  std::vector<float> out_h(n_bh), dq_h(n_bh), dk_h(n_bh), dv_h(n_bh);
  auto down = [](void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  };
  if (!down(out_h.data(), attn_d, n_bh * 4) ||
      !down(dq_h.data(), dq_d, n_bh * 4) ||
      !down(dk_h.data(), dk_d, n_bh * 4) ||
      !down(dv_h.data(), dv_d, n_bh * 4)) {
    if (err) *err = "parity: download failed";
    return false;
  }
  std::vector<double> ref_out(n_bh, 0.0), ref_dq(n_bh, 0.0),
      ref_dk(n_bh, 0.0), ref_dv(n_bh, 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(Dh));
  auto idx = [](int b, int s, int h, int d) -> size_t {
    return (static_cast<size_t>(b) * S + s) * H +
           static_cast<size_t>(h) * Dh + d;
  };
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < heads; ++h) {
      std::vector<double> P(static_cast<size_t>(S) * S, 0.0);
      std::vector<double> dP(static_cast<size_t>(S) * S, 0.0);
      std::vector<double> dS(static_cast<size_t>(S) * S, 0.0);
      for (int i = 0; i < S; ++i) {
        double mx = -INFINITY;
        for (int j = 0; j < S; ++j) {
          if (!mask_h[static_cast<size_t>(b) * S + j]) continue;
          double dot = 0.0;
          for (int d = 0; d < Dh; ++d) {
            dot += static_cast<double>(q_h[idx(b, i, h, d)]) *
                   static_cast<double>(k_h[idx(b, j, h, d)]);
          }
          const double sc = dot * scale;
          P[static_cast<size_t>(i) * S + j] = sc;
          if (sc > mx) mx = sc;
        }
        double sum = 0.0;
        for (int j = 0; j < S; ++j) {
          if (!mask_h[static_cast<size_t>(b) * S + j]) continue;
          const double e = std::exp(P[static_cast<size_t>(i) * S + j] - mx);
          P[static_cast<size_t>(i) * S + j] = e;
          sum += e;
        }
        for (int j = 0; j < S; ++j) {
          if (!mask_h[static_cast<size_t>(b) * S + j]) {
            P[static_cast<size_t>(i) * S + j] = 0.0;
          } else {
            P[static_cast<size_t>(i) * S + j] /= sum;
          }
        }
      }
      for (int i = 0; i < S; ++i) {
        for (int d = 0; d < Dh; ++d) {
          double acc = 0.0;
          for (int j = 0; j < S; ++j) {
            acc += P[static_cast<size_t>(i) * S + j] *
                   static_cast<double>(v_h[idx(b, j, h, d)]);
          }
          ref_out[idx(b, i, h, d)] = acc;
        }
      }
      for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
          double acc = 0.0;
          for (int d = 0; d < Dh; ++d) {
            acc += static_cast<double>(dattn_h[idx(b, i, h, d)]) *
                   static_cast<double>(v_h[idx(b, j, h, d)]);
          }
          dP[static_cast<size_t>(i) * S + j] = acc;
        }
      }
      for (int i = 0; i < S; ++i) {
        double rows = 0.0;
        for (int j = 0; j < S; ++j) {
          rows += P[static_cast<size_t>(i) * S + j] *
                  dP[static_cast<size_t>(i) * S + j];
        }
        for (int j = 0; j < S; ++j) {
          const double p = P[static_cast<size_t>(i) * S + j];
          dS[static_cast<size_t>(i) * S + j] =
              p * (dP[static_cast<size_t>(i) * S + j] - rows) * scale;
        }
      }
      for (int i = 0; i < S; ++i) {
        for (int d = 0; d < Dh; ++d) {
          double aq = 0.0;
          for (int j = 0; j < S; ++j) {
            aq += dS[static_cast<size_t>(i) * S + j] *
                  static_cast<double>(k_h[idx(b, j, h, d)]);
          }
          ref_dq[idx(b, i, h, d)] = aq;
        }
      }
      for (int j = 0; j < S; ++j) {
        for (int d = 0; d < Dh; ++d) {
          double ak = 0.0;
          double av = 0.0;
          for (int i = 0; i < S; ++i) {
            ak += dS[static_cast<size_t>(i) * S + j] *
                  static_cast<double>(q_h[idx(b, i, h, d)]);
            av += P[static_cast<size_t>(i) * S + j] *
                  static_cast<double>(dattn_h[idx(b, i, h, d)]);
          }
          ref_dk[idx(b, j, h, d)] = ak;
          ref_dv[idx(b, j, h, d)] = av;
        }
      }
    }
  }
  auto cosine = [](const std::vector<float>& got,
                   const std::vector<double>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      dot += static_cast<double>(got[i]) * ref[i];
      ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
      nr += ref[i] * ref[i];
    }
    if (ng <= 0.0 || nr <= 0.0) return 0.0;
    return dot / std::sqrt(ng * nr);
  };
  const double co = cosine(out_h, ref_out);
  const double cdq = cosine(dq_h, ref_dq);
  const double cdk = cosine(dk_h, ref_dk);
  const double cdv = cosine(dv_h, ref_dv);
  constexpr double kMinCos = 0.999;
  if (!(co >= kMinCos) || !(cdq >= kMinCos) || !(cdk >= kMinCos) ||
      !(cdv >= kMinCos)) {
    if (err) {
      *err = "parity cosine low: out=" + std::to_string(co) +
             " dq=" + std::to_string(cdq) + " dk=" + std::to_string(cdk) +
             " dv=" + std::to_string(cdv);
    }
    return false;
  }
  return cudaGetLastError() == cudaSuccess;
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

bool cuda_attention_parity_check(std::string* err) {
  if (err) *err = "classify train cuda: SonicBoom was built without CUDA";
  return false;
}

}  // namespace sonicboom::classify::detail

#endif  // SONICBOOM_USE_CUDA
