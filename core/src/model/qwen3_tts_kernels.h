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

#pragma once

// CUDA entry points for the Qwen3-TTS talker, code predictor and 12 Hz
// speech-tokenizer decoder (devices kernels in qwen3_tts_kernels.cu; host
// orchestration in qwen3_tts_cuda.cpp). All work runs on the default stream;
// token-major [rows][dim] layouts throughout; device pointers are typed.

#include <cstddef>
#include <cstdint>

namespace sonicboom::qwen3tts::cuda {

bool device_available();
const char* last_error();
size_t device_total_bytes();
size_t device_used_bytes();

void* device_alloc(size_t bytes);
void device_free(void* p);
bool upload(void* dev, const void* host, size_t bytes);
bool download(void* host, const void* dev, size_t bytes);
bool zero_dev(void* dev, size_t bytes);
bool copy_dev(void* dst, const void* src, size_t bytes);
bool sync();

// Host-side f32 <-> bfloat16 conversion (RNE), no device work.
void host_f32_to_bf16(const float* src, uint16_t* dst, size_t n);
void host_bf16_to_f32(const uint16_t* src, float* dst, size_t n);

// ---------------------------------------------------------------- BF16 LM ops

// C[M,N] = A[M,K] * W[N,K]^T (+ bias[N]); BF16 in/out, FP32 accumulate.
// When out_f32 is true, C receives FP32 accumulator values (plus bias when
// non-null) and is not rounded to BF16.
bool gemm_bf16(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
               void* C, int M, int K, int N, bool out_f32 = false);

bool rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                  int rows, int dim, float eps);
bool add_bf16_inplace(uint16_t* a, const uint16_t* b, size_t n);
bool add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n);
bool silu_bf16(const uint16_t* x, uint16_t* out, size_t n);
bool swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                 size_t n);
bool embedding_gather_bf16(const uint16_t* table, const int32_t* ids_dev,
                           uint16_t* out, int n, int dim);
bool rope_bf16_inplace(uint16_t* x, int tokens, int heads, int head_dim,
                       int pos_start, float theta);
bool kv_store_bf16(uint16_t* k_cache, uint16_t* v_cache, const uint16_t* k,
                   const uint16_t* v, int tokens, int kv_heads, int head_dim,
                   int past, int cap);
bool attention_bf16(const uint16_t* q, const uint16_t* k_cache,
                    const uint16_t* v_cache, uint16_t* out, int tokens,
                    int q_heads, int kv_heads, int head_dim, int past,
                    float scale);

// One call: tree sum of 16 BF16 embedding rows (codes[0] from tables[0],
// codes[1..15] from tables[1..15]), rounded to BF16, then a BF16 add of the
// optional trailing row (`trail` may be null).
struct CodecTables {
  const uint16_t* t[16];
};
bool codec_sum_bf16(CodecTables tables, const int32_t* codes,
                    const uint16_t* trail, uint16_t* out, int dim);

// ------------------------------------------------------------- F32 decoder ops

bool gemm_f32(const float* A, const float* W, const float* bias, float* C,
              int M, int K, int N);
// Row-major GEMM with output row stride ldc (no bias).
bool gemm_f32_ldc(const float* A, const float* W, float* C, int M, int K,
                  int N, int ldc);
bool rmsnorm_f32(const float* x, const float* w, float* out, int rows,
                 int dim, float eps);
bool layernorm_f32(const float* x, const float* w, const float* b, float* out,
                   int rows, int dim, float eps);
bool rope_f32_inplace(float* x, int tokens, int heads, int head_dim,
                      int pos_start, float theta);
bool attention_f32(const float* q, const float* k, const float* v, float* out,
                   int tokens, int heads, int head_dim, float scale, int window);
bool swiglu_f32(const float* gate, const float* up, float* out, size_t n);
bool gelu_f32(const float* x, float* out, size_t n);
bool snake_f32(const float* x, const float* alpha_exp, const float* beta_exp,
               float* out, int64_t T, int64_t C);
bool add_f32(const float* a, const float* b, float* out, size_t n);
bool add_f32_inplace(float* a, const float* b, size_t n);
// out[t,c] = residual[t,c] + scale[c] * x[t,c]
bool scale_add_f32(const float* residual, const float* x, const float* scale,
                   float* out, int64_t T, int64_t C);
bool add_bias_f32_rows(float* C, const float* bias, int64_t rows, int64_t N,
                       int64_t ldc);
bool clamp_f32(float* x, size_t n, float lo, float hi);

// Causal conv im2col: col[m, kk*Cin + ic] = x[t0+m + kk - (K-1)*dil, ic].
bool conv_im2col_f32(const float* x, float* col, int64_t t0, int64_t band,
                     int64_t T, int64_t Cin, int64_t K, int64_t dil);
// Depthwise causal conv (kernel K, dilation 1): w is [C][K] (Conv1d [C,1,K]).
bool conv_depthwise_f32(const float* x, const float* w, const float* bias,
                        float* out, int64_t T, int64_t C, int64_t K);
// Transposed-conv phase input band: a[q, m*Cin+ic] = x[q0+q-m, ic] (0 if <0).
bool transconv_prepare_f32(const float* x, float* a, int64_t q0, int64_t band,
                           int64_t T, int64_t Cin, int64_t M);
// Quantizer split sum: codes [16][T]; sum_first from codebook 0, sum_rest
// from codebooks 1..15 summed in order; output [T][256].
bool quantizer_sum_f32(const float* codebooks, const int32_t* codes_dev,
                       float* sum_first, float* sum_rest, int T);

}  // namespace sonicboom::qwen3tts::cuda
