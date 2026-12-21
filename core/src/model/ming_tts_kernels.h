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

// CUDA entry points for Ming-3.0-TTS (Qwen2-0.5B LLM, DiT flow head,
// aggregator and 44.1 kHz audio decoder with cuFFT ISTFT). Device kernels in
// ming_tts_kernels.cu; host orchestration in ming_tts_cuda.cpp. All work runs
// on the default stream; token-major [rows][dim] layouts throughout.

#include <cstddef>
#include <cstdint>

namespace sonicboom::mingtts::cuda {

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

// ---------------------------------------------------------------- BF16 ops

// C[M,N] = A[M,K] * W[N,K]^T (+ bias[N]); BF16 in/out, FP32 accumulate,
// single BF16 output round (bias added in FP32 before the round).
bool gemm_bf16(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
               uint16_t* C, int M, int K, int N);

// Qwen2 transformer RMSNorm: v = x*rsqrt(mean(x^2)+eps); h=bf(v);
// out = bf(h*w) (double BF16 round, matching transformers Qwen2RMSNorm).
bool rmsnorm_bf16_qwen2(const uint16_t* x, const uint16_t* w, uint16_t* out,
                        int rows, int dim, float eps);
// Single-round BF16 RMSNorm (F.rms_norm result cast once to BF16):
// out = bf(x*rsqrt(mean(x^2)+eps)*w) in FP32 with one final BF16 round.
bool rmsnorm_bf16_single(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps);
// F32 input, BF16 weight, single BF16 output round (decoder Qwen2).
bool rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps);
// F32 input, BF16 weight, F32 output (decoder final norm).
bool rmsnorm_f32_to_f32(const float* x, const uint16_t* w, float* out,
                        int rows, int dim, float eps);

bool add_bf16_inplace(uint16_t* a, const uint16_t* b, size_t n);
bool add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n);
bool silu_bf16(const uint16_t* x, uint16_t* out, size_t n);
bool swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                 size_t n);
bool gelu_tanh_bf16(const uint16_t* x, uint16_t* out, size_t n);
bool embedding_gather_bf16(const uint16_t* table, const int32_t* ids_dev,
                           uint16_t* out, int n, int dim);
bool cast_bf16_to_f32(const uint16_t* x, float* out, size_t n);
bool cast_f32_to_bf16(const float* x, uint16_t* out, size_t n);

// add_f32_bf16_inplace: a[i] += bf_f(b[i]) (residual F32 + BF16)
bool add_f32_bf16_inplace(float* a, const uint16_t* b, size_t n);

// --------------------------------------------------------------- attention

// LLM Qwen2 RoPE: half-split, BF16-rounded cos/sin and BF16-rounded products
// and sums (matches transformers apply_rotary_pos_emb on BF16 q/k).
bool rope_llm_bf16_inplace(uint16_t* x, int tokens, int heads, int head_dim,
                           int pos_start, float theta);

// Decoder RoPE: F32 cos/sin applied to BF16 q/k values with one BF16 round of
// the result (Qwen2 decoder with F32 hidden_states positions).
bool rope_decoder_f32_to_bf16(uint16_t* x, int tokens, int heads, int head_dim,
                              int pos_start, float theta);

// DiT/aggregator x_transformers interleaved-pair RoPE. The reference runtime
// holds inv_freq in BF16 and applies every product/sum in BF16 (cos/sin BF16),
// so this kernel mirrors the same BF16 rounding chain.
bool rope_dit_bf16_inplace(uint16_t* x, const uint16_t* inv_freq, int batch,
                           int tokens, int heads, int head_dim, int pos_start);

bool kv_store_bf16(uint16_t* k_cache, uint16_t* v_cache, const uint16_t* k,
                   const uint16_t* v, int tokens, int kv_heads, int head_dim,
                   int past, int cap);

// Causal GQA attention with KV cache; F32 internal scores/softmax/accum,
// BF16 output. q/out layout [tokens, q_heads, head_dim].
bool attention_llm_bf16(const uint16_t* q, const uint16_t* k_cache,
                        const uint16_t* v_cache, uint16_t* out, int tokens,
                        int q_heads, int kv_heads, int head_dim, int past,
                        float scale);

// Causal sliding-window GQA attention over full sequence [tokens, heads, dim].
// Keys j in [max(0, q-window+1), q] are attended (window=64 -> q-63..q).
bool attention_decoder_sliding_bf16(const uint16_t* q, const uint16_t* k,
                                    const uint16_t* v, uint16_t* out,
                                    int tokens, int q_heads, int kv_heads,
                                    int head_dim, float scale, int window);

// Non-causal self-attention over [batch, tokens, heads, dim]; F32 internal.
bool attention_dit_bf16(const uint16_t* q, const uint16_t* k,
                        const uint16_t* v, uint16_t* out, int batch,
                        int tokens, int heads, int head_dim, float scale);

// DiT CFG combine and BF16 Euler step on [2,1,64] DiT output:
// pred=out[0], null=out[1]; fn = pred + (pred - null) * cfg (all BF16 ops);
// y = y + fn * dt (BF16).
bool cfg_euler_update_bf16(const uint16_t* pred_null, uint16_t* y, int dim,
                           float dt, float cfg_scale);

// ----------------------------------------------------------------- decoder

// 4x linear upsample matching F.interpolate(scale_factor=4, mode='linear',
// align_corners=False) on BF16 input promoted to F32, output F32.
// x: [in_tokens, channels] BF16; out: [in_tokens*4, channels] F32.
bool upsample4_linear_f32(const uint16_t* x, float* out, int in_tokens,
                          int channels);

// ISTFT head: head_out [frames, 3530] BF16 -> waveform [frames*882] F32.
// Applies exp/clip(100)/cos/sin(BF16 rounded), complex spectrum, cuFFT C2R
// (nfft=3528, hop=882, pad=1323), window fold and envelope normalization.
bool head_istft_f32(const uint16_t* head_out, const uint16_t* window_bf16,
                    int frames, int window_len, float* out_waveform);

}  // namespace sonicboom::mingtts::cuda
