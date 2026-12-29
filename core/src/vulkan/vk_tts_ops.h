// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

// Internal helper shared by the Vulkan Ming-3.0-TTS and Qwen3-TTS executors.
// It wraps the portable TTS/vocoder compute shaders with exact push-constant
// layouts, grid sizes, local sizes and error propagation, and manages
// command batching plus host transfers. No Vulkan headers are exposed outside
// core/src/vulkan.

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "vk_context.h"

namespace sonicboom::vulkan {

class TtsOps {
 public:
  explicit TtsOps(VkContext* ctx = nullptr);
  ~TtsOps();

  TtsOps(const TtsOps&) = delete;
  TtsOps& operator=(const TtsOps&) = delete;

  bool initialized() const { return init_ok_; }
  const std::string& error() const { return error_; }
  bool has_batch() const { return batch_ != nullptr; }

  // Force the current batch (if any) to complete.
  bool flush();
  // Complete the current batch without overwriting the recorded error.
  void flush_quiet();

  bool upload(VkDeviceBuffer* buf, const void* data, size_t bytes);
  bool download(const VkDeviceBuffer* buf, void* data, size_t bytes);
  bool create_buffer(VkDeviceBuffer* buf, size_t bytes, const char* what);
  bool create_host_buffer(VkDeviceBuffer* buf, size_t bytes, const char* what);
  bool release_buffer(VkDeviceBuffer* buf);

  // Copy/zero raw 32-bit words through tts_copy (safe while batching).
  bool copy_words(const VkDeviceBuffer* src, uint32_t src_word_off,
                  VkDeviceBuffer* dst, uint32_t dst_word_off,
                  uint32_t n_words);
  bool zero_words(VkDeviceBuffer* dst, uint32_t dst_word_off,
                  uint32_t n_words);

  // Host BF16 conversions matching the CUDA reference exactly.
  static uint16_t f32_to_bf16_bits(float f);
  static float bf16_bits_to_f32(uint16_t h);
  static uint16_t bf16_add(uint16_t a, uint16_t b);
  static void host_f32_to_bf16(const float* src, uint16_t* dst, size_t n);
  static void host_bf16_to_f32(const uint16_t* src, float* dst, size_t n);

  // Elementwise helpers.
  bool bf16_ops(uint32_t mode, VkDeviceBuffer* a, uint32_t a_off,
                VkDeviceBuffer* b, uint32_t b_off, VkDeviceBuffer* o,
                uint32_t o_off, uint32_t n);
  bool f32_ops(uint32_t mode, VkDeviceBuffer* a, uint32_t a_off,
               VkDeviceBuffer* b, uint32_t b_off, VkDeviceBuffer* s,
               uint32_t s_off, VkDeviceBuffer* o, uint32_t o_off, uint32_t n,
               uint32_t dim = 0, uint32_t ldc = 0);
  bool add_bf16(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
                uint32_t n);
  bool add_bf16_off(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* b,
                    uint32_t b_off, VkDeviceBuffer* o, uint32_t o_off,
                    uint32_t n);
  bool add_bf16_inplace(VkDeviceBuffer* a, VkDeviceBuffer* b, uint32_t n);
  bool silu_bf16(VkDeviceBuffer* a, VkDeviceBuffer* o, uint32_t n);
  bool swiglu_bf16(VkDeviceBuffer* gate, VkDeviceBuffer* up, VkDeviceBuffer* o,
                   uint32_t n);
  bool gelu_tanh_bf16(VkDeviceBuffer* a, VkDeviceBuffer* o, uint32_t n);
  bool cast_bf16_to_f32(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* o,
                        uint32_t o_off, uint32_t n);
  bool cast_f32_to_bf16(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* o,
                        uint32_t o_off, uint32_t n);
  bool add_f32_bf16_inplace(VkDeviceBuffer* a_f32, uint32_t a_off,
                            VkDeviceBuffer* b_bf16, uint32_t b_off,
                            uint32_t n);
  bool add_f32(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
               uint32_t n);
  bool add_f32_inplace(VkDeviceBuffer* a, VkDeviceBuffer* b, uint32_t n);
  bool swiglu_f32(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
                  uint32_t n);
  bool gelu_f32(VkDeviceBuffer* a, VkDeviceBuffer* o, uint32_t n);
  bool scale_add_f32(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* s,
                     VkDeviceBuffer* o, uint32_t rows, uint32_t dim,
                     uint32_t ldc);
  bool add_bias_rows_f32(VkDeviceBuffer* a, VkDeviceBuffer* s,
                         VkDeviceBuffer* o, uint32_t rows, uint32_t dim,
                         uint32_t ldc, uint32_t a_off, uint32_t s_off,
                         uint32_t o_off);

  // Matmuls.
  bool gemm_bf16(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* w,
                 uint32_t w_off, VkDeviceBuffer* bias, uint32_t bias_off,
                 VkDeviceBuffer* c, uint32_t c_off, uint32_t M, uint32_t N,
                 uint32_t K, bool out_f32 = false, uint32_t ldc = 0);
  bool gemm_f32(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* w,
                uint32_t w_off, VkDeviceBuffer* bias, uint32_t bias_off,
                VkDeviceBuffer* c, uint32_t c_off, uint32_t M, uint32_t N,
                uint32_t K, uint32_t ldc = 0);

  bool embed_gather_bf16(VkDeviceBuffer* table, uint32_t table_off,
                         VkDeviceBuffer* ids, uint32_t ids_off,
                         VkDeviceBuffer* out, uint32_t out_off,
                         uint32_t n_rows, uint32_t dim);
  bool codebook_lookup(VkDeviceBuffer* tables, VkDeviceBuffer* codes,
                       VkDeviceBuffer* trail, VkDeviceBuffer* out,
                       uint32_t dim, bool has_trail, uint32_t codes_off,
                       uint32_t trail_off, uint32_t out_off,
                       uint32_t codebook_rows);
  bool quantizer_sum(VkDeviceBuffer* codebooks, VkDeviceBuffer* codes,
                     VkDeviceBuffer* first, VkDeviceBuffer* rest, uint32_t T,
                     uint32_t codes_off, uint32_t first_off,
                     uint32_t rest_off);

  // Conv / vocoder primitives.
  bool snake(VkDeviceBuffer* x, VkDeviceBuffer* alpha, VkDeviceBuffer* beta,
             VkDeviceBuffer* out, uint32_t n, uint32_t dim,
             uint32_t x_off = 0, uint32_t alpha_off = 0,
             uint32_t beta_off = 0, uint32_t out_off = 0);
  bool conv_im2col(VkDeviceBuffer* x, VkDeviceBuffer* col, uint32_t t0,
                   uint32_t band, uint32_t T, uint32_t Cin, uint32_t K,
                   uint32_t dil, uint32_t x_off = 0, uint32_t col_off = 0);
  bool conv_depthwise(VkDeviceBuffer* x, VkDeviceBuffer* w,
                      VkDeviceBuffer* bias, VkDeviceBuffer* out, uint32_t T,
                      uint32_t C, uint32_t K, uint32_t x_off = 0,
                      uint32_t w_off = 0, uint32_t bias_off = 0,
                      uint32_t out_off = 0);
  bool transconv_prepare(VkDeviceBuffer* x, VkDeviceBuffer* a, uint32_t q0,
                         uint32_t band, uint32_t T, uint32_t Cin, uint32_t M,
                         uint32_t x_off = 0, uint32_t a_off = 0);
  bool conv1d(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* bias,
              VkDeviceBuffer* out, uint32_t T_in, uint32_t T_out,
              uint32_t Cin, uint32_t Cout, uint32_t K, uint32_t stride,
              uint32_t dilation, uint32_t groups, uint32_t pad_mode,
              int32_t pad_left, int32_t pad_right, bool has_bias,
              uint32_t x_off = 0, uint32_t w_off = 0,
              uint32_t bias_off = 0, uint32_t out_off = 0);
  bool conv_transpose1d(VkDeviceBuffer* x, VkDeviceBuffer* w,
                        VkDeviceBuffer* bias, VkDeviceBuffer* out,
                        uint32_t T_in, uint32_t T_out, uint32_t Cin,
                        uint32_t Cout, uint32_t K, uint32_t stride,
                        uint32_t dilation, uint32_t padding, uint32_t groups,
                        bool has_bias);
  bool upsample4_linear(VkDeviceBuffer* x, VkDeviceBuffer* out,
                        uint32_t in_tokens, uint32_t channels,
                        uint32_t x_off = 0, uint32_t out_off = 0);
  bool cfg_euler_update(VkDeviceBuffer* pred, VkDeviceBuffer* y,
                        uint32_t dim, float dt, float cfg_scale);

  // RoPE / attention / norms.
  bool rope_bf16(VkDeviceBuffer* x, VkDeviceBuffer* inv, uint32_t tokens,
                 uint32_t heads, uint32_t head_dim, uint32_t pos_start,
                 float theta, uint32_t mode, uint32_t x_off = 0,
                 uint32_t inv_off = 0, uint32_t batch = 1);
  bool rope_f32(VkDeviceBuffer* x, uint32_t tokens, uint32_t heads,
                uint32_t head_dim, uint32_t pos_start, float theta,
                uint32_t x_off = 0);
  bool attention_bf16(VkDeviceBuffer* q, VkDeviceBuffer* k,
                      VkDeviceBuffer* v, VkDeviceBuffer* o,
                      VkDeviceBuffer* scores, uint32_t tokens,
                      uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                      uint32_t past, uint32_t batch, uint32_t window,
                      uint32_t flags, float scale, uint32_t max_keys,
                      uint32_t scores_off = 0);
  bool attention_f32(VkDeviceBuffer* q, VkDeviceBuffer* k, VkDeviceBuffer* v,
                     VkDeviceBuffer* o, VkDeviceBuffer* scores,
                     uint32_t tokens, uint32_t heads, uint32_t head_dim,
                     uint32_t window, float scale, uint32_t q_off,
                     uint32_t k_off, uint32_t v_off, uint32_t o_off,
                     uint32_t scores_off, uint32_t max_keys);
  bool rmsnorm_bf16(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* o,
                    uint32_t n_rows, uint32_t dim, uint32_t mode, float eps,
                    uint32_t x_off = 0, uint32_t w_off = 0,
                    uint32_t out_off = 0);
  bool rmsnorm_rope_bf16(VkDeviceBuffer* x, VkDeviceBuffer* w,
                         VkDeviceBuffer* o, uint32_t tokens, uint32_t heads,
                         uint32_t head_dim, uint32_t pos_start, float theta,
                         float eps, uint32_t x_off = 0, uint32_t w_off = 0,
                         uint32_t out_off = 0);
  bool rmsnorm_f32(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* o,
                   uint32_t n_rows, uint32_t dim, float eps,
                   uint32_t x_off = 0, uint32_t w_off = 0,
                   uint32_t out_off = 0);
  bool layernorm(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* b,
                 VkDeviceBuffer* o, uint32_t n_rows, uint32_t dim, float eps,
                 uint32_t x_off = 0, uint32_t w_off = 0,
                 uint32_t b_off = 0, uint32_t out_off = 0);

  // Gated DeltaNet (portable FP32 twins of gdn_state kernels).
  bool gdn_conv_silu(VkDeviceBuffer* hist, VkDeviceBuffer* qkv,
                     VkDeviceBuffer* conv, VkDeviceBuffer* out,
                     uint32_t rows, uint32_t channels, uint32_t kernel);
  bool gdn_l2_norm(VkDeviceBuffer* x, VkDeviceBuffer* out, uint32_t rows,
                   uint32_t heads_k, uint32_t heads_v, uint32_t dim,
                   float eps);
  bool gdn_scan(VkDeviceBuffer* qkv, VkDeviceBuffer* beta,
                VkDeviceBuffer* alpha, VkDeviceBuffer* dt, VkDeviceBuffer* a,
                VkDeviceBuffer* mem, VkDeviceBuffer* out, uint32_t rows,
                uint32_t heads_k, uint32_t heads_v, uint32_t dim);
  // Causal attention over a persistent KV cache [past + tokens, heads,
  // head_dim]; query row t attends keys 0..past+t.
  bool looped_attention_f32(VkDeviceBuffer* q, VkDeviceBuffer* k,
                            VkDeviceBuffer* v, VkDeviceBuffer* o,
                            VkDeviceBuffer* scores, uint32_t tokens,
                            uint32_t heads, uint32_t head_dim, uint32_t past,
                            float scale);
  // Bidirectional attention over [tokens, heads, head_dim]; scores buffer must
  // hold tokens * heads * tokens floats.
  bool music_attn_bidir_f32(VkDeviceBuffer* q, VkDeviceBuffer* k,
                            VkDeviceBuffer* v, VkDeviceBuffer* o,
                            VkDeviceBuffer* scores, uint32_t tokens,
                            uint32_t heads, uint32_t head_dim, float scale);

  // Audio head / ISTFT.
  bool head_spectrum(VkDeviceBuffer* head, VkDeviceBuffer* spec,
                     uint32_t frames, uint32_t head_off = 0,
                     uint32_t spec_off = 0);
  bool audio_head_fft(VkDeviceBuffer* spec, VkDeviceBuffer* tmp,
                      VkDeviceBuffer* out, VkDeviceBuffer* tw,
                      uint32_t frames, uint32_t mode, uint32_t spec_off = 0,
                      uint32_t tmp_off = 0, uint32_t out_off = 0,
                      uint32_t tw_off = 0);
  bool head_istft_fold(VkDeviceBuffer* ifft, VkDeviceBuffer* window,
                       VkDeviceBuffer* out, uint32_t frames,
                       uint32_t window_off = 0, uint32_t ifft_off = 0,
                       uint32_t out_off = 0);

  // 48 kHz music decoder primitives.
  bool music_conv1d(VkDeviceBuffer* x, VkDeviceBuffer* w,
                    VkDeviceBuffer* bias, VkDeviceBuffer* y,
                    uint32_t frames, uint32_t channels, uint32_t kernel,
                    uint32_t pad);
  bool music_ifft2048(VkDeviceBuffer* spec, VkDeviceBuffer* out,
                      uint32_t frames);
  bool music_istft_fold(VkDeviceBuffer* ifft, VkDeviceBuffer* window,
                        VkDeviceBuffer* out, uint32_t frames,
                        uint32_t total_samples);

  bool leaky_relu(VkDeviceBuffer* x, VkDeviceBuffer* o, uint32_t n,
                  uint32_t x_off, uint32_t out_off, float slope);
  bool clamp_f32(VkDeviceBuffer* x, uint32_t n, uint32_t x_off, float lo,
                 float hi);
  bool tanh_f32(VkDeviceBuffer* x, VkDeviceBuffer* o, uint32_t n,
                uint32_t x_off, uint32_t out_off);

 private:
  bool ensure_batch();
  bool dispatch(const char* shader,
                std::initializer_list<VkDeviceBuffer*> buffers,
                const void* push, size_t push_bytes, uint32_t gx,
                uint32_t gy = 1, uint32_t gz = 1,
                uint32_t local_size = 64, uint32_t write_mask = 0);
  void record_error(const std::string& msg);
  VkDeviceBuffer* nonnull(VkDeviceBuffer* b) { return b ? b : &dummy_; }

  VkContext* ctx_ = nullptr;
  std::string error_;
  bool init_ok_ = false;
  bool failed_ = false;
  std::unique_ptr<VkContext::Batch> batch_;
  VkDeviceBuffer dummy_;
};

// Small RAII device-buffer handle bound to a TtsOps. Any destruction/reset
// while a batch is open completes the batch first so recorded commands never
// reference destroyed VkBuffer handles.
class TtsBuf {
 public:
  explicit TtsBuf(TtsOps* ops = nullptr) : ops_(ops) {}
  ~TtsBuf() { clear(); }
  TtsBuf(const TtsBuf&) = delete;
  TtsBuf& operator=(const TtsBuf&) = delete;
  TtsBuf(TtsBuf&& o) noexcept : ops_(o.ops_), buf_(std::move(o.buf_)) {
    o.ops_ = nullptr;
  }
  TtsBuf& operator=(TtsBuf&& o) noexcept {
    if (this != &o) {
      clear();
      if (ops_ && ops_->has_batch()) ops_->flush_quiet();
      ops_ = o.ops_;
      buf_ = std::move(o.buf_);
      o.ops_ = nullptr;
    }
    return *this;
  }

  void bind(TtsOps* ops) { ops_ = ops; }
  bool reset(size_t bytes) {
    if (bytes == 0) {
      clear();
      return true;
    }
    if (buf_.valid() && buf_.size() >= bytes) return true;
    if (!ops_) return false;
    return ops_->create_buffer(&buf_, bytes, "");
  }
  bool reset_host(size_t bytes) {
    if (bytes == 0) {
      clear();
      return true;
    }
    if (buf_.valid() && buf_.mapped() && buf_.size() >= bytes) return true;
    if (!ops_) return false;
    return ops_->create_host_buffer(&buf_, bytes, "");
  }
  void clear() {
    if (buf_.valid()) {
      if (ops_ && ops_->has_batch()) ops_->flush_quiet();
      buf_.reset();
    }
  }
  bool valid() const { return buf_.valid(); }
  size_t bytes() const { return buf_.size(); }
  VkDeviceBuffer* buf() { return &buf_; }
  const VkDeviceBuffer* buf() const { return &buf_; }

 private:
  TtsOps* ops_ = nullptr;
  VkDeviceBuffer buf_;
};

}  // namespace sonicboom::vulkan
