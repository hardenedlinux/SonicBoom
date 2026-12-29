// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

#include "vk_tts_ops.h"

#include <cmath>
#include <cstring>

namespace sonicboom::vulkan {

namespace {

template <typename T>
constexpr uint32_t pc_size() {
  static_assert(sizeof(T) % 4 == 0, "push constant struct must be 4-byte aligned");
  static_assert(sizeof(T) <= 128, "push constant struct exceeds 128 bytes");
  return static_cast<uint32_t>(sizeof(T));
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
  return b == 0 ? 0 : (a + b - 1) / b;
}

struct PcCopy {
  uint32_t n_words;
  uint32_t mode;
  uint32_t src_word_off;
  uint32_t dst_word_off;
};

struct PcBf16Ops {
  uint32_t n;
  uint32_t mode;
  uint32_t a_off;
  uint32_t b_off;
  uint32_t o_off;
  uint32_t pad0, pad1, pad2;
};

struct PcF32Ops {
  uint32_t n;
  uint32_t mode;
  uint32_t a_off;
  uint32_t b_off;
  uint32_t s_off;
  uint32_t o_off;
  uint32_t dim;
  uint32_t ldc;
};

struct PcGemmBf16 {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t has_bias;
  uint32_t out_f32;
  uint32_t ldc;
  uint32_t a_off;
  uint32_t w_off;
  uint32_t bias_off;
  uint32_t c_off;
  uint32_t fast;
  uint32_t pad1;
};

struct PcGemmF32 {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t has_bias;
  uint32_t ldc;
  uint32_t a_off;
  uint32_t w_off;
  uint32_t bias_off;
  uint32_t c_off;
  uint32_t pad0, pad1, pad2;
};

struct PcMusicConv {
  uint32_t frames;
  uint32_t channels;
  uint32_t kernel;
  uint32_t pad;
};

struct PcMusicIfft {
  uint32_t frames;
  uint32_t pad0, pad1, pad2;
};

struct PcMusicFold {
  uint32_t frames;
  uint32_t total_samples;
  uint32_t pad0, pad1;
};

struct PcEmbedGather {
  uint32_t n_rows;
  uint32_t dim;
  uint32_t table_off;
  uint32_t out_off;
  uint32_t ids_off;
  uint32_t pad0, pad1, pad2;
};

struct PcCodebookLookup {
  uint32_t dim;
  uint32_t has_trail;
  uint32_t codes_off;
  uint32_t trail_off;
  uint32_t out_off;
  uint32_t codebook_rows;
  uint32_t pad0, pad1;
};

struct PcQuantizerSum {
  uint32_t T;
  uint32_t codes_off;
  uint32_t first_off;
  uint32_t rest_off;
  uint32_t pad0, pad1, pad2, pad3;
};

struct PcSnake {
  uint32_t n;
  uint32_t dim;
  uint32_t x_off;
  uint32_t alpha_off;
  uint32_t beta_off;
  uint32_t out_off;
};

struct PcConvIm2col {
  uint32_t t0;
  uint32_t band;
  uint32_t T;
  uint32_t Cin;
  uint32_t K;
  uint32_t dil;
  uint32_t x_off;
  uint32_t col_off;
};

struct PcConvDepthwise {
  uint32_t T;
  uint32_t C;
  uint32_t K;
  uint32_t x_off;
  uint32_t w_off;
  uint32_t bias_off;
  uint32_t out_off;
  uint32_t pad0;
};

struct PcTransconvPrepare {
  uint32_t q0;
  uint32_t band;
  uint32_t T;
  uint32_t Cin;
  uint32_t M;
  uint32_t x_off;
  uint32_t a_off;
  uint32_t pad0;
};

struct PcConv1d {
  uint32_t T_in;
  uint32_t T_out;
  uint32_t Cin;
  uint32_t Cout;
  uint32_t K;
  uint32_t stride;
  uint32_t dilation;
  uint32_t groups;
  uint32_t pad_mode;
  int32_t pad_left;
  int32_t pad_right;
  uint32_t has_bias;
};

struct PcConvTranspose1d {
  uint32_t T_in;
  uint32_t T_out;
  uint32_t Cin;
  uint32_t Cout;
  uint32_t K;
  uint32_t stride;
  uint32_t dilation;
  uint32_t padding;
  uint32_t groups;
  uint32_t has_bias;
  uint32_t pad0, pad1;
};

struct PcUpsample4 {
  uint32_t in_tokens;
  uint32_t channels;
  uint32_t x_off;
  uint32_t out_off;
};

struct PcCfgEuler {
  uint32_t dim;
  float dt;
  float cfg_scale;
  uint32_t pad0;
};

struct PcRopeBf16 {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t pos_start;
  float theta;
  uint32_t mode;
  uint32_t x_off;
  uint32_t inv_off;
  uint32_t batch;
  uint32_t pad0, pad1, pad2;
};

struct PcRopeF32 {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t pos_start;
  float theta;
  uint32_t x_off;
  uint32_t pad0, pad1;
};

struct PcAttentionBf16 {
  uint32_t tokens;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t past;
  uint32_t batch;
  uint32_t window;
  uint32_t flags;
  float scale;
  uint32_t max_keys;
  uint32_t scores_off;
  uint32_t pad0;
};

struct PcAttentionF32 {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t window;
  float scale;
  uint32_t q_off;
  uint32_t k_off;
  uint32_t v_off;
  uint32_t o_off;
  uint32_t scores_off;
  uint32_t max_keys;
  uint32_t pad0;
};

struct PcRmsnormBf16 {
  uint32_t n_rows;
  uint32_t dim;
  uint32_t mode;
  float eps;
  uint32_t x_off;
  uint32_t w_off;
  uint32_t out_off;
  uint32_t pad0;
};

struct PcRmsnormRopeBf16 {
  uint32_t n_rows;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t pos_start;
  float theta;
  float eps;
  uint32_t x_off;
  uint32_t w_off;
  uint32_t out_off;
  uint32_t pad0;
};

struct PcRmsnormF32 {
  uint32_t n_rows;
  uint32_t dim;
  float eps;
  uint32_t x_off;
  uint32_t w_off;
  uint32_t out_off;
  uint32_t pad0, pad1;
};

struct PcLayernorm {
  uint32_t n_rows;
  uint32_t dim;
  float eps;
  uint32_t x_off;
  uint32_t w_off;
  uint32_t b_off;
  uint32_t out_off;
  uint32_t pad0;
};

struct PcHeadSpectrum {
  uint32_t frames;
  uint32_t head_off;
  uint32_t spec_off;
  uint32_t pad0, pad1, pad2, pad3, pad4;
};

struct PcAudioHeadFft {
  uint32_t frames;
  uint32_t mode;
  uint32_t spec_off;
  uint32_t tmp_off;
  uint32_t out_off;
  uint32_t tw_off;
  uint32_t pad0, pad1;
};

struct PcIstftFold {
  uint32_t frames;
  uint32_t window_off;
  uint32_t ifft_off;
  uint32_t out_off;
};

struct PcLeakyRelu {
  uint32_t n;
  uint32_t x_off;
  uint32_t out_off;
  float slope;
};

struct PcClampF32 {
  uint32_t n;
  uint32_t x_off;
  float lo;
  float hi;
};

struct PcTanhF32 {
  uint32_t n;
  uint32_t x_off;
  uint32_t out_off;
  uint32_t pad;
};

struct PcGdnConv {
  uint32_t rows;
  uint32_t channels;
  uint32_t kernel;
  uint32_t pad0;
};

struct PcGdnL2Norm {
  uint32_t rows;
  uint32_t heads_k;
  uint32_t heads_v;
  uint32_t dim;
  float eps;
  uint32_t pad0, pad1, pad2;
};

struct PcGdnScan {
  uint32_t rows;
  uint32_t heads_k;
  uint32_t heads_v;
  uint32_t dim;
  uint32_t pad0, pad1, pad2, pad3;
};

struct PcLoopedAttn {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t past;
  float scale;
  uint32_t pad0, pad1, pad2;
};

struct PcMusicAttn {
  uint32_t tokens;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t pad0;
  float scale;
  uint32_t pad1, pad2, pad3;
};

}  // namespace

TtsOps::TtsOps(VkContext* ctx) : ctx_(ctx ? ctx : &VkContext::get()) {
  if (!ctx_ || !ctx_->ok()) {
    error_ = "Vulkan context unavailable";
    if (ctx_ && !ctx_->last_error().empty()) {
      error_ += ": " + ctx_->last_error();
    }
    init_ok_ = false;
    return;
  }
  if (!dummy_.create(256)) {
    error_ = "Vulkan dummy buffer allocation failed";
    if (!ctx_->last_error().empty()) error_ += ": " + ctx_->last_error();
    init_ok_ = false;
    return;
  }
  unsigned char zeros[256] = {0};
  if (!dummy_.upload(zeros, sizeof(zeros))) {
    error_ = "Vulkan dummy buffer upload failed";
    if (!ctx_->last_error().empty()) error_ += ": " + ctx_->last_error();
    init_ok_ = false;
    return;
  }
  init_ok_ = true;
}

TtsOps::~TtsOps() { flush_quiet(); }

void TtsOps::record_error(const std::string& msg) {
  if (error_.empty()) error_ = msg;
  failed_ = true;
}

bool TtsOps::ensure_batch() {
  if (failed_) return false;
  if (batch_) return batch_->ok();
  if (!init_ok_) {
    if (error_.empty()) error_ = "Vulkan runtime unavailable";
    failed_ = true;
    return false;
  }
  batch_ = ctx_->begin_batch();
  if (!batch_ || !batch_->ok()) {
    std::string msg = "Vulkan batch begin failed";
    if (!ctx_->last_error().empty()) msg += ": " + ctx_->last_error();
    record_error(msg);
    batch_.reset();
    return false;
  }
  return true;
}

bool TtsOps::flush() {
  if (!batch_) return !failed_;
  bool ok = batch_->submit();
  batch_.reset();
  if (!ok) {
    std::string msg = "Vulkan batch submit failed";
    if (!ctx_->last_error().empty()) msg += ": " + ctx_->last_error();
    if (error_.empty()) error_ = msg;
    failed_ = true;
  }
  return ok && !failed_;
}

void TtsOps::flush_quiet() {
  if (!batch_) return;
  batch_->submit();
  batch_.reset();
}

bool TtsOps::upload(VkDeviceBuffer* buf, const void* data, size_t bytes) {
  if (failed_) return false;
  if (!buf || !buf->valid()) {
    record_error("Vulkan upload failed: invalid buffer");
    return false;
  }
  if (bytes == 0) return true;
  if (!flush()) return false;
  if (!buf->upload(data, bytes)) {
    std::string msg = !ctx_->last_error().empty() ? ctx_->last_error()
                                                  : "Vulkan buffer upload failed";
    record_error(msg);
    return false;
  }
  return true;
}

bool TtsOps::download(const VkDeviceBuffer* buf, void* data, size_t bytes) {
  if (failed_) return false;
  if (!buf || !buf->valid()) {
    record_error("Vulkan download failed: invalid buffer");
    return false;
  }
  if (bytes == 0) return true;
  if (!flush()) return false;
  if (!buf->download(data, bytes)) {
    std::string msg = !ctx_->last_error().empty() ? ctx_->last_error()
                                                  : "Vulkan buffer download failed";
    record_error(msg);
    return false;
  }
  return true;
}

bool TtsOps::create_buffer(VkDeviceBuffer* buf, size_t bytes, const char* what) {
  if (failed_) return false;
  if (!buf) {
    record_error("Vulkan buffer allocation failed: null handle");
    return false;
  }
  if (bytes == 0) {
    if (!flush()) return false;
    buf->reset();
    return true;
  }
  if (!flush()) return false;
  VkDeviceBuffer fresh;
  if (!fresh.create(bytes)) {
    std::string msg = "Vulkan buffer allocation failed";
    if (what && *what) {
      msg += " for ";
      msg += what;
    }
    if (!ctx_->last_error().empty()) msg += ": " + ctx_->last_error();
    record_error(msg);
    return false;
  }
  if (buf->valid()) buf->reset();
  *buf = std::move(fresh);
  return true;
}

bool TtsOps::create_host_buffer(VkDeviceBuffer* buf, size_t bytes,
                                const char* what) {
  if (failed_) return false;
  if (!buf) {
    record_error("Vulkan buffer allocation failed: null handle");
    return false;
  }
  if (bytes == 0) {
    if (!flush()) return false;
    buf->reset();
    return true;
  }
  if (!flush()) return false;
  VkDeviceBuffer fresh;
  if (!fresh.create_host_pinned(bytes)) {
    std::string msg = "Vulkan host buffer allocation failed";
    if (what && *what) {
      msg += " for ";
      msg += what;
    }
    if (!ctx_->last_error().empty()) msg += ": " + ctx_->last_error();
    record_error(msg);
    return false;
  }
  if (buf->valid()) buf->reset();
  *buf = std::move(fresh);
  return true;
}

bool TtsOps::release_buffer(VkDeviceBuffer* buf) {
  if (!buf) return !failed_;
  if (batch_) {
    if (!flush()) {
      buf->reset();
      return false;
    }
  }
  buf->reset();
  return !failed_;
}

bool TtsOps::copy_words(const VkDeviceBuffer* src, uint32_t src_word_off,
                        VkDeviceBuffer* dst, uint32_t dst_word_off,
                        uint32_t n_words) {
  if (failed_) return false;
  if (n_words == 0) return true;
  PcCopy pc{n_words, 0u, src_word_off, dst_word_off};
  return dispatch("tts_copy",
                  {const_cast<VkDeviceBuffer*>(src), dst}, &pc, pc_size<PcCopy>(),
                  ceil_div(n_words, 256), 1, 1, 256, 2u);
}

bool TtsOps::zero_words(VkDeviceBuffer* dst, uint32_t dst_word_off,
                        uint32_t n_words) {
  if (failed_) return false;
  if (n_words == 0) return true;
  PcCopy pc{n_words, 1u, 0u, dst_word_off};
  return dispatch("tts_copy", {&dummy_, dst}, &pc, pc_size<PcCopy>(),
                  ceil_div(n_words, 256), 1, 1, 256, 2u);
}

uint16_t TtsOps::f32_to_bf16_bits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x40u);
  }
  uint32_t r = bits + 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

float TtsOps::bf16_bits_to_f32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t TtsOps::bf16_add(uint16_t a, uint16_t b) {
  return f32_to_bf16_bits(bf16_bits_to_f32(a) + bf16_bits_to_f32(b));
}

void TtsOps::host_f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_bits(src[i]);
}

void TtsOps::host_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
}

bool TtsOps::dispatch(const char* shader,
                      std::initializer_list<VkDeviceBuffer*> buffers,
                      const void* push, size_t push_bytes, uint32_t gx,
                      uint32_t gy, uint32_t gz, uint32_t local_size,
                      uint32_t write_mask) {
  if (failed_) return false;
  if (gx == 0 || gy == 0 || gz == 0) return true;
  if (!ensure_batch()) return false;
  VkDeviceBuffer* bufs[16];
  uint32_t n = 0;
  for (VkDeviceBuffer* b : buffers) {
    if (n < 16u) bufs[n] = b ? b : &dummy_;
    ++n;
  }
  if (n <= 16u) {
    batch_->dispatch(shader, bufs, n, push, push_bytes, gx, gy, gz,
                     local_size, write_mask);
  } else {
    std::vector<VkDeviceBuffer*> vec;
    vec.reserve(buffers.size());
    for (VkDeviceBuffer* b : buffers) vec.push_back(b ? b : &dummy_);
    batch_->dispatch(shader, vec, push, push_bytes, gx, gy, gz, local_size,
                     write_mask);
  }
  if (!batch_->ok()) {
    std::string msg = "Vulkan dispatch failed in ";
    msg += shader;
    if (!ctx_->last_error().empty()) msg += ": " + ctx_->last_error();
    record_error(msg);
    return false;
  }
  return true;
}

bool TtsOps::bf16_ops(uint32_t mode, VkDeviceBuffer* a, uint32_t a_off,
                      VkDeviceBuffer* b, uint32_t b_off, VkDeviceBuffer* o,
                      uint32_t o_off, uint32_t n) {
  if (failed_) return false;
  if (n == 0) return true;
  PcBf16Ops pc{n, mode, a_off, b_off, o_off, 0, 0, 0};
  uint32_t pairs = (n + 1u) >> 1u;
  return dispatch("tts_bf16_ops", {a, b, o}, &pc, pc_size<PcBf16Ops>(),
                  ceil_div(pairs, 256), 1, 1, 256,
                  (mode == 1u || mode == 7u) ? 1u : 4u);
}

bool TtsOps::f32_ops(uint32_t mode, VkDeviceBuffer* a, uint32_t a_off,
                     VkDeviceBuffer* b, uint32_t b_off, VkDeviceBuffer* s,
                     uint32_t s_off, VkDeviceBuffer* o, uint32_t o_off,
                     uint32_t n, uint32_t dim, uint32_t ldc) {
  if (failed_) return false;
  if (n == 0) return true;
  PcF32Ops pc{n, mode, a_off, b_off, s_off, o_off, dim, ldc};
  return dispatch("tts_f32_ops", {a, b, s, o}, &pc, pc_size<PcF32Ops>(),
                  ceil_div(n, 256), 1, 1, 256, mode == 1u ? 1u : 8u);
}

bool TtsOps::add_bf16(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
                      uint32_t n) {
  return bf16_ops(0, a, 0, b, 0, o, 0, n);
}

bool TtsOps::add_bf16_off(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* b,
                          uint32_t b_off, VkDeviceBuffer* o, uint32_t o_off,
                          uint32_t n) {
  return bf16_ops(0, a, a_off, b, b_off, o, o_off, n);
}

bool TtsOps::add_bf16_inplace(VkDeviceBuffer* a, VkDeviceBuffer* b,
                              uint32_t n) {
  return bf16_ops(1, a, 0, b, 0, a, 0, n);
}

bool TtsOps::silu_bf16(VkDeviceBuffer* a, VkDeviceBuffer* o, uint32_t n) {
  return bf16_ops(2, a, 0, &dummy_, 0, o, 0, n);
}

bool TtsOps::swiglu_bf16(VkDeviceBuffer* gate, VkDeviceBuffer* up,
                         VkDeviceBuffer* o, uint32_t n) {
  return bf16_ops(3, gate, 0, up, 0, o, 0, n);
}

bool TtsOps::gelu_tanh_bf16(VkDeviceBuffer* a, VkDeviceBuffer* o,
                            uint32_t n) {
  return bf16_ops(4, a, 0, &dummy_, 0, o, 0, n);
}

bool TtsOps::cast_bf16_to_f32(VkDeviceBuffer* a, uint32_t a_off,
                              VkDeviceBuffer* o, uint32_t o_off,
                              uint32_t n) {
  return bf16_ops(5, a, a_off, &dummy_, 0, o, o_off, n);
}

bool TtsOps::cast_f32_to_bf16(VkDeviceBuffer* a, uint32_t a_off,
                              VkDeviceBuffer* o, uint32_t o_off,
                              uint32_t n) {
  return bf16_ops(6, a, a_off, &dummy_, 0, o, o_off, n);
}

bool TtsOps::add_f32_bf16_inplace(VkDeviceBuffer* a_f32, uint32_t a_off,
                                  VkDeviceBuffer* b_bf16, uint32_t b_off,
                                  uint32_t n) {
  return bf16_ops(7, a_f32, a_off, b_bf16, b_off, a_f32, a_off, n);
}

bool TtsOps::add_f32(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
                     uint32_t n) {
  return f32_ops(0, a, 0, b, 0, &dummy_, 0, o, 0, n);
}

bool TtsOps::add_f32_inplace(VkDeviceBuffer* a, VkDeviceBuffer* b,
                             uint32_t n) {
  return f32_ops(1, a, 0, b, 0, &dummy_, 0, a, 0, n);
}

bool TtsOps::swiglu_f32(VkDeviceBuffer* a, VkDeviceBuffer* b, VkDeviceBuffer* o,
                        uint32_t n) {
  return f32_ops(2, a, 0, b, 0, &dummy_, 0, o, 0, n);
}

bool TtsOps::gelu_f32(VkDeviceBuffer* a, VkDeviceBuffer* o, uint32_t n) {
  return f32_ops(3, a, 0, &dummy_, 0, &dummy_, 0, o, 0, n);
}

bool TtsOps::scale_add_f32(VkDeviceBuffer* a, VkDeviceBuffer* b,
                           VkDeviceBuffer* s, VkDeviceBuffer* o,
                           uint32_t rows, uint32_t dim, uint32_t ldc) {
  return f32_ops(4, a, 0, b, 0, s, 0, o, 0, rows * dim, dim, ldc);
}

bool TtsOps::add_bias_rows_f32(VkDeviceBuffer* a, VkDeviceBuffer* s,
                               VkDeviceBuffer* o, uint32_t rows, uint32_t dim,
                               uint32_t ldc, uint32_t a_off, uint32_t s_off,
                               uint32_t o_off) {
  return f32_ops(5, a, a_off, &dummy_, 0, s, s_off, o, o_off, rows * dim, dim,
                 ldc);
}

bool TtsOps::gemm_bf16(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* w,
                       uint32_t w_off, VkDeviceBuffer* bias, uint32_t bias_off,
                       VkDeviceBuffer* c, uint32_t c_off, uint32_t M,
                       uint32_t N, uint32_t K, bool out_f32, uint32_t ldc) {
  if (failed_) return false;
  if (M == 0 || N == 0 || K == 0) return true;
  uint32_t ldc_eff = ldc == 0 ? N : ldc;
  bool has_bias = bias != nullptr;
  bool fast = (K % 8u) == 0u && (a_off % 8u) == 0u && (w_off % 8u) == 0u;
  PcGemmBf16 pc{M, N, K, has_bias ? 1u : 0u, out_f32 ? 1u : 0u, ldc_eff,
                a_off, w_off, bias_off, c_off, fast ? 1u : 0u, 0};
  VkDeviceBuffer* bb = has_bias ? bias : &dummy_;
  bool gemv_ok = M <= 8 && (N % 2u) == 0 &&
                 (!has_bias || (bias_off % 2u) == 0) &&
                 (out_f32 || ((c_off % 2u) == 0 && (ldc_eff % 2u) == 0));
  if (gemv_ok) {
    return dispatch("tts_gemv_bf16", {a, w, bb, c, a, w}, &pc,
                    pc_size<PcGemmBf16>(), N / 2u, 1, 1, 128, 8u);
  }
  return dispatch("matmul_bf16", {a, w, bb, c}, &pc, pc_size<PcGemmBf16>(),
                  ceil_div(N, 64), ceil_div(M, 32), 1, 256, 8u);
}

bool TtsOps::gemm_f32(VkDeviceBuffer* a, uint32_t a_off, VkDeviceBuffer* w,
                      uint32_t w_off, VkDeviceBuffer* bias, uint32_t bias_off,
                      VkDeviceBuffer* c, uint32_t c_off, uint32_t M, uint32_t N,
                      uint32_t K, uint32_t ldc) {
  if (failed_) return false;
  if (M == 0 || N == 0 || K == 0) return true;
  uint32_t ldc_eff = ldc == 0 ? N : ldc;
  bool has_bias = bias != nullptr;
  PcGemmF32 pc{M, N, K, has_bias ? 1u : 0u, ldc_eff, a_off, w_off, bias_off,
               c_off, 0, 0, 0};
  VkDeviceBuffer* bb = has_bias ? bias : &dummy_;
  if (M >= 64u && N >= 64u) {
    return dispatch("matmul_f32_large", {a, w, bb, c, a, w}, &pc,
                    pc_size<PcGemmF32>(), ceil_div(N, 64),
                    ceil_div(M, 64), 1, 256, 8u);
  }
  return dispatch("matmul_f32", {a, w, bb, c, a, w}, &pc, pc_size<PcGemmF32>(),
                  ceil_div(N, 64), ceil_div(M, 32), 1, 256, 8u);
}

bool TtsOps::embed_gather_bf16(VkDeviceBuffer* table, uint32_t table_off,
                               VkDeviceBuffer* ids, uint32_t ids_off,
                               VkDeviceBuffer* out, uint32_t out_off,
                               uint32_t n_rows, uint32_t dim) {
  if (failed_) return false;
  if (n_rows == 0 || dim == 0) return true;
  uint32_t copies = (dim + 1u) >> 1u;
  uint64_t total = static_cast<uint64_t>(n_rows) * copies;
  if (total > 0xffffffffull) {
    record_error("Vulkan embed_gather_bf16 size overflow");
    return false;
  }
  PcEmbedGather pc{n_rows, dim, table_off, out_off, ids_off, 0, 0, 0};
  return dispatch("embed_gather_bf16", {table, ids, out}, &pc,
                  pc_size<PcEmbedGather>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 4u);
}

bool TtsOps::codebook_lookup(VkDeviceBuffer* tables, VkDeviceBuffer* codes,
                             VkDeviceBuffer* trail, VkDeviceBuffer* out,
                             uint32_t dim, bool has_trail, uint32_t codes_off,
                             uint32_t trail_off, uint32_t out_off,
                             uint32_t codebook_rows) {
  if (failed_) return false;
  if (dim == 0) return true;
  uint32_t pairs = (dim + 1u) >> 1u;
  PcCodebookLookup pc{dim, has_trail ? 1u : 0u, codes_off, trail_off, out_off,
                      codebook_rows, 0, 0};
  return dispatch("codebook_lookup",
                  {tables, codes, has_trail ? trail : &dummy_, out}, &pc,
                  pc_size<PcCodebookLookup>(), ceil_div(pairs, 256), 1, 1, 256,
                  8u);
}

bool TtsOps::quantizer_sum(VkDeviceBuffer* codebooks, VkDeviceBuffer* codes,
                           VkDeviceBuffer* first, VkDeviceBuffer* rest,
                           uint32_t T, uint32_t codes_off, uint32_t first_off,
                           uint32_t rest_off) {
  if (failed_) return false;
  if (T == 0) return true;
  PcQuantizerSum pc{T, codes_off, first_off, rest_off, 0, 0, 0, 0};
  return dispatch("quantizer_sum", {codebooks, codes, first, rest}, &pc,
                  pc_size<PcQuantizerSum>(), T, 1, 1, 256, 12u);
}

bool TtsOps::snake(VkDeviceBuffer* x, VkDeviceBuffer* alpha, VkDeviceBuffer* beta,
                   VkDeviceBuffer* out, uint32_t n, uint32_t dim,
                   uint32_t x_off, uint32_t alpha_off, uint32_t beta_off,
                   uint32_t out_off) {
  if (failed_) return false;
  if (n == 0) return true;
  PcSnake pc{n, dim, x_off, alpha_off, beta_off, out_off};
  return dispatch("snake", {x, alpha, beta, out}, &pc, pc_size<PcSnake>(),
                  ceil_div(n, 256), 1, 1, 256, 8u);
}

bool TtsOps::conv_im2col(VkDeviceBuffer* x, VkDeviceBuffer* col, uint32_t t0,
                         uint32_t band, uint32_t T, uint32_t Cin, uint32_t K,
                         uint32_t dil, uint32_t x_off, uint32_t col_off) {
  if (failed_) return false;
  if (band == 0 || K == 0 || Cin == 0) return true;
  uint64_t total = static_cast<uint64_t>(band) * K * Cin;
  if (total > 0xffffffffull) {
    record_error("Vulkan conv_im2col size overflow");
    return false;
  }
  PcConvIm2col pc{t0, band, T, Cin, K, dil, x_off, col_off};
  return dispatch("conv_im2col", {x, col}, &pc, pc_size<PcConvIm2col>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 2u);
}

bool TtsOps::conv_depthwise(VkDeviceBuffer* x, VkDeviceBuffer* w,
                            VkDeviceBuffer* bias, VkDeviceBuffer* out,
                            uint32_t T, uint32_t C, uint32_t K, uint32_t x_off,
                            uint32_t w_off, uint32_t bias_off,
                            uint32_t out_off) {
  if (failed_) return false;
  if (T == 0 || C == 0 || K == 0) return true;
  uint64_t total = static_cast<uint64_t>(T) * C;
  if (total > 0xffffffffull) {
    record_error("Vulkan conv_depthwise size overflow");
    return false;
  }
  PcConvDepthwise pc{T, C, K, x_off, w_off, bias_off, out_off, 0};
  return dispatch("conv_depthwise", {x, w, bias, out}, &pc,
                  pc_size<PcConvDepthwise>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 8u);
}

bool TtsOps::transconv_prepare(VkDeviceBuffer* x, VkDeviceBuffer* a, uint32_t q0,
                               uint32_t band, uint32_t T, uint32_t Cin,
                               uint32_t M, uint32_t x_off, uint32_t a_off) {
  if (failed_) return false;
  if (band == 0 || M == 0 || Cin == 0) return true;
  uint64_t total = static_cast<uint64_t>(band) * M * Cin;
  if (total > 0xffffffffull) {
    record_error("Vulkan transconv_prepare size overflow");
    return false;
  }
  PcTransconvPrepare pc{q0, band, T, Cin, M, x_off, a_off, 0};
  return dispatch("transconv_prepare", {x, a}, &pc,
                  pc_size<PcTransconvPrepare>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 2u);
}

bool TtsOps::conv1d(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* bias,
                    VkDeviceBuffer* out, uint32_t T_in, uint32_t T_out,
                    uint32_t Cin, uint32_t Cout, uint32_t K, uint32_t stride,
                    uint32_t dilation, uint32_t groups, uint32_t pad_mode,
                    int32_t pad_left, int32_t pad_right, bool has_bias,
                    uint32_t x_off, uint32_t w_off, uint32_t bias_off,
                    uint32_t out_off) {
  if (failed_) return false;
  if (T_out == 0 || Cout == 0) return true;
  uint64_t total = static_cast<uint64_t>(T_out) * Cout;
  if (total > 0xffffffffull) {
    record_error("Vulkan conv1d size overflow");
    return false;
  }
  PcConv1d pc{T_in, T_out, Cin, Cout, K, stride, dilation, groups, pad_mode,
              pad_left, pad_right, has_bias ? 1u : 0u};
  return dispatch("conv1d", {x, w, has_bias ? bias : &dummy_, out}, &pc,
                  pc_size<PcConv1d>(), ceil_div(static_cast<uint32_t>(total), 256),
                  1, 1, 256, 8u);
}

bool TtsOps::conv_transpose1d(VkDeviceBuffer* x, VkDeviceBuffer* w,
                              VkDeviceBuffer* bias, VkDeviceBuffer* out,
                              uint32_t T_in, uint32_t T_out, uint32_t Cin,
                              uint32_t Cout, uint32_t K, uint32_t stride,
                              uint32_t dilation, uint32_t padding,
                              uint32_t groups, bool has_bias) {
  if (failed_) return false;
  if (T_out == 0 || Cout == 0) return true;
  uint64_t total = static_cast<uint64_t>(T_out) * Cout;
  if (total > 0xffffffffull) {
    record_error("Vulkan conv_transpose1d size overflow");
    return false;
  }
  PcConvTranspose1d pc{T_in, T_out, Cin, Cout, K, stride, dilation, padding,
                       groups, has_bias ? 1u : 0u, 0, 0};
  return dispatch("conv_transpose1d", {x, w, has_bias ? bias : &dummy_, out},
                  &pc, pc_size<PcConvTranspose1d>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 8u);
}

bool TtsOps::upsample4_linear(VkDeviceBuffer* x, VkDeviceBuffer* out,
                              uint32_t in_tokens, uint32_t channels,
                              uint32_t x_off, uint32_t out_off) {
  if (failed_) return false;
  if (in_tokens == 0 || channels == 0) return true;
  uint64_t total = static_cast<uint64_t>(in_tokens) * 4u * channels;
  if (total > 0xffffffffull) {
    record_error("Vulkan upsample4_linear size overflow");
    return false;
  }
  PcUpsample4 pc{in_tokens, channels, x_off, out_off};
  return dispatch("upsample4_linear", {x, out}, &pc, pc_size<PcUpsample4>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 2u);
}

bool TtsOps::cfg_euler_update(VkDeviceBuffer* pred, VkDeviceBuffer* y,
                              uint32_t dim, float dt, float cfg_scale) {
  if (failed_) return false;
  if (dim == 0) return true;
  PcCfgEuler pc{dim, dt, cfg_scale, 0};
  return dispatch("cfg_euler_update", {pred, y}, &pc, pc_size<PcCfgEuler>(),
                  ceil_div((dim + 1u) / 2u, 64), 1, 1, 64, 2u);
}

bool TtsOps::rope_bf16(VkDeviceBuffer* x, VkDeviceBuffer* inv, uint32_t tokens,
                       uint32_t heads, uint32_t head_dim, uint32_t pos_start,
                       float theta, uint32_t mode, uint32_t x_off,
                       uint32_t inv_off, uint32_t batch) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0 || head_dim == 0) return true;
  uint32_t pairs = (mode == 3u) ? (head_dim / 2u) : (head_dim / 4u);
  if (pairs == 0) return true;
  uint64_t total = static_cast<uint64_t>(batch) * tokens * heads * pairs;
  if (total > 0xffffffffull) {
    record_error("Vulkan rope_bf16 size overflow");
    return false;
  }
  PcRopeBf16 pc{tokens, heads, head_dim, pos_start, theta, mode, x_off, inv_off,
                batch, 0, 0, 0};
  return dispatch("rope_bf16", {x, inv}, &pc, pc_size<PcRopeBf16>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 1u);
}

bool TtsOps::rope_f32(VkDeviceBuffer* x, uint32_t tokens, uint32_t heads,
                      uint32_t head_dim, uint32_t pos_start, float theta,
                      uint32_t x_off) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0 || head_dim < 2) return true;
  uint64_t total = static_cast<uint64_t>(tokens) * heads * (head_dim / 2u);
  if (total > 0xffffffffull) {
    record_error("Vulkan rope_f32 size overflow");
    return false;
  }
  PcRopeF32 pc{tokens, heads, head_dim, pos_start, theta, x_off, 0, 0};
  return dispatch("rope_f32", {x}, &pc, pc_size<PcRopeF32>(),
                  ceil_div(static_cast<uint32_t>(total), 64), 1, 1, 64, 1u);
}

bool TtsOps::attention_bf16(VkDeviceBuffer* q, VkDeviceBuffer* k,
                            VkDeviceBuffer* v, VkDeviceBuffer* o,
                            VkDeviceBuffer* scores, uint32_t tokens,
                            uint32_t q_heads, uint32_t kv_heads,
                            uint32_t head_dim, uint32_t past, uint32_t batch,
                            uint32_t window, uint32_t flags, float scale,
                            uint32_t max_keys, uint32_t scores_off) {
  if (failed_) return false;
  if (tokens == 0 || q_heads == 0 || batch == 0) return true;
  PcAttentionBf16 pc{tokens, q_heads, kv_heads, head_dim, past, batch, window,
                     flags, scale, max_keys, scores_off, 0};
  return dispatch("attention_bf16", {q, k, v, o, scores}, &pc,
                  pc_size<PcAttentionBf16>(), tokens * q_heads, batch, 1, 64,
                  24u);
}

bool TtsOps::attention_f32(VkDeviceBuffer* q, VkDeviceBuffer* k,
                           VkDeviceBuffer* v, VkDeviceBuffer* o,
                           VkDeviceBuffer* scores, uint32_t tokens,
                           uint32_t heads, uint32_t head_dim, uint32_t window,
                           float scale, uint32_t q_off, uint32_t k_off,
                           uint32_t v_off, uint32_t o_off,
                           uint32_t scores_off, uint32_t max_keys) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0) return true;
  PcAttentionF32 pc{tokens, heads, head_dim, window, scale, q_off, k_off,
                    v_off, o_off, scores_off, max_keys, 0};
  return dispatch("attention_f32", {q, k, v, o, scores}, &pc,
                  pc_size<PcAttentionF32>(), tokens * heads, 1, 1, 64, 24u);
}

bool TtsOps::rmsnorm_bf16(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* o,
                          uint32_t n_rows, uint32_t dim, uint32_t mode,
                          float eps, uint32_t x_off, uint32_t w_off,
                          uint32_t out_off) {
  if (failed_) return false;
  if (n_rows == 0 || dim == 0) return true;
  PcRmsnormBf16 pc{n_rows, dim, mode, eps, x_off, w_off, out_off, 0};
  return dispatch("rmsnorm_bf16", {x, w, o}, &pc, pc_size<PcRmsnormBf16>(),
                  n_rows, 1, 1, 128, 4u);
}

bool TtsOps::rmsnorm_rope_bf16(VkDeviceBuffer* x, VkDeviceBuffer* w,
                               VkDeviceBuffer* o, uint32_t tokens,
                               uint32_t heads, uint32_t head_dim,
                               uint32_t pos_start, float theta, float eps,
                               uint32_t x_off, uint32_t w_off,
                               uint32_t out_off) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0 || head_dim == 0) return true;
  uint32_t n_rows = tokens * heads;
  PcRmsnormRopeBf16 pc{n_rows, heads, head_dim, pos_start, theta, eps,
                       x_off,  w_off, out_off, 0};
  return dispatch("rmsnorm_rope_bf16", {x, w, o}, &pc,
                  pc_size<PcRmsnormRopeBf16>(), n_rows, 1, 1, 128, 4u);
}

bool TtsOps::rmsnorm_f32(VkDeviceBuffer* x, VkDeviceBuffer* w,
                         VkDeviceBuffer* o, uint32_t n_rows, uint32_t dim,
                         float eps, uint32_t x_off, uint32_t w_off,
                         uint32_t out_off) {
  if (failed_) return false;
  if (n_rows == 0 || dim == 0) return true;
  PcRmsnormF32 pc{n_rows, dim, eps, x_off, w_off, out_off, 0, 0};
  return dispatch("rmsnorm_f32", {x, w, o}, &pc, pc_size<PcRmsnormF32>(),
                  n_rows, 1, 1, 128, 4u);
}

bool TtsOps::layernorm(VkDeviceBuffer* x, VkDeviceBuffer* w, VkDeviceBuffer* b,
                       VkDeviceBuffer* o, uint32_t n_rows, uint32_t dim,
                       float eps, uint32_t x_off, uint32_t w_off,
                       uint32_t b_off, uint32_t out_off) {
  if (failed_) return false;
  if (n_rows == 0 || dim == 0) return true;
  PcLayernorm pc{n_rows, dim, eps, x_off, w_off, b_off, out_off, 0};
  return dispatch("layernorm", {x, w, b, o}, &pc, pc_size<PcLayernorm>(),
                  n_rows, 1, 1, 128, 8u);
}

bool TtsOps::gdn_conv_silu(VkDeviceBuffer* hist, VkDeviceBuffer* qkv,
                           VkDeviceBuffer* conv, VkDeviceBuffer* out,
                           uint32_t rows, uint32_t channels, uint32_t kernel) {
  if (failed_) return false;
  if (rows == 0 || channels == 0) return true;
  PcGdnConv pc{rows, channels, kernel, 0};
  return dispatch("gdn_conv_silu", {hist, qkv, conv, out}, &pc,
                  pc_size<PcGdnConv>(), ceil_div(channels, 64u), 1, 1, 64, 9u);
}

bool TtsOps::gdn_l2_norm(VkDeviceBuffer* x, VkDeviceBuffer* out,
                         uint32_t rows, uint32_t heads_k, uint32_t heads_v,
                         uint32_t dim, float eps) {
  if (failed_) return false;
  if (rows == 0 || dim == 0) return true;
  const uint64_t total = uint64_t(rows) * (2u * heads_k + heads_v);
  if (total == 0 || total > 0xffffffffull) {
    record_error("Vulkan gdn_l2_norm size out of range");
    return false;
  }
  PcGdnL2Norm pc{rows, heads_k, heads_v, dim, eps, 0, 0, 0};
  return dispatch("gdn_l2_norm", {x, out}, &pc, pc_size<PcGdnL2Norm>(),
                  static_cast<uint32_t>((total + 63u) / 64u), 1, 1, 64, 2u);
}

bool TtsOps::gdn_scan(VkDeviceBuffer* qkv, VkDeviceBuffer* beta,
                      VkDeviceBuffer* alpha, VkDeviceBuffer* dt,
                      VkDeviceBuffer* a, VkDeviceBuffer* mem,
                      VkDeviceBuffer* out, uint32_t rows, uint32_t heads_k,
                      uint32_t heads_v, uint32_t dim) {
  if (failed_) return false;
  if (rows == 0 || dim == 0) return true;
  PcGdnScan pc{rows, heads_k, heads_v, dim, 0, 0, 0, 0};
  return dispatch("gdn_scan", {qkv, beta, alpha, dt, a, mem, out}, &pc,
                  pc_size<PcGdnScan>(), heads_v, 1, 1, 64, 96u);
}

bool TtsOps::looped_attention_f32(VkDeviceBuffer* q, VkDeviceBuffer* k,
                                  VkDeviceBuffer* v, VkDeviceBuffer* o,
                                  VkDeviceBuffer* scores, uint32_t tokens,
                                  uint32_t heads, uint32_t head_dim,
                                  uint32_t past, float scale) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0 || head_dim == 0) return true;
  const uint64_t blocks = uint64_t(tokens) * heads;
  if (blocks == 0 || blocks > 0xffffffffull) {
    record_error("Vulkan looped_attention_f32 size out of range");
    return false;
  }
  PcLoopedAttn pc{tokens, heads, head_dim, past, scale, 0, 0, 0};
  return dispatch("looped_attn_f32", {q, k, v, o, scores}, &pc,
                  pc_size<PcLoopedAttn>(), static_cast<uint32_t>(blocks), 1, 1,
                  64, 24u);
}

bool TtsOps::music_attn_bidir_f32(VkDeviceBuffer* q, VkDeviceBuffer* k,
                                  VkDeviceBuffer* v, VkDeviceBuffer* o,
                                  VkDeviceBuffer* scores, uint32_t tokens,
                                  uint32_t heads, uint32_t head_dim,
                                  float scale) {
  if (failed_) return false;
  if (tokens == 0 || heads == 0 || head_dim == 0) return true;
  const uint64_t blocks = uint64_t(tokens) * heads;
  if (blocks == 0 || blocks > 0xffffffffull) {
    record_error("Vulkan music_attn_bidir_f32 size out of range");
    return false;
  }
  PcMusicAttn pc{tokens, heads, head_dim, 0, scale, 0, 0, 0};
  return dispatch("music_attn_bidir_f32", {q, k, v, o, scores}, &pc,
                  pc_size<PcMusicAttn>(), static_cast<uint32_t>(blocks), 1, 1,
                  64, 24u);
}

bool TtsOps::head_spectrum(VkDeviceBuffer* head, VkDeviceBuffer* spec,
                           uint32_t frames, uint32_t head_off,
                           uint32_t spec_off) {
  if (failed_) return false;
  if (frames == 0) return true;
  PcHeadSpectrum pc{frames, head_off, spec_off, 0, 0, 0, 0, 0};
  uint64_t total = static_cast<uint64_t>(frames) * 1765u;
  if (total > 0xffffffffull) {
    record_error("Vulkan head_spectrum size overflow");
    return false;
  }
  return dispatch("head_spectrum", {head, spec}, &pc,
                  pc_size<PcHeadSpectrum>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 2u);
}

bool TtsOps::audio_head_fft(VkDeviceBuffer* spec, VkDeviceBuffer* tmp,
                            VkDeviceBuffer* out, VkDeviceBuffer* tw,
                            uint32_t frames, uint32_t mode, uint32_t spec_off,
                            uint32_t tmp_off, uint32_t out_off,
                            uint32_t tw_off) {
  if (failed_) return false;
  if (frames == 0) return true;
  PcAudioHeadFft pc{frames, mode, spec_off, tmp_off, out_off, tw_off, 0, 0};
  uint64_t total = static_cast<uint64_t>(frames) * 3528u;
  if (total > 0xffffffffull) {
    record_error("Vulkan audio_head_fft size overflow");
    return false;
  }
  return dispatch("audio_head_fft", {spec, tmp, out, tw}, &pc,
                  pc_size<PcAudioHeadFft>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 6u);
}

bool TtsOps::head_istft_fold(VkDeviceBuffer* ifft, VkDeviceBuffer* window,
                             VkDeviceBuffer* out, uint32_t frames,
                             uint32_t window_off, uint32_t ifft_off,
                             uint32_t out_off) {
  if (failed_) return false;
  if (frames == 0) return true;
  PcIstftFold pc{frames, window_off, ifft_off, out_off};
  uint64_t total = static_cast<uint64_t>(frames) * 882u;
  if (total > 0xffffffffull) {
    record_error("Vulkan head_istft_fold size overflow");
    return false;
  }
  return dispatch("head_istft_fold", {ifft, window, out}, &pc,
                  pc_size<PcIstftFold>(),
                  ceil_div(static_cast<uint32_t>(total), 256), 1, 1, 256, 4u);
}

bool TtsOps::music_conv1d(VkDeviceBuffer* x, VkDeviceBuffer* w,
                          VkDeviceBuffer* bias, VkDeviceBuffer* y,
                          uint32_t frames, uint32_t channels, uint32_t kernel,
                          uint32_t pad) {
  if (failed_) return false;
  if (frames == 0 || channels == 0 || kernel == 0) return true;
  PcMusicConv pc{frames, channels, kernel, pad};
  uint64_t total = static_cast<uint64_t>(frames) * channels;
  if (total > 0xffffffffull) {
    record_error("Vulkan music_conv1d size overflow");
    return false;
  }
  return dispatch("music_conv1d", {x, w, bias, y}, &pc, pc_size<PcMusicConv>(),
                  ceil_div(static_cast<uint32_t>(total), 64), 1, 1, 64, 8u);
}

bool TtsOps::music_ifft2048(VkDeviceBuffer* spec, VkDeviceBuffer* out,
                            uint32_t frames) {
  if (failed_) return false;
  if (frames == 0) return true;
  PcMusicIfft pc{frames, 0, 0, 0};
  return dispatch("music_ifft2048", {spec, out}, &pc, pc_size<PcMusicIfft>(),
                  frames, 1, 1, 256, 2u);
}

bool TtsOps::music_istft_fold(VkDeviceBuffer* ifft, VkDeviceBuffer* window,
                              VkDeviceBuffer* out, uint32_t frames,
                              uint32_t total_samples) {
  if (failed_) return false;
  if (frames == 0 || total_samples == 0) return true;
  PcMusicFold pc{frames, total_samples, 0, 0};
  return dispatch("music_istft_fold", {ifft, window, out}, &pc,
                  pc_size<PcMusicFold>(), ceil_div(total_samples, 64), 1, 1, 64,
                  4u);
}

bool TtsOps::leaky_relu(VkDeviceBuffer* x, VkDeviceBuffer* o, uint32_t n,
                        uint32_t x_off, uint32_t out_off, float slope) {
  if (failed_) return false;
  if (n == 0) return true;
  PcLeakyRelu pc{n, x_off, out_off, slope};
  return dispatch("leaky_relu", {x, o}, &pc, pc_size<PcLeakyRelu>(),
                  ceil_div(n, 256), 1, 1, 256, 2u);
}

bool TtsOps::clamp_f32(VkDeviceBuffer* x, uint32_t n, uint32_t x_off, float lo,
                       float hi) {
  if (failed_) return false;
  if (n == 0) return true;
  PcClampF32 pc{n, x_off, lo, hi};
  return dispatch("clamp_f32", {x}, &pc, pc_size<PcClampF32>(),
                  ceil_div(n, 256), 1, 1, 256, 1u);
}

bool TtsOps::tanh_f32(VkDeviceBuffer* x, VkDeviceBuffer* o, uint32_t n,
                      uint32_t x_off, uint32_t out_off) {
  if (failed_) return false;
  if (n == 0) return true;
  PcTanhF32 pc{n, x_off, out_off, 0};
  return dispatch("tanh_f32", {x, o}, &pc, pc_size<PcTanhF32>(),
                  ceil_div(n, 256), 1, 1, 256, 2u);
}

}  // namespace sonicboom::vulkan
