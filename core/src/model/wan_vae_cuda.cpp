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

// Wan2.2 causal 3D VAE CUDA executor (host orchestration).
//
// fp16 activations and weights; im2col + cuBLAS batched GEMM for every
// convolution; f32 attention through the Layer-1 ATen adapter; spatial tiling
// of the three high-resolution decoder stages with a host-side ring-cache
// swap so the device peak stays below 2 GiB at 480p and 720p.

#include "wan_vae_internal.h"

#ifdef SONICBOOM_USE_CUDA

#include <sonicboom/model/wan_vae.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../layer1/adapter/aten_vae.h"
#include "wan_vae_kernels.h"

namespace sonicboom::wan::detail {

namespace cv = ::sonicboom::wan::cuda_vae;
namespace av = ::sonicboom::vae::detail;

namespace {

constexpr int64_t kBandElems = 8ll * 1024 * 1024;  // im2col patch cap (halfs)
constexpr int64_t kGemmElems = 4ll * 1024 * 1024;  // GEMM band cap (halfs)
constexpr int64_t kSmallElems = 16384;

struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (p) cv::device_free(p);
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~DevBuf() {
    if (p) cv::device_free(p);
  }
  bool alloc(size_t b, std::string* err) {
    if (b == 0) return true;
    if (p && bytes >= b) return true;
    if (p) {
      cv::device_free(p);
      p = nullptr;
      bytes = 0;
    }
    p = cv::device_alloc(b);
    if (!p) {
      *err = "wan_vae_cuda: cudaMalloc(" + std::to_string(b) +
             ") failed: " + cv::last_error();
      return false;
    }
    bytes = b;
    return true;
  }
  void reset() {
    if (p) cv::device_free(p);
    p = nullptr;
    bytes = 0;
  }
};

struct WinInfo {
  size_t off = 0;   // element offset into host_f16
  size_t numel = 0;
  bool resident = false;
  bool small = false;
  void* dev = nullptr;
};

inline size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

}  // namespace

struct CudaVaeState {
  WanVaeConfig cfg;
  vae_layout::Network net;
  std::vector<float> mean;
  std::vector<float> stdv;
  std::vector<uint16_t> host_f16;
  std::unordered_map<std::string, WinInfo> winfo;
  size_t stage_w_cap = 0;
  size_t stage_s_cap = 0;
  DevBuf stage_w;
  DevBuf stage_s;
  DevBuf resident_buf;
  size_t resident_bytes = 0;
  bool device_ready = false;
  size_t base_used = 0;
  size_t peak_device = 0;
  DevBuf scratch_patch;
  DevBuf scratch_patch2;
  DevBuf scratch_gemm;
  DevBuf scratch_gemm2;
  void* pipe_streams[3] = {nullptr, nullptr, nullptr};
  void* pipe_events[9] = {nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, nullptr};
  // Persistent per-decode scratch (reused across frames/layers/tiles).
  DevBuf ws_shortcut;
  DevBuf ws_a;
  DevBuf ws_b;
  DevBuf ws_attn_tmp;
  DevBuf ws_attn_qkv;
  DevBuf ws_attn_qf;
  DevBuf ws_attn_kf;
  DevBuf ws_attn_vf;
  DevBuf ws_attn_scores;
  DevBuf ws_attn_probs;
  DevBuf ws_attn_attn;
  DevBuf ws_crop;
  DevBuf ws_ping_a;
  DevBuf ws_ping_b;
  DevBuf ws_ns2;
  DevBuf ws_tr_out;
  DevBuf ws_b2_in;
  DevBuf ws_b3_in;
  DevBuf ws_head_out;
  DevBuf ws_up_tc;
  DevBuf ws_up_tmp;
  DevBuf ws_res_ring;
  DevBuf ws_host_rings;

  void reset_workspace() {
    scratch_patch.reset();
    scratch_patch2.reset();
    scratch_gemm.reset();
    scratch_gemm2.reset();
    ws_shortcut.reset();
    ws_a.reset();
    ws_b.reset();
    ws_attn_tmp.reset();
    ws_attn_qkv.reset();
    ws_attn_qf.reset();
    ws_attn_kf.reset();
    ws_attn_vf.reset();
    ws_attn_scores.reset();
    ws_attn_probs.reset();
    ws_attn_attn.reset();
    ws_crop.reset();
    ws_ping_a.reset();
    ws_ping_b.reset();
    ws_ns2.reset();
    ws_tr_out.reset();
    ws_b2_in.reset();
    ws_b3_in.reset();
    ws_head_out.reset();
    ws_up_tc.reset();
    ws_up_tmp.reset();
    ws_res_ring.reset();
    ws_host_rings.reset();
  }

  void note_peak() {
    const size_t used = cv::device_used_bytes();
    if (used > peak_device) peak_device = used;
  }
  size_t peak_report() const {
    return peak_device > base_used ? peak_device - base_used : 0;
  }
};

namespace {

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool is_resident_name(const std::string& name) {
  // Every weight stays device-resident: the decoder reuses its weights on
  // every latent chunk, so streaming them from the host mirror per call
  // dominated the decode (multi-GB H2D traffic per video).
  (void)name;
  return true;
}

const void* stream_tensor(CudaVaeState* st, const std::string& name,
                          std::string* err) {
  auto it = st->winfo.find(name);
  if (it == st->winfo.end()) {
    *err = "wan_vae_cuda: missing weight '" + name + "'";
    return nullptr;
  }
  WinInfo& wi = it->second;
  if (wi.resident) return wi.dev;
  DevBuf& dst = wi.small ? st->stage_s : st->stage_w;
  if (wi.numel == 0) return dst.p;
  if (wi.numel * 2 > dst.bytes) {
    *err = "wan_vae_cuda: staging buffer too small for '" + name + "'";
    return nullptr;
  }
  if (!cv::upload(dst.p, st->host_f16.data() + wi.off, wi.numel * 2)) {
    *err = "wan_vae_cuda: upload '" + name + "': " + cv::last_error();
    return nullptr;
  }
  return dst.p;
}

bool ensure_pipeline(CudaVaeState* st, std::string* err) {
  if (st->pipe_streams[0] && st->pipe_events[0]) return true;
  for (int i = 0; i < 3; ++i) {
    st->pipe_streams[i] = cv::stream_create();
    if (!st->pipe_streams[i]) {
      *err = "wan_vae_cuda: stream create: " + std::string(cv::last_error());
      return false;
    }
  }
  for (int i = 0; i < 9; ++i) {
    st->pipe_events[i] = cv::event_create();
    if (!st->pipe_events[i]) {
      *err = "wan_vae_cuda: event create: " + std::string(cv::last_error());
      return false;
    }
  }
  return true;
}

void destroy_pipeline(CudaVaeState* st) {
  for (int i = 0; i < 9; ++i) {
    if (st->pipe_events[i]) cv::event_destroy(st->pipe_events[i]);
    st->pipe_events[i] = nullptr;
  }
  for (int i = 0; i < 3; ++i) {
    if (st->pipe_streams[i]) cv::stream_destroy(st->pipe_streams[i]);
    st->pipe_streams[i] = nullptr;
  }
}

struct ConvBand {
  int64_t ot;
  int64_t oh0;
  int64_t br;
  int64_t m0;
  int64_t M;
};

bool conv_gemm(CudaVaeState* st, std::string* err, const void* x, int64_t T,
               int64_t H, int64_t W, const void* cache, int64_t cache_n,
               int64_t prefix, int64_t kt, int64_t kh, int64_t kw, int64_t sh,
               int64_t sw, int64_t pad_top, int64_t pad_left,
               const std::string& wname, const std::string& bname, int64_t cout,
               int64_t cin, void* out, int64_t out_h, int64_t out_w,
               int64_t st_in = 1, int64_t out_t_in = 0) {
  if (T <= 0 || H <= 0 || W <= 0 || out_h <= 0 || out_w <= 0) {
    *err = "wan_vae_cuda: invalid conv shape";
    return false;
  }
  if (prefix + cache_n > kt - 1) {
    *err = "wan_vae_cuda: unsupported causal prefix for kt=" +
           std::to_string(kt);
    return false;
  }
  const int64_t out_t =
      out_t_in > 0 ? out_t_in : (prefix + cache_n + T - kt) / st_in + 1;
  if (out_t <= 0) {
    *err = "wan_vae_cuda: empty conv output";
    return false;
  }
  const int64_t K = cin * kt * kh * kw;
  const int64_t out_hw = out_h * out_w;
  const int64_t per_row = out_w * K;
  int64_t band_rows = per_row > 0 ? kBandElems / per_row : out_h;
  const int64_t gemm_row = out_w * cout;
  if (gemm_row > 0) {
    const int64_t gb = kGemmElems / gemm_row;
    if (gb < band_rows) band_rows = gb;
  }
  if (band_rows < 1) band_rows = 1;
  if (band_rows > out_h) band_rows = out_h;
  const int64_t max_band_pixels = band_rows * out_w;
  const size_t patch_bytes = static_cast<size_t>(max_band_pixels) * K * 2;
  const size_t gemm_bytes = static_cast<size_t>(max_band_pixels) * cout * 2;
  if (!st->scratch_patch.alloc(patch_bytes, err)) return false;
  if (!st->scratch_patch2.alloc(patch_bytes, err)) return false;
  if (!st->scratch_gemm.alloc(gemm_bytes, err)) return false;
  if (!st->scratch_gemm2.alloc(gemm_bytes, err)) return false;
  const void* wdev = stream_tensor(st, wname, err);
  if (!wdev) return false;
  const void* bdev = stream_tensor(st, bname, err);
  if (!bdev) return false;
  if (!ensure_pipeline(st, err)) return false;
  std::vector<ConvBand> bands;
  const int64_t rows_per_frame = (out_h + band_rows - 1) / band_rows;
  bands.reserve(static_cast<size_t>(out_t * rows_per_frame));
  for (int64_t ot = 0; ot < out_t; ++ot) {
    for (int64_t oh0 = 0; oh0 < out_h; oh0 += band_rows) {
      const int64_t br = std::min<int64_t>(band_rows, out_h - oh0);
      bands.push_back({ot, oh0, br, ot * out_hw + oh0 * out_w, br * out_w});
    }
  }
  void* im2col_stream = st->pipe_streams[0];
  void* gemm_stream = st->pipe_streams[1];
  void* scatter_stream = st->pipe_streams[2];
  void* ev_patch_ready[2] = {st->pipe_events[0], st->pipe_events[1]};
  void* ev_patch_free[2] = {st->pipe_events[2], st->pipe_events[3]};
  void* ev_gemm_ready[2] = {st->pipe_events[4], st->pipe_events[5]};
  void* ev_gemm_free[2] = {st->pipe_events[6], st->pipe_events[7]};
  void* ev_start = st->pipe_events[8];
  if (!cv::event_record(ev_start, nullptr) ||
      !cv::stream_wait_event(im2col_stream, ev_start)) {
    *err = std::string("wan_vae_cuda: pipeline start: ") + cv::last_error();
    return false;
  }
  for (size_t bi = 0; bi < bands.size(); ++bi) {
    const int buf = static_cast<int>(bi & 1u);
    const ConvBand& b = bands[bi];
    void* patch = buf ? st->scratch_patch2.p : st->scratch_patch.p;
    void* gemmb = buf ? st->scratch_gemm2.p : st->scratch_gemm.p;
    if (bi >= 2 &&
        !cv::stream_wait_event(im2col_stream, ev_patch_free[buf])) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    if (!cv::conv_im2col_band(x, cache, cache_n, patch, cin, T, H, W, kt, kh,
                              kw, st_in, sh, sw, pad_top, pad_left, prefix,
                              out_h, out_w, b.m0, b.M, im2col_stream)) {
      *err = std::string("wan_vae_cuda: im2col: ") + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_patch_ready[buf], im2col_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
    if (!cv::stream_wait_event(gemm_stream, ev_patch_ready[buf]) ||
        (bi >= 2 &&
         !cv::stream_wait_event(gemm_stream, ev_gemm_free[buf]))) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    if (!cv::gemm_nt_f16_raw(patch, wdev, gemmb, b.M, K, cout, gemm_stream)) {
      *err = std::string("wan_vae_cuda: gemm failed for '") + wname +
             "': " + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_patch_free[buf], gemm_stream) ||
        !cv::event_record(ev_gemm_ready[buf], gemm_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
    if (!cv::stream_wait_event(scatter_stream, ev_gemm_ready[buf])) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    uint16_t* out_frame_ptr = static_cast<uint16_t*>(out) +
                              b.ot * cout * out_hw;
    if (!cv::scatter_transpose_bias(gemmb, bdev, out_frame_ptr, out_hw,
                                    b.oh0 * out_w, b.M, cout,
                                    scatter_stream)) {
      *err = std::string("wan_vae_cuda: scatter: ") + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_gemm_free[buf], scatter_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
  }
  if (!cv::stream_sync(scatter_stream)) {
    *err = std::string("wan_vae_cuda: pipeline sync: ") + cv::last_error();
    return false;
  }
  st->note_peak();
  return true;
}

bool conv_up2x(CudaVaeState* st, std::string* err, const void* src, int64_t T,
               int64_t cin, int64_t src_h, int64_t src_w, int64_t sr0,
               int64_t sc0, int64_t src_global_h, int64_t src_global_w,
               const std::string& wname, const std::string& bname,
               int64_t cout, void* out, int64_t out_h, int64_t out_w,
               int64_t or0, int64_t oc0) {
  const int64_t K = cin * 9;
  const int64_t out_hw = out_h * out_w;
  const int64_t per_row = out_w * K;
  int64_t band_rows = per_row > 0 ? kBandElems / per_row : out_h;
  const int64_t gemm_row = out_w * cout;
  if (gemm_row > 0) {
    const int64_t gb = kGemmElems / gemm_row;
    if (gb < band_rows) band_rows = gb;
  }
  if (band_rows < 1) band_rows = 1;
  if (band_rows > out_h) band_rows = out_h;
  const int64_t max_band_pixels = band_rows * out_w;
  const size_t patch_bytes = static_cast<size_t>(max_band_pixels) * K * 2;
  const size_t gemm_bytes = static_cast<size_t>(max_band_pixels) * cout * 2;
  if (!st->scratch_patch.alloc(patch_bytes, err)) return false;
  if (!st->scratch_patch2.alloc(patch_bytes, err)) return false;
  if (!st->scratch_gemm.alloc(gemm_bytes, err)) return false;
  if (!st->scratch_gemm2.alloc(gemm_bytes, err)) return false;
  const void* wdev = stream_tensor(st, wname, err);
  if (!wdev) return false;
  const void* bdev = stream_tensor(st, bname, err);
  if (!bdev) return false;
  if (!ensure_pipeline(st, err)) return false;
  std::vector<ConvBand> bands;
  const int64_t rows_per_frame = (out_h + band_rows - 1) / band_rows;
  bands.reserve(static_cast<size_t>(T * rows_per_frame));
  for (int64_t ot = 0; ot < T; ++ot) {
    for (int64_t oh0 = 0; oh0 < out_h; oh0 += band_rows) {
      const int64_t br = std::min<int64_t>(band_rows, out_h - oh0);
      bands.push_back({ot, oh0, br, ot * out_hw + oh0 * out_w, br * out_w});
    }
  }
  const size_t src_fe = static_cast<size_t>(cin) * src_h * src_w;
  void* im2col_stream = st->pipe_streams[0];
  void* gemm_stream = st->pipe_streams[1];
  void* scatter_stream = st->pipe_streams[2];
  void* ev_patch_ready[2] = {st->pipe_events[0], st->pipe_events[1]};
  void* ev_patch_free[2] = {st->pipe_events[2], st->pipe_events[3]};
  void* ev_gemm_ready[2] = {st->pipe_events[4], st->pipe_events[5]};
  void* ev_gemm_free[2] = {st->pipe_events[6], st->pipe_events[7]};
  void* ev_start = st->pipe_events[8];
  if (!cv::event_record(ev_start, nullptr) ||
      !cv::stream_wait_event(im2col_stream, ev_start)) {
    *err = std::string("wan_vae_cuda: pipeline start: ") + cv::last_error();
    return false;
  }
  for (size_t bi = 0; bi < bands.size(); ++bi) {
    const int buf = static_cast<int>(bi & 1u);
    const ConvBand& b = bands[bi];
    void* patch = buf ? st->scratch_patch2.p : st->scratch_patch.p;
    void* gemmb = buf ? st->scratch_gemm2.p : st->scratch_gemm.p;
    if (bi >= 2 &&
        !cv::stream_wait_event(im2col_stream, ev_patch_free[buf])) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    if (!cv::up2x_im2col_band(src, patch, cin, src_h, src_w,
                              static_cast<int64_t>(src_fe), sr0, sc0, out_h,
                              out_w, or0, oc0, src_global_h, src_global_w,
                              b.m0, b.M, im2col_stream)) {
      *err = std::string("wan_vae_cuda: up2x im2col: ") + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_patch_ready[buf], im2col_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
    if (!cv::stream_wait_event(gemm_stream, ev_patch_ready[buf]) ||
        (bi >= 2 &&
         !cv::stream_wait_event(gemm_stream, ev_gemm_free[buf]))) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    if (!cv::gemm_nt_f16_raw(patch, wdev, gemmb, b.M, K, cout, gemm_stream)) {
      *err = std::string("wan_vae_cuda: gemm failed for '") + wname +
             "': " + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_patch_free[buf], gemm_stream) ||
        !cv::event_record(ev_gemm_ready[buf], gemm_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
    if (!cv::stream_wait_event(scatter_stream, ev_gemm_ready[buf])) {
      *err = std::string("wan_vae_cuda: pipeline wait: ") + cv::last_error();
      return false;
    }
    uint16_t* out_frame_ptr = static_cast<uint16_t*>(out) +
                              b.ot * cout * out_hw;
    if (!cv::scatter_transpose_bias(gemmb, bdev, out_frame_ptr, out_hw,
                                    b.oh0 * out_w, b.M, cout,
                                    scatter_stream)) {
      *err = std::string("wan_vae_cuda: scatter: ") + cv::last_error();
      return false;
    }
    if (!cv::event_record(ev_gemm_free[buf], scatter_stream)) {
      *err = std::string("wan_vae_cuda: pipeline record: ") + cv::last_error();
      return false;
    }
  }
  if (!cv::stream_sync(scatter_stream)) {
    *err = std::string("wan_vae_cuda: pipeline sync: ") + cv::last_error();
    return false;
  }
  st->note_peak();
  return true;
}

bool ring_conv(CudaVaeState* st, std::string* err, const void* x, int64_t T,
               int64_t H, int64_t W, void* ring_data, int64_t ring_fe,
               int* ring_n, int64_t kt, int64_t kh, int64_t kw, int64_t pad_top,
               int64_t pad_left, const std::string& wname,
               const std::string& bname, int64_t cout, int64_t cin, void* out,
               int64_t out_h, int64_t out_w) {
  if (ring_data == nullptr) {
    if (!conv_gemm(st, err, x, T, H, W, nullptr, 0, 2, kt, kh, kw, 1, 1,
                   pad_top, pad_left, wname, bname, cout, cin, out, out_h,
                   out_w))
      return false;
    return true;
  }
  if (*ring_n < 0 || *ring_n > 2) {
    *err = "wan_vae_cuda: invalid ring state";
    return false;
  }
  const int64_t prefix = 2 - *ring_n;
  if (!conv_gemm(st, err, x, T, H, W, ring_data, *ring_n, prefix, kt, kh, kw,
                 1, 1, pad_top, pad_left, wname, bname, cout, cin, out, out_h,
                 out_w)) {
    return false;
  }
  uint16_t* dst = static_cast<uint16_t*>(ring_data);
  const uint16_t* src = static_cast<const uint16_t*>(x);
  if (T >= 2) {
    if (!cv::copy_half(dst, src + static_cast<size_t>(T - 2) * ring_fe,
                       ring_fe) ||
        !cv::copy_half(dst + ring_fe,
                       src + static_cast<size_t>(T - 1) * ring_fe, ring_fe)) {
      *err = std::string("wan_vae_cuda: ring copy: ") + cv::last_error();
      return false;
    }
    *ring_n = 2;
  } else if (*ring_n == 0) {
    if (!cv::copy_half(dst, src, ring_fe)) {
      *err = std::string("wan_vae_cuda: ring copy: ") + cv::last_error();
      return false;
    }
    *ring_n = 1;
  } else if (*ring_n == 1) {
    if (!cv::copy_half(dst + ring_fe, src, ring_fe)) {
      *err = std::string("wan_vae_cuda: ring copy: ") + cv::last_error();
      return false;
    }
    *ring_n = 2;
  } else {
    if (!cv::copy_half(dst, dst + ring_fe, ring_fe) ||
        !cv::copy_half(dst + ring_fe, src, ring_fe)) {
      *err = std::string("wan_vae_cuda: ring copy: ") + cv::last_error();
      return false;
    }
  }
  return true;
}

bool residual_block(CudaVaeState* st, std::string* err,
                    const std::string& rb, const void* x, int64_t T, int64_t H,
                    int64_t W, int64_t in_ch, int64_t out_ch, void* out,
                    bool cached, void* ring2, int* n2, void* ring6, int* n6,
                    int64_t plain_prefix) {
  const int64_t hw = H * W;
  DevBuf& shortcut = st->ws_shortcut;
  const void* sc_ptr = x;
  if (in_ch != out_ch) {
    if (!shortcut.alloc(static_cast<size_t>(T) * out_ch * hw * 2, err))
      return false;
    if (!conv_gemm(st, err, x, T, H, W, nullptr, 0, 0, 1, 1, 1, 1, 1, 0, 0,
                   rb + ".shortcut.weight", rb + ".shortcut.bias", out_ch,
                   in_ch, shortcut.p, H, W))
      return false;
    sc_ptr = shortcut.p;
  }
  DevBuf& a = st->ws_a;
  DevBuf& b = st->ws_b;
  if (!a.alloc(static_cast<size_t>(T) * std::max(in_ch, out_ch) * hw * 2, err))
    return false;
  if (!b.alloc(static_cast<size_t>(T) * out_ch * hw * 2, err)) return false;
  const void* g1 = stream_tensor(st, rb + ".residual.0.gamma", err);
  if (!g1) return false;
  if (!cv::rmsnorm(x, g1, a.p, T, in_ch, hw, 1)) {
    *err = std::string("wan_vae_cuda: rmsnorm: ") + cv::last_error();
    return false;
  }
  if (cached) {
    if (!ring_conv(st, err, a.p, T, H, W, ring2,
                   static_cast<int64_t>(in_ch) * hw, n2, 3, 3, 3, 1, 1,
                   rb + ".residual.2.weight", rb + ".residual.2.bias", out_ch,
                   in_ch, b.p, H, W))
      return false;
  } else {
    if (!conv_gemm(st, err, a.p, T, H, W, nullptr, 0, plain_prefix, 3, 3, 3,
                   1, 1, 1, 1, rb + ".residual.2.weight",
                   rb + ".residual.2.bias", out_ch, in_ch, b.p, H, W))
      return false;
  }
  const void* g2 = stream_tensor(st, rb + ".residual.3.gamma", err);
  if (!g2) return false;
  if (!cv::rmsnorm(b.p, g2, a.p, T, out_ch, hw, 1)) {
    *err = std::string("wan_vae_cuda: rmsnorm: ") + cv::last_error();
    return false;
  }
  if (cached) {
    if (!ring_conv(st, err, a.p, T, H, W, ring6,
                   static_cast<int64_t>(out_ch) * hw, n6, 3, 3, 3, 1, 1,
                   rb + ".residual.6.weight", rb + ".residual.6.bias", out_ch,
                   out_ch, out, H, W))
      return false;
  } else {
    if (!conv_gemm(st, err, a.p, T, H, W, nullptr, 0, plain_prefix, 3, 3, 3,
                   1, 1, 1, 1, rb + ".residual.6.weight",
                   rb + ".residual.6.bias", out_ch, out_ch, out, H, W))
      return false;
  }
  if (!cv::add_inplace(out, sc_ptr,
                       static_cast<size_t>(T) * out_ch * hw)) {
    *err = std::string("wan_vae_cuda: residual add: ") + cv::last_error();
    return false;
  }
  return true;
}

bool attention_run(CudaVaeState* st, std::string* err,
                   const std::string& base, void* x, int64_t C, int64_t H,
                   int64_t W) {
  const int64_t HW = H * W;
  const void* gamma = stream_tensor(st, base + ".norm.gamma", err);
  if (!gamma) return false;
  DevBuf& tmp = st->ws_attn_tmp;
  DevBuf& qkv = st->ws_attn_qkv;
  if (!tmp.alloc(static_cast<size_t>(C) * HW * 2, err)) return false;
  if (!qkv.alloc(static_cast<size_t>(3) * C * HW * 2, err)) return false;
  if (!cv::rmsnorm(x, gamma, tmp.p, 1, C, HW, 0)) {
    *err = std::string("wan_vae_cuda: attn rmsnorm: ") + cv::last_error();
    return false;
  }
  if (!conv_gemm(st, err, tmp.p, 1, H, W, nullptr, 0, 0, 1, 1, 1, 1, 1, 0, 0,
                 base + ".to_qkv.weight", base + ".to_qkv.bias", 3 * C, C,
                 qkv.p, H, W))
    return false;
  DevBuf& kf = st->ws_attn_kf;
  DevBuf& vf = st->ws_attn_vf;
  if (!kf.alloc(static_cast<size_t>(HW) * C * 4, err)) return false;
  if (!vf.alloc(static_cast<size_t>(HW) * C * 4, err)) return false;
  const size_t slice = static_cast<size_t>(C) * HW * 2;
  char* qkv_bytes = static_cast<char*>(qkv.p);
  if (!cv::transpose_half_to_f32(qkv_bytes + slice,
                                 static_cast<float*>(kf.p), C, HW) ||
      !cv::transpose_half_to_f32(qkv_bytes + 2 * slice,
                                 static_cast<float*>(vf.p), C, HW)) {
    *err = std::string("wan_vae_cuda: attn transpose: ") + cv::last_error();
    return false;
  }
  // Keep the Q slice in tmp and release the 3C qkv buffer before the chunked
  // attention loop. tmp is overwritten in place with the attention result.
  if (!cv::copy_half(tmp.p, qkv_bytes, static_cast<size_t>(C) * HW)) {
    *err = std::string("wan_vae_cuda: attn Q copy: ") + cv::last_error();
    return false;
  }
  qkv.reset();
  DevBuf& qf = st->ws_attn_qf;
  DevBuf& scores = st->ws_attn_scores;
  DevBuf& probs = st->ws_attn_probs;
  DevBuf& attn = st->ws_attn_attn;
  const int64_t bq_cap = 4ll * 1024 * 1024;
  int64_t BQ = (HW > 0) ? (bq_cap / (HW * 4)) : HW;
  if (BQ < 1) BQ = 1;
  if (BQ > HW) BQ = HW;
  if (!qf.alloc(static_cast<size_t>(BQ) * C * 4, err)) return false;
  if (!scores.alloc(static_cast<size_t>(BQ) * HW * 4, err)) return false;
  if (!probs.alloc(static_cast<size_t>(BQ) * HW * 4, err)) return false;
  if (!attn.alloc(static_cast<size_t>(BQ) * C * 4, err)) return false;
  const float scale = 1.0f / std::sqrt(static_cast<float>(C));
  for (int64_t q0 = 0; q0 < HW; q0 += BQ) {
    const int64_t b = std::min<int64_t>(BQ, HW - q0);
    if (!cv::extract_q_chunk_f32(tmp.p, static_cast<float*>(qf.p), C, HW, q0,
                                 b)) {
      *err = std::string("wan_vae_cuda: attn extract Q: ") + cv::last_error();
      return false;
    }
    if (!av::aten_vae_bmm_nt(static_cast<float*>(scores.p),
                             static_cast<float*>(qf.p),
                             static_cast<float*>(kf.p), 1, b, C, HW)) {
      *err = "wan_vae_cuda: attention bmm_nt failed";
      return false;
    }
    if (!cv::scale_f32(static_cast<float*>(scores.p),
                       static_cast<size_t>(b) * HW, scale)) {
      *err = std::string("wan_vae_cuda: attn scale: ") + cv::last_error();
      return false;
    }
    if (!av::aten_vae_softmax(static_cast<float*>(probs.p),
                              static_cast<float*>(scores.p), b, HW)) {
      *err = "wan_vae_cuda: attention softmax failed";
      return false;
    }
    if (!av::aten_vae_bmm(static_cast<float*>(attn.p),
                          static_cast<float*>(probs.p),
                          static_cast<float*>(vf.p), 1, b, HW, C)) {
      *err = "wan_vae_cuda: attention bmm failed";
      return false;
    }
    if (!cv::store_attn_chunk_half(static_cast<float*>(attn.p), tmp.p, C, HW,
                                   q0, b)) {
      *err = std::string("wan_vae_cuda: attn store: ") + cv::last_error();
      return false;
    }
  }
  kf.reset();
  vf.reset();
  qf.reset();
  scores.reset();
  probs.reset();
  attn.reset();
  if (!qkv.alloc(static_cast<size_t>(C) * HW * 2, err)) return false;
  if (!conv_gemm(st, err, tmp.p, 1, H, W, nullptr, 0, 0, 1, 1, 1, 1, 1, 0, 0,
                 base + ".proj.weight", base + ".proj.bias", C, C, qkv.p, H,
                 W))
    return false;
  if (!cv::add_inplace(x, qkv.p, static_cast<size_t>(C) * HW)) {
    *err = std::string("wan_vae_cuda: attn residual: ") + cv::last_error();
    return false;
  }
  tmp.reset();
  qkv.reset();
  st->note_peak();
  return true;
}

bool upsample3d(CudaVaeState* st, std::string* err, const std::string& base,
                const void* x, int64_t T, int64_t H, int64_t W, int64_t C,
                void* ring_ptr, size_t ring_bytes, int64_t ring_fe, int* ring_n,
                int* state, DevBuf& out_buf, int64_t* out_T, bool* skipped) {
  if (*state == 0) {
    *state = 1;  // "Rep"
    *skipped = true;
    *out_T = T;
    return true;
  }
  if (ring_bytes < static_cast<size_t>(2 * ring_fe) * 2) {
    *err = "wan_vae_cuda: resample ring buffer too small";
    return false;
  }
  const bool had_rep = (*state == 1);
  const int64_t cache_n = had_rep ? 0 : *ring_n;
  const int64_t prefix = had_rep ? 2 : 2 - *ring_n;
  const size_t tc_elems =
      static_cast<size_t>(T) * (2 * C) * H * W;
  DevBuf& tc = st->ws_up_tc;
  if (!tc.alloc(tc_elems * 2, err)) return false;
  if (!conv_gemm(st, err, x, T, H, W, had_rep ? nullptr : ring_ptr, cache_n,
                 prefix, 3, 1, 1, 1, 1, 0, 0, base + ".time_conv.weight",
                 base + ".time_conv.bias", 2 * C, C, tc.p, H, W))
    return false;
  uint16_t* rd = static_cast<uint16_t*>(ring_ptr);
  const uint16_t* xs = static_cast<const uint16_t*>(x);
  if (T >= 2) {
    if (!cv::copy_half(rd, xs + static_cast<size_t>(T - 2) * ring_fe,
                       ring_fe) ||
        !cv::copy_half(rd + ring_fe,
                       xs + static_cast<size_t>(T - 1) * ring_fe, ring_fe)) {
      *err = std::string("wan_vae_cuda: resample ring copy: ") +
             cv::last_error();
      return false;
    }
    *ring_n = 2;
  } else {
    // T == 1: prepend the last cached frame (or zero when the old state was
    // "Rep" / empty), then append the single input frame.
    DevBuf& tmp = st->ws_up_tmp;
    if (!tmp.alloc(static_cast<size_t>(ring_fe) * 2, err)) return false;
    if (!had_rep && *ring_n > 0) {
      const uint16_t* last =
          rd + static_cast<size_t>(*ring_n - 1) * ring_fe;
      if (!cv::copy_half(tmp.p, last, ring_fe)) {
        *err = std::string("wan_vae_cuda: resample ring copy: ") +
               cv::last_error();
        return false;
      }
    } else {
      if (!cv::zero_half(tmp.p, ring_fe)) {
        *err = std::string("wan_vae_cuda: resample ring zero: ") +
               cv::last_error();
        return false;
      }
    }
    if (!cv::copy_half(rd, tmp.p, ring_fe) ||
        !cv::copy_half(rd + ring_fe, xs, ring_fe)) {
      *err = std::string("wan_vae_cuda: resample ring copy: ") +
             cv::last_error();
      return false;
    }
    *ring_n = 2;
  }
  *state = 2;
  const size_t out_elems = static_cast<size_t>(2 * T) * C * H * W;
  if (!out_buf.alloc(out_elems * 2, err)) return false;
  if (!cv::interleave_time(tc.p, out_buf.p, T, C, H * W)) {
    *err = std::string("wan_vae_cuda: interleave: ") + cv::last_error();
    return false;
  }
  *out_T = 2 * T;
  *skipped = false;
  return true;
}

// ------------------------------------------------------------ tile geometry

struct Rect {
  int64_t r0 = 0, r1 = 0, c0 = 0, c1 = 0;
  int64_t h() const { return r1 - r0; }
  int64_t w() const { return c1 - c0; }
  int64_t area() const { return h() * w(); }
};

int64_t floor_div2(int64_t x) { return x >= 0 ? x / 2 : -((-x + 1) / 2); }

Rect clamp_rect(int64_t r0, int64_t r1, int64_t c0, int64_t c1, int64_t H,
                int64_t W) {
  Rect x;
  x.r0 = std::max<int64_t>(0, std::min<int64_t>(r0, H));
  x.r1 = std::max<int64_t>(0, std::min<int64_t>(r1, H));
  x.c0 = std::max<int64_t>(0, std::min<int64_t>(c0, W));
  x.c1 = std::max<int64_t>(0, std::min<int64_t>(c1, W));
  return x;
}

Rect map_src_range(const Rect& r, int64_t Hsrc, int64_t Wsrc) {
  return clamp_rect(floor_div2(r.r0 - 1), r.r1 / 2 + 1, floor_div2(r.c0 - 1),
                    r.c1 / 2 + 1, Hsrc, Wsrc);
}

struct TileGeom {
  int64_t gr0 = 0, gr1 = 0, gc0 = 0, gc1 = 0;  // latent cell rect
  Rect r8, r4, ns4, ns2, rs2;
};

struct StageCacheSpec {
  std::vector<int64_t> b1_ch;
  int64_t b1_res_ch = 0;
  std::vector<int64_t> b2_ch;
  std::vector<int64_t> b3_ch;  // includes the head slot last
};

StageCacheSpec make_cache_spec(const vae_layout::Network& net, int64_t mult) {
  StageCacheSpec s;
  const int64_t in1 = vae_layout::dec_stage_in(net, 1);
  const int64_t in2 = vae_layout::dec_stage_in(net, 2);
  const int64_t in3 = vae_layout::dec_stage_in(net, 3);
  for (int64_t j = 0; j < mult; ++j) {
    s.b1_ch.push_back(j == 0 ? in1 : net.dec_dims[2]);
    s.b1_ch.push_back(net.dec_dims[2]);
  }
  s.b1_res_ch = net.dec_dims[2];
  for (int64_t j = 0; j < mult; ++j) {
    s.b2_ch.push_back(j == 0 ? in2 : net.dec_dims[3]);
    s.b2_ch.push_back(net.dec_dims[3]);
  }
  for (int64_t j = 0; j < mult; ++j) {
    s.b3_ch.push_back(j == 0 ? in3 : net.dec_dims[4]);
    s.b3_ch.push_back(net.dec_dims[4]);
  }
  s.b3_ch.push_back(net.dec_dims[4]);  // head conv cache
  return s;
}

int64_t tile_cache_bytes(const StageCacheSpec& spec, const TileGeom& g) {
  int64_t elems = 0;
  for (int64_t c : spec.b1_ch) elems += 2 * c * g.rs2.area();
  elems += 2 * spec.b1_res_ch * g.ns2.area();
  for (int64_t c : spec.b2_ch) elems += 2 * c * g.r4.area();
  for (int64_t c : spec.b3_ch) elems += 2 * c * g.r8.area();
  return elems * 2;
}

TileGeom make_tile_geom(int64_t gr0, int64_t gr1, int64_t gc0, int64_t gc1,
                        int64_t HL, int64_t WL, int64_t mult) {
  TileGeom g;
  g.gr0 = gr0;
  g.gr1 = gr1;
  g.gc0 = gc0;
  g.gc1 = gc1;
  const int64_t halo8 = 2 * mult + 1;
  g.r8 = clamp_rect(8 * gr0 - halo8, 8 * gr1 + halo8, 8 * gc0 - halo8,
                    8 * gc1 + halo8, 8 * HL, 8 * WL);
  g.ns4 = map_src_range(g.r8, 4 * HL, 4 * WL);
  const int64_t grow = 2 * mult;
  g.r4 = clamp_rect(g.ns4.r0 - grow, g.ns4.r1 + grow, g.ns4.c0 - grow,
                    g.ns4.c1 + grow, 4 * HL, 4 * WL);
  g.ns2 = map_src_range(g.r4, 2 * HL, 2 * WL);
  g.rs2 = clamp_rect(g.ns2.r0 - grow, g.ns2.r1 + grow, g.ns2.c0 - grow,
                     g.ns2.c1 + grow, 2 * HL, 2 * WL);
  return g;
}

std::vector<TileGeom> build_tiles(const WanVaeConfig& cfg,
                                  const vae_layout::Network& net, int64_t HL,
                                  int64_t WL, int64_t mult,
                                  const StageCacheSpec& spec, int64_t* rows_out,
                                  int64_t* cols_out, std::string* err) {
  auto make_grid = [&](int64_t rows, int64_t cols) {
    std::vector<TileGeom> tiles;
    tiles.reserve(static_cast<size_t>(rows * cols));
    for (int64_t tr = 0; tr < rows; ++tr) {
      const int64_t gr0 = tr * HL / rows;
      const int64_t gr1 = (tr + 1) * HL / rows;
      for (int64_t tc = 0; tc < cols; ++tc) {
        const int64_t gc0 = tc * WL / cols;
        const int64_t gc1 = (tc + 1) * WL / cols;
        tiles.push_back(make_tile_geom(gr0, gr1, gc0, gc1, HL, WL, mult));
      }
    }
    return tiles;
  };
  int64_t best_rows = 1, best_cols = 1;
  std::vector<TileGeom> best_tiles;
  const bool explicit_grid = cfg.tile_rows > 0 && cfg.tile_cols > 0;
  if (explicit_grid) {
    best_rows = std::max<int64_t>(1, std::min<int64_t>(cfg.tile_rows, HL));
    best_cols = std::max<int64_t>(1, std::min<int64_t>(cfg.tile_cols, WL));
    best_tiles = make_grid(best_rows, best_cols);
  } else {
    const int64_t budget = cfg.tile_cache_budget_bytes > 0
                               ? cfg.tile_cache_budget_bytes
                               : (512ll * 1024 * 1024);
    int64_t best_cost = -1;
    for (int64_t rows = 1; rows <= HL; ++rows) {
      for (int64_t cols = 1; cols <= WL; ++cols) {
        const int64_t n = rows * cols;
        if (best_cost >= 0 && n > best_rows * best_cols) continue;
        std::vector<TileGeom> tiles = make_grid(rows, cols);
        bool fits = true;
        int64_t cost = 0;
        for (const auto& g : tiles) {
          if (tile_cache_bytes(spec, g) > budget) {
            fits = false;
            break;
          }
          cost += g.r8.area();
        }
        if (!fits) continue;
        if (best_cost < 0 || cost < best_cost ||
            (cost == best_cost && n < best_rows * best_cols)) {
          best_cost = cost;
          best_rows = rows;
          best_cols = cols;
          best_tiles = std::move(tiles);
        }
      }
    }
    if (best_tiles.empty()) {
      *err = "wan_vae_cuda: no tiling fits the cache budget";
      return {};
    }
  }
  if (rows_out) *rows_out = best_rows;
  if (cols_out) *cols_out = best_cols;
  return best_tiles;
}

// -------------------------------------------------------------- stage rings

struct HostTile {
  TileGeom g;
  bool device_rings = false;
  std::vector<std::vector<uint16_t>> b1_rb;
  std::vector<int> b1_rb_n;
  std::vector<uint16_t> b1_res;
  int b1_res_n = 0;
  int b1_res_state = 0;
  std::vector<std::vector<uint16_t>> b2_rb;
  std::vector<int> b2_rb_n;
  std::vector<std::vector<uint16_t>> b3_rb;
  std::vector<int> b3_rb_n;
  // Device-resident variant: no host mirror, no per-chunk ring traffic.
  std::vector<DevBuf> b1_rb_dev;
  std::vector<int> b1_rb_dev_n;
  DevBuf b1_res_dev;
  int b1_res_dev_n = 0;
  int b1_res_dev_state = 0;
  std::vector<DevBuf> b2_rb_dev;
  std::vector<int> b2_rb_dev_n;
  std::vector<DevBuf> b3_rb_dev;
  std::vector<int> b3_rb_dev_n;
};

bool alloc_dev_ring_vec(std::vector<DevBuf>& bufs,
                        const std::vector<int64_t>& chans, int64_t area,
                        std::string* err) {
  bufs.resize(chans.size());
  for (size_t k = 0; k < chans.size(); ++k) {
    const size_t fe = static_cast<size_t>(chans[k]) * static_cast<size_t>(area);
    if (!bufs[k].alloc(2 * fe * 2, err)) return false;
  }
  return true;
}

bool init_host_tile(HostTile& ht, const StageCacheSpec& spec,
                    bool device_rings, std::string* err) {
  ht.device_rings = device_rings;
  if (device_rings) {
    if (!alloc_dev_ring_vec(ht.b1_rb_dev, spec.b1_ch, ht.g.rs2.area(), err))
      return false;
    ht.b1_rb_dev_n.assign(spec.b1_ch.size(), 0);
    const int64_t res_fe = spec.b1_res_ch * ht.g.ns2.area();
    if (!ht.b1_res_dev.alloc(static_cast<size_t>(2 * res_fe) * 2, err))
      return false;
    ht.b1_res_dev_n = 0;
    ht.b1_res_dev_state = 0;
    if (!alloc_dev_ring_vec(ht.b2_rb_dev, spec.b2_ch, ht.g.r4.area(), err))
      return false;
    ht.b2_rb_dev_n.assign(spec.b2_ch.size(), 0);
    if (!alloc_dev_ring_vec(ht.b3_rb_dev, spec.b3_ch, ht.g.r8.area(), err))
      return false;
    ht.b3_rb_dev_n.assign(spec.b3_ch.size(), 0);
    return true;
  }
  ht.b1_rb.resize(spec.b1_ch.size());
  ht.b1_rb_n.assign(spec.b1_ch.size(), 0);
  for (size_t k = 0; k < spec.b1_ch.size(); ++k) {
    ht.b1_rb[k].assign(static_cast<size_t>(2 * spec.b1_ch[k]) *
                           static_cast<size_t>(ht.g.rs2.area()),
                       0);
  }
  ht.b1_res.assign(static_cast<size_t>(2 * spec.b1_res_ch) *
                       static_cast<size_t>(ht.g.ns2.area()),
                   0);
  ht.b1_res_n = 0;
  ht.b1_res_state = 0;
  ht.b2_rb.resize(spec.b2_ch.size());
  ht.b2_rb_n.assign(spec.b2_ch.size(), 0);
  for (size_t k = 0; k < spec.b2_ch.size(); ++k) {
    ht.b2_rb[k].assign(static_cast<size_t>(2 * spec.b2_ch[k]) *
                           static_cast<size_t>(ht.g.r4.area()),
                       0);
  }
  ht.b3_rb.resize(spec.b3_ch.size());
  ht.b3_rb_n.assign(spec.b3_ch.size(), 0);
  for (size_t k = 0; k < spec.b3_ch.size(); ++k) {
    ht.b3_rb[k].assign(static_cast<size_t>(2 * spec.b3_ch[k]) *
                           static_cast<size_t>(ht.g.r8.area()),
                       0);
  }
  return true;
}

struct StageRings {
  std::vector<void*> bufs;
  std::vector<int> n;
  std::vector<int64_t> fe;
};

bool load_stage_rings(CudaVaeState* st, std::string* err, HostTile& ht,
                      const std::vector<int64_t>& chans, int64_t area,
                      std::vector<std::vector<uint16_t>>& host_data,
                      const std::vector<int>& host_n,
                      std::vector<DevBuf>& dev_bufs,
                      const std::vector<int>& dev_n, StageRings& sr) {
  sr.bufs.resize(chans.size());
  sr.n.resize(chans.size());
  sr.fe.resize(chans.size());
  size_t total = 0;
  for (size_t k = 0; k < chans.size(); ++k) {
    const size_t fe = static_cast<size_t>(chans[k]) * static_cast<size_t>(area);
    sr.fe[k] = static_cast<int64_t>(fe);
    if (ht.device_rings) {
      sr.bufs[k] = dev_bufs[k].p;
      sr.n[k] = dev_n[k];
    } else {
      total += align256(2 * fe * 2);
    }
  }
  if (ht.device_rings) return true;
  if (!st->ws_host_rings.alloc(total, err)) return false;
  size_t off = 0;
  for (size_t k = 0; k < chans.size(); ++k) {
    const size_t fe = static_cast<size_t>(sr.fe[k]);
    sr.bufs[k] = static_cast<char*>(st->ws_host_rings.p) + off;
    off += align256(2 * fe * 2);
    const int n = host_n[k];
    sr.n[k] = n;
    if (n > 0) {
      if (host_data[k].size() < static_cast<size_t>(2) * fe) {
        *err = "wan_vae_cuda: host cache too small";
        return false;
      }
      if (!cv::upload(sr.bufs[k], host_data[k].data(),
                      static_cast<size_t>(n) * fe * 2)) {
        *err = std::string("wan_vae_cuda: cache upload: ") + cv::last_error();
        return false;
      }
    }
  }
  return true;
}

bool save_stage_rings(CudaVaeState* st, std::string* err, HostTile& ht,
                      std::vector<std::vector<uint16_t>>& host_data,
                      std::vector<int>& host_n, std::vector<int>& dev_n,
                      StageRings& sr) {
  (void)st;
  if (ht.device_rings) {
    dev_n = sr.n;
    return true;
  }
  for (size_t k = 0; k < sr.bufs.size(); ++k) {
    const int n = sr.n[k];
    host_n[k] = n;
    if (n > 0) {
      if (!cv::download(host_data[k].data(), sr.bufs[k],
                        static_cast<size_t>(n) * sr.fe[k] * 2)) {
        *err = std::string("wan_vae_cuda: cache download: ") +
               cv::last_error();
        return false;
      }
    }
  }
  return true;
}

struct LowRing {
  DevBuf buf;
  int64_t fe = 0;
  int n = 0;
};

bool alloc_ring(LowRing& r, int64_t fe, std::string* err) {
  r.fe = fe;
  r.n = 0;
  return r.buf.alloc(static_cast<size_t>(2 * fe) * 2, err);
}

// ---------------------------------------------------------------- decode

bool decode_impl(CudaVaeState* st, std::span<const float> latent,
                 int64_t f_lat, int64_t h_lat, int64_t w_lat,
                 std::span<float> out, WanVaeStats& stats, std::string* err) {
  const vae_layout::Network& net = st->net;
  if (net.nb != 4) {
    *err = "wan_vae_cuda: decoder layout requires 4 up-blocks";
    return false;
  }
  const int64_t z_dim = net.z_dim;
  const int64_t mult = net.num_res_blocks + 1;
  const int64_t HL = h_lat, WL = w_lat;
  const int64_t F = 4 * f_lat - 3;
  const int64_t patch = net.patch;
  const int64_t Hout = 8 * patch * HL, Wout = 8 * patch * WL;
  if (out.size() != static_cast<size_t>(3) * F * Hout * Wout) {
    *err = "wan_vae_cuda: output buffer size mismatch";
    return false;
  }
  if (static_cast<int64_t>(latent.size()) != z_dim * f_lat * HL * WL) {
    *err = "wan_vae_cuda: latent buffer size mismatch";
    return false;
  }
  const StageCacheSpec spec = make_cache_spec(net, mult);
  const int64_t res_out0 = vae_layout::dec_resample_out(net, 0);
  const int64_t res_out1 = vae_layout::dec_resample_out(net, 1);
  const int64_t res_out2 = vae_layout::dec_resample_out(net, 2);
  int64_t rows = 0, cols = 0;
  const std::vector<TileGeom> geoms =
      build_tiles(st->cfg, net, HL, WL, mult, spec, &rows, &cols, err);
  if (geoms.empty()) return false;

  av::aten_vae_release_cached_memory();
  st->peak_device = cv::device_used_bytes();

  int64_t total_cache_bytes = 0;
  for (const auto& g : geoms) total_cache_bytes += tile_cache_bytes(spec, g);
  const bool device_rings =
      geoms.size() == 1 || total_cache_bytes <= (64ll << 20);
  std::vector<HostTile> host_tiles(geoms.size());
  for (size_t i = 0; i < geoms.size(); ++i) {
    host_tiles[i].g = geoms[i];
    if (!init_host_tile(host_tiles[i], spec, device_rings, err)) return false;
  }

  // Persistent low-resolution (latent-grid) rings. A single latent frame
  // never crosses a temporal chunk boundary, so the causal ring state stays
  // empty and no ring bytes are allocated.
  const bool single_chunk = (f_lat == 1);
  LowRing conv1_ring;
  LowRing mid0_rings[2];
  LowRing mid2_rings[2];
  std::vector<LowRing> blk0_rings(2 * static_cast<size_t>(mult));
  LowRing res0_ring;
  int res0_state = 0;
  const int64_t low_hw = HL * WL;
  const int64_t c_low0 = net.dec_dims[0];
  const int64_t c_low1 = net.dec_dims[1];
  if (!single_chunk) {
    if (!alloc_ring(conv1_ring, z_dim * low_hw, err)) return false;
    if (!alloc_ring(mid0_rings[0], c_low0 * low_hw, err)) return false;
    if (!alloc_ring(mid0_rings[1], c_low0 * low_hw, err)) return false;
    if (!alloc_ring(mid2_rings[0], c_low0 * low_hw, err)) return false;
    if (!alloc_ring(mid2_rings[1], c_low0 * low_hw, err)) return false;
    for (int64_t j = 0; j < mult; ++j) {
      const int64_t c2 = (j == 0) ? c_low0 : c_low1;
      const int64_t c6 = c_low1;
      if (!alloc_ring(blk0_rings[static_cast<size_t>(2 * j)],
                      c2 * low_hw, err))
        return false;
      if (!alloc_ring(blk0_rings[static_cast<size_t>(2 * j + 1)],
                      c6 * low_hw, err))
        return false;
    }
    if (!alloc_ring(res0_ring, c_low1 * low_hw, err)) return false;
  }

  const int64_t max_low_c = std::max(c_low0, c_low1);
  DevBuf cur, next, block0_in, x1_s2;
  DevBuf zf_dev, z_in;
  if (!cur.alloc(static_cast<size_t>(max_low_c) * low_hw * 2, err))
    return false;
  if (!next.alloc(static_cast<size_t>(max_low_c) * low_hw * 2, err))
    return false;
  if (net.skip_add &&
      !block0_in.alloc(static_cast<size_t>(c_low0) * low_hw * 2, err))
    return false;
  if (!zf_dev.alloc(static_cast<size_t>(z_dim) * low_hw * 2, err))
    return false;
  if (!z_in.alloc(static_cast<size_t>(z_dim) * low_hw * 2, err)) return false;
  st->note_peak();

  std::vector<float> zf_f32(static_cast<size_t>(z_dim) * low_hw);
  std::vector<uint16_t> zf_f16(static_cast<size_t>(z_dim) * low_hw);
  int64_t next_frame = 0;

  for (int64_t ci = 0; ci < f_lat; ++ci) {
    const bool first_chunk = (ci == 0);
    // Latent frame ci: normalized -> raw, f16 upload.
    for (int64_t c = 0; c < z_dim; ++c) {
      const float* src =
          latent.data() + (static_cast<size_t>(c) * f_lat + ci) * low_hw;
      float* dst = zf_f32.data() + static_cast<size_t>(c) * low_hw;
      const float mean = st->mean[static_cast<size_t>(c)];
      const float stdv = st->stdv[static_cast<size_t>(c)];
      for (int64_t p = 0; p < low_hw; ++p) dst[p] = src[p] * stdv + mean;
    }
    cv::host_f32_to_f16(zf_f32.data(), zf_f16.data(),
                        static_cast<size_t>(z_dim) * low_hw);
    if (!cv::upload(zf_dev.p, zf_f16.data(),
                    static_cast<size_t>(z_dim) * low_hw * 2)) {
      *err = std::string("wan_vae_cuda: upload latent: ") + cv::last_error();
      return false;
    }
    // conv2 1x1.
    if (!conv_gemm(st, err, zf_dev.p, 1, HL, WL, nullptr, 0, 0, 1, 1, 1, 1, 1,
                   0, 0, "conv2.weight", "conv2.bias", z_dim, z_dim, z_in.p,
                   HL, WL))
      return false;
    // conv1 cached.
    if (!ring_conv(st, err, z_in.p, 1, HL, WL,
                   single_chunk ? nullptr : conv1_ring.buf.p, conv1_ring.fe,
                   single_chunk ? nullptr : &conv1_ring.n, 3, 3, 3, 1, 1,
                   "decoder.conv1.weight", "decoder.conv1.bias", c_low0, z_dim,
                   cur.p, HL, WL))
      return false;
    // middle.0 -> attention -> middle.2
    if (!residual_block(st, err, "decoder.middle.0", cur.p, 1, HL, WL, c_low0,
                        c_low0, next.p, true,
                        single_chunk ? nullptr : mid0_rings[0].buf.p,
                        single_chunk ? nullptr : &mid0_rings[0].n,
                        single_chunk ? nullptr : mid0_rings[1].buf.p,
                        single_chunk ? nullptr : &mid0_rings[1].n, 0))
      return false;
    std::swap(cur, next);
    // Release the residual scratch before attention peaks; middle.2 re-allocates
    // it afterwards.
    st->ws_a.reset();
    st->ws_b.reset();
    if (!attention_run(st, err, "decoder.middle.1", cur.p, c_low0, HL, WL))
      return false;
    if (!residual_block(st, err, "decoder.middle.2", cur.p, 1, HL, WL, c_low0,
                        c_low0, next.p, true,
                        single_chunk ? nullptr : mid2_rings[0].buf.p,
                        single_chunk ? nullptr : &mid2_rings[0].n,
                        single_chunk ? nullptr : mid2_rings[1].buf.p,
                        single_chunk ? nullptr : &mid2_rings[1].n, 0))
      return false;
    std::swap(cur, next);
    // Save block0 shortcut source (middle.2 output, c_low0 channels).
    if (net.skip_add &&
        !cv::copy_half(block0_in.p, cur.p,
                       static_cast<size_t>(c_low0) * low_hw)) {
      *err = std::string("wan_vae_cuda: block0 shortcut copy: ") +
             cv::last_error();
      return false;
    }
    // block0 residual blocks (cached).
    for (int64_t j = 0; j < mult; ++j) {
      const int64_t rin = (j == 0) ? c_low0 : c_low1;
      const int64_t rout = c_low1;
      const std::string rb = "decoder.upsamples.0.upsamples." +
                             std::to_string(j);
      if (!residual_block(
              st, err, rb, cur.p, 1, HL, WL, rin, rout, next.p, true,
              single_chunk ? nullptr
                           : blk0_rings[static_cast<size_t>(2 * j)].buf.p,
              single_chunk ? nullptr
                           : &blk0_rings[static_cast<size_t>(2 * j)].n,
              single_chunk ? nullptr
                           : blk0_rings[static_cast<size_t>(2 * j + 1)].buf.p,
              single_chunk ? nullptr
                           : &blk0_rings[static_cast<size_t>(2 * j + 1)].n,
              0))
        return false;
      std::swap(cur, next);
    }
    // block0 upsample3d (spatial 2x + temporal interleave).
    const std::string base0 =
        "decoder.upsamples.0.upsamples." + std::to_string(mult);
    int64_t T0 = 0;
    bool skipped = false;
    if (!upsample3d(st, err, base0, cur.p, 1, HL, WL, c_low1,
                    single_chunk ? nullptr : res0_ring.buf.p,
                    res0_ring.buf.bytes, res0_ring.fe, &res0_ring.n,
                    &res0_state, st->ws_tr_out, &T0, &skipped))
      return false;
    const void* spatial_src = skipped ? cur.p : st->ws_tr_out.p;
    if (!x1_s2.alloc(static_cast<size_t>(T0) * res_out0 * (2 * HL) *
                         (2 * WL) * 2,
                     err))
      return false;
    if (!conv_up2x(st, err, spatial_src, T0, c_low1, HL, WL, 0, 0, HL, WL,
                   base0 + ".resample.1.weight", base0 + ".resample.1.bias",
                   res_out0, x1_s2.p, 2 * HL, 2 * WL, 0, 0))
      return false;
    if (net.skip_add &&
        !cv::dupup3d_add(x1_s2.p, block0_in.p, 1, c_low0, HL, WL, 0, 0,
                         res_out0, T0, 2 * HL, 2 * WL, 0, 0, 2, 2,
                         first_chunk ? 1 : 0)) {
      *err = std::string("wan_vae_cuda: block0 dupup: ") + cv::last_error();
      return false;
    }
    const int64_t T1_all = first_chunk ? 1 : 4;

    for (size_t ti = 0; ti < host_tiles.size(); ++ti) {
      HostTile& ht = host_tiles[ti];
      const TileGeom& g = ht.g;

      // ---------------- block1: c_low1 -> c_dec2 at S2 -> S4 ----------------
      DevBuf& b2_in = st->ws_b2_in;
      {
        StageRings r1;
        if (!load_stage_rings(st, err, ht, spec.b1_ch, g.rs2.area(),
                              ht.b1_rb, ht.b1_rb_n, ht.b1_rb_dev,
                              ht.b1_rb_dev_n, r1))
          return false;
        DevBuf& crop_in = st->ws_crop;
        if (!crop_in.alloc(
                static_cast<size_t>(T0) * res_out0 * g.rs2.area() * 2, err))
          return false;
        if (!cv::crop_half(x1_s2.p, crop_in.p, T0, res_out0, 2 * HL, 2 * WL,
                           g.rs2.r0, g.rs2.c0, g.rs2.h(), g.rs2.w())) {
          *err = std::string("wan_vae_cuda: block1 crop: ") + cv::last_error();
          return false;
        }
        DevBuf& pingA = st->ws_ping_a;
        DevBuf& pingB = st->ws_ping_b;
        const int64_t b1_in_c = vae_layout::dec_stage_in(net, 1);
        const int64_t b1_max_c = std::max(b1_in_c, net.dec_dims[2]);
        const size_t b1_bytes =
            static_cast<size_t>(T0) * b1_max_c * g.rs2.area() * 2;
        if (!pingA.alloc(b1_bytes, err)) return false;
        if (!pingB.alloc(b1_bytes, err)) return false;
        const void* src = crop_in.p;
        int out_idx = 0;
        for (int64_t j = 0; j < mult; ++j) {
          const int64_t rin = (j == 0) ? b1_in_c : net.dec_dims[2];
          const int64_t rout = net.dec_dims[2];
          const std::string rb = "decoder.upsamples.1.upsamples." +
                                 std::to_string(j);
          DevBuf* dst = (out_idx == 0) ? &pingA : &pingB;
          if (!residual_block(st, err, rb, src, T0, g.rs2.h(), g.rs2.w(), rin,
                              rout, dst->p, true,
                              r1.bufs[static_cast<size_t>(2 * j)],
                              &r1.n[static_cast<size_t>(2 * j)],
                              r1.bufs[static_cast<size_t>(2 * j + 1)],
                              &r1.n[static_cast<size_t>(2 * j + 1)], 0))
            return false;
          src = dst->p;
          out_idx ^= 1;
        }
        if (!save_stage_rings(st, err, ht, ht.b1_rb, ht.b1_rb_n,
                              ht.b1_rb_dev_n, r1))
          return false;
        r1.bufs.clear();
        r1.fe.clear();
        r1.n.clear();
        // Crop block1 output to ns2.
        DevBuf& ns2_buf = st->ws_ns2;
        if (!ns2_buf.alloc(
                static_cast<size_t>(T0) * net.dec_dims[2] * g.ns2.area() * 2,
                err))
          return false;
        if (!cv::crop_half(src, ns2_buf.p, T0, net.dec_dims[2], g.rs2.h(),
                           g.rs2.w(), g.ns2.r0 - g.rs2.r0,
                           g.ns2.c0 - g.rs2.c0, g.ns2.h(), g.ns2.w())) {
          *err = std::string("wan_vae_cuda: ns2 crop: ") + cv::last_error();
          return false;
        }
        // Resample ring swap (host <-> device) or device-resident ring.
        const int64_t res_fe = spec.b1_res_ch * g.ns2.area();
        void* res_ptr = nullptr;
        int res_n = 0;
        int res_state = 0;
        if (ht.device_rings) {
          res_ptr = ht.b1_res_dev.p;
          res_n = ht.b1_res_dev_n;
          res_state = ht.b1_res_dev_state;
        } else {
          if (!st->ws_res_ring.alloc(static_cast<size_t>(2 * res_fe) * 2, err))
            return false;
          res_ptr = st->ws_res_ring.p;
          res_n = ht.b1_res_n;
          res_state = ht.b1_res_state;
          if (res_state == 2 && res_n > 0) {
            if (!cv::upload(res_ptr, ht.b1_res.data(),
                            static_cast<size_t>(res_n) * res_fe * 2)) {
              *err = std::string("wan_vae_cuda: resample ring upload: ") +
                     cv::last_error();
              return false;
            }
          }
        }
        const std::string base1 =
            "decoder.upsamples.1.upsamples." + std::to_string(mult);
        int64_t T1 = 0;
        bool b1_skipped = false;
        if (!upsample3d(st, err, base1, ns2_buf.p, T0, g.ns2.h(), g.ns2.w(),
                        net.dec_dims[2], res_ptr,
                        static_cast<size_t>(2 * res_fe) * 2, res_fe, &res_n,
                        &res_state, st->ws_tr_out, &T1, &b1_skipped))
          return false;
        if (ht.device_rings) {
          ht.b1_res_dev_n = res_n;
          ht.b1_res_dev_state = res_state;
        } else {
          ht.b1_res_n = res_n;
          ht.b1_res_state = res_state;
          if (res_n > 0) {
            if (!cv::download(ht.b1_res.data(), res_ptr,
                              static_cast<size_t>(res_n) * res_fe * 2)) {
              *err = std::string("wan_vae_cuda: resample ring download: ") +
                     cv::last_error();
              return false;
            }
          }
        }
        if (T1 != T1_all) {
          *err = "wan_vae_cuda: inconsistent tile time frame count";
          return false;
        }
        const void* sp_src = b1_skipped ? ns2_buf.p : st->ws_tr_out.p;
        if (!b2_in.alloc(
                static_cast<size_t>(T1) * res_out1 * g.r4.area() * 2, err))
          return false;
        if (!conv_up2x(st, err, sp_src, T1, net.dec_dims[2], g.ns2.h(),
                       g.ns2.w(), g.ns2.r0, g.ns2.c0, 2 * HL, 2 * WL,
                       base1 + ".resample.1.weight",
                       base1 + ".resample.1.bias", res_out1, b2_in.p,
                       g.r4.h(), g.r4.w(), g.r4.r0, g.r4.c0))
          return false;
        if (net.skip_add &&
            !cv::dupup3d_add(b2_in.p, x1_s2.p, T0, res_out0, 2 * HL, 2 * WL,
                             0, 0, res_out1, T1, g.r4.h(), g.r4.w(),
                             g.r4.r0, g.r4.c0, 2, 2, first_chunk ? 1 : 0)) {
          *err = std::string("wan_vae_cuda: block1 dupup: ") +
                 cv::last_error();
          return false;
        }
      }

      // ---------------- block2: c_dec2 -> c_dec3 at S4 -> S8 ----------------
      DevBuf& b3_in = st->ws_b3_in;
      {
        StageRings r2;
        if (!load_stage_rings(st, err, ht, spec.b2_ch, g.r4.area(),
                              ht.b2_rb, ht.b2_rb_n, ht.b2_rb_dev,
                              ht.b2_rb_dev_n, r2))
          return false;
        DevBuf& pingA = st->ws_ping_a;
        DevBuf& pingB = st->ws_ping_b;
        const int64_t b2_in_c = vae_layout::dec_stage_in(net, 2);
        const int64_t b2_max_c = std::max(b2_in_c, net.dec_dims[3]);
        const size_t b2_bytes =
            static_cast<size_t>(T1_all) * b2_max_c * g.r4.area() * 2;
        if (!pingA.alloc(b2_bytes, err)) return false;
        if (!pingB.alloc(b2_bytes, err)) return false;
        const void* src = b2_in.p;
        int out_idx = 0;
        for (int64_t j = 0; j < mult; ++j) {
          const int64_t rin = (j == 0) ? b2_in_c : net.dec_dims[3];
          const int64_t rout = net.dec_dims[3];
          const std::string rb = "decoder.upsamples.2.upsamples." +
                                 std::to_string(j);
          DevBuf* dst = (out_idx == 0) ? &pingA : &pingB;
          if (!residual_block(st, err, rb, src, T1_all, g.r4.h(), g.r4.w(),
                              rin, rout, dst->p, true,
                              r2.bufs[static_cast<size_t>(2 * j)],
                              &r2.n[static_cast<size_t>(2 * j)],
                              r2.bufs[static_cast<size_t>(2 * j + 1)],
                              &r2.n[static_cast<size_t>(2 * j + 1)], 0))
            return false;
          src = dst->p;
          out_idx ^= 1;
        }
        if (!save_stage_rings(st, err, ht, ht.b2_rb, ht.b2_rb_n,
                              ht.b2_rb_dev_n, r2))
          return false;
        r2.bufs.clear();
        r2.fe.clear();
        r2.n.clear();
        const std::string base2 =
            "decoder.upsamples.2.upsamples." + std::to_string(mult);
        if (!b3_in.alloc(
                static_cast<size_t>(T1_all) * res_out2 * g.r8.area() * 2,
                err))
          return false;
        if (!conv_up2x(st, err, src, T1_all, net.dec_dims[3], g.r4.h(),
                       g.r4.w(), g.r4.r0, g.r4.c0, 4 * HL, 4 * WL,
                       base2 + ".resample.1.weight",
                       base2 + ".resample.1.bias", res_out2, b3_in.p,
                       g.r8.h(), g.r8.w(), g.r8.r0, g.r8.c0))
          return false;
        if (net.skip_add &&
            !cv::dupup3d_add(b3_in.p, b2_in.p, T1_all, res_out1,
                             g.r4.h(), g.r4.w(), g.r4.r0, g.r4.c0,
                             res_out2, T1_all, g.r8.h(), g.r8.w(),
                             g.r8.r0, g.r8.c0, 1, 2, 0)) {
          *err = std::string("wan_vae_cuda: block2 dupup: ") +
                 cv::last_error();
          return false;
        }
      }

      // ---------------- block3 + head at S8 ----------------
      {
        StageRings r3;
        if (!load_stage_rings(st, err, ht, spec.b3_ch, g.r8.area(),
                              ht.b3_rb, ht.b3_rb_n, ht.b3_rb_dev,
                              ht.b3_rb_dev_n, r3))
          return false;
        DevBuf& pingA = st->ws_ping_a;
        DevBuf& pingB = st->ws_ping_b;
        const int64_t b3_in_c = vae_layout::dec_stage_in(net, 3);
        const int64_t b3_max_c = std::max(b3_in_c, net.dec_dims[4]);
        const size_t b3_bytes =
            static_cast<size_t>(T1_all) * b3_max_c * g.r8.area() * 2;
        if (!pingA.alloc(b3_bytes, err)) return false;
        if (!pingB.alloc(b3_bytes, err)) return false;
        const void* src = b3_in.p;
        int out_idx = 0;
        for (int64_t j = 0; j < mult; ++j) {
          const int64_t rin = (j == 0) ? b3_in_c : net.dec_dims[4];
          const int64_t rout = net.dec_dims[4];
          const std::string rb = "decoder.upsamples.3.upsamples." +
                                 std::to_string(j);
          DevBuf* dst = (out_idx == 0) ? &pingA : &pingB;
          if (!residual_block(st, err, rb, src, T1_all, g.r8.h(), g.r8.w(),
                              rin, rout, dst->p, true,
                              r3.bufs[static_cast<size_t>(2 * j)],
                              &r3.n[static_cast<size_t>(2 * j)],
                              r3.bufs[static_cast<size_t>(2 * j + 1)],
                              &r3.n[static_cast<size_t>(2 * j + 1)], 0))
            return false;
          src = dst->p;
          out_idx ^= 1;
        }
        DevBuf* hbuf = (out_idx == 0) ? &pingA : &pingB;
        const void* head_g = stream_tensor(st, "decoder.head.0.gamma", err);
        if (!head_g) return false;
        if (!cv::rmsnorm(src, head_g, hbuf->p, T1_all, net.dec_dims[4],
                         g.r8.area(), 1)) {
          *err = std::string("wan_vae_cuda: head rmsnorm: ") +
                 cv::last_error();
          return false;
        }
        DevBuf& head_out = st->ws_head_out;
        if (!head_out.alloc(
                static_cast<size_t>(T1_all) * net.dec_out_ch * g.r8.area() *
                    2,
                err))
          return false;
        const size_t head_slot = spec.b3_ch.size() - 1;
        if (!ring_conv(st, err, hbuf->p, T1_all, g.r8.h(), g.r8.w(),
                       r3.bufs[head_slot], r3.fe[head_slot],
                       &r3.n[head_slot], 3, 3, 3, 1, 1,
                       "decoder.head.2.weight", "decoder.head.2.bias",
                       net.dec_out_ch, net.dec_dims[4], head_out.p, g.r8.h(),
                       g.r8.w()))
          return false;
        if (!save_stage_rings(st, err, ht, ht.b3_rb, ht.b3_rb_n,
                              ht.b3_rb_dev_n, r3))
          return false;
        r3.bufs.clear();
        r3.fe.clear();
        r3.n.clear();
        // Download head output and unpatchify the tile interior.
        const size_t head_elems =
            static_cast<size_t>(T1_all) * net.dec_out_ch * g.r8.area();
        std::vector<float> head_host(head_elems);
        if (!cv::download_to_f32(head_host.data(), head_out.p, head_elems)) {
          *err = std::string("wan_vae_cuda: head download: ") +
                 cv::last_error();
          return false;
        }
        const int64_t lr0 = 8 * g.gr0 - g.r8.r0;
        const int64_t lc0 = 8 * g.gc0 - g.r8.c0;
        const int64_t ih = 8 * (g.gr1 - g.gr0);
        const int64_t iw = 8 * (g.gc1 - g.gc0);
        const int64_t H8 = g.r8.h(), W8 = g.r8.w();
        for (int64_t tc = 0; tc < T1_all; ++tc) {
          const int64_t fo = next_frame + tc;
          const float* hf =
              head_host.data() +
              static_cast<size_t>(tc) * net.dec_out_ch * g.r8.area();
          if (patch == 2) {
            for (int64_t c = 0; c < 3; ++c) {
              for (int64_t q = 0; q < 2; ++q) {
                for (int64_t r = 0; r < 2; ++r) {
                  const int64_t ch = 4 * c + 2 * r + q;
                  const float* sch =
                      hf + static_cast<size_t>(ch) * g.r8.area();
                  float* dst_ch =
                      out.data() + static_cast<size_t>(c) * F * Hout * Wout;
                  for (int64_t ll = 0; ll < ih; ++ll) {
                    const int64_t hh = 8 * g.gr0 + ll;
                    const int64_t row = 2 * hh + q;
                    const float* srow =
                        sch + static_cast<size_t>(lr0 + ll) * W8;
                    float* drow =
                        dst_ch + (static_cast<size_t>(fo) * Hout + row) * Wout;
                    for (int64_t lc = 0; lc < iw; ++lc) {
                      const int64_t ww = 8 * g.gc0 + lc;
                      const int64_t col = 2 * ww + r;
                      float v = srow[lc0 + lc];
                      if (v > 1.f) v = 1.f;
                      if (v < -1.f) v = -1.f;
                      drow[col] = v;
                    }
                  }
                }
              }
            }
          } else {
            for (int64_t c = 0; c < 3; ++c) {
              const float* sch = hf + static_cast<size_t>(c) * g.r8.area();
              float* dst_ch =
                  out.data() + static_cast<size_t>(c) * F * Hout * Wout;
              for (int64_t ll = 0; ll < ih; ++ll) {
                const int64_t row = 8 * g.gr0 + ll;
                const float* srow =
                    sch + static_cast<size_t>(lr0 + ll) * W8;
                float* drow =
                    dst_ch + (static_cast<size_t>(fo) * Hout + row) * Wout;
                for (int64_t lc = 0; lc < iw; ++lc) {
                  const int64_t col = 8 * g.gc0 + lc;
                  float v = srow[lc0 + lc];
                  if (v > 1.f) v = 1.f;
                  if (v < -1.f) v = -1.f;
                  drow[col] = v;
                }
              }
            }
          }
        }
      }
    }
    next_frame += T1_all;
    st->note_peak();
  }

  st->note_peak();
  stats.tile_count = static_cast<int64_t>(host_tiles.size());
  stats.tile_frames = next_frame;
  stats.peak_device_bytes = static_cast<int64_t>(st->peak_report());
  av::aten_vae_release_cached_memory();
  return true;
}

// ---------------------------------------------------------------- encode

bool encode_impl(CudaVaeState* st, std::span<const float> image,
                 int64_t height, int64_t width, std::span<float> mu,
                 WanVaeStats& stats, std::string* err) {
  const vae_layout::Network& net = st->net;
  if (net.nb != 4) {
    *err = "wan_vae_cuda: encoder layout requires 4 down-blocks";
    return false;
  }
  const int64_t z_dim = net.z_dim;
  const int64_t patch = net.patch;
  const int64_t h2 = height / patch, w2 = width / patch;
  if (mu.size() != static_cast<size_t>(z_dim) * (height / (8 * patch)) *
                       (width / (8 * patch))) {
    *err = "wan_vae_cuda: encode mu size mismatch";
    return false;
  }
  av::aten_vae_release_cached_memory();
  st->peak_device = cv::device_used_bytes();

  DevBuf x_in;
  if (patch == 2) {
    // Patchify the image on the host.
    const size_t patch_n = static_cast<size_t>(12) * h2 * w2;
    std::vector<float> patch_f32(patch_n);
    for (int64_t c = 0; c < 3; ++c) {
      for (int64_t q = 0; q < 2; ++q) {
        for (int64_t r = 0; r < 2; ++r) {
          const int64_t ch = 4 * c + 2 * r + q;
          float* dst = patch_f32.data() + static_cast<size_t>(ch) * h2 * w2;
          for (int64_t h = 0; h < h2; ++h) {
            for (int64_t w = 0; w < w2; ++w) {
              dst[h * w2 + w] =
                  image[(c * height + (2 * h + q)) * width + (2 * w + r)];
            }
          }
        }
      }
    }
    if (!x_in.alloc(patch_n * 2, err)) return false;
    if (!cv::upload_from_f32(x_in.p, patch_f32.data(), patch_n)) {
      *err = std::string("wan_vae_cuda: patch upload: ") + cv::last_error();
      return false;
    }
  } else {
    const size_t patch_n = static_cast<size_t>(3) * h2 * w2;
    if (!x_in.alloc(patch_n * 2, err)) return false;
    if (!cv::upload_from_f32(x_in.p, image.data(), patch_n)) {
      *err = std::string("wan_vae_cuda: image upload: ") + cv::last_error();
      return false;
    }
  }
  // Buffer capacities.
  int64_t max_elems = net.enc_dims[0] * h2 * w2;
  {
    int64_t hh = h2, ww = w2;
    for (int64_t i = 0; i < net.nb; ++i) {
      const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
      max_elems = std::max(max_elems,
                           std::max(in * hh * ww, out * hh * ww));
      if (i != net.nb - 1) {
        hh /= 2;
        ww /= 2;
        max_elems = std::max(max_elems, out * hh * ww);
      }
    }
    max_elems = std::max(max_elems, net.enc_dims[net.nb] * hh * ww);
  }
  DevBuf cur, next, x_copy, avg;
  if (!cur.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
  if (!next.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
  if (net.skip_add) {
    if (!x_copy.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
    if (!avg.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
  }
  st->note_peak();

  int64_t H = h2, W = w2;
  // encoder.conv1 (causal 3x3x3, prefix 2).
  if (!conv_gemm(st, err, x_in.p, 1, H, W, nullptr, 0, 2, 3, 3, 3, 1, 1, 1, 1,
                 "encoder.conv1.weight", "encoder.conv1.bias", net.enc_dims[0],
                 net.enc_ch_in, cur.p, H, W))
    return false;
  x_in.reset();
  for (int64_t i = 0; i < net.nb; ++i) {
    const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
    const bool down_flag = (i != net.nb - 1);
    // Save pre-stage activation for the avgdown shortcut.
    if (net.skip_add &&
        !cv::copy_half(x_copy.p, cur.p,
                       static_cast<size_t>(in) * H * W)) {
      *err = std::string("wan_vae_cuda: enc shortcut copy: ") +
             cv::last_error();
      return false;
    }
    for (int64_t j = 0; j < net.num_res_blocks; ++j) {
      const int64_t rin = (j == 0) ? in : out;
      const std::string rb = "encoder.downsamples." + std::to_string(i) +
                             ".downsamples." + std::to_string(j);
      if (!residual_block(st, err, rb, cur.p, 1, H, W, rin, out, next.p,
                          false, nullptr, nullptr, nullptr, nullptr, 2))
        return false;
      std::swap(cur, next);
    }
    if (down_flag) {
      const std::string base = "encoder.downsamples." + std::to_string(i) +
                               ".downsamples." +
                               std::to_string(net.num_res_blocks);
      const int64_t nh = H / 2, nw = W / 2;
      if (!conv_gemm(st, err, cur.p, 1, H, W, nullptr, 0, 0, 1, 3, 3, 2, 2, 0,
                     0, base + ".resample.1.weight", base + ".resample.1.bias",
                     out, out, next.p, nh, nw))
        return false;
      std::swap(cur, next);
      H = nh;
      W = nw;
    }
    if (net.skip_add) {
      const int64_t ft = net.t_down[i] ? 2 : 1;
      const int64_t fs = down_flag ? 2 : 1;
      const int64_t xc_h = H * fs, xc_w = W * fs;  // pre-downsample shape
      if (!cv::avgdown3d(x_copy.p, avg.p, in, out, 1, xc_h, xc_w, ft, fs)) {
        *err = std::string("wan_vae_cuda: avgdown3d: ") + cv::last_error();
        return false;
      }
      if (!cv::add_inplace(cur.p, avg.p, static_cast<size_t>(out) * H * W)) {
        *err = std::string("wan_vae_cuda: enc avg add: ") + cv::last_error();
        return false;
      }
    }
  }
  x_copy.reset();
  avg.reset();
  const int64_t C = net.enc_dims[net.nb];
  if (!residual_block(st, err, "encoder.middle.0", cur.p, 1, H, W, C, C,
                      next.p, false, nullptr, nullptr, nullptr, nullptr, 2))
    return false;
  std::swap(cur, next);
  if (!attention_run(st, err, "encoder.middle.1", cur.p, C, H, W))
    return false;
  if (!residual_block(st, err, "encoder.middle.2", cur.p, 1, H, W, C, C,
                      next.p, false, nullptr, nullptr, nullptr, nullptr, 2))
    return false;
  std::swap(cur, next);
  const void* head_g = stream_tensor(st, "encoder.head.0.gamma", err);
  if (!head_g) return false;
  if (!cv::rmsnorm(cur.p, head_g, next.p, 1, C, H * W, 1)) {
    *err = std::string("wan_vae_cuda: enc head rmsnorm: ") + cv::last_error();
    return false;
  }
  if (!conv_gemm(st, err, next.p, 1, H, W, nullptr, 0, 2, 3, 3, 3, 1, 1, 1, 1,
                 "encoder.head.2.weight", "encoder.head.2.bias",
                 net.enc_out_ch, C, cur.p, H, W))
    return false;
  if (!conv_gemm(st, err, cur.p, 1, H, W, nullptr, 0, 0, 1, 1, 1, 1, 1, 0, 0,
                 "conv1.weight", "conv1.bias", net.enc_out_ch, net.enc_out_ch,
                 next.p, H, W))
    return false;
  const size_t hw = static_cast<size_t>(H) * W;
  std::vector<float> c1(static_cast<size_t>(net.enc_out_ch) * hw);
  if (!cv::download_to_f32(c1.data(), next.p,
                           static_cast<size_t>(net.enc_out_ch) * hw)) {
    *err = std::string("wan_vae_cuda: enc download: ") + cv::last_error();
    return false;
  }
  for (int64_t c = 0; c < z_dim; ++c) {
    const float mean = st->mean[static_cast<size_t>(c)];
    const float stdv = st->stdv[static_cast<size_t>(c)];
    const float* src = c1.data() + static_cast<size_t>(c) * hw;
    float* dst = mu.data() + static_cast<size_t>(c) * hw;
    for (size_t p = 0; p < hw; ++p) dst[p] = (src[p] - mean) / stdv;
  }
  st->note_peak();
  stats.tile_count = 1;
  stats.tile_frames = 1;
  stats.peak_device_bytes = static_cast<int64_t>(st->peak_report());
  av::aten_vae_release_cached_memory();
  return true;
}

bool encode_video_impl(CudaVaeState* st, std::span<const float> video,
                       int64_t frames, int64_t height, int64_t width,
                       std::span<float> mu, WanVaeStats& stats,
                       std::string* err) {
  const vae_layout::Network& net = st->net;
  if (net.patch != 1) {
    *err = "wan_vae_cuda: encode_video requires the patch-1 encoder";
    return false;
  }
  if (net.nb != 4) {
    *err = "wan_vae_cuda: encoder layout requires 4 down-blocks";
    return false;
  }
  if (net.skip_add) {
    *err = "wan_vae_cuda: encode_video does not support skip_add";
    return false;
  }
  if (frames < 1 || (frames - 1) % 4 != 0) {
    *err = "wan_vae_cuda: video frames must be >= 1 and 1 mod 4";
    return false;
  }
  if (height <= 0 || width <= 0 || height % 8 != 0 || width % 8 != 0) {
    *err = "wan_vae_cuda: encode_video height/width must be multiples of 8";
    return false;
  }
  const int64_t z_dim = net.z_dim;
  const int64_t f_lat = 1 + (frames - 1) / 4;
  const int64_t hl = height / 8, wl = width / 8;
  const int64_t hw_out = hl * wl;
  if (static_cast<int64_t>(video.size()) != 3 * frames * height * width) {
    *err = "wan_vae_cuda: encode_video video size mismatch";
    return false;
  }
  if (mu.size() != static_cast<size_t>(z_dim) * f_lat * hw_out) {
    *err = "wan_vae_cuda: encode_video mu size mismatch";
    return false;
  }
  av::aten_vae_release_cached_memory();
  st->peak_device = cv::device_used_bytes();

  const int64_t nb = net.nb;
  const int64_t nrb = net.num_res_blocks;
  // Persistent feature-cache rings (the reference keeps one cache list
  // across all temporal chunks).
  DevBuf conv1_ring, head_ring;
  int conv1_n = 0, head_n = 0;
  std::vector<std::vector<DevBuf>> ring2(nb), ring6(nb);
  std::vector<std::vector<int>> ring2_n(nb), ring6_n(nb);
  std::vector<DevBuf> down_cache(nb);
  std::vector<int> down_n(nb, 0);
  DevBuf mid0_r2, mid0_r6, mid2_r2, mid2_r6;
  int mid0_n2 = 0, mid0_n6 = 0, mid2_n2 = 0, mid2_n6 = 0;
  {
    int64_t hh = height, ww = width;
    int64_t Tc = 4;
    int64_t max_elems = 0;
    for (int64_t i = 0; i < nb; ++i) {
      const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
      const bool down_flag = i != nb - 1;
      max_elems = std::max(max_elems, std::max(in, out) * Tc * hh * ww);
      ring2[i].resize(nrb);
      ring6[i].resize(nrb);
      ring2_n[i].assign(nrb, 0);
      ring6_n[i].assign(nrb, 0);
      const int64_t hw = hh * ww;
      for (int64_t j = 0; j < nrb; ++j) {
        const int64_t cap_in = std::max(in, out);
        if (!ring2[i][j].alloc(static_cast<size_t>(2) * cap_in * hw * 2, err))
          return false;
        if (!ring6[i][j].alloc(static_cast<size_t>(2) * out * hw * 2, err))
          return false;
      }
      if (down_flag) {
        const int64_t nh = hh / 2, nw = ww / 2;
        max_elems = std::max(max_elems, out * Tc * nh * nw);
        if (net.t_down[i]) {
          if (!down_cache[i].alloc(static_cast<size_t>(out) * nh * nw * 2,
                                   err))
            return false;
          Tc = (Tc + 1 - 3) / 2 + 1;
        }
        hh = nh;
        ww = nw;
      }
    }
    if (hh != hl || ww != wl) {
      *err = "wan_vae_cuda: encode_video encoder geometry mismatch";
      return false;
    }
    const int64_t C = net.enc_dims[nb];
    max_elems = std::max(max_elems, C * hl * wl);
    if (!conv1_ring.alloc(static_cast<size_t>(2) * net.enc_dims[0] * height *
                              width * 2,
                          err))
      return false;
    if (!mid0_r2.alloc(static_cast<size_t>(2) * C * hl * wl * 2, err))
      return false;
    if (!mid0_r6.alloc(static_cast<size_t>(2) * C * hl * wl * 2, err))
      return false;
    if (!mid2_r2.alloc(static_cast<size_t>(2) * C * hl * wl * 2, err))
      return false;
    if (!mid2_r6.alloc(static_cast<size_t>(2) * C * hl * wl * 2, err))
      return false;
    if (!head_ring.alloc(static_cast<size_t>(2) * C * hl * wl * 2, err))
      return false;
    DevBuf cur, next, x_chunk;
    if (!cur.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
    if (!next.alloc(static_cast<size_t>(max_elems) * 2, err)) return false;
    const size_t chunk_max = static_cast<size_t>(3) * 4 * height * width;
    if (!x_chunk.alloc(chunk_max * 2, err)) return false;
    st->note_peak();

    const int64_t plane = height * width;
    std::vector<float> chunk_buf(static_cast<size_t>(3) * 4 * plane);
    for (int64_t chunk = 0; chunk < f_lat; ++chunk) {
      const int64_t start = chunk == 0 ? 0 : 1 + 4 * (chunk - 1);
      const int64_t tlen = chunk == 0 ? 1 : 4;
      for (int64_t t = 0; t < tlen; ++t) {
        for (int64_t c = 0; c < 3; ++c) {
          const float* src = video.data() +
                             (static_cast<size_t>(c) * frames +
                              static_cast<size_t>(start + t)) *
                                 plane;
          std::copy(src, src + plane,
                    chunk_buf.data() + (static_cast<size_t>(t) * 3 + c) * plane);
        }
      }
      if (!cv::upload_from_f32(x_chunk.p, chunk_buf.data(),
                               static_cast<size_t>(tlen) * 3 * plane)) {
        *err = std::string("wan_vae_cuda: encode_video upload: ") +
               cv::last_error();
        return false;
      }
      int64_t H = height, W = width;
      if (!ring_conv(st, err, x_chunk.p, tlen, H, W, conv1_ring.p,
                     static_cast<int64_t>(net.enc_ch_in) * H * W, &conv1_n,
                     3, 3, 3, 1, 1, "encoder.conv1.weight",
                     "encoder.conv1.bias", net.enc_dims[0], net.enc_ch_in,
                     cur.p, H, W))
        return false;
      int64_t T = tlen;
      for (int64_t i = 0; i < nb; ++i) {
        const int64_t in = net.enc_dims[i], out = net.enc_dims[i + 1];
        const bool down_flag = i != nb - 1;
        for (int64_t j = 0; j < nrb; ++j) {
          const int64_t rin = (j == 0) ? in : out;
          const std::string rb = "encoder.downsamples." + std::to_string(i) +
                                 ".downsamples." + std::to_string(j);
          if (!residual_block(st, err, rb, cur.p, T, H, W, rin, out, next.p,
                              true, ring2[i][j].p, &ring2_n[i][j],
                              ring6[i][j].p, &ring6_n[i][j], 0))
            return false;
          std::swap(cur, next);
        }
        if (down_flag) {
          const std::string base = "encoder.downsamples." + std::to_string(i) +
                                   ".downsamples." + std::to_string(nrb);
          const int64_t nh = H / 2, nw = W / 2;
          if (!conv_gemm(st, err, cur.p, T, H, W, nullptr, 0, 0, 1, 3, 3, 2, 2,
                         0, 0, base + ".resample.1.weight",
                         base + ".resample.1.bias", out, out, next.p, nh, nw))
            return false;
          std::swap(cur, next);
          H = nh;
          W = nw;
          if (net.t_down[i]) {
            const size_t hw = static_cast<size_t>(H) * W;
            if (down_n[i] == 0) {
              if (!cv::copy_half(down_cache[i].p, cur.p,
                                 static_cast<size_t>(out) * hw)) {
                *err = std::string("wan_vae_cuda: resample3d cache: ") +
                       cv::last_error();
                return false;
              }
              down_n[i] = 1;
            } else {
              const int64_t out_t = (T + 1 - 3) / 2 + 1;
              if (!conv_gemm(st, err, cur.p, T, H, W, down_cache[i].p, 1, 0, 3,
                             1, 1, 1, 1, 0, 0, base + ".time_conv.weight",
                             base + ".time_conv.bias", out, out, next.p, H, W,
                             2, out_t))
                return false;
              const uint16_t* last = static_cast<const uint16_t*>(cur.p) +
                                     static_cast<size_t>(T - 1) * out * hw;
              if (!cv::copy_half(down_cache[i].p, last,
                                 static_cast<size_t>(out) * hw)) {
                *err = std::string("wan_vae_cuda: resample3d cache: ") +
                       cv::last_error();
                return false;
              }
              std::swap(cur, next);
              T = out_t;
            }
          }
        }
      }
      const int64_t C = net.enc_dims[nb];
      if (!residual_block(st, err, "encoder.middle.0", cur.p, T, H, W, C, C,
                          next.p, true, mid0_r2.p, &mid0_n2, mid0_r6.p,
                          &mid0_n6, 0))
        return false;
      std::swap(cur, next);
      for (int64_t t = 0; t < T; ++t) {
        void* fp = static_cast<uint16_t*>(cur.p) +
                   static_cast<size_t>(t) * C * H * W;
        if (!attention_run(st, err, "encoder.middle.1", fp, C, H, W))
          return false;
      }
      if (!residual_block(st, err, "encoder.middle.2", cur.p, T, H, W, C, C,
                          next.p, true, mid2_r2.p, &mid2_n2, mid2_r6.p,
                          &mid2_n6, 0))
        return false;
      std::swap(cur, next);
      const void* head_g = stream_tensor(st, "encoder.head.0.gamma", err);
      if (!head_g) return false;
      if (!cv::rmsnorm(cur.p, head_g, next.p, T, C, H * W, 1)) {
        *err = std::string("wan_vae_cuda: enc head rmsnorm: ") +
               cv::last_error();
        return false;
      }
      if (!ring_conv(st, err, next.p, T, H, W, head_ring.p, C * H * W,
                     &head_n, 3, 3, 3, 1, 1, "encoder.head.2.weight",
                     "encoder.head.2.bias", net.enc_out_ch, C, cur.p, H, W))
        return false;
      if (!conv_gemm(st, err, cur.p, T, H, W, nullptr, 0, 0, 1, 1, 1, 1, 1, 0,
                     0, "conv1.weight", "conv1.bias", net.enc_out_ch,
                     net.enc_out_ch, next.p, H, W))
        return false;
      if (T != 1 || H != hl || W != wl) {
        *err = "wan_vae_cuda: encode_video chunk produced unexpected shape";
        return false;
      }
      const size_t hw = static_cast<size_t>(H) * W;
      std::vector<float> c1(static_cast<size_t>(net.enc_out_ch) * hw);
      if (!cv::download_to_f32(c1.data(), next.p,
                               static_cast<size_t>(net.enc_out_ch) * hw)) {
        *err = std::string("wan_vae_cuda: encode_video download: ") +
               cv::last_error();
        return false;
      }
      for (int64_t c = 0; c < z_dim; ++c) {
        const float mean = st->mean[static_cast<size_t>(c)];
        const float stdv = st->stdv[static_cast<size_t>(c)];
        const float* src = c1.data() + static_cast<size_t>(c) * hw;
        float* dst = mu.data() +
                     (static_cast<size_t>(c) * f_lat +
                      static_cast<size_t>(chunk)) *
                         hw;
        for (size_t p = 0; p < hw; ++p) dst[p] = (src[p] - mean) / stdv;
      }
      st->note_peak();
    }
    st->note_peak();
    stats.tile_count = 1;
    stats.tile_frames = frames;
    stats.peak_device_bytes = static_cast<int64_t>(st->peak_report());
    av::aten_vae_release_cached_memory();
    return true;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Boundary entry points
// ---------------------------------------------------------------------------

bool cuda_vae_available() noexcept { return cv::device_available(); }

CudaVaeState* cuda_vae_create(const WanVaeConfig& cfg,
                              const vae_layout::Network& net,
                              const TensorMap& tensors,
                              const std::vector<float>& mean,
                              const std::vector<float>& stdv,
                              std::string* error) {
  auto st = std::make_unique<CudaVaeState>();
  st->cfg = cfg;
  st->net = net;
  st->mean = mean;
  st->stdv = stdv;
  if (net.nb != 4) {
    *error = "wan_vae_cuda: unsupported network depth";
    return nullptr;
  }
  if (net.patch != 1 && net.patch != 2) {
    *error = "wan_vae_cuda: unsupported patch size";
    return nullptr;
  }
  if (static_cast<int64_t>(mean.size()) != net.z_dim ||
      static_cast<int64_t>(stdv.size()) != net.z_dim) {
    *error = "wan_vae_cuda: latent normalization size mismatch";
    return nullptr;
  }
  if (net.t_up.size() < 4 || !net.t_up[0] || !net.t_up[1] || net.t_up[2] ||
      net.t_up[3]) {
    *error = "wan_vae_cuda: unsupported temporal upsample pattern";
    return nullptr;
  }
  const auto specs = vae_layout::required_tensors(net);
  uint64_t total = 0;
  for (const auto& sp : specs) {
    auto it = tensors.find(sp.name);
    if (it == tensors.end()) {
      *error = "wan_vae_cuda: missing tensor '" + sp.name + "'";
      return nullptr;
    }
    if (it->second.shape != sp.shape) {
      *error = "wan_vae_cuda: shape mismatch for '" + sp.name + "'";
      return nullptr;
    }
    int64_t n = 1;
    for (int64_t d : sp.shape) n *= d;
    if (n <= 0) {
      *error = "wan_vae_cuda: empty tensor '" + sp.name + "'";
      return nullptr;
    }
    total += static_cast<uint64_t>(n);
  }
  st->host_f16.resize(static_cast<size_t>(total));
  size_t off = 0;
  size_t max_w = 0, max_s = 0;
  for (const auto& sp : specs) {
    const auto& view = tensors.at(sp.name);
    const size_t n = view.shape.empty() ? 0 : [&] {
      size_t v = 1;
      for (int64_t d : view.shape) v *= static_cast<size_t>(d);
      return v;
    }();
    WinInfo wi;
    wi.off = off;
    wi.numel = n;
    wi.small = ends_with(sp.name, ".bias") || ends_with(sp.name, ".gamma");
    wi.resident = is_resident_name(sp.name);
    cv::host_f32_to_f16(view.data, st->host_f16.data() + off, n);
    off += n;
    if (!wi.resident) {
      if (wi.small) {
        max_s = std::max(max_s, n);
      } else {
        max_w = std::max(max_w, n);
      }
    }
    st->winfo.emplace(sp.name, wi);
  }
  (void)kSmallElems;
  st->stage_w_cap = max_w * 2;
  st->stage_s_cap = max_s * 2;
  st->base_used = cv::device_used_bytes();
  st->peak_device = st->base_used;
  return st.release();
}

void cuda_vae_destroy(CudaVaeState* st) {
  if (!st) return;
  cuda_vae_release_device(st);
  delete st;
}

void cuda_vae_release_device(CudaVaeState* st) {
  if (!st) return;
  st->reset_workspace();
  destroy_pipeline(st);
  st->stage_s.reset();
  st->stage_w.reset();
  st->resident_buf.reset();
  for (auto& [name, wi] : st->winfo) {
    (void)name;
    wi.dev = nullptr;
  }
  st->resident_bytes = 0;
  st->device_ready = false;
  av::aten_vae_release_cached_memory();
}

void cuda_vae_release_workspace(CudaVaeState* st) {
  if (!st) return;
  st->reset_workspace();
  av::aten_vae_release_cached_memory();
}

bool cuda_vae_device_resident(const CudaVaeState* st) noexcept {
  return st && st->device_ready;
}

int64_t cuda_vae_device_weight_bytes(const CudaVaeState* st) noexcept {
  return st ? static_cast<int64_t>(st->resident_bytes) : 0;
}

bool cuda_vae_ensure_device_resident(CudaVaeState* st, std::string* error) {
  if (!st) {
    *error = "wan_vae_cuda: null state";
    return false;
  }
  if (st->device_ready) return true;
  if (st->stage_w_cap > 0 && !st->stage_w.alloc(st->stage_w_cap, error))
    return false;
  if (st->stage_s_cap > 0 && !st->stage_s.alloc(st->stage_s_cap, error))
    return false;
  size_t total = 0;
  for (const auto& [name, wi] : st->winfo) {
    (void)name;
    if (wi.resident) total += align256(wi.numel * 2);
  }
  if (total > 0) {
    if (!st->resident_buf.alloc(total, error)) {
      cuda_vae_release_device(st);
      return false;
    }
    size_t off = 0;
    for (auto& [name, wi] : st->winfo) {
      if (!wi.resident) continue;
      if (!cv::upload(static_cast<char*>(st->resident_buf.p) + off,
                      st->host_f16.data() + wi.off, wi.numel * 2)) {
        *error = "wan_vae_cuda: resident upload '" + name +
                 "': " + cv::last_error();
        cuda_vae_release_device(st);
        return false;
      }
      wi.dev = static_cast<char*>(st->resident_buf.p) + off;
      off += align256(wi.numel * 2);
    }
  }
  st->resident_bytes = total;
  st->device_ready = true;
  // Report workspace peak above the resident weights; the pipeline's stage
  // planner accounts the weight bytes separately via device_weight_bytes().
  st->base_used = cv::device_used_bytes();
  st->peak_device = st->base_used;
  return true;
}

bool cuda_vae_decode(CudaVaeState* st, std::span<const float> latent,
                     int64_t f_lat, int64_t h_lat, int64_t w_lat,
                     std::span<float> out, WanVaeStats& stats,
                     std::string* error) {
  if (!st) {
    *error = "wan_vae_cuda: null state";
    return false;
  }
  if (!st->device_ready) {
    if (!cuda_vae_ensure_device_resident(st, error)) return false;
  }
  return decode_impl(st, latent, f_lat, h_lat, w_lat, out, stats, error);
}

bool cuda_vae_encode(CudaVaeState* st, std::span<const float> image,
                     int64_t height, int64_t width, std::span<float> mu,
                     WanVaeStats& stats, std::string* error) {
  if (!st) {
    *error = "wan_vae_cuda: null state";
    return false;
  }
  if (!st->device_ready) {
    if (!cuda_vae_ensure_device_resident(st, error)) return false;
  }
  return encode_impl(st, image, height, width, mu, stats, error);
}

bool cuda_vae_encode_video(CudaVaeState* st, std::span<const float> video,
                           int64_t frames, int64_t height, int64_t width,
                           std::span<float> mu, WanVaeStats& stats,
                           std::string* error) {
  if (!st) {
    *error = "wan_vae_cuda: null state";
    return false;
  }
  if (!st->device_ready) {
    if (!cuda_vae_ensure_device_resident(st, error)) return false;
  }
  return encode_video_impl(st, video, frames, height, width, mu, stats,
                           error);
}

}  // namespace sonicboom::wan::detail

#endif  // SONICBOOM_USE_CUDA
