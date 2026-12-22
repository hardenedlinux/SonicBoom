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

// Native MMAudio (medium_44k) Foley host orchestrator: checkpoint staging,
// video frame sampling and preprocessing, EPS/flow integration, weight
// folding for the 44 kHz VAE decoder and the BigVGAN v2 vocoder. The GPU work
// lives in mmaudio_kernels.cu. Built without CUDA this TU provides stubs so
// the CPU-only library has no undefined device symbols.

#include <sonicboom/model/mmaudio.h>

#include <sonicboom/model/wan_pth.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mmaudio_tokenizer.h"

#if defined(SONICBOOM_USE_CUDA)
#include "mmaudio_kernels.h"
#endif

namespace sonicboom::mm {

struct Foley::Impl {
  std::filesystem::path dir;
  ClipTokenizer tokenizer;
};

Foley::Foley(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Foley::~Foley() = default;

bool foley_cuda_available() {
#if defined(SONICBOOM_USE_CUDA)
  int count = 0;
  // Avoid pulling cuda_runtime.h into the host TU: check indirectly via a
  // static probe performed in the kernel translation unit.
  extern bool mmaudio_cuda_probe() noexcept;
  (void)count;
  return mmaudio_cuda_probe();
#else
  return false;
#endif
}

std::expected<std::unique_ptr<Foley>, std::string> Foley::load(
    const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  static const char* kRequired[] = {
      "clip/open_clip_pytorch_model.bin",
      "clip/bpe_simple_vocab_16e6.txt",
      "ext_weights/v1-44.pth",
      "ext_weights/synchformer_state_dict.pth",
      "weights/mmaudio_medium_44k.pth",
      "vocoder/bigvgan_generator.pt",
      "vocoder/config.json",
  };
  std::error_code ec;
  for (const char* rel : kRequired) {
    if (!fs::is_regular_file(dir / rel, ec)) {
      return std::unexpected("foley: missing model file " +
                             (dir / rel).string());
    }
  }
  auto tok = ClipTokenizer::load(dir / "clip/bpe_simple_vocab_16e6.txt");
  if (!tok) return std::unexpected("foley: " + tok.error());
  auto impl = std::make_unique<Impl>();
  impl->dir = dir;
  impl->tokenizer = std::move(*tok);
  return std::unique_ptr<Foley>(new Foley(std::move(impl)));
}

#if defined(SONICBOOM_USE_CUDA)
namespace {

using wan::PthArchive;
using wan::PthDType;

constexpr int kClipSize = 384;
constexpr int kSyncSize = 224;
constexpr int kAudioRate = 44100;
constexpr int kLatentRate = 1024;

// ---------------------------------------------------------------------------
// Bicubic image preprocessing (torchvision Resize BICUBIC, antialias)
// ---------------------------------------------------------------------------

double bicubic_kernel(double x) {
  constexpr double A = -0.75;
  x = std::fabs(x);
  if (x < 1.0) return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
  if (x < 2.0) return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
  return 0.0;
}

struct Tap {
  int idx;
  float w;
};

std::vector<std::vector<Tap>> make_taps(int in, int out, bool antialias) {
  const double scale = static_cast<double>(in) / static_cast<double>(out);
  const double fscale = (antialias && scale > 1.0) ? scale : 1.0;
  const double support = 2.0 * fscale;
  std::vector<std::vector<Tap>> all(static_cast<size_t>(out));
  for (int o = 0; o < out; ++o) {
    const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
    const int left = static_cast<int>(std::ceil(center - support));
    const int right = static_cast<int>(std::floor(center + support));
    std::vector<Tap> row;
    double sum = 0.0;
    for (int i = left; i <= right; ++i) {
      const double w = bicubic_kernel((static_cast<double>(i) - center) / fscale);
      if (w == 0.0) continue;
      const int ci = std::clamp(i, 0, in - 1);
      bool merged = false;
      for (auto& t : row) {
        if (t.idx == ci) {
          t.w += static_cast<float>(w);
          merged = true;
          break;
        }
      }
      if (!merged) row.push_back({ci, static_cast<float>(w)});
      sum += w;
    }
    if (std::fabs(sum) < 1e-12) {
      const int ci = std::clamp(static_cast<int>(std::lround(center)), 0, in - 1);
      row.clear();
      row.push_back({ci, 1.0f});
    } else {
      const float inv = static_cast<float>(1.0 / sum);
      for (auto& t : row) t.w *= inv;
    }
    all[static_cast<size_t>(o)] = std::move(row);
  }
  return all;
}

// Resizes an RGB uint8 frame to dw x dh and writes normalized NHWC floats.
void resize_rgb_nhwc(const uint8_t* src, int sw, int sh, int dw, int dh,
                     bool antialias, const float mean[3],
                     const float inv_std[3], float* dst) {
  const auto hx = make_taps(sw, dw, antialias);
  const auto vy = make_taps(sh, dh, antialias);
  std::vector<float> tmp(static_cast<size_t>(sh) * dw * 3);
  for (int y = 0; y < sh; ++y) {
    const uint8_t* row = src + static_cast<size_t>(y) * sw * 3;
    for (int x = 0; x < dw; ++x) {
      float r = 0.f, g = 0.f, b = 0.f;
      for (const Tap& t : hx[static_cast<size_t>(x)]) {
        const uint8_t* p = row + static_cast<size_t>(t.idx) * 3;
        r += p[0] * t.w;
        g += p[1] * t.w;
        b += p[2] * t.w;
      }
      float* o = &tmp[(static_cast<size_t>(y) * dw + x) * 3];
      constexpr float kInv255 = 1.0f / 255.0f;
      o[0] = r * kInv255;
      o[1] = g * kInv255;
      o[2] = b * kInv255;
    }
  }
  for (int y = 0; y < dh; ++y) {
    float* out = dst + static_cast<size_t>(y) * dw * 3;
    for (int x = 0; x < dw; ++x) {
      float r = 0.f, g = 0.f, b = 0.f;
      for (const Tap& t : vy[static_cast<size_t>(y)]) {
        const float* p = &tmp[(static_cast<size_t>(t.idx) * dw + x) * 3];
        r += p[0] * t.w;
        g += p[1] * t.w;
        b += p[2] * t.w;
      }
      float* o = out + static_cast<size_t>(x) * 3;
      o[0] = (r - mean[0]) * inv_std[0];
      o[1] = (g - mean[1]) * inv_std[1];
      o[2] = (b - mean[2]) * inv_std[2];
    }
  }
}

void preprocess_clip_frame(const uint8_t* rgb, int w, int h, float* out) {
  static const float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  static const float kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f,
                                   1.0f / 0.27577711f};
  resize_rgb_nhwc(rgb, w, h, kClipSize, kClipSize, true, kMean, kInvStd, out);
}

void preprocess_sync_frame(const uint8_t* rgb, int w, int h, float* out) {
  int rw = kSyncSize, rh = kSyncSize;
  if (w <= h) {
    rw = kSyncSize;
    rh = std::max(kSyncSize,
                  static_cast<int>(static_cast<double>(kSyncSize) * h / w));
  } else {
    rh = kSyncSize;
    rw = std::max(kSyncSize,
                  static_cast<int>(static_cast<double>(kSyncSize) * w / h));
  }
  static const float kMean[3] = {0.5f, 0.5f, 0.5f};
  static const float kInvStd[3] = {2.0f, 2.0f, 2.0f};
  std::vector<float> res(static_cast<size_t>(rw) * rh * 3);
  resize_rgb_nhwc(rgb, w, h, rw, rh, true, kMean, kInvStd, res.data());
  const int top = std::clamp(
      static_cast<int>(std::lround((rh - kSyncSize) / 2.0)), 0, rh - kSyncSize);
  const int left = std::clamp(
      static_cast<int>(std::lround((rw - kSyncSize) / 2.0)), 0, rw - kSyncSize);
  for (int y = 0; y < kSyncSize; ++y) {
    const float* src_row =
        &res[(static_cast<size_t>(top + y) * rw + left) * 3];
    std::memcpy(out + static_cast<size_t>(y) * kSyncSize * 3, src_row,
                static_cast<size_t>(kSyncSize) * 3 * sizeof(float));
  }
}

// ---------------------------------------------------------------------------
// Checkpoint staging helpers
// ---------------------------------------------------------------------------

std::unique_ptr<PthArchive> open_ckpt(const std::filesystem::path& path,
                                      std::string* err) {
  auto res = PthArchive::open(path);
  if (!res) {
    if (err) *err = "foley: " + res.error();
    return nullptr;
  }
  return std::move(*res);
}

template <typename Pred>
bool upload_archive(GpuEngine& engine, PthArchive& arch, Pred want,
                    const std::string& strip, std::string* err) {
  std::vector<GpuWeight> ws;
  ws.reserve(arch.tensors().size());
  for (const auto& t : arch.tensors()) {
    if (!want(t.name)) continue;
    if (t.dtype != PthDType::Float32) {
      if (err) *err = "foley: non-float32 tensor " + t.name;
      return false;
    }
    const std::string name = t.name.substr(strip.size());
    ws.push_back({name, static_cast<const float*>(arch.bytes(t)),
                  static_cast<size_t>(t.numel)});
  }
  if (ws.empty()) {
    if (err) *err = "foley: no weights selected for stage";
    return false;
  }
  const bool ok = engine.upload(ws, err);
  arch.release_pages();
  return ok;
}

bool starts_with(const std::string& s, const char* prefix) {
  return s.rfind(prefix, 0) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::vector<float> fold_mpconv(const float* raw, int cout, int cin, int k) {
  std::vector<float> out(static_cast<size_t>(cout) * cin * k);
  const double eps_scale =
      1e-4 * std::sqrt(static_cast<double>(cin) * static_cast<double>(k));
  const size_t row_len = static_cast<size_t>(cin) * k;
  for (int oc = 0; oc < cout; ++oc) {
    const float* r = raw + static_cast<size_t>(oc) * row_len;
    double sum = 0.0;
    for (size_t i = 0; i < row_len; ++i) {
      const double v = r[i];
      sum += v * v;
    }
    const double denom = std::sqrt(sum) + eps_scale;
    const float inv = static_cast<float>(1.0 / denom);
    float* o = out.data() + static_cast<size_t>(oc) * row_len;
    for (size_t i = 0; i < row_len; ++i) o[i] = r[i] * inv;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Deterministic initial latent (splitmix64 + Box-Muller)
// ---------------------------------------------------------------------------

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform() {
    return static_cast<double>(next() >> 11) *
           (1.0 / 9007199254740992.0);
  }
};

void fill_normal(std::vector<float>& out, uint64_t seed) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  SplitMix64 rng(seed);
  size_t i = 0;
  while (i < out.size()) {
    double u1 = rng.uniform();
    if (u1 <= 0.0) u1 = 1e-300;
    const double u2 = rng.uniform();
    const double rad = std::sqrt(-2.0 * std::log(u1));
    out[i++] = static_cast<float>(rad * std::cos(kTwoPi * u2));
    if (i < out.size()) {
      out[i++] = static_cast<float>(rad * std::sin(kTwoPi * u2));
    }
  }
}

// ---------------------------------------------------------------------------
// Sequence planning (mirrors MMAudio eval_utils.load_video + SequenceConfig)
// ---------------------------------------------------------------------------

struct Plan {
  double duration = 0.0;
  int latent_len = 0;
  int clip_len = 0;
  int sync_len = 0;
  int num_segments = 0;
  std::vector<int> clip_idx;
  std::vector<int> sync_idx;
};

bool make_plan_video(const FoleyOptions& opts, const FoleyVideo& v,
                     Plan* plan, std::string* err) {
  const double requested = opts.duration > 0.0 ? opts.duration : 8.0;
  if (!std::isfinite(requested) || requested <= 0.0 || requested > 60.0) {
    if (err) *err = "foley: invalid duration";
    return false;
  }
  if (!v.rgb || v.width <= 0 || v.height <= 0 || v.num_frames <= 0) {
    if (err) *err = "foley: invalid video input";
    return false;
  }
  std::vector<int> cidx, sidx;
  double next_c = 0.0;
  double next_s = 0.0;
  for (int i = 0; i < v.num_frames; ++i) {
    const double t =
        v.frame_times ? v.frame_times[i]
                      : static_cast<double>(i) / 25.0;
    if (!std::isfinite(t)) {
      if (err) *err = "foley: invalid frame timestamp";
      return false;
    }
    if (t < 0.0) continue;
    if (t > requested) break;
    while (t >= next_c - 1e-9) {
      cidx.push_back(i);
      next_c += 1.0 / 8.0;
    }
    while (t >= next_s - 1e-9) {
      sidx.push_back(i);
      next_s += 1.0 / 25.0;
    }
  }
  if (cidx.empty() || sidx.size() < 16) {
    if (err) *err = "foley: video too short for synchformer (need >= 0.64 s)";
    return false;
  }
  double dur = requested;
  const double clip_sec = static_cast<double>(cidx.size()) / 8.0;
  const double sync_sec = static_cast<double>(sidx.size()) / 25.0;
  dur = std::min(dur, std::min(clip_sec, sync_sec));
  int nclip = static_cast<int>(8.0 * dur);
  int nsync = static_cast<int>(25.0 * dur);
  if (nclip > static_cast<int>(cidx.size())) nclip = cidx.size();
  if (nsync > static_cast<int>(sidx.size())) nsync = sidx.size();
  if (nclip <= 0 || nsync < 16) {
    if (err) *err = "foley: video too short for model";
    return false;
  }
  cidx.resize(static_cast<size_t>(nclip));
  sidx.resize(static_cast<size_t>(nsync));
  const int latent_len = static_cast<int>(
      std::ceil(dur * static_cast<double>(kAudioRate) / kLatentRate));
  if (latent_len <= 0 || latent_len > 4096) {
    if (err) *err = "foley: invalid latent length";
    return false;
  }
  const double num_frames = dur * 25.0;
  const double num_segments_f = std::floor((num_frames - 16.0) / 8.0) + 1.0;
  if (!(num_segments_f >= 1.0)) {
    if (err) *err = "foley: video too short for sync segments";
    return false;
  }
  plan->duration = dur;
  plan->latent_len = latent_len;
  plan->clip_len = nclip;
  plan->num_segments = static_cast<int>(num_segments_f);
  plan->sync_len = static_cast<int>(num_segments_f * 8.0);
  plan->clip_idx = std::move(cidx);
  plan->sync_idx = std::move(sidx);
  return true;
}

bool make_plan_text(const FoleyOptions& opts, Plan* plan, std::string* err) {
  const double dur = opts.duration > 0.0 ? opts.duration : 8.0;
  if (!std::isfinite(dur) || dur <= 0.0 || dur > 60.0) {
    if (err) *err = "foley: invalid duration";
    return false;
  }
  const int latent_len = static_cast<int>(
      std::ceil(dur * static_cast<double>(kAudioRate) / kLatentRate));
  const int clip_len = static_cast<int>(dur * 8.0);
  const double num_frames = dur * 25.0;
  const double num_segments_f = std::floor((num_frames - 16.0) / 8.0) + 1.0;
  if (latent_len <= 0 || latent_len > 4096 || clip_len <= 0 ||
      !(num_segments_f >= 1.0)) {
    if (err) *err = "foley: duration too short";
    return false;
  }
  plan->duration = dur;
  plan->latent_len = latent_len;
  plan->clip_len = clip_len;
  plan->num_segments = static_cast<int>(num_segments_f);
  plan->sync_len = static_cast<int>(num_segments_f * 8.0);
  return true;
}

// ---------------------------------------------------------------------------
// Stage runners
// ---------------------------------------------------------------------------

bool run_clip_text(const std::filesystem::path& dir, ClipTokenizer& tokenizer,
                   GpuEngine& engine, const std::string& text,
                   std::vector<float>* feat, std::string* err) {
  const std::filesystem::path path = dir / "clip/open_clip_pytorch_model.bin";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  auto want = [](const std::string& n) {
    return starts_with(n, "token_embedding.") ||
           n == "positional_embedding" ||
           starts_with(n, "ln_final.") ||
           starts_with(n, "transformer.resblocks.");
  };
  if (!upload_archive(engine, *arch, want, "", err)) return false;
  arch.reset();
  const std::vector<int64_t> ids = tokenizer.encode(text);
  if (ids.size() != 77) {
    if (err) *err = "foley: tokenizer returned wrong length";
    return false;
  }
  feat->assign(77 * 1024, 0.0f);
  return engine.clip_text_encode(ids.data(), feat->data(), err);
}

bool run_clip_video(const std::filesystem::path& dir, GpuEngine& engine,
                    const FoleyVideo& video, const std::vector<int>& idx,
                    std::vector<float>* feat, std::string* err) {
  const std::filesystem::path path = dir / "clip/open_clip_pytorch_model.bin";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  auto want = [](const std::string& n) { return starts_with(n, "visual."); };
  if (!upload_archive(engine, *arch, want, "", err)) return false;
  arch.reset();
  const int n = static_cast<int>(idx.size());
  std::vector<float> frames(static_cast<size_t>(n) * kClipSize * kClipSize *
                            3);
  for (int i = 0; i < n; ++i) {
    const uint8_t* rgb =
        video.rgb +
        static_cast<size_t>(idx[static_cast<size_t>(i)]) * video.width *
            video.height * 3;
    preprocess_clip_frame(rgb, video.width, video.height,
                          &frames[static_cast<size_t>(i) * kClipSize *
                                  kClipSize * 3]);
  }
  feat->assign(static_cast<size_t>(n) * 1024, 0.0f);
  return engine.clip_video_encode(frames.data(), n, feat->data(), err);
}

bool run_sync(const std::filesystem::path& dir, GpuEngine& engine,
              const FoleyVideo& video, const std::vector<int>& idx,
              int num_segments, std::vector<float>* feat, std::string* err) {
  const std::filesystem::path path = dir / "ext_weights/synchformer_state_dict.pth";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  auto want = [](const std::string& n) {
    return starts_with(n, "vfeat_extractor.");
  };
  if (!upload_archive(engine, *arch, want, "vfeat_extractor.", err)) return false;
  arch.reset();
  const int n = static_cast<int>(idx.size());
  std::vector<float> frames(static_cast<size_t>(n) * kSyncSize * kSyncSize *
                            3);
  for (int i = 0; i < n; ++i) {
    const uint8_t* rgb =
        video.rgb +
        static_cast<size_t>(idx[static_cast<size_t>(i)]) * video.width *
            video.height * 3;
    preprocess_sync_frame(rgb, video.width, video.height,
                          &frames[static_cast<size_t>(i) * kSyncSize *
                                  kSyncSize * 3]);
  }
  feat->assign(static_cast<size_t>(num_segments) * 8 * 768, 0.0f);
  return engine.sync_encode(frames.data(), n, num_segments, feat->data(), err);
}

bool run_mmaudio_prepare(const std::filesystem::path& dir, GpuEngine& engine,
                         const Plan& plan, const std::vector<float>* clip_feat,
                         const std::vector<float>* sync_feat,
                         const std::vector<float>* text_feat,
                         const std::vector<float>* neg_feat,
                         std::vector<float>* latent_mean,
                         std::vector<float>* latent_std, std::string* err) {
  const std::filesystem::path path = dir / "weights/mmaudio_medium_44k.pth";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  auto read40 = [&](const char* name, std::vector<float>* out) -> bool {
    const wan::PthTensor* t = arch->find(name);
    if (!t || t->numel != 40 || t->dtype != PthDType::Float32) {
      if (err) *err = std::string("foley: missing/invalid ") + name;
      return false;
    }
    const float* p = static_cast<const float*>(arch->bytes(*t));
    out->assign(p, p + 40);
    return true;
  };
  if (!read40("latent_mean", latent_mean)) return false;
  if (!read40("latent_std", latent_std)) return false;
  auto want = [](const std::string& n) {
    return n != "latent_rot" && n != "clip_rot";
  };
  if (!upload_archive(engine, *arch, want, "", err)) return false;
  arch.reset();
  const float* clip_ptr = clip_feat ? clip_feat->data() : nullptr;
  const float* sync_ptr = sync_feat ? sync_feat->data() : nullptr;
  const float* text_ptr = text_feat ? text_feat->data() : nullptr;
  const float* neg_ptr = neg_feat ? neg_feat->data() : nullptr;
  return engine.mmaudio_prepare(plan.latent_len, plan.clip_len, plan.sync_len,
                                clip_ptr, sync_ptr, text_ptr, neg_ptr, err);
}

bool run_vae(const std::filesystem::path& dir, GpuEngine& engine,
             const std::vector<float>& latent, int latent_len,
             std::vector<float>* spec, std::string* err) {
  const std::filesystem::path path = dir / "ext_weights/v1-44.pth";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  auto read128 = [&](const char* name, std::vector<float>* out) -> bool {
    const wan::PthTensor* t = arch->find(name);
    if (!t || t->numel != 128 || t->dtype != PthDType::Float32) {
      if (err) *err = std::string("foley: missing/invalid ") + name;
      return false;
    }
    const float* p = static_cast<const float*>(arch->bytes(*t));
    out->assign(p, p + 128);
    return true;
  };
  std::vector<float> data_mean, data_std;
  if (!read128("data_mean", &data_mean)) return false;
  if (!read128("data_std", &data_std)) return false;
  const wan::PthTensor* gain_t = arch->find("decoder.learnable_gain");
  if (!gain_t || gain_t->numel != 1 || gain_t->dtype != PthDType::Float32) {
    if (err) *err = "foley: missing decoder.learnable_gain";
    return false;
  }
  const float out_gain =
      1.0f + *static_cast<const float*>(arch->bytes(*gain_t));

  std::vector<std::vector<float>> folded;
  folded.reserve(arch->tensors().size());
  std::vector<std::string> names;
  names.reserve(arch->tensors().size());
  for (const auto& t : arch->tensors()) {
    if (!starts_with(t.name, "decoder.")) continue;
    if (!ends_with(t.name, ".weight")) continue;
    if (t.dtype != PthDType::Float32) {
      if (err) *err = "foley: non-float32 VAE weight " + t.name;
      return false;
    }
    if (t.shape.size() != 3) {
      if (err) *err = "foley: unexpected VAE weight shape " + t.name;
      return false;
    }
    const int cout = static_cast<int>(t.shape[0]);
    const int cin = static_cast<int>(t.shape[1]);
    const int k = static_cast<int>(t.shape[2]);
    if (static_cast<int64_t>(cout) * cin * k != t.numel) {
      if (err) *err = "foley: bad VAE weight numel " + t.name;
      return false;
    }
    std::vector<float> f = fold_mpconv(
        static_cast<const float*>(arch->bytes(t)), cout, cin, k);
    if (t.name == "decoder.conv_out.weight") {
      for (float& v : f) v *= out_gain;
    }
    names.push_back(t.name);
    folded.push_back(std::move(f));
  }
  if (names.empty()) {
    if (err) *err = "foley: no VAE decoder weights";
    return false;
  }
  std::vector<GpuWeight> ws;
  ws.reserve(names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    ws.push_back({names[i], folded[i].data(), folded[i].size()});
  }
  const bool up_ok = engine.upload(ws, err);
  arch->release_pages();
  arch.reset();
  folded.clear();
  folded.shrink_to_fit();
  if (!up_ok) return false;

  const int frames = 2 * latent_len;
  spec->assign(static_cast<size_t>(frames) * 128, 0.0f);
  if (!engine.vae_decode(latent.data(), latent_len, spec->data(), err)) {
    return false;
  }
  for (int t = 0; t < frames; ++t) {
    float* row = spec->data() + static_cast<size_t>(t) * 128;
    for (int c = 0; c < 128; ++c) {
      row[c] = row[c] * data_std[static_cast<size_t>(c)] +
               data_mean[static_cast<size_t>(c)];
    }
  }
  return true;
}

bool run_bigvgan(const std::filesystem::path& dir, GpuEngine& engine,
                 const std::vector<float>& spec, int num_frames,
                 std::vector<float>* audio, std::string* err) {
  const std::filesystem::path path = dir / "vocoder/bigvgan_generator.pt";
  auto arch = open_ckpt(path, err);
  if (!arch) return false;
  std::vector<std::vector<float>> folded;
  folded.reserve(arch->tensors().size());
  std::vector<GpuWeight> ws;
  ws.reserve(arch->tensors().size());
  for (const auto& t : arch->tensors()) {
    if (ends_with(t.name, ".weight_g")) continue;
    if (t.dtype != PthDType::Float32) {
      if (err) *err = "foley: non-float32 vocoder tensor " + t.name;
      return false;
    }
    if (ends_with(t.name, ".weight_v")) {
      const std::string base = t.name.substr(0, t.name.size() - 9);
      const std::string gname = base + ".weight_g";
      const std::string wname = base + ".weight";
      const wan::PthTensor* gt = arch->find(gname);
      if (!gt || gt->dtype != PthDType::Float32 || t.shape.size() != 3 ||
          gt->numel != t.shape[0]) {
        if (err) *err = "foley: invalid weight norm pair " + t.name;
        return false;
      }
      const float* v = static_cast<const float*>(arch->bytes(t));
      const float* g = static_cast<const float*>(arch->bytes(*gt));
      const bool is_ups = t.name.find(".ups.") != std::string::npos;
      if (is_ups) {
        // ConvTranspose1d: weight_v is [Cin, Cout, K], gain per input channel.
        const int cin = static_cast<int>(t.shape[0]);
        const int cout = static_cast<int>(t.shape[1]);
        const int k = static_cast<int>(t.shape[2]);
        if (static_cast<int64_t>(cin) * cout * k != t.numel) {
          if (err) *err = "foley: bad upsample weight numel " + t.name;
          return false;
        }
        std::vector<float> out(static_cast<size_t>(cout) * cin * k);
        for (int ic = 0; ic < cin; ++ic) {
          const float* vrow = v + static_cast<size_t>(ic) * cout * k;
          double sum = 0.0;
          for (size_t i = 0; i < static_cast<size_t>(cout) * k; ++i) {
            const double x = vrow[i];
            sum += x * x;
          }
          const double nrm = std::sqrt(sum);
          const float scale = static_cast<float>(
              static_cast<double>(g[ic]) / std::max(nrm, 1e-12));
          for (int oc = 0; oc < cout; ++oc) {
            for (int kk = 0; kk < k; ++kk) {
              out[(static_cast<size_t>(oc) * cin + ic) * k + kk] =
                  vrow[static_cast<size_t>(oc) * k + kk] * scale;
            }
          }
        }
        folded.push_back(std::move(out));
        ws.push_back({wname, folded.back().data(), folded.back().size()});
      } else {
        // Conv1d: weight_v is [Cout, Cin, K], gain per output channel.
        const int cout = static_cast<int>(t.shape[0]);
        const int cin = static_cast<int>(t.shape[1]);
        const int k = static_cast<int>(t.shape[2]);
        if (static_cast<int64_t>(cout) * cin * k != t.numel) {
          if (err) *err = "foley: bad conv weight numel " + t.name;
          return false;
        }
        std::vector<float> out(static_cast<size_t>(t.numel));
        const size_t row_len = static_cast<size_t>(cin) * k;
        for (int oc = 0; oc < cout; ++oc) {
          const float* r = v + static_cast<size_t>(oc) * row_len;
          double sum = 0.0;
          for (size_t i = 0; i < row_len; ++i) {
            const double x = r[i];
            sum += x * x;
          }
          const float scale = static_cast<float>(
              static_cast<double>(g[oc]) /
              std::max(std::sqrt(sum), 1e-12));
          float* o = out.data() + static_cast<size_t>(oc) * row_len;
          for (size_t i = 0; i < row_len; ++i) o[i] = r[i] * scale;
        }
        folded.push_back(std::move(out));
        ws.push_back({wname, folded.back().data(), folded.back().size()});
      }
    } else {
      ws.push_back({t.name, static_cast<const float*>(arch->bytes(t)),
                    static_cast<size_t>(t.numel)});
    }
  }
  if (ws.empty()) {
    if (err) *err = "foley: no vocoder weights";
    return false;
  }
  const bool up_ok = engine.upload(ws, err);
  arch->release_pages();
  arch.reset();
  folded.clear();
  folded.shrink_to_fit();
  if (!up_ok) return false;
  audio->assign(static_cast<size_t>(num_frames) * 512, 0.0f);
  return engine.bigvgan_vocode(spec.data(), num_frames, audio->data(), err);
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

std::expected<std::vector<float>, std::string> generate_cuda(
    const std::filesystem::path& dir, ClipTokenizer& tokenizer,
    const FoleyOptions& opts, const FoleyVideo* video, FoleyStats* stats) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  try {
    if (opts.num_steps < 1 || opts.num_steps > 256) {
      return std::unexpected("foley: num_steps out of range");
    }
    if (!std::isfinite(opts.cfg_strength) || opts.cfg_strength < 0.0f) {
      return std::unexpected("foley: invalid cfg_strength");
    }
    Plan plan;
    std::string err;
    if (video) {
      if (!make_plan_video(opts, *video, &plan, &err)) {
        return std::unexpected(err);
      }
    } else {
      if (!make_plan_text(opts, &plan, &err)) return std::unexpected(err);
    }

    std::string err_create;
    auto engine = GpuEngine::create(&err_create);
    if (!engine) {
      return std::unexpected(err_create.empty() ? "foley: CUDA init failed"
                                                : "foley: " + err_create);
    }

    std::vector<float> text_feat, neg_feat;
    const bool has_prompt = !opts.prompt.empty();
    const bool has_neg = !opts.negative_prompt.empty();
    if (has_prompt) {
      if (!run_clip_text(dir, tokenizer, *engine, opts.prompt, &text_feat,
                         &err)) {
        return std::unexpected(err);
      }
    }
    if (has_neg) {
      if (!run_clip_text(dir, tokenizer, *engine, opts.negative_prompt,
                         &neg_feat, &err)) {
        return std::unexpected(err);
      }
    }

    std::vector<float> clip_feat, sync_feat;
    if (video) {
      if (!run_clip_video(dir, *engine, *video, plan.clip_idx, &clip_feat,
                          &err)) {
        return std::unexpected(err);
      }
      if (!run_sync(dir, *engine, *video, plan.sync_idx, plan.num_segments,
                    &sync_feat, &err)) {
        return std::unexpected(err);
      }
    }

    std::vector<float> latent_mean, latent_std;
    if (!run_mmaudio_prepare(
            dir, *engine, plan, video ? &clip_feat : nullptr,
            video ? &sync_feat : nullptr, has_prompt ? &text_feat : nullptr,
            has_neg ? &neg_feat : nullptr, &latent_mean, &latent_std, &err)) {
      return std::unexpected(err);
    }
    // Conditioning features are no longer needed on the host.
    clip_feat.clear();
    clip_feat.shrink_to_fit();
    sync_feat.clear();
    sync_feat.shrink_to_fit();
    text_feat.clear();
    text_feat.shrink_to_fit();
    neg_feat.clear();
    neg_feat.shrink_to_fit();

    const size_t nlat = static_cast<size_t>(plan.latent_len) * 40;
    std::vector<float> x(nlat);
    fill_normal(x, static_cast<uint64_t>(opts.seed));
    std::vector<float> flow(nlat);
    const int steps = opts.num_steps;
    const float dt = 1.0f / static_cast<float>(steps);
    for (int i = 0; i < steps; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(steps);
      if (!engine->mmaudio_flow(x.data(), t, opts.cfg_strength, flow.data(),
                                &err)) {
        return std::unexpected(err);
      }
      for (size_t k = 0; k < nlat; ++k) x[k] += dt * flow[k];
    }
    flow.clear();
    flow.shrink_to_fit();
    for (int n = 0; n < plan.latent_len; ++n) {
      float* row = x.data() + static_cast<size_t>(n) * 40;
      for (int d = 0; d < 40; ++d) {
        row[d] = row[d] * latent_std[static_cast<size_t>(d)] +
                 latent_mean[static_cast<size_t>(d)];
      }
    }

    std::vector<float> spec;
    if (!run_vae(dir, *engine, x, plan.latent_len, &spec, &err)) {
      return std::unexpected(err);
    }
    x.clear();
    x.shrink_to_fit();
    const int spec_frames = 2 * plan.latent_len;
    std::vector<float> audio;
    if (!run_bigvgan(dir, *engine, spec, spec_frames, &audio, &err)) {
      return std::unexpected(err);
    }
    spec.clear();
    spec.shrink_to_fit();

    if (stats) {
      const auto t1 = clock::now();
      stats->seconds =
          std::chrono::duration<double>(t1 - t0).count();
      stats->peak_device_bytes = engine->peak_device_bytes();
      stats->cuda = true;
      stats->sample_rate = kAudioRate;
      stats->samples = audio.size();
    }
    return audio;
  } catch (const std::exception& e) {
    return std::unexpected(std::string("foley: ") + e.what());
  }
}

}  // namespace

std::expected<std::vector<float>, std::string> Foley::generate(
    const FoleyOptions& options, const FoleyVideo* video, FoleyStats* stats) {
  if (stats) {
    *stats = FoleyStats{};
    stats->sample_rate = kSampleRate;
  }
  return generate_cuda(impl_->dir, impl_->tokenizer, options, video, stats);
}

#else  // !SONICBOOM_USE_CUDA

std::expected<std::vector<float>, std::string> Foley::generate(
    const FoleyOptions&, const FoleyVideo*, FoleyStats* stats) {
  if (stats) {
    *stats = FoleyStats{};
    stats->sample_rate = kSampleRate;
    stats->cuda = false;
  }
  return std::unexpected(
      "foley: CUDA support is not available in this build");
}

#endif

}  // namespace sonicboom::mm
