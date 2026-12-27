// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// QLoRA fine-tuning of a quantized GGUF base model (Gemma 4 / Qwen2).
//
// The frozen base projections stay packed (in VRAM on CUDA; streamed row
// chunks through one reusable fp16 scratch buffer into cuBLAS FP16 Tensor Core
// GEMM). Only the low-rank LoRA A/B factors, their gradients and AdamW moments
// are float32. Every transformer block is recomputed during backward (per-block
// activation checkpointing) so peak memory is bounded by the packed base plus
// one block's activations.

#include <sonicboom/training/qlora.h>

#if defined(SONICBOOM_USE_CUDA)
#include "qlora_cuda.h"
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
#include "../planner/vulkan_backend.h"
#include "../vulkan/vk_qlora.h"
#endif

#include <sonicboom/dtype.h>
#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/config.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/weights.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul.h>
#include <sonicboom/quant/quantized_tensor.h>
#include <sonicboom/thread_pool.h>
#include <sonicboom/training/adamw.h>
#include <sonicboom/training/clip_grad_norm.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonicboom::training {
namespace {

using model::Gemma4Model;
using model::LayerConfig;
using model::ModelArch;
using quant::QuantizedTensor;

using ThreadPool = sonicboom::ThreadPool;

constexpr int kQ = 0, kK = 1, kV = 2, kO = 3, kGate = 4, kUp = 5, kDown = 6;
constexpr int kSlots = 7;
constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Small deterministic kernels (thread-pool calls are never nested)
// ---------------------------------------------------------------------------

inline float gelu_tanh(float x) {
  const float c = 0.7978845608028654f;  // sqrt(2/pi)
  const float u = c * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(u));
}

inline float gelu_tanh_deriv(float x) {
  const float c = 0.7978845608028654f;
  const float u = c * (x + 0.044715f * x * x * x);
  const float t = std::tanh(u);
  const float du = c * (1.0f + 3.0f * 0.044715f * x * x);
  return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

inline float silu_deriv(float x) {
  const float sig = 1.0f / (1.0f + std::exp(-x));
  return sig * (1.0f + x * (1.0f - sig));
}

void rmsnorm_fwd(const float* x, uint64_t rows, uint64_t cols, const float* w,
                 uint64_t wlen, float eps, float* y) {
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t r = b; r < e; ++r) {
      const float* xr = x + r * cols;
      float* yr = y + r * cols;
      double sum = 0.0;
      for (uint64_t c = 0; c < cols; ++c)
        sum += double(xr[c]) * double(xr[c]);
      const double inv = 1.0 / std::sqrt(sum / double(cols) + double(eps));
      for (uint64_t c = 0; c < cols; ++c) {
        const double wv =
            (wlen > 0) ? double(w[std::min<uint64_t>(c, wlen - 1)]) : 1.0;
        yr[c] = float(double(xr[c]) * inv * wv);
      }
    }
  });
}

void rmsnorm_bwd(const float* x, uint64_t rows, uint64_t cols, const float* w,
                 uint64_t wlen, float eps, const float* dy, float* dx) {
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t r = b; r < e; ++r) {
      const float* xr = x + r * cols;
      const float* dyr = dy + r * cols;
      float* dxr = dx + r * cols;
      double sum = 0.0;
      for (uint64_t c = 0; c < cols; ++c)
        sum += double(xr[c]) * double(xr[c]);
      const double inv = 1.0 / std::sqrt(sum / double(cols) + double(eps));
      double dot = 0.0;
      for (uint64_t c = 0; c < cols; ++c) {
        const double wv =
            (wlen > 0) ? double(w[std::min<uint64_t>(c, wlen - 1)]) : 1.0;
        dot += double(xr[c]) * wv * double(dyr[c]);
      }
      const double coef = inv * inv * inv * dot / double(cols);
      for (uint64_t c = 0; c < cols; ++c) {
        const double wv =
            (wlen > 0) ? double(w[std::min<uint64_t>(c, wlen - 1)]) : 1.0;
        dxr[c] = float(inv * wv * double(dyr[c]) - coef * double(xr[c]));
      }
    }
  });
}

void rmsnorm_heads_fwd(const float* x, uint64_t rows, uint32_t heads,
                       uint32_t hd, const float* w, uint64_t wlen, float eps,
                       float* y) {
  const uint64_t total = rows * heads;
  ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* xh = x + t * hd;
      float* yh = y + t * hd;
      double sum = 0.0;
      for (uint32_t i = 0; i < hd; ++i)
        sum += double(xh[i]) * double(xh[i]);
      const double inv = 1.0 / std::sqrt(sum / double(hd) + double(eps));
      for (uint32_t i = 0; i < hd; ++i) {
        const double wv =
            (wlen > 0)
                ? double(w[std::min<uint64_t>(i, wlen - 1)])
                : 1.0;
        yh[i] = float(double(xh[i]) * inv * wv);
      }
    }
  });
}

void rmsnorm_heads_bwd(const float* x, uint64_t rows, uint32_t heads,
                       uint32_t hd, const float* w, uint64_t wlen, float eps,
                       const float* dy, float* dx) {
  const uint64_t total = rows * heads;
  ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* xh = x + t * hd;
      const float* dyh = dy + t * hd;
      float* dxh = dx + t * hd;
      double sum = 0.0;
      for (uint32_t i = 0; i < hd; ++i)
        sum += double(xh[i]) * double(xh[i]);
      const double inv = 1.0 / std::sqrt(sum / double(hd) + double(eps));
      double dot = 0.0;
      for (uint32_t i = 0; i < hd; ++i) {
        const double wv =
            (wlen > 0)
                ? double(w[std::min<uint64_t>(i, wlen - 1)])
                : 1.0;
        dot += double(xh[i]) * wv * double(dyh[i]);
      }
      const double coef = inv * inv * inv * dot / double(hd);
      for (uint32_t i = 0; i < hd; ++i) {
        const double wv =
            (wlen > 0)
                ? double(w[std::min<uint64_t>(i, wlen - 1)])
                : 1.0;
        dxh[i] = float(inv * wv * double(dyh[i]) - coef * double(xh[i]));
      }
    }
  });
}

// NEOX RoPE on x [rows, heads*hd] with position = row index, reproducing
// nn::rope_neox's float arithmetic.
void rope_fwd(const float* in, float* out, uint64_t rows, uint32_t heads,
              uint32_t hd, uint32_t rot_dims, float theta_base,
              const float* ff, uint64_t ff_len, float mscale) {
  const uint32_t dims = rot_dims == 0 ? hd : rot_dims;
  const uint32_t half = dims / 2;
  const float log_base = std::log(theta_base);
  const uint64_t total = rows * heads;
  ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / heads;
      const uint64_t h = task % heads;
      const float* x = in + (t * heads + h) * hd;
      float* y = out + (t * heads + h) * hd;
      for (uint32_t i = 0; i < hd; ++i) y[i] = x[i];
      for (uint32_t i = 0; i < half; ++i) {
        float theta =
            float(t) * std::exp(-2.0f * float(i) / float(dims) * log_base);
        if (ff_len > 0 && i < ff_len) theta /= ff[i];
        const float c = std::cos(theta) * mscale;
        const float s = std::sin(theta) * mscale;
        const float x0 = x[i];
        const float x1 = x[i + half];
        y[i] = x0 * c - x1 * s;
        y[i + half] = x0 * s + x1 * c;
      }
    }
  });
}

void rope_bwd(const float* dy, float* dx, uint64_t rows, uint32_t heads,
              uint32_t hd, uint32_t rot_dims, float theta_base,
              const float* ff, uint64_t ff_len, float mscale) {
  const uint32_t dims = rot_dims == 0 ? hd : rot_dims;
  const uint32_t half = dims / 2;
  const float log_base = std::log(theta_base);
  const uint64_t total = rows * heads;
  ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / heads;
      const uint64_t h = task % heads;
      const float* g = dy + (t * heads + h) * hd;
      float* d = dx + (t * heads + h) * hd;
      for (uint32_t i = 0; i < hd; ++i) d[i] = g[i];
      for (uint32_t i = 0; i < half; ++i) {
        float theta =
            float(t) * std::exp(-2.0f * float(i) / float(dims) * log_base);
        if (ff_len > 0 && i < ff_len) theta /= ff[i];
        const float c = std::cos(theta) * mscale;
        const float s = std::sin(theta) * mscale;
        const float g0 = g[i];
        const float g1 = g[i + half];
        d[i] = c * g0 + s * g1;
        d[i + half] = -s * g0 + c * g1;
      }
    }
  });
}

void attn_fwd(const float* q, const float* k, const float* v, uint64_t T,
              uint32_t nq, uint32_t nkv, uint32_t hd, uint64_t window,
              float scale, float* probs, float* out) {
  const uint32_t group = nq / nkv;
  const uint64_t tasks = T * nq;
  ThreadPool::instance().parallel_for(0, tasks, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / nq;
      const uint32_t h = uint32_t(task % nq);
      const uint32_t kvh = h / group;
      const uint64_t jlo = (window > 0 && t >= window) ? (t - window + 1) : 0;
      const uint64_t jhi = t;
      float* p = probs + task * T;
      const float* qh = q + (t * nq + h) * hd;
      for (uint64_t j = jlo; j <= jhi; ++j) {
        double acc = 0.0;
        const float* kh = k + (j * nkv + kvh) * hd;
        for (uint32_t d = 0; d < hd; ++d)
          acc += double(qh[d]) * double(kh[d]);
        p[j] = float(scale * acc);
      }
      float mx = p[jlo];
      for (uint64_t j = jlo + 1; j <= jhi; ++j)
        if (p[j] > mx) mx = p[j];
      double sum = 0.0;
      for (uint64_t j = jlo; j <= jhi; ++j) {
        p[j] = std::exp(p[j] - mx);
        sum += double(p[j]);
      }
      const float inv = float(1.0 / sum);
      for (uint64_t j = jlo; j <= jhi; ++j) p[j] *= inv;
      float* oh = out + (t * nq + h) * hd;
      for (uint32_t d = 0; d < hd; ++d) {
        double acc = 0.0;
        for (uint64_t j = jlo; j <= jhi; ++j)
          acc += double(p[j]) * double(v[(j * nkv + kvh) * hd + d]);
        oh[d] = float(acc);
      }
    }
  });
}

// dk/dv are accumulated into (caller zeroes them before the first add).
void attn_bwd(const float* q, const float* k, const float* v,
              const float* dout, const float* probs, const float* out_fwd,
              uint64_t T, uint32_t nq, uint32_t nkv, uint32_t hd,
              uint64_t window, float scale, float* dS, float* dq, float* dk,
              float* dv) {
  const uint32_t group = nq / nkv;
  const uint64_t tasks = T * nq;
  ThreadPool::instance().parallel_for(0, tasks, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / nq;
      const uint32_t h = uint32_t(task % nq);
      const uint32_t kvh = h / group;
      const uint64_t jlo = (window > 0 && t >= window) ? (t - window + 1) : 0;
      const uint64_t jhi = t;
      const float* p = probs + task * T;
      const float* go = dout + (t * nq + h) * hd;
      const float* of = out_fwd + (t * nq + h) * hd;
      double delta = 0.0;
      for (uint32_t d = 0; d < hd; ++d)
        delta += double(go[d]) * double(of[d]);
      float* ds = dS + task * T;
      float* gq = dq + (t * nq + h) * hd;
      for (uint32_t d = 0; d < hd; ++d) gq[d] = 0.0f;
      for (uint64_t j = jlo; j <= jhi; ++j) {
        const float* vh = v + (j * nkv + kvh) * hd;
        double dp = 0.0;
        for (uint32_t d = 0; d < hd; ++d)
          dp += double(go[d]) * double(vh[d]);
        const float dl = float(double(p[j]) * (dp - delta) * double(scale));
        ds[j] = dl;
        const float* kh = k + (j * nkv + kvh) * hd;
        for (uint32_t d = 0; d < hd; ++d)
          gq[d] += dl * kh[d];
      }
    }
  });

  const uint64_t kv_tasks = T * nkv;
  ThreadPool::instance().parallel_for(0, kv_tasks, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t j = task / nkv;
      const uint32_t kvh = uint32_t(task % nkv);
      const uint64_t tlo = j;
      const uint64_t thi =
          (window > 0 && j + window < T) ? (j + window - 1) : (T - 1);
      float* gkj = dk + (j * nkv + kvh) * hd;
      float* gvj = dv + (j * nkv + kvh) * hd;
      std::vector<double> ak(hd, 0.0), av(hd, 0.0);
      for (uint32_t hi = 0; hi < group; ++hi) {
        const uint32_t h = kvh * group + hi;
        for (uint64_t t = tlo; t <= thi; ++t) {
          const uint64_t tidx = t * nq + h;
          const float dl = dS[tidx * T + j];
          const float pr = probs[tidx * T + j];
          const float* qh = q + (t * nq + h) * hd;
          const float* go = dout + (t * nq + h) * hd;
          for (uint32_t d = 0; d < hd; ++d) {
            ak[d] += double(dl) * double(qh[d]);
            av[d] += double(pr) * double(go[d]);
          }
        }
      }
      for (uint32_t d = 0; d < hd; ++d) {
        gkj[d] += float(ak[d]);
        gvj[d] += float(av[d]);
      }
    }
  });
}

void add_bias_rows(float* y, uint64_t rows, uint64_t cols, const float* bias) {
  if (!bias || cols == 0) return;
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t r = b; r < e; ++r) {
      float* yr = y + r * cols;
      for (uint64_t c = 0; c < cols; ++c) yr[c] += bias[c];
    }
  });
}

// ---------------------------------------------------------------------------
// SBDS shard reader (deterministic synthetic training corpus)
// ---------------------------------------------------------------------------

struct ManifestEntry {
  uint64_t bucket = 0;
  uint64_t count = 0;
  uint64_t cap = 0;
  std::string file;
};

struct Sample {
  std::vector<uint32_t> ids;    // length T
  std::vector<int32_t> labels;  // length T; -100 = unlabelled
  int64_t n = 0;                // labelled tokens
};

struct SplitData {
  std::vector<Sample> samples;
  uint32_t max_bucket = 0;
  uint32_t max_cap = 0;
  bool present = false;
};

inline uint32_t rd_u32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

inline int32_t rd_s32(const uint8_t* p) { return int32_t(rd_u32(p)); }

inline void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(uint8_t(v & 0xff));
  out.push_back(uint8_t((v >> 8) & 0xff));
  out.push_back(uint8_t((v >> 16) & 0xff));
  out.push_back(uint8_t((v >> 24) & 0xff));
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out,
                     std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = "cannot open " + path;
    return false;
  }
  in.seekg(0, std::ios::end);
  const std::streamoff sz = in.tellg();
  if (sz < 0) {
    err = "cannot size " + path;
    return false;
  }
  in.seekg(0, std::ios::beg);
  out.resize(size_t(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(out.data()), sz);
    if (!in) {
      err = "cannot read " + path;
      return false;
    }
  }
  return true;
}

bool parse_manifest(const std::string& shards_dir, const std::string& split,
                    std::vector<ManifestEntry>& entries, SplitData& info,
                    std::string& err) {
  std::vector<uint8_t> mbytes;
  if (!read_file_bytes(shards_dir + "/manifest.txt", mbytes, err))
    return false;
  std::string text(mbytes.begin(), mbytes.end());
  size_t pos = 0;
  while (pos < text.size()) {
    size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) nl = text.size();
    std::string line = text.substr(pos, nl - pos);
    pos = nl + 1;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t'))
      line.pop_back();
    if (line.empty()) continue;
    std::string toks[5];
    int nt = 0;
    size_t i = 0;
    while (i < line.size() && nt < 5) {
      while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
      size_t j = i;
      while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
      if (j > i) toks[nt++] = line.substr(i, j - i);
      i = j;
    }
    if (nt != 5) {
      err = "malformed manifest line: " + line;
      return false;
    }
    if (toks[0] != split) continue;
    ManifestEntry e;
    e.count = std::strtoull(toks[2].c_str(), nullptr, 10);
    e.cap = std::strtoull(toks[3].c_str(), nullptr, 10);
    e.bucket = std::strtoull(toks[1].c_str(), nullptr, 10);
    e.file = toks[4];
    info.max_bucket = std::max(info.max_bucket, uint32_t(e.bucket));
    info.max_cap = std::max(info.max_cap, uint32_t(e.cap));
    entries.push_back(std::move(e));
  }
  info.present = !entries.empty();
  return true;
}

bool load_split(const std::string& shards_dir,
                const std::vector<ManifestEntry>& entries, uint64_t T,
                uint64_t row_cap, SplitData& out, std::string& err) {
  for (const auto& e : entries) {
    if (e.bucket > T) {
      err = "manifest bucket exceeds sequence length";
      return false;
    }
    const std::string path = shards_dir + "/" + e.file;
    std::vector<uint8_t> buf;
    if (!read_file_bytes(path, buf, err)) return false;
    if (buf.size() < 32) {
      err = path + ": truncated shard header";
      return false;
    }
    const uint32_t magic = rd_u32(buf.data());
    const uint32_t version = rd_u32(buf.data() + 4);
    const uint32_t bucket = rd_u32(buf.data() + 8);
    const uint32_t count = rd_u32(buf.data() + 12);
    const uint32_t cap = rd_u32(buf.data() + 16);
    const uint32_t record = rd_u32(buf.data() + 20);
    const uint32_t pad_id = rd_u32(buf.data() + 24);
    if (magic != 0x53424453u) {
      err = path + " is not a SonicBoom shard";
      return false;
    }
    if (version != 1) {
      err = path + ": unsupported shard version";
      return false;
    }
    if (bucket != uint32_t(e.bucket) || count != uint32_t(e.count) ||
        cap != uint32_t(e.cap)) {
      err = path + " disagrees with the manifest";
      return false;
    }
    if (record != 4u + 8u * bucket) {
      err = path + ": record size does not match bucket";
      return false;
    }
    const uint64_t need = 32ull + uint64_t(count) * uint64_t(record);
    if (buf.size() < need) {
      err = path + ": truncated shard body";
      return false;
    }
    for (uint32_t s = 0; s < count; ++s) {
      const uint8_t* rec = buf.data() + 32 + size_t(s) * record;
      Sample smp;
      smp.ids.assign(size_t(T), pad_id);
      smp.labels.assign(size_t(T), -100);
      int64_t n = 0;
      for (uint32_t j = 0; j < bucket; ++j) {
        smp.ids[j] = rd_u32(rec + 4 + 4 * j);
        const int32_t lab = rd_s32(rec + 4 + 4 * bucket + 4 * j);
        smp.labels[j] = lab;
        if (lab >= 0) ++n;
      }
      if (uint64_t(n) > row_cap) {
        err = path + ": sample has more labelled tokens than row cap";
        return false;
      }
      smp.n = n;
      out.samples.push_back(std::move(smp));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// LoRA factor storage
// ---------------------------------------------------------------------------

struct Factor {
  int layer = 0;
  int slot = 0;
  bool is_b = false;
  uint32_t in = 0;
  uint32_t out = 0;
  uint32_t rank = 0;
  std::array<uint64_t, 2> dims{0, 0};
  std::vector<float> val;
  std::vector<float> grad;
  std::vector<float> m1;
  std::vector<float> m2;
};

struct TrainPlan {
  std::vector<std::vector<uint32_t>> order;  // per epoch sample indices
  std::vector<int64_t> steps_per_epoch;
  std::vector<int64_t> offsets;
  int64_t total = 0;
};

// ---------------------------------------------------------------------------
// Training engine
// ---------------------------------------------------------------------------

class Engine {
 public:
  Engine(const QloraConfig& cfg, const Gemma4Model& model, uint64_t T);
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool init(std::string& err);
  bool load_checkpoint(const std::string& path, int64_t& next_step,
                       std::string& err);
  bool save_checkpoint(const std::string& path, int64_t next_step,
                       std::string& err);
  bool save_checkpoint_atomic(const std::string& path, int64_t next_step,
                              std::string& err);
  bool forward_sample(const Sample& smp, std::string& err);
  bool loss_and_grad_last(const Sample& smp, double& loss_sum, bool want_grad,
                          std::vector<float>& d_hidden, std::string& err);
  bool backward_last(const std::vector<float>& d_hidden, std::string& err);
  void zero_grad();
  void scale_grads(float inv);
  double clip_and_step(float lr, double grad_clip, uint64_t step);
  bool export_adapter(const std::string& dir, std::string& err) const;
  bool export_merged(const std::string& dir, std::string& err) const;
  int64_t factor_param_count() const;
  int64_t leaf_count() const { return int64_t(factors_.size()); }
  int64_t peak_device_bytes() const;
  int64_t total_device_bytes() const;
  bool using_cuda() const { return backend_ == Backend::Cuda; }
  bool using_vulkan() const { return backend_ == Backend::Vulkan; }
  const char* backend_name() const {
    return backend_ == Backend::Cuda
               ? "CUDA"
               : (backend_ == Backend::Vulkan ? "Vulkan" : "CPU");
  }
  void sample_device_peak();
  void log(const std::string& s) const {
    if (cfg_.log) cfg_.log(s);
  }
  uint32_t block_count() const { return model_.config.block_count; }
  int factor_index(int layer, int slot) const {
    return layer_factor_[size_t(layer)][size_t(slot)];
  }

 private:
  struct Cache {
    std::vector<std::vector<float>> hs;  // L+1 entries of T*d
    std::vector<float> ple_ctx;          // L*T*per
    std::vector<float> h_norm;
    std::vector<float> q_raw, q_normed, q_rope;
    std::vector<float> k_raw, k_normed, k_rope;
    std::vector<float> v_raw, v_eff;
    std::vector<float> attn_out, attn_proj, o_post;
    std::vector<float> x1, ffn_in, ffn_proj;
    std::vector<float> gate_raw, gate_act, up, act;
    std::vector<float> x2;
    std::vector<float> ple_a, ple_b, ple_g1, ple_g2;
    std::vector<std::vector<float>> lh;  // per-slot LoRA hidden [T*rank]
    std::vector<float> probs, dS;
    std::vector<std::vector<float>> donor_k, donor_v;
    std::vector<std::vector<float>> donor_dk, donor_dv;
  };

  bool init_factors(std::string& err);
  bool init_device(std::string& err);
  bool base_fwd(const QuantizedTensor& W, const float* X, uint64_t rows,
                float* Y, std::string& err);
  bool base_bwd(const QuantizedTensor& W, const float* dY, uint64_t rows,
                float* dX, std::string& err);
  bool cpu_fwd(const QuantizedTensor& W, const float* X, uint64_t rows,
               float* Y, std::string& err) const;
  bool cpu_bwd(const QuantizedTensor& W, const float* dY, uint64_t rows,
               float* dX, std::string& err) const;
  bool lora_fwd(int layer, int slot, const QuantizedTensor& W, const float* X,
                uint64_t rows, float* Y, const float* bias,
                std::string& err);
  bool lora_bwd(int layer, int slot, const QuantizedTensor& W, const float* X,
                const float* dY, uint64_t rows, float* dX, std::string& err);
  void gemma_ple_precompute(const Sample& smp);
  bool gemma_block_fwd(uint32_t layer, const float* x_in, float* out,
                       std::string& err);
  bool gemma_block_bwd(uint32_t layer, const float* dout, float* dx_out,
                       std::string& err);
  bool qwen2_block_fwd(uint32_t layer, const float* x_in, float* out,
                       std::string& err);
  bool qwen2_block_bwd(uint32_t layer, const float* dout, float* dx_out,
                       std::string& err);

  const QloraConfig& cfg_;
  const Gemma4Model& model_;
  uint64_t T_ = 0;
  uint32_t L_ = 0, d_ = 0, ff_ = 0, per_ = 0;
  uint32_t nq_ = 0, nkv_ = 0, max_hd_ = 0;
  uint64_t max_qw_ = 0, max_kvw_ = 0;
  uint32_t rank_ = 0;
  float lora_scale_ = 1.0f;
  bool is_gemma_ = true;
  float eps_ = 0.0f;
  std::vector<std::array<int, kSlots>> layer_factor_;
  std::vector<Factor> factors_;
  Cache cache_;
  const QuantizedTensor* lm_weight_ = nullptr;
  uint64_t vocab_ = 0;
  enum class Backend { Cpu, Cuda, Vulkan };
  Backend backend_ = Backend::Cpu;
  bool has_device_ = false;
#if defined(SONICBOOM_USE_CUDA)
  qlora_detail::Device* device_ = nullptr;
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  qlora_vk_detail::Device* vk_device_ = nullptr;
#endif
};

const QuantizedTensor& slot_weight(const Gemma4Model& m, uint32_t l, int slot) {
  const auto& b = m.weights.blocks[l];
  switch (slot) {
    case kQ: return b.attn_q;
    case kK: return b.attn_k;
    case kV: return b.attn_v;
    case kO: return b.attn_output;
    case kGate: return b.ffn_gate;
    case kUp: return b.ffn_up;
    case kDown: return b.ffn_down;
    default: break;
  }
  return b.attn_q;
}

std::span<const float> slot_bias(const Gemma4Model& m, uint32_t l, int slot) {
  const auto& b = m.weights.blocks[l];
  switch (slot) {
    case kQ: return b.attn_q_bias;
    case kK: return b.attn_k_bias;
    case kV: return b.attn_v_bias;
    case kO: return b.attn_output_bias;
    default: break;
  }
  return {};
}

const char* slot_proj_name(int slot) {
  switch (slot) {
    case kQ: return "q_proj";
    case kK: return "k_proj";
    case kV: return "v_proj";
    case kO: return "o_proj";
    case kGate: return "gate_proj";
    case kUp: return "up_proj";
    case kDown: return "down_proj";
    default: break;
  }
  return "proj";
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(uint8_t(v & 0xff));
  out.push_back(uint8_t((v >> 8) & 0xff));
  out.push_back(uint8_t((v >> 16) & 0xff));
  out.push_back(uint8_t((v >> 24) & 0xff));
}

void append_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xff));
}

void append_f32(std::vector<uint8_t>& out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  append_u32(out, u);
}

void append_f32_vec(std::vector<uint8_t>& out, const std::vector<float>& v) {
  const size_t off = out.size();
  out.resize(off + v.size() * 4);
  if (!v.empty())
    std::memcpy(out.data() + off, v.data(), v.size() * 4);
}

bool write_file_exact(const std::string& path, const uint8_t* data, size_t size,
                      std::string& err) {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
      err = "cannot create directory for " + path + ": " + ec.message();
      return false;
    }
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    err = "cannot open " + path + " for writing";
    return false;
  }
  if (size > 0)
    out.write(reinterpret_cast<const char*>(data), std::streamsize(size));
  out.flush();
  if (!out) {
    err = "cannot write " + path;
    return false;
  }
  return true;
}

bool write_text_file(const std::string& path, const std::string& text,
                     std::string& err) {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
      err = "cannot create directory for " + path + ": " + ec.message();
      return false;
    }
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    err = "cannot open " + path + " for writing";
    return false;
  }
  out << text;
  out.flush();
  if (!out) {
    err = "cannot write " + path;
    return false;
  }
  return true;
}

inline uint32_t rd_u32_at(const std::vector<uint8_t>& b, size_t& pos,
                          const char* what, std::string& err, bool& ok) {
  if (pos + 4 > b.size()) {
    err = std::string("truncated checkpoint while reading ") + what;
    ok = false;
    return 0;
  }
  const uint32_t v = rd_u32(b.data() + pos);
  pos += 4;
  return v;
}

inline uint64_t rd_u64_at(const std::vector<uint8_t>& b, size_t& pos,
                          const char* what, std::string& err, bool& ok) {
  if (pos + 8 > b.size()) {
    err = std::string("truncated checkpoint while reading ") + what;
    ok = false;
    return 0;
  }
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= uint64_t(b[pos + size_t(i)]) << (8 * i);
  pos += 8;
  return v;
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

Engine::Engine(const QloraConfig& cfg, const Gemma4Model& model, uint64_t T)
    : cfg_(cfg), model_(model), T_(T) {
  const auto& c = model.config;
  L_ = c.block_count;
  d_ = c.embedding_length;
  ff_ = c.feed_forward_length;
  per_ = c.per_layer_input;
  nq_ = c.head_count;
  nkv_ = c.head_count_kv;
  is_gemma_ = c.arch == ModelArch::Gemma4;
  eps_ = c.rms_epsilon;
  rank_ = cfg.lora_rank > 0 ? uint32_t(cfg.lora_rank) : 0;
  lora_scale_ =
      cfg.lora_rank > 0 ? float(cfg.lora_alpha / double(cfg.lora_rank)) : 1.0f;
  max_hd_ = 0;
  for (const auto& lc : model.plan)
    max_hd_ = std::max(max_hd_, lc.head_dim);
  max_qw_ = uint64_t(nq_) * max_hd_;
  max_kvw_ = uint64_t(nkv_) * max_hd_;
  const auto& ow = model.weights.output;
  if (ow.valid() && ow.numel() > 0 && ow.dims().size() == 2) {
    lm_weight_ = &ow;
  } else {
    lm_weight_ = &model.weights.token_embd;
  }
  vocab_ = lm_weight_ && lm_weight_->dims().size() == 2
               ? lm_weight_->dims()[1]
               : 0;
}

Engine::~Engine() {
#if defined(SONICBOOM_USE_CUDA)
  if (device_) qlora_detail::destroy_device(device_);
  device_ = nullptr;
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (vk_device_) qlora_vk_detail::destroy_device(vk_device_);
  vk_device_ = nullptr;
#endif
}

bool Engine::init_factors(std::string& err) {
  if (rank_ == 0) {
    err = "qlora: --lora rank must be positive";
    return false;
  }
  if (L_ == 0 || d_ == 0 || ff_ == 0 || nq_ == 0 || nkv_ == 0 ||
      nq_ % nkv_ != 0) {
    err = "qlora: unsupported model geometry";
    return false;
  }
  layer_factor_.assign(L_, {});
  for (auto& a : layer_factor_) a.fill(-1);
  factors_.clear();
  uint64_t state = 777;
  auto next_rand = [&state]() -> float {
    state = (state * 1103515245ull + 12345ull) % 2147483648ull;
    const double r = 2.0 * (double(state) / 2147483648.0) - 1.0;
    return float(0.01 * r);
  };
  for (uint32_t l = 0; l < L_; ++l) {
    const LayerConfig& lc = model_.plan[l];
    const uint32_t hd = lc.head_dim;
    if (hd == 0 || hd % 2 != 0) {
      err = "qlora: unsupported head_dim at layer " + std::to_string(l);
      return false;
    }
    const uint32_t qw = nq_ * hd;
    const uint32_t kvw = nkv_ * hd;
    std::array<uint32_t, kSlots> in_w{d_, d_, d_, qw, d_, d_, ff_};
    std::array<uint32_t, kSlots> out_w{qw, kvw, kvw, d_, ff_, ff_, d_};
    for (int slot = 0; slot < kSlots; ++slot) {
      if (is_gemma_ && !model_.config.has_kv(l) &&
          (slot == kK || slot == kV))
        continue;
      const QuantizedTensor& W = slot_weight(model_, l, slot);
      if (!W.valid() || W.dims().size() != 2) {
        err = "qlora: invalid base weight at layer " + std::to_string(l) +
              " slot " + std::to_string(slot);
        return false;
      }
      if (W.dims()[0] != in_w[size_t(slot)] ||
          W.dims()[1] != out_w[size_t(slot)]) {
        err = "qlora: base weight shape mismatch at layer " +
              std::to_string(l) + " slot " + std::to_string(slot);
        return false;
      }
      Factor A;
      A.layer = int(l);
      A.slot = slot;
      A.is_b = false;
      A.in = in_w[size_t(slot)];
      A.out = out_w[size_t(slot)];
      A.rank = rank_;
      A.dims = {uint64_t(A.in), uint64_t(rank_)};
      const size_t an = size_t(A.in) * rank_;
      A.val.resize(an);
      A.grad.assign(an, 0.0f);
      A.m1.assign(an, 0.0f);
      A.m2.assign(an, 0.0f);
      for (size_t i = 0; i < an; ++i) A.val[i] = next_rand();
      Factor B;
      B.layer = int(l);
      B.slot = slot;
      B.is_b = true;
      B.in = A.in;
      B.out = A.out;
      B.rank = rank_;
      B.dims = {uint64_t(rank_), uint64_t(B.out)};
      const size_t bn = size_t(rank_) * B.out;
      B.val.assign(bn, 0.0f);
      B.grad.assign(bn, 0.0f);
      B.m1.assign(bn, 0.0f);
      B.m2.assign(bn, 0.0f);
      const int ai = int(factors_.size());
      factors_.push_back(std::move(A));
      factors_.push_back(std::move(B));
      layer_factor_[size_t(l)][size_t(slot)] = ai;
    }
  }
  return true;
}

namespace {

std::string normalize_backend(const char* raw) {
  if (!raw) return {};
  std::string out;
  for (const unsigned char c : std::string_view(raw)) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

}  // namespace

bool Engine::init_device(std::string& err) {
  backend_ = Backend::Cpu;
  has_device_ = false;
  std::string mode = normalize_backend(cfg_.backend.c_str());
  const std::string env = normalize_backend(std::getenv("SONICBOOM_BACKEND"));
  bool from_env = false;
  if (mode.empty()) {
    if (!env.empty()) {
      mode = env;
      from_env = true;
    } else {
      mode = cfg_.use_cuda ? "cuda" : "cpu";
    }
  } else if (mode == "auto" && !env.empty()) {
    mode = env;
    from_env = true;
  }
  if (mode == "auto") {
    bool picked = false;
#if defined(SONICBOOM_USE_CUDA)
    if (quant::cuda_available()) {
      mode = "cuda";
      picked = true;
    }
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
    if (!picked && sonicboom::vulkan::vulkan_runtime_available()) {
      mode = "vulkan";
      picked = true;
    }
#endif
    if (!picked) mode = "cpu";
  }
  if (mode == "cpu") return true;
  if (mode == "cuda") {
#if defined(SONICBOOM_USE_CUDA)
    std::string derr;
    device_ = qlora_detail::create_device(derr);
    if (!device_) {
      err = "qlora: cannot initialize CUDA device: " + derr;
      return false;
    }
    auto upload = [&](const QuantizedTensor& W) -> bool {
      std::string uerr;
      if (!qlora_detail::upload_weight(*device_, W, uerr)) {
        err = "qlora: cannot upload packed base weight: " + uerr;
        return false;
      }
      return true;
    };
    for (uint32_t l = 0; l < L_; ++l) {
      for (int slot = 0; slot < kSlots; ++slot) {
        if (layer_factor_[size_t(l)][size_t(slot)] < 0) continue;
        if (!upload(slot_weight(model_, l, slot))) return false;
      }
    }
    if (!lm_weight_ || !upload(*lm_weight_)) return false;
    qlora_detail::sample_peak(*device_);
    has_device_ = true;
    backend_ = Backend::Cuda;
    return true;
#else
    err = "qlora: CUDA training requested, but this build was compiled without "
          "CUDA (SONICBOOM_USE_CUDA=OFF)";
    return false;
#endif
  }
  if (mode == "vulkan") {
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
    std::string verr;
    vk_device_ = qlora_vk_detail::create_device(verr);
    if (!vk_device_) {
      err = "qlora: cannot initialize Vulkan device: " + verr;
      return false;
    }
    auto upload = [&](const QuantizedTensor& W) -> bool {
      std::string uerr;
      if (!qlora_vk_detail::upload_weight(*vk_device_, W, uerr)) {
        err = "qlora: cannot upload packed base weight: " + uerr;
        return false;
      }
      return true;
    };
    for (uint32_t l = 0; l < L_; ++l) {
      for (int slot = 0; slot < kSlots; ++slot) {
        if (layer_factor_[size_t(l)][size_t(slot)] < 0) continue;
        if (!upload(slot_weight(model_, l, slot))) return false;
      }
    }
    if (!lm_weight_ || !upload(*lm_weight_)) return false;
    qlora_vk_detail::sample_peak(*vk_device_);
    backend_ = Backend::Vulkan;
    return true;
#else
    err = "qlora: Vulkan training requested, but this build was compiled "
          "without Vulkan (SONICBOOM_USE_VULKAN=OFF)";
    return false;
#endif
  }
  err = std::string(from_env ? "invalid SONICBOOM_BACKEND value '"
                             : "invalid QLoRA backend '") +
        mode + "' (expected auto|cuda|vulkan|cpu)";
  return false;
}

bool Engine::init(std::string& err) {
  if (cfg_.model_path.empty()) {
    err = "qlora: model path is empty";
    return false;
  }
  if (cfg_.shards_dir.empty()) {
    err = "qlora: shards directory is empty";
    return false;
  }
  if (cfg_.epochs < 1 || cfg_.grad_accum < 1 || cfg_.lora_rank < 1) {
    err = "qlora: --epochs, --grad-accum and --lora rank must be positive";
    return false;
  }
  if (cfg_.max_steps < 0 || cfg_.save_every_steps < 0) {
    err = "qlora: --max-steps and --save-every-steps must be non-negative";
    return false;
  }
  if (!std::isfinite(cfg_.lora_alpha) || !std::isfinite(cfg_.lr) ||
      !std::isfinite(cfg_.min_lr) || !std::isfinite(cfg_.warmup_fraction) ||
      !std::isfinite(cfg_.weight_decay) || !std::isfinite(cfg_.grad_clip)) {
    err = "qlora: non-finite training hyper-parameter";
    return false;
  }
  if (cfg_.lr < 0.0 || cfg_.min_lr < 0.0 || cfg_.warmup_fraction < 0.0 ||
      cfg_.weight_decay < 0.0 || cfg_.grad_clip < 0.0) {
    err = "qlora: training hyper-parameters must be non-negative";
    return false;
  }
  if (cfg_.checkpoint_mode != "auto" && cfg_.checkpoint_mode != "all" &&
      cfg_.checkpoint_mode != "none") {
    err = "qlora: --checkpoint must be auto, all or none";
    return false;
  }
  const auto& c = model_.config;
  if (c.block_count == 0 || c.embedding_length == 0 ||
      c.feed_forward_length == 0 || c.head_count == 0 ||
      c.head_count_kv == 0 || c.head_count % c.head_count_kv != 0 ||
      c.rms_epsilon <= 0.0f) {
    err = "qlora: invalid model configuration";
    return false;
  }
  if ((c.arch != ModelArch::Gemma4 && c.arch != ModelArch::Qwen2)) {
    err = "qlora: only Gemma 4 and Qwen2 quantized GGUF models are supported";
    return false;
  }
  if (max_hd_ == 0 || max_hd_ % 2 != 0) {
    err = "qlora: invalid head_dim";
    return false;
  }
  if (!lm_weight_ || !lm_weight_->valid() || lm_weight_->dims().size() != 2 ||
      lm_weight_->dims()[0] != d_ || lm_weight_->dims()[1] == 0) {
    err = "qlora: invalid lm head / token embedding weight";
    return false;
  }
  if (is_gemma_ && per_ == 0) {
    err = "qlora: Gemma model has no per-layer input dimension";
    return false;
  }
  if (model_.weights.output_norm.size() < d_) {
    err = "qlora: missing output norm weight";
    return false;
  }
  if (is_gemma_) {
    const auto& pw = model_.weights.per_layer_token_embd;
    if (!pw.valid() || pw.dims().size() != 2 ||
        pw.dims()[0] != uint64_t(L_) * per_ || pw.dims()[1] != vocab_) {
      err = "qlora: invalid per-layer token embedding weight";
      return false;
    }
    if (model_.weights.per_layer_model_proj.size() <
            uint64_t(L_) * per_ * d_ ||
        model_.weights.per_layer_proj_norm.size() < per_) {
      err = "qlora: invalid per-layer input projection weights";
      return false;
    }
  }
  if (!init_factors(err)) return false;
  if (!init_device(err)) return false;

  const size_t Td = size_t(T_) * d_;
  const size_t Tff = size_t(T_) * ff_;
  const size_t Tper = size_t(T_) * per_;
  auto vec = [](size_t n) { return std::vector<float>(n, 0.0f); };
  cache_.hs.resize(L_ + 1);
  for (auto& h : cache_.hs) h = vec(Td);
  cache_.ple_ctx = vec(is_gemma_ ? size_t(L_) * Tper : 0);
  cache_.h_norm = vec(Td);
  cache_.q_raw = vec(size_t(T_) * max_qw_);
  cache_.q_normed = vec(size_t(T_) * max_qw_);
  cache_.q_rope = vec(size_t(T_) * max_qw_);
  cache_.k_raw = vec(size_t(T_) * max_kvw_);
  cache_.k_normed = vec(size_t(T_) * max_kvw_);
  cache_.k_rope = vec(size_t(T_) * max_kvw_);
  cache_.v_raw = vec(size_t(T_) * max_kvw_);
  cache_.v_eff = vec(size_t(T_) * max_kvw_);
  cache_.attn_out = vec(size_t(T_) * max_qw_);
  cache_.attn_proj = vec(Td);
  cache_.o_post = vec(Td);
  cache_.x1 = vec(Td);
  cache_.ffn_in = vec(Td);
  cache_.ffn_proj = vec(Td);
  cache_.gate_raw = vec(Tff);
  cache_.gate_act = vec(Tff);
  cache_.up = vec(Tff);
  cache_.act = vec(Tff);
  cache_.x2 = vec(Td);
  cache_.ple_a = vec(Tper);
  cache_.ple_b = vec(Tper);
  cache_.ple_g1 = vec(Td);
  cache_.ple_g2 = vec(Td);
  cache_.lh.resize(kSlots);
  for (auto& h : cache_.lh) h = vec(size_t(T_) * rank_);
  cache_.probs = vec(size_t(T_) * nq_ * T_);
  cache_.dS = vec(size_t(T_) * nq_ * T_);
  cache_.donor_k.resize(L_);
  cache_.donor_v.resize(L_);
  cache_.donor_dk.resize(L_);
  cache_.donor_dv.resize(L_);
  for (uint32_t l = 0; l < L_; ++l) {
    if (!model_.config.has_kv(l)) continue;
    const uint32_t kvw = nkv_ * model_.plan[l].head_dim;
    const size_t n = size_t(T_) * kvw;
    cache_.donor_k[l] = vec(n);
    cache_.donor_v[l] = vec(n);
    cache_.donor_dk[l] = vec(n);
    cache_.donor_dv[l] = vec(n);
  }
  return true;
}

bool Engine::cpu_fwd(const QuantizedTensor& W, const float* X, uint64_t rows,
                     float* Y, std::string& err) const {
  if (!W.valid() || W.dims().size() != 2 || rows == 0) {
    err = "qlora: invalid quantized base weight";
    return false;
  }
  const uint64_t cols = W.dims()[0];
  const uint64_t orows = W.dims()[1];
  if (cols == 0 || orows == 0) {
    err = "qlora: empty quantized base weight";
    return false;
  }
  std::atomic<bool> bad{false};
  ThreadPool::instance().parallel_for(0, orows, [&](uint64_t b, uint64_t e) {
    std::vector<float> wr(size_t{cols});
    for (uint64_t r = b; r < e; ++r) {
      if (!quant::dequantize_row_f32(W, r, wr.data(), cols)) {
        bad.store(true);
        return;
      }
      for (uint64_t t = 0; t < rows; ++t) {
        const float* xr = X + t * cols;
        double acc = 0.0;
        for (uint64_t c = 0; c < cols; ++c)
          acc += double(xr[c]) * double(wr[size_t(c)]);
        Y[t * orows + r] = float(acc);
      }
    }
  });
  if (bad.load()) {
    err = "qlora: dequantize failed during CPU linear forward";
    return false;
  }
  return true;
}

bool Engine::cpu_bwd(const QuantizedTensor& W, const float* dY, uint64_t rows,
                     float* dX, std::string& err) const {
  if (!W.valid() || W.dims().size() != 2 || rows == 0) {
    err = "qlora: invalid quantized base weight";
    return false;
  }
  const uint64_t cols = W.dims()[0];
  const uint64_t orows = W.dims()[1];
  if (cols == 0 || orows == 0) {
    err = "qlora: empty quantized base weight";
    return false;
  }
  const uint64_t total = rows * cols;
  std::vector<double> acc(size_t(total), 0.0);
  const uint64_t target_buf = 4194304;
  const uint64_t chunk =
      std::max<uint64_t>(1, std::min<uint64_t>(orows,
                                               target_buf / std::max<uint64_t>(1, cols)));
  std::vector<float> wbuf;
  for (uint64_t r0 = 0; r0 < orows; r0 += chunk) {
    const uint64_t n = std::min<uint64_t>(chunk, orows - r0);
    wbuf.assign(size_t(n * cols), 0.0f);
    std::atomic<bool> bad{false};
    ThreadPool::instance().parallel_for(0, n, [&](uint64_t b, uint64_t e) {
      for (uint64_t rr = b; rr < e; ++rr) {
        if (!quant::dequantize_row_f32(W, r0 + rr,
                                       wbuf.data() + rr * cols, cols)) {
          bad.store(true);
          return;
        }
      }
    });
    if (bad.load()) {
      err = "qlora: dequantize failed during CPU linear backward";
      return false;
    }
    ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
      for (uint64_t idx = b; idx < e; ++idx) {
        const uint64_t t = idx / cols;
        const uint64_t c = idx % cols;
        double a = acc[size_t(idx)];
        for (uint64_t rr = 0; rr < n; ++rr)
          a += double(dY[t * orows + r0 + rr]) *
               double(wbuf[size_t(rr * cols + c)]);
        acc[size_t(idx)] = a;
      }
    });
  }
  ThreadPool::instance().parallel_for(0, total, [&](uint64_t b, uint64_t e) {
    for (uint64_t idx = b; idx < e; ++idx)
      dX[idx] = float(acc[size_t(idx)]);
  });
  return true;
}

bool Engine::base_fwd(const QuantizedTensor& W, const float* X, uint64_t rows,
                      float* Y, std::string& err) {
#if defined(SONICBOOM_USE_CUDA)
  if (backend_ == Backend::Cuda && has_device_ && device_)
    return qlora_detail::linear_forward(*device_, W, X, rows, Y, err);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (backend_ == Backend::Vulkan && vk_device_)
    return qlora_vk_detail::linear_forward(*vk_device_, W, X, rows, Y, err);
#endif
  return cpu_fwd(W, X, rows, Y, err);
}

bool Engine::base_bwd(const QuantizedTensor& W, const float* dY, uint64_t rows,
                      float* dX, std::string& err) {
#if defined(SONICBOOM_USE_CUDA)
  if (backend_ == Backend::Cuda && has_device_ && device_)
    return qlora_detail::linear_backward(*device_, W, dY, rows, dX, err);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (backend_ == Backend::Vulkan && vk_device_)
    return qlora_vk_detail::linear_backward(*vk_device_, W, dY, rows, dX, err);
#endif
  return cpu_bwd(W, dY, rows, dX, err);
}

bool Engine::lora_fwd(int layer, int slot, const QuantizedTensor& W,
                      const float* X, uint64_t rows, float* Y,
                      const float* bias, std::string& err) {
  const uint64_t cols = W.dims()[0];
  const uint64_t orows = W.dims()[1];
  if (!base_fwd(W, X, rows, Y, err)) return false;
  add_bias_rows(Y, rows, orows, bias);
  const int ai = layer_factor_[static_cast<size_t>(layer)][static_cast<size_t>(slot)];
  if (ai < 0) return true;
  if (static_cast<size_t>(ai) + 1 >= factors_.size()) {
    err = "qlora: internal factor index out of range";
    return false;
  }
  Factor& A = factors_[static_cast<size_t>(ai)];
  Factor& B = factors_[static_cast<size_t>(ai) + 1];
  if (A.in != cols || A.out != orows || B.out != orows ||
      A.rank != rank_ || B.rank != rank_ || A.is_b || !B.is_b) {
    err = "qlora: factor shape mismatch";
    return false;
  }
  std::vector<float>& H = cache_.lh[static_cast<size_t>(slot)];
  if (H.size() < size_t(rows) * rank_) H.assign(size_t(rows) * rank_, 0.0f);
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* xr = X + t * cols;
      float* hr = H.data() + t * rank_;
      for (uint32_t k = 0; k < rank_; ++k) {
        double acc = 0.0;
        for (uint64_t c = 0; c < cols; ++c)
          acc += double(xr[c]) * double(A.val[size_t(c) * rank_ + k]);
        hr[k] = float(acc);
      }
    }
  });
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    std::vector<float> zrow(size_t(orows), 0.0f);
    for (uint64_t t = b; t < e; ++t) {
      std::fill(zrow.begin(), zrow.end(), 0.0f);
      const float* hr = H.data() + t * rank_;
      for (uint32_t k = 0; k < rank_; ++k) {
        const float hk = hr[k];
        if (hk == 0.0f) continue;
        const float* brow = B.val.data() + size_t(k) * orows;
        for (uint64_t o = 0; o < orows; ++o) zrow[size_t(o)] += hk * brow[o];
      }
      float* yr = Y + t * orows;
      for (uint64_t o = 0; o < orows; ++o)
        yr[o] += lora_scale_ * zrow[size_t(o)];
    }
  });
  return true;
}

bool Engine::lora_bwd(int layer, int slot, const QuantizedTensor& W,
                      const float* X, const float* dY, uint64_t rows,
                      float* dX, std::string& err) {
  const uint64_t in = W.dims()[0];
  const uint64_t out = W.dims()[1];
  if (!base_bwd(W, dY, rows, dX, err)) return false;
  const int ai = layer_factor_[static_cast<size_t>(layer)][static_cast<size_t>(slot)];
  if (ai < 0) return true;
  if (static_cast<size_t>(ai) + 1 >= factors_.size()) {
    err = "qlora: internal factor index out of range";
    return false;
  }
  Factor& A = factors_[static_cast<size_t>(ai)];
  Factor& B = factors_[static_cast<size_t>(ai) + 1];
  if (A.in != in || A.out != out || B.out != out || A.rank != rank_ ||
      B.rank != rank_) {
    err = "qlora: factor shape mismatch";
    return false;
  }
  const std::vector<float>& H = cache_.lh[static_cast<size_t>(slot)];
  if (H.size() < size_t(rows) * rank_) {
    err = "qlora: missing LoRA forward cache";
    return false;
  }
  std::vector<float> dH(size_t(rows) * rank_, 0.0f);
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* dyr = dY + t * out;
      float* dhr = dH.data() + t * rank_;
      for (uint32_t k = 0; k < rank_; ++k) {
        double acc = 0.0;
        const float* brow = B.val.data() + size_t(k) * out;
        for (uint64_t o = 0; o < out; ++o)
          acc += double(dyr[o]) * double(brow[o]);
        dhr[k] = float(double(lora_scale_) * acc);
      }
    }
  });
  // dB = scale * H^T * dY
  ThreadPool::instance().parallel_for(0, rank_, [&](uint64_t kb, uint64_t ke) {
    for (uint64_t k = kb; k < ke; ++k) {
      float* g = B.grad.data() + k * out;
      for (uint64_t t = 0; t < rows; ++t) {
        const float hk = lora_scale_ * H[t * rank_ + k];
        if (hk == 0.0f) continue;
        const float* dyr = dY + t * out;
        for (uint64_t o = 0; o < out; ++o) g[o] += hk * dyr[o];
      }
    }
  });
  // dA = X^T * dH
  ThreadPool::instance().parallel_for(0, in, [&](uint64_t cb, uint64_t ce) {
    for (uint64_t c = cb; c < ce; ++c) {
      float* g = A.grad.data() + c * rank_;
      for (uint64_t t = 0; t < rows; ++t) {
        const float xv = X[t * in + c];
        if (xv == 0.0f) continue;
        const float* dhr = dH.data() + t * rank_;
        for (uint32_t k = 0; k < rank_; ++k) g[k] += xv * dhr[k];
      }
    }
  });
  // dX += dH * A^T
  ThreadPool::instance().parallel_for(0, rows, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* dhr = dH.data() + t * rank_;
      float* dxr = dX + t * in;
      for (uint64_t c = 0; c < in; ++c) {
        const float* arow = A.val.data() + c * rank_;
        double acc = 0.0;
        for (uint32_t k = 0; k < rank_; ++k)
          acc += double(dhr[k]) * double(arow[k]);
        dxr[c] += float(acc);
      }
    }
  });
  return true;
}

void Engine::zero_grad() {
  for (auto& f : factors_) std::fill(f.grad.begin(), f.grad.end(), 0.0f);
}

void Engine::scale_grads(float inv) {
  for (auto& f : factors_) {
    for (float& g : f.grad) g *= inv;
  }
}

double Engine::clip_and_step(float lr, double grad_clip, uint64_t step) {
  std::vector<float*> ptrs;
  std::vector<size_t> sizes;
  ptrs.reserve(factors_.size());
  sizes.reserve(factors_.size());
  for (auto& f : factors_) {
    ptrs.push_back(f.grad.data());
    sizes.push_back(f.grad.size());
  }
  const double norm = clip_grad_norm_inplace(
      std::span<float* const>(ptrs.data(), ptrs.size()),
      std::span<const std::size_t>(sizes.data(), sizes.size()), grad_clip);
  AdamWConfig acfg;
  acfg.lr = lr;
  acfg.beta1 = 0.9f;
  acfg.beta2 = 0.999f;
  acfg.eps = 1e-8f;
  acfg.weight_decay = float(cfg_.weight_decay);
  for (auto& f : factors_)
    adamw_f32(f.val.data(), f.grad.data(), f.m1.data(), f.m2.data(),
              f.val.size(), acfg, step);
  return norm;
}

int64_t Engine::factor_param_count() const {
  int64_t total = 0;
  for (const auto& f : factors_) total += int64_t(f.val.size());
  return total;
}

int64_t Engine::peak_device_bytes() const {
#if defined(SONICBOOM_USE_CUDA)
  if (backend_ == Backend::Cuda && has_device_ && device_)
    return qlora_detail::peak_bytes(*device_);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (backend_ == Backend::Vulkan && vk_device_)
    return qlora_vk_detail::peak_bytes(*vk_device_);
#endif
  return 0;
}

int64_t Engine::total_device_bytes() const {
#if defined(SONICBOOM_USE_CUDA)
  if (backend_ == Backend::Cuda && has_device_ && device_)
    return qlora_detail::total_bytes(*device_);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (backend_ == Backend::Vulkan && vk_device_)
    return qlora_vk_detail::total_bytes(*vk_device_);
#endif
  return 0;
}

void Engine::sample_device_peak() {
#if defined(SONICBOOM_USE_CUDA)
  if (backend_ == Backend::Cuda && has_device_ && device_)
    qlora_detail::sample_peak(*device_);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (backend_ == Backend::Vulkan && vk_device_)
    qlora_vk_detail::sample_peak(*vk_device_);
#endif
}

// ---------------------------------------------------------------------------
// Checkpointing (SBCKPT1, byte-compatible with the Scheme trainer)
// ---------------------------------------------------------------------------

void serialize_ckpt(const std::vector<Factor>& factors, int64_t next_step,
                    std::vector<uint8_t>& out) {
  out.clear();
  const char magic[8] = {'S', 'B', 'C', 'K', 'P', 'T', '1', '\n'};
  out.insert(out.end(), magic, magic + 8);
  const uint64_t count = uint64_t(factors.size()) * 3 + 1;
  append_u64(out, count);
  auto add_entry = [&](const std::string& name, uint32_t rank,
                       const uint64_t* dims, const float* data, size_t n) {
    append_u32(out, uint32_t(name.size()));
    out.insert(out.end(), name.begin(), name.end());
    out.push_back(0);  // dtype float32
    append_u32(out, rank);
    for (uint32_t i = 0; i < rank; ++i) append_u64(out, dims[i]);
    append_u64(out, uint64_t(n) * 4);
    const size_t off = out.size();
    out.resize(off + n * 4);
    if (n > 0) std::memcpy(out.data() + off, data, n * 4);
  };
  for (int pass = 0; pass < 3; ++pass) {
    const char prefix = pass == 0 ? 'a' : (pass == 1 ? 'm' : 'v');
    for (size_t i = 0; i < factors.size(); ++i) {
      const Factor& f = factors[i];
      std::string name(1, prefix);
      name += std::to_string(i);
      const std::vector<float>& vec =
          pass == 0 ? f.val : (pass == 1 ? f.m1 : f.m2);
      add_entry(name, 2, f.dims.data(), vec.data(), vec.size());
    }
  }
  append_u32(out, 4);
  out.insert(out.end(), {'s', 't', 'e', 'p'});
  out.push_back(0);
  append_u32(out, 0);
  append_u64(out, 4);
  append_f32(out, float(next_step));
}

bool Engine::save_checkpoint(const std::string& path, int64_t next_step,
                             std::string& err) {
  if (path.empty()) {
    err = "checkpoint path is empty";
    return false;
  }
  std::vector<uint8_t> bytes;
  serialize_ckpt(factors_, next_step, bytes);
  return write_file_exact(path, bytes.data(), bytes.size(), err);
}

bool Engine::save_checkpoint_atomic(const std::string& path, int64_t next_step,
                                    std::string& err) {
  if (path.empty()) {
    err = "checkpoint path is empty";
    return false;
  }
  const std::string tmp = path + ".tmp." + std::to_string(long(getpid()));
  std::vector<uint8_t> bytes;
  serialize_ckpt(factors_, next_step, bytes);
  if (!write_file_exact(tmp, bytes.data(), bytes.size(), err)) {
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    err = "cannot move " + tmp + " to " + path + ": " + ec.message();
    std::filesystem::remove(tmp, ec);
    return false;
  }
  return true;
}

bool Engine::load_checkpoint(const std::string& path, int64_t& next_step,
                             std::string& err) {
  std::vector<uint8_t> b;
  if (!read_file_bytes(path, b, err)) return false;
  if (b.size() < 16 || std::memcmp(b.data(), "SBCKPT1\n", 8) != 0) {
    err = path + " is not a SonicBoom checkpoint";
    return false;
  }
  size_t pos = 8;
  bool ok = true;
  const uint64_t count = rd_u64_at(b, pos, "entry count", err, ok);
  if (!ok) return false;
  const uint64_t want = uint64_t(factors_.size()) * 3 + 1;
  if (count != want) {
    err = path + " holds " + std::to_string(count) +
          " entries but this model expects " + std::to_string(want) +
          " (LoRA rank mismatch)";
    return false;
  }
  for (uint64_t idx = 0; idx < count; ++idx) {
    const uint32_t nlen = rd_u32_at(b, pos, "name length", err, ok);
    if (!ok) return false;
    if (pos + nlen > b.size()) {
      err = "truncated checkpoint while reading entry name";
      return false;
    }
    const std::string name(reinterpret_cast<const char*>(b.data() + pos),
                           nlen);
    pos += nlen;
    if (pos + 1 > b.size()) {
      err = "truncated checkpoint while reading dtype";
      return false;
    }
    const uint8_t dtype = b[pos++];
    if (dtype != 0) {
      err = path + ": entry " + name + " is not float32";
      return false;
    }
    const uint32_t rank = rd_u32_at(b, pos, "rank", err, ok);
    if (!ok) return false;
    uint64_t dims[4] = {0, 0, 0, 0};
    if (rank > 4) {
      err = "unsupported checkpoint tensor rank";
      return false;
    }
    for (uint32_t i = 0; i < rank; ++i) {
      dims[i] = rd_u64_at(b, pos, "dimension", err, ok);
      if (!ok) return false;
    }
    const uint64_t nbytes = rd_u64_at(b, pos, "byte count", err, ok);
    if (!ok) return false;
    if (pos + nbytes > b.size() || nbytes % 4 != 0) {
      err = "truncated checkpoint while reading " + name;
      return false;
    }
    const size_t n = size_t(nbytes / 4);
    const uint8_t* src = b.data() + pos;
    if (idx == uint64_t(factors_.size()) * 3) {
      if (name != "step" || rank != 0 || n != 1) {
        err = "malformed step entry in checkpoint";
        return false;
      }
      float sf = 0.0f;
      std::memcpy(&sf, src, 4);
      if (!std::isfinite(sf) || sf < 1.0f) {
        err = "invalid step counter in checkpoint";
        return false;
      }
      next_step = int64_t(std::llround(double(sf)));
    } else {
      const size_t fi = size_t(idx % factors_.size());
      const size_t pass = size_t(idx / factors_.size());
      const char prefix = pass == 0 ? 'a' : (pass == 1 ? 'm' : 'v');
      std::string expect(1, prefix);
      expect += std::to_string(fi);
      if (name != expect) {
        err = "checkpoint entry " + std::to_string(idx) + " is named " +
              name + ", expected " + expect;
        return false;
      }
      Factor& f = factors_[fi];
      if (rank != 2 || dims[0] != f.dims[0] || dims[1] != f.dims[1] ||
          n != f.val.size()) {
        err = "checkpoint entry " + name +
              " does not match the configured LoRA rank/shape";
        return false;
      }
      std::vector<float>& dst =
          pass == 0 ? f.val : (pass == 1 ? f.m1 : f.m2);
      if (n > 0) std::memcpy(dst.data(), src, n * 4);
      // (src is unaligned because the SBCKPT1 entry header length is not a
      // multiple of four; memcpy reads it safely.)
    }
    pos += size_t(nbytes);
  }
  if (pos != b.size()) {
    err = path + ": trailing bytes after the last checkpoint entry";
    return false;
  }
  for (auto& f : factors_) std::fill(f.grad.begin(), f.grad.end(), 0.0f);
  return true;
}

// ---------------------------------------------------------------------------
// Adapter / merged export
// ---------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string fmt_double(double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return std::string(buf);
}

bool Engine::export_adapter(const std::string& dir, std::string& err) const {
  if (dir.empty()) {
    err = "adapter export directory is empty";
    return false;
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    err = "cannot create export directory " + dir + ": " + ec.message();
    return false;
  }
  std::vector<uint8_t> bin;
  std::string pieces;
  bool first = true;
  auto add_tensor = [&](const std::string& name, uint64_t d0, uint64_t d1,
                        const std::vector<float>& vals) {
    const uint64_t begin = bin.size();
    const size_t off = bin.size();
    bin.resize(off + vals.size() * 4);
    if (!vals.empty())
      std::memcpy(bin.data() + off, vals.data(), vals.size() * 4);
    const uint64_t end = bin.size();
    if (!first) pieces += ',';
    first = false;
    pieces += '"';
    pieces += name;
    pieces += "\":{\"dtype\":\"F32\",\"shape\":[";
    pieces += std::to_string(d0);
    pieces += ',';
    pieces += std::to_string(d1);
    pieces += "],\"data_offsets\":[";
    pieces += std::to_string(begin);
    pieces += ',';
    pieces += std::to_string(end);
    pieces += "]}";
  };
  bool has_proj[kSlots] = {false, false, false, false, false, false, false};
  for (size_t i = 0; i + 1 < factors_.size(); i += 2) {
    const Factor& A = factors_[i];
    const Factor& B = factors_[i + 1];
    if (A.is_b || !B.is_b || A.rank != rank_ || B.rank != rank_ ||
        A.layer != B.layer || A.slot != B.slot) {
      err = "qlora: malformed factor pair";
      return false;
    }
    has_proj[A.slot] = true;
    const char* scope = A.slot <= kO ? "self_attn" : "mlp";
    const std::string prefix = "model.layers." +
                               std::to_string(A.layer) + "." + scope + "." +
                               slot_proj_name(A.slot);
    // PEFT lora_A: [rank, in], row-major (k, c) = A[c, k].
    std::vector<float> av(size_t(rank_) * A.in);
    for (uint32_t k = 0; k < rank_; ++k)
      for (uint32_t c = 0; c < A.in; ++c)
        av[size_t(k) * A.in + c] = A.val[size_t(c) * rank_ + k];
    // PEFT lora_B: [out, rank], row-major (o, k) = B[k, o].
    std::vector<float> bv(size_t(B.out) * rank_);
    for (uint32_t o = 0; o < B.out; ++o)
      for (uint32_t k = 0; k < rank_; ++k)
        bv[size_t(o) * rank_ + k] = B.val[size_t(k) * B.out + o];
    add_tensor(prefix + ".lora_A.weight", rank_, A.in, av);
    add_tensor(prefix + ".lora_B.weight", B.out, rank_, bv);
  }
  std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
  if (!pieces.empty()) {
    header += ',';
    header += pieces;
  }
  header += '}';
  while ((header.size() + 8) % 8 != 0) header.push_back(' ');
  {
    const std::string path = dir + "/adapter_model.safetensors";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = "cannot open " + path + " for writing";
      return false;
    }
    const uint64_t hlen = header.size();
    uint8_t hbuf[8];
    for (int i = 0; i < 8; ++i) hbuf[i] = uint8_t((hlen >> (8 * i)) & 0xff);
    out.write(reinterpret_cast<const char*>(hbuf), 8);
    out.write(header.data(), std::streamsize(header.size()));
    if (!bin.empty())
      out.write(reinterpret_cast<const char*>(bin.data()),
                std::streamsize(bin.size()));
    out.flush();
    if (!out) {
      err = "cannot write " + path;
      return false;
    }
  }
  std::string mods;
  const char* names[kSlots] = {"q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"};
  bool first_mod = true;
  for (int s = 0; s < kSlots; ++s) {
    if (!has_proj[s]) continue;
    if (!first_mod) mods += ',';
    first_mod = false;
    mods += '"';
    mods += names[s];
    mods += '"';
  }
  const std::string base =
      json_escape(std::filesystem::path(cfg_.model_path).filename().string());
  std::string cfg_json = "{\n";
  cfg_json += "  \"base_model_name_or_path\": \"" + base + "\",\n";
  cfg_json += "  \"bias\": \"none\",\n";
  cfg_json += "  \"fan_in_fan_out\": false,\n";
  cfg_json += "  \"inference_mode\": true,\n";
  cfg_json += "  \"lora_alpha\": " + fmt_double(cfg_.lora_alpha) + ",\n";
  cfg_json += "  \"lora_dropout\": 0.0,\n";
  cfg_json += "  \"modules_to_save\": null,\n";
  cfg_json += "  \"peft_type\": \"LORA\",\n";
  cfg_json += "  \"r\": " + std::to_string(rank_) + ",\n";
  cfg_json += "  \"target_modules\": [" + mods + "],\n";
  cfg_json += "  \"task_type\": \"CAUSAL_LM\"\n";
  cfg_json += "}\n";
  return write_text_file(dir + "/adapter_config.json", cfg_json, err);
}

bool Engine::export_merged(const std::string& dir, std::string& err) const {
  if (!export_adapter(dir, err)) return false;
  const std::string base =
      std::filesystem::path(cfg_.model_path).filename().string();
  std::string note;
  note += "QLoRA merged export\n";
  note += "===================\n\n";
  note += "Base model: " + base + "\n\n";
  note += "The base model is a packed quantized GGUF. Its projections cannot be\n";
  note += "merged in place without dequantizing every weight and re-quantizing the\n";
  note += "result, which would change the base numerics. The trained LoRA adapter\n";
  note += "is therefore exported here in standard PEFT format:\n";
  note += "  adapter_model.safetensors\n";
  note += "  adapter_config.json\n";
  note += "Load it together with the base model, or merge it in float space with\n";
  note += "PEFT tooling and quantize the merged weights separately.\n";
  return write_text_file(dir + "/MERGE-NOTE.txt", note, err);
}

// ---------------------------------------------------------------------------
// Forward / loss / backward orchestration
// ---------------------------------------------------------------------------

bool Engine::forward_sample(const Sample& smp, std::string& err) {
  if (smp.ids.size() != T_) {
    err = "qlora: sample sequence length mismatch";
    return false;
  }
  const auto& tok = model_.weights.token_embd;
  if (!tok.valid() || tok.dims().size() != 2 || tok.dims()[0] != d_) {
    err = "qlora: invalid token embedding weight";
    return false;
  }
  float* h0 = cache_.hs[0].data();
  const float emb_scale = is_gemma_ ? std::sqrt(float(d_)) : 1.0f;
  for (uint64_t t = 0; t < T_; ++t) {
    const uint64_t id = smp.ids[t];
    if (id >= tok.dims()[1] || id >= vocab_) {
      err = "qlora: token id out of range";
      return false;
    }
    float* row = h0 + t * d_;
    if (!quant::dequantize_row_f32(tok, id, row, d_)) {
      err = "qlora: token embedding dequantize failed";
      return false;
    }
    if (emb_scale != 1.0f)
      for (uint32_t i = 0; i < d_; ++i) row[i] *= emb_scale;
  }
  if (is_gemma_) gemma_ple_precompute(smp);
  for (uint32_t l = 0; l < L_; ++l) {
    const bool ok = is_gemma_
                        ? gemma_block_fwd(l, cache_.hs[l].data(),
                                          cache_.hs[l + 1].data(), err)
                        : qwen2_block_fwd(l, cache_.hs[l].data(),
                                          cache_.hs[l + 1].data(), err);
    if (!ok) return false;
  }
  return true;
}

bool Engine::loss_and_grad_last(const Sample& smp, double& loss_sum,
                                bool want_grad,
                                std::vector<float>& d_hidden,
                                std::string& err) {
  loss_sum = 0.0;
  std::vector<int64_t> poss;
  std::vector<int32_t> labs;
  poss.reserve(size_t(T_));
  labs.reserve(size_t(T_));
  for (uint64_t t = 0; t < T_; ++t) {
    if (t < smp.labels.size() && smp.labels[t] >= 0) {
      if (uint64_t(smp.labels[t]) >= vocab_) {
        err = "qlora: label id out of vocabulary";
        return false;
      }
      poss.push_back(int64_t(t));
      labs.push_back(smp.labels[t]);
    }
  }
  if (poss.empty()) {
    if (want_grad) d_hidden.assign(size_t(T_) * d_, 0.0f);
    return true;
  }
  const size_t n = poss.size();
  if (model_.weights.output_norm.size() < d_) {
    err = "qlora: missing output norm weight";
    return false;
  }
  std::vector<float> x_lab(n * size_t(d_));
  for (size_t r = 0; r < n; ++r)
    std::memcpy(x_lab.data() + r * d_,
                cache_.hs[L_].data() + size_t(poss[r]) * d_,
                size_t(d_) * sizeof(float));
  std::vector<float> h_lab(n * size_t(d_));
  rmsnorm_fwd(x_lab.data(), n, d_, model_.weights.output_norm.data(),
              model_.weights.output_norm.size(), eps_, h_lab.data());
  std::vector<float> logits(n * size_t(vocab_));
  if (!base_fwd(*lm_weight_, h_lab.data(), n, logits.data(), err))
    return false;
  const float sc = model_.config.final_logit_softcapping;
  for (size_t r = 0; r < n; ++r) {
    float* row = logits.data() + r * vocab_;
    if (sc > 0.0f) {
      const float inv_sc = 1.0f / sc;
      for (uint64_t v = 0; v < vocab_; ++v)
        row[v] = sc * std::tanh(row[v] * inv_sc);
    }
    float mx = row[0];
    for (uint64_t v = 1; v < vocab_; ++v)
      if (row[v] > mx) mx = row[v];
    double sum = 0.0;
    for (uint64_t v = 0; v < vocab_; ++v)
      sum += double(std::exp(row[v] - mx));
    const uint64_t lab = uint64_t(labs[r]);
    loss_sum += double(mx) + std::log(sum) - double(row[lab]);
    if (want_grad) {
      for (uint64_t v = 0; v < vocab_; ++v) {
        float p = float(double(std::exp(row[v] - mx)) / sum);
        float d = p - (v == lab ? 1.0f : 0.0f);
        if (sc > 0.0f) {
          const float t = row[v] / sc;
          d *= 1.0f - t * t;
        }
        row[v] = d;
      }
    }
  }
  if (!want_grad) return true;
  std::vector<float> dh_lab(n * size_t(d_));
  if (!base_bwd(*lm_weight_, logits.data(), n, dh_lab.data(), err))
    return false;
  std::vector<float> dx_lab(n * size_t(d_));
  rmsnorm_bwd(x_lab.data(), n, d_, model_.weights.output_norm.data(),
              model_.weights.output_norm.size(), eps_, dh_lab.data(),
              dx_lab.data());
  d_hidden.assign(size_t(T_) * d_, 0.0f);
  for (size_t r = 0; r < n; ++r)
    std::memcpy(d_hidden.data() + size_t(poss[r]) * d_,
                dx_lab.data() + r * d_, size_t(d_) * sizeof(float));
  return true;
}

bool Engine::backward_last(const std::vector<float>& d_hidden,
                           std::string& err) {
  if (d_hidden.size() != size_t(T_) * d_) {
    err = "qlora: gradient shape mismatch";
    return false;
  }
  for (uint32_t l = 0; l < L_; ++l) {
    if (!model_.config.has_kv(l)) continue;
    std::fill(cache_.donor_dk[l].begin(), cache_.donor_dk[l].end(), 0.0f);
    std::fill(cache_.donor_dv[l].begin(), cache_.donor_dv[l].end(), 0.0f);
  }
  std::vector<float> cur = d_hidden;
  std::vector<float> dx(size_t(T_) * d_, 0.0f);
  std::vector<float> tmp_out(size_t(T_) * d_, 0.0f);
  for (int li = int(L_) - 1; li >= 0; --li) {
    const uint32_t l = uint32_t(li);
    const bool ok =
        is_gemma_ ? gemma_block_fwd(l, cache_.hs[l].data(), tmp_out.data(),
                                    err)
                  : qwen2_block_fwd(l, cache_.hs[l].data(), tmp_out.data(),
                                    err);
    if (!ok) return false;
    const bool bok = is_gemma_ ? gemma_block_bwd(l, cur.data(), dx.data(), err)
                               : qwen2_block_bwd(l, cur.data(), dx.data(), err);
    if (!bok) return false;
    cur.swap(dx);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Gemma 4 per-layer input context (PLE) and block forward / backward
// ---------------------------------------------------------------------------

void Engine::gemma_ple_precompute(const Sample& smp) {
  const uint32_t d = d_;
  const uint32_t per = per_;
  const uint32_t L = L_;
  const uint64_t total_per = uint64_t(L) * per;
  const auto& M = model_.weights.per_layer_model_proj;
  const auto& normw = model_.weights.per_layer_proj_norm;
  const auto& pleW = model_.weights.per_layer_token_embd;
  const float proj_scale = 1.0f / std::sqrt(float(d));
  const float ple_scale = std::sqrt(float(per));
  const float combine_scale = 1.0f / std::sqrt(2.0f);
  const uint64_t T = T_;

  std::vector<float> x_bf(size_t(T) * d);
  ThreadPool::instance().parallel_for(0, T, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      const float* h0 = cache_.hs[0].data() + t * d;
      float* xr = x_bf.data() + t * d;
      for (uint32_t i = 0; i < d; ++i)
        xr[i] = bf16_to_f32(f32_to_bf16(h0[i]));
    }
  });
  std::vector<float> ple_rows(size_t(T) * total_per, 0.0f);
  std::atomic<bool> bad{false};
  ThreadPool::instance().parallel_for(0, T, [&](uint64_t b, uint64_t e) {
    for (uint64_t t = b; t < e; ++t) {
      if (!quant::dequantize_row_f32(
              pleW, smp.ids[t], ple_rows.data() + t * total_per, total_per))
        bad.store(true);
    }
  });
  if (bad.load()) {
    for (float& v : cache_.ple_ctx) v = 0.0f;
    return;
  }
  const uint64_t tasks = T * L;
  ThreadPool::instance().parallel_for(0, tasks, [&](uint64_t b, uint64_t e) {
    std::vector<float> proj(size_t(per), 0.0f);
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / L;
      const uint32_t l = uint32_t(task % L);
      const float* xr = x_bf.data() + t * d;
      const uint64_t base = uint64_t(l) * per * d;
      for (uint32_t j = 0; j < per; ++j) {
        const uint16_t* wrow = M.data() + base + uint64_t(j) * d;
        double acc = 0.0;
        for (uint32_t i = 0; i < d; ++i)
          acc += double(bf16_to_f32(wrow[i]) * xr[i]);
        proj[j] = float(acc) * proj_scale;
      }
      double sum = 0.0;
      for (uint32_t j = 0; j < per; ++j)
        sum += double(proj[j]) * double(proj[j]);
      const double inv =
          1.0 / std::sqrt(sum / double(per) + double(eps_));
      const float* prow = ple_rows.data() + t * total_per + uint64_t(l) * per;
      float* dst = cache_.ple_ctx.data() + (t * L + l) * per;
      for (uint32_t j = 0; j < per; ++j) {
        const double wv =
            normw.empty() ? 1.0 : double(normw[std::min<size_t>(j, normw.size() - 1)]);
        const float normed = float(double(proj[j]) * inv * wv);
        dst[j] = (normed + prow[j] * ple_scale) * combine_scale;
      }
    }
  });
}

bool Engine::gemma_block_fwd(uint32_t layer, const float* x_in, float* out,
                             std::string& err) {
  if (layer >= L_ || layer >= model_.weights.blocks.size()) {
    err = "qlora: block index out of range";
    return false;
  }
  const auto& c = model_.config;
  const LayerConfig& lc = model_.plan[layer];
  const auto& bw = model_.weights.blocks[layer];
  const uint32_t hd = lc.head_dim;
  if (hd == 0 || hd % 2 != 0) {
    err = "qlora: invalid Gemma head_dim";
    return false;
  }
  const uint64_t T = T_;
  const uint64_t kvw = uint64_t(nkv_) * hd;
  const uint64_t td = T * d_;
  const uint64_t tff = T * ff_;
  const bool is_kv = c.has_kv(layer);
  const float* ffreq = nullptr;
  uint64_t ff_len = 0;
  if (lc.attention == model::AttentionKind::Global) {
    ffreq = model_.weights.rope_freqs.data();
    ff_len = model_.weights.rope_freqs.size();
  }
  const float mscale = model_.weights.rope_mscale;
  auto par = [](uint64_t n, auto&& fn) {
    ThreadPool::instance().parallel_for(0, n, fn);
  };

  rmsnorm_fwd(x_in, T, d_, bw.attn_norm.data(), bw.attn_norm.size(), eps_,
              cache_.h_norm.data());
  const float* h_norm = cache_.h_norm.data();
  if (!lora_fwd(int(layer), kQ, bw.attn_q, h_norm, T, cache_.q_raw.data(),
                nullptr, err))
    return false;
  rmsnorm_heads_fwd(cache_.q_raw.data(), T, nq_, hd, bw.attn_q_norm.data(),
                    bw.attn_q_norm.size(), eps_, cache_.q_normed.data());
  rope_fwd(cache_.q_normed.data(), cache_.q_rope.data(), T, nq_, hd, 0,
           lc.rope_base, ffreq, ff_len, mscale);

  if (is_kv) {
    if (!lora_fwd(int(layer), kK, bw.attn_k, h_norm, T, cache_.k_raw.data(),
                  nullptr, err))
      return false;
    if (!lora_fwd(int(layer), kV, bw.attn_v, h_norm, T, cache_.v_raw.data(),
                  nullptr, err))
      return false;
    rmsnorm_heads_fwd(cache_.k_raw.data(), T, nkv_, hd, bw.attn_k_norm.data(),
                      bw.attn_k_norm.size(), eps_, cache_.k_normed.data());
    rmsnorm_heads_fwd(cache_.v_raw.data(), T, nkv_, hd, nullptr, 0, eps_,
                      cache_.v_eff.data());
    rope_fwd(cache_.k_normed.data(), cache_.k_rope.data(), T, nkv_, hd, 0,
             lc.rope_base, ffreq, ff_len, mscale);
    if (layer < cache_.donor_k.size() &&
        cache_.donor_k[layer].size() == size_t(T) * kvw) {
      std::copy(cache_.k_rope.begin(), cache_.k_rope.begin() + size_t(T) * kvw,
                cache_.donor_k[layer].begin());
      std::copy(cache_.v_eff.begin(), cache_.v_eff.begin() + size_t(T) * kvw,
                cache_.donor_v[layer].begin());
    } else if (cache_.donor_k[layer].size() != 0) {
      err = "qlora: donor KV shape mismatch";
      return false;
    }
  } else {
    const uint32_t donor = c.kv_donor_layer(layer);
    if (donor >= L_ || cache_.donor_k[donor].size() != size_t(T) * kvw) {
      err = "qlora: missing shared KV donor";
      return false;
    }
    std::copy(cache_.donor_k[donor].begin(), cache_.donor_k[donor].end(),
              cache_.k_rope.begin());
    std::copy(cache_.donor_v[donor].begin(), cache_.donor_v[donor].end(),
              cache_.v_eff.begin());
  }
  attn_fwd(cache_.q_rope.data(), cache_.k_rope.data(), cache_.v_eff.data(), T,
           nq_, nkv_, hd, lc.sliding_window, model_.weights.rope_attn_scale,
           cache_.probs.data(), cache_.attn_out.data());

  if (!lora_fwd(int(layer), kO, bw.attn_output, cache_.attn_out.data(), T,
                cache_.attn_proj.data(), nullptr, err))
    return false;
  rmsnorm_fwd(cache_.attn_proj.data(), T, d_, bw.post_attention_norm.data(),
              bw.post_attention_norm.size(), eps_, cache_.o_post.data());
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i)
      cache_.x1[i] = x_in[i] + cache_.o_post[i];
  });

  rmsnorm_fwd(cache_.x1.data(), T, d_, bw.ffn_norm.data(),
              bw.ffn_norm.size(), eps_, cache_.ffn_in.data());
  if (!lora_fwd(int(layer), kUp, bw.ffn_up, cache_.ffn_in.data(), T,
                cache_.up.data(), nullptr, err))
    return false;
  if (!lora_fwd(int(layer), kGate, bw.ffn_gate, cache_.ffn_in.data(), T,
                cache_.gate_raw.data(), nullptr, err))
    return false;
  par(tff, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      const float g = gelu_tanh(cache_.gate_raw[i]);
      cache_.gate_act[i] = g;
      cache_.act[i] = g * cache_.up[i];
    }
  });
  if (!lora_fwd(int(layer), kDown, bw.ffn_down, cache_.act.data(), T,
                cache_.ffn_proj.data(), nullptr, err))
    return false;
  rmsnorm_fwd(cache_.ffn_proj.data(), T, d_, bw.post_ffw_norm.data(),
              bw.post_ffw_norm.size(), eps_, cache_.x2.data());
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) cache_.x2[i] += cache_.x1[i];
  });

  const uint32_t per = per_;
  if (bw.inp_gate.size() < size_t(d_) * per ||
      bw.proj.size() < size_t(per) * d_) {
    err = "qlora: missing per-layer input gate weights";
    return false;
  }
  const uint64_t tper = T * per;
  par(tper, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / per;
      const uint32_t j = uint32_t(task % per);
      const float* xr = cache_.x2.data() + t * d_;
      const float* gr = bw.inp_gate.data() + size_t(j) * d_;
      double acc = 0.0;
      for (uint32_t i = 0; i < d_; ++i) acc += double(xr[i]) * double(gr[i]);
      cache_.ple_b[task] = float(acc);
    }
  });
  const float* ple_ctx = cache_.ple_ctx.data();
  par(tper, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / per;
      const uint32_t j = uint32_t(task % per);
      const float* inp = ple_ctx + (t * L_ + layer) * per;
      cache_.ple_a[task] = gelu_tanh(cache_.ple_b[task]) * inp[j];
    }
  });
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / d_;
      const uint32_t i = uint32_t(task % d_);
      const float* pw = bw.proj.data() + size_t(i) * per;
      const float* ga = cache_.ple_a.data() + t * per;
      double acc = 0.0;
      for (uint32_t j = 0; j < per; ++j)
        acc += double(ga[j]) * double(pw[j]);
      cache_.ple_g1[task] = float(acc);
    }
  });
  rmsnorm_fwd(cache_.ple_g1.data(), T, d_, bw.post_norm.data(),
              bw.post_norm.size(), eps_, cache_.ple_g2.data());
  const float lscale =
      bw.layer_output_scale.empty() ? 1.0f : bw.layer_output_scale[0];
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i)
      out[i] = (cache_.x2[i] + cache_.ple_g2[i]) * lscale;
  });
  return true;
}

bool Engine::gemma_block_bwd(uint32_t layer, const float* dout, float* dx_out,
                             std::string& err) {
  if (layer >= L_ || layer >= model_.weights.blocks.size() ||
      layer + 1 >= cache_.hs.size()) {
    err = "qlora: block index out of range";
    return false;
  }
  const auto& c = model_.config;
  const LayerConfig& lc = model_.plan[layer];
  const auto& bw = model_.weights.blocks[layer];
  const uint32_t hd = lc.head_dim;
  if (hd == 0 || hd % 2 != 0) {
    err = "qlora: invalid Gemma head_dim";
    return false;
  }
  const uint64_t T = T_;
  const uint64_t qw = uint64_t(nq_) * hd;
  const uint64_t kvw = uint64_t(nkv_) * hd;
  const uint64_t td = T * d_;
  const uint64_t tff = T * ff_;
  const uint32_t per = per_;
  const uint64_t tper = T * per;
  const bool is_kv = c.has_kv(layer);
  const float* x_in = cache_.hs[layer].data();
  auto par = [](uint64_t n, auto&& fn) {
    ThreadPool::instance().parallel_for(0, n, fn);
  };

  // PLE gate
  const float lscale =
      bw.layer_output_scale.empty() ? 1.0f : bw.layer_output_scale[0];
  std::vector<float> dx3(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx3[i] = dout[i] * lscale;
  });
  std::vector<float> dg1(td);
  rmsnorm_bwd(cache_.ple_g1.data(), T, d_, bw.post_norm.data(),
              bw.post_norm.size(), eps_, dx3.data(), dg1.data());
  std::vector<float> dple_a(tper, 0.0f);
  par(tper, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / per;
      const uint32_t j = uint32_t(task % per);
      const float* dgr = dg1.data() + t * d_;
      double acc = 0.0;
      for (uint32_t i = 0; i < d_; ++i)
        acc += double(dgr[i]) * double(bw.proj[size_t(i) * per + j]);
      dple_a[task] = float(acc);
    }
  });
  std::vector<float> dple_b(tper);
  const float* ple_ctx = cache_.ple_ctx.data();
  par(tper, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / per;
      const uint32_t j = uint32_t(task % per);
      const float* inp = ple_ctx + (t * L_ + layer) * per;
      dple_b[task] = dple_a[task] * inp[j] *
                     gelu_tanh_deriv(cache_.ple_b[task]);
    }
  });
  std::vector<float> dx2_gate(td, 0.0f);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t task = b; task < e; ++task) {
      const uint64_t t = task / d_;
      const uint32_t i = uint32_t(task % d_);
      const float* dbr = dple_b.data() + t * per;
      double acc = 0.0;
      for (uint32_t j = 0; j < per; ++j)
        acc += double(dbr[j]) * double(bw.inp_gate[size_t(j) * d_ + i]);
      dx2_gate[task] = float(acc);
    }
  });
  std::vector<float> dx2(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx2[i] = dx3[i] + dx2_gate[i];
  });

  // FFN
  std::vector<float> dffn_proj(td);
  rmsnorm_bwd(cache_.ffn_proj.data(), T, d_, bw.post_ffw_norm.data(),
              bw.post_ffw_norm.size(), eps_, dx2.data(), dffn_proj.data());
  std::vector<float> dact(tff);
  if (!lora_bwd(int(layer), kDown, bw.ffn_down, cache_.act.data(),
                dffn_proj.data(), T, dact.data(), err))
    return false;
  std::vector<float> dup(tff), dgate_raw(tff);
  par(tff, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      const float da = dact[i];
      dup[i] = da * cache_.gate_act[i];
      dgate_raw[i] =
          da * cache_.up[i] * gelu_tanh_deriv(cache_.gate_raw[i]);
    }
  });
  std::vector<float> df_up(td), df_gate(td);
  if (!lora_bwd(int(layer), kUp, bw.ffn_up, cache_.ffn_in.data(), dup.data(),
                T, df_up.data(), err))
    return false;
  if (!lora_bwd(int(layer), kGate, bw.ffn_gate, cache_.ffn_in.data(),
                dgate_raw.data(), T, df_gate.data(), err))
    return false;
  std::vector<float> dfin(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dfin[i] = df_up[i] + df_gate[i];
  });
  std::vector<float> dx1_ffn(td);
  rmsnorm_bwd(cache_.x1.data(), T, d_, bw.ffn_norm.data(),
              bw.ffn_norm.size(), eps_, dfin.data(), dx1_ffn.data());
  std::vector<float> dx1(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx1[i] = dx2[i] + dx1_ffn[i];
  });

  // Attention
  std::vector<float> dattn_proj(td);
  rmsnorm_bwd(cache_.attn_proj.data(), T, d_, bw.post_attention_norm.data(),
              bw.post_attention_norm.size(), eps_, dx1.data(),
              dattn_proj.data());
  std::vector<float> dattn_out(size_t(T) * qw);
  if (!lora_bwd(int(layer), kO, bw.attn_output, cache_.attn_out.data(),
                dattn_proj.data(), T, dattn_out.data(), err))
    return false;
  const float* ffreq = nullptr;
  uint64_t ff_len = 0;
  if (lc.attention == model::AttentionKind::Global) {
    ffreq = model_.weights.rope_freqs.data();
    ff_len = model_.weights.rope_freqs.size();
  }
  const float mscale = model_.weights.rope_mscale;
  std::vector<float> dq_rope(size_t(T) * qw, 0.0f);
  std::vector<float> dk_eff, dv_eff;
  if (is_kv) {
    dk_eff.assign(size_t(T) * kvw, 0.0f);
    dv_eff.assign(size_t(T) * kvw, 0.0f);
    attn_bwd(cache_.q_rope.data(), cache_.k_rope.data(), cache_.v_eff.data(),
             dattn_out.data(), cache_.probs.data(), cache_.attn_out.data(), T,
             nq_, nkv_, hd, lc.sliding_window, model_.weights.rope_attn_scale,
             cache_.dS.data(), dq_rope.data(), dk_eff.data(), dv_eff.data());
    if (cache_.donor_dk[layer].size() == size_t(T) * kvw) {
      for (size_t i = 0; i < dk_eff.size(); ++i) {
        dk_eff[i] += cache_.donor_dk[layer][i];
        dv_eff[i] += cache_.donor_dv[layer][i];
      }
    } else if (!cache_.donor_dk[layer].empty()) {
      err = "qlora: donor gradient shape mismatch";
      return false;
    }
  } else {
    const uint32_t donor = c.kv_donor_layer(layer);
    if (donor >= L_ ||
        cache_.donor_dk[donor].size() != size_t(T) * kvw ||
        cache_.donor_dv[donor].size() != size_t(T) * kvw) {
      err = "qlora: missing shared KV donor gradient";
      return false;
    }
    attn_bwd(cache_.q_rope.data(), cache_.k_rope.data(), cache_.v_eff.data(),
             dattn_out.data(), cache_.probs.data(), cache_.attn_out.data(), T,
             nq_, nkv_, hd, lc.sliding_window, model_.weights.rope_attn_scale,
             cache_.dS.data(), dq_rope.data(),
             cache_.donor_dk[donor].data(), cache_.donor_dv[donor].data());
  }
  std::vector<float> dq_normed(size_t(T) * qw);
  std::vector<float> dq_raw(size_t(T) * qw);
  rope_bwd(dq_rope.data(), dq_normed.data(), T, nq_, hd, 0, lc.rope_base,
           ffreq, ff_len, mscale);
  rmsnorm_heads_bwd(cache_.q_raw.data(), T, nq_, hd, bw.attn_q_norm.data(),
                    bw.attn_q_norm.size(), eps_, dq_normed.data(),
                    dq_raw.data());
  std::vector<float> dh(td);
  if (!lora_bwd(int(layer), kQ, bw.attn_q, cache_.h_norm.data(),
                dq_raw.data(), T, dh.data(), err))
    return false;
  if (is_kv) {
    std::vector<float> dk_normed(size_t(T) * kvw);
    std::vector<float> dk_raw(size_t(T) * kvw);
    std::vector<float> dv_raw(size_t(T) * kvw);
    rope_bwd(dk_eff.data(), dk_normed.data(), T, nkv_, hd, 0, lc.rope_base,
             ffreq, ff_len, mscale);
    rmsnorm_heads_bwd(cache_.k_raw.data(), T, nkv_, hd,
                      bw.attn_k_norm.data(), bw.attn_k_norm.size(), eps_,
                      dk_normed.data(), dk_raw.data());
    rmsnorm_heads_bwd(cache_.v_raw.data(), T, nkv_, hd, nullptr, 0, eps_,
                      dv_eff.data(), dv_raw.data());
    std::vector<float> dt_dh(td);
    if (!lora_bwd(int(layer), kK, bw.attn_k, cache_.h_norm.data(),
                  dk_raw.data(), T, dt_dh.data(), err))
      return false;
    par(td, [&](uint64_t b, uint64_t e) {
      for (uint64_t i = b; i < e; ++i) dh[i] += dt_dh[i];
    });
    if (!lora_bwd(int(layer), kV, bw.attn_v, cache_.h_norm.data(),
                  dv_raw.data(), T, dt_dh.data(), err))
      return false;
    par(td, [&](uint64_t b, uint64_t e) {
      for (uint64_t i = b; i < e; ++i) dh[i] += dt_dh[i];
    });
  }
  std::vector<float> dx_attn(td);
  rmsnorm_bwd(x_in, T, d_, bw.attn_norm.data(), bw.attn_norm.size(), eps_,
              dh.data(), dx_attn.data());
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx_out[i] = dx1[i] + dx_attn[i];
  });
  return true;
}

// ---------------------------------------------------------------------------
// Qwen2 block forward / backward
// ---------------------------------------------------------------------------

bool Engine::qwen2_block_fwd(uint32_t layer, const float* x_in, float* out,
                             std::string& err) {
  if (layer >= L_ || layer >= model_.weights.blocks.size()) {
    err = "qlora: block index out of range";
    return false;
  }
  const auto& c = model_.config;
  const LayerConfig& lc = model_.plan[layer];
  const auto& bw = model_.weights.blocks[layer];
  const uint32_t hd = lc.head_dim;
  if (hd == 0 || hd % 2 != 0) {
    err = "qlora: invalid Qwen2 head_dim";
    return false;
  }
  const uint64_t T = T_;
  const uint64_t qw = uint64_t(nq_) * hd;
  const uint64_t kvw = uint64_t(nkv_) * hd;
  const uint64_t td = T * d_;
  const uint64_t tff = T * ff_;
  const float* ffreq = nullptr;
  uint64_t ff_len = 0;
  if (lc.attention == model::AttentionKind::Global) {
    ffreq = model_.weights.rope_freqs.data();
    ff_len = model_.weights.rope_freqs.size();
  }
  const uint32_t rot = c.rope_dimension_count;
  const float mscale = model_.weights.rope_mscale;
  const uint32_t global_hd = c.head_dim_global ? c.head_dim_global : hd;
  const float scale =
      float((1.0 / std::sqrt(double(global_hd))) *
            double(model_.weights.rope_attn_scale));
  auto par = [](uint64_t n, auto&& fn) {
    ThreadPool::instance().parallel_for(0, n, fn);
  };
  const auto qb = slot_bias(model_, layer, kQ);
  const auto kb = slot_bias(model_, layer, kK);
  const auto vb = slot_bias(model_, layer, kV);
  const float* qbp = qb.size() >= qw ? qb.data() : nullptr;
  const float* kbp = kb.size() >= kvw ? kb.data() : nullptr;
  const float* vbp = vb.size() >= kvw ? vb.data() : nullptr;

  rmsnorm_fwd(x_in, T, d_, bw.attn_norm.data(), bw.attn_norm.size(), eps_,
              cache_.h_norm.data());
  const float* h_norm = cache_.h_norm.data();
  if (!lora_fwd(int(layer), kQ, bw.attn_q, h_norm, T, cache_.q_raw.data(), qbp,
                err))
    return false;
  if (!lora_fwd(int(layer), kK, bw.attn_k, h_norm, T, cache_.k_raw.data(), kbp,
                err))
    return false;
  if (!lora_fwd(int(layer), kV, bw.attn_v, h_norm, T, cache_.v_eff.data(), vbp,
                err))
    return false;
  rope_fwd(cache_.q_raw.data(), cache_.q_rope.data(), T, nq_, hd, rot,
           lc.rope_base, ffreq, ff_len, mscale);
  rope_fwd(cache_.k_raw.data(), cache_.k_rope.data(), T, nkv_, hd, rot,
           lc.rope_base, ffreq, ff_len, mscale);
  attn_fwd(cache_.q_rope.data(), cache_.k_rope.data(), cache_.v_eff.data(), T,
           nq_, nkv_, hd, lc.sliding_window, scale, cache_.probs.data(),
           cache_.attn_out.data());
  if (!lora_fwd(int(layer), kO, bw.attn_output, cache_.attn_out.data(), T,
                cache_.attn_proj.data(), nullptr, err))
    return false;
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i)
      cache_.x1[i] = x_in[i] + cache_.attn_proj[i];
  });
  rmsnorm_fwd(cache_.x1.data(), T, d_, bw.ffn_norm.data(),
              bw.ffn_norm.size(), eps_, cache_.ffn_in.data());
  if (!lora_fwd(int(layer), kGate, bw.ffn_gate, cache_.ffn_in.data(), T,
                cache_.gate_raw.data(), nullptr, err))
    return false;
  if (!lora_fwd(int(layer), kUp, bw.ffn_up, cache_.ffn_in.data(), T,
                cache_.up.data(), nullptr, err))
    return false;
  par(tff, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      const float s = silu(cache_.gate_raw[i]);
      cache_.gate_act[i] = s;
      cache_.act[i] = s * cache_.up[i];
    }
  });
  if (!lora_fwd(int(layer), kDown, bw.ffn_down, cache_.act.data(), T,
                cache_.ffn_proj.data(), nullptr, err))
    return false;
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i)
      out[i] = cache_.x1[i] + cache_.ffn_proj[i];
  });
  return true;
}

bool Engine::qwen2_block_bwd(uint32_t layer, const float* dout, float* dx_out,
                             std::string& err) {
  if (layer >= L_ || layer >= model_.weights.blocks.size() ||
      layer + 1 >= cache_.hs.size()) {
    err = "qlora: block index out of range";
    return false;
  }
  const auto& c = model_.config;
  const LayerConfig& lc = model_.plan[layer];
  const auto& bw = model_.weights.blocks[layer];
  const uint32_t hd = lc.head_dim;
  if (hd == 0 || hd % 2 != 0) {
    err = "qlora: invalid Qwen2 head_dim";
    return false;
  }
  const uint64_t T = T_;
  const uint64_t qw = uint64_t(nq_) * hd;
  const uint64_t kvw = uint64_t(nkv_) * hd;
  const uint64_t td = T * d_;
  const uint64_t tff = T * ff_;
  const float* x_in = cache_.hs[layer].data();
  const float* ffreq = nullptr;
  uint64_t ff_len = 0;
  if (lc.attention == model::AttentionKind::Global) {
    ffreq = model_.weights.rope_freqs.data();
    ff_len = model_.weights.rope_freqs.size();
  }
  const uint32_t rot = c.rope_dimension_count;
  const float mscale = model_.weights.rope_mscale;
  const uint32_t global_hd = c.head_dim_global ? c.head_dim_global : hd;
  const float scale =
      float((1.0 / std::sqrt(double(global_hd))) *
            double(model_.weights.rope_attn_scale));
  auto par = [](uint64_t n, auto&& fn) {
    ThreadPool::instance().parallel_for(0, n, fn);
  };

  std::vector<float> dact(tff);
  if (!lora_bwd(int(layer), kDown, bw.ffn_down, cache_.act.data(), dout, T,
                dact.data(), err))
    return false;
  std::vector<float> dup(tff), dgate_raw(tff);
  par(tff, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) {
      const float da = dact[i];
      const float g = cache_.gate_raw[i];
      const float s = cache_.gate_act[i];
      dup[i] = da * s;
      dgate_raw[i] = da * cache_.up[i] * silu_deriv(g);
    }
  });
  std::vector<float> df_up(td), df_gate(td);
  if (!lora_bwd(int(layer), kUp, bw.ffn_up, cache_.ffn_in.data(), dup.data(),
                T, df_up.data(), err))
    return false;
  if (!lora_bwd(int(layer), kGate, bw.ffn_gate, cache_.ffn_in.data(),
                dgate_raw.data(), T, df_gate.data(), err))
    return false;
  std::vector<float> dfin(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dfin[i] = df_up[i] + df_gate[i];
  });
  std::vector<float> dx1_ffn(td);
  rmsnorm_bwd(cache_.x1.data(), T, d_, bw.ffn_norm.data(),
              bw.ffn_norm.size(), eps_, dfin.data(), dx1_ffn.data());
  std::vector<float> dx1(td);
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx1[i] = dout[i] + dx1_ffn[i];
  });
  std::vector<float> dattn_out(size_t(T) * qw);
  if (!lora_bwd(int(layer), kO, bw.attn_output, cache_.attn_out.data(),
                dx1.data(), T, dattn_out.data(), err))
    return false;
  std::vector<float> dq_rope(size_t(T) * qw, 0.0f);
  std::vector<float> dk_eff(size_t(T) * kvw, 0.0f);
  std::vector<float> dv_eff(size_t(T) * kvw, 0.0f);
  attn_bwd(cache_.q_rope.data(), cache_.k_rope.data(), cache_.v_eff.data(),
           dattn_out.data(), cache_.probs.data(), cache_.attn_out.data(), T,
           nq_, nkv_, hd, lc.sliding_window, scale, cache_.dS.data(),
           dq_rope.data(), dk_eff.data(), dv_eff.data());
  std::vector<float> dq_raw(size_t(T) * qw);
  std::vector<float> dk_raw(size_t(T) * kvw);
  rope_bwd(dq_rope.data(), dq_raw.data(), T, nq_, hd, rot, lc.rope_base,
           ffreq, ff_len, mscale);
  rope_bwd(dk_eff.data(), dk_raw.data(), T, nkv_, hd, rot, lc.rope_base,
           ffreq, ff_len, mscale);
  std::vector<float> dh(td);
  if (!lora_bwd(int(layer), kQ, bw.attn_q, cache_.h_norm.data(),
                dq_raw.data(), T, dh.data(), err))
    return false;
  std::vector<float> dt_dh(td);
  if (!lora_bwd(int(layer), kK, bw.attn_k, cache_.h_norm.data(),
                dk_raw.data(), T, dt_dh.data(), err))
    return false;
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dh[i] += dt_dh[i];
  });
  if (!lora_bwd(int(layer), kV, bw.attn_v, cache_.h_norm.data(),
                dv_eff.data(), T, dt_dh.data(), err))
    return false;
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dh[i] += dt_dh[i];
  });
  std::vector<float> dx_attn(td);
  rmsnorm_bwd(x_in, T, d_, bw.attn_norm.data(), bw.attn_norm.size(), eps_,
              dh.data(), dx_attn.data());
  par(td, [&](uint64_t b, uint64_t e) {
    for (uint64_t i = b; i < e; ++i) dx_out[i] = dx1[i] + dx_attn[i];
  });
  return true;
}

// ---------------------------------------------------------------------------
// QLoRA training run
// ---------------------------------------------------------------------------

double qlora_schedule_lr(int64_t k, int64_t total, double peak, double min_lr,
                         double warmup_fraction) {
  const double warm =
      std::max(1.0, double(std::llrint(warmup_fraction * double(total))));
  if (double(k) <= warm) return peak * (double(k) / warm);
  if (double(total) <= warm) return peak;
  const double p = double(k - int64_t(warm)) / double(total - int64_t(warm));
  return min_lr + (peak - min_lr) * 0.5 * (1.0 + std::cos(kPi * p));
}

std::string qlora_parent_dir(const std::string& path) {
  const std::filesystem::path p(path);
  const std::string s = p.parent_path().string();
  return s.empty() ? std::string(".") : s;
}

}  // namespace

std::expected<QloraReport, std::string> run_qlora_train(
    const QloraConfig& cfg) {
  auto log = [&](const std::string& s) {
    if (cfg.log) cfg.log(s);
  };
  auto fail = [](std::string m) -> std::expected<QloraReport, std::string> {
    return std::unexpected(std::move(m));
  };
  if (cfg.checkpoint_mode == "none") {
    return fail(
        "qlora: --checkpoint none is not supported; QLoRA recomputes every "
        "block during backward to bound peak VRAM (use auto or all)");
  }

  std::string err;
  std::vector<ManifestEntry> train_entries;
  SplitData train_info;
  if (!parse_manifest(cfg.shards_dir, "train", train_entries, train_info,
                      err))
    return fail(err);
  if (!train_info.present)
    return fail(cfg.shards_dir + " has no train split");
  const uint64_t T = train_info.max_bucket;
  const uint64_t row_cap = train_info.max_cap;
  if (T == 0) return fail("train split has zero sequence length");
  SplitData train;
  if (!load_split(cfg.shards_dir, train_entries, T, row_cap, train, err))
    return fail(err);
  if (train.samples.empty()) return fail("train split has no samples");

  std::vector<ManifestEntry> val_entries;
  SplitData val_info;
  if (!parse_manifest(cfg.shards_dir, "val", val_entries, val_info, err))
    return fail(err);
  SplitData val;
  bool have_val = false;
  if (val_info.present) {
    if (!load_split(cfg.shards_dir, val_entries, T, row_cap, val, err))
      return fail(err);
    have_val = !val.samples.empty();
  }

  auto reader = gguf::Reader::map(std::filesystem::path(cfg.model_path));
  if (!reader)
    return fail("cannot open model " + cfg.model_path + ": " +
                reader.error().message);
  auto model = model::load_gemma4(*reader);
  if (!model)
    return fail("cannot load model " + cfg.model_path + ": " + model.error());

  Engine eng(cfg, *model, T);
  if (!eng.init(err)) return fail(err);

  int64_t next_step = 1;
  int64_t resumed_at = 0;
  if (!cfg.resume_path.empty()) {
    if (!eng.load_checkpoint(cfg.resume_path, next_step, err))
      return fail(err);
    resumed_at = next_step - 1;
  }
  const int64_t done = next_step - 1;

  TrainPlan plan;
  plan.order.resize(size_t(cfg.epochs));
  plan.steps_per_epoch.resize(size_t(cfg.epochs));
  int64_t total_steps = 0;
  for (int64_t e = 0; e < cfg.epochs; ++e) {
    std::vector<uint32_t>& ord = plan.order[size_t(e)];
    ord.resize(train.samples.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = uint32_t(i);
    const int64_t seed_e = cfg.seed + e;
    int64_t norm_seed = seed_e % 2147483648LL;
    if (norm_seed < 0) norm_seed += 2147483648LL;
    uint64_t state = uint64_t(norm_seed);
    auto rnd = [&state](uint64_t n) -> uint64_t {
      state = (state * 1103515245ull + 12345ull) % 2147483648ull;
      return state % n;
    };
    for (int64_t i = int64_t(ord.size()) - 1; i > 0; --i) {
      const uint64_t j = rnd(uint64_t(i + 1));
      std::swap(ord[size_t(i)], ord[size_t(j)]);
    }
    const int64_t s =
        (int64_t(train.samples.size()) + cfg.grad_accum - 1) / cfg.grad_accum;
    plan.steps_per_epoch[size_t(e)] = s;
    plan.offsets.push_back(total_steps);
    total_steps += s;
  }
  plan.total = total_steps;
  const int64_t limit =
      std::min(plan.total, cfg.max_steps > 0 ? cfg.max_steps : plan.total);

  const std::string epoch_dir = cfg.save_every_epoch.empty()
                                    ? qlora_parent_dir(cfg.save_path)
                                    : cfg.save_every_epoch;
  {
    std::error_code ec;
    std::filesystem::create_directories(epoch_dir, ec);
    if (ec) return fail("cannot create directory " + epoch_dir + ": " +
                        ec.message());
  }
  const std::string best_path = epoch_dir + "/best.ckpt";

  log("base: " + std::to_string(eng.block_count()) +
      " blocks of packed GGUF weights (" + eng.backend_name() + "), adapters: " +
      std::to_string(eng.leaf_count()) + " leaves, params " +
      [&] {
        char b[64];
        std::snprintf(b, sizeof b, "%.2f",
                      double(eng.factor_param_count()) / 1e6);
        return std::string(b);
      }() +
      " M (rank " + std::to_string(cfg.lora_rank) + ", alpha " +
      [&] {
        char b[64];
        std::snprintf(b, sizeof b, "%.2f", cfg.lora_alpha);
        return std::string(b);
      }() +
      ", scale " +
      [&] {
        char b[64];
        std::snprintf(b, sizeof b, "%.2f", cfg.lora_alpha / double(cfg.lora_rank));
        return std::string(b);
      }() + ")");
  log("checkpoint plan: all (every block recomputed, per-block activation "
      "checkpointing)");
  log("training step: qlora checkpointed (all blocks recomputed), seq " +
      std::to_string(T) + ", row cap " + std::to_string(row_cap));
  log(std::to_string(train.samples.size()) + " train samples, " +
      std::to_string(plan.steps_per_epoch[0]) +
      " macro-steps/epoch, plan " + std::to_string(plan.total) +
      " steps, resume at " + std::to_string(done) + ", stop at " +
      std::to_string(limit));

  QloraReport rep;
  rep.resumed_at_step = resumed_at;
  rep.cuda = eng.using_cuda();
  rep.vulkan = eng.using_vulkan();
  double best = std::numeric_limits<double>::infinity();
  int64_t tokens_run = 0;
  int64_t macro_steps_run = 0;
  int64_t micro_steps_run = 0;
  bool stopped_early = false;
  const auto wall_start = std::chrono::steady_clock::now();

  for (int64_t e = 0; e < cfg.epochs && !stopped_early; ++e) {
    const std::vector<uint32_t>& order = plan.order[size_t(e)];
    const int64_t S = plan.steps_per_epoch[size_t(e)];
    const int64_t offset = plan.offsets[size_t(e)];
    const int64_t start = std::max<int64_t>(0, done - offset);
    bool stopped_here = false;
    for (int64_t i = start; i < S; ++i) {
      const int64_t k = offset + i + 1;
      if (k > limit) {
        log("stopped after " + std::to_string(limit) + " macro-steps");
        stopped_here = true;
        break;
      }
      const int64_t lo = i * cfg.grad_accum;
      const int64_t hi =
          std::min<int64_t>(int64_t(order.size()), lo + cfg.grad_accum);
      eng.zero_grad();
      double loss_sum = 0.0;
      int64_t N = 0;
      const double lr_value = qlora_schedule_lr(
          k, plan.total, cfg.lr, cfg.min_lr, cfg.warmup_fraction);
      const auto tstep = std::chrono::steady_clock::now();
      for (int64_t j = lo; j < hi; ++j) {
        const Sample& smp = train.samples[order[size_t(j)]];
        if (smp.n == 0) continue;
        if (!eng.forward_sample(smp, err)) return fail(err);
        double ls = 0.0;
        std::vector<float> d_hidden;
        if (!eng.loss_and_grad_last(smp, ls, true, d_hidden, err))
          return fail(err);
        if (!eng.backward_last(d_hidden, err)) return fail(err);
        loss_sum += ls;
        N += smp.n;
        ++micro_steps_run;
      }
      if (N <= 0) return fail("macro-batch has no labelled tokens");
      eng.scale_grads(float(1.0 / double(N)));
      eng.clip_and_step(float(lr_value), cfg.grad_clip,
                        uint64_t(next_step));
      ++next_step;
      const double macro_loss = loss_sum / double(N);
      const double step_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - tstep)
              .count();
      {
        char b[256];
        std::snprintf(b, sizeof b,
                      "macro %s/%s  epoch %s  loss %.6f  lr %.3e  "
                      "%.1f ms",
                      std::to_string(k).c_str(),
                      std::to_string(plan.total).c_str(),
                      std::to_string(e + 1).c_str(), macro_loss, lr_value,
                      step_ms);
        log(b);
      }
      rep.step_losses.push_back(macro_loss);
      tokens_run += N;
      ++macro_steps_run;
      if (cfg.save_every_steps > 0 && k % cfg.save_every_steps == 0) {
        const std::string latest =
            qlora_parent_dir(cfg.save_path) + "/latest.ckpt";
        if (!eng.save_checkpoint_atomic(latest, next_step, err))
          return fail(err);
      }
    }
    if (stopped_here) {
      stopped_early = true;
      break;
    }
    const int64_t completed = offset + S;
    if (completed > done) {
      const std::string epath =
          epoch_dir + "/epoch-" + std::to_string(e + 1) + ".ckpt";
      if (!eng.save_checkpoint(epath, next_step, err)) return fail(err);
      log("saved epoch-" + std::to_string(e + 1) + " checkpoint to " + epath);
      if (have_val) {
        double vsum = 0.0;
        int64_t vn = 0;
        for (const Sample& smp : val.samples) {
          if (smp.n == 0) continue;
          if (!eng.forward_sample(smp, err)) return fail(err);
          double ls = 0.0;
          std::vector<float> dummy;
          if (!eng.loss_and_grad_last(smp, ls, false, dummy, err))
            return fail(err);
          vsum += ls;
          vn += smp.n;
        }
        if (vn <= 0) return fail("validation split has no labelled tokens");
        const double vl = vsum / double(vn);
        {
          char b[256];
          std::snprintf(b, sizeof b,
                        "epoch %s val loss %.6f over %s labelled tokens",
                        std::to_string(e + 1).c_str(), vl,
                        std::to_string(vn).c_str());
          log(b);
        }
        if (vl < best) {
          best = vl;
          if (!eng.save_checkpoint(best_path, next_step, err))
            return fail(err);
          char b[256];
          std::snprintf(b, sizeof b,
                        "saved best checkpoint (val %.6f) to %s", vl,
                        best_path.c_str());
          log(b);
        }
      }
    }
  }
  if (!stopped_early) log("planned steps complete");

  if (!eng.save_checkpoint(cfg.save_path, next_step, err)) return fail(err);
  log("saved step-" + std::to_string(next_step - 1) + " checkpoint to " +
      cfg.save_path);
  if (!cfg.export_adapter.empty()) {
    if (!eng.export_adapter(cfg.export_adapter, err)) return fail(err);
    log("wrote PEFT adapter to " + cfg.export_adapter);
  }
  if (!cfg.export_merged.empty()) {
    if (!eng.export_merged(cfg.export_merged, err)) return fail(err);
    log("wrote adapter + merge notes to " + cfg.export_merged);
  }
  eng.sample_device_peak();
  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    wall_start)
          .count();
  {
    char b[256];
    std::snprintf(b, sizeof b,
                  "wall %.1f s, labelled tokens this run %lld, tokens/s %.1f, "
                  "step leaf %lld",
                  wall_s, (long long)tokens_run,
                  double(tokens_run) / std::max(wall_s, 1e-9),
                  (long long)(next_step - 1));
    log(b);
  }
  if (eng.peak_device_bytes() > 0 || eng.total_device_bytes() > 0) {
    char b[256];
    std::snprintf(b, sizeof b,
                  "QLoRA device memory: peak ~%.1f MiB of ~%.1f MiB",
                  double(eng.peak_device_bytes()) / (1024.0 * 1024.0),
                  double(eng.total_device_bytes()) / (1024.0 * 1024.0));
    log(b);
  }
  rep.steps = macro_steps_run;
  rep.micro_steps = micro_steps_run;
  rep.labelled_tokens = tokens_run;
  rep.final_step = next_step - 1;
  rep.peak_device_bytes = eng.peak_device_bytes();
  rep.total_device_bytes = eng.total_device_bytes();
  if (!rep.step_losses.empty()) {
    rep.first_loss = rep.step_losses.front();
    rep.final_loss = rep.step_losses.back();
  }
  rep.seconds = wall_s;
  return rep;
}

}  // namespace sonicboom::training
