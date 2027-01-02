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

#include <sonicboom/planner/sonic_backend.h>

#include <sonicboom/dtype.h>
#include <sonicboom/model/exec.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/nn/activation.h>
#include <sonicboom/nn/attention.h>
#include <sonicboom/nn/elementwise.h>
#include <sonicboom/nn/embedding.h>
#include <sonicboom/nn/matmul.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/norm.h>
#include <sonicboom/nn/rope.h>
#include <sonicboom/nn/sampling.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul.h>
#include <sonicboom/thread_pool.h>

#include "async_prefetch.h"
#include "calibration.h"
#include "node_dump.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sonicboom::planner {

namespace {

using sonicboom::bf16_to_f32;
using sonicboom::f32_to_bf16;

RuntimeError fail(std::string msg) {
  return RuntimeError(RuntimeErrorCode::BackendFailure, std::move(msg),
                      Phase::Execution);
}

// Decode the little-endian 64-bit scalar graph inputs (token id / position).
uint64_t read_i64(const sx::Bytes& b) {
  uint64_t v = 0;
  std::memcpy(&v, b.data(), sizeof(v));
  return v;
}

// Interpret a raw byte buffer as a float32 span (activations).
std::span<const float> f32(const sx::Bytes& b) {
  return {reinterpret_cast<const float*>(b.data()), b.size() / sizeof(float)};
}

// Interpret a raw byte buffer as a mutable float32 span (outputs).
std::span<float> f32_mut(sx::Bytes& b) {
  return {reinterpret_cast<float*>(b.data()), b.size() / sizeof(float)};
}

// Read an Int / Float attribute by name; false when absent or the wrong kind.
bool attr_i(const GraphNodeDesc& n, std::string_view name, int64_t& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::Int) {
      out = std::get<int64_t>(a.value);
      return true;
    }
  return false;
}

bool attr_f(const GraphNodeDesc& n, std::string_view name, double& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::Float) {
      out = std::get<double>(a.value);
      return true;
    }
  return false;
}

// The string an attribute record carries for `name`, or false.
bool attr_s(const GraphNodeDesc& n, std::string_view name,
            std::string_view& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::String) {
      out = std::get<std::string>(a.value);
      return true;
    }
  return false;
}

// Prefill attention over a dense prior cache plus the incoming chunk. The
// arithmetic (score order, max/softmax, output accumulation) matches
// nn::scaled_dot_product_attention with a causal mask over the concatenated
// sequence, so a single-chunk call is bit-identical to it.
bool prefill_attention_global(std::span<const float> q, uint64_t n,
                              std::span<const float> prior_k,
                              std::span<const float> prior_v,
                              uint64_t prior_len,
                              std::span<const float> chunk_k,
                              std::span<const float> chunk_v,
                              uint64_t n_heads_q, uint64_t n_heads_kv,
                              uint64_t head_dim, float scale,
                              std::span<float> out) {
  if (head_dim == 0 || n_heads_q == 0 || n_heads_kv == 0) return false;
  if (n_heads_q % n_heads_kv != 0) return false;
  const uint64_t group = n_heads_q / n_heads_kv;
  const uint64_t row = n_heads_kv * head_dim;
  const uint64_t n_k = prior_len + n;
  if (q.size() != n * n_heads_q * head_dim) return false;
  if (out.size() != n * n_heads_q * head_dim) return false;
  if (prior_k.size() < prior_len * row || prior_v.size() < prior_len * row)
    return false;
  if (chunk_k.size() != n * row || chunk_v.size() != n * row) return false;

  std::vector<float> scores(n_k);
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t limit = prior_len + i;  // last valid key (inclusive)
    for (uint64_t h = 0; h < n_heads_q; ++h) {
      const uint64_t kv_h = h / group;
      const float* qrow = q.data() + (i * n_heads_q + h) * head_dim;
      for (uint64_t j = 0; j < n_k; ++j) {
        const float* krow =
            j < prior_len
                ? prior_k.data() + j * row + kv_h * head_dim
                : chunk_k.data() + (j - prior_len) * row + kv_h * head_dim;
        float dot = 0.0f;
        for (uint64_t d = 0; d < head_dim; ++d) dot += qrow[d] * krow[d];
        scores[j] = dot * scale;
      }
      float max_score = -std::numeric_limits<float>::infinity();
      for (uint64_t j = 0; j <= limit; ++j)
        max_score = std::max(max_score, scores[j]);
      float* orow = out.data() + (i * n_heads_q + h) * head_dim;
      if (max_score == -std::numeric_limits<float>::infinity()) {
        for (uint64_t d = 0; d < head_dim; ++d) orow[d] = 0.0f;
        continue;
      }
      float sum = 0.0f;
      for (uint64_t j = 0; j <= limit; ++j) {
        const float e = std::exp(scores[j] - max_score);
        scores[j] = e;
        sum += e;
      }
      const float inv = 1.0f / sum;
      for (uint64_t d = 0; d < head_dim; ++d) orow[d] = 0.0f;
      for (uint64_t j = 0; j <= limit; ++j) {
        const float prob = scores[j] * inv;
        const float* vrow =
            j < prior_len
                ? prior_v.data() + j * row + kv_h * head_dim
                : chunk_v.data() + (j - prior_len) * row + kv_h * head_dim;
        for (uint64_t d = 0; d < head_dim; ++d) orow[d] += prob * vrow[d];
      }
    }
  }
  return true;
}

// Prefill attention for a sliding-window ring layer: prior keys live in the
// ring at `pos % n_slots`, chunk keys come from the incoming tensors. Keys
// before `prior_floor` are not part of this request's history.
bool prefill_attention_swa(std::span<const float> q, uint64_t n,
                           std::span<const float> cache_k,
                           std::span<const float> cache_v, uint64_t n_slots,
                           uint64_t start_logical, uint64_t prior_floor,
                           std::span<const float> chunk_k,
                           std::span<const float> chunk_v, uint64_t n_heads_q,
                           uint64_t n_heads_kv, uint64_t head_dim,
                           uint64_t window, float scale, std::span<float> out) {
  if (head_dim == 0 || n_heads_q == 0 || n_heads_kv == 0 || n_slots == 0)
    return false;
  if (n_heads_q % n_heads_kv != 0) return false;
  if (window == 0) return false;
  const uint64_t group = n_heads_q / n_heads_kv;
  const uint64_t row = n_heads_kv * head_dim;
  if (q.size() != n * n_heads_q * head_dim) return false;
  if (out.size() != n * n_heads_q * head_dim) return false;
  if (cache_k.size() != n_slots * row || cache_v.size() != n_slots * row)
    return false;
  if (chunk_k.size() != n * row || chunk_v.size() != n * row) return false;

  std::vector<float> scores(std::max<uint64_t>(window, n));
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t t = start_logical + i;
    uint64_t lo = (t >= window) ? t - window + 1 : 0;
    if (lo < prior_floor) lo = prior_floor;
    if (lo > t) lo = t;
    const uint64_t kcount = t - lo + 1;
    if (kcount > scores.size()) return false;
    for (uint64_t h = 0; h < n_heads_q; ++h) {
      const uint64_t kv_h = h / group;
      const float* qrow = q.data() + (i * n_heads_q + h) * head_dim;
      for (uint64_t kk = 0; kk < kcount; ++kk) {
        const uint64_t pos = lo + kk;
        const float* krow;
        if (pos < start_logical)
          krow = cache_k.data() +
                 (pos % n_slots) * row + kv_h * head_dim;
        else
          krow = chunk_k.data() + (pos - start_logical) * row +
                 kv_h * head_dim;
        float dot = 0.0f;
        for (uint64_t d = 0; d < head_dim; ++d) dot += qrow[d] * krow[d];
        scores[kk] = dot * scale;
      }
      float max_score = -std::numeric_limits<float>::infinity();
      for (uint64_t kk = 0; kk < kcount; ++kk)
        max_score = std::max(max_score, scores[kk]);
      float* orow = out.data() + (i * n_heads_q + h) * head_dim;
      if (max_score == -std::numeric_limits<float>::infinity()) {
        for (uint64_t d = 0; d < head_dim; ++d) orow[d] = 0.0f;
        continue;
      }
      float sum = 0.0f;
      for (uint64_t kk = 0; kk < kcount; ++kk) {
        const float e = std::exp(scores[kk] - max_score);
        scores[kk] = e;
        sum += e;
      }
      const float inv = 1.0f / sum;
      for (uint64_t d = 0; d < head_dim; ++d) orow[d] = 0.0f;
      for (uint64_t kk = 0; kk < kcount; ++kk) {
        const uint64_t pos = lo + kk;
        const float prob = scores[kk] * inv;
        const float* vrow;
        if (pos < start_logical)
          vrow = cache_v.data() +
                 (pos % n_slots) * row + kv_h * head_dim;
        else
          vrow = chunk_v.data() + (pos - start_logical) * row +
                 kv_h * head_dim;
        for (uint64_t d = 0; d < head_dim; ++d) orow[d] += prob * vrow[d];
      }
    }
  }
  return true;
}

} // namespace

struct SonicBackend::KvGcHostState {
  struct ObsRing {
    uint32_t n_heads_q = 0;
    uint64_t head_dim = 0;
    std::vector<float> q;
  };
  KvGcConfig cfg;
  KvGcStats stats;
  double total_gc_ms = 0.0;
  uint64_t kv_len = 0;       // physical packed length
  uint64_t logical_pos = 0;  // monotonic logical position
  std::vector<ObsRing> obs;  // per KV layer; empty for SWA layers
  uint32_t obs_filled = 0;   // capped at obs_window
  bool have_first = false;
  uint64_t first_logical = 0;
};

SonicBackend::SonicBackend(const model::Gemma4Model& model, const Graph& graph,
                           uint64_t n_ctx, const KvGcConfig* kv_gc_cfg)
    : model_(model), graph_(graph), dump_(NodeDump::create()) {
  const KvGcConfig cfg = kv_gc_cfg ? *kv_gc_cfg : kv_gc_config_from_env();
  apply_kv_gc_config(cfg);
  ensure_caches(n_ctx);
}

SonicBackend::~SonicBackend() = default;

void SonicBackend::bind_segment_extent(uint64_t extent) {
  segment_extent_ = extent;
  if (dump_) dump_->begin_graph();
}

void SonicBackend::share_caches(const SonicBackend& other) {
  caches_ = other.caches_;
  states_ = other.states_;
  mtp_hidden_ = other.mtp_hidden_;
  kv_gc_ = other.kv_gc_;
  n_ctx_ = other.n_ctx_;
}

void SonicBackend::apply_kv_gc_config(const KvGcConfig& raw) {
  KvGcConfig cfg = raw;
  kv_gc_sanitize(cfg);
  if (!cfg.enabled) {
    kv_gc_.reset();
    return;
  }
  auto g = std::make_shared<KvGcHostState>();
  g->cfg = cfg;
  const uint32_t n_kv = model_.config.n_layer_kv();
  g->obs.resize(n_kv);
  for (uint32_t l = 0; l < n_kv; ++l) {
    const model::LayerConfig& lc = model_.config.layer_config(l);
    if (lc.sliding_window != 0) continue;  // SWA ring: not collected
    KvGcHostState::ObsRing& r = g->obs[l];
    r.n_heads_q = lc.n_heads_q;
    r.head_dim = lc.head_dim;
    r.q.assign(size_t(cfg.obs_window) * r.n_heads_q * r.head_dim, 0.0f);
  }
  kv_gc_ = std::move(g);
}

void SonicBackend::set_kv_gc(const KvGcConfig& cfg) {
  apply_kv_gc_config(cfg);
  ensure_caches(n_ctx_);
}

KvGcConfig SonicBackend::kv_gc_config() const noexcept {
  if (!kv_gc_) return KvGcConfig{};
  return kv_gc_->cfg;
}

KvGcStats SonicBackend::kv_gc_stats() const noexcept {
  if (!kv_gc_) return KvGcStats{};
  return kv_gc_->stats;
}

double SonicBackend::kv_gc_total_ms() const noexcept {
  return kv_gc_ ? kv_gc_->total_gc_ms : 0.0;
}

uint64_t SonicBackend::kv_gc_kv_len() const noexcept {
  return kv_gc_ ? kv_gc_->kv_len : 0;
}

void SonicBackend::kv_gc_reset_request() noexcept {
  if (!kv_gc_) return;
  KvGcHostState& g = *kv_gc_;
  g.kv_len = 0;
  g.logical_pos = 0;
  g.stats = KvGcStats{};
  g.total_gc_ms = 0.0;
  g.obs_filled = 0;
  g.have_first = false;
  g.first_logical = 0;
  for (auto& r : g.obs) std::fill(r.q.begin(), r.q.end(), 0.0f);
}

void SonicBackend::kv_gc_commit_rows(uint64_t rows,
                                     uint64_t logical_pos) noexcept {
  if (!kv_gc_) return;
  KvGcHostState& g = *kv_gc_;
  g.kv_len += rows;
  g.logical_pos = logical_pos;
  g.stats.current_kv_len = g.kv_len;
  g.stats.logical_pos = logical_pos;
  if (g.cfg.obs_window > 0) {
    const uint64_t filled = uint64_t(g.obs_filled) + rows;
    g.obs_filled =
        uint32_t(std::min<uint64_t>(uint64_t(g.cfg.obs_window), filled));
  }
}

void SonicBackend::kv_gc_record_q(uint32_t cache_layer,
                                  std::span<const float> q, uint64_t rows,
                                  uint64_t logical_start) {
  if (!kv_gc_ || rows == 0 || cache_layer >= kv_gc_->obs.size()) return;
  KvGcHostState& g = *kv_gc_;
  if (g.cfg.obs_window == 0) return;
  KvGcHostState::ObsRing& r = g.obs[cache_layer];
  const uint64_t width = uint64_t(r.n_heads_q) * r.head_dim;
  if (width == 0) return;
  if (r.q.size() < size_t(g.cfg.obs_window) * width) return;
  if (q.size() < rows * width) return;
  for (uint64_t row = 0; row < rows; ++row) {
    const uint64_t slot = (logical_start + row) % g.cfg.obs_window;
    std::copy_n(q.data() + row * width, width,
                r.q.begin() + size_t(slot) * width);
  }
}

uint64_t SonicBackend::kv_cache_bytes() const noexcept {
  if (!caches_) return 0;
  uint64_t bytes = 0;
  for (const KvCache& c : *caches_)
    bytes += uint64_t(c.k.size() + c.v.size()) * sizeof(float);
  return bytes;
}

uint64_t SonicBackend::kv_cache_slots(uint32_t cache_layer) const noexcept {
  if (!caches_ || cache_layer >= caches_->size()) return 0;
  return (*caches_)[cache_layer].n_slots;
}

std::span<const float> SonicBackend::kv_cache_k(
    uint32_t cache_layer) const noexcept {
  if (!caches_ || cache_layer >= caches_->size()) return {};
  return (*caches_)[cache_layer].k;
}

std::span<const float> SonicBackend::kv_cache_v(
    uint32_t cache_layer) const noexcept {
  if (!caches_ || cache_layer >= caches_->size()) return {};
  return (*caches_)[cache_layer].v;
}

bool SonicBackend::kv_gc_begin(uint64_t logical_pos, uint64_t incoming_rows) {
  if (!kv_gc_) return true;  // strict mode: zero overhead
  KvGcHostState& g = *kv_gc_;
  g.logical_pos = logical_pos;
  if (!g.have_first) {
    g.first_logical = logical_pos;
    g.have_first = true;
  }
  if (!caches_) return false;
  uint64_t cap = g.cfg.budget;
  bool any_global = false;
  const size_t n_kv = caches_->size();
  for (size_t l = 0; l < n_kv; ++l) {
    const model::LayerConfig& lc = model_.config.layer_config(uint32_t(l));
    if (lc.sliding_window != 0) continue;
    const KvCache& c = (*caches_)[l];
    if (c.n_slots == 0) continue;
    any_global = true;
    if (c.n_slots < cap) cap = c.n_slots;
  }
  if (!any_global) return true;
  if (incoming_rows > cap) return false;
  if (g.kv_len + incoming_rows <= cap && g.kv_len < cap) return true;
  const uint64_t used = g.cfg.n_sink + g.cfg.n_young;
  if (g.kv_len <= used + 1) return g.kv_len + incoming_rows <= cap;
  const uint64_t old_kv_len = g.kv_len;
  const uint64_t old_len = old_kv_len - used;
  if (old_len > g.cfg.budget) return false;

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<uint32_t>> keeps(n_kv);
  uint64_t new_len = 0;
  bool any = false;
  for (size_t l = 0; l < n_kv; ++l) {
    const model::LayerConfig& lc = model_.config.layer_config(uint32_t(l));
    if (lc.sliding_window != 0) continue;  // SWA ring: untouched
    KvCache& c = (*caches_)[l];
    if (c.n_slots == 0) continue;
    KvGcHostState::ObsRing& obs = g.obs[l];
    const uint32_t nq = obs.n_heads_q;
    const uint32_t hd = uint32_t(obs.head_dim);
    const uint32_t nkv = uint32_t(c.n_heads_kv);
    if (nq == 0 || hd == 0 || nkv == 0 || nq % nkv != 0) return false;
    if (hd != c.head_dim) return false;
    if (obs.q.size() <
        size_t(g.cfg.obs_window) * size_t(nq) * size_t(hd))
      return false;
    const uint64_t row = uint64_t(nkv) * hd;
    if (c.k.size() < old_kv_len * row || c.v.size() < old_kv_len * row)
      return false;
    const uint32_t n_obs =
        std::min<uint32_t>(g.cfg.obs_window, g.obs_filled);
    const uint64_t n_rows = uint64_t(n_obs) * nq;
    const float scale = 1.0f / std::sqrt(float(hd));
    std::vector<float> old_scores(old_len, 0.0f);
    if (n_rows > 0) {
      const uint64_t group = nq / nkv;
      const uint64_t old_base = g.cfg.n_sink;
      const uint64_t old_end = old_kv_len - g.cfg.n_young;
      std::vector<float> partial(size_t(n_rows) * size_t(old_len), 0.0f);
      const float* obs_q = obs.q.data();
      const float* kbase = c.k.data();
      ThreadPool::instance().parallel_for(
          0, n_rows, [&](uint64_t rb, uint64_t re) {
            std::vector<float> logits(old_kv_len);
            for (uint64_t r = rb; r < re; ++r) {
              const uint64_t o = r / nq;
              const uint64_t hq = r % nq;
              uint64_t hkv = hq / group;
              if (hkv >= nkv) hkv = nkv - 1;
              const float* qrow = obs_q + (o * nq + hq) * hd;
              for (uint64_t s = 0; s < old_kv_len; ++s) {
                const float* krow = kbase + s * row + hkv * hd;
                float dot = 0.0f;
                for (uint64_t d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
                logits[s] = dot * scale;
              }
              float lmax = -std::numeric_limits<float>::infinity();
              for (uint64_t s = 0; s < old_kv_len; ++s)
                lmax = std::max(lmax, logits[s]);
              float* prow = partial.data() + r * old_len;
              if (lmax == -std::numeric_limits<float>::infinity()) {
                std::fill_n(prow, old_len, 0.0f);
                continue;
              }
              float denom = 0.0f;
              for (uint64_t s = 0; s < old_kv_len; ++s)
                denom += std::exp(logits[s] - lmax);
              const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
              for (uint64_t s = old_base; s < old_end; ++s)
                prow[s - old_base] = std::exp(logits[s] - lmax) * inv;
            }
          });
      ThreadPool::instance().parallel_for(
          0, old_len, [&](uint64_t ib, uint64_t ie) {
            for (uint64_t idx = ib; idx < ie; ++idx) {
              float acc = 0.0f;
              for (uint64_t r = 0; r < n_rows; ++r)
                acc += partial[r * old_len + idx];
              old_scores[idx] = acc;
            }
          });
    }
    std::vector<uint32_t> keep = kv_gc_select_keep_indices(
        old_kv_len, std::span<const float>(old_scores), g.cfg);
    if (keep.size() < 2) return old_kv_len + incoming_rows <= cap;
    if (!any) {
      new_len = keep.size();
      any = true;
    } else if (keep.size() != new_len) {
      return false;
    }
    keeps[l] = std::move(keep);
  }
  if (!any) return old_kv_len + incoming_rows <= cap;
  // Compact surviving rows in place, ascending keep order (keep[i] >= i, so
  // each source row is read before any later write can touch it).
  for (size_t l = 0; l < n_kv; ++l) {
    const model::LayerConfig& lc = model_.config.layer_config(uint32_t(l));
    if (lc.sliding_window != 0) continue;
    KvCache& c = (*caches_)[l];
    if (c.n_slots == 0) continue;
    const std::vector<uint32_t>& keep = keeps[l];
    const size_t row = size_t(c.n_heads_kv) * c.head_dim;
    for (size_t i = 0; i < keep.size(); ++i) {
      const size_t src = keep[i];
      if (src == i) continue;
      std::copy_n(c.k.begin() + src * row, row, c.k.begin() + i * row);
      std::copy_n(c.v.begin() + src * row, row, c.v.begin() + i * row);
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  g.total_gc_ms += ms;
  g.stats.gc_cycles += 1;
  g.stats.evicted_tokens += old_kv_len - new_len;
  g.kv_len = new_len;
  g.stats.current_kv_len = new_len;
  g.stats.logical_pos = logical_pos;
  g.logical_pos = logical_pos;
  return new_len + incoming_rows <= cap;
}

void SonicBackend::ensure_caches(uint64_t n_ctx) {
  n_ctx_ = n_ctx;
  const uint32_t n_kv = model_.config.n_layer_kv();
  caches_ = std::make_shared<std::vector<KvCache>>();
  caches_->resize(n_kv);
  for (uint32_t l = 0; l < n_kv; ++l) {
    const model::LayerConfig& lc = model_.config.layer_config(l);
    KvCache& c = (*caches_)[l];
    c.n_heads_kv = lc.n_heads_kv;
    c.head_dim = lc.head_dim;
    // SWA layers are a fixed-size ring (sliding_window slots); global layers are
    // the full decode length (n_ctx slots, no wrap), or in GC mode capped to
    // the GC budget (the compacting store never packs past it).
    c.n_slots =
        (lc.sliding_window > 0)
            ? lc.sliding_window
            : (kv_gc_ ? std::min<uint64_t>(n_ctx, kv_gc_->cfg.budget)
                      : n_ctx);
    const size_t total = (size_t)c.n_slots * c.n_heads_kv * c.head_dim;
    c.k.assign(total, 0.0f);
    c.v.assign(total, 0.0f);
  }

  // One zeroed state per state slot, in the order the blocks appear: the
  // state index a state op carries numbers them from 0 the same way. A model
  // with no stateful block gets an empty set.
  states_ = std::make_shared<StateSet>(
      state_dims_for_config(model_.config, n_ctx));
  // The MTP tower's hidden buffers, when the model has one.
  mtp_hidden_.reset();
  if (model_.config.n_layer_nextn > 0 && model_.config.hc_mult > 1) {
    mtp_hidden_ = std::make_shared<MtpHiddenHost>();
    mtp_hidden_->hc_dim =
        uint64_t(model_.config.hc_mult) * model_.config.embedding_length;
    mtp_hidden_->pending.assign(size_t(mtp_hidden_->hc_dim), 0.0f);
  }
}

std::expected<std::vector<TensorValue>, RuntimeError> SonicBackend::execute(
    const TaskDesc& task, const std::vector<TensorValue>& in) {
  const auto* compute = task.as_compute();
  if (!compute || compute->graph_nodes.empty())
    return std::unexpected(fail("Sonic task has no compute node"));
  const auto* node = graph_.find_node(compute->graph_nodes.front());
  if (!node)
    return std::unexpected(fail("Sonic task references an unknown graph node"));

  // CLO's expert fetch: on the host there is no pool and no upload, so the
  // node computes nothing; its token output (the ordering operand of the
  // experts node) is the zeroed buffer the generic path below allocates, and
  // nothing reads it.

  // VS1 prefetch markers: host-side bookkeeping, not a kernel (the CPU backend
  // sees them when the plan runs without a device). No-op unless the switch
  // is on.
  if (node->op == OpKind::AsyncWeightPrefetch || node->op == OpKind::SyncPrefetch) {
    int64_t layer = -1;
    attr_i(*node, "layer", layer);
    int64_t bytes = 0;
    attr_i(*node, "prefetch_bytes", bytes);
    AsyncPrefetchRuntime& prefetch = AsyncPrefetchRuntime::instance();
    if (node->op == OpKind::AsyncWeightPrefetch)
      prefetch.begin(int(layer), bytes > 0 ? uint64_t(bytes) : 0);
    else
      prefetch.wait(int(layer));
    return std::vector<TensorValue>{};
  }

  if (node->outputs.empty())
    return std::unexpected(fail("Sonic node has no output"));
  const auto* out_td = graph_.find_tensor(node->outputs.front());
  if (!out_td)
    return std::unexpected(fail("Sonic node output tensor is unknown"));

  // The CPU SonicBackend runs on host float32 bytes; device-resident values
  // never reach it (the GPU SonicBackend handles those).
  std::vector<sx::Bytes> inputs;
  inputs.reserve(in.size());
  for (const auto& v : in) {
    if (v.on_device)
      return std::unexpected(fail("CPU Sonic backend received a device input"));
    inputs.push_back(v.host);
  }

  const auto& cfg = model_.config;
  const uint32_t d = cfg.embedding_length;
  const uint32_t per = cfg.per_layer_input;
  const float eps = cfg.rms_epsilon;

  int64_t layer = -1;
  attr_i(*node, "layer", layer);
  int64_t slot_i = 0;
  attr_i(*node, "slot", slot_i);
  const model::WeightSlot slot = static_cast<model::WeightSlot>(slot_i);
  double scale_d = 0.0;
  attr_f(*node, "scale", scale_d);

  // The weights this node's roles address (model/weights.h): a block role in
  // the node's layer, a model role wherever the layer points.
  const uint32_t weight_layer = layer >= 0 ? uint32_t(layer) : 0;
  auto fweight = [&](model::WeightSlot s) -> std::span<const float> {
    return model::weight_f32(model_.weights, {s, weight_layer});
  };
  auto qweight = [&](model::WeightSlot s) -> const quant::QuantizedTensor& {
    return model::weight_quant(model_.weights, {s, weight_layer});
  };
  // A weight addressed in an explicit layer: the fused hyper-connection
  // combine normalizes with the next mixer's weight (or the head's model-wide
  // one, addressed by layer -1).
  auto fweight_at = [&](model::WeightSlot s, int64_t l) -> std::span<const float> {
    return model::weight_f32(model_.weights, {s, l >= 0 ? uint32_t(l) : 0});
  };

  // The number of positions this execution covers: the node's `batch` (the
  // extent the plan was built at) overridden by the extent bound for this
  // execution, so one plan serves every segment of its shape class.
  auto batch_attr = [&](int64_t& nb) {
    if (!attr_i(*node, "batch", nb))
      return false;
    if (segment_extent_ != 0)
      nb = int64_t(segment_extent_);
    return true;
  };

  // A tensor that scales with the plan's dynamic extent occupies its per-unit
  // stride times this execution's extent, plus its fixed part.
  if (out_td->dynamic_stride_bytes != 0 && segment_extent_ == 0)
    return std::unexpected(fail("dynamic tensor executed without an extent"));
  const uint64_t out_bytes =
      out_td->dynamic_stride_bytes != 0
          ? out_td->dynamic_stride_bytes * segment_extent_ +
                out_td->dynamic_base_bytes
          : out_td->size_bytes;
  sx::Bytes out(out_bytes);
  // A node with two results (MoeRoute: the expert ids and their weights) fills
  // this second buffer; it is returned after the first output.
  sx::Bytes out2;
  bool ok = true;

  // The buffer `idx`-th output of this node needs for this execution. A tensor
  // that scales with the plan's dynamic extent is sized from the extent.
  auto output_bytes = [&](size_t idx) -> uint64_t {
    const auto* td = graph_.find_tensor(node->outputs[idx]);
    if (!td) return 0;
    return td->dynamic_stride_bytes != 0
               ? td->dynamic_stride_bytes * segment_extent_ +
                     td->dynamic_base_bytes
               : td->size_bytes;
  };

  // The positions this execution covers: a verify step's row count, else the
  // plan's batch, else one decode position.
  auto row_count = [&]() -> uint64_t {
    int64_t vr = 0;
    if (attr_i(*node, "verify", vr) && vr > 0) return uint64_t(vr);
    int64_t nb = 0;
    if (batch_attr(nb) && nb > 0) return uint64_t(nb);
    return 1;
  };

  switch (node->op) {
    case OpKind::Embedding: {
      const quant::QuantizedTensor& W =
          slot == model::WeightSlot::PerLayerTokenEmbd
              ? model_.weights.per_layer_token_embd
              : model_.weights.token_embd;
      int64_t nb = 0;
      if (batch_attr(nb)) {
        // Batched: inputs[0] is the Int64 [n] token-id buffer (prefill).
        const uint64_t n = uint64_t(nb);
        std::span<float> o = f32_mut(out);  // [n, dim] position-major
        const uint64_t dim = n ? o.size() / n : 0;
        std::vector<float> row(dim);
        for (uint64_t c = 0; c < n; ++c) {
          uint64_t tok = 0;
          std::memcpy(&tok, inputs[0].data() + c * sizeof(uint64_t), sizeof(uint64_t));
          if (!nn::embedding_f32(W, tok, row)) { ok = false; break; }
          for (uint64_t k = 0; k < dim; ++k) o[c * dim + k] = row[k];
        }
      } else {
        const uint64_t tok = read_i64(inputs[0]);
        ok = nn::embedding_f32(W, tok, f32_mut(out));
      }
      break;
    }
    case OpKind::Scale: {
      ok = nn::scale(f32(inputs[0]), float(scale_d), f32_mut(out));
      break;
    }
    case OpKind::RmsNorm: {
      int64_t nb = 0, dim_i = 0;
      if (batch_attr(nb)) {
        // Batched row norm over [n, dim]: normalize each position with the
        // full-width weight (dim baked in as a node attribute by the emitter).
        attr_i(*node, "dim", dim_i);
        const uint64_t n = uint64_t(nb), dim = uint64_t(dim_i);
        std::span<const float> x = f32(inputs[0]);
        std::span<float> o = f32_mut(out);
        std::span<const float> w = fweight(slot);
        for (uint64_t c = 0; c < n; ++c) {
          if (!nn::rms_norm(x.subspan(c * dim, dim), w, eps, o.subspan(c * dim, dim))) {
            ok = false;
            break;
          }
        }
      } else {
        ok = nn::rms_norm(f32(inputs[0]), fweight(slot), eps, f32_mut(out));
      }
      break;
    }
    case OpKind::RmsNormHeads: {
      // Per-head (or per-segment) rms_norm. The segment width is the node's
      // `dim` attribute (defaults to the layer's head_dim); the weight is the
      // node's `slot` (empty => unit), so this also covers the model-wide
      // per-layer projection norm (slot == PerLayerProjNorm, dim == per).
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      const std::span<const float> w = fweight(slot);
      int64_t dim_i = lc.head_dim;
      attr_i(*node, "dim", dim_i);
      const uint64_t head_dim = uint64_t(dim_i);
      std::span<float> o = f32_mut(out);
      std::span<const float> x = f32(inputs[0]);
      std::copy(x.begin(), x.end(), o.begin());
      int64_t nb = 0;
      if (batch_attr(nb)) {
        const uint64_t n = uint64_t(nb);
        const uint64_t dim = n ? x.size() / n : 0;
        for (uint64_t c = 0; c < n; ++c) {
          if (!nn::rms_norm_heads(o.subspan(c * dim, dim), w, head_dim, eps)) {
            ok = false;
            break;
          }
        }
      } else {
        ok = nn::rms_norm_heads(o, w, head_dim, eps);
      }
      break;
    }
    case OpKind::Rope: {
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      const uint64_t pos = read_i64(inputs[1]);
      const std::span<const float> ff =
          lc.attention == model::AttentionKind::Global
              ? model_.weights.rope_freqs
              : std::span<const float>{};
      // 0 = the whole head; a partial-rope model rotates only the leading
      // values of each head (the angle denominator becomes rot_dims).
      int64_t rot_dims = 0;
      attr_i(*node, "rot_dims", rot_dims);
      std::span<float> o = f32_mut(out);
      std::span<const float> x = f32(inputs[0]);
      std::copy(x.begin(), x.end(), o.begin());
      int64_t nb = 0;
      if (batch_attr(nb)) {
        const uint64_t n = uint64_t(nb);
        const uint64_t dim = n ? x.size() / n : 0;
        for (uint64_t c = 0; c < n; ++c) {
          if (!nn::rope_neox_heads(o.subspan(c * dim, dim), lc.head_dim, pos + c,
                                   lc.rope_base, 1.0f, ff,
                                   uint64_t(rot_dims),
                                   model_.weights.rope_mscale)) {
            ok = false;
            break;
          }
        }
      } else {
        ok = nn::rope_neox_heads(o, lc.head_dim, pos, lc.rope_base, 1.0f, ff,
                                 uint64_t(rot_dims),
                                 model_.weights.rope_mscale);
      }
      break;
    }
    case OpKind::CastFp16: {
      std::span<float> o = f32_mut(out);
      std::span<const float> x = f32(inputs[0]);
      std::copy(x.begin(), x.end(), o.begin());
      nn::cast_fp16(o);
      ok = true;
      break;
    }
    case OpKind::Attention: {
      // Attends over the KV-cache layer named by the node's `kv_source_layer`
      // attribute (identity for a KV layer, the donor for a shared-KV layer).
      // A KV layer appends its fp16-rounded K/V to the cache at slot
      // `pos % n_slots` before attending (inputs {q, kc, vc, pos}); a shared
      // layer omits K/V and does not append (inputs {q, pos}).
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      int64_t ksrc = layer;
      attr_i(*node, "kv_source_layer", ksrc);
      const uint32_t cache_layer = ksrc >= 0 ? uint32_t(ksrc) : uint32_t(layer);
      const bool append = inputs.size() >= 4;
      const uint64_t pos = read_i64(append ? inputs[3] : inputs[1]);
      KvCache& cache = (*caches_)[cache_layer];
      // Under gkvgc, global layers index the cache by physical packed length;
      // the logical position stays with Rope and the node input.
      const bool gc_layer = kv_gc_ && lc.sliding_window == 0;
      const uint64_t phys_pos = gc_layer ? kv_gc_->kv_len : pos;
      if (append) {
        const size_t row = (size_t)cache.n_heads_kv * cache.head_dim;
        const size_t slot = (size_t)(phys_pos % cache.n_slots) * row;
        std::span<const float> kc = f32(inputs[1]);
        std::span<const float> vc = f32(inputs[2]);
        std::copy_n(kc.begin(), row, cache.k.begin() + slot);
        std::copy_n(vc.begin(), row, cache.v.begin() + slot);
      }
      if (gc_layer && cache_layer == uint32_t(layer))
        kv_gc_record_q(cache_layer, f32(inputs[0]), 1, pos);
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      ok = nn::decode_attention(f32(inputs[0]), cache.k, cache.v, phys_pos,
                                cache.n_slots, lc.n_heads_q, cache.n_heads_kv,
                                cache.head_dim, lc.sliding_window, float(attn_scale),
                                f32_mut(out));
      break;
    }
    case OpKind::GqaBroadcast: {
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      ok = nn::gqa_broadcast(f32(inputs[0]), f32_mut(out), lc.n_heads_q,
                             lc.n_heads_kv, lc.head_dim);
      break;
    }
    case OpKind::QuantizedMatmul: {
      int64_t nb = 0;
      if (batch_attr(nb))
        ok = quant::matmul_f32_q8_K(qweight(slot), f32(inputs[0]), f32_mut(out),
                                    uint64_t(nb));
      else
        ok = quant::matvec(qweight(slot), f32(inputs[0]), f32_mut(out),
                           quant::MatmulBackend::CpuQ8K);
      break;
    }
    case OpKind::MatvecF32: {
      std::span<const float> W = fweight(slot);
      std::span<const float> x = f32(inputs[0]);
      int64_t nb = 0;
      if (batch_attr(nb)) {
        const uint64_t n = uint64_t(nb);
        std::span<float> o = f32_mut(out);  // [n, rows]
        const uint64_t dim = n ? x.size() / n : 0;
        const uint64_t rows = n ? o.size() / n : 0;
        std::vector<float> y(rows);
        for (uint64_t c = 0; c < n; ++c) {
          if (!nn::matvec_f32(W, dim, x.subspan(c * dim, dim), y)) {
            ok = false;
            break;
          }
          for (uint64_t r = 0; r < rows; ++r) o[c * rows + r] = y[r];
        }
      } else {
        ok = nn::matvec_f32(W, x.size(), x, f32_mut(out));
      }
      break;
    }
    case OpKind::MatvecBf16: {
      // Dense bf16 projection against a slice of per_layer_model_proj, named by
      // `offset` (start row) and `rows` (output width). The default (offset ==
      // layer*per, rows == per) is the per-layer projection; the hoisted
      // full-width projection uses offset == 0, rows == total_per.
      int64_t offset = (layer >= 0 ? int64_t(layer) : 0) * per;
      int64_t rows_i = per;
      attr_i(*node, "offset", offset);
      attr_i(*node, "rows", rows_i);
      const uint32_t rows = uint32_t(rows_i);
      const std::span<const uint16_t> W = model_.weights.per_layer_model_proj.subspan(
          uint64_t(offset) * d, uint64_t(rows) * d);
      // llama.cpp packs the f32 activation to bf16 (the weight's vec_dot_type)
      // before the dot; reproduce that rounding so the projection matches the
      // baseline (Phase 5D finding).
      std::span<const float> x = f32(inputs[0]);
      int64_t nb = 0;
      if (batch_attr(nb)) {
        const uint64_t n = uint64_t(nb);
        std::span<float> o = f32_mut(out);  // [n, rows]
        std::vector<float> x_bf16(d), y(rows);
        for (uint64_t c = 0; c < n; ++c) {
          for (uint32_t k = 0; k < d; ++k)
            x_bf16[k] = bf16_to_f32(f32_to_bf16(x[c * d + k]));
          if (!nn::matvec_bf16(W, d, x_bf16, y)) { ok = false; break; }
          for (uint32_t r = 0; r < rows; ++r) o[c * rows + r] = y[r];
        }
      } else {
        std::vector<float> x_bf16(x.size());
        for (size_t i = 0; i < x.size(); ++i)
          x_bf16[i] = bf16_to_f32(f32_to_bf16(x[i]));
        ok = nn::matvec_bf16(W, x.size(), x_bf16, f32_mut(out));
      }
      break;
    }
    case OpKind::GeluFp16: {
      ok = nn::gelu_fp16(f32(inputs[0]), f32_mut(out));
      break;
    }
    case OpKind::Silu: {
      ok = nn::silu(f32(inputs[0]), f32_mut(out));
      break;
    }
    case OpKind::Sigmoid: {
      ok = nn::sigmoid(f32(inputs[0]), f32_mut(out));
      break;
    }
    case OpKind::AddBias: {
      // inputs[0] is the projection output ([width] when decoding, [n, width]
      // when prefilling); the bias is a [width] weight vector broadcast over the
      // rows. A bias the architecture does not carry is never emitted, so an
      // empty span here is a plan/emit mismatch, not a benign no-op.
      const std::span<const float> b = fweight(slot);
      ok = !b.empty() && nn::add_bias(f32(inputs[0]), b, f32_mut(out));
      break;
    }
    case OpKind::Steer: {
      // inputs[0] is the residual ([width] when decoding, [n, width] when
      // prefilling) and inputs[1] the session's [width] steering vector,
      // broadcast over the rows: the same add-bias kernel AddBias uses, fed
      // from the graph input instead of a weight slot.
      const std::span<const float> v = f32(inputs[1]);
      ok = !v.empty() && nn::add_bias(f32(inputs[0]), v, f32_mut(out));
      break;
    }
    case OpKind::Mul: {
      ok = nn::mul(f32(inputs[0]), f32(inputs[1]), f32_mut(out));
      break;
    }
    case OpKind::Add: {
      ok = nn::add(f32(inputs[0]), f32(inputs[1]), f32_mut(out));
      break;
    }
    case OpKind::ScaleBy: {
      // [rows, width] * [rows]: each row scaled by its own value.
      ok = nn::mul_row(f32(inputs[0]), f32(inputs[1]), f32_mut(out));
      break;
    }
    case OpKind::Slice: {
      // Sub-span copy. `offset`/`length` name the contiguous span; when `stride`
      // is present it is a strided row slice over `rows` rows of `length`
      // elements each (rows == o.size() / length), used to extract a layer's
      // per-layer-embedding column from a [n, total_per] row.
      int64_t offset = 0, length = 0, stride = 0;
      attr_i(*node, "offset", offset);
      attr_i(*node, "length", length);
      attr_i(*node, "stride", stride);
      const std::span<const float> x = f32(inputs[0]);
      std::span<float> o = f32_mut(out);
      ok = (offset >= 0 && length >= 0);
      if (!ok) break;
      const uint64_t len = uint64_t(length);
      if (stride > 0) {
        ok = (o.size() % len == 0);
        if (!ok) break;
        const uint64_t rows = o.size() / len;
        for (uint64_t r = 0; r < rows; ++r) {
          const uint64_t src = uint64_t(offset) + r * uint64_t(stride);
          if (src + len > x.size()) { ok = false; break; }
          std::copy_n(x.begin() + src, len, o.begin() + r * len);
        }
      } else {
        ok = (uint64_t(offset) + len <= x.size() && o.size() >= len);
        if (!ok) break;
        std::copy_n(x.begin() + offset, len, o.begin());
      }
      break;
    }
    case OpKind::Softcap: {
      ok = nn::softcap(f32(inputs[0]), float(scale_d), f32_mut(out));
      break;
    }
    case OpKind::FlashAttention: {
      // Full-sequence causal SDPA over this chunk's fp16-rounded K/V (no append
      // — the append is the deferred KvAppend node). In strict mode the CPU
      // prefill runs a single wrap-free chunk (start_pos == 0, n <= ring), so
      // there is no prior cache to attend over; gkvgc mode attends over the
      // packed prior cache plus this chunk, exactly mirroring the CUDA/Vulkan
      // chunked prefill.
      // inputs: {q, kc/dk, vc/dv, start_pos, kv_dummy}.
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      int64_t ksrc = layer;
      attr_i(*node, "kv_source_layer", ksrc);
      const uint32_t cache_layer = ksrc >= 0 ? uint32_t(ksrc) : uint32_t(layer);
      int64_t nb = 0;
      batch_attr(nb);
      const uint64_t n = uint64_t(nb);
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      if (kv_gc_) {
        KvCache& cache = (*caches_)[cache_layer];
        const uint64_t start_logical =
            inputs.size() > 3 ? read_i64(inputs[3]) : 0;
        if (lc.sliding_window == 0) {
          if (cache_layer == uint32_t(layer))
            kv_gc_record_q(cache_layer, f32(inputs[0]), n, start_logical);
          ok = prefill_attention_global(
              f32(inputs[0]), n, cache.k, cache.v, kv_gc_->kv_len,
              f32(inputs[1]), f32(inputs[2]), lc.n_heads_q, cache.n_heads_kv,
              cache.head_dim, float(attn_scale), f32_mut(out));
        } else {
          const uint64_t prior_floor =
              kv_gc_->have_first ? kv_gc_->first_logical : start_logical;
          ok = prefill_attention_swa(
              f32(inputs[0]), n, cache.k, cache.v, cache.n_slots,
              start_logical, prior_floor, f32(inputs[1]), f32(inputs[2]),
              lc.n_heads_q, cache.n_heads_kv, cache.head_dim,
              lc.sliding_window, float(attn_scale), f32_mut(out));
        }
      } else {
        ok = nn::scaled_dot_product_attention(
            f32(inputs[0]), n, f32(inputs[1]), f32(inputs[2]), n,
            lc.n_heads_q, lc.n_heads_kv, lc.head_dim, true,
            lc.sliding_window, 0.0f, float(attn_scale), f32_mut(out));
      }
      break;
    }
    case OpKind::KvAppend: {
      // Deferred cache append: copy the chunk's n fp16-rounded K/V rows into the
      // layer's cache at slots (start_pos + c) % n_slots. Under gkvgc a global
      // layer appends at its physical packed base instead of the logical start.
      // inputs: {kc, vc, start_pos}.
      const uint64_t logical_start = read_i64(inputs[2]);
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      const uint64_t start =
          (kv_gc_ && lc.sliding_window == 0) ? kv_gc_->kv_len : logical_start;
      int64_t nb = 0;
      batch_attr(nb);
      const uint64_t n = uint64_t(nb);
      KvCache& cache = (*caches_)[uint32_t(layer)];
      const size_t row = (size_t)cache.n_heads_kv * cache.head_dim;
      std::span<const float> k = f32(inputs[0]);
      std::span<const float> v = f32(inputs[1]);
      for (uint64_t c = 0; c < n; ++c) {
        const size_t slot = (size_t)((start + c) % cache.n_slots) * row;
        std::copy_n(k.data() + c * row, row, cache.k.begin() + slot);
        std::copy_n(v.data() + c * row, row, cache.v.begin() + slot);
      }
      ok = true;
      break;
    }
    case OpKind::ExpertFetch:
      // No pool on the host: the zeroed token buffer is the whole result.
      break;
    case OpKind::MoeRoute: {
      // inputs: {activation}. The router's ids (int64) and weights (f32) come
      // out as this node's two results, one pair per position.
      int64_t experts = 0, used = 0;
      if (!attr_i(*node, "experts", experts) || !attr_i(*node, "used", used) ||
          experts <= 0 || used <= 0 || used > experts) {
        ok = false;
        break;
      }
      double route_scale = 1.0;
      attr_f(*node, "scale", route_scale);
      const uint64_t rows = row_count();
      const std::span<const float> x = f32(inputs[0]);
      if (rows == 0 || x.size() % rows != 0) {
        ok = false;
        break;
      }
      const uint64_t dim = x.size() / rows;
      const uint64_t k = uint64_t(used);
      const uint64_t ids_bytes = rows * k * sizeof(int64_t);
      const uint64_t w_bytes = rows * k * sizeof(float);
      if (out.size() < ids_bytes || output_bytes(1) < w_bytes) {
        ok = false;
        break;
      }
      out2.assign(w_bytes, std::byte(0));
      auto* ids_out = reinterpret_cast<int64_t*>(out.data());
      float* w_out = reinterpret_cast<float*>(out2.data());
      const quant::QuantizedTensor* router_q = nullptr;
      if (qweight(slot).valid()) router_q = &qweight(slot);
      const std::span<const float> router_f32 = fweight(slot);
      if (!router_q && router_f32.empty()) {
        ok = false;
        break;
      }
      for (uint64_t r = 0; r < rows && ok; ++r)
        ok = nn::moe_route(x.subspan(r * dim, dim), router_q, router_f32,
                           uint32_t(experts), uint32_t(used),
                           float(route_scale), {ids_out + r * k, k},
                           {w_out + r * k, k});
      break;
    }
    case OpKind::MoeExperts: {
      // inputs: {activation, ids, weights}. Each position's selected experts
      // are evaluated and summed in ascending expert index.
      int64_t experts = 0, slot_up_i = 0, slot_down_i = 0;
      if (!attr_i(*node, "experts", experts) ||
          !attr_i(*node, "slot_up", slot_up_i) ||
          !attr_i(*node, "slot_down", slot_down_i) || experts <= 0) {
        ok = false;
        break;
      }
      std::string_view activation = "silu";
      attr_s(*node, "activation", activation);
      const nn::MoeActivation act = activation == "gelu"
                                        ? nn::MoeActivation::GeluFp16
                                        : nn::MoeActivation::Silu;
      const uint64_t rows = row_count();
      const std::span<const float> x = f32(inputs[0]);
      if (rows == 0 || x.size() % rows != 0 ||
          inputs[1].size() % (rows * sizeof(int64_t)) != 0 ||
          inputs[2].size() != inputs[1].size() / sizeof(int64_t) * sizeof(float)) {
        ok = false;
        break;
      }
      const uint64_t dim = x.size() / rows;
      const uint64_t k = inputs[1].size() / sizeof(int64_t) / rows;
      std::span<float> y = f32_mut(out);
      if (k == 0 || y.size() < rows * dim) {
        ok = false;
        break;
      }
      const auto* ids_in = reinterpret_cast<const int64_t*>(inputs[1].data());
      const auto* w_in = reinterpret_cast<const float*>(inputs[2].data());
      const auto up_slot = static_cast<model::WeightSlot>(slot_up_i);
      const auto down_slot = static_cast<model::WeightSlot>(slot_down_i);
      std::vector<quant::QuantizedTensor> gates, ups, downs;
      gates.reserve(size_t(experts));
      ups.reserve(size_t(experts));
      downs.reserve(size_t(experts));
      for (int64_t e = 0; e < experts; ++e) {
        gates.push_back(model::weight_quant(
            model_.weights, {slot, weight_layer, uint32_t(e)}));
        ups.push_back(model::weight_quant(
            model_.weights, {up_slot, weight_layer, uint32_t(e)}));
        downs.push_back(model::weight_quant(
            model_.weights, {down_slot, weight_layer, uint32_t(e)}));
      }
      const nn::MoeExpertWeights views{std::span<const quant::QuantizedTensor>(
                                           gates.data(), gates.size()),
                                       std::span<const quant::QuantizedTensor>(
                                           ups.data(), ups.size()),
                                       std::span<const quant::QuantizedTensor>(
                                           downs.data(), downs.size())};
      std::fill(y.begin(), y.begin() + rows * dim, 0.0f);
      for (uint64_t r = 0; r < rows && ok; ++r)
        ok = nn::moe_experts(x.subspan(r * dim, dim), {ids_in + r * k, k},
                             {w_in + r * k, k}, views, act,
                             y.subspan(r * dim, dim));
      break;
    }
    case OpKind::GdnScan: {
      // The gated DeltaNet recurrence of one block over this execution's
      // positions, committed to the sequence's state: inputs {qkv [n, C],
      // beta logits [n, heads_v], alpha logits [n, heads_v], pos}. The
      // geometry and the state's index are the node's attributes; the
      // convolution, dt and a weights are the node's `slot`, `slot_dt` and
      // `slot_a` roles in its layer.
      int64_t state_index = -1, heads_k = 0, heads_v = 0, gdim = 0, kernel = 0;
      int64_t slot_dt_i = 0, slot_a_i = 0;
      if (!attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "heads_k", heads_k) ||
          !attr_i(*node, "heads_v", heads_v) || !attr_i(*node, "dim", gdim) ||
          !attr_i(*node, "kernel", kernel) ||
          !attr_i(*node, "slot_dt", slot_dt_i) ||
          !attr_i(*node, "slot_a", slot_a_i)) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size()) {
        ok = false;
        break;
      }
      const nn::GdnWeights w{
          fweight(slot),
          fweight(static_cast<model::WeightSlot>(slot_dt_i)),
          fweight(static_cast<model::WeightSlot>(slot_a_i))};
      const uint64_t start = read_i64(inputs[3]);
      const auto r = states_->commit(size_t(state_index), uint32_t(layer), start,
                                     w, f32(inputs[0]), f32(inputs[1]),
                                     f32(inputs[2]), f32_mut(out));
      if (!r)
        return std::unexpected(fail(r.error()));
      ok = true;
      break;
    }
    case OpKind::HcInit: {
      // Expand the embedding into the hyper-connection residual streams,
      // stream-major within each row.
      int64_t dim_i = 0, streams_i = 0;
      if (!attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          dim_i <= 0 || streams_i <= 0) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const std::span<const float> x = f32(inputs[0]);
      std::span<float> o = f32_mut(out);
      if (x.empty() || x.size() % dim != 0) {
        ok = false;
        break;
      }
      const uint64_t rows = x.size() / dim;
      if (o.size() != rows * streams * dim) {
        ok = false;
        break;
      }
      for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t s = 0; s < streams; ++s)
          std::copy_n(x.begin() + r * dim, dim,
                      o.begin() + (r * streams + s) * dim);
      break;
    }
    case OpKind::HcMix: {
      // The hyper-connection mixer: grouped RMSNorm over the streams, the
      // low-rank gate and the stream mean. A mixer with an injection also
      // emits the [rows, streams] scatter logits as its second result. A mixer
      // marked `pre_norm` reads streams its preceding combine already
      // normalized (FuseHyperConnectionPass) and skips its own norm step.
      int64_t dim_i = 0, streams_i = 0, rank_i = 0, has_inject = 0;
      int64_t slot_down_i = 0, slot_up_i = 0, slot_inject_i = 0;
      int64_t pre_norm_i = 0;
      attr_i(*node, "pre_norm", pre_norm_i);
      const bool pre = pre_norm_i != 0;
      if (!attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "rank", rank_i) ||
          !attr_i(*node, "slot_down", slot_down_i) ||
          !attr_i(*node, "slot_up", slot_up_i) ||
          !attr_i(*node, "has_inject", has_inject) || dim_i <= 0 ||
          streams_i <= 0 || rank_i <= 0) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t rank = uint64_t(rank_i), hc_dim = streams * dim;
      const uint64_t rows = row_count();
      const std::span<const float> x = f32(inputs[0]);
      std::span<float> o = f32_mut(out);
      if (x.size() != rows * hc_dim || o.size() != rows * dim) {
        ok = false;
        break;
      }
      std::span<const float> norm;
      if (!pre) {
        norm = fweight(slot);
        if (norm.size() < hc_dim) {
          ok = false;
          break;
        }
      }
      const quant::QuantizedTensor& down =
          qweight(static_cast<model::WeightSlot>(slot_down_i));
      const quant::QuantizedTensor& up =
          qweight(static_cast<model::WeightSlot>(slot_up_i));
      const bool inject = has_inject != 0;
      const quant::QuantizedTensor* inject_w = nullptr;
      if (inject) {
        if (!attr_i(*node, "slot_inject", slot_inject_i)) {
          ok = false;
          break;
        }
        inject_w = &qweight(static_cast<model::WeightSlot>(slot_inject_i));
        out2.assign(size_t(rows * streams) * sizeof(float), std::byte(0));
      }
      const float alpha = 1.0f / float(streams);
      std::vector<float> xn(hc_dim), lo(rank), silu_lo(rank), gate(hc_dim),
          sig(hc_dim);
      for (uint64_t r = 0; r < rows && ok; ++r) {
        const float* xr = x.data() + r * hc_dim;
        if (pre) {
          std::copy_n(xr, hc_dim, xn.data());
        } else {
          for (uint64_t s = 0; s < streams; ++s)
            if (!nn::rms_norm({xr + s * dim, dim}, norm.subspan(s * dim, dim),
                              eps, {xn.data() + s * dim, dim})) {
              ok = false;
              break;
            }
        }
        if (!ok) break;
        if (!quant::matvec(down, xn, lo, quant::MatmulBackend::CpuQ8K)) {
          ok = false;
          break;
        }
        for (uint64_t i = 0; i < rank; ++i) lo[i] *= alpha;
        if (!nn::silu(lo, silu_lo)) {
          ok = false;
          break;
        }
        if (!quant::matvec(up, silu_lo, gate, quant::MatmulBackend::CpuQ8K) ||
            !nn::sigmoid(gate, sig)) {
          ok = false;
          break;
        }
        float* orow = o.data() + r * dim;
        for (uint64_t i = 0; i < dim; ++i) {
          float acc = xn[i] * sig[i];
          for (uint64_t s = 1; s < streams; ++s)
            acc = acc + xn[s * dim + i] * sig[s * dim + i];
          orow[i] = acc * alpha;
        }
        if (inject) {
          float* irow = reinterpret_cast<float*>(out2.data()) + r * streams;
          if (!quant::matvec(*inject_w, xn, {irow, size_t(streams)},
                             quant::MatmulBackend::CpuQ8K)) {
            ok = false;
            break;
          }
        }
      }
      break;
    }
    case OpKind::HcCombine: {
      // The hyper-connection combine: each stream advances by the block output
      // weighted by 2*sigmoid(inject_s / streams). A combine marked
      // `norm_slot`/`norm_layer` (FuseHyperConnectionPass) also emits the
      // per-stream RMSNorm of its output as its second result, with the norm
      // weight of the mixer that consumes it.
      int64_t dim_i = 0, streams_i = 0, norm_slot_i = 0, norm_layer_i = 0;
      if (!attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          dim_i <= 0 || streams_i <= 0) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t hc_dim = streams * dim, rows = row_count();
      const std::span<const float> x = f32(inputs[0]);
      const std::span<const float> block_out = f32(inputs[1]);
      const std::span<const float> inject = f32(inputs[2]);
      std::span<float> o = f32_mut(out);
      if (x.size() != rows * hc_dim || block_out.size() != rows * dim ||
          inject.size() != rows * streams || o.size() != rows * hc_dim) {
        ok = false;
        break;
      }
      const bool fused_norm = attr_i(*node, "norm_slot", norm_slot_i);
      std::span<const float> norm;
      if (fused_norm) {
        if (!attr_i(*node, "norm_layer", norm_layer_i)) {
          ok = false;
          break;
        }
        norm = fweight_at(static_cast<model::WeightSlot>(norm_slot_i),
                          norm_layer_i);
        if (norm.size() < hc_dim) {
          ok = false;
          break;
        }
      }
      const float alpha = 1.0f / float(streams);
      std::vector<float> scaled(streams), sig(streams);
      for (uint64_t r = 0; r < rows && ok; ++r) {
        for (uint64_t s = 0; s < streams; ++s)
          scaled[s] = inject[r * streams + s] * alpha;
        if (!nn::sigmoid(scaled, sig)) {
          ok = false;
          break;
        }
        const float* xr = x.data() + r * hc_dim;
        const float* br = block_out.data() + r * dim;
        float* orow = o.data() + r * hc_dim;
        for (uint64_t s = 0; s < streams; ++s) {
          const float w = sig[s] * 2.0f;
          for (uint64_t i = 0; i < dim; ++i)
            orow[s * dim + i] = xr[s * dim + i] + br[i] * w;
        }
      }
      if (fused_norm && ok) {
        out2.assign(size_t(rows * hc_dim) * sizeof(float), std::byte(0));
        float* xnp = reinterpret_cast<float*>(out2.data());
        for (uint64_t r = 0; r < rows && ok; ++r) {
          const float* yrow = o.data() + r * hc_dim;
          float* xnrow = xnp + r * hc_dim;
          for (uint64_t s = 0; s < streams; ++s)
            if (!nn::rms_norm({yrow + s * dim, dim}, norm.subspan(s * dim, dim),
                              eps, {xnrow + s * dim, dim})) {
              ok = false;
              break;
            }
        }
      }
      break;
    }
    case OpKind::PleLayer: {
      // The per-layer token-embedding block: n-gram hash gather from the host
      // table (one row per head, never uploaded), the gated per-stream value,
      // and the dilated causal convolution advanced in the block's PLE state.
      int64_t slot_value_i = 0, slot_nk_i = 0, slot_nq_i = 0, slot_nc_i = 0,
              slot_conv_i = 0;
      int64_t state_index = -1, dim_i = 0, streams_i = 0, head_dim_i = 0;
      int64_t ngram_i = 0, hpn_i = 0, kernel_i = 0;
      uint64_t eos = 0;
      {
        int64_t eos_i = 0;
        if (!attr_i(*node, "eos", eos_i) || eos_i < 0) {
          ok = false;
          break;
        }
        eos = uint64_t(eos_i);
      }
      if (!attr_i(*node, "slot_value", slot_value_i) ||
          !attr_i(*node, "slot_norm_key", slot_nk_i) ||
          !attr_i(*node, "slot_norm_query", slot_nq_i) ||
          !attr_i(*node, "slot_norm_conv", slot_nc_i) ||
          !attr_i(*node, "slot_conv", slot_conv_i) ||
          !attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "head_dim", head_dim_i) ||
          !attr_i(*node, "ngram", ngram_i) ||
          !attr_i(*node, "heads_per_ngram", hpn_i) ||
          !attr_i(*node, "kernel", kernel_i) || dim_i <= 0 || streams_i <= 0 ||
          head_dim_i <= 0 || ngram_i < 2 || hpn_i <= 0 || kernel_i <= 0 ||
          inputs.size() < 3) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size() ||
          states_->kind(size_t(state_index)) != StateKind::Ple) {
        ok = false;
        break;
      }
      PleState& ps = states_->ple(size_t(state_index));
      const uint64_t d = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t hc_dim = streams * d;
      const uint64_t head_dim = uint64_t(head_dim_i), ngram = uint64_t(ngram_i);
      const uint64_t hpn = uint64_t(hpn_i), n_heads = (ngram - 1) * hpn;
      const uint64_t emb_dim = n_heads * head_dim;
      const uint64_t kernel = uint64_t(kernel_i), dilation = ngram;
      const uint64_t hist_rows = (kernel - 1) * dilation;
      const uint64_t prev_ids = ngram - 1;
      const uint64_t rows = row_count();
      const std::span<const float> residual = f32(inputs[0]);
      std::span<float> o = f32_mut(out);
      if (residual.size() != rows * hc_dim || o.size() != rows * hc_dim ||
          inputs[1].size() < rows * sizeof(uint64_t)) {
        ok = false;
        break;
      }
      const uint64_t start = read_i64(inputs[2]);
      if (cfg.ple_layer_multipliers.size() < ngram ||
          cfg.ple_head_vocab_sizes.size() < n_heads ||
          cfg.ple_head_offsets.size() < n_heads) {
        ok = false;
        break;
      }
      if (ps.dims().channels != hc_dim || ps.dims().hist_rows() != hist_rows ||
          ps.dims().prev_ids != prev_ids ||
          ps.ids().size() != prev_ids ||
          ps.hist().size() != hist_rows * hc_dim) {
        ok = false;
        break;
      }
      const std::span<const uint16_t> key_w =
          model::weight_bf16(model_.weights, {slot, weight_layer});
      const std::span<const uint16_t> value_w = model::weight_bf16(
          model_.weights,
          {static_cast<model::WeightSlot>(slot_value_i), weight_layer});
      const std::span<const float> key_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nk_i));
      const std::span<const float> query_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nq_i));
      const std::span<const float> conv_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nc_i));
      const std::span<const float> conv_w =
          fweight(static_cast<model::WeightSlot>(slot_conv_i));
      if (key_norm_w.size() < hc_dim || query_norm_w.size() < hc_dim ||
          conv_norm_w.size() < hc_dim || conv_w.size() < kernel * hc_dim) {
        ok = false;
        break;
      }
      const quant::QuantizedTensor& table = model_.weights.ple_table;
      std::vector<uint32_t> ids(ps.ids().begin(), ps.ids().end());
      std::vector<uint64_t> ctx(ngram), idx(n_heads);
      std::vector<float> emb(emb_dim), x_bf16(emb_dim);
      std::vector<float> key(hc_dim), value(d), key_n(hc_dim), query(hc_dim);
      std::vector<float> gated(hc_dim), normalized(hc_dim), norm_rows(
          rows * hc_dim);
      std::vector<float> gate_in(streams), sigs(streams);
      std::vector<float> conv_sum(hc_dim), conv_out(hc_dim);
      const float inv_sqrt_d = 1.0f / std::sqrt(float(d));
      for (uint64_t r = 0; r < rows && ok; ++r) {
        uint64_t tok = 0;
        std::memcpy(&tok, inputs[1].data() + r * sizeof(uint64_t),
                    sizeof(uint64_t));
        // The n-gram window: the preceding tokens are oldest-first; an EOS
        // among them resets the older entries (the token's own EOS does not).
        ctx[0] = tok;
        bool cut = false;
        for (uint64_t s = 1; s < ngram; ++s) {
          const uint64_t t = ids[prev_ids - s];
          if (cut || t == eos) {
            cut = true;
            ctx[s] = eos;
          } else {
            ctx[s] = t;
          }
        }
        for (uint64_t n = 2; n <= ngram; ++n) {
          uint64_t mixed = ctx[0] * cfg.ple_layer_multipliers[0];
          for (uint64_t j = 1; j < n; ++j)
            mixed ^= ctx[j] * cfg.ple_layer_multipliers[j];
          const uint64_t base = (n - 2) * hpn;
          for (uint64_t g = 0; g < hpn; ++g) {
            const uint64_t h = base + g;
            idx[h] = mixed % cfg.ple_head_vocab_sizes[h] +
                     cfg.ple_head_offsets[h];
          }
        }
        for (uint64_t h = 0; h < n_heads; ++h)
          if (!quant::dequantize_row_f32(table, idx[h],
                                         emb.data() + h * head_dim, head_dim)) {
            ok = false;
            break;
          }
        if (!ok) break;
        for (uint64_t i = 0; i < emb_dim; ++i)
          x_bf16[i] = bf16_to_f32(f32_to_bf16(emb[i]));
        const float* hidden = residual.data() + r * hc_dim;
        if (!nn::matvec_bf16(key_w, emb_dim, x_bf16, key) ||
            !nn::matvec_bf16(value_w, emb_dim, x_bf16, value)) {
          ok = false;
          break;
        }
        for (uint64_t s = 0; s < streams; ++s) {
          if (!nn::rms_norm({key.data() + s * d, d},
                            key_norm_w.subspan(s * d, d), eps,
                            {key_n.data() + s * d, d}) ||
              !nn::rms_norm({hidden + s * d, d},
                            query_norm_w.subspan(s * d, d), eps,
                            {query.data() + s * d, d})) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        for (uint64_t s = 0; s < streams; ++s) {
          double acc = 0.0;
          for (uint64_t i = 0; i < d; ++i)
            acc += double(key_n[s * d + i]) * double(query[s * d + i]);
          const float sv = float(acc) * inv_sqrt_d;
          const float mag = std::sqrt(std::max(std::fabs(sv), 1e-6f));
          const float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
          gate_in[s] = sgn * mag;
        }
        if (!nn::sigmoid(gate_in, sigs)) {
          ok = false;
          break;
        }
        for (uint64_t s = 0; s < streams; ++s)
          for (uint64_t i = 0; i < d; ++i)
            gated[s * d + i] = value[i] * sigs[s];
        for (uint64_t s = 0; s < streams; ++s)
          if (!nn::rms_norm({gated.data() + s * d, d},
                            conv_norm_w.subspan(s * d, d), eps,
                            {normalized.data() + s * d, d})) {
            ok = false;
            break;
          }
        if (!ok) break;
        std::copy(normalized.begin(), normalized.end(),
                  norm_rows.begin() + r * hc_dim);
        // Dilated causal convolution over the padded rows (state history, then
        // this call's rows): tap k reads (kernel-1-k)*dilation rows back.
        for (uint64_t c = 0; c < hc_dim; ++c) {
          float acc = 0.0f;
          for (uint64_t k = 0; k < kernel; ++k) {
            const uint64_t back = (kernel - 1 - k) * dilation;
            const uint64_t prow = hist_rows + r - back;
            const float xv = prow < hist_rows
                                 ? ps.hist()[prow * hc_dim + c]
                                 : norm_rows[(prow - hist_rows) * hc_dim + c];
            const float term = conv_w[c * kernel + k] * xv;
            acc = k == 0 ? term : acc + term;
          }
          conv_sum[c] = acc;
        }
        if (!nn::silu(conv_sum, conv_out)) {
          ok = false;
          break;
        }
        float* orow = o.data() + r * hc_dim;
        for (uint64_t i = 0; i < hc_dim; ++i)
          orow[i] = hidden[i] + (gated[i] + conv_out[i]);
        for (uint64_t j = 0; j + 1 < prev_ids; ++j) ids[j] = ids[j + 1];
        ids[prev_ids - 1] = uint32_t(tok);
      }
      if (!ok) break;
      std::vector<float> new_hist(hist_rows * hc_dim);
      if (hist_rows > 0) {
        if (rows >= hist_rows) {
          std::copy_n(norm_rows.data() + (rows - hist_rows) * hc_dim,
                      hist_rows * hc_dim, new_hist.data());
        } else {
          std::copy_n(ps.hist().data() + rows * hc_dim,
                      (hist_rows - rows) * hc_dim, new_hist.data());
          std::copy_n(norm_rows.data(), rows * hc_dim,
                      new_hist.data() + (hist_rows - rows) * hc_dim);
        }
      }
      const auto cr = ps.commit(uint32_t(layer), start, rows);
      if (!cr) return std::unexpected(fail(cr.error()));
      if (hist_rows > 0)
        std::copy(new_hist.begin(), new_hist.end(), ps.hist_mut().begin());
      std::copy(ids.begin(), ids.end(), ps.ids_mut().begin());
      break;
    }
    case OpKind::QsaAttention: {
      // Indexer-selected grouped attention: the block input projects the
      // indexer's own key and query, the pooled key ring selects the KV cells,
      // and the selected cells are attended with dense GQA. The op appends its
      // K/V rows to the block's cache as it goes.
      int64_t kv_src_i = layer, state_index = -1;
      int64_t slot_qp_i = 0, slot_kp_i = 0, slot_qn_i = 0, slot_kn_i = 0;
      int64_t idx_heads_i = 0, idx_klen_i = 0, idx_topk_i = 0, idx_pool_i = 0,
              idx_rot_i = 0;
      if (!attr_i(*node, "kv_source_layer", kv_src_i) ||
          !attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "slot_q_proj", slot_qp_i) ||
          !attr_i(*node, "slot_k_proj", slot_kp_i) ||
          !attr_i(*node, "slot_q_norm", slot_qn_i) ||
          !attr_i(*node, "slot_k_norm", slot_kn_i) ||
          !attr_i(*node, "idx_heads", idx_heads_i) ||
          !attr_i(*node, "idx_key_length", idx_klen_i) ||
          !attr_i(*node, "idx_top_k", idx_topk_i) ||
          !attr_i(*node, "idx_pool", idx_pool_i) ||
          !attr_i(*node, "idx_rot_dims", idx_rot_i) || idx_heads_i <= 0 ||
          idx_klen_i <= 0 || idx_topk_i <= 0 || idx_pool_i <= 0 ||
          inputs.size() < 5) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size() ||
          states_->kind(size_t(state_index)) != StateKind::Qsa) {
        ok = false;
        break;
      }
      QsaState& qs = states_->qsa(size_t(state_index));
      const uint32_t cache_layer =
          kv_src_i >= 0 ? uint32_t(kv_src_i) : uint32_t(layer);
      if (cache_layer >= caches_->size()) {
        ok = false;
        break;
      }
      KvCache& cache = (*caches_)[cache_layer];
      const model::LayerConfig& lc = cfg.layer_config(uint32_t(layer));
      const uint64_t rows = row_count();
      const uint64_t d = cfg.embedding_length;
      const uint64_t key_len = uint64_t(idx_klen_i);
      const uint64_t idx_heads = uint64_t(idx_heads_i);
      const uint64_t pool = uint64_t(idx_pool_i);
      const uint64_t top_k = uint64_t(idx_topk_i);
      const uint64_t rot = uint64_t(idx_rot_i);
      const uint64_t q_width = uint64_t(lc.n_heads_q) * lc.head_dim;
      const uint64_t kv_width = uint64_t(cache.n_heads_kv) * cache.head_dim;
      const std::span<const float> h = f32(inputs[0]);
      const std::span<const float> q_in = f32(inputs[1]);
      const std::span<const float> k_in = f32(inputs[2]);
      const std::span<const float> v_in = f32(inputs[3]);
      std::span<float> o = f32_mut(out);
      if (h.size() != rows * d || q_in.size() != rows * q_width ||
          k_in.size() != rows * kv_width ||
          v_in.size() != rows * kv_width || o.size() != rows * q_width) {
        ok = false;
        break;
      }
      const uint64_t start = read_i64(inputs[4]);
      const uint64_t max_pools = qs.dims().max_pools();
      if (qs.dims().key_length != key_len || qs.dims().heads != idx_heads ||
          qs.dims().pool != pool || max_pools == 0 ||
          qs.pooled().size() < max_pools * key_len ||
          qs.raw().size() < pool * key_len) {
        ok = false;
        break;
      }
      if (qs.pos() != start)
        return std::unexpected(fail(
            "qsa_state: layer " + std::to_string(layer) +
            " runs from position " + std::to_string(start) +
            ", but its state is at position " + std::to_string(qs.pos())));
      const std::span<const uint16_t> q_proj = model::weight_bf16(
          model_.weights,
          {static_cast<model::WeightSlot>(slot_qp_i), weight_layer});
      const std::span<const uint16_t> k_proj = model::weight_bf16(
          model_.weights,
          {static_cast<model::WeightSlot>(slot_kp_i), weight_layer});
      const std::span<const float> q_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_qn_i));
      const std::span<const float> k_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_kn_i));
      if (q_norm_w.size() < key_len || k_norm_w.size() < key_len) {
        ok = false;
        break;
      }
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      const float score_scale = 1.0f / std::sqrt(float(key_len));
      std::vector<float> x_bf16(d), k_raw(key_len),
          q_idx(idx_heads * key_len);
      std::vector<float> mean(key_len), pooled_key(key_len);
      std::vector<std::pair<float, uint64_t>> ranked;
      std::vector<uint64_t> sel_pools, sel_cells;
      std::vector<float> k_sel, v_sel;
      for (uint64_t r = 0; r < rows && ok; ++r) {
        const uint64_t p = start + r;
        const float* hrow = h.data() + r * d;
        for (uint64_t i = 0; i < d; ++i)
          x_bf16[i] = bf16_to_f32(f32_to_bf16(hrow[i]));
        if (!nn::matvec_bf16(k_proj, d, x_bf16, k_raw) ||
            !nn::matvec_bf16(q_proj, d, x_bf16, q_idx)) {
          ok = false;
          break;
        }
        // The raw key lands in ring slot p % pool without norm or rotation.
        const uint64_t slot = p % pool;
        std::copy(k_raw.begin(), k_raw.end(),
                  qs.raw_mut().begin() + slot * key_len);
        const uint64_t gp = p / pool;
        if (slot == pool - 1) {
          // A complete pool: mean of the ring, norm, and partial rope to the
          // pool's first cell.
          for (uint64_t i = 0; i < key_len; ++i) {
            float acc = qs.raw()[i];
            for (uint64_t s = 1; s < pool; ++s)
              acc = acc + qs.raw()[s * key_len + i];
            mean[i] = acc * (1.0f / float(pool));
          }
          if (!nn::rms_norm(mean, k_norm_w.first(key_len), eps, pooled_key) ||
              !nn::rope_neox_heads(pooled_key, key_len, gp * pool, lc.rope_base,
                                   1.0f, {}, rot, 1.0f) ||
              gp >= max_pools) {
            ok = false;
            break;
          }
          std::copy(pooled_key.begin(), pooled_key.end(),
                    qs.pooled_mut().begin() + gp * key_len);
        }
        // The indexer query: per-head norm, then partial rope at this position.
        for (uint64_t hh = 0; hh < idx_heads && ok; ++hh) {
          if (!nn::rms_norm({q_idx.data() + hh * key_len, key_len},
                            q_norm_w.first(key_len), eps,
                            {pooled_key.data(), key_len})) {
            ok = false;
            break;
          }
          std::copy(pooled_key.begin(), pooled_key.end(),
                    q_idx.begin() + hh * key_len);
        }
        if (!ok) break;
        if (!nn::rope_neox_heads(q_idx, key_len, p, lc.rope_base, 1.0f, {},
                                 rot, 1.0f)) {
          ok = false;
          break;
        }
        // Score every visible complete pool: the rectified sum over the
        // indexer heads, scaled by 1/sqrt(key_length).
        const uint64_t nv = std::min<uint64_t>((p + 1) / pool, max_pools);
        ranked.clear();
        ranked.reserve(nv);
        for (uint64_t g = 0; g < nv; ++g) {
          const float* pk = qs.pooled().data() + g * key_len;
          float score = 0.0f;
          for (uint64_t hh = 0; hh < idx_heads; ++hh) {
            const float* qv = q_idx.data() + hh * key_len;
            double acc = 0.0;
            for (uint64_t i = 0; i < key_len; ++i)
              acc += double(qv[i]) * double(pk[i]);
            score += std::max(float(acc), 0.0f) * score_scale;
          }
          ranked.emplace_back(score, g);
        }
        const uint64_t n_top = std::min<uint64_t>(nv, top_k / pool);
        std::partial_sort(ranked.begin(), ranked.begin() + n_top, ranked.end(),
                          [](const auto& a, const auto& b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                          });
        sel_pools.clear();
        for (uint64_t i = 0; i < n_top; ++i) sel_pools.push_back(ranked[i].second);
        std::sort(sel_pools.begin(), sel_pools.end());
        sel_cells.clear();
        for (uint64_t g : sel_pools)
          for (uint64_t c = 0; c < pool; ++c) sel_cells.push_back(g * pool + c);
        const uint64_t n_tail = (p + 1) % pool;
        if (n_tail > 0) {
          const uint64_t gcur = p / pool;
          for (uint64_t c = 0; c < n_tail; ++c)
            sel_cells.push_back(gcur * pool + c);
        }
        // Append this row's K/V to the cache, then attend the selected cells.
        const size_t cslot = size_t(p % cache.n_slots) * kv_width;
        std::copy_n(k_in.data() + r * kv_width, kv_width,
                    cache.k.begin() + cslot);
        std::copy_n(v_in.data() + r * kv_width, kv_width,
                    cache.v.begin() + cslot);
        const uint64_t n_sel = sel_cells.size();
        k_sel.resize(n_sel * kv_width);
        v_sel.resize(n_sel * kv_width);
        for (uint64_t j = 0; j < n_sel; ++j) {
          const size_t src = size_t(sel_cells[j] % cache.n_slots) * kv_width;
          std::copy_n(cache.k.begin() + src, kv_width,
                      k_sel.begin() + j * kv_width);
          std::copy_n(cache.v.begin() + src, kv_width,
                      v_sel.begin() + j * kv_width);
        }
        if (!nn::scaled_dot_product_attention(
                {q_in.data() + r * q_width, q_width}, 1, k_sel, v_sel, n_sel,
                lc.n_heads_q, lc.n_heads_kv, lc.head_dim, false, 0, 0.0f,
                float(attn_scale), {o.data() + r * q_width, q_width})) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      const auto cr = qs.commit(uint32_t(layer), start, rows);
      if (!cr) return std::unexpected(fail(cr.error()));
      break;
    }
    case OpKind::MtpPrelude: {
      // The MTP tower's entry projection: normalise the token embedding and
      // every hidden stream, concatenate [e_norm; h_norm_s] per (row, stream)
      // and project with eh_proj ([2*width -> width]) into stream-major
      // residual rows.
      int64_t dim_i = 0, streams_i = 0, slot_eh_i = 0, slot_en_i = 0,
              slot_hn_i = 0;
      double eps_d = eps;
      attr_f(*node, "eps", eps_d);
      if (!attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "slot_enorm", slot_en_i) ||
          !attr_i(*node, "slot_hnorm", slot_hn_i) ||
          !attr_i(*node, "slot_eh_proj", slot_eh_i) || dim_i <= 0 ||
          streams_i <= 0 || !mtp_hidden_ || mtp_hidden_->hc_dim == 0 ||
          inputs.empty()) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      if (mtp_hidden_->hc_dim != dim * streams) {
        ok = false;
        break;
      }
      const std::span<const float> emb = f32(inputs[0]);
      std::span<float> o = f32_mut(out);
      if (emb.empty() || emb.size() % dim != 0) {
        ok = false;
        break;
      }
      const uint64_t rows = emb.size() / dim;
      if (o.size() != rows * streams * dim) {
        ok = false;
        break;
      }
      mtp_hidden_->ensure_rows(rows);
      const std::span<const float> enorm =
          fweight(static_cast<model::WeightSlot>(slot_en_i));
      const std::span<const float> hnorm =
          fweight(static_cast<model::WeightSlot>(slot_hn_i));
      const quant::QuantizedTensor& eh =
          qweight(static_cast<model::WeightSlot>(slot_eh_i));
      if (enorm.size() < dim || hnorm.size() < streams * dim) {
        ok = false;
        break;
      }
      const float eps_f = float(eps_d);
      std::vector<float> en(dim), hn(dim), cat(2 * dim), y(dim);
      for (uint64_t r = 0; r < rows && ok; ++r) {
        if (!nn::rms_norm({emb.data() + r * dim, dim}, enorm.first(dim),
                          eps_f, en)) {
          ok = false;
          break;
        }
        for (uint64_t s = 0; s < streams; ++s) {
          const float* hs =
              mtp_hidden_->hin.data() + (r * streams + s) * dim;
          if (!nn::rms_norm({hs, dim}, hnorm.subspan(s * dim, dim), eps_f,
                            hn)) {
            ok = false;
            break;
          }
          std::copy_n(en.begin(), dim, cat.begin());
          std::copy_n(hn.begin(), dim, cat.begin() + dim);
          if (!quant::matvec(eh, cat, y, quant::MatmulBackend::CpuQ8K)) {
            ok = false;
            break;
          }
          std::copy_n(y.begin(), dim, o.begin() + (r * streams + s) * dim);
        }
      }
      break;
    }
    case OpKind::MtpCapture: {
      // Side-effect-only: copy the trunk / draft residual rows into the MTP
      // hidden buffers (dest 0: hcap, dest 1: hin), stream-major as given.
      int64_t dest = 0;
      if (!attr_i(*node, "dest", dest) || !mtp_hidden_ ||
          mtp_hidden_->hc_dim == 0 || inputs.empty()) {
        ok = false;
        break;
      }
      const uint64_t hc_dim = mtp_hidden_->hc_dim;
      const std::span<const float> x = f32(inputs[0]);
      if (x.empty() || x.size() % hc_dim != 0 || (dest != 0 && dest != 1)) {
        ok = false;
        break;
      }
      const uint64_t rows = x.size() / hc_dim;
      mtp_hidden_->ensure_rows(rows);
      std::vector<float>& dst = dest == 0 ? mtp_hidden_->hcap : mtp_hidden_->hin;
      std::copy_n(x.begin(), rows * hc_dim, dst.begin());
      break;
    }
    default:
      ok = false;
      break;
  }

  if (!ok)
    return std::unexpected(fail("Sonic kernel failed for node '" + node->name +
                                "'"));

  // boom-r4 F2: an enabled calibration run folds this tensor's extrema into the
  // process-wide sink, keyed by the graph tensor name the Boom IR also carries.
  if (out_td->dtype == sx::DType::Float32)
    calibration::record(out_td->name.c_str(),
                        std::span<const float>(
                            reinterpret_cast<const float *>(out.data()),
                            out.size() / sizeof(float)));

  // Side-effect-only nodes (KvAppend) have an orphaned dummy output the
  // planner drops from task.outputs; return zero outputs to match the task's
  // declared output count (mirrors the CUDA backend's identical handling).
  if (task.outputs.empty())
    return std::vector<TensorValue>{};

  // Debug dump (node_dump.h): the first output, host bytes as they are. The
  // dump names the node by its first output's tensor name (the emitter's
  // unique name; the runtime node name is the shared op kind).
  if (dump_)
    dump_->write(out_td->name, out.data(), out.size(), out_td->dtype);

  std::vector<TensorValue> res;
  res.push_back(TensorValue::from_host(std::move(out)));
  if (!out2.empty())
    res.push_back(TensorValue::from_host(std::move(out2)));
  return res;
}

} // namespace sonicboom::planner
