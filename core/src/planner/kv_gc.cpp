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

// Generational KV cache GC policy (gkvgc): configuration parsing and the
// deterministic keep-map selection. Pure Layer 2 C++; no device code.

#include <sonicboom/planner/kv_gc.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

namespace sonicboom::planner {
namespace {

constexpr uint64_t kMinOldGen = 16;

std::string_view trim(std::string_view s) noexcept {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
    s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
    s.remove_suffix(1);
  return s;
}

bool parse_u64(std::string_view text, uint64_t& out) noexcept {
  text = trim(text);
  if (text.empty()) return false;
  uint64_t v = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
    v = v * 10 + d;
  }
  out = v;
  return true;
}

bool env_true(const char* raw) noexcept {
  if (!raw) return false;
  std::string_view s = trim(raw);
  std::string lower;
  lower.reserve(s.size());
  for (char c : s)
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return lower == "1" || lower == "on" || lower == "true" || lower == "yes";
}

uint64_t env_u64(const char* name, uint64_t def) noexcept {
  const char* raw = std::getenv(name);
  uint64_t v = def;
  if (raw && parse_u64(raw, v)) return v;
  return def;
}

float env_keep(const char* name, float def) noexcept {
  const char* raw = std::getenv(name);
  if (!raw) return def;
  std::string_view s = trim(raw);
  if (s.empty()) return def;
  std::string tmp(s);
  char* end = nullptr;
  const float v = std::strtof(tmp.c_str(), &end);
  if (end == tmp.c_str() || *end != '\0' || !std::isfinite(v)) return def;
  return v;
}

}  // namespace

void kv_gc_sanitize(KvGcConfig& cfg) noexcept {
  const uint64_t floor_budget =
      cfg.n_sink + cfg.n_young + kMinOldGen;
  if (cfg.budget < floor_budget) cfg.budget = floor_budget;
  if (!std::isfinite(cfg.keep_old_ratio)) cfg.keep_old_ratio = 0.5f;
  cfg.keep_old_ratio = std::clamp(cfg.keep_old_ratio, 0.1f, 0.9f);
  if (cfg.obs_window == 0) cfg.obs_window = 1;
  if (cfg.obs_window > 4096) cfg.obs_window = 4096;
}

KvGcConfig kv_gc_config_from_env() noexcept {
  KvGcConfig cfg;
  cfg.enabled = env_true(std::getenv("SONICBOOM_KV_GC"));
  cfg.budget = env_u64("SONICBOOM_KV_GC_BUDGET", cfg.budget);
  cfg.n_sink = env_u64("SONICBOOM_KV_GC_SINK", cfg.n_sink);
  cfg.n_young = env_u64("SONICBOOM_KV_GC_YOUNG", cfg.n_young);
  const uint64_t obs = env_u64("SONICBOOM_KV_GC_OBS", cfg.obs_window);
  cfg.obs_window =
      obs > 4096 ? 4096 : (obs == 0 ? 1 : static_cast<uint32_t>(obs));
  cfg.keep_old_ratio =
      env_keep("SONICBOOM_KV_GC_KEEP", cfg.keep_old_ratio);
  kv_gc_sanitize(cfg);
  return cfg;
}

uint64_t kv_gc_prefill_chunk_limit(const KvGcConfig& cfg_in,
                                   uint64_t preferred) noexcept {
  KvGcConfig cfg = cfg_in;
  kv_gc_sanitize(cfg);
  const uint64_t used = cfg.n_sink + cfg.n_young;
  if (cfg.budget <= used) return 1;
  const uint64_t old_max = cfg.budget - used;
  if (old_max <= 1) return 1;
  const double ratio =
      std::clamp(std::isfinite(cfg.keep_old_ratio) ? cfg.keep_old_ratio : 0.5f,
                 0.1f, 0.9f);
  uint64_t k =
      static_cast<uint64_t>(std::floor(ratio * static_cast<double>(old_max)));
  if (k < 1) k = 1;
  if (k > old_max - 1) k = old_max - 1;
  const uint64_t new_max = used + k;
  const uint64_t free = cfg.budget > new_max ? cfg.budget - new_max : 1;
  uint64_t lim = std::min(preferred, free);
  if (lim == 0) lim = 1;
  uint64_t p = 1;
  while (p <= lim / 2) p <<= 1;
  return p;
}

std::vector<uint32_t> kv_gc_select_keep_indices(
    uint64_t kv_len, std::span<const float> old_scores, const KvGcConfig& cfg) {
  std::vector<uint32_t> keep;
  const uint64_t n_sink = cfg.n_sink;
  const uint64_t n_young = cfg.n_young;
  // Guard against overflow in the threshold sum.
  if (kv_len <= n_sink || kv_len - n_sink <= n_young + 1) return keep;
  const uint64_t old_len = kv_len - n_sink - n_young;
  if (old_scores.size() < old_len) return keep;
  if (old_len > std::numeric_limits<uint32_t>::max() - n_sink) return keep;

  float ratio = std::isfinite(cfg.keep_old_ratio) ? cfg.keep_old_ratio : 0.5f;
  ratio = std::clamp(ratio, 0.1f, 0.9f);
  uint64_t k = static_cast<uint64_t>(
      std::floor(static_cast<double>(ratio) * static_cast<double>(old_len)));
  if (k < 1) k = 1;
  if (k > old_len - 1) k = old_len - 1;

  // Rank the old-generation slots: higher score first, ties by smaller index.
  // NaN is treated as the lowest possible score so the comparator is a strict
  // weak ordering.
  struct Ranked {
    float score;
    uint32_t idx;
  };
  std::vector<Ranked> ranked;
  ranked.reserve(old_len);
  for (uint64_t i = 0; i < old_len; ++i) {
    float s = old_scores[i];
    if (std::isnan(s)) s = -std::numeric_limits<float>::infinity();
    ranked.push_back(Ranked{s, static_cast<uint32_t>(i)});
  }
  auto better = [](const Ranked& a, const Ranked& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
  };
  std::nth_element(ranked.begin(), ranked.begin() + k, ranked.end(), better);
  ranked.resize(k);
  std::sort(ranked.begin(), ranked.end(),
            [](const Ranked& a, const Ranked& b) { return a.idx < b.idx; });

  keep.reserve(n_sink + k + n_young);
  for (uint64_t i = 0; i < n_sink; ++i)
    keep.push_back(static_cast<uint32_t>(i));
  for (const Ranked& r : ranked)
    keep.push_back(static_cast<uint32_t>(n_sink + r.idx));
  for (uint64_t i = kv_len - n_young; i < kv_len; ++i)
    keep.push_back(static_cast<uint32_t>(i));
  return keep;
}

}  // namespace sonicboom::planner
