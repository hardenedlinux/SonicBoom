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

#include "classify_train_internal.h"

#include <sonicboom/thread_pool.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(SONICBOOM_USE_CUDA)
#include "classify_train_cuda.h"
#endif

namespace sonicboom::classify::detail {
namespace {

using sonicboom::ThreadPool;
using Matrix = std::vector<float>;

constexpr float kGeluInvSqrt2 = 0.70710678118654752440f;
constexpr double kGeluInvSqrt2Pi = 0.39894228040143267794;

float gelu_value(float v) {
  return 0.5f * v * (1.0f + std::erf(v * kGeluInvSqrt2));
}

float gelu_deriv(float v) {
  const double d = static_cast<double>(v);
  const double cdf = 0.5 * (1.0 + std::erf(d * static_cast<double>(kGeluInvSqrt2)));
  const double pdf = kGeluInvSqrt2Pi * std::exp(-0.5 * d * d);
  return static_cast<float>(cdf + d * pdf);
}

// ---------------------------------------------------------------------------
// RNG
// ---------------------------------------------------------------------------

}  // namespace

uint64_t Rng::next_u64() {
  state += 0x9e3779b97f4a7c15ull;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

double Rng::uniform() {
  return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}

float Rng::normal(float sigma) {
  double u1 = uniform();
  if (u1 <= 0.0) u1 = 1.0 / 9007199254740992.0;
  const double u2 = uniform();
  const double r = std::sqrt(-2.0 * std::log(u1));
  return static_cast<float>(static_cast<double>(sigma) * r *
                            std::cos(2.0 * std::numbers::pi * u2));
}

ParamLayout make_layout(const xlmr::Config& cfg, const LabelsSpec& spec,
                        int64_t rank, double alpha) {
  ParamLayout layout;
  layout.layers = cfg.num_hidden_layers;
  layout.hidden = cfg.hidden_size;
  layout.rank = rank;
  layout.scale = alpha / static_cast<double>(rank);
  const int64_t H = layout.hidden;
  int64_t off = 0;
  layout.loras.reserve(static_cast<size_t>(layout.layers * 4));
  for (int64_t l = 0; l < layout.layers; ++l) {
    for (int64_t p = 0; p < 4; ++p) {
      LoRASlot slot;
      slot.layer = l;
      slot.proj = static_cast<int>(p);
      slot.in = H;
      slot.out = H;
      slot.rank = rank;
      slot.a_offset = off;
      off += rank * H;
      slot.b_offset = off;
      off += H * rank;
      layout.slices.push_back({slot.a_offset, rank * H, 0,
                               static_cast<int>(l * 4 + p)});
      layout.slices.push_back({slot.b_offset, H * rank, 1,
                               static_cast<int>(l * 4 + p)});
      layout.loras.push_back(slot);
    }
  }
  layout.lora_total = off;
  layout.heads.resize(spec.heads.size());
  for (size_t h = 0; h < spec.heads.size(); ++h) {
    HeadSlot hs;
    hs.head = static_cast<int>(h);
    hs.num_labels = static_cast<int64_t>(spec.heads[h].labels.size());
    hs.hidden = H;
    hs.w_offset = off;
    off += hs.num_labels * H;
    hs.b_offset = off;
    off += hs.num_labels;
    layout.slices.push_back({hs.w_offset, hs.num_labels * H, 2,
                             static_cast<int>(h)});
    layout.slices.push_back({hs.b_offset, hs.num_labels, 3,
                             static_cast<int>(h)});
    layout.heads[h] = hs;
  }
  layout.total = off;
  return layout;
}

std::vector<float> init_params(const ParamLayout& layout, uint64_t seed) {
  std::vector<float> params(static_cast<size_t>(layout.total), 0.0f);
  Rng rng(seed);
  for (const LoRASlot& s : layout.loras) {
    for (int64_t i = 0; i < s.rank * s.in; ++i) {
      params[static_cast<size_t>(s.a_offset + i)] = rng.normal(0.02f);
    }
  }
  for (const HeadSlot& h : layout.heads) {
    for (int64_t i = 0; i < h.num_labels * h.hidden; ++i) {
      params[static_cast<size_t>(h.w_offset + i)] = rng.normal(0.02f);
    }
  }
  return params;
}

AdamState make_adam(const ParamLayout& layout) {
  AdamState st;
  st.m.assign(static_cast<size_t>(layout.total), 0.0f);
  st.v.assign(static_cast<size_t>(layout.total), 0.0f);
  st.step.assign(layout.slices.size(), 0);
  return st;
}

OptimizerStepInfo adamw_step(const ParamLayout& layout,
                             std::vector<float>& params,
                             std::vector<float>& grads, AdamState& state,
                             double lr, double weight_decay,
                             double grad_clip) {
  OptimizerStepInfo info;
  info.head_updates.assign(layout.heads.size(), 0);
  double sumsq = 0.0;
  for (size_t i = 0; i < grads.size(); ++i) {
    const double g = static_cast<double>(grads[i]);
    sumsq += g * g;
  }
  info.grad_norm = std::sqrt(sumsq);
  if (grad_clip > 0.0 && info.grad_norm > grad_clip) {
    const double scale = grad_clip / (info.grad_norm + 1e-12);
    for (float& g : grads) g = static_cast<float>(static_cast<double>(g) * scale);
  }
  constexpr double b1 = 0.9;
  constexpr double b2 = 0.999;
  constexpr double eps = 1e-8;
  for (size_t si = 0; si < layout.slices.size(); ++si) {
    const ParamSlice& sl = layout.slices[si];
    bool nonzero = false;
    for (int64_t i = 0; i < sl.count; ++i) {
      if (grads[static_cast<size_t>(sl.offset + i)] != 0.0f) {
        nonzero = true;
        break;
      }
    }
    if (!nonzero) continue;
    state.step[si] += 1;
    const double t = static_cast<double>(state.step[si]);
    const double bc1 = 1.0 - std::pow(b1, t);
    const double bc2 = 1.0 - std::pow(b2, t);
    for (int64_t i = 0; i < sl.count; ++i) {
      const size_t idx = static_cast<size_t>(sl.offset + i);
      const double g = static_cast<double>(grads[idx]);
      double m = b1 * static_cast<double>(state.m[idx]) + (1.0 - b1) * g;
      double v = b2 * static_cast<double>(state.v[idx]) + (1.0 - b2) * g * g;
      state.m[idx] = static_cast<float>(m);
      state.v[idx] = static_cast<float>(v);
      const double mhat = m / bc1;
      const double vhat = v / bc2;
      const double p = static_cast<double>(params[idx]);
      const double upd = mhat / (std::sqrt(vhat) + eps);
      params[idx] = static_cast<float>(p - lr * (upd + weight_decay * p));
    }
    if (sl.kind == 2 && sl.index >= 0 &&
        static_cast<size_t>(sl.index) < info.head_updates.size()) {
      info.head_updates[static_cast<size_t>(sl.index)] += 1;
    }
  }
  return info;
}

std::vector<TokenizedSample> tokenize_samples(
    const std::vector<Sample>& samples, const vocab::XlmrTokenizer& tok,
    int64_t max_tokens) {
  std::vector<TokenizedSample> out;
  out.reserve(samples.size());
  for (const Sample& s : samples) {
    TokenizedSample ts;
    ts.ids = tok.encode(s.text, s.context, max_tokens);
    ts.labels = s.labels;
    out.push_back(std::move(ts));
  }
  return out;
}

PaddedBatch build_batch(const std::vector<TokenizedSample>& data,
                        const std::vector<int>& order, int64_t start,
                        int64_t count, int32_t pad_id) {
  PaddedBatch b;
  if (start < 0 || count <= 0 ||
      start + count > static_cast<int64_t>(order.size())) {
    return b;
  }
  b.B = count;
  int64_t smax = 1;
  for (int64_t i = 0; i < count; ++i) {
    const TokenizedSample& s =
        data[static_cast<size_t>(order[static_cast<size_t>(start + i)])];
    smax = std::max(smax, static_cast<int64_t>(s.ids.size()));
  }
  b.S = smax;
  const size_t heads =
      data.empty() ? 0 : data[static_cast<size_t>(order[static_cast<size_t>(start)])].labels.size();
  b.ids.assign(static_cast<size_t>(b.B * b.S), pad_id);
  b.mask.assign(static_cast<size_t>(b.B * b.S), 0);
  b.labels.assign(static_cast<size_t>(b.B) * heads, -1);
  b.order_indices.reserve(static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    const int oi = order[static_cast<size_t>(start + i)];
    b.order_indices.push_back(oi);
    const TokenizedSample& s = data[static_cast<size_t>(oi)];
    for (size_t j = 0; j < s.ids.size(); ++j) {
      b.ids[static_cast<size_t>(i * b.S + static_cast<int64_t>(j))] = s.ids[j];
      b.mask[static_cast<size_t>(i * b.S + static_cast<int64_t>(j))] = 1;
    }
    for (size_t h = 0; h < heads && h < s.labels.size(); ++h) {
      b.labels[static_cast<size_t>(static_cast<int64_t>(i) * static_cast<int64_t>(heads) +
                                   static_cast<int64_t>(h))] = s.labels[h];
    }
  }
  return b;
}

std::vector<int> make_order(int64_t n, uint64_t seed, int64_t epoch) {
  std::vector<int> order(static_cast<size_t>(std::max<int64_t>(0, n)));
  for (int64_t i = 0; i < n; ++i) order[static_cast<size_t>(i)] = static_cast<int>(i);
  Rng rng(seed ^ (0x9e3779b97f4a7c15ull * static_cast<uint64_t>(epoch + 1)));
  for (int64_t i = n - 1; i > 0; --i) {
    const uint64_t j = rng.next_u64() % static_cast<uint64_t>(i + 1);
    std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
  }
  return order;
}

void head_logits(const ParamLayout& layout, const std::vector<float>& params,
                 const std::vector<float>& pooled, int64_t B, Logits* out) {
  const int64_t H = layout.hidden;
  out->assign(static_cast<size_t>(B), {});
  for (int64_t i = 0; i < B; ++i) {
    (*out)[static_cast<size_t>(i)].resize(layout.heads.size());
    for (size_t h = 0; h < layout.heads.size(); ++h) {
      const HeadSlot& hs = layout.heads[h];
      auto& row = (*out)[static_cast<size_t>(i)][h];
      row.resize(static_cast<size_t>(hs.num_labels));
      const float* p = pooled.data() + static_cast<size_t>(i * H);
      for (int64_t l = 0; l < hs.num_labels; ++l) {
        const float* w =
            params.data() + static_cast<size_t>(hs.w_offset + l * H);
        double sum = static_cast<double>(
            params[static_cast<size_t>(hs.b_offset + l)]);
        for (int64_t d = 0; d < H; ++d) {
          sum += static_cast<double>(w[d]) * static_cast<double>(p[d]);
        }
        row[static_cast<size_t>(l)] = sum;
      }
    }
  }
}

double head_loss_backward(const ParamLayout& layout,
                          const std::vector<float>& params,
                          std::vector<float>& grads,
                          const std::vector<float>& pooled,
                          const std::vector<int32_t>& labels, int64_t B,
                          std::vector<float>* dpooled) {
  const int64_t H = layout.hidden;
  const int64_t heads = static_cast<int64_t>(layout.heads.size());
  dpooled->assign(static_cast<size_t>(B * H), 0.0f);
  int64_t valid_samples = 0;
  for (int64_t i = 0; i < B; ++i) {
    for (int64_t h = 0; h < heads; ++h) {
      if (labels[static_cast<size_t>(i * heads + h)] >= 0) {
        ++valid_samples;
        break;
      }
    }
  }
  if (valid_samples == 0) return 0.0;
  double total_loss = 0.0;
  for (int64_t i = 0; i < B; ++i) {
    const int32_t* lab_row =
        labels.data() + static_cast<size_t>(i * heads);
    int64_t valid_heads = 0;
    for (int64_t h = 0; h < heads; ++h) {
      if (lab_row[h] >= 0) ++valid_heads;
    }
    if (valid_heads == 0) continue;
    const float* p = pooled.data() + static_cast<size_t>(i * H);
    float* dp = dpooled->data() + static_cast<size_t>(i * H);
    const double scale =
        1.0 / (static_cast<double>(valid_samples) *
               static_cast<double>(valid_heads));
    double sample_loss = 0.0;
    for (int64_t h = 0; h < heads; ++h) {
      const int32_t y = lab_row[h];
      if (y < 0) continue;
      const HeadSlot& hs = layout.heads[static_cast<size_t>(h)];
      const int64_t nl = hs.num_labels;
      if (y >= nl) continue;
      std::vector<double> z(static_cast<size_t>(nl));
      double mx = -std::numeric_limits<double>::infinity();
      for (int64_t l = 0; l < nl; ++l) {
        const float* w = params.data() +
                         static_cast<size_t>(hs.w_offset + l * H);
        double sum =
            static_cast<double>(params[static_cast<size_t>(hs.b_offset + l)]);
        for (int64_t d = 0; d < H; ++d) {
          sum += static_cast<double>(w[d]) * static_cast<double>(p[d]);
        }
        z[static_cast<size_t>(l)] = sum;
        mx = std::max(mx, sum);
      }
      double denom = 0.0;
      for (int64_t l = 0; l < nl; ++l) {
        z[static_cast<size_t>(l)] = std::exp(z[static_cast<size_t>(l)] - mx);
        denom += z[static_cast<size_t>(l)];
      }
      double ptrue = 0.0;
      for (int64_t l = 0; l < nl; ++l) {
        z[static_cast<size_t>(l)] /= denom;
        if (l == y) ptrue = z[static_cast<size_t>(l)];
      }
      sample_loss += -std::log(std::max(ptrue, 1e-300));
      for (int64_t l = 0; l < nl; ++l) {
        double dlogit = z[static_cast<size_t>(l)] - (l == y ? 1.0 : 0.0);
        dlogit *= scale;
        const float* w = params.data() +
                         static_cast<size_t>(hs.w_offset + l * H);
        const size_t goff = static_cast<size_t>(hs.w_offset + l * H);
        for (int64_t d = 0; d < H; ++d) {
          grads[goff + static_cast<size_t>(d)] +=
              static_cast<float>(dlogit * static_cast<double>(p[d]));
          dp[d] += static_cast<float>(dlogit * static_cast<double>(w[d]));
        }
        grads[static_cast<size_t>(hs.b_offset + l)] +=
            static_cast<float>(dlogit);
      }
    }
    total_loss += sample_loss / static_cast<double>(valid_heads);
  }
  return total_loss / static_cast<double>(valid_samples);
}

HeadMetrics head_metrics(const Logits& logits,
                         const std::vector<Sample>& samples,
                         const LabelsSpec& spec, int head, double temperature) {
  HeadMetrics m;
  if (head < 0 || static_cast<size_t>(head) >= spec.heads.size()) return m;
  const int64_t nl =
      static_cast<int64_t>(spec.heads[static_cast<size_t>(head)].labels.size());
  if (nl <= 0) return m;
  const double T = temperature > 0.0 ? temperature : 1.0;
  double nll_sum = 0.0;
  int64_t correct = 0;
  int64_t total = 0;
  std::vector<int64_t> tp(static_cast<size_t>(nl), 0);
  std::vector<int64_t> fp(static_cast<size_t>(nl), 0);
  std::vector<int64_t> fn(static_cast<size_t>(nl), 0);
  constexpr int kBins = 10;
  std::vector<int64_t> bin_count(kBins, 0);
  std::vector<double> bin_conf(kBins, 0.0);
  std::vector<int64_t> bin_correct(kBins, 0);
  for (size_t i = 0; i < samples.size() && i < logits.size(); ++i) {
    if (static_cast<size_t>(head) >= samples[i].labels.size()) continue;
    const int32_t y = samples[i].labels[static_cast<size_t>(head)];
    if (y < 0 || y >= nl) continue;
    const auto& z = logits[i][static_cast<size_t>(head)];
    if (static_cast<int64_t>(z.size()) != nl) continue;
    double mx = -std::numeric_limits<double>::infinity();
    for (int64_t l = 0; l < nl; ++l) mx = std::max(mx, z[static_cast<size_t>(l)] / T);
    double sum = 0.0;
    std::vector<double> p(static_cast<size_t>(nl));
    for (int64_t l = 0; l < nl; ++l) {
      p[static_cast<size_t>(l)] = std::exp(z[static_cast<size_t>(l)] / T - mx);
      sum += p[static_cast<size_t>(l)];
    }
    if (sum <= 0.0) continue;
    int64_t pred = 0;
    double best = -1.0;
    for (int64_t l = 0; l < nl; ++l) {
      p[static_cast<size_t>(l)] /= sum;
      if (p[static_cast<size_t>(l)] > best) {
        best = p[static_cast<size_t>(l)];
        pred = l;
      }
    }
    nll_sum += -std::log(std::max(p[static_cast<size_t>(y)], 1e-300));
    ++total;
    if (pred == y) ++correct;
    for (int64_t l = 0; l < nl; ++l) {
      if (pred == l && y == l) ++tp[static_cast<size_t>(l)];
      else if (pred == l && y != l) ++fp[static_cast<size_t>(l)];
      else if (pred != l && y == l) ++fn[static_cast<size_t>(l)];
    }
    int bin = static_cast<int>(std::floor(best * kBins));
    if (bin < 0) bin = 0;
    if (bin >= kBins) bin = kBins - 1;
    ++bin_count[static_cast<size_t>(bin)];
    bin_conf[static_cast<size_t>(bin)] += best;
    if (pred == y) ++bin_correct[static_cast<size_t>(bin)];
  }
  if (total == 0) return m;
  m.nll = nll_sum / static_cast<double>(total);
  m.accuracy = static_cast<double>(correct) / static_cast<double>(total);
  double f1_sum = 0.0;
  for (int64_t l = 0; l < nl; ++l) {
    const double tpv = static_cast<double>(tp[static_cast<size_t>(l)]);
    const double fpv = static_cast<double>(fp[static_cast<size_t>(l)]);
    const double fnv = static_cast<double>(fn[static_cast<size_t>(l)]);
    const double denom = 2.0 * tpv + fpv + fnv;
    f1_sum += denom > 0.0 ? 2.0 * tpv / denom : 0.0;
  }
  m.macro_f1 = f1_sum / static_cast<double>(nl);
  double ece = 0.0;
  for (int b = 0; b < kBins; ++b) {
    if (bin_count[static_cast<size_t>(b)] == 0) continue;
    const double cnt = static_cast<double>(bin_count[static_cast<size_t>(b)]);
    const double conf = bin_conf[static_cast<size_t>(b)] / cnt;
    const double acc =
        static_cast<double>(bin_correct[static_cast<size_t>(b)]) / cnt;
    ece += (cnt / static_cast<double>(total)) * std::fabs(conf - acc);
  }
  m.ece = ece;
  return m;
}

double fit_temperature(const Logits& logits,
                       const std::vector<Sample>& samples,
                       const LabelsSpec& spec, int head) {
  if (head < 0 || static_cast<size_t>(head) >= spec.heads.size()) return 1.0;
  std::vector<std::vector<double>> rows;
  std::vector<int32_t> targets;
  for (size_t i = 0; i < samples.size() && i < logits.size(); ++i) {
    if (static_cast<size_t>(head) >= samples[i].labels.size()) continue;
    const int32_t y = samples[i].labels[static_cast<size_t>(head)];
    if (y < 0) continue;
    if (logits[i].size() <= static_cast<size_t>(head)) continue;
    rows.push_back(logits[i][static_cast<size_t>(head)]);
    targets.push_back(y);
  }
  if (rows.empty()) return 1.0;
  auto eval = [&](double T) {
    if (!(T > 0.0)) return std::numeric_limits<double>::infinity();
    double sum = 0.0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& z = rows[i];
      const int32_t y = targets[i];
      double mx = -std::numeric_limits<double>::infinity();
      for (double v : z) mx = std::max(mx, v / T);
      double denom = 0.0;
      double zy = 0.0;
      for (size_t l = 0; l < z.size(); ++l) {
        const double e = std::exp(z[l] / T - mx);
        denom += e;
        if (static_cast<int32_t>(l) == y) zy = z[l] / T - mx;
      }
      sum += -(zy - std::log(denom));
    }
    return sum / static_cast<double>(rows.size());
  };
  const double base = eval(1.0);
  constexpr double kMinTemperature = 0.25;
  constexpr double kMaxTemperature = 5.0;
  const double lo = std::log(kMinTemperature);
  const double hi = std::log(kMaxTemperature);
  constexpr int kGrid = 200;
  double best_x = 0.0;
  double best_v = base;
  for (int i = 0; i <= kGrid; ++i) {
    const double x = lo + (hi - lo) * static_cast<double>(i) / kGrid;
    const double v = eval(std::exp(x));
    if (v < best_v) {
      best_v = v;
      best_x = x;
    }
  }
  if (best_x == 0.0 && best_v >= base) return 1.0;
  double a = std::max(lo, best_x - (hi - lo) / kGrid);
  double b = std::min(hi, best_x + (hi - lo) / kGrid);
  constexpr double gr = 0.61803398874989484820;
  double c = b - gr * (b - a);
  double d = a + gr * (b - a);
  double fc = eval(std::exp(c));
  double fd = eval(std::exp(d));
  for (int it = 0; it < 60; ++it) {
    if (fc < fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - gr * (b - a);
      fc = eval(std::exp(c));
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + gr * (b - a);
      fd = eval(std::exp(d));
    }
  }
  const double x = 0.5 * (a + b);
  const double v = eval(std::exp(x));
  if (!(v < base)) return 1.0;
  const double T = std::exp(x);
  if (!std::isfinite(T)) return 1.0;
  return std::min(kMaxTemperature, std::max(kMinTemperature, T));
}

std::string read_text_file_or_empty(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

bool write_text_file(const std::filesystem::path& path,
                     const std::string& text, std::string* err) {
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (err) *err = "cannot create directory " + path.parent_path().string() +
                      ": " + ec.message();
      return false;
    }
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "cannot open " + path.string() + " for writing";
    return false;
  }
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  if (!out) {
    if (err) *err = "cannot write " + path.string();
    return false;
  }
  return true;
}

void merge_lora_host(xlmr::detail::HostWeights& w, const ParamLayout& layout,
                     const std::vector<float>& params) {
  const int64_t H = layout.hidden;
  for (int64_t l = 0; l < layout.layers; ++l) {
    xlmr::detail::LayerW& lw = w.layers[static_cast<size_t>(l)];
    xlmr::detail::DenseW* projs[4] = {&lw.q, &lw.k, &lw.v, &lw.o};
    for (int p = 0; p < 4; ++p) {
      const LoRASlot& s = layout.lora(l, p);
      const int64_t r = s.rank;
      const float* A = params.data() + static_cast<size_t>(s.a_offset);
      const float* B = params.data() + static_cast<size_t>(s.b_offset);
      float* W = projs[p]->w.data();
      for (int64_t o = 0; o < H; ++o) {
        for (int64_t i = 0; i < H; ++i) {
          double delta = 0.0;
          for (int64_t k = 0; k < r; ++k) {
            delta += static_cast<double>(B[o * r + k]) *
                     static_cast<double>(A[k * H + i]);
          }
          W[o * H + i] = static_cast<float>(
              static_cast<double>(W[o * H + i]) + layout.scale * delta);
        }
      }
    }
  }
}

namespace {

struct OutTensor {
  std::string name;
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t bytes = 0;
};

void add_tensor(std::vector<OutTensor>& list, const std::string& name,
                std::vector<int64_t> shape, const std::vector<float>& v) {
  list.push_back({name, std::move(shape), v.data(),
                  v.size() * sizeof(float)});
}

void add_dense(std::vector<OutTensor>& list, const std::string& base,
               const xlmr::detail::DenseW& d) {
  add_tensor(list, base + ".weight", {d.out, d.in}, d.w);
  add_tensor(list, base + ".bias", {d.out}, d.b);
}

void add_norm(std::vector<OutTensor>& list, const std::string& base,
              const xlmr::detail::NormW& n) {
  add_tensor(list, base + ".weight", {n.dim}, n.g);
  add_tensor(list, base + ".bias", {n.dim}, n.b);
}

std::string json_escape(const std::string& s) {
  std::string out;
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

bool copy_if_exists(const std::filesystem::path& src,
                    const std::filesystem::path& dst, bool required,
                    std::string* err) {
  std::error_code ec;
  if (!std::filesystem::exists(src, ec)) {
    if (required) {
      if (err) *err = "missing required file " + src.string();
      return false;
    }
    return true;
  }
  std::filesystem::copy_file(src, dst,
                             std::filesystem::copy_options::overwrite_existing,
                             ec);
  if (ec) {
    if (err) *err = "cannot copy " + src.string() + ": " + ec.message();
    return false;
  }
  return true;
}

}  // namespace

bool write_merged_directory(const xlmr::detail::HostWeights& w,
                            const ParamLayout& layout,
                            const std::vector<float>& params,
                            const LabelsSpec& out_spec,
                            const std::filesystem::path& model_dir,
                            const std::filesystem::path& out_dir,
                            std::string* err) {
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    if (err) *err = "cannot create output directory: " + ec.message();
    return false;
  }
  const xlmr::Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  std::vector<OutTensor> list;
  add_tensor(list, "embeddings.word_embeddings.weight",
             {c.vocab_size, H}, w.word_emb);
  add_tensor(list, "embeddings.position_embeddings.weight",
             {c.max_position_embeddings, H}, w.pos_emb);
  add_tensor(list, "embeddings.token_type_embeddings.weight",
             {c.type_vocab_size, H}, w.type_emb);
  add_norm(list, "embeddings.LayerNorm", w.emb_ln);
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    const std::string p = xlmr::detail::layer_prefix(l);
    add_dense(list, p + "attention.self.query", lw.q);
    add_dense(list, p + "attention.self.key", lw.k);
    add_dense(list, p + "attention.self.value", lw.v);
    add_dense(list, p + "attention.output.dense", lw.o);
    add_norm(list, p + "attention.output.LayerNorm", lw.attn_ln);
    add_dense(list, p + "intermediate.dense", lw.fc1);
    add_dense(list, p + "output.dense", lw.fc2);
    add_norm(list, p + "output.LayerNorm", lw.out_ln);
  }
  for (size_t h = 0; h < out_spec.heads.size(); ++h) {
    const HeadSlot& hs = layout.heads[h];
    const std::string base = "classifier." + out_spec.heads[h].name;
    const float* wp = params.data() + static_cast<size_t>(hs.w_offset);
    const float* bp = params.data() + static_cast<size_t>(hs.b_offset);
    list.push_back({base + ".weight", {hs.num_labels, hs.hidden}, wp,
                    static_cast<size_t>(hs.num_labels * hs.hidden) *
                        sizeof(float)});
    list.push_back({base + ".bias", {hs.num_labels}, bp,
                    static_cast<size_t>(hs.num_labels) * sizeof(float)});
  }
  size_t offset = 0;
  std::vector<std::pair<size_t, size_t>> offsets;
  offsets.reserve(list.size());
  for (const OutTensor& t : list) {
    offset = (offset + 7) & ~static_cast<size_t>(7);
    offsets.push_back({offset, offset + t.bytes});
    offset += t.bytes;
  }
  std::ostringstream header;
  header << '{';
  for (size_t i = 0; i < list.size(); ++i) {
    if (i) header << ',';
    header << '"' << json_escape(list[i].name)
           << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t s = 0; s < list[i].shape.size(); ++s) {
      if (s) header << ',';
      header << list[i].shape[s];
    }
    header << "],\"data_offsets\":[" << offsets[i].first << ','
           << offsets[i].second << "]}";
  }
  header << '}';
  std::string header_str = header.str();
  while (header_str.size() % 8 != 0) header_str.push_back(' ');
  const uint64_t header_len = header_str.size();
  const auto st_path = out_dir / "model.safetensors";
  std::ofstream out(st_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "cannot open " + st_path.string() + " for writing";
    return false;
  }
  out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
  out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
  size_t written = 0;
  const char zero[8] = {0};
  for (size_t i = 0; i < list.size(); ++i) {
    const size_t start = offsets[i].first;
    if (start > written) {
      size_t pad = start - written;
      while (pad > 0) {
        const size_t chunk = std::min(pad, sizeof(zero));
        out.write(zero, static_cast<std::streamsize>(chunk));
        pad -= chunk;
        written += chunk;
      }
    }
    out.write(static_cast<const char*>(list[i].data),
              static_cast<std::streamsize>(list[i].bytes));
    written += list[i].bytes;
  }
  if (!out) {
    if (err) *err = "cannot write " + st_path.string();
    return false;
  }
  if (!copy_if_exists(model_dir / "config.json", out_dir / "config.json",
                      true, err)) {
    return false;
  }
  const char* optional_files[] = {
      "tokenizer.json", "sentencepiece.bpe.model", "tokenizer_config.json",
      "special_tokens_map.json"};
  for (const char* f : optional_files) {
    if (!copy_if_exists(model_dir / f, out_dir / f, false, err)) return false;
  }
  if (!write_text_file(out_dir / "labels.scm", format_labels(out_spec), err)) {
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// CPU LoRA forward / backward
// ---------------------------------------------------------------------------

namespace {

struct LayerActs {
  int64_t B = 0, S = 0, M = 0, H = 0, I = 0, r = 0, heads = 0, Dh = 0;
  Matrix q, k, v;
  Matrix probs;  // B*heads*S*S, present when requested
  Matrix attn;   // M*H
  Matrix x1;     // M*H
  Matrix ln1;    // M*H
  Matrix ffn_pre;  // M*I
  Matrix x2;     // M*H
  Matrix out;    // M*H
  Matrix tq, tk, tv, to;  // M*r
};

void linear_fwd_lora(const float* x, int64_t M, int64_t K, int64_t N,
                     const float* base_w, const float* base_b,
                     const float* A, const float* B, int64_t r, double scale,
                     float* y, float* t_out) {
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M), [&](uint64_t begin, uint64_t end) {
        for (uint64_t m = begin; m < end; ++m) {
          const float* xr = x + m * static_cast<uint64_t>(K);
          float* yr = y + m * static_cast<uint64_t>(N);
          for (int64_t n = 0; n < N; ++n) {
            const float* wr = base_w + n * K;
            double sum = static_cast<double>(base_b[n]);
            for (int64_t k = 0; k < K; ++k) {
              sum += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            yr[n] = static_cast<float>(sum);
          }
        }
      });
  if (!A || !B) return;
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M), [&](uint64_t begin, uint64_t end) {
        std::vector<double> tr(static_cast<size_t>(r));
        for (uint64_t m = begin; m < end; ++m) {
          const float* xr = x + m * static_cast<uint64_t>(K);
          float* yr = y + m * static_cast<uint64_t>(N);
          for (int64_t j = 0; j < r; ++j) {
            const float* ar = A + j * K;
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
              sum += static_cast<double>(xr[k]) * static_cast<double>(ar[k]);
            }
            tr[static_cast<size_t>(j)] = sum;
            if (t_out) {
              t_out[m * static_cast<uint64_t>(r) +
                    static_cast<uint64_t>(j)] = static_cast<float>(sum);
            }
          }
          for (int64_t n = 0; n < N; ++n) {
            const float* br = B + n * r;
            double sum = 0.0;
            for (int64_t j = 0; j < r; ++j) {
              sum += static_cast<double>(br[j]) * tr[static_cast<size_t>(j)];
            }
            yr[n] = static_cast<float>(static_cast<double>(yr[n]) +
                                       scale * sum);
          }
        }
      });
}

void linear_fwd_frozen(const float* x, int64_t M, int64_t K,
                       const xlmr::detail::DenseW& w, float* y) {
  linear_fwd_lora(x, M, K, w.out, w.w.data(), w.b.data(), nullptr, nullptr,
                  0, 0.0, y, nullptr);
}

void attention_fwd(const float* q, const float* k, const float* v,
                   const uint8_t* mask, int64_t B, int64_t S, int64_t heads,
                   int64_t Dh, float* out, float* probs, bool store_probs) {
  const int64_t H = heads * Dh;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  if (probs) {
    std::fill(probs, probs + static_cast<size_t>(B * heads * S * S), 0.0f);
  }
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(B * heads),
      [&](uint64_t begin, uint64_t end) {
        std::vector<float> score(static_cast<size_t>(S));
        for (uint64_t bh = begin; bh < end; ++bh) {
          const int64_t b = static_cast<int64_t>(bh) / heads;
          const int64_t h = static_cast<int64_t>(bh) % heads;
          const uint8_t* mb = mask + b * S;
          for (int64_t i = 0; i < S; ++i) {
            const float* qi = q + (b * S + i) * H + h * Dh;
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) {
                score[static_cast<size_t>(j)] =
                    -std::numeric_limits<float>::infinity();
                continue;
              }
              const float* kj = k + (b * S + j) * H + h * Dh;
              double dot = 0.0;
              for (int64_t d = 0; d < Dh; ++d) {
                dot += static_cast<double>(qi[d]) * static_cast<double>(kj[d]);
              }
              const float s = static_cast<float>(dot) * scale;
              score[static_cast<size_t>(j)] = s;
              if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) continue;
              const double e =
                  std::exp(static_cast<double>(score[static_cast<size_t>(j)]) -
                           static_cast<double>(mx));
              score[static_cast<size_t>(j)] = static_cast<float>(e);
              sum += e;
            }
            const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
            float* oi = out + (b * S + i) * H + h * Dh;
            for (int64_t d = 0; d < Dh; ++d) oi[d] = 0.0f;
            const size_t prob_base =
                static_cast<size_t>((b * heads + h) * S + i) * S;
            for (int64_t j = 0; j < S; ++j) {
              if (!mb[j]) {
                if (store_probs) probs[prob_base + static_cast<size_t>(j)] = 0.0f;
                continue;
              }
              const double p =
                  static_cast<double>(score[static_cast<size_t>(j)]) * inv;
              if (store_probs) probs[prob_base + static_cast<size_t>(j)] =
                  static_cast<float>(p);
              const float* vj = v + (b * S + j) * H + h * Dh;
              for (int64_t d = 0; d < Dh; ++d) {
                oi[d] += static_cast<float>(p * static_cast<double>(vj[d]));
              }
            }
          }
        }
      });
}

void layernorm_fwd(const float* x, int64_t rows, int64_t dim,
                   const xlmr::detail::NormW& norm, double eps, float* y) {
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(rows), [&](uint64_t begin, uint64_t end) {
        for (uint64_t r = begin; r < end; ++r) {
          const float* xr = x + r * static_cast<uint64_t>(dim);
          float* yr = y + r * static_cast<uint64_t>(dim);
          double sum = 0.0;
          for (int64_t i = 0; i < dim; ++i) sum += static_cast<double>(xr[i]);
          const double mean = sum / static_cast<double>(dim);
          double var = 0.0;
          for (int64_t i = 0; i < dim; ++i) {
            const double d = static_cast<double>(xr[i]) - mean;
            var += d * d;
          }
          const double inv = 1.0 / std::sqrt(var / static_cast<double>(dim) + eps);
          for (int64_t i = 0; i < dim; ++i) {
            const double v = (static_cast<double>(xr[i]) - mean) * inv;
            yr[i] = static_cast<float>(
                v * static_cast<double>(norm.g[static_cast<size_t>(i)]) +
                static_cast<double>(norm.b[static_cast<size_t>(i)]));
          }
        }
      });
}

void layernorm_bwd(const float* dy, const float* x, int64_t rows, int64_t dim,
                   const xlmr::detail::NormW& norm, double eps, float* dx) {
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(rows), [&](uint64_t begin, uint64_t end) {
        for (uint64_t r = begin; r < end; ++r) {
          const float* xr = x + r * static_cast<uint64_t>(dim);
          const float* dyr = dy + r * static_cast<uint64_t>(dim);
          float* dxr = dx + r * static_cast<uint64_t>(dim);
          double mean = 0.0;
          for (int64_t i = 0; i < dim; ++i) mean += static_cast<double>(xr[i]);
          mean /= static_cast<double>(dim);
          double var = 0.0;
          for (int64_t i = 0; i < dim; ++i) {
            const double d = static_cast<double>(xr[i]) - mean;
            var += d * d;
          }
          const double inv = 1.0 / std::sqrt(var / static_cast<double>(dim) + eps);
          double sum_a = 0.0;
          double sum_ax = 0.0;
          for (int64_t i = 0; i < dim; ++i) {
            const double xhat = (static_cast<double>(xr[i]) - mean) * inv;
            const double a =
                static_cast<double>(dyr[i]) *
                static_cast<double>(norm.g[static_cast<size_t>(i)]);
            sum_a += a;
            sum_ax += a * xhat;
          }
          const double inv_dim = 1.0 / static_cast<double>(dim);
          for (int64_t i = 0; i < dim; ++i) {
            const double xhat = (static_cast<double>(xr[i]) - mean) * inv;
            const double a =
                static_cast<double>(dyr[i]) *
                static_cast<double>(norm.g[static_cast<size_t>(i)]);
            dxr[i] = static_cast<float>(
                inv * (a - sum_a * inv_dim - xhat * sum_ax * inv_dim));
          }
        }
      });
}

void frozen_linear_bwd(const float* dy, int64_t M, int64_t N, int64_t K,
                       const float* W /* [N,K] */, float* dx /* [M,K] */) {
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M), [&](uint64_t begin, uint64_t end) {
        for (uint64_t m = begin; m < end; ++m) {
          const float* dyr = dy + m * static_cast<uint64_t>(N);
          float* dxr = dx + m * static_cast<uint64_t>(K);
          for (int64_t k = 0; k < K; ++k) {
            double sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
              sum += static_cast<double>(dyr[n]) *
                     static_cast<double>(W[n * K + k]);
            }
            dxr[k] = static_cast<float>(sum);
          }
        }
      });
}

void lora_linear_bwd(const float* dy, const float* x, const float* t_forward,
                     const float* base_w, const float* A, const float* B,
                     int64_t M, int64_t K, int64_t N, int64_t r, double scale,
                     float* dx, std::vector<float>& grads, int64_t a_offset,
                     int64_t b_offset) {
  // Base path: dx = dy * W.
  frozen_linear_bwd(dy, M, N, K, base_w, dx);
  if (!A || !B) return;
  // dt = scale * dy * B  ([M,r])
  Matrix dt(static_cast<size_t>(M * r));
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M), [&](uint64_t begin, uint64_t end) {
        for (uint64_t m = begin; m < end; ++m) {
          const float* dyr = dy + m * static_cast<uint64_t>(N);
          float* dtr = dt.data() + m * static_cast<uint64_t>(r);
          for (int64_t j = 0; j < r; ++j) {
            double sum = 0.0;
            for (int64_t n = 0; n < N; ++n) {
              sum += static_cast<double>(dyr[n]) *
                     static_cast<double>(B[n * r + j]);
            }
            dtr[j] = static_cast<float>(scale * sum);
          }
        }
      });
  // dx += dt * A
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M), [&](uint64_t begin, uint64_t end) {
        for (uint64_t m = begin; m < end; ++m) {
          const float* dtr = dt.data() + m * static_cast<uint64_t>(r);
          float* dxr = dx + m * static_cast<uint64_t>(K);
          for (int64_t k = 0; k < K; ++k) {
            double sum = 0.0;
            for (int64_t j = 0; j < r; ++j) {
              sum += static_cast<double>(dtr[j]) *
                     static_cast<double>(A[j * K + k]);
            }
            dxr[k] = static_cast<float>(static_cast<double>(dxr[k]) + sum);
          }
        }
      });
  // dB[N,r] += scale * dy^T * t
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(N * r), [&](uint64_t begin, uint64_t end) {
        for (uint64_t idx = begin; idx < end; ++idx) {
          const int64_t n = static_cast<int64_t>(idx) / r;
          const int64_t j = static_cast<int64_t>(idx) % r;
          double sum = 0.0;
          for (int64_t m = 0; m < M; ++m) {
            sum += static_cast<double>(dy[m * N + n]) *
                   static_cast<double>(
                       t_forward[m * r + j]);
          }
          grads[static_cast<size_t>(b_offset + n * r + j)] +=
              static_cast<float>(scale * sum);
        }
      });
  // dA[r,K] += dt^T * x (dt already carries scale)
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(r * K), [&](uint64_t begin, uint64_t end) {
        for (uint64_t idx = begin; idx < end; ++idx) {
          const int64_t j = static_cast<int64_t>(idx) / K;
          const int64_t k = static_cast<int64_t>(idx) % K;
          double sum = 0.0;
          for (int64_t m = 0; m < M; ++m) {
            sum += static_cast<double>(dt[m * r + j]) *
                   static_cast<double>(x[m * K + k]);
          }
          grads[static_cast<size_t>(a_offset + j * K + k)] +=
              static_cast<float>(sum);
        }
      });
}

void attention_bwd(const float* d_attn, const float* q, const float* k,
                   const float* v, const float* probs, int64_t B, int64_t S,
                   int64_t heads, int64_t Dh, float* dq, float* dk,
                   float* dv) {
  const int64_t H = heads * Dh;
  const int64_t M = B * S;
  std::fill(dq, dq + static_cast<size_t>(M * H), 0.0f);
  std::fill(dk, dk + static_cast<size_t>(M * H), 0.0f);
  std::fill(dv, dv + static_cast<size_t>(M * H), 0.0f);
  const double scale = 1.0 / std::sqrt(static_cast<double>(Dh));
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(B * heads),
      [&](uint64_t begin, uint64_t end) {
        std::vector<double> dp_row(static_cast<size_t>(S));
        std::vector<double> dq_acc(static_cast<size_t>(Dh));
        std::vector<double> dk_acc(static_cast<size_t>(S * Dh));
        std::vector<double> dv_acc(static_cast<size_t>(S * Dh));
        for (uint64_t bh = begin; bh < end; ++bh) {
          const int64_t b = static_cast<int64_t>(bh) / heads;
          const int64_t h = static_cast<int64_t>(bh) % heads;
          std::fill(dk_acc.begin(), dk_acc.end(), 0.0);
          std::fill(dv_acc.begin(), dv_acc.end(), 0.0);
          for (int64_t i = 0; i < S; ++i) {
            const float* doi = d_attn + (b * S + i) * H + h * Dh;
            const float* qi = q + (b * S + i) * H + h * Dh;
            const size_t base =
                static_cast<size_t>((b * heads + h) * S + i) * S;
            double sum_pdp = 0.0;
            for (int64_t j = 0; j < S; ++j) {
              const double p = static_cast<double>(
                  probs[base + static_cast<size_t>(j)]);
              if (p == 0.0) {
                dp_row[static_cast<size_t>(j)] = 0.0;
                continue;
              }
              const float* vj = v + (b * S + j) * H + h * Dh;
              double dot = 0.0;
              for (int64_t d = 0; d < Dh; ++d) {
                dot += static_cast<double>(doi[d]) *
                       static_cast<double>(vj[d]);
              }
              dp_row[static_cast<size_t>(j)] = dot;
              sum_pdp += p * dot;
              for (int64_t d = 0; d < Dh; ++d) {
                dv_acc[static_cast<size_t>(j * Dh + d)] +=
                    p * static_cast<double>(doi[d]);
              }
            }
            std::fill(dq_acc.begin(), dq_acc.end(), 0.0);
            for (int64_t j = 0; j < S; ++j) {
              const double p = static_cast<double>(
                  probs[base + static_cast<size_t>(j)]);
              if (p == 0.0) continue;
              const double ds = p * (dp_row[static_cast<size_t>(j)] - sum_pdp);
              const float* kj = k + (b * S + j) * H + h * Dh;
              for (int64_t d = 0; d < Dh; ++d) {
                dq_acc[static_cast<size_t>(d)] +=
                    scale * ds * static_cast<double>(kj[d]);
                dk_acc[static_cast<size_t>(j * Dh + d)] +=
                    scale * ds * static_cast<double>(qi[d]);
              }
            }
            float* dqi = dq + (b * S + i) * H + h * Dh;
            for (int64_t d = 0; d < Dh; ++d) {
              dqi[d] = static_cast<float>(dq_acc[static_cast<size_t>(d)]);
            }
          }
          for (int64_t j = 0; j < S; ++j) {
            float* dkj = dk + (b * S + j) * H + h * Dh;
            float* dvj = dv + (b * S + j) * H + h * Dh;
            for (int64_t d = 0; d < Dh; ++d) {
              dkj[d] = static_cast<float>(
                  dk_acc[static_cast<size_t>(j * Dh + d)]);
              dvj[d] = static_cast<float>(
                  dv_acc[static_cast<size_t>(j * Dh + d)]);
            }
          }
        }
      });
}

void layer_forward_cpu(const xlmr::detail::HostWeights& w,
                       const ParamLayout& layout,
                       const std::vector<float>& params, int64_t layer,
                       const float* x_in, const uint8_t* mask, int64_t B,
                       int64_t S, LayerActs* save, Matrix* out_vec) {
  const xlmr::Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = B * S;
  const int64_t heads = c.num_attention_heads;
  const int64_t Dh = c.head_dim();
  const int64_t r = layout.rank;
  const double scale = layout.scale;
  const xlmr::detail::LayerW& lw = w.layers[static_cast<size_t>(layer)];
  LayerActs local;
  LayerActs& a = save ? *save : local;
  a.B = B;
  a.S = S;
  a.M = M;
  a.H = H;
  a.I = I;
  a.r = r;
  a.heads = heads;
  a.Dh = Dh;

  const LoRASlot& sq = layout.lora(layer, 0);
  const LoRASlot& sk = layout.lora(layer, 1);
  const LoRASlot& sv = layout.lora(layer, 2);
  const LoRASlot& so = layout.lora(layer, 3);
  const float* Aq = params.data() + sq.a_offset;
  const float* Bq = params.data() + sq.b_offset;
  const float* Ak = params.data() + sk.a_offset;
  const float* Bk = params.data() + sk.b_offset;
  const float* Av = params.data() + sv.a_offset;
  const float* Bv = params.data() + sv.b_offset;
  const float* Ao = params.data() + so.a_offset;
  const float* Bo = params.data() + so.b_offset;

  a.q.resize(static_cast<size_t>(M * H));
  a.k.resize(static_cast<size_t>(M * H));
  a.v.resize(static_cast<size_t>(M * H));
  a.tq.resize(static_cast<size_t>(M * r));
  a.tk.resize(static_cast<size_t>(M * r));
  a.tv.resize(static_cast<size_t>(M * r));
  a.to.resize(static_cast<size_t>(M * r));
  linear_fwd_lora(x_in, M, H, H, lw.q.w.data(), lw.q.b.data(), Aq, Bq, r,
                  scale, a.q.data(), a.tq.data());
  linear_fwd_lora(x_in, M, H, H, lw.k.w.data(), lw.k.b.data(), Ak, Bk, r,
                  scale, a.k.data(), a.tk.data());
  linear_fwd_lora(x_in, M, H, H, lw.v.w.data(), lw.v.b.data(), Av, Bv, r,
                  scale, a.v.data(), a.tv.data());
  a.attn.resize(static_cast<size_t>(M * H));
  const bool store_probs = save != nullptr;
  if (store_probs) a.probs.resize(static_cast<size_t>(B * heads * S * S));
  attention_fwd(a.q.data(), a.k.data(), a.v.data(), mask, B, S, heads, Dh,
                a.attn.data(), store_probs ? a.probs.data() : nullptr,
                store_probs);

  Matrix o(static_cast<size_t>(M * H));
  linear_fwd_lora(a.attn.data(), M, H, H, lw.o.w.data(), lw.o.b.data(), Ao, Bo,
                  r, scale, o.data(), a.to.data());
  a.x1.resize(static_cast<size_t>(M * H));
  for (size_t i = 0; i < a.x1.size(); ++i) a.x1[i] = x_in[i] + o[i];
  a.ln1.resize(static_cast<size_t>(M * H));
  layernorm_fwd(a.x1.data(), M, H, lw.attn_ln, c.layer_norm_eps, a.ln1.data());
  a.ffn_pre.resize(static_cast<size_t>(M * I));
  linear_fwd_frozen(a.ln1.data(), M, H, lw.fc1, a.ffn_pre.data());
  Matrix ffn_act(static_cast<size_t>(M * I));
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M * I), [&](uint64_t begin, uint64_t end) {
        for (uint64_t i = begin; i < end; ++i) {
          ffn_act[i] = gelu_value(a.ffn_pre[i]);
        }
      });
  Matrix ffn2(static_cast<size_t>(M * H));
  linear_fwd_frozen(ffn_act.data(), M, I, lw.fc2, ffn2.data());
  a.x2.resize(static_cast<size_t>(M * H));
  for (size_t i = 0; i < a.x2.size(); ++i) a.x2[i] = a.ln1[i] + ffn2[i];
  a.out.resize(static_cast<size_t>(M * H));
  layernorm_fwd(a.x2.data(), M, H, lw.out_ln, c.layer_norm_eps, a.out.data());
  *out_vec = a.out;
}

void layer_backward_cpu(const xlmr::detail::HostWeights& w,
                        const ParamLayout& layout,
                        const std::vector<float>& params, int64_t layer,
                        const float* x_in, const LayerActs& a,
                        const std::vector<float>& dout, Matrix* dx_in_out,
                        std::vector<float>& grads) {
  const xlmr::Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  const int64_t I = c.intermediate_size;
  const int64_t M = a.M;
  const int64_t B = a.B;
  const int64_t S = a.S;
  const int64_t r = a.r;
  const double scale = layout.scale;
  const xlmr::detail::LayerW& lw = w.layers[static_cast<size_t>(layer)];

  Matrix dx2(static_cast<size_t>(M * H));
  layernorm_bwd(dout.data(), a.x2.data(), M, H, lw.out_ln, c.layer_norm_eps,
                dx2.data());
  Matrix d_ffn_act(static_cast<size_t>(M * I));
  frozen_linear_bwd(dx2.data(), M, H, I, lw.fc2.w.data(), d_ffn_act.data());
  Matrix d_ffn_pre(static_cast<size_t>(M * I));
  ThreadPool::instance().parallel_for(
      0, static_cast<uint64_t>(M * I), [&](uint64_t begin, uint64_t end) {
        for (uint64_t i = begin; i < end; ++i) {
          d_ffn_pre[i] = d_ffn_act[i] * gelu_deriv(a.ffn_pre[i]);
        }
      });
  Matrix d_ln1(static_cast<size_t>(M * H));
  frozen_linear_bwd(d_ffn_pre.data(), M, I, H, lw.fc1.w.data(), d_ln1.data());
  for (size_t i = 0; i < d_ln1.size(); ++i) d_ln1[i] += dx2[i];
  Matrix dx1(static_cast<size_t>(M * H));
  layernorm_bwd(d_ln1.data(), a.x1.data(), M, H, lw.attn_ln, c.layer_norm_eps,
                dx1.data());

  const LoRASlot& so = layout.lora(layer, 3);
  Matrix d_attn(static_cast<size_t>(M * H));
  lora_linear_bwd(dx1.data(), a.attn.data(), a.to.data(), lw.o.w.data(),
                  params.data() + so.a_offset,
                  params.data() + so.b_offset, M, H, H, r, scale,
                  d_attn.data(), grads, so.a_offset, so.b_offset);

  Matrix dq(static_cast<size_t>(M * H));
  Matrix dk(static_cast<size_t>(M * H));
  Matrix dv(static_cast<size_t>(M * H));
  attention_bwd(d_attn.data(), a.q.data(), a.k.data(), a.v.data(), a.probs.data(),
                B, S, a.heads, a.Dh, dq.data(), dk.data(), dv.data());

  Matrix dx_q(static_cast<size_t>(M * H));
  Matrix dx_k(static_cast<size_t>(M * H));
  Matrix dx_v(static_cast<size_t>(M * H));
  const LoRASlot& sq = layout.lora(layer, 0);
  const LoRASlot& sk = layout.lora(layer, 1);
  const LoRASlot& sv = layout.lora(layer, 2);
  lora_linear_bwd(dq.data(), x_in, a.tq.data(), lw.q.w.data(),
                  params.data() + sq.a_offset, params.data() + sq.b_offset, M,
                  H, H, r, scale, dx_q.data(), grads, sq.a_offset, sq.b_offset);
  lora_linear_bwd(dk.data(), x_in, a.tk.data(), lw.k.w.data(),
                  params.data() + sk.a_offset, params.data() + sk.b_offset, M,
                  H, H, r, scale, dx_k.data(), grads, sk.a_offset, sk.b_offset);
  lora_linear_bwd(dv.data(), x_in, a.tv.data(), lw.v.w.data(),
                  params.data() + sv.a_offset, params.data() + sv.b_offset, M,
                  H, H, r, scale, dx_v.data(), grads, sv.a_offset, sv.b_offset);
  dx_in_out->resize(static_cast<size_t>(M * H));
  for (size_t i = 0; i < dx_in_out->size(); ++i) {
    (*dx_in_out)[i] = dx1[i] + dx_q[i] + dx_k[i] + dx_v[i];
  }
}

bool cpu_forward_pooled(const xlmr::detail::HostWeights& w,
                        const ParamLayout& layout,
                        const std::vector<float>& params, const int32_t* ids,
                        const uint8_t* mask, int64_t B, int64_t S,
                        std::vector<std::vector<float>>* ckpts,
                        std::vector<float>* pooled) {
  const xlmr::Config& c = w.cfg;
  const int64_t H = c.hidden_size;
  const int64_t M = B * S;
  Matrix x(static_cast<size_t>(M * H));
  for (int64_t b = 0; b < B; ++b) {
    int64_t running = 0;
    for (int64_t s = 0; s < S; ++s) {
      const int64_t idx = b * S + s;
      int64_t pos = c.pad_token_id;
      if (mask[idx]) {
        pos = running + 2;
        ++running;
      }
      if (pos < 0 || pos >= c.max_position_embeddings) return false;
      const int32_t id = ids[idx];
      if (id < 0 || id >= c.vocab_size) return false;
      const float* we = w.word_emb.data() + static_cast<size_t>(id) * H;
      const float* pe = w.pos_emb.data() + static_cast<size_t>(pos) * H;
      const float* te = w.type_emb.data();
      float* xr = x.data() + idx * H;
      for (int64_t d = 0; d < H; ++d) xr[d] = we[d] + pe[d] + te[d];
    }
  }
  Matrix tmp(static_cast<size_t>(M * H));
  layernorm_fwd(x.data(), M, H, w.emb_ln, c.layer_norm_eps, tmp.data());
  x.swap(tmp);
  if (ckpts) ckpts->assign(static_cast<size_t>(c.num_hidden_layers), {});
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    if (ckpts) (*ckpts)[static_cast<size_t>(l)] = x;
    Matrix out;
    layer_forward_cpu(w, layout, params, l, x.data(), mask, B, S, nullptr,
                      &out);
    x.swap(out);
  }
  pooled->resize(static_cast<size_t>(B * H));
  for (int64_t b = 0; b < B; ++b) {
    const float* cls = x.data() + (b * S) * H;
    std::memcpy(pooled->data() + b * H, cls,
                static_cast<size_t>(H) * sizeof(float));
  }
  return true;
}

}  // namespace

CpuTrainResult train_cpu(const xlmr::detail::HostWeights& host,
                         const ParamLayout& layout,
                         const LabelsSpec& spec,
                         const std::vector<TokenizedSample>& data,
                         int64_t epochs, int64_t batch_size, int64_t grad_accum,
                         double lr, double weight_decay, double grad_clip,
                         uint64_t seed,
                         const std::function<void(const std::string&)>& log) {
  (void)spec;
  CpuTrainResult result;
  result.params = init_params(layout, seed);
  AdamState adam = make_adam(layout);
  std::vector<float> grads(static_cast<size_t>(layout.total), 0.0f);
  result.first_batch_head_grad_max.assign(layout.heads.size(), 0.0);
  result.head_update_steps.assign(layout.heads.size(), 0);
  const int64_t n = static_cast<int64_t>(data.size());
  if (n == 0) return result;
  const int32_t pad_id = static_cast<int32_t>(host.cfg.pad_token_id);
  int64_t accum_count = 0;
  int64_t microbatch_index = 0;
  bool captured_first = false;
  double step_loss_sum = 0.0;
  bool have_first = false;
  for (int64_t epoch = 0; epoch < epochs; ++epoch) {
    const std::vector<int> order = make_order(n, seed, epoch);
    for (int64_t start = 0; start < n; start += batch_size) {
      const int64_t count = std::min(batch_size, n - start);
      const PaddedBatch b =
          build_batch(data, order, start, count, pad_id);
      if (b.B <= 0 || b.S <= 0) continue;
      std::vector<std::vector<float>> ckpts;
      std::vector<float> pooled;
      if (!cpu_forward_pooled(host, layout, result.params, b.ids.data(),
                              b.mask.data(), b.B, b.S, &ckpts, &pooled)) {
        continue;
      }
      std::vector<float> dpooled;
      const double loss = head_loss_backward(
          layout, result.params, grads, pooled, b.labels, b.B, &dpooled);
      const int64_t M = b.B * b.S;
      std::vector<float> dout(static_cast<size_t>(M * layout.hidden), 0.0f);
      for (int64_t bi = 0; bi < b.B; ++bi) {
        std::memcpy(dout.data() + (bi * b.S) * layout.hidden,
                    dpooled.data() + bi * layout.hidden,
                    static_cast<size_t>(layout.hidden) * sizeof(float));
      }
      for (int64_t l = layout.layers - 1; l >= 0; --l) {
        LayerActs acts;
        Matrix out_check;
        layer_forward_cpu(host, layout, result.params, l,
                          ckpts[static_cast<size_t>(l)].data(), b.mask.data(),
                          b.B, b.S, &acts, &out_check);
        Matrix dx_in;
        layer_backward_cpu(host, layout, result.params, l,
                           ckpts[static_cast<size_t>(l)].data(), acts, dout,
                           &dx_in, grads);
        dout.swap(dx_in);
      }
      step_loss_sum += loss;
      ++result.micro_steps;
      ++microbatch_index;
      ++accum_count;
      if (!captured_first) {
        captured_first = true;
        for (size_t h = 0; h < layout.heads.size(); ++h) {
          const HeadSlot& hs = layout.heads[h];
          double mx = 0.0;
          for (int64_t i = 0; i < hs.num_labels * hs.hidden; ++i) {
            mx = std::max(mx, std::fabs(static_cast<double>(
                                   grads[static_cast<size_t>(hs.w_offset + i)])));
          }
          for (int64_t i = 0; i < hs.num_labels; ++i) {
            mx = std::max(mx, std::fabs(static_cast<double>(
                                   grads[static_cast<size_t>(hs.b_offset + i)])));
          }
          result.first_batch_head_grad_max[h] = mx;
        }
      }
      if (accum_count >= grad_accum ||
          start + batch_size >= n) {
        const double inv = 1.0 / static_cast<double>(accum_count);
        for (float& g : grads) g = static_cast<float>(static_cast<double>(g) * inv);
        const OptimizerStepInfo info = adamw_step(
            layout, result.params, grads, adam, lr, weight_decay, grad_clip);
        std::fill(grads.begin(), grads.end(), 0.0f);
        for (size_t h = 0; h < layout.heads.size(); ++h) {
          result.head_update_steps[h] += info.head_updates[h];
        }
        const double step_loss = step_loss_sum / static_cast<double>(accum_count);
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
  (void)microbatch_index;
  return result;
}

Logits eval_cpu_logits(const xlmr::detail::HostWeights& host,
                       const ParamLayout& layout,
                       const std::vector<float>& params,
                       const std::vector<Sample>& samples,
                       const vocab::XlmrTokenizer& tok, int64_t max_tokens,
                       int64_t batch_size,
                       std::vector<std::vector<float>>* pooled_out) {
  Logits logits;
  if (samples.empty()) return logits;
  const std::vector<TokenizedSample> data = tokenize_samples(samples, tok, max_tokens);
  std::vector<int> order(static_cast<size_t>(samples.size()));
  for (size_t i = 0; i < samples.size(); ++i) order[i] = static_cast<int>(i);
  std::vector<float> all_pooled(static_cast<size_t>(samples.size() * layout.hidden));
  const int32_t pad_id = static_cast<int32_t>(host.cfg.pad_token_id);
  for (int64_t start = 0; start < static_cast<int64_t>(samples.size());
       start += batch_size) {
    const int64_t count =
        std::min(batch_size, static_cast<int64_t>(samples.size()) - start);
    const PaddedBatch b = build_batch(data, order, start, count, pad_id);
    if (b.B <= 0 || b.S <= 0) return {};
    std::vector<float> pooled;
    if (!cpu_forward_pooled(host, layout, params, b.ids.data(), b.mask.data(),
                            b.B, b.S, nullptr, &pooled)) {
      return {};
    }
    for (int64_t i = 0; i < count; ++i) {
      const int oi = b.order_indices[static_cast<size_t>(i)];
      std::memcpy(all_pooled.data() + static_cast<size_t>(oi) * layout.hidden,
                  pooled.data() + static_cast<size_t>(i) * layout.hidden,
                  static_cast<size_t>(layout.hidden) * sizeof(float));
    }
  }
  head_logits(layout, params, all_pooled, static_cast<int64_t>(samples.size()),
              &logits);
  if (pooled_out) {
    pooled_out->assign(samples.size(), {});
    for (size_t i = 0; i < samples.size(); ++i) {
      (*pooled_out)[i].assign(
          all_pooled.begin() + static_cast<std::ptrdiff_t>(i * layout.hidden),
          all_pooled.begin() +
              static_cast<std::ptrdiff_t>((i + 1) * layout.hidden));
    }
  }
  return logits;
}

std::expected<TrainReport, std::string> run_classify_train(
    const TrainConfig& config) {
  if (config.model_dir.empty()) return std::unexpected("classify train: missing --model");
  if (config.train_data.empty()) {
    return std::unexpected("classify train: missing --train-data");
  }
  if (config.out_dir.empty()) return std::unexpected("classify train: missing --out");
  const int64_t rank = config.lora_rank;
  const double alpha = config.lora_alpha;
  const int64_t epochs = config.epochs;
  const int64_t batch_size = config.batch_size;
  const int64_t grad_accum = config.grad_accum;
  const double lr = config.lr;
  const double weight_decay = config.weight_decay;
  const double grad_clip = config.grad_clip;
  if (rank <= 0) return std::unexpected("classify train: --lora-rank must be > 0");
  if (!(alpha > 0.0)) return std::unexpected("classify train: --lora-alpha must be > 0");
  if (epochs <= 0) return std::unexpected("classify train: --epochs must be > 0");
  if (batch_size <= 0) return std::unexpected("classify train: --batch must be > 0");
  if (grad_accum <= 0) return std::unexpected("classify train: --grad-accum must be > 0");
  if (!(lr > 0.0)) return std::unexpected("classify train: --lr must be > 0");
  if (weight_decay < 0.0) return std::unexpected("classify train: bad weight decay");
  if (grad_clip < 0.0) return std::unexpected("classify train: bad gradient clip");

  auto spec_res = config.labels_path.empty()
                      ? load_labels(config.model_dir / "labels.scm")
                      : load_labels(config.labels_path);
  if (!spec_res) return std::unexpected(spec_res.error());
  const LabelsSpec& spec = *spec_res;
  auto cfg_res = xlmr::load_config(config.model_dir);
  if (!cfg_res) return std::unexpected(cfg_res.error());
  const xlmr::Config& cfg = *cfg_res;
  const int64_t max_tokens =
      config.max_tokens > 0 ? config.max_tokens : spec.max_tokens;
  if (max_tokens <= 0 || max_tokens + 2 > cfg.max_position_embeddings) {
    return std::unexpected("classify train: max-tokens exceeds model positions");
  }
  auto tok_res = vocab::XlmrTokenizer::load(config.model_dir);
  if (!tok_res) return std::unexpected(tok_res.error());
  const vocab::XlmrTokenizer& tok = **tok_res;
  auto train_samples_res = read_labeled_jsonl(config.train_data, spec);
  if (!train_samples_res) return std::unexpected(train_samples_res.error());
  if (train_samples_res->empty()) {
    return std::unexpected("classify train: training data is empty");
  }
  const auto calib_path = config.calib_data.empty()
                              ? config.train_data
                              : config.calib_data;
  auto calib_samples_res = read_labeled_jsonl(calib_path, spec);
  if (!calib_samples_res) return std::unexpected(calib_samples_res.error());
  if (calib_samples_res->empty()) {
    return std::unexpected("classify train: calibration data is empty");
  }
  const std::vector<TokenizedSample> train_tok =
      tokenize_samples(*train_samples_res, tok, max_tokens);
  const std::vector<TokenizedSample> calib_tok =
      tokenize_samples(*calib_samples_res, tok, max_tokens);
  for (const TokenizedSample& s : train_tok) {
    if (s.ids.empty()) return std::unexpected("classify train: empty tokenization");
  }
  for (const TokenizedSample& s : calib_tok) {
    if (s.ids.empty()) return std::unexpected("classify train: empty calibration tokenization");
  }

  const ParamLayout layout = make_layout(cfg, spec, rank, alpha);
  auto host_res = xlmr::detail::load_host_weights(config.model_dir);
  if (!host_res) return std::unexpected(host_res.error());
  xlmr::detail::HostWeights& host_merge = *host_res;
  std::vector<float> final_params;
  double first_loss = 0.0;
  double final_loss = 0.0;
  int64_t steps = 0;
  int64_t micro_steps = 0;
  double seconds = 0.0;
  int64_t peak_device_bytes = 0;
  bool used_cuda = false;
  std::vector<double> step_losses;
  std::vector<double> first_batch_head_grad_max;
  std::vector<int64_t> head_update_steps;
  Logits premerge_logits;
  std::vector<std::vector<float>> premerge_pooled;

  if (config.use_cuda) {
#if defined(SONICBOOM_USE_CUDA)
    auto r = train_cuda_and_eval(
        host_merge, layout, spec, train_tok, *calib_samples_res, calib_tok,
        epochs, batch_size, grad_accum, lr, weight_decay, grad_clip,
        config.seed, config.log);
    if (!r) return std::unexpected(r.error());
    final_params = std::move(r->params);
    first_loss = r->first_loss;
    final_loss = r->final_loss;
    steps = r->steps;
    micro_steps = r->micro_steps;
    seconds = r->seconds;
    peak_device_bytes = r->peak_device_bytes;
    used_cuda = r->cuda;
    step_losses = std::move(r->step_losses);
    first_batch_head_grad_max = std::move(r->first_batch_head_grad_max);
    head_update_steps = std::move(r->head_update_steps);
    premerge_logits = std::move(r->premerge_logits);
    premerge_pooled = std::move(r->premerge_pooled);
#else
    return std::unexpected(
        "classify train: CUDA requested but the library was built without CUDA");
#endif
  } else {
    const auto t0 = std::chrono::steady_clock::now();
    CpuTrainResult tr =
        train_cpu(host_merge, layout, spec, train_tok, epochs, batch_size,
                  grad_accum, lr, weight_decay, grad_clip, config.seed,
                  config.log);
    premerge_logits = eval_cpu_logits(host_merge, layout, tr.params,
                                      *calib_samples_res, tok, max_tokens,
                                      batch_size, &premerge_pooled);
    const auto t1 = std::chrono::steady_clock::now();
    seconds = std::chrono::duration<double>(t1 - t0).count();
    final_params = std::move(tr.params);
    first_loss = tr.first_loss;
    final_loss = tr.final_loss;
    steps = tr.steps;
    micro_steps = tr.micro_steps;
    step_losses = std::move(tr.step_losses);
    first_batch_head_grad_max = std::move(tr.first_batch_head_grad_max);
    head_update_steps = std::move(tr.head_update_steps);
    peak_device_bytes = 0;
    used_cuda = false;
  }

  TrainReport report;
  report.steps = steps;
  report.micro_steps = micro_steps;
  report.first_loss = first_loss;
  report.final_loss = final_loss;
  report.seconds = seconds;
  report.peak_device_bytes = peak_device_bytes;
  report.cuda = used_cuda;
  report.step_losses = step_losses;
  report.first_batch_head_grad_max = first_batch_head_grad_max;
  report.head_update_steps = head_update_steps;
  report.premerge_logits = premerge_logits;
  report.premerge_pooled = premerge_pooled;
  LabelsSpec out_spec = spec;
  report.before.resize(spec.heads.size());
  report.after.resize(spec.heads.size());
  report.temperatures.resize(spec.heads.size(), 1.0);
  for (size_t h = 0; h < spec.heads.size(); ++h) {
    const double T = fit_temperature(premerge_logits, *calib_samples_res, spec,
                                     static_cast<int>(h));
    report.temperatures[h] = T;
    const HeadMetrics mb = head_metrics(premerge_logits, *calib_samples_res,
                                        spec, static_cast<int>(h), 1.0);
    const HeadMetrics ma = head_metrics(premerge_logits, *calib_samples_res,
                                        spec, static_cast<int>(h), T);
    report.before[h] = {spec.heads[h].name, mb.nll, mb.accuracy, mb.macro_f1,
                        mb.ece};
    report.after[h] = {spec.heads[h].name, ma.nll, ma.accuracy, ma.macro_f1,
                       ma.ece};
    out_spec.heads[h].temperature = T;
    std::ostringstream line;
    line << std::fixed << std::setprecision(6)
         << "calibration head=" << spec.heads[h].name << " temperature=" << T
         << " nll_before=" << mb.nll << " nll_after=" << ma.nll
         << " accuracy_before=" << mb.accuracy
         << " accuracy_after=" << ma.accuracy
         << " macro_f1_before=" << mb.macro_f1
         << " macro_f1_after=" << ma.macro_f1
         << " ece_before=" << mb.ece << " ece_after=" << ma.ece;
    report.report_lines.push_back(line.str());
    if (config.log) config.log(line.str());
  }
  merge_lora_host(host_merge, layout, final_params);
  std::string werr;
  if (!write_merged_directory(host_merge, layout, final_params, out_spec,
                              config.model_dir, config.out_dir, &werr)) {
    return std::unexpected(werr);
  }
  return report;
}

}  // namespace sonicboom::classify::detail

namespace sonicboom::classify {

std::expected<TrainReport, std::string> run_classify_train(
    const TrainConfig& config) {
  return detail::run_classify_train(config);
}

}  // namespace sonicboom::classify
