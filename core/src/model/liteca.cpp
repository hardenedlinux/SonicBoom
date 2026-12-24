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

#include <sonicboom/model/liteca.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace sonicboom::moss {

bool liteca_solve_ridge(int64_t k, const double* gram, const double* rhs,
                        double ridge, double* alpha) {
  if (k <= 0 || gram == nullptr || rhs == nullptr || alpha == nullptr)
    return false;
  if (!std::isfinite(ridge)) return false;
  const int64_t kk = k * k;
  for (int64_t i = 0; i < kk; ++i)
    if (!std::isfinite(gram[i])) return false;
  for (int64_t i = 0; i < k; ++i)
    if (!std::isfinite(rhs[i])) return false;

  // Copy into a small working matrix; k is a handful of entries.
  std::vector<double> a(static_cast<size_t>(kk));
  std::vector<double> b(static_cast<size_t>(k));
  for (int64_t i = 0; i < kk; ++i) a[static_cast<size_t>(i)] = gram[i];
  for (int64_t i = 0; i < k; ++i) b[static_cast<size_t>(i)] = rhs[i];
  for (int64_t i = 0; i < k; ++i)
    a[static_cast<size_t>(i * k + i)] += ridge;

  // Deterministic Gaussian elimination with partial pivoting. On ties the
  // earlier row wins (strict comparison), so the result is reproducible.
  for (int64_t col = 0; col < k; ++col) {
    int64_t pivot = col;
    double best = std::fabs(a[static_cast<size_t>(col * k + col)]);
    for (int64_t r = col + 1; r < k; ++r) {
      const double v = std::fabs(a[static_cast<size_t>(r * k + col)]);
      if (v > best) {
        best = v;
        pivot = r;
      }
    }
    if (!(best > 1e-18)) return false;
    if (pivot != col) {
      for (int64_t c = col; c < k; ++c)
        std::swap(a[static_cast<size_t>(col * k + c)],
                  a[static_cast<size_t>(pivot * k + c)]);
      std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(pivot)]);
    }
    const double diag = a[static_cast<size_t>(col * k + col)];
    for (int64_t r = col + 1; r < k; ++r) {
      const double factor = a[static_cast<size_t>(r * k + col)] / diag;
      if (factor == 0.0) continue;
      a[static_cast<size_t>(r * k + col)] = 0.0;
      for (int64_t c = col + 1; c < k; ++c)
        a[static_cast<size_t>(r * k + c)] -=
            factor * a[static_cast<size_t>(col * k + c)];
      b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(col)];
    }
  }
  for (int64_t i = k - 1; i >= 0; --i) {
    double sum = b[static_cast<size_t>(i)];
    for (int64_t c = i + 1; c < k; ++c)
      sum -= a[static_cast<size_t>(i * k + c)] *
             alpha[static_cast<size_t>(c)];
    const double diag = a[static_cast<size_t>(i * k + i)];
    if (!(std::fabs(diag) > 1e-18)) return false;
    alpha[static_cast<size_t>(i)] = sum / diag;
    if (!std::isfinite(alpha[static_cast<size_t>(i)])) return false;
  }
  return true;
}

void LitecaTtc::reset(int64_t k_in) {
  k = k_in > 0 ? k_in : 0;
  observations = 0;
  gram.assign(static_cast<size_t>(k * k), 0.0);
  rhs.assign(static_cast<size_t>(k), 0.0);
  alpha.assign(static_cast<size_t>(k), 0.0);
}

std::vector<double> LitecaTtc::solve(double ridge_rel) const {
  std::vector<double> out(static_cast<size_t>(std::max<int64_t>(k, 0)), 0.0);
  if (k <= 0 || observations <= 0) return out;
  double trace = 0.0;
  for (int64_t i = 0; i < k; ++i)
    trace += gram[static_cast<size_t>(i * k + i)];
  const double scale = std::max(trace / double(k), 0.0);
  const double lambda =
      std::max(0.0, ridge_rel) * scale + 1e-12;  // always positive-definite
  if (!liteca_solve_ridge(k, gram.data(), rhs.data(), lambda, out.data()))
    std::fill(out.begin(), out.end(), 0.0);
  return out;
}

void LitecaAnchor::reset(int64_t k_in) {
  k = k_in > 0 ? k_in : 0;
  have_anchor = false;
  age = 0;
  residual.clear();
  feature.clear();
  gate.clear();
  ttc.reset(k);
}

float LitecaAnchor::gate_ratio_minus_one(float cur, float ref) {
  if (!std::isfinite(cur) || !std::isfinite(ref)) return 0.0f;
  // A near-zero anchor gate carries no scale information; leave the residual
  // cache unmodified rather than amplifying noise.
  if (std::fabs(ref) < 1e-6f) return 0.0f;
  const float r = cur / ref - 1.0f;
  return std::isfinite(r) ? r : 0.0f;
}

bool LitecaAnchor::anchor_update(const float* residual_in,
                                 const float* const* features_in, int64_t n,
                                 int64_t dim, const float* gate_in,
                                 double ridge_rel) {
  if (k <= 0 || n <= 0 || dim <= 0 || residual_in == nullptr ||
      features_in == nullptr || gate_in == nullptr) {
    reset(k);
    return false;
  }
  for (int64_t j = 0; j < k; ++j) {
    if (features_in[j] == nullptr) {
      reset(k);
      return false;
    }
  }
  for (int64_t d = 0; d < dim; ++d) {
    if (!std::isfinite(gate_in[d])) {
      reset(k);
      return false;
    }
  }
  const size_t nn = static_cast<size_t>(n);
  for (size_t i = 0; i < nn; ++i) {
    if (!std::isfinite(residual_in[i])) {
      reset(k);
      return false;
    }
    for (int64_t j = 0; j < k; ++j)
      if (!std::isfinite(features_in[j][i])) {
        reset(k);
        return false;
      }
  }
  if (!have_anchor || residual.size() != nn || gate.size() != size_t(dim) ||
      feature.size() != size_t(k) || ttc.k != k)
    reset(k);

  if (have_anchor) {
    // Innovation features from the cached anchor's gate-weighted features.
    std::vector<double> ratio(static_cast<size_t>(dim));
    for (int64_t d = 0; d < dim; ++d)
      ratio[static_cast<size_t>(d)] =
          double(gate_ratio_minus_one(gate_in[d], gate[static_cast<size_t>(d)]));
    // Gram and rhs for target = R_cur - R_prev, X_k = ratio_d * C_prev_k.
    std::vector<double> target(nn);
    for (size_t i = 0; i < nn; ++i)
      target[i] = double(residual_in[i]) - double(residual[i]);
    std::vector<double> xk(static_cast<size_t>(k));
    for (size_t t = 0; t < nn; ++t) {
      const double r = ratio[t % static_cast<size_t>(dim)];
      for (int64_t j = 0; j < k; ++j)
        xk[static_cast<size_t>(j)] =
            r * double(feature[static_cast<size_t>(j)][t]);
      for (int64_t i = 0; i < k; ++i) {
        const double xi = xk[static_cast<size_t>(i)];
        ttc.rhs[static_cast<size_t>(i)] += target[t] * xi;
        for (int64_t j = i; j < k; ++j)
          ttc.gram[static_cast<size_t>(i * k + j)] +=
              xi * xk[static_cast<size_t>(j)];
      }
    }
    for (int64_t i = 0; i < k; ++i)
      for (int64_t j = 0; j < i; ++j)
        ttc.gram[static_cast<size_t>(i * k + j)] =
            ttc.gram[static_cast<size_t>(j * k + i)];
    ttc.observations += 1;
    ttc.alpha = ttc.solve(ridge_rel);
  } else {
    ttc.reset(k);
  }

  residual.assign(residual_in, residual_in + nn);
  feature.assign(static_cast<size_t>(k), std::vector<float>(nn));
  for (int64_t j = 0; j < k; ++j)
    feature[static_cast<size_t>(j)].assign(features_in[j],
                                           features_in[j] + nn);
  gate.assign(gate_in, gate_in + dim);
  have_anchor = true;
  age = 0;
  return true;
}

bool LitecaAnchor::reconstruction_weights(const float* gate_cur, int64_t dim,
                                          float* weights_out) const {
  if (!have_anchor || gate_cur == nullptr || weights_out == nullptr ||
      k <= 0 || dim <= 0 || gate.size() != size_t(dim) ||
      ttc.alpha.size() != size_t(k))
    return false;
  for (int64_t j = 0; j < k; ++j) {
    const float a = static_cast<float>(ttc.alpha[static_cast<size_t>(j)]);
    for (int64_t d = 0; d < dim; ++d) {
      const float r =
          gate_ratio_minus_one(gate_cur[d], gate[static_cast<size_t>(d)]);
      const float w = a * r;
      weights_out[static_cast<size_t>(j * dim + d)] =
          std::isfinite(w) ? w : 0.0f;
    }
  }
  return true;
}

bool LitecaAnchor::reconstruct(const float* gate_cur, int64_t dim, float* out,
                               int64_t n) const {
  if (!have_anchor || out == nullptr || n <= 0 || dim <= 0 || k <= 0 ||
      residual.size() != size_t(n) || feature.size() != size_t(k) ||
      gate.size() != size_t(dim))
    return false;
  std::vector<float> weights(static_cast<size_t>(k * dim), 0.0f);
  if (!reconstruction_weights(gate_cur, dim, weights.data())) return false;
  for (int64_t t = 0; t < n; ++t) {
    const size_t tt = static_cast<size_t>(t);
    double v = double(residual[tt]);
    const size_t d = tt % static_cast<size_t>(dim);
    for (int64_t j = 0; j < k; ++j)
      v += double(weights[static_cast<size_t>(j * dim) + d]) *
           double(feature[static_cast<size_t>(j)][tt]);
    out[tt] = static_cast<float>(v);
  }
  return true;
}

}  // namespace sonicboom::moss
