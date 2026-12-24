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

// LiteCa: training-free deterministic low-rank AdaLN gate feature cache with
// a tiny KxK ridge-regularized least-squares fit (TTC) for cross-step residual
// reconstruction. Plain host data only, so it builds and unit-tests without
// CUDA.

#include <cstdint>
#include <vector>

namespace sonicboom::moss {

// Solves (A + ridge*I) alpha = b for a small KxK symmetric system in F64 with
// deterministic Gaussian elimination and partial pivoting. Returns false when
// the system is numerically singular or the result is non-finite; alpha is
// zero-filled on failure.
bool liteca_solve_ridge(int64_t k, const double* gram, const double* rhs,
                        double ridge, double* alpha);

// Accumulated normal equations for the tiny KxK TTC fit. Gram and rhs are
// kept in F64; the solve is deterministic.
struct LitecaTtc {
  int64_t k = 0;
  int64_t observations = 0;
  std::vector<double> gram;  // [k * k] row-major
  std::vector<double> rhs;   // [k]
  std::vector<double> alpha; // [k]

  void reset(int64_t k_in);
  std::vector<double> solve(double ridge_rel = 1e-3) const;
};

// Per-anchor cache: one residual map (H_out - H_in) and K AdaLN gate-weighted
// aggregate feature maps, plus the anchor's gate vector. On a full-compute
// anchor step, anchor_update() accumulates the innovation observation
//   target = R_cur - R_prev
//   X_k    = (gate_cur / gate_prev - 1) * feature_prev[k]
// into the TTC normal equations, solves alpha and refreshes the cache. On a
// skipped step, reconstruct() returns
//   residual + sum_k alpha[k] * (gate_cur / gate_anchor - 1) * feature[k].
struct LitecaAnchor {
  int64_t k = 0;
  bool have_anchor = false;
  int64_t age = 0;  // consecutive skipped steps since the last anchor
  std::vector<float> residual;             // [n]
  std::vector<std::vector<float>> feature; // [k][n], gate-weighted at anchor
  std::vector<float> gate;                 // [dim] AdaLN gate at anchor
  LitecaTtc ttc;

  void reset(int64_t k_in);
  static float gate_ratio_minus_one(float cur, float ref);

  // Refreshes the cache from a full-compute anchor step. features_in has k
  // arrays of n floats, gate_in has dim floats. Returns false on bad sizes or
  // non-finite input (the cache is left cleared).
  bool anchor_update(const float* residual_in, const float* const* features_in,
                     int64_t n, int64_t dim, const float* gate_in,
                     double ridge_rel = 1e-3);

  // Per-dimension weights [k][dim] used by the device reconstruction:
  // weights[k * dim + d] = alpha[k] * (gate_cur[d] / gate[d] - 1).
  bool reconstruction_weights(const float* gate_cur, int64_t dim,
                              float* weights_out) const;

  // Host reference reconstruction into out[n] (must not alias residual).
  bool reconstruct(const float* gate_cur, int64_t dim, float* out,
                   int64_t n) const;
};

}  // namespace sonicboom::moss
