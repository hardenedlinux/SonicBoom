// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Deterministic unit test for the LiteCa KxK TTC ridge solver and anchor
// cache lifecycle (no model or CUDA device required).

#include <sonicboom/model/liteca.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;
void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "test_liteca: FAIL %s\n", what);
    ++failures;
  }
}

bool close(double a, double b, double tol) {
  return std::fabs(a - b) <= tol * (1.0 + std::fabs(b));
}

void test_ridge_solver() {
  const int64_t k = 4;
  // Normal equations of an overdetermined system with known alpha.
  const std::vector<double> alpha_true = {1.5, -0.5, 0.25, 2.0};
  const int64_t rows = 64;
  std::vector<double> f(static_cast<size_t>(rows * k));
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t j = 0; j < k; ++j)
      f[static_cast<size_t>(r * k + j)] =
          std::sin((0.37 + 0.23 * double(j)) * double(r) +
                   0.11 * double(j * j));
  std::vector<double> gram(static_cast<size_t>(k * k), 0.0);
  std::vector<double> rhs(static_cast<size_t>(k), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    double y = 0.0;
    for (int64_t j = 0; j < k; ++j)
      y += alpha_true[static_cast<size_t>(j)] * f[static_cast<size_t>(r * k + j)];
    for (int64_t i = 0; i < k; ++i) {
      rhs[static_cast<size_t>(i)] += f[static_cast<size_t>(r * k + i)] * y;
      for (int64_t j = 0; j < k; ++j)
        gram[static_cast<size_t>(i * k + j)] +=
            f[static_cast<size_t>(r * k + i)] * f[static_cast<size_t>(r * k + j)];
    }
  }
  std::vector<double> alpha(static_cast<size_t>(k), 0.0);
  check(sonicboom::moss::liteca_solve_ridge(k, gram.data(), rhs.data(), 1e-9,
                                            alpha.data()),
        "ridge solve succeeds");
  for (int64_t j = 0; j < k; ++j)
    check(close(alpha[static_cast<size_t>(j)], alpha_true[static_cast<size_t>(j)], 1e-6),
          "ridge solve recovers known alpha");

  // Determinism: repeated solves are bit-identical.
  std::vector<double> alpha2(static_cast<size_t>(k), 0.0);
  check(sonicboom::moss::liteca_solve_ridge(k, gram.data(), rhs.data(), 1e-9,
                                            alpha2.data()),
        "ridge solve repeat succeeds");
  bool bit_same = true;
  for (int64_t j = 0; j < k; ++j)
    bit_same = bit_same &&
               (alpha[static_cast<size_t>(j)] == alpha2[static_cast<size_t>(j)]);
  check(bit_same, "ridge solve is bit-identical");

  // Ridge regularization shrinks the solution norm.
  std::vector<double> alpha_big(static_cast<size_t>(k), 0.0);
  check(sonicboom::moss::liteca_solve_ridge(k, gram.data(), rhs.data(), 100.0,
                                            alpha_big.data()),
        "regularized solve succeeds");
  double n_small = 0.0, n_big = 0.0;
  for (int64_t j = 0; j < k; ++j) {
    n_small += alpha[static_cast<size_t>(j)] * alpha[static_cast<size_t>(j)];
    n_big += alpha_big[static_cast<size_t>(j)] * alpha_big[static_cast<size_t>(j)];
  }
  check(n_big < n_small, "ridge shrinks alpha norm");

  // Singular system is rejected without leaving non-finite values.
  std::vector<double> zero_gram(static_cast<size_t>(k * k), 0.0);
  std::vector<double> zero_rhs(static_cast<size_t>(k), 0.0);
  std::vector<double> out(static_cast<size_t>(k), 7.0);
  check(!sonicboom::moss::liteca_solve_ridge(k, zero_gram.data(),
                                             zero_rhs.data(), 0.0,
                                             out.data()),
        "singular system rejected");

  // TTC wrapper: no observations -> zero alpha; deterministic solve.
  sonicboom::moss::LitecaTtc ttc;
  ttc.reset(k);
  auto a0 = ttc.solve();
  check(a0.size() == static_cast<size_t>(k), "ttc zero alpha size");
  for (double v : a0) check(v == 0.0, "ttc zero alpha before observations");
  ttc.observations = int64_t(rows);
  ttc.gram = gram;
  ttc.rhs = rhs;
  auto s1 = ttc.solve(1e-9);
  auto s2 = ttc.solve(1e-9);
  bool ttc_same = true;
  for (int64_t j = 0; j < k; ++j)
    ttc_same = ttc_same &&
               (s1[static_cast<size_t>(j)] == s2[static_cast<size_t>(j)]);
  check(ttc_same, "ttc solve deterministic");
  for (int64_t j = 0; j < k; ++j)
    check(close(s1[static_cast<size_t>(j)], alpha_true[static_cast<size_t>(j)], 1e-4),
          "ttc solve recovers alpha");
}

void test_anchor_lifecycle() {
  const int64_t k = 4, dim = 6, n = 3 * dim;
  sonicboom::moss::LitecaAnchor cache;
  cache.reset(k);
  check(!cache.have_anchor && cache.age == 0 && cache.residual.empty(),
        "reset clears anchor state");

  std::vector<float> gate0(static_cast<size_t>(dim)), gate1(static_cast<size_t>(dim)),
      gate2(static_cast<size_t>(dim));
  for (int64_t d = 0; d < dim; ++d) {
    gate0[static_cast<size_t>(d)] = 1.0f + 0.1f * float(d);
    gate1[static_cast<size_t>(d)] = gate0[static_cast<size_t>(d)] + 0.05f * float(d + 1);
    gate2[static_cast<size_t>(d)] = gate0[static_cast<size_t>(d)] + 0.02f * float(d + 1);
  }
  auto make_feature = [&](int64_t j, const std::vector<float>& gate,
                          std::vector<float>& f) {
    f.resize(static_cast<size_t>(n));
    for (int64_t t = 0; t < n; ++t) {
      const int64_t d = t % dim;
      f[static_cast<size_t>(t)] =
          gate[static_cast<size_t>(d)] *
          float(0.3 * j + 0.01 * t + 0.7 +
                0.5 * (double(j) + 1.0) *
                    std::sin(0.17 * double(t) * (double(j) + 1.0)));
    }
  };
  std::vector<float> residual1(static_cast<size_t>(n));
  for (int64_t t = 0; t < n; ++t)
    residual1[static_cast<size_t>(t)] = float(0.2 * t + 1.0);

  std::vector<std::vector<float>> feat0(static_cast<size_t>(k));
  std::vector<const float*> ptrs0;
  for (int64_t j = 0; j < k; ++j) {
    make_feature(j, gate0, feat0[static_cast<size_t>(j)]);
    ptrs0.push_back(feat0[static_cast<size_t>(j)].data());
  }
  check(cache.anchor_update(residual1.data(), ptrs0.data(), n, dim, gate0.data(),
                            1e-3),
        "first anchor update succeeds");
  check(cache.have_anchor && cache.age == 0, "first anchor cached");
  check(cache.ttc.observations == 0, "no TTC observation before a transition");

  // Skipping with the same gate reproduces the cached residual exactly.
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  check(cache.reconstruct(gate0.data(), dim, out.data(), n),
        "reconstruct with unchanged gate");
  for (int64_t t = 0; t < n; ++t)
    check(std::fabs(out[static_cast<size_t>(t)] - residual1[static_cast<size_t>(t)]) < 1e-6f,
          "unchanged gate yields cached residual");

  // Build a transition whose innovation is a known linear combination of the
  // gate-scaled previous features: delta = sum_j alpha_true_j * X_j.
  const double alpha_true[4] = {0.5, -0.25, 0.75, 0.125};
  std::vector<float> residual2(static_cast<size_t>(n));
  for (int64_t t = 0; t < n; ++t) {
    const int64_t d = t % dim;
    const float r = gate1[static_cast<size_t>(d)] / gate0[static_cast<size_t>(d)] - 1.0f;
    double delta = 0.0;
    for (int64_t j = 0; j < k; ++j)
      delta += alpha_true[j] * double(r) * double(feat0[static_cast<size_t>(j)][static_cast<size_t>(t)]);
    residual2[static_cast<size_t>(t)] = float(double(residual1[static_cast<size_t>(t)]) + delta);
  }
  std::vector<std::vector<float>> feat1(static_cast<size_t>(k));
  std::vector<const float*> ptrs1;
  for (int64_t j = 0; j < k; ++j) {
    make_feature(j + 1, gate1, feat1[static_cast<size_t>(j)]);
    ptrs1.push_back(feat1[static_cast<size_t>(j)].data());
  }
  cache.age = 2;
  check(cache.anchor_update(residual2.data(), ptrs1.data(), n, dim, gate1.data(),
                            1e-12),
        "second anchor update succeeds");
  check(cache.age == 0, "anchor update resets skip age");
  check(cache.ttc.observations == 1, "transition accumulated as one observation");
  for (int64_t j = 0; j < k; ++j)
    check(close(cache.ttc.alpha[static_cast<size_t>(j)], alpha_true[j], 1e-4),
          "TTC recovers transition alpha");

  // Prediction from the anchor gate scales the TTC correction deterministically.
  std::vector<float> out2(static_cast<size_t>(n), 0.0f), out3(static_cast<size_t>(n), 0.0f);
  check(cache.reconstruct(gate2.data(), dim, out2.data(), n),
        "reconstruct with new gate (a)");
  check(cache.reconstruct(gate2.data(), dim, out3.data(), n),
        "reconstruct with new gate (b)");
  check(out2 == out3, "reconstruction deterministic");
  // The angle between predicted feature correction and cached residual moves
  // in the learned direction (nonzero gate change must affect the output).
  bool changed = false;
  for (int64_t t = 0; t < n; ++t)
    if (std::fabs(out2[static_cast<size_t>(t)] - residual2[static_cast<size_t>(t)]) > 1e-7f)
      changed = true;
  check(changed, "gate change applies TTC-weighted feature correction");

  cache.reset(k);
  check(!cache.have_anchor && cache.residual.empty() && cache.feature.empty() &&
            cache.gate.empty() && cache.ttc.observations == 0 &&
            cache.age == 0,
        "reset frees cache lifecycle state");
  // Reconstruct after reset fails cleanly.
  check(!cache.reconstruct(gate2.data(), dim, out.data(), n),
        "reconstruct fails after reset");
}

}  // namespace

int main() {
  test_ridge_solver();
  test_anchor_lifecycle();
  if (failures != 0) {
    std::fprintf(stderr, "test_liteca: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_liteca: PASS\n");
  return 0;
}
