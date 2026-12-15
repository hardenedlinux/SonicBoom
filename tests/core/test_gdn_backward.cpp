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

// test_gdn_backward.cpp — R32 Part 3: Gated DeltaNet backward host ops.
//
// conv1d_bwd_f32, l2norm_bwd_f32 and gdn_recurrence_bwd_f32 are checked by
// central finite differences (h = 1e-4) of independent fp64 forward
// references, max relative error <= 1e-3. A small single-layer GDN block
// (conv1d + SiLU -> l2_normalize -> gdn_recurrence -> plain RMSNorm * silu(z)
// -> out_proj) is checked end to end by chaining the host backward ops and
// comparing every input gradient to finite differences.

#include <sonicboom/training/backward.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct Ctx {
  bool ok = true;
  const char* what = "";
};

void check(Ctx& c, bool cond, const char* what) {
  if (!cond) {
    c.ok = false;
    c.what = what;
  }
}

struct Rng {
  std::uint32_t s = 0x9e3779b9u;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
  float uniform(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(next() >> 8) /
                    static_cast<float>(1u << 24);
  }
};

std::vector<float> rnd(std::size_t n, float lo, float hi, Rng& rng) {
  std::vector<float> v(n);
  for (auto& x : v)
    x = rng.uniform(lo, hi);
  return v;
}

std::vector<double> as_double(const std::vector<float>& v) {
  return std::vector<double>(v.begin(), v.end());
}

float max_rel(const std::vector<double>& analytic,
              const std::vector<double>& numeric) {
  float m = 0.0f;
  for (std::size_t i = 0; i < analytic.size(); ++i) {
    const double a = analytic[i], n = numeric[i];
    const double rel =
        std::fabs(a - n) / std::max({std::fabs(a), std::fabs(n), 1e-3});
    m = std::max(m, static_cast<float>(rel));
  }
  return m;
}

float max_abs_diff(const std::vector<double>& ref,
                   const std::vector<float>& got) {
  float m = 0.0f;
  for (std::size_t i = 0; i < got.size(); ++i)
    m = std::max(m, std::fabs(got[i] - static_cast<float>(ref[i])));
  return m;
}

template <typename Loss>
double fd_grad(Loss loss, std::vector<double> x, std::size_t i, double h) {
  const double save = x[i];
  x[i] = save + h;
  const double up = loss(x);
  x[i] = save - h;
  const double down = loss(x);
  x[i] = save;
  return (up - down) / (2.0 * h);
}

constexpr double kH = 1e-4;

// --- independent fp64 forward references -----------------------------------

std::vector<double> conv1d_fwd_ref(const std::vector<double>& x,
                                   const std::vector<double>& w, int64_t B,
                                   int64_t C, int64_t L, int64_t O, int64_t K,
                                   int64_t stride, int64_t padding,
                                   int64_t dilation, int64_t groups,
                                   int64_t Lout) {
  const int64_t cpg = C / groups;
  const int64_t og = O / groups;
  std::vector<double> y(static_cast<std::size_t>(B * O * Lout), 0.0);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t o = 0; o < O; ++o) {
      const int64_t g = o / og;
      for (int64_t j = 0; j < Lout; ++j) {
        double acc = 0.0;
        for (int64_t cin = 0; cin < cpg; ++cin) {
          const int64_t c = g * cpg + cin;
          for (int64_t k = 0; k < K; ++k) {
            const int64_t li = j * stride - padding + k * dilation;
            if (li < 0 || li >= L) continue;
            acc += w[static_cast<std::size_t>((o * cpg + cin) * K + k)] *
                   x[static_cast<std::size_t>((b * C + c) * L + li)];
          }
        }
        y[static_cast<std::size_t>((b * O + o) * Lout + j)] = acc;
      }
    }
  return y;
}

std::vector<double> l2norm_fwd_ref(const std::vector<double>& x, int64_t outer,
                                   int64_t dim, int64_t inner, double eps) {
  std::vector<double> y(x.size(), 0.0);
  for (int64_t o = 0; o < outer; ++o)
    for (int64_t i = 0; i < inner; ++i) {
      const int64_t base = o * dim * inner + i;
      double ss = 0.0;
      for (int64_t k = 0; k < dim; ++k) {
        const double v = x[static_cast<std::size_t>(base + k * inner)];
        ss += v * v;
      }
      const double denom = std::max(std::sqrt(ss), eps);
      for (int64_t k = 0; k < dim; ++k)
        y[static_cast<std::size_t>(base + k * inner)] =
            x[static_cast<std::size_t>(base + k * inner)] / denom;
    }
  return y;
}

double sigmoid64(double z) { return 1.0 / (1.0 + std::exp(-z)); }

double softplus64(double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); }

std::vector<double> gdn_fwd_ref(const std::vector<double>& qn,
                                const std::vector<double>& kn,
                                const std::vector<double>& v,
                                const std::vector<double>& beta_raw,
                                const std::vector<double>& a_raw,
                                const std::vector<double>& a_log,
                                const std::vector<double>& dt_bias, int64_t T,
                                int64_t hk, int64_t hv, int64_t dk,
                                int64_t dv) {
  const int64_t repeat = hv / hk;
  const double scale = 1.0 / std::sqrt(static_cast<double>(dk));
  std::vector<double> o(static_cast<std::size_t>(T * hv * dv), 0.0);
  std::vector<double> S(static_cast<std::size_t>(dk * dv));
  for (int64_t h = 0; h < hv; ++h) {
    const int64_t kh = h / repeat;
    std::fill(S.begin(), S.end(), 0.0);
    const double alog = std::exp(a_log[static_cast<std::size_t>(h)]);
    const double dtb = dt_bias[static_cast<std::size_t>(h)];
    for (int64_t t = 0; t < T; ++t) {
      const double beta =
          sigmoid64(beta_raw[static_cast<std::size_t>(t * hv + h)]);
      const double z = a_raw[static_cast<std::size_t>(t * hv + h)] + dtb;
      const double decay = std::exp(-alog * softplus64(z));
      for (auto& s : S) s *= decay;
      std::vector<double> kv(static_cast<std::size_t>(dv), 0.0);
      for (int64_t i = 0; i < dk; ++i) {
        const double ki =
            kn[static_cast<std::size_t>((t * hk + kh) * dk + i)];
        for (int64_t j = 0; j < dv; ++j)
          kv[static_cast<std::size_t>(j)] +=
              S[static_cast<std::size_t>(i * dv + j)] * ki;
      }
      std::vector<double> delta(static_cast<std::size_t>(dv));
      for (int64_t j = 0; j < dv; ++j)
        delta[static_cast<std::size_t>(j)] =
            (v[static_cast<std::size_t>((t * hv + h) * dv + j)] -
             kv[static_cast<std::size_t>(j)]) *
            beta;
      for (int64_t i = 0; i < dk; ++i) {
        const double ki =
            kn[static_cast<std::size_t>((t * hk + kh) * dk + i)];
        for (int64_t j = 0; j < dv; ++j)
          S[static_cast<std::size_t>(i * dv + j)] +=
              ki * delta[static_cast<std::size_t>(j)];
      }
      for (int64_t j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int64_t i = 0; i < dk; ++i) {
          const double qi =
              qn[static_cast<std::size_t>((t * hk + kh) * dk + i)];
          acc += S[static_cast<std::size_t>(i * dv + j)] * qi * scale;
        }
        o[static_cast<std::size_t>((t * hv + h) * dv + j)] = acc;
      }
    }
  }
  return o;
}

double silu64(double x) { return x * sigmoid64(x); }

} // namespace

int main() {
  Ctx c;

  // ------------------------------------------------------------ conv1d_bwd --
  {
    struct Case {
      const char* name;
      int64_t B, C, L, O, K, stride, padding, dilation, groups, Lout;
    };
    const Case cases[] = {
        {"groups2 s1", 1, 4, 7, 6, 3, 1, 1, 1, 2, 7},
        {"depthwise s2", 1, 4, 9, 4, 4, 2, 3, 1, 4, 6},
    };
    Rng r1;
    for (const auto& tc : cases) {
      const auto n = static_cast<std::size_t>(tc.B * tc.C * tc.L);
      const auto nw = static_cast<std::size_t>(tc.O * (tc.C / tc.groups) *
                                               tc.K);
      const auto ny = static_cast<std::size_t>(tc.B * tc.O * tc.Lout);
      std::vector<float> x = rnd(n, -1.0f, 1.0f, r1);
      std::vector<float> w = rnd(nw, -1.0f, 1.0f, r1);
      std::vector<float> dy = rnd(ny, -1.0f, 1.0f, r1);
      std::vector<float> dx(n);
      sonicboom::training::conv1d_bwd_f32(
          x.data(), w.data(), dy.data(), tc.B, tc.C, tc.L, tc.O, tc.K,
          tc.stride, tc.padding, tc.dilation, tc.groups, tc.Lout, dx.data());
      const std::vector<double> x64 = as_double(x);
      const std::vector<double> w64 = as_double(w);
      auto loss = [&](const std::vector<double>& xv) {
        const std::vector<double> y = conv1d_fwd_ref(
            xv, w64, tc.B, tc.C, tc.L, tc.O, tc.K, tc.stride, tc.padding,
            tc.dilation, tc.groups, tc.Lout);
        double s = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i)
          s += static_cast<double>(dy[i]) * y[i];
        return s;
      };
      std::vector<double> num(n);
      for (std::size_t i = 0; i < n; ++i)
        num[i] = fd_grad(loss, x64, i, kH);
      const float rel = max_rel(as_double(dx), num);
      std::printf("conv1d_bwd (%s): grad-check %.3e\n", tc.name, rel);
      check(c, rel <= 1e-3f, "conv1d_bwd grad-check <= 1e-3");
    }
  }

  // ------------------------------------------------------------ l2norm_bwd --
  {
    Rng r2;
    const int64_t outer = 2, dim = 5, inner = 3;
    const float eps = 1e-3f;
    const std::size_t n = static_cast<std::size_t>(outer * dim * inner);
    std::vector<float> x = rnd(n, -1.0f, 1.0f, r2);
    std::vector<float> dy = rnd(n, -1.0f, 1.0f, r2);
    std::vector<float> dx(n);
    sonicboom::training::l2norm_bwd_f32(x.data(), dy.data(), outer, dim, inner,
                                        eps, dx.data());
    const std::vector<double> x64 = as_double(x);
    auto loss = [&](const std::vector<double>& xv) {
      const std::vector<double> y =
          l2norm_fwd_ref(xv, outer, dim, inner, static_cast<double>(eps));
      double s = 0.0;
      for (std::size_t i = 0; i < n; ++i)
        s += static_cast<double>(dy[i]) * y[i];
      return s;
    };
    std::vector<double> num(n);
    for (std::size_t i = 0; i < n; ++i)
      num[i] = fd_grad(loss, x64, i, kH);
    const float rel = max_rel(as_double(dx), num);
    std::printf("l2norm_bwd: grad-check %.3e\n", rel);
    check(c, rel <= 1e-3f, "l2norm_bwd grad-check <= 1e-3");

    // Clamp branch: ||x|| below eps gives the linear dX = dY / eps.
    const std::vector<float> tiny = {1e-5f, -2e-5f, 3e-5f, 0.0f};
    const std::vector<float> dyt = {0.7f, -0.3f, 1.1f, 0.5f};
    std::vector<float> dxt(4);
    sonicboom::training::l2norm_bwd_f32(tiny.data(), dyt.data(), 1, 4, 1,
                                        1e-2f, dxt.data());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < 4; ++i)
      max_err = std::max(max_err, std::fabs(dxt[i] - dyt[i] / 1e-2f));
    std::printf("l2norm_bwd clamp: max abs %.3e\n", max_err);
    check(c, max_err <= 1e-5f, "l2norm_bwd clamp branch");
  }

  // ------------------------------------------------------ gdn_recurrence_bwd --
  {
    Rng r3;
    const int64_t T = 4, hk = 2, hv = 4, dk = 3, dv = 3;
    const std::size_t nq = static_cast<std::size_t>(T * hk * dk);
    const std::size_t nv = static_cast<std::size_t>(T * hv * dv);
    const std::size_t nb = static_cast<std::size_t>(T * hv);
    std::vector<float> qn = rnd(nq, -0.7f, 0.7f, r3);
    std::vector<float> kn = rnd(nq, -0.7f, 0.7f, r3);
    std::vector<float> v = rnd(nv, -1.0f, 1.0f, r3);
    std::vector<float> beta_raw = rnd(nb, -2.0f, 2.0f, r3);
    std::vector<float> a_raw = rnd(nb, -1.0f, 1.0f, r3);
    std::vector<float> a_log = rnd(static_cast<std::size_t>(hv), -1.5f, -0.5f,
                                   r3);
    std::vector<float> dt_bias = rnd(static_cast<std::size_t>(hv), -0.5f, 0.5f,
                                     r3);
    std::vector<float> dO = rnd(nv, -1.0f, 1.0f, r3);
    std::vector<float> dqn(nq), dkn(nq), dv_o(nv), dbeta(nb), da(nb);
    sonicboom::training::gdn_recurrence_bwd_f32(
        qn.data(), kn.data(), v.data(), beta_raw.data(), a_raw.data(),
        a_log.data(), dt_bias.data(), dO.data(), T, hk, hv, dk, dv,
        dqn.data(), dkn.data(), dv_o.data(), dbeta.data(), da.data());

    const std::vector<double> qn64 = as_double(qn), kn64 = as_double(kn);
    const std::vector<double> v64 = as_double(v), br64 = as_double(beta_raw);
    const std::vector<double> ar64 = as_double(a_raw);
    const std::vector<double> al64 = as_double(a_log);
    const std::vector<double> db64 = as_double(dt_bias);
    auto loss = [&](const std::vector<double>& qv, const std::vector<double>& kv,
                    const std::vector<double>& vv,
                    const std::vector<double>& bv,
                    const std::vector<double>& av,
                    const std::vector<double>& dbv) {
      const std::vector<double> o =
          gdn_fwd_ref(qv, kv, vv, bv, av, al64, dbv, T, hk, hv, dk, dv);
      double s = 0.0;
      for (std::size_t i = 0; i < nv; ++i)
        s += static_cast<double>(dO[i]) * o[i];
      return s;
    };
    std::vector<double> num_q(nq), num_k(nq), num_v(nv), num_b(nb), num_a(nb);
    for (std::size_t i = 0; i < nq; ++i) {
      auto lq = [&](const std::vector<double>& x) {
        return loss(x, kn64, v64, br64, ar64, db64);
      };
      num_q[i] = fd_grad(lq, qn64, i, kH);
      auto lk = [&](const std::vector<double>& x) {
        return loss(qn64, x, v64, br64, ar64, db64);
      };
      num_k[i] = fd_grad(lk, kn64, i, kH);
    }
    for (std::size_t i = 0; i < nv; ++i) {
      auto lv = [&](const std::vector<double>& x) {
        return loss(qn64, kn64, x, br64, ar64, db64);
      };
      num_v[i] = fd_grad(lv, v64, i, kH);
    }
    for (std::size_t i = 0; i < nb; ++i) {
      auto lb = [&](const std::vector<double>& x) {
        return loss(qn64, kn64, v64, x, ar64, db64);
      };
      num_b[i] = fd_grad(lb, br64, i, kH);
      auto la = [&](const std::vector<double>& x) {
        return loss(qn64, kn64, v64, br64, x, db64);
      };
      num_a[i] = fd_grad(la, ar64, i, kH);
    }
    const float rel_q = max_rel(as_double(dqn), num_q);
    const float rel_k = max_rel(as_double(dkn), num_k);
    const float rel_v = max_rel(as_double(dv_o), num_v);
    const float rel_b = max_rel(as_double(dbeta), num_b);
    const float rel_a = max_rel(as_double(da), num_a);
    std::printf(
        "gdn_recurrence_bwd: grad-check qn %.3e kn %.3e v %.3e beta %.3e "
        "a %.3e\n",
        rel_q, rel_k, rel_v, rel_b, rel_a);
    check(c, rel_q <= 1e-3f, "gdn_recurrence_bwd grad-check qn <= 1e-3");
    check(c, rel_k <= 1e-3f, "gdn_recurrence_bwd grad-check kn <= 1e-3");
    check(c, rel_v <= 1e-3f, "gdn_recurrence_bwd grad-check v <= 1e-3");
    check(c, rel_b <= 1e-3f, "gdn_recurrence_bwd grad-check beta <= 1e-3");
    check(c, rel_a <= 1e-3f, "gdn_recurrence_bwd grad-check a <= 1e-3");

    // dt_bias shares a_raw's local gradient (z = a_raw + dt_bias).
    std::vector<double> num_dt(static_cast<std::size_t>(hv), 0.0);
    for (int64_t h = 0; h < hv; ++h) {
      auto ldt = [&](const std::vector<double>& x) {
        return loss(qn64, kn64, v64, br64, ar64, x);
      };
      num_dt[static_cast<std::size_t>(h)] = fd_grad(ldt, db64,
                                                    static_cast<std::size_t>(h),
                                                    kH);
    }
    std::vector<double> da_sum(static_cast<std::size_t>(hv), 0.0);
    for (int64_t t = 0; t < T; ++t)
      for (int64_t h = 0; h < hv; ++h)
        da_sum[static_cast<std::size_t>(h)] +=
            da[static_cast<std::size_t>(t * hv + h)];
    // Sum of per-t a_raw gradients is the dt_bias gradient.
    const float rel_dt = max_rel(da_sum, num_dt);
    std::printf("gdn_recurrence_bwd: grad-check dt_bias %.3e\n", rel_dt);
    check(c, rel_dt <= 1e-3f, "gdn_recurrence_bwd grad-check dt_bias <= 1e-3");
  }

  // ------------------------------------------------- single-layer GDN block --
  {
    Rng r4;
    const int64_t T = 3, hk = 1, hv = 2, dk = 2, dv_dim = 2;
    const int64_t dk_tot = hk * dk, dv_tot = hv * dv_dim;
    const int64_t C = 2 * dk_tot + dv_tot; // q | k | v channels
    const int64_t K = 3, pad = 2, groups = C;
    const int64_t hidden = dv_tot;
    const float eps = 1e-6f;

    std::vector<float> x = rnd(static_cast<std::size_t>(C * T), -1.0f, 1.0f, r4);
    std::vector<float> conv_w =
        rnd(static_cast<std::size_t>(C * K), -1.0f, 1.0f, r4);
    std::vector<float> beta_raw =
        rnd(static_cast<std::size_t>(T * hv), -2.0f, 2.0f, r4);
    std::vector<float> a_raw =
        rnd(static_cast<std::size_t>(T * hv), -1.0f, 1.0f, r4);
    std::vector<float> a_log =
        rnd(static_cast<std::size_t>(hv), -1.5f, -0.5f, r4);
    std::vector<float> dt_bias =
        rnd(static_cast<std::size_t>(hv), -0.5f, 0.5f, r4);
    std::vector<float> z =
        rnd(static_cast<std::size_t>(T * dv_tot), -1.0f, 1.0f, r4);
    std::vector<float> norm_w =
        rnd(static_cast<std::size_t>(dv_dim), 0.5f, 1.5f, r4);
    std::vector<float> W_out =
        rnd(static_cast<std::size_t>(hidden * dv_tot), -1.0f, 1.0f, r4);
    std::vector<float> dLoss =
        rnd(static_cast<std::size_t>(T * hidden), -1.0f, 1.0f, r4);

    // Independent fp64 forward of the block.
    const std::vector<double> a_log64 = as_double(a_log);
    const std::vector<double> dt_bias64 = as_double(dt_bias);
    auto block_loss = [&](const std::vector<double>& xv,
                          const std::vector<double>& wv,
                          const std::vector<double>& bv,
                          const std::vector<double>& av,
                          const std::vector<double>& zv,
                          const std::vector<double>& nwv,
                          const std::vector<double>& Wv) {
      const std::vector<double> conv =
          conv1d_fwd_ref(xv, wv, 1, C, T, C, K, 1, pad, 1, groups, T);
      std::vector<double> ys(conv.size());
      for (std::size_t i = 0; i < conv.size(); ++i) ys[i] = silu64(conv[i]);
      std::vector<double> q_raw(static_cast<std::size_t>(T * dk_tot));
      std::vector<double> k_raw(static_cast<std::size_t>(T * dk_tot));
      std::vector<double> vv(static_cast<std::size_t>(T * dv_tot));
      for (int64_t t = 0; t < T; ++t)
        for (int64_t ch = 0; ch < C; ++ch) {
          const double val = ys[static_cast<std::size_t>(ch * T + t)];
          if (ch < dk_tot)
            q_raw[static_cast<std::size_t>(t * dk_tot + ch)] = val;
          else if (ch < 2 * dk_tot)
            k_raw[static_cast<std::size_t>(t * dk_tot + ch - dk_tot)] = val;
          else
            vv[static_cast<std::size_t>(t * dv_tot + ch - 2 * dk_tot)] = val;
        }
      const std::vector<double> qn =
          l2norm_fwd_ref(q_raw, T * hk, dk, 1, eps);
      const std::vector<double> kn =
          l2norm_fwd_ref(k_raw, T * hk, dk, 1, eps);
      const std::vector<double> o =
          gdn_fwd_ref(qn, kn, vv, bv, av, a_log64, dt_bias64, T, hk, hv, dk,
                      dv_dim);
      // Plain RMSNorm per value head, then silu(z) gate.
      std::vector<double> norm_o(o.size());
      for (int64_t r = 0; r < T * hv; ++r) {
        double ss = 0.0;
        for (int64_t d = 0; d < dv_dim; ++d) {
          const double v = o[static_cast<std::size_t>(r * dv_dim + d)];
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dv_dim) +
                                           static_cast<double>(eps));
        for (int64_t d = 0; d < dv_dim; ++d)
          norm_o[static_cast<std::size_t>(r * dv_dim + d)] =
              o[static_cast<std::size_t>(r * dv_dim + d)] * inv *
              nwv[static_cast<std::size_t>(d)];
      }
      std::vector<double> post(o.size());
      for (std::size_t i = 0; i < o.size(); ++i) post[i] = norm_o[i] * silu64(zv[i]);
      double s = 0.0;
      for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < hidden; ++h) {
          double acc = 0.0;
          for (int64_t j = 0; j < dv_tot; ++j)
            acc += post[static_cast<std::size_t>(t * dv_tot + j)] *
                   Wv[static_cast<std::size_t>(h * dv_tot + j)];
          s += static_cast<double>(dLoss[static_cast<std::size_t>(t * hidden + h)]) *
               acc;
        }
      return s;
    };

    // Analytic backward by chaining the host ops.
    const std::vector<double> conv_d =
        conv1d_fwd_ref(as_double(x), as_double(conv_w), 1, C, T, C, K, 1, pad,
                       1, groups, T);
    std::vector<float> conv_f(conv_d.begin(), conv_d.end());
    std::vector<float> ys_f(conv_f.size());
    for (std::size_t i = 0; i < conv_f.size(); ++i) {
      const double sig = sigmoid64(conv_f[i]);
      ys_f[i] = static_cast<float>(conv_f[i] * sig);
    }
    std::vector<float> q_raw_f(static_cast<std::size_t>(T * dk_tot));
    std::vector<float> k_raw_f(static_cast<std::size_t>(T * dk_tot));
    std::vector<float> v_f(static_cast<std::size_t>(T * dv_tot));
    for (int64_t t = 0; t < T; ++t)
      for (int64_t ch = 0; ch < C; ++ch) {
        const float val = ys_f[static_cast<std::size_t>(ch * T + t)];
        if (ch < dk_tot)
          q_raw_f[static_cast<std::size_t>(t * dk_tot + ch)] = val;
        else if (ch < 2 * dk_tot)
          k_raw_f[static_cast<std::size_t>(t * dk_tot + ch - dk_tot)] = val;
        else
          v_f[static_cast<std::size_t>(t * dv_tot + ch - 2 * dk_tot)] = val;
      }
    std::vector<float> qn_f(q_raw_f.size()), kn_f(k_raw_f.size());
    // Forward l2 norm (host) via simple loop matching l2norm semantics.
    auto l2_fwd_f = [&](const std::vector<float>& src, std::vector<float>& dst) {
      for (int64_t r = 0; r < T * hk; ++r) {
        double ss = 0.0;
        for (int64_t i = 0; i < dk; ++i)
          ss += static_cast<double>(src[static_cast<std::size_t>(r * dk + i)]) *
                src[static_cast<std::size_t>(r * dk + i)];
        const double denom =
            std::max(std::sqrt(ss), static_cast<double>(eps));
        for (int64_t i = 0; i < dk; ++i)
          dst[static_cast<std::size_t>(r * dk + i)] =
              static_cast<float>(src[static_cast<std::size_t>(r * dk + i)] /
                                 denom);
      }
    };
    l2_fwd_f(q_raw_f, qn_f);
    l2_fwd_f(k_raw_f, kn_f);
    std::vector<float> o_f(static_cast<std::size_t>(T * dv_tot));
    sonicboom::training::gdn_recurrence_f32(
        qn_f.data(), kn_f.data(), v_f.data(), beta_raw.data(), a_raw.data(),
        a_log.data(), dt_bias.data(), T, hk, hv, dk, dv_dim, o_f.data());
    std::vector<float> norm_o_f(o_f.size());
    for (int64_t r = 0; r < T * hv; ++r) {
      double ss = 0.0;
      for (int64_t d = 0; d < dv_dim; ++d) {
        const double v = o_f[static_cast<std::size_t>(r * dv_dim + d)];
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dv_dim) + eps);
      for (int64_t d = 0; d < dv_dim; ++d)
        norm_o_f[static_cast<std::size_t>(r * dv_dim + d)] =
            static_cast<float>(o_f[static_cast<std::size_t>(r * dv_dim + d)] *
                               inv * norm_w[static_cast<std::size_t>(d)]);
    }
    std::vector<float> post_f(o_f.size());
    for (std::size_t i = 0; i < o_f.size(); ++i) {
      const double sig = sigmoid64(z[i]);
      post_f[i] = static_cast<float>(norm_o_f[i] * (z[i] * sig));
    }
    // out = post @ W_out^T.
    std::vector<float> d_post(post_f.size(), 0.0f);
    std::vector<float> dW_out(W_out.size(), 0.0f);
    for (int64_t t = 0; t < T; ++t)
      for (int64_t j = 0; j < dv_tot; ++j)
        for (int64_t h = 0; h < hidden; ++h) {
          const double dl =
              dLoss[static_cast<std::size_t>(t * hidden + h)];
          d_post[static_cast<std::size_t>(t * dv_tot + j)] +=
              static_cast<float>(dl *
                                 W_out[static_cast<std::size_t>(h * dv_tot + j)]);
          dW_out[static_cast<std::size_t>(h * dv_tot + j)] +=
              static_cast<float>(dl *
                                 post_f[static_cast<std::size_t>(t * dv_tot + j)]);
        }
    std::vector<float> d_z(post_f.size()), d_norm_o(post_f.size());
    sonicboom::training::silu_mul_bwd_f32(
        z.data(), norm_o_f.data(), d_post.data(),
        static_cast<int64_t>(post_f.size()), d_z.data(), d_norm_o.data());
    std::vector<float> d_o(o_f.size()), d_norm_w(static_cast<std::size_t>(dv_dim));
    sonicboom::training::rmsnorm_bwd_f32(
        o_f.data(), norm_w.data(), d_norm_o.data(), T * hv, dv_dim, eps,
        d_o.data(), d_norm_w.data());
    std::vector<float> dqn(qn_f.size()), dkn(kn_f.size()), d_v(v_f.size());
    std::vector<float> d_beta(beta_raw.size()), d_a(a_raw.size());
    sonicboom::training::gdn_recurrence_bwd_f32(
        qn_f.data(), kn_f.data(), v_f.data(), beta_raw.data(), a_raw.data(),
        a_log.data(), dt_bias.data(), d_o.data(), T, hk, hv, dk, dv_dim,
        dqn.data(), dkn.data(), d_v.data(), d_beta.data(), d_a.data());
    std::vector<float> d_q_raw(q_raw_f.size()), d_k_raw(k_raw_f.size());
    sonicboom::training::l2norm_bwd_f32(q_raw_f.data(), dqn.data(), T * hk, dk,
                                        1, eps, d_q_raw.data());
    sonicboom::training::l2norm_bwd_f32(k_raw_f.data(), dkn.data(), T * hk, dk,
                                        1, eps, d_k_raw.data());
    std::vector<float> d_ys_f(ys_f.size(), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t ch = 0; ch < dk_tot; ++ch)
        d_ys_f[static_cast<std::size_t>((ch) * T + t)] =
            d_q_raw[static_cast<std::size_t>(t * dk_tot + ch)];
      for (int64_t ch = 0; ch < dk_tot; ++ch)
        d_ys_f[static_cast<std::size_t>((dk_tot + ch) * T + t)] =
            d_k_raw[static_cast<std::size_t>(t * dk_tot + ch)];
      for (int64_t ch = 0; ch < dv_tot; ++ch)
        d_ys_f[static_cast<std::size_t>((2 * dk_tot + ch) * T + t)] =
            d_v[static_cast<std::size_t>(t * dv_tot + ch)];
    }
    std::vector<float> d_conv_f(conv_f.size());
    for (std::size_t i = 0; i < conv_f.size(); ++i) {
      const double sig = sigmoid64(conv_f[i]);
      d_conv_f[i] = static_cast<float>(
          d_ys_f[i] * sig * (1.0 + conv_f[i] * (1.0 - sig)));
    }
    std::vector<float> d_x(x.size());
    sonicboom::training::conv1d_bwd_f32(
        x.data(), conv_w.data(), d_conv_f.data(), 1, C, T, C, K, 1, pad, 1,
        groups, T, d_x.data());
    std::vector<float> d_conv_w(conv_w.size(), 0.0f);
    for (int64_t o = 0; o < C; ++o)
      for (int64_t k = 0; k < K; ++k) {
        double acc = 0.0;
        for (int64_t t = 0; t < T; ++t) {
          const int64_t li = t - pad + k;
          if (li < 0 || li >= T) continue;
          acc += static_cast<double>(d_conv_f[static_cast<std::size_t>(o * T + t)]) *
                 x[static_cast<std::size_t>(o * T + li)];
        }
        d_conv_w[static_cast<std::size_t>(o * K + k)] =
            static_cast<float>(acc);
      }

    // Finite differences over every differentiable input of the block.
    const std::vector<double> x64 = as_double(x), w64 = as_double(conv_w);
    const std::vector<double> br64 = as_double(beta_raw);
    const std::vector<double> ar64 = as_double(a_raw);
    const std::vector<double> z64 = as_double(z), nw64 = as_double(norm_w);
    const std::vector<double> W64 = as_double(W_out);
    auto grad_of = [&](auto make_loss, const std::vector<double>& base) {
      std::vector<double> num(base.size());
      for (std::size_t i = 0; i < base.size(); ++i)
        num[i] = fd_grad(make_loss, base, i, kH);
      return num;
    };
    auto l_x = [&](const std::vector<double>& v_) {
      return block_loss(v_, w64, br64, ar64, z64, nw64, W64);
    };
    auto l_w = [&](const std::vector<double>& v_) {
      return block_loss(x64, v_, br64, ar64, z64, nw64, W64);
    };
    auto l_b = [&](const std::vector<double>& v_) {
      return block_loss(x64, w64, v_, ar64, z64, nw64, W64);
    };
    auto l_a = [&](const std::vector<double>& v_) {
      return block_loss(x64, w64, br64, v_, z64, nw64, W64);
    };
    auto l_z = [&](const std::vector<double>& v_) {
      return block_loss(x64, w64, br64, ar64, v_, nw64, W64);
    };
    auto l_nw = [&](const std::vector<double>& v_) {
      return block_loss(x64, w64, br64, ar64, z64, v_, W64);
    };
    auto l_W = [&](const std::vector<double>& v_) {
      return block_loss(x64, w64, br64, ar64, z64, nw64, v_);
    };
    const float r_x = max_rel(as_double(d_x), grad_of(l_x, x64));
    const float r_w = max_rel(as_double(d_conv_w), grad_of(l_w, w64));
    const float r_b = max_rel(as_double(d_beta), grad_of(l_b, br64));
    const float r_a = max_rel(as_double(d_a), grad_of(l_a, ar64));
    const float r_z = max_rel(as_double(d_z), grad_of(l_z, z64));
    const float r_nw = max_rel(as_double(d_norm_w), grad_of(l_nw, nw64));
    const float r_W = max_rel(as_double(dW_out), grad_of(l_W, W64));
    std::printf(
        "gdn_block: grad-check x %.3e conv_w %.3e beta %.3e a %.3e z %.3e "
        "norm_w %.3e W_out %.3e\n",
        r_x, r_w, r_b, r_a, r_z, r_nw, r_W);
    check(c, r_x <= 1e-3f, "gdn_block grad-check x <= 1e-3");
    check(c, r_w <= 1e-3f, "gdn_block grad-check conv_w <= 1e-3");
    check(c, r_b <= 1e-3f, "gdn_block grad-check beta <= 1e-3");
    check(c, r_a <= 1e-3f, "gdn_block grad-check a <= 1e-3");
    check(c, r_z <= 1e-3f, "gdn_block grad-check z <= 1e-3");
    check(c, r_nw <= 1e-3f, "gdn_block grad-check norm_w <= 1e-3");
    check(c, r_W <= 1e-3f, "gdn_block grad-check W_out <= 1e-3");
  }

  if (!c.ok) {
    std::fprintf(stderr, "FAIL: %s\n", c.what);
    return 1;
  }
  std::printf("PASS: gdn backward\n");
  return 0;
}
