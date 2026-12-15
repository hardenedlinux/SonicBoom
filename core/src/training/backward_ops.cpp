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

// Host reference kernels for the training backward ops. Every accumulation is
// in double and only the stored result is float, so the reference is the
// fp64 formula the device kernels are gated against.

#include <sonicboom/training/backward.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace sonicboom::training {

void matmul_bwd_f32(const float* A, const float* B, const float* dY, int64_t M,
                    int64_t K, int64_t N, float* dA, float* dB) {
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      double s = 0.0;
      for (int64_t n = 0; n < N; ++n)
        s += static_cast<double>(dY[m * N + n]) *
             static_cast<double>(B[k * N + n]);
      dA[m * K + k] = static_cast<float>(s);
    }
  }
  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      double s = 0.0;
      for (int64_t m = 0; m < M; ++m)
        s += static_cast<double>(A[m * K + k]) *
             static_cast<double>(dY[m * N + n]);
      dB[k * N + n] = static_cast<float>(s);
    }
  }
}

void softmax_bwd_f32(const float* Y, const float* dY, int64_t rows,
                     int64_t cols, float* dX) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* y = Y + r * cols;
    const float* dy = dY + r * cols;
    float* dx = dX + r * cols;
    double s = 0.0;
    for (int64_t c = 0; c < cols; ++c)
      s += static_cast<double>(dy[c]) * static_cast<double>(y[c]);
    for (int64_t c = 0; c < cols; ++c)
      dx[c] = static_cast<float>(static_cast<double>(y[c]) *
                                 (static_cast<double>(dy[c]) - s));
  }
}

float cross_entropy_bwd_f32(const float* logits, const int32_t* targets,
                            int64_t rows, int64_t cols, float* dlogits) {
  // A negative target is ignore_index (-100): no loss, zero gradient, and the
  // row is left out of the mean's denominator. With every row labelled the
  // denominator is `rows` and the arithmetic is unchanged.
  int64_t valid = 0;
  for (int64_t r = 0; r < rows; ++r)
    if (targets[r] >= 0 && targets[r] < cols) ++valid;
  const double denom = static_cast<double>(valid > 0 ? valid : 1);
  double total = 0.0;
  for (int64_t r = 0; r < rows; ++r) {
    const float* x = logits + r * cols;
    float* dx = dlogits + r * cols;
    const int64_t t = targets[r];
    if (t < 0 || t >= cols) {
      for (int64_t c = 0; c < cols; ++c) dx[c] = 0.0f;
      continue;
    }
    double max = -INFINITY;
    for (int64_t c = 0; c < cols; ++c)
      max = std::fmax(max, static_cast<double>(x[c]));
    double sum = 0.0;
    for (int64_t c = 0; c < cols; ++c)
      sum += std::exp(static_cast<double>(x[c]) - max);
    total += -(static_cast<double>(x[t]) - max - std::log(sum));
    for (int64_t c = 0; c < cols; ++c) {
      double p = std::exp(static_cast<double>(x[c]) - max) / sum;
      if (c == t)
        p -= 1.0;
      dx[c] = static_cast<float>(p / denom);
    }
  }
  return static_cast<float>(total / denom);
}

void rmsnorm_bwd_f32(const float* x, const float* w, const float* dY,
                     int64_t rows, int64_t dim, float eps, float* dX,
                     float* dW) {
  std::vector<double> inv(static_cast<std::size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
      const double v = x[r * dim + d];
      ss += v * v;
    }
    inv[r] = 1.0 / std::sqrt(ss / static_cast<double>(dim) + eps);

    double s = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
      const double xhat = static_cast<double>(x[r * dim + d]) * inv[r];
      s += static_cast<double>(w[d]) * dY[r * dim + d] * xhat;
    }
    s /= static_cast<double>(dim);
    for (int64_t d = 0; d < dim; ++d) {
      const double xhat = static_cast<double>(x[r * dim + d]) * inv[r];
      const double u = static_cast<double>(w[d]) * dY[r * dim + d];
      dX[r * dim + d] = static_cast<float>(inv[r] * u - inv[r] * xhat * s);
    }
  }
  for (int64_t d = 0; d < dim; ++d) {
    double sum = 0.0;
    for (int64_t r = 0; r < rows; ++r)
      sum += static_cast<double>(dY[r * dim + d]) * x[r * dim + d] * inv[r];
    dW[d] = static_cast<float>(sum);
  }
}

void rope_bwd_f32(const float* dY, int64_t rows, int64_t heads,
                  int64_t head_dim, uint64_t pos0, float theta_base,
                  float freq_scale, float* dX, int64_t rot_dims) {
  const double theta = theta_base;
  int64_t dims = (rot_dims > 0 && rot_dims <= head_dim) ? rot_dims : head_dim;
  if (dims < 0) dims = 0;
  const int64_t half = dims / 2;
  for (int64_t r = 0; r < rows; ++r) {
    const double pos = static_cast<double>(pos0 + static_cast<uint64_t>(r));
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t base = (r * heads + h) * head_dim;
      for (int64_t i = 0; i < half; ++i) {
        const double angle =
            pos * freq_scale *
            std::exp(-2.0 * static_cast<double>(i) / dims * std::log(theta));
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double ga = dY[base + i];
        const double gb = dY[base + i + half];
        dX[base + i] = static_cast<float>(ga * c + gb * s);
        dX[base + i + half] = static_cast<float>(-ga * s + gb * c);
      }
      for (int64_t d = dims; d < head_dim; ++d) dX[base + d] = dY[base + d];
    }
  }
}

void silu_mul_bwd_f32(const float* g, const float* u, const float* dZ,
                      int64_t n, float* dG, float* dU) {
  for (int64_t i = 0; i < n; ++i) {
    const double gi = g[i];
    const double sig = 1.0 / (1.0 + std::exp(-gi));
    const double silu = gi * sig;
    const double dz = dZ[i];
    dU[i] = static_cast<float>(dz * silu);
    dG[i] = static_cast<float>(dz * static_cast<double>(u[i]) * sig *
                               (1.0 + gi * (1.0 - sig)));
  }
}

void embedding_bwd_f32(const int32_t* tokens, const float* dY, int64_t rows,
                       int64_t dim, int64_t vocab, float* dW) {
  for (int64_t v = 0; v < vocab; ++v) {
    for (int64_t d = 0; d < dim; ++d) {
      double sum = 0.0;
      for (int64_t r = 0; r < rows; ++r)
        if (tokens[r] == v)
          sum += dY[r * dim + d];
      dW[v * dim + d] = static_cast<float>(sum);
    }
  }
}


void conv1d_bwd_f32(const float* x, const float* w, const float* dY,
                    int64_t B, int64_t C, int64_t L, int64_t O, int64_t K,
                    int64_t stride, int64_t padding, int64_t dilation,
                    int64_t groups, int64_t Lout, float* dX) {
  (void)x;
  if (B <= 0 || C <= 0 || L <= 0) return;
  if (groups <= 0) groups = 1;
  const int64_t cpg = C / groups;
  const int64_t og = O / groups;
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t c = 0; c < C; ++c) {
      const int64_t g = c / cpg;
      const int64_t cin = c - g * cpg;
      for (int64_t l = 0; l < L; ++l) {
        double sum = 0.0;
        for (int64_t o = g * og; o < (g + 1) * og; ++o) {
          const float* wp = w + (o * cpg + cin) * K;
          const float* gyp = dY + (b * O + o) * Lout;
          for (int64_t k = 0; k < K; ++k) {
            const int64_t num = l + padding - k * dilation;
            if (num < 0 || (num % stride) != 0) continue;
            const int64_t j = num / stride;
            if (j < 0 || j >= Lout) continue;
            sum += static_cast<double>(gyp[j]) * static_cast<double>(wp[k]);
          }
        }
        dX[(b * C + c) * L + l] = static_cast<float>(sum);
      }
    }
  }
}

void l2norm_bwd_f32(const float* x, const float* dY, int64_t outer,
                    int64_t dim, int64_t inner, float eps, float* dX) {
  const double deps = eps > 0.0f ? static_cast<double>(eps) : 0.0;
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < inner; ++i) {
      const int64_t base = o * dim * inner + i;
      double ss = 0.0;
      for (int64_t k = 0; k < dim; ++k) {
        const double v = x[base + k * inner];
        ss += v * v;
      }
      const double nrm = std::sqrt(ss);
      if (nrm > deps && nrm > 0.0) {
        double dot = 0.0;
        for (int64_t k = 0; k < dim; ++k) {
          const double y = static_cast<double>(x[base + k * inner]) / nrm;
          dot += static_cast<double>(dY[base + k * inner]) * y;
        }
        for (int64_t k = 0; k < dim; ++k) {
          const double y = static_cast<double>(x[base + k * inner]) / nrm;
          const double g = static_cast<double>(dY[base + k * inner]);
          dX[base + k * inner] = static_cast<float>((g - y * dot) / nrm);
        }
      } else {
        const double inv = deps > 0.0 ? 1.0 / deps : 0.0;
        for (int64_t k = 0; k < dim; ++k)
          dX[base + k * inner] =
              static_cast<float>(static_cast<double>(dY[base + k * inner]) * inv);
      }
    }
  }
}

namespace {
inline double gdn_sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }
inline double gdn_softplus(double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); }
} // namespace

void gdn_recurrence_f32(const float* qn, const float* kn, const float* v,
                        const float* beta_raw, const float* a_raw,
                        const float* a_log, const float* dt_bias, int64_t T,
                        int64_t key_heads, int64_t value_heads,
                        int64_t key_dim, int64_t value_dim, float* o) {
  if (T <= 0 || value_heads <= 0 || key_dim <= 0 || value_dim <= 0) return;
  const int64_t repeat = value_heads >= key_heads && key_heads > 0
                             ? value_heads / key_heads
                             : 1;
  const double scale = 1.0 / std::sqrt(static_cast<double>(key_dim));
  std::vector<double> state(static_cast<std::size_t>(key_dim * value_dim));
  std::vector<double> kv(static_cast<std::size_t>(value_dim));
  std::vector<double> delta(static_cast<std::size_t>(value_dim));
  for (int64_t h = 0; h < value_heads; ++h) {
    const int64_t kh = repeat > 0 ? h / repeat : h;
    const int64_t kh_off = kh * key_dim;
    const int64_t h_off = h * value_dim;
    std::fill(state.begin(), state.end(), 0.0);
    const double alog = std::exp(static_cast<double>(a_log[h]));
    const double dtb = static_cast<double>(dt_bias[h]);
    for (int64_t t = 0; t < T; ++t) {
      const double beta = gdn_sigmoid(beta_raw[t * value_heads + h]);
      const double z = static_cast<double>(a_raw[t * value_heads + h]) + dtb;
      const double decay = std::exp(-alog * gdn_softplus(z));
      for (int64_t i = 0; i < key_dim; ++i) {
        double* row = &state[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j) row[j] *= decay;
      }
      std::fill(kv.begin(), kv.end(), 0.0);
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        const double* row = &state[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j) kv[j] += row[j] * ki;
      }
      for (int64_t j = 0; j < value_dim; ++j) {
        const double vj = v[t * value_heads * value_dim + h_off + j];
        delta[j] = (vj - kv[j]) * beta;
      }
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        double* row = &state[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j) row[j] += ki * delta[j];
      }
      for (int64_t j = 0; j < value_dim; ++j) {
        double acc = 0.0;
        for (int64_t i = 0; i < key_dim; ++i) {
          const double qi = qn[t * key_heads * key_dim + kh_off + i];
          acc += state[i * value_dim + j] * qi * scale;
        }
        o[t * value_heads * value_dim + h_off + j] =
            static_cast<float>(acc);
      }
    }
  }
}

void gdn_recurrence_bwd_f32(const float* qn, const float* kn, const float* v,
                            const float* beta_raw, const float* a_raw,
                            const float* a_log, const float* dt_bias,
                            const float* dO, int64_t T, int64_t key_heads,
                            int64_t value_heads, int64_t key_dim,
                            int64_t value_dim, float* dqn, float* dkn,
                            float* dv, float* dbeta_raw, float* da_raw) {
  const int64_t sd = key_dim * value_dim;
  std::fill(dqn, dqn + T * key_heads * key_dim, 0.0f);
  std::fill(dkn, dkn + T * key_heads * key_dim, 0.0f);
  std::fill(dv, dv + T * value_heads * value_dim, 0.0f);
  std::fill(dbeta_raw, dbeta_raw + T * value_heads, 0.0f);
  std::fill(da_raw, da_raw + T * value_heads, 0.0f);
  if (T <= 0 || value_heads <= 0 || key_dim <= 0 || value_dim <= 0) return;
  const int64_t repeat = value_heads >= key_heads && key_heads > 0
                             ? value_heads / key_heads
                             : 1;
  const double scale = 1.0 / std::sqrt(static_cast<double>(key_dim));
  // Forward state trajectory for one head: states[t] is the state BEFORE step
  // t; states[T] is after the last step.
  std::vector<double> states(static_cast<std::size_t>((T + 1) * sd));
  std::vector<double> carry(static_cast<std::size_t>(sd));
  std::vector<double> sd_buf(static_cast<std::size_t>(sd));
  std::vector<double> kv(static_cast<std::size_t>(value_dim));
  std::vector<double> delta(static_cast<std::size_t>(value_dim));
  std::vector<double> dkv(static_cast<std::size_t>(value_dim));
  for (int64_t h = 0; h < value_heads; ++h) {
    const int64_t kh = repeat > 0 ? h / repeat : h;
    const int64_t kh_off = kh * key_dim;
    const int64_t h_off = h * value_dim;
    const double alog = std::exp(static_cast<double>(a_log[h]));
    const double dtb = static_cast<double>(dt_bias[h]);
    // forward pass, saving states
    std::fill(states.begin(), states.begin() + sd, 0.0);
    for (int64_t t = 0; t < T; ++t) {
      double* sp = &states[t * sd];
      double* sn = &states[(t + 1) * sd];
      const double beta = gdn_sigmoid(beta_raw[t * value_heads + h]);
      const double z = static_cast<double>(a_raw[t * value_heads + h]) + dtb;
      const double decay = std::exp(-alog * gdn_softplus(z));
      for (int64_t idx = 0; idx < sd; ++idx) sd_buf[idx] = sp[idx] * decay;
      std::fill(kv.begin(), kv.end(), 0.0);
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        const double* row = &sd_buf[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j) kv[j] += row[j] * ki;
      }
      for (int64_t j = 0; j < value_dim; ++j) {
        const double vj = v[t * value_heads * value_dim + h_off + j];
        delta[j] = (vj - kv[j]) * beta;
      }
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        double* row = &sn[i * value_dim];
        const double* srow = &sd_buf[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j)
          row[j] = srow[j] + ki * delta[j];
      }
    }
    std::fill(carry.begin(), carry.end(), 0.0);
    for (int64_t t = T - 1; t >= 0; --t) {
      const double* sp = &states[t * sd];
      const double* sn = &states[(t + 1) * sd];
      const double beta = gdn_sigmoid(beta_raw[t * value_heads + h]);
      const double z = static_cast<double>(a_raw[t * value_heads + h]) + dtb;
      const double spv = gdn_softplus(z);
      const double decay = std::exp(-alog * spv);
      for (int64_t idx = 0; idx < sd; ++idx) sd_buf[idx] = sp[idx] * decay;
      std::fill(kv.begin(), kv.end(), 0.0);
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        const double* row = &sd_buf[i * value_dim];
        for (int64_t j = 0; j < value_dim; ++j) kv[j] += row[j] * ki;
      }
      for (int64_t j = 0; j < value_dim; ++j) {
        const double vj = v[t * value_heads * value_dim + h_off + j];
        delta[j] = (vj - kv[j]) * beta;
      }
      // dqn from s_new and dO
      for (int64_t i = 0; i < key_dim; ++i) {
        const double* row = &sn[i * value_dim];
        double dq = 0.0;
        for (int64_t j = 0; j < value_dim; ++j)
          dq += row[j] * dO[t * value_heads * value_dim + h_off + j];
        dqn[(t * key_heads + kh) * key_dim + i] +=
            static_cast<float>(dq * scale);
      }
      // d_delta[j] = sum_i carry_next? careful: carry holds ds_new (from t+1)
      // We recompute ds_new = carry + q_eff outer dO.
      // First compute d_delta and dv.
      std::fill(dkv.begin(), dkv.end(), 0.0);
      double d_beta = 0.0;
      for (int64_t j = 0; j < value_dim; ++j) {
        const double do_j = dO[t * value_heads * value_dim + h_off + j];
        double ddelta = 0.0;
        for (int64_t i = 0; i < key_dim; ++i) {
          const double qi = qn[t * key_heads * key_dim + kh_off + i] * scale;
          const double dsn = carry[i * value_dim + j] + qi * do_j;
          ddelta += dsn * kn[t * key_heads * key_dim + kh_off + i];
        }
        dv[t * value_heads * value_dim + h_off + j] =
            static_cast<float>(beta * ddelta);
        d_beta += ddelta * (static_cast<double>(
                                v[t * value_heads * value_dim + h_off + j]) -
                            kv[j]);
        dkv[j] = -beta * ddelta;
      }
      dbeta_raw[t * value_heads + h] =
          static_cast<float>(d_beta * beta * (1.0 - beta));
      // Now propagate through s_d and kn and decay.
      double d_decay = 0.0;
      for (int64_t i = 0; i < key_dim; ++i) {
        const double ki = kn[t * key_heads * key_dim + kh_off + i];
        const double qi = qn[t * key_heads * key_dim + kh_off + i] * scale;
        double dkn_i = 0.0;
        for (int64_t j = 0; j < value_dim; ++j) {
          const double do_j = dO[t * value_heads * value_dim + h_off + j];
          const double dsn = carry[i * value_dim + j] + qi * do_j;
          dkn_i += dsn * delta[j] + sd_buf[i * value_dim + j] * dkv[j];
          const double dsd = dsn + ki * dkv[j];
          d_decay += dsd * sp[i * value_dim + j];
          carry[i * value_dim + j] = dsd * decay;
        }
        dkn[(t * key_heads + kh) * key_dim + i] +=
            static_cast<float>(dkn_i);
      }
      const double sigz = gdn_sigmoid(z);
      da_raw[t * value_heads + h] =
          static_cast<float>(-alog * sigz * d_decay * decay);
    }
  }
}

} // namespace sonicboom::training
