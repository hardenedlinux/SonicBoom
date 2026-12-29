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

// test_model_def_ops.cpp — numeric checks for the generic conv2d,
// conv_transpose2d and gdn_recurrence operators exposed through `.def`.
//
// Each op is expanded from `.def` text, compiled for CPU (`boom_compile`) and
// executed through the C ABI; its output is compared to an independent
// double-precision reference in this file. When the build has CUDA the same
// `.def` is compiled as an inference device graph, bound to a safetensors
// fixture (mixing BF16 and F32 entries, exercising boom_weights_open's
// convert_to_f32 path and boom_executable_bind_weights), executed on the
// device and required to agree with CPU and the reference to 1e-4.

#include <sonicboom/capi.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

std::string err_text(boom_error* e) {
  std::string s = boom_error_message(e);
  boom_error_free(e);
  return s;
}

float next_rand(std::uint64_t& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return float(double(s >> 33) / double(1ull << 31) - 1.0);
}

std::vector<float> random_vec(std::size_t n, std::uint64_t& s) {
  std::vector<float> v(n);
  for (auto& x : v) x = next_rand(s);
  return v;
}

struct Param {
  std::string name;                      // state-dict name in the store
  std::vector<std::uint64_t> shape;
  std::vector<float> data;               // float32 values the graph receives
  bool bf16 = false;                     // stored as BF16 in the fixture
};

// Round to BF16 (through the C ABI) and widen back to float32. The stored
// BF16 entry converts back to exactly these values.
std::vector<float> bf16_round(const std::vector<float>& in) {
  std::vector<std::uint16_t> h(in.size());
  boom_error* e = nullptr;
  const boom_status st = boom_f32_to_bf16(in.data(), h.data(), in.size(), &e);
  if (st != BOOM_OK) {
    check(false, "boom_f32_to_bf16: " + err_text(e));
    return in;
  }
  std::vector<float> out(in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h[i]) << 16;
    std::memcpy(&out[i], &bits, sizeof(float));
  }
  return out;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::fabs(double(a[i]) - double(b[i]));
    if (d > m) m = d;
  }
  return m;
}

// Minimal safetensors writer (little-endian host, F32 and BF16 entries).
std::vector<std::uint8_t> safetensors_blob(const std::vector<Param>& params) {
  std::string header = "{";
  std::vector<std::uint8_t> payload;
  bool first = true;
  for (const auto& p : params) {
    if (!first) header += ",";
    first = false;
    std::vector<std::uint8_t> bytes;
    header += "\"" + p.name + "\":{\"dtype\":\"";
    if (p.bf16) {
      header += "BF16";
      std::vector<std::uint16_t> h(p.data.size());
      boom_error* e = nullptr;
      const boom_status st =
          boom_f32_to_bf16(p.data.data(), h.data(), p.data.size(), &e);
      if (st != BOOM_OK) {
        check(false, "boom_f32_to_bf16 (fixture): " + err_text(e));
        return {};
      }
      bytes.resize(h.size() * 2);
      std::memcpy(bytes.data(), h.data(), bytes.size());
    } else {
      header += "F32";
      bytes.resize(p.data.size() * 4);
      std::memcpy(bytes.data(), p.data.data(), bytes.size());
    }
    header += "\",\"shape\":[";
    for (std::size_t i = 0; i < p.shape.size(); ++i) {
      if (i) header += ",";
      header += std::to_string(p.shape[i]);
    }
    const std::uint64_t start = payload.size();
    const std::uint64_t end = start + bytes.size();
    header += "],\"data_offsets\":[" + std::to_string(start) + "," +
              std::to_string(end) + "]}";
    payload.insert(payload.end(), bytes.begin(), bytes.end());
  }
  header += "}";
  std::vector<std::uint8_t> out;
  const std::uint64_t hlen = header.size();
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<std::uint8_t>((hlen >> (8 * i)) & 0xff));
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

bool run_executable(boom_executable* exe,
                    const std::vector<std::vector<float>>& inputs,
                    std::vector<std::vector<float>>* outputs,
                    std::string* why) {
  std::size_t nin = 0, nout = 0;
  boom_error* err = nullptr;
  if (boom_input_count(exe, &nin) != BOOM_OK ||
      boom_output_count(exe, &nout) != BOOM_OK) {
    *why = "count query failed";
    return false;
  }
  if (nin != inputs.size()) {
    *why = "input count mismatch: graph " + std::to_string(nin) +
           ", test " + std::to_string(inputs.size());
    return false;
  }
  std::vector<const void*> in_ptrs;
  std::vector<std::size_t> in_lens;
  for (const auto& in : inputs) {
    in_ptrs.push_back(in.data());
    in_lens.push_back(in.size() * sizeof(float));
  }
  std::vector<std::vector<float>> outs(nout);
  std::vector<void*> out_ptrs;
  std::vector<std::size_t> out_caps(nout, 0), out_lens(nout, 0);
  for (std::size_t i = 0; i < nout; ++i) {
    boom_dtype dt;
    int64_t rank = 0;
    const int64_t* dims = nullptr;
    std::uint64_t nb = 0;
    if (boom_output_info_at(exe, i, &dt, &rank, &dims, &nb) != BOOM_OK) {
      *why = "output info query failed";
      return false;
    }
    outs[i].resize(nb / sizeof(float));
    out_ptrs.push_back(outs[i].data());
    out_caps[i] = nb;
  }
  const boom_status st =
      boom_run_multi(exe, in_ptrs.data(), in_lens.data(), nin, out_ptrs.data(),
                     out_caps.data(), nout, out_lens.data(), &err);
  if (st != BOOM_OK) {
    *why = "run_multi: " + err_text(err);
    return false;
  }
  *outputs = std::move(outs);
  return true;
}

bool cpu_execute(const std::string& def, const std::string& map,
                 const std::vector<Param>& params,
                 const std::vector<std::vector<float>>& inputs,
                 std::vector<std::vector<float>>* outputs,
                 std::string* why) {
  boom_document* doc = nullptr;
  boom_error* err = nullptr;
  boom_status st = boom_model_def_expand(
      def.data(), def.size(), map.empty() ? nullptr : map.data(), map.size(),
      nullptr, &doc, &err);
  if (st != BOOM_OK) {
    *why = "expand: " + err_text(err);
    return false;
  }
  boom_executable* exe = nullptr;
  st = boom_compile(doc, "", &exe, &err);
  boom_document_free(doc);
  if (st != BOOM_OK) {
    *why = "cpu compile: " + err_text(err);
    return false;
  }
  for (const auto& p : params) {
    st = boom_bind_parameter(exe, p.name.c_str(), p.data.data(),
                             p.data.size() * sizeof(float), &err);
    if (st != BOOM_OK) {
      *why = "bind_parameter " + p.name + ": " + err_text(err);
      boom_executable_free(exe);
      return false;
    }
  }
  const bool ok = run_executable(exe, inputs, outputs, why);
  boom_executable_free(exe);
  return ok;
}

#ifdef BOOM_TEST_CUDA
bool cuda_execute(const std::string& def, const std::string& map,
                  const std::vector<Param>& params,
                  const std::vector<std::vector<float>>& inputs,
                  std::vector<std::vector<float>>* outputs, std::string* why) {
  boom_document* doc = nullptr;
  boom_error* err = nullptr;
  boom_status st = boom_model_def_expand(
      def.data(), def.size(), map.empty() ? nullptr : map.data(), map.size(),
      nullptr, &doc, &err);
  if (st != BOOM_OK) {
    *why = "expand: " + err_text(err);
    return false;
  }
  boom_executable* exe = nullptr;
  st = boom_compile_device_ex(doc, /*inference=*/1, &exe, &err);
  boom_document_free(doc);
  if (st != BOOM_OK) {
    *why = "device compile: " + err_text(err);
    return false;
  }

  const fs::path path =
      fs::temp_directory_path() /
      ("boom_model_def_ops_" + std::to_string(::getpid()) + ".safetensors");
  const auto blob = safetensors_blob(params);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(blob.data()),
            static_cast<std::streamsize>(blob.size()));
    if (!f) {
      *why = "cannot write safetensors fixture";
      boom_executable_free(exe);
      return false;
    }
  }

  boom_weights* weights = nullptr;
  st = boom_weights_open(path.c_str(), BOOM_WEIGHT_FORMAT_AUTO,
                         /*convert_to_f32=*/1, &weights, &err);
  if (st != BOOM_OK) {
    *why = "weights_open: " + err_text(err);
    std::error_code ec;
    fs::remove(path, ec);
    boom_executable_free(exe);
    return false;
  }
  // Every stored entry reports its original dtype, and the float32 view of a
  // BF16 entry is its round-to-nearest BF16 value widened back.
  for (const auto& p : params) {
    const char* dtype_name = nullptr;
    std::int64_t rank = 0;
    const std::int64_t* dims = nullptr;
    std::uint64_t nb = 0;
    st = boom_weights_tensor_info(weights, p.name.c_str(), &dtype_name, &rank,
                                  &dims, &nb, &err);
    if (st != BOOM_OK) {
      *why = "weights_tensor_info " + p.name + ": " + err_text(err);
      boom_weights_free(weights);
      std::error_code ec;
      fs::remove(path, ec);
      boom_executable_free(exe);
      return false;
    }
    const std::string want = p.bf16 ? "BF16" : "F32";
    if (!dtype_name || want != dtype_name) {
      *why = "stored dtype of " + p.name + " is not " + want;
      boom_weights_free(weights);
      std::error_code ec;
      fs::remove(path, ec);
      boom_executable_free(exe);
      return false;
    }
    const void* data = nullptr;
    std::uint64_t bytes = 0;
    st = boom_weights_data_f32(weights, p.name.c_str(), &data, &bytes, &err);
    if (st != BOOM_OK || bytes != p.data.size() * sizeof(float)) {
      *why = "weights_data_f32 " + p.name + ": " + err_text(err);
      boom_weights_free(weights);
      std::error_code ec;
      fs::remove(path, ec);
      boom_executable_free(exe);
      return false;
    }
    const float* f32 = static_cast<const float*>(data);
    for (std::size_t i = 0; i < p.data.size(); ++i) {
      if (std::fabs(f32[i] - p.data[i]) > 1e-6f) {
        *why = "converted BF16 value of " + p.name + " differs";
        boom_weights_free(weights);
        std::error_code ec;
        fs::remove(path, ec);
        boom_executable_free(exe);
        return false;
      }
    }
  }

  st = boom_executable_bind_weights(exe, weights, &err);
  if (st != BOOM_OK) {
    *why = "bind_weights: " + err_text(err);
    boom_weights_free(weights);
    std::error_code ec;
    fs::remove(path, ec);
    boom_executable_free(exe);
    return false;
  }
  boom_weights_free(weights);  // the executable keeps the store alive
  st = boom_executable_set_capture(exe, 0, &err);
  if (st != BOOM_OK) {
    *why = "set_capture: " + err_text(err);
    std::error_code ec;
    fs::remove(path, ec);
    boom_executable_free(exe);
    return false;
  }
  const bool ok = run_executable(exe, inputs, outputs, why);
  boom_executable_free(exe);
  std::error_code ec;
  fs::remove(path, ec);
  return ok;
}
#endif

// --- Independent double-precision references -------------------------------

std::vector<float> ref_conv2d(const std::vector<float>& x,
                              const std::vector<float>& w,
                              const std::vector<float>& bias, int B, int C,
                              int H, int W, int O, int kH, int kW, int Hout,
                              int Wout, int sH, int sW, int pH, int pW,
                              int dH, int dW, int groups) {
  const int cpg = C / groups;
  const int opg = O / groups;
  std::vector<float> out(static_cast<std::size_t>(B) * O * Hout * Wout, 0.0f);
  for (int b = 0; b < B; ++b)
    for (int o = 0; o < O; ++o) {
      const int c0 = (o / opg) * cpg;
      for (int oh = 0; oh < Hout; ++oh)
        for (int ow = 0; ow < Wout; ++ow) {
          double acc = 0.0;
          for (int c = 0; c < cpg; ++c)
            for (int kh = 0; kh < kH; ++kh) {
              const int ih = oh * sH - pH + kh * dH;
              if (ih < 0 || ih >= H) continue;
              for (int kw = 0; kw < kW; ++kw) {
                const int iw = ow * sW - pW + kw * dW;
                if (iw < 0 || iw >= W) continue;
                acc += double(x[((b * C + c0 + c) * H + ih) * W + iw]) *
                       double(w[((o * cpg + c) * kH + kh) * kW + kw]);
              }
            }
          acc += double(bias[o]);
          out[((b * O + o) * Hout + oh) * Wout + ow] = float(acc);
        }
    }
  return out;
}

std::vector<float> ref_conv_transpose2d(
    const std::vector<float>& x, const std::vector<float>& w,
    const std::vector<float>& bias, int B, int C, int H, int W, int O, int kH,
    int kW, int Hout, int Wout, int sH, int sW, int pH, int pW, int groups) {
  const int ipg = C / groups;
  const int opg = O / groups;
  std::vector<float> out(static_cast<std::size_t>(B) * O * Hout * Wout, 0.0f);
  for (int b = 0; b < B; ++b)
    for (int oc = 0; oc < O; ++oc) {
      const int g = oc / opg;
      const int ocg = oc % opg;
      for (int oh = 0; oh < Hout; ++oh)
        for (int ow = 0; ow < Wout; ++ow) {
          double acc = 0.0;
          for (int icl = 0; icl < ipg; ++icl) {
            const int ic = g * ipg + icl;
            for (int kh = 0; kh < kH; ++kh) {
              const int t = oh + pH - kh;
              if (t < 0 || t % sH != 0) continue;
              const int ih = t / sH;
              if (ih >= H) continue;
              for (int kw = 0; kw < kW; ++kw) {
                const int u = ow + pW - kw;
                if (u < 0 || u % sW != 0) continue;
                const int iw = u / sW;
                if (iw >= W) continue;
                acc += double(x[((b * C + ic) * H + ih) * W + iw]) *
                       double(w[((ic * opg + ocg) * kH + kh) * kW + kw]);
              }
            }
          }
          acc += double(bias[oc]);
          out[((b * O + oc) * Hout + oh) * Wout + ow] = float(acc);
        }
    }
  return out;
}

std::vector<float> ref_gdn(const std::vector<float>& qn,
                           const std::vector<float>& kn,
                           const std::vector<float>& v,
                           const std::vector<float>& beta_raw,
                           const std::vector<float>& a_raw,
                           const std::vector<float>& a_log,
                           const std::vector<float>& dt_bias, int T, int hk,
                           int hv, int dk, int dv) {
  std::vector<float> o(static_cast<std::size_t>(T) * hv * dv, 0.0f);
  const int repeat = hv / hk;
  const double scale = 1.0 / std::sqrt(double(dk));
  for (int h = 0; h < hv; ++h) {
    const int kh = h / repeat;
    std::vector<double> S(static_cast<std::size_t>(dk) * dv, 0.0);
    const double alog = std::exp(double(a_log[h]));
    const double dtb = double(dt_bias[h]);
    for (int t = 0; t < T; ++t) {
      const double z = double(a_raw[t * hv + h]) + dtb;
      const double softplus = z > 20.0 ? z : std::log1p(std::exp(z));
      const double decay = std::exp(-alog * softplus);
      const double beta = 1.0 / (1.0 + std::exp(-double(beta_raw[t * hv + h])));
      for (double& s : S) s *= decay;
      std::vector<double> kv(dv, 0.0);
      for (int d = 0; d < dv; ++d)
        for (int k = 0; k < dk; ++k)
          kv[d] += S[k * dv + d] * double(kn[t * hk * dk + kh * dk + k]);
      for (int d = 0; d < dv; ++d) {
        const double delta = (double(v[t * hv * dv + h * dv + d]) - kv[d]) * beta;
        for (int k = 0; k < dk; ++k)
          S[k * dv + d] += double(kn[t * hk * dk + kh * dk + k]) * delta;
      }
      for (int d = 0; d < dv; ++d) {
        double acc = 0.0;
        for (int k = 0; k < dk; ++k)
          acc += double(qn[t * hk * dk + kh * dk + k]) * S[k * dv + d] * scale;
        o[t * hv * dv + h * dv + d] = float(acc);
      }
    }
  }
  return o;
}

// --- Fixtures ---------------------------------------------------------------

void run_fixture(const std::string& label, const std::string& def,
                 const std::string& map, const std::vector<Param>& params,
                 const std::vector<std::vector<float>>& inputs,
                 const std::vector<float>& ref) {
  std::vector<std::vector<float>> outputs;
  std::string why;
  if (!cpu_execute(def, map, params, inputs, &outputs, &why)) {
    check(false, label + " cpu: " + why);
    return;
  }
  if (outputs.size() != 1) {
    check(false, label + ": expected one output");
    return;
  }
  const double cpu_err = max_abs_diff(outputs[0], ref);
  check(outputs[0].size() == ref.size(),
        label + ": CPU output size mismatch");
  check(cpu_err < 1e-4, label + ": CPU vs reference max_abs_err " +
                            std::to_string(cpu_err));
  std::cout << "  " << label << " cpu max_abs_err=" << cpu_err << "\n";

#ifdef BOOM_TEST_CUDA
  std::vector<std::vector<float>> cuda_out;
  if (!cuda_execute(def, map, params, inputs, &cuda_out, &why)) {
    check(false, label + " cuda: " + why);
    return;
  }
  if (cuda_out.size() != 1) {
    check(false, label + ": expected one CUDA output");
    return;
  }
  const double ref_err = max_abs_diff(cuda_out[0], ref);
  const double cpu_cuda = max_abs_diff(cuda_out[0], outputs[0]);
  check(ref_err < 1e-4, label + ": CUDA vs reference max_abs_err " +
                            std::to_string(ref_err));
  check(cpu_cuda < 1e-4, label + ": CPU vs CUDA max_abs_err " +
                             std::to_string(cpu_cuda));
  std::cout << "  " << label << " cuda max_abs_err=" << ref_err
            << " cpu_cuda=" << cpu_cuda << "\n";
#endif
}

void test_conv2d() {
  std::cout << "conv2d\n";
  std::uint64_t seed = 0x1234567820261230ull;
  const int B = 1, C = 4, H = 7, W = 6, O = 6, kH = 3, kW = 2;
  const int sH = 2, sW = 1, pH = 1, pW = 0, dH = 1, dW = 2, groups = 2;
  const int Hout = 4, Wout = 4;
  Param w{"blk.conv.weight", {std::uint64_t(O), std::uint64_t(C / groups),
                              std::uint64_t(kH), std::uint64_t(kW)},
          random_vec(O * (C / groups) * kH * kW, seed), true};
  w.data = bf16_round(w.data);
  Param b{"blk.conv.bias", {std::uint64_t(O)},
          random_vec(O, seed), false};
  std::vector<float> x = random_vec(B * C * H * W, seed);
  const std::string def =
      R"((model-def
  :version 1
  :name "conv2d-ops-test"
  :params ((B 1))
  :inputs ((x float32 (B 4 7 6)))
  :outputs ((y float32 (B 6 4 4)))
  :body ((conv2d x (weight "conv.w" float32 (6 2 3 2))
            (weight "conv.b" float32 (6))
            :stride (2 1) :padding (1 0) :dilation (1 2) :groups 2))))";
  const std::string map =
      "blk.conv.weight\tconv.w\nblk.conv.bias\tconv.b\n";
  const auto ref = ref_conv2d(x, w.data, b.data, B, C, H, W, O, kH, kW, Hout,
                              Wout, sH, sW, pH, pW, dH, dW, groups);
  run_fixture("conv2d", def, map, {w, b}, {x}, ref);
}

void test_conv_transpose2d() {
  std::cout << "conv_transpose2d\n";
  std::uint64_t seed = 0x9e3779b920261230ull;
  const int B = 1, C = 4, H = 5, W = 7, kH = 4, kW = 3, groups = 2;
  const int O = 3 * groups, sH = 2, sW = 2, pH = 1, pW = 1, oH = 1, oW = 1;
  const int Hout = 11, Wout = 14;
  Param w{"g.up.weight", {std::uint64_t(C), std::uint64_t(O / groups),
                          std::uint64_t(kH), std::uint64_t(kW)},
          random_vec(C * (O / groups) * kH * kW, seed), false};
  Param b{"g.up.bias", {std::uint64_t(O)}, random_vec(O, seed), false};
  std::vector<float> x = random_vec(B * C * H * W, seed);
  const std::string def =
      R"((model-def
  :version 1
  :name "conv-transpose2d-ops-test"
  :params ((B 1))
  :inputs ((x float32 (B 4 5 7)))
  :outputs ((y float32 (B 6 11 14)))
  :body ((conv_transpose2d x (weight "up.w" float32 (4 3 4 3))
            (weight "up.b" float32 (6))
            :stride (2 2) :padding (1 1) :output_padding (1 1) :groups 2))))";
  const std::string map = "g.up.weight\tup.w\ng.up.bias\tup.b\n";
  const auto ref = ref_conv_transpose2d(x, w.data, b.data, B, C, H, W, O, kH,
                                        kW, Hout, Wout, sH, sW, pH, pW, groups);
  (void)oH;
  (void)oW;
  run_fixture("conv_transpose2d", def, map, {w, b}, {x}, ref);
}

void test_gdn_recurrence() {
  std::cout << "gdn_recurrence\n";
  std::uint64_t seed = 0x5851f42d20261230ull;
  const int T = 5, hk = 2, hv = 4, dk = 8, dv = 4;
  std::vector<float> qn = random_vec(T * hk * dk, seed);
  std::vector<float> kn = random_vec(T * hk * dk, seed);
  std::vector<float> v = random_vec(T * hv * dv, seed);
  std::vector<float> beta_raw = random_vec(T * hv, seed);
  std::vector<float> a_raw = random_vec(T * hv, seed);
  Param a_log{"gdn.a_log", {std::uint64_t(hv)}, random_vec(hv, seed), true};
  a_log.data = bf16_round(a_log.data);
  Param dt_bias{"gdn.dt_bias", {std::uint64_t(hv)}, random_vec(hv, seed), true};
  dt_bias.data = bf16_round(dt_bias.data);
  const std::string def =
      R"((model-def
  :version 1
  :name "gdn-recurrence-ops-test"
  :params ((T 5))
  :inputs ((qn float32 (T 16))
           (kn float32 (T 16))
           (v float32 (T 16))
           (beta_raw float32 (T 4))
           (a_raw float32 (T 4)))
  :outputs ((y float32 (T 16)))
  :body ((gdn_recurrence qn kn v beta_raw a_raw
            (weight "gdn.a_log" float32 (4))
            (weight "gdn.dt_bias" float32 (4))
            :key_heads 2
            :value_heads 4
            :key_dim 8
            :value_dim 4))))";
  const auto ref =
      ref_gdn(qn, kn, v, beta_raw, a_raw, a_log.data, dt_bias.data, T, hk, hv,
              dk, dv);
  run_fixture("gdn_recurrence", def, {}, {a_log, dt_bias},
              {qn, kn, v, beta_raw, a_raw}, ref);
}

} // namespace

int main() {
  test_conv2d();
  test_conv_transpose2d();
  test_gdn_recurrence();
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_model_def_ops: all checks passed\n";
  return 0;
}
