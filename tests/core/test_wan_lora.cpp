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

// Unit test for the Wan LoRA safetensors reader and offline F32 merge:
// synthetic F32 base weight + rank-4 LoRA factors, diffusers and Wan key
// mapping, alpha/rank and user scale, max_abs_diff < 1e-5.

#include <sonicboom/model/wan_lora.h>

#if defined(BOOM_TEST_CUDA)
#include "../../core/src/model/wan_dit_kernels.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

using namespace sonicboom::wan;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++g_failures;
  }
}

struct TensorBytes {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> values;
};

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<TensorBytes>& tensors) {
  std::string header = "{";
  uint64_t offset = 0;
  std::string body;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const TensorBytes& t = tensors[i];
    const uint64_t bytes = t.values.size() * sizeof(float);
    if (i) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s) header += ",";
      header += std::to_string(t.shape[s]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
    const auto* p = reinterpret_cast<const char*>(t.values.data());
    body.append(p, bytes);
  }
  header += "}";
  std::ofstream f(path, std::ios::binary);
  const uint64_t hlen = header.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(header.data(), std::streamsize(header.size()));
  f.write(body.data(), std::streamsize(body.size()));
}

}  // namespace

int main() {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("sb-wan-lora-test-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  const auto path = dir / "adapter.safetensors";

  constexpr uint64_t rows = 6, cols = 8, rank = 4;
  std::vector<float> down(rank * cols), up(rows * rank);
  for (uint64_t i = 0; i < down.size(); ++i)
    down[i] = 0.02f * float(int(i % 11) - 5);
  for (uint64_t i = 0; i < up.size(); ++i)
    up[i] = 0.03f * float(int((i * 3) % 7) - 3);

  // Second small adapter using Wan original names and lora_A/lora_B with no
  // alpha (default alpha = rank).
  constexpr uint64_t rows2 = 2, cols2 = 4, rank2 = 2;
  std::vector<float> down2(rank2 * cols2), up2(rows2 * rank2);
  for (uint64_t i = 0; i < down2.size(); ++i) down2[i] = 0.1f * float(i + 1);
  for (uint64_t i = 0; i < up2.size(); ++i) up2[i] = -0.05f * float(i + 2);

  write_safetensors(
      path,
      {
          {"diffusion_model.blocks.3.attn1.to_q.lora_down.weight",
           {rank, cols},
           down},
          {"diffusion_model.blocks.3.attn1.to_q.lora_up.weight",
           {rows, rank},
           up},
          {"diffusion_model.blocks.3.attn1.to_q.alpha", {1}, {8.0f}},
          {"transformer.blocks.1.self_attn.k.lora_A.weight",
           {rank2, cols2},
           down2},
          {"transformer.blocks.1.self_attn.k.lora_B.weight",
           {rows2, rank2},
           up2},
      });

  const float user_scale = 0.5f;
  auto loaded = load_wan_lora(path, user_scale);
  check(loaded.has_value(),
        "LoRA loads: " + (loaded ? std::string("ok") : loaded.error()));
  if (loaded) {
    const WanLoraAdapter& a = *loaded;
    check(a.tensors.size() == 2, "two mapped targets");
    const std::string qname = "blocks.3.self_attn.q.weight";
    const std::string kname = "blocks.1.self_attn.k.weight";
    check(a.tensors.count(qname) == 1, "diffusers key maps to " + qname);
    check(a.tensors.count(kname) == 1, "Wan key maps to " + kname);

    if (a.tensors.count(qname) == 1) {
      const WanLoraTensor& lt = a.tensors.at(qname);
      std::vector<float> weight(rows * cols);
      for (uint64_t i = 0; i < weight.size(); ++i)
        weight[i] = 0.1f * float(int(i % 13) - 6);
      std::vector<float> expected = weight;
      const double factor = double(user_scale) * 8.0 / double(rank);
      for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
          double acc = 0.0;
          for (uint64_t k = 0; k < rank; ++k)
            acc += double(up[r * rank + k]) * double(down[k * cols + c]);
          expected[r * cols + c] =
              static_cast<float>(double(expected[r * cols + c]) +
                                 factor * acc);
        }
      }
      wan_lora_apply(lt, weight.data(), rows, cols);
      double max_diff = 0.0;
      for (size_t i = 0; i < weight.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(double(weight[i]) -
                                                double(expected[i])));
      check(max_diff < 1e-5, "merge max_abs_diff < 1e-5 (got " +
                                  std::to_string(max_diff) + ")");
      check(lt.scale == double(user_scale) * 8.0 / double(rank),
            "scale is user_scale * alpha / rank");
    }
    if (a.tensors.count(kname) == 1) {
      const WanLoraTensor& lt = a.tensors.at(kname);
      check(lt.rank == rank2 && lt.rows == rows2 && lt.cols == cols2,
            "default alpha uses rank");
      check(std::fabs(lt.scale - double(user_scale)) < 1e-9,
            "default alpha/rank scale is user_scale");
    }
  }

#if defined(BOOM_TEST_CUDA)
  // Runtime low-rank LoRA on FP16 factors must match the offline-merged
  // weight forward: y = x @ W^T + scale * (x @ down^T) @ up^T.
  if (sonicboom::wan::cuda_dit::device_available()) {
    namespace cdit = sonicboom::wan::cuda_dit;
    std::vector<uint16_t> down_h, up_h;
    uint64_t rows_h = 0, cols_h = 0;
    uint32_t rank_h = 0;
    double scale_h = 1.0;
    const std::string qname = "blocks.3.self_attn.q.weight";
    auto visited = visit_wan_lora_half(
        path, user_scale,
        [&](std::string_view name, uint64_t r, uint64_t c, uint32_t k,
            double sc, std::span<const uint16_t> d,
            std::span<const uint16_t> u)
            -> std::expected<void, std::string> {
          if (name == qname) {
            down_h.assign(d.begin(), d.end());
            up_h.assign(u.begin(), u.end());
            rows_h = r;
            cols_h = c;
            rank_h = k;
            scale_h = sc;
          }
          return {};
        });
    check(visited.has_value() && *visited == 2,
          "streaming visitor sees both targets");
    constexpr long M = 5;
    const long R = long(rows), C = long(cols), K = long(rank);
    std::vector<float> xv(size_t(M * C)), wv(size_t(R * C)),
        base_y(size_t(M * R)), expected(size_t(M * R));
    for (size_t i = 0; i < xv.size(); ++i)
      xv[i] = 0.15f * float(int((i * 5) % 17) - 8);
    for (size_t i = 0; i < wv.size(); ++i)
      wv[i] = 0.07f * float(int((i * 7) % 19) - 9);
    for (long m = 0; m < M; ++m)
      for (long r = 0; r < R; ++r) {
        double acc = 0.0;
        for (long c = 0; c < C; ++c)
          acc += double(xv[size_t(m * C + c)]) * double(wv[size_t(r * C + c)]);
        base_y[size_t(m * R + r)] = float(acc);
        double delta = 0.0;
        for (long k = 0; k < K; ++k) {
          double t = 0.0;
          for (long c = 0; c < C; ++c)
            t += double(xv[size_t(m * C + c)]) *
                 double(down[size_t(k * C + c)]);
          delta += t * double(up[size_t(r * K + k)]);
        }
        expected[size_t(m * R + r)] =
            float(acc + scale_h * delta);
      }
    const size_t xb = xv.size() * sizeof(float),
                 yb = base_y.size() * sizeof(float),
                 tb = size_t(M * K) * sizeof(float),
                 db = down_h.size() * sizeof(uint16_t),
                 ub = up_h.size() * sizeof(uint16_t);
    void* dx = cdit::device_alloc(xb);
    void* dy = cdit::device_alloc(yb);
    void* dt = cdit::device_alloc(tb);
    void* dd = cdit::device_alloc(db);
    void* du = cdit::device_alloc(ub);
    bool rt_ok = dx && dy && dt && dd && du &&
                 cdit::upload(dx, xv.data(), xb) &&
                 cdit::upload(dy, base_y.data(), yb) &&
                 cdit::upload(dd, down_h.data(), db) &&
                 cdit::upload(du, up_h.data(), ub) &&
                 cdit::lora_down_f16(static_cast<const float*>(dx),
                                     static_cast<const uint16_t*>(dd),
                                     static_cast<float*>(dt), M, int(C),
                                     int(K)) &&
                 cdit::lora_up_add_f16(static_cast<const float*>(dt),
                                       static_cast<const uint16_t*>(du),
                                       static_cast<float*>(dy), M, int(R),
                                       int(K), float(scale_h));
    std::vector<float> got(size_t(M * R), 0.0f);
    rt_ok = rt_ok && cdit::download(got.data(), dy, yb);
    check(rt_ok, "runtime LoRA kernels run on device");
    double num = 0.0, den = 0.0;
    if (rt_ok) {
      for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(expected[i]);
        num += d * d;
        den += double(expected[i]) * double(expected[i]);
      }
    }
    const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : 0.0;
    check(rt_ok && rel_l2 < 1e-3,
          "runtime low-rank LoRA matches offline merged forward "
          "rel_l2=" + std::to_string(rel_l2));
    cdit::device_free(dx);
    cdit::device_free(dy);
    cdit::device_free(dt);
    cdit::device_free(dd);
    cdit::device_free(du);
  }
#endif

  // A lone factor is rejected.
  const auto bad_path = dir / "bad.safetensors";
  write_safetensors(bad_path, {{"blocks.0.self_attn.q.lora_down.weight",
                                {rank, cols},
                                down}});
  auto bad = load_wan_lora(bad_path, 1.0f);
  check(!bad.has_value(), "incomplete pair is rejected");

  std::filesystem::remove_all(dir);
  if (g_failures != 0) {
    std::cerr << "test_wan_lora: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_wan_lora: ok\n";
  return 0;
}
