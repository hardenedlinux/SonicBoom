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

// Shape and tensor-name derivation for the Wan2.2 causal 3D VAE. Shared by
// the host reference, the CUDA executor and the synthetic-weight test.

#include <sonicboom/model/wan_vae.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sonicboom::wan::vae_layout {

struct TensorSpec {
  std::string name;
  std::vector<int64_t> shape;
};

struct Network {
  int64_t z_dim = 0;
  int64_t enc_base = 0;
  int64_t dec_base = 0;
  int64_t nb = 0;  // number of encoder/decoder stages (len(dim_mult))
  int64_t num_res_blocks = 0;
  int64_t patch = 2;
  int64_t enc_ch_in = 0;   // 3 * patch * patch = 12
  int64_t enc_out_ch = 0;  // 2 * z_dim
  int64_t dec_out_ch = 0;  // 3 * patch * patch = 12
  std::vector<int64_t> dim_mult;
  std::vector<int64_t> enc_dims;  // nb + 1, [enc_base * u for u in [1]+dim_mult]
  std::vector<int64_t> dec_dims;  // nb + 1, [dec_base * u for u in
                                  //   [dim_mult.back()] + reversed(dim_mult)]
  std::vector<int32_t> t_down;    // nb encoder stage flags
  std::vector<int32_t> t_up;      // nb decoder stage flags
};

inline Network make_network(const WanVaeConfig& cfg) {
  Network n;
  n.z_dim = cfg.z_dim;
  n.enc_base = cfg.dim;
  n.dec_base = cfg.dec_dim;
  n.dim_mult = cfg.dim_mult;
  n.nb = static_cast<int64_t>(cfg.dim_mult.size());
  n.num_res_blocks = cfg.num_res_blocks;
  n.enc_ch_in = 3 * n.patch * n.patch;
  n.enc_out_ch = 2 * cfg.z_dim;
  n.dec_out_ch = 3 * n.patch * n.patch;
  n.enc_dims.reserve(n.nb + 1);
  n.enc_dims.push_back(cfg.dim);
  for (int64_t u : cfg.dim_mult) n.enc_dims.push_back(cfg.dim * u);
  n.dec_dims.reserve(n.nb + 1);
  n.dec_dims.push_back(cfg.dec_dim * cfg.dim_mult.back());
  for (auto it = cfg.dim_mult.rbegin(); it != cfg.dim_mult.rend(); ++it) {
    n.dec_dims.push_back(cfg.dec_dim * *it);
  }
  n.t_down.assign(n.nb, 0);
  for (size_t i = 0; i < cfg.temperal_downsample.size() && i < n.t_down.size();
       ++i) {
    n.t_down[i] = cfg.temperal_downsample[i] ? 1 : 0;
  }
  n.t_up.assign(n.nb, 0);
  const int64_t nt = static_cast<int64_t>(cfg.temperal_downsample.size());
  for (int64_t i = 0; i < n.nb; ++i) {
    if (i < nt) {
      n.t_up[i] = cfg.temperal_downsample[nt - 1 - i] ? 1 : 0;
    }
  }
  return n;
}

inline std::vector<TensorSpec> required_tensors(const Network& n) {
  std::vector<TensorSpec> t;
  auto add = [&](std::string name, std::vector<int64_t> shape) {
    t.push_back(TensorSpec{std::move(name), std::move(shape)});
  };
  auto add_residual = [&](const std::string& prefix, int64_t in_ch,
                          int64_t out_ch) {
    add(prefix + ".residual.0.gamma", {in_ch, 1, 1, 1});
    add(prefix + ".residual.2.weight", {out_ch, in_ch, 3, 3, 3});
    add(prefix + ".residual.2.bias", {out_ch});
    add(prefix + ".residual.3.gamma", {out_ch, 1, 1, 1});
    add(prefix + ".residual.6.weight", {out_ch, out_ch, 3, 3, 3});
    add(prefix + ".residual.6.bias", {out_ch});
    if (in_ch != out_ch) {
      add(prefix + ".shortcut.weight", {out_ch, in_ch, 1, 1, 1});
      add(prefix + ".shortcut.bias", {out_ch});
    }
  };
  auto add_attention = [&](const std::string& prefix, int64_t c) {
    add(prefix + ".norm.gamma", {c, 1, 1});
    add(prefix + ".to_qkv.weight", {3 * c, c, 1, 1});
    add(prefix + ".to_qkv.bias", {3 * c});
    add(prefix + ".proj.weight", {c, c, 1, 1});
    add(prefix + ".proj.bias", {c});
  };

  // Encoder.
  add("encoder.conv1.weight", {n.enc_dims[0], n.enc_ch_in, 3, 3, 3});
  add("encoder.conv1.bias", {n.enc_dims[0]});
  for (int64_t i = 0; i < n.nb; ++i) {
    const int64_t in = n.enc_dims[i];
    const int64_t out = n.enc_dims[i + 1];
    const bool down_flag = i != n.nb - 1;
    for (int64_t j = 0; j < n.num_res_blocks; ++j) {
      const int64_t rin = (j == 0) ? in : out;
      add_residual("encoder.downsamples." + std::to_string(i) + ".downsamples." +
                       std::to_string(j),
                   rin, out);
    }
    if (down_flag) {
      const std::string p = "encoder.downsamples." + std::to_string(i) +
                            ".downsamples." +
                            std::to_string(n.num_res_blocks);
      add(p + ".resample.1.weight", {out, out, 3, 3});
      add(p + ".resample.1.bias", {out});
      if (n.t_down[i]) {
        add(p + ".time_conv.weight", {out, out, 3, 1, 1});
        add(p + ".time_conv.bias", {out});
      }
    }
  }
  const int64_t emot = n.enc_dims[n.nb];
  add_residual("encoder.middle.0", emot, emot);
  add_attention("encoder.middle.1", emot);
  add_residual("encoder.middle.2", emot, emot);
  add("encoder.head.0.gamma", {emot, 1, 1, 1});
  add("encoder.head.2.weight", {n.enc_out_ch, emot, 3, 3, 3});
  add("encoder.head.2.bias", {n.enc_out_ch});

  // Top-level 1x1 convs: conv1 splits mu/log_var (2*z_dim), conv2 is the
  // decoder input projection (z_dim).
  add("conv1.weight", {n.enc_out_ch, n.enc_out_ch, 1, 1, 1});
  add("conv1.bias", {n.enc_out_ch});
  add("conv2.weight", {n.z_dim, n.z_dim, 1, 1, 1});
  add("conv2.bias", {n.z_dim});

  // Decoder.
  add("decoder.conv1.weight", {n.dec_dims[0], n.z_dim, 3, 3, 3});
  add("decoder.conv1.bias", {n.dec_dims[0]});
  const int64_t dmot = n.dec_dims[0];
  add_residual("decoder.middle.0", dmot, dmot);
  add_attention("decoder.middle.1", dmot);
  add_residual("decoder.middle.2", dmot, dmot);
  const int64_t mult = n.num_res_blocks + 1;
  for (int64_t i = 0; i < n.nb; ++i) {
    const int64_t in = n.dec_dims[i];
    const int64_t out = n.dec_dims[i + 1];
    const bool up_flag = i != n.nb - 1;
    for (int64_t j = 0; j < mult; ++j) {
      const int64_t rin = (j == 0) ? in : out;
      add_residual("decoder.upsamples." + std::to_string(i) + ".upsamples." +
                       std::to_string(j),
                   rin, out);
    }
    if (up_flag) {
      const std::string p = "decoder.upsamples." + std::to_string(i) +
                            ".upsamples." + std::to_string(mult);
      add(p + ".resample.1.weight", {out, out, 3, 3});
      add(p + ".resample.1.bias", {out});
      if (n.t_up[i]) {
        add(p + ".time_conv.weight", {2 * out, out, 3, 1, 1});
        add(p + ".time_conv.bias", {2 * out});
      }
    }
  }
  const int64_t dh = n.dec_dims[n.nb];
  add("decoder.head.0.gamma", {dh, 1, 1, 1});
  add("decoder.head.2.weight", {n.dec_out_ch, dh, 3, 3, 3});
  add("decoder.head.2.bias", {n.dec_out_ch});
  return t;
}

}  // namespace sonicboom::wan::vae_layout
