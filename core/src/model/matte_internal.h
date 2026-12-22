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

// Internal weight layout shared by the BiRefNet_lite CPU reference forward
// (matte.cpp) and the CUDA backend (matte_kernels.cu). Layer 2: plain C++
// types only, no device headers.

#include <cstdint>
#include <string>
#include <vector>

namespace sonicboom::matte::detail {

enum Act : int { ACT_NONE = 0, ACT_RELU = 1, ACT_SIGMOID = 2, ACT_GELU = 3 };

struct ConvW {
  int cout = 0;
  int cin = 0;
  int kh = 0;
  int kw = 0;
  int stride = 1;
  int pad = 0;
  int act = ACT_NONE;
  std::vector<float> w;  // [cout][cin][kh][kw], BN folded
  std::vector<float> b;  // [cout] (may be empty when no bias)
};

struct LinearW {
  int out = 0;
  int in = 0;
  int act = ACT_NONE;
  std::vector<float> w;  // [out][in]
  std::vector<float> b;  // [out] (may be empty when no bias)
};

struct NormW {
  int dim = 0;
  std::vector<float> g;
  std::vector<float> b;
};

struct AttnW {
  int heads = 0;
  LinearW qkv;   // in=dim, out=3*dim
  LinearW proj;  // in=dim, out=dim
  std::vector<float> rel_bias;  // [169][heads]
};

struct BlockW {
  int shift = 0;
  NormW n1, n2;
  AttnW attn;
  LinearW fc1, fc2;
};

struct StageW {
  int dim = 0;
  int heads = 0;
  int depth = 0;
  std::vector<BlockW> blocks;
  NormW out_norm;
  bool has_down = false;
  NormW down_norm;        // dim 4*dim
  LinearW down_reduction; // out 2*dim, in 4*dim, no bias
};

struct DeformW {
  int kernel = 1;
  ConvW regular;  // folded BN, bias from BN, act ReLU
  ConvW offset;   // 2*k*k out
  ConvW mod;      // k*k out, act none (2*sigmoid after)
};

struct ASPPW {
  // [0] aspp1 (k=1), [1..3] aspp_deforms (k=1,3,7)
  DeformW deform[4];
  int global_out = 256;
  int global_in = 64;
  std::vector<float> global_w;  // [256*64] row-major out,in, BN folded
  std::vector<float> global_b;  // [256]
  ConvW conv1;                  // 1280 -> 64, 1x1, BN folded, ReLU
};

struct DecBlkW {
  ConvW conv_in;   // 3x3, folded BN, ReLU
  ASPPW aspp;
  ConvW conv_out;  // 3x3, folded BN, no activation
};

struct SimpleW {
  ConvW conv1;
  ConvW conv_out;
};

struct GdtW {
  ConvW conv;  // C -> 16, 3x3, BN folded, ReLU
  ConvW attn;  // 16 -> 1, 1x1, sigmoid
};

struct MatteWeights {
  int input_size = 1024;
  int stage_dims[4] = {96, 192, 384, 768};
  int stage_heads[4] = {3, 6, 12, 24};
  int stage_depths[4] = {2, 2, 6, 2};
  std::vector<int32_t> rel_index;  // [49*49]

  ConvW patch_proj;  // 3 -> 96, k=4, stride=4
  NormW patch_norm;  // 96
  StageW stages[4];

  DecBlkW squeeze;    // 2880 -> 1536
  DecBlkW dec[4];     // [0]=decoder_block4 (1728->768), [3]=decoder_block1 (240->96)
  ConvW lateral[3];   // lateral_block4 (768), lateral_block3 (384), lateral_block2 (192)
  SimpleW ipt[5];     // [0]=ipt_blk5 (3072->192), ... [4]=ipt_blk1 (3->24)
  GdtW gdt[3];        // [0]=gdt_4, [1]=gdt_3, [2]=gdt_2
  ConvW conv_out1;    // 120 -> 1, 1x1
  int64_t total_weight_floats = 0;
};

template <typename Fn>
void for_each_weight_vector(const MatteWeights& mw, Fn&& fn) {
  auto conv = [&](const ConvW& c) {
    fn(c.w);
    fn(c.b);
  };
  auto lin = [&](const LinearW& l) {
    fn(l.w);
    fn(l.b);
  };
  auto norm = [&](const NormW& n) {
    fn(n.g);
    fn(n.b);
  };
  auto aspp = [&](const ASPPW& a) {
    for (int i = 0; i < 4; ++i) {
      conv(a.deform[i].regular);
      conv(a.deform[i].offset);
      conv(a.deform[i].mod);
    }
    fn(a.global_w);
    fn(a.global_b);
    conv(a.conv1);
  };
  auto dec = [&](const DecBlkW& d) {
    conv(d.conv_in);
    aspp(d.aspp);
    conv(d.conv_out);
  };
  fn(mw.rel_index);
  conv(mw.patch_proj);
  norm(mw.patch_norm);
  for (int s = 0; s < 4; ++s) {
    const StageW& st = mw.stages[s];
    for (const BlockW& b : st.blocks) {
      norm(b.n1);
      norm(b.n2);
      lin(b.attn.qkv);
      lin(b.attn.proj);
      fn(b.attn.rel_bias);
      lin(b.fc1);
      lin(b.fc2);
    }
    norm(st.out_norm);
    norm(st.down_norm);
    lin(st.down_reduction);
  }
  dec(mw.squeeze);
  for (int i = 0; i < 4; ++i) dec(mw.dec[i]);
  for (int i = 0; i < 3; ++i) conv(mw.lateral[i]);
  for (int i = 0; i < 5; ++i) {
    conv(mw.ipt[i].conv1);
    conv(mw.ipt[i].conv_out);
  }
  for (int i = 0; i < 3; ++i) {
    conv(mw.gdt[i].conv);
    conv(mw.gdt[i].attn);
  }
  conv(mw.conv_out1);
}

// Load BiRefNet_lite weights (folded BatchNorm, f32) from `dir`.
bool load_matte_weights(const std::string& dir, int input_size,
                        MatteWeights* out, std::string* err);

// CPU reference forward: input is normalized NCHW [3,S,S], output is the
// sigmoid alpha mask [S,S] row-major.
bool matte_forward_cpu(const MatteWeights& mw, const float* input_nchw,
                       int size, std::vector<float>* out_alpha,
                       std::string* err);

}  // namespace sonicboom::matte::detail

// CUDA backend interface (implemented in matte_kernels.cu, compiled only when
// SONICBOOM_USE_CUDA is ON). Kept in a separate header so the CPU-only build
// never sees CUDA declarations.
