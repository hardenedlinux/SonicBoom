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

#include "q8_1_cpu.h"

#include <sonicboom/thread_pool.h>

#include "ggml_derived/iq_tables.h"

#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define SB_Q8_1_AVX2 1
#endif

// CPU mirror of core/src/quant/mmvq_q8_1.cuh. Every expression below is the
// CUDA source's, translated one for one: the block layouts, the integer
// dp4a-equivalent dots, the per-lane slice index and block stride, the
// per-lane float accumulation order and the 32-lane shuffle-tree reduction.
// Contractions the CUDA compiler emits are written as explicit std::fmaf calls
// here (this file is compiled with -ffp-contract=off, so nothing else can
// fuse). Do not "simplify" an expression: the point of the file is that the
// sequence of IEEE operations is identical to the device kernel's.
//
// The Q4_K row has an AVX2 form below: eight warp lanes per register with their
// float sequences unchanged; only the exact integer dots are vectorized. It is
// dispatched at runtime (pre-AVX2 CPUs keep the scalar row) and validated
// bit-for-bit against the device entry by the CLO moe suite.

namespace sonicboom::quant::cpu {

namespace {

constexpr int QK_K = 256;
constexpr int QK8_1 = 32;

inline int ld_i32(const void* p) {
  int v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline uint16_t ld_u16(const void* p) {
  uint16_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
inline float half_at(const void* p) {
  _Float16 h;
  std::memcpy(&h, p, sizeof(h));
  return float(h);
}
// get_int_b2: two little-endian uint16 words.
inline int get_int_b2(const void* x, int i) {
  return int(ld_u16(static_cast<const uint8_t*>(x) + 4 * i)) |
         (int(ld_u16(static_cast<const uint8_t*>(x) + 4 * i + 2)) << 16);
}

inline int s8(int x, int sh) {
  return int(int8_t(uint8_t((unsigned(x) >> sh) & 0xff)));
}
// __dp4a: the exact sum of four signed byte products.
inline int dp4a(int a, int b, int c) {
  return c + s8(a, 0) * s8(b, 0) + s8(a, 8) * s8(b, 8) + s8(a, 16) * s8(b, 16) +
         s8(a, 24) * s8(b, 24);
}
// __vsub4: per-byte wrapping subtraction. The q3/q6 call sites keep every byte
// in a range where no wrap and no saturation can happen, so the plain byte
// difference is the intrinsic's value.
inline int vsub4(int a, int b) {
  int r = 0;
  for (int sh = 0; sh < 32; sh += 8)
    r |= int(uint8_t(s8(a, sh) - s8(b, sh))) << sh;
  return r;
}
// __vcmpne4(x, 0): 0xFF in each byte of x that is nonzero, 0 otherwise.
inline int vcmpne4(int x) {
  uint32_t r = 0;
  for (int sh = 0; sh < 32; sh += 8)
    if ((uint32_t(x) >> sh) & 0xffu) r |= 0xffu << sh;
  return int(r);
}
// unpack_ksigns: the 7-bit sign selector's 8th sign is the popcount parity.
inline uint32_t unpack_ksigns(uint8_t v) {
  const uint32_t p = uint32_t(__builtin_popcount(unsigned(v))) & 1u;
  const uint32_t s = uint32_t(v) ^ (p << 7);
  return s * 0x01010101u;
}

// --- per-slice dots, ported from mmvq_q8_1.cuh -----------------------------

float vec_dot_q3_K_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* qs = wb + 32;
  const uint8_t* hmask = wb;
  const uint8_t* scales = wb + 96;
  const float d = half_at(wb + 108);

  const int bq8_offset = 4 * (iqs / 8);
  const int scale_offset = (iqs & 8) | ((iqs >> 2) & 1);
  // The cooperative unpack's value for scale s = scale_offset + 2*i.
  int sc[4];
  for (int i = 0; i < 4; ++i) {
    const int s = scale_offset + 2 * i;
    sc[i] = ((scales[s & 7] >> (4 * (s >> 3))) & 0xF) |
            (((scales[8 + (s & 3)] >> (2 * (s >> 2))) & 3) << 4);
  }

  const int vl = get_int_b2(qs, iqs);
  const int vh = ~get_int_b2(hmask, iqs % 8) >> bq8_offset;

  int u[4];
  float d8[4];
  for (int i = 0; i < 4; ++i) {
    u[i] = ld_i32(yb[bq8_offset + i].qs + 4 * (iqs % 8));
    d8[i] = yb[bq8_offset + i].d;
  }

  float sumf = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int vil = (vl >> (2 * i)) & 0x03030303;
    const int vih = ((vh >> i) << 2) & 0x04040404;
    const int vi = vsub4(vil, vih);
    sumf = std::fmaf(d8[i], float(dp4a(vi, u[i], 0) * (sc[i] - 32)), sumf);
  }
  return d * sumf;
}

float vec_dot_q4_K_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* scales = wb + 4;
  const uint8_t* qs = wb + 16;
  const float d = half_at(wb + 0);
  const float dmin = half_at(wb + 2);

  int v[2];
  int u[4];
  float d8[2];

  const int bq8_offset = 2 * (iqs / 8);
  const uint8_t* q4 = qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
  v[0] = ld_i32(q4);
  v[1] = ld_i32(q4 + 16);

  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = ld_u16(scales + 2 * (jm + 0));
  const uint32_t s2 = ld_u16(scales + 2 * (jm + 2));
  const uint32_t s4 = ld_u16(scales + 2 * (jm + 4));
  const uint32_t hi = (uint32_t) - (int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                      ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                      ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  // The same bytes as the little-endian layout of aux, written explicitly so
  // the analyzer can prove where sc[] and m[] come from.
  const uint8_t sc[2] = {(uint8_t)(aux[0] & 0xff), (uint8_t)(aux[0] >> 8)};
  const uint8_t m[2] = {(uint8_t)(aux[1] & 0xff), (uint8_t)(aux[1] >> 8)};

  for (int i = 0; i < 2; ++i) {
    const Q8_1Block* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const uint8_t* q8 =
        reinterpret_cast<const uint8_t*>(bq8i->qs) + 4 * ((iqs / 2) % 4);
    u[2 * i + 0] = ld_i32(q8);
    u[2 * i + 1] = ld_i32(q8 + 16);
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 = dp4a(v1i, u[2 * i + 1], dp4a(v0i, u[2 * i + 0], 0));
    const int dot2 = dp4a(0x01010101, u[2 * i + 1],
                          dp4a(0x01010101, u[2 * i + 0], 0));
    sumf_d = std::fmaf(d8[i], float(dot1 * sc[i]), sumf_d);
    sumf_m = std::fmaf(d8[i], float(dot2 * m[i]), sumf_m);
  }
  return std::fmaf(d, sumf_d, -(dmin * sumf_m));
}

float vec_dot_q5_K_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* scales = wb + 4;
  const uint8_t* qh = wb + 16;
  const uint8_t* ql = wb + 48;
  const float d = half_at(wb + 0);
  const float dmin = half_at(wb + 2);

  int vl[2], vh[2];
  int u[4];
  float d8[2];

  const int bq8_offset = 2 * (iqs / 8);
  const uint8_t* ql32 = ql + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
  const uint8_t* qh32 = qh + 4 * ((iqs / 2) % 4);
  vl[0] = ld_i32(ql32);
  vl[1] = ld_i32(ql32 + 16);
  vh[0] = ld_i32(qh32) >> bq8_offset;
  vh[1] = ld_i32(qh32 + 16) >> bq8_offset;

  const int j = bq8_offset / 2;
  const int jm = j & 1;
  const uint32_t s0 = ld_u16(scales + 2 * (jm + 0));
  const uint32_t s2 = ld_u16(scales + 2 * (jm + 2));
  const uint32_t s4 = ld_u16(scales + 2 * (jm + 4));
  const uint32_t hi = (uint32_t) - (int32_t)(j >= 2);
  uint16_t aux[2];
  aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                      ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                      ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  // The same bytes as the little-endian layout of aux, written explicitly so
  // the analyzer can prove where sc[] and m[] come from.
  const uint8_t sc[2] = {(uint8_t)(aux[0] & 0xff), (uint8_t)(aux[0] >> 8)};
  const uint8_t m[2] = {(uint8_t)(aux[1] & 0xff), (uint8_t)(aux[1] >> 8)};

  for (int i = 0; i < 2; ++i) {
    const Q8_1Block* bq8i = yb + bq8_offset + i;
    d8[i] = bq8i->d;
    const uint8_t* q8 =
        reinterpret_cast<const uint8_t*>(bq8i->qs) + 4 * ((iqs / 2) % 4);
    u[2 * i + 0] = ld_i32(q8);
    u[2 * i + 1] = ld_i32(q8 + 16);
  }

  float sumf_d = 0.0f, sumf_m = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
    const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
    const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
    const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
    const int v0i = vl0i | vh0i;
    const int v1i = vl1i | vh1i;
    const int dot1 = dp4a(v0i, u[2 * i + 0], dp4a(v1i, u[2 * i + 1], 0));
    const int dot2 = dp4a(0x01010101, u[2 * i + 0],
                          dp4a(0x01010101, u[2 * i + 1], 0));
    sumf_d = std::fmaf(d8[i], float(dot1 * sc[i]), sumf_d);
    sumf_m = std::fmaf(d8[i], float(dot2 * m[i]), sumf_m);
  }
  return std::fmaf(d, sumf_d, -(dmin * sumf_m));
}

float vec_dot_q6_K_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
  const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
  const int vh_shift = 2 * ((iqs % 16) / 8);
  const int vl = get_int_b2(wb, iqs);
  const int vh = get_int_b2(wb + 128, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
  const int8_t* scales =
      reinterpret_cast<const int8_t*>(wb + 192) + scale_offset;
  const float d = half_at(wb + 208);
  int u[2];
  float d8[2];
  for (int i = 0; i < 2; ++i) {
    u[i] = ld_i32(yb[bq8_offset + 2 * i].qs + 4 * (iqs % 8));
    d8[i] = yb[bq8_offset + 2 * i].d;
  }
  float sum = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int ql = (vl >> (4 * i)) & 0x0F0F0F0F;
    const int qh = ((vh >> (4 * i)) << 4) & 0x30303030;
    const int q = vsub4(ql | qh, 0x20202020);
    sum = std::fmaf(d8[i], float(dp4a(q, u[i], 0) * scales[4 * i]), sum);
  }
  return d * sum;
}

// --- IQ q8_1 dot mirrors ---------------------------------------------------

float vec_dot_iq2_s_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* scales = wb + 74;

  const int qs_packed = get_int_b2(qs, iqs / 2);
  const uint8_t* qs_p = reinterpret_cast<const uint8_t*>(&qs_packed);
  const int qh_i = qh[iqs / 2];
  const int signs_packed_32 = get_int_b2(qs, 256 / 32 + iqs / 2);
  const uint8_t* signs_packed_8 =
      reinterpret_cast<const uint8_t*>(&signs_packed_32);

  const int ls0 = scales[iqs / 2] & 0x0F;
  const int ls1 = scales[iqs / 2] >> 4;

  int sumi0 = 0, sumi1 = 0;
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint64_t g =
        ggml_derived::iq2s_grid[qs_p[l0 / 2] | ((qh_i << (8 - l0)) & 0x300)];
    const int grid_pos0 = int(uint32_t(g));
    const int grid_pos1 = int(uint32_t(g >> 32));
    const uint8_t sb = signs_packed_8[l0 / 2];
    const int signs0 = vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21));
    const int signs1 = vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17));
    const int grid_l = vsub4(grid_pos0 ^ signs0, signs0);
    const int grid_h = vsub4(grid_pos1 ^ signs1, signs1);
    const int u0 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 0));
    const int u1 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 1));
    if (l0 < 4) {
      sumi0 = dp4a(grid_l, u0, sumi0);
      sumi0 = dp4a(grid_h, u1, sumi0);
    } else {
      sumi1 = dp4a(grid_l, u0, sumi1);
      sumi1 = dp4a(grid_h, u1, sumi1);
    }
  }
  const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
  const float d = half_at(wb) * yb[iqs / 2].d;
  return d * float(sumi);
}

float vec_dot_iq3_xxs_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* qs = wb + 2;
  const int q3_packed0 = get_int_b2(qs, iqs);
  const int q3_packed1 = get_int_b2(qs, iqs + 1);
  const uint8_t* q3_0 = reinterpret_cast<const uint8_t*>(&q3_packed0);
  const uint8_t* q3_1 = reinterpret_cast<const uint8_t*>(&q3_packed1);
  const uint32_t aux32 =
      uint32_t(get_int_b2(qs, 256 / 16 + iqs / 2));

  int sumi = 0;
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint32_t grid_pos_x =
        ggml_derived::iq3xxs_grid[(l0 < 4) ? q3_0[l0 + 0] : q3_1[l0 - 4 + 0]];
    const uint32_t grid_pos_y =
        ggml_derived::iq3xxs_grid[(l0 < 4) ? q3_0[l0 + 1] : q3_1[l0 - 4 + 1]];
    const uint32_t signs = unpack_ksigns(uint8_t(aux32 >> (7 * l0 / 2)));
    const int signs0 = vcmpne4(int(signs & 0x08040201u));
    const int grid_l = vsub4(int(grid_pos_x) ^ signs0, signs0);
    const int u0 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 0));
    const int signs1 = vcmpne4(int(signs & 0x80402010u));
    const int grid_h = vsub4(int(grid_pos_y) ^ signs1, signs1);
    const int u1 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 1));
    sumi = dp4a(grid_l, u0, sumi);
    sumi = dp4a(grid_h, u1, sumi);
  }
  const int ls = int(aux32 >> 28);
  sumi = (ls * sumi + sumi / 2) / 2;
  const float d = half_at(wb) * yb[iqs / 2].d;
  return d * float(sumi);
}

float vec_dot_iq3_s_q8_1(const uint8_t* wb, const Q8_1Block* yb, int iqs) {
  const uint8_t* qs = wb + 2;
  const uint8_t* qh = wb + 66;
  const uint8_t* signs = wb + 74;
  const uint8_t* scales = wb + 106;

  const int qs_packed0 = get_int_b2(qs, iqs + 0);
  const int qs_packed1 = get_int_b2(qs, iqs + 1);
  const uint8_t* qs_0 = reinterpret_cast<const uint8_t*>(&qs_packed0);
  const uint8_t* qs_1 = reinterpret_cast<const uint8_t*>(&qs_packed1);
  const int qh_i = qh[iqs / 2];
  const int signs_packed_32 = get_int_b2(signs, iqs / 2);
  const uint8_t* signs_packed_8 =
      reinterpret_cast<const uint8_t*>(&signs_packed_32);

  int sumi = 0;
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint8_t qidx0 = (l0 < 4) ? qs_0[l0 + 0] : qs_1[l0 - 4 + 0];
    const uint8_t qidx1 = (l0 < 4) ? qs_0[l0 + 1] : qs_1[l0 - 4 + 1];
    const uint32_t grid_pos_x =
        ggml_derived::iq3s_grid[qidx0 | ((qh_i << (8 - l0)) & 0x100)];
    const uint32_t grid_pos_y =
        ggml_derived::iq3s_grid[qidx1 | ((qh_i << (7 - l0)) & 0x100)];
    const uint8_t sb = signs_packed_8[l0 / 2];
    const int signs0 = vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21));
    const int signs1 = vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17));
    const int grid_l = vsub4(int(grid_pos_x) ^ signs0, signs0);
    const int grid_h = vsub4(int(grid_pos_y) ^ signs1, signs1);
    const int u0 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 0));
    const int u1 = ld_i32(yb[iqs / 2].qs + 4 * (l0 + 1));
    sumi = dp4a(grid_l, u0, sumi);
    sumi = dp4a(grid_h, u1, sumi);
  }
  sumi *= 1 + 2 * ((scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
  const float d = half_at(wb) * yb[iqs / 2].d;
  return d * float(sumi);
}

// --- warp-per-row mirror ---------------------------------------------------

// One row: lane l computes its slices and accumulates over the row's blocks in
// the kernel's lane-dependent stride; the 32 lane sums are then reduced by the
// __shfl_down tree, each step a single rounded add. `iqs_of_lane` is the
// kernel's slice mapping: `lane & 15` for Q3_K, `2 * (lane & 15)` for
// Q4_K/Q5_K, `2 * (lane & 7)` for the IQ formats.
template <typename Iqs, typename Dot>
float gemv_row(const uint8_t* wrow, int blocks_per_row, const Q8_1Block* xq,
               int block_bytes, Iqs iqs_of_lane, Dot dot, int lane_shift = 4,
               int block_step = 2) {
  float sum[32];
  for (int lane = 0; lane < 32; ++lane) {
    const int iqs = iqs_of_lane(lane);
    float s = 0.0f;
    for (int b = lane >> lane_shift; b < blocks_per_row; b += block_step)
      s += dot(wrow + size_t(b) * block_bytes,
               xq + size_t(b) * (QK_K / QK8_1), iqs);
    sum[lane] = s;
  }
  for (int o = 16; o > 0; o >>= 1)
    for (int l = 0; l < o; ++l) sum[l] = sum[l] + sum[l + o];
  return sum[0];
}

template <typename Iqs, typename Dot>
void gemv_rows(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
               float* dst, int rows, int block_bytes, Iqs iqs_of_lane,
               Dot dot, int lane_shift = 4, int block_step = 2) {
  const size_t row_bytes = size_t(blocks_per_row) * block_bytes;
  for (int row = 0; row < rows; ++row)
    dst[row] = gemv_row(w + size_t(row) * row_bytes, blocks_per_row, xq,
                        block_bytes, iqs_of_lane, dot, lane_shift, block_step);
}

int q3_iqs(int lane) { return lane & 15; }
int q4_iqs(int lane) { return 2 * (lane & 15); }
int q5_iqs(int lane) { return 2 * (lane & 15); }
int iq_iqs(int lane) { return 2 * (lane & 7); }

#if defined(SB_Q8_1_AVX2)

// AVX2 Q4_K row. The eight lanes of one 256-bit register are eight consecutive
// warp lanes; each keeps its own float accumulators and sees the blocks in its
// own `b = ib; b += 2` order, so every lane's sequence of IEEE operations is
// the scalar row's. Only the integer dp4a work is vectorized (maddubs is an
// exact unsigned-by-signed byte dot, madd a widening pair sum), and the lane
// sums are reduced by the same scalar tree afterwards.
//
// Within a register the lanes split 4/4: lanes 0..3 read the words at one
// 4-byte offset each of a 16-byte chunk, lanes 4..7 the matching words of a
// second chunk one super-block group further in. Both are contiguous, so each
// operand is two unaligned 128-bit loads joined by inserti128 — no gathers.
__attribute__((target("avx2,fma")))
inline __m256i mirror_dot4(__m256i a_u8, __m256i b_s8, __m256i ones16) {
  // a_u8 bytes are 0..15 (nibbles); b_s8 bytes are the q8_1 quants.
  return _mm256_madd_epi16(_mm256_maddubs_epi16(a_u8, b_s8), ones16);
}

__attribute__((target("avx2,fma")))
inline __m256i mirror_join(__m128i lo, __m128i hi) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

__attribute__((target("avx2,fma")))
inline __m256i mirror_u16x2(const uint8_t* lo, const uint8_t* hi) {
  return mirror_join(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo)),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi)));
}

__attribute__((target("avx2,fma")))
inline __m256i mirror_bcast8(int lo, int hi) {
  return mirror_join(_mm_set1_epi32(lo), _mm_set1_epi32(hi));
}

__attribute__((target("avx2,fma")))
inline __m256 mirror_bcastf8(float lo, float hi) {
  return _mm256_setr_ps(lo, lo, lo, lo, hi, hi, hi, hi);
}

__attribute__((target("avx2,fma")))
float gemv_row_q4_K_q8_1_avx2(const uint8_t* wrow, int blocks_per_row,
                              const Q8_1Block* xq) {
  const __m256i m4 = _mm256_set1_epi32(0x0F0F0F0F);
  const __m256i ones8 = _mm256_set1_epi32(0x01010101);
  const __m256i ones16 = _mm256_set1_epi16(1);
  float lane_sum[32];
  for (int g = 0; g < 4; ++g) {
    const int l0 = (8 * g) & 15;      // lane 0 of the register, within its warp
    const int ib = (8 * g) >> 4;      // its block parity
    const int j0 = l0 >> 2;           // first super-block group of the register
    const uint32_t him = j0 >= 2 ? 0xFFFFFFFFu : 0u;

    __m256 sum = _mm256_setzero_ps();
    for (int b = ib; b < blocks_per_row; b += 2) {
      const uint8_t* wb = wrow + size_t(b) * 144;
      const float d = half_at(wb + 0);
      const float dmin = half_at(wb + 2);
      const uint8_t* scb = wb + 4;
      // The 12 packed scales unpack into aux bytes; the register's two halves
      // need aux for jm = 0 and jm = 1.
      uint16_t aux[2][2];
      for (int jm = 0; jm < 2; ++jm) {
        const uint32_t s0 = ld_u16(scb + 2 * (jm + 0));
        const uint32_t s2 = ld_u16(scb + 2 * (jm + 2));
        const uint32_t s4 = ld_u16(scb + 2 * (jm + 4));
        aux[jm][0] = (uint16_t)(((s0 & 0x3f3f) & ~him) |
                                ((((s4 >> 0) & 0x0f0f) |
                                  ((s0 & 0xc0c0) >> 2)) &
                                 him));
        aux[jm][1] = (uint16_t)(((s2 & 0x3f3f) & ~him) |
                                ((((s4 >> 4) & 0x0f0f) |
                                  ((s2 & 0xc0c0) >> 2)) &
                                 him));
      }
      const __m256i sc0 =
          mirror_bcast8(aux[0][0] & 0xff, aux[1][0] & 0xff);
      const __m256i sc1 =
          mirror_bcast8(aux[0][0] >> 8, aux[1][0] >> 8);
      const __m256i m0 =
          mirror_bcast8(aux[0][1] & 0xff, aux[1][1] & 0xff);
      const __m256i m1 =
          mirror_bcast8(aux[0][1] >> 8, aux[1][1] >> 8);

      // Weight words: v[0] at qs + 16*bq8_offset + 4*(l&3), v[1] 16 bytes on.
      const uint8_t* wlo = wb + 16 + 32 * j0;   // lanes 0..3
      const uint8_t* whi = wb + 48 + 32 * j0;   // lanes 4..7
      const __m256i v0 = mirror_u16x2(wlo, whi);
      const __m256i v1 = mirror_u16x2(wlo + 16, whi + 16);
      // Activation words and the two q8 block scales the halves use.
      const uint8_t* yb8 =
          reinterpret_cast<const uint8_t*>(xq) + size_t(b) * 8 * sizeof(Q8_1Block);
      const uint8_t* ylo = yb8 + 72 * j0;       // block 2*j0 onward
      const uint8_t* yhi = yb8 + 72 * j0 + 72;  // block 2*(j0+1) onward
      const __m256i u0 = mirror_u16x2(ylo + 4, yhi + 4);
      const __m256i u1 = mirror_u16x2(ylo + 20, yhi + 20);
      const __m256i u2 = mirror_u16x2(ylo + 40, yhi + 40);
      const __m256i u3 = mirror_u16x2(ylo + 56, yhi + 56);
      const size_t yb = size_t(b) * 8;
      const __m256 d8a = mirror_bcastf8(xq[yb + 2 * j0].d,
                                        xq[yb + 2 * j0 + 2].d);
      const __m256 d8b = mirror_bcastf8(xq[yb + 2 * j0 + 1].d,
                                        xq[yb + 2 * j0 + 3].d);

      // i = 0: blocks bq8_offset + 0 of the activation.
      __m256i t1 = _mm256_add_epi32(
          mirror_dot4(_mm256_and_si256(v0, m4), u0, ones16),
          mirror_dot4(_mm256_and_si256(v1, m4), u1, ones16));
      __m256i t2 = _mm256_add_epi32(
          mirror_dot4(ones8, u0, ones16), mirror_dot4(ones8, u1, ones16));
      __m256 sumd = _mm256_fmadd_ps(
          d8a, _mm256_cvtepi32_ps(_mm256_mullo_epi32(t1, sc0)),
          _mm256_setzero_ps());
      __m256 summ = _mm256_fmadd_ps(
          d8a, _mm256_cvtepi32_ps(_mm256_mullo_epi32(t2, m0)),
          _mm256_setzero_ps());

      // i = 1: blocks bq8_offset + 1 of the activation.
      t1 = _mm256_add_epi32(
          mirror_dot4(_mm256_and_si256(_mm256_srli_epi32(v0, 4), m4), u2,
                      ones16),
          mirror_dot4(_mm256_and_si256(_mm256_srli_epi32(v1, 4), m4), u3,
                      ones16));
      t2 = _mm256_add_epi32(
          mirror_dot4(ones8, u2, ones16), mirror_dot4(ones8, u3, ones16));
      sumd = _mm256_fmadd_ps(
          d8b, _mm256_cvtepi32_ps(_mm256_mullo_epi32(t1, sc1)), sumd);
      summ = _mm256_fmadd_ps(
          d8b, _mm256_cvtepi32_ps(_mm256_mullo_epi32(t2, m1)), summ);

      // The block's return value, same contraction as the scalar row.
      const __m256 ret = _mm256_fmsub_ps(
          _mm256_set1_ps(d), sumd, _mm256_mul_ps(_mm256_set1_ps(dmin), summ));
      sum = _mm256_add_ps(sum, ret);
    }
    _mm256_storeu_ps(lane_sum + 8 * g, sum);
  }
  for (int o = 16; o > 0; o >>= 1)
    for (int l = 0; l < o; ++l) lane_sum[l] = lane_sum[l] + lane_sum[l + o];
  return lane_sum[0];
}

static bool mirror_avx2() {
  static const bool on = __builtin_cpu_supports("avx2") != 0;
  return on;
}
#endif  // SB_Q8_1_AVX2

}  // namespace

void quantize_q8_1(const float* x, Q8_1Block* y, int nblocks) {
  for (int ib = 0; ib < nblocks; ++ib) {
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l)
      amax = std::fmax(amax, std::fabs(x[ib * 32 + l]));
    const float d = amax / 127.0f;
    y[ib].d = d;
    for (int l = 0; l < 32; ++l)
      y[ib].qs[l] = (d == 0.0f) ? int8_t(0)
                                : int8_t(std::roundf(x[ib * 32 + l] / d));
  }
}

float gemv_row_q4_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq) {
#if defined(SB_Q8_1_AVX2)
  if (mirror_avx2())
    return gemv_row_q4_K_q8_1_avx2(wrow, blocks_per_row, xq);
#endif
  return gemv_row(wrow, blocks_per_row, xq, 144, q4_iqs, vec_dot_q4_K_q8_1);
}
float gemv_row_q5_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq) {
  return gemv_row(wrow, blocks_per_row, xq, 176, q5_iqs, vec_dot_q5_K_q8_1);
}
float gemv_row_q3_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq) {
  return gemv_row(wrow, blocks_per_row, xq, 110, q3_iqs, vec_dot_q3_K_q8_1);
}

float gemv_row_q6_K_q8_1(const uint8_t* wrow, int blocks_per_row,
                         const Q8_1Block* xq) {
  // Q6_K's q8_1 form uses every lane over every block (VDR = 1): lane l owns
  // slice iqs = l, in all blocks.
  float sum[32];
  for (int lane = 0; lane < 32; ++lane) {
    float s = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b)
      s += vec_dot_q6_K_q8_1(wrow + size_t(b) * 210,
                             xq + size_t(b) * (QK_K / QK8_1), lane);
    sum[lane] = s;
  }
  for (int o = 16; o > 0; o >>= 1)
    for (int l = 0; l < o; ++l) sum[l] = sum[l] + sum[l + o];
  return sum[0];
}

// The IQ q8_1 kernels use VDR = 2 with QI = 16: lane l owns slices
// iqs = 2 * (l & 7) and blocks b = (l >> 3), b += 4.
float gemv_row_iq3_xxs_q8_1(const uint8_t* wrow, int blocks_per_row,
                            const Q8_1Block* xq) {
  return gemv_row(wrow, blocks_per_row, xq, 98, iq_iqs, vec_dot_iq3_xxs_q8_1,
                  3, 4);
}
float gemv_row_iq3_s_q8_1(const uint8_t* wrow, int blocks_per_row,
                          const Q8_1Block* xq) {
  return gemv_row(wrow, blocks_per_row, xq, 110, iq_iqs, vec_dot_iq3_s_q8_1,
                  3, 4);
}
float gemv_row_iq2_s_q8_1(const uint8_t* wrow, int blocks_per_row,
                          const Q8_1Block* xq) {
  return gemv_row(wrow, blocks_per_row, xq, 82, iq_iqs, vec_dot_iq2_s_q8_1, 3,
                  4);
}

void gemv_q4_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows) {
  const size_t row_bytes = size_t(blocks_per_row) * 144;
  for (int row = 0; row < rows; ++row)
    dst[row] = gemv_row_q4_K_q8_1(w + size_t(row) * row_bytes, blocks_per_row,
                                  xq);
}
void gemv_q5_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows) {
  gemv_rows(w, blocks_per_row, xq, dst, rows, 176, q5_iqs,
            vec_dot_q5_K_q8_1);
}
void gemv_q3_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows) {
  gemv_rows(w, blocks_per_row, xq, dst, rows, 110, q3_iqs,
            vec_dot_q3_K_q8_1);
}
void gemv_q6_K_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                    float* dst, int rows) {
  const size_t row_bytes = size_t(blocks_per_row) * 210;
  for (int row = 0; row < rows; ++row)
    dst[row] = gemv_row_q6_K_q8_1(w + size_t(row) * row_bytes, blocks_per_row,
                                  xq);
}
void gemv_iq3_xxs_q8_1(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows) {
  gemv_rows(w, blocks_per_row, xq, dst, rows, 98, iq_iqs, vec_dot_iq3_xxs_q8_1,
            3, 4);
}
void gemv_iq3_s_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                     float* dst, int rows) {
  gemv_rows(w, blocks_per_row, xq, dst, rows, 110, iq_iqs, vec_dot_iq3_s_q8_1,
            3, 4);
}
void gemv_iq2_s_q8_1(const uint8_t* w, int blocks_per_row, const Q8_1Block* xq,
                     float* dst, int rows) {
  gemv_rows(w, blocks_per_row, xq, dst, rows, 82, iq_iqs, vec_dot_iq2_s_q8_1, 3,
            4);
}

void gemv_q4_K_q8_1_mt(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows,
                       int threads) {
  if (threads <= 1 || rows < threads * 4) {
    gemv_q4_K_q8_1(w, blocks_per_row, xq, dst, rows);
    return;
  }
  // Rows are independent: a fixed contiguous split per worker. Each worker's
  // row range starts at `b`, so both the weight rows and the outputs shift.
  const size_t row_bytes = size_t(blocks_per_row) * 144;
  ThreadPool::instance().parallel_for(0, uint64_t(rows), [&](uint64_t b,
                                                             uint64_t e) {
    gemv_q4_K_q8_1(w + size_t(b) * row_bytes, blocks_per_row, xq, dst + b,
                   int(e - b));
  });
}

void gemv_q6_K_q8_1_mt(const uint8_t* w, int blocks_per_row,
                       const Q8_1Block* xq, float* dst, int rows,
                       int threads) {
  if (threads <= 1 || rows < threads * 4) {
    gemv_q6_K_q8_1(w, blocks_per_row, xq, dst, rows);
    return;
  }
  const size_t row_bytes = size_t(blocks_per_row) * 210;
  ThreadPool::instance().parallel_for(0, uint64_t(rows), [&](uint64_t b,
                                                             uint64_t e) {
    gemv_q6_K_q8_1(w + size_t(b) * row_bytes, blocks_per_row, xq, dst + b,
                   int(e - b));
  });
}

}  // namespace sonicboom::quant::cpu
