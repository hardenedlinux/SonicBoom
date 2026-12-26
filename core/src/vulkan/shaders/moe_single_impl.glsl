// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
// Format-specialized indexed MoE GEMV (one expert per token). MOE_FMT selects
// 3=Q8_0, 6=Q4_K, 7=Q5_K, 8=Q6_K at compile time.
#include "moe_common.glsl"

layout(local_size_x_id = 0) in;
layout(set = 0, binding = 0) readonly buffer W { uint w[]; };
layout(set = 0, binding = 1) readonly buffer X { vec4 xv[]; };
layout(set = 0, binding = 2) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 3) writeonly buffer O { float outv[]; };
layout(push_constant) uniform PC {
  uint n_out;
  uint n_in;
  uint M;
  uint bytes_per_expert;
  uint pad0;
  uint pad1;
  uint pad2;
  uint pad3;
} pc;

float x_at(uint gi) {
  vec4 v = xv[gi >> 2u];
  uint c = gi & 3u;
  if (c == 0u) return v.x;
  if (c == 1u) return v.y;
  if (c == 2u) return v.z;
  return v.w;
}

uint row_bytes_of(uint n_in) {
#if MOE_FMT == 3
  return ((n_in + 31u) >> 5u) * 34u;
#elif MOE_FMT == 6
  return ((n_in + 255u) >> 8u) * 144u;
#elif MOE_FMT == 7
  return ((n_in + 255u) >> 8u) * 176u;
#elif MOE_FMT == 8
  return ((n_in + 255u) >> 8u) * 210u;
#endif
}

#if MOE_FMT == 3
float scalar_weight(uint base, uint k) {
  uint blk = k >> 5u;
  uint sub = k & 31u;
  uint b = base + blk * 34u;
  float d = MOE_RDF16(w, b);
  return d * float(s8_from(MOE_RD8(w, b + 2u + sub)));
}
void accum_token(uint base, uint xrow, uint xstep, uint tid, uint lsize,
                 inout float acc) {
  uint units = xstep;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 3u;
    uint sub = u & 7u;
    uint b = base + blk * 34u;
    float d = MOE_RDF16(w, b);
    uint qw = MOE_RDEVEN32(w, b + 2u + (sub << 2u));
    vec4 wv = moe_q8_0_vec(qw, d);
    acc += dot(wv, xv[xrow + u]);
  }
}
#elif MOE_FMT == 6
float scalar_weight(uint base, uint k) {
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 144u;
  float d = MOE_RDF16(w, b);
  float dm = MOE_RDF16(w, b + 2u);
  uint g = lp >> 6u;
  uint r = lp & 63u;
  uint j = (g << 1u) + ((r >= 32u) ? 1u : 0u);
  uint hdr = b >> 2u;
  uint sc, mn;
  moe_k4_scale_min(w[hdr + 1u], w[hdr + 2u], w[hdr + 3u], j, sc, mn);
  uint qb = MOE_RD8(w, b + 16u + (g << 5u) + (r & 31u));
  uint nib = (r < 32u) ? (qb & 0xFu) : (qb >> 4u);
  return d * float(sc) * float(nib) - dm * float(mn);
}
void accum_token(uint base, uint xrow, uint xstep, uint tid, uint lsize,
                 inout float acc) {
  uint units = ((pc.n_in + 255u) >> 8u) * 32u;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 5u;
    uint word = u & 31u;
    uint g = word >> 3u;
    uint hdr = (base >> 2u) + blk * 36u;
    uint qw = w[hdr + 4u + word];
    vec4 wlo, whi;
    moe_q4k_pair(w[hdr], w[hdr + 1u], w[hdr + 2u], w[hdr + 3u], qw, g,
                 wlo, whi);
    uint klo4 = (blk << 6u) + (g << 4u) + (word & 7u);
    if (klo4 < xstep) acc += dot(wlo, xv[xrow + klo4]);
    uint khi4 = klo4 + 8u;
    if (khi4 < xstep) acc += dot(whi, xv[xrow + khi4]);
  }
}
#elif MOE_FMT == 7
float scalar_weight(uint base, uint k) {
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 176u;
  float d = MOE_RDF16(w, b);
  float dm = MOE_RDF16(w, b + 2u);
  uint g = lp >> 6u;
  uint r = lp & 63u;
  uint j = (g << 1u) + ((r >= 32u) ? 1u : 0u);
  uint hdr = b >> 2u;
  uint sc, mn;
  moe_k4_scale_min(w[hdr + 1u], w[hdr + 2u], w[hdr + 3u], j, sc, mn);
  uint qb = MOE_RD8(w, b + 48u + (g << 5u) + (r & 31u));
  uint qh = MOE_RD8(w, b + 16u + (r & 31u));
  uint bitpos = (g << 1u) + ((r >= 32u) ? 1u : 0u);
  uint nib = (r < 32u) ? (qb & 0xFu) : (qb >> 4u);
  float q = float(nib) + (((qh >> bitpos) & 1u) != 0u ? 16.0 : 0.0);
  return d * float(sc) * q - dm * float(mn);
}
void accum_token(uint base, uint xrow, uint xstep, uint tid, uint lsize,
                 inout float acc) {
  uint units = ((pc.n_in + 255u) >> 8u) * 32u;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 5u;
    uint word = u & 31u;
    uint g = word >> 3u;
    uint tw = word & 7u;
    uint hdr = (base >> 2u) + blk * 44u;
    uint qhw = w[hdr + 4u + tw];
    uint qw = w[hdr + 12u + word];
    vec4 wlo, whi;
    moe_q5k_pair(w[hdr], w[hdr + 1u], w[hdr + 2u], w[hdr + 3u], qhw, qw, g,
                 wlo, whi);
    uint klo4 = (blk << 6u) + (g << 4u) + tw;
    if (klo4 < xstep) acc += dot(wlo, xv[xrow + klo4]);
    uint khi4 = klo4 + 8u;
    if (khi4 < xstep) acc += dot(whi, xv[xrow + khi4]);
  }
}
#elif MOE_FMT == 8
float scalar_weight(uint base, uint k) {
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 210u;
  float d = MOE_RDF16(w, b + 208u);
  uint h = lp >> 7u;
  uint r = lp & 127u;
  uint qlbase = b + (h << 6u);
  uint qhbase = b + 128u + (h << 5u);
  uint sbase = b + 192u + (h << 3u);
  uint l = r & 31u;
  uint quarter = r >> 5u;
  uint ql_low = MOE_RD8(w, qlbase + l);
  uint ql_high = MOE_RD8(w, qlbase + l + 32u);
  uint qh = MOE_RD8(w, qhbase + l);
  uint q;
  if (quarter == 0u) {
    q = (ql_low & 0xFu) | (((qh >> 0u) & 3u) << 4u);
  } else if (quarter == 1u) {
    q = (ql_high & 0xFu) | (((qh >> 2u) & 3u) << 4u);
  } else if (quarter == 2u) {
    q = (ql_low >> 4u) | (((qh >> 4u) & 3u) << 4u);
  } else {
    q = (ql_high >> 4u) | (((qh >> 6u) & 3u) << 4u);
  }
  uint sidx = (quarter << 1u) + ((l >= 16u) ? 1u : 0u);
  int s = s8_from(MOE_RD8(w, sbase + sidx));
  return d * float(s) * float(int(q) - 32);
}
void accum_token(uint base, uint xrow, uint xstep, uint tid, uint lsize,
                 inout float acc) {
  uint units = xstep;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 6u;
    uint s = u & 63u;
    uint t = s & 7u;
    uint q = (s >> 3u) & 3u;
    uint h = s >> 5u;
    uint b = base + blk * 210u;
    float d = MOE_RDF16(w, b + 208u);
    uint qlw = MOE_RDEVEN32(w, b + (h << 6u) + ((q & 1u) << 5u) + (t << 2u));
    uint qhw = MOE_RDEVEN32(w, b + 128u + (h << 5u) + (t << 2u));
    uint sidx = (q << 1u) + ((t >= 4u) ? 1u : 0u);
    uint sbyte = MOE_RD8(w, b + 192u + (h << 3u) + sidx);
    vec4 wv = moe_q6k_vec(qlw, qhw, sbyte, d, q);
    acc += dot(wv, xv[xrow + u]);
  }
}
#endif

shared float s_sum[4][256];

void main() {
  uint row = gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x;
  if (row >= pc.n_out) return;
  uint tile_base = gl_WorkGroupID.y * 4u;
  uint tid = gl_LocalInvocationID.x;
  uint lsize = gl_WorkGroupSize.x;
  uint row_bytes = row_bytes_of(pc.n_in);
  float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
  if ((pc.n_in & 3u) != 0u) {
    uint base0 = (tile_base + 0u < pc.M)
                     ? ids[tile_base + 0u] * pc.bytes_per_expert + row * row_bytes
                     : 0u;
    uint base1 = (tile_base + 1u < pc.M)
                     ? ids[tile_base + 1u] * pc.bytes_per_expert + row * row_bytes
                     : 0u;
    uint base2 = (tile_base + 2u < pc.M)
                     ? ids[tile_base + 2u] * pc.bytes_per_expert + row * row_bytes
                     : 0u;
    uint base3 = (tile_base + 3u < pc.M)
                     ? ids[tile_base + 3u] * pc.bytes_per_expert + row * row_bytes
                     : 0u;
    bool v0 = tile_base + 0u < pc.M;
    bool v1 = tile_base + 1u < pc.M;
    bool v2 = tile_base + 2u < pc.M;
    bool v3 = tile_base + 3u < pc.M;
    for (uint k = tid; k < pc.n_in; k += lsize) {
      if (v0) a0 += scalar_weight(base0, k) *
                    x_at((tile_base + 0u) * pc.n_in + k);
      if (v1) a1 += scalar_weight(base1, k) *
                    x_at((tile_base + 1u) * pc.n_in + k);
      if (v2) a2 += scalar_weight(base2, k) *
                    x_at((tile_base + 2u) * pc.n_in + k);
      if (v3) a3 += scalar_weight(base3, k) *
                    x_at((tile_base + 3u) * pc.n_in + k);
    }
  } else {
    uint xstep = pc.n_in >> 2u;
    if (tile_base + 0u < pc.M) {
      uint b = ids[tile_base + 0u] * pc.bytes_per_expert + row * row_bytes;
      accum_token(b, (tile_base + 0u) * xstep, xstep, tid, lsize, a0);
    }
    if (tile_base + 1u < pc.M) {
      uint b = ids[tile_base + 1u] * pc.bytes_per_expert + row * row_bytes;
      accum_token(b, (tile_base + 1u) * xstep, xstep, tid, lsize, a1);
    }
    if (tile_base + 2u < pc.M) {
      uint b = ids[tile_base + 2u] * pc.bytes_per_expert + row * row_bytes;
      accum_token(b, (tile_base + 2u) * xstep, xstep, tid, lsize, a2);
    }
    if (tile_base + 3u < pc.M) {
      uint b = ids[tile_base + 3u] * pc.bytes_per_expert + row * row_bytes;
      accum_token(b, (tile_base + 3u) * xstep, xstep, tid, lsize, a3);
    }
  }
  a0 = subgroupAdd(a0);
  a1 = subgroupAdd(a1);
  a2 = subgroupAdd(a2);
  a3 = subgroupAdd(a3);
  uint sid = gl_SubgroupID;
  if (gl_SubgroupInvocationID == 0u) {
    s_sum[0][sid] = a0;
    s_sum[1][sid] = a1;
    s_sum[2][sid] = a2;
    s_sum[3][sid] = a3;
  }
  barrier();
  if (tid < 4u) {
    uint tok = tile_base + tid;
    if (tok < pc.M) {
      float total = 0.0;
      for (uint i = 0; i < uint(gl_NumSubgroups); ++i) total += s_sum[tid][i];
      outv[tok * pc.n_out + row] = total;
    }
  }
}
