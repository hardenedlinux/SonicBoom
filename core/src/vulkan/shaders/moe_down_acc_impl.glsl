// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
// Format-specialized MoE down projection with deterministic ascending-slot
// accumulation. MOE_FMT selects 3=Q8_0, 6=Q4_K, 7=Q5_K, 8=Q6_K at compile
// time.
#include "moe_common.glsl"

layout(local_size_x_id = 0) in;
layout(set = 0, binding = 0) readonly buffer W { uint w[]; };
layout(set = 0, binding = 1) readonly buffer H { vec4 hv[]; };
layout(set = 0, binding = 2) readonly buffer Weights { float weights[]; };
layout(set = 0, binding = 3) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 4) writeonly buffer O { float outv[]; };
layout(push_constant) uniform PC {
  uint n_out;
  uint n_in;
  uint M;
  uint n_used;
  uint format;
  uint bytes_per_expert;
  uint pad0;
  uint pad1;
} pc;

float h_at(uint gi) {
  vec4 v = hv[gi >> 2u];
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
void accum_slot(uint base, uint hrow, uint xstep, uint tid, uint lsize,
                inout float acc) {
  uint units = xstep;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 3u;
    uint sub = u & 7u;
    uint b = base + blk * 34u;
    float d = MOE_RDF16(w, b);
    uint qw = MOE_RDEVEN32(w, b + 2u + (sub << 2u));
    acc += dot(moe_q8_0_vec(qw, d), hv[hrow + u]);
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
void accum_slot(uint base, uint hrow, uint xstep, uint tid, uint lsize,
                inout float acc) {
  uint units = ((pc.n_in + 255u) >> 8u) * 32u;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 5u;
    uint word = u & 31u;
    uint g = word >> 3u;
    uint hdr = (base >> 2u) + blk * 36u;
    vec4 wlo, whi;
    moe_q4k_pair(w[hdr], w[hdr + 1u], w[hdr + 2u], w[hdr + 3u],
                 w[hdr + 4u + word], g, wlo, whi);
    uint klo4 = (blk << 6u) + (g << 4u) + (word & 7u);
    if (klo4 < xstep) acc += dot(wlo, hv[hrow + klo4]);
    uint khi4 = klo4 + 8u;
    if (khi4 < xstep) acc += dot(whi, hv[hrow + khi4]);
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
void accum_slot(uint base, uint hrow, uint xstep, uint tid, uint lsize,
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
    if (klo4 < xstep) acc += dot(wlo, hv[hrow + klo4]);
    uint khi4 = klo4 + 8u;
    if (khi4 < xstep) acc += dot(whi, hv[hrow + khi4]);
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
void accum_slot(uint base, uint hrow, uint xstep, uint tid, uint lsize,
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
    acc += dot(moe_q6k_vec(qlw, qhw, sbyte, d, q), hv[hrow + u]);
  }
}
#endif

shared float s_sum[256];

void main() {
  uint row = gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x;
  if (row >= pc.n_out) return;
  uint tok = gl_WorkGroupID.y;
  if (tok >= pc.M) return;
  uint tid = gl_LocalInvocationID.x;
  uint lsize = gl_WorkGroupSize.x;
  uint row_bytes = row_bytes_of(pc.n_in);
  uint xstep = pc.n_in >> 2u;
  float total = 0.0;
  for (uint sl = 0; sl < pc.n_used; ++sl) {
    uint slot = tok * pc.n_used + sl;
    uint eid = ids[slot];
    uint base = eid * pc.bytes_per_expert + row * row_bytes;
    float a = 0.0;
    if ((pc.n_in & 3u) != 0u) {
      uint hoff = slot * pc.n_in;
      for (uint k = tid; k < pc.n_in; k += lsize) {
        a += scalar_weight(base, k) * h_at(hoff + k);
      }
    } else {
      accum_slot(base, slot * xstep, xstep, tid, lsize, a);
    }
    a = subgroupAdd(a);
    uint sid = gl_SubgroupID;
    if (gl_SubgroupInvocationID == 0u) s_sum[sid] = a;
    barrier();
    if (tid == 0u) {
      float dot = 0.0;
      for (uint i = 0; i < uint(gl_NumSubgroups); ++i) dot += s_sum[i];
      total += weights[slot] * dot;
    }
    barrier();
  }
  if (tid == 0u) outv[tok * pc.n_out + row] = total;
}
