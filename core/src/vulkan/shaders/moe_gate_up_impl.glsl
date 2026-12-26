// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
// Format-specialized MoE gate/up projection: gate and up share the same
// loaded x vector; Q4_K/Q5_K pairs decode a super-block pair once and reuse
// x across both matrices. MOE_FMT_G / MOE_FMT_U select 3=Q8_0, 6=Q4_K,
// 7=Q5_K, 8=Q6_K at compile time.
#include "moe_common.glsl"

layout(local_size_x_id = 0) in;
layout(set = 0, binding = 0) readonly buffer Wg { uint wg[]; };
layout(set = 0, binding = 1) readonly buffer Wu { uint wu[]; };
layout(set = 0, binding = 2) readonly buffer X { vec4 xv[]; };
layout(set = 0, binding = 3) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 4) writeonly buffer O { float outv[]; };
layout(push_constant) uniform PC {
  uint n_out;
  uint n_in;
  uint M;
  uint n_used;
  uint format_g;
  uint format_u;
  uint bytes_g;
  uint bytes_u;
} pc;

float x_at(uint gi) {
  vec4 v = xv[gi >> 2u];
  uint c = gi & 3u;
  if (c == 0u) return v.x;
  if (c == 1u) return v.y;
  if (c == 2u) return v.z;
  return v.w;
}

uint row_bytes_of(uint n_in, uint fmt) {
#if MOE_FMT_G == 3 || MOE_FMT_U == 3
  if (fmt == 3u) return ((n_in + 31u) >> 5u) * 34u;
#endif
#if MOE_FMT_G == 6 || MOE_FMT_U == 6
  if (fmt == 6u) return ((n_in + 255u) >> 8u) * 144u;
#endif
#if MOE_FMT_G == 7 || MOE_FMT_U == 7
  if (fmt == 7u) return ((n_in + 255u) >> 8u) * 176u;
#endif
#if MOE_FMT_G == 8 || MOE_FMT_U == 8
  if (fmt == 8u) return ((n_in + 255u) >> 8u) * 210u;
#endif
  return 0u;
}

// Scalar per-element weights for n_in % 4 != 0 fallback.
#define MOE_DEFINE_GU_SCALAR(B, PFX)                                          \
  float PFX##q8_0(uint base, uint k) {                                        \
    uint b = base + (k >> 5u) * 34u;                                          \
    return MOE_RDF16(B, b) *                                                 \
           float(s8_from(MOE_RD8(B, b + 2u + (k & 31u))));                    \
  }                                                                           \
  float PFX##q4_k(uint base, uint k) {                                        \
    uint b = base + (k >> 8u) * 144u;                                         \
    uint hdr = b >> 2u;                                                       \
    return moe_scalar_k4_from(                                                \
        (B)[hdr], (B)[hdr + 1u], (B)[hdr + 2u], (B)[hdr + 3u],                \
        MOE_RD8(B, b + 16u + (((k >> 6u) & 3u) << 5u) + (k & 31u)), 0u,       \
        (k >> 6u) & 3u, k & 63u);                                             \
  }                                                                           \
  float PFX##q5_k(uint base, uint k) {                                        \
    uint b = base + (k >> 8u) * 176u;                                         \
    uint hdr = b >> 2u;                                                       \
    uint lp = k & 255u;                                                       \
    uint g = lp >> 6u;                                                        \
    uint r = lp & 63u;                                                        \
    uint qh = MOE_RD8(B, b + 16u + (r & 31u));                                \
    uint qhb = (qh >> ((g << 1u) + ((r >= 32u) ? 1u : 0u))) & 1u;             \
    return moe_scalar_k4_from(                                                \
        (B)[hdr], (B)[hdr + 1u], (B)[hdr + 2u], (B)[hdr + 3u],                \
        MOE_RD8(B, b + 48u + (g << 5u) + (r & 31u)), qhb, g, r);              \
  }                                                                           \
  float PFX##q6_k(uint base, uint k) {                                        \
    uint b = base + (k >> 8u) * 210u;                                         \
    uint lp = k & 255u;                                                       \
    uint h = lp >> 7u;                                                        \
    uint r = lp & 127u;                                                       \
    uint l = r & 31u;                                                         \
    uint quarter = r >> 5u;                                                   \
    uint sidx = (quarter << 1u) + ((l >= 16u) ? 1u : 0u);                     \
    uint qb = b + (h << 6u);                                                  \
    uint shb = b + 128u + (h << 5u);                                          \
    return moe_scalar_q6_from(                                                \
        MOE_RD8(B, qb + l), MOE_RD8(B, qb + l + 32u),                         \
        MOE_RD8(B, shb + l),                                                  \
        MOE_RD8(B, b + 192u + (h << 3u) + sidx),                              \
        MOE_RDF16(B, b + 208u), quarter);                                     \
  }

MOE_DEFINE_GU_SCALAR(wg, sg_)
MOE_DEFINE_GU_SCALAR(wu, su_)

float scalar_g(uint base, uint k) {
#if MOE_FMT_G == 3
  return sg_q8_0(base, k);
#elif MOE_FMT_G == 6
  return sg_q4_k(base, k);
#elif MOE_FMT_G == 7
  return sg_q5_k(base, k);
#else
  return sg_q6_k(base, k);
#endif
}

float scalar_u(uint base, uint k) {
#if MOE_FMT_U == 3
  return su_q8_0(base, k);
#elif MOE_FMT_U == 6
  return su_q4_k(base, k);
#elif MOE_FMT_U == 7
  return su_q5_k(base, k);
#else
  return su_q6_k(base, k);
#endif
}

// Segment decoders for the general (cross-class / class-B) path.
#if MOE_FMT_G == 3
void decode_g_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 3u;
  uint sub = seg & 7u;
  uint b = base + blk * 34u;
  wv = moe_q8_0_vec(MOE_RDEVEN32(wg, b + 2u + (sub << 2u)),
                    MOE_RDF16(wg, b));
}
#elif MOE_FMT_G == 6
void decode_g_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint g = s >> 4u;
  uint tw = s & 7u;
  uint hi = (s >> 3u) & 1u;
  uint word = (g << 3u) + tw;
  uint hdr = (base >> 2u) + blk * 36u;
  moe_q4k_seg_from(wg[hdr], wg[hdr + 1u], wg[hdr + 2u], wg[hdr + 3u],
                   wg[hdr + 4u + word], g, hi, wv);
}
#elif MOE_FMT_G == 7
void decode_g_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint g = s >> 4u;
  uint tw = s & 7u;
  uint hi = (s >> 3u) & 1u;
  uint word = (g << 3u) + tw;
  uint hdr = (base >> 2u) + blk * 44u;
  moe_q5k_seg_from(wg[hdr], wg[hdr + 1u], wg[hdr + 2u], wg[hdr + 3u],
                   wg[hdr + 4u + tw], wg[hdr + 12u + word], g, hi, wv);
}
#else
void decode_g_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint t = s & 7u;
  uint q = (s >> 3u) & 3u;
  uint h = s >> 5u;
  uint b = base + blk * 210u;
  uint qlw = MOE_RDEVEN32(wg, b + (h << 6u) + ((q & 1u) << 5u) + (t << 2u));
  uint qhw = MOE_RDEVEN32(wg, b + 128u + (h << 5u) + (t << 2u));
  uint sidx = (q << 1u) + ((t >= 4u) ? 1u : 0u);
  uint sbyte = MOE_RD8(wg, b + 192u + (h << 3u) + sidx);
  wv = moe_q6k_vec(qlw, qhw, sbyte, MOE_RDF16(wg, b + 208u), q);
}
#endif

#if MOE_FMT_U == 3
void decode_u_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 3u;
  uint sub = seg & 7u;
  uint b = base + blk * 34u;
  wv = moe_q8_0_vec(MOE_RDEVEN32(wu, b + 2u + (sub << 2u)),
                    MOE_RDF16(wu, b));
}
#elif MOE_FMT_U == 6
void decode_u_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint g = s >> 4u;
  uint tw = s & 7u;
  uint hi = (s >> 3u) & 1u;
  uint word = (g << 3u) + tw;
  uint hdr = (base >> 2u) + blk * 36u;
  moe_q4k_seg_from(wu[hdr], wu[hdr + 1u], wu[hdr + 2u], wu[hdr + 3u],
                   wu[hdr + 4u + word], g, hi, wv);
}
#elif MOE_FMT_U == 7
void decode_u_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint g = s >> 4u;
  uint tw = s & 7u;
  uint hi = (s >> 3u) & 1u;
  uint word = (g << 3u) + tw;
  uint hdr = (base >> 2u) + blk * 44u;
  moe_q5k_seg_from(wu[hdr], wu[hdr + 1u], wu[hdr + 2u], wu[hdr + 3u],
                   wu[hdr + 4u + tw], wu[hdr + 12u + word], g, hi, wv);
}
#else
void decode_u_seg(uint base, uint seg, out vec4 wv) {
  uint blk = seg >> 6u;
  uint s = seg & 63u;
  uint t = s & 7u;
  uint q = (s >> 3u) & 3u;
  uint h = s >> 5u;
  uint b = base + blk * 210u;
  uint qlw = MOE_RDEVEN32(wu, b + (h << 6u) + ((q & 1u) << 5u) + (t << 2u));
  uint qhw = MOE_RDEVEN32(wu, b + 128u + (h << 5u) + (t << 2u));
  uint sidx = (q << 1u) + ((t >= 4u) ? 1u : 0u);
  uint sbyte = MOE_RD8(wu, b + 192u + (h << 3u) + sidx);
  wv = moe_q6k_vec(qlw, qhw, sbyte, MOE_RDF16(wu, b + 208u), q);
}
#endif

#define MOE_G_CLASS_A ((MOE_FMT_G == 6) || (MOE_FMT_G == 7))
#define MOE_U_CLASS_A ((MOE_FMT_U == 6) || (MOE_FMT_U == 7))

shared float s_g[4][256];
shared float s_u[4][256];

void accum_gate_up(uint base_g, uint base_u, uint xrow, uint xstep,
                   uint tid, uint lsize, inout float gacc, inout float uacc) {
#if MOE_G_CLASS_A && MOE_U_CLASS_A
  uint units = ((pc.n_in + 255u) >> 8u) * 32u;
  for (uint u = tid; u < units; u += lsize) {
    uint blk = u >> 5u;
    uint word = u & 31u;
    uint g = word >> 3u;
    uint tw = word & 7u;
    vec4 glo, ghi, ulo, uhi;
#if MOE_FMT_G == 6
    uint hd_g = (base_g >> 2u) + blk * 36u;
    moe_q4k_pair(wg[hd_g], wg[hd_g + 1u], wg[hd_g + 2u], wg[hd_g + 3u],
                 wg[hd_g + 4u + word], g, glo, ghi);
#else
    uint hd_g = (base_g >> 2u) + blk * 44u;
    moe_q5k_pair(wg[hd_g], wg[hd_g + 1u], wg[hd_g + 2u], wg[hd_g + 3u],
                 wg[hd_g + 4u + tw], wg[hd_g + 12u + word], g, glo, ghi);
#endif
#if MOE_FMT_U == 6
    uint hd_u = (base_u >> 2u) + blk * 36u;
    moe_q4k_pair(wu[hd_u], wu[hd_u + 1u], wu[hd_u + 2u], wu[hd_u + 3u],
                 wu[hd_u + 4u + word], g, ulo, uhi);
#else
    uint hd_u = (base_u >> 2u) + blk * 44u;
    moe_q5k_pair(wu[hd_u], wu[hd_u + 1u], wu[hd_u + 2u], wu[hd_u + 3u],
                 wu[hd_u + 4u + tw], wu[hd_u + 12u + word], g, ulo, uhi);
#endif
    uint klo4 = (blk << 6u) + (g << 4u) + tw;
    if (klo4 < xstep) {
      vec4 xv0 = xv[xrow + klo4];
      gacc += dot(glo, xv0);
      uacc += dot(ulo, xv0);
    }
    uint khi4 = klo4 + 8u;
    if (khi4 < xstep) {
      vec4 xv1 = xv[xrow + khi4];
      gacc += dot(ghi, xv1);
      uacc += dot(uhi, xv1);
    }
  }
#else
  for (uint u = tid; u < xstep; u += lsize) {
    vec4 gv, uv;
    decode_g_seg(base_g, u, gv);
    decode_u_seg(base_u, u, uv);
    vec4 x0 = xv[xrow + u];
    gacc += dot(gv, x0);
    uacc += dot(uv, x0);
  }
#endif
}

void main() {
  uint row = gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x;
  if (row >= pc.n_out) return;
  uint total_slots = pc.M * pc.n_used;
  uint tile_base = gl_WorkGroupID.y * 4u;
  uint tid = gl_LocalInvocationID.x;
  uint lsize = gl_WorkGroupSize.x;
  bool v0 = tile_base + 0u < total_slots;
  bool v1 = tile_base + 1u < total_slots;
  bool v2 = tile_base + 2u < total_slots;
  bool v3 = tile_base + 3u < total_slots;
  uint row_bytes_g = row_bytes_of(pc.n_in, pc.format_g);
  uint row_bytes_u = row_bytes_of(pc.n_in, pc.format_u);
  uint bg0 = 0, bg1 = 0, bg2 = 0, bg3 = 0;
  uint bu0 = 0, bu1 = 0, bu2 = 0, bu3 = 0;
  uint tok0 = 0, tok1 = 0, tok2 = 0, tok3 = 0;
  if (v0) {
    uint s = tile_base + 0u;
    uint eid = ids[s];
    tok0 = s / pc.n_used;
    bg0 = eid * pc.bytes_g + row * row_bytes_g;
    bu0 = eid * pc.bytes_u + row * row_bytes_u;
  }
  if (v1) {
    uint s = tile_base + 1u;
    uint eid = ids[s];
    tok1 = s / pc.n_used;
    bg1 = eid * pc.bytes_g + row * row_bytes_g;
    bu1 = eid * pc.bytes_u + row * row_bytes_u;
  }
  if (v2) {
    uint s = tile_base + 2u;
    uint eid = ids[s];
    tok2 = s / pc.n_used;
    bg2 = eid * pc.bytes_g + row * row_bytes_g;
    bu2 = eid * pc.bytes_u + row * row_bytes_u;
  }
  if (v3) {
    uint s = tile_base + 3u;
    uint eid = ids[s];
    tok3 = s / pc.n_used;
    bg3 = eid * pc.bytes_g + row * row_bytes_g;
    bu3 = eid * pc.bytes_u + row * row_bytes_u;
  }
  float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
  float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
  if ((pc.n_in & 3u) != 0u) {
    for (uint k = tid; k < pc.n_in; k += lsize) {
      if (v0) {
        float xv0 = x_at(tok0 * pc.n_in + k);
        g0 += scalar_g(bg0, k) * xv0;
        u0 += scalar_u(bu0, k) * xv0;
      }
      if (v1) {
        float xv1 = x_at(tok1 * pc.n_in + k);
        g1 += scalar_g(bg1, k) * xv1;
        u1 += scalar_u(bu1, k) * xv1;
      }
      if (v2) {
        float xv2 = x_at(tok2 * pc.n_in + k);
        g2 += scalar_g(bg2, k) * xv2;
        u2 += scalar_u(bu2, k) * xv2;
      }
      if (v3) {
        float xv3 = x_at(tok3 * pc.n_in + k);
        g3 += scalar_g(bg3, k) * xv3;
        u3 += scalar_u(bu3, k) * xv3;
      }
    }
  } else {
    uint xstep = pc.n_in >> 2u;
    if (v0) accum_gate_up(bg0, bu0, tok0 * xstep, xstep, tid, lsize, g0, u0);
    if (v1) accum_gate_up(bg1, bu1, tok1 * xstep, xstep, tid, lsize, g1, u1);
    if (v2) accum_gate_up(bg2, bu2, tok2 * xstep, xstep, tid, lsize, g2, u2);
    if (v3) accum_gate_up(bg3, bu3, tok3 * xstep, xstep, tid, lsize, g3, u3);
  }
  g0 = subgroupAdd(g0); g1 = subgroupAdd(g1);
  g2 = subgroupAdd(g2); g3 = subgroupAdd(g3);
  u0 = subgroupAdd(u0); u1 = subgroupAdd(u1);
  u2 = subgroupAdd(u2); u3 = subgroupAdd(u3);
  uint sid = gl_SubgroupID;
  if (gl_SubgroupInvocationID == 0u) {
    s_g[0][sid] = g0; s_g[1][sid] = g1;
    s_g[2][sid] = g2; s_g[3][sid] = g3;
    s_u[0][sid] = u0; s_u[1][sid] = u1;
    s_u[2][sid] = u2; s_u[3][sid] = u3;
  }
  barrier();
  if (tid < 4u) {
    uint s = tile_base + tid;
    if (s < total_slots) {
      float tg = 0.0;
      float tu = 0.0;
      for (uint i = 0; i < uint(gl_NumSubgroups); ++i) {
        tg += s_g[tid][i];
        tu += s_u[tid][i];
      }
      outv[s * pc.n_out + row] = (tg / (1.0 + exp(-tg))) * tu;
    }
  }
}
