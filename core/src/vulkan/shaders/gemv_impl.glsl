// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
// Shared dense GEMV implementation for all weight formats. Each gemv_*.comp
// defines GEMV_FMT and includes this file. Portable Vulkan 1.2: dynamic
// subgroup size, standard aligned word reads, no width-specific assumptions.
//
// Two execution layouts share the format decoders:
// - decode (default): one workgroup computes up to 4 output rows for one token,
//   loading each activation vector once and reusing it across the rows.
// - tile (GEMV_TILE): one workgroup computes one output row for up to 4 tokens,
//   decoding each weight block once and reusing it across the tokens.

layout(local_size_x_id = 0) in;
layout(set = 0, binding = 0) readonly buffer W { uint w[]; };
layout(set = 0, binding = 1) readonly buffer W4 { uvec4 w4[]; };
layout(set = 0, binding = 2) readonly buffer X { vec4 xv[]; };
layout(set = 0, binding = 3) writeonly buffer O { float outv[]; };
layout(set = 0, binding = 4) readonly buffer W2 { uvec2 w2[]; };
layout(push_constant) uniform PC {
  uint n_out;
  uint n_in;
  uint M;
  uint pad0;
  uint pad1;
  uint pad2;
  uint pad3;
  uint pad4;
} pc;

const uint TILE = 4u;

uint rd8_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  uint sh = (byte_off & 3u) << 3u;
  return (w[wi] >> sh) & 0xFFu;
}
uint rd_u16_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  uint sh = (byte_off & 2u) << 3u;
  return (w[wi] >> sh) & 0xFFFFu;
}
float rd_f16_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  uint sh = (byte_off & 2u) << 3u;
  return unpackHalf2x16(w[wi] >> sh).x;
}
uint rd_even32_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  if ((byte_off & 2u) == 0u) return w[wi];
  return (w[wi] >> 16u) | (w[wi + 1u] << 16u);
}
int s8_from(uint v) {
  return int(v) - int((v & 0x80u) << 1u);
}
vec4 bytes4_to_vec4(uint p) {
  return vec4(float(p & 0xFFu), float((p >> 8u) & 0xFFu),
              float((p >> 16u) & 0xFFu), float(p >> 24u));
}
vec2 bf16x2(uint p) {
  return vec2(uintBitsToFloat((p & 0xFFFFu) << 16u),
              uintBitsToFloat(p & 0xFFFF0000u));
}
float x_at(uint gi) {
  vec4 v = xv[gi >> 2u];
  uint c = gi & 3u;
  if (c == 0u) return v.x;
  if (c == 1u) return v.y;
  if (c == 2u) return v.z;
  return v.w;
}

#if GEMV_FMT == 6 || GEMV_FMT == 7
void k4_scales_vec(uint A, uint B, uint C, uint g,
                   out uint sc0, out uint sc1, out uint mn0, out uint mn1) {
  uint sh = (g & 1u) << 4u;
  if (g < 2u) {
    sc0 = (A >> sh) & 63u;
    sc1 = (A >> (sh + 8u)) & 63u;
    mn0 = (B >> sh) & 63u;
    mn1 = (B >> (sh + 8u)) & 63u;
  } else {
    sc0 = ((C >> sh) & 0xFu) | (((A >> (sh + 6u)) & 3u) << 4u);
    sc1 = ((C >> (sh + 8u)) & 0xFu) | (((A >> (sh + 14u)) & 3u) << 4u);
    mn0 = ((C >> (sh + 4u)) & 0xFu) | (((B >> (sh + 6u)) & 3u) << 4u);
    mn1 = ((C >> (sh + 12u)) & 0xFu) | (((B >> (sh + 14u)) & 3u) << 4u);
  }
}
void k4_scale_min(uint base, uint j, out uint sc, out uint mn) {
  if (j < 4u) {
    sc = rd8_at(base + 4u + j) & 63u;
    mn = rd8_at(base + 8u + j) & 63u;
  } else {
    uint jj = j - 4u;
    uint a = rd8_at(base + 4u + jj);
    uint b = rd8_at(base + 8u + jj);
    uint c = rd8_at(base + 12u + jj);
    sc = (c & 0xFu) | ((a >> 6u) << 4u);
    mn = (c >> 4u) | ((b >> 6u) << 4u);
  }
}
#endif

uint row_bytes_of(uint n_in) {
#if GEMV_FMT == 0
  return n_in << 2u;
#elif GEMV_FMT == 1 || GEMV_FMT == 2
  return n_in << 1u;
#elif GEMV_FMT == 3
  return ((n_in + 31u) >> 5u) * 34u;
#elif GEMV_FMT == 4
  return ((n_in + 31u) >> 5u) * 18u;
#elif GEMV_FMT == 5
  return ((n_in + 31u) >> 5u) * 22u;
#elif GEMV_FMT == 6
  return ((n_in + 255u) >> 8u) * 144u;
#elif GEMV_FMT == 7
  return ((n_in + 255u) >> 8u) * 176u;
#elif GEMV_FMT == 8
  return ((n_in + 255u) >> 8u) * 210u;
#endif
}

uint vec_units_of(uint n_in) {
#if GEMV_FMT == 0 || GEMV_FMT == 1 || GEMV_FMT == 2
  return n_in >> 2u;
#elif GEMV_FMT == 3
  return ((n_in + 31u) >> 5u) * 8u;
#elif GEMV_FMT == 4 || GEMV_FMT == 5
  return ((n_in + 31u) >> 5u) * 4u;
#elif GEMV_FMT == 6 || GEMV_FMT == 7
  return ((n_in + 255u) >> 8u) * 32u;
#elif GEMV_FMT == 8
  return ((n_in + 255u) >> 8u) * 64u;
#endif
}

// Vector indices (in vec4 units) of the low/high 4-weight segment of unit u.
void unit_indices(uint u, out uint idx0, out uint idx1) {
#if GEMV_FMT == 0 || GEMV_FMT == 1 || GEMV_FMT == 2 || GEMV_FMT == 3
  idx0 = u;
  idx1 = u;
#elif GEMV_FMT == 4 || GEMV_FMT == 5
  uint blk = u >> 2u;
  uint tw = u & 3u;
  idx0 = (blk << 3u) + tw;
  idx1 = idx0 + 4u;
#elif GEMV_FMT == 6 || GEMV_FMT == 7
  uint blk = u >> 5u;
  uint word = u & 31u;
  uint g = word >> 3u;
  uint tw = word & 7u;
  idx0 = (blk << 6u) + (g << 4u) + tw;
  idx1 = idx0 + 8u;
#elif GEMV_FMT == 8
  uint blk = u >> 6u;
  uint s = u & 63u;
  uint t = s & 7u;
  uint q = (s >> 3u) & 3u;
  uint h = s >> 5u;
  idx0 = (blk << 6u) + (h << 5u) + (q << 3u) + t;
  idx1 = idx0;
#endif
}

bool unit_has_hi() {
#if GEMV_FMT == 4 || GEMV_FMT == 5 || GEMV_FMT == 6 || GEMV_FMT == 7
  return true;
#else
  return false;
#endif
}

void decode_unit(uint base, uint u, out vec4 wlo, out vec4 whi) {
  whi = vec4(0.0);
#if GEMV_FMT == 0
  uint wi = (base >> 2u) + (u << 2u);
  wlo = vec4(uintBitsToFloat(w[wi]), uintBitsToFloat(w[wi + 1u]),
             uintBitsToFloat(w[wi + 2u]), uintBitsToFloat(w[wi + 3u]));
#elif GEMV_FMT == 1
  uint wi = (base >> 2u) + (u << 1u);
  vec2 h0 = unpackHalf2x16(w[wi]);
  vec2 h1 = unpackHalf2x16(w[wi + 1u]);
  wlo = vec4(h0.x, h0.y, h1.x, h1.y);
#elif GEMV_FMT == 2
  uint wi = (base >> 2u) + (u << 1u);
  vec2 b0 = bf16x2(w[wi]);
  vec2 b1 = bf16x2(w[wi + 1u]);
  wlo = vec4(b0.x, b0.y, b1.x, b1.y);
#elif GEMV_FMT == 3
  uint blk = u >> 3u;
  uint sub = u & 7u;
  uint b = base + blk * 34u;
  float d = rd_f16_at(b);
  uint qw = rd_even32_at(b + 2u + (sub << 2u));
  vec4 q = bytes4_to_vec4(qw);
  q = q - 256.0 * step(128.0, q);
  wlo = q * d;
#elif GEMV_FMT == 4
  uint blk = u >> 2u;
  uint tw = u & 3u;
  uint b = base + blk * 18u;
  float d = rd_f16_at(b);
  uint qw = rd_even32_at(b + 2u + (tw << 2u));
  wlo = (bytes4_to_vec4(qw & 0x0F0F0F0Fu) - vec4(8.0)) * d;
  whi = (bytes4_to_vec4((qw >> 4u) & 0x0F0F0F0Fu) - vec4(8.0)) * d;
#elif GEMV_FMT == 5
  uint blk = u >> 2u;
  uint tw = u & 3u;
  uint b = base + blk * 22u;
  float d = rd_f16_at(b);
  uint qh = rd_even32_at(b + 2u);
  uint qw = rd_even32_at(b + 6u + (tw << 2u));
  uint lob = (qh >> (tw << 2u)) & 0xFu;
  uint los = ((lob & 1u) << 4u) | ((lob & 2u) << 11u) |
             ((lob & 4u) << 18u) | ((lob & 8u) << 25u);
  wlo = (bytes4_to_vec4((qw & 0x0F0F0F0Fu) | los) - vec4(16.0)) * d;
  uint hib = (qh >> (16u + (tw << 2u))) & 0xFu;
  uint his = ((hib & 1u) << 4u) | ((hib & 2u) << 11u) |
             ((hib & 4u) << 18u) | ((hib & 8u) << 25u);
  whi = (bytes4_to_vec4(((qw >> 4u) & 0x0F0F0F0Fu) | his) - vec4(16.0)) * d;
#elif GEMV_FMT == 6
  uint blk = u >> 5u;
  uint word = u & 31u;
  uint g = word >> 3u;
  uint tw = word & 7u;
  uint hdr = (base >> 2u) + blk * 36u;
  uvec4 H = w4[hdr >> 2u];
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qw = w[hdr + 4u + word];
  vec4 qlo = bytes4_to_vec4(qw & 0x0F0F0F0Fu);
  vec4 qhi = bytes4_to_vec4((qw >> 4u) & 0x0F0F0F0Fu);
  wlo = (d * float(sc0)) * qlo - vec4(dm * float(mn0));
  whi = (d * float(sc1)) * qhi - vec4(dm * float(mn1));
#elif GEMV_FMT == 7
  uint blk = u >> 5u;
  uint word = u & 31u;
  uint g = word >> 3u;
  uint tw = word & 7u;
  uint hdr = (base >> 2u) + blk * 44u;
  uvec4 H = w4[hdr >> 2u];
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qhw = w[hdr + 4u + tw];
  uint qw = w[hdr + 12u + word];
  uint bl = (qhw >> (g << 1u)) & 0x01010101u;
  uint bh = (qhw >> ((g << 1u) + 1u)) & 0x01010101u;
  vec4 qlo = bytes4_to_vec4((qw & 0x0F0F0F0Fu) | (bl << 4u));
  vec4 qhi = bytes4_to_vec4(((qw >> 4u) & 0x0F0F0F0Fu) | (bh << 4u));
  wlo = (d * float(sc0)) * qlo - vec4(dm * float(mn0));
  whi = (d * float(sc1)) * qhi - vec4(dm * float(mn1));
#elif GEMV_FMT == 8
  uint blk = u >> 6u;
  uint s = u & 63u;
  uint t = s & 7u;
  uint q = (s >> 3u) & 3u;
  uint h = s >> 5u;
  uint b = base + blk * 210u;
  float d = rd_f16_at(b + 208u);
  uint qlw = rd_even32_at(b + (h << 6u) + ((q & 1u) << 5u) + (t << 2u));
  uint qhw = rd_even32_at(b + 128u + (h << 5u) + (t << 2u));
  uint sidx = (q << 1u) + ((t >= 4u) ? 1u : 0u);
  int sv = s8_from(rd8_at(b + 192u + (h << 3u) + sidx));
  uint nib = ((q >= 2u) ? (qlw >> 4u) : qlw) & 0x0F0F0F0Fu;
  uint qb = (qhw >> (q << 1u)) & 0x03030303u;
  vec4 qv = bytes4_to_vec4(nib | (qb << 4u)) - vec4(32.0);
  wlo = qv * (d * float(sv));
#endif
}

float scalar_weight(uint base, uint k) {
#if GEMV_FMT == 0
  return uintBitsToFloat(w[(base + (k << 2u)) >> 2u]);
#elif GEMV_FMT == 1
  return rd_f16_at(base + (k << 1u));
#elif GEMV_FMT == 2
  return uintBitsToFloat(rd_u16_at(base + (k << 1u)) << 16u);
#elif GEMV_FMT == 3
  uint blk = k >> 5u;
  uint sub = k & 31u;
  uint b = base + blk * 34u;
  float d = rd_f16_at(b);
  return d * float(s8_from(rd8_at(b + 2u + sub)));
#elif GEMV_FMT == 4
  uint blk = k >> 5u;
  uint sub = k & 31u;
  uint b = base + blk * 18u;
  float d = rd_f16_at(b);
  uint j = sub & 15u;
  uint qb = rd8_at(b + 2u + j);
  uint q = (sub < 16u) ? (qb & 0xFu) : (qb >> 4u);
  return d * float(int(q) - 8);
#elif GEMV_FMT == 5
  uint blk = k >> 5u;
  uint sub = k & 31u;
  uint b = base + blk * 22u;
  float d = rd_f16_at(b);
  uint qh = rd_even32_at(b + 2u);
  uint j = sub & 15u;
  uint qb = rd8_at(b + 6u + j);
  uint nib = (sub < 16u) ? (qb & 0xFu) : (qb >> 4u);
  uint bitpos = (sub < 16u) ? j : (j + 16u);
  uint q = nib | (((qh >> bitpos) & 1u) << 4u);
  return d * float(int(q) - 16);
#elif GEMV_FMT == 6
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 144u;
  float d = rd_f16_at(b);
  float dm = rd_f16_at(b + 2u);
  uint g = lp >> 6u;
  uint r = lp & 63u;
  uint is = g << 1u;
  uint scale_idx = is + ((r >= 32u) ? 1u : 0u);
  uint sc, mn;
  k4_scale_min(b, scale_idx, sc, mn);
  uint qb = rd8_at(b + 16u + (g << 5u) + (r & 31u));
  uint nib = (r < 32u) ? (qb & 0xFu) : (qb >> 4u);
  return d * float(sc) * float(nib) - dm * float(mn);
#elif GEMV_FMT == 7
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 176u;
  float d = rd_f16_at(b);
  float dm = rd_f16_at(b + 2u);
  uint g = lp >> 6u;
  uint r = lp & 63u;
  uint is = g << 1u;
  uint scale_idx = is + ((r >= 32u) ? 1u : 0u);
  uint sc, mn;
  k4_scale_min(b, scale_idx, sc, mn);
  uint qb = rd8_at(b + 48u + (g << 5u) + (r & 31u));
  uint qh = rd8_at(b + 16u + (r & 31u));
  uint bitpos = is + ((r >= 32u) ? 1u : 0u);
  uint nib = (r < 32u) ? (qb & 0xFu) : (qb >> 4u);
  float q = float(nib) + (((qh >> bitpos) & 1u) != 0u ? 16.0 : 0.0);
  return d * float(sc) * q - dm * float(mn);
#elif GEMV_FMT == 8
  uint blk = k >> 8u;
  uint lp = k & 255u;
  uint b = base + blk * 210u;
  float d = rd_f16_at(b + 208u);
  uint h = lp >> 7u;
  uint r = lp & 127u;
  uint qlbase = b + (h << 6u);
  uint qhbase = b + 128u + (h << 5u);
  uint sbase = b + 192u + (h << 3u);
  uint l = r & 31u;
  uint quarter = r >> 5u;
  uint ql_low = rd8_at(qlbase + l);
  uint ql_high = rd8_at(qlbase + l + 32u);
  uint qh = rd8_at(qhbase + l);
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
  int s = s8_from(rd8_at(sbase + sidx));
  return d * float(s) * float(int(q) - 32);
#endif
}

#ifndef GEMV_TILE
shared float s_sum[4][256];

// Dot contribution of one encoded weight unit with one activation vector.
// Formats with affine scales use the scalar form
//   (d*sc)*dot(q, x) - (dm*mn)*sum(x)
// so the activation sum is shared across all rows of a decode workgroup.
float unit_contrib(uint base, uint u, vec4 xlo, vec4 xhi, float sxlo,
                   float sxhi) {
#if GEMV_FMT == 0
  uint wi = (base >> 2u) + (u << 2u);
  return dot(vec4(uintBitsToFloat(w[wi]), uintBitsToFloat(w[wi + 1u]),
                  uintBitsToFloat(w[wi + 2u]), uintBitsToFloat(w[wi + 3u])),
             xlo);
#elif GEMV_FMT == 1
  uint wi = (base >> 2u) + (u << 1u);
  vec2 h0 = unpackHalf2x16(w[wi]);
  vec2 h1 = unpackHalf2x16(w[wi + 1u]);
  return dot(vec4(h0.x, h0.y, h1.x, h1.y), xlo);
#elif GEMV_FMT == 2
  uint wi = (base >> 2u) + (u << 1u);
  vec2 b0 = bf16x2(w[wi]);
  vec2 b1 = bf16x2(w[wi + 1u]);
  return dot(vec4(b0.x, b0.y, b1.x, b1.y), xlo);
#elif GEMV_FMT == 3
  uint blk = u >> 3u;
  uint sub = u & 7u;
  uint b = base + blk * 34u;
  float d = rd_f16_at(b);
  uint qw = rd_even32_at(b + 2u + (sub << 2u));
  vec4 q = unpackUnorm4x8(qw ^ 0x80808080u);
  return d * (255.0 * dot(q, xlo) - 128.0 * sxlo);
#elif GEMV_FMT == 4
  uint blk = u >> 2u;
  uint tw = u & 3u;
  uint b = base + blk * 18u;
  float d = rd_f16_at(b);
  uint qw = rd_even32_at(b + 2u + (tw << 2u));
  vec4 qlo = unpackUnorm4x8(qw & 0x0F0F0F0Fu);
  vec4 qhi = unpackUnorm4x8((qw >> 4u) & 0x0F0F0F0Fu);
  float acc = d * (255.0 * dot(qlo, xlo) - 8.0 * sxlo);
  acc += d * (255.0 * dot(qhi, xhi) - 8.0 * sxhi);
  return acc;
#elif GEMV_FMT == 5
  uint blk = u >> 2u;
  uint tw = u & 3u;
  uint b = base + blk * 22u;
  float d = rd_f16_at(b);
  uint qh = rd_even32_at(b + 2u);
  uint qw = rd_even32_at(b + 6u + (tw << 2u));
  uint lob = (qh >> (tw << 2u)) & 0xFu;
  uint los = ((lob & 1u) << 4u) | ((lob & 2u) << 11u) |
             ((lob & 4u) << 18u) | ((lob & 8u) << 25u);
  uint hib = (qh >> (16u + (tw << 2u))) & 0xFu;
  uint his = ((hib & 1u) << 4u) | ((hib & 2u) << 11u) |
             ((hib & 4u) << 18u) | ((hib & 8u) << 25u);
  vec4 qlo = unpackUnorm4x8((qw & 0x0F0F0F0Fu) | los);
  vec4 qhi = unpackUnorm4x8(((qw >> 4u) & 0x0F0F0F0Fu) | his);
  float acc = d * (255.0 * dot(qlo, xlo) - 16.0 * sxlo);
  acc += d * (255.0 * dot(qhi, xhi) - 16.0 * sxhi);
  return acc;
#elif GEMV_FMT == 6
  uint blk = u >> 5u;
  uint word = u & 31u;
  uint g = word >> 3u;
  uint hdr = (base >> 2u) + blk * 36u;
  uvec4 H = w4[hdr >> 2u];
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qw = w[hdr + 4u + word];
  vec4 qlo = unpackUnorm4x8(qw & 0x0F0F0F0Fu);
  vec4 qhi = unpackUnorm4x8((qw >> 4u) & 0x0F0F0F0Fu);
  float acc = (d * float(sc0) * 255.0) * dot(qlo, xlo) -
              (dm * float(mn0)) * sxlo;
  acc += (d * float(sc1) * 255.0) * dot(qhi, xhi) -
         (dm * float(mn1)) * sxhi;
  return acc;
#elif GEMV_FMT == 7
  uint blk = u >> 5u;
  uint word = u & 31u;
  uint g = word >> 3u;
  uint tw = word & 7u;
  uint hdr = (base >> 2u) + blk * 44u;
  uvec4 H = w4[hdr >> 2u];
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qhw = w[hdr + 4u + tw];
  uint qw = w[hdr + 12u + word];
  uint bl = (qhw >> (g << 1u)) & 0x01010101u;
  uint bh = (qhw >> ((g << 1u) + 1u)) & 0x01010101u;
  vec4 qlo = unpackUnorm4x8((qw & 0x0F0F0F0Fu) | (bl << 4u));
  vec4 qhi = unpackUnorm4x8(((qw >> 4u) & 0x0F0F0F0Fu) | (bh << 4u));
  float acc = (d * float(sc0) * 255.0) * dot(qlo, xlo) -
              (dm * float(mn0)) * sxlo;
  acc += (d * float(sc1) * 255.0) * dot(qhi, xhi) -
         (dm * float(mn1)) * sxhi;
  return acc;
#elif GEMV_FMT == 8
  uint blk = u >> 6u;
  uint s = u & 63u;
  uint t = s & 7u;
  uint q = (s >> 3u) & 3u;
  uint h = s >> 5u;
  uint b = base + blk * 210u;
  float d = rd_f16_at(b + 208u);
  uint qlw = rd_even32_at(b + (h << 6u) + ((q & 1u) << 5u) + (t << 2u));
  uint qhw = rd_even32_at(b + 128u + (h << 5u) + (t << 2u));
  uint sidx = (q << 1u) + ((t >= 4u) ? 1u : 0u);
  int sv = s8_from(rd8_at(b + 192u + (h << 3u) + sidx));
  uint nib = ((q >= 2u) ? (qlw >> 4u) : qlw) & 0x0F0F0F0Fu;
  uint qb = (qhw >> (q << 1u)) & 0x03030303u;
  float sd = d * float(sv);
  vec4 qv = unpackUnorm4x8(nib | (qb << 4u));
  return sd * (255.0 * dot(qv, xlo) - 32.0 * sxlo);
#endif
}

#if GEMV_FMT == 6 || GEMV_FMT == 7
// Two adjacent words of one group share the block header and scale decode.
float pair_contrib(uint base, uint blk, uint g, uint tw,
                   vec4 x0lo, vec4 x0hi, float sx0lo, float sx0hi,
                   vec4 x1lo, vec4 x1hi, float sx1lo, float sx1hi) {
#if GEMV_FMT == 6
  uint hdr = (base >> 2u) + blk * 36u;
#else
  uint hdr = (base >> 2u) + blk * 44u;
#endif
  uvec4 H = w4[hdr >> 2u];
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint word = (g << 3u) + tw;
#if GEMV_FMT == 6
  uvec2 QW = w2[(hdr + 4u + word) >> 1u];
  uint qw0 = QW.x;
  uint qw1 = QW.y;
  vec4 q0lo = unpackUnorm4x8(qw0 & 0x0F0F0F0Fu);
  vec4 q0hi = unpackUnorm4x8((qw0 >> 4u) & 0x0F0F0F0Fu);
  vec4 q1lo = unpackUnorm4x8(qw1 & 0x0F0F0F0Fu);
  vec4 q1hi = unpackUnorm4x8((qw1 >> 4u) & 0x0F0F0F0Fu);
#else
  uvec2 QH = w2[(hdr + 4u + tw) >> 1u];
  uint qh0 = QH.x;
  uint qh1 = QH.y;
  uvec2 QW = w2[(hdr + 12u + word) >> 1u];
  uint qw0 = QW.x;
  uint qw1 = QW.y;
  uint bl0 = (qh0 >> (g << 1u)) & 0x01010101u;
  uint bh0 = (qh0 >> ((g << 1u) + 1u)) & 0x01010101u;
  uint bl1 = (qh1 >> (g << 1u)) & 0x01010101u;
  uint bh1 = (qh1 >> ((g << 1u) + 1u)) & 0x01010101u;
  vec4 q0lo = unpackUnorm4x8((qw0 & 0x0F0F0F0Fu) | (bl0 << 4u));
  vec4 q0hi = unpackUnorm4x8(((qw0 >> 4u) & 0x0F0F0F0Fu) | (bh0 << 4u));
  vec4 q1lo = unpackUnorm4x8((qw1 & 0x0F0F0F0Fu) | (bl1 << 4u));
  vec4 q1hi = unpackUnorm4x8(((qw1 >> 4u) & 0x0F0F0F0Fu) | (bh1 << 4u));
#endif
  float s0 = d * float(sc0);
  float s1 = d * float(sc1);
  float o0 = dm * float(mn0);
  float o1 = dm * float(mn1);
  float acc = 255.0 * (s0 * dot(q0lo, x0lo) + s1 * dot(q0hi, x0hi) +
                       s0 * dot(q1lo, x1lo) + s1 * dot(q1hi, x1hi)) -
              o0 * (sx0lo + sx1lo) - o1 * (sx0hi + sx1hi);
  return acc;
}
#endif

#if GEMV_FMT == 8
float pair_contrib8(uint base, uint blk, uint l, vec4 x0, vec4 x1,
                    float sx0, float sx1) {
  uint h = l >> 4u;
  uint q = (l >> 2u) & 3u;
  uint pt = l & 3u;
  uint b = base + blk * 210u;
  float d = rd_f16_at(b + 208u);
  uint sidx = (q << 1u) + ((pt >= 2u) ? 1u : 0u);
  int sv = s8_from(rd8_at(b + 192u + (h << 3u) + sidx));
  float sd = d * float(sv);
  uint ql_off = (h << 6u) + ((q & 1u) << 5u) + (pt << 3u);
  uint qlw0 = rd_even32_at(b + ql_off);
  uint qlw1 = rd_even32_at(b + ql_off + 4u);
  uint qh_off = 128u + (h << 5u) + (pt << 3u);
  uint qhw0 = rd_even32_at(b + qh_off);
  uint qhw1 = rd_even32_at(b + qh_off + 4u);
  uint nib0 = ((q >= 2u) ? (qlw0 >> 4u) : qlw0) & 0x0F0F0F0Fu;
  uint nib1 = ((q >= 2u) ? (qlw1 >> 4u) : qlw1) & 0x0F0F0F0Fu;
  uint qb0 = (qhw0 >> (q << 1u)) & 0x03030303u;
  uint qb1 = (qhw1 >> (q << 1u)) & 0x03030303u;
  vec4 q0 = unpackUnorm4x8(nib0 | (qb0 << 4u));
  vec4 q1 = unpackUnorm4x8(nib1 | (qb1 << 4u));
  return sd * (255.0 * (dot(q0, x0) + dot(q1, x1)) -
               32.0 * (sx0 + sx1));
}
#endif

void main() {
  uint row0 = (gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x) * 4u;
  if (row0 >= pc.n_out) return;
  uint nrows = pc.n_out - row0;
  if (nrows > 4u) nrows = 4u;
  uint tid = gl_LocalInvocationID.x;
  uint lsize = gl_WorkGroupSize.x;
  uint row_bytes = row_bytes_of(pc.n_in);
  uint base0 = row0 * row_bytes;
  uint base1 = base0 + row_bytes;
  uint base2 = base1 + row_bytes;
  uint base3 = base2 + row_bytes;
  float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;

  if ((pc.n_in & 3u) != 0u) {
    for (uint k = tid; k < pc.n_in; k += lsize) {
      float xv0 = x_at(k);
      a0 += scalar_weight(base0, k) * xv0;
      if (nrows > 1u) a1 += scalar_weight(base1, k) * xv0;
      if (nrows > 2u) a2 += scalar_weight(base2, k) * xv0;
      if (nrows > 3u) a3 += scalar_weight(base3, k) * xv0;
    }
  } else {
    uint xstep = pc.n_in >> 2u;
    bool did_sg = false;
#if GEMV_FMT == 8
    {
      did_sg = true;
      uint nb = (pc.n_in + 255u) >> 8u;
      uint npairs = nb << 5u;
      for (uint p = tid; p < npairs; p += lsize) {
        uint blk = p >> 5u;
        uint l = p & 31u;
        uint idx0 = (blk << 6u) + (l << 1u);
        bool v0 = idx0 < xstep;
        bool v1 = (idx0 + 1u) < xstep;
        if (!v0 && !v1) continue;
        vec4 x0 = v0 ? xv[idx0] : vec4(0.0);
        vec4 x1 = v1 ? xv[idx0 + 1u] : vec4(0.0);
        float sx0 = x0.x + x0.y + x0.z + x0.w;
        float sx1 = x1.x + x1.y + x1.z + x1.w;
        a0 += pair_contrib8(base0, blk, l, x0, x1, sx0, sx1);
        if (nrows > 1u)
          a1 += pair_contrib8(base1, blk, l, x0, x1, sx0, sx1);
        if (nrows > 2u)
          a2 += pair_contrib8(base2, blk, l, x0, x1, sx0, sx1);
        if (nrows > 3u)
          a3 += pair_contrib8(base3, blk, l, x0, x1, sx0, sx1);
      }
    }
#endif
#if GEMV_FMT == 6 || GEMV_FMT == 7
    uint S = uint(gl_SubgroupSize);
    uint nsub = uint(gl_NumSubgroups);
    if (S >= 16u && (S & 7u) == 0u && nsub == 4u) {
      did_sg = true;
      uint l = uint(gl_SubgroupInvocationID);
      uint sid = uint(gl_SubgroupID);
      uint g = sid & 3u;
      uint blocks_per_warp = S >> 2u;
      uint pair = l & 3u;
      uint lane_blk = l >> 2u;
      uint tw = pair << 1u;
      uint nb = (pc.n_in + 255u) >> 8u;
      uint nfull = (nb / blocks_per_warp) * blocks_per_warp;
      uint rem = nb - nfull;
      uint tail_step = S >> 3u;
      for (uint blk = lane_blk; blk < nfull; blk += blocks_per_warp) {
        uint idx0 = (blk << 6u) + (g << 4u) + tw;
        if (idx0 + 9u >= xstep + 8u) {
          vec4 x0lo = idx0 < xstep ? xv[idx0] : vec4(0.0);
          vec4 x0hi = (idx0 + 8u) < xstep ? xv[idx0 + 8u] : vec4(0.0);
          vec4 x1lo = (idx0 + 1u) < xstep ? xv[idx0 + 1u] : vec4(0.0);
          vec4 x1hi = (idx0 + 9u) < xstep ? xv[idx0 + 9u] : vec4(0.0);
          float sx0lo = x0lo.x + x0lo.y + x0lo.z + x0lo.w;
          float sx0hi = x0hi.x + x0hi.y + x0hi.z + x0hi.w;
          float sx1lo = x1lo.x + x1lo.y + x1lo.z + x1lo.w;
          float sx1hi = x1hi.x + x1hi.y + x1hi.z + x1hi.w;
          a0 += pair_contrib(base0, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                             x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 1u)
            a1 += pair_contrib(base1, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 2u)
            a2 += pair_contrib(base2, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 3u)
            a3 += pair_contrib(base3, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
        } else {
          vec4 x0lo = xv[idx0];
          vec4 x0hi = xv[idx0 + 8u];
          vec4 x1lo = xv[idx0 + 1u];
          vec4 x1hi = xv[idx0 + 9u];
          float sx0lo = x0lo.x + x0lo.y + x0lo.z + x0lo.w;
          float sx0hi = x0hi.x + x0hi.y + x0hi.z + x0hi.w;
          float sx1lo = x1lo.x + x1lo.y + x1lo.z + x1lo.w;
          float sx1hi = x1hi.x + x1hi.y + x1hi.z + x1hi.w;
          a0 += pair_contrib(base0, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                             x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 1u)
            a1 += pair_contrib(base1, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 2u)
            a2 += pair_contrib(base2, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
          if (nrows > 3u)
            a3 += pair_contrib(base3, blk, g, tw, x0lo, x0hi, sx0lo, sx0hi,
                               x1lo, x1hi, sx1lo, sx1hi);
        }
      }
      if (rem > 0u && nrows == 4u) {
        uint rem_pairs = rem << 4u;
        for (uint p = l; p < rem_pairs; p += S) {
          uint pair = p & 3u;
          uint prow = (p >> 2u) & 3u;
          uint pblk = nfull + (p >> 4u);
          uint ptw = pair << 1u;
          uint pidx = (pblk << 6u) + (g << 4u) + ptw;
          vec4 px0lo = pidx < xstep ? xv[pidx] : vec4(0.0);
          vec4 px0hi = (pidx + 8u) < xstep ? xv[pidx + 8u] : vec4(0.0);
          vec4 px1lo = (pidx + 1u) < xstep ? xv[pidx + 1u] : vec4(0.0);
          vec4 px1hi = (pidx + 9u) < xstep ? xv[pidx + 9u] : vec4(0.0);
          float ps0lo = px0lo.x + px0lo.y + px0lo.z + px0lo.w;
          float ps0hi = px0hi.x + px0hi.y + px0hi.z + px0hi.w;
          float ps1lo = px1lo.x + px1lo.y + px1lo.z + px1lo.w;
          float ps1hi = px1hi.x + px1hi.y + px1hi.z + px1hi.w;
          float c = pair_contrib(base0 + prow * row_bytes, pblk, g, ptw,
                                 px0lo, px0hi, ps0lo, ps0hi,
                                 px1lo, px1hi, ps1lo, ps1hi);
          a0 += (prow == 0u) ? c : 0.0;
          a1 += (prow == 1u) ? c : 0.0;
          a2 += (prow == 2u) ? c : 0.0;
          a3 += (prow == 3u) ? c : 0.0;
        }
      }
      uint tail_tw = l & 7u;
      uint tail_lane = l >> 3u;
      for (uint t = tail_lane; (nrows != 4u) && t < rem; t += tail_step) {
        uint blk = nfull + t;
        uint idx0 = (blk << 6u) + (g << 4u) + tail_tw;
        uint idx1 = idx0 + 8u;
        bool v_lo = idx0 < xstep;
        bool v_hi = idx1 < xstep;
        if (!v_lo && !v_hi) continue;
        vec4 xlo = v_lo ? xv[idx0] : vec4(0.0);
        vec4 xhi = v_hi ? xv[idx1] : vec4(0.0);
        float sxlo = xlo.x + xlo.y + xlo.z + xlo.w;
        float sxhi = xhi.x + xhi.y + xhi.z + xhi.w;
        uint u = (blk << 5u) + (g << 3u) + tail_tw;
        a0 += unit_contrib(base0, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 1u)
          a1 += unit_contrib(base1, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 2u)
          a2 += unit_contrib(base2, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 3u)
          a3 += unit_contrib(base3, u, xlo, xhi, sxlo, sxhi);
      }
    }
#endif
    if (!did_sg) {
      uint units = vec_units_of(pc.n_in);
      for (uint u = tid; u < units; u += lsize) {
        uint idx0, idx1;
        unit_indices(u, idx0, idx1);
        bool v_lo = idx0 < xstep;
        bool v_hi = unit_has_hi() && idx1 < xstep;
        if (!v_lo && !v_hi) continue;
        vec4 xlo = vec4(0.0);
        vec4 xhi = vec4(0.0);
        if (v_lo) xlo = xv[idx0];
        if (v_hi) xhi = xv[idx1];
        float sxlo = xlo.x + xlo.y + xlo.z + xlo.w;
        float sxhi = xhi.x + xhi.y + xhi.z + xhi.w;
        a0 += unit_contrib(base0, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 1u)
          a1 += unit_contrib(base1, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 2u)
          a2 += unit_contrib(base2, u, xlo, xhi, sxlo, sxhi);
        if (nrows > 3u)
          a3 += unit_contrib(base3, u, xlo, xhi, sxlo, sxhi);
      }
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
  if (tid < 4u && tid < nrows) {
    float total = 0.0;
    for (uint i = 0u; i < uint(gl_NumSubgroups); ++i)
      total += s_sum[tid][i];
    outv[row0 + tid] = total;
  }
}
#else
shared float s_sum[4][256];

void main() {
  uint row = gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x;
  if (row >= pc.n_out) return;
  uint tile_base = gl_WorkGroupID.y * TILE;
  uint tid = gl_LocalInvocationID.x;
  uint lsize = gl_WorkGroupSize.x;
  uint row_bytes = row_bytes_of(pc.n_in);
  uint base = row * row_bytes;
  float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
  bool m0 = tile_base + 0u < pc.M;
  bool m1 = tile_base + 1u < pc.M;
  bool m2 = tile_base + 2u < pc.M;
  bool m3 = tile_base + 3u < pc.M;

  if ((pc.n_in & 3u) != 0u) {
    for (uint k = tid; k < pc.n_in; k += lsize) {
      float wv = scalar_weight(base, k);
      if (m0) a0 += wv * x_at((tile_base + 0u) * pc.n_in + k);
      if (m1) a1 += wv * x_at((tile_base + 1u) * pc.n_in + k);
      if (m2) a2 += wv * x_at((tile_base + 2u) * pc.n_in + k);
      if (m3) a3 += wv * x_at((tile_base + 3u) * pc.n_in + k);
    }
  } else {
    uint xstep = pc.n_in >> 2u;
    uint units = vec_units_of(pc.n_in);
    uint xo0 = (tile_base + 0u) * xstep;
    uint xo1 = (tile_base + 1u) * xstep;
    uint xo2 = (tile_base + 2u) * xstep;
    uint xo3 = (tile_base + 3u) * xstep;
    for (uint u = tid; u < units; u += lsize) {
      uint idx0, idx1;
      unit_indices(u, idx0, idx1);
      bool has_hi = unit_has_hi();
      bool v_lo = idx0 < xstep;
      bool v_hi = has_hi && idx1 < xstep;
      if (!v_lo && !v_hi) continue;
      vec4 wlo, whi;
      decode_unit(base, u, wlo, whi);
      if (m0) {
        if (v_lo) a0 += dot(wlo, xv[xo0 + idx0]);
        if (v_hi) a0 += dot(whi, xv[xo0 + idx1]);
      }
      if (m1) {
        if (v_lo) a1 += dot(wlo, xv[xo1 + idx0]);
        if (v_hi) a1 += dot(whi, xv[xo1 + idx1]);
      }
      if (m2) {
        if (v_lo) a2 += dot(wlo, xv[xo2 + idx0]);
        if (v_hi) a2 += dot(whi, xv[xo2 + idx1]);
      }
      if (m3) {
        if (v_lo) a3 += dot(wlo, xv[xo3 + idx0]);
        if (v_hi) a3 += dot(whi, xv[xo3 + idx1]);
      }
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
      for (uint i = 0u; i < uint(gl_NumSubgroups); ++i)
        total += s_sum[tid][i];
      outv[tok * pc.n_out + row] = total;
    }
  }
}
#endif
