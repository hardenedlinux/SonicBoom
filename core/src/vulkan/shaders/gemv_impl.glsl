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
layout(set = 0, binding = 3) buffer O { float outv[]; };
layout(set = 0, binding = 4) readonly buffer Aux { float aux[]; };
#ifdef GEMV_PAIR
layout(set = 0, binding = 5) readonly buffer Wp { uint wp[]; };
layout(set = 0, binding = 6) readonly buffer W4p { uvec4 w4p[]; };
layout(set = 0, binding = 7) buffer Op { float outp[]; };
bool g_second;
#define WAT(i) (g_second ? wp[(i)] : w[(i)])
#define W4AT(i) (g_second ? w4p[(i)] : w4[(i)])
#else
#define WAT(i) w[(i)]
#define W4AT(i) w4[(i)]
#endif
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
  return (WAT(wi) >> sh) & 0xFFu;
}
uint rd_u16_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  uint sh = (byte_off & 2u) << 3u;
  return (WAT(wi) >> sh) & 0xFFFFu;
}
float rd_f16_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  uint sh = (byte_off & 2u) << 3u;
  return unpackHalf2x16(WAT(wi) >> sh).x;
}
uint rd_even32_at(uint byte_off) {
  uint wi = byte_off >> 2u;
  if ((byte_off & 2u) == 0u) return WAT(wi);
  return (WAT(wi) >> 16u) | (WAT(wi + 1u) << 16u);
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
  wlo = vec4(uintBitsToFloat(WAT(wi)), uintBitsToFloat(WAT(wi + 1u)),
             uintBitsToFloat(WAT(wi + 2u)), uintBitsToFloat(WAT(wi + 3u)));
#elif GEMV_FMT == 1
  uint wi = (base >> 2u) + (u << 1u);
  vec2 h0 = unpackHalf2x16(WAT(wi));
  vec2 h1 = unpackHalf2x16(WAT(wi + 1u));
  wlo = vec4(h0.x, h0.y, h1.x, h1.y);
#elif GEMV_FMT == 2
  uint wi = (base >> 2u) + (u << 1u);
  vec2 b0 = bf16x2(WAT(wi));
  vec2 b1 = bf16x2(WAT(wi + 1u));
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
  uvec4 H = W4AT(hdr >> 2u);
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qw = WAT(hdr + 4u + word);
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
  uvec4 H = W4AT(hdr >> 2u);
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qhw = WAT(hdr + 4u + tw);
  uint qw = WAT(hdr + 12u + word);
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
  return uintBitsToFloat(WAT((base + (k << 2u)) >> 2u));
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

#if GEMV_FMT == 6 || GEMV_FMT == 7
vec2 q45_word_dots(uint qw, uint qh, uint g, vec4 xlo, vec4 xhi) {
#if GEMV_FMT == 6
  vec4 qlo = bytes4_to_vec4(qw & 0x0F0F0F0Fu);
  vec4 qhi = bytes4_to_vec4((qw >> 4u) & 0x0F0F0F0Fu);
#else
  uint bl = (qh >> (g << 1u)) & 0x01010101u;
  uint bh = (qh >> ((g << 1u) + 1u)) & 0x01010101u;
  vec4 qlo = bytes4_to_vec4((qw & 0x0F0F0F0Fu) | (bl << 4u));
  vec4 qhi = bytes4_to_vec4(((qw >> 4u) & 0x0F0F0F0Fu) | (bh << 4u));
#endif
  return vec2(dot(qlo, xlo), dot(qhi, xhi));
}

float q45_row_acc(uint wbase, uint g, uint tw, uint word,
                  vec4 xl0, vec4 xl1, vec4 xl2, vec4 xl3,
                  vec4 xh0, vec4 xh1, vec4 xh2, vec4 xh3,
                  float sxlo, float sxhi) {
  uvec4 H = W4AT(wbase >> 2u);
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
#if GEMV_FMT == 6
  uvec4 QW = W4AT((wbase + 4u + word) >> 2u);
  uint qh0 = 0u, qh1 = 0u, qh2 = 0u, qh3 = 0u;
#else
  uvec4 QH = W4AT((wbase + 4u + tw) >> 2u);
  uvec4 QW = W4AT((wbase + 12u + word) >> 2u);
  uint qh0 = QH.x, qh1 = QH.y, qh2 = QH.z, qh3 = QH.w;
#endif
  vec2 d0 = q45_word_dots(QW.x, qh0, g, xl0, xh0);
  vec2 d1 = q45_word_dots(QW.y, qh1, g, xl1, xh1);
  vec2 d2 = q45_word_dots(QW.z, qh2, g, xl2, xh2);
  vec2 d3 = q45_word_dots(QW.w, qh3, g, xl3, xh3);
  float sumlo = d0.x + d1.x + d2.x + d3.x;
  float sumhi = d0.y + d1.y + d2.y + d3.y;
  float s0 = d * float(sc0);
  float s1 = d * float(sc1);
  float o0 = dm * float(mn0);
  float o1 = dm * float(mn1);
  return (s0 * sumlo + s1 * sumhi) - o0 * sxlo - o1 * sxhi;
}
#endif

#if GEMV_FMT == 8
float q6_row_acc(uint b, uint h, uint pt,
                 vec4 xa0, vec4 xa1, vec4 xb0, vec4 xb1,
                 vec4 xc0, vec4 xc1, vec4 xd0, vec4 xd1) {
  float d = rd_f16_at(b + 208u);
  uint qlbase = b + (h << 6u) + (pt << 3u);
  uint qa0 = rd_even32_at(qlbase);
  uint qa1 = rd_even32_at(qlbase + 4u);
  uint qb0 = rd_even32_at(qlbase + 32u);
  uint qb1 = rd_even32_at(qlbase + 36u);
  uint qhbase = b + 128u + (h << 5u) + (pt << 3u);
  uint qhw0 = rd_even32_at(qhbase);
  uint qhw1 = rd_even32_at(qhbase + 4u);
  uint sw0 = rd_even32_at(b + 192u + (h << 3u));
  uint sw1 = rd_even32_at(b + 196u + (h << 3u));
  uint po = (pt >= 2u) ? 1u : 0u;
  int sv0 = s8_from((sw0 >> (po << 3u)) & 0xFFu);
  int sv1 = s8_from((sw0 >> ((po + 2u) << 3u)) & 0xFFu);
  int sv2 = s8_from((sw1 >> (po << 3u)) & 0xFFu);
  int sv3 = s8_from((sw1 >> ((po + 2u) << 3u)) & 0xFFu);
  vec4 q00 = bytes4_to_vec4((qa0 & 0x0F0F0F0Fu) |
                            (((qhw0 >> 0u) & 0x03030303u) << 4u));
  vec4 q01 = bytes4_to_vec4((qa1 & 0x0F0F0F0Fu) |
                            (((qhw1 >> 0u) & 0x03030303u) << 4u));
  vec4 q10 = bytes4_to_vec4((qb0 & 0x0F0F0F0Fu) |
                            (((qhw0 >> 2u) & 0x03030303u) << 4u));
  vec4 q11 = bytes4_to_vec4((qb1 & 0x0F0F0F0Fu) |
                            (((qhw1 >> 2u) & 0x03030303u) << 4u));
  vec4 q20 = bytes4_to_vec4(((qa0 >> 4u) & 0x0F0F0F0Fu) |
                            (((qhw0 >> 4u) & 0x03030303u) << 4u));
  vec4 q21 = bytes4_to_vec4(((qa1 >> 4u) & 0x0F0F0F0Fu) |
                            (((qhw1 >> 4u) & 0x03030303u) << 4u));
  vec4 q30 = bytes4_to_vec4(((qb0 >> 4u) & 0x0F0F0F0Fu) |
                            (((qhw0 >> 6u) & 0x03030303u) << 4u));
  vec4 q31 = bytes4_to_vec4(((qb1 >> 4u) & 0x0F0F0F0Fu) |
                            (((qhw1 >> 6u) & 0x03030303u) << 4u));
  float sx0 = (xa0.x + xa0.y + xa0.z + xa0.w) +
              (xa1.x + xa1.y + xa1.z + xa1.w);
  float sx1 = (xb0.x + xb0.y + xb0.z + xb0.w) +
              (xb1.x + xb1.y + xb1.z + xb1.w);
  float sx2 = (xc0.x + xc0.y + xc0.z + xc0.w) +
              (xc1.x + xc1.y + xc1.z + xc1.w);
  float sx3 = (xd0.x + xd0.y + xd0.z + xd0.w) +
              (xd1.x + xd1.y + xd1.z + xd1.w);
  float c0 = (dot(q00, xa0) + dot(q01, xa1)) - 32.0 * sx0;
  float c1 = (dot(q10, xb0) + dot(q11, xb1)) - 32.0 * sx1;
  float c2 = (dot(q20, xc0) + dot(q21, xc1)) - 32.0 * sx2;
  float c3 = (dot(q30, xd0) + dot(q31, xd1)) - 32.0 * sx3;
  return d * (float(sv0) * c0 + float(sv1) * c1 +
              float(sv2) * c2 + float(sv3) * c3);
}
#endif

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
  return dot(vec4(uintBitsToFloat(WAT(wi)), uintBitsToFloat(WAT(wi + 1u)),
                  uintBitsToFloat(WAT(wi + 2u)), uintBitsToFloat(WAT(wi + 3u))),
             xlo);
#elif GEMV_FMT == 1
  uint wi = (base >> 2u) + (u << 1u);
  vec2 h0 = unpackHalf2x16(WAT(wi));
  vec2 h1 = unpackHalf2x16(WAT(wi + 1u));
  return dot(vec4(h0.x, h0.y, h1.x, h1.y), xlo);
#elif GEMV_FMT == 2
  uint wi = (base >> 2u) + (u << 1u);
  vec2 b0 = bf16x2(WAT(wi));
  vec2 b1 = bf16x2(WAT(wi + 1u));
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
  uvec4 H = W4AT(hdr >> 2u);
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qw = WAT(hdr + 4u + word);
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
  uvec4 H = W4AT(hdr >> 2u);
  vec2 hd = unpackHalf2x16(H.x);
  float d = hd.x;
  float dm = hd.y;
  uint sc0, sc1, mn0, mn1;
  k4_scales_vec(H.y, H.z, H.w, g, sc0, sc1, mn0, mn1);
  uint qhw = WAT(hdr + 4u + tw);
  uint qw = WAT(hdr + 12u + word);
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

float ep_fp16_round(float x) {
  uint u = floatBitsToUint(x);
  uint sign = (u >> 16) & 0x8000u;
  uint absb = u & 0x7fffffffu;
  if (absb >= 0x7f800000u) return x;
  if (absb < 0x00800000u) return uintBitsToFloat(sign << 16);
  int e = int(absb >> 23) - 127;
  uint mant = absb & 0x7fffffu;
  if (e >= -14) {
    if (e > 15) return uintBitsToFloat((sign << 16) | 0x7f800000u);
    uint sig = 0x800000u | mant;
    uint lsb = (sig >> 13) & 1u;
    uint rounded = sig + 0x0fffu + lsb;
    int he = e + 15;
    uint mant10;
    if (rounded >= 0x1000000u) {
      he += 1;
      mant10 = 0u;
    } else {
      mant10 = (rounded >> 13) & 0x3ffu;
    }
    if (he >= 31) return uintBitsToFloat((sign << 16) | 0x7f800000u);
    return uintBitsToFloat((sign << 16) | (uint(he + 112) << 23) |
                           (mant10 << 13));
  }
  if (e < -25) return uintBitsToFloat(sign << 16);
  int shift = -(e + 1);
  uint sig = 0x800000u | mant;
  uint q = sig >> shift;
  uint rem = sig & ((1u << shift) - 1u);
  uint mid = 1u << (shift - 1);
  if (rem > mid || (rem == mid && (q & 1u) != 0u)) q += 1u;
  if (q == 0u) return uintBitsToFloat(sign << 16);
  float v = float(q) * (1.0 / 16777216.0);
  return (sign != 0u) ? -v : v;
}
float ep_gelu_fp16(float v) {
  if (v <= -10.0) return 0.0;
  if (v >= 10.0) return v;
  float vf = ep_fp16_round(v);
  float t = 0.79788456080286535587989211986876 * vf *
            (1.0 + 0.044715 * vf * vf);
  float y = 0.5 * vf * (1.0 + tanh(t));
  return ep_fp16_round(y);
}

void main() {
  uint rows_pw = pc.pad0 == 0u ? 4u : pc.pad0;
  uint tile = gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x;
#ifdef GEMV_PAIR
  uint tiles0 = (pc.n_out + rows_pw - 1u) / rows_pw;
  g_second = tile >= tiles0;
  if (g_second) tile -= tiles0;
  uint n_out_sel = g_second ? pc.pad2 : pc.n_out;
#else
  uint n_out_sel = pc.n_out;
#endif
  uint row0 = tile * rows_pw;
  if (row0 >= n_out_sel) return;
  uint nrows = n_out_sel - row0;
  if (nrows > rows_pw) nrows = rows_pw;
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
    if ((lsize & 7u) == 0u) {
      did_sg = true;
      uint nb = (pc.n_in + 255u) >> 8u;
      uint lane_blk = tid >> 3u;
      uint lane = tid & 7u;
      uint pt = lane & 3u;
      uint h = lane >> 2u;
      uint blocks_per_iter = lsize >> 3u;
      uint nfull = (nb / blocks_per_iter) * blocks_per_iter;
      for (uint blk = lane_blk; blk < nfull; blk += blocks_per_iter) {
        uint idx0 = (blk << 6u) + (h << 5u) + (pt << 1u);
        vec4 xa0 = vec4(0.0), xa1 = vec4(0.0);
        vec4 xb0 = vec4(0.0), xb1 = vec4(0.0);
        vec4 xc0 = vec4(0.0), xc1 = vec4(0.0);
        vec4 xd0 = vec4(0.0), xd1 = vec4(0.0);
        if (idx0 + 25u < xstep) {
          xa0 = xv[idx0 + 0u];
          xa1 = xv[idx0 + 1u];
          xb0 = xv[idx0 + 8u];
          xb1 = xv[idx0 + 9u];
          xc0 = xv[idx0 + 16u];
          xc1 = xv[idx0 + 17u];
          xd0 = xv[idx0 + 24u];
          xd1 = xv[idx0 + 25u];
        } else {
          if (idx0 + 0u < xstep) xa0 = xv[idx0 + 0u];
          if (idx0 + 1u < xstep) xa1 = xv[idx0 + 1u];
          if (idx0 + 8u < xstep) xb0 = xv[idx0 + 8u];
          if (idx0 + 9u < xstep) xb1 = xv[idx0 + 9u];
          if (idx0 + 16u < xstep) xc0 = xv[idx0 + 16u];
          if (idx0 + 17u < xstep) xc1 = xv[idx0 + 17u];
          if (idx0 + 24u < xstep) xd0 = xv[idx0 + 24u];
          if (idx0 + 25u < xstep) xd1 = xv[idx0 + 25u];
        }
        uint rb = row_bytes;
        uint bb = base0 + blk * 210u;
        a0 += q6_row_acc(bb, h, pt, xa0, xa1, xb0, xb1,
                         xc0, xc1, xd0, xd1);
        if (nrows > 1u)
          a1 += q6_row_acc(bb + rb, h, pt, xa0, xa1, xb0, xb1,
                           xc0, xc1, xd0, xd1);
        if (nrows > 2u)
          a2 += q6_row_acc(bb + rb * 2u, h, pt, xa0, xa1, xb0, xb1,
                           xc0, xc1, xd0, xd1);
        if (nrows > 3u)
          a3 += q6_row_acc(bb + rb * 3u, h, pt, xa0, xa1, xb0, xb1,
                           xc0, xc1, xd0, xd1);
      }
      uint rem = nb - nfull;
      if (rem > 0u) {
        uint tasks = rem * 32u;
        for (uint t = tid; t < tasks; t += lsize) {
          uint rest = t >> 3u;
          uint tlane = t & 7u;
          uint row = rest & 3u;
          if (row >= nrows) continue;
          uint blk = nfull + (rest >> 2u);
          uint tpt = tlane & 3u;
          uint th = tlane >> 2u;
          uint idx0 = (blk << 6u) + (th << 5u) + (tpt << 1u);
          vec4 xa0 = vec4(0.0), xa1 = vec4(0.0);
          vec4 xb0 = vec4(0.0), xb1 = vec4(0.0);
          vec4 xc0 = vec4(0.0), xc1 = vec4(0.0);
          vec4 xd0 = vec4(0.0), xd1 = vec4(0.0);
          if (idx0 + 0u < xstep) xa0 = xv[idx0 + 0u];
          if (idx0 + 1u < xstep) xa1 = xv[idx0 + 1u];
          if (idx0 + 8u < xstep) xb0 = xv[idx0 + 8u];
          if (idx0 + 9u < xstep) xb1 = xv[idx0 + 9u];
          if (idx0 + 16u < xstep) xc0 = xv[idx0 + 16u];
          if (idx0 + 17u < xstep) xc1 = xv[idx0 + 17u];
          if (idx0 + 24u < xstep) xd0 = xv[idx0 + 24u];
          if (idx0 + 25u < xstep) xd1 = xv[idx0 + 25u];
          uint bb = base0 + row * row_bytes + blk * 210u;
          float acc = q6_row_acc(bb, th, tpt, xa0, xa1, xb0, xb1,
                                 xc0, xc1, xd0, xd1);
          if (row == 0u) a0 += acc;
          else if (row == 1u) a1 += acc;
          else if (row == 2u) a2 += acc;
          else a3 += acc;
        }
      }
    }
#endif
#if GEMV_FMT == 6 || GEMV_FMT == 7
    if ((lsize & 7u) == 0u) {
      did_sg = true;
      uint nb = (pc.n_in + 255u) >> 8u;
      uint lane_blk = tid >> 3u;
      uint lane = tid & 7u;
      uint h = lane & 1u;
      uint g = lane >> 1u;
      uint tw = h << 2u;
      uint word = (g << 3u) + tw;
      uint blocks_per_iter = lsize >> 3u;
      uint nfull = (nb / blocks_per_iter) * blocks_per_iter;
      for (uint blk = lane_blk; blk < nfull; blk += blocks_per_iter) {
        uint idx0 = (blk << 6u) + (g << 4u) + tw;
        vec4 xl0 = vec4(0.0), xl1 = vec4(0.0), xl2 = vec4(0.0),
             xl3 = vec4(0.0);
        vec4 xh0 = vec4(0.0), xh1 = vec4(0.0), xh2 = vec4(0.0),
             xh3 = vec4(0.0);
        if (idx0 + 11u < xstep) {
          xl0 = xv[idx0 + 0u];
          xl1 = xv[idx0 + 1u];
          xl2 = xv[idx0 + 2u];
          xl3 = xv[idx0 + 3u];
          xh0 = xv[idx0 + 8u];
          xh1 = xv[idx0 + 9u];
          xh2 = xv[idx0 + 10u];
          xh3 = xv[idx0 + 11u];
        } else {
          if (idx0 + 0u < xstep) xl0 = xv[idx0 + 0u];
          if (idx0 + 1u < xstep) xl1 = xv[idx0 + 1u];
          if (idx0 + 2u < xstep) xl2 = xv[idx0 + 2u];
          if (idx0 + 3u < xstep) xl3 = xv[idx0 + 3u];
          if (idx0 + 8u < xstep) xh0 = xv[idx0 + 8u];
          if (idx0 + 9u < xstep) xh1 = xv[idx0 + 9u];
          if (idx0 + 10u < xstep) xh2 = xv[idx0 + 10u];
          if (idx0 + 11u < xstep) xh3 = xv[idx0 + 11u];
        }
        float sxlo = (xl0.x + xl0.y + xl0.z + xl0.w) +
                     (xl1.x + xl1.y + xl1.z + xl1.w) +
                     (xl2.x + xl2.y + xl2.z + xl2.w) +
                     (xl3.x + xl3.y + xl3.z + xl3.w);
        float sxhi = (xh0.x + xh0.y + xh0.z + xh0.w) +
                     (xh1.x + xh1.y + xh1.z + xh1.w) +
                     (xh2.x + xh2.y + xh2.z + xh2.w) +
                     (xh3.x + xh3.y + xh3.z + xh3.w);
        uint rb = row_bytes >> 2u;
        uint wb = (base0 >> 2u) + blk * (GEMV_FMT == 6 ? 36u : 44u);
        a0 += q45_row_acc(wb, g, tw, word, xl0, xl1, xl2, xl3,
                          xh0, xh1, xh2, xh3, sxlo, sxhi);
        if (nrows > 1u)
          a1 += q45_row_acc(wb + rb, g, tw, word, xl0, xl1, xl2, xl3,
                            xh0, xh1, xh2, xh3, sxlo, sxhi);
        if (nrows > 2u)
          a2 += q45_row_acc(wb + rb * 2u, g, tw, word,
                            xl0, xl1, xl2, xl3,
                            xh0, xh1, xh2, xh3, sxlo, sxhi);
        if (nrows > 3u)
          a3 += q45_row_acc(wb + rb * 3u, g, tw, word,
                            xl0, xl1, xl2, xl3,
                            xh0, xh1, xh2, xh3, sxlo, sxhi);
      }
      uint rem = nb - nfull;
      if (rem > 0u) {
        uint tasks = rem * 32u;
        for (uint t = tid; t < tasks; t += lsize) {
          uint rest = t >> 3u;
          uint tlane = t & 7u;
          uint row = rest & 3u;
          if (row >= nrows) continue;
          uint blk = nfull + (rest >> 2u);
          uint th = tlane & 1u;
          uint tg = tlane >> 1u;
          uint ttw = th << 2u;
          uint tw_word = (tg << 3u) + ttw;
          uint idx0 = (blk << 6u) + (tg << 4u) + ttw;
          vec4 xl0 = vec4(0.0), xl1 = vec4(0.0), xl2 = vec4(0.0),
               xl3 = vec4(0.0);
          vec4 xh0 = vec4(0.0), xh1 = vec4(0.0), xh2 = vec4(0.0),
               xh3 = vec4(0.0);
          if (idx0 + 0u < xstep) xl0 = xv[idx0 + 0u];
          if (idx0 + 1u < xstep) xl1 = xv[idx0 + 1u];
          if (idx0 + 2u < xstep) xl2 = xv[idx0 + 2u];
          if (idx0 + 3u < xstep) xl3 = xv[idx0 + 3u];
          if (idx0 + 8u < xstep) xh0 = xv[idx0 + 8u];
          if (idx0 + 9u < xstep) xh1 = xv[idx0 + 9u];
          if (idx0 + 10u < xstep) xh2 = xv[idx0 + 10u];
          if (idx0 + 11u < xstep) xh3 = xv[idx0 + 11u];
          float sxlo = (xl0.x + xl0.y + xl0.z + xl0.w) +
                       (xl1.x + xl1.y + xl1.z + xl1.w) +
                       (xl2.x + xl2.y + xl2.z + xl2.w) +
                       (xl3.x + xl3.y + xl3.z + xl3.w);
          float sxhi = (xh0.x + xh0.y + xh0.z + xh0.w) +
                       (xh1.x + xh1.y + xh1.z + xh1.w) +
                       (xh2.x + xh2.y + xh2.z + xh2.w) +
                       (xh3.x + xh3.y + xh3.z + xh3.w);
          uint rb = row_bytes >> 2u;
          uint wb = (base0 >> 2u) + row * rb +
                    blk * (GEMV_FMT == 6 ? 36u : 44u);
          float acc = q45_row_acc(wb, tg, ttw, tw_word,
                                  xl0, xl1, xl2, xl3,
                                  xh0, xh1, xh2, xh3, sxlo, sxhi);
          if (row == 0u) a0 += acc;
          else if (row == 1u) a1 += acc;
          else if (row == 2u) a2 += acc;
          else a3 += acc;
        }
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
    uint grow = row0 + tid;
    if (pc.pad1 == 1u) total = ep_gelu_fp16(total) * aux[grow];
    else if (pc.pad1 == 2u) total = total + aux[grow];
#ifdef GEMV_PAIR
    if (g_second) outp[grow] = total;
    else outv[grow] = total;
#else
    outv[grow] = total;
#endif
  }
}
#else
#if GEMV_FMT == 6 || GEMV_FMT == 7 || GEMV_FMT == 8
// Shared-memory tiled K-quant prefill path: one workgroup computes up to
// 8 output rows for 8 tokens. Each subgroup owns two rows; activation tiles
// are staged once per 256-weight block and reused across all rows.
const uint TILE_STRIDE = 64u;
shared vec4 sx[8u * TILE_STRIDE];
#endif
shared float s_sum[4][256];

void main() {
#if GEMV_FMT == 6 || GEMV_FMT == 7 || GEMV_FMT == 8
  if (pc.pad0 != 0u) {
    uint row0 = (gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x) * 8u;
    if (row0 >= pc.n_out) return;
    uint nrows = pc.n_out - row0;
    if (nrows > 8u) nrows = 8u;
    uint tile_base = gl_WorkGroupID.y * 8u;
    uint tid = gl_LocalInvocationID.x;
    uint lsize = gl_WorkGroupSize.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint lanes = gl_SubgroupSize;
    uint rowA = row0 + sg * 2u;
    bool okA = rowA < pc.n_out;
    bool okB = rowA + 1u < pc.n_out;
    uint row_bytes = row_bytes_of(pc.n_in);
    uint baseA = okA ? rowA * row_bytes : row0 * row_bytes;
    uint baseB = okB ? baseA + row_bytes : baseA;
    uint xstep = pc.n_in >> 2u;
#if GEMV_FMT == 8
    const uint UPB = 64u;
#else
    const uint UPB = 32u;
#endif
    uint nblocks = vec_units_of(pc.n_in) / UPB;
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
    float b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;
    float b4 = 0.0, b5 = 0.0, b6 = 0.0, b7 = 0.0;
    for (uint blk = 0u; blk < nblocks; ++blk) {
      uint xbase = blk << 6u;
      for (uint i = tid; i < 8u * TILE_STRIDE; i += lsize) {
        uint t = i >> 6u;
        uint j = i & 63u;
        uint tok = tile_base + t;
        vec4 v = vec4(0.0);
        if (tok < pc.M) v = xv[tok * xstep + xbase + j];
        sx[i] = v;
      }
      barrier();
      if (okA) {
        uint ub = blk * UPB;
        for (uint lu = lane; lu < UPB; lu += lanes) {
          uint u = ub + lu;
          uint idx0, idx1;
          unit_indices(u, idx0, idx1);
          uint il0 = idx0 & 63u;
          uint il1 = idx1 & 63u;
          vec4 wloA, whiA, wloB, whiB;
          decode_unit(baseA, u, wloA, whiA);
          decode_unit(baseB, u, wloB, whiB);
#if GEMV_FMT == 8
          vec4 x0 = sx[il0];
          vec4 x1 = sx[TILE_STRIDE + il0];
          vec4 x2 = sx[2u * TILE_STRIDE + il0];
          vec4 x3 = sx[3u * TILE_STRIDE + il0];
          vec4 x4 = sx[4u * TILE_STRIDE + il0];
          vec4 x5 = sx[5u * TILE_STRIDE + il0];
          vec4 x6 = sx[6u * TILE_STRIDE + il0];
          vec4 x7 = sx[7u * TILE_STRIDE + il0];
          a0 += dot(wloA, x0); b0 += dot(wloB, x0);
          a1 += dot(wloA, x1); b1 += dot(wloB, x1);
          a2 += dot(wloA, x2); b2 += dot(wloB, x2);
          a3 += dot(wloA, x3); b3 += dot(wloB, x3);
          a4 += dot(wloA, x4); b4 += dot(wloB, x4);
          a5 += dot(wloA, x5); b5 += dot(wloB, x5);
          a6 += dot(wloA, x6); b6 += dot(wloB, x6);
          a7 += dot(wloA, x7); b7 += dot(wloB, x7);
#else
          vec4 xl0 = sx[il0], xh0 = sx[il1];
          a0 += dot(wloA, xl0) + dot(whiA, xh0);
          b0 += dot(wloB, xl0) + dot(whiB, xh0);
          vec4 xl1 = sx[TILE_STRIDE + il0], xh1 = sx[TILE_STRIDE + il1];
          a1 += dot(wloA, xl1) + dot(whiA, xh1);
          b1 += dot(wloB, xl1) + dot(whiB, xh1);
          vec4 xl2 = sx[2u * TILE_STRIDE + il0], xh2 = sx[2u * TILE_STRIDE + il1];
          a2 += dot(wloA, xl2) + dot(whiA, xh2);
          b2 += dot(wloB, xl2) + dot(whiB, xh2);
          vec4 xl3 = sx[3u * TILE_STRIDE + il0], xh3 = sx[3u * TILE_STRIDE + il1];
          a3 += dot(wloA, xl3) + dot(whiA, xh3);
          b3 += dot(wloB, xl3) + dot(whiB, xh3);
          vec4 xl4 = sx[4u * TILE_STRIDE + il0], xh4 = sx[4u * TILE_STRIDE + il1];
          a4 += dot(wloA, xl4) + dot(whiA, xh4);
          b4 += dot(wloB, xl4) + dot(whiB, xh4);
          vec4 xl5 = sx[5u * TILE_STRIDE + il0], xh5 = sx[5u * TILE_STRIDE + il1];
          a5 += dot(wloA, xl5) + dot(whiA, xh5);
          b5 += dot(wloB, xl5) + dot(whiB, xh5);
          vec4 xl6 = sx[6u * TILE_STRIDE + il0], xh6 = sx[6u * TILE_STRIDE + il1];
          a6 += dot(wloA, xl6) + dot(whiA, xh6);
          b6 += dot(wloB, xl6) + dot(whiB, xh6);
          vec4 xl7 = sx[7u * TILE_STRIDE + il0], xh7 = sx[7u * TILE_STRIDE + il1];
          a7 += dot(wloA, xl7) + dot(whiA, xh7);
          b7 += dot(wloB, xl7) + dot(whiB, xh7);
#endif
        }
      }
      barrier();
    }
    if (okA) {
      a0 = subgroupAdd(a0);
      a1 = subgroupAdd(a1);
      a2 = subgroupAdd(a2);
      a3 = subgroupAdd(a3);
      a4 = subgroupAdd(a4);
      a5 = subgroupAdd(a5);
      a6 = subgroupAdd(a6);
      a7 = subgroupAdd(a7);
      b0 = subgroupAdd(b0);
      b1 = subgroupAdd(b1);
      b2 = subgroupAdd(b2);
      b3 = subgroupAdd(b3);
      b4 = subgroupAdd(b4);
      b5 = subgroupAdd(b5);
      b6 = subgroupAdd(b6);
      b7 = subgroupAdd(b7);
      if (lane == 0u) {
        uint o = rowA;
        if (tile_base + 0u < pc.M) outv[(tile_base + 0u) * pc.n_out + o] = a0;
        if (tile_base + 1u < pc.M) outv[(tile_base + 1u) * pc.n_out + o] = a1;
        if (tile_base + 2u < pc.M) outv[(tile_base + 2u) * pc.n_out + o] = a2;
        if (tile_base + 3u < pc.M) outv[(tile_base + 3u) * pc.n_out + o] = a3;
        if (tile_base + 4u < pc.M) outv[(tile_base + 4u) * pc.n_out + o] = a4;
        if (tile_base + 5u < pc.M) outv[(tile_base + 5u) * pc.n_out + o] = a5;
        if (tile_base + 6u < pc.M) outv[(tile_base + 6u) * pc.n_out + o] = a6;
        if (tile_base + 7u < pc.M) outv[(tile_base + 7u) * pc.n_out + o] = a7;
        if (okB) {
          o = rowA + 1u;
          if (tile_base + 0u < pc.M) outv[(tile_base + 0u) * pc.n_out + o] = b0;
          if (tile_base + 1u < pc.M) outv[(tile_base + 1u) * pc.n_out + o] = b1;
          if (tile_base + 2u < pc.M) outv[(tile_base + 2u) * pc.n_out + o] = b2;
          if (tile_base + 3u < pc.M) outv[(tile_base + 3u) * pc.n_out + o] = b3;
          if (tile_base + 4u < pc.M) outv[(tile_base + 4u) * pc.n_out + o] = b4;
          if (tile_base + 5u < pc.M) outv[(tile_base + 5u) * pc.n_out + o] = b5;
          if (tile_base + 6u < pc.M) outv[(tile_base + 6u) * pc.n_out + o] = b6;
          if (tile_base + 7u < pc.M) outv[(tile_base + 7u) * pc.n_out + o] = b7;
        }
      }
    }
    return;
  }
#endif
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
