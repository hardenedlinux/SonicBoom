// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
// Shared helpers for the format-specialized Vulkan MoE/Track-2 shaders.
// Portable Vulkan 1.2: aligned uint reads, bit unpacking, no extension
// requirements beyond dynamic subgroup operations.

#define MOE_RD8(B, off) \
  (((B)[(off) >> 2u] >> (((off) & 3u) << 3u)) & 0xFFu)
#define MOE_RDU16(B, off) \
  (((B)[(off) >> 2u] >> (((off) & 2u) << 3u)) & 0xFFFFu)
#define MOE_RDF16(B, off) \
  (unpackHalf2x16((B)[(off) >> 2u] >> (((off) & 2u) << 3u)).x)
#define MOE_RDEVEN32(B, off) \
  ((((off) & 2u) == 0u) \
       ? (B)[(off) >> 2u] \
       : (((B)[(off) >> 2u] >> 16u) | ((B)[((off) >> 2u) + 1u] << 16u)))

int s8_from(uint v) {
  return int(v) - int((v & 0x80u) << 1u);
}

vec4 bytes4_to_vec4(uint p) {
  return vec4(float(p & 0xFFu), float((p >> 8u) & 0xFFu),
              float((p >> 16u) & 0xFFu), float(p >> 24u));
}

void moe_k4_scale_min(uint A, uint B, uint C, uint j, out uint sc,
                      out uint mn) {
  if (j < 4u) {
    uint sh = j << 3u;
    sc = (A >> sh) & 63u;
    mn = (B >> sh) & 63u;
  } else {
    uint sh = (j - 4u) << 3u;
    uint a = (A >> sh) & 0xFFu;
    uint b = (B >> sh) & 0xFFu;
    uint c = (C >> sh) & 0xFFu;
    sc = (c & 0xFu) | ((a >> 6u) << 4u);
    mn = (c >> 4u) | ((b >> 6u) << 4u);
  }
}

void moe_q4k_pair(uint hw0, uint A, uint B, uint C, uint qw, uint g,
                  out vec4 wlo, out vec4 whi) {
  vec2 hd = unpackHalf2x16(hw0);
  float d = hd.x;
  float dm = hd.y;
  uint j0 = g << 1u;
  uint sc0, sc1, mn0, mn1;
  moe_k4_scale_min(A, B, C, j0, sc0, mn0);
  moe_k4_scale_min(A, B, C, j0 + 1u, sc1, mn1);
  vec4 qlo = bytes4_to_vec4(qw & 0x0F0F0F0Fu);
  vec4 qhi = bytes4_to_vec4((qw >> 4u) & 0x0F0F0F0Fu);
  wlo = (d * float(sc0)) * qlo - vec4(dm * float(mn0));
  whi = (d * float(sc1)) * qhi - vec4(dm * float(mn1));
}

void moe_q5k_pair(uint hw0, uint A, uint B, uint C, uint qhw, uint qw,
                  uint g, out vec4 wlo, out vec4 whi) {
  vec2 hd = unpackHalf2x16(hw0);
  float d = hd.x;
  float dm = hd.y;
  uint j0 = g << 1u;
  uint sc0, sc1, mn0, mn1;
  moe_k4_scale_min(A, B, C, j0, sc0, mn0);
  moe_k4_scale_min(A, B, C, j0 + 1u, sc1, mn1);
  uint bl = (qhw >> j0) & 0x01010101u;
  uint bh = (qhw >> (j0 + 1u)) & 0x01010101u;
  vec4 qlo = bytes4_to_vec4((qw & 0x0F0F0F0Fu) | (bl << 4u));
  vec4 qhi = bytes4_to_vec4(((qw >> 4u) & 0x0F0F0F0Fu) | (bh << 4u));
  wlo = (d * float(sc0)) * qlo - vec4(dm * float(mn0));
  whi = (d * float(sc1)) * qhi - vec4(dm * float(mn1));
}

vec4 moe_q6k_vec(uint qlw, uint qhw, uint sbyte, float d, uint q) {
  uint nib = ((q >= 2u) ? (qlw >> 4u) : qlw) & 0x0F0F0F0Fu;
  uint qb = (qhw >> (q << 1u)) & 0x03030303u;
  vec4 qv = bytes4_to_vec4(nib | (qb << 4u)) - vec4(32.0);
  int sv = s8_from(sbyte);
  return qv * (d * float(sv));
}

vec4 moe_q8_0_vec(uint qw, float d) {
  vec4 q = bytes4_to_vec4(qw);
  q = q - 256.0 * step(128.0, q);
  return q * d;
}

void moe_q4k_seg_from(uint hw0, uint A, uint B, uint C, uint qw, uint g,
                      uint hi, out vec4 wv) {
  vec2 hd = unpackHalf2x16(hw0);
  float d = hd.x;
  float dm = hd.y;
  uint j = (g << 1u) + hi;
  uint sc, mn;
  moe_k4_scale_min(A, B, C, j, sc, mn);
  uint nib = (hi != 0u) ? ((qw >> 4u) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
  wv = (d * float(sc)) * bytes4_to_vec4(nib) - vec4(dm * float(mn));
}

void moe_q5k_seg_from(uint hw0, uint A, uint B, uint C, uint qhw, uint qw,
                      uint g, uint hi, out vec4 wv) {
  vec2 hd = unpackHalf2x16(hw0);
  float d = hd.x;
  float dm = hd.y;
  uint j = (g << 1u) + hi;
  uint sc, mn;
  moe_k4_scale_min(A, B, C, j, sc, mn);
  uint bit = (qhw >> j) & 0x01010101u;
  uint nib = (hi != 0u) ? ((qw >> 4u) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
  uint q = nib | (bit << 4u);
  wv = (d * float(sc)) * bytes4_to_vec4(q) - vec4(dm * float(mn));
}

float moe_scalar_k4_from(uint hw0, uint A, uint B, uint C, uint qb,
                         uint qhbit, uint g, uint r) {
  vec2 hd = unpackHalf2x16(hw0);
  float d = hd.x;
  float dm = hd.y;
  uint j = (g << 1u) + ((r >= 32u) ? 1u : 0u);
  uint sc, mn;
  moe_k4_scale_min(A, B, C, j, sc, mn);
  uint nib = (r >= 32u) ? (qb >> 4u) : (qb & 0xFu);
  float q = float(nib) + (qhbit != 0u ? 16.0 : 0.0);
  return d * float(sc) * q - dm * float(mn);
}

float moe_scalar_q6_from(uint ql_low, uint ql_high, uint qh, uint sbyte,
                         float d, uint quarter) {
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
  int sv = s8_from(sbyte);
  return d * float(sv) * float(int(q) - 32);
}
