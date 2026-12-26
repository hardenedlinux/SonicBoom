// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Shared portable helpers for the Vulkan TTS / vocoder shaders. BF16 is
// stored as packed little-endian 16-bit halves inside 32-bit words so no
// storage16 (or float16/int8) device extension is required; all arithmetic is
// FP32 and every rounding step mirrors SonicBoom's CUDA TTS kernels.

#ifndef TTS_COMMON_GLSL
#define TTS_COMMON_GLSL

const float TTS_NEG_INF = -3.402823466e38;

// Round-to-nearest-even FP32 -> BF16 bit pattern (matches f_to_bf_bits).
uint tts_f32_to_bf16_bits(float f) {
  uint bits = floatBitsToUint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16u) | 0x40u;
  uint r = bits + 0x7fffu + ((bits >> 16u) & 1u);
  return r >> 16u;
}

float tts_bf16_bits_to_f32(uint h) {
  return uintBitsToFloat((h & 0xFFFFu) << 16u);
}

float tts_bf16_lo(uint word) {
  return uintBitsToFloat((word & 0xFFFFu) << 16u);
}

float tts_bf16_hi(uint word) {
  return uintBitsToFloat(word & 0xFFFF0000u);
}

// Read a BF16 element from a uint-packed buffer at BF16 element index.
#define tts_ld_bf16(buf, idx)                                           \
  (((uint(idx) & 1u) == 0u) ? tts_bf16_lo((buf)[uint(idx) >> 1u])       \
                            : tts_bf16_hi((buf)[uint(idx) >> 1u]))

// Pack a rounded BF16 pair into one word.
uint tts_pack_bf16_pair(float v0, float v1) {
  return (tts_f32_to_bf16_bits(v0) & 0xFFFFu) |
         (tts_f32_to_bf16_bits(v1) << 16u);
}

// Raw-float access from a uint-typed storage buffer (for F32 buffers shared
// with the uint-typed bindings used by mixed shaders).
#define tts_ld_f32(buf, idx) uintBitsToFloat((buf)[uint(idx)])

uint tts_st_f32(float v) { return floatBitsToUint(v); }

// erf approximation (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7).
float tts_erf(float x) {
  float s = (x < 0.0) ? -1.0 : 1.0;
  float ax = abs(x);
  float t = 1.0 / (1.0 + 0.3275911 * ax);
  float poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
                  0.284496736) *
                     t +
                 0.254829592) *
                t);
  float y = 1.0 - poly * exp(-ax * ax);
  return s * y;
}

#endif
