// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Shared helpers for the reference quantizers (internal header).
//
// These are the same helper definitions llama.cpp's reference quantizers use
// (MIT; see LICENSES/ggml-MIT.txt). They are header-inline so every quantizer
// translation unit works from one definition.

#pragma once

#include <bit>
#include <cstdint>

namespace sonicboom::quant::detail {

inline int nearest_int(float x) {
  const float v = x + 12582912.0f;
  return int((std::bit_cast<uint32_t>(v) & 0x007fffff) - 0x00400000);
}

inline uint16_t fp32_to_fp16(float value) {
  uint32_t x = std::bit_cast<uint32_t>(value);
  uint32_t sign = (x >> 16) & 0x8000;
  int exp = int((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000;
    const int shift = 14 - exp;
    uint32_t result = mant >> shift;
    const uint32_t rem = mant & ((uint32_t(1) << shift) - 1);
    const uint32_t halfway = uint32_t(1) << (shift - 1);
    if (rem > halfway || (rem == halfway && (result & 1))) ++result;
    return uint16_t(sign | result);
  }
  if (exp >= 31) return uint16_t(sign | 0x7c00 | (mant ? 0x0200 : 0));
  uint32_t result = (uint32_t(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (result & 1))) ++result;
  return uint16_t(sign | result);
}

inline float fp16_to_fp32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 31, mant = h & 1023, bits;
  if (!exp) {
    if (!mant) {
      bits = sign;
    } else {
      exp = 113;
      while (!(mant & 0x400)) {
        mant <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((mant & 1023) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

} // namespace sonicboom::quant::detail
