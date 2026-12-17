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

// Reference dequantization tests for the ggml Q3_K / Q4_K / Q5_K formats.
//
// Coverage:
//   - known-value reconstruction (hand-computed anchors)
//   - block-boundary / multi-block dequantization
//   - scale/min edge cases and signed-value reconstruction (q3_K hmask)
//   - invalid / truncated / oversized buffers (QuantizedTensor::valid(),
//     dequantize_f32 rejection)
//   - random differential against a verbatim ggml baseline (bit-exact)
//   - real-model differential against the target Gemma 4 E4B GGUF (skipped
//     cleanly when the model file is absent)

#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_tensor.h>

#include <sonicboom/gguf/reader.h>

#include "../../core/src/quant/foreign_dequant.h"
#include "../../core/src/quant/quantize_q5_k.h"

#include "ggml_baseline.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace sbquant = sonicboom::quant;
namespace sbgguf = sonicboom::gguf;
namespace baseline = ggml_baseline;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

constexpr uint16_t kFp16_1p0 = 0x3C00;
constexpr uint16_t kFp16_0p5 = 0x3800;
constexpr uint16_t kFp16_0p0 = 0x0000;

void push_u16(std::vector<std::byte>& b, uint16_t v) {
  b.push_back(std::byte(v & 0xFF));
  b.push_back(std::byte(v >> 8));
}

// Build one serialized q4_K block (144 bytes).
std::vector<std::byte> make_q4k(uint16_t d, uint16_t dmin,
                                const std::array<uint8_t, 12>& scales,
                                const std::array<uint8_t, 128>& qs) {
  std::vector<std::byte> b;
  b.reserve(144);
  push_u16(b, d);
  push_u16(b, dmin);
  for (uint8_t s : scales) b.push_back(std::byte(s));
  for (uint8_t q : qs) b.push_back(std::byte(q));
  return b;
}

// Build one serialized q5_K block (176 bytes).
std::vector<std::byte> make_q5k(uint16_t d, uint16_t dmin,
                                const std::array<uint8_t, 12>& scales,
                                const std::array<uint8_t, 32>& qh,
                                const std::array<uint8_t, 128>& qs) {
  std::vector<std::byte> b;
  b.reserve(176);
  push_u16(b, d);
  push_u16(b, dmin);
  for (uint8_t s : scales) b.push_back(std::byte(s));
  for (uint8_t h : qh) b.push_back(std::byte(h));
  for (uint8_t q : qs) b.push_back(std::byte(q));
  return b;
}

// Build one serialized q3_K block (110 bytes): hmask[32] qs[64] scales[12] d[2].
std::vector<std::byte> make_q3k(uint16_t d,
                                const std::array<uint8_t, 32>& hmask,
                                const std::array<uint8_t, 64>& qs,
                                const std::array<uint8_t, 12>& scales) {
  std::vector<std::byte> b;
  b.reserve(110);
  for (uint8_t h : hmask) b.push_back(std::byte(h));
  for (uint8_t q : qs) b.push_back(std::byte(q));
  for (uint8_t s : scales) b.push_back(std::byte(s));
  push_u16(b, d);
  return b;
}

// --- known-value tests ------------------------------------------------------

void test_q4k_known_values() {
  // d=1.0, dmin=0.0, all scales -> sc=1 / min=0.
  std::array<uint8_t, 12> scales{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};

  // Case 1: qs all zero -> all 256 elements 0.0.
  {
    std::array<uint8_t, 128> qs{};
    auto block = make_q4k(kFp16_1p0, kFp16_0p0, scales, qs);
    std::vector<float> out(256, 123.0f);
    sbquant::dequantize_q4_K(block, 1, out.data());
    bool all_zero = true;
    for (float v : out)
      if (v != 0.0f) all_zero = false;
    check(all_zero, "q4_K: zero quants -> all 0.0");
  }

  // Case 2: qs[0]=0x3F -> element 0 = 15, element 32 = 3, rest 0.
  {
    std::array<uint8_t, 128> qs{};
    qs[0] = 0x3F;
    auto block = make_q4k(kFp16_1p0, kFp16_0p0, scales, qs);
    std::vector<float> out(256);
    sbquant::dequantize_q4_K(block, 1, out.data());
    check(out[0] == 15.0f && out[32] == 3.0f, "q4_K: nibble reconstruction");
    bool rest_zero = true;
    for (int i = 0; i < 256; ++i)
      if (i != 0 && i != 32 && out[i] != 0.0f) rest_zero = false;
    check(rest_zero, "q4_K: remaining elements zero");
  }

  // Case 3: half value 0.5 -> element 0 = 0.5 * 15 = 7.5.
  {
    std::array<uint8_t, 128> qs{};
    qs[0] = 0x0F;  // low nibble 15
    auto block = make_q4k(kFp16_0p5, kFp16_0p0, scales, qs);
    std::vector<float> out(256);
    sbquant::dequantize_q4_K(block, 1, out.data());
    check(out[0] == 7.5f, "q4_K: half scale 0.5 -> 7.5");
  }
}

void test_q5k_known_values() {
  std::array<uint8_t, 12> scales{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
  std::array<uint8_t, 32> qh{};
  std::array<uint8_t, 128> qs{};

  // Case 1: all zero -> all 0.0.
  {
    auto block = make_q5k(kFp16_1p0, kFp16_0p0, scales, qh, qs);
    std::vector<float> out(256, 5.0f);
    sbquant::dequantize_q5_K(block, 1, out.data());
    bool all_zero = true;
    for (float v : out)
      if (v != 0.0f) all_zero = false;
    check(all_zero, "q5_K: zero quants -> all 0.0");
  }

  // Case 2: qs[0]=0x0F (low 15), qh[0]=0x01 -> element 0 = 31, element 32 = 0.
  {
    std::array<uint8_t, 32> qh2{};
    std::array<uint8_t, 128> qs2{};
    qs2[0] = 0x0F;
    qh2[0] = 0x01;
    auto block = make_q5k(kFp16_1p0, kFp16_0p0, scales, qh2, qs2);
    std::vector<float> out(256);
    sbquant::dequantize_q5_K(block, 1, out.data());
    check(out[0] == 31.0f && out[32] == 0.0f, "q5_K: high-bit reconstruction");
  }
}

void test_q3k_known_values() {
  // d=1.0, scales raw all zero -> unpacked scales all 0 -> dl = 1.0*(0-32) = -32.
  std::array<uint8_t, 12> scales{};  // all zero
  std::array<uint8_t, 32> hmask_lo{};  // all 0 -> subtract 4
  std::array<uint8_t, 32> hmask_hi{};  // all 0xFF -> no subtract
  hmask_hi.fill(0xFF);
  std::array<uint8_t, 64> qs_hi{};  // all 0xFF -> value 3
  qs_hi.fill(0xFF);
  std::array<uint8_t, 64> qs_lo{};  // all 0 -> value 0

  // Case 1: hmask=0, qs=0xFF -> dl=-32, value=3-4=-1 -> 32.0.
  {
    auto block = make_q3k(kFp16_1p0, hmask_lo, qs_hi, scales);
    std::vector<float> out(256);
    sbquant::dequantize_q3_K(block, 1, out.data());
    bool all_32 = true;
    for (float v : out)
      if (v != 32.0f) all_32 = false;
    check(all_32, "q3_K: hmask=0 signed reconstruction -> 32.0");
  }

  // Case 2: hmask=0xFF, qs=0xFF -> value=3 -> -32*3 = -96.0.
  {
    auto block = make_q3k(kFp16_1p0, hmask_hi, qs_hi, scales);
    std::vector<float> out(256);
    sbquant::dequantize_q3_K(block, 1, out.data());
    bool all_neg96 = true;
    for (float v : out)
      if (v != -96.0f) all_neg96 = false;
    check(all_neg96, "q3_K: hmask=1 unsigned reconstruction -> -96.0");
  }

  // Case 3: hmask=0xFF, qs=0x00 -> value 0 -> 0.0.
  {
    auto block = make_q3k(kFp16_1p0, hmask_hi, qs_lo, scales);
    std::vector<float> out(256, 7.0f);
    sbquant::dequantize_q3_K(block, 1, out.data());
    bool all_zero = true;
    for (float v : out)
      if (v != 0.0f) all_zero = false;
    check(all_zero, "q3_K: zero quants -> 0.0");
  }
}

// --- negative-subnormal scale regression -----------------------------------

// A block scale (d / dmin) stored as a negative *subnormal* half must keep its
// sign. The baseline's half->float once dropped the sign for subnormals, which
// silently flipped every dequantized element for such blocks (random data
// produces them; real GGUF scales are positive, so the model diff missed it).
void test_negative_subnormal_scale() {
  // 0x8278: sign=1, exp=0, mant=0x278 -> -632 * 2^-24 = -0x1.3cp-15.
  constexpr uint16_t kFp16_neg_sub = 0x8278;

  std::array<uint8_t, 12> scales{};  // all 0
  scales[0] = 1;                     // sub-block 0: sc=1, m=0
  std::array<uint8_t, 128> qs{};
  qs[0] = 0x01;  // low nibble 1, high nibble 0

  auto block = make_q4k(kFp16_neg_sub, kFp16_0p0, scales, qs);
  float out[256];
  sbquant::dequantize_q4_K(block, 1, out);

  // d * sc * (q&0xF) - dmin*m = -0x1.3cp-15 * 1 * 1 - 0.
  check(out[0] < 0.0f, "q4_K: negative subnormal d keeps sign");
  check(out[0] == -0x1.3cp-15f, "q4_K: negative subnormal d exact value");
}

// --- multi-block / boundary tests ------------------------------------------

void test_multi_block() {
  std::array<uint8_t, 12> scales{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
  std::array<uint8_t, 128> qs{};
  qs[0] = 0x0F;  // low nibble 15 in block 0
  auto b0 = make_q4k(kFp16_1p0, kFp16_0p0, scales, qs);

  std::array<uint8_t, 128> qs2{};
  qs2[0] = 0x08;  // low nibble 8 in block 1
  auto b1 = make_q4k(kFp16_1p0, kFp16_0p0, scales, qs2);

  std::vector<std::byte> both;
  both.insert(both.end(), b0.begin(), b0.end());
  both.insert(both.end(), b1.begin(), b1.end());

  std::vector<float> out(512);
  sbquant::dequantize_q4_K(both, 2, out.data());
  check(out[0] == 15.0f, "q4_K multi-block: block 0 element 0");
  check(out[256] == 8.0f, "q4_K multi-block: block 1 element 0 (boundary)");
}

// --- single-row dequantization ---------------------------------------------

void test_dequantize_row() {
  std::array<uint8_t, 12> scales{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};

  // Four distinct q4_K blocks: rows 0 and 1 each span two blocks (width 512).
  auto block_with = [&](uint8_t q0) {
    std::array<uint8_t, 128> qs{};
    qs[0] = q0;
    return make_q4k(kFp16_1p0, kFp16_0p0, scales, qs);
  };
  auto b0 = block_with(0x01);  // element 0 = 1
  auto b1 = block_with(0x02);  // element 0 = 2
  auto b2 = block_with(0x03);  // element 0 = 3
  auto b3 = block_with(0x04);  // element 0 = 4

  std::vector<std::byte> bytes;
  for (auto* b : {&b0, &b1, &b2, &b3}) bytes.insert(bytes.end(), b->begin(), b->end());

  sbquant::QuantizedTensor W(sbquant::QuantType::Q4_K, {512, 2}, bytes);
  check(W.valid(), "row dequant: 2-D tensor valid");

  std::vector<float> full(1024);
  check(sbquant::dequantize_f32(W, full.data(), 1024), "row dequant: full dequant ok");

  std::vector<float> row(512, -1.0f);
  check(sbquant::dequantize_row_f32(W, 0, row.data(), 512), "row dequant: row 0 ok");
  check(row[0] == 1.0f && row[256] == 2.0f, "row dequant: row 0 block values");
  check(row == std::vector<float>(full.begin(), full.begin() + 512),
        "row dequant: row 0 == full[0..512)");

  check(sbquant::dequantize_row_f32(W, 1, row.data(), 512), "row dequant: row 1 ok");
  check(row[0] == 3.0f && row[256] == 4.0f, "row dequant: row 1 block values");
  check(row == std::vector<float>(full.begin() + 512, full.end()),
        "row dequant: row 1 == full[512..1024)");

  // Validation: out-of-range row, 1-D tensor, and short output all rejected.
  check(!sbquant::dequantize_row_f32(W, 2, row.data(), 512), "row dequant: rejects row >= n_rows");
  check(!sbquant::dequantize_row_f32(W, 0, row.data(), 511), "row dequant: rejects short output");
  {
    sbquant::QuantizedTensor flat(sbquant::QuantType::Q4_K, {512}, bytes);
    check(!sbquant::dequantize_row_f32(flat, 0, row.data(), 512),
          "row dequant: rejects 1-D tensor");
  }
}

// --- invalid / truncated / oversized ---------------------------------------

void test_validation() {
  std::array<uint8_t, 12> scales{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
  std::array<uint8_t, 128> qs{};
  auto good = make_q4k(kFp16_1p0, kFp16_0p0, scales, qs);  // 144 bytes

  // Exact-size tensor is valid.
  {
    auto qt = sbquant::quantized_tensor_from_gguf(12, {256}, good);
    check(qt.has_value() && qt->valid(), "q4_K: exact 144 bytes valid");
    std::vector<float> out(256);
    check(sbquant::dequantize_f32(*qt, out.data(), 256), "q4_K: dequantize_f32 ok");
  }

  // Truncated (143 bytes) -> invalid.
  {
    std::vector<std::byte> trunc(good.begin(), good.end() - 1);
    auto qt = sbquant::quantized_tensor_from_gguf(12, {256}, trunc);
    check(qt.has_value() && !qt->valid(), "q4_K: 143 bytes invalid (truncated)");
    std::vector<float> out(256);
    check(!sbquant::dequantize_f32(*qt, out.data(), 256),
          "q4_K: dequantize_f32 rejects truncated");
  }

  // Oversized (145 bytes) -> invalid.
  {
    auto over = good;
    over.push_back(std::byte(0));
    auto qt = sbquant::quantized_tensor_from_gguf(12, {256}, over);
    check(qt.has_value() && !qt->valid(), "q4_K: 145 bytes invalid (oversized)");
  }

  // Non-multiple element count still packs ceil() blocks; 257 elements -> 2 blocks.
  {
    auto qt = sbquant::quantized_tensor_from_gguf(12, {257}, std::span<const std::byte>());
    check(qt.has_value() && qt->num_blocks() == 2, "q4_K: 257 elements -> 2 blocks");
  }

  // Insufficient output capacity rejected.
  {
    auto qt = sbquant::quantized_tensor_from_gguf(12, {256}, good);
    std::vector<float> out(255);
    check(!sbquant::dequantize_f32(*qt, out.data(), 255),
          "q4_K: out capacity < numel rejected");
  }

  // Unknown ggml type id -> nullopt bridge.
  {
    auto qt = sbquant::quantized_tensor_from_gguf(0, {256}, good);  // id 0 = f32
    check(!qt.has_value(), "quantized_tensor_from_gguf: f32 id -> nullopt");
  }
}

// --- random differential vs baseline -----------------------------------------

void test_differential_random() {
  std::mt19937 rng(0x5EED);
  auto rand_finite_half = [&]() -> uint16_t {
    uint16_t h;
    do {
      h = uint16_t(rng());
    } while (((h >> 10) & 0x1F) == 0x1F);  // avoid Inf/NaN
    return h;
  };
  auto rand_byte = [&]() -> uint8_t { return uint8_t(rng()); };

  const int kBlocks = 400;
  int mismatches = 0;

  // q4_K
  for (int i = 0; i < kBlocks; ++i) {
    std::vector<std::byte> b(144);
    uint16_t d = rand_finite_half(), dmin = rand_finite_half();
    b[0] = std::byte(d & 0xFF); b[1] = std::byte(d >> 8);
    b[2] = std::byte(dmin & 0xFF); b[3] = std::byte(dmin >> 8);
    for (int j = 4; j < 144; ++j) b[j] = std::byte(rand_byte());

    std::vector<float> mine(256), ref(256);
    sbquant::dequantize_q4_K(b, 1, mine.data());
    baseline::dequantize_row_q4_K(reinterpret_cast<const baseline::block_q4_K*>(b.data()),
                                ref.data(), 256);
    for (int j = 0; j < 256; ++j)
      if (mine[j] != ref[j]) ++mismatches;
  }

  // q5_K
  for (int i = 0; i < kBlocks; ++i) {
    std::vector<std::byte> b(176);
    uint16_t d = rand_finite_half(), dmin = rand_finite_half();
    b[0] = std::byte(d & 0xFF); b[1] = std::byte(d >> 8);
    b[2] = std::byte(dmin & 0xFF); b[3] = std::byte(dmin >> 8);
    for (int j = 4; j < 176; ++j) b[j] = std::byte(rand_byte());

    std::vector<float> mine(256), ref(256);
    sbquant::dequantize_q5_K(b, 1, mine.data());
    baseline::dequantize_row_q5_K(reinterpret_cast<const baseline::block_q5_K*>(b.data()),
                                ref.data(), 256);
    for (int j = 0; j < 256; ++j)
      if (mine[j] != ref[j]) ++mismatches;
  }

  // q3_K
  for (int i = 0; i < kBlocks; ++i) {
    std::vector<std::byte> b(110);
    for (int j = 0; j < 108; ++j) b[j] = std::byte(rand_byte());
    uint16_t d = rand_finite_half();
    b[108] = std::byte(d & 0xFF); b[109] = std::byte(d >> 8);

    std::vector<float> mine(256), ref(256);
    sbquant::dequantize_q3_K(b, 1, mine.data());
    baseline::dequantize_row_q3_K(reinterpret_cast<const baseline::block_q3_K*>(b.data()),
                                ref.data(), 256);
    for (int j = 0; j < 256; ++j)
      if (mine[j] != ref[j]) ++mismatches;
  }

  // IQ4_NL (32-element blocks)
  for (int i = 0; i < kBlocks; ++i) {
    for (int blocks : {1, 8}) {
      std::vector<std::byte> b(size_t(blocks) * 18);
      for (size_t j = 2; j < b.size(); j += 18) {
        for (int k = 0; k < 16; ++k) b[j + k] = std::byte(rand_byte());
        uint16_t d = rand_finite_half();
        b[j - 2] = std::byte(d & 0xFF);
        b[j - 1] = std::byte(d >> 8);
      }
      std::vector<float> mine(blocks * 32), ref(blocks * 32);
      sbquant::dequantize_iq4_nl(b, blocks, mine.data());
      baseline::dequantize_row_iq4_nl(
          reinterpret_cast<const baseline::block_iq4_nl*>(b.data()), ref.data(),
          blocks * 32);
      for (int j = 0; j < blocks * 32; ++j)
        if (mine[j] != ref[j]) ++mismatches;
    }
  }

  // IQ2_S / IQ3_XXS / IQ3_S
  for (int i = 0; i < kBlocks; ++i) {
    {
      std::vector<std::byte> b(82);
      for (int j = 2; j < 82; ++j) b[j] = std::byte(rand_byte());
      uint16_t d = rand_finite_half();
      b[0] = std::byte(d & 0xFF); b[1] = std::byte(d >> 8);
      std::vector<float> mine(256), ref(256);
      sbquant::dequantize_iq2_s(b, 1, mine.data());
      baseline::dequantize_row_iq2_s(
          reinterpret_cast<const baseline::block_iq2_s*>(b.data()), ref.data(), 256);
      for (int j = 0; j < 256; ++j)
        if (mine[j] != ref[j]) ++mismatches;
    }
    {
      std::vector<std::byte> b(98);
      for (int j = 2; j < 98; ++j) b[j] = std::byte(rand_byte());
      uint16_t d = rand_finite_half();
      b[0] = std::byte(d & 0xFF); b[1] = std::byte(d >> 8);
      std::vector<float> mine(256), ref(256);
      sbquant::dequantize_iq3_xxs(b, 1, mine.data());
      baseline::dequantize_row_iq3_xxs(
          reinterpret_cast<const baseline::block_iq3_xxs*>(b.data()), ref.data(), 256);
      for (int j = 0; j < 256; ++j)
        if (mine[j] != ref[j]) ++mismatches;
    }
    {
      std::vector<std::byte> b(110);
      for (int j = 2; j < 110; ++j) b[j] = std::byte(rand_byte());
      uint16_t d = rand_finite_half();
      b[0] = std::byte(d & 0xFF); b[1] = std::byte(d >> 8);
      std::vector<float> mine(256), ref(256);
      sbquant::dequantize_iq3_s(b, 1, mine.data());
      baseline::dequantize_row_iq3_s(
          reinterpret_cast<const baseline::block_iq3_s*>(b.data()), ref.data(), 256);
      for (int j = 0; j < 256; ++j)
        if (mine[j] != ref[j]) ++mismatches;
    }
  }

  check(mismatches == 0, "differential: bit-exact vs ggml baseline (random blocks)");
  if (mismatches != 0)
    std::cerr << "  differential mismatches: " << mismatches << " / "
              << (6 * kBlocks * 256) << "\n";
}

// --- real-model differential (skipped when model absent) -------------------

void test_differential_model() {
  std::vector<std::string> candidates;
  if (const char* env = std::getenv("SONICBOOM_GEMMA_GGUF")) candidates.push_back(env);
#ifdef SONICBOOM_SRC_DIR
  candidates.push_back(std::string(SONICBOOM_SRC_DIR) +
                       "/models/gemma-4-E4B-it-Q5_K_M.gguf");
#endif
  candidates.push_back("models/gemma-4-E4B-it-Q5_K_M.gguf");

  std::string path;
  for (const auto& c : candidates)
    if (std::filesystem::exists(c)) { path = c; break; }
  if (path.empty()) {
    std::cout << "  (skipped: Gemma 4 model not found)\n";
    return;
  }

  auto r = sbgguf::Reader::load(path);
  if (!r) {
    check(false, "model differential: failed to load model");
    return;
  }

  int tensors_checked = 0;
  int blocks_checked = 0;
  int mismatches = 0;

  // Dequantize the first `n_blocks` of a tensor both ways and compare.
  auto compare_tensor = [&](const sbgguf::TensorInfo& t, uint64_t n_blocks) {
    auto data = r->tensor_data(t);
    if (!data || !t.byte_size) return;
    auto qt = sbquant::quantized_tensor_from_gguf(t.type, t.dims, *data);
    if (!qt || !qt->valid()) return;
    const uint32_t bpb = qt->bytes_per_block();
    if (qt->num_blocks() < n_blocks) n_blocks = qt->num_blocks();
    if (n_blocks == 0) return;

    std::span<const std::byte> sub = data->first(n_blocks * bpb);
    std::vector<float> mine(n_blocks * 256), ref(n_blocks * 256);

    switch (qt->type()) {
      case sbquant::QuantType::Q3_K:
        sbquant::dequantize_q3_K(sub, n_blocks, mine.data());
        baseline::dequantize_row_q3_K(
            reinterpret_cast<const baseline::block_q3_K*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::Q4_K:
        sbquant::dequantize_q4_K(sub, n_blocks, mine.data());
        baseline::dequantize_row_q4_K(
            reinterpret_cast<const baseline::block_q4_K*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::Q5_K:
        sbquant::dequantize_q5_K(sub, n_blocks, mine.data());
        baseline::dequantize_row_q5_K(
            reinterpret_cast<const baseline::block_q5_K*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::Q6_K:
        sbquant::dequantize_q6_K(sub, n_blocks, mine.data());
        baseline::dequantize_row_q6_K(
            reinterpret_cast<const baseline::block_q6_K*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::Q4_0:
      case sbquant::QuantType::Q5_0:
      case sbquant::QuantType::Q8_0:
        // The sampled tensors are K-quants; these types have no reference path
        // here, so skip rather than compare two untouched buffers.
        return;
      case sbquant::QuantType::IQ3_XXS:
        sbquant::dequantize_iq3_xxs(sub, n_blocks, mine.data());
        baseline::dequantize_row_iq3_xxs(
            reinterpret_cast<const baseline::block_iq3_xxs*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::IQ3_S:
        sbquant::dequantize_iq3_s(sub, n_blocks, mine.data());
        baseline::dequantize_row_iq3_s(
            reinterpret_cast<const baseline::block_iq3_s*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::IQ2_S:
        sbquant::dequantize_iq2_s(sub, n_blocks, mine.data());
        baseline::dequantize_row_iq2_s(
            reinterpret_cast<const baseline::block_iq2_s*>(sub.data()), ref.data(),
            int64_t(n_blocks * 256));
        break;
      case sbquant::QuantType::IQ4_NL: {
        const uint64_t n_elems = n_blocks * 32;
        sbquant::dequantize_iq4_nl(sub, n_blocks, mine.data());
        baseline::dequantize_row_iq4_nl(
            reinterpret_cast<const baseline::block_iq4_nl*>(sub.data()), ref.data(),
            int64_t(n_elems));
        for (uint64_t i = 0; i < n_elems; ++i)
          if (mine[i] != ref[i]) ++mismatches;
        tensors_checked += 1;
        blocks_checked += int(n_blocks);
        return;
      }
    }

    for (uint64_t i = 0; i < n_blocks * 256; ++i)
      if (mine[i] != ref[i]) ++mismatches;

    for (uint64_t i = 0; i < n_blocks * 256; ++i)
      if (mine[i] != ref[i]) ++mismatches;
    tensors_checked += 1;
    blocks_checked += int(n_blocks);
  };

  // Representative tensors for each format (present in the target model).
  const char* q3[] = {"token_embd.weight", "blk.0.attn_q.weight",
                      "blk.0.ffn_gate.weight"};
  const char* q4[] = {"blk.0.attn_output.weight", "per_layer_token_embd.weight"};
  const char* q5[] = {"blk.0.attn_v.weight", "blk.0.ffn_down.weight"};

  for (const char* name : q3)
    if (const auto* t = r->tensor(name)) compare_tensor(*t, 16);
  for (const char* name : q4)
    if (const auto* t = r->tensor(name)) compare_tensor(*t, 16);
  for (const char* name : q5)
    if (const auto* t = r->tensor(name)) compare_tensor(*t, 16);

  std::cout << "  model differential: " << tensors_checked << " tensors, "
            << blocks_checked << " blocks compared\n";
  check(tensors_checked >= 3, "model differential: sampled >= 3 tensors");
  check(mismatches == 0, "model differential: bit-exact vs ggml baseline");
}

void test_q6k_quanttype_reference() {
  std::mt19937 rng(0x6A6B);
  std::vector<std::byte> bytes(2 * 210);
  for (auto& v : bytes) v = std::byte(uint8_t(rng()));
  for (size_t b = 0; b < 2; ++b) {
    const uint16_t d = 0x2C00;  // finite 1/16 scale
    bytes[b * 210 + 208] = std::byte(d & 0xff);
    bytes[b * 210 + 209] = std::byte(d >> 8);
  }
  auto mapped = sbquant::quantized_tensor_from_gguf(14, {512}, bytes);
  check(mapped && mapped->type() == sbquant::QuantType::Q6_K && mapped->valid(),
        "ggml Q6_K id maps to a valid QuantType tensor");
  if (!mapped) return;
  std::vector<float> got(512), ref(512);
  check(sbquant::dequantize_f32(*mapped, got.data(), got.size()),
        "Q6_K QuantType path dequantizes");
  baseline::dequantize_row_q6_K(
      reinterpret_cast<const baseline::block_q6_K*>(bytes.data()), ref.data(), 512);
  check(got == ref, "Q6_K QuantType path matches ggml baseline");
}

// Native Q5_0 / Q8_0 (Stage 2). Synthetic blocks with a finite scale so the
// arithmetic is exercised end to end, compared bit-for-bit against the
// ggml-baseline dequantizers in ggml_baseline.h.
void test_legacy_quanttype_reference() {
  std::mt19937 rng(0x5A80);
  for (uint32_t type : {6u, 8u}) {
    const size_t bpb = type == 6 ? 22 : 34;
    const uint64_t n_blocks = 4;
    std::vector<std::byte> bytes(n_blocks * bpb);
    for (auto& v : bytes) v = std::byte(uint8_t(rng()));
    for (uint64_t b = 0; b < n_blocks; ++b) {
      const uint16_t d = 0x2C00;  // finite 1/16 scale, as in the q6_K test
      bytes[b * bpb + 0] = std::byte(d & 0xff);
      bytes[b * bpb + 1] = std::byte(d >> 8);
    }
    const uint64_t n = n_blocks * 32;
    const bool want_q5 = type == 6;
    auto mapped = sbquant::quantized_tensor_from_gguf(type, {n}, bytes);
    check(bool(mapped) && mapped->valid(),
          "legacy ggml id maps to a valid QuantType tensor");
    if (!mapped) continue;
    check(mapped->type() ==
              (want_q5 ? sbquant::QuantType::Q5_0 : sbquant::QuantType::Q8_0),
          "legacy ggml id maps to the right QuantType");
    check(mapped->block_size() == 32, "legacy block covers 32 elements");
    check(mapped->bytes_per_block() == uint32_t(bpb), "legacy bytes per block");
    check(mapped->num_blocks() == n_blocks, "legacy block count");

    std::vector<float> got(n), ref(n);
    check(sbquant::dequantize_f32(*mapped, got.data(), got.size()),
          "legacy QuantType path dequantizes");
    if (want_q5)
      baseline::dequantize_row_q5_0(
          reinterpret_cast<const baseline::block_q5_0*>(bytes.data()), ref.data(),
          int64_t(n));
    else
      baseline::dequantize_row_q8_0(
          reinterpret_cast<const baseline::block_q8_0*>(bytes.data()), ref.data(),
          int64_t(n));
    check(got == ref, "legacy QuantType path matches ggml baseline bit-exactly");
  }

  // IQ4_NL (ggml id 20): 32-element blocks, 18 B, non-linear 4-bit table.
  {
    const uint64_t n_blocks = 4;
    std::vector<std::byte> bytes(n_blocks * 18);
    for (auto& v : bytes) v = std::byte(uint8_t(rng()));
    for (uint64_t b = 0; b < n_blocks; ++b) {
      const uint16_t d = 0x2C00;
      bytes[b * 18 + 0] = std::byte(d & 0xff);
      bytes[b * 18 + 1] = std::byte(d >> 8);
    }
    const uint64_t n = n_blocks * 32;
    auto mapped = sbquant::quantized_tensor_from_gguf(20, {n}, bytes);
    check(bool(mapped) && mapped->valid(),
          "iq4_nl ggml id maps to a valid QuantType tensor");
    if (mapped) {
      check(mapped->type() == sbquant::QuantType::IQ4_NL,
            "iq4_nl ggml id maps to QuantType::IQ4_NL");
      check(mapped->block_size() == 32, "iq4_nl block covers 32 elements");
      check(mapped->bytes_per_block() == 18, "iq4_nl bytes per block");
      std::vector<float> got(n), ref(n);
      check(sbquant::dequantize_f32(*mapped, got.data(), got.size()),
            "iq4_nl QuantType path dequantizes");
      baseline::dequantize_row_iq4_nl(
          reinterpret_cast<const baseline::block_iq4_nl*>(bytes.data()), ref.data(),
          int64_t(n));
      check(got == ref, "iq4_nl QuantType path matches ggml baseline bit-exactly");
    }
  }

  // IQ3_XXS (18, 98 B), IQ3_S (21, 110 B), IQ2_S (22, 82 B).
  struct IqCase { uint32_t id; size_t bpb; sbquant::QuantType qt; int which; };
  for (const IqCase c : {IqCase{18, 98, sbquant::QuantType::IQ3_XXS, 0},
                         IqCase{21, 110, sbquant::QuantType::IQ3_S, 1},
                         IqCase{22, 82, sbquant::QuantType::IQ2_S, 2}}) {
    const uint64_t n_blocks = 4;
    std::vector<std::byte> bytes(n_blocks * c.bpb);
    for (auto& v : bytes) v = std::byte(uint8_t(rng()));
    for (uint64_t b = 0; b < n_blocks; ++b) {
      const uint16_t d = 0x2C00;
      bytes[b * c.bpb + 0] = std::byte(d & 0xff);
      bytes[b * c.bpb + 1] = std::byte(d >> 8);
    }
    const uint64_t n = n_blocks * 256;
    auto mapped = sbquant::quantized_tensor_from_gguf(c.id, {n}, bytes);
    check(bool(mapped) && mapped->valid(), "IQ ggml id maps to a valid QuantType tensor");
    if (!mapped) continue;
    check(mapped->type() == c.qt, "IQ ggml id maps to the right QuantType");
    check(mapped->block_size() == 256, "IQ block covers 256 elements");
    check(mapped->bytes_per_block() == uint32_t(c.bpb), "IQ bytes per block");
    check(mapped->num_blocks() == n_blocks, "IQ block count");
    std::vector<float> got(n), ref(n);
    check(sbquant::dequantize_f32(*mapped, got.data(), got.size()),
          "IQ QuantType path dequantizes");
    if (c.which == 0)
      baseline::dequantize_row_iq3_xxs(
          reinterpret_cast<const baseline::block_iq3_xxs*>(bytes.data()), ref.data(), int64_t(n));
    else if (c.which == 1)
      baseline::dequantize_row_iq3_s(
          reinterpret_cast<const baseline::block_iq3_s*>(bytes.data()), ref.data(), int64_t(n));
    else
      baseline::dequantize_row_iq2_s(
          reinterpret_cast<const baseline::block_iq2_s*>(bytes.data()), ref.data(), int64_t(n));
    check(got == ref, "IQ QuantType path matches ggml baseline bit-exactly");
  }
}

void test_foreign_dequant() {
  auto check_formula = [&](uint32_t type, std::vector<uint8_t> bytes,
                           uint64_t n, auto formula, const char* label) {
    auto got = sbquant::dequant_foreign_to_f32(type, bytes.data(), n);
    check(bool(got), label);
    if (!got) return;
    auto want = formula(bytes);
    check(got->size()==want.size(), label);
    for(size_t i=0;i<want.size();++i) if((*got)[i]!=want[i]) { std::cerr<<"  first formula diff at "<<i<<": got "<<(*got)[i]<<" want "<<want[i]<<"\n"; check(false,label); break; }
  };
  auto half=[](uint16_t h) { // test-side binary16 conversion
    const bool neg=h&0x8000; const int e=(h>>10)&31; const int m=h&1023;
    float v=e==0?std::ldexp(float(m),-24):e==31?INFINITY:std::ldexp(float(1024+m),e-25);
    return neg?-v:v;
  };
  {
    std::vector<uint8_t>b(36); for(int z=0;z<2;++z){b[z*18]=0x00;b[z*18+1]=0x3c; for(int j=0;j<16;++j)b[z*18+2+j]=uint8_t(j*13+0xA5);}
    check_formula(2,b,64,[&](const auto&x){std::vector<float>v(64);for(int z=0;z<2;++z){float d=half(uint16_t(x[z*18])|uint16_t(x[z*18+1])<<8);for(int j=0;j<16;++j){v[z*32+j]=(int(x[z*18+2+j]&15)-8)*d;v[z*32+j+16]=(int(x[z*18+2+j]>>4)-8)*d;}}return v;},"q4_0 two-block formula");
  }
  {
    std::vector<uint8_t>b(44);for(int z=0;z<2;++z){int o=z*22;b[o]=0x00;b[o+1]=0x3c;for(int j=0;j<4;++j)b[o+2+j]=uint8_t(0x91+j*17);for(int j=0;j<16;++j)b[o+6+j]=uint8_t(j*19+0x6b);}
    check_formula(6,b,64,[&](const auto&x){std::vector<float>v(64);for(int z=0;z<2;++z){int o=z*22;float d=half(uint16_t(x[o])|uint16_t(x[o+1])<<8);uint32_t qh=uint32_t(x[o+2])|uint32_t(x[o+3])<<8|uint32_t(x[o+4])<<16|uint32_t(x[o+5])<<24;for(int j=0;j<16;++j){int a=(x[o+6+j]&15)|(((qh>>j)&1)<<4),c=(x[o+6+j]>>4)|(((qh>>(j+12))&1)<<4);v[z*32+j]=(a-16)*d;v[z*32+j+16]=(c-16)*d;}}return v;},"q5_0 two-block formula");
  }
  {
    std::vector<uint8_t>b(68);for(int z=0;z<2;++z){int o=z*34;b[o]=0x00;b[o+1]=0x3c;for(int j=0;j<32;++j)b[o+2+j]=uint8_t(int8_t(j*7-111));}
    check_formula(8,b,64,[&](const auto&x){std::vector<float>v(64);for(int z=0;z<2;++z){int o=z*34;float d=half(uint16_t(x[o])|uint16_t(x[o+1])<<8);for(int j=0;j<32;++j)v[z*32+j]=float(int8_t(x[o+2+j]))*d;}return v;},"q8_0 two-block formula");
  }
  {
    std::vector<uint8_t>b(420);for(int z=0;z<2;++z){int o=z*210;for(int j=0;j<128;++j)b[o+j]=uint8_t(j*11+3);for(int j=0;j<64;++j)b[o+128+j]=uint8_t(j*7+0x95);for(int j=0;j<16;++j)b[o+192+j]=uint8_t(int8_t(j*13-91));b[o+208]=0x00;b[o+209]=0x3c;}
    check_formula(14,b,512,[&](const auto&x){std::vector<float>v(512);for(int z=0;z<2;++z){int o=z*210;float d=half(uint16_t(x[o+208])|uint16_t(x[o+209])<<8);for(int n=0;n<256;n+=128)for(int l=0;l<32;++l){int qi=n/2,hi=n/4,si=n/16,is=l/16;int8_t q1=int8_t((x[o+qi+l]&15)|(((x[o+128+hi+l]>>0)&3)<<4))-32,q2=int8_t((x[o+qi+l+32]&15)|(((x[o+128+hi+l]>>2)&3)<<4))-32,q3=int8_t((x[o+qi+l]>>4)|(((x[o+128+hi+l]>>4)&3)<<4))-32,q4=int8_t((x[o+qi+l+32]>>4)|(((x[o+128+hi+l]>>6)&3)<<4))-32;auto s=reinterpret_cast<const int8_t*>(x.data()+o+192+si);v[z*256+n+l]=d*s[is]*q1;v[z*256+n+l+32]=d*s[is+2]*q2;v[z*256+n+l+64]=d*s[is+4]*q3;v[z*256+n+l+96]=d*s[is+6]*q4;}}return v;},"q6_K two-block formula");
  }
  const uint16_t h[8]={0x0000,0x3c00,0xc000,0x0001,0x03ff,0x8000,0x7c00,0xfc00};
  std::vector<uint8_t> bytes;for(auto v:h){bytes.push_back(v&255);bytes.push_back(v>>8);}
  auto f=sbquant::dequant_foreign_to_f32(1,bytes.data(),8);
  check(bool(f)&&(*f)[0]==0&&(*f)[1]==1&&(*f)[2]==-2&&(*f)[3]==std::ldexp(1.0f,-24)&&(*f)[4]==std::ldexp(1023.0f,-24)&&std::signbit((*f)[5])&&std::isinf((*f)[6])&&std::isinf((*f)[7]),"f16 known halves, subnormal and negative zero");
}

void test_q5k_quantize_roundtrip() {
  std::mt19937 rng(1234); std::normal_distribution<float> dist(0.0f,1.0f);
  std::vector<float> src(4096); for(float& x:src)x=dist(rng);
  src[0] = 100.0f;
  auto a=sbquant::quantize_f32_to_q5_k(src.data(),src.size());
  auto b=sbquant::quantize_f32_to_q5_k(src.data(),src.size());
  check(a==b,"q5_K quantizer byte-identical on repeated runs");
  std::vector<float> reconstructed(src.size());
  sbquant::dequantize_q5_K(std::span<const std::byte>(reinterpret_cast<const std::byte*>(a.data()),a.size()),src.size()/256,reconstructed.data());
  float max_x=0,max_err=0;for(size_t i=0;i<src.size();++i){max_x=std::max(max_x,std::fabs(src[i]));max_err=std::max(max_err,std::fabs(src[i]-reconstructed[i]));}
  if(max_err>0.02f*max_x) std::cerr<<"  q5_K max abs error="<<max_err<<" max|x|="<<max_x<<"\n";
  check(max_err<=0.02f*max_x,"q5_K quantize round trip max error <= 2% max|x|");
}

} // namespace

int main() {
  test_q4k_known_values();
  test_q5k_known_values();
  test_q3k_known_values();
  test_negative_subnormal_scale();
  test_multi_block();
  test_dequantize_row();
  test_validation();
  test_differential_random();
  test_differential_model();
  test_q6k_quanttype_reference();
  test_legacy_quanttype_reference();
  test_foreign_dequant();
  test_q5k_quantize_roundtrip();

  if (g_failures == 0) {
    std::cout << "test_dequant OK\n";
    return 0;
  }
  std::cerr << "test_dequant FAILED: " << g_failures << " check(s)\n";
  return 1;
}
