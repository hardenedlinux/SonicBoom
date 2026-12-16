// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#pragma once

#include <cstdint>
#include <vector>

namespace sonicboom::quant {
// Reference K-quant row quantizers. Each requires n_elems % 256 == 0 and
// returns the serialized blocks in ggml's on-disk layout (144/176/210 bytes
// per 256 elements for Q4_K/Q5_K/Q6_K).
std::vector<uint8_t> quantize_f32_to_q4_k(const float* src, uint64_t n_elems);
// Same Q4_K conversion into a caller-provided buffer of (n_elems/256)*144 bytes.
void quantize_f32_to_q4_k_into(const float* src, uint64_t n_elems, uint8_t* out);
std::vector<uint8_t> quantize_f32_to_q5_k(const float* src, uint64_t n_elems);
std::vector<uint8_t> quantize_f32_to_q6_k(const float* src, uint64_t n_elems);
}
