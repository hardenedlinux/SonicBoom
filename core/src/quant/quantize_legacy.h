// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#pragma once

#include <cstdint>
#include <vector>

namespace sonicboom::quant {
// Reference 32-element block quantizers. Each requires n_elems % 32 == 0 and
// returns the serialized blocks in ggml's on-disk layout (18/22/34 bytes per
// 32 elements for Q4_0/Q5_0/Q8_0).
std::vector<uint8_t> quantize_f32_to_q4_0(const float* src, uint64_t n_elems);
std::vector<uint8_t> quantize_f32_to_q5_0(const float* src, uint64_t n_elems);
std::vector<uint8_t> quantize_f32_to_q8_0(const float* src, uint64_t n_elems);
}
