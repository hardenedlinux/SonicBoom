// Copyright (c) 2023-2026 The ggml authors
//
// This source code is licensed under the MIT license found in the
// LICENSES/ggml-MIT.txt file in the root directory of this source tree.
//
// SPDX-License-Identifier: MIT
// Portions derived from llama.cpp (MIT License), commit 43fe9c642; see LICENSES/.

#include "quantize_legacy.h"

#include "legacy_quants_q5_0_q8_0.h"

#include <cassert>

namespace sonicboom::quant {

std::vector<uint8_t> quantize_f32_to_q4_0(const float* src, uint64_t n_elems) {
  assert(n_elems % 32 == 0);
  std::vector<uint8_t> out((n_elems / 32) * sizeof(ggml_derived::block_q4_0));
  ggml_derived::quantize_q4_0(
      src, n_elems, reinterpret_cast<ggml_derived::block_q4_0*>(out.data()));
  return out;
}

std::vector<uint8_t> quantize_f32_to_q5_0(const float* src, uint64_t n_elems) {
  assert(n_elems % 32 == 0);
  std::vector<uint8_t> out((n_elems / 32) * sizeof(ggml_derived::block_q5_0));
  ggml_derived::quantize_q5_0(
      src, n_elems, reinterpret_cast<ggml_derived::block_q5_0*>(out.data()));
  return out;
}

std::vector<uint8_t> quantize_f32_to_q8_0(const float* src, uint64_t n_elems) {
  assert(n_elems % 32 == 0);
  std::vector<uint8_t> out((n_elems / 32) * sizeof(ggml_derived::block_q8_0));
  ggml_derived::quantize_q8_0(
      src, n_elems, reinterpret_cast<ggml_derived::block_q8_0*>(out.data()));
  return out;
}

} // namespace sonicboom::quant
