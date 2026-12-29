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

#pragma once

// CUDA device kernel for the Looped Transformer's persistent-KV attention.
// Plain C++ interface shared by the nvcc kernel TU and the g++ host
// orchestrator (looped_transformer_cuda.cpp). No CUDA types cross this header.

#include <cstdint>

namespace sonicboom::model::cuda {

// Causal multi-head attention with a persistent KV cache.
//   q     [tokens, heads * head_dim]
//   k, v  [past + tokens, heads * head_dim]  (prefix rows 0..past-1 cached)
//   out   [tokens, heads * head_dim]
// Query row t (absolute position past + t) attends keys 0..past+t.
// Deterministic streaming softmax; launches on the default stream.
bool launch_looped_attention_f32(const float* q, const float* k,
                                 const float* v, float* out, uint32_t tokens,
                                 uint32_t heads, uint32_t head_dim,
                                 uint32_t past, float scale);

}  // namespace sonicboom::model::cuda
