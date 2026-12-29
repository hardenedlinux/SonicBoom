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

// CUDA device entry points for the Flow-Matching music DiT (device kernel in
// music_dit_kernels.cu, host orchestration in music_dit_cuda.cpp). Raw
// pointers and POD arguments only.

#include <cstdint>

namespace sonicboom::music::dit::cuda {

const char* last_error();

// Bidirectional multi-head attention over `tokens` positions:
// q, k, v, out are [tokens, heads, head_dim]; every query attends every key.
bool attention_bidir_f32(const float* q, const float* k, const float* v,
                         float* out, int tokens, int heads, int head_dim,
                         float scale);

}  // namespace sonicboom::music::dit::cuda
