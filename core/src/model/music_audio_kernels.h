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

// CUDA entry points for the 48 kHz stereo music audio decoder (device kernels
// in music_audio_kernels.cu, host orchestration in music_audio_decoder.cpp).
// Raw pointers and POD arguments only so the header can be included from the
// device translation unit as well as the C++23 host unit.

#include <cstdint>

namespace sonicboom::music::cuda {

const char* last_error();

// y[t, c] = x[t, c] + silu(bias[c] + sum_{k,i} x[t + k - 1, i] * w[c, k, i])
// with zero padding at the sequence edges. x, y: [frames, channels];
// w: [channels, 3, channels]; bias: [channels].
bool conv1d_silu_residual(const float* x, const float* w, const float* bias,
                          float* y, int frames, int channels);

// Inverse real FFT (2048) + windowed overlap-add with per-sample envelope
// normalization. spectrum: [frames, 2050] interleaved complex bins; window:
// [2048] synthesis window; pcm: [frames * 1920].
bool istft_2048(const float* spectrum, const float* window, int frames,
                float* pcm);

}  // namespace sonicboom::music::cuda
