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

#include "matte_internal.h"

namespace sonicboom::matte::detail {

bool matte_cuda_runtime_available() noexcept;
void* matte_cuda_state_create(const MatteWeights* weights, std::string* err);
void matte_cuda_state_destroy(void* state);
bool matte_cuda_forward(void* state, const float* input_nchw, int size,
                        std::vector<float>* out_alpha, int64_t* peak_bytes,
                        std::string* err);

}  // namespace sonicboom::matte::detail
