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

#include "xlmr_internal.h"

#include <string>
#include <vector>

namespace sonicboom::xlmr::detail {

bool xlmr_cuda_available() noexcept;

void* xlmr_cuda_state_create(const std::filesystem::path& model_dir,
                             const Config& cfg, DType dtype,
                             std::string* err);
void xlmr_cuda_state_destroy(void* state);

// Padded batch forward (ids/mask are B*S row-major). When want_hidden is
// true stores the full B*S*hidden last hidden state in hidden_out; otherwise
// stores CLS pooled B*hidden in pooled_out.
bool xlmr_cuda_forward(void* state, const int32_t* ids, const uint8_t* mask,
                       int64_t B, int64_t S, bool want_hidden,
                       std::vector<float>* hidden_out,
                       std::vector<float>* pooled_out, Stats* stats,
                       std::string* err);

}  // namespace sonicboom::xlmr::detail
