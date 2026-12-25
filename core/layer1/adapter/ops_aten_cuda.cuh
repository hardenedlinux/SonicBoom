// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Device entry points for the Layer 1 built-in dense elementwise operators.
// Implemented in ops_aten_cuda.cu; declared without CUDA types so the host
// adapter stays pure C++23 and the include is guarded by SONICBOOM_USE_CUDA.
#pragma once

#include <sonicboom/scalar_type.h>

#include <cstdint>

namespace nt::detail {

// op: 0 = add (a + alpha*b), 1 = sub (a - alpha*b), 2 = mul (a*b).
// Buffers are contiguous device pointers with n elements of dtype. Returns 0
// on success or an integer cudaError_t value on failure.
int cuda_dense_binary(int op, int64_t n, ScalarType dtype, double alpha,
                      const void* a, const void* b, void* out);

} // namespace nt::detail
