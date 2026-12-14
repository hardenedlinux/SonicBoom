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

// Mixture-of-experts feed-forward kernels (float32 activations, quantized or
// float32 weights). The routing and the routed SwiGLU sum are one position's
// work: the route picks `used` of `experts` and renormalises their weights,
// the experts node applies exactly those and accumulates.
//
// Two decisions that change bits are part of the contract, not the caller's
// choice:
//   - a top-k tie takes the lower expert index;
//   - the routed sum accumulates in ascending expert index, so the result does
//     not depend on the order the selection found the experts in.

#include <sonicboom/quant/quantized_tensor.h>

#include <cstdint>
#include <span>

namespace sonicboom::nn {

// The activation between the routed gate and up projections.
enum class MoeActivation : uint8_t {
  Silu,
  GeluFp16,  // the same fp16-table GELU the dense gated FFN uses
};

// The routed experts' projections, one view per expert (index = expert).
struct MoeExpertWeights {
  std::span<const quant::QuantizedTensor> gate;  // [d, ff_e] each
  std::span<const quant::QuantizedTensor> up;    // [d, ff_e] each
  std::span<const quant::QuantizedTensor> down;  // [ff_e, d] each
};

// y = sum over the selected experts of w_e * down_e(act(gate_e x) * (up_e x)).
//
// `ids` holds the selected expert indices and `weights` their weights, one per
// id, in ascending expert index (what moe_route returns). `x` and `y` are one
// position's activation; the routed experts' projections are evaluated with the
// same CPU quantized matvec the dense projections use (q8_K activation).
bool moe_experts(std::span<const float> x, std::span<const int64_t> ids,
                 std::span<const float> weights,
                 const MoeExpertWeights& experts, MoeActivation activation,
                 std::span<float> y);

// Router: logits = W x, probs = softmax over all experts, the top `used`
// experts by probability (ties to the lower index), and
// w_e = probs[e] / max(sum of the selected probs, 2^-14) * weight_scale.
// The weights are computed in ascending expert index and `ids` is written in
// that order. The router weight is the float32 matrix when `router_f32` is not
// empty ([d, experts]), the quantized one otherwise (`router`).
bool moe_route(std::span<const float> x, const quant::QuantizedTensor* router,
               std::span<const float> router_f32, uint32_t experts,
               uint32_t used, float weight_scale, std::span<int64_t> ids,
               std::span<float> weights);

// Bit-exact host mirrors of the device decode entry's projections
// (SONICBOOM_EXPERT_CPU). The arithmetic is the CUDA q8_1 warp-per-row gemv's,
// reproduced operation for operation (q8_1 activation quantization, the integer
// dot products, the per-lane slice index and block stride, the shuffle-tree
// reduction), so a projection computed here and the same projection computed in
// a device slot hold bit-identical floats. Placement between CPU and GPU can
// then never change a token.
//
// The activation between the two projections is NOT computed here: the host
// cannot reproduce the device's expf bit for bit, so the caller runs
// cuda::moe_act_mul_dev on the uploaded gate/up vectors and continues with
// moe_down_decode_cpu. Everything else of one entry is on the host.
//
// `js` are positions into the node's `ids` (a decode node's [used] ids): the
// arrays are laid out in js order. Unsupported weight types (anything but
// Q3_K/Q4_K/Q5_K/Q6_K) and a contiguous dimension that is not a multiple of 256
// fail rather than approximate.
//
// gate_up: gate[m*ff, (m+1)*ff) and up[m*ff, (m+1)*ff) are entry js[m]'s two
// projections (ff from the selected gate tensors; every entry must share it).
bool moe_gate_up_decode_cpu(std::span<const float> x,
                            std::span<const int64_t> ids,
                            std::span<const uint32_t> js,
                            const MoeExpertWeights& experts,
                            std::span<float> gate, std::span<float> up,
                            int threads = 0);

// down: hidden[m*ff, (m+1)*ff) is entry js[m]'s act(gate)*up vector (the device
// act kernel's output); out[m*d, (m+1)*d) receives its down projection.
bool moe_down_decode_cpu(std::span<const float> hidden,
                         std::span<const int64_t> ids,
                         std::span<const uint32_t> js,
                         const MoeExpertWeights& experts,
                         std::span<float> out, int threads = 0);

} // namespace sonicboom::nn
