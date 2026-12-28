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

// CUDA mixture-of-experts kernels: the device twins of <sonicboom/nn/moe.h>.
// Every expert projection is a K-quant gemv / batched matmul on the device;
// the packed weights are uploaded on first use and stay resident in the weight
// cache, so a step only ever moves activations.
//
// Two shapes are distinct, as they are on the CPU:
//   - decode (one row) and verify (M rows) run the decode gemv once per
//     (row, selected expert). A row's work does not depend on the other rows,
//     so verify row i is bit-identical to that row decoded alone.
//   - prefill groups the rows by selected expert and runs one batched matmul
//     per expert, scattering the weighted result back. Rows still accumulate
//     in ascending expert index; prefill is not required to match decode
//     bit for bit.
//
// The declarations use only Layer 2 types: no CUDA type appears here. The
// runtime and kernels live in core/src/nn/cuda_moe.cu and are only linked when
// the build is configured with SONICBOOM_USE_CUDA=ON.

#include <sonicboom/nn/moe.h>

#include <cstdint>
#include <span>

namespace sonicboom::nn::cuda {

// The routing of `rows` positions: x is [rows, d], ids and weights are
// [rows, used]. Each row is routed with the same arithmetic as nn::moe_route —
// the router projection is a device gemv (or the dense matvec for an f32
// router), and the stable softmax, the top-k with ties to the lower index and
// the ascending renormalisation run on the host, so a row's ids and weights do
// not depend on the row count. Returns false (writing nothing) on a bad shape,
// a missing router, or a failed device kernel.
bool moe_route(std::span<const float> x, const quant::QuantizedTensor* router,
               std::span<const float> router_f32, uint32_t experts,
               uint32_t used, float weight_scale, std::span<int64_t> ids,
               std::span<float> weights, uint64_t rows);

// The device-resident form: x is a [rows, d] device buffer, and ids and weights
// are [rows, used] device buffers that the router fills in place. The router
// projection is the same device gemv as above; one thread block per row then
// runs the softmax, the top-k (ties to the lower index) and the ascending
// renormalisation in one thread, in the same operation order as nn::moe_route.
// The host never sees an intermediate. The result may differ from the host
// form by a few ulp (device expf for std::exp); see the M2 gate in the round-7
// notes. `router_f32` is a host weight span, uploaded and cached by the f32
// gemv exactly as in moe_route.
bool moe_route_dev(const float* x, const quant::QuantizedTensor* router,
                   std::span<const float> router_f32, uint32_t experts,
                   uint32_t used, float weight_scale, int64_t* ids,
                   float* weights, uint64_t rows);

// A routed expert's matrices already resident on the device, in the planner's
// bounded expert pool (design §9): one slot per (block, expert), slot s of role
// r at role_bytes + s * role_stride. `slots` holds one int32 slot per
// (row, selected expert) entry in `ids` order, as the pool wrote it. With the
// pool null the kernels take the uploading path (each expert's device copy
// cached on first use). Residency changes only where a matrix is found, never
// the arithmetic.
struct MoeExpertPool {
  const void* gate_bytes = nullptr;
  const void* up_bytes = nullptr;
  const void* down_bytes = nullptr;
  uint64_t gate_stride = 0;
  uint64_t up_stride = 0;
  uint64_t down_stride = 0;
  const int32_t* slots = nullptr;
};

// y = sum over the rows' selected experts of w_e * down_e(act(gate_e x) * up_e x).
// x is [rows, d], ids and weights are [rows, used], y is [rows, d]. `y` is
// accumulated into, exactly as nn::moe_experts accumulates: the caller supplies
// a zeroed buffer.
//
// `group_by_expert` selects the prefill form (one batched matmul per expert over
// the rows that selected it). With it false, each (row, expert) pair runs the
// decode gemv — the decode and verify form.
bool moe_experts(std::span<const float> x, std::span<const int64_t> ids,
                 std::span<const float> weights,
                 const MoeExpertWeights& experts, MoeActivation activation,
                 std::span<float> y, uint64_t rows, bool group_by_expert,
                 const MoeExpertPool* pool = nullptr);

// How the device-resident form walks the selection. PerRow is decode (and any
// batch whose rows may differ from plain decoding); Grouped is prefill (one
// batched matmul per expert, the faster tile); GroupedIdentity is verify — the
// rows are grouped per expert so each weight is read once, but the projection
// runs the per-column-identical batched gemv, so every row's output is
// bit-identical to the PerRow form's for that row (the verify contract).
enum class MoeRows { PerRow, Grouped, GroupedIdentity };

// The device-resident form of the same node. x, weights_dev, y and slots_dev
// are device buffers, x [rows, d], weights_dev [rows, k], y [rows, d] and
// slots_dev [rows, k]; y must be zeroed by the caller (the backend issues a
// cudaMemsetAsync) and every weight stays resident. ids_host and slots_host are
// the host copies of the two routing results (the pool selection reads ids
// back; slots are the pool's assignment), so the node downloads only the ids.
//
// The arithmetic is the host form's: the decode path runs one gemv per
// (row, expert) and a final j-ascending weighted sum; the grouped paths visit
// the experts in ascending index on one stream, scattering with an explicit
// __fadd_rn/__fmul_rn, so a row accumulates in that same order. The grouped
// verify form keeps the batched projection per-column identical to the decode
// gemv, so its rows are bit-identical to per-row verify. `stream` is an opaque
// CUDA stream handle (nullptr = the current stream); the kernels run there.
//
// `entry_events` (optional, one per (row, expert) in the order of ids/slots) is
// the pool's completion mark for that selection entry: a nonzero value makes
// the stream wait for it before the entry's expert is used, so an expert's
// upload can finish while the experts resident before it compute. The marks
// only order the launches; no arithmetic changes.
bool moe_experts_dev(const float* x, const int64_t* ids_host,
                     const float* weights_dev, const int32_t* slots_dev,
                     const int32_t* slots_host,
                     const MoeExpertWeights& experts, MoeActivation activation,
                     float* y, uint64_t rows, uint64_t k, uint64_t d,
                     MoeRows mode, const MoeExpertPool& pool,
                     void* stream = nullptr,
                     const uint64_t* entry_events = nullptr);

// Fixed-launch device-routed form for a fully resident expert pool: the ids
// stay on the device and each projection maps expert id -> slot through the
// pool's resident LUT, so no host routing round trip or per-entry launch
// happens and a decode step is CUDA-graph capturable. Every expert of each
// role must share its quant type and shape, the geometry must be q8_1 aligned
// (d and ff multiples of 32), and the q8_1 dispatch must be enabled; the
// supported() predicate reports exactly that. The per-element arithmetic is
// the streaming PerRow path's (same quantize, dense q8_1 gemv lane walk,
// activation, down projection, weighted sum), so the outputs are bit-identical.
bool moe_experts_resident_supported(const MoeExpertWeights& experts,
                                    uint64_t rows, uint64_t k, uint64_t d);
bool moe_experts_resident_dev(const float* x, const int64_t* ids_dev,
                              const float* weights_dev,
                              const MoeExpertWeights& experts,
                              MoeActivation activation, float* y,
                              uint64_t rows, uint64_t k, uint64_t d,
                              const MoeExpertPool& pool, const int32_t* lut,
                              uint32_t key_base, void* stream = nullptr);

// Token-grouped resident prefill form: like moe_experts_resident_dev, but the
// selection entries are grouped by expert on the device and each projection is
// one launch whose work items reuse a weight row over a tile of up to 16
// entries of the same expert. No host routing round trip, no per-expert
// micro-launch; the left column layout matches the fixed-launch form and the
// weighted sum keeps the ascending-j accumulation. The supported() predicate
// requires the resident geometry plus a bounded group work table; a false
// result means the caller falls back to the streaming grouped path.
bool moe_experts_resident_grouped_supported(const MoeExpertWeights& experts,
                                            uint64_t rows, uint64_t k,
                                            uint64_t d);
bool moe_experts_resident_grouped_dev(const float* x, const int64_t* ids_dev,
                                      const float* weights_dev,
                                      const MoeExpertWeights& experts,
                                      MoeActivation activation, float* y,
                                      uint64_t rows, uint64_t k, uint64_t d,
                                      const MoeExpertPool& pool,
                                      const int32_t* lut, uint32_t key_base,
                                      void* stream = nullptr);

// --- split decode form (CPU/GPU bit-exact expert compute) -------------------
//
// The decode PerRow path is these two calls with every entry's slot >= 0:
// moe_experts_decode runs the entries the pool placed on the device into the
// per-entry buffer ([rows, k, d], entry idx = r*k+j), and moe_weighted_sum_dev
// then applies the j-ascending weighted sum over all of them. A caller that
// computes an entry on the host fills that entry's d floats in the same buffer
// before the weighted sum (its kernel launches and host math then overlap, and
// the result joins in the same ascending-j order as a device entry). Entries
// with slot < 0 are skipped here and left untouched.
// The activation step alone: h = act(gate) * up over n elements. A caller that
// computed an entry's gate/up projections on the host (SONICBOOM_EXPERT_CPU)
// runs this kernel on them, because the host cannot reproduce the device's expf
// bit for bit; it then continues with the down projection on the host.
bool moe_act_mul_dev(const float* gate, const float* up, float* h, uint64_t n,
                     MoeActivation activation, void* stream = nullptr);

float* moe_decode_out(uint64_t rows, uint64_t k, uint64_t d);
bool moe_experts_decode(const float* x, const int64_t* ids_host,
                        const int32_t* slots_host,
                        const MoeExpertWeights& experts,
                        MoeActivation activation, float* out, uint64_t rows,
                        uint64_t k, uint64_t d, const MoeExpertPool& pool,
                        void* stream = nullptr,
                        const uint64_t* entry_events = nullptr);
bool moe_weighted_sum_dev(const float* out, const float* weights_dev, float* y,
                          uint64_t rows, uint64_t k, uint64_t d,
                          void* stream = nullptr);

// Drop the MoE kernel scratch buffers (live slots and any retired because a CUDA
// graph capture had their pointers baked in). A no-op while a capture is live;
// called when the last model goes away.
void moe_release_scratch();

} // namespace sonicboom::nn::cuda
