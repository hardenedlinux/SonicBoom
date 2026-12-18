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

// The semantic-neutral glue regions FuseDeviceGluePass builds on a traced
// device graph (Training / Forward phases), and the small ABI three places
// share: the pass that writes the region, the device executor that launches
// it, and the CPU executor that evaluates it.
//
// The regions are hand-written kernels, not generated code: `add_rms_norm`,
// `add_layer_norm` and `elementwise_chain`. Every one is a function of its
// operands' values in the reference op order, so the strict numerics profile
// could run them bit-for-bit; the pass still stays off there (the reference
// graph's node set is what the strict goldens record) and runs under the
// tf32/standard/training profiles.
//
// An elementwise chain is carried in one integer list, `chain`: flattened
// triplets (opcode, lhs_ref, rhs_ref). A ref >= 0 is a leaf operand (index
// into the node's operands, i.e. the broadcast inputs); a ref < 0 is
// instruction -ref-1. A unary instruction ignores rhs_ref (0). The leaves are
// the node's operands; the instruction list is evaluated in order under every
// output element, broadcasting each leaf with the region's output shape.

#include <cstdint>

namespace sonicboom::planner::device_glue {

// The region names carried in the node's `fused_region` attribute.
inline constexpr const char *kAddRmsNorm = "add_rms_norm";
inline constexpr const char *kAddLayerNorm = "add_layer_norm";
inline constexpr const char *kElementwiseChain = "elementwise_chain";

// CosyVoice3 Flow/HiFT Forward regions (Round 34 Part 3b):
//   snake                    (x, a, ai) -> y
//       y = x + (sin(x * a)^2) * ai
//   add_layer_norm_modulate  (a, b, scale, one, shift) -> (y[, sum])
//       sum = a + b
//       n = layer_norm(sum, axis, epsilon)
//       y = (n * (scale + one)) + shift
inline constexpr const char *kSnake = "snake";
inline constexpr const char *kAddLayerNormModulate = "add_layer_norm_modulate";

// MOSS-Image DiT Forward regions (Round 33 Part 3b-2). Operands and results
// follow the reference op order:
//   rms_modulate            (x, w, scale, shift) -> y
//       y = modulate(rms_norm_rows(x, w), shift, scale)
//   gated_add_rms_modulate  (x, add, gate, w, scale, shift) -> (x_mid, y)
//       x_mid = x + add*gate; y = modulate(rms_norm_rows(x_mid, w), shift,
//       scale)
//   rms_rope                (x, w, rcos, rsin) -> y
//       y = rope_table(rms_norm_heads(x, w), rcos, rsin)
inline constexpr const char *kRmsModulate = "rms_modulate";
inline constexpr const char *kGatedAddRmsModulate = "gated_add_rms_modulate";
inline constexpr const char *kRmsRope = "rms_rope";
// MOSS-Image pre-emitted device regions carried through the Forward phase:
//   moss_sdpa   (q, k, v) -> y
//   situ_glu    (up_gate) -> act
//   gated_add   (x, add, gate) -> y
inline constexpr const char *kMossSdpa = "moss_sdpa";
inline constexpr const char *kMossSituGlu = "situ_glu";
inline constexpr const char *kMossGatedAdd = "gated_add";
// CFG-batched row routing regions (Round 34 Part 2a):
//   moss_copy_rows   (x) -> y
//       y = first rows of x (one cond-only block)
//   moss_merge_rows  (x_cond_block, x_full) -> y
//       y = concat(x_cond_block, x_full[cfg_split:])
//   moss_gather_rows (x) -> y
//       y = concat(x[0:hw], x[cfg_split:cfg_split+hw])
inline constexpr const char *kMossCopyRows = "moss_copy_rows";
inline constexpr const char *kMossMergeRows = "moss_merge_rows";
inline constexpr const char *kMossGatherRows = "moss_gather_rows";

// Wan2.2 DiT Forward regions (Round 36 Part 2b). The Wan block differs from
// MOSS: non-affine LayerNorm before the modulation, full-dim RMSNorm on q/k,
// GELU-tanh FFN, and per-timestep-group modulation vectors of shape
// [groups, dim] selected by the row split (rows < group_split use group 0,
// the rest group 1 when groups == 2):
//   wan_ln_modulate  (x, shift, scale) -> y
//       y = layer_norm_nonaffine(x, eps) * (1 + scale_g) + shift_g
//   wan_ln_affine    (x, w, b) -> y
//       y = layer_norm(x, eps, w, b)
//   wan_rms_norm     (x, w) -> y
//       y = rms_norm_rows(x, w, eps)                (full-dim weight)
//   wan_rms_rope     (x, w, rcos, rsin) -> y
//       y = rope3d_interleaved(rms_norm_rows(x, w, eps), rcos, rsin)
//   wan_sdpa         (q, k, v) -> y
//       non-causal attention; q [rows, dim], k/v [kv_rows, dim]
//   wan_gated_add    (x, add, gate) -> y
//       y = x + add * gate_g
//   wan_add          (a, b) -> y
//       y = a + b
//   wan_gelu         (x) -> y
//       y = gelu_tanh(x)
inline constexpr const char *kWanLnModulate = "wan_ln_modulate";
inline constexpr const char *kWanLnAffine = "wan_ln_affine";
inline constexpr const char *kWanRmsNorm = "wan_rms_norm";
inline constexpr const char *kWanRmsRope = "wan_rms_rope";
inline constexpr const char *kWanSdpa = "wan_sdpa";
inline constexpr const char *kWanGatedAdd = "wan_gated_add";
inline constexpr const char *kWanAdd = "wan_add";
inline constexpr const char *kWanGelu = "wan_gelu";

// Bounds the pass enforces and every backend validates before running.
inline constexpr int kMaxOperands = 16;
inline constexpr int kMaxInstructions = 16;
inline constexpr int kMaxRank = 8;

// One instruction opcode. The binary opcodes are 0..3; the unary opcodes start
// at kOpSin and are ordered exactly like the CPU executor's UnaryFn (Sin,
// Cos, Tanh, Exp, Sqrt, Mish, GeluExact, GeluTanh, Sigmoid, Silu, Elu) and the
// device kernel's unary_dev switch, so `opcode - kOpSin` is the unary kind in
// both backends.
enum class Opcode : int32_t {
  Add = 0,
  Mul = 1,
  Sub = 2,
  Div = 3,
  Relu = 4,
  Sin = 5,
  Cos = 6,
  Tanh = 7,
  Exp = 8,
  Sqrt = 9,
  Mish = 10,
  GeluExact = 11,
  GeluTanh = 12,
  Sigmoid = 13,
  Silu = 14,
  Elu = 15,
};

inline constexpr int32_t kOpAdd = static_cast<int32_t>(Opcode::Add);
inline constexpr int32_t kOpMul = static_cast<int32_t>(Opcode::Mul);
inline constexpr int32_t kOpSub = static_cast<int32_t>(Opcode::Sub);
inline constexpr int32_t kOpDiv = static_cast<int32_t>(Opcode::Div);
inline constexpr int32_t kOpRelu = static_cast<int32_t>(Opcode::Relu);
inline constexpr int32_t kOpSin = static_cast<int32_t>(Opcode::Sin);
inline constexpr int32_t kOpElu = static_cast<int32_t>(Opcode::Elu);

inline bool validOpcode(int32_t op) { return op >= kOpAdd && op <= kOpElu; }
inline bool isBinaryOpcode(int32_t op) { return op >= kOpAdd && op <= kOpDiv; }
inline bool isUnaryOpcode(int32_t op) {
  return op == kOpRelu || (op >= kOpSin && op <= kOpElu);
}

} // namespace sonicboom::planner::device_glue
