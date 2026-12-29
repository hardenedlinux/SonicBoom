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

// Looped Transformer runtime (Layer 2, float32).
//
// A Looped Transformer stacks a prelude of P layers, a single recurrent stack
// of M layers executed R times (R in {1, 2, 3}), and a coda of C layers:
//
//   physical weight stack:  P + M + C layers (the recurrent stack is stored
//                           once and read in every pass)
//   executed depth:         P + R * M + C layers
//   state slots:            P + R * M + C independent KV / GDN state slots
//                           (the recurrent layers of pass p never alias the
//                           state of pass p+1)
//
// Between passes the prelude output h_pre is mixed with the previous pass
// output h_{r-1} through a learned orthogonal projection:
//
//   h_in^{(r)} = (1 - alpha) * h_pre + alpha * P_proj * h_{r-1}
//
// The first pass copies h_pre. When no learned projection is supplied the
// deterministic orthonormal DCT-II matrix is used.
//
// The runtime keeps all device-specific types out of this header: CPU is
// always available, CUDA / Vulkan are selected at call time and report
// availability through loopedBackendAvailable().

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::model {

enum class LoopedBackendKind : uint8_t { Cpu = 0, Cuda = 1, Vulkan = 2 };

// Per-layer attention branch kind. `Gdn` is a gated DeltaNet linear-attention
// block with persistent convolution history + recurrent memory; `FullAttention`
// is causal multi-head attention with a persistent KV cache. Both branches are
// followed by a SwiGLU FFN.
enum class LoopedLayerKind : uint8_t { Gdn = 0, FullAttention = 1 };

// The loop geometry plus input-write parameters. Sizes default to the 8 + 8 + 8
// reference configuration at 2 passes.
struct LoopedTransformerConfig {
  uint32_t prelude_layers = 8;
  uint32_t recurrent_layers = 8;
  uint32_t coda_layers = 8;
  uint32_t num_passes = 2;
  float input_write_alpha = 0.5f;
  // Optional row-major [hidden, hidden] orthogonal projection matrix; empty
  // selects the deterministic DCT-II orthonormal default.
  std::vector<float> input_write_projection;
  // Optional per-physical-layer branch kinds (size physicalWeightLayers()).
  // Empty selects the hybrid Qwen3.5-like 3 GDN + 1 full-attention pattern.
  std::vector<LoopedLayerKind> layer_kinds;

  uint32_t physicalWeightLayers() const {
    return prelude_layers + recurrent_layers + coda_layers;
  }
  uint32_t effectiveDepth() const {
    return prelude_layers + num_passes * recurrent_layers + coda_layers;
  }
  uint32_t logicalStateSlots() const { return effectiveDepth(); }
};

// Validates the loop contract. Rejects recurrent_layers == 0, num_passes not in
// {1, 2, 3}, a malformed per-layer kind table, and (when `hidden` is non-zero)
// a projection matrix whose size is not hidden * hidden.
std::expected<void, std::string> validateLoopedTransformerConfig(
    const LoopedTransformerConfig& config, uint32_t hidden = 0);

// Maps logical prelude / recurrent / coda layers to physical weight slots and
// independent logical state slots:
//   prelude   l        -> weight l,                state l
//   recurrent (p, l)   -> weight P + l,            state P + p*M + l
//   coda      l        -> weight P + M + l,        state P + R*M + l
struct LoopedSlotMap {
  uint32_t prelude = 0;
  uint32_t recurrent = 0;
  uint32_t coda = 0;
  uint32_t passes = 0;

  uint32_t physicalWeightLayers() const { return prelude + recurrent + coda; }
  uint32_t logicalStateSlots() const {
    return prelude + passes * recurrent + coda;
  }
  uint32_t preludeWeight(uint32_t l) const { return l; }
  uint32_t recurrentWeight(uint32_t l) const { return prelude + l; }
  uint32_t codaWeight(uint32_t l) const { return prelude + recurrent + l; }
  uint32_t preludeState(uint32_t l) const { return l; }
  uint32_t recurrentState(uint32_t pass, uint32_t l) const {
    return prelude + pass * recurrent + l;
  }
  uint32_t codaState(uint32_t l) const {
    return prelude + passes * recurrent + l;
  }
};

std::expected<LoopedSlotMap, std::string> buildLoopedSlotMap(
    const LoopedTransformerConfig& config);

// Deterministic orthonormal DCT-II basis, row-major [dim, dim]:
//   P[i][j] = c_i * cos(pi * (j + 0.5) * i / dim),
//   c_0 = sqrt(1/dim), c_i = sqrt(2/dim) for i > 0.
std::vector<float> defaultLoopedProjection(uint32_t dim);

// h_out[t, :] = (1 - alpha) * h_pre[t, :] + alpha * projection * h_prev[t, :]
// `h_pre`, `h_prev`, `h_out` are [tokens, dim]; `projection` is [dim, dim]
// row-major. Sizes must match; mismatches are a no-op.
void loopedInputWrite(std::span<const float> h_pre, std::span<const float> h_prev,
                      uint32_t tokens, uint32_t dim, float alpha,
                      std::span<const float> projection, std::span<float> out);

// Per-layer geometry shared by every physical layer.
struct LoopedGeometry {
  uint32_t hidden = 0;
  uint32_t attn_heads = 0;
  uint32_t attn_head_dim = 0;
  uint32_t gdn_key_heads = 0;
  uint32_t gdn_value_heads = 0;
  uint32_t gdn_head_dim = 0;
  uint32_t gdn_kernel = 4;
  uint32_t ffn_dim = 0;
  float rms_eps = 1e-6f;
};

struct LoopedLayerShape {
  LoopedLayerKind kind = LoopedLayerKind::Gdn;
  uint32_t hidden = 0;
  uint32_t attn_heads = 0;
  uint32_t attn_head_dim = 0;
  uint32_t gdn_key_heads = 0;
  uint32_t gdn_value_heads = 0;
  uint32_t gdn_head_dim = 0;
  uint32_t gdn_kernel = 0;
  uint32_t ffn_dim = 0;
  float rms_eps = 1e-6f;
};

// One physical layer's weights. Linear weights are row-major [out_dim, in_dim]
// so `y = x * W^T` matches the shared GEMM primitives (W is [N, K]).
//
// FullAttention: attn_norm[hidden], wq/wk/wv/wo[hidden,hidden].
// Gdn:           attn_norm[hidden], wqkv[C,hidden] with
//                C = 2*gdn_key_heads*gdn_head_dim +
//                    gdn_value_heads*gdn_head_dim,
//                w_beta/w_alpha[gdn_value_heads,hidden],
//                gdn_out[hidden, gdn_value_heads*gdn_head_dim],
//                gdn_conv[C*gdn_kernel], gdn_dt[gdn_value_heads],
//                gdn_a[gdn_value_heads].
// Both: ffn_norm[hidden], w_gate/w_up[ffn_dim,hidden],
//       w_down[hidden,ffn_dim].
struct LoopedLayerWeights {
  LoopedLayerShape shape;
  std::vector<float> attn_norm;
  std::vector<float> wq;
  std::vector<float> wk;
  std::vector<float> wv;
  std::vector<float> wo;
  std::vector<float> wqkv;
  std::vector<float> w_beta;
  std::vector<float> w_alpha;
  std::vector<float> gdn_out;
  std::vector<float> gdn_conv;
  std::vector<float> gdn_dt;
  std::vector<float> gdn_a;
  std::vector<float> ffn_norm;
  std::vector<float> w_gate;
  std::vector<float> w_up;
  std::vector<float> w_down;
};

struct LoopedModelWeights {
  uint32_t hidden = 0;
  std::vector<LoopedLayerWeights> layers;
};

// Deterministic synthetic weights for correctness tests and real-shape timing
// (no downloaded weights). `config` must already be valid for `geometry`.
std::expected<LoopedModelWeights, std::string> makeSyntheticLoopedWeights(
    const LoopedTransformerConfig& config, const LoopedGeometry& geometry,
    uint64_t seed);

// Causal full-attention branch with persistent KV state.
struct LoopedSlotState {
  uint32_t kv_len = 0;
  std::vector<float> kv_k;  // [kv_len, attn_heads, attn_head_dim]
  std::vector<float> kv_v;
  std::vector<float> gdn_hist;  // [(gdn_kernel-1) * C]
  std::vector<float> gdn_mem;   // [gdn_value_heads * S * S]
};

struct LoopedTransformerState {
  std::vector<LoopedSlotState> slots;
  explicit LoopedTransformerState(const LoopedSlotMap& map)
      : slots(map.logicalStateSlots()) {}
  void reset() {
    for (LoopedSlotState& s : slots) s = LoopedSlotState{};
  }
};

bool loopedBackendAvailable(LoopedBackendKind backend);

class LoopedTransformer {
 public:
  static std::expected<std::unique_ptr<LoopedTransformer>, std::string> create(
      LoopedTransformerConfig config, LoopedModelWeights weights);

  ~LoopedTransformer();
  LoopedTransformer(const LoopedTransformer&) = delete;
  LoopedTransformer& operator=(const LoopedTransformer&) = delete;

  const LoopedTransformerConfig& config() const;
  const LoopedSlotMap& slotMap() const;
  uint32_t hidden() const;
  uint32_t physicalLayers() const;
  const LoopedLayerWeights& layerWeights(uint32_t physical_slot) const;
  const std::vector<float>& projection() const;

  // Runs one forward pass over `tokens` rows of `hidden_in` [tokens, hidden].
  // `state` carries the per-logical-slot KV / GDN state and is updated in
  // place; it must have been built from this model's slot map.
  bool forward(std::span<const float> hidden_in, uint32_t tokens,
               LoopedBackendKind backend, LoopedTransformerState* state,
               std::vector<float>* hidden_out, std::string* error = nullptr);

  // Identity probes used to prove weight sharing and state isolation:
  //  - weightData / physicalWeightHandle: identical for every pass that reads
  //    the same recurrent physical slot;
  //  - logicalStateHandle: distinct for distinct logical state slots.
  // Handles are device addresses (or host addresses on CPU), 0 when unavailable.
  const float* weightData(uint32_t physical_slot) const;
  uint64_t physicalWeightHandle(LoopedBackendKind backend,
                                uint32_t physical_slot,
                                std::string* error = nullptr);
  uint64_t logicalStateHandle(LoopedBackendKind backend,
                              LoopedTransformerState* state,
                              uint32_t logical_slot,
                              std::string* error = nullptr);

 private:
  struct Impl;
  explicit LoopedTransformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::model
