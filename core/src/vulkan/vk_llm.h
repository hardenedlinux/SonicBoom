// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan LLM executor: dense models (Gemma 4, Qwen2) and Qwen3.5-MoE with
// Gated DeltaNet layers. Weights are uploaded once in compressed form, with a
// reusable KV cache, persistent GDN recurrent state, and activation scratch;
// chunked prefill and single-token decode run through the portable compute
// shaders in core/src/vulkan/shaders. Routed MoE expert weights may live in
// device-local memory, host-pinned memory, or a small streamed slab depending
// on the device budget.
//
// This header is internal to core/src/vulkan and deliberately exposes no
// Vulkan types: the Vulkan runtime sits behind a pimpl owned by VkLlmSession.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <sonicboom/planner/kv_gc.h>

namespace sonicboom::model {
struct Gemma4Model;
}

namespace sonicboom::vulkan {

struct VkLlmMemoryStats {
  uint64_t used_bytes = 0;
  uint64_t peak_bytes = 0;
  bool uma_active = false;
  std::string device_name;
  uint32_t subgroup_size = 0;
};

class VkLlmSession {
 public:
  VkLlmSession();
  ~VkLlmSession();
  VkLlmSession(VkLlmSession&&) noexcept;
  VkLlmSession& operator=(VkLlmSession&&) noexcept;
  VkLlmSession(const VkLlmSession&) = delete;
  VkLlmSession& operator=(const VkLlmSession&) = delete;

  // Upload the model weights, allocate the KV cache for `n_ctx` slots (0 picks
  // a default capped at the model context length and 4096), persistent Gated
  // DeltaNet state for recurrent layers, and reusable scratch. Returns false
  // with `error` (and last_error()) on failure.
  bool init(const model::Gemma4Model& model, uint64_t n_ctx,
            std::string* error = nullptr);

  bool ok() const noexcept;
  const std::string& last_error() const noexcept;

  // Process `tokens` at the current position (chunks of up to 64 tokens) and
  // leave logits for the last token in logits().
  bool prefill(std::span<const uint32_t> tokens);

  // Process one token at the current position, updating the KV cache and
  // leaving next-token logits in logits().
  bool decode_step(uint32_t token);

  // Greedy decode variant: runs the same forward pass but reduces the head
  // logits to the lowest-id argmax on device (no full-vocab host transfer).
  bool decode_step_argmax(uint32_t token, uint32_t* token_out);

  // Reset the sequence position and zero the Gated DeltaNet conv history and
  // recurrent memory. The KV cache is not zeroed: positions are overwritten
  // before they are read.
  void reset();

  const std::vector<float>& logits() const noexcept;

  VkLlmMemoryStats memory_stats() const;
  uint64_t n_ctx() const noexcept;
  uint64_t position() const noexcept;

  // Generational KV cache GC (gkvgc). Disabled by default: strict mode keeps
  // the full-width KV cache and issues no extra dispatches. Enabling caps
  // full-attention (non sliding-window) caches at min(n_ctx, budget) physical
  // slots and compacts them with compute shaders when full. Changing the
  // config resets the session position.
  void set_kv_gc(const planner::KvGcConfig& cfg);
  planner::KvGcStats kv_gc_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::vulkan
