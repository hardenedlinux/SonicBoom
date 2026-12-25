// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan dense-LLM executor: weights uploaded once in compressed form, a
// reusable KV cache and activation scratch, and chunked prefill / single-token
// decode through the portable compute shaders in core/src/vulkan/shaders.
//
// This header is internal to core/src/vulkan and deliberately exposes no
// Vulkan types: the Vulkan runtime sits behind a pimpl owned by VkLlmSession.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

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
  // a default capped at the model context length and 4096) and reusable
  // scratch. Returns false with `error` (and last_error()) on failure.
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

  // Reset the sequence position. The KV cache is not zeroed: positions are
  // overwritten before they are read.
  void reset();

  const std::vector<float>& logits() const noexcept;

  VkLlmMemoryStats memory_stats() const;
  uint64_t n_ctx() const noexcept;
  uint64_t position() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sonicboom::vulkan
