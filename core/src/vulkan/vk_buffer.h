// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan storage buffer wrapper: device-local + reusable staging on discrete
// GPUs, persistently mapped zero-copy on UMA devices. Internal to
// core/src/vulkan.

#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace sonicboom::vulkan {

class VkContext;

class VkDeviceBuffer {
 public:
  VkDeviceBuffer() = default;
  ~VkDeviceBuffer();
  VkDeviceBuffer(VkDeviceBuffer&& other) noexcept;
  VkDeviceBuffer& operator=(VkDeviceBuffer&& other) noexcept;
  VkDeviceBuffer(const VkDeviceBuffer&) = delete;
  VkDeviceBuffer& operator=(const VkDeviceBuffer&) = delete;

  // Allocate at least `bytes` of storage (padded to 16 bytes with a few extra
  // readable bytes so shaders can use 128-bit and unaligned-safe 32-bit
  // reads). `tracked` counts the allocation in the context memory stats.
  bool create(size_t bytes, bool tracked = true);
  // Host-visible coherent persistently mapped buffer (discrete-GPU fallback
  // for routed expert weights that do not fit in device-local memory).
  bool create_host_pinned(size_t bytes, bool tracked = true);
  bool valid() const { return buffer_ != VK_NULL_HANDLE; }
  size_t size() const { return size_; }
  ::VkBuffer handle() const { return buffer_; }
  bool mapped() const { return mapped_ != nullptr; }
  void* mapped_ptr() const { return mapped_; }

  bool upload(const void* data, size_t bytes);
  bool upload(std::span<const float> data);
  bool upload(std::span<const std::byte> data);
  bool download(void* dst, size_t bytes) const;
  bool download(std::span<float> dst) const;

  void reset();

 private:
  VkContext* ctx_ = nullptr;
  ::VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  size_t size_ = 0;
  size_t alloc_size_ = 0;
  void* mapped_ = nullptr;
  bool tracked_ = true;
  bool owns_ = false;
};

}  // namespace sonicboom::vulkan
