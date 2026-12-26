// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

#include "vk_buffer.h"

#include <algorithm>
#include <cstring>

#include "vk_context.h"

namespace sonicboom::vulkan {

VkDeviceBuffer::~VkDeviceBuffer() { reset(); }

VkDeviceBuffer::VkDeviceBuffer(VkDeviceBuffer&& other) noexcept
    : ctx_(other.ctx_),
      buffer_(other.buffer_),
      memory_(other.memory_),
      size_(other.size_),
      alloc_size_(other.alloc_size_),
      mapped_(other.mapped_),
      tracked_(other.tracked_),
      owns_(other.owns_) {
  other.ctx_ = nullptr;
  other.buffer_ = VK_NULL_HANDLE;
  other.memory_ = VK_NULL_HANDLE;
  other.size_ = 0;
  other.alloc_size_ = 0;
  other.mapped_ = nullptr;
  other.owns_ = false;
}

VkDeviceBuffer& VkDeviceBuffer::operator=(VkDeviceBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    ctx_ = other.ctx_;
    buffer_ = other.buffer_;
    memory_ = other.memory_;
    size_ = other.size_;
    alloc_size_ = other.alloc_size_;
    mapped_ = other.mapped_;
    tracked_ = other.tracked_;
    owns_ = other.owns_;
    other.ctx_ = nullptr;
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.size_ = 0;
    other.alloc_size_ = 0;
    other.mapped_ = nullptr;
    other.owns_ = false;
  }
  return *this;
}

bool VkDeviceBuffer::create(size_t bytes, bool tracked) {
  reset();
  VkContext& ctx = VkContext::get();
  if (!ctx.ok()) return false;
  // Pad to 16 bytes so shaders may use 128-bit loads and 32-bit word reads
  // with a little readable slack beyond the logical end of the buffer.
  const size_t padded = std::max<size_t>(16, (bytes + 4u + 15u) & ~size_t(15u));
  int memory_type = -1;
  if (!ctx.allocate_buffer(padded, &memory_type, &buffer_, &memory_,
                           &mapped_)) {
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    mapped_ = nullptr;
    return false;
  }
  ctx_ = &ctx;
  size_ = bytes;
  alloc_size_ = padded;
  tracked_ = tracked;
  owns_ = true;
  return true;
}

bool VkDeviceBuffer::create_host_pinned(size_t bytes, bool tracked) {
  reset();
  VkContext& ctx = VkContext::get();
  if (!ctx.ok()) return false;
  const size_t padded = std::max<size_t>(16, (bytes + 4u + 15u) & ~size_t(15u));
  if (!ctx.allocate_host_buffer(padded, &buffer_, &memory_, &mapped_)) {
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    mapped_ = nullptr;
    return false;
  }
  ctx_ = &ctx;
  size_ = bytes;
  alloc_size_ = padded;
  tracked_ = tracked;
  owns_ = true;
  return true;
}

void VkDeviceBuffer::reset() {
  if (owns_ && ctx_ && (buffer_ != VK_NULL_HANDLE || memory_ != VK_NULL_HANDLE)) {
    ctx_->release_buffer(buffer_, memory_, tracked_ ? alloc_size_ : 0,
                         mapped_ != nullptr);
  }
  ctx_ = nullptr;
  buffer_ = VK_NULL_HANDLE;
  memory_ = VK_NULL_HANDLE;
  size_ = 0;
  alloc_size_ = 0;
  mapped_ = nullptr;
  owns_ = false;
}

bool VkDeviceBuffer::upload(const void* data, size_t bytes) {
  if (!valid() || !ctx_ || bytes > size_) return false;
  if (bytes == 0) return true;
  if (!data) return false;
  if (mapped_) {
    std::memcpy(mapped_, data, bytes);
    if (bytes == size_ && alloc_size_ > size_) {
      std::memset(static_cast<unsigned char*>(mapped_) + size_, 0,
                  alloc_size_ - size_);
    }
    return true;
  }
  if (!ctx_->upload_buffer(buffer_, 0, data, bytes)) return false;
  if (bytes == size_ && alloc_size_ > size_) {
    unsigned char pad[32] = {0};
    const size_t extra = alloc_size_ - size_;
    if (extra > sizeof(pad)) return false;
    if (!ctx_->upload_buffer(buffer_, size_, pad, extra)) return false;
  }
  return true;
}

bool VkDeviceBuffer::upload(std::span<const float> data) {
  return upload(data.data(), data.size_bytes());
}

bool VkDeviceBuffer::upload(std::span<const std::byte> data) {
  return upload(data.data(), data.size());
}

bool VkDeviceBuffer::download(void* dst, size_t bytes) const {
  if (!valid() || !ctx_ || bytes > size_) return false;
  if (bytes == 0) return true;
  if (!dst) return false;
  if (mapped_) {
    std::memcpy(dst, mapped_, bytes);
    return true;
  }
  return ctx_->download_buffer(buffer_, 0, dst, bytes);
}

bool VkDeviceBuffer::download(std::span<float> dst) const {
  return download(dst.data(), dst.size_bytes());
}

}  // namespace sonicboom::vulkan
