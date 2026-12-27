// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Internal Vulkan 1.2 compute runtime: instance/device selection, UMA and
// staging buffer allocation, embedded SPIR-V pipelines, descriptor pools,
// command batches with explicit compute barriers, and optional profiling.
//
// This header is internal to core/src/vulkan; it is never included from
// core/include/sonicboom or capi/. Vulkan types stay behind this boundary.

#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "vk_buffer.h"

namespace sonicboom::vulkan {

struct VulkanMemoryStats {
  uint64_t used_bytes = 0;
  uint64_t peak_bytes = 0;
  bool uma_active = false;
  std::string device_name;
  uint32_t subgroup_size = 0;
};

enum class VulkanCapsTier { Baseline = 0, F16 = 1, Coop = 2 };

struct VulkanDeviceInfo {
  std::string name;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  uint32_t api_version = 0;
  VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
  uint32_t subgroup_size = 0;
  VkSubgroupFeatureFlags subgroup_ops = 0;
  uint64_t device_local_bytes = 0;
  uint64_t system_ram_bytes = 0;
  bool uma_active = false;
  bool float16_supported = false;
  bool has_16bit_storage = false;
  bool has_8bit_storage = false;
  bool has_shader_f16 = false;
  bool has_coop_matrix_f16_16x16x16 = false;
  bool vulkan_memory_model = false;
  VulkanCapsTier caps_tier = VulkanCapsTier::Baseline;
  bool timestamp_supported = false;
  float timestamp_period_ns = 0.0f;
  int physical_device_index = -1;
};

// Runtime availability query used by the backend selector.
bool vulkan_available() noexcept;

class VkContext {
 public:
  static VkContext& get();

  VkContext(const VkContext&) = delete;
  VkContext& operator=(const VkContext&) = delete;

  bool ok() const { return available_; }
  const std::string& last_error() const { return error_; }
  const VulkanDeviceInfo& info() const { return info_; }
  std::string summary() const;
  std::string device_summary() const { return summary(); }

  VkDevice device() const { return device_; }
  VkQueue queue() const { return queue_; }
  VkCommandBuffer command_buffer() const { return command_buffer_; }
  uint32_t subgroup_size() const { return info_.subgroup_size; }
  bool uma_active() const { return info_.uma_active; }
  bool has_16bit_storage() const { return info_.has_16bit_storage; }
  bool has_8bit_storage() const { return info_.has_8bit_storage; }
  bool has_shader_f16() const { return info_.has_shader_f16; }
  bool has_coop_matrix_f16_16x16x16() const {
    return info_.has_coop_matrix_f16_16x16x16;
  }
  VulkanCapsTier caps_tier() const { return info_.caps_tier; }
  bool profile_enabled() const { return profile_enabled_; }
  uint32_t max_profile_queries() const { return kMaxProfileQueries; }
  const VkPhysicalDeviceMemoryProperties& memory_properties() const {
    return mem_props_;
  }

  VulkanMemoryStats memory_stats() const;

  // Register a runtime-compiled SPIR-V compute module under `name`. The
  // registered module takes precedence over the embedded shader table in
  // get_pipeline(). The SPIR-V is expected to bake its own local size (the
  // pipeline is still cached per (name, bindings, local_size)); no
  // specialization info is attached to registered modules.
  bool register_spirv_shader(std::string_view name,
                             std::span<const uint32_t> words);

  // Pipeline and descriptor helpers (used by VkBatch).
  VkPipeline get_pipeline(const char* shader, uint32_t binding_count,
                          uint32_t local_size);
  VkDescriptorSetLayout descriptor_set_layout(uint32_t binding_count);
  VkPipelineLayout pipeline_layout(uint32_t binding_count);
  VkDescriptorSet allocate_descriptor_set(VkDescriptorSetLayout layout,
                                         uint32_t binding_count = 0);
  VkDescriptorSet cached_descriptor_set(const VkBuffer* handles, uint32_t n);
  void reset_descriptor_pools();
  VkResult create_raw_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags required,
                             VkMemoryPropertyFlags preferred,
                             VkBuffer* buffer, VkDeviceMemory* memory,
                             void** mapped, bool* is_mapped);
  void destroy_raw_buffer(VkBuffer buffer, VkDeviceMemory memory) const;

  // User-visible buffer allocation/transfer (called by VkBuffer).
  bool allocate_buffer(size_t bytes, int* memory_type, VkBuffer* out_buffer,
                       VkDeviceMemory* out_memory, void** out_mapped);
  // Host-pinned mapped storage buffer (HOST_VISIBLE | HOST_COHERENT) for
  // discrete-GPU routed-expert weights too large for VRAM.
  bool allocate_host_buffer(size_t bytes, VkBuffer* out_buffer,
                            VkDeviceMemory* out_memory, void** out_mapped);
  void release_buffer(VkBuffer buffer, VkDeviceMemory memory, size_t bytes,
                      bool mapped = false);
  bool upload_buffer(VkBuffer dst, size_t dst_offset, const void* src,
                     size_t bytes);
  bool download_buffer(VkBuffer src, size_t src_offset, void* dst,
                       size_t bytes);

  // Command batching.
  class Batch;
  std::unique_ptr<Batch> begin_batch();
  // Secondary command buffer for recording a replayable batch, and a batch
  // that records onto it with reusable-command-buffer semantics.
  VkCommandBuffer allocate_secondary_command_buffer();
  void free_secondary_command_buffer(VkCommandBuffer cmd);
  std::unique_ptr<Batch> begin_replay_batch(VkCommandBuffer cmd);
  bool submit_replay(VkCommandBuffer cmd);
  bool write_staging(size_t offset, const void* src, size_t bytes);
  bool in_batch() const { return in_batch_; }
  void set_in_batch(bool v) { in_batch_ = v; }
  void record_batch_barriers(VkCommandBuffer cmd);
  bool send_immediate_copy(VkBuffer src, VkBuffer dst, size_t src_offset,
                           size_t dst_offset, size_t bytes);
  bool read_staging(void* dst, size_t bytes);
  void profile_begin_batch();
  uint32_t profile_write_begin();
  uint32_t profile_write_end(uint32_t start);
  void profile_record(const char* op, uint32_t qstart, uint32_t qend);
  void profile_end_batch();
  void dump_profile(const char* tag, bool reset = true);
  void set_error(const std::string& msg);

 private:
  VkContext();
  ~VkContext() = default;  // singleton is intentionally process-lifetime

  bool init();
  bool create_instance();
  bool select_device();
  bool create_device();
  bool create_command_resources();
  bool create_staging();

  int find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required,
                       VkMemoryPropertyFlags preferred) const;

  bool available_ = false;
  std::string error_;
  VulkanDeviceInfo info_;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
  VkFence immediate_fence_ = VK_NULL_HANDLE;
  VkFence batch_fence_ = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
  VkQueryPool query_pool_ = VK_NULL_HANDLE;
  static constexpr uint32_t kMaxProfileQueries = 16384;
  bool profile_enabled_ = false;
  bool in_batch_ = false;

  VkBuffer staging_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory staging_memory_ = VK_NULL_HANDLE;
  void* staging_mapped_ = nullptr;
  size_t staging_size_ = 0;

  std::vector<VkDescriptorPool> descriptor_pools_;
  size_t active_descriptor_pool_ = 0;
  static constexpr uint32_t kSetChunk = 128;
  VkDescriptorSet descriptor_chunks_[17][128]{};
  uint32_t descriptor_chunk_next_[17]{};
  uint32_t descriptor_chunk_left_[17]{};
  VkDescriptorSetLayout descriptor_layouts_[17]{};
  VkPipelineLayout pipeline_layouts_[17]{};
  struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const noexcept {
      return std::hash<std::string_view>{}(s);
    }
  };
  struct StringEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
      return a == b;
    }
  };
  struct PipelineRec {
    uint32_t bindings = 0;
    uint32_t local_size = 0;
    VkPipeline pipeline = VK_NULL_HANDLE;
  };
  std::unordered_map<std::string, std::vector<PipelineRec>, StringHash,
                     StringEq>
      pipelines_;
  std::string last_pipeline_shader_;
  uint32_t last_pipeline_bindings_ = 0;
  uint32_t last_pipeline_local_ = 0;
  VkPipeline last_pipeline_ = VK_NULL_HANDLE;
  std::mutex spirv_shader_mu_;
  std::unordered_map<std::string, std::vector<uint32_t>, StringHash, StringEq>
      spirv_shaders_;
  struct PipeFastEnt {
    uint64_t hash = 0;
    char name[32]{};
    uint32_t bindings = 0;
    uint32_t local_size = 0;
    VkPipeline pipeline = VK_NULL_HANDLE;
  };
  static constexpr uint32_t kPipeFast = 64;
  PipeFastEnt pipe_fast_[kPipeFast]{};

  struct DescCacheKey {
    uint32_t n = 0;
    VkBuffer h[16]{};
    bool operator==(const DescCacheKey& o) const noexcept {
      if (n != o.n) return false;
      for (uint32_t i = 0; i < n; ++i) {
        if (h[i] != o.h[i]) return false;
      }
      return true;
    }
  };
  struct DescCacheHash {
    size_t operator()(const DescCacheKey& k) const noexcept {
      uint64_t x = 0x9e3779b97f4a7c15ull ^ k.n;
      for (uint32_t i = 0; i < k.n; ++i) {
        uint64_t v = reinterpret_cast<uint64_t>(k.h[i]);
        x ^= v + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
      }
      return static_cast<size_t>(x);
    }
  };
  std::unordered_map<DescCacheKey, VkDescriptorSet, DescCacheHash>
      descriptor_cache_;
  struct DescFastEnt {
    uint64_t hash = 0;
    const DescCacheKey* key = nullptr;
    VkDescriptorSet set = VK_NULL_HANDLE;
  };
  static constexpr uint32_t kDescFast = 2048;
  DescFastEnt desc_fast_[kDescFast]{};
  std::vector<VkDescriptorPool> cache_pools_;
  VkDescriptorSet cache_chunks_[17][128]{};
  uint32_t cache_chunk_next_[17]{};
  uint32_t cache_chunk_left_[17]{};
  VkDescriptorSet allocate_cached_descriptor_set(VkDescriptorSetLayout layout,
                                                 uint32_t binding_count);

  std::atomic<uint64_t> used_bytes_{0};
  std::atomic<uint64_t> peak_bytes_{0};

  struct ProfileAccum {
    uint64_t calls = 0;
    double total_ns = 0.0;
  };
  std::mutex profile_mu_;
  std::vector<std::pair<std::string, ProfileAccum>> profile_stats_;
  std::vector<std::pair<uint32_t, uint32_t>> profile_queries_;
  std::vector<std::string> profile_names_;
  uint32_t profile_count_ = 0;
};

class VkContext::Batch {
 public:
  explicit Batch(VkContext* ctx);
  Batch(VkContext* ctx, VkCommandBuffer cmd, bool reusable);
  ~Batch();

  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;

  bool ok() const { return active_ && !failed_; }
  void dispatch(const char* shader, std::initializer_list<VkDeviceBuffer*> buffers,
                const void* push, size_t push_bytes, uint32_t gx,
                uint32_t gy = 1, uint32_t gz = 1, uint32_t local_size = 64,
                uint32_t write_mask = 0);
  void dispatch(const char* shader, const std::vector<VkDeviceBuffer*>& buffers,
                const void* push, size_t push_bytes, uint32_t gx,
                uint32_t gy = 1, uint32_t gz = 1, uint32_t local_size = 64,
                uint32_t write_mask = 0);
  void dispatch(const char* shader, VkDeviceBuffer* const* buffers,
                uint32_t buffer_count, const void* push, size_t push_bytes,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                uint32_t local_size = 64, uint32_t write_mask = 0);
  void barrier();
  void copy_to_staging(VkBuffer src, size_t bytes);
  bool upload_bytes(VkBuffer dst, size_t dst_offset, const void* src,
                    size_t bytes);
  bool submit();

 private:
  void dispatch_impl(const char* shader, VkDeviceBuffer* const* buffers,
                     uint32_t n, const void* push, size_t push_bytes,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t local_size, uint32_t write_mask);
  VkContext* ctx_ = nullptr;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  bool active_ = false;
  bool failed_ = false;
  bool profiled_ = false;
  static constexpr uint32_t kTracked = 96;
  VkBuffer tracked_writes_[kTracked]{};
  VkBuffer tracked_reads_[kTracked]{};
  uint32_t tracked_write_count_ = 0;
  uint32_t tracked_read_count_ = 0;
  bool tracked_overflow_ = false;
  size_t staging_upload_off_ = 0;
};

}  // namespace sonicboom::vulkan
