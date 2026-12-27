// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>

#include "vk_context.h"

#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

#include <unistd.h>

#include "vk_shaders_gen.h"

namespace sonicboom::vulkan {

namespace {

const char* env_or_null(const char* name) {
  const char* v = std::getenv(name);
  return (v && *v) ? v : nullptr;
}

bool env_is_one(const char* name) {
  const char* v = env_or_null(name);
  return v && std::string_view(v) == "1";
}

const char* device_type_name(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}

int device_score(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 5;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_OTHER: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
    default: return 0;
  }
}

uint32_t api_major(uint32_t v) { return VK_API_VERSION_MAJOR(v); }
uint32_t api_minor(uint32_t v) { return VK_API_VERSION_MINOR(v); }
uint32_t api_patch(uint32_t v) { return VK_API_VERSION_PATCH(v); }

void compute_barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
}

}  // namespace

VkContext& VkContext::get() {
  static VkContext* instance = new VkContext();
  return *instance;
}

VkContext::VkContext() { available_ = init(); }

void VkContext::set_error(const std::string& msg) { error_ = msg; }

bool VkContext::create_instance() {
  std::vector<const char*> layers;
  if (env_is_one("SONICBOOM_VK_VALIDATION")) {
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> props(count);
    if (count) vkEnumerateInstanceLayerProperties(&count, props.data());
    bool found = false;
    for (const auto& lp : props) {
      if (std::string_view(lp.layerName) == "VK_LAYER_KHRONOS_validation") {
        found = true;
        break;
      }
    }
    if (found) {
      layers.push_back("VK_LAYER_KHRONOS_validation");
    } else {
      std::fprintf(stderr,
                   "[vulkan] SONICBOOM_VK_VALIDATION=1 but "
                   "VK_LAYER_KHRONOS_validation is not installed; continuing "
                   "without validation\n");
    }
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "SonicBoom";
  app.applicationVersion = VK_MAKE_VERSION(0, 1, 5);
  app.pEngineName = "SonicBoom";
  app.engineVersion = VK_MAKE_VERSION(0, 1, 5);
  app.apiVersion = VK_API_VERSION_1_2;

  VkInstanceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ci.pApplicationInfo = &app;
  ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
  ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

  VkResult r = vkCreateInstance(&ci, nullptr, &instance_);
  if (r != VK_SUCCESS) {
    set_error("vkCreateInstance failed (VkResult " + std::to_string(r) + ")");
    instance_ = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

bool VkContext::select_device() {
  uint32_t count = 0;
  VkResult r = vkEnumeratePhysicalDevices(instance_, &count, nullptr);
  if (r != VK_SUCCESS || count == 0) {
    set_error("no Vulkan physical devices available");
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  r = vkEnumeratePhysicalDevices(instance_, &count, devices.data());
  if (r != VK_SUCCESS) {
    set_error("vkEnumeratePhysicalDevices failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }

  int explicit_index = -1;
  bool has_explicit = false;
  if (const char* dv = env_or_null("SONICBOOM_VK_DEVICE")) {
    char* end = nullptr;
    unsigned long v = std::strtoul(dv, &end, 10);
    if (!end || *end != '\0' || v >= count) {
      set_error(std::string("SONICBOOM_VK_DEVICE='") + dv +
                "' is not a valid physical device index (device count " +
                std::to_string(count) + ")");
      return false;
    }
    explicit_index = static_cast<int>(v);
    has_explicit = true;
  }
  const bool allow_cpu = env_is_one("SONICBOOM_VK_ALLOW_CPU");

  int best = -1;
  int best_score = -1;
  std::string reject_reason;
  VkPhysicalDeviceProperties best_props{};
  VkPhysicalDeviceSubgroupProperties best_subgroup{};
  uint32_t best_family = 0;

  for (uint32_t i = 0; i < count; ++i) {
    if (has_explicit && static_cast<int>(i) != explicit_index) continue;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(devices[i], &props);
    if (props.apiVersion < VK_API_VERSION_1_2) {
      reject_reason = "Vulkan 1.2 required";
      continue;
    }
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    if (qcount) {
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount,
                                               qprops.data());
    }
    int compute_family = -1;
    for (uint32_t q = 0; q < qcount; ++q) {
      if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        compute_family = static_cast<int>(q);
        break;
      }
    }
    if (compute_family < 0) {
      reject_reason = "no compute queue family";
      continue;
    }
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(devices[i], &props2);
    if (subgroup.subgroupSize == 0) {
      reject_reason = "subgroups unsupported";
      continue;
    }
    if (!(subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
      reject_reason = "subgroup arithmetic unsupported";
      continue;
    }
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !has_explicit &&
        !allow_cpu) {
      reject_reason =
          "CPU Vulkan device skipped (set SONICBOOM_VK_ALLOW_CPU=1 or "
          "SONICBOOM_VK_DEVICE=<idx>)";
      continue;
    }
    const int score = device_score(props.deviceType);
    if (score > best_score) {
      best = static_cast<int>(i);
      best_score = score;
      best_props = props;
      best_subgroup = subgroup;
      best_family = static_cast<uint32_t>(compute_family);
    }
  }

  if (best < 0) {
    std::string msg = "no suitable Vulkan 1.2 compute device";
    if (has_explicit) {
      msg += " at SONICBOOM_VK_DEVICE=" + std::to_string(explicit_index);
    }
    if (!reject_reason.empty()) msg += " (" + reject_reason + ")";
    set_error(msg);
    return false;
  }

  physical_device_ = devices[best];
  queue_family_ = best_family;
  info_.name = best_props.deviceName;
  info_.vendor_id = best_props.vendorID;
  info_.device_id = best_props.deviceID;
  info_.api_version = best_props.apiVersion;
  info_.type = best_props.deviceType;
  info_.subgroup_size = best_subgroup.subgroupSize;
  info_.subgroup_ops = best_subgroup.supportedOperations;
  info_.physical_device_index = best;
  info_.device_local_bytes = 0;
  info_.system_ram_bytes = 0;
  info_.uma_active = false;
  info_.float16_supported = false;
  info_.timestamp_supported = false;
  info_.timestamp_period_ns = 0.0f;

  vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props_);
  for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
    const auto& heap = mem_props_.memoryHeaps[i];
    if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      info_.device_local_bytes += heap.size;
    }
  }
  {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
      info_.system_ram_bytes =
          static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    }
  }

  // UMA detection: a device-local + host-visible + host-coherent memory type
  // whose heap covers more than half of system RAM is a unified-memory device.
  int combined_type = -1;
  VkDeviceSize combined_heap_bytes = 0;
  std::vector<uint32_t> seen_heaps;
  for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((f & want) == want) {
      if (combined_type < 0) combined_type = static_cast<int>(i);
      const uint32_t heap_index = mem_props_.memoryTypes[i].heapIndex;
      if (std::find(seen_heaps.begin(), seen_heaps.end(), heap_index) ==
          seen_heaps.end()) {
        seen_heaps.push_back(heap_index);
        combined_heap_bytes += mem_props_.memoryHeaps[heap_index].size;
      }
    }
  }
  bool uma_auto = combined_type >= 0 && info_.system_ram_bytes > 0 &&
                  static_cast<uint64_t>(combined_heap_bytes) * 2 >
                      info_.system_ram_bytes;
  bool uma_active = uma_auto;
  if (const char* ue = env_or_null("SONICBOOM_VK_UMA")) {
    if (std::string_view(ue) == "0") {
      uma_active = false;
    } else if (std::string_view(ue) == "1") {
      uma_active = true;
    } else if (std::string_view(ue) != "auto") {
      set_error(std::string("SONICBOOM_VK_UMA='") + ue +
                "' must be auto, 0, or 1");
      return false;
    }
  }
  if (uma_active && combined_type < 0) {
    set_error(
        "UMA requested but the selected Vulkan device has no "
        "DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type");
    return false;
  }
  info_.uma_active = uma_active;

  // Optional device extensions and features for the capability-gated prefill
  // paths. These are queried, never assumed: a device that lacks any of them
  // stays on the portable Vulkan 1.2 baseline.
  auto has_device_extension = [&](const char* wanted) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &n,
                                            nullptr) != VK_SUCCESS ||
        n == 0)
      return false;
    std::vector<VkExtensionProperties> exts(n);
    if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &n,
                                             exts.data()) != VK_SUCCESS)
      return false;
    for (const auto& e : exts) {
      if (std::string_view(e.extensionName) == wanted) return true;
    }
    return false;
  };

  VkPhysicalDevice16BitStorageFeatures f16_store{};
  f16_store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  VkPhysicalDevice8BitStorageFeatures f8_store{};
  f8_store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  VkPhysicalDeviceShaderFloat16Int8Features f16{};
  f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
  coop_feat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
  vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
  f16_store.pNext = &f8_store;
  f8_store.pNext = &f16;
  f16.pNext = &coop_feat;
  coop_feat.pNext = &vmm;
  VkPhysicalDeviceFeatures2 features2{};
  features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext = &f16_store;
  vkGetPhysicalDeviceFeatures2(physical_device_, &features2);

  const bool ext_16bit =
      has_device_extension(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
  const bool ext_8bit =
      has_device_extension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
  const bool ext_coop =
      has_device_extension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  info_.float16_supported = f16.shaderFloat16 == VK_TRUE;
  info_.has_16bit_storage =
      ext_16bit && f16_store.storageBuffer16BitAccess == VK_TRUE;
  info_.has_8bit_storage =
      ext_8bit && f8_store.storageBuffer8BitAccess == VK_TRUE;
  info_.has_shader_f16 = f16.shaderFloat16 == VK_TRUE;
  info_.vulkan_memory_model = vmm.vulkanMemoryModel == VK_TRUE;

  bool coop_has_16x16x16 = false;
  if (ext_coop && coop_feat.cooperativeMatrix == VK_TRUE) {
    auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(
            instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (fn) {
      uint32_t nprops = 0;
      if (fn(physical_device_, &nprops, nullptr) == VK_SUCCESS &&
          nprops > 0) {
        std::vector<VkCooperativeMatrixPropertiesKHR> props(nprops);
        for (auto& p : props) {
          p.sType =
              VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          p.pNext = nullptr;
        }
        if (fn(physical_device_, &nprops, props.data()) == VK_SUCCESS) {
          for (const auto& p : props) {
            if (p.MSize == 16u && p.NSize == 16u && p.KSize == 16u &&
                p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR) {
              coop_has_16x16x16 = true;
              break;
            }
          }
        }
      }
    }
  }
  info_.has_coop_matrix_f16_16x16x16 = coop_has_16x16x16;

  const bool f16_ready = info_.has_16bit_storage && info_.has_shader_f16;
  const bool coop_ready = coop_has_16x16x16 && f16_ready &&
                          info_.vulkan_memory_model;
  const char* caps_env = env_or_null("SONICBOOM_VK_CAPS");
  const std::string_view caps_mode = caps_env ? caps_env : "auto";
  if (caps_mode == "baseline") {
    info_.caps_tier = VulkanCapsTier::Baseline;
  } else if (caps_mode == "f16") {
    if (!f16_ready) {
      set_error(
          "SONICBOOM_VK_CAPS=f16 requires VK_KHR_16bit_storage "
          "(storageBuffer16BitAccess) and shaderFloat16 on the selected "
          "device");
      return false;
    }
    info_.caps_tier = VulkanCapsTier::F16;
  } else if (caps_mode == "coop") {
    if (!coop_has_16x16x16 || !f16_ready ||
        !info_.vulkan_memory_model) {
      set_error(
          "SONICBOOM_VK_CAPS=coop requires VK_KHR_cooperative_matrix "
          "(16x16x16 f16*f16+f32 subgroup), VK_KHR_16bit_storage, "
          "shaderFloat16 and VulkanMemoryModel on the selected device");
      return false;
    }
    info_.caps_tier = VulkanCapsTier::Coop;
  } else if (caps_mode == "auto") {
    if (coop_ready) info_.caps_tier = VulkanCapsTier::Coop;
    else if (f16_ready) info_.caps_tier = VulkanCapsTier::F16;
    else info_.caps_tier = VulkanCapsTier::Baseline;
  } else {
    set_error(std::string("SONICBOOM_VK_CAPS='") + std::string(caps_mode) +
              "' must be auto, baseline, f16, or coop");
    return false;
  }

  return true;
}

bool VkContext::create_device() {
  const float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = queue_family_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;

  // Enable only the optional extensions/features the selected capability tier
  // actually needs and the device advertises; baseline enables none.
  std::vector<const char*> enabled_exts;
  std::vector<VkExtensionProperties> avail_exts;
  {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &n,
                                             nullptr) == VK_SUCCESS &&
        n > 0) {
      avail_exts.resize(n);
      if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &n,
                                               avail_exts.data()) != VK_SUCCESS)
        avail_exts.clear();
    }
  }
  auto avail = [&](const char* name) {
    for (const auto& e : avail_exts)
      if (std::string_view(e.extensionName) == name) return true;
    return false;
  };
  VkPhysicalDevice16BitStorageFeatures en_f16_store{};
  en_f16_store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  VkPhysicalDeviceShaderFloat16Int8Features en_f16{};
  en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop{};
  en_coop.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  VkPhysicalDeviceVulkanMemoryModelFeatures en_vmm{};
  en_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
  VkPhysicalDeviceFeatures2 en_features{};
  en_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

  if (info_.caps_tier != VulkanCapsTier::Baseline) {
    if (avail(VK_KHR_16BIT_STORAGE_EXTENSION_NAME))
      enabled_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
    if (avail(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME))
      enabled_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    en_f16_store.storageBuffer16BitAccess = VK_TRUE;
    en_f16.shaderFloat16 = VK_TRUE;
    if (info_.caps_tier == VulkanCapsTier::Coop) {
      if (avail(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
        enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
      en_coop.cooperativeMatrix = VK_TRUE;
      en_vmm.vulkanMemoryModel = VK_TRUE;
      en_vmm.pNext = nullptr;
      en_coop.pNext = &en_vmm;
      en_f16.pNext = &en_coop;
    }
    en_f16_store.pNext = &en_f16;
    en_features.pNext = &en_f16_store;
  }

  VkDeviceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  ci.queueCreateInfoCount = 1;
  ci.pQueueCreateInfos = &qci;
  ci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
  ci.ppEnabledExtensionNames =
      enabled_exts.empty() ? nullptr : enabled_exts.data();
  if (info_.caps_tier != VulkanCapsTier::Baseline)
    ci.pNext = &en_features;

  VkResult r = vkCreateDevice(physical_device_, &ci, nullptr, &device_);
  if (r != VK_SUCCESS) {
    set_error("vkCreateDevice failed (VkResult " + std::to_string(r) + ")");
    device_ = VK_NULL_HANDLE;
    return false;
  }
  vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
  if (!queue_) {
    set_error("vkGetDeviceQueue returned a null queue");
    return false;
  }
  return true;
}

bool VkContext::create_command_resources() {
  VkCommandPoolCreateInfo pci{};
  pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = queue_family_;
  VkResult r = vkCreateCommandPool(device_, &pci, nullptr, &command_pool_);
  if (r != VK_SUCCESS) {
    set_error("vkCreateCommandPool failed (VkResult " + std::to_string(r) +
              ")");
    return false;
  }
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = command_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  r = vkAllocateCommandBuffers(device_, &ai, &command_buffer_);
  if (r != VK_SUCCESS) {
    set_error("vkAllocateCommandBuffers failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }

  VkFenceCreateInfo fci{};
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  r = vkCreateFence(device_, &fci, nullptr, &immediate_fence_);
  if (r != VK_SUCCESS) {
    set_error("vkCreateFence failed (VkResult " + std::to_string(r) + ")");
    return false;
  }
  r = vkCreateFence(device_, &fci, nullptr, &batch_fence_);
  if (r != VK_SUCCESS) {
    set_error("vkCreateFence failed (VkResult " + std::to_string(r) + ")");
    return false;
  }

  VkPipelineCacheCreateInfo cci{};
  cci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  r = vkCreatePipelineCache(device_, &cci, nullptr, &pipeline_cache_);
  if (r != VK_SUCCESS) {
    set_error("vkCreatePipelineCache failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physical_device_, &props);
  uint32_t qcount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, nullptr);
  std::vector<VkQueueFamilyProperties> qprops(qcount);
  if (qcount) {
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount,
                                             qprops.data());
  }
  uint32_t valid_bits =
      queue_family_ < qcount ? qprops[queue_family_].timestampValidBits : 0;
  const bool can_timestamp =
      props.limits.timestampComputeAndGraphics == VK_TRUE && valid_bits > 0 &&
      props.limits.timestampPeriod > 0.0f;
  info_.timestamp_period_ns = props.limits.timestampPeriod;
  if (can_timestamp) {
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kMaxProfileQueries;
    r = vkCreateQueryPool(device_, &qpci, nullptr, &query_pool_);
    if (r == VK_SUCCESS) {
      info_.timestamp_supported = true;
    } else {
      query_pool_ = VK_NULL_HANDLE;
    }
  }
  const bool want_profile = env_is_one("SONICBOOM_VK_PROFILE");
  if (want_profile && !info_.timestamp_supported) {
    std::fprintf(stderr,
                 "[vulkan] SONICBOOM_VK_PROFILE=1 but timestamp queries are "
                 "not supported on this queue/device\n");
  }
  profile_enabled_ = want_profile && info_.timestamp_supported;
  return true;
}

bool VkContext::create_staging() {
  if (info_.uma_active) return true;
  staging_size_ = 16u * 1024u * 1024u;
  VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkMemoryPropertyFlags preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  bool mapped = false;
  VkResult r = create_raw_buffer(
      staging_size_, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      required, preferred, &staging_buffer_, &staging_memory_,
      &staging_mapped_, &mapped);
  if (r != VK_SUCCESS || !staging_mapped_) {
    set_error("failed to allocate the reusable Vulkan staging buffer");
    return false;
  }
  return true;
}

bool VkContext::read_staging(void* dst, size_t bytes) {
  if (bytes > staging_size_ || (bytes > 0 && !dst)) {
    set_error("Vulkan staging read request exceeds staging buffer");
    return false;
  }
  if (bytes == 0) return true;
  if (!staging_mapped_) {
    set_error("Vulkan staging buffer is not mapped");
    return false;
  }
  std::memcpy(dst, staging_mapped_, bytes);
  return true;
}

bool VkContext::init() {
  if (!create_instance()) return false;
  if (!select_device()) return false;
  if (!create_device()) return false;
  if (!create_command_resources()) return false;
  if (!create_staging()) return false;
  return true;
}

std::string VkContext::summary() const {
  if (!available_) return "Vulkan unavailable: " + error_;
  const char* tier = info_.caps_tier == VulkanCapsTier::Coop ? "coop"
                     : info_.caps_tier == VulkanCapsTier::F16 ? "f16"
                                                              : "baseline";
  char buf[768];
  std::snprintf(
      buf, sizeof buf,
      "Vulkan device[%d]: %s (type=%s api=%u.%u.%u subgroup=%u UMA=%s "
      "device_local=%.2f GiB system_ram=%.2f GiB float16=%s timestamps=%s "
      "caps=%s 16bit_storage=%s 8bit_storage=%s shader_f16=%s coop16x16x16=%s)",
      info_.physical_device_index, info_.name.c_str(),
      device_type_name(info_.type), api_major(info_.api_version),
      api_minor(info_.api_version), api_patch(info_.api_version),
      info_.subgroup_size, info_.uma_active ? "on" : "off",
      static_cast<double>(info_.device_local_bytes) / (1024.0 * 1024.0 * 1024.0),
      static_cast<double>(info_.system_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
      info_.float16_supported ? "yes" : "no",
      info_.timestamp_supported ? "yes" : "no", tier,
      info_.has_16bit_storage ? "yes" : "no",
      info_.has_8bit_storage ? "yes" : "no",
      info_.has_shader_f16 ? "yes" : "no",
      info_.has_coop_matrix_f16_16x16x16 ? "yes" : "no");
  return buf;
}

VulkanMemoryStats VkContext::memory_stats() const {
  VulkanMemoryStats s;
  s.used_bytes = used_bytes_.load(std::memory_order_relaxed);
  s.peak_bytes = peak_bytes_.load(std::memory_order_relaxed);
  s.uma_active = info_.uma_active;
  s.device_name = info_.name;
  s.subgroup_size = info_.subgroup_size;
  return s;
}

int VkContext::find_memory_type(uint32_t type_bits,
                                VkMemoryPropertyFlags required,
                                VkMemoryPropertyFlags preferred) const {
  int fallback = -1;
  for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
    if (!(type_bits & (1u << i))) continue;
    const VkMemoryPropertyFlags flags =
        mem_props_.memoryTypes[i].propertyFlags;
    if ((flags & required) != required) continue;
    if ((flags & preferred) == preferred) return static_cast<int>(i);
    if (fallback < 0) fallback = static_cast<int>(i);
  }
  return fallback;
}

VkResult VkContext::create_raw_buffer(VkDeviceSize size,
                                      VkBufferUsageFlags usage,
                                      VkMemoryPropertyFlags required,
                                      VkMemoryPropertyFlags preferred,
                                      VkBuffer* buffer,
                                      VkDeviceMemory* memory, void** mapped,
                                      bool* is_mapped) {
  if (mapped) *mapped = nullptr;
  if (is_mapped) *is_mapped = false;
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateBuffer(device_, &bci, nullptr, buffer);
  if (r != VK_SUCCESS) {
    set_error("vkCreateBuffer failed (VkResult " + std::to_string(r) + ")");
    return r;
  }
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(device_, *buffer, &req);
  const int type = find_memory_type(req.memoryTypeBits, required, preferred);
  if (type < 0) {
    vkDestroyBuffer(device_, *buffer, nullptr);
    *buffer = VK_NULL_HANDLE;
    set_error("no Vulkan memory type satisfies the buffer requirements");
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = static_cast<uint32_t>(type);
  r = vkAllocateMemory(device_, &mai, nullptr, memory);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(device_, *buffer, nullptr);
    *buffer = VK_NULL_HANDLE;
    set_error("vkAllocateMemory failed (VkResult " + std::to_string(r) + ")");
    return r;
  }
  r = vkBindBufferMemory(device_, *buffer, *memory, 0);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(device_, *buffer, nullptr);
    vkFreeMemory(device_, *memory, nullptr);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    set_error("vkBindBufferMemory failed (VkResult " + std::to_string(r) +
              ")");
    return r;
  }
  if (mapped && is_mapped &&
      (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
      (mem_props_.memoryTypes[type].propertyFlags &
       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
    void* p = nullptr;
    r = vkMapMemory(device_, *memory, 0, VK_WHOLE_SIZE, 0, &p);
    if (r != VK_SUCCESS) {
      set_error("vkMapMemory failed (VkResult " + std::to_string(r) + ")");
      return r;
    }
    *mapped = p;
    *is_mapped = true;
  }
  return VK_SUCCESS;
}

void VkContext::destroy_raw_buffer(VkBuffer buffer,
                                   VkDeviceMemory memory) const {
  if (buffer != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
    vkDestroyBuffer(device_, buffer, nullptr);
  }
  if (memory != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
    vkFreeMemory(device_, memory, nullptr);
  }
}

bool VkContext::allocate_buffer(size_t bytes, int* memory_type,
                                VkBuffer* out_buffer,
                                VkDeviceMemory* out_memory, void** out_mapped) {
  if (!available_ || !out_buffer || !out_memory || !out_mapped) return false;
  if (bytes == 0) bytes = 4;
  VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  if (info_.uma_active) {
    required |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  }
  bool mapped = false;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* ptr = nullptr;
  VkResult r = create_raw_buffer(
      bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      required, 0, &buf, &mem, &ptr, &mapped);
  if (r != VK_SUCCESS) return false;
  if (info_.uma_active && !mapped) {
    destroy_raw_buffer(buf, mem);
    set_error("UMA buffer allocation did not map");
    return false;
  }
  if (memory_type) *memory_type = 0;
  *out_buffer = buf;
  *out_memory = mem;
  *out_mapped = mapped ? ptr : nullptr;
  const uint64_t prev =
      used_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  const uint64_t now = prev + bytes;
  uint64_t peak = peak_bytes_.load(std::memory_order_relaxed);
  while (peak < now && !peak_bytes_.compare_exchange_weak(
                           peak, now, std::memory_order_relaxed)) {
  }
  return true;
}

bool VkContext::allocate_host_buffer(size_t bytes, VkBuffer* out_buffer,
                                     VkDeviceMemory* out_memory,
                                     void** out_mapped) {
  if (!available_ || !out_buffer || !out_memory || !out_mapped) return false;
  if (bytes == 0) bytes = 4;
  bool mapped = false;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* ptr = nullptr;
  // Required coherent host-visible storage buffer; prefer cached host memory
  // so shader reads do not repeatedly hit uncached PCIe BAR windows.
  VkResult r = create_raw_buffer(
      bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &buf, &mem, &ptr, &mapped);
  if (r != VK_SUCCESS || !mapped) {
    if (buf != VK_NULL_HANDLE || mem != VK_NULL_HANDLE)
      destroy_raw_buffer(buf, mem);
    set_error("no host-visible coherent storage-buffer memory type");
    return false;
  }
  *out_buffer = buf;
  *out_memory = mem;
  *out_mapped = ptr;
  const uint64_t prev =
      used_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  const uint64_t now = prev + bytes;
  uint64_t peak = peak_bytes_.load(std::memory_order_relaxed);
  while (peak < now && !peak_bytes_.compare_exchange_weak(
                           peak, now, std::memory_order_relaxed)) {
  }
  return true;
}

void VkContext::release_buffer(VkBuffer buffer, VkDeviceMemory memory,
                               size_t bytes, bool mapped) {
  if (buffer == VK_NULL_HANDLE && memory == VK_NULL_HANDLE) return;
  if (buffer != VK_NULL_HANDLE && !descriptor_cache_.empty()) {
    for (auto it = descriptor_cache_.begin();
         it != descriptor_cache_.end();) {
      const DescCacheKey& key = it->first;
      bool hit = false;
      for (uint32_t i = 0; i < key.n; ++i) {
        if (key.h[i] == buffer) {
          hit = true;
          break;
        }
      }
      if (hit) {
        for (auto& fe : desc_fast_) {
          if (fe.key == &it->first) fe = DescFastEnt{};
        }
        it = descriptor_cache_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (memory != VK_NULL_HANDLE &&
      (mapped || info_.uma_active) && device_ != VK_NULL_HANDLE) {
    vkUnmapMemory(device_, memory);
  }
  destroy_raw_buffer(buffer, memory);
  if (bytes > 0) {
    const uint64_t prev =
        used_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    (void)prev;
  }
}

bool VkContext::upload_buffer(VkBuffer dst, size_t dst_offset,
                              const void* src, size_t bytes) {
  if (!available_ || info_.uma_active || staging_mapped_ == nullptr ||
      staging_buffer_ == VK_NULL_HANDLE) {
    set_error("discrete staging upload called without a staging buffer");
    return false;
  }
  if (bytes == 0) return true;
  if (!src) return false;
  const auto* in = static_cast<const uint8_t*>(src);
  size_t off = 0;
  while (off < bytes) {
    const size_t chunk = std::min(bytes - off, staging_size_);
    std::memcpy(staging_mapped_, in + off, chunk);
    if (!send_immediate_copy(staging_buffer_, dst, 0, dst_offset + off,
                             chunk)) {
      return false;
    }
    off += chunk;
  }
  return true;
}

bool VkContext::download_buffer(VkBuffer src, size_t src_offset, void* dst,
                                size_t bytes) {
  if (!available_ || info_.uma_active || staging_mapped_ == nullptr ||
      staging_buffer_ == VK_NULL_HANDLE) {
    set_error("discrete staging download called without a staging buffer");
    return false;
  }
  if (bytes == 0) return true;
  if (!dst) return false;
  auto* out = static_cast<uint8_t*>(dst);
  size_t off = 0;
  while (off < bytes) {
    const size_t chunk = std::min(bytes - off, staging_size_);
    if (!send_immediate_copy(src, staging_buffer_, src_offset + off, 0,
                             chunk)) {
      return false;
    }
    std::memcpy(out + off, staging_mapped_, chunk);
    off += chunk;
  }
  return true;
}

bool VkContext::send_immediate_copy(VkBuffer src, VkBuffer dst,
                                    size_t src_offset, size_t dst_offset,
                                    size_t bytes) {
  if (!available_ || in_batch_ || command_buffer_ == VK_NULL_HANDLE) {
    set_error("immediate copy while a command batch is active");
    return false;
  }
  if (bytes == 0) return true;
  VkResult r = vkResetCommandBuffer(command_buffer_, 0);
  if (r != VK_SUCCESS) {
    set_error("vkResetCommandBuffer failed (VkResult " + std::to_string(r) +
              ")");
    return false;
  }
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  r = vkBeginCommandBuffer(command_buffer_, &bi);
  if (r != VK_SUCCESS) {
    set_error("vkBeginCommandBuffer failed (VkResult " + std::to_string(r) +
              ")");
    return false;
  }
  VkMemoryBarrier before{};
  before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  before.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                         VK_ACCESS_TRANSFER_WRITE_BIT |
                         VK_ACCESS_SHADER_WRITE_BIT;
  before.dstAccessMask =
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(command_buffer_,
                       VK_PIPELINE_STAGE_HOST_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr,
                       0, nullptr);
  VkBufferCopy region{};
  region.srcOffset = src_offset;
  region.dstOffset = dst_offset;
  region.size = bytes;
  vkCmdCopyBuffer(command_buffer_, src, dst, 1, &region);
  VkMemoryBarrier after{};
  after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  after.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                        VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &after, 0, nullptr, 0, nullptr);
  r = vkEndCommandBuffer(command_buffer_);
  if (r != VK_SUCCESS) {
    set_error("vkEndCommandBuffer failed (VkResult " + std::to_string(r) +
              ")");
    return false;
  }
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &command_buffer_;
  vkResetFences(device_, 1, &immediate_fence_);
  r = vkQueueSubmit(queue_, 1, &si, immediate_fence_);
  if (r != VK_SUCCESS) {
    set_error("vkQueueSubmit (copy) failed (VkResult " + std::to_string(r) +
              ")");
    return false;
  }
  r = vkWaitForFences(device_, 1, &immediate_fence_, VK_TRUE,
                      std::numeric_limits<uint64_t>::max());
  if (r != VK_SUCCESS) {
    set_error("vkWaitForFences (copy) failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }
  return true;
}

void VkContext::record_batch_barriers(VkCommandBuffer cmd) {
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT |
                     VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_HOST_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
}

VkDescriptorSetLayout VkContext::descriptor_set_layout(
    uint32_t binding_count) {
  if (binding_count == 0 || binding_count >= 17) return VK_NULL_HANDLE;
  if (descriptor_layouts_[binding_count] != VK_NULL_HANDLE) {
    return descriptor_layouts_[binding_count];
  }
  VkDescriptorSetLayoutBinding bindings[16]{};
  for (uint32_t i = 0; i < binding_count; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  ci.bindingCount = binding_count;
  ci.pBindings = bindings;
  VkDescriptorSetLayout layout = VK_NULL_HANDLE;
  VkResult r =
      vkCreateDescriptorSetLayout(device_, &ci, nullptr, &layout);
  if (r != VK_SUCCESS) {
    set_error("vkCreateDescriptorSetLayout failed (VkResult " +
              std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  descriptor_layouts_[binding_count] = layout;
  return layout;
}

VkPipelineLayout VkContext::pipeline_layout(uint32_t binding_count) {
  if (binding_count == 0 || binding_count >= 17) return VK_NULL_HANDLE;
  if (pipeline_layouts_[binding_count] != VK_NULL_HANDLE) {
    return pipeline_layouts_[binding_count];
  }
  VkDescriptorSetLayout set_layout = descriptor_set_layout(binding_count);
  if (set_layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  VkPushConstantRange range{};
  range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  range.offset = 0;
  range.size = 128;
  VkPipelineLayoutCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  ci.setLayoutCount = 1;
  ci.pSetLayouts = &set_layout;
  ci.pushConstantRangeCount = 1;
  ci.pPushConstantRanges = &range;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkResult r = vkCreatePipelineLayout(device_, &ci, nullptr, &layout);
  if (r != VK_SUCCESS) {
    set_error("vkCreatePipelineLayout failed (VkResult " +
              std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  pipeline_layouts_[binding_count] = layout;
  return layout;
}

bool VkContext::register_spirv_shader(std::string_view name,
                                      std::span<const uint32_t> words) {
  if (!available_) {
    set_error("cannot register SPIR-V shader: Vulkan context unavailable");
    return false;
  }
  if (name.empty()) {
    set_error("cannot register SPIR-V shader with an empty name");
    return false;
  }
  // SPIR-V magic number and minimum header (5 words).
  if (words.size() < 5 || words[0] != 0x07230203u) {
    set_error("invalid SPIR-V module for shader " + std::string(name));
    return false;
  }
  std::lock_guard<std::mutex> lock(spirv_shader_mu_);
  spirv_shaders_[std::string(name)] =
      std::vector<uint32_t>(words.begin(), words.end());
  return true;
}

VkPipeline VkContext::get_pipeline(const char* shader,
                                   uint32_t binding_count,
                                   uint32_t local_size) {
  if (!available_ || !shader) return VK_NULL_HANDLE;
  if (local_size == 0) local_size = 64;
  if (last_pipeline_ != VK_NULL_HANDLE &&
      binding_count == last_pipeline_bindings_ &&
      local_size == last_pipeline_local_ &&
      last_pipeline_shader_ == shader) {
    return last_pipeline_;
  }
  const size_t slen = std::strlen(shader);
  uint64_t phash = 1469598103934665603ull;
  for (size_t i = 0; i < slen; ++i) {
    phash ^= static_cast<unsigned char>(shader[i]);
    phash *= 1099511628211ull;
  }
  if (slen < sizeof(pipe_fast_[0].name)) {
    phash ^= (uint64_t(binding_count) << 32) ^ local_size;
    PipeFastEnt& fe = pipe_fast_[phash & (kPipeFast - 1u)];
    if (fe.pipeline != VK_NULL_HANDLE && fe.hash == phash &&
        fe.bindings == binding_count && fe.local_size == local_size &&
        std::strcmp(fe.name, shader) == 0) {
      last_pipeline_shader_.assign(shader);
      last_pipeline_bindings_ = binding_count;
      last_pipeline_local_ = local_size;
      last_pipeline_ = fe.pipeline;
      return fe.pipeline;
    }
  }
  auto found = pipelines_.find(std::string_view(shader));
  if (found != pipelines_.end()) {
    for (const PipelineRec& rec : found->second) {
      if (rec.bindings == binding_count && rec.local_size == local_size) {
        last_pipeline_shader_.assign(shader);
        last_pipeline_bindings_ = binding_count;
        last_pipeline_local_ = local_size;
        last_pipeline_ = rec.pipeline;
        if (slen < sizeof(pipe_fast_[0].name)) {
          PipeFastEnt& fe = pipe_fast_[phash & (kPipeFast - 1u)];
          fe.hash = phash;
          std::memcpy(fe.name, shader, slen + 1u);
          fe.bindings = binding_count;
          fe.local_size = local_size;
          fe.pipeline = rec.pipeline;
        }
        return rec.pipeline;
      }
    }
  }
  // Runtime-registered SPIR-V (CLO) takes precedence over the embedded GLSL
  // shader table. Its local size is baked into the module, so no
  // specialization info is attached.
  std::vector<uint32_t> registered_words;
  bool is_registered = false;
  {
    std::lock_guard<std::mutex> lock(spirv_shader_mu_);
    auto it = spirv_shaders_.find(std::string_view(shader));
    if (it != spirv_shaders_.end()) {
      registered_words = it->second;
      is_registered = true;
    }
  }
  const shaders::ShaderEntry* entry = nullptr;
  if (!is_registered) {
    for (uint32_t i = 0; i < shaders::kShaderTableSize; ++i) {
      if (std::strcmp(shaders::kShaderTable[i].name, shader) == 0) {
        entry = &shaders::kShaderTable[i];
        break;
      }
    }
    if (!entry) {
      set_error(std::string("Vulkan shader not embedded: ") + shader);
      return VK_NULL_HANDLE;
    }
  }
  VkPipelineLayout pl = pipeline_layout(binding_count);
  if (pl == VK_NULL_HANDLE) return VK_NULL_HANDLE;

  VkShaderModuleCreateInfo smci{};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  const uint32_t* code_words =
      is_registered ? registered_words.data() : entry->words;
  const size_t code_count =
      is_registered ? registered_words.size() : entry->count;
  smci.codeSize = code_count * sizeof(uint32_t);
  smci.pCode = code_words;
  VkShaderModule module = VK_NULL_HANDLE;
  VkResult r = vkCreateShaderModule(device_, &smci, nullptr, &module);
  if (r != VK_SUCCESS) {
    set_error("vkCreateShaderModule failed for " + std::string(shader) +
              " (VkResult " + std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }

  uint32_t spec_value = local_size;
  VkSpecializationMapEntry spec_entry{};
  spec_entry.constantID = 0;
  spec_entry.offset = 0;
  spec_entry.size = sizeof(uint32_t);
  VkSpecializationInfo spec_info{};
  spec_info.mapEntryCount = 1;
  spec_info.pMapEntries = &spec_entry;
  spec_info.dataSize = sizeof(uint32_t);
  spec_info.pData = &spec_value;

  VkPipelineShaderStageCreateInfo stage{};
  stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage.module = module;
  stage.pName = "main";
  stage.pSpecializationInfo = is_registered ? nullptr : &spec_info;

  VkComputePipelineCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  ci.stage = stage;
  ci.layout = pl;
  VkPipeline pipeline = VK_NULL_HANDLE;
  r = vkCreateComputePipelines(device_, pipeline_cache_, 1, &ci, nullptr,
                               &pipeline);
  vkDestroyShaderModule(device_, module, nullptr);
  if (r != VK_SUCCESS) {
    set_error("vkCreateComputePipelines failed for " + std::string(shader) +
              " (VkResult " + std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  pipelines_[std::string(shader)].push_back(
      PipelineRec{binding_count, local_size, pipeline});
  last_pipeline_shader_.assign(shader);
  last_pipeline_bindings_ = binding_count;
  last_pipeline_local_ = local_size;
  last_pipeline_ = pipeline;
  if (slen < sizeof(pipe_fast_[0].name)) {
    PipeFastEnt& fe = pipe_fast_[phash & (kPipeFast - 1u)];
    fe.hash = phash;
    std::memcpy(fe.name, shader, slen + 1u);
    fe.bindings = binding_count;
    fe.local_size = local_size;
    fe.pipeline = pipeline;
  }
  return pipeline;
}

VkDescriptorSet VkContext::allocate_descriptor_set(
    VkDescriptorSetLayout layout, uint32_t binding_count) {
  if (!available_ || layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  if (binding_count < 17u && descriptor_chunk_left_[binding_count] > 0u) {
    --descriptor_chunk_left_[binding_count];
    return descriptor_chunks_[binding_count]
                             [descriptor_chunk_next_[binding_count]++];
  }
  auto make_pool = [&]() -> bool {
    VkDescriptorPoolSize size{};
    size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size.descriptorCount = 2048u * 16u;
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = 2048;
    ci.poolSizeCount = 1;
    ci.pPoolSizes = &size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorPool(device_, &ci, nullptr, &pool);
    if (r != VK_SUCCESS) {
      set_error("vkCreateDescriptorPool failed (VkResult " +
                std::to_string(r) + ")");
      return false;
    }
    descriptor_pools_.push_back(pool);
    active_descriptor_pool_ = descriptor_pools_.size() - 1;
    return true;
  };
  if (descriptor_pools_.empty() && !make_pool()) return VK_NULL_HANDLE;
  const uint32_t chunk =
      binding_count < 17u ? kSetChunk : 1u;
  for (int attempt = 0; attempt < 2; ++attempt) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = descriptor_pools_[active_descriptor_pool_];
    ai.descriptorSetCount = chunk;
    VkDescriptorSetLayout layouts[kSetChunk];
    for (uint32_t i = 0; i < chunk; ++i) layouts[i] = layout;
    ai.pSetLayouts = layouts;
    VkDescriptorSet sets[kSetChunk]{};
    VkResult r = vkAllocateDescriptorSets(device_, &ai, sets);
    if (r == VK_SUCCESS) {
      if (binding_count < 17u) {
        std::memcpy(descriptor_chunks_[binding_count], sets,
                    sizeof(VkDescriptorSet) * chunk);
        descriptor_chunk_next_[binding_count] = 1u;
        descriptor_chunk_left_[binding_count] = chunk - 1u;
      }
      return sets[0];
    }
    if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL ||
        r == VK_ERROR_OUT_OF_HOST_MEMORY) {
      if (!make_pool()) return VK_NULL_HANDLE;
      continue;
    }
    set_error("vkAllocateDescriptorSets failed (VkResult " +
              std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  return VK_NULL_HANDLE;
}

void VkContext::reset_descriptor_pools() {
  for (VkDescriptorPool pool : descriptor_pools_) {
    vkResetDescriptorPool(device_, pool, 0);
  }
  active_descriptor_pool_ = 0;
  for (uint32_t i = 0; i < 17u; ++i) {
    descriptor_chunk_next_[i] = 0;
    descriptor_chunk_left_[i] = 0;
  }
}

VkDescriptorSet VkContext::allocate_cached_descriptor_set(
    VkDescriptorSetLayout layout, uint32_t binding_count) {
  if (!available_ || layout == VK_NULL_HANDLE || binding_count == 0u ||
      binding_count > 16u) {
    return VK_NULL_HANDLE;
  }
  if (cache_chunk_left_[binding_count] > 0u) {
    --cache_chunk_left_[binding_count];
    return cache_chunks_[binding_count][cache_chunk_next_[binding_count]++];
  }
  auto make_pool = [&]() -> bool {
    VkDescriptorPoolSize size{};
    size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size.descriptorCount = kSetChunk * 16u;
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = kSetChunk;
    ci.poolSizeCount = 1;
    ci.pPoolSizes = &size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorPool(device_, &ci, nullptr, &pool);
    if (r != VK_SUCCESS) {
      set_error("vkCreateDescriptorPool failed (VkResult " +
                std::to_string(r) + ")");
      return false;
    }
    cache_pools_.push_back(pool);
    return true;
  };
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (cache_pools_.empty() && !make_pool()) return VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = cache_pools_.back();
    ai.descriptorSetCount = kSetChunk;
    VkDescriptorSetLayout layouts[kSetChunk];
    for (uint32_t i = 0; i < kSetChunk; ++i) layouts[i] = layout;
    ai.pSetLayouts = layouts;
    VkDescriptorSet sets[kSetChunk]{};
    VkResult r = vkAllocateDescriptorSets(device_, &ai, sets);
    if (r == VK_SUCCESS) {
      std::memcpy(cache_chunks_[binding_count], sets,
                  sizeof(VkDescriptorSet) * kSetChunk);
      cache_chunk_next_[binding_count] = 1u;
      cache_chunk_left_[binding_count] = kSetChunk - 1u;
      return sets[0];
    }
    if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL ||
        r == VK_ERROR_OUT_OF_HOST_MEMORY) {
      if (!make_pool()) return VK_NULL_HANDLE;
      continue;
    }
    set_error("vkAllocateDescriptorSets failed (VkResult " +
              std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  return VK_NULL_HANDLE;
}

VkDescriptorSet VkContext::cached_descriptor_set(const VkBuffer* handles,
                                                 uint32_t n) {
  if (!handles || n == 0u || n > 16u) return VK_NULL_HANDLE;
  DescCacheKey key{};
  key.n = n;
  for (uint32_t i = 0; i < n; ++i) key.h[i] = handles[i];
  const uint64_t dhash = DescCacheHash{}(key);
  DescFastEnt& fe = desc_fast_[dhash & (kDescFast - 1u)];
  if (fe.set != VK_NULL_HANDLE && fe.hash == dhash && fe.key &&
      fe.key->n == n) {
    bool same = true;
    for (uint32_t i = 0; i < n; ++i) {
      if (fe.key->h[i] != handles[i]) {
        same = false;
        break;
      }
    }
    if (same) return fe.set;
  }
  auto it = descriptor_cache_.find(key);
  if (it != descriptor_cache_.end()) {
    fe.hash = dhash;
    fe.key = &it->first;
    fe.set = it->second;
    return it->second;
  }
  VkDescriptorSetLayout layout = descriptor_set_layout(n);
  if (layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  VkDescriptorSet set = allocate_cached_descriptor_set(layout, n);
  if (set == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  VkDescriptorBufferInfo infos[16]{};
  VkWriteDescriptorSet writes[16]{};
  for (uint32_t i = 0; i < n; ++i) {
    infos[i].buffer = handles[i];
    infos[i].offset = 0;
    infos[i].range = VK_WHOLE_SIZE;
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(device_, n, writes, 0, nullptr);
  auto ins = descriptor_cache_.emplace(key, set);
  fe.hash = dhash;
  fe.key = &ins.first->first;
  fe.set = set;
  return set;
}

void VkContext::profile_begin_batch() {
  profile_queries_.clear();
  profile_names_.clear();
  profile_count_ = 0;
  if (!profile_enabled_ || query_pool_ == VK_NULL_HANDLE) return;
  vkCmdResetQueryPool(command_buffer_, query_pool_, 0, kMaxProfileQueries);
}

uint32_t VkContext::profile_write_begin() {
  if (!profile_enabled_ || query_pool_ == VK_NULL_HANDLE ||
      profile_count_ + 2 > kMaxProfileQueries) {
    return std::numeric_limits<uint32_t>::max();
  }
  const uint32_t idx = profile_count_++;
  vkCmdWriteTimestamp(command_buffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      query_pool_, idx);
  return idx;
}

uint32_t VkContext::profile_write_end(uint32_t start) {
  if (start == std::numeric_limits<uint32_t>::max() ||
      !profile_enabled_ || query_pool_ == VK_NULL_HANDLE ||
      profile_count_ >= kMaxProfileQueries) {
    return std::numeric_limits<uint32_t>::max();
  }
  const uint32_t idx = profile_count_++;
  vkCmdWriteTimestamp(command_buffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                      query_pool_, idx);
  return idx;
}

void VkContext::profile_record(const char* op, uint32_t qstart, uint32_t qend) {
  if (!op || qstart == std::numeric_limits<uint32_t>::max() ||
      qend == std::numeric_limits<uint32_t>::max()) {
    return;
  }
  profile_queries_.emplace_back(qstart, qend);
  profile_names_.emplace_back(op);
}

void VkContext::profile_end_batch() {
  if (!profile_enabled_ || query_pool_ == VK_NULL_HANDLE ||
      profile_count_ == 0 || profile_queries_.empty()) {
    profile_queries_.clear();
    profile_names_.clear();
    profile_count_ = 0;
    return;
  }
  std::vector<uint64_t> stamps(profile_count_, 0);
  const VkResult r = vkGetQueryPoolResults(
      device_, query_pool_, 0, profile_count_,
      stamps.size() * sizeof(uint64_t), stamps.data(), sizeof(uint64_t),
      VK_QUERY_RESULT_64_BIT);
  if (r == VK_SUCCESS) {
    std::lock_guard<std::mutex> lk(profile_mu_);
    const double period = static_cast<double>(info_.timestamp_period_ns);
    for (size_t i = 0; i < profile_queries_.size(); ++i) {
      const uint32_t q0 = profile_queries_[i].first;
      const uint32_t q1 = profile_queries_[i].second;
      if (q0 >= stamps.size() || q1 >= stamps.size()) continue;
      const uint64_t delta = stamps[q1] >= stamps[q0] ? stamps[q1] - stamps[q0]
                                                      : 0;
      const double ns = static_cast<double>(delta) * period;
      const std::string& name = profile_names_[i];
      auto it = std::find_if(
          profile_stats_.begin(), profile_stats_.end(),
          [&](const auto& e) { return e.first == name; });
      if (it == profile_stats_.end()) {
        profile_stats_.push_back({name, ProfileAccum{1, ns}});
      } else {
        it->second.calls += 1;
        it->second.total_ns += ns;
      }
    }
  }
  profile_queries_.clear();
  profile_names_.clear();
  profile_count_ = 0;
}

void VkContext::dump_profile(const char* tag, bool reset) {
  if (!profile_enabled_) return;
  std::lock_guard<std::mutex> lk(profile_mu_);
  if (profile_stats_.empty()) {
    std::fprintf(stderr, "[vulkan-profile] %s: no samples\n", tag ? tag : "");
    return;
  }
  auto sorted = profile_stats_;
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return a.second.total_ns > b.second.total_ns;
  });
  double total = 0.0;
  for (const auto& e : sorted) total += e.second.total_ns;
  std::fprintf(stderr, "[vulkan-profile] %s total=%.1f us\n", tag ? tag : "",
               total / 1000.0);
  for (const auto& e : sorted) {
    const double us = e.second.total_ns / 1000.0;
    const double avg = e.second.calls ? us / e.second.calls : 0.0;
    std::fprintf(stderr,
                 "[vulkan-profile] %s op=%-18s calls=%llu total_us=%.1f "
                 "avg_us=%.2f\n",
                 tag ? tag : "", e.first.c_str(),
                 static_cast<unsigned long long>(e.second.calls), us, avg);
  }
  if (reset) profile_stats_.clear();
}

std::unique_ptr<VkContext::Batch> VkContext::begin_batch() {
  return std::make_unique<Batch>(this);
}

VkCommandBuffer VkContext::allocate_secondary_command_buffer() {
  if (!available_ || device_ == VK_NULL_HANDLE ||
      command_pool_ == VK_NULL_HANDLE)
    return VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = command_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkResult r = vkAllocateCommandBuffers(device_, &ai, &cmd);
  if (r != VK_SUCCESS) {
    set_error("vkAllocateCommandBuffers (secondary) failed (VkResult " +
              std::to_string(r) + ")");
    return VK_NULL_HANDLE;
  }
  return cmd;
}

void VkContext::free_secondary_command_buffer(VkCommandBuffer cmd) {
  if (!cmd || device_ == VK_NULL_HANDLE || command_pool_ == VK_NULL_HANDLE)
    return;
  vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
}

std::unique_ptr<VkContext::Batch> VkContext::begin_replay_batch(
    VkCommandBuffer cmd) {
  return std::make_unique<Batch>(this, cmd, true);
}

bool VkContext::submit_replay(VkCommandBuffer cmd) {
  if (!cmd || !available_ || in_batch_) {
    set_error("Vulkan replay submit called without a recorded command buffer");
    return false;
  }
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  vkResetFences(device_, 1, &batch_fence_);
  VkResult r = vkQueueSubmit(queue_, 1, &si, batch_fence_);
  if (r != VK_SUCCESS) {
    set_error("vkQueueSubmit (replay) failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }
  r = vkWaitForFences(device_, 1, &batch_fence_, VK_TRUE,
                      std::numeric_limits<uint64_t>::max());
  if (r != VK_SUCCESS) {
    set_error("vkWaitForFences (replay) failed (VkResult " +
              std::to_string(r) + ")");
    return false;
  }
  return true;
}

bool VkContext::write_staging(size_t offset, const void* src, size_t bytes) {
  if (staging_buffer_ == VK_NULL_HANDLE || !staging_mapped_) {
    set_error("Vulkan staging buffer is not available");
    return false;
  }
  if ((bytes > 0 && !src) || offset > staging_size_ ||
      bytes > staging_size_ - offset) {
    set_error("Vulkan staging write exceeds staging buffer");
    return false;
  }
  if (bytes > 0)
    std::memcpy(static_cast<uint8_t*>(staging_mapped_) + offset, src, bytes);
  return true;
}

VkContext::Batch::Batch(VkContext* ctx) : Batch(ctx, ctx ? ctx->command_buffer_ : VK_NULL_HANDLE, false) {}

VkContext::Batch::Batch(VkContext* ctx, VkCommandBuffer cmd, bool reusable)
    : ctx_(ctx), cmd_(cmd) {
  if (!ctx_ || !ctx_->available_ || ctx_->in_batch_ ||
      cmd_ == VK_NULL_HANDLE) {
    failed_ = true;
    return;
  }
  VkResult r = vkResetCommandBuffer(cmd_, 0);
  if (r != VK_SUCCESS) {
    ctx_->set_error("vkResetCommandBuffer failed (VkResult " +
                    std::to_string(r) + ")");
    failed_ = true;
    return;
  }
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = reusable ? 0 : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  r = vkBeginCommandBuffer(cmd_, &bi);
  if (r != VK_SUCCESS) {
    ctx_->set_error("vkBeginCommandBuffer failed (VkResult " +
                    std::to_string(r) + ")");
    failed_ = true;
    return;
  }
  active_ = true;
  staging_upload_off_ = 0;
  ctx_->set_in_batch(true);
  ctx_->record_batch_barriers(cmd_);
  profiled_ = ctx_->profile_enabled();
  if (profiled_) ctx_->profile_begin_batch();
}

VkContext::Batch::~Batch() {
  if (active_) (void)submit();
}

void VkContext::Batch::barrier() {
  if (!active_ || failed_ || cmd_ == VK_NULL_HANDLE) return;
  compute_barrier(cmd_);
  tracked_write_count_ = 0;
  tracked_read_count_ = 0;
  tracked_overflow_ = false;
}

void VkContext::Batch::dispatch(const char* shader,
                                std::initializer_list<VkDeviceBuffer*> buffers,
                                const void* push, size_t push_bytes,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t local_size, uint32_t write_mask) {
  VkDeviceBuffer* list[16];
  uint32_t n = 0;
  for (VkDeviceBuffer* b : buffers) {
    if (n < 16u) list[n] = b;
    ++n;
  }
  if (n <= 16u)
    dispatch_impl(shader, list, n, push, push_bytes, gx, gy, gz, local_size,
                  write_mask);
  else
    dispatch(shader,
             std::vector<VkDeviceBuffer*>(buffers.begin(), buffers.end()),
             push, push_bytes, gx, gy, gz, local_size);
}

void VkContext::Batch::dispatch(const char* shader,
                                const std::vector<VkDeviceBuffer*>& buffers,
                                const void* push, size_t push_bytes,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t local_size, uint32_t write_mask) {
  dispatch_impl(shader, buffers.data(),
                static_cast<uint32_t>(buffers.size()), push, push_bytes, gx, gy,
                gz, local_size, write_mask);
}

void VkContext::Batch::dispatch(const char* shader,
                                VkDeviceBuffer* const* buffers,
                                uint32_t buffer_count, const void* push,
                                size_t push_bytes, uint32_t gx, uint32_t gy,
                                uint32_t gz, uint32_t local_size,
                                uint32_t write_mask) {
  dispatch_impl(shader, buffers, buffer_count, push, push_bytes, gx, gy, gz,
                local_size, write_mask);
}

void VkContext::Batch::dispatch_impl(const char* shader,
                                     VkDeviceBuffer* const* buffers, uint32_t n,
                                     const void* push, size_t push_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t local_size, uint32_t write_mask) {
  if (!active_ || failed_) return;
  if (!shader) {
    ctx_->set_error("Vulkan dispatch called without a shader");
    failed_ = true;
    return;
  }
  if (push_bytes > 128 || (push_bytes % 4) != 0 ||
      (push_bytes > 0 && !push)) {
    ctx_->set_error("Vulkan push constants exceed 128 bytes or are unaligned");
    failed_ = true;
    return;
  }
  if (n == 0 || n >= 17) {
    ctx_->set_error("Vulkan dispatch requires 1..16 storage buffers");
    failed_ = true;
    return;
  }
  for (uint32_t i = 0; i < n; ++i) {
    VkDeviceBuffer* b = buffers[i];
    if (!b || !b->valid()) {
      ctx_->set_error("Vulkan dispatch received an invalid buffer");
      failed_ = true;
      return;
    }
  }
  // Conservative mode (write_mask == 0) keeps the explicit barrier before
  // every dispatch. The masked mode tracks buffers written since the last
  // barrier and only inserts a barrier on a real RAW/WAW/WAR hazard.
  bool need_barrier = (write_mask == 0u) || tracked_overflow_;
  if (!need_barrier) {
    for (uint32_t i = 0; i < n && !need_barrier; ++i) {
      VkBuffer h = buffers[i]->handle();
      for (uint32_t j = 0; j < tracked_write_count_; ++j) {
        if (tracked_writes_[j] == h) {
          need_barrier = true;
          break;
        }
      }
      if (need_barrier) break;
      if ((write_mask & (1u << i)) != 0u) {
        for (uint32_t j = 0; j < tracked_read_count_; ++j) {
          if (tracked_reads_[j] == h) {
            need_barrier = true;
            break;
          }
        }
      }
    }
  }
  if (need_barrier) {
    compute_barrier(cmd_);
    tracked_write_count_ = 0;
    tracked_read_count_ = 0;
    tracked_overflow_ = false;
  }
  if (write_mask != 0u) {
    for (uint32_t i = 0; i < n; ++i) {
      VkBuffer h = buffers[i]->handle();
      bool seen = false;
      for (uint32_t j = 0; j < tracked_read_count_; ++j) {
        if (tracked_reads_[j] == h) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        if (tracked_read_count_ < kTracked)
          tracked_reads_[tracked_read_count_++] = h;
        else
          tracked_overflow_ = true;
      }
      if ((write_mask & (1u << i)) != 0u) {
        bool wseen = false;
        for (uint32_t j = 0; j < tracked_write_count_; ++j) {
          if (tracked_writes_[j] == h) {
            wseen = true;
            break;
          }
        }
        if (!wseen) {
          if (tracked_write_count_ < kTracked)
            tracked_writes_[tracked_write_count_++] = h;
          else
            tracked_overflow_ = true;
        }
      }
    }
  }
  if (local_size == 0) local_size = 64;
  VkPipeline pipeline = ctx_->get_pipeline(shader, n, local_size);
  if (pipeline == VK_NULL_HANDLE) {
    failed_ = true;
    return;
  }
  VkBuffer handles[16]{};
  for (uint32_t i = 0; i < n; ++i) handles[i] = buffers[i]->handle();
  VkDescriptorSet set = ctx_->cached_descriptor_set(handles, n);
  if (set == VK_NULL_HANDLE) {
    failed_ = true;
    return;
  }
  const uint32_t q0 = ctx_->profile_write_begin();
  const VkPipelineLayout pl = ctx_->pipeline_layout(n);
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                          &set, 0, nullptr);
  if (push_bytes > 0) {
    vkCmdPushConstants(cmd_, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       static_cast<uint32_t>(push_bytes), push);
  }
  vkCmdDispatch(cmd_, gx, gy, gz);
  const uint32_t q1 = ctx_->profile_write_end(q0);
  if (q0 != std::numeric_limits<uint32_t>::max() &&
      q1 != std::numeric_limits<uint32_t>::max()) {
    ctx_->profile_record(shader, q0, q1);
  }
}

bool VkContext::Batch::upload_bytes(VkBuffer dst, size_t dst_offset,
                                    const void* src, size_t bytes) {
  if (!active_ || failed_) return false;
  if (!dst || (bytes > 0 && !src)) {
    ctx_->set_error("invalid Vulkan batch upload arguments");
    failed_ = true;
    return false;
  }
  if (bytes == 0) return true;
  if (ctx_->staging_buffer_ == VK_NULL_HANDLE ||
      ctx_->staging_mapped_ == nullptr) {
    ctx_->set_error("Vulkan batch upload requires a staging buffer");
    failed_ = true;
    return false;
  }
  staging_upload_off_ = (staging_upload_off_ + 15u) & ~size_t(15u);
  if (staging_upload_off_ > ctx_->staging_size_ ||
      bytes > ctx_->staging_size_ - staging_upload_off_) {
    ctx_->set_error("Vulkan batch upload exceeds staging buffer");
    failed_ = true;
    return false;
  }
  size_t off = staging_upload_off_;
  staging_upload_off_ += bytes;
  std::memcpy(static_cast<uint8_t*>(ctx_->staging_mapped_) + off, src, bytes);
  VkMemoryBarrier host{};
  host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  host.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
  host.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &host, 0, nullptr,
                       0, nullptr);
  VkBufferCopy region{};
  region.srcOffset = off;
  region.dstOffset = dst_offset;
  region.size = bytes;
  vkCmdCopyBuffer(cmd_, ctx_->staging_buffer_, dst, 1, &region);
  VkMemoryBarrier after{};
  after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                        VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_TRANSFER_READ_BIT |
                        VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &after, 0, nullptr, 0, nullptr);
  tracked_write_count_ = 0;
  tracked_read_count_ = 0;
  tracked_overflow_ = false;
  return true;
}

void VkContext::Batch::copy_to_staging(VkBuffer src, size_t bytes) {
  if (!active_ || failed_) return;
  if (!src || bytes == 0 || bytes > ctx_->staging_size_ ||
      ctx_->staging_buffer_ == VK_NULL_HANDLE || !ctx_->staging_mapped_) {
    ctx_->set_error("Vulkan staging copy request exceeds staging buffer");
    failed_ = true;
    return;
  }
  VkMemoryBarrier before{};
  before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_WRITE_BIT |
                         VK_ACCESS_HOST_WRITE_BIT;
  before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_HOST_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0,
                       nullptr, 0, nullptr);
  VkBufferCopy region{};
  region.srcOffset = 0;
  region.dstOffset = 0;
  region.size = bytes;
  vkCmdCopyBuffer(cmd_, src, ctx_->staging_buffer_, 1, &region);
  tracked_write_count_ = 0;
  tracked_read_count_ = 0;
  tracked_overflow_ = false;
  VkMemoryBarrier after{};
  after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &after, 0, nullptr,
                       0, nullptr);
}

bool VkContext::Batch::submit() {
  if (!active_) return false;
  VkResult r = VK_SUCCESS;
  if (!failed_) {
    if (ctx_->info_.uma_active) {
      VkMemoryBarrier host_vis{};
      host_vis.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      host_vis.srcAccessMask =
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      host_vis.dstAccessMask =
          VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
      vkCmdPipelineBarrier(
          cmd_,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_vis, 0, nullptr, 0, nullptr);
    }
    r = vkEndCommandBuffer(cmd_);
    if (r != VK_SUCCESS) {
      ctx_->set_error("vkEndCommandBuffer failed (VkResult " +
                      std::to_string(r) + ")");
      failed_ = true;
    }
  } else {
    (void)vkEndCommandBuffer(cmd_);
  }
  if (!failed_) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    vkResetFences(ctx_->device_, 1, &ctx_->batch_fence_);
    r = vkQueueSubmit(ctx_->queue_, 1, &si, ctx_->batch_fence_);
    if (r != VK_SUCCESS) {
      ctx_->set_error("vkQueueSubmit failed (VkResult " + std::to_string(r) +
                      ")");
      failed_ = true;
    } else {
      r = vkWaitForFences(ctx_->device_, 1, &ctx_->batch_fence_, VK_TRUE,
                          std::numeric_limits<uint64_t>::max());
      if (r != VK_SUCCESS) {
        ctx_->set_error("vkWaitForFences failed (VkResult " +
                        std::to_string(r) + ")");
        failed_ = true;
      }
    }
  }
  if (profiled_) ctx_->profile_end_batch();
  ctx_->set_in_batch(false);
  active_ = false;
  return !failed_;
}

}  // namespace sonicboom::vulkan

namespace sonicboom::vulkan {

bool vulkan_available() noexcept {
  try {
    return VkContext::get().ok();
  } catch (...) {
    return false;
  }
}

}  // namespace sonicboom::vulkan
