// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Vulkan CLO glue runtime: process-lifetime registration of the MLIR SPIR-V
// glue kernels, with a disk cache under $XDG_CACHE_HOME/sonicboom/kernels (or
// ~/.cache/sonicboom/kernels).

#include "vk_clo_glue.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

#include <sonicboom/compiler/CodegenTarget.h>

#include "vk_context.h"

namespace sonicboom::vulkan {

#ifdef SONICBOOM_EMBEDDED_RUNTIME
// No MLIR compiler in the embedded runtime: the glue kernels are not generated
// at run time. vk_clo_resolve passes shader names through unchanged, so the
// Vulkan runtime dispatches its embedded pre-compiled GLSL→SPIR-V shaders.
bool vk_clo_prewarm(VkContext&, std::string* error) {
  if (error) {
    *error =
        "MLIR CLO SPIR-V glue codegen is unavailable in this embedded runtime "
        "build (SONICBOOM_EMBEDDED_RUNTIME=ON); use the embedded shaders";
  }
  return false;
}

const char* vk_clo_resolve(VkContext&, const char* shader, uint32_t) {
  return shader;
}
#else

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;

struct KernelSpec {
  const char* shader;  // embedded shader name (also the cache base name)
  uint32_t local_size;
  compiler::CodegenRegion region;
};

constexpr KernelSpec kGlueKernels[] = {
    {"silu_mul", 64, compiler::CodegenRegion::SiluMul},
    {"gelu_mul", 64, compiler::CodegenRegion::GeluMul},
    {"add_residual", 64, compiler::CodegenRegion::AddResidual},
    {"scale_mul", 64, compiler::CodegenRegion::ScaleMul},
    {"rmsnorm_add", 256, compiler::CodegenRegion::RmsNormAdd},
    {"rmsnorm_add", 512, compiler::CodegenRegion::RmsNormAdd},
    {"rmsnorm_add", 1024, compiler::CodegenRegion::RmsNormAdd},
};

enum class CloMode { Off, Auto, On };

std::string make_key(std::string_view shader, uint32_t local_size) {
  return std::string(shader) + "|" + std::to_string(local_size);
}

CloMode parse_mode() {
  const char* v = std::getenv("SONICBOOM_VK_CLO");
  if (!v || !*v) return CloMode::Auto;
  if (std::string_view(v) == "off") return CloMode::Off;
  if (std::string_view(v) == "on") return CloMode::On;
  if (std::string_view(v) == "auto") return CloMode::Auto;
  std::fprintf(stderr,
               "[vulkan] invalid SONICBOOM_VK_CLO='%s' (expected auto/on/off); "
               "using auto\n",
               v);
  return CloMode::Auto;
}

struct Entry {
  std::string registered_name;
  bool attempted = false;
  bool active = false;
  VkContext* owner = nullptr;
};

std::mutex g_mu;
CloMode g_mode = CloMode::Auto;
bool g_mode_init = false;
std::unordered_map<std::string, Entry> g_entries;
std::unordered_set<std::string> g_announced;

std::string cache_dir() {
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  if (xdg && *xdg) return std::string(xdg) + "/sonicboom/kernels";
  const char* home = std::getenv("HOME");
  if (home && *home) return std::string(home) + "/.cache/sonicboom/kernels";
  return {};
}

std::string cache_file(const char* shader, uint32_t local_size) {
  const std::string dir = cache_dir();
  if (dir.empty()) return {};
  return dir + "/clo-" + shader + "-ls" + std::to_string(local_size) + "-" +
         compiler::CodegenTarget::spirv().version() + ".spv";
}

std::optional<std::vector<uint32_t>> load_cache(const std::string& path) {
  if (path.empty()) return std::nullopt;
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 20 || (size % 4) != 0) return std::nullopt;
  in.seekg(0, std::ios::beg);
  std::vector<uint32_t> words(static_cast<size_t>(size) / 4u);
  in.read(reinterpret_cast<char*>(words.data()), size);
  if (!in || words.empty() || words[0] != kSpirvMagic) return std::nullopt;
  return words;
}

void store_cache(const std::string& path, const std::vector<uint32_t>& words) {
  if (path.empty() || words.empty()) return;
  const std::filesystem::path p(path);
  std::error_code ec;
  std::filesystem::create_directories(p.parent_path(), ec);
  if (ec) return;
  static std::atomic<uint64_t> seq{0};
  const std::string tmp =
      path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." +
      std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    out.flush();
    if (!out) {
      out.close();
      std::filesystem::remove(tmp, ec);
      return;
    }
  }
  std::filesystem::rename(tmp, p, ec);
  if (ec) std::filesystem::remove(tmp, ec);
}

std::optional<std::vector<uint32_t>> compile_kernel(const KernelSpec& spec) {
  const std::string path = cache_file(spec.shader, spec.local_size);
  if (auto cached = load_cache(path)) return cached;
  // Compile through the unified CodegenTarget so the Vulkan glue kernels use
  // the same region vocabulary and generation path as the planner.
  compiler::CodegenRequest req;
  req.region = spec.region;
  req.local_size_x = spec.local_size;
  auto res = compiler::CodegenTarget::spirv().generate(req);
  if (!res || !res->spirv || res->spirv->size() < 5 ||
      (*res->spirv)[0] != kSpirvMagic)
    return std::nullopt;
  store_cache(path, *res->spirv);
  return res->spirv;
}

}  // namespace

bool vk_clo_prewarm(VkContext& ctx, std::string* error) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (!g_mode_init) {
    g_mode = parse_mode();
    g_mode_init = true;
  }
  if (g_mode == CloMode::Off) return true;
  if (!ctx.ok()) {
    if (g_mode == CloMode::On) {
      if (error) *error = "CLO SPIR-V requested but Vulkan context is unavailable";
      return false;
    }
    return true;
  }

  bool all_ok = true;
  for (const KernelSpec& spec : kGlueKernels) {
    const std::string key = make_key(spec.shader, spec.local_size);
    Entry& entry = g_entries[key];
    if (entry.registered_name.empty()) {
      entry.registered_name = std::string("clo_") + spec.shader + "_ls" +
                              std::to_string(spec.local_size);
    }
    if (!entry.attempted || entry.owner != &ctx) {
      entry.attempted = true;
      entry.owner = &ctx;
      entry.active = false;
      std::string reason;
      auto words = compile_kernel(spec);
      if (!words) {
        reason = "CodegenTarget::spirv().generate failed";
      } else if (!ctx.register_spirv_shader(entry.registered_name, *words)) {
        reason = ctx.last_error();
      } else {
        entry.active = true;
      }
      if (!entry.active) {
        if (g_mode == CloMode::On) {
          all_ok = false;
          std::fprintf(stderr,
                       "[vulkan] CLO SPIR-V kernel failed: %s ls=%u (%s)\n",
                       spec.shader, spec.local_size, reason.c_str());
          if (error) {
            if (!error->empty()) *error += "; ";
            *error += std::string("CLO SPIR-V kernel ") + spec.shader +
                      " ls=" + std::to_string(spec.local_size) + " failed: " +
                      reason;
          }
        }
        continue;
      }
    }
    if (entry.active && g_mode == CloMode::On &&
        g_announced.insert(key).second) {
      std::fprintf(stderr,
                   "[vulkan] CLO SPIR-V kernel active: %s ls=%u -> %s\n",
                   spec.shader, spec.local_size, entry.registered_name.c_str());
    }
  }
  return all_ok;
}

const char* vk_clo_resolve(VkContext& ctx, const char* shader,
                           uint32_t local_size) {
  if (!shader) return shader;
  std::lock_guard<std::mutex> lock(g_mu);
  if (!g_mode_init || g_mode == CloMode::Off) return shader;
  const auto it = g_entries.find(make_key(shader, local_size));
  if (it == g_entries.end()) return shader;
  const Entry& entry = it->second;
  if (entry.active && entry.owner == &ctx && !entry.registered_name.empty())
    return entry.registered_name.c_str();
  return shader;
}
#endif  // SONICBOOM_EMBEDDED_RUNTIME

}  // namespace sonicboom::vulkan
