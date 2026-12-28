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

#include <sonicboom/planner/resource.h>

#ifndef SONICBOOM_EMBEDDED_RUNTIME
#include <sonicboom/compiler/BoomPasses.h>
#endif
#include <sonicboom/quant/quantized_matmul.h>

#include "async_prefetch.h"
#include "fingerprint.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_set>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace sonicboom::planner {

const char* device_kind_name(DeviceKind k) noexcept {
  switch (k) {
    case DeviceKind::CPU: return "cpu";
    case DeviceKind::GPU: return "gpu";
    case DeviceKind::Accelerator: return "accelerator";
  }
  return "?";
}

const char* memory_kind_name(MemoryKind k) noexcept {
  switch (k) {
    case MemoryKind::Host: return "host";
    case MemoryKind::DeviceLocal: return "device_local";
    case MemoryKind::PinnedHost: return "pinned_host";
    case MemoryKind::PersistentStorage: return "persistent_storage";
  }
  return "?";
}

bool is_index_dtype(sx::DType dtype) noexcept {
  return dtype == sx::DType::Int32 || dtype == sx::DType::Int64;
}

bool DeviceCapability::supports(OpKind op, sx::DType dtype) const noexcept {
  if (!can_execute)
    return false;
  bool op_ok = false;
  for (OpKind o : supported_ops)
    if (o == op) {
      op_ok = true;
      break;
    }
  if (!op_ok)
    return false;
  for (sx::DType d : supported_dtypes)
    if (d == dtype)
      return true;
  return false;
}

std::optional<uint64_t> MemorySpace::effective_budget_bytes() const noexcept {
  if (capacity_bytes == 0)
    return std::nullopt;  // unknown capacity, documented
  if (reserved_bytes > capacity_bytes)
    return std::nullopt;  // invalid (validated elsewhere); never wrap
  return capacity_bytes - reserved_bytes;
}

const Device* ResourceSnapshot::find_device(DeviceId id) const noexcept {
  for (const auto& d : devices)
    if (d.id == id)
      return &d;
  return nullptr;
}

const MemorySpace* ResourceSnapshot::find_memory_space(MemorySpaceId id) const noexcept {
  for (const auto& m : memory_spaces)
    if (m.id == id)
      return &m;
  return nullptr;
}

namespace {

// `used` null keeps every device capability entry; otherwise only the op kinds
// in the set are hashed, and the count is of the kept entries so a plan that
// uses an op no device advertises still differs from one that does not.
uint64_t fingerprint(const ResourceSnapshot& s,
                     const std::span<const OpKind>* used) noexcept {
  std::array<bool, 256> keep{};
  if (used != nullptr)
    for (OpKind o : *used) keep[static_cast<uint8_t>(o)] = true;

  detail::Fnv1a h;
  h.u32(s.version);
  h.u32(static_cast<uint32_t>(s.devices.size()));
  for (const auto& d : s.devices) {
    h.u32(d.id.value);
    h.u8(static_cast<uint8_t>(d.kind));
    h.str(d.name);
    h.u8(d.capability.can_execute ? 1 : 0);
    h.u8(d.capability.supports_async ? 1 : 0);
    h.u8(d.capability.supports_concurrent_copy ? 1 : 0);
    if (used == nullptr) {
      h.u32(static_cast<uint32_t>(d.capability.supported_ops.size()));
      for (OpKind o : d.capability.supported_ops)
        h.u8(static_cast<uint8_t>(o));
    } else {
      uint32_t kept = 0;
      for (OpKind o : d.capability.supported_ops)
        if (keep[static_cast<uint8_t>(o)]) ++kept;
      h.u32(kept);
      for (OpKind o : d.capability.supported_ops)
        if (keep[static_cast<uint8_t>(o)]) h.u8(static_cast<uint8_t>(o));
    }
    h.u32(static_cast<uint32_t>(d.capability.supported_dtypes.size()));
    for (sx::DType t : d.capability.supported_dtypes)
      h.u8(static_cast<uint8_t>(t));
  }
  h.u32(static_cast<uint32_t>(s.memory_spaces.size()));
  for (const auto& m : s.memory_spaces) {
    h.u32(m.id.value);
    h.u32(m.owner.value);
    h.u8(static_cast<uint8_t>(m.kind));
    h.u64(m.capacity_bytes);
    h.u64(m.reserved_bytes);
    h.u64(m.alignment_bytes);
  }
  return h.get();
}

}  // namespace

uint64_t resource_fingerprint(const ResourceSnapshot& s) noexcept {
  return fingerprint(s, nullptr);
}

uint64_t resource_fingerprint(const ResourceSnapshot& s,
                              std::span<const OpKind> used) noexcept {
  return fingerprint(s, &used);
}

std::expected<void, PlannerError> validate_snapshot(const ResourceSnapshot& s) {
  if (s.devices.empty())
    return std::unexpected(PlannerError(
        PlannerErrorCode::InvalidConfiguration, "resource snapshot has no devices",
        Phase::Resource));

  std::unordered_set<uint32_t> device_ids;
  bool has_exec = false;
  for (const auto& d : s.devices) {
    if (!device_ids.insert(d.id.value).second)
      return std::unexpected(PlannerError(
          PlannerErrorCode::InvalidConfiguration,
          "duplicate device id " + std::to_string(d.id.value), Phase::Resource));
    if (d.capability.can_execute)
      has_exec = true;
  }
  if (!has_exec)
    return std::unexpected(PlannerError(
        PlannerErrorCode::UnsupportedCapability,
        "resource snapshot has no device capable of execution", Phase::Resource));

  std::unordered_set<uint32_t> space_ids;
  for (const auto& m : s.memory_spaces) {
    if (!space_ids.insert(m.id.value).second)
      return std::unexpected(PlannerError(
          PlannerErrorCode::InvalidConfiguration,
          "duplicate memory space id " + std::to_string(m.id.value),
          Phase::Resource));
    if (!s.find_device(m.owner))
      return std::unexpected(PlannerError(
          PlannerErrorCode::InvalidConfiguration,
          "memory space " + std::to_string(m.id.value) + " references unknown device " +
              std::to_string(m.owner.value),
          Phase::Resource));
    if (m.alignment_bytes == 0)
      return std::unexpected(PlannerError(
          PlannerErrorCode::InvalidConfiguration,
          "memory space " + std::to_string(m.id.value) + " has zero alignment",
          Phase::Resource));
    if (m.capacity_bytes != 0 && m.reserved_bytes > m.capacity_bytes)
      return std::unexpected(PlannerError(
          PlannerErrorCode::InvalidConfiguration,
          "memory space " + std::to_string(m.id.value) + " reserves " +
              std::to_string(m.reserved_bytes) + " bytes over capacity " +
              std::to_string(m.capacity_bytes),
          Phase::Resource));
  }
  return {};
}

// --- CPU provider -----------------------------------------------------------

namespace {

// Conservative default host budget when the OS cannot report physical memory.
constexpr uint64_t kFallbackHostBudgetBytes = 1ULL << 30;  // 1 GiB

uint64_t auto_host_budget_bytes() {
#if defined(__unix__) || defined(__APPLE__)
  long pages = sysconf(_SC_PHYS_PAGES);
  long page_size = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_size > 0) {
    uint64_t phys = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    // 80% of physical RAM: conservative (never "all RAM"), leaves headroom for
    // the OS, the JIT, and other processes.
    return phys / 5 * 4;
  }
#endif
  return kFallbackHostBudgetBytes;
}

} // namespace

std::expected<ResourceSnapshot, PlannerError> CpuResourceProvider::snapshot(
    const CpuProviderConfig& cfg) {
  uint64_t budget = cfg.host_memory_budget_bytes;
  if (budget == 0)
    budget = auto_host_budget_bytes();
  if (cfg.reserved_bytes > budget)
    return std::unexpected(PlannerError(
        PlannerErrorCode::InvalidConfiguration,
        "reserved " + std::to_string(cfg.reserved_bytes) + " bytes exceeds host budget " +
            std::to_string(budget),
        Phase::Resource));
  if (cfg.alignment_bytes == 0)
    return std::unexpected(PlannerError(
        PlannerErrorCode::InvalidConfiguration, "alignment must be non-zero",
        Phase::Resource));

  ResourceSnapshot s;
  s.version = 1;

  Device cpu;
  cpu.id = DeviceId{0};
  cpu.kind = DeviceKind::CPU;
  cpu.name = "cpu";
  cpu.capability.can_execute = true;
  cpu.capability.supports_async = false;           // honest: no async impl
  cpu.capability.supports_concurrent_copy = false; // honest: no concurrent copy
  cpu.capability.supported_ops = {
      OpKind::Conv,   OpKind::Relu,    OpKind::Add,       OpKind::MaxPool,
      OpKind::ReduceMean, OpKind::Reshape, OpKind::Gemm,  OpKind::Softmax,
      // Phase 6 transformer operators: executed on the CPU by the SonicBackend
      // (nn::*/quant::* kernels), not by the MLIR lowering. Declared here so the
      // static planner's capability check accepts a Gemma 4 decode graph.
      OpKind::QuantizedMatmul, OpKind::RmsNorm,      OpKind::RmsNormHeads,
      OpKind::GeluFp16,        OpKind::Silu,         OpKind::Rope,
      OpKind::Attention,
      OpKind::GqaBroadcast, OpKind::Embedding,
      OpKind::MatvecF32,
      OpKind::MatvecBf16,      OpKind::AddBias,      OpKind::Mul,
      OpKind::Scale,
      OpKind::CastFp16,        OpKind::Softcap,      OpKind::Argmax,
      OpKind::Slice,
      // Phase 7 chunked prefill operators: FlashAttention (chunked SDPA) and
      // KvAppend (deferred cache append) have no per-token decode twin; declared
      // here so the planner's capability check accepts the prefill graph. The
      // rest of the prefill graph reuses the per-token OpKinds above, carrying a
      // `batch` attribute the SonicBackend loops over the batch dim (the
      // elementwise ops Scale/Add/Mul/GeluFp16/CastFp16 are reused unchanged on
      // the flat batched buffers).
      OpKind::FlashAttention, OpKind::KvAppend,
      // A gated attention output multiplies the attention result by the
      // sigmoid of the Q projection's gate half.
      OpKind::Sigmoid,
      // The mixture-of-experts route and expert nodes run the SonicBoom-owned
      // quantized matmuls on the CPU; the shared expert's row gate is a plain
      // elementwise scale.
      OpKind::MoeRoute,        OpKind::MoeExperts, OpKind::ScaleBy,
      // CLO's expert fetch: no kernel; the backend makes the routed experts
      // resident and returns the ordering token the experts node consumes.
      OpKind::ExpertFetch,
      // The gated DeltaNet scan of a recurrent block runs the SonicBoom-owned
      // CPU kernel against the sequence's state.
      OpKind::GdnScan,
      // Qwen4 hyper-connections, per-layer token embedding and indexer
      // attention run the SonicBoom-owned CPU kernels.
      OpKind::HcInit, OpKind::HcMix, OpKind::HcCombine, OpKind::PleLayer,
      OpKind::QsaAttention, OpKind::MtpPrelude, OpKind::MtpCapture,
      // Style steering's residual add (nn::add_bias broadcasting the session's
      // vector). Only a graph built for a steering session carries the node.
      OpKind::Steer,
  };
  // VS1 prefetch markers are registered only under the switch that can place
  // them. They carry no outputs and no kernels; the backend executes them as
  // prefetch-stream bookkeeping, so the planner's capability check places them
  // on the same device as the layer nodes. With the switch off the pass inserts
  // none, and leaving them out keeps the snapshot's supported-ops list — and
  // therefore the resource fingerprint and every plan id derived from it —
  // identical to the pre-VS1 one.
  if (AsyncPrefetchRuntime::instance().enabled()) {
    cpu.capability.supported_ops.push_back(OpKind::AsyncWeightPrefetch);
    cpu.capability.supported_ops.push_back(OpKind::SyncPrefetch);
  }
  // v0 execution dtype: float32 compute (input/output). Integer parameters
  // (reshape/reduce axes) are baked constants, and scalar graph inputs (e.g. the
  // Int64 token id / position of the transformer decode graph) are
  // externally-provided indices — neither constrains the device's compute
  // dtypes, so only Float32 is declared.
  cpu.capability.supported_dtypes = {sx::DType::Float32};
  s.devices.push_back(std::move(cpu));

  MemorySpace host;
  host.id = MemorySpaceId{0};
  host.owner = DeviceId{0};
  host.kind = MemoryKind::Host;
  host.capacity_bytes = budget;
  host.reserved_bytes = cfg.reserved_bytes;
  host.alignment_bytes = cfg.alignment_bytes;
  s.memory_spaces.push_back(host);

  // M3: enumerate a CUDA device + device-local memory space when one is present
  // and the caller has not requested a host-only snapshot (a CPU-only spine sets
  // cfg.enumerate_cuda = false). The GPU device declares exactly the transformer
  // ops the SonicCudaBackend can execute (including Softcap via softcap_dev,
  // which sampled decode (r7) needs on the device so its logits never reach the
  // host; the greedy decode path never emits Softcap). Embedding and Argmax have
  // *_dev kernels (Phase 3.2), so they run on the GPU and drop the per-token
  // embedding H2D uploads and the 1 MiB logits D2H.
  if (cfg.enumerate_cuda && quant::cuda_available()) {
    Device gpu;
    gpu.id = DeviceId{1};
    gpu.kind = DeviceKind::GPU;
    gpu.name = "cuda";
    gpu.capability.can_execute = true;
    gpu.capability.supports_async = false;           // default-stream serial
    gpu.capability.supports_concurrent_copy = false; // synchronous cudaMemcpy
    gpu.capability.supported_ops = {
        OpKind::Scale,          OpKind::RmsNorm,    OpKind::RmsNormHeads,
        OpKind::Rope,           OpKind::CastFp16,   OpKind::Attention,
        OpKind::GqaBroadcast, OpKind::QuantizedMatmul,
        OpKind::Quantize,       OpKind::QuantizedMatmulQ8,
        OpKind::RmsNormQuantize,
        OpKind::GeluMulQuantize,
        OpKind::SiluMulQuantize,
        OpKind::MatvecF32,
        OpKind::MatvecBf16,     OpKind::GeluFp16,   OpKind::Silu,
        OpKind::Mul,
        OpKind::Add,
        // A projection bias broadcast (add_bias_dev): a device-local elementwise
        // op like Add.Placing it on the CPU would make the projection's bias
        // upload an H2D transfer per step — which a CUDA Graph capture cannot
        // record (and never usefully, since the bias is a fixed weight).
        OpKind::AddBias,
        OpKind::Slice,          OpKind::Embedding,
        OpKind::Argmax,
        // Sampled decode (r7): the terminal candidate selection runs on the
        // device, and the logit softcap that feeds it (Gemma 4's
        // final_logit_softcapping) is softcap_dev, so a sampled decode graph
        // never moves the [vocab] vector through the host.
        OpKind::SampleSelect,
        OpKind::Softcap,
        // Phase 7 chunked prefill operators (device-resident): FlashAttention
        // (chunked SDPA) and KvAppend (deferred cache append) have no per-token
        // decode twin. The rest of the prefill graph reuses the per-token
        // OpKinds above with a `batch` attribute, dispatched to the batched
        // *_dev kernels; the elementwise ops are reused unchanged on flat batched
        // buffers.
        OpKind::FlashAttention, OpKind::KvAppend,
        // Compiler-generated glue regions (Stage 5): the PTX kernel is loaded
        // and launched by the SonicCudaBackend itself.
        OpKind::FusedRegion,
        // Gated attention's sigmoid runs on the device (sigmoid_dev), so the
        // gate never leaves it.
        OpKind::Sigmoid,
        // The mixture-of-experts route and expert nodes (decode gemv / verify
        // per-row gemv / prefill group-by-expert batched matmul), and the
        // shared expert's row gate.
        OpKind::MoeRoute,       OpKind::MoeExperts, OpKind::ScaleBy,
        // CLO's expert fetch: the pool's selection, run before the experts
        // kernel (and priced under the stats flag).
        OpKind::ExpertFetch,
        // The gated DeltaNet scan of a recurrent block runs the SonicBoom-owned
        // CUDA kernel against the sequence's device state.
        OpKind::GdnScan,
        // Qwen4 hyper-connections, per-layer token embedding and indexer
        // attention run the SonicBoom-owned CUDA kernels.
        OpKind::HcInit, OpKind::HcMix, OpKind::HcCombine, OpKind::PleLayer,
        OpKind::QsaAttention, OpKind::MtpPrelude, OpKind::MtpCapture,
        // Style steering's residual add: add_bias_dev over the backend's
        // persistent steering slot (the vector is staged there, so the add
        // never moves a host buffer per step).
        OpKind::Steer,
    };
    // MMQ1: the prefill dispatch of the same projections onto the
    // compiler-generated int8 tensor-core kernel. Registered only while that
    // dispatch is enabled (PrefillDispatchPass rewrites nothing when it is off),
    // so the default snapshot's ops list, resource fingerprint and plan ids stay
    // the pre-MMQ1 ones.
#ifndef SONICBOOM_EMBEDDED_RUNTIME
    if (compiler::mmq_tc_mode() != compiler::MmqTcMode::Off)
      gpu.capability.supported_ops.push_back(OpKind::MatmulQ8Tc);
#endif
    // VS1 prefetch markers: handled by the backend before any kernel launch
    // (prefetch-stream bookkeeping only). Same switch-gated registration as the
    // CPU device above.
    if (AsyncPrefetchRuntime::instance().enabled()) {
      gpu.capability.supported_ops.push_back(OpKind::AsyncWeightPrefetch);
      gpu.capability.supported_ops.push_back(OpKind::SyncPrefetch);
    }
    gpu.capability.supported_dtypes = {sx::DType::Float32};
    s.devices.push_back(std::move(gpu));

    MemorySpace device_local;
    device_local.id = MemorySpaceId{1};
    device_local.owner = DeviceId{1};
    device_local.kind = MemoryKind::DeviceLocal;
    device_local.capacity_bytes = 0;  // unknown; not budget-checked in v0
    device_local.reserved_bytes = 0;
    device_local.alignment_bytes = 256;
    s.memory_spaces.push_back(device_local);
  }

  s.fingerprint = resource_fingerprint(s);
  return s;
}

} // namespace sonicboom::planner
