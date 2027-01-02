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

#include <sonicboom/planner/sonic_cuda_backend.h>

#include <sonicboom/compiler/GlueCodegen.h>
#include <sonicboom/model/exec.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/nn/activation.h>
#include <sonicboom/nn/elementwise.h>
#include <sonicboom/nn/matmul.h>
#include <sonicboom/nn/moe.h>
#include <sonicboom/nn/norm.h>
#include <sonicboom/nn/rope.h>
#include <sonicboom/nn/cuda_elementwise.h>
#include <sonicboom/nn/cuda_kv_gc.h>
#include <sonicboom/nn/cuda_moe.h>
#include <sonicboom/nn/cuda_qwen4.h>
#include <sonicboom/numerics.h>
#include <sonicboom/planner/plan_record.h>
#include <sonicboom/quant/dequant.h>
#include <sonicboom/quant/quantized_matmul_cuda.h>
#include <sonicboom/quant/quantized_tensor.h>
#include <sonicboom/runtime_features.h>

#include "../nn/cuda_graph.h"
#include "../nn/cuda_resident.h"
#include "../nn/cuda_scratch_epoch.h"
#include "../nn/cuda_stream.h"
#include "../quant/cuda_resident.h"
#include "../spec_diag_counters.h"
#include "async_prefetch.h"
#include "decision_registry.h"
#include "node_dump.h"
#include "device_allocator.h"
#include "device_pool.h"
#include "expert_fetch.h"
#include "expert_pool.h"
#include "glue_jit.h"

#include <nvtx3/nvToolsExt.h>  // header-only NVTX (no libnvtx link)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace sonicboom::planner {

namespace {

RuntimeError fail(std::string msg) {
  return RuntimeError(RuntimeErrorCode::BackendFailure, std::move(msg),
                      Phase::Execution);
}

// NVTX markers are opt-in. They stay OFF for normal runs (ctest) and turn ON
// only when SONICBOOM_NVTX is set — the nsys measurement runs that need the
// per-step/per-layer ranges. Emitting them perturbs host-side timing, which
// would bias the tok/s measurement; it no longer affects numerics (the split-K
// gemv is a deterministic two-phase reduction, no float atomicAdd).
bool nvtx_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_NVTX");
    return e && *e && std::string_view(e) != "0";
  }();
  return on;
}

// The mixture-of-experts timing breakdown (SONICBOOM_EXPERT_STATS). Off by
// default, in which case the timer does not even read the clock.
bool expert_stats_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_EXPERT_STATS");
    return e && *e && std::string_view(e) != "0";
  }();
  return on;
}

// Accumulates one mixture-of-experts stage's wall time into the pool's
// counters at the end of its scope, so an early failure still records it.
struct ExpertStageTimer {
  enum Stage { kSelect, kExperts, kRoute };
  bool on;
  Stage stage;
  std::chrono::steady_clock::time_point t0;

  explicit ExpertStageTimer(Stage s)
      : on(expert_stats_enabled()), stage(s) {
    if (on) t0 = std::chrono::steady_clock::now();
  }
  ~ExpertStageTimer() {
    if (!on) return;
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    ExpertTiming t;
    if (stage == kSelect)
      t.select_s = s;
    else if (stage == kExperts)
      t.experts_s = s;
    else
      t.route_s = s;
    add_expert_timing(t);
  }
  ExpertStageTimer(const ExpertStageTimer&) = delete;
  ExpertStageTimer& operator=(const ExpertStageTimer&) = delete;
};

// Verify matmul launch shape (V1 ablation). Default: one row-invariant batched
// mmvq launch per projection over the step's k+1 query rows. With
// SONICBOOM_SPEC_VERIFY_BATCH=0 the step instead runs one single-column gemv
// launch per row — the pre-batching behavior. The two are bit-identical
// (cuda_resident.h: the batched kernel's per-position arithmetic is the
// single-column kernel's); only the launch shape, and how many times each
// weight block is read, differ. The switch exists to measure what the batched
// launch is worth; it is not a numerics mode.
bool spec_verify_batch_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_VERIFY_BATCH");
    return !(e && std::string_view(e) == "0");
  }();
  return on;
}

// Verify expert form (V2 ablation). Default: a verify step groups its rows by
// expert and reads each expert's weights once, in the batched-gemv arithmetic
// (see MoeRows::GroupedIdentity). With SONICBOOM_MOE_VERIFY_GROUPED=0 the step
// runs one gemv per (row, expert), the decode form. The two are bit-identical
// row for row (cuda_moe.h: the per-column arithmetic is the decode gemv's);
// only the weight traffic, and the launch count, differ. The switch exists to
// measure what grouping is worth; it is not a numerics mode.
bool moe_verify_grouped_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_MOE_VERIFY_GROUPED");
    return !(e && std::string_view(e) == "0");
  }();
  return on;
}

// Prefill grouped resident form (R64): a prefill node on a fully resident
// expert pool groups its entries on the device and runs one projection launch
// per role over the work table, with each weight row reused across up to 16
// entries. SONICBOOM_MOE_RESIDENT_GROUPED=0 falls back to the host-routed
// streaming grouped form for measurement.
bool moe_resident_grouped_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SONICBOOM_MOE_RESIDENT_GROUPED");
    return !(e && std::string_view(e) == "0");
  }();
  return on;
}

// SONICBOOM_DECODE_FAMILY_TRACE: one line per distinct host call the deployed
// decode/verify plan makes, so the calls the graph runs can be compared with
// the warm-up's timed candidates. Deduplicated by (host, type, rows, cols, n,
// members), so a 42-layer model prints each projection class once.
void trace_family_call(const char* host, const quant::QuantizedTensor& w, int n,
                       int members = 1) {
  static const bool on = std::getenv("SONICBOOM_DECODE_FAMILY_TRACE") != nullptr;
  if (!on || !w.valid() || w.dims().size() != 2) return;
  const auto* info = quant::quant_type_info(w.type());
  const char* type = info ? info->name : "unknown";
  const std::string key = std::string(host) + "|" + type + "|" +
                          std::to_string(w.dims()[1]) + "x" +
                          std::to_string(w.dims()[0]) + "|" + std::to_string(n) +
                          "|" + std::to_string(members);
  static std::mutex mu;
  static std::map<std::string, bool> seen;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (!seen.emplace(key, true).second) return;
  }
  std::fprintf(stderr,
               "decode-family-plan host=%s type=%s rows=%llu cols=%llu n=%d "
               "members=%d\n",
               host, type, (unsigned long long)w.dims()[1],
               (unsigned long long)w.dims()[0], n, members);
}

bool attr_i(const GraphNodeDesc& n, std::string_view name, int64_t& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::Int) {
      out = std::get<int64_t>(a.value);
      return true;
    }
  return false;
}

bool attr_f(const GraphNodeDesc& n, std::string_view name, double& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::Float) {
      out = std::get<double>(a.value);
      return true;
    }
  return false;
}

// The string a node's attribute record carries for `name` (e.g. the region name
// of a `fused_region` node), or false.
bool attr_s(const GraphNodeDesc& n, std::string_view name, std::string_view& out) {
  for (const auto& a : n.attributes)
    if (a.name == name && a.kind() == sx::AttrValueKind::String) {
      out = std::get<std::string>(a.value);
      return true;
    }
  return false;
}

const float* dev(const TensorValue& v) {
  return reinterpret_cast<const float*>(v.device.handle);
}

float* dev_mut(uint64_t handle) {
  return reinterpret_cast<float*>(handle);
}

// The device allocator backing this backend's persistent buffers. Stateless: it
// delegates to the process-wide device pool, so a single shared instance serves
// all backends (mirrors the pool's global free-list).
hal::DeviceAllocator g_alloc;

} // namespace

// Generational KV GC runtime state (gkvgc). Shared by every backend bound to
// the same cache set (decode runtime + prefill segment backends) through
// share_caches, so the physical kv_pos and the observation rings survive the
// prefill/decode handoff. Only created when SONICBOOM_KV_GC is enabled.
struct KvGcState {
  KvGcConfig cfg;
  KvGcStats stats;
  uint64_t kv_pos = 0;          // physical KV length of the global layers
  bool ready = false;           // per-layer observation rings + workspaces
  std::vector<hal::Buffer> obs_q;        // [layer] observation ring, global layers
  std::vector<uint32_t> obs_n_heads_q;   // [layer] query heads recorded
  hal::Buffer scratch;          // compaction gather buffer
  hal::Buffer scores;           // old-generation score vector
  hal::Buffer partial;          // scoring logits/probability workspace
  hal::Buffer keep_dev;         // keep-map (uint32[new_len])
  uint64_t scratch_bytes = 0;
  uint64_t scores_bytes = 0;
  uint64_t partial_bytes = 0;
  uint64_t keep_bytes = 0;
  ~KvGcState() {
    for (hal::Buffer& b : obs_q)
      if (b) g_alloc.deallocate(b);
    if (scratch) g_alloc.deallocate(scratch);
    if (scores) g_alloc.deallocate(scores);
    if (partial) g_alloc.deallocate(partial);
    if (keep_dev) g_alloc.deallocate(keep_dev);
  }
};

namespace {

// HAL StepProgram backed by an instantiated CUDA graph. Owns the GraphStep (and
// therefore the cudaGraphExec_t / stream) and maps replay()/sync()/valid() onto
// it. This is the only place the CUDA graph type appears behind the seam; it is
// a backend-private detail and never crosses into Layer 2 or the planner.
class CudaStepProgram final : public hal::StepProgram {
 public:
  // Register the capture for its whole lifetime: while any exists, the global
  // kernel scratch is retained rather than freed on regrowth (see
  // cuda_scratch_epoch.h).
  CudaStepProgram() { sonicboom::cuda::capture_register(); }
  ~CudaStepProgram() override {
    sonicboom::cuda::capture_unregister();
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (ev_end_) cudaEventDestroy(ev_end_);
  }
  bool replay() override { return graph_.replay(); }
  bool sync() override { return graph_.sync(); }
  bool valid() const override { return graph_.valid(); }

  // Step timing: two events on the graph's own stream. They are created
  // on first use, so a program that is never timed allocates nothing.
  bool timing_begin() override {
    if (!ev_start_ || !ev_end_) {
      if (cudaEventCreate(&ev_start_) != cudaSuccess) {
        ev_start_ = nullptr;
        return false;
      }
      if (cudaEventCreate(&ev_end_) != cudaSuccess) {
        cudaEventDestroy(ev_start_);
        ev_start_ = nullptr;
        return false;
      }
    }
    return cudaEventRecord(ev_start_, graph_.stream()) == cudaSuccess;
  }
  bool timing_end() override {
    return ev_end_ && cudaEventRecord(ev_end_, graph_.stream()) == cudaSuccess;
  }
  bool timing_read(double* ms) override {
    if (!ms || !ev_start_ || !ev_end_) return false;
    if (cudaEventQuery(ev_end_) != cudaSuccess) {
      (void)cudaGetLastError();  // clear cudaErrorNotReady: not a sticky error
      return false;
    }
    float t = 0.0f;
    if (cudaEventElapsedTime(&t, ev_start_, ev_end_) != cudaSuccess) return false;
    *ms = double(t);
    return true;
  }

  // Async H2D on the graph's stream, ordered before the next replay(). Unlike
  // the device pool's synchronous cudaMemcpy (which lands on the legacy default
  // stream and therefore blocks for every other stream's in-flight work), this
  // never synchronizes the host with the device: the host enqueues staging +
  // replay back-to-back and the GPU serializes them on one stream.
  bool stage_upload(const hal::Buffer& dst, const void* host,
                    uint64_t bytes) override {
    if (dst.id == 0 || (!host && bytes != 0)) return false;
    return cudaMemcpyAsync(reinterpret_cast<void*>(dst.id), host, bytes,
                           cudaMemcpyHostToDevice, graph_.stream()) == cudaSuccess;
  }

  sonicboom::cuda::GraphStep& graph() { return graph_; }

 private:
  sonicboom::cuda::GraphStep graph_;
  cudaEvent_t ev_start_ = nullptr;
  cudaEvent_t ev_end_ = nullptr;
};

} // namespace

SonicCudaBackend::SonicCudaBackend(const KvCacheSpec& spec, const Graph& graph,
                                   uint64_t n_ctx)
    : spec_(spec), graph_(graph), n_ctx_(n_ctx) {
  // A backend that allocates its own set is that set's owner and identity.
  // Session-bound runtimes use the bind-existing constructor instead.
  ensure_caches(n_ctx);
  if (caches_) cache_id_ = next_kv_cache_id();
  init_staging();
}

SonicCudaBackend::SonicCudaBackend(const KvCacheSpec& spec, const Graph& graph,
                                   uint64_t n_ctx,
                                   std::shared_ptr<std::vector<KvCacheDev>> caches,
                                   uint64_t cache_id)
    : spec_(spec), graph_(graph), n_ctx_(n_ctx), caches_(std::move(caches)),
      cache_id_(cache_id) {
  // The bound set must have this model's layer count: a mismatch would make
  // every attention task index past the end of the vector.
  if (caches_ && caches_->size() != spec_.n_layers) {
    caches_.reset();
    cache_id_ = 0;
  }
  if (caches_ && cache_id_ == 0) cache_id_ = next_kv_cache_id();
  init_staging();
}

void SonicCudaBackend::bind_segment_extent(uint64_t extent) {
  segment_extent_ = extent;
  if (dump_) dump_->begin_graph();
}

std::vector<uint8_t>
SonicCudaBackend::expert_cpu_mask(std::span<const int64_t> ids) const {
  std::vector<uint8_t> mask;
  if (moe_expert_cpu_ != 1 || ids.empty()) return mask;
  int64_t max_id = -1;
  for (int64_t id : ids) max_id = std::max(max_id, id);
  if (max_id < 0) return mask;
  mask.assign(size_t(max_id + 1), 0);
  // "all": every selected expert of the node computes on the host. The "auto"
  // mask comes from the pool's placement labels at the call site.
  std::fill(mask.begin(), mask.end(), 1);
  return mask;
}

void SonicCudaBackend::init_staging() {
  dump_ = NodeDump::create();
  // Round 17 D: predicted-expert prefetch. The pool's prefetch pipeline exists
  // only when the same setting is on, or "auto" passes the pool's static
  // gate (expert_pool.cpp reads it again); the backend side decides when a
  // prediction runs and what k it takes. Under "auto", prefetch_enabled()
  // turns false if the pool releases the pipeline at a request boundary.
  if (const char* env = std::getenv("SONICBOOM_MOE_PREFETCH");
      env && *env && std::strcmp(env, "0") != 0 &&
      std::strcmp(env, "off") != 0) {
    moe_prefetch_ = true;
    if (const char* k = std::getenv("SONICBOOM_MOE_PREFETCH_K"); k && *k) {
      char* end = nullptr;
      const unsigned long v = std::strtoul(k, &end, 10);
      if (end != k && *end == '\0' && v > 0 && v <= 4096)
        moe_prefetch_k_ = uint32_t(v);
    }
  }
  // Round 33 2b-2: host cache of route ids (default on; =0 for A/B).
  if (const char* env = std::getenv("SONICBOOM_MOE_ROUTE_HOST_CACHE");
      env && *env &&
      (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
       std::strcmp(env, "false") == 0))
    moe_route_host_cache_ = false;
  // Round 17 E: compute pool misses on the host instead of uploading them.
  if (const char* env = std::getenv("SONICBOOM_MOE_CPU_MISSES");
      env && *env && std::strcmp(env, "0") != 0 &&
      std::strcmp(env, "off") != 0)
    moe_cpu_misses_ = true;
  // Round 31 Part 5: SONICBOOM_EXPERT_CPU=off|all|auto. "all" computes every
  // selected expert of a decode node on the host, "auto" follows the placement
  // solver's labels, "off" (the default) keeps every expert in the pool.
  if (const char* env = std::getenv("SONICBOOM_EXPERT_CPU"); env && *env) {
    if (std::strcmp(env, "all") == 0 || std::strcmp(env, "on") == 0)
      moe_expert_cpu_ = 1;
    else if (std::strcmp(env, "auto") == 0)
      moe_expert_cpu_ = 2;
  }
  // Persistent current-token slot; sized for the verify step's widest row set
  // (k+1 <= kMaxVerifyRows) so one Argmax node's row indices land contiguously
  // for a single D2H read. Decode reads element 0 only.
  token_buf_ = g_alloc.allocate(kMaxVerifyRows * sizeof(float));
  // Persistent position slot. Sized for the verify step's widest row set: the
  // attention dispatch hands row r a pointer to element r (the decode kernels
  // read the position from the device slot), so a verify step stages one
  // absolute position per row. Decode stages and reads element 0 only.
  pos_buf_ = g_alloc.allocate(kMaxVerifyRows * sizeof(uint64_t));
  // Prefill chunk token-id slot: sized for the largest chunk (the SWA window),
  // so any segment (<= sliding_window tokens) stages into it in place.
  const uint64_t chunk = spec_.chunk;
  if (chunk > 0)
    tokens_buf_ = g_alloc.allocate(chunk * sizeof(uint64_t));
  if (pos_buf_)
    g_alloc.fill(pos_buf_, 0, kMaxVerifyRows * sizeof(uint64_t));  // defensive: pos starts at 0
  // Opt-in generational KV GC: strict mode allocates nothing and leaves
  // kv_gc_ null so every GC path is a no-op.
  const KvGcConfig gc_cfg = kv_gc_config_from_env();
  if (gc_cfg.enabled) {
    auto st = std::make_shared<KvGcState>();
    st->cfg = gc_cfg;
    kv_pos_buf_ = g_alloc.allocate(kMaxVerifyRows * sizeof(uint64_t));
    if (kv_pos_buf_) {
      g_alloc.fill(kv_pos_buf_, 0, kMaxVerifyRows * sizeof(uint64_t));
      kv_gc_ = std::move(st);
    }
  }
}

void SonicCudaBackend::prefetch_after_residual(std::string_view name,
                                               uint64_t x, uint64_t bytes) {
  if (!model_) return;
  const uint32_t d = model_->config.embedding_length;
  // A decode residual is one row of [d] floats; a prefill or verify residual is
  // [rows, d] in the same row-major layout every batched node uses. Prefill
  // knows the whole set: its routing is the union over the chunk's rows, so
  // the prediction can hand the pool every expert the next layer will select.
  const uint64_t row_bytes = uint64_t(d) * sizeof(float);
  if (row_bytes == 0 || bytes == 0 || bytes % row_bytes != 0) return;
  const uint64_t rows64 = bytes / row_bytes;
  if (rows64 > 8192) return;  // wider than any prefill chunk
  const uint32_t rows = uint32_t(rows64);
  // The emitter's block residual is "x2<N>" (the standard decoder block) or
  // "x3<N>" (a per-layer gate adds its projection after it, Gemma 4).
  if (name.size() < 3 || name[0] != 'x' || (name[1] != '2' && name[1] != '3'))
    return;
  uint32_t block = 0;
  for (char c : name.substr(2)) {
    if (c < '0' || c > '9') return;
    block = block * 10 + uint32_t(c - '0');
  }
  const auto& blocks = model_->weights.blocks;
  if (block + 1 >= blocks.size()) return;
  const model::BlockWeights& next = blocks[block + 1];
  if (next.expert_gate.empty()) return;
  const uint32_t experts = uint32_t(next.expert_gate.size());
  const uint32_t k = std::min(moe_prefetch_k_, experts);

  // The pool owns the prefetch pipeline; without it (off, or its creation
  // failed) there is nothing to feed, and the prediction readback would be
  // pure cost.
  auto pool = expert_pool_for(model_->weights);
  if (!pool || !(*pool)->prefetch_enabled()) {
    moe_prefetch_ = false;
    return;
  }

  // The scratch holds the widest prediction seen so far: a decode step's one
  // row or a prefill's whole chunk, at this layer's k. Grown once, never
  // allocated per layer.
  if (rows > pred_rows_ || k > pred_k_) {
    const uint32_t cap_rows = std::max(rows, pred_rows_);
    const uint32_t cap_k = std::max(k, pred_k_);
    hal::Buffer norm = g_alloc.allocate(uint64_t(cap_rows) * d * sizeof(float));
    hal::Buffer ids = g_alloc.allocate(uint64_t(cap_rows) * cap_k *
                                       sizeof(int64_t));
    hal::Buffer wts = g_alloc.allocate(uint64_t(cap_rows) * cap_k *
                                       sizeof(float));
    if (!norm || !ids || !wts) {
      if (norm) g_alloc.deallocate(norm);
      if (ids) g_alloc.deallocate(ids);
      if (wts) g_alloc.deallocate(wts);
      moe_prefetch_ = false;
      return;
    }
    if (pred_norm_) g_alloc.deallocate(pred_norm_);
    if (pred_ids_) g_alloc.deallocate(pred_ids_);
    if (pred_w_) g_alloc.deallocate(pred_w_);
    pred_norm_ = norm;
    pred_ids_ = ids;
    pred_w_ = wts;
    pred_rows_ = cap_rows;
    pred_k_ = cap_k;
    pred_host_.resize(uint64_t(cap_rows) * cap_k);
  }

  // Block L+1's router sees rms_norm(h_L, ffn_norm_{L+1}); then the device
  // route writes the top-k ids, which are what the pool should upload. The
  // arithmetic is the route node's own, so the prediction follows the same
  // ties and selection order. A multi-row residual runs the block norm's own
  // batched form (one row per head), so a prefill's prediction reads the same
  // layout the layer will.
  const quant::QuantizedTensor& router = next.expert_router;
  const quant::QuantizedTensor* router_q = router.valid() ? &router : nullptr;
  if (!router_q && next.expert_router_f32.empty()) return;
  const bool ok_norm =
      rows == 1
          ? nn::cuda::rms_norm_dev(next.ffn_norm, dev_mut(x),
                                   model_->config.rms_epsilon,
                                   dev_mut(pred_norm_.id), int(d))
          : nn::cuda::rms_norm_heads_dev(next.ffn_norm, dev_mut(x),
                                         model_->config.rms_epsilon,
                                         dev_mut(pred_norm_.id), int(d),
                                         int(rows));
  if (!ok_norm) return;
  if (!nn::cuda::moe_route_dev(dev_mut(pred_norm_.id), router_q,
                               next.expert_router_f32, experts, k, 1.0f,
                               reinterpret_cast<int64_t*>(pred_ids_.id),
                               reinterpret_cast<float*>(pred_w_.id), rows))
    return;
  const uint64_t n_ids = uint64_t(rows) * k;
  if (!device::download(pred_ids_.id, pred_host_.data(),
                        n_ids * sizeof(int64_t)))
    return;
  // Decode hands its one row over as is. A prefill's rows select a union:
  // order it hottest-first (count over rows, ties to the lower id) so a pool
  // that cannot hold the whole layer keeps the experts the chunk uses most.
  std::vector<int64_t> distinct;
  if (rows == 1) {
    distinct.assign(pred_host_.data(), pred_host_.data() + k);
  } else {
    std::vector<uint32_t> hits(experts, 0);
    for (uint64_t i = 0; i < n_ids; ++i) {
      const int64_t id = pred_host_[size_t(i)];
      if (id >= 0 && uint64_t(id) < experts) ++hits[size_t(id)];
    }
    std::vector<std::pair<uint32_t, int64_t>> counted;
    for (uint32_t id = 0; id < experts; ++id)
      if (hits[id] > 0) counted.emplace_back(hits[id], int64_t(id));
    std::stable_sort(counted.begin(), counted.end(),
                     [](const auto& a, const auto& b) {
                       return a.first > b.first;
                     });
    distinct.reserve(counted.size());
    for (const auto& c : counted) distinct.push_back(c.second);
  }
  if (distinct.empty()) return;
  // A prefill's union can be a whole layer. The prediction stays bounded to a
  // staging half's worth of expert bytes: the host fills the prefetch ring
  // before it can launch the next layer's nodes, so an unbounded set would
  // stall the prefill instead of overlapping it. The survivors are the hottest
  // (the ordering above); the rest stream at the layer's select().
  const uint64_t ring_budget = 32u << 20;
  const uint64_t slot_bytes =
      std::max<uint64_t>((*pool)->total_slot_bytes(), 1);
  const size_t cap = size_t(std::max<uint64_t>(
      uint64_t(k) * 2, std::max<uint64_t>(ring_budget / slot_bytes, 1)));
  if (distinct.size() > cap) distinct.resize(cap);
  if (auto r = (*pool)->prefetch(block + 1, distinct); !r) {
    std::fprintf(stderr, "expert prefetch disabled: %s\n", r.error().c_str());
    moe_prefetch_ = false;
  }
}

bool SonicCudaBackend::enable_decode_chunking(uint32_t k) {
  // Chunking is opt-in because it re-points the position/token slots the
  // kernels read: a prefill backend must keep the single-stageable slots.
  if (k <= 1) {
    // Off (also the capture-failed fallback): release the rings so the slot
    // accessors return the single pos/token slots the executor loop stages.
    if (pos_ring_) g_alloc.deallocate(pos_ring_);
    if (token_ring_) g_alloc.deallocate(token_ring_);
    if (carry_buf_) g_alloc.deallocate(carry_buf_);
    pos_ring_ = {};
    token_ring_ = {};
    carry_buf_ = {};
    chunk_ = 1;
    step_index_ = 0;
    return true;
  }
  if (chunk_ > 1) return chunk_ == k;
  hal::Buffer pos_ring = g_alloc.allocate(k * sizeof(uint64_t));
  hal::Buffer token_ring = g_alloc.allocate(k * sizeof(float));
  hal::Buffer carry = g_alloc.allocate(sizeof(float));
  if (!pos_ring || !token_ring || !carry) {
    if (pos_ring) g_alloc.deallocate(pos_ring);
    if (token_ring) g_alloc.deallocate(token_ring);
    if (carry) g_alloc.deallocate(carry);
    return false;
  }
  // Zero the rings so a warm-up step never reads an uninitialized position or
  // token id.
  g_alloc.fill(pos_ring, 0, k * sizeof(uint64_t));
  g_alloc.fill(token_ring, 0, k * sizeof(float));
  g_alloc.fill(carry, 0, sizeof(float));
  pos_ring_ = pos_ring;
  token_ring_ = token_ring;
  carry_buf_ = carry;
  chunk_ = k;
  return true;
}

SonicCudaBackend::~SonicCudaBackend() {
  // The caches_ shared_ptr holds a deleter that frees each layer's device
  // buffers; the last owner (decode or prefill backend) frees them exactly once.
  caches_.reset();
  if (token_buf_) g_alloc.deallocate(token_buf_);
  if (pos_buf_) g_alloc.deallocate(pos_buf_);
  if (kv_pos_buf_) g_alloc.deallocate(kv_pos_buf_);
  if (tokens_buf_) g_alloc.deallocate(tokens_buf_);
  if (steer_buf_) g_alloc.deallocate(steer_buf_);
  if (pos_ring_) g_alloc.deallocate(pos_ring_);
  if (token_ring_) g_alloc.deallocate(token_ring_);
  if (carry_buf_) g_alloc.deallocate(carry_buf_);
  if (argmax_mask_) g_alloc.deallocate(argmax_mask_);
  if (grammar_ids_) g_alloc.deallocate(grammar_ids_);
  if (grammar_count_) g_alloc.deallocate(grammar_count_);
  if (sample_params_) g_alloc.deallocate(sample_params_);
  if (sample_window_) g_alloc.deallocate(sample_window_);
  if (sample_cands_) g_alloc.deallocate(sample_cands_);
  if (pred_norm_) g_alloc.deallocate(pred_norm_);
  if (pred_ids_) g_alloc.deallocate(pred_ids_);
  if (pred_w_) g_alloc.deallocate(pred_w_);
  if (sample_host_) cudaFreeHost(sample_host_);
}

uint64_t SonicCudaBackend::pos_slot() const {
  if (chunk_ > 1 && pos_ring_)
    return pos_ring_.id + uint64_t(step_index_) * sizeof(uint64_t);
  return pos_buf_.id;
}

uint64_t SonicCudaBackend::kv_pos_slot() const {
  if (kv_gc_ && kv_pos_buf_) return kv_pos_buf_.id;
  return pos_slot();
}

uint64_t SonicCudaBackend::token_in_slot() const {
  if (chunk_ > 1 && token_ring_) {
    // Step 0 reads the host-staged carry token; step j reads step j-1's argmax.
    return step_index_ == 0
               ? carry_buf_.id
               : token_ring_.id + uint64_t(step_index_ - 1) * sizeof(float);
  }
  return token_buf_.id;
}

uint64_t SonicCudaBackend::token_out_slot() const {
  if (chunk_ > 1 && token_ring_)
    return token_ring_.id + uint64_t(step_index_) * sizeof(float);
  return token_buf_.id;
}

bool SonicCudaBackend::set_step_index(uint32_t index) {
  if (index >= chunk_) return false;
  step_index_ = index;
  return true;
}

bool SonicCudaBackend::stage_chunk(hal::StepProgram& prog, float carry,
                                   std::span<const uint64_t> positions) {
  if (chunk_ <= 1 || !carry_buf_ || !pos_ring_) return false;
  if (positions.size() != chunk_) return false;
  if (!prog.stage_upload(carry_buf_, &carry, sizeof(float))) return false;
  return prog.stage_upload(pos_ring_, positions.data(),
                           positions.size() * sizeof(uint64_t));
}

bool SonicCudaBackend::read_chunk_tokens(float* host, uint32_t count) const {
  if (chunk_ <= 1 || !token_ring_ || !host) return false;
  if (count > chunk_) return false;
  return g_alloc.copy_from_device(host, token_ring_,
                                  uint64_t(chunk_) * sizeof(float));
}

bool SonicCudaBackend::seed_token(uint64_t token) {
  if (!token_buf_) return false;
  const float f = float(token);
  return g_alloc.copy_to_device(token_buf_, &f, sizeof(float));
}

bool SonicCudaBackend::set_pos(uint64_t pos) {
  if (!pos_buf_) return false;
  return g_alloc.copy_to_device(pos_buf_, &pos, sizeof(uint64_t));
}

bool SonicCudaBackend::set_kv_pos(uint64_t kv_pos) {
  if (!kv_gc_) return true;  // strict mode: no physical position slot
  if (!kv_pos_buf_) return false;
  return g_alloc.copy_to_device(kv_pos_buf_, &kv_pos, sizeof(uint64_t));
}

bool SonicCudaBackend::set_prefill_tokens(std::span<const uint64_t> tokens) {
  if (!tokens_buf_ || tokens.empty()) return false;
  const uint64_t chunk = spec_.chunk;
  if (tokens.size() > chunk) return false;  // a segment never exceeds the window
  return g_alloc.copy_to_device(tokens_buf_, tokens.data(),
                                tokens.size() * sizeof(uint64_t));
}

bool SonicCudaBackend::stage_prefill_tokens(hal::StepProgram& prog,
                                            std::span<const uint64_t> tokens) {
  if (!tokens_buf_ || tokens.empty()) return false;
  const uint64_t chunk = spec_.chunk;
  if (tokens.size() > chunk) return false;  // a segment never exceeds the window
  return prog.stage_upload(tokens_buf_, tokens.data(),
                           tokens.size() * sizeof(uint64_t));
}

bool SonicCudaBackend::stage_pos(hal::StepProgram& prog, uint64_t pos) {
  if (!pos_buf_) return false;
  return prog.stage_upload(pos_buf_, &pos, sizeof(uint64_t));
}

bool SonicCudaBackend::stage_kv_pos(hal::StepProgram& prog, uint64_t kv_pos) {
  if (!kv_gc_) return true;
  if (!kv_pos_buf_) return false;
  return prog.stage_upload(kv_pos_buf_, &kv_pos, sizeof(uint64_t));
}

KvGcConfig SonicCudaBackend::kv_gc_config() const {
  if (!kv_gc_) return KvGcConfig{};
  return kv_gc_->cfg;
}

void SonicCudaBackend::apply_kv_gc_config(const KvGcConfig& cfg) {
  KvGcConfig c = cfg;
  kv_gc_sanitize(c);
  if (!c.enabled) {
    // Back to strict mode: release the physical-position slot and the runtime
    // state. ensure_kv_gc_workspaces() never ran for a fresh state, so any
    // workspaces still owned here are deallocated by the state's destructor.
    if (kv_pos_buf_) {
      g_alloc.deallocate(kv_pos_buf_);
      kv_pos_buf_ = hal::Buffer{};
    }
    kv_gc_.reset();
    return;
  }
  if (kv_gc_) {
    // Already running (env or a previous session config): the config only
    // changes tuning fields. The per-layer workspaces are sized from the
    // config's budget/obs_window, so a changed config drops them and lets
    // bind_model's ensure_kv_gc_workspaces() rebuild them at the next bind.
    if (kv_gc_->ready) {
      kv_gc_->obs_q.clear();
      kv_gc_->obs_n_heads_q.clear();
      if (kv_gc_->scratch) g_alloc.deallocate(kv_gc_->scratch);
      if (kv_gc_->scores) g_alloc.deallocate(kv_gc_->scores);
      if (kv_gc_->partial) g_alloc.deallocate(kv_gc_->partial);
      if (kv_gc_->keep_dev) g_alloc.deallocate(kv_gc_->keep_dev);
      kv_gc_->scratch = hal::Buffer{};
      kv_gc_->scores = hal::Buffer{};
      kv_gc_->partial = hal::Buffer{};
      kv_gc_->keep_dev = hal::Buffer{};
      kv_gc_->scratch_bytes = 0;
      kv_gc_->scores_bytes = 0;
      kv_gc_->partial_bytes = 0;
      kv_gc_->keep_bytes = 0;
      kv_gc_->ready = false;
    }
    kv_gc_->cfg = c;
    return;
  }
  // Strict -> enabled: mirror init_staging's allocation block.
  auto st = std::make_shared<KvGcState>();
  st->cfg = c;
  kv_pos_buf_ = g_alloc.allocate(kMaxVerifyRows * sizeof(uint64_t));
  if (kv_pos_buf_) {
    g_alloc.fill(kv_pos_buf_, 0, kMaxVerifyRows * sizeof(uint64_t));
    kv_gc_ = std::move(st);
  }
}

KvGcStats SonicCudaBackend::kv_gc_stats() const {
  if (!kv_gc_) return KvGcStats{};
  return kv_gc_->stats;
}

uint64_t SonicCudaBackend::kv_gc_kv_position() const noexcept {
  return kv_gc_ ? kv_gc_->kv_pos : 0;
}

void SonicCudaBackend::kv_gc_reset_request() noexcept {
  if (!kv_gc_) return;
  kv_gc_->kv_pos = 0;
  kv_gc_->stats = KvGcStats{};
}

void SonicCudaBackend::kv_gc_commit_rows(uint64_t rows,
                                         uint64_t logical_pos) noexcept {
  if (!kv_gc_) return;
  kv_gc_->kv_pos += rows;
  kv_gc_->stats.current_kv_len = kv_gc_->kv_pos;
  kv_gc_->stats.logical_pos = logical_pos;
}

bool SonicCudaBackend::ensure_kv_gc_workspaces() {
  if (!kv_gc_) return true;
  KvGcState& g = *kv_gc_;
  if (g.ready) return true;
  if (!model_ || !caches_) return false;
  const size_t nl = caches_->size();
  g.obs_q.assign(nl, hal::Buffer{});
  g.obs_n_heads_q.assign(nl, 0);
  uint64_t max_nq = 1;
  uint64_t max_row_bytes = 16;
  for (uint32_t l = 0; l < spec_.n_layers && l < nl; ++l) {
    if (spec_.layers[l].window != 0) continue;
    const KvCacheDev& c = (*caches_)[l];
    if (!c.k_buf) continue;
    const uint32_t ci =
        l < model_->config.block_count
            ? l
            : (model_->config.block_count > 0 ? model_->config.block_count - 1
                                              : 0);
    const model::LayerConfig& lc = model_->config.layer_config(ci);
    const uint32_t nq = lc.n_heads_q;
    const uint32_t hd = static_cast<uint32_t>(c.head_dim);
    if (nq == 0 || hd == 0) return false;
    const uint64_t row_elems = uint64_t(nq) * hd;
    const uint64_t bytes =
        uint64_t(g.cfg.obs_window) * row_elems * sizeof(float);
    g.obs_q[l] = g_alloc.allocate(bytes);
    if (!g.obs_q[l]) return false;
    g_alloc.fill(g.obs_q[l], 0, bytes);
    g.obs_n_heads_q[l] = nq;
    max_nq = std::max<uint64_t>(max_nq, nq);
    const uint64_t rb =
        uint64_t(c.n_heads_kv) * kv_row_bytes(c.dtype, c.head_dim);
    max_row_bytes = std::max<uint64_t>(max_row_bytes, rb);
  }
  const uint64_t budget = g.cfg.budget;
  g.scores_bytes = (budget + 1) * sizeof(float);
  g.keep_bytes = (budget + 1) * sizeof(uint32_t);
  g.partial_bytes = uint64_t(g.cfg.obs_window) * max_nq * 2 * budget *
                    sizeof(float);
  g.scratch_bytes = max_row_bytes * budget;
  g.scores = g_alloc.allocate(g.scores_bytes);
  g.keep_dev = g_alloc.allocate(g.keep_bytes);
  g.partial = g_alloc.allocate(g.partial_bytes);
  g.scratch = g_alloc.allocate(g.scratch_bytes);
  if (!g.scores || !g.keep_dev || !g.partial || !g.scratch) return false;
  g_alloc.synchronize();
  g.ready = true;
  return true;
}

void SonicCudaBackend::kv_gc_record_q(uint32_t cache_layer,
                                      const float* q_dev, uint64_t rows,
                                      uint32_t n_heads_q,
                                      uint32_t head_dim) noexcept {
  if (!kv_gc_ || kv_write_suppressed_ || !q_dev || rows == 0 ||
      n_heads_q == 0 || head_dim == 0)
    return;
  KvGcState& g = *kv_gc_;
  if (!g.ready || cache_layer >= g.obs_q.size() ||
      cache_layer >= g.obs_n_heads_q.size())
    return;
  if (!g.obs_q[cache_layer] || g.obs_n_heads_q[cache_layer] != n_heads_q)
    return;
  const uint64_t row_elems = uint64_t(n_heads_q) * head_dim;
  void* stream = static_cast<void*>(sonicboom::cuda::boom_current_stream());
  nn::cuda::kv_gc_record_q_rows_dev(
      reinterpret_cast<float*>(static_cast<uintptr_t>(g.obs_q[cache_layer].id)),
      q_dev, reinterpret_cast<const uint64_t*>(
                 static_cast<uintptr_t>(pos_slot())),
      static_cast<uint32_t>(rows), g.cfg.obs_window,
      static_cast<uint32_t>(row_elems), stream);
}

bool SonicCudaBackend::kv_gc_begin(uint64_t logical_pos,
                                   uint64_t incoming_rows) {
  (void)logical_pos;
  if (!kv_gc_) return true;  // strict mode: zero overhead
  KvGcState& g = *kv_gc_;
  if (!caches_ || !ensure_kv_gc_workspaces()) return false;
  // Physical cap: the shared global-layer slot count (all global layers are
  // allocated with the same budget-capped n_slots).
  uint64_t cap = g.cfg.budget;
  for (uint32_t l = 0; l < spec_.n_layers && l < caches_->size(); ++l) {
    if (spec_.layers[l].window != 0) continue;
    const KvCacheDev& c = (*caches_)[l];
    if (!c.k_buf || c.n_slots == 0) continue;
    if (c.n_slots < cap) cap = c.n_slots;
  }
  if (incoming_rows > cap) return false;
  if (g.kv_pos + incoming_rows <= cap && g.kv_pos < cap) return true;
  const uint64_t used = g.cfg.n_sink + g.cfg.n_young;
  if (g.kv_pos <= used + 1) return g.kv_pos + incoming_rows <= cap;

  cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const uint64_t old_len = g.kv_pos - used;
  if (old_len > g.cfg.budget) return false;
  std::vector<float> host_scores(old_len);
  std::vector<uint32_t> host_keep;
  uint64_t new_len = 0;
  bool any = false;
  for (uint32_t l = 0; l < spec_.n_layers && l < caches_->size(); ++l) {
    if (spec_.layers[l].window != 0) continue;  // SWA ring: untouched
    const uint32_t ci =
        l < model_->config.block_count
            ? l
            : (model_->config.block_count > 0 ? model_->config.block_count - 1
                                              : 0);
    const model::LayerConfig& lc = model_->config.layer_config(ci);
    KvCacheDev& c = (*caches_)[l];
    if (!c.k_buf || !c.v_buf) continue;
    const uint32_t nq = g.obs_n_heads_q[l];
    if (nq == 0) return false;
    const float scale = 1.0f / std::sqrt(float(c.head_dim));
    if (!nn::cuda::kv_gc_score_old_dev(
            reinterpret_cast<const float*>(
                static_cast<uintptr_t>(g.obs_q[l].id)),
            reinterpret_cast<const void*>(static_cast<uintptr_t>(c.k_buf.id)),
            c.dtype, g.kv_pos, c.n_slots, g.cfg.n_sink, g.cfg.n_young,
            g.cfg.obs_window, nq, c.n_heads_kv,
            static_cast<uint32_t>(c.head_dim), scale,
            reinterpret_cast<float*>(static_cast<uintptr_t>(g.scores.id)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(g.partial.id)),
            static_cast<void*>(stream)))
      return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    if (!g_alloc.copy_from_device(host_scores.data(), g.scores,
                                  old_len * sizeof(float)))
      return false;
    host_keep = planner::kv_gc_select_keep_indices(
        g.kv_pos, std::span<const float>(host_scores.data(), host_scores.size()),
        g.cfg);
    if (host_keep.size() < 2) return g.kv_pos + incoming_rows <= cap;
    if (!any) {
      new_len = host_keep.size();
      any = true;
    } else if (host_keep.size() != new_len) {
      return false;
    }
    if (!g_alloc.copy_to_device(g.keep_dev, host_keep.data(),
                                host_keep.size() * sizeof(uint32_t)))
      return false;
    const uint64_t row_bytes =
        uint64_t(c.n_heads_kv) * kv_row_bytes(c.dtype, c.head_dim);
    void* scratch = reinterpret_cast<void*>(
        static_cast<uintptr_t>(g.scratch.id));
    void* kg = reinterpret_cast<void*>(static_cast<uintptr_t>(g.keep_dev.id));
    if (!nn::cuda::kv_gc_compact_rows_dev(
            reinterpret_cast<void*>(static_cast<uintptr_t>(c.k_buf.id)),
            scratch, reinterpret_cast<const uint32_t*>(kg), new_len, row_bytes,
            static_cast<void*>(stream)))
      return false;
    if (!nn::cuda::kv_gc_compact_rows_dev(
            reinterpret_cast<void*>(static_cast<uintptr_t>(c.v_buf.id)),
            scratch, reinterpret_cast<const uint32_t*>(kg), new_len, row_bytes,
            static_cast<void*>(stream)))
      return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
  }
  if (!any) return g.kv_pos + incoming_rows <= cap;
  g.stats.gc_cycles += 1;
  g.stats.evicted_tokens += g.kv_pos - new_len;
  g.kv_pos = new_len;
  g.stats.current_kv_len = new_len;
  g.stats.logical_pos = logical_pos;
  if (new_len + incoming_rows > cap) return false;
  return true;
}

bool SonicCudaBackend::set_verify_pos(uint64_t start_pos, int rows) {
  if (!pos_buf_ || rows <= 0 || rows > kMaxVerifyRows) return false;
  uint64_t pos[kMaxVerifyRows];
  for (int r = 0; r < rows; ++r) pos[r] = start_pos + uint64_t(r);
  return g_alloc.copy_to_device(pos_buf_, pos, size_t(rows) * sizeof(uint64_t));
}

bool SonicCudaBackend::stage_verify_pos(hal::StepProgram& prog,
                                        uint64_t start_pos, int rows) {
  if (!pos_buf_ || rows <= 0 || rows > kMaxVerifyRows) return false;
  uint64_t pos[kMaxVerifyRows];
  for (int r = 0; r < rows; ++r) pos[r] = start_pos + uint64_t(r);
  return prog.stage_upload(pos_buf_, pos, size_t(rows) * sizeof(uint64_t));
}

bool SonicCudaBackend::set_steer(std::span<const float> v) {
  if (v.empty()) return false;
  // Grow-only: a runtime's steering vector has one fixed width, so the slot is
  // sized once by the first staging and never reallocated under a capture.
  if (!steer_buf_ || steer_n_ < v.size()) {
    if (steer_buf_) g_alloc.deallocate(steer_buf_);
    // The slot outlives captures: a captured step bakes its address and
    // replays it without re-acquiring, and a graph recorded while the block
    // sat on the free list keeps writing it. (Measured: a styled session's
    // slot came back holding another graph's values when it reused a pooled
    // block.) Take a fresh allocation, the pool's documented contract for
    // buffers that outlive captures.
    const uint64_t h = planner::device::acquire_fresh(
        uint64_t(v.size()) * sizeof(float));
    steer_buf_ = hal::Buffer{h, uint64_t(v.size()) * sizeof(float),
                             hal::DeviceId{0}, hal::MemoryKind::DeviceLocal};
    steer_n_ = steer_buf_ ? uint64_t(v.size()) : 0;
    if (!steer_buf_) return false;
  }
  const bool ok = g_alloc.copy_to_device(steer_buf_, v.data(),
                                         uint64_t(v.size()) * sizeof(float));
  return ok;
}

bool SonicCudaBackend::stage_steer(hal::StepProgram& prog,
                                   std::span<const float> v) {
  if (v.empty() || !steer_buf_ || v.size() != steer_n_) return false;
  return prog.stage_upload(steer_buf_, v.data(),
                           uint64_t(v.size()) * sizeof(float));
}

bool SonicCudaBackend::read_token(float* host) const {
  if (!token_buf_ || !host) return false;
  return g_alloc.copy_from_device(host, token_buf_, sizeof(float));
}

bool SonicCudaBackend::read_verify_tokens(float* host, int rows) const {
  if (!token_buf_ || !host || rows <= 0 || rows > kMaxVerifyRows) return false;
  return g_alloc.copy_from_device(host, token_buf_, size_t(rows) * sizeof(float));
}

bool SonicCudaBackend::synchronize() const {
  return g_alloc.synchronize();
}

bool SonicCudaBackend::argmax_mask_init(size_t bytes) {
  if (argmax_mask_) return bytes <= argmax_mask_bytes_;
  if (bytes == 0) return false;
  // The mask outlives every capture that reads it: the decode graph bakes its
  // address, and the mask is allocated after the prefill/verify graphs of the
  // process already exist. A free-list block is one such a recorded graph still
  // writes as node scratch, so a replay would overwrite the all-ones bitmap and
  // the masked argmax would drop tokens (measured: with SONICBOOM_SPEC=auto a
  // verify replay clobbered it and the token stream split from spec-off at a
  // near-tie). Take a fresh allocation — the pool's documented contract for a
  // buffer that outlives captures (see also steer_buf_ and the grammar table).
  const uint64_t h = device::acquire_fresh(bytes);
  if (!h) return false;
  argmax_mask_ = hal::Buffer{h, uint64_t(bytes), hal::DeviceId{0},
                             hal::MemoryKind::DeviceLocal};
  argmax_mask_bytes_ = bytes;
  // Start all-allowed: an unconstrained step is then bit-identical to the
  // unmasked kernel. A fresh allocation is not zeroed, and clear_argmax_mask
  // only rewrites a dirty buffer, so mark it dirty first: without this the
  // very first unconstrained decode in a process reads uninitialized mask
  // bytes and the masked argmax can return -1 (nothing allowed).
  argmax_mask_dirty_ = true;
  return clear_argmax_mask();
}

bool SonicCudaBackend::set_argmax_mask(std::span<const uint8_t> mask) {
  if (!argmax_mask_ || mask.size() != argmax_mask_bytes_) return false;
  if (!g_alloc.copy_to_device(argmax_mask_, mask.data(), mask.size())) return false;
  argmax_mask_dirty_ = true;
  return true;
}

bool SonicCudaBackend::clear_argmax_mask() {
  if (!argmax_mask_) return false;
  if (argmax_mask_dirty_ &&
      !g_alloc.fill(argmax_mask_, 0xFF, argmax_mask_bytes_))
    return false;
  argmax_mask_dirty_ = false;
  return true;
}

bool SonicCudaBackend::grammar_gather_init() {
  const uint64_t bytes = uint64_t(nn::kGrammarGatherCap) * sizeof(int32_t);
  // Both buffers outlive the captures that reference them, and a runtime built
  // earlier may have captured launches over free-list blocks: take fresh
  // allocations so a replay of another graph can never overwrite the table.
  if (!grammar_ids_) {
    const uint64_t h = device::acquire_fresh(bytes);
    if (!h) return false;
    grammar_ids_ = hal::Buffer{h, bytes, hal::DeviceId{0},
                               hal::MemoryKind::DeviceLocal};
  }
  if (!grammar_count_) {
    const uint64_t h = device::acquire_fresh(sizeof(int32_t));
    if (!h) return false;
    grammar_count_ = hal::Buffer{h, sizeof(int32_t), hal::DeviceId{0},
                                 hal::MemoryKind::DeviceLocal};
  }
  // A one-entry list (row 0) is a valid configuration: the capture's warm-up
  // step reads a live device list, and the first real step replaces both the
  // entry and the count.
  if (!g_alloc.fill(grammar_ids_, 0, bytes)) return false;
  const int32_t one = 1;
  return g_alloc.copy_to_device(grammar_count_, &one, sizeof(one));
}

bool SonicCudaBackend::set_grammar_ids(std::span<const int32_t> ids) {
  if (!grammar_ids_ || !grammar_count_) return false;
  if (ids.empty() || ids.size() > size_t(nn::kGrammarGatherCap)) return false;
  // Entries past the live count are never read (the selection stops at the
  // count), so only the listing itself is uploaded.
  if (!g_alloc.copy_to_device(grammar_ids_, ids.data(),
                              ids.size() * sizeof(int32_t)))
    return false;
  const int32_t n = int32_t(ids.size());
  if (!g_alloc.copy_to_device(grammar_count_, &n, sizeof(n))) return false;
  return true;
}

namespace {

// The device penalty window's contents: the last min(repeat_last_n, |history|)
// token ids as int32. Returns the length, or -1 when repeat_last_n exceeds the
// device limit (kSampleSelectMaxWindow) or a id does not fit.
int fill_sample_window(const nn::SamplingParams& p,
                       std::span<const int64_t> history,
                       std::span<int32_t> window) {
  if (p.repeat_last_n > uint32_t(nn::cuda::kSampleSelectMaxWindow)) return -1;
  const size_t n = std::min<size_t>(p.repeat_last_n, history.size());
  if (n > window.size()) return -1;
  const size_t start = history.size() - n;
  for (size_t i = 0; i < n; ++i) {
    const int64_t t = history[start + i];
    if (t < 0 || t > INT32_MAX) return -1;
    window[i] = int32_t(t);
  }
  return int(n);
}

// The device parameters of one sampling step (mirrors the scalars
// sample_select_dev would otherwise take as launch arguments).
nn::cuda::SampleSelectParams sample_params_of(const nn::SamplingParams& p,
                                              int window_len) {
  return nn::cuda::SampleSelectParams{int32_t(window_len), p.temperature,
                                      p.repeat_penalty, p.presence_penalty,
                                      p.frequency_penalty};
}

}  // namespace

bool SonicCudaBackend::sample_select_init(int vocab) {
  if (vocab <= 0) return false;
  if (sample_cands_) return sample_vocab_ == vocab;
  const uint64_t cand_bytes = uint64_t(nn::kSampleCandidates) *
                                  sizeof(nn::Candidate) +
                              sizeof(int32_t);
  hal::Buffer params = g_alloc.allocate(sizeof(nn::cuda::SampleSelectParams));
  hal::Buffer window =
      g_alloc.allocate(uint64_t(nn::cuda::kSampleSelectMaxWindow) * sizeof(int32_t));
  hal::Buffer cands = g_alloc.allocate(cand_bytes);
  if (!params || !window || !cands ||
      cudaHostAlloc(reinterpret_cast<void**>(&sample_host_), cand_bytes,
                    cudaHostAllocDefault) != cudaSuccess) {
    sample_host_ = nullptr;
    if (params) g_alloc.deallocate(params);
    if (window) g_alloc.deallocate(window);
    if (cands) g_alloc.deallocate(cands);
    return false;
  }
  sample_params_ = params;
  sample_window_ = window;
  sample_cands_ = cands;
  sample_vocab_ = vocab;
  sample_params_stage_.assign(sizeof(nn::cuda::SampleSelectParams), 0);
  sample_window_stage_.assign(nn::cuda::kSampleSelectMaxWindow, 0);
  // A benign initial state (temperature 1, no window, neutral penalties, empty
  // candidate list): the capture's warm-up step and any read before the first
  // stage_sample see a valid configuration instead of a division by a zeroed
  // temperature.
  const auto init_params = sample_params_of(nn::SamplingParams{}, 0);
  if (!g_alloc.copy_to_device(sample_params_, &init_params, sizeof(init_params)) ||
      !g_alloc.copy_to_device(sample_window_, sample_window_stage_.data(),
                              sample_window_stage_.size() * sizeof(int32_t)) ||
      !g_alloc.fill(cands, 0, cand_bytes)) {
    g_alloc.deallocate(params);
    g_alloc.deallocate(window);
    g_alloc.deallocate(cands);
    cudaFreeHost(sample_host_);
    sample_host_ = nullptr;
    sample_params_ = {};
    sample_window_ = {};
    sample_cands_ = {};
    sample_vocab_ = 0;
    return false;
  }
  // The grammar mask is the same bitmap the greedy Argmax node reads, so a
  // constrained sampled step filters exactly like a constrained greedy one.
  if (!argmax_mask_init(size_t((vocab + 7) / 8))) {
    g_alloc.deallocate(params);
    g_alloc.deallocate(window);
    g_alloc.deallocate(cands);
    cudaFreeHost(sample_host_);
    sample_host_ = nullptr;
    sample_params_ = {};
    sample_window_ = {};
    sample_cands_ = {};
    sample_vocab_ = 0;
    return false;
  }
  return true;
}

bool SonicCudaBackend::stage_sample(hal::StepProgram& prog,
                                    const nn::SamplingParams& p,
                                    std::span<const int64_t> history) {
  if (!sample_cands_ || sample_vocab_ <= 0) return false;
  if (!(p.temperature > 0.0f)) return false;  // the greedy graph never selects
  const int len =
      fill_sample_window(p, history, sample_window_stage_);
  if (len < 0) return false;
  const auto params = sample_params_of(p, len);
  std::memcpy(sample_params_stage_.data(), &params, sizeof(params));
  if (!prog.stage_upload(sample_params_, sample_params_stage_.data(),
                         sizeof(params)))
    return false;
  if (len > 0 &&
      !prog.stage_upload(sample_window_, sample_window_stage_.data(),
                         size_t(len) * sizeof(int32_t)))
    return false;
  return true;
}

bool SonicCudaBackend::upload_sample(const nn::SamplingParams& p,
                                     std::span<const int64_t> history) {
  if (!sample_cands_ || sample_vocab_ <= 0) return false;
  if (!(p.temperature > 0.0f)) return false;
  const int len = fill_sample_window(p, history, sample_window_stage_);
  if (len < 0) return false;
  const auto params = sample_params_of(p, len);
  std::memcpy(sample_params_stage_.data(), &params, sizeof(params));
  if (!g_alloc.copy_to_device(sample_params_, sample_params_stage_.data(),
                              sizeof(params)))
    return false;
  return len == 0 ||
         g_alloc.copy_to_device(sample_window_, sample_window_stage_.data(),
                                size_t(len) * sizeof(int32_t));
}

bool SonicCudaBackend::read_sample_candidates(nn::Candidate* out,
                                              int* out_count) const {
  if (!sample_cands_ || !sample_host_ || !out || !out_count) return false;
  constexpr uint64_t cand_bytes =
      uint64_t(nn::kSampleCandidates) * sizeof(nn::Candidate);
  if (!g_alloc.copy_from_device(sample_host_, sample_cands_,
                                cand_bytes + sizeof(int32_t)))
    return false;
  int n = 0;
  std::memcpy(&n, reinterpret_cast<const uint8_t*>(sample_host_) + cand_bytes,
              sizeof(n));
  if (n < 0 || n > nn::kSampleCandidates) return false;
  std::memcpy(out, sample_host_, size_t(n) * sizeof(nn::Candidate));
  *out_count = n;
  return true;
}

std::unique_ptr<hal::StepProgram> SonicCudaBackend::record_step(
    const std::function<bool()> &step_fn) {
  auto prog = std::make_unique<CudaStepProgram>();
  auto& gs = prog->graph();
  if (!gs.begin()) return nullptr;
  bool captured = false;
  {
    sonicboom::cuda::CaptureScope cap;
    sonicboom::cuda::StreamScope ss(gs.stream());
    captured = step_fn();
  }
  if (!captured || !gs.end()) return nullptr;
  diag::spec_diag_note_graph_capture();
  // Snapshot every device resource the recorded launches reference, so a
  // replay can prove the graph still points at this session's buffers.
  capture_res_.valid = true;
  capture_res_.cache_id = cache_id_;
  capture_res_.token = token_buf_.id;
  capture_res_.pos = pos_buf_.id;
  capture_res_.kv_pos = kv_pos_buf_.id;
  capture_res_.tokens = tokens_buf_.id;
  capture_res_.pos_ring = pos_ring_.id;
  capture_res_.token_ring = token_ring_.id;
  capture_res_.carry = carry_buf_.id;
  capture_res_.mask = argmax_mask_.id;
  capture_res_.sample_params = sample_params_.id;
  capture_res_.sample_window = sample_window_.id;
  capture_res_.sample_cands = sample_cands_.id;
  capture_res_.steer = steer_buf_.id;
  capture_res_.steer_n = steer_n_;
  capture_res_.mtp_pending = mtp_hidden_ ? mtp_hidden_->pending_buf().id : 0;
  capture_res_.mtp_hin = mtp_hidden_ ? mtp_hidden_->hin_buf().id : 0;
  capture_res_.mtp_hcap = mtp_hidden_ ? mtp_hidden_->hcap_buf().id : 0;
  capture_res_.scratch_epoch = sonicboom::cuda::scratch_epoch();
  capture_res_.states_signature =
      states_ ? states_->device_signature() : 0;
  capture_res_.resident_lut = 0;
  capture_res_.resident_gate = 0;
  capture_res_.resident_up = 0;
  capture_res_.resident_down = 0;
  if (model_) {
    if (ExpertPool* pool = expert_pool_if_exists(model_->weights);
        pool && pool->resident() && pool->resident_lut()) {
      capture_res_.resident_lut = pool->resident_lut_handle();
      capture_res_.resident_gate =
          uint64_t(reinterpret_cast<uintptr_t>(pool->data(ExpertPool::kGate)));
      capture_res_.resident_up =
          uint64_t(reinterpret_cast<uintptr_t>(pool->data(ExpertPool::kUp)));
      capture_res_.resident_down =
          uint64_t(reinterpret_cast<uintptr_t>(pool->data(ExpertPool::kDown)));
    }
  }
  return prog;
}

bool SonicCudaBackend::capture_resources_ok(
    uint64_t expected_cache_id) const noexcept {
  const CaptureResources& c = capture_res_;
  if (!c.valid || !caches_ || cache_id_ == 0) return false;
  if (c.cache_id != cache_id_ || cache_id_ != expected_cache_id) return false;
  // Every persistent buffer the capture recorded still owns its documented
  // handle. A changed handle means a reallocation the graph did not record.
  if (c.token != token_buf_.id || c.pos != pos_buf_.id ||
      c.kv_pos != kv_pos_buf_.id ||
      c.tokens != tokens_buf_.id || c.pos_ring != pos_ring_.id ||
      c.token_ring != token_ring_.id || c.carry != carry_buf_.id ||
      c.mask != argmax_mask_.id || c.sample_params != sample_params_.id ||
      c.sample_window != sample_window_.id ||
      c.sample_cands != sample_cands_.id || c.steer != steer_buf_.id ||
      c.steer_n != steer_n_)
    return false;
  if (c.mtp_pending != (mtp_hidden_ ? mtp_hidden_->pending_buf().id : 0) ||
      c.mtp_hin != (mtp_hidden_ ? mtp_hidden_->hin_buf().id : 0) ||
      c.mtp_hcap != (mtp_hidden_ ? mtp_hidden_->hcap_buf().id : 0))
    return false;
  // The two .cu files' file-static scratch: unchanged epoch is confirmed
  // identity; a change is acceptable only when the old allocation was retained
  // for the capture (the default with a live program).
  if (c.scratch_epoch != sonicboom::cuda::scratch_epoch() &&
      !sonicboom::cuda::scratch_retention_enabled())
    return false;
  if (c.states_signature != (states_ ? states_->device_signature() : 0))
    return false;
  if (c.resident_lut != 0) {
    ExpertPool* pool =
        model_ ? expert_pool_if_exists(model_->weights) : nullptr;
    if (!pool || !pool->resident() || !pool->resident_lut() ||
        pool->resident_lut_handle() != c.resident_lut ||
        uint64_t(reinterpret_cast<uintptr_t>(
            pool->data(ExpertPool::kGate))) != c.resident_gate ||
        uint64_t(reinterpret_cast<uintptr_t>(
            pool->data(ExpertPool::kUp))) != c.resident_up ||
        uint64_t(reinterpret_cast<uintptr_t>(
            pool->data(ExpertPool::kDown))) != c.resident_down)
      return false;
  }
  return true;
}

std::shared_ptr<std::vector<KvCacheDev>>
SonicCudaBackend::allocate_cache_set(const KvCacheSpec& spec, uint64_t n_ctx,
                                     uint64_t capacity,
                                     const KvGcConfig* gc_override) {
  if (capacity == 0) capacity = n_ctx;
  const uint32_t n_kv = spec.n_layers;
  auto* raw = new std::vector<KvCacheDev>();
  raw->resize(n_kv);
  for (uint32_t l = 0; l < n_kv; ++l) {
    const KvCacheSpec::Layer& sl = spec.layers[l];
    KvCacheDev& c = (*raw)[l];
    c.n_heads_kv = sl.kv_heads;
    c.head_dim = sl.head_dim;
    // SWA layers are a fixed-size ring; global layers `capacity` slots. The
    // capacity is at most the decode length n_ctx (Part 2b allocates what the
    // first requests need, in 256-token pages, and grows at a turn boundary);
    // it bounds memory only — the kernels' launch arguments and the numerics
    // key on n_ctx, and slot j is j in both.
    // The ring carries kMaxVerifyRows slots of headroom past the sliding window.
    // A verify step appends its k+1 <= kMaxVerifyRows rows in one pass, and the
    // shared-KV consumer layers read the donor's ring only after every row has
    // appended. With exactly `window` slots, once the ring is full row i+1's
    // append lands on the slot that held position pos+1-window, which is still
    // inside row i's window, and the verify step would compute something k+1
    // plain decode steps never do. With the headroom no row's append reaches a
    // position an earlier row still reads, so the ring is transparent: the
    // kernels address it as pos % n_slots and every window read spans at most
    // `window` resident slots.
    uint64_t global_slots = capacity;
    if (sl.window == 0) {
      // A session's explicit gkvgc config (C ABI / CLI) caps the set's slots;
      // otherwise the environment does. The override is authoritative whenever
      // present — including an explicit "disabled" that must beat an env that
      // enables GC — so only a null override falls back to env.
      const KvGcConfig gc_cfg =
          gc_override ? *gc_override : kv_gc_config_from_env();
      if (gc_cfg.enabled && global_slots > gc_cfg.budget)
        global_slots = gc_cfg.budget;
    }
    c.n_slots = (sl.window > 0) ? sl.window + kMaxVerifyRows : global_slots;
    // Both numerics profiles store the cache as f16: it halves the bytes and
    // is exact for the fp16-rounded values. q8 halves it again (int8 per
    // head_dim value plus an f32 row scale) at the cost of a per-row
    // quantization error; f32 (SONICBOOM_KV=f32) is the wide form. The
    // attention kernels and the append know the row layout from `dtype`.
    const KvStorage storage = sonicboom::numerics_kv_storage();
    c.dtype = storage == KvStorage::F32   ? KvDtype::F32
              : storage == KvStorage::Q8 ? KvDtype::Q8
                                         : KvDtype::F16;
    c.bytes = c.n_slots * c.n_heads_kv * kv_row_bytes(c.dtype, c.head_dim);
    c.k_buf = g_alloc.allocate(c.bytes);
    if (c.k_buf) c.v_buf = g_alloc.allocate(c.bytes);
    if (!c.k_buf || !c.v_buf) {
      // A partial KV set is worse than none: the caller would treat the session
      // as initialized while some layers' attention reads a null buffer. Free
      // every buffer allocated so far (they return to the device pool) and
      // report failure.
      for (auto& done : *raw) {
        if (done.k_buf) g_alloc.deallocate(done.k_buf);
        if (done.v_buf) g_alloc.deallocate(done.v_buf);
      }
      delete raw;
      return nullptr;
    }
  }
  {
    // Record the storage decision and its VRAM cost. The dtype is the
    // numerics profile's choice (f16 under standard), and the bytes are what
    // that choice actually allocated for this context class. First record
    // wins, so the cost shown is the process's first (usually decode) cache.
    int64_t total = 0;
    for (const KvCacheDev& c : *raw) total += 2 * int64_t(c.bytes);
    planner::decisions::Entry e;
    e.name = "kv.cache";
    e.scope = "n_ctx=" + std::to_string(n_ctx) +
              (capacity != n_ctx ? " cap=" + std::to_string(capacity) : "");
    const KvCacheDev& first = raw->front();
    e.value = raw->empty() ? "empty"
                           : first.q8()    ? "q8"
                           : first.f16()   ? "f16"
                                           : "f32";
    e.source = planner::decisions::Source::Default;
    e.inputs = "n_ctx=" + std::to_string(n_ctx) +
               " capacity=" + std::to_string(capacity) +
               " layers=" + std::to_string(n_kv);
    e.candidates = "f32|f16|q8";
    e.reason = "the resolved KV storage (numerics profile; SONICBOOM_KV "
               "may override)";
    e.numerics =
        first.q8()
            ? "q8 re-quantizes the fp16-rounded K/V (per-row scale = amax/127)"
            : first.f16() ? "f16 storage is exact for the fp16-rounded K/V "
                            "values"
                          : "f32 storage (the pre-rounding values)";
    e.vram_bytes = total;
    planner::decisions::record(e);
  }
  // The deleter frees each layer's device buffers, so whichever backend is the
  // last owner (after share_caches) deallocates exactly once.
  return std::shared_ptr<std::vector<KvCacheDev>>(
      raw, [](std::vector<KvCacheDev>* v) {
        if (!v) return;
        for (auto& c : *v) {
          if (c.k_buf) g_alloc.deallocate(c.k_buf);
          if (c.v_buf) g_alloc.deallocate(c.v_buf);
        }
        delete v;
      });
}

void SonicCudaBackend::ensure_caches(uint64_t n_ctx) {
  caches_ = allocate_cache_set(spec_, n_ctx);
}

void SonicCudaBackend::bind_model(const model::Gemma4Model& model) {
  model_ = &model;
  ensure_states();
  if (kv_gc_ && caches_) (void)ensure_kv_gc_workspaces();
}

void SonicCudaBackend::ensure_states() {
  // Allocated once, from the bound model's config: one zeroed device state per
  // state slot, in the order the blocks appear (the same numbering the CPU
  // backend's StateSet uses). A model with no stateful block gets an empty
  // set, so a graph with no state op never allocates anything.
  if (!model_) return;
  if (!states_)
    states_ = std::make_shared<StateSetDev>(
        state_dims_for_config(model_->config, n_ctx_));
  // The MTP tower's hidden buffers: sized for the widest verify row set and
  // the prefill segment extent, and allocated once with the state set so a
  // captured step can bake their addresses.
  if (mtp_hidden_) return;
  const auto& mc = model_->config;
  if (mc.n_layer_nextn > 0 && mc.hc_mult > 1) {
    const uint64_t hc_dim = uint64_t(mc.hc_mult) * mc.embedding_length;
    const uint64_t cap = std::max<uint64_t>(
        uint64_t(kMaxVerifyRows), spec_.chunk != 0 ? spec_.chunk : 1);
    auto hidden = std::make_shared<MtpHiddenDev>(hc_dim, cap);
    if (hidden->valid()) mtp_hidden_ = std::move(hidden);
  }
}

void SonicCudaBackend::share_caches(const SonicCudaBackend& other) {
  caches_ = other.caches_;
  states_ = other.states_;
  mtp_hidden_ = other.mtp_hidden_;
  cache_id_ = other.cache_id_;
  if (kv_gc_ && other.kv_gc_) kv_gc_ = other.kv_gc_;
}

void SonicCudaBackend::share_caches(const KvCacheSession& session) {
  if (session.caches) {
    caches_ = session.caches;  // adopt the session's cache (prefix reuse)
    cache_id_ = session.cache_id;
  }
  // The session's state set is opaque here (the header stays model-agnostic);
  // it was published as a shared_ptr<StateSetDev> and the control block keeps
  // that ownership.
  if (session.states)
    states_ = std::static_pointer_cast<StateSetDev>(session.states);
  if (session.mtp_hidden)
    mtp_hidden_ = std::static_pointer_cast<MtpHiddenDev>(session.mtp_hidden);
  if (kv_gc_ && session.kv_gc_state)
    kv_gc_ = std::static_pointer_cast<KvGcState>(session.kv_gc_state);
}

void SonicCudaBackend::publish_cache(KvCacheSession& session) const {
  if (!caches_) return;
  session.caches = caches_;
  if (session.cache_id == 0) session.cache_id = cache_id_;
  session.n_ctx = n_ctx_;
  if (states_) session.states = states_;
  if (mtp_hidden_) session.mtp_hidden = mtp_hidden_;
  if (kv_gc_) {
    session.kv_gc_state = kv_gc_;
    session.kv_len = kv_gc_->stats.current_kv_len;
    session.kv_gc_stats = kv_gc_->stats;
  }
}

bool SonicCudaBackend::read_cache_row(const KvCacheDev& cache, bool is_k,
                                      uint64_t pos, std::span<float> out) {
  const uint64_t row = cache.n_heads_kv * cache.head_dim;
  const hal::Buffer& buf = is_k ? cache.k_buf : cache.v_buf;
  if (!buf || cache.n_slots == 0 || row == 0 || out.size() < row) return false;
  if (cache.q8()) {
    // q8: each (slot, KV head) row is head_dim int8 values then its f32
    // scale. Download the slot's packed rows and dequantize.
    const uint64_t row_bytes = kv_q8_row_bytes(cache.head_dim);
    std::vector<uint8_t> packed(static_cast<size_t>(row_bytes * cache.n_heads_kv));
    const uint64_t byte_off = (pos % cache.n_slots) * packed.size();
    if (!device::download(buf.id + byte_off, packed.data(), packed.size()))
      return false;
    for (uint64_t h = 0; h < cache.n_heads_kv; ++h) {
      const uint8_t* base = packed.data() + h * row_bytes;
      float scale = 0.0f;
      std::memcpy(&scale, base + cache.head_dim, sizeof(scale));
      const int8_t* q = reinterpret_cast<const int8_t*>(base);
      for (uint64_t i = 0; i < cache.head_dim; ++i)
        out[size_t(h * cache.head_dim + i)] = float(q[i]) * scale;
    }
    return true;
  }
  if (!cache.f16()) {
    const uint64_t byte_off = (pos % cache.n_slots) * row * sizeof(float);
    return device::download(buf.id + byte_off, out.data(), row * sizeof(float));
  }
  // f16 storage: download the packed row and widen exactly.
  const uint64_t byte_off = (pos % cache.n_slots) * row * sizeof(uint16_t);
  std::vector<uint16_t> packed(static_cast<size_t>(row));
  if (!device::download(buf.id + byte_off, packed.data(),
                        row * sizeof(uint16_t)))
    return false;
  for (uint64_t i = 0; i < row; ++i) {
    _Float16 h;
    std::memcpy(&h, &packed[size_t(i)], sizeof(h));
    out[size_t(i)] = float(h);
  }
  return true;
}

bool SonicCudaBackend::moe_route_cache_lookup(uint32_t tensor_id,
                                              uint64_t handle, int64_t layer,
                                              uint64_t elements,
                                              const int64_t *&ids) {
  if (!moe_route_host_cache_ || sonicboom::cuda::boom_capturing()) {
    moe_route_cache_.valid = false;
    return false;
  }
  if (!moe_route_cache_.valid) return false;
  if (moe_route_cache_.tensor_id != tensor_id ||
      moe_route_cache_.handle != handle || moe_route_cache_.layer != layer ||
      moe_route_cache_.elements != elements)
    return false;
  ids = moe_route_cache_.ids.data();
  return true;
}

void SonicCudaBackend::moe_route_cache_store(uint32_t tensor_id,
                                             uint64_t handle, int64_t layer,
                                             uint64_t elements,
                                             const std::vector<int64_t> &ids) {
  if (!moe_route_host_cache_ || sonicboom::cuda::boom_capturing()) {
    moe_route_cache_.valid = false;
    return;
  }
  moe_route_cache_.valid = true;
  moe_route_cache_.tensor_id = tensor_id;
  moe_route_cache_.handle = handle;
  moe_route_cache_.layer = layer;
  moe_route_cache_.elements = elements;
  moe_route_cache_.ids = ids;
}

void SonicCudaBackend::moe_route_cache_invalidate(uint32_t tensor_id,
                                                  uint64_t handle) {
  if (!moe_route_cache_.valid) return;
  if (moe_route_cache_.tensor_id == tensor_id ||
      moe_route_cache_.handle == handle)
    moe_route_cache_.valid = false;
}

std::expected<std::vector<TensorValue>, RuntimeError> SonicCudaBackend::execute(
    const TaskDesc& task, const std::vector<TensorValue>& in) {
  // Buffers this node allocates (workspaces, staging, per-op temporaries) are
  // the step's scratch, named for the memory ledger.
  device::PurposeScope purpose("step-scratch");
  const auto* compute = task.as_compute();
  if (!compute || compute->graph_nodes.empty())
    return std::unexpected(fail("Sonic CUDA task has no compute node"));
  const auto* node = graph_.find_node(compute->graph_nodes.front());
  if (!node)
    return std::unexpected(fail("Sonic CUDA task references an unknown graph node"));

  // VS1 prefetch markers: scheduling bookkeeping, not a kernel. Checked before
  // the output check — a marker has no outputs by construction. The runtime is
  // a no-op while SONICBOOM_ASYNC_PREFETCH is not "on".
  if (node->op == OpKind::AsyncWeightPrefetch || node->op == OpKind::SyncPrefetch) {
    int64_t layer = -1;
    attr_i(*node, "layer", layer);
    int64_t bytes = 0;
    attr_i(*node, "prefetch_bytes", bytes);
    AsyncPrefetchRuntime& prefetch = AsyncPrefetchRuntime::instance();
    if (node->op == OpKind::AsyncWeightPrefetch)
      prefetch.begin(int(layer), bytes > 0 ? uint64_t(bytes) : 0);
    else
      prefetch.wait(int(layer));
    return std::vector<TensorValue>{};
  }

  if (node->outputs.empty())
    return std::unexpected(fail("Sonic CUDA node has no output"));
  const auto* out_td = graph_.find_tensor(node->outputs.front());
  if (!out_td)
    return std::unexpected(fail("Sonic CUDA node output tensor is unknown"));

  if (!model_)
    return std::unexpected(fail("Sonic CUDA backend has no bound model"));
  if (kv_gc_ && caches_ && !kv_gc_->ready &&
      !sonicboom::cuda::boom_capturing()) {
    if (!ensure_kv_gc_workspaces())
      return std::unexpected(fail("gkvgc workspace allocation failed"));
  }

  const auto& cfg = model_->config;
  const uint32_t d = cfg.embedding_length;
  const uint32_t per = cfg.per_layer_input;
  const float eps = cfg.rms_epsilon;

  int64_t layer = -1;
  attr_i(*node, "layer", layer);
  int64_t slot_i = 0;
  attr_i(*node, "slot", slot_i);
  const model::WeightSlot slot = static_cast<model::WeightSlot>(slot_i);
  double scale_d = 0.0;
  attr_f(*node, "scale", scale_d);

  const model::LayerConfig& lc = cfg.layer_config(layer >= 0 ? uint32_t(layer) : 0);

  // The weights this node's roles address (model/weights.h): a block role in
  // the node's layer, a model role wherever the layer points.
  const uint32_t weight_layer = layer >= 0 ? uint32_t(layer) : 0;
  auto fweight = [&](model::WeightSlot s) -> std::span<const float> {
    return model::weight_f32(model_->weights, {s, weight_layer});
  };
  auto qweight = [&](model::WeightSlot s) -> const quant::QuantizedTensor& {
    return model::weight_quant(model_->weights, {s, weight_layer});
  };
  // A weight addressed in an explicit layer: the fused hyper-connection
  // combine normalizes with the *next* mixer's weight, whose layer can differ
  // from the combine's own (or be -1 for the head mixer's model-wide weight).
  auto fweight_at = [&](model::WeightSlot s, int64_t l) -> std::span<const float> {
    return model::weight_f32(model_->weights, {s, l >= 0 ? uint32_t(l) : 0});
  };

  // Plan-record annotations (plan_record.h). OpKind names the operation but not
  // the numeric format it ran in: the weight's quant type and the activation's
  // layout are chosen from the node's attributes at dispatch time, so they are
  // recorded here where both are resolved. Both are no-ops with recording off —
  // a thread-local load, and no format-string work at all.
  auto note_weight_quant = [&](const quant::QuantizedTensor& w) {
    if (auto* r = recorder())
      if (const auto* qi = quant::quant_type_info(w.type()))
        r->set_weight_quant(qi->name);
  };
  auto note_activation_quant = [&](const char* layout) {
    if (auto* r = recorder()) r->set_activation_quant(layout);
  };
  // Name the mmq activation's scale layout from the node's `ds` attribute
  // (mmq::DsLayout: D4 = a float d4 for Q3_K weights, DS4 = a half2 ds4 for
  // Q4_K/Q5_K, D4_Q8_1 = the q8_1-compatible pair).
  auto mmq_activation = [](int64_t ds) -> const char* {
    switch (ds) {
      case 1: return "block_q8_1_mmq(ds4)";
      case 2: return "block_q8_1_mmq(d4_q8_1)";
      default: return "block_q8_1_mmq(d4)";
    }
  };

  // The number of positions this execution covers: the node's `batch` (the
  // extent the plan was built at) overridden by the extent bound for this
  // execution. A plan lowered from a symbolic IR carries the planned maximum as
  // its `batch`, so overriding it is what lets one plan serve every segment of
  // its shape class.
  auto batch_attr = [&](int64_t& nb) {
    if (!attr_i(*node, "batch", nb))
      return false;
    if (segment_extent_ != 0)
      nb = int64_t(segment_extent_);
    return true;
  };

  // B3: the verify step's row count (k+1 query positions through one graph).
  // A verify node is the decode op emitted over `rows` positions; its dispatch
  // is the decode kernel once per row (the exact n == 1 arithmetic at pos+i),
  // except the quantized matmul, which is the row-invariant batched mmvq. The
  // attribute is distinct from `batch` so the prefill branches (mmq, batched
  // dense, flash attention) never match a verify node.
  auto verify_attr = [&](int64_t& rows) { return attr_i(*node, "verify", rows); };

  // The positions this execution covers: a verify step's row count, else the
  // plan's batch, else one decode position. Used by the operators that have one
  // shape for every row count (the mixture-of-experts route and experts).
  auto row_count = [&]() -> uint64_t {
    int64_t vr = 0;
    if (verify_attr(vr) && vr > 0) return uint64_t(vr);
    int64_t nb = 0;
    if (batch_attr(nb) && nb > 0) return uint64_t(nb);
    return 1;
  };

  // Allocate the device output buffer from the pool. Device activations never
  // reach this backend on the host, so every input is device-resident except the
  // Int64 `pos` scalar consumed by Rope. A tensor that scales with the plan's
  // dynamic extent occupies its per-unit stride times this execution's extent.
  if (out_td->dynamic_stride_bytes != 0 && segment_extent_ == 0)
    return std::unexpected(fail("dynamic tensor executed without an extent"));
  const uint64_t out_bytes =
      out_td->dynamic_stride_bytes != 0
          ? out_td->dynamic_stride_bytes * segment_extent_ +
                out_td->dynamic_base_bytes
          : out_td->size_bytes;
  // A dynamic tensor's buffer is sized at the plan's extent, not at this call's:
  // the plan is the runtime unit (it is built once per shape class and replayed
  // for every segment), so every execution of it asks the pool for the same
  // buffer sizes and a session's reused memory stops growing with each new
  // prompt length. The kernel still sees `out_bytes` — the plan's tensors carry
  // the per-execution geometry.
  const uint64_t alloc_bytes =
      out_td->dynamic_stride_bytes != 0 ? out_td->size_bytes : out_bytes;
  //
  // In-place: BufferReusePass marks a same-type elementwise node whose operand
  // 0 dies at this node; the result can be written into that operand's buffer.
  // The op list is restated here so a stale or hand-made attribute cannot make
  // the backend alias a buffer into a kernel that does not support it.
  int64_t inplace = 0;
  attr_i(*node, "inplace", inplace);
  const bool inplace_op = node->op == OpKind::Scale || node->op == OpKind::Add ||
                          node->op == OpKind::Mul || node->op == OpKind::Silu;
  bool borrowed = false;
  uint64_t out_handle = 0;
  if (inplace != 0 && inplace_op && !in.empty() && in[0].on_device &&
      in[0].device.handle != 0 && in[0].device.size_bytes == out_bytes) {
    out_handle = in[0].device.handle;
    borrowed = true;
  }
  if (!out_handle) {
    out_handle = device::acquire(alloc_bytes);
    if (!out_handle)
      return std::unexpected(fail("device buffer allocation failed"));
  }
  float* out = dev_mut(out_handle);
  const int out_n = int(out_bytes / sizeof(float));

  bool ok = true;
  // A fused region may keep a producer's output as a second result (the prefill
  // add+norm region writes the residual sum as well as the activation). The
  // first output is `out` above; this is the one the region allocates for the
  // second, and it is returned after `out`.
  uint64_t extra_handle = 0;
  uint64_t extra_bytes = 0;   // logical (this execution's) bytes
  uint64_t extra_alloc = 0;   // bytes the pool holds for the buffer
  // A merged gemv node (fuse_sibling_gemv_pass) writes one output per member
  // projection, in node->outputs order; the first is `out` above and these are
  // the rest, allocated here and returned after it.
  std::vector<std::pair<uint64_t, uint64_t>> sibling_outs;
  // NVTX range named after the graph node (its op kind, e.g. "rms_norm",
  // "quantized_matmul"), so nsys attributes each kernel launch to its operator
  // for the per-op launch-count breakdown.
  if (nvtx_enabled()) nvtxRangePushA(node->name.c_str());
  switch (node->op) {
    case OpKind::Scale: {
      ok = nn::cuda::scale_dev(dev(in[0]), float(scale_d), out, out_n);
      break;
    }
    case OpKind::Softcap: {
      // Final-logit softcap on the device (sampled decode, r7): the [vocab]
      // distribution feeds the SampleSelect node without a host round-trip.
      // `scale` is the cap. The prefill graph keeps Softcap on the CPU through
      // lm_head, so this branch is only ever reached by a sampled decode graph.
      ok = nn::cuda::softcap_dev(dev(in[0]), float(scale_d), out, out_n);
      break;
    }
    case OpKind::RmsNorm: {
      int64_t nb = 0, dim_i = 0;
      int64_t vr = 0;
      // `add_input` is set by fuse_residual_epilogue_pass: the residual of the
      // Add that consumed this norm became a second activation input, and the
      // norm kernel applies it in its apply loop (same f32 addition, one
      // launch). The verify form applies it per row, on the same row slice the
      // separate add would have read; the batched (prefill) form keeps the
      // generated rms_norm_add region instead.
      int64_t add_idx = 0;
      const float* add_p = nullptr;
      if (attr_i(*node, "add_input", add_idx) && add_idx > 0 &&
          add_idx < int64_t(in.size()))
        add_p = dev(in[add_idx]);
      if (verify_attr(vr)) {
        // Verify: one launch whose grid.y covers the rows; each row runs the
        // same 1024-thread decode norm on its own slice (row-invariant).
        if (vr <= 0 || out_n % int(vr) != 0) { ok = false; break; }
        const int row = out_n / int(vr);
        ok = nn::cuda::rms_norm_dev(fweight(slot), dev(in[0]), eps, out, row,
                                    add_p, int(vr));
      } else if (batch_attr(nb)) {
        // Row norm over [n, dim]: reuse the per-head norm with a single
        // `dim_i`-wide head per row (position), so each row is normalized
        // independently with the full-width weight.
        attr_i(*node, "dim", dim_i);
        ok = nn::cuda::rms_norm_heads_dev(fweight(slot), dev(in[0]), eps, out,
                                          int(dim_i), int(nb));
      } else {
        ok = nn::cuda::rms_norm_dev(fweight(slot), dev(in[0]), eps, out, out_n,
                                    add_p);
      }
      break;
    }
    case OpKind::RmsNormHeads: {
      // Per-head (or per-segment) rms_norm. The segment width is the node's
      // `dim` attribute (defaults to the layer's head_dim); the weight is the
      // node's `slot` (empty => unit), so this also covers the model-wide
      // per-layer projection norm (slot == PerLayerProjNorm, dim == per).
      const std::span<const float> w = fweight(slot);
      int64_t dim_i = lc.head_dim;
      attr_i(*node, "dim", dim_i);
      int64_t vr = 0;
      int64_t add_idx = 0;
      const float* add_p = nullptr;
      if (attr_i(*node, "add_input", add_idx) && add_idx > 0 &&
          add_idx < int64_t(in.size()))
        add_p = dev(in[add_idx]);
      if (verify_attr(vr) && dim_i > 0) {
        // Verify: one launch, grid.y over the rows; each row runs the same
        // heads kernel the decode row runs on its own slice (row-invariant).
        if (vr <= 0 || out_n % int(vr) != 0 ||
            (out_n / int(vr)) % int(dim_i) != 0) {
          ok = false;
          break;
        }
        const int row = out_n / int(vr);
        ok = nn::cuda::rms_norm_heads_dev(w, dev(in[0]), eps, out, int(dim_i),
                                          row / int(dim_i), add_p, int(vr));
        break;
      }
      ok = nn::cuda::rms_norm_heads_dev(w, dev(in[0]), eps, out, int(dim_i),
                                        out_n / int(dim_i), add_p);
      break;
    }
    case OpKind::Rope: {
      const std::span<const float> ff =
          lc.attention == model::AttentionKind::Global
              ? model_->weights.rope_freqs
              : std::span<const float>{};
      // 0 = the whole head; a partial-rope model rotates only the leading
      // values of each head (the angle denominator becomes rot_dims).
      int64_t rot_dims = 0;
      attr_i(*node, "rot_dims", rot_dims);
      if (!device::device_copy(in[0].device.handle, out_handle, out_bytes)) {
        ok = false;
        break;
      }
      int64_t nb = 0;
      if (int64_t vr = 0; verify_attr(vr))
        nb = vr;  // verify: rows are positions; the batched rope is per-row exact
      if (nb > 0 || batch_attr(nb)) {
        ok = nn::cuda::rope_neox_heads_batched_dev_pos(
            out, int(lc.head_dim), out_n / int(nb) / int(lc.head_dim), int(nb),
            reinterpret_cast<const uint64_t*>(pos_slot()), lc.rope_base, 1.0f, ff,
            uint64_t(rot_dims), model_->weights.rope_mscale);
      } else {
        ok = nn::cuda::rope_neox_heads_dev_pos(
            out, int(lc.head_dim), out_n / int(lc.head_dim),
            reinterpret_cast<const uint64_t*>(pos_slot()), lc.rope_base, 1.0f, ff,
            uint64_t(rot_dims), model_->weights.rope_mscale);
      }
      break;
    }
    case OpKind::CastFp16: {
      if (!device::device_copy(in[0].device.handle, out_handle, out_bytes)) {
        ok = false;
        break;
      }
      ok = nn::cuda::cast_fp16_dev(out, out_n);
      break;
    }
    case OpKind::Attention: {
      // Attends over the KV-cache layer named by the node's `kv_source_layer`
      // attribute (identity for a KV layer, the donor for a shared-KV layer).
      // A KV layer appends its fp16-rounded K/V to the cache at slot
      // `pos % n_slots` (computed in-kernel from pos_buf_) before attending
      // (inputs {q, kc, vc}); a shared layer omits K/V and does not append
      // (inputs {q}). The position comes from the device slot. When the prep
      // regions already stored the row (Stage 6d: `kv_appended`), the append
      // here is skipped and only the attention runs.
      int64_t ksrc = layer;
      attr_i(*node, "kv_source_layer", ksrc);
      int64_t kv_appended = 0;
      attr_i(*node, "kv_appended", kv_appended);
      // Split-KV schedule written by the plan: chunk size in keys (0 = class
      // default). The merge order is fixed (ascending chunk index) and chunk
      // boundaries are absolute, so the attribute alone fully describes the
      // reduction tree.
      int64_t decode_chunk = 0;
      attr_i(*node, "decode_chunk", decode_chunk);
      const uint32_t cache_layer = ksrc >= 0 ? uint32_t(ksrc) : uint32_t(layer);
      KvCacheDev& cache = (*caches_)[cache_layer];
      const int row_elems = int(cache.n_heads_kv * cache.head_dim);
      const uint64_t window = (lc.sliding_window > 0) ? lc.sliding_window : n_ctx_;
      // gkvgc: global-KV layers address physical kv_pos (a densely packed
      // bounded cache); SWA layers keep the logical position ring. The query
      // observation ring always indexes by logical pos.
      const bool gc_layer = kv_gc_ && lc.sliding_window == 0;
      const uint64_t pos_dev = gc_layer ? kv_pos_slot() : pos_slot();
      int64_t vr = 0;
      if (verify_attr(vr)) {
        // Verify: every row appends its K/V at pos+i first, then one
        // multi-query launch serves all k+1 rows and stages each chunk of the
        // cache once (the per-row fallback runs the single-row call at each
        // position instead). Row i must see rows 0..i in the cache, and the
        // SWA ring carries kMaxVerifyRows slots of headroom for appending the
        // whole step before any attention runs. The fused-prep cache store is
        // not used: the verify pipeline leaves the append here.
        if (vr <= 0 || kv_appended != 0 || out_n % int(vr) != 0 ||
            (in.size() >= 4 && (!cache.k_buf || !cache.v_buf))) {
          ok = false;
          break;
        }
        const int q_row = out_n / int(vr);
        double attn_scale = 1.0;
        attr_f(*node, "scale", attn_scale);
        nn::cuda::attention_trace_set_layer(int(layer));
        // A warm-up run must not write the session's rows (see
        // set_kv_write_suppressed); the attention still runs so the split
        // scratch and every launch the capture records are exercised.
        const bool verify_appends = in.size() >= 4 && !kv_write_suppressed_;
        if (gc_layer && cache_layer == uint32_t(layer))
          kv_gc_record_q(cache_layer, dev(in[0]), uint64_t(vr),
                         lc.n_heads_q, lc.head_dim);
        if (verify_appends &&
            !nn::cuda::kv_append_batched_dev_pos(
                dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id), dev(in[1]),
                dev(in[2]), reinterpret_cast<const uint64_t*>(pos_dev),
                cache.n_slots, row_elems, int(vr), cache.f16(), cache.q8(),
                int(cache.head_dim))) {
          ok = false;
          break;
        }
        if (!nn::cuda::decode_attention_mq_dev(
                dev(in[0]), dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id),
                reinterpret_cast<const uint64_t*>(pos_dev), window,
                cache.n_slots, int(lc.n_heads_q), int(cache.n_heads_kv),
                int(cache.head_dim), lc.sliding_window, float(attn_scale), out,
                int(vr), 0, cache.f16(), uint64_t(decode_chunk), cache.q8())) {
          for (int64_t r = 0; r < vr && ok; ++r)
            ok = nn::cuda::decode_attention_dev(
                dev(in[0]) + r * q_row, dev_mut(cache.k_buf.id),
                dev_mut(cache.v_buf.id),
                reinterpret_cast<const uint64_t*>(pos_dev), window,
                cache.n_slots, int(lc.n_heads_q), int(cache.n_heads_kv),
                int(cache.head_dim), lc.sliding_window, float(attn_scale),
                out + r * q_row, int(r), cache.f16(), uint64_t(decode_chunk),
                cache.q8());
        }
        break;
      }
      if (gc_layer && cache_layer == uint32_t(layer))
        kv_gc_record_q(cache_layer, dev(in[0]), uint64_t(1), lc.n_heads_q,
                       lc.head_dim);
      if (in.size() >= 4 && kv_appended == 0 && !kv_write_suppressed_) {
        if (!cache.k_buf || !cache.v_buf ||
            !nn::cuda::kv_append_dev(dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id),
                                     dev(in[1]), dev(in[2]),
                                     reinterpret_cast<const uint64_t*>(pos_dev),
                                     cache.n_slots, row_elems, 0, cache.f16(),
                                     cache.q8(), int(cache.head_dim))) {
          ok = false;
          break;
        }
      }
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      nn::cuda::attention_trace_set_layer(int(layer));  // no-op when tracing off
      // Multi-tier capture: `capture_tier_` is -1 outside a tier capture, so
      // the ordinary dispatch keeps the single class schedule.
      ok = nn::cuda::decode_attention_dev(
          dev(in[0]), dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id),
          reinterpret_cast<const uint64_t*>(pos_dev), window, cache.n_slots,
          int(lc.n_heads_q), int(cache.n_heads_kv), int(cache.head_dim),
          lc.sliding_window, float(attn_scale), out, 0, cache.f16(),
          uint64_t(decode_chunk), cache.q8(), capture_tier_);
      break;
    }
    case OpKind::GqaBroadcast: {
      ok = nn::cuda::gqa_broadcast_dev(dev(in[0]), out, int(lc.n_heads_q),
                                       int(lc.n_heads_kv), int(lc.head_dim));
      break;
    }
    case OpKind::QuantizedMatmul: {
      int64_t nb = 0;
      note_weight_quant(qweight(slot));
      int64_t vr = 0;
      // A node stamped `batch` (the prefill plan, or a decode/verify step running
      // on the mmq matmul) takes the batched form even when it also carries the
      // row count: the two attributes describe the same positions.
      if (verify_attr(vr) && !batch_attr(nb)) {
        // Verify without a quantize fusion (rare: the pipeline quantizes every
        // activation feeding a matmul): quantize all rows in one launch and run
        // the row-invariant batched gemv. When the q8_1 path is disabled the
        // per-row decode gemv runs instead.
        if (vr <= 0 || out_n % int(vr) != 0) { ok = false; break; }
        if (!quant::cuda::matvec_f32_rows_dev(qweight(slot), dev(in[0]), out,
                                              int(vr))) {
          const int rows = out_n / int(vr);
          const int cols = int((in[0].device.size_bytes / sizeof(float)) / vr);
          ok = true;
          for (int64_t r = 0; r < vr && ok; ++r)
            ok = quant::cuda::matvec_f32_dev(qweight(slot),
                                             dev(in[0]) + r * cols,
                                             out + r * rows);
        }
      } else if (batch_attr(nb)) {
        // `mmq_rows` marks a decode/verify step on the mmq matmul whose
        // activation has no fused producer (the attention output, and the
        // weight types without an mmq quantize emitter): the activation is
        // quantized inside the mmq call. The mmq call is used at n == 1 too —
        // the batched matmul's per-column arithmetic is its n == 1 arithmetic,
        // so the decode step and every verify row agree by construction.
        //
        // `bias_slot`/`add_input` (the decode epilogue folds): the mmq
        // write-back adds the bias and then the residual, the same two f32
        // additions the separate kernels performed on the stored output.
        int64_t bias_slot = 0, add_idx = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const bool has_add = attr_i(*node, "add_input", add_idx);
        const std::span<const float> b =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        const float* add_p =
            has_add ? static_cast<const float*>(dev(in[add_idx])) : nullptr;
        int64_t mmq_rows = 0;
        int64_t gather = 0;
        if (attr_i(*node, "gather", gather) && gather != 0) {
          // The lm head of a grammar-constrained step: the compact rows are
          // the allowed vocabulary rows, in ascending id order.
          if (!grammar_ids_) { ok = false; break; }
          ok = quant::cuda::matmul_mmq_gather_dev(
              qweight(slot), dev(in[0]),
              reinterpret_cast<const int32_t*>(uintptr_t(grammar_ids_.id)),
              out, int(nb), out_n / int(nb));
        } else if (attr_i(*node, "mmq_rows", mmq_rows)) {
          ok = quant::cuda::matmul_mmq_dev(qweight(slot), dev(in[0]), out,
                                           int(nb), b, add_p);
        } else {
          ok = quant::cuda::matmul_f32_dev(qweight(slot), dev(in[0]), out,
                                           int(nb));
          const int rows = int(out_n / nb);
          if (ok && has_bias)
            ok = nn::cuda::add_bias_dev(b, out, out, int(nb) * rows);
          if (ok && add_p) ok = nn::cuda::add_dev(add_p, out, out, int(nb) * rows);
        }
      } else {
        ok = quant::cuda::matvec_f32_dev(qweight(slot), dev(in[0]), out);
      }
      break;
    }
    case OpKind::Quantize: {
      // f32 activation -> q8_1 (quantize-once, T1). The input is a plain f32
      // tensor; its element count is the input byte size / sizeof(float). The
      // output buffer is f32-sized (a superset of the q8_1 bytes), so the q8_1
      // blocks are packed into its front.
      const int n = int(in[0].device.size_bytes / sizeof(float));
      // The 32-element q8_1 layout (no `batch`): the decode side's activation
      // quantizer. The 128-element mmq layout appears under RmsNormQuantize &
      // co. below.
      note_activation_quant("q8_1");
      ok = quant::cuda::quantize_q8_1_dev(
          dev(in[0]), reinterpret_cast<quant::cuda::BlockQ8_1*>(out), n / 32);
      break;
    }
    case OpKind::MatmulQ8Tc: {
      // MMQ1: the prefill dispatch pass's choice of the generated int8
      // tensor-core kernel over the same q8_1 activation and weight slot as the
      // batched QuantizedMatmulQ8 it was rewritten from. A node whose copy
      // cannot be built or whose shape the generator does not serve falls back
      // to the ggml mmq kernel here, so a dispatch is never a correctness
      // condition.
      note_weight_quant(qweight(slot));
      int64_t nb = 0;
      int64_t ds_i = 0;
      attr_i(*node, "ds", ds_i);
      const auto* xq =
          reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0]));
      if (batch_attr(nb) && nb > 0) {
        note_activation_quant("block_q8_1_mmq(tc)");
        ok = quant::cuda::matmul_mmq_tc_dev(qweight(slot), xq, out, int(nb),
                                            int(ds_i));
        if (!ok) {
          note_activation_quant(mmq_activation(ds_i));
          ok = quant::cuda::matmul_mmq_q8_dev(qweight(slot), xq, out, int(nb));
        }
      } else {
        // Only the batched prefill form is dispatched here (the pass rewrites
        // nothing else); a node without one is a plan error, not a no-op.
        ok = false;
      }
      break;
    }
    case OpKind::QuantizedMatmulQ8: {
      // K-quant matmul against a pre-quantized activation: the decode path
      // (no `batch`) consumes a q8_1 (32-elem block) activation via gemv; the
      // prefill path (`batch` present) consumes a block_q8_1_mmq (128-elem
      // block) activation via the int8-tensor-core matmul. No internal
      // quantize; blocks_per_row / num_rows come from the weight.
      int64_t nb = 0;
      note_weight_quant(qweight(slot));
      int64_t vr = 0;
      // A `batch` node (a decode/verify step on the mmq matmul) takes the
      // batched mmq form below; only the batched gemv path is the verify form.
      if (verify_attr(vr) && !batch_attr(nb)) {
        // Verify: the row-invariant batched mmvq over k+1 positions (B2: the
        // batched kernel's per-position arithmetic is the single-column gemv's).
        // The bias/residual folds are elementwise epilogues here, which store
        // the same f32 values as the fused gemv epilogue.
        if (vr <= 0 || out_n % int(vr) != 0) { ok = false; break; }
        note_activation_quant("q8_1");
        const auto& qw = qweight(slot);
        const auto* xq = reinterpret_cast<const quant::cuda::BlockQ8_1*>(dev(in[0]));
        int64_t bias_slot = 0, add_idx = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const bool has_add = attr_i(*node, "add_input", add_idx);
        const std::span<const float> b =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        const float* add_p =
            has_add ? static_cast<const float*>(dev(in[add_idx])) : nullptr;
        // A type with the fused epilogue adds the bias and the residual in the
        // gemv's per-row write (same two f32 additions, same order, as the
        // separate kernels); other types keep the elementwise epilogues.
        const bool fused_ep =
            quant::cuda::gemv_bias_epilogue_supported(qw.type());
        // One projection over the step's rows: the batched mmvq (or the serial
        // ablation), then the elementwise epilogues it could not fold.
        auto run_rows = [&](const quant::QuantizedTensor& w,
                            std::span<const float> bias, const float* add,
                            float* y, int64_t rows_n) -> bool {
          const bool batch_on = spec_verify_batch_enabled();
          const bool bias_fused =
              batch_on && fused_ep && !bias.empty() &&
              bias.size() == size_t(rows_n);
          const bool add_fused = batch_on && fused_ep && add != nullptr;
          trace_family_call(batch_on ? "gemv_q8_1_batched_dev" : "gemv_q8_1_dev",
                            w, int(vr));
          bool r;
          if (batch_on) {
            r = quant::cuda::gemv_q8_1_batched_dev(
                w, xq, y, int(vr), bias_fused ? bias : std::span<const float>{},
                add_fused ? add : nullptr);
          } else {
            // Serial ablation: one decode gemv per query row (the activation
            // row is [cols/32] q8_1 blocks, the output row is rows_n floats).
            const int bpr = int(w.dims()[0] / 32);
            r = true;
            for (int64_t q = 0; q < vr && r; ++q)
              r = quant::cuda::gemv_q8_1_dev(w, xq + q * bpr, y + q * rows_n);
          }
          if (r && !bias.empty() && !bias_fused)
            r = nn::cuda::add_bias_dev(bias, y, y, int(int64_t(rows_n) * vr));
          if (r && add && !add_fused)
            r = nn::cuda::add_dev(add, y, y, int(int64_t(rows_n) * vr));
          return r;
        };
        // `s1_slot`/`s2_slot` (fuse_sibling_gemv_pass): the node merges two or
        // three projections over the step's activation. The batched sibling
        // kernel runs every member's rows and every position in one launch;
        // it takes the members' exact-[rows] biases but no residual, which the
        // pass leaves unmerged. Otherwise the members run as separate batched
        // launches in order — the unmerged plan's execution.
        int64_t s1_slot = 0, s2_slot = 0;
        const bool has_s1 = attr_i(*node, "s1_slot", s1_slot);
        if (has_s1 && node->outputs.size() >= 2) {
          const bool has_s2 =
              attr_i(*node, "s2_slot", s2_slot) && node->outputs.size() >= 3;
          const size_t members = has_s2 ? 3 : 2;
          const int64_t slots[3] = {slot_i, s1_slot, s2_slot};
          std::vector<quant::cuda::GemvSibling> sib;
          std::vector<std::span<const float>> biases;
          sib.reserve(members);
          biases.reserve(members);
          bool ready = true;
          int64_t rows[3] = {out_n / vr, 0, 0};
          for (size_t k = 0; k < members && ready; ++k) {
            const auto* td = graph_.find_tensor(node->outputs[k]);
            if (!td) { ready = false; break; }
            rows[k] = int64_t(td->size_bytes / sizeof(float)) / vr;
            int64_t bias_idx = 0;
            bool hb = false;
            if (k == 0) { bias_idx = bias_slot; hb = has_bias; }
            else if (k == 1) hb = attr_i(*node, "s1_bias_slot", bias_idx);
            else hb = attr_i(*node, "s2_bias_slot", bias_idx);
            const auto& w = qweight(static_cast<model::WeightSlot>(slots[k]));
            biases.push_back(hb ? fweight(static_cast<model::WeightSlot>(bias_idx))
                                : std::span<const float>{});
            float* yp = out;
            if (k > 0) {
              const uint64_t bytes = td->size_bytes;
              const uint64_t h = bytes ? device::acquire(bytes) : 0;
              if (!h) { ready = false; break; }
              sibling_outs.push_back({h, bytes});
              yp = dev_mut(h);
            }
            sib.push_back(quant::cuda::GemvSibling{&w, biases.back(), yp});
          }
          if (ready && !has_add && spec_verify_batch_enabled())
            for (const auto& member : sib)
              trace_family_call("gemv_q8_1_siblings_batched_dev",
                                *member.weight, int(vr), int(members));
          if (ready && !has_add && spec_verify_batch_enabled() &&
              quant::cuda::gemv_q8_1_siblings_batched_dev(sib, xq, int(vr))) {
            ok = true;
          } else if (ready) {
            ok = true;
            for (size_t k = 0; k < members && ok; ++k) {
              float* yp = k == 0 ? out : dev_mut(sibling_outs[k - 1].first);
              ok = run_rows(*sib[k].weight, biases[k],
                            k == 0 ? add_p : nullptr, yp, rows[k]);
            }
          } else {
            ok = false;
          }
          break;  // the node's outputs are all written by the branch above
        }
        ok = run_rows(qw, b, add_p, out, out_n / vr);
        break;
      }
      if (batch_attr(nb)) {
        int64_t ds_i = 0;
        attr_i(*node, "ds", ds_i);
        note_activation_quant(mmq_activation(ds_i));
        // The lm head of a grammar-constrained step: the compact rows are the
        // allowed vocabulary rows, in ascending id order, over the activation
        // the pass already quantized for the mmq.
        int64_t gather = 0;
        if (attr_i(*node, "gather", gather) && gather != 0) {
          if (!grammar_ids_ || out_n % int(nb) != 0) { ok = false; break; }
          ok = quant::cuda::matmul_mmq_q8_gather_dev(
              qweight(slot),
              reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0])),
              reinterpret_cast<const int32_t*>(uintptr_t(grammar_ids_.id)), out,
              int(nb), int(out_n / int(nb)));
          break;
        }
        // The decode epilogue folds (bias then residual) are added by the mmq
        // write-back: the values the separate AddBias/Add kernels stored.
        int64_t bias_slot = 0, add_idx = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const bool has_add = attr_i(*node, "add_input", add_idx);
        const std::span<const float> b =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        const float* add_p =
            has_add ? static_cast<const float*>(dev(in[add_idx])) : nullptr;
        // The node's `decomp` attribute is the plan's work decomposition for
        // this weight shape (set by the emitter from mmq_class_decomp); absent
        // or unrecognized leaves Auto, which the runtime resolves by the same
        // weight-shape policy. The attribute never depends on the batch: split-K
        // changes the summation order, so a choice that moved with the segment
        // length would break prefix-cache batch invariance.
        std::string_view decomp_s;
        quant::cuda::MmqDecomp decomp = quant::cuda::MmqDecomp::Auto;
        if (attr_s(*node, "decomp", decomp_s)) {
          if (decomp_s == "stream_k") decomp = quant::cuda::MmqDecomp::StreamK;
          else if (decomp_s == "tiled") decomp = quant::cuda::MmqDecomp::Tiled;
        }
        // `s1_slot`/`s2_slot` (fuse_sibling_gemv_pass's mmq form): the node
        // merges two or three mmq projections over the step's activation, and
        // one grouped launch runs every member's tiles. When the group is not
        // launchable (a format tuple this build does not instantiate, a row
        // count that does not fill whole tiles), the members run as separate
        // launches in order — the unmerged plan's execution.
        int64_t s1_slot = 0, s2_slot = 0;
        if (attr_i(*node, "s1_slot", s1_slot) && node->outputs.size() >= 2) {
          const bool has_s2 =
              attr_i(*node, "s2_slot", s2_slot) && node->outputs.size() >= 3;
          const size_t members = has_s2 ? 3 : 2;
          const int64_t slots[3] = {slot_i, s1_slot, s2_slot};
          std::vector<quant::cuda::MmqSibling> sib;
          std::vector<std::span<const float>> biases;
          sib.reserve(members);
          biases.reserve(members);
          bool ready = true;
          for (size_t k = 0; k < members && ready; ++k) {
            const auto* td = graph_.find_tensor(node->outputs[k]);
            if (!td) { ready = false; break; }
            int64_t bias_idx = 0, add_k = -1;
            bool hb = false;
            if (k == 0) {
              bias_idx = bias_slot;
              hb = has_bias;
              if (has_add) add_k = add_idx;
            } else if (k == 1) {
              hb = attr_i(*node, "s1_bias_slot", bias_idx);
              int64_t ai = 0;
              if (attr_i(*node, "s1_add_input", ai)) add_k = ai;
            } else {
              hb = attr_i(*node, "s2_bias_slot", bias_idx);
              int64_t ai = 0;
              if (attr_i(*node, "s2_add_input", ai)) add_k = ai;
            }
            const auto& w = qweight(static_cast<model::WeightSlot>(slots[k]));
            biases.push_back(hb ? fweight(static_cast<model::WeightSlot>(bias_idx))
                                : std::span<const float>{});
            float* yp = out;
            if (k > 0) {
              const uint64_t bytes = td->size_bytes;
              const uint64_t h = bytes ? device::acquire(bytes) : 0;
              if (!h) { ready = false; break; }
              sibling_outs.push_back({h, bytes});
              yp = dev_mut(h);
            }
            const float* add_kp =
                add_k >= 0 && add_k < int64_t(in.size())
                    ? static_cast<const float*>(dev(in[add_k]))
                    : nullptr;
            sib.push_back(quant::cuda::MmqSibling{&w, biases.back(), add_kp, yp});
          }
          if (ready)
            for (size_t k = 0; k < members; ++k)
              trace_family_call("matmul_mmq_q8_siblings_dev", *sib[k].weight,
                                int(nb), int(members));
          if (ready &&
              quant::cuda::matmul_mmq_q8_siblings_dev(
                  sib,
                  reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0])),
                  int(nb))) {
            ok = true;
          } else if (ready) {
            ok = true;
            for (size_t k = 0; k < members && ok; ++k) {
              float* yp = k == 0 ? out : dev_mut(sibling_outs[k - 1].first);
              ok = quant::cuda::matmul_mmq_q8_dev(
                  *sib[k].weight,
                  reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0])),
                  yp, int(nb), decomp, sib[k].bias, sib[k].add);
            }
          } else {
            ok = false;
          }
          break;  // the node's outputs are all written by the branch above
        }
        trace_family_call("matmul_mmq_q8_dev", qweight(slot), int(nb));
        ok = quant::cuda::matmul_mmq_q8_dev(
            qweight(slot),
            reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0])), out,
            int(nb), decomp, b, add_p);
      } else {
        note_activation_quant("q8_1");
        const auto* xq = reinterpret_cast<const quant::cuda::BlockQ8_1*>(dev(in[0]));
        int64_t gather = 0;
        if (attr_i(*node, "gather", gather) && gather != 0) {
          // The lm head of a grammar-constrained step (gemv family): the
          // single position's compact logits over the allowed rows.
          if (!grammar_ids_) { ok = false; break; }
          ok = quant::cuda::gemv_q8_1_gather_dev(
              qweight(slot), xq,
              reinterpret_cast<const int32_t*>(uintptr_t(grammar_ids_.id)), out,
              out_n);
          break;
        }
        const auto& qw = qweight(slot);
        // `bias_slot` is set by fuse_bias_into_gemv_pass: the projection's bias
        // (a bound [rows] model weight) was folded into this matmul node by
        // dropping the AddBias node that followed it. `add_input` is set by
        // fuse_residual_add_into_gemv_pass: the residual of `Add(proj, residual)`
        // became this matmul's second activation input when the Add node was
        // dropped. The gemv epilogue adds both to the row's reduced sum (bias
        // first, then the residual) — bit-identical to the separate kernels it
        // replaces, since both add to the stored f32 output in that order. A type
        // without the epilogue runs the gemv and then the plain elementwise
        // kernels over the output (same values, more launches).
        int64_t bias_slot = 0, add_idx = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const bool has_add = attr_i(*node, "add_input", add_idx);
        // The epilogue adds one bias element per output row; a bias that is
        // shorter than the row (the AddBias broadcast form) goes through the
        // separate kernel, which reproduces add_bias's i % bias_n indexing.
        const std::span<const float> b =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        // One projection: the gemv with whatever epilogue its type supports,
        // then the elementwise kernels for a bias/residual it could not take
        // (same values, more launches).
        auto run_one = [&](const quant::QuantizedTensor& w,
                           std::span<const float> bias, const float* add_p,
                           float* y, int n) -> bool {
          const bool ep = quant::cuda::gemv_bias_epilogue_supported(w.type());
          const bool bias_fused = !bias.empty() && bias.size() == size_t(n) && ep;
          const bool add_fused = add_p != nullptr && ep;
          trace_family_call("gemv_q8_1_dev", w, 1);
          bool r = quant::cuda::gemv_q8_1_dev(
              w, xq, y, bias_fused ? bias : std::span<const float>{},
              add_fused ? add_p : nullptr);
          if (r && !bias.empty() && !bias_fused)
            r = nn::cuda::add_bias_dev(bias, y, y, n);
          if (r && add_p && !add_fused) r = nn::cuda::add_dev(add_p, y, y, n);
          return r;
        };
        const float* add_p = has_add ? static_cast<const float*>(dev(in[add_idx]))
                                     : nullptr;
        // `s1_slot`/`s2_slot` are set by fuse_sibling_gemv_pass: this node is
        // the merged form of two or three projections that read the same
        // activation (the q/k/v trio, the gate/up pair), one output each. They
        // run as one launch — bit-identical per row — when the merged kernel
        // takes them; otherwise the members run as separate launches in order,
        // which is exactly what the unmerged plan did.
        int64_t s1_slot = 0, s2_slot = 0;
        const bool has_s1 = attr_i(*node, "s1_slot", s1_slot);
        if (has_s1 && node->outputs.size() >= 2) {
          const bool has_s2 =
              attr_i(*node, "s2_slot", s2_slot) && node->outputs.size() >= 3;
          const size_t members = has_s2 ? 3 : 2;
          const int64_t slots[3] = {slot_i, s1_slot, s2_slot};
          std::vector<quant::cuda::GemvSibling> sib;
          std::vector<std::span<const float>> biases;
          sib.reserve(members);
          biases.reserve(members);
          bool ready = true;
          int rows[3] = {out_n, 0, 0};
          for (size_t k = 0; k < members && ready; ++k) {
            const auto* td = graph_.find_tensor(node->outputs[k]);
            if (!td) { ready = false; break; }
            rows[k] = int(td->size_bytes / sizeof(float));
            int64_t bias_idx = 0;
            bool hb = false;
            if (k == 0) { bias_idx = bias_slot; hb = has_bias; }
            else if (k == 1) hb = attr_i(*node, "s1_bias_slot", bias_idx);
            else hb = attr_i(*node, "s2_bias_slot", bias_idx);
            const auto& w = qweight(static_cast<model::WeightSlot>(slots[k]));
            biases.push_back(hb ? fweight(static_cast<model::WeightSlot>(bias_idx))
                                : std::span<const float>{});
            float* yp = out;
            if (k > 0) {
              const uint64_t bytes = td->size_bytes;
              const uint64_t h = bytes ? device::acquire(bytes) : 0;
              if (!h) { ready = false; break; }
              sibling_outs.push_back({h, bytes});
              yp = dev_mut(h);
            }
            sib.push_back(quant::cuda::GemvSibling{&w, biases.back(), yp});
          }
          if (ready)
            for (const auto& member : sib)
              trace_family_call("gemv_q8_1_siblings_dev", *member.weight, 1,
                                int(members));
          if (ready && quant::cuda::gemv_q8_1_siblings_dev(sib, xq)) {
            ok = true;
          } else if (ready) {
            ok = true;
            for (size_t k = 0; k < members && ok; ++k) {
              float* yp = k == 0 ? out : dev_mut(sibling_outs[k - 1].first);
              ok = run_one(*sib[k].weight, biases[k],
                           k == 0 ? add_p : nullptr, yp, rows[k]);
            }
          } else {
            ok = false;
          }
          break;  // the node's outputs are all written by the branch above
        }
        ok = run_one(qw, b, add_p, out, out_n);
      }
      break;
    }
    case OpKind::RmsNormQuantize: {
      // rms_norm + quantize fused (T3): the norm weight is keyed by `slot`
      // (AttnNorm / FfnNorm / OutputNorm); the output buffer holds only the
      // quantized activation. The decode path (no `batch`) emits a q8_1
      // (32-elem block) activation — its element count is the f32 input's, not
      // the (smaller) output buffer's; the prefill path (`batch` + `dim` +
      // `ds`) emits a block_q8_1_mmq (128-elem block, D4/DS4 scales) activation.
      int64_t nb = 0, dim_i = 0, ds_i = 0;
      int64_t vr = 0;
      // A `batch` node (a decode/verify step on the mmq matmul) takes the
      // batched mmq form below; only the per-row q8_1 form is the verify form.
      if (verify_attr(vr) && !batch_attr(nb)) {
        // Verify: one decode norm+quantize per row into that row's contiguous
        // q8_1 blocks, so the following batched mmvq reads [rows, cols/32].
        if (vr <= 0) { ok = false; break; }
        note_activation_quant("q8_1");
        const int row = int((in[0].device.size_bytes / sizeof(float)) / vr);
        if (row <= 0 || row % 32 != 0) { ok = false; break; }
        auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
        ok = quant::cuda::rms_norm_quantize_q8_1_dev(
            fweight(slot), dev(in[0]), eps, yq, row, int(vr));
        break;
      }
      if (batch_attr(nb)) {
        attr_i(*node, "dim", dim_i);
        attr_i(*node, "ds", ds_i);
        note_activation_quant(mmq_activation(ds_i));
        ok = quant::cuda::rms_norm_quantize_mmq_q8_1_dev(
            fweight(slot), dev(in[0]), eps,
            reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out), int(dim_i), int(nb),
            int(ds_i));
      } else {
        note_activation_quant("q8_1");
        const int n = int(in[0].device.size_bytes / sizeof(float));
        ok = quant::cuda::rms_norm_quantize_q8_1_dev(
            fweight(slot), dev(in[0]), eps,
            reinterpret_cast<quant::cuda::BlockQ8_1*>(out), n);
      }
      break;
    }
    case OpKind::FusedRegion: {
      // A glue region the compiler lowered to a device kernel (Stage 5,
      // FuseGlueRegionsPass). The region's name is the node's `fused_region`
      // string attribute; the node's operands/attributes are the ones the op it
      // replaced carried, so the same dispatch information is read here.
      //
      // rms_norm_quantize_q8_1 is the decode (rms_norm -> q8_1) region: one
      // row, one 1024-thread block, `slot` naming the norm weight. The generated
      // kernel is byte-identical to quant::cuda::rms_norm_quantize_q8_1_dev, so
      // that call is also the fallback if the kernel cannot be compiled or
      // loaded (a missing/corrupt cache and no MLIR in this process).
      std::string_view region;
      if (!attr_s(*node, "fused_region", region)) {
        ok = false;
        break;
      }
      if (region == "gate_up_act_q8_1") {
        // CLO Level 2: one mega-kernel produces quantize_q8_1(act(gate) * up)
        // directly from the q8_1 activation, without the f32 gate/up
        // intermediates. `slot` is the gate weight and `s1_slot` the up
        // weight; `act` is "silu" or "gelu". When the fused kernel declines
        // (type or shape outside its support), the exact unfused sequence
        // runs: the sibling gemv into two f32 scratch buffers followed by the
        // activation-mul-quantize kernel.
        int64_t s1_slot = 0;
        std::string_view act_name;
        if (!attr_i(*node, "s1_slot", s1_slot) ||
            !attr_s(*node, "act", act_name)) {
          ok = false;
          break;
        }
        int64_t nb = 0;
        if (batch_attr(nb)) {
          // Batched MMQ form (decode/verify): gate/up are the two projections
          // of the merged sibling node, the activation is block_q8_1_mmq and
          // the result is block_q8_1_mmq with layout `ds`.
          int64_t dim_i = 0, ds_i = 0;
          if (nb <= 0 || nb > 8 || !attr_i(*node, "dim", dim_i) ||
              !attr_i(*node, "ds", ds_i) || ds_i < 0 || ds_i > 1) {
            ok = false;
            break;
          }
          const auto& gate_w = qweight(slot);
          const auto& up_w = qweight(static_cast<model::WeightSlot>(s1_slot));
          if (gate_w.dims().size() != 2 ||
              gate_w.dims()[1] != uint64_t(dim_i)) {
            ok = false;
            break;
          }
          note_weight_quant(gate_w);
          note_activation_quant(mmq_activation(ds_i));
          const bool is_gelu = act_name == "gelu";
          const auto* xq =
              reinterpret_cast<const quant::cuda::BlockQ8_1Mmq*>(dev(in[0]));
          auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out);
          ok = quant::cuda::fused_gate_up_act_mmq_q8_1_dev(
              gate_w, up_w, xq, yq, int(nb), int(ds_i), is_gelu);
          if (!ok) {
            // Exact unfused fallback: the two MMQ matmuls into f32 scratch,
            // then the batched activation-mul-quantize kernel.
            if (gate_w.dims().size() != 2 || up_w.dims().size() != 2 ||
                gate_w.dims()[0] != up_w.dims()[0] ||
                gate_w.dims()[1] != up_w.dims()[1]) {
              ok = false;
              break;
            }
            const uint64_t cols = gate_w.dims()[0];
            const uint64_t rows = gate_w.dims()[1];
            if (cols == 0 || cols % 256 != 0 || rows == 0 ||
                rows % 128 != 0 || cols > uint64_t(INT_MAX) ||
                rows > uint64_t(INT_MAX)) {
              ok = false;
              break;
            }
            const uint64_t tmp_bytes = rows * uint64_t(nb) * sizeof(float);
            const uint64_t tg = device::acquire(tmp_bytes);
            const uint64_t tu = device::acquire(tmp_bytes);
            if (!tg || !tu) {
              if (tg) device::release(tg, tmp_bytes);
              if (tu) device::release(tu, tmp_bytes);
              ok = false;
              break;
            }
            float* gp = dev_mut(tg);
            float* up = dev_mut(tu);
            ok = quant::cuda::matmul_mmq_q8_dev(
                     gate_w, xq, gp, int(nb), quant::cuda::MmqDecomp::Auto) &&
                 quant::cuda::matmul_mmq_q8_dev(
                     up_w, xq, up, int(nb), quant::cuda::MmqDecomp::Auto);
            if (ok) {
              ok = is_gelu
                       ? quant::cuda::gelu_mul_quantize_mmq_q8_1_dev(
                             gp, up, yq, int(rows), int(nb), int(ds_i))
                       : quant::cuda::silu_mul_quantize_mmq_q8_1_dev(
                             gp, up, yq, int(rows), int(nb), int(ds_i));
            }
            device::release(tg, tmp_bytes);
            device::release(tu, tmp_bytes);
          }
          break;
        }
        int64_t vr = 0;
        const int npos = (verify_attr(vr) && vr > 0) ? int(vr) : 1;
        note_activation_quant("q8_1");
        int64_t bias_slot = 0, s1_bias_slot = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const bool has_s1_bias = attr_i(*node, "s1_bias_slot", s1_bias_slot);
        const std::span<const float> gb =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        const std::span<const float> ub =
            has_s1_bias
                ? fweight(static_cast<model::WeightSlot>(s1_bias_slot))
                : std::span<const float>{};
        const auto& gate_w = qweight(slot);
        const auto& up_w = qweight(static_cast<model::WeightSlot>(s1_slot));
        const bool is_gelu = act_name == "gelu";
        const auto* xq =
            reinterpret_cast<const quant::cuda::BlockQ8_1*>(dev(in[0]));
        auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
        ok = quant::cuda::fused_gate_up_act_q8_1_dev(gate_w, gb, up_w, ub, xq,
                                                     yq, npos, is_gelu);
        if (!ok) {
          const uint64_t rows = gate_w.dims()[1];
          const uint64_t cols = gate_w.dims()[0];
          if (rows == 0 || cols % 32 != 0 || rows > uint64_t(INT_MAX)) {
            ok = false;
            break;
          }
          const uint64_t tmp_bytes = rows * uint64_t(npos) * sizeof(float);
          const uint64_t tg = device::acquire(tmp_bytes);
          const uint64_t tu = device::acquire(tmp_bytes);
          if (!tg || !tu) {
            if (tg) device::release(tg, tmp_bytes);
            if (tu) device::release(tu, tmp_bytes);
            ok = false;
            break;
          }
          float* gp = dev_mut(tg);
          float* up = dev_mut(tu);
          quant::cuda::GemvSibling sib[2] = {
              quant::cuda::GemvSibling{&gate_w, gb, gp},
              quant::cuda::GemvSibling{&up_w, ub, up}};
          if (npos == 1)
            ok = quant::cuda::gemv_q8_1_siblings_dev(sib, xq);
          else
            ok = quant::cuda::gemv_q8_1_siblings_batched_dev(sib, xq, npos);
          if (ok) {
            ok = is_gelu
                     ? quant::cuda::gelu_mul_quantize_q8_1_dev(
                           gp, up, yq, int(rows), npos)
                     : quant::cuda::silu_mul_quantize_q8_1_dev(
                           gp, up, yq, int(rows), npos);
          }
          device::release(tg, tmp_bytes);
          device::release(tu, tmp_bytes);
        }
        break;
      }
      if (region == "proj_residual_norm_q8_1") {
        // CLO Level 3 cross-layer epilogue: one launch writes both the
        // projection + residual stream (outputs[1], f32 y) and the next
        // rms_norm + q8_1 quantize over it (outputs[0], q8_1 yq). `slot` is
        // the projection weight, `norm_slot` the norm weight, `bias_slot` (if
        // present) the projection bias, `add_input` the residual operand.
        // When the fused kernel declines (type/shape outside its support), the
        // exact unfused sequence runs: gemv (+bias, +residual) into y, then
        // rms_norm_quantize_q8_1 into yq.
        int64_t add_idx = 0, norm_slot = 0;
        const auto& qw = qweight(slot);
        if (!attr_i(*node, "add_input", add_idx) ||
            !attr_i(*node, "norm_slot", norm_slot) ||
            qw.dims().size() != 2 || node->outputs.size() < 2 ||
            add_idx <= 0 || size_t(add_idx) >= in.size()) {
          ok = false;
          break;
        }
        const uint64_t rows64 = qw.dims()[1];
        if (rows64 == 0 || rows64 > uint64_t(INT_MAX)) {
          ok = false;
          break;
        }
        const int rows = int(rows64);
        // The batched MMQ decode form carries `batch` plus the norm's
        // `norm_dim`/`norm_ds`; the legacy GEMV form carries neither.
        int64_t nb = 0;
        const bool mmq = batch_attr(nb);
        int64_t norm_dim = 0, norm_ds = 0;
        if (mmq) {
          if (nb <= 0 || !attr_i(*node, "norm_dim", norm_dim) ||
              !attr_i(*node, "norm_ds", norm_ds) || norm_dim <= 0 ||
              (norm_dim & 127) != 0 || uint64_t(norm_dim) != rows64 ||
              norm_ds < 0 || norm_ds > 1) {
            ok = false;
            break;
          }
        }
        const auto* res_td = graph_.find_tensor(node->outputs[1]);
        if (!res_td) {
          ok = false;
          break;
        }
        extra_bytes = res_td->dynamic_stride_bytes != 0
                          ? res_td->dynamic_stride_bytes * segment_extent_ +
                                res_td->dynamic_base_bytes
                          : res_td->size_bytes;
        extra_alloc = res_td->dynamic_stride_bytes != 0 ? res_td->size_bytes
                                                        : extra_bytes;
        const uint64_t need_bytes =
            rows64 * (mmq ? uint64_t(nb) : 1u) * sizeof(float);
        if (extra_bytes < need_bytes) {
          ok = false;
          break;
        }
        extra_handle = device::acquire(extra_alloc);
        if (!extra_handle) {
          ok = false;
          break;
        }
        float* yp = dev_mut(extra_handle);
        const float* add_p = dev(in[size_t(add_idx)]);
        // The norm weight is taken from `norm_layer` when present: a down_proj
        // fusion merges the next layer's AttnNorm, whose layer differs from
        // the projection's.
        int64_t norm_layer = 0;
        const bool has_norm_layer = attr_i(*node, "norm_layer", norm_layer);
        const std::span<const float> norm_w =
            has_norm_layer
                ? fweight_at(static_cast<model::WeightSlot>(norm_slot),
                             norm_layer)
                : fweight(static_cast<model::WeightSlot>(norm_slot));
        int64_t bias_slot = 0;
        const bool has_bias = attr_i(*node, "bias_slot", bias_slot);
        const std::span<const float> b =
            has_bias ? fweight(static_cast<model::WeightSlot>(bias_slot))
                     : std::span<const float>{};
        note_weight_quant(qw);
        if (mmq) {
          auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out);
          const float* xp = dev(in[0]);
          note_activation_quant(mmq_activation(norm_ds));
          ok = false;
          if (nb == 1) {
            ok = quant::cuda::fused_proj_residual_norm_mmq_q8_1_dev(
                qw, b, add_p, norm_w, eps, xp, yp, yq, int(norm_dim),
                int(norm_ds));
          }
          if (!ok) {
            ok = quant::cuda::matmul_mmq_dev(qw, xp, yp, int(nb), b, add_p);
            if (ok)
              ok = quant::cuda::rms_norm_quantize_mmq_q8_1_dev(
                  norm_w, yp, eps, yq, int(norm_dim), int(nb), int(norm_ds));
          }
          break;
        }
        auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
        const auto* xq =
            reinterpret_cast<const quant::cuda::BlockQ8_1*>(dev(in[0]));
        note_activation_quant("q8_1");
        ok = quant::cuda::fused_proj_residual_norm_q8_1_dev(
            qw, b, add_p, norm_w, eps, xq, yp, yq);
        if (!ok) {
          const bool ep =
              quant::cuda::gemv_bias_epilogue_supported(qw.type());
          const bool bias_fused = !b.empty() && b.size() == size_t(rows) && ep;
          trace_family_call("gemv_q8_1_dev", qw, 1);
          ok = quant::cuda::gemv_q8_1_dev(
              qw, xq, yp, bias_fused ? b : std::span<const float>{},
              ep ? add_p : nullptr);
          if (ok && !b.empty() && !bias_fused)
            ok = nn::cuda::add_bias_dev(b, yp, yp, rows);
          if (ok && !ep) ok = nn::cuda::add_dev(add_p, yp, yp, rows);
          if (ok)
            ok = quant::cuda::rms_norm_quantize_q8_1_dev(norm_w, yp, eps, yq,
                                                         rows);
        }
        break;
      }
      if (region == "rms_norm_quantize_q8_1") {
        note_activation_quant("q8_1");
        const std::span<const float> w = fweight(slot);
        const void* wd =
            w.empty()
                ? nullptr
                : quant::cuda::upload_bytes_cached(w.data(),
                                                   w.size() * sizeof(float));
        if (!w.empty() && wd == nullptr) {
          ok = false;
          break;
        }
        // The generated kernel's ABI: (x, w, y, n, eps), one block per row.
        auto run_row = [&](const float* xp, quant::cuda::BlockQ8_1* yp,
                           int n, bool use_glue) {
          if (use_glue) {
            void* xarg = const_cast<float*>(xp);
            void* warg = const_cast<void*>(wd);
            void* yarg = yp;
            int narg = n;
            float earg = eps;
            void* args[] = {&xarg, &warg, &yarg, &narg, &earg};
            if (glue::launch(region, args, 1, compiler::kGlueBlockThreads,
                             compiler::kGlueDynamicSharedBytes))
              return true;
          }
          // The generated kernel is byte-identical to the hand kernel, which is
          // also the fallback when it cannot be compiled or loaded.
          return quant::cuda::rms_norm_quantize_q8_1_dev(w, xp, eps, yp, n);
        };
        int64_t vr = 0;
        if (verify_attr(vr) && vr > 0) {
          // Verify: one launch, grid.y over the rows, into each row's
          // contiguous q8_1 blocks. The generated kernel is byte-identical to
          // the hand kernel, so the hand kernel's multi-row form (the same
          // per-row block) is the row-invariant launch.
          const int row = int((in[0].device.size_bytes / sizeof(float)) / vr);
          auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
          if (row <= 0 || row % 32 != 0) { ok = false; break; }
          ok = quant::cuda::rms_norm_quantize_q8_1_dev(w, dev(in[0]), eps, yq,
                                                       row, int(vr));
          break;
        }
        ok = run_row(dev(in[0]), reinterpret_cast<quant::cuda::BlockQ8_1*>(out),
                     int(in[0].device.size_bytes / sizeof(float)), true);
        break;
      }
      if (region == "add_rms_norm_quantize_mmq_q8_1") {
        // Prefill residual add + batched norm + mmq quantize (Stage 5b):
        // outputs are {mmq q8_1 activation, residual sum}. The sum is a real
        // graph tensor — the next layer's residual add reads it — so the fused
        // node keeps it as its second output and the kernel writes it.
        int64_t nb = 0, dim_i = 0, ds_i = 0;
        if (!batch_attr(nb) || !attr_i(*node, "dim", dim_i) ||
            !attr_i(*node, "ds", ds_i) || node->outputs.size() < 2) {
          ok = false;
          break;
        }
        note_activation_quant(mmq_activation(ds_i));
        const std::span<const float> w = fweight(slot);
        const void* wd =
            w.empty()
                ? nullptr
                : quant::cuda::upload_bytes_cached(w.data(),
                                                   w.size() * sizeof(float));
        if (!w.empty() && wd == nullptr) {
          ok = false;
          break;
        }
        const auto* res_td = graph_.find_tensor(node->outputs[1]);
        if (!res_td) {
          ok = false;
          break;
        }
        extra_bytes = res_td->dynamic_stride_bytes != 0
                          ? res_td->dynamic_stride_bytes * segment_extent_ +
                                res_td->dynamic_base_bytes
                          : res_td->size_bytes;
        // Sized at the plan's extent, like the first output above.
        extra_alloc = res_td->dynamic_stride_bytes != 0 ? res_td->size_bytes
                                                        : extra_bytes;
        extra_handle = device::acquire(extra_alloc);
        if (!extra_handle) {
          ok = false;
          break;
        }
        float* resp = dev_mut(extra_handle);
        // The generated kernel's ABI: (a, b, w, y, res, dim, n, ds, eps), one
        // block per token.
        void* aarg = const_cast<float*>(dev(in[0]));
        void* barg = const_cast<float*>(dev(in[1]));
        void* warg = const_cast<void*>(wd);
        void* yarg = out;
        void* rarg = resp;
        int dimarg = int(dim_i);
        int nbarg = int(nb);
        int dsarg = int(ds_i);
        float earg = eps;
        void* args[] = {&aarg,  &barg, &warg,  &yarg,     &rarg,
                        &dimarg, &nbarg, &dsarg, &earg};
        ok = glue::launch(region, args, int(nb),
                          compiler::kAddRmsNormBlockThreads,
                          compiler::kAddRmsNormSharedBytes);
        if (!ok) {
          ok = nn::cuda::add_dev(dev(in[0]), dev(in[1]), resp,
                                 int(nb * dim_i));
          if (ok)
            ok = quant::cuda::rms_norm_quantize_mmq_q8_1_dev(
                w, resp, eps,
                reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out), int(dim_i),
                int(nb), int(ds_i));
        }
        break;
      }
      if (region == "rms_norm_add") {
        // Prefill norm + residual add (Stage 5c): one result, the residual
        // stream with the normalized row added. Operands are (x, residual);
        // `slot` and `dim` come from the norm the region replaced.
        int64_t nb = 0, dim_i = 0;
        if (!batch_attr(nb) || !attr_i(*node, "dim", dim_i) || nb <= 0 ||
            dim_i <= 0) {
          ok = false;
          break;
        }
        const std::span<const float> w = fweight(slot);
        const void* wd =
            w.empty()
                ? nullptr
                : quant::cuda::upload_bytes_cached(w.data(),
                                                   w.size() * sizeof(float));
        if (w.empty() || wd == nullptr) {
          ok = false;
          break;
        }
        // The epilogue factor of the scalar scale a single-reader chain ran
        // after the region (FoldScaleIntoGluePass); 1.0f when there was none.
        double epi_scale = 1.0;
        attr_f(*node, "epilogue_scale", epi_scale);
        const float sarg = float(epi_scale);
        // The generated kernel's ABI: (x, r, w, y, dim, eps, scale), one block
        // per row.
        void* xarg = const_cast<float*>(dev(in[0]));
        void* rarg = const_cast<float*>(dev(in[1]));
        void* warg = const_cast<void*>(wd);
        void* yarg = out;
        int dimarg = int(dim_i);
        float earg = eps;
        float farg = sarg;
        void* args[] = {&xarg, &rarg, &warg, &yarg, &dimarg, &earg, &farg};
        ok = glue::launch(region, args, int(nb),
                          compiler::kRmsNormAddBlockThreads,
                          compiler::kRmsNormAddSharedBytes);
        if (!ok) {
          // The reference pair: norm into a scratch row set, then add, then the
          // scale the region folded.
          const uint64_t tmp = device::acquire(out_bytes);
          if (!tmp) {
            ok = false;
            break;
          }
          ok = nn::cuda::rms_norm_heads_dev(w, dev(in[0]), eps, dev_mut(tmp),
                                            int(dim_i), int(nb));
          if (ok)
            ok = nn::cuda::add_dev(dev(in[1]), dev_mut(tmp), out,
                                   int(nb * dim_i));
          if (ok && sarg != 1.0f)
            ok = nn::cuda::scale_dev(out, sarg, out, out_n);
          device::release(tmp, out_bytes);
        }
        break;
      }
      if (region == "slice_scale") {
        // The PLE column extraction (Stage 5e): a strided row slice and the
        // scale that follows it in one generated kernel. The node carries the
        // slice's offset/length/stride and the scale factor. One thread per
        // output element; the fallback is the reference pair (slice into a
        // scratch row set, then scale into the output).
        int64_t offset_i = 0, length_i = 0, stride_i = 0;
        double scale_d = 1.0;
        if (!attr_i(*node, "offset", offset_i) ||
            !attr_i(*node, "length", length_i) ||
            !attr_i(*node, "stride", stride_i) || length_i <= 0 ||
            stride_i <= 0 || !attr_f(*node, "scale", scale_d)) {
          ok = false;
          break;
        }
        const int len = int(length_i);
        if (out_n <= 0 || out_n % len != 0) {
          ok = false;
          break;
        }
        const int rows = out_n / len;
        // The generated kernel's ABI: (x, y, rows, length, offset, stride,
        // scale), one thread per output element.
        void* xarg = const_cast<float*>(dev(in[0]));
        void* yarg = out;
        int rowsarg = rows;
        int lenarg = len;
        int offarg = int(offset_i);
        int stridearg = int(stride_i);
        float sarg = float(scale_d);
        void* args[] = {&xarg,    &yarg,    &rowsarg, &lenarg,
                        &offarg,  &stridearg, &sarg};
        const int grid = (out_n + compiler::kSliceScaleBlockThreads - 1) /
                         compiler::kSliceScaleBlockThreads;
        ok = glue::launch(region, args, grid,
                          compiler::kSliceScaleBlockThreads, 0);
        if (!ok) {
          const uint64_t tmp = device::acquire(out_bytes);
          if (!tmp) {
            ok = false;
            break;
          }
          ok = nn::cuda::slice_strided_dev(dev(in[0]), dev_mut(tmp), rows, len,
                                           int(offset_i), int(stride_i));
          if (ok)
            ok = nn::cuda::scale_dev(dev_mut(tmp), float(scale_d), out, out_n);
          device::release(tmp, out_bytes);
        }
        break;
      }
      if (region == "gelu_mul") {
        // The gated activation (Stage 5f): gelu_fp16(gate) * up in one generated
        // kernel. Operands are (gate, up); one element per thread. The fallback
        // is the reference pair through a scratch row set.
        if (in.size() < 2 || out_n <= 0) {
          ok = false;
          break;
        }
        // The generated kernel's ABI: (gate, up, y, n).
        void* garg = const_cast<float*>(dev(in[0]));
        void* uarg = const_cast<float*>(dev(in[1]));
        void* yarg = out;
        int narg = out_n;
        void* args[] = {&garg, &uarg, &yarg, &narg};
        const int grid = (out_n + compiler::kGeluMulBlockThreads - 1) /
                         compiler::kGeluMulBlockThreads;
        ok = glue::launch(region, args, grid,
                          compiler::kGeluMulBlockThreads, 0);
        if (!ok) {
          const uint64_t tmp = device::acquire(out_bytes);
          if (!tmp) {
            ok = false;
            break;
          }
          ok = nn::cuda::gelu_fp16_dev(dev(in[0]), dev_mut(tmp), out_n);
          if (ok)
            ok = nn::cuda::mul_dev(dev_mut(tmp), dev(in[1]), out, out_n);
          device::release(tmp, out_bytes);
        }
        break;
      }
      if (region == "silu_mul") {
        // The SwiGLU form of the gated activation: silu(gate) * up in one
        // generated kernel. Same operands and geometry as gelu_mul; the
        // fallback is silu_kernel then mul_kernel through a scratch row set.
        if (in.size() < 2 || out_n <= 0) {
          ok = false;
          break;
        }
        // The generated kernel's ABI: (gate, up, y, n).
        void* garg = const_cast<float*>(dev(in[0]));
        void* uarg = const_cast<float*>(dev(in[1]));
        void* yarg = out;
        int narg = out_n;
        void* args[] = {&garg, &uarg, &yarg, &narg};
        const int grid = (out_n + compiler::kSiluMulBlockThreads - 1) /
                         compiler::kSiluMulBlockThreads;
        ok = glue::launch(region, args, grid,
                          compiler::kSiluMulBlockThreads, 0);
        if (!ok) {
          const uint64_t tmp = device::acquire(out_bytes);
          if (!tmp) {
            ok = false;
            break;
          }
          ok = nn::cuda::silu_dev(dev(in[0]), dev_mut(tmp), out_n);
          if (ok)
            ok = nn::cuda::mul_dev(dev_mut(tmp), dev(in[1]), out, out_n);
          device::release(tmp, out_bytes);
        }
        break;
      }
      if (region == "heads_norm_rope_cast") {
        // Attention prep (Stage 5d): per-head RMS-norm, NeoX RoPE on the Q/K
        // chains, fp16 rounding on the K/V chains, in one kernel. The norm
        // carries layer/slot (and `batch` in prefill); `rope`/`cast` say which
        // chain this is. One 256-thread block per head: the head count is the
        // region node's element count / head_dim.
        int64_t rope_i = 0, cast_i = 0, kv_store = 0, nb = 1;
        attr_i(*node, "rope", rope_i);
        attr_i(*node, "cast", cast_i);
        // A partial-rope model (rot_dims != 0) rotates only the leading values
        // of each head; the generated kernel rotates whole heads, so such a
        // chain runs the reference path below.
        int64_t rot_dims = 0;
        attr_i(*node, "rot_dims", rot_dims);
        // Stage 6d: a KV layer's K/V prep region stores its own output row into
        // that layer's cache (kv_store 1 = K, 2 = V); the attention node it
        // feeds is marked `kv_appended` and skips its kv_append launches.
        attr_i(*node, "kv_store", kv_store);
        KvCacheDev* kv = nullptr;
        int kv_slots = 0, kv_row = 0;
        float* kv_dst = nullptr;
        if (kv_store != 0) {
          if (layer < 0 || size_t(layer) >= caches_->size() ||
              !(*caches_)[layer].k_buf || !(*caches_)[layer].v_buf) {
            ok = false;
            break;
          }
          kv = &(*caches_)[layer];
          kv_slots = int(kv->n_slots);
          kv_row = int(kv->n_heads_kv * kv->head_dim);
          kv_dst = dev_mut(kv_store == 1 ? kv->k_buf.id : kv->v_buf.id);
          if (kv_slots <= 0 || kv_row <= 0 || kv_dst == nullptr) {
            ok = false;
            break;
          }
        }
        int64_t vr = 0;
        if (verify_attr(vr)) {
          // Verify: the rows are positions; heads_per_pos = heads/rows, which
          // is exactly the decode chain's head count, and the batched rope
          // computes pos+i from the row index (same per-row arithmetic).
          if (vr <= 0) { ok = false; break; }
          nb = vr;
          if (kv_store != 0) { ok = false; break; }  // per-row append is attn's
        } else if (!batch_attr(nb)) {
          nb = 1;
        }
        const int dim = int(lc.head_dim);
        const int heads = dim > 0 ? out_n / dim : 0;
        if (dim <= 0 || (dim & 1) != 0 || heads <= 0 || out_n % dim != 0 ||
            nb <= 0 || heads % int(nb) != 0) {
          // Malformed for the reference chain too (RoPE pairs and the batched
          // launch both need these): fail rather than write a wrong buffer.
          ok = false;
          break;
        }
        const int hpp = heads / int(nb);
        const std::span<const float> w = fweight(slot);
        const std::span<const float> ff =
            rope_i != 0 && lc.attention == model::AttentionKind::Global
                ? model_->weights.rope_freqs
                : std::span<const float>{};
        // The reference chain: norm, then in-place rope (batched when the
        // launch covers more than one position), then the fp16 rounding.
        auto reference = [&]() {
          ok = nn::cuda::rms_norm_heads_dev(w, dev(in[0]), eps, out, dim,
                                            heads);
          if (ok && rope_i != 0) {
            ok = nb == 1
                     ? nn::cuda::rope_neox_heads_dev_pos(
                           out, dim, heads,
                           reinterpret_cast<const uint64_t*>(pos_slot()),
                           lc.rope_base, 1.0f, ff, uint64_t(rot_dims),
                           model_->weights.rope_mscale)
                     : nn::cuda::rope_neox_heads_batched_dev_pos(
                           out, dim, hpp, int(nb),
                           reinterpret_cast<const uint64_t*>(pos_slot()),
                           lc.rope_base, 1.0f, ff, uint64_t(rot_dims),
                           model_->weights.rope_mscale);
          }
          if (ok && cast_i != 0) ok = nn::cuda::cast_fp16_dev(out, out_n);
          // A cache-writing chain appends here too, so the fallback leaves the
          // cache exactly as the generated kernel would have. kv_append writes
          // both destinations; passing the one buffer for both is how a
          // single-buffer append runs through the existing kernel.
          if (ok && kv_store != 0 && !kv_write_suppressed_) {
            ok = nn::cuda::kv_append_dev(
                kv_dst, kv_dst, out, out,
                reinterpret_cast<const uint64_t*>(pos_slot()), kv->n_slots,
                kv_row, 0, kv->f16(), kv->q8(), int(kv->head_dim));
          }
        };
        // The region is an optimization: a head wider than its shared stage
        // falls back to the reference chain (Gemma's global layers are 512,
        // its local layers 256; the region covers both).
        if (dim > compiler::kHeadsNormRopeCastMaxHeadDim || rot_dims != 0) {
          reference();
          break;
        }
        // A q8 cache has no generated store variant (the store is per element,
        // the scale needs the whole row): the reference chain writes y and
        // appends the q8 row. (Stage 6d emits kv_store nowhere today; this
        // keeps the arm correct if a plan starts setting it.)
        if (kv_store != 0 && kv->q8()) {
          reference();
          break;
        }
        const void* wd =
            w.empty()
                ? nullptr
                : quant::cuda::upload_bytes_cached(w.data(),
                                                   w.size() * sizeof(float));
        const void* ffd =
            ff.empty()
                ? nullptr
                : quant::cuda::upload_bytes_cached(ff.data(),
                                                   ff.size() * sizeof(float));
        if ((!w.empty() && wd == nullptr) || (!ff.empty() && ffd == nullptr)) {
          reference();
          break;
        }
        const float log_base = std::log(lc.rope_base);
        // The generated kernel's ABI: (x, w, has_w, y, pos, head_dim, eps,
        // freq_scale, log_base, ff, heads_per_pos, do_rope, do_cast, cache,
        // n_slots, row_elems, do_store). The last four are the Stage 6d cache
        // store; `cache` is null and `do_store` 0 for a chain that writes none.
        void* xarg = const_cast<float*>(dev(in[0]));
        void* warg = const_cast<void*>(wd);
        int haswarg = w.empty() ? 0 : 1;
        void* yarg = out;
        void* posarg = reinterpret_cast<void*>(pos_slot());
        int dimarg = dim;
        float earg = eps;
        float fsarg = 1.0f;
        float lbarg = log_base;
        void* ffarg = const_cast<void*>(ffd);
        int hpparg = hpp;
        int ropearg = int(rope_i);
        int castarg = int(cast_i);
        void* carg = kv_dst;
        int slotsarg = kv_slots;
        int rowarg = kv_row;
        // The store is skipped during a warm-up run (see the setter): the
        // capture is recorded with it enabled, so the replayed graph writes.
        int storearg = kv_write_suppressed_ ? 0 : int(kv_store);
        void* args[] = {&xarg,   &warg,    &haswarg, &yarg,   &posarg, &dimarg,
                        &earg,   &fsarg,   &lbarg,   &ffarg,  &hpparg, &ropearg,
                        &castarg, &carg,   &slotsarg, &rowarg, &storearg};
        // The standard profile's cache holds f16: launch the store variant
        // (distinct kernel and PTX cache entry) rather than writing f32.
        const std::string launch_region =
            kv_store != 0 && kv->f16() ? std::string(region) + "-kv16"
                                       : std::string(region);
        ok = glue::launch(launch_region, args, heads,
                          compiler::kHeadsNormRopeCastBlockThreads,
                          compiler::kHeadsNormRopeCastSharedBytes);
        if (!ok) reference();
        break;
      }
      // An unknown region would mean a pass emitted a node this backend has no
      // kernel for; fail rather than silently produce an unwritten buffer.
      ok = false;
      break;
    }
    case OpKind::GeluMulQuantize: {
      // gelu_fp16(gate) * up, quantized in one kernel (T5). Inputs are the
      // gate/up projection outputs (device f32); the output is the quantized
      // activation for the down-projection matmul. Decode (no `batch`) emits
      // q8_1; prefill (`batch` + `dim` + `ds`) emits block_q8_1_mmq.
      int64_t nb = 0, dim_i = 0, ds_i = 0;
      if (batch_attr(nb)) {
        attr_i(*node, "dim", dim_i);
        attr_i(*node, "ds", ds_i);
        note_activation_quant(mmq_activation(ds_i));
        ok = quant::cuda::gelu_mul_quantize_mmq_q8_1_dev(
            dev(in[0]), dev(in[1]),
            reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out), int(dim_i), int(nb),
            int(ds_i));
      } else if (int64_t vr = 0; verify_attr(vr)) {
        // Verify: the decode fusion once per row (row-contiguous q8_1 blocks).
        if (vr <= 0) { ok = false; break; }
        note_activation_quant("q8_1");
        const int row = int((in[0].device.size_bytes / sizeof(float)) / vr);
        if (row <= 0 || row % 32 != 0) { ok = false; break; }
        auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
        ok = quant::cuda::gelu_mul_quantize_q8_1_dev(
            dev(in[0]), dev(in[1]), yq, row, int(vr));
      } else {
        note_activation_quant("q8_1");
        const int n = int(in[0].device.size_bytes / sizeof(float));
        ok = quant::cuda::gelu_mul_quantize_q8_1_dev(
            dev(in[0]), dev(in[1]),
            reinterpret_cast<quant::cuda::BlockQ8_1*>(out), n);
      }
      break;
    }
    case OpKind::SiluMulQuantize: {
      // silu(gate) * up, quantized in one kernel (T5, SwiGLU). Exactly the
      // Silu counterpart of GeluMulQuantize above. Decode (no `batch`) emits a
      // q8_1 (32-elem block) activation; prefill (`batch` + `dim` + `ds`) emits
      // a block_q8_1_mmq (128-elem block, D4/DS4 scales) activation, the same
      // two flavours the gelu fusion has.
      int64_t nb = 0, dim_i = 0, ds_i = 0;
      if (batch_attr(nb)) {
        attr_i(*node, "dim", dim_i);
        attr_i(*node, "ds", ds_i);
        note_activation_quant(mmq_activation(ds_i));
        ok = quant::cuda::silu_mul_quantize_mmq_q8_1_dev(
            dev(in[0]), dev(in[1]),
            reinterpret_cast<quant::cuda::BlockQ8_1Mmq*>(out), int(dim_i), int(nb),
            int(ds_i));
      } else if (int64_t vr = 0; verify_attr(vr)) {
        // Verify: the decode fusion once per row (row-contiguous q8_1 blocks).
        if (vr <= 0) { ok = false; break; }
        note_activation_quant("q8_1");
        const int row = int((in[0].device.size_bytes / sizeof(float)) / vr);
        if (row <= 0 || row % 32 != 0) { ok = false; break; }
        auto* yq = reinterpret_cast<quant::cuda::BlockQ8_1*>(out);
        ok = quant::cuda::silu_mul_quantize_q8_1_dev(
            dev(in[0]), dev(in[1]), yq, row, int(vr));
      } else {
        note_activation_quant("q8_1");
        const int n = int(in[0].device.size_bytes / sizeof(float));
        ok = quant::cuda::silu_mul_quantize_q8_1_dev(
            dev(in[0]), dev(in[1]),
            reinterpret_cast<quant::cuda::BlockQ8_1*>(out), n);
      }
      break;
    }
    case OpKind::MatvecF32: {
      int64_t nb = 0;
      int64_t vr = 0;
      if (verify_attr(vr)) {
        // Verify: one launch, grid.y over the rows; each row runs the decode
        // dense kernel on its own activation and output slice (row-invariant).
        if (vr <= 0 || out_n % int(vr) != 0) { ok = false; break; }
        const int cols =
            int(in[0].device.size_bytes / sizeof(float) / uint64_t(vr));
        const int rows = out_n / int(vr);
        ok = nn::cuda::matvec_f32_dev(fweight(slot), cols, dev(in[0]), out, rows,
                                      int(vr));
        break;
      }
      if (batch_attr(nb)) {
        const int n = int(nb);
        const int cols = int(in[0].device.size_bytes / sizeof(float) / uint64_t(n));
        const int rows = out_n / n;
        // Dense layout propagation: the activation is already position-major
        // (the producer's own layout), so the batched GEMM reads it in place.
        std::string_view layout;
        const bool strided = attr_s(*node, "dense_layout", layout) &&
                             layout == "strided";
        ok = nn::cuda::matvec_f32_batched_dev(fweight(slot), cols, dev(in[0]), out,
                                              rows, n, strided);
      } else {
        const int cols = int(in[0].device.size_bytes / sizeof(float));
        ok = nn::cuda::matvec_f32_dev(fweight(slot), cols, dev(in[0]), out, out_n);
      }
      break;
    }
    case OpKind::MatvecBf16: {
      // Dense bf16 projection against a slice of per_layer_model_proj, named by
      // `offset` (start row) and `rows` (output width). The default (offset ==
      // layer*per, rows == per) is the per-layer projection; the hoisted
      // full-width projection uses offset == 0, rows == total_per.
      int64_t offset = (layer >= 0 ? int64_t(layer) : 0) * per;
      int64_t rows_i = per;
      attr_i(*node, "offset", offset);
      attr_i(*node, "rows", rows_i);
      const uint32_t rows = uint32_t(rows_i);
      const std::span<const uint16_t> W =
          model_->weights.per_layer_model_proj.subspan(uint64_t(offset) * d,
                                                       uint64_t(rows) * d);
      int64_t vr = 0;
      if (verify_attr(vr)) {
        // Verify: bf16-round the whole [rows, cols] activation on one scratch
        // copy, then one launch whose grid.y covers the rows (each row runs the
        // decode dense kernel on its own slice).
        if (vr <= 0 || out_n % int(vr) != 0) { ok = false; break; }
        const int cols =
            int(in[0].device.size_bytes / sizeof(float) / uint64_t(vr));
        const uint64_t xbytes = uint64_t(cols) * sizeof(float) * uint64_t(vr);
        uint64_t xtmp = device::acquire(xbytes);
        if (!xtmp) { ok = false; break; }
        ok = device::device_copy(in[0].device.handle, xtmp, xbytes) &&
             nn::cuda::cast_bf16_dev(dev_mut(xtmp), cols * int(vr)) &&
             nn::cuda::matvec_bf16_dev(W, cols,
                                       reinterpret_cast<const float*>(xtmp),
                                       out, int(rows), int(vr));
        device::release(xtmp, xbytes);
        break;
      }
      int64_t nb = 0;
      const bool batched = batch_attr(nb);
      const int n = int(nb);
      const int cols =
          int(in[0].device.size_bytes / sizeof(float) / uint64_t(batched ? n : 1));
      // Dense layout propagation: in the strided batched path the dense kernel
      // rounds the position-major activation itself, so the staging copy and
      // the separate bf16 cast are not needed.
      std::string_view layout;
      const bool strided = batched && attr_s(*node, "dense_layout", layout) &&
                           layout == "strided";
      // ScaleIntoDensePass folds a single-reader `scale` into the batched
      // projection (the per-layer model scaling); it only marks the batched
      // form, so the decode gemv below needs no epilogue.
      double epi_scale = 1.0;
      const float alpha = attr_f(*node, "epilogue_scale", epi_scale)
                              ? float(epi_scale)
                              : 1.0f;
      if (strided) {
        ok = nn::cuda::matvec_bf16_batched_dev(W, cols, dev(in[0]), out,
                                               int(rows), n, true, alpha);
        break;
      }
      // The CPU path rounds the activation through bf16 before the dot; do the
      // same on a scratch copy so the shared `inp` tensor is left untouched.
      const uint64_t xbytes = in[0].device.size_bytes;
      uint64_t xtmp = device::acquire(xbytes);
      if (!xtmp) {
        ok = false;
        break;
      }
      if (!device::device_copy(in[0].device.handle, xtmp, xbytes) ||
          !nn::cuda::cast_bf16_dev(dev_mut(xtmp), cols * (batched ? n : 1))) {
        device::release(xtmp, xbytes);
        ok = false;
        break;
      }
      if (batched)
        ok = nn::cuda::matvec_bf16_batched_dev(
            W, cols, reinterpret_cast<const float*>(xtmp), out, int(rows), n);
      else
        ok = nn::cuda::matvec_bf16_dev(W, cols, reinterpret_cast<const float*>(xtmp),
                                       out, out_n);
      device::release(xtmp, xbytes);
      break;
    }
    case OpKind::GeluFp16: {
      ok = nn::cuda::gelu_fp16_dev(dev(in[0]), out, out_n);
      break;
    }
    case OpKind::Silu: {
      ok = nn::cuda::silu_dev(dev(in[0]), out, out_n);
      break;
    }
    case OpKind::Sigmoid: {
      ok = nn::cuda::sigmoid_dev(dev(in[0]), out, out_n);
      break;
    }
    case OpKind::Mul: {
      ok = nn::cuda::mul_dev(dev(in[0]), dev(in[1]), out, out_n);
      break;
    }
    case OpKind::Add: {
      ok = nn::cuda::add_dev(dev(in[0]), dev(in[1]), out, out_n);
      break;
    }
    case OpKind::ScaleBy: {
      // [rows, width] * [rows]: each row scaled by its own value.
      const int rows = int(in[1].device.size_bytes / sizeof(float));
      ok = nn::cuda::mul_row_dev(dev(in[0]), dev(in[1]), out, out_n, rows);
      break;
    }
    case OpKind::AddBias: {
      // A [width] bias broadcast over the rows of the projection output; `out_n`
      // is [width] when decoding and [n, width] when prefilling, so one launch
      // covers both. The bias is a bound model weight (host span, uploaded once).
      const std::span<const float> b = fweight(slot);
      ok = !b.empty() && nn::cuda::add_bias_dev(b, dev(in[0]), out, out_n);
      break;
    }
    case OpKind::Steer: {
      // The residual plus the backend's staged steering vector, broadcast over
      // the rows. The vector is device state (steer_buf_), staged before the
      // step or its capture, so the graph input is not read here.
      if (!steer_buf_) {
        ok = false;
        break;
      }
      ok = nn::cuda::add_bias_ptr_dev(
          dev_mut(steer_buf_.id), int(steer_n_), dev(in[0]), out, out_n);
      break;
    }
    case OpKind::Slice: {
      // Sub-span copy. `offset`/`length` name the contiguous span; when `stride`
      // is present it is a strided row slice over `rows` rows of `length`
      // elements each (rows == out_n / length), used to extract a layer's
      // per-layer-embedding column from a [n, total_per] row.
      int64_t offset = 0, length = 0, stride = 0;
      attr_i(*node, "offset", offset);
      attr_i(*node, "length", length);
      attr_i(*node, "stride", stride);
      int64_t vr = 0;
      if (verify_attr(vr) && stride == 0) {
        // Verify: one launch copying the same sub-span of every row of a
        // [rows, total_per] input — exactly the strided row slice with the row
        // stride equal to the row width.
        if (vr <= 0 || length <= 0) { ok = false; break; }
        const int total = int(in[0].device.size_bytes / sizeof(float) / vr);
        if (total <= 0 || offset + length > total) { ok = false; break; }
        ok = nn::cuda::slice_strided_dev(dev(in[0]), out, int(vr), int(length),
                                         int(offset), total);
        break;
      }
      if (stride > 0) {
        const int len = int(length);
        ok = (len > 0 && out_n % len == 0) &&
             nn::cuda::slice_strided_dev(dev(in[0]), out, out_n / len, len,
                                         int(offset), int(stride));
      } else {
        const uint64_t src = in[0].device.handle + uint64_t(offset) * sizeof(float);
        ok = device::device_copy(src, out_handle, uint64_t(length) * sizeof(float));
      }
      break;
    }
    case OpKind::Embedding: {
      int64_t nb = 0;
      const bool per_layer = slot == model::WeightSlot::PerLayerTokenEmbd;
      // Gathered from pin+mapped host bytes when nothing else keeps the table
      // resident: the ~1.5 GiB per-layer table, or an untied token_embd pinned
      // at device initialization (the logits matvec has its own output table).
      // A tied token_embd stays resident for the matvec, and a table the host
      // would not register keeps its device copy, so both use device memory.
      const bool mapped_embd =
          per_layer || model_->embd_mapped->load(std::memory_order_acquire);
      const quant::QuantizedTensor& embd =
          per_layer ? model_->weights.per_layer_token_embd
                    : model_->weights.token_embd;
      // The gathered table's format. token_embd is a quantized table; the
      // per-layer table is plain f32 and so has no quant type to record.
      if (!per_layer) note_weight_quant(model_->weights.token_embd);
      int64_t vr = 0;
      if (verify_attr(vr)) {
        // Verify: one gather per query row, ids from the staged device slot.
        // A gather copies whole rows, so the batched form is row-invariant.
        const uint64_t* tokens_dev =
            reinterpret_cast<const uint64_t*>(tokens_buf_.id);
        if (!tokens_dev || vr <= 0) { ok = false; break; }
        ok = mapped_embd
                 ? quant::cuda::gather_f32_mapped_dev_batched_ids(
                       embd, tokens_dev, int(vr), out)
                 : quant::cuda::gather_f32_resident_dev_batched_ids(
                       embd, tokens_dev, int(vr), out);
      } else if (batch_attr(nb)) {
        // Batched: gather n token rows (prefill), ids read from the persistent
        // device slot tokens_buf_.
        const uint64_t* tokens_dev =
            reinterpret_cast<const uint64_t*>(tokens_buf_.id);
        if (!tokens_dev) { ok = false; break; }
        ok = mapped_embd
                 ? quant::cuda::gather_f32_mapped_dev_batched_ids(
                       embd, tokens_dev, int(nb), out)
                 : quant::cuda::gather_f32_resident_dev_batched_ids(
                       embd, tokens_dev, int(nb), out);
      } else {
        // Token embedding gather on the device: dequantize the token's row of
        // token_embd / per_layer_token_embd straight to device f32. The token
        // id is read from the persistent device buffer `token_buf_` (Phase 3.2
        // B4), not the host graph input, so the next token id never
        // round-trips through the host.
        const float* tok_dev = dev_mut(token_in_slot());
        ok = mapped_embd
                 ? quant::cuda::gather_f32_mapped_dev_row(embd, tok_dev, out)
                 : quant::cuda::gather_f32_resident_dev_row(embd, tok_dev, out);
      }
      break;
    }
    case OpKind::Argmax: {
      // Greedy token selection on the device: reduce the [vocab] logits to a
      // single index, so the per-token 1 MiB D2H of the full logits becomes a
      // 4-byte transfer of the winning index. The index is also written to the
      // persistent `token_buf_` slot (Phase 3.2 B4) so the next step's Embedding
      // gather reads it straight from the device.
      int64_t vr = 0;
      if (verify_attr(vr)) {
        // Verify: one reduction per query row over its [vocab] slice, then the
        // rows copied into the persistent token slot for one D2H read. The row
        // width comes from the logits input (the output is [rows], one index
        // per row, so out_n is the row count, not the vocabulary).
        if (vr <= 0 || in[0].device.size_bytes % (uint64_t(vr) * sizeof(float)) !=
                          0) {
          ok = false;
          break;
        }
        const int vocab =
            int(in[0].device.size_bytes / sizeof(float) / uint64_t(vr));
        if (vocab <= 0) { ok = false; break; }
        const bool masked =
            argmax_mask_ && argmax_mask_bytes_ >= size_t((vocab + 7) / 8);
        const auto* mask = reinterpret_cast<const uint8_t*>(
            masked ? uintptr_t(argmax_mask_.id) : 0);
        ok = nn::cuda::argmax_rows_dev(dev(in[0]), int(vr), vocab, mask, out);
        if (ok && token_buf_)
          ok = device::device_copy(out_handle, token_out_slot(),
                                   size_t(vr) * sizeof(float));
        break;
      }
      // A grammar-constrained decode step selects over the compacted allowed
      // list: the reduction covers the live count entries on the device and
      // writes the vocabulary id.
      int64_t gather = 0;
      if (attr_i(*node, "gather", gather) && gather != 0) {
        if (!grammar_ids_ || !grammar_count_) { ok = false; break; }
        ok = nn::cuda::argmax_ids_dev(
            dev(in[0]), int(in[0].device.size_bytes / sizeof(float)),
            reinterpret_cast<const int32_t*>(uintptr_t(grammar_ids_.id)),
            reinterpret_cast<const int32_t*>(uintptr_t(grammar_count_.id)), out);
        if (ok && token_buf_)
          ok = device::device_copy(out_handle, token_out_slot(), sizeof(float));
        break;
      }
      // The kernel choice is part of a captured decode graph: a backend whose
      // mask buffer was initialized before capture always runs the masked form
      // (all-ones = the unmasked result, bit for bit).
      if (argmax_mask_) {
        const int n = int(in[0].device.size_bytes / sizeof(float));
        if (argmax_mask_bytes_ < size_t((n + 7) / 8)) { ok = false; break; }
        ok = nn::cuda::argmax_masked_dev(
            dev(in[0]), n,
            reinterpret_cast<const uint8_t*>(uintptr_t(argmax_mask_.id)), out);
      } else {
        ok = nn::cuda::argmax_dev(dev(in[0]),
                                  int(in[0].device.size_bytes / sizeof(float)), out);
      }
      if (ok && token_buf_)
        ok = device::device_copy(out_handle, token_out_slot(), sizeof(float));
      break;
    }
    case OpKind::SampleSelect: {
      // Sampled decode (r7): the terminal candidate selection. The [vocab]
      // logits stay on the device; the kernel writes the kSampleCandidates
      // best (id, z) pairs into the backend's persistent candidate buffer and
      // this node's output receives only the 4-byte count, which is all the
      // host reads before drawing the token itself (nn::sample_from_candidates).
      // The penalty window and the parameter block are persistent device
      // buffers staged by stage_sample() before replay; the grammar mask is
      // the same argmax_mask_ bitmap the greedy Argmax node applies.
      const int vocab = int(in[0].device.size_bytes / sizeof(float));
      if (vocab <= 0 || !sample_cands_ || sample_vocab_ != vocab ||
          out_bytes < sizeof(int32_t)) {
        ok = false;
        break;
      }
      const uint64_t cands = sample_cands_.id;
      const uint64_t count = cands + uint64_t(nn::kSampleCandidates) *
                                          sizeof(nn::Candidate);
      // A grammar-constrained step selects over the compacted allowed list:
      // the launch width is the cap, the live entry count is read on device.
      int64_t gather = 0;
      if (attr_i(*node, "gather", gather) && gather != 0) {
        if (!grammar_ids_ || !grammar_count_) { ok = false; break; }
        ok = nn::cuda::sample_select_ids_dev_dyn(
            dev(in[0]), vocab,
            reinterpret_cast<const int32_t*>(uintptr_t(grammar_ids_.id)),
            reinterpret_cast<const int32_t*>(uintptr_t(grammar_count_.id)),
            reinterpret_cast<const int32_t*>(uintptr_t(sample_window_.id)),
            reinterpret_cast<const nn::cuda::SampleSelectParams*>(
                uintptr_t(sample_params_.id)),
            reinterpret_cast<nn::Candidate*>(uintptr_t(cands)),
            reinterpret_cast<int*>(uintptr_t(count)));
        if (ok) ok = device::device_copy(count, out_handle, sizeof(int32_t));
        break;
      }
      const bool masked =
          argmax_mask_ && argmax_mask_bytes_ >= size_t((vocab + 7) / 8);
      ok = nn::cuda::sample_select_dev_dyn(
          dev(in[0]), vocab,
          masked ? reinterpret_cast<const uint8_t*>(uintptr_t(argmax_mask_.id))
                 : nullptr,
          reinterpret_cast<const int32_t*>(uintptr_t(sample_window_.id)),
          reinterpret_cast<const nn::cuda::SampleSelectParams*>(
              uintptr_t(sample_params_.id)),
          reinterpret_cast<nn::Candidate*>(uintptr_t(cands)),
          reinterpret_cast<int*>(uintptr_t(count)));
      if (ok) ok = device::device_copy(count, out_handle, sizeof(int32_t));
      break;
    }
    // --- inherently-batched prefill ops (Phase 7 / Section C.3) ---------------
    // FlashAttention/KvAppend have no per-token decode twin;
    // they always carry the `batch` attribute and run the chunked *_dev kernels.
    // Activations are [n, dim] position-major (dim innermost). The Int64 graph
    // inputs (tokens, start_pos) are read from the persistent device slots
    // tokens_buf_ / pos_buf_ (staged by the spine before execute/replay), so a
    // whole segment is capturable into a CUDA Graph (no host value baked into a
    // launch argument and no synchronous H2D upload).
    case OpKind::FlashAttention: {
      // Chunked attention over prior cache + current batch (no append — the
      // append is the deferred KvAppend node). The cache read is the layer named
      // by the node's `kv_source_layer` attribute (identity for a KV layer, the
      // donor for a shared-KV layer); a shared layer passes its donor's K/V
      // graph tensors as inputs. inputs: {q, kc/dk, vc/dv, start_pos}. For a
      // single chunk at start_pos == 0 the prior range is empty and this is
      // bit-identical to the old intra-batch flash attention.
      int64_t nb = 0;
      batch_attr(nb);
      int64_t ksrc = layer;
      attr_i(*node, "kv_source_layer", ksrc);
      const uint32_t cache_layer = ksrc >= 0 ? uint32_t(ksrc) : uint32_t(layer);
      KvCacheDev& cache = (*caches_)[cache_layer];
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      nn::cuda::attention_trace_set_layer(int(layer));  // no-op when tracing off
      const bool gc_layer = kv_gc_ && lc.sliding_window == 0;
      const uint64_t pos_dev = gc_layer ? kv_pos_slot() : pos_slot();
      if (gc_layer && cache_layer == uint32_t(layer))
        kv_gc_record_q(cache_layer, dev(in[0]), uint64_t(nb), lc.n_heads_q,
                       lc.head_dim);
      // The prefill phase is the only emitter of this node kind: the verify
      // step deals one decode graph over rows and its attention stays an
      // OpKind::Attention node, so this entry is never reached with verify
      // attention.
      ok = nn::cuda::flash_attention_chunk_dev_pos(
          dev(in[0]), dev(in[1]), dev(in[2]), dev_mut(cache.k_buf.id),
          dev_mut(cache.v_buf.id), reinterpret_cast<const uint64_t*>(pos_dev),
          cache.n_slots, int(nb), int(lc.n_heads_q), int(cache.n_heads_kv),
          int(cache.head_dim), lc.sliding_window, float(attn_scale), out,
          cache.f16(), cache.q8(), nn::cuda::AttentionPhase::Prefill);
      break;
    }
    case OpKind::KvAppend: {
      // Deferred cache append: copy the chunk's n fp16-rounded K/V rows into the
      // layer's cache at slots (start_pos + c) % n_slots. inputs: {kc, vc, start_pos}.
      int64_t nb = 0;
      batch_attr(nb);
      KvCacheDev& cache = (*caches_)[uint32_t(layer)];
      const int row_elems = int(cache.n_heads_kv * cache.head_dim);
      const bool gc_layer = kv_gc_ && lc.sliding_window == 0;
      const uint64_t pos_dev = gc_layer ? kv_pos_slot() : pos_slot();
      if (!cache.k_buf || !cache.v_buf ||
          !nn::cuda::kv_append_batched_dev_pos(
              dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id), dev(in[0]),
              dev(in[1]), reinterpret_cast<const uint64_t*>(pos_dev),
              cache.n_slots, row_elems, int(nb), cache.f16(), cache.q8(),
              int(cache.head_dim))) {
        ok = false;
        break;
      }
      // The append is a cache side effect; the dummy scalar output is never read,
      // so it is left unwritten (a host write to the device handle would fault).
      break;
    }
    case OpKind::ExpertFetch: {
      // CLO's expert fetch (round 20, 2c): the device side of the movement the
      // routed experts node implies. It reads the route's ids, makes the
      // selected experts resident (the pool's upload path, with the host misses
      // SONICBOOM_MOE_CPU_MISSES leaves to the CPU recorded in the pool's
      // selection), and leaves the ids for the experts node that consumes its
      // token: the experts node then only computes. The node's own output is
      // the token, one float that nothing reads; the generic output buffer is
      // it, left zeroed.
      int64_t used_f = 0, slot_bytes = 0;
      if (layer < 0 || !attr_i(*node, "used", used_f) || used_f <= 0 ||
          !attr_i(*node, "slot_bytes", slot_bytes) || in.empty() ||
          !in[0].on_device || in[0].device.size_bytes == 0) {
        ok = false;
        break;
      }
      const uint64_t rows_f = row_count();
      const uint64_t ib = in[0].device.size_bytes;
      if (rows_f == 0 || ib % (rows_f * sizeof(int64_t)) != 0 ||
          ib / sizeof(int64_t) / rows_f != uint64_t(used_f)) {
        ok = false;
        break;
      }
      const uint64_t k = uint64_t(used_f);
      int64_t vr = 0, nb = 0;
      const bool verify_f = verify_attr(vr) && vr > 0;
      const bool prefill_f = !verify_f && batch_attr(nb) && nb > 0;
      auto pool = expert_pool_for(model_->weights);
      if (!pool) return std::unexpected(fail(pool.error()));
      // Host-compute decode flags (SONICBOOM_MOE_CPU_MISSES /
      // SONICBOOM_EXPERT_CPU) keep the host-routed selection path even for a
      // resident pool, so they still choose the CPU entries they ask for.
      const bool cpu_decode_requested =
          !prefill_f && !verify_f && rows_f == 1 &&
          (moe_cpu_misses_ || moe_expert_cpu_ != 0);
      if ((*pool)->resident() && !cpu_decode_requested) {
        // Whole-model residency: every selected expert already owns its slot
        // and the device LUT resolves the id in-kernel. The ids stay on the
        // device, so this node does no host round trip and performs no upload
        // -- making the resident decode step capturable and removing the
        // per-layer select/upload cost from resident prefill. The experts node
        // reads the ids directly; a prefill/verify path that still groups on
        // the host downloads them there.
        moe_fetch_ids_.clear();
        moe_fetch_layer_ = int64_t(weight_layer);
        moe_fetch_rows_ = rows_f * k;
        moe_fetch_ready_ = true;
      } else {
        std::vector<int64_t> ids(size_t(rows_f * k));
        {
          const bool route_cache_on =
              moe_route_host_cache_ && !sonicboom::cuda::boom_capturing();
          const uint32_t ids_tensor =
              node->inputs.empty() ? 0u : node->inputs[0].value;
          const uint64_t ids_elements = ib / sizeof(int64_t);
          const int64_t *cached = nullptr;
          if (route_cache_on &&
              moe_route_cache_lookup(ids_tensor, in[0].device.handle,
                                     int64_t(weight_layer), ids_elements,
                                     cached)) {
            ids.assign(cached, cached + size_t(rows_f * k));
          } else {
            if (!device::download(in[0].device.handle, ids.data(), ib)) {
              ok = false;
              break;
            }
            if (route_cache_on)
              moe_route_cache_store(ids_tensor, in[0].device.handle,
                                    int64_t(weight_layer), ids_elements, ids);
          }
        }
        // SONICBOOM_MOE_CPU_MISSES and SONICBOOM_EXPERT_CPU apply to decode
        // only (verify and prefill keep uploading every miss). The host path is
        // also not graph-capturable, and it mirrors the q8_1 gemv, so it is off
        // when the fp32 gemv dispatch is selected.
        const bool cpu_eligible =
            !prefill_f && !verify_f && rows_f == 1 &&
            !sonicboom::cuda::boom_capturing() &&
            runtime::feature_enabled(runtime::Feature::Q8_1Dispatch);
        const bool cpu_path = moe_cpu_misses_ && cpu_eligible;
        std::vector<uint8_t> cpu_mask;
        if (cpu_eligible) {
          cpu_mask = expert_cpu_mask(ids);
          if (moe_expert_cpu_ == 2)
            (*pool)->cpu_mask(weight_layer, ids, cpu_mask);
        }
        {
          ExpertStageTimer select_timer(ExpertStageTimer::kSelect);
          if (auto selected = (*pool)->select(weight_layer, ids, !cpu_path,
                                              /*defer_wait=*/true,
                                              uint32_t(rows_f), cpu_mask);
              !selected) {
            return std::unexpected(fail(selected.error()));
          }
        }
        moe_fetch_ids_ = std::move(ids);
        moe_fetch_layer_ = int64_t(weight_layer);
        moe_fetch_rows_ = rows_f * k;
        moe_fetch_ready_ = true;
      }
      // Under SONICBOOM_EXPERT_STATS the fetch prices itself: rows x used
      // entries times one expert's slot bytes, less the pool's recorded hit
      // rate, at the pool's upload bandwidth. A normal run pays nothing.
      if (expert_stats_enabled()) {
        const PoolRouting r = routing_for(model_->weights);
        const double hit =
            r.valid ? std::clamp(r.routing.hit_rate, 0.0, 1.0)
                    : kExpertFetchDefaultHitRate;
        const ExpertFetchCost c =
            expert_fetch_cost(rows_f, uint32_t(used_f),
                              uint64_t(std::max<int64_t>(slot_bytes, 0)), hit,
                              r.valid ? r.routing.upload_bw : 0.0);
        ExpertTiming t;
        t.fetch_nodes = 1;
        t.fetch_expected_s = c.us * 1.0e-6;
        add_expert_timing(t);
      }
      break;
    }
    case OpKind::MoeRoute: {
      ExpertStageTimer route_timer(ExpertStageTimer::kRoute);
      // inputs: {activation}. The router projection runs on the device; the
      // softmax, top-k and renormalisation run on the host, so the ids and
      // weights are decided in the same arithmetic as the CPU kernel. The ids
      // (int64) are this node's first result and the weights its second.
      int64_t experts = 0, used = 0;
      if (!attr_i(*node, "experts", experts) || !attr_i(*node, "used", used) ||
          experts <= 0 || used <= 0 || used > experts) {
        ok = false;
        break;
      }
      double route_scale = 1.0;
      attr_f(*node, "scale", route_scale);
      const uint64_t rows = row_count();
      if (rows == 0) {
        ok = false;
        break;
      }
      const uint64_t k = uint64_t(used);
      const uint64_t ids_bytes = rows * k * sizeof(int64_t);
      const uint64_t w_bytes = rows * k * sizeof(float);
      const auto* w_td = graph_.find_tensor(node->outputs[1]);
      if (!w_td || out_bytes < ids_bytes) {
        ok = false;
        break;
      }
      const uint64_t w_logical =
          w_td->dynamic_stride_bytes != 0
              ? w_td->dynamic_stride_bytes * segment_extent_ +
                    w_td->dynamic_base_bytes
              : w_td->size_bytes;
      const uint64_t w_alloc =
          w_td->dynamic_stride_bytes != 0 ? w_td->size_bytes : w_logical;
      if (w_logical < w_bytes) {
        ok = false;
        break;
      }
      const uint64_t w_handle = device::acquire(w_alloc);
      if (!w_handle) {
        ok = false;
        break;
      }
      sibling_outs.push_back({w_handle, w_logical});
      const quant::QuantizedTensor& router = qweight(slot);
      const quant::QuantizedTensor* router_q = router.valid() ? &router : nullptr;
      const std::span<const float> router_f32 = fweight(slot);
      if (!router_q && router_f32.empty()) {
        ok = false;
        break;
      }
      const uint64_t route_dim =
          router_q ? (router.dims().size() == 2 ? router.dims()[0] : 0)
                   : router_f32.size() / uint64_t(experts);
      if (route_dim == 0) {
        ok = false;
        break;
      }
      // The activation stays on the device; a host-only input (not produced by
      // this backend) is staged once so the router kernel still sees a device
      // buffer.
      const uint64_t xb = in[0].on_device ? in[0].device.size_bytes
                                          : uint64_t(in[0].host.size());
      if (xb == 0 || xb % (rows * sizeof(float)) != 0 ||
          xb / sizeof(float) != rows * route_dim) {
        ok = false;
        break;
      }
      uint64_t staged = 0;
      const float* xdev = nullptr;
      if (in[0].on_device) {
        xdev = dev(in[0]);
      } else {
        staged = device::acquire(xb);
        if (!staged || !device::upload(in[0].host.data(), staged, xb)) {
          if (staged) device::release(staged, xb);
          ok = false;
          break;
        }
        xdev = dev_mut(staged);
      }
      // Both results land in this node's device buffers: the host never sees
      // the logits, the probabilities or the selected ids here. A fresh route
      // result makes any cached host copy of these ids stale.
      if (!node->outputs.empty())
        moe_route_cache_invalidate(node->outputs[0].value, out_handle);
      ok = nn::cuda::moe_route_dev(
          xdev, router_q, router_f32, uint32_t(experts), uint32_t(used),
          float(route_scale), reinterpret_cast<int64_t*>(out_handle),
          reinterpret_cast<float*>(w_handle), rows);
      if (staged) device::release(staged, xb);
      if (!ok) {
        device::release(sibling_outs.back().first,
                        sibling_outs.back().second);
        sibling_outs.pop_back();
      }
      break;
    }
    case OpKind::MoeExperts: {
      // inputs: {activation, ids, weights}. Decode and verify run the decode
      // gemv once per (row, expert); prefill (a node carrying `batch`) groups
      // the rows by selected expert and runs one batched projection per expert,
      // scattering the weighted result back. Each row still accumulates in
      // ascending expert index.
      //
      // All three inputs and the output stay on the device: the kernels run
      // there and only the ids are read back (the pool selects by host id).
      int64_t experts = 0, slot_up_i = 0, slot_down_i = 0;
      if (!attr_i(*node, "experts", experts) ||
          !attr_i(*node, "slot_up", slot_up_i) ||
          !attr_i(*node, "slot_down", slot_down_i) || experts <= 0) {
        ok = false;
        break;
      }
      std::string_view activation = "silu";
      attr_s(*node, "activation", activation);
      const nn::MoeActivation act = activation == "gelu"
                                        ? nn::MoeActivation::GeluFp16
                                        : nn::MoeActivation::Silu;
      int64_t vr = 0, nb = 0;
      const bool verify = verify_attr(vr);
      const bool prefill = !verify && batch_attr(nb);
      const uint64_t rows = verify ? uint64_t(vr)
                                   : prefill ? uint64_t(nb) : uint64_t(1);
      // Verify batches its rows per expert (each weight read once) but must
      // keep every row equal to its plain decode gemv, so it takes the
      // identical-arithmetic form; prefill batches the fast way.
      const nn::cuda::MoeRows moe_rows =
          prefill ? nn::cuda::MoeRows::Grouped
                  : verify && moe_verify_grouped_enabled()
                        ? nn::cuda::MoeRows::GroupedIdentity
                        : nn::cuda::MoeRows::PerRow;
      if (!in[0].on_device || !in[1].on_device || !in[2].on_device) {
        ok = false;
        break;
      }
      const uint64_t xb = in[0].device.size_bytes;
      const uint64_t ib = in[1].device.size_bytes;
      const uint64_t wb = in[2].device.size_bytes;
      if (rows == 0 || xb == 0 || ib == 0 || wb == 0 ||
          xb % (rows * sizeof(float)) != 0 ||
          ib % (rows * sizeof(int64_t)) != 0) {
        ok = false;
        break;
      }
      const uint64_t dim = xb / sizeof(float) / rows;
      const uint64_t k = ib / sizeof(int64_t) / rows;
      if (k == 0 || wb / sizeof(float) != rows * k) {
        ok = false;
        break;
      }
      // The expert_fetch that precedes this node made the selected experts
      // resident and left the route's ids for the kernel; the experts node only
      // computes. A graph without the fetch (a hand-built one, or one built
      // before round 20) selects here instead, the way the fetch would.
      auto pool = expert_pool_for(model_->weights);
      if (!pool) return std::unexpected(fail(pool.error()));
      const bool fetched =
          moe_fetch_ready_ && moe_fetch_layer_ == int64_t(weight_layer) &&
          moe_fetch_rows_ == rows * k;
      moe_fetch_ready_ = false;
      // The 3 x experts views and the roles they bind are a property of the
      // layer (and its up/down slots): build them once per layer and reuse
      // them for every node of that layer.
      auto views_it = moe_views_.find(uint32_t(layer));
      if (views_it == moe_views_.end() ||
          views_it->second.slot_up != slot_up_i ||
          views_it->second.slot_down != slot_down_i) {
        MoeLayerViews built;
        built.slot_up = slot_up_i;
        built.slot_down = slot_down_i;
        built.gates.reserve(size_t(experts));
        built.ups.reserve(size_t(experts));
        built.downs.reserve(size_t(experts));
        const auto up_slot = static_cast<model::WeightSlot>(slot_up_i);
        const auto down_slot = static_cast<model::WeightSlot>(slot_down_i);
        for (int64_t e = 0; e < experts; ++e) {
          built.gates.push_back(model::weight_quant(
              model_->weights, {slot, weight_layer, uint32_t(e)}));
          built.ups.push_back(model::weight_quant(
              model_->weights, {up_slot, weight_layer, uint32_t(e)}));
          built.downs.push_back(model::weight_quant(
              model_->weights, {down_slot, weight_layer, uint32_t(e)}));
        }
        built.weights = nn::MoeExpertWeights{
            std::span<const quant::QuantizedTensor>(built.gates.data(),
                                                    built.gates.size()),
            std::span<const quant::QuantizedTensor>(built.ups.data(),
                                                    built.ups.size()),
            std::span<const quant::QuantizedTensor>(built.downs.data(),
                                                    built.downs.size())};
        views_it = moe_views_.insert_or_assign(uint32_t(layer),
                                               std::move(built)).first;
      }
      const nn::MoeExpertWeights& views = views_it->second.weights;
      // Resident fixed-launch decode path: the fetch left the ids on the
      // device, the pool's resident LUT maps id -> slot in-kernel, and the
      // whole node is seven launches with no host round trip. This is what
      // makes the resident decode step CUDA-graph capturable. Host-compute
      // settings and prefill/grouped verify keep their existing host-routed
      // forms, as does a layer whose expert geometry the resident kernels
      // cannot serve.
      const bool resident_fetch =
          fetched && (*pool)->resident() && moe_fetch_ids_.empty();
      const bool cpu_decode_requested =
          moe_rows == nn::cuda::MoeRows::PerRow &&
          (moe_cpu_misses_ || moe_expert_cpu_ != 0);
      const bool resident_decode =
          resident_fetch && moe_rows == nn::cuda::MoeRows::PerRow &&
          !moe_cpu_misses_ && moe_expert_cpu_ == 0;
      if (resident_decode) {
        const int32_t* lut = (*pool)->resident_lut();
        if (lut &&
            nn::cuda::moe_experts_resident_supported(views, rows, k, dim)) {
          const nn::cuda::MoeExpertPool pooled{
              (*pool)->data(ExpertPool::kGate), (*pool)->data(ExpertPool::kUp),
              (*pool)->data(ExpertPool::kDown),
              (*pool)->slot_bytes(ExpertPool::kGate),
              (*pool)->slot_bytes(ExpertPool::kUp),
              (*pool)->slot_bytes(ExpertPool::kDown), nullptr};
          const uint32_t key_base =
              (*pool)->block_key_base(uint32_t(layer));
          ExpertStageTimer experts_timer(ExpertStageTimer::kExperts);
          ok = nn::cuda::moe_experts_resident_dev(
              dev(in[0]), reinterpret_cast<const int64_t*>(dev(in[1])),
              dev(in[2]), views, act, dev_mut(out_handle), rows, k, dim,
              pooled, lut, key_base);
          break;
        }
      }
      // Resident grouped prefill: rows >= 16 on a fully resident pool takes
      // the device-grouped work-table path (one launch per projection, weight
      // rows reused across entries) so prefill has no host routing round trip
      // and no per-expert micro-launches. Verify keeps GroupedIdentity, and a
      // smaller prefill or unsupported geometry falls through to the existing
      // host-routed grouped form.
      const bool resident_grouped =
          resident_fetch && moe_rows == nn::cuda::MoeRows::Grouped &&
          rows >= 16 && !moe_cpu_misses_ && moe_expert_cpu_ == 0 &&
          moe_resident_grouped_enabled();
      if (resident_grouped) {
        const int32_t* lut = (*pool)->resident_lut();
        if (lut && nn::cuda::moe_experts_resident_grouped_supported(views,
                                                                    rows, k,
                                                                    dim)) {
          const nn::cuda::MoeExpertPool pooled{
              (*pool)->data(ExpertPool::kGate), (*pool)->data(ExpertPool::kUp),
              (*pool)->data(ExpertPool::kDown),
              (*pool)->slot_bytes(ExpertPool::kGate),
              (*pool)->slot_bytes(ExpertPool::kUp),
              (*pool)->slot_bytes(ExpertPool::kDown), nullptr};
          const uint32_t key_base =
              (*pool)->block_key_base(uint32_t(layer));
          ExpertStageTimer experts_timer(ExpertStageTimer::kExperts);
          ok = nn::cuda::moe_experts_resident_grouped_dev(
              dev(in[0]), reinterpret_cast<const int64_t*>(dev(in[1])),
              dev(in[2]), views, act, dev_mut(out_handle), rows, k, dim,
              pooled, lut, key_base);
          break;
        }
      }
      std::vector<int64_t> ids;
      if (fetched && !moe_fetch_ids_.empty()) {
        ids = std::move(moe_fetch_ids_);
      } else {
        ids.resize(size_t(rows * k));
        const bool route_cache_on =
            moe_route_host_cache_ && !sonicboom::cuda::boom_capturing();
        const uint32_t ids_tensor =
            node->inputs.size() > 1 ? node->inputs[1].value : 0u;
        const uint64_t ids_elements = ib / sizeof(int64_t);
        const int64_t *cached = nullptr;
        if (route_cache_on &&
            moe_route_cache_lookup(ids_tensor, in[1].device.handle,
                                   int64_t(weight_layer), ids_elements,
                                   cached)) {
          ids.assign(cached, cached + size_t(rows * k));
        } else {
          if (!device::download(in[1].device.handle, ids.data(), ib)) {
            ok = false;
            break;
          }
          if (route_cache_on)
            moe_route_cache_store(ids_tensor, in[1].device.handle,
                                  int64_t(weight_layer), ids_elements, ids);
        }
      }
      // Whole-model resident pool: every expert already owns slot key_base+id,
      // so the layer needs no select() lock, policy accounting, staging commit
      // or selection-buffer H2D. The host ids are still needed by both the
      // per-row fallback and the grouped prefill/verify kernel (which groups
      // rows by expert on the host), but the selection slots are synthesized
      // here. Streaming pools keep the full host select path unchanged.
      std::vector<int32_t> resident_slots;
      const int32_t* slots_host = nullptr;
      const int32_t* slots_dev = nullptr;
      const bool resident_skip_select =
          (*pool)->resident() && (*pool)->resident_lut() != nullptr &&
          ((fetched && moe_fetch_ids_.empty()) ||
           (!fetched && !cpu_decode_requested));
      if (resident_skip_select) {
        const uint32_t key_base = (*pool)->block_key_base(uint32_t(layer));
        resident_slots.resize(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
          if (ids[j] < 0 || ids[j] >= experts) {
            ok = false;
            break;
          }
          resident_slots[j] = int32_t(key_base + uint32_t(ids[j]));
        }
        if (!ok) break;
        slots_host = resident_slots.data();
        slots_dev = nullptr;
      } else if (fetched) {
        // ExpertFetch already ran select() and left its slots in the pool.
        slots_host = (*pool)->selection_host();
        slots_dev = static_cast<const int32_t*>((*pool)->selection());
      } else {
        // A graph without the fetch (a hand-built one, or one built before
        // round 20) selects here, the way the fetch would.
        // SONICBOOM_MOE_CPU_MISSES and SONICBOOM_EXPERT_CPU apply to decode
        // only (verify and prefill keep uploading every miss), and only with
        // the q8_1 gemv the host mirror reproduces.
        const bool cpu_eligible =
            !prefill && !verify && rows == 1 &&
            !sonicboom::cuda::boom_capturing() &&
            runtime::feature_enabled(runtime::Feature::Q8_1Dispatch);
        const bool cpu_path = moe_cpu_misses_ && cpu_eligible;
        std::vector<uint8_t> cpu_mask;
        if (cpu_eligible) {
          cpu_mask = expert_cpu_mask(ids);
          if (moe_expert_cpu_ == 2)
            (*pool)->cpu_mask(weight_layer, ids, cpu_mask);
        }
        ExpertStageTimer select_timer(ExpertStageTimer::kSelect);
        if (auto selected = (*pool)->select(weight_layer, ids, !cpu_path,
                                            /*defer_wait=*/true,
                                            uint32_t(rows), cpu_mask);
            !selected) {
          return std::unexpected(fail(selected.error()));
        }
        slots_host = (*pool)->selection_host();
        slots_dev = static_cast<const int32_t*>((*pool)->selection());
      }
      // The selection itself ran at the expert_fetch above (or in the fallback
      // path), so only the host entries and the kernel remain here. Every entry
      // the pool left without a slot (-1: a SONICBOOM_MOE_CPU_MISSES miss or a
      // SONICBOOM_EXPERT_CPU label) is computed on the host, in the device
      // decode gemv's arithmetic, and fills its own slice of the per-entry
      // buffer before the weighted sum, so the entry's value is the device
      // entry's bit for bit.
      std::vector<uint32_t> cpu_entries;
      for (uint64_t j = 0; j < k; ++j)
        if (slots_host && slots_host[j] < 0) cpu_entries.push_back(uint32_t(j));
      const nn::cuda::MoeExpertPool pooled{
          (*pool)->data(ExpertPool::kGate), (*pool)->data(ExpertPool::kUp),
          (*pool)->data(ExpertPool::kDown),
          (*pool)->slot_bytes(ExpertPool::kGate),
          (*pool)->slot_bytes(ExpertPool::kUp),
          (*pool)->slot_bytes(ExpertPool::kDown), slots_dev};
      // The grouped (prefill/verify) path scatters every expert's weighted
      // columns into the output with y[o] += w*D, so the output must start at
      // zero; the per-row path overwrites each element with its weighted sum,
      // so this costs it one memset. The pre-round-31 backend zeroed it here
      // too, and dropping it let a prefill accumulate onto stale graph bytes.
      if (!device::memset_device(out_handle, 0, rows * dim * sizeof(float))) {
        ok = false;
        break;
      }
      if (!cpu_entries.empty() && moe_rows != nn::cuda::MoeRows::PerRow) {
        ok = false;  // host entries exist only on the per-row decode path
        break;
      }
      if (!cpu_entries.empty()) {
        // Read back the activation while the stream is still idle at this node
        // (the ids download above already ordered it), then launch the device
        // entries and compute the host entries while they run.
        cpu_x_.resize(size_t(dim));
        if (!device::download(in[0].device.handle, cpu_x_.data(),
                              dim * sizeof(float))) {
          ok = false;
          break;
        }
      }
      // Upload overlap: each selection entry's completion mark, so the kernel
      // can start a resident expert without waiting for the node's last copy.
      // Empty when the pool runs without overlap.
      std::vector<uint64_t> entry_events;
      if ((*pool)->overlap_enabled() && !resident_skip_select) {
        entry_events.resize(size_t(rows * k));
        for (size_t j = 0; j < entry_events.size(); ++j)
          entry_events[j] = (*pool)->entry_event(j);
      }
      ExpertStageTimer experts_timer(ExpertStageTimer::kExperts);
      if (cpu_entries.empty()) {
        ok = nn::cuda::moe_experts_dev(
            dev(in[0]), ids.data(), dev(in[2]), slots_dev, slots_host, views,
            act, dev_mut(out_handle), rows, k, dim, moe_rows, pooled, nullptr,
            entry_events.empty() ? nullptr : entry_events.data());
        break;
      }
      // Mixed CPU/GPU decode: the split form of the same kernel. The device
      // entries run into their per-entry slices while the host computes its
      // entries' gate/up projections; the activation between the projections
      // must be the device kernel's (the host expf is not that function), so it
      // runs on the uploaded gate/up and the host continues with the down
      // projection. Every entry then holds the device entry's bits at its own
      // ascending-j position, and one weighted sum joins them.
      float* mout = nn::cuda::moe_decode_out(rows, k, dim);
      if (!mout) {
        ok = false;
        break;
      }
      uint64_t ff = 0;
      {
        const int64_t e = ids[cpu_entries.front()];
        const quant::QuantizedTensor& g = views.gate[size_t(e)];
        if (g.valid() && g.dims().size() == 2) ff = g.dims()[1];
      }
      const uint64_t hn = uint64_t(cpu_entries.size()) * ff;
      if (ff == 0 || ff % 256 != 0) {
        ok = false;
        break;
      }
      if (cpu_entry_cap_ < hn) {
        if (cpu_gate_dev_) g_alloc.deallocate(cpu_gate_dev_);
        if (cpu_up_dev_) g_alloc.deallocate(cpu_up_dev_);
        if (cpu_hidden_dev_) g_alloc.deallocate(cpu_hidden_dev_);
        cpu_entry_cap_ = 0;
        cpu_gate_dev_ = g_alloc.allocate(hn * sizeof(float));
        cpu_up_dev_ = g_alloc.allocate(hn * sizeof(float));
        cpu_hidden_dev_ = g_alloc.allocate(hn * sizeof(float));
        if (!cpu_gate_dev_ || !cpu_up_dev_ || !cpu_hidden_dev_) {
          ok = false;
          break;
        }
        cpu_entry_cap_ = hn;
      }
      ok = nn::cuda::moe_experts_decode(
          dev(in[0]), ids.data(), slots_host, views, act, mout, rows, k, dim,
          pooled, nullptr, entry_events.empty() ? nullptr : entry_events.data());
      if (ok) {
        cpu_gate_.resize(size_t(hn));
        cpu_up_.resize(size_t(hn));
        ok = nn::moe_gate_up_decode_cpu(cpu_x_, ids, cpu_entries, views,
                                        cpu_gate_, cpu_up_);
      }
      if (ok)
        ok = device::upload(cpu_gate_.data(), cpu_gate_dev_.id,
                            hn * sizeof(float)) &&
             device::upload(cpu_up_.data(), cpu_up_dev_.id,
                            hn * sizeof(float));
      if (ok)
        ok = nn::cuda::moe_act_mul_dev(
            reinterpret_cast<const float*>(cpu_gate_dev_.id),
            reinterpret_cast<const float*>(cpu_up_dev_.id),
            reinterpret_cast<float*>(cpu_hidden_dev_.id), hn, act);
      if (ok) {
        cpu_hidden_.resize(size_t(hn));
        ok = device::download(cpu_hidden_dev_.id, cpu_hidden_.data(),
                              hn * sizeof(float));
      }
      if (ok) {
        cpu_y_.resize(size_t(cpu_entries.size()) * dim);
        ok = nn::moe_down_decode_cpu(cpu_hidden_, ids, cpu_entries, views,
                                     cpu_y_);
      }
      if (ok)
        for (size_t m = 0; m < cpu_entries.size(); ++m)
          ok = ok && device::upload(
                         cpu_y_.data() + m * dim,
                         reinterpret_cast<uint64_t>(
                             mout + size_t(cpu_entries[m]) * dim),
                         dim * sizeof(float));
      if (ok)
        ok = nn::cuda::moe_weighted_sum_dev(mout, dev(in[2]),
                                            dev_mut(out_handle), rows, k, dim);
      break;
    }
    case OpKind::GdnScan: {
      // The gated DeltaNet recurrence of one block over this execution's
      // positions, committed to the sequence's device state: inputs {qkv [n, C],
      // beta logits [n, heads_v], alpha logits [n, heads_v], pos}. The geometry
      // and the state's index are the node's attributes; the convolution, dt
      // and a weights are the node's `slot`, `slot_dt` and `slot_a` roles. The
      // position check itself runs on the host in the state object, as on the
      // CPU backend.
      int64_t state_index = -1, heads_k = 0, heads_v = 0, gdim = 0, kernel = 0;
      int64_t slot_dt_i = 0, slot_a_i = 0;
      if (!attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "heads_k", heads_k) || heads_k <= 0 ||
          !attr_i(*node, "heads_v", heads_v) || heads_v <= 0 ||
          !attr_i(*node, "dim", gdim) || gdim <= 0 ||
          !attr_i(*node, "kernel", kernel) || kernel <= 0 ||
          !attr_i(*node, "slot_dt", slot_dt_i) ||
          !attr_i(*node, "slot_a", slot_a_i)) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size() || in.size() < 4 ||
          in[3].on_device ||
          in[3].host.size() < sizeof(uint64_t) || !in[0].on_device ||
          !in[1].on_device || !in[2].on_device) {
        ok = false;
        break;
      }
      const uint64_t hv = uint64_t(heads_v);
      const uint64_t C = 2 * uint64_t(heads_k) * uint64_t(gdim) +
                         hv * uint64_t(gdim);
      const uint64_t rows = row_count();
      if (C == 0 || rows == 0 ||
          rows > uint64_t(std::numeric_limits<int>::max()) ||
          rows * C * sizeof(float) > in[0].device.size_bytes ||
          rows * hv * sizeof(float) > in[1].device.size_bytes ||
          rows * hv * sizeof(float) > in[2].device.size_bytes ||
          out_bytes < rows * uint64_t(gdim) * hv * sizeof(float)) {
        ok = false;
        break;
      }
      uint64_t start = 0;
      std::memcpy(&start, in[3].host.data(), sizeof(start));
      const nn::GdnWeights w{
          fweight(slot),
          fweight(static_cast<model::WeightSlot>(slot_dt_i)),
          fweight(static_cast<model::WeightSlot>(slot_a_i))};
      // A verify stage leaves the state set to the caller: the scan runs into
      // scratch and journals its rows, so the accepted prefix can be committed
      // (or the batch dropped) after the draft decision. A decode step
      // commits. Both paths run the same kernel row by row, so an accepted
      // row's state is bit-identical to the plain decode it stands for.
      const auto r =
          recurrent_tentative_
              ? states_->tentative(size_t(state_index), uint32_t(layer),
                                   start, w, dev(in[0]), dev(in[1]),
                                   dev(in[2]), int(rows), out)
              : states_->commit(size_t(state_index), uint32_t(layer), start,
                                w, dev(in[0]), dev(in[1]), dev(in[2]),
                                int(rows), out);
      if (!r) return std::unexpected(fail(r.error()));
      ok = true;
      break;
    }
    case OpKind::HcInit: {
      // Expand the embedding [rows, dim] into the hyper-connection residual
      // streams [rows, streams*dim], stream-major within each row.
      int64_t dim_i = 0, streams_i = 0;
      if (!attr_i(*node, "dim", dim_i) ||
          !attr_i(*node, "streams", streams_i) || dim_i <= 0 ||
          streams_i <= 0 || in.empty() || !in[0].on_device) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t x_bytes = in[0].device.size_bytes;
      if (x_bytes == 0 || x_bytes % (dim * sizeof(float)) != 0) {
        ok = false;
        break;
      }
      const uint64_t rows = x_bytes / (dim * sizeof(float));
      if (out_bytes != rows * streams * dim * sizeof(float) ||
          rows * streams > 0x7fffffffULL || dim > 0x7fffffffULL ||
          streams > 0x7fffffffULL) {
        ok = false;
        break;
      }
      ok = nn::cuda::hc_init_dev(dev(in[0]), out, int(rows), int(dim),
                                 int(streams));
      break;
    }
    case OpKind::HcMix: {
      // The hyper-connection mixer: grouped RMSNorm over the streams, the
      // low-rank gate and the stream mean. A mixer with `has_inject` also
      // writes the [rows, streams] injection logits as its second result
      // (extra_handle), mirroring the CPU reference's out2. A mixer marked
      // `pre_norm` consumes streams the preceding combine already normalized
      // (FuseHyperConnectionPass), so its own norm step is skipped.
      int64_t dim_i = 0, streams_i = 0, rank_i = 0, has_inject = 0;
      int64_t slot_down_i = 0, slot_up_i = 0, slot_inject_i = 0;
      int64_t pre_norm_i = 0;
      attr_i(*node, "pre_norm", pre_norm_i);
      const bool pre = pre_norm_i != 0;
      if (!attr_i(*node, "dim", dim_i) ||
          !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "rank", rank_i) ||
          !attr_i(*node, "slot_down", slot_down_i) ||
          !attr_i(*node, "slot_up", slot_up_i) ||
          !attr_i(*node, "has_inject", has_inject) || dim_i <= 0 ||
          streams_i <= 0 || rank_i <= 0 || in.empty() || !in[0].on_device) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t rank = uint64_t(rank_i), hc_dim = streams * dim;
      const uint64_t rows = row_count();
      if (rows == 0 ||
          in[0].device.size_bytes != rows * hc_dim * sizeof(float) ||
          out_bytes != rows * dim * sizeof(float) ||
          rows * hc_dim > 0x7fffffffULL || rows * rank > 0x7fffffffULL ||
          hc_dim > 0x7fffffffULL || rank > 0x7fffffffULL ||
          dim > 0x7fffffffULL) {
        ok = false;
        break;
      }
      std::span<const float> norm;
      if (!pre) {
        norm = fweight(slot);
        if (norm.size() < hc_dim) {
          ok = false;
          break;
        }
      }
      const quant::QuantizedTensor& down =
          qweight(static_cast<model::WeightSlot>(slot_down_i));
      const quant::QuantizedTensor& up =
          qweight(static_cast<model::WeightSlot>(slot_up_i));
      const bool inject = has_inject != 0;
      const quant::QuantizedTensor* inject_w = nullptr;
      if (inject) {
        if (!attr_i(*node, "slot_inject", slot_inject_i) ||
            node->outputs.size() < 2) {
          ok = false;
          break;
        }
        inject_w = &qweight(static_cast<model::WeightSlot>(slot_inject_i));
        const auto* res_td = graph_.find_tensor(node->outputs[1]);
        if (!res_td) {
          ok = false;
          break;
        }
        extra_bytes = res_td->dynamic_stride_bytes != 0
                          ? res_td->dynamic_stride_bytes * segment_extent_ +
                                res_td->dynamic_base_bytes
                          : res_td->size_bytes;
        extra_alloc = res_td->dynamic_stride_bytes != 0 ? res_td->size_bytes
                                                        : extra_bytes;
        if (extra_bytes < rows * streams * sizeof(float)) {
          ok = false;
          break;
        }
        extra_handle = device::acquire(extra_alloc);
        if (!extra_handle) {
          ok = false;
          break;
        }
      }
      const float alpha = 1.0f / float(streams);
      // Single-row q8_1 fast path (the decode step): quantize the normalized
      // streams once, share that quantization between the down and inject
      // gemvs, fuse scale+SiLU+quantize of the low-rank activation, and fuse
      // the gate sigmoid into the stream reduction. Bit-identical to the
      // sequence below (same q8_1 blocks, same dp4a vec_dot, same _rn ops).
      if (pre && rows == 1 &&
          runtime::feature_enabled(runtime::Feature::Q8_1Dispatch) &&
          hc_dim % 32 == 0 && rank % 32 == 0) {
        auto q8_1_weight = [](const quant::QuantizedTensor& w, uint64_t cols,
                              uint64_t rws) {
          if (!w.valid() || w.dims().size() != 2 || w.dims()[0] != cols ||
              w.dims()[1] != rws)
            return false;
          switch (w.type()) {
            case quant::QuantType::Q3_K:
            case quant::QuantType::Q4_K:
            case quant::QuantType::Q5_K:
            case quant::QuantType::Q6_K:
            case quant::QuantType::Q5_0:
            case quant::QuantType::Q8_0:
            case quant::QuantType::Q4_0:
            case quant::QuantType::IQ3_XXS:
            case quant::QuantType::IQ3_S:
            case quant::QuantType::IQ2_S:
              return true;
            default:
              return false;  // IQ4_NL has no q8_1 gemv
          }
        };
        if (q8_1_weight(down, hc_dim, rank) &&
            q8_1_weight(up, rank, hc_dim) &&
            (!inject || q8_1_weight(*inject_w, hc_dim, streams))) {
          const uint64_t xq_bytes =
              (hc_dim / 32) * sizeof(quant::cuda::BlockQ8_1);
          const uint64_t lo_bytes = rank * sizeof(float);
          const uint64_t loq_bytes =
              (rank / 32) * sizeof(quant::cuda::BlockQ8_1);
          const uint64_t gate_bytes = hc_dim * sizeof(float);
          const uint64_t bsz[4] = {xq_bytes, lo_bytes, loq_bytes, gate_bytes};
          const uint64_t bufs[4] = {device::acquire(xq_bytes),
                                    device::acquire(lo_bytes),
                                    device::acquire(loq_bytes),
                                    device::acquire(gate_bytes)};
          if (bufs[0] && bufs[1] && bufs[2] && bufs[3]) {
            auto* xq = reinterpret_cast<quant::cuda::BlockQ8_1*>(dev_mut(bufs[0]));
            auto* loq = reinterpret_cast<quant::cuda::BlockQ8_1*>(dev_mut(bufs[2]));
            float* lo_p = dev_mut(bufs[1]);
            float* gate_p = dev_mut(bufs[3]);
            ok = quant::cuda::quantize_q8_1_dev(dev(in[0]), xq,
                                                int(hc_dim / 32)) &&
                 quant::cuda::gemv_q8_1_dev(down, xq, lo_p) &&
                 (!inject || quant::cuda::gemv_q8_1_dev(
                                 *inject_w, xq, dev_mut(extra_handle))) &&
                 nn::cuda::hc_scale_silu_quant_dev(lo_p, alpha, loq,
                                                   int(rank / 32)) &&
                 quant::cuda::gemv_q8_1_dev(up, loq, gate_p) &&
                 nn::cuda::hc_sigmoid_reduce_dev(dev(in[0]), gate_p, out,
                                                 int(rows), int(dim),
                                                 int(streams), alpha);
            for (int i = 0; i < 4; ++i) device::release(bufs[i], bsz[i]);
            break;
          }
          for (int i = 0; i < 4; ++i) device::release(bufs[i], bsz[i]);
        }
      }
      // Scratch: the per-stream normalized input (only when this mixer still
      // has to normalize), the low-rank projection and the gate logits.
      const uint64_t xn_bytes = pre ? 0 : rows * hc_dim * sizeof(float);
      const uint64_t lo_bytes = rows * rank * sizeof(float);
      const uint64_t gate_bytes = rows * hc_dim * sizeof(float);
      const uint64_t bufs[3] = {device::acquire(xn_bytes),
                                device::acquire(lo_bytes),
                                device::acquire(gate_bytes)};
      const uint64_t bsz[3] = {xn_bytes, lo_bytes, gate_bytes};
      if ((xn_bytes != 0 && !bufs[0]) || !bufs[1] || !bufs[2]) {
        for (int i = 0; i < 3; ++i) device::release(bufs[i], bsz[i]);
        ok = false;
        break;
      }
      const int rws = int(rows), hc = int(hc_dim), rk = int(rank);
      const float* xn_p = pre ? dev(in[0]) : dev_mut(bufs[0]);
      float* lo_p = dev_mut(bufs[1]);
      float* gate_p = dev_mut(bufs[2]);
      // Verify rows are the single-row decode step's arithmetic at pos+i: the
      // decode reaches matmul_f32_dev at n == 1 (q8_1 dp4a gemv), while the
      // n > 1 batched form takes MMQ / IQ-MMA / cuBLAS tiles that reorder the
      // K reduction. Use the row-invariant matvec for verify rows so a draft
      // decision sees the same logits the plain decode would.
      int64_t verify_rows = 0;
      const bool verify_multi = verify_attr(verify_rows) && verify_rows > 1;
      auto hc_matmul = [&](const quant::QuantizedTensor& W, const float* x,
                           float* y, int nrows) -> bool {
        if (!verify_multi) return quant::cuda::matmul_f32_dev(W, x, y, nrows);
        if (quant::cuda::matvec_f32_rows_dev(W, x, y, nrows)) return true;
        const int cols = int(W.dims()[0]), rs = int(W.dims()[1]);
        for (int r = 0; r < nrows; ++r)
          if (!quant::cuda::matvec_f32_dev(W, x + size_t(r) * cols,
                                           y + size_t(r) * rs))
            return false;
        return true;
      };
      ok = (pre || nn::cuda::hc_group_norm_dev(norm.first(hc_dim), dev(in[0]),
                                               eps, dev_mut(bufs[0]), rws,
                                               int(streams), int(dim))) &&
           hc_matmul(down, xn_p, lo_p, rws) &&
           nn::cuda::scale_dev(lo_p, alpha, lo_p, rws * rk) &&
           nn::cuda::silu_dev(lo_p, lo_p, rws * rk) &&
           hc_matmul(up, lo_p, gate_p, rws) &&
           nn::cuda::sigmoid_dev(gate_p, gate_p, rws * hc) &&
           nn::cuda::hc_mix_reduce_dev(xn_p, gate_p, out, rws, int(dim),
                                       int(streams), alpha) &&
           (!inject || hc_matmul(*inject_w, xn_p, dev_mut(extra_handle),
                                 rws));
      for (int i = 0; i < 3; ++i) device::release(bufs[i], bsz[i]);
      break;
    }
    case OpKind::HcCombine: {
      // The hyper-connection combine: each stream advances by the block output
      // weighted by 2*sigmoid(inject_s / streams). A combine marked
      // `norm_slot`/`norm_layer` (FuseHyperConnectionPass) also writes the
      // per-stream RMSNorm of its output as its second result, using the norm
      // weight of the mixer that consumes it.
      int64_t dim_i = 0, streams_i = 0, norm_slot_i = 0, norm_layer_i = 0;
      if (!attr_i(*node, "dim", dim_i) ||
          !attr_i(*node, "streams", streams_i) || dim_i <= 0 ||
          streams_i <= 0 || in.size() < 3 || !in[0].on_device ||
          !in[1].on_device || !in[2].on_device) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t hc_dim = streams * dim, rows = row_count();
      if (rows == 0 ||
          in[0].device.size_bytes != rows * hc_dim * sizeof(float) ||
          in[1].device.size_bytes != rows * dim * sizeof(float) ||
          in[2].device.size_bytes != rows * streams * sizeof(float) ||
          out_bytes != rows * hc_dim * sizeof(float) ||
          rows * hc_dim > 0x7fffffffULL || dim > 0x7fffffffULL ||
          streams > 0x7fffffffULL) {
        ok = false;
        break;
      }
      const float alpha = 1.0f / float(streams);
      if (!attr_i(*node, "norm_slot", norm_slot_i)) {
        ok = nn::cuda::hc_combine_dev(dev(in[0]), dev(in[1]), dev(in[2]), out,
                                      int(rows), int(dim), int(streams),
                                      alpha);
        break;
      }
      if (node->outputs.size() < 2 ||
          !attr_i(*node, "norm_layer", norm_layer_i)) {
        ok = false;
        break;
      }
      const auto* res_td = graph_.find_tensor(node->outputs[1]);
      if (!res_td) {
        ok = false;
        break;
      }
      extra_bytes = res_td->dynamic_stride_bytes != 0
                        ? res_td->dynamic_stride_bytes * segment_extent_ +
                              res_td->dynamic_base_bytes
                        : res_td->size_bytes;
      extra_alloc = res_td->dynamic_stride_bytes != 0 ? res_td->size_bytes
                                                      : extra_bytes;
      if (extra_bytes < rows * hc_dim * sizeof(float)) {
        ok = false;
        break;
      }
      extra_handle = device::acquire(extra_alloc);
      if (!extra_handle) {
        ok = false;
        break;
      }
      const std::span<const float> norm = fweight_at(
          static_cast<model::WeightSlot>(norm_slot_i), norm_layer_i);
      if (norm.size() < hc_dim) {
        ok = false;
        break;
      }
      if (dim * sizeof(float) <= 48 * 1024)
        ok = nn::cuda::hc_combine_norm_dev(
            norm.first(hc_dim), dev(in[0]), dev(in[1]), dev(in[2]), eps, out,
            dev_mut(extra_handle), int(rows), int(dim), int(streams), alpha);
      else
        ok = nn::cuda::hc_combine_dev(dev(in[0]), dev(in[1]), dev(in[2]), out,
                                      int(rows), int(dim), int(streams),
                                      alpha) &&
             nn::cuda::hc_group_norm_dev(norm.first(hc_dim), out, eps,
                                         dev_mut(extra_handle), int(rows),
                                         int(streams), int(dim));
      break;
    }
    case OpKind::PleLayer: {
      // The per-layer token-embedding block: the n-gram hash gather from the
      // host table (one row per head dequantized on the host, never uploaded
      // whole), the gated per-stream value, the dilated causal convolution
      // over the state history and the state advance. CUDA twin of the CPU
      // reference.
      int64_t slot_value_i = 0, slot_nk_i = 0, slot_nq_i = 0, slot_nc_i = 0,
              slot_conv_i = 0;
      int64_t state_index = -1, dim_i = 0, streams_i = 0, head_dim_i = 0;
      int64_t ngram_i = 0, hpn_i = 0, kernel_i = 0, eos_i = 0;
      if (!attr_i(*node, "eos", eos_i) || eos_i < 0 ||
          !attr_i(*node, "slot_value", slot_value_i) ||
          !attr_i(*node, "slot_norm_key", slot_nk_i) ||
          !attr_i(*node, "slot_norm_query", slot_nq_i) ||
          !attr_i(*node, "slot_norm_conv", slot_nc_i) ||
          !attr_i(*node, "slot_conv", slot_conv_i) ||
          !attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "dim", dim_i) ||
          !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "head_dim", head_dim_i) ||
          !attr_i(*node, "ngram", ngram_i) ||
          !attr_i(*node, "heads_per_ngram", hpn_i) ||
          !attr_i(*node, "kernel", kernel_i) || dim_i <= 0 || streams_i <= 0 ||
          head_dim_i <= 0 || ngram_i < 2 || hpn_i <= 0 || kernel_i <= 0 ||
          in.size() < 3) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size() ||
          states_->kind(size_t(state_index)) != StateKind::Ple ||
          !in[0].on_device || in[1].on_device || in[2].on_device) {
        ok = false;
        break;
      }
      PleStateDev& ps = states_->ple(size_t(state_index));
      const uint64_t pd = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t hc_dim = streams * pd;
      const uint64_t head_dim = uint64_t(head_dim_i);
      const uint64_t ngram = uint64_t(ngram_i);
      const uint64_t hpn = uint64_t(hpn_i);
      const uint64_t n_heads = (ngram - 1) * hpn;
      const uint64_t emb_dim = n_heads * head_dim;
      const uint64_t kernel = uint64_t(kernel_i), dilation = ngram;
      const uint64_t hist_rows = (kernel - 1) * dilation;
      const uint64_t prev_ids = ngram - 1;
      const uint64_t rows = row_count();
      int64_t vr_attr = 0;
      const bool verify_rows = verify_attr(vr_attr) && vr_attr > 0;
      if (rows == 0 ||
          in[0].device.size_bytes != rows * hc_dim * sizeof(float) ||
          out_bytes != rows * hc_dim * sizeof(float) ||
          (!verify_rows && in[1].host.size() < rows * sizeof(uint64_t)) ||
          (verify_rows && !tokens_buf_) ||
          in[2].host.size() < sizeof(uint64_t) ||
          rows * emb_dim > 0x7fffffffULL || rows * hc_dim > 0x7fffffffULL ||
          rows * pd > 0x7fffffffULL || rows * streams > 0x7fffffffULL ||
          hc_dim > 0x7fffffffULL || emb_dim > 0x7fffffffULL ||
          pd > 0x7fffffffULL || kernel * hc_dim > 0x7fffffffULL) {
        ok = false;
        break;
      }
      uint64_t start = 0;
      std::memcpy(&start, in[2].host.data(), sizeof(start));
      if (cfg.ple_layer_multipliers.size() < ngram ||
          cfg.ple_head_vocab_sizes.size() < n_heads ||
          cfg.ple_head_offsets.size() < n_heads) {
        ok = false;
        break;
      }
      if (!ps.valid() || ps.dims().channels != hc_dim ||
          ps.dims().hist_rows() != hist_rows ||
          ps.dims().prev_ids != prev_ids || ps.ids_count() != prev_ids ||
          ps.hist_floats() != hist_rows * hc_dim) {
        ok = false;
        break;
      }
      if (ps.pos() != start)
        return std::unexpected(fail(
            "ple_state: layer " + std::to_string(layer) +
            " runs from position " + std::to_string(start) +
            ", but its state is at position " + std::to_string(ps.pos())));
      const std::span<const uint16_t> key_w =
          model::weight_bf16(model_->weights, {slot, weight_layer});
      const std::span<const uint16_t> value_w = model::weight_bf16(
          model_->weights,
          {static_cast<model::WeightSlot>(slot_value_i), weight_layer});
      const std::span<const float> key_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nk_i));
      const std::span<const float> query_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nq_i));
      const std::span<const float> conv_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_nc_i));
      const std::span<const float> conv_w =
          fweight(static_cast<model::WeightSlot>(slot_conv_i));
      if (key_norm_w.size() < hc_dim || query_norm_w.size() < hc_dim ||
          conv_norm_w.size() < hc_dim || conv_w.size() < kernel * hc_dim) {
        ok = false;
        break;
      }
      const quant::QuantizedTensor& table = model_->weights.ple_table;
      const uint64_t eos = uint64_t(eos_i);
      std::vector<uint32_t> ids(static_cast<size_t>(prev_ids));
      if (!device::download(ps.ids_buf().id, ids.data(),
                            prev_ids * sizeof(uint32_t))) {
        ok = false;
        break;
      }
      // Verify rows read their token ids from the staged device slot: the
      // graph's token input is one scalar (the first row's placeholder), while
      // the spine staged the whole batch into tokens_buf_.
      std::vector<uint64_t> verify_tokens;
      const uint64_t* tokens_host =
          reinterpret_cast<const uint64_t*>(in[1].host.data());
      if (verify_rows) {
        verify_tokens.resize(size_t(rows));
        if (!device::download(tokens_buf_.id, verify_tokens.data(),
                              rows * sizeof(uint64_t))) {
          ok = false;
          break;
        }
        tokens_host = verify_tokens.data();
      }
      std::vector<uint64_t> ctx(ngram), idx(n_heads);
      std::vector<float> emb(size_t(rows * emb_dim));
      for (uint64_t r = 0; r < rows && ok; ++r) {
        uint64_t tok = tokens_host[r];
        // The n-gram window: the preceding tokens oldest-first; an EOS among
        // them resets the older entries (the token's own EOS does not).
        ctx[0] = tok;
        bool cut = false;
        for (uint64_t s = 1; s < ngram; ++s) {
          const uint64_t t = ids[prev_ids - s];
          if (cut || t == eos) {
            cut = true;
            ctx[s] = eos;
          } else {
            ctx[s] = t;
          }
        }
        for (uint64_t n = 2; n <= ngram; ++n) {
          uint64_t mixed = ctx[0] * cfg.ple_layer_multipliers[0];
          for (uint64_t j = 1; j < n; ++j)
            mixed ^= ctx[j] * cfg.ple_layer_multipliers[j];
          const uint64_t base = (n - 2) * hpn;
          for (uint64_t g = 0; g < hpn; ++g) {
            const uint64_t h = base + g;
            idx[h] = mixed % cfg.ple_head_vocab_sizes[h] +
                     cfg.ple_head_offsets[h];
          }
        }
        for (uint64_t h = 0; h < n_heads; ++h)
          if (!quant::dequantize_row_f32(
                  table, idx[h],
                  emb.data() + r * emb_dim + h * head_dim, head_dim)) {
            ok = false;
            break;
          }
        for (uint64_t j = 0; j + 1 < prev_ids; ++j) ids[j] = ids[j + 1];
        ids[prev_ids - 1] = uint32_t(tok);
      }
      if (!ok) break;
      // A verify stage leaves the state set to the caller: the kernels update
      // the committed buffers in place and the normalized rows are journaled,
      // so the accepted prefix can be committed (or the batch dropped) after
      // the draft decision. A decode step commits.
      const bool tentative = recurrent_tentative_;
      if (tentative) {
        const auto br = ps.begin_tentative(uint32_t(layer), start, rows);
        if (!br) return std::unexpected(fail(br.error()));
      }
      const uint64_t emb_bytes = rows * emb_dim * sizeof(float);
      const uint64_t key_bytes = rows * hc_dim * sizeof(float);
      const uint64_t val_bytes = rows * pd * sizeof(float);
      const uint64_t sig_bytes = rows * streams * sizeof(float);
      const uint64_t norm_bytes = rows * hc_dim * sizeof(float);
      const uint64_t bufs[5] = {device::acquire(emb_bytes),
                                device::acquire(key_bytes),
                                device::acquire(val_bytes),
                                device::acquire(sig_bytes),
                                device::acquire(norm_bytes)};
      const uint64_t bsz[5] = {emb_bytes, key_bytes, val_bytes, sig_bytes,
                               norm_bytes};
      bool alloc_ok = true;
      for (int i = 0; i < 5; ++i)
        if (!bufs[i]) alloc_ok = false;
      if (!alloc_ok) {
        for (int i = 0; i < 5; ++i) device::release(bufs[i], bsz[i]);
        if (tentative) ps.discard();
        ok = false;
        break;
      }
      float* emb_p = dev_mut(bufs[0]);
      float* key_p = dev_mut(bufs[1]);
      float* val_p = dev_mut(bufs[2]);
      float* sig_p = dev_mut(bufs[3]);
      float* norm_p = dev_mut(bufs[4]);
      float* hist_p = hist_rows > 0 ? dev_mut(ps.hist_buf().id) : nullptr;
      const float inv_sqrt_d = 1.0f / std::sqrt(float(pd));
      ok = device::upload(emb.data(), bufs[0], emb_bytes) &&
           nn::cuda::cast_bf16_dev(emb_p, int(rows * emb_dim)) &&
           nn::cuda::matvec_bf16_dev(key_w, int(emb_dim), emb_p, key_p,
                                     int(hc_dim), int(rows)) &&
           nn::cuda::matvec_bf16_dev(value_w, int(emb_dim), emb_p, val_p,
                                     int(pd), int(rows)) &&
           nn::cuda::ple_norm_gate_dev(
               key_p, dev(in[0]), val_p, key_norm_w.first(hc_dim),
               query_norm_w.first(hc_dim), conv_norm_w.first(hc_dim), eps,
               inv_sqrt_d, sig_p, norm_p, int(rows), int(pd), int(streams)) &&
           nn::cuda::ple_conv_out_dev(
               dev(in[0]), val_p, sig_p, norm_p, hist_p,
               conv_w.first(kernel * hc_dim), out, int(rows), int(pd),
               int(streams), int(kernel), int(dilation)) &&
           (hist_rows == 0 ||
            nn::cuda::ple_hist_update_dev(hist_p, norm_p, int(rows),
                                          int(hist_rows), int(hc_dim))) &&
           device::upload(ids.data(), ps.ids_buf().id,
                          prev_ids * sizeof(uint32_t));
      std::expected<void, std::string> jr{};
      if (ok && tentative)
        jr = ps.journal(uint32_t(layer), start, rows, norm_p, tokens_host);
      for (int i = 0; i < 5; ++i) device::release(bufs[i], bsz[i]);
      if (!ok || (tentative && !jr)) {
        if (tentative) ps.discard();
        if (!ok) break;
        return std::unexpected(fail(jr.error()));
      }
      if (!tentative) {
        const auto cr = ps.commit(uint32_t(layer), start, rows);
        if (!cr) return std::unexpected(fail(cr.error()));
      }
      break;
    }
    case OpKind::QsaAttention: {
      // Indexer-selected grouped attention: the indexer's key/query
      // projections, the pooled key ring and selection, then dense GQA over
      // the selected cells. The op appends its K/V rows to the block's cache
      // as it goes.
      int64_t kv_src_i = layer, state_index = -1;
      int64_t slot_qp_i = 0, slot_kp_i = 0, slot_qn_i = 0, slot_kn_i = 0;
      int64_t idx_heads_i = 0, idx_klen_i = 0, idx_topk_i = 0, idx_pool_i = 0,
              idx_rot_i = 0;
      if (!attr_i(*node, "kv_source_layer", kv_src_i) ||
          !attr_i(*node, "state", state_index) || state_index < 0 ||
          !attr_i(*node, "slot_q_proj", slot_qp_i) ||
          !attr_i(*node, "slot_k_proj", slot_kp_i) ||
          !attr_i(*node, "slot_q_norm", slot_qn_i) ||
          !attr_i(*node, "slot_k_norm", slot_kn_i) ||
          !attr_i(*node, "idx_heads", idx_heads_i) ||
          !attr_i(*node, "idx_key_length", idx_klen_i) ||
          !attr_i(*node, "idx_top_k", idx_topk_i) ||
          !attr_i(*node, "idx_pool", idx_pool_i) ||
          !attr_i(*node, "idx_rot_dims", idx_rot_i) || idx_heads_i <= 0 ||
          idx_klen_i <= 0 || idx_topk_i <= 0 || idx_pool_i <= 0 ||
          idx_rot_i < 0 || in.size() < 5) {
        ok = false;
        break;
      }
      if (!states_ || size_t(state_index) >= states_->size() ||
          states_->kind(size_t(state_index)) != StateKind::Qsa ||
          layer < 0 || !caches_) {
        ok = false;
        break;
      }
      const uint32_t cache_layer =
          kv_src_i >= 0 ? uint32_t(kv_src_i) : uint32_t(layer);
      if (cache_layer >= caches_->size()) {
        ok = false;
        break;
      }
      KvCacheDev& cache = (*caches_)[cache_layer];
      QsaStateDev& qs = states_->qsa(size_t(state_index));
      if (!cache.k_buf || !cache.v_buf) {
        ok = false;
        break;
      }
      const model::LayerConfig& qlc = cfg.layer_config(uint32_t(layer));
      const uint64_t rows = row_count();
      const uint64_t qd = cfg.embedding_length;
      const uint64_t key_len = uint64_t(idx_klen_i);
      const uint64_t idx_heads = uint64_t(idx_heads_i);
      const uint64_t pool = uint64_t(idx_pool_i);
      const uint64_t top_k = uint64_t(idx_topk_i);
      const uint64_t rot = uint64_t(idx_rot_i);
      const uint64_t q_width = uint64_t(qlc.n_heads_q) * qlc.head_dim;
      const uint64_t kv_width = cache.n_heads_kv * cache.head_dim;
      if (rows == 0 || !in[0].on_device || !in[1].on_device ||
          !in[2].on_device || !in[3].on_device || in[4].on_device ||
          in[0].device.size_bytes != rows * qd * sizeof(float) ||
          in[1].device.size_bytes != rows * q_width * sizeof(float) ||
          in[2].device.size_bytes != rows * kv_width * sizeof(float) ||
          in[3].device.size_bytes != rows * kv_width * sizeof(float) ||
          out_bytes != rows * q_width * sizeof(float) ||
          in[4].host.size() < sizeof(uint64_t)) {
        ok = false;
        break;
      }
      uint64_t start = 0;
      std::memcpy(&start, in[4].host.data(), sizeof(start));
      const uint64_t max_pools = qs.dims().max_pools();
      if (!qs.valid() || qs.dims().key_length != key_len ||
          qs.dims().heads != idx_heads || qs.dims().pool != pool ||
          max_pools == 0 || qs.pooled_floats() < max_pools * key_len ||
          qs.raw_floats() < pool * key_len) {
        ok = false;
        break;
      }
      if (qs.pos() != start)
        return std::unexpected(fail(
            "qsa_state: layer " + std::to_string(layer) +
            " runs from position " + std::to_string(start) +
            ", but its state is at position " + std::to_string(qs.pos())));
      if (cache.n_slots == 0 || start > UINT64_MAX - rows ||
          (start + rows - 1) / pool >= max_pools) {
        ok = false;
        break;
      }
      const std::span<const uint16_t> q_proj = model::weight_bf16(
          model_->weights,
          {static_cast<model::WeightSlot>(slot_qp_i), weight_layer});
      const std::span<const uint16_t> k_proj = model::weight_bf16(
          model_->weights,
          {static_cast<model::WeightSlot>(slot_kp_i), weight_layer});
      const std::span<const float> q_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_qn_i));
      const std::span<const float> k_norm_w =
          fweight(static_cast<model::WeightSlot>(slot_kn_i));
      if (q_norm_w.size() < key_len || k_norm_w.size() < key_len) {
        ok = false;
        break;
      }
      double attn_scale = 1.0;
      attr_f(*node, "scale", attn_scale);
      const uint64_t cap = top_k / pool;
      const uint64_t nv_max =
          std::min<uint64_t>((start + rows) / pool, max_pools);
      bool ranking = false;
      for (uint64_t r = 0; r < rows && !ranking; ++r) {
        const uint64_t nv =
            std::min<uint64_t>((start + r + 1) / pool, max_pools);
        if (nv > std::min<uint64_t>(nv, cap)) ranking = true;
      }
      const uint64_t max_sel = std::min<uint64_t>(max_pools, cap);
      const uint64_t sel_stride = max_sel > 0 ? max_sel : 1;
      uint64_t pad = 1;
      while (pad < nv_max && pad < (1ULL << 20)) pad <<= 1;
      const uint64_t max_cells = sel_stride * pool + pool;
      if (pad < nv_max || qlc.head_dim == 0 || (qlc.head_dim % 32) != 0 ||
          qlc.head_dim > 512 || qlc.n_heads_q == 0 ||
          cache.n_heads_kv == 0 ||
          (qlc.n_heads_q % cache.n_heads_kv) != 0 ||
          uint64_t(qlc.head_dim) != cache.head_dim || rows > 0x7fffffffULL ||
          key_len > 0x7fffffffULL || idx_heads > 0x7fffffffULL ||
          pool > 0x7fffffffULL || max_pools > 0x7fffffffULL ||
          sel_stride > 0x7fffffffULL || max_cells > 0x7fffffffULL ||
          pad > 0x7fffffffULL || qd > 0x7fffffffULL ||
          kv_width > 0x7fffffffULL || q_width > 0x7fffffffULL ||
          rows * qd > 0x7fffffffULL || rows * key_len > 0x7fffffffULL ||
          rows * idx_heads * key_len > 0x7fffffffULL ||
          idx_heads * key_len > 0x7fffffffULL ||
          max_cells * 4 * sizeof(float) > 96 * 1024) {
        ok = false;
        break;
      }
      // A verify stage leaves the state set to the caller: the pool update
      // writes the committed ring in place and the raw keys are journaled, so
      // the accepted prefix can be committed (or the batch dropped) after the
      // draft decision. A decode step commits.
      const bool tentative = recurrent_tentative_;
      if (tentative) {
        const auto br = qs.begin_tentative(uint32_t(layer), start, rows);
        if (!br) return std::unexpected(fail(br.error()));
      }
      const uint64_t h_bytes = rows * qd * sizeof(float);
      const uint64_t kraw_bytes = rows * key_len * sizeof(float);
      const uint64_t qidx_bytes = rows * idx_heads * key_len * sizeof(float);
      const uint64_t pos_bytes = sizeof(uint64_t);
      const uint64_t sel_bytes = rows * sel_stride * sizeof(int32_t);
      const uint64_t nsel_bytes = rows * sizeof(int32_t);
      const uint64_t sc_bytes = ranking ? rows * pad * sizeof(float) : 0;
      const uint64_t kid_bytes = ranking ? rows * pad * sizeof(int32_t) : 0;
      const uint64_t bufs[9] = {device::acquire(h_bytes),
                                device::acquire(kraw_bytes),
                                device::acquire(qidx_bytes),
                                device::acquire(qidx_bytes),
                                device::acquire(pos_bytes),
                                device::acquire(sel_bytes),
                                device::acquire(nsel_bytes),
                                ranking ? device::acquire(sc_bytes) : 0,
                                ranking ? device::acquire(kid_bytes) : 0};
      const uint64_t bsz[9] = {h_bytes, kraw_bytes, qidx_bytes, qidx_bytes,
                               pos_bytes, sel_bytes, nsel_bytes, sc_bytes,
                               kid_bytes};
      bool alloc_ok = true;
      for (int i = 0; i < 9; ++i)
        if (bsz[i] != 0 && bufs[i] == 0) alloc_ok = false;
      if (!alloc_ok) {
        for (int i = 0; i < 9; ++i)
          if (bufs[i]) device::release(bufs[i], bsz[i]);
        if (tentative) qs.discard();
        ok = false;
        break;
      }
      float* h_p = dev_mut(bufs[0]);
      ok = device::upload(&start, bufs[4], pos_bytes) &&
           device::device_copy(in[0].device.handle, bufs[0], h_bytes) &&
           nn::cuda::cast_bf16_dev(h_p, int(rows * qd)) &&
           nn::cuda::matvec_bf16_dev(k_proj, int(qd), h_p, dev_mut(bufs[1]),
                                     int(key_len), int(rows)) &&
           nn::cuda::matvec_bf16_dev(q_proj, int(qd), h_p, dev_mut(bufs[2]),
                                     int(idx_heads * key_len), int(rows)) &&
           nn::cuda::qsa_pool_update_dev(
               dev_mut(bufs[1]), dev_mut(qs.raw_buf().id),
               dev_mut(qs.pooled_buf().id), k_norm_w.first(key_len), eps,
               start, int(rows), int(key_len), int(pool), int(max_pools),
               qlc.rope_base, int(rot)) &&
           nn::cuda::rms_norm_heads_dev(q_norm_w.first(key_len),
                                        dev_mut(bufs[2]), eps,
                                        dev_mut(bufs[3]), int(key_len),
                                        int(idx_heads), nullptr, int(rows)) &&
           nn::cuda::rope_neox_heads_batched_dev_pos(
               dev_mut(bufs[3]), int(key_len), int(idx_heads), int(rows),
               reinterpret_cast<const uint64_t*>(uintptr_t(bufs[4])),
               qlc.rope_base, 1.0f, std::span<const float>{}, rot, 1.0f) &&
           nn::cuda::qsa_select_dev(
               dev_mut(bufs[3]), dev_mut(qs.pooled_buf().id),
               ranking ? dev_mut(bufs[7]) : nullptr,
               ranking ? reinterpret_cast<int*>(dev_mut(bufs[8])) : nullptr,
               reinterpret_cast<int*>(dev_mut(bufs[5])),
               reinterpret_cast<int*>(dev_mut(bufs[6])), start, int(rows),
               int(idx_heads), int(key_len), int(pool), int(top_k),
               int(max_pools), int(nv_max), int(sel_stride), int(pad)) &&
           nn::cuda::kv_append_batched_dev(
               dev_mut(cache.k_buf.id), dev_mut(cache.v_buf.id), dev(in[2]),
               dev(in[3]), start, cache.n_slots, int(kv_width), int(rows),
               cache.f16(), cache.q8(), int(cache.head_dim)) &&
           nn::cuda::qsa_attention_dev(
               dev(in[1]),
               reinterpret_cast<const void*>(uintptr_t(cache.k_buf.id)),
               reinterpret_cast<const void*>(uintptr_t(cache.v_buf.id)),
               cache.f16(), cache.q8(), int(cache.head_dim),
               reinterpret_cast<const int*>(dev_mut(bufs[5])),
               reinterpret_cast<const int*>(dev_mut(bufs[6])), out, start,
               int(rows), int(qlc.n_heads_q), int(cache.n_heads_kv),
               int(pool), int(sel_stride), int(max_cells), cache.n_slots,
               float(attn_scale));
      std::expected<void, std::string> jr{};
      if (ok && tentative)
        jr = qs.journal(uint32_t(layer), start, rows, dev_mut(bufs[1]),
                        k_norm_w.first(key_len), eps, qlc.rope_base, int(rot));
      for (int i = 0; i < 9; ++i)
        if (bufs[i]) device::release(bufs[i], bsz[i]);
      if (!ok || (tentative && !jr)) {
        if (tentative) qs.discard();
        if (!ok) break;
        return std::unexpected(fail(jr.error()));
      }
      if (!tentative) {
        const auto cr = qs.commit(uint32_t(layer), start, rows);
        if (!cr) return std::unexpected(fail(cr.error()));
      }
      break;
    }
    case OpKind::MtpPrelude: {
      // The MTP tower's entry projection (round 36): normalize the token
      // embedding and every hidden stream (the resident `hin` buffer), then
      // concatenate [e_norm; h_norm_s] per row and stream and project with
      // eh_proj into stream-major residual rows. The input is the embedding
      // [rows, dim]; the result is [rows, streams*dim].
      int64_t dim_i = 0, streams_i = 0, slot_eh_i = 0, slot_en_i = 0,
              slot_hn_i = 0;
      double eps_d = eps;
      attr_f(*node, "eps", eps_d);
      if (!attr_i(*node, "dim", dim_i) || !attr_i(*node, "streams", streams_i) ||
          !attr_i(*node, "slot_enorm", slot_en_i) ||
          !attr_i(*node, "slot_hnorm", slot_hn_i) ||
          !attr_i(*node, "slot_eh_proj", slot_eh_i) || dim_i <= 0 ||
          streams_i <= 0 || !mtp_hidden_ || !mtp_hidden_->valid() ||
          in.empty() || !in[0].on_device ||
          mtp_hidden_->hc_dim() != uint64_t(dim_i) * uint64_t(streams_i)) {
        ok = false;
        break;
      }
      const uint64_t dim = uint64_t(dim_i), streams = uint64_t(streams_i);
      const uint64_t hc_dim = dim * streams;
      const uint64_t emb_bytes = in[0].device.size_bytes;
      if (emb_bytes == 0 || emb_bytes % (dim * sizeof(float)) != 0) {
        ok = false;
        break;
      }
      const uint64_t rows = emb_bytes / (dim * sizeof(float));
      if (rows == 0 || rows > mtp_hidden_->capacity() ||
          uint64_t(out_n) != rows * hc_dim) {
        ok = false;
        break;
      }
      const std::span<const float> enorm =
          fweight(static_cast<model::WeightSlot>(slot_en_i));
      const std::span<const float> hnorm =
          fweight(static_cast<model::WeightSlot>(slot_hn_i));
      const quant::QuantizedTensor& eh =
          qweight(static_cast<model::WeightSlot>(slot_eh_i));
      if (enorm.size() < dim || hnorm.size() < hc_dim || !eh.valid()) {
        ok = false;
        break;
      }
      const uint64_t en_bytes = rows * dim * sizeof(float);
      const uint64_t hn_bytes = rows * hc_dim * sizeof(float);
      const uint64_t cat_bytes = rows * streams * 2 * dim * sizeof(float);
      const uint64_t bufs[3] = {device::acquire(en_bytes),
                                device::acquire(hn_bytes),
                                device::acquire(cat_bytes)};
      const uint64_t bsz[3] = {en_bytes, hn_bytes, cat_bytes};
      bool alloc_ok = true;
      for (int i = 0; i < 3; ++i)
        if (bufs[i] == 0) alloc_ok = false;
      if (!alloc_ok) {
        for (int i = 0; i < 3; ++i)
          if (bufs[i]) device::release(bufs[i], bsz[i]);
        ok = false;
        break;
      }
      ok = nn::cuda::rms_norm_dev(enorm.first(dim), dev(in[0]), float(eps_d),
                                  dev_mut(bufs[0]), int(dim), nullptr,
                                  int(rows)) &&
           nn::cuda::hc_group_norm_dev(
               hnorm.first(hc_dim), dev_mut(mtp_hidden_->hin_buf().id),
               float(eps_d), dev_mut(bufs[1]), int(rows), int(streams),
               int(dim)) &&
           nn::cuda::mtp_concat_dev(dev_mut(bufs[0]), dev_mut(bufs[1]),
                                    dev_mut(bufs[2]), int(rows), int(dim),
                                    int(streams));
      if (ok) {
        const int n = int(rows * streams);
        if (!quant::cuda::matvec_f32_rows_dev(eh, dev_mut(bufs[2]), out, n)) {
          ok = true;
          for (int r = 0; r < n && ok; ++r)
            ok = quant::cuda::matvec_f32_dev(
                eh, dev_mut(bufs[2]) + uint64_t(r) * 2 * dim,
                out + uint64_t(r) * dim);
        }
      }
      for (int i = 0; i < 3; ++i) device::release(bufs[i], bsz[i]);
      break;
    }
    case OpKind::MtpCapture: {
      // Side-effect-only: copy the trunk / draft residual rows into the MTP
      // hidden buffers (dest 0: hcap, dest 1: hin), stream-major as given.
      int64_t dest = 0;
      if (!attr_i(*node, "dest", dest) || !mtp_hidden_ ||
          !mtp_hidden_->valid() || in.empty() || !in[0].on_device ||
          (dest != 0 && dest != 1)) {
        ok = false;
        break;
      }
      const uint64_t hc_dim = mtp_hidden_->hc_dim();
      const uint64_t bytes = in[0].device.size_bytes;
      if (bytes == 0 || bytes % (hc_dim * sizeof(float)) != 0) {
        ok = false;
        break;
      }
      const uint64_t rows = bytes / (hc_dim * sizeof(float));
      if (rows > mtp_hidden_->capacity()) {
        ok = false;
        break;
      }
      const auto cr =
          dest == 0
              ? mtp_hidden_->copy_device_to_hcap(0, dev(in[0]), rows)
              : mtp_hidden_->copy_device_to_hin(0, dev(in[0]), rows);
      if (!cr) ok = false;
      break;
    }
    default:
      // An op this backend has no device kernel for: the placement pass routed
      // a host-only op to the device.
      ok = false;
      break;
  }
  if (nvtx_enabled()) nvtxRangePop();

  if (!ok) {
    if (extra_handle) device::release(extra_handle, extra_alloc);
    for (const auto& e : sibling_outs) device::release(e.first, e.second);
    // A borrowed buffer belongs to the input value; the executor still owns it.
    if (!borrowed) device::release(out_handle, alloc_bytes);
    return std::unexpected(fail("Sonic CUDA kernel failed for node '" + node->name +
                                "'"));
  }

  // A side-effect-only node (KvAppend) has an orphaned dummy output that
  // the planner drops from task.outputs, so return zero outputs to match the
  // task's declared output count. The output buffer was allocated but is never
  // consumed; release it rather than leak it.
  if (task.outputs.empty()) {
    if (!borrowed) device::release(out_handle, alloc_bytes);
    for (const auto& e : sibling_outs) device::release(e.first, e.second);
    return std::vector<TensorValue>{};
  }

  // Round 17 D: a decode block's output residual is where the next block's
  // experts can be predicted and uploaded under the block that follows.
  if (moe_prefetch_ && !sonicboom::cuda::boom_capturing())
    prefetch_after_residual(out_td->name, out_handle, out_bytes);

  // Debug dump (node_dump.h): the first output, read back synchronously. The
  // dump covers the uncaptured path only — a capture's memcpy cannot be
  // recorded. The dump names the node by its first output's tensor name (the
  // emitter's unique name; the runtime node name is the shared op kind).
  if (dump_ && !sonicboom::cuda::boom_capturing()) {
    std::vector<std::byte> host(out_bytes);
    if (device::download(out_handle, host.data(), out_bytes))
      dump_->write(out_td->name, host.data(), out_bytes, out_td->dtype);
  }

  // One written buffer per node output, in node order: the first is `out`,
  // then the fused region's second result, then a merged gemv's members. The
  // planner declares a task output only for a result read outside the task (or
  // a graph output); a demand-pruned graph — an interior prefill segment, kept
  // for its cache writes — can leave a multi-result node's extra result with
  // no reader, and the kernel still writes it. Return only the declared
  // results, in the task's order, and hand the unread buffers back to the
  // pool.
  std::vector<std::pair<uint64_t, uint64_t>> written;
  written.emplace_back(out_handle, alloc_bytes);
  if (extra_handle) written.emplace_back(extra_handle, extra_alloc);
  for (const auto& e : sibling_outs) written.push_back(e);

  std::vector<TensorValue> res;
  for (std::size_t k = 0; k < written.size(); ++k) {
    const bool declared =
        k < node->outputs.size() &&
        std::find(task.outputs.begin(), task.outputs.end(), node->outputs[k]) !=
            task.outputs.end();
    if (declared) {
      const uint64_t logical = k == 0                    ? out_bytes
                               : k == 1 && extra_handle ? extra_bytes
                                                        : written[k].second;
      res.push_back(
          TensorValue::from_device(written[k].first, logical));
      continue;
    }
    if (k == 0) {
      // The first buffer is borrowed from a dying input under an in-place
      // mark; that input's value still owns it.
      if (!borrowed) device::release(out_handle, alloc_bytes);
    } else if (k == 1 && extra_handle) {
      device::release(extra_handle, extra_alloc);
    } else {
      device::release(written[k].first, written[k].second);
    }
  }
  return res;
}

} // namespace sonicboom::planner
