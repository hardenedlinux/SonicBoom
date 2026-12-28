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

#include "expert_pool.h"

#include "device_pool.h"
#include "expert_pool_policy.h"
#include "expert_stage_ring.h"
#include "memory_budget.h"

#ifdef SONICBOOM_USE_CUDA
#include "../nn/cuda_stream.h"
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <string_view>
#include <utility>

#include <sys/resource.h>
#include <unistd.h>

namespace sonicboom::planner {

namespace {

// The kernels' zeroed read-ahead tail; a slot's stride is a multiple of it so
// every slot start is too.
constexpr uint64_t kSlotAlignment = 256;

uint64_t align_up(uint64_t n) {
  const uint64_t rem = n % kSlotAlignment;
  return rem == 0 ? n : n + (kSlotAlignment - rem);
}

// Copy `tail` zero bytes to a slot's read-ahead tail. A mixed-type slot can
// have a tail many multiples of kSlotAlignment (a narrower member in a slot
// sized for the widest type), so the zero source is chunked, not assumed to
// be at least `tail` bytes long. The chunk is large enough that an ordinary
// tail goes out as one upload: a 256-byte chunk made every miss issue a
// thousand tiny copies and event records, which dominated select().
constexpr uint64_t kZeroChunk = 1 << 20;
template <typename Put>
bool put_zero_tail(Put&& put, uint64_t base, uint64_t tail) {
  // Zero-initialized .bss, not a one-megabyte .rodata run.
  static std::byte zeros[kZeroChunk];
  for (uint64_t off = 0; off < tail; off += kZeroChunk) {
    const uint64_t chunk = std::min<uint64_t>(kZeroChunk, tail - off);
    if (!put(zeros, base + off, chunk)) return false;
  }
  return true;
}

// Round 31 Part 4: a small deterministic max-flow, used by the placement
// solver's graph cut. One block's graph has one node per expert plus a source
// and a sink; the capacities are the unary device/host costs and the Potts
// join penalties. Edge insertion order is the expert key order, so the chosen
// cut is a function of the statistics alone.
class MaxFlow {
 public:
  explicit MaxFlow(size_t n) : n_(n), g_(n) {}

  void add_edge(int u, int v, double c) {
    add(u, v, c);
    add(v, u, 0.0);
  }
  // A Potts term: cut in either direction, so both residual halves start with
  // the capacity.
  void add_pair(int u, int v, double c) {
    add(u, v, c);
    add(v, u, c);
  }

  double run(int s, int t) {
    double flow = 0.0;
    for (;;) {
      level_.assign(n_, -1);
      std::vector<int> q;
      q.push_back(s);
      level_[size_t(s)] = 0;
      for (size_t h = 0; h < q.size(); ++h) {
        const int u = q[h];
        for (int id : g_[size_t(u)]) {
          const Edge& e = edges_[size_t(id)];
          if (e.cap > kEps && level_[size_t(e.to)] < 0) {
            level_[size_t(e.to)] = level_[size_t(u)] + 1;
            q.push_back(e.to);
          }
        }
      }
      if (level_[size_t(t)] < 0) break;
      it_.assign(n_, 0);
      for (;;) {
        const double f = dfs(s, t, 1.0e300);
        if (f <= kEps) break;
        flow += f;
      }
    }
    return flow;
  }

  // The source side of the minimum cut: nodes reachable from `s` over edges
  // with residual capacity.
  std::vector<char> source_side(int s) const {
    std::vector<char> seen(n_, 0);
    std::vector<int> q;
    q.push_back(s);
    seen[size_t(s)] = 1;
    for (size_t h = 0; h < q.size(); ++h) {
      const int u = q[h];
      for (int id : g_[size_t(u)]) {
        const Edge& e = edges_[size_t(id)];
        if (e.cap > kEps && !seen[size_t(e.to)]) {
          seen[size_t(e.to)] = 1;
          q.push_back(e.to);
        }
      }
    }
    return seen;
  }

 private:
  struct Edge {
    int to;
    double cap;
  };
  static constexpr double kEps = 1.0e-12;

  void add(int u, int v, double c) {
    g_[size_t(u)].push_back(int(edges_.size()));
    edges_.push_back({v, c});
  }

  double dfs(int u, int t, double f) {
    if (u == t) return f;
    int& i = it_[size_t(u)];
    for (; i < int(g_[size_t(u)].size()); ++i) {
      const int id = g_[size_t(u)][size_t(i)];
      Edge& e = edges_[size_t(id)];
      if (e.cap <= kEps || level_[size_t(e.to)] != level_[size_t(u)] + 1)
        continue;
      const double d = dfs(e.to, t, std::min(f, e.cap));
      if (d > kEps) {
        e.cap -= d;
        edges_[size_t(id) ^ 1].cap += d;
        return d;
      }
    }
    return 0.0;
  }

  size_t n_;
  std::vector<std::vector<int>> g_;
  std::vector<Edge> edges_;
  std::vector<int> level_;
  std::vector<int> it_;
};

// The expert views of one block are the three stacked tensors split per
// expert; they must agree on the expert count and each be a usable quantized
// matrix.
uint32_t block_expert_count(const model::BlockWeights& block, uint32_t layer) {
  const size_t n = block.expert_gate.size();
  if (n == 0 || block.expert_up.size() != n || block.expert_down.size() != n)
    return 0;
  for (size_t e = 0; e < n; ++e) {
    if (!block.expert_gate[e].valid() || !block.expert_up[e].valid() ||
        !block.expert_down[e].valid())
      return 0;
  }
  (void)layer;
  return n > UINT32_MAX ? 0 : uint32_t(n);
}

bool stats_enabled() {
  const char* env = std::getenv("SONICBOOM_EXPERT_STATS");
  return env && *env && std::strcmp(env, "0") != 0;
}

// Host page faults at pool creation, so the at-exit report can say how many
// the streaming model's host reads cost. Major faults are the ones that went
// to storage; a file-mapped model that fits the page cache should show none
// after the first pass.
uint64_t g_majflt_at_start = 0;
uint64_t g_minflt_at_start = 0;

void note_host_faults_at_start() {
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) != 0) return;
  g_majflt_at_start = uint64_t(ru.ru_majflt);
  g_minflt_at_start = uint64_t(ru.ru_minflt);
}

// SONICBOOM_MOE_PREFETCH gives the pool a second staging pipeline and makes
// the backend upload predicted experts ahead of their selection node. Off
// unless set; "off"/"0" is off; "auto" creates the pipeline only when the
// session-build static gate (prefetch_auto_allowed below) says the pool holds
// a worthwhile share of the experts, and rebalance() turns it permanently off
// again if the request-boundary precision gate says the predictions do not
// pay (both pure integer rules, no timing). Any other value forces it on.
// SONICBOOM_CLO_DRAFT_PREFETCH (part 2g) feeds the same pipeline from the
// speculative loop's drafts, so it requests the pipeline too — the two
// predictions are independently switchable and each is advisory.
enum class PrefetchMode { Off, On, Auto };

PrefetchMode prefetch_mode() {
  const char* env = std::getenv("SONICBOOM_MOE_PREFETCH");
  if (!env || !*env) return PrefetchMode::Off;
  if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0)
    return PrefetchMode::Off;
  if (std::strcmp(env, "auto") == 0) return PrefetchMode::Auto;
  return PrefetchMode::On;
}

bool draft_prefetch_on() {
  const char* draft = std::getenv("SONICBOOM_CLO_DRAFT_PREFETCH");
  return draft && *draft && std::strcmp(draft, "0") != 0 &&
         std::strcmp(draft, "off") != 0;
}

// Per-copy mapped-page advice (SONICBOOM_RING_ADVISE). In ring mode a
// memory-mapped expert's pages are madvise()d WILLNEED before each copy and
// DONTNEED afterwards, so the process's resident set tracks the pool's
// working set instead of the file, at two syscalls per matrix per copy. The
// kernel faults the pages on first read anyway; off by default, "1"/"on"
// restores the advice.
bool ring_advise() {
  const char* env = std::getenv("SONICBOOM_RING_ADVISE");
  if (!env || !*env) return false;
  return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0;
}

// Expert upload overlap (SONICBOOM_EXPERT_OVERLAP): each selection entry waits
// for its own upload instead of the node waiting for all of them, so residents
// compute while the misses travel. On by default; "0"/"off" disables.
bool overlap_on() {
  const char* env = std::getenv("SONICBOOM_EXPERT_OVERLAP");
  if (!env || !*env) return true;
  return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0;
}

// Host pinning mode (SONICBOOM_EXPERT_PIN). "ring" (default) keeps the routed
// experts in the loader's storage -- for a memory-mapped GGUF, unpinned
// read-only file pages -- and streams every miss through the staging ring;
// "full" pins them in place for direct DMA (the pre-round-31 behaviour).
// Returns an error for any other value.
std::expected<ExpertPool::HostPin, std::string> host_pin_mode() {
  const char* env = std::getenv("SONICBOOM_EXPERT_PIN");
  if (!env || !*env || std::strcmp(env, "ring") == 0)
    return ExpertPool::HostPin::Ring;
  if (std::strcmp(env, "full") == 0) return ExpertPool::HostPin::Full;
  return std::unexpected(
      std::string("expert pool: SONICBOOM_EXPERT_PIN is not \"ring\" or "
                  "\"full\": ") +
      env);
}

// The staging ring's size. Explicit overrides keep their precedence:
// SONICBOOM_EXPERT_STAGE_KB first, then SONICBOOM_STAGE_RING_MB. With neither
// set and ring pinning, a deterministic L3 fit is read from the CPU cache
// topology (clamped to [8, 32] MiB, 2 MiB aligned, 16 MiB on failure); full
// mode keeps the pre-round-31 16 MiB default, which only serves ranges the
// driver refused to pin. The source ("env", "l3-auto", "default") is recorded
// in the pool stats.
std::expected<stage_ring::Resolution, std::string> staging_resolution(
    ExpertPool::HostPin pin) {
  stage_ring::Resolution out;
  std::string error;
  const bool ring = pin == ExpertPool::HostPin::Ring;
  const char* kb_env = std::getenv("SONICBOOM_EXPERT_STAGE_KB");
  const char* mb_env = std::getenv("SONICBOOM_STAGE_RING_MB");
  const bool have_override = (kb_env && *kb_env) || (mb_env && *mb_env);
  std::optional<uint64_t> l3;
  if (!have_override && ring) l3 = stage_ring::read_l3_cache_bytes();
  if (!stage_ring::resolve(ring, kb_env, mb_env, l3, out, error))
    return std::unexpected(error);
  return out;
}

std::expected<uint64_t, std::string> staging_bytes(ExpertPool::HostPin pin) {
  auto res = staging_resolution(pin);
  if (!res) return std::unexpected(res.error());
  return res->bytes;
}

// The pinned-region share (SONICBOOM_EXPERT_PIN_FRAC), a fraction in [0, 1);
// 0 turns placement off. Returns an error for a value that is not one.
//
// The default is 0: measured on Qwen3.6 with the growing pool, a pin share
// gains nothing on the code-edit trace (0.5 is +0.5% off / +0.7% auto) and
// loses on the chat trace (0.5 is -3.7%, 0.25 -0.3%: the reserved slots sit
// outside the demand cache, which costs hits the short turns cannot repay).
std::expected<double, std::string> pin_fraction() {
  const char* env = std::getenv("SONICBOOM_EXPERT_PIN_FRAC");
  if (!env || !*env) return 0.0;
  char* end = nullptr;
  const double f = std::strtod(env, &end);
  if (end == env || *end != '\0' || !(f >= 0.0) || f >= 1.0)
    return std::unexpected(
        std::string("expert pool: SONICBOOM_EXPERT_PIN_FRAC is not a fraction "
                    "in [0, 1): ") +
        env);
  return f;
}

// True while the current thread records a CUDA Graph. A per-entry stream wait
// spans two streams, which only the uncaptured path may do.
bool graph_capturing() {
#ifdef SONICBOOM_USE_CUDA
  return sonicboom::cuda::boom_capturing();
#else
  return false;
#endif
}

// The routing trace (SONICBOOM_EXPERT_TRACE=path): one line per selection
// node, "block entries id...", appended in execution order. An offline
// simulator replays it; the runtime never reads the file. Off unless set.
std::FILE* trace_file() {
  static std::FILE* f = [] {
    const char* path = std::getenv("SONICBOOM_EXPERT_TRACE");
    if (!path || !*path) return static_cast<std::FILE*>(nullptr);
    return std::fopen(path, "w");
  }();
  return f;
}

// How many selection nodes a use count survives before it halves. A decode
// step is one node per block; 1280 nodes is 32 steps at 40 blocks. This is a
// deterministic constant, not a timing measurement: the offline simulator
// priced the periods (512..8192) over the recorded traces at the pool sizes
// this card reaches. 1280 keeps the deep-context trace level with LRU while
// the prompt-heavy traces gain 2-4 hit points; a longer period wins on short
// generations and loses on a long prefix, whose prefill churn then stays
// counted for too many steps.
constexpr uint64_t kAgePeriod = 1280;

// The accounting of a pool as it stood when it was cleared. A harness that
// unloads its model before main returns (codeedit_bench does) drops the pool
// first, so the at-exit reader would find nothing to print — every such run
// reported an empty hit rate and upload count. The snapshot is taken at clear
// time, while the numbers still exist.
struct ExitSnapshot {
  bool have = false;
  uint64_t slots = 0;
  uint64_t slot_bytes = 0;
  uint64_t pinned = 0;
  ExpertPool::Stats stats;
  ExpertPool::Routing routing;
};

// One process-wide pool, keyed by the weights object it belongs to.
struct Registry {
  std::mutex mutex;
  const model::Gemma4Weights* key = nullptr;
  std::unique_ptr<ExpertPool> pool;
  // The device owner whose load/session calls created the pool. The pool's
  // host registration pins the owner's GGUF ranges, so the owner's release is
  // what must drop it (see clear_expert_pool_for_owner).
  uint64_t owner = 0;
  ExitSnapshot last;  // the most recently cleared pool's exit accounting
};

Registry& registry() {
  static Registry r;
  return r;
}

// The CUDA backend's wall-clock accumulators; only touched under the stats
// flag, so a normal run pays nothing.
struct TimingRegistry {
  std::mutex mutex;
  ExpertTiming timing;
};

TimingRegistry& timing_registry() {
  static TimingRegistry r;
  return r;
}

// Capture the pool's accounting before it is dropped. The caller holds
// Registry::mutex.
void snapshot_pool(Registry& r) {
  if (!r.pool) return;
  ExitSnapshot s;
  s.slots = r.pool->slots();
  s.slot_bytes = r.pool->slot_bytes(ExpertPool::kGate) +
                 r.pool->slot_bytes(ExpertPool::kUp) +
                 r.pool->slot_bytes(ExpertPool::kDown);
  s.pinned = r.pool->pinned_slots();
  s.stats = r.pool->stats();
  s.routing = r.pool->routing();
  s.have = true;
  r.last = s;
}

void print_stats_at_exit() {
  Registry& r = registry();
  ExpertTiming t;
  {
    TimingRegistry& tr = timing_registry();
    std::lock_guard<std::mutex> lk(tr.mutex);
    t = tr.timing;
  }
  std::lock_guard<std::mutex> lk(r.mutex);
  ExitSnapshot snap;
  if (r.pool) {
    snap.slots = r.pool->slots();
    snap.slot_bytes = r.pool->slot_bytes(ExpertPool::kGate) +
                      r.pool->slot_bytes(ExpertPool::kUp) +
                      r.pool->slot_bytes(ExpertPool::kDown);
    snap.pinned = r.pool->pinned_slots();
    snap.stats = r.pool->stats();
    snap.routing = r.pool->routing();
    snap.have = true;
  } else if (r.last.have) {
    snap = r.last;
  } else {
    return;
  }
  const ExpertPool::Stats& s = snap.stats;
  const ExpertPool::Routing& ro = snap.routing;
  const uint64_t slot_bytes = snap.slot_bytes;
  std::fprintf(stderr,
               "expert pool: slots=%llu slot_bytes=%llu total_bytes=%llu "
               "hit_rate=%.4f upload_bw_gbs=%.3f stage_ring_mb=%llu "
               "stage_ring_source=%s\n",
               static_cast<unsigned long long>(snap.slots),
               static_cast<unsigned long long>(slot_bytes),
               static_cast<unsigned long long>(snap.slots) *
                   static_cast<unsigned long long>(slot_bytes),
               ro.hit_rate, ro.upload_bw / 1e9,
               static_cast<unsigned long long>(s.stage_ring_mb),
               s.stage_ring_source ? s.stage_ring_source : "default");
  std::fprintf(stderr,
               "expert pool: nodes=%llu hits=%llu misses=%llu uploaded=%llu "
               "bytes\n",
               static_cast<unsigned long long>(s.nodes),
               static_cast<unsigned long long>(s.hits),
               static_cast<unsigned long long>(s.misses),
               static_cast<unsigned long long>(s.bytes));
  if (s.cpu_misses != 0)
    std::fprintf(stderr, "expert cpu misses: %llu entries (no bytes moved)\n",
                 static_cast<unsigned long long>(s.cpu_misses));
  if (s.prefetch_nodes != 0 || s.prefetch_uploads != 0)
    std::fprintf(stderr,
                 "expert prefetch: calls=%llu uploads=%llu bytes=%llu "
                 "hits=%llu waste=%llu bytes\n",
                 static_cast<unsigned long long>(s.prefetch_nodes),
                 static_cast<unsigned long long>(s.prefetch_uploads),
                 static_cast<unsigned long long>(s.prefetch_bytes),
                 static_cast<unsigned long long>(s.prefetch_hits),
                 static_cast<unsigned long long>(s.prefetch_waste));
  if (s.pin_calls != 0)
    std::fprintf(stderr,
                 "expert pin: calls=%llu pinned_slots=%llu bytes=%llu\n",
                 static_cast<unsigned long long>(s.pin_calls),
                 static_cast<unsigned long long>(snap.pinned),
                 static_cast<unsigned long long>(s.pin_bytes));
  if (s.placed_resident + s.placed_upload + s.placed_cpu != 0)
    std::fprintf(stderr,
                 "expert placement: resident=%llu upload=%llu cpu=%llu "
                 "solve_us=%llu\n",
                 static_cast<unsigned long long>(s.placed_resident),
                 static_cast<unsigned long long>(s.placed_upload),
                 static_cast<unsigned long long>(s.placed_cpu),
                 static_cast<unsigned long long>(s.solve_us));
  std::fprintf(stderr,
               "expert stats: select=%.6f s experts=%.6f s route=%.6f s "
               "fetch_nodes=%llu fetch_expected=%.6f s\n",
               t.select_s, t.experts_s, t.route_s,
               static_cast<unsigned long long>(t.fetch_nodes),
               t.fetch_expected_s);
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0)
    std::fprintf(stderr,
                 "expert host faults since pool creation: major=%llu "
                 "minor=%llu\n",
                 static_cast<unsigned long long>(
                     uint64_t(ru.ru_majflt) - g_majflt_at_start),
                 static_cast<unsigned long long>(
                     uint64_t(ru.ru_minflt) - g_minflt_at_start));
}

} // namespace

// The handles are device addresses the runtime spells as u64 (the same
// spelling the HAL's buffer ids use); the accessors expose one as the opaque
// pointer the planner API carries.
const void* ExpertPool::data(uint32_t role) const noexcept {
  if (role > kDown) return nullptr;
  return reinterpret_cast<const void*>(handles_[role]);  // NOLINT(performance-no-int-to-ptr)
}

const void* ExpertPool::selection() const noexcept {
  return reinterpret_cast<const void*>(sel_handle_);  // NOLINT(performance-no-int-to-ptr)
}

const int32_t* ExpertPool::resident_lut() const noexcept {
  if (!resident_ || !lut_handle_) return nullptr;
  return reinterpret_cast<const int32_t*>(lut_handle_);  // NOLINT(performance-no-int-to-ptr)
}

ExpertPool::Stats ExpertPool::stats() const {
  std::lock_guard<std::mutex> lk(mutex_);
  return stats_;
}

ExpertPool::~ExpertPool() {
  // Drain the copy streams before the arrays go back to the pool: a staged copy
  // may still be in flight.
  if (prefetch_staging_) device::staging_destroy(prefetch_staging_);
  prefetch_staging_ = nullptr;
  if (staging_) device::staging_destroy(staging_);
  staging_ = nullptr;
  // The copy streams above have drained, so every mark they recorded is
  // complete and no pending stream wait can outlive its event.
  for (uint64_t ev : event_handles_) device::event_destroy(ev);
  event_handles_.clear();
  entry_events_.clear();
  for (auto& u : upload_samples_) {
    if (u.start) device::event_destroy(u.start);
    if (u.end) device::event_destroy(u.end);
    u = UploadSample{};
  }
  // The copies above have drained; the host expert bytes can go pageable
  // again.
  for (const auto& r : host_registered_)
    device::host_unregister_pages(r.p, r.bytes, r.extent, r.extent_bytes);
  host_registered_.clear();
  for (uint64_t& h : handles_) {
    if (h) device::release(h, 0);
    h = 0;
  }
  if (sel_handle_) device::release(sel_handle_, 0);
  sel_handle_ = 0;
  if (lut_handle_) device::release(lut_handle_, 0);
  lut_handle_ = 0;
}

std::expected<std::unique_ptr<ExpertPool>, std::string> ExpertPool::create(
    const model::Gemma4Weights& weights) {
  if (!device::available())
    return std::unexpected(std::string("expert pool: no CUDA device"));
  auto pool = std::unique_ptr<ExpertPool>(new ExpertPool());

  // The block/expert tables and the largest matrix of each role. blocks_ is
  // indexed by the node's layer, so a dense block keeps an empty entry and a
  // node that names it is rejected.
  const uint32_t n_layers =
      uint32_t(weights.blocks.size()) + (weights.has_mtp ? 1u : 0u);
  pool->blocks_.resize(n_layers);
  uint32_t max_experts = 0;
  uint32_t key_base = 0;
  for (uint32_t layer = 0; layer < n_layers; ++layer) {
    const model::BlockWeights& b = layer < weights.blocks.size()
                                       ? weights.blocks[layer]
                                       : weights.mtp_block;
    pool->blocks_[layer].key_base = key_base;
    const uint32_t n = block_expert_count(b, layer);
    if (n == 0) continue;  // a dense block has no routed experts
    pool->blocks_[layer].experts = n;
    for (uint32_t e = 0; e < n; ++e) {
      const quant::QuantizedTensor* g = &b.expert_gate[e];
      const quant::QuantizedTensor* u = &b.expert_up[e];
      const quant::QuantizedTensor* d = &b.expert_down[e];
      pool->gate_of_.push_back(g);
      pool->up_of_.push_back(u);
      pool->down_of_.push_back(d);
      pool->stride_[kGate] =
          std::max(pool->stride_[kGate], align_up(g->byte_size()));
      pool->stride_[kUp] =
          std::max(pool->stride_[kUp], align_up(u->byte_size()));
      pool->stride_[kDown] =
          std::max(pool->stride_[kDown], align_up(d->byte_size()));
    }
    key_base += n;
    max_experts = std::max(max_experts, n);
  }
  if (key_base == 0 ||
      pool->stride_[kGate] == 0 || pool->stride_[kUp] == 0 ||
      pool->stride_[kDown] == 0)
    return std::unexpected(
        std::string("expert pool: the model has no routed expert weights"));
  pool->total_keys_ = key_base;

  // Pool bytes: the environment override, otherwise what the card can spare
  // beyond the non-expert weights and 1024 MB.
  const uint64_t slot_bytes =
      pool->stride_[kGate] + pool->stride_[kUp] + pool->stride_[kDown];
  uint64_t pool_bytes = 0;
  uint64_t free_mem = 0;
  uint64_t non_expert = 0;
  const char* mb_env = std::getenv("SONICBOOM_EXPERT_POOL_MB");
  if (mb_env && *mb_env) {
    char* end = nullptr;
    const unsigned long long mb = std::strtoull(mb_env, &end, 10);
    if (end == mb_env || *end != '\0')
      return std::unexpected(std::string("expert pool: SONICBOOM_EXPERT_POOL_MB "
                                         "is not a byte count in MiB: ") +
                             mb_env);
    pool_bytes = uint64_t(mb) * (1024ull * 1024ull);
    (void)device::free_bytes(&free_mem);  // for the decision log only
  } else {
    if (!device::free_bytes(&free_mem))
      return std::unexpected(
          std::string("expert pool: cannot read the free device memory"));
    non_expert = non_expert_weight_bytes(weights);
    // One planner owns the budget (memory_budget.h): tier 1 is the non-expert
    // weights plus the margin, tier 2 reserves one 64-slot verify block (so a
    // spec-off and a spec-auto process size the pool alike), and the pool gets
    // the rest. An explicit SONICBOOM_EXPERT_POOL_MB names its size instead and
    // takes no reserve. The KV set and the prefill chunk are reserved when a
    // session opens; this is the plan as it stands at load.
    LlmMemoryInputs budget;
    budget.free_bytes = free_mem;
    budget.non_expert_bytes = non_expert;
    budget.verify_bytes = slot_bytes * kExpertPoolBlockSlots;
    budget.slot_bytes = slot_bytes;
    budget.max_experts_per_block = max_experts;
    budget.total_expert_keys = pool->total_keys_;
    budget.chunk_pref = 0;  // no session yet: tier 3 is reserved at open
    const LlmMemoryPlan plan = plan_llm_memory(budget);
    pool_bytes = plan.tier4_bytes;
    std::fputs(plan.text.c_str(), stderr);
  }

  // Whole-model residency: when the budget the card can spare beyond the
  // non-expert weights and the 1024 MB margin holds every expert of every
  // block plus 5%, the pool takes all of them at creation and never streams.
  // The free figure is read live, so a KV set or verify runtime already
  // allocated is excluded; one allocated later makes make_room() trim the
  // pool (a cache decision). SONICBOOM_EXPERTS_RESIDENT=1 forces the resident
  // decision (the allocation itself then has to fit) and =0 forces streaming;
  // both exist so the two arms can be compared on one machine.
  const uint64_t expert_bytes = slot_bytes * pool->total_keys_;
  const char* res_env = std::getenv("SONICBOOM_EXPERTS_RESIDENT");
  int resident_req = -1;
  if (res_env && *res_env) {
    if (std::strcmp(res_env, "1") == 0 || std::strcmp(res_env, "on") == 0 ||
        std::strcmp(res_env, "yes") == 0)
      resident_req = 1;
    else if (std::strcmp(res_env, "0") == 0 ||
             std::strcmp(res_env, "off") == 0 ||
             std::strcmp(res_env, "no") == 0)
      resident_req = 0;
    else
      return std::unexpected(
          std::string("expert pool: SONICBOOM_EXPERTS_RESIDENT is not 0 or 1: ") +
          res_env);
  }
  const uint64_t resident_margin = expert_bytes / 20;  // 5%
  const bool resident_fits = pool_bytes >= expert_bytes + resident_margin;
  pool->resident_ = resident_req == 1 || (resident_req < 0 && resident_fits);
  if (pool->resident_) pool_bytes = std::max(pool_bytes, expert_bytes);
  std::fprintf(stderr,
               "expert pool: %s experts=%llu MiB keys=%llu budget=%llu MiB "
               "free=%llu MiB non_expert=%llu MiB margin=%llu MiB\n",
               pool->resident_ ? "resident" : "streaming",
               static_cast<unsigned long long>(expert_bytes >> 20),
               static_cast<unsigned long long>(pool->total_keys_),
               static_cast<unsigned long long>(pool_bytes >> 20),
               static_cast<unsigned long long>(free_mem >> 20),
               static_cast<unsigned long long>(non_expert >> 20),
               static_cast<unsigned long long>(resident_margin >> 20));

  pool->max_slots_ = pool_bytes / slot_bytes;
  if (pool->max_slots_ < max_experts) {
    const uint64_t need = slot_bytes * max_experts;
    const uint64_t missing = need > pool_bytes ? need - pool_bytes : 0;
    char msg[512];
    std::snprintf(
        msg, sizeof msg,
        "expert pool: %llu bytes hold %llu slots of %llu bytes, fewer than "
        "the %u experts one block may select at once; %llu more bytes are "
        "needed (SONICBOOM_EXPERT_POOL_MB)",
        static_cast<unsigned long long>(pool_bytes),
        static_cast<unsigned long long>(pool->max_slots_),
        static_cast<unsigned long long>(slot_bytes), max_experts,
        static_cast<unsigned long long>(missing));
    return std::unexpected(std::string(msg));
  }

  // Storage pruning: an auto-sized pool starts at a share of its budget
  // (SONICBOOM_EXPERT_POOL_INIT_FRAC, default 0.75, aligned down to whole
  // 64-slot blocks and clamped to the block floor) and grows at request
  // boundaries; a named budget is taken whole at creation.
  // SONICBOOM_EXPERT_POOL_GROW=off keeps the whole budget too, so the
  // ablation can compare the two.
  const char* grow_env = std::getenv("SONICBOOM_EXPERT_POOL_GROW");
  const bool grow_on =
      !grow_env || !*grow_env ||
      (std::strcmp(grow_env, "0") != 0 && std::strcmp(grow_env, "off") != 0);
  pool->growable_ = !pool->resident_ && grow_on && !(mb_env && *mb_env);
  const auto init_frac = expert_pool_policy::parse_init_frac(
      std::getenv("SONICBOOM_EXPERT_POOL_INIT_FRAC"));
  if (!init_frac) return std::unexpected(init_frac.error());
  const auto evict_policy = expert_pool_policy::parse_evict_policy(
      std::getenv("SONICBOOM_EXPERT_EVICT"));
  if (!evict_policy) return std::unexpected(evict_policy.error());
  pool->evict_policy_ = *evict_policy;
  // What make_room() may not go below: a whole block, or the experts one block
  // may select at once, whichever is larger; never more than the budget. A
  // resident pool keeps the same floor: when a later KV set genuinely cannot
  // be allocated, the pool yields whole blocks and the key that lost its slot
  // streams again (the arithmetic is unchanged; see make_room()).
  pool->floor_slots_ =
      expert_pool_policy::pool_floor_slots(pool->max_slots_, max_experts);
  pool->n_slots_ =
      pool->resident_
          ? pool->total_keys_
          : (pool->growable_
                 ? expert_pool_policy::initial_pool_slots(
                       pool->max_slots_, max_experts, *init_frac)
                 : pool->max_slots_);
  std::fprintf(stderr,
               "expert pool: init_slots=%llu max_slots=%llu floor_slots=%llu "
               "init_frac=%.3f\n",
               static_cast<unsigned long long>(pool->n_slots_),
               static_cast<unsigned long long>(pool->max_slots_),
               static_cast<unsigned long long>(pool->floor_slots_),
               *init_frac);

  // Hot-expert placement: the reserved region is a share of the slots, but
  // the cache region must still hold every expert one block may select at
  // once, so the share is capped at n_slots - max_experts (0 when the pool is
  // exactly that floor).
  auto pin_frac = pin_fraction();
  if (!pin_frac) return std::unexpected(pin_frac.error());
  pool->pin_frac_ = *pin_frac;
  pool->max_experts_ = max_experts;
  const uint64_t pin_cap =
      pool->n_slots_ > max_experts ? pool->n_slots_ - max_experts : 0;
  // A resident pool needs no pinned region: nothing is ever evicted.
  pool->pin_slots_ =
      pool->resident_
          ? 0
          : std::min<uint64_t>(uint64_t(double(pool->n_slots_) * pool->pin_frac_),
                               pin_cap);
  pool->pinned_.assign(pool->n_slots_, 0);

  pool->owner_.assign(pool->n_slots_, -1);
  pool->stamp_.assign(pool->n_slots_, 0);
  pool->slot_of_.assign(pool->total_keys_, -1);
  pool->uses_.assign(pool->total_keys_, 0);
  pool->prefetched_.assign(pool->total_keys_, 0);
  pool->protected_key_.assign(pool->total_keys_, 0);
  pool->prob_hits_.assign(pool->total_keys_, 0);
  pool->protected_count_ = 0;
  // Round 31 Part 4: the placement solver follows SONICBOOM_EXPERT_CPU=auto
  // (the backend's host-compute switch). Its statistics and labels exist only
  // then. A fully resident pool never streams, so it needs no placement.
  if (!pool->resident_) {
    if (const char* cpu_env = std::getenv("SONICBOOM_EXPERT_CPU");
        cpu_env && std::strcmp(cpu_env, "auto") == 0) {
      pool->placement_enabled_ = true;
      pool->label_.assign(pool->total_keys_, 0);  // all Upload
      pool->act_count_.assign(pool->total_keys_, 0);
      pool->act_rate_.assign(pool->total_keys_, 0.0);
    }
  }
  device::PurposeScope purpose("expert-pool");
  // The trailing kSlotAlignment bytes after the last slot keep the MMQ tile
  // read-ahead of the last expert inside the allocation; stride_ and the
  // per-slot layout are unchanged.
  pool->handles_[kGate] =
      device::acquire(pool->n_slots_ * pool->stride_[kGate] + kSlotAlignment);
  pool->handles_[kUp] =
      device::acquire(pool->n_slots_ * pool->stride_[kUp] + kSlotAlignment);
  pool->handles_[kDown] =
      device::acquire(pool->n_slots_ * pool->stride_[kDown] + kSlotAlignment);
  if (!pool->handles_[kGate] || !pool->handles_[kUp] || !pool->handles_[kDown])
    return std::unexpected(std::string("expert pool: cannot allocate ") +
                           std::to_string(pool_bytes) + " bytes on the device");
  if (pool->resident_) {
    pool->lut_handle_ =
        device::acquire(uint64_t(pool->total_keys_) * sizeof(int32_t));
    if (!pool->lut_handle_)
      return std::unexpected(
          std::string("expert pool: cannot allocate the resident LUT"));
  }

  // The arrays start zeroed once; select() then only has to keep the tail of a
  // slot zero, where a smaller matrix follows a larger one. A resident pool is
  // filled slot by slot (tails included) by preload_all(), so it skips the
  // whole-array pass.
  if (!pool->resident_)
    for (uint32_t role = 0; role < 3; ++role) {
      if (!device::memset_device(pool->handles_[role], 0,
                                 pool->n_slots_ * pool->stride_[role]))
        return std::unexpected(
            std::string("expert pool: cannot zero the pool arrays"));
    }

  // Where the host bytes live (SONICBOOM_EXPERT_PIN) and the size of the
  // staging ring. Both are resolved once, at creation, so no request boundary
  // allocates. A failed staging creation is not fatal: select() falls back to
  // the synchronous pageable copy.
  auto pin_mode = host_pin_mode();
  if (!pin_mode) return std::unexpected(pin_mode.error());
  pool->host_pin_ = *pin_mode;
  pool->ring_advise_ = ring_advise();
  auto stage_res = staging_resolution(pool->host_pin_);
  if (!stage_res) return std::unexpected(stage_res.error());
  const uint64_t stage_bytes = stage_res->bytes;
  pool->stats_.stage_ring_mb = stage_bytes >> 20;
  pool->stats_.stage_ring_source = stage_res->source;
  pool->staging_ = device::staging_create(stage_bytes);
  if (!pool->staging_ && stats_enabled())
    std::fprintf(stderr,
                 "expert pool: pinned staging unavailable, uploads stay "
                 "synchronous\n");
  // Overlap needs the copy stream the marks are recorded on; without the
  // pipeline the uploads are synchronous and there is nothing to overlap with.
  pool->overlap_ = overlap_on() && pool->staging_ != nullptr;

  // The prefetch pipeline (SONICBOOM_MOE_PREFETCH). Sized to hold one block's
  // predicted set in a single half; its copies run ahead of the selection node
  // that consumes them.
  const PrefetchMode pf_mode = prefetch_mode();
  const bool pf_draft = draft_prefetch_on();
  bool pf_create = pf_mode == PrefetchMode::On || pf_draft;
  if (pf_mode == PrefetchMode::Auto && !pf_create && !pool->resident_) {
    // Static VRAM-share gate at session build: the pool ceiling (the whole
    // budget for a non-growable pool) must be at least 35% of the routed
    // experts and not all of them. A pool that holds the model needs no
    // prefetch; a small slice thrashes.
    pf_create = ExpertPool::prefetch_auto_allowed(pool->max_slots_,
                                                  pool->total_keys_);
  }
  pool->prefetch_auto_ = pf_mode == PrefetchMode::Auto && pf_create;
  if (pf_create && !pool->resident_) {
    uint64_t pf_bytes = 64ull << 20;
    if (const char* kb_env = std::getenv("SONICBOOM_MOE_PREFETCH_STAGE_KB");
        kb_env && *kb_env) {
      char* end = nullptr;
      const unsigned long long kb = std::strtoull(kb_env, &end, 10);
      if (end == kb_env || *end != '\0' || kb == 0)
        return std::unexpected(
            std::string("expert pool: SONICBOOM_MOE_PREFETCH_STAGE_KB is not a "
                        "positive size in KiB: ") +
            kb_env);
      pf_bytes = uint64_t(kb) * 1024ull;
    }
    pool->prefetch_staging_ = device::staging_create(pf_bytes);
    if (!pool->prefetch_staging_)
      return std::unexpected(
          std::string("expert pool: cannot allocate the prefetch staging "
                      "buffer"));
  }

  if (stats_enabled())
    std::fprintf(stderr,
                 "expert pool: %llu slots x %llu bytes, %llu MiB; host pin %s, "
                 "staging ring %llu MiB (%s)\n",
                 static_cast<unsigned long long>(pool->n_slots_),
                 static_cast<unsigned long long>(slot_bytes),
                 static_cast<unsigned long long>(pool_bytes >> 20),
                 pool->host_pin_ == HostPin::Full ? "full" : "ring",
                 static_cast<unsigned long long>(stage_bytes >> 20),
                 stage_res->source);
  note_host_faults_at_start();
  pool->register_host_experts();
  // A resident pool is complete before it is handed out: every block that
  // selects its experts finds them in their own slot, so select() issues no
  // copies and the streaming machinery never runs.
  if (pool->resident_) {
    if (auto loaded = pool->preload_all(); !loaded)
      return std::unexpected(loaded.error());
  }
  return pool;
}

std::expected<void, std::string> ExpertPool::preload_all() {
  const bool staged = staging_ != nullptr;
  if (staged && !device::staging_begin(staging_))
    return std::unexpected(
        std::string("expert pool: cannot start the resident preload"));
  auto put = [this](const void* host, uint64_t handle, uint64_t bytes) {
    if (staging_) return device::staging_upload(staging_, host, handle, bytes);
    return device::upload(host, handle, bytes);
  };
  std::vector<int32_t> lut(total_keys_, 0);
  for (uint32_t layer = 0; layer < blocks_.size(); ++layer) {
    const BlockInfo& info = blocks_[layer];
    for (uint32_t e = 0; e < info.experts; ++e) {
      const size_t key = size_t(info.key_base) + e;
      const quant::QuantizedTensor* role_tensors[3] = {
          gate_of_[key], up_of_[key], down_of_[key]};
      for (uint32_t role = 0; role < 3; ++role) {
        const quant::QuantizedTensor& t = *role_tensors[role];
        const uint64_t bytes = t.byte_size();
        const uint64_t base = handles_[role] + uint64_t(key) * stride_[role];
        const bool advise =
            ring_advise_ && t.file_backed() && host_pin_ == HostPin::Ring;
        if (advise) (void)device::preload_mapped_pages(t.data().data(), bytes);
        if (!put(t.data().data(), base, bytes))
          return std::unexpected(
              std::string("expert pool: cannot copy an expert into the "
                          "resident pool"));
        if (advise) (void)device::release_mapped_pages(t.data().data(), bytes);
        const uint64_t tail = stride_[role] - bytes;
        if (tail > 0 && !put_zero_tail(put, base + bytes, tail))
          return std::unexpected(
              std::string("expert pool: cannot zero a slot's read-ahead tail"));
      }
      owner_[key] = int64_t(key);
      slot_of_[key] = int32_t(key);
      lut[key] = int32_t(key);
    }
  }
  for (uint32_t role = 0; role < 3; ++role) {
    if (!put_zero_tail(put, handles_[role] + n_slots_ * stride_[role],
                       kSlotAlignment))
      return std::unexpected(
          std::string("expert pool: cannot zero the array read-ahead tail"));
  }
  if (!lut_handle_ ||
      !put(lut.data(), lut_handle_, uint64_t(total_keys_) * sizeof(int32_t)))
    return std::unexpected(
        std::string("expert pool: cannot upload the resident LUT"));
  if (staged) {
    if (!device::staging_commit(staging_))
      return std::unexpected(
          std::string("expert pool: cannot commit the resident preload"));
    if (!device::synchronize())
      return std::unexpected(
          std::string("expert pool: the resident preload did not complete"));
  }
  return {};
}

void ExpertPool::register_host_experts() {
  // The ring is the default: the experts stay unpinned in the loader's
  // storage (a mapped file's read-only pages), so there is nothing to register.
  if (host_pin_ != HostPin::Full) return;
  // Off with SONICBOOM_EXPERT_DIRECT_DMA=0; the staged path is unchanged.
  const char* env = std::getenv("SONICBOOM_EXPERT_DIRECT_DMA");
  if (env && *env &&
      (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
       std::strcmp(env, "no") == 0))
    return;
  // A block's expert views are slices of two GGUF tensors (the merged gate+up
  // tensor and the down tensor), so each storage's spans merge into a handful
  // of ranges. Views of one mapping share that mapping's extent and may merge;
  // views of different storages must not, because the registration rounds out
  // to pages and must never claim a page another allocation owns.
  using Extent = std::pair<uintptr_t, uint64_t>;
  std::map<Extent, std::vector<std::pair<uintptr_t, uintptr_t>>> by_extent;
  const auto add = [&by_extent](
                       const std::vector<const quant::QuantizedTensor*>& v) {
    for (const quant::QuantizedTensor* t : v) {
      if (!t || !t->valid()) continue;
      const std::span<const std::byte> bytes = t->data();
      if (bytes.empty()) continue;
      const void* extent = t->extent();
      const uint64_t extent_bytes = t->extent_bytes();
      if (!extent || extent_bytes == 0) continue;
      const uintptr_t b = reinterpret_cast<uintptr_t>(bytes.data());
      const uintptr_t e = b + bytes.size();
      by_extent[{reinterpret_cast<uintptr_t>(extent), extent_bytes}]
          .emplace_back(b, e);
    }
  };
  add(gate_of_);
  add(up_of_);
  add(down_of_);
  uint64_t total = 0;
  uint64_t pinned = 0;
  for (auto& [extent, spans] : by_extent) {
    if (spans.empty()) continue;
    std::sort(spans.begin(), spans.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto& s : spans) {
      if (!merged.empty() && s.first <= merged.back().second)
        merged.back().second = std::max(merged.back().second, s.second);
      else
        merged.push_back(s);
    }
    // The extent was recorded as an address too; the cast back is the owner
    // handle host_register_pages checks, not arithmetic.
    const void* ext =
        reinterpret_cast<const void*>(extent.first);  // NOLINT(performance-no-int-to-ptr)
    for (const auto& r : merged) {
      const uint64_t n = r.second - r.first;
      total += n;
      // The range was recorded as an address; the cast back is the handle the
      // driver pins, not arithmetic.
      const void* p = reinterpret_cast<const void*>(r.first);  // NOLINT(performance-no-int-to-ptr)
      // A refused range (the driver will not pin that much) keeps the staged
      // path for its uploads; it is not an error.
      if (!device::host_register_pages(p, n, ext, extent.second)) continue;
      host_registered_.push_back({p, n, ext, extent.second});
      pinned += n;
    }
  }
  if (stats_enabled())
    std::fprintf(stderr,
                 "expert pool: %zu host ranges registered for direct DMA, "
                 "%llu of %llu MiB pinned\n",
                 host_registered_.size(),
                 static_cast<unsigned long long>(pinned >> 20),
                 static_cast<unsigned long long>(total >> 20));
}

// The trailing-window sizes the gate's routing summary reports, and the
// history bounds note_routing() keeps.
constexpr std::array<size_t, 5> kRoutingWindows = {1, 2, 4, 8, 16};
constexpr size_t kRoutingHitWindow = 64;
constexpr size_t kRoutingMaxNodeIds = 1024;
// The width of BlockInfo::NodeRec::bits; an id past it is not counted in the
// distinct sums (no shipped model's blocks route that many experts).
constexpr size_t kRoutingMaxExperts = 4096;

// Keep one selection node's routing history for the speculative gate. A node
// with a prefill-sized id list is not recorded: its union cost would outweigh
// what the gate can price, and prefill runs before/independently of the
// decode-time verify decisions the summary informs. The hit window covers
// every recorded node (every selection is evidence of residency); the
// trailing-window distinct unions cover single-row (plain decode) nodes only,
// because u(k) is defined as the experts k consecutive tokens select, and a
// verify node's union is already over its rows.
void ExpertPool::note_routing(BlockInfo& b, std::span<const int64_t> ids,
                              uint32_t hits, uint32_t rows) {
  if (ids.empty() || ids.size() > kRoutingMaxNodeIds) return;
  const size_t cap = b.ring.size();
  // The record this write replaces is the oldest one; once the ring has
  // filled it is also the oldest node of the older hit window.
  const BlockInfo::NodeRec old = b.ring[b.ring_next];
  if (b.ring_n == cap) {
    b.prior_hit -= std::min<uint64_t>(old.hit, b.prior_hit);
    b.prior_ent -= std::min<uint64_t>(old.entries, b.prior_ent);
  }
  // With a full hit window of history, the node that was 64th-newest moves
  // from the recent window into the older one.
  if (b.ring_n >= kRoutingHitWindow) {
    const BlockInfo::NodeRec& aging =
        b.ring[(b.ring_next + cap - kRoutingHitWindow) % cap];
    b.recent_hit -= std::min<uint64_t>(aging.hit, b.recent_hit);
    b.recent_ent -= std::min<uint64_t>(aging.entries, b.recent_ent);
    b.prior_hit += aging.hit;
    b.prior_ent += aging.entries;
  }

  BlockInfo::NodeRec& rec = b.ring[b.ring_next];
  rec = BlockInfo::NodeRec{};
  rec.entries = uint16_t(ids.size());
  rec.hit = uint16_t(std::min<uint32_t>(hits, 65535));
  rec.rows = uint16_t(std::min<uint32_t>(rows, 65535));
  for (int64_t id : ids)
    if (id >= 0 && size_t(id) < kRoutingMaxExperts)
      rec.bits[size_t(id) / 64] |= uint64_t{1} << (size_t(id) % 64);
  b.recent_hit += rec.hit;
  b.recent_ent += rec.entries;
  b.ring_next = (b.ring_next + 1) % cap;
  b.ring_n = std::min(cap, b.ring_n + 1);
  ++b.nodes;

  // The trailing-window distinct counts: the newest w single-row nodes' expert
  // union, an EWMA over nodes (alpha 0.25), seeded by the block's first node.
  // The windows are nested, so their unions grow in one pass, newest node
  // first; multi-row (verify) nodes are skipped. A node with no single-row
  // history yet leaves the sums untouched.
  if (rows == 1) {
    std::array<uint64_t, 64> unionbits{};
    size_t wi = 0;
    size_t seen = 0;
    for (size_t t = 0; t < b.ring_n && wi < kRoutingWindows.size(); ++t) {
      const BlockInfo::NodeRec& r = b.ring[(b.ring_next + cap - 1 - t) % cap];
      if (r.rows != 1) continue;
      for (size_t w = 0; w < unionbits.size(); ++w) unionbits[w] |= r.bits[w];
      ++seen;
      if (seen != kRoutingWindows[wi]) continue;
      size_t n = 0;
      for (uint64_t w : unionbits) n += size_t(std::popcount(w));
      const double v = double(n);
      b.distinct[wi] = b.nodes > 1 ? 0.75 * b.distinct[wi] + 0.25 * v : v;
      ++wi;
    }
  }
}

void ExpertPool::note_placement(uint32_t block, std::span<const int64_t> ids,
                                uint32_t rows) {
  const BlockInfo& info =
      block < blocks_.size() ? blocks_[size_t(block)] : BlockInfo{};
  if (info.experts == 0 || rows == 0 || rows > 64) return;
  if (ids.size() % rows != 0 || ids.empty()) return;
  const size_t used = ids.size() / rows;
  ++placement_nodes_;
  std::vector<int64_t> row_ids;
  row_ids.reserve(used);
  for (uint32_t r = 0; r < rows; ++r) {
    row_ids.clear();
    for (size_t j = 0; j < used; ++j) {
      const int64_t id = ids[size_t(r) * used + j];
      if (id < 0 || uint64_t(id) >= info.experts) continue;
      if (std::find(row_ids.begin(), row_ids.end(), id) == row_ids.end())
        row_ids.push_back(id);
    }
    for (int64_t id : row_ids)
      ++act_count_[size_t(info.key_base) + size_t(id)];
    // The pairwise co-activation of one node: every unordered pair of distinct
    // experts the node selected. Recorded per node, so a hot pair's weight is
    // the fraction of nodes that selected both.
    for (size_t a = 0; a < row_ids.size(); ++a) {
      for (size_t b = a + 1; b < row_ids.size(); ++b) {
        const int64_t lo = std::min(row_ids[a], row_ids[b]);
        const int64_t hi = std::max(row_ids[a], row_ids[b]);
        const uint64_t key = ((uint64_t(info.key_base) + uint64_t(lo)) << 32) |
                             (uint64_t(info.key_base) + uint64_t(hi));
        ++pair_count_[key];
      }
    }
  }
}

void ExpertPool::solve_placement() {
  if (!placement_enabled_ || blocks_.empty()) return;
  if (placement_nodes_ == 0 && pair_rate_.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();

  // Fold this request's counts into the two EWMAs (alpha 0.25 per boundary).
  // Unobserved keys and pairs decay; the update of one entry never depends on
  // another, so the maps' iteration order cannot change a value.
  constexpr double kAlpha = 0.25;
  const double n = double(std::max<uint64_t>(1, placement_nodes_));
  for (size_t key = 0; key < act_rate_.size(); ++key) {
    act_rate_[key] *= 1.0 - kAlpha;
    if (act_count_[key] > 0)
      act_rate_[key] += kAlpha * double(act_count_[key]) / n;
    act_count_[key] = 0;
  }
  for (auto& entry : pair_rate_) entry.second *= 1.0 - kAlpha;
  for (const auto& entry : pair_count_)
    pair_rate_[entry.first] += kAlpha * double(entry.second) / n;
  pair_count_.clear();
  placement_nodes_ = 0;
  // A pair unselected for ~40 boundaries is noise; drop it so the map (and the
  // solver's edge list) stays bounded by the routes actually seen.
  for (auto it = pair_rate_.begin(); it != pair_rate_.end();) {
    if (it->second < 1.0e-5)
      it = pair_rate_.erase(it);
    else
      ++it;
  }

  // Fixed tier constants: the link and host-RAM effective bandwidths and the
  // per-copy latency. They are machine properties, not measurements of this
  // run, so the same routing history labels the same way; no runtime timing
  // enters the solve (its duration is reported, never read). Calibrated on
  // the Ryzen 5 5500 + RTX 3050 reference machine: PCIe upload ~6.2 GB/s
  // (pin=full measured 6.288 GB/s), host q8_1 expert compute 5.548 s over
  // 14,720 entries of 1,769,472-byte slots = ~377 us/entry, ~4.7 GB/s
  // effective. The earlier 12/20 GB/s figures priced host compute below the
  // upload it replaced and sent a whole 35B decode to the CPU.
  constexpr double kLinkBytesPerS = 6.2e9;
  constexpr double kHostBytesPerS = 4.7e9;
  constexpr double kLinkLatencyS = 20.0e-6;
  constexpr double kHostLatencyS = 15.0e-6;
  constexpr double kJoinPenaltyS = 15.0e-6;
  // Cache miss rate excluding the entries a host label itself left out (those
  // are misses the CPU label caused, not evidence of a too-small pool).
  uint64_t pool_misses =
      stats_.misses > stats_.cpu_misses ? stats_.misses - stats_.cpu_misses : 0;
  const uint64_t pool_entries = stats_.hits + pool_misses;
  const double miss_rate =
      pool_entries == 0 ? 1.0
                        : double(pool_misses) / double(pool_entries);
  const double slot_bytes = double(total_slot_bytes());

  // Pair edges, in ascending key order (deterministic construction order).
  std::vector<std::pair<uint64_t, double>> pairs;
  pairs.reserve(pair_rate_.size());
  for (const auto& entry : pair_rate_) pairs.push_back(entry);
  std::sort(pairs.begin(), pairs.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  // The block a global key belongs to. The blocks' key bases ascend with the
  // block index, so the upper bound finds it.
  auto block_of = [this](uint64_t key) -> const BlockInfo* {
    size_t lo = 0, hi = blocks_.size();
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (uint64_t(blocks_[mid].key_base) <= key)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo == 0) return nullptr;
    const BlockInfo& info = blocks_[lo - 1];
    if (key >= uint64_t(info.key_base) + info.experts) return nullptr;
    return &info;
  };

  std::vector<uint8_t> next(total_keys_, uint8_t(Placement::Upload));
  const double gpu_per_activation =
      miss_rate * (slot_bytes / kLinkBytesPerS + kLinkLatencyS);
  const double cpu_per_activation =
      slot_bytes / kHostBytesPerS + kHostLatencyS;
  // The graph cut is per block: the join penalty only exists between experts
  // of the same routed block (one node selects all of them).
  size_t pair_i = 0;
  for (uint32_t b = 0; b < blocks_.size(); ++b) {
    const BlockInfo& info = blocks_[b];
    if (info.experts == 0) continue;
    const int experts = int(info.experts);
    const int source = experts;
    const int sink = experts + 1;
    MaxFlow flow(size_t(experts) + 2);
    for (int e = 0; e < experts; ++e) {
      const size_t key = size_t(info.key_base) + size_t(e);
      const double a = act_rate_[key];
      // Source side is the device, sink side the host. The edge cut when the
      // node sits on the host is the host cost; the edge cut when it sits on
      // the device is the on-demand upload cost.
      flow.add_edge(source, e, a * cpu_per_activation);
      flow.add_edge(e, sink, a * gpu_per_activation);
    }
    // Pairs of this block are contiguous in the sorted list.
    size_t j = pair_i;
    while (j < pairs.size()) {
      const BlockInfo* pb = block_of(pairs[j].first >> 32);
      if (pb == nullptr) {
        ++j;
        continue;
      }
      if (pb != &info) {
        if (pb > &info) break;
        ++j;
        continue;
      }
      const int lo = int((pairs[j].first >> 32) - info.key_base);
      const int hi = int((pairs[j].first & 0xffffffffu) - info.key_base);
      if (lo >= 0 && lo < experts && hi >= 0 && hi < experts && lo != hi)
        flow.add_pair(lo, hi, pairs[j].second * kJoinPenaltyS);
      ++j;
    }
    pair_i = j;
    flow.run(source, sink);
    const std::vector<char> side = flow.source_side(source);
    for (int e = 0; e < experts; ++e) {
      const size_t key = size_t(info.key_base) + size_t(e);
      // Unobserved keys have no edge and so no source-side reachability;
      // they stay upload-on-demand, not host-labelled.
      if (act_rate_[key] > 0.0 && !side[size_t(e)])
        next[key] = uint8_t(Placement::Cpu);
    }
  }

  // Resident promotion: of the device-labelled experts, the ones whose
  // activations save the most bytes become the pinned set, up to the reserved
  // capacity (the cache region still holds a whole block's selection).
  const uint64_t cap =
      n_slots_ > max_experts_ ? n_slots_ - max_experts_ : 0;
  std::vector<std::pair<double, uint64_t>> ranked;
  ranked.reserve(total_keys_);
  for (uint64_t key = 0; key < total_keys_; ++key)
    if (next[size_t(key)] != uint8_t(Placement::Cpu) && act_rate_[size_t(key)] > 0.0)
      ranked.push_back({act_rate_[size_t(key)], key});
  std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  uint64_t resident = 0;
  for (const auto& r : ranked) {
    if (resident >= cap) break;
    next[size_t(r.second)] = uint8_t(Placement::Resident);
    ++resident;
  }
  const uint64_t old_pin = pin_slots_;
  pin_slots_ = resident;
  if (pin_slots_ < old_pin)
    for (uint64_t s = pin_slots_; s < old_pin && s < pinned_.size(); ++s)
      pinned_[size_t(s)] = 0;

  label_ = std::move(next);
  stats_.placed_resident = resident;
  stats_.placed_upload = 0;
  stats_.placed_cpu = 0;
  for (uint8_t v : label_) {
    if (v == uint8_t(Placement::Cpu)) ++stats_.placed_cpu;
    else if (v == uint8_t(Placement::Upload)) ++stats_.placed_upload;
  }
  const auto dt = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  stats_.solve_us = uint64_t(dt * 1.0e6);
  if (stats_enabled())
    std::fprintf(stderr,
                 "placement: resident=%llu upload=%llu cpu=%llu miss_rate=%.3f "
                 "solve=%.1fms\n",
                 static_cast<unsigned long long>(stats_.placed_resident),
                 static_cast<unsigned long long>(stats_.placed_upload),
                 static_cast<unsigned long long>(stats_.placed_cpu), miss_rate,
                 dt * 1.0e3);
}

void ExpertPool::cpu_mask(uint32_t block, std::span<const int64_t> ids,
                          std::vector<uint8_t>& mask) const {
  mask.clear();
  if (!placement_enabled_ || ids.empty()) return;
  std::lock_guard<std::mutex> lk(mutex_);
  const BlockInfo& info =
      block < blocks_.size() ? blocks_[size_t(block)] : BlockInfo{};
  if (info.experts == 0 || label_.empty()) return;
  int64_t max_id = -1;
  for (int64_t id : ids) max_id = std::max(max_id, id);
  if (max_id < 0) return;
  mask.assign(size_t(max_id) + 1, 0);
  for (int64_t id : ids) {
    if (id < 0 || uint64_t(id) >= info.experts) continue;
    if (label_[size_t(info.key_base) + size_t(id)] == uint8_t(Placement::Cpu))
      mask[size_t(id)] = 1;
  }
}

ExpertPool::Routing ExpertPool::routing() const {
  std::lock_guard<std::mutex> lk(mutex_);
  Routing out;
  if (blocks_.empty()) return out;
  // Only a routed block has a routing summary; a dense layer's entry stays
  // empty and must not dilute the mean or the per-layer movement sum.
  uint32_t routed = 0;
  for (const BlockInfo& b : blocks_) {
    if (b.experts == 0) continue;
    ++routed;
    out.nodes = std::max(out.nodes, b.nodes);
    for (size_t i = 0; i < out.distinct.size(); ++i)
      out.distinct[i] += b.distinct[i];
    out.hit_rate += b.recent_ent
                        ? double(b.recent_hit) / double(b.recent_ent)
                        : 0.0;
    out.hit_delta += b.prior_ent
                         ? double(b.recent_hit) / double(b.recent_ent) -
                               double(b.prior_hit) / double(b.prior_ent)
                         : 0.0;
  }
  const double n = double(routed);
  if (routed > 0) {
    for (double& d : out.distinct) d /= n;
    out.hit_rate /= n;
    out.hit_delta /= n;
  }
  out.upload_bw = upload_bw_;
  out.blocks = routed;
  return out;
}

// Book the samples whose end mark has completed since the last call, and free
// their slots. A sample whose end is still in flight stays pending; the caller
// reads it on a later select(). The rate is bytes over the copies' own GPU
// span, so a host thread that issues faster than the link cannot inflate it.
void ExpertPool::collect_upload_samples() {
  for (UploadSample& u : upload_samples_) {
    if (!u.pending) continue;
    double seconds = 0.0;
    if (!device::event_elapsed_timed(u.start, u.end, &seconds)) continue;
    u.pending = false;
    if (u.bytes > 0 && seconds > 0.0) {
      const double bw = double(u.bytes) / seconds;
      upload_bw_ = upload_bw_ > 0.0 ? 0.75 * upload_bw_ + 0.25 * bw : bw;
    }
    u.bytes = 0;
  }
}

std::expected<void, std::string> ExpertPool::select(
    uint32_t block, std::span<const int64_t> ids, bool upload_misses,
    bool defer_wait, uint32_t rows, std::span<const uint8_t> cpu_experts) {
  std::lock_guard<std::mutex> lk(mutex_);
  // Read any completion-timed sample an earlier node left; this is the lazy
  // read that turns its event span into a bandwidth sample.
  collect_upload_samples();
  const auto select_t0 = std::chrono::steady_clock::now();
  const uint64_t bytes_before = stats_.bytes;
  const BlockInfo& info = block < blocks_.size() ? blocks_[block] : BlockInfo{};
  if (info.experts == 0)
    return std::unexpected("expert pool: block " + std::to_string(block) +
                           " has no routed experts");
  for (int64_t id : ids) {
    if (id < 0 || uint64_t(id) >= info.experts)
      return std::unexpected("expert pool: expert " + std::to_string(id) +
                             " out of range for block " +
                             std::to_string(block));
  }
  if (ids.empty()) return {};
  entries_since_boundary_ += ids.size();

  if (std::FILE* f = trace_file()) {
    std::fprintf(f, "%u %zu", block, ids.size());
    for (int64_t id : ids) std::fprintf(f, " %lld", static_cast<long long>(id));
    std::fputc('\n', f);
    std::fflush(f);
  }

  const uint64_t node = ++stats_.nodes;
  // Aging LFU: every kAgePeriod nodes the per-key counts halve, so one burst
  // of use fades while a set that keeps returning holds its place. A decode
  // step is one node per block, so the counts age roughly every 26 steps.
  if (node % kAgePeriod == 0)
    for (uint32_t& u : uses_) u >>= 1;

  // The distinct keys this node needs; a slot holding one of them may not be
  // evicted.
  std::vector<int64_t> needed;
  needed.reserve(ids.size());
  for (int64_t id : ids) {
    const int64_t key = int64_t(info.key_base) + id;
    if (std::find(needed.begin(), needed.end(), key) == needed.end())
      needed.push_back(key);
  }

  // The selection buffer, one int32 slot per id.
  if (uint64_t(ids.size()) > sel_entries_) {
    device::PurposeScope purpose("expert-pool");
    const uint64_t handle = device::acquire(uint64_t(ids.size()) * sizeof(int32_t));
    if (!handle)
      return std::unexpected(
          "expert pool: cannot grow the selection buffer");
    if (sel_handle_) device::release(sel_handle_, 0);
    sel_handle_ = handle;
    sel_entries_ = uint64_t(ids.size());
  }
  sel_host_.resize(ids.size());

  // Copies issued ahead (prefetch) must finish before this node's copies touch
  // the same slot, and a prefetched slot must be complete before the kernel
  // reads it. Both are stream waits, not host waits: the copies had the block's
  // other nodes to travel under.
  if (prefetch_staging_ && prefetch_ready_) {
    if ((staging_ && !device::staging_chain(staging_, prefetch_staging_)) ||
        !device::staging_wait(prefetch_staging_))
      return std::unexpected(
          "expert pool: cannot order the prefetched copies");
    prefetch_ready_ = false;
  }

  // The copy stream must not overwrite a slot an earlier node's kernel may
  // still be reading (the synchronous cudaMemcpy this replaces got that for
  // free). One event orders all the copies of this node behind that work.
  if (staging_ && !device::staging_begin(staging_))
    return std::unexpected(
        "expert pool: cannot start the staging pipeline");

  // Reserve a completion-timed sample for this node. The start mark goes on the
  // copy stream now, before any copy, so the pair's span is this node's copies
  // and nothing the stream waited on before them. With no copy stream (the
  // synchronous fallback) the host span is the completion time instead. A graph
  // capture is skipped: an event recorded into a capture has no readable
  // timestamp, and a replay has no per-node host timing either.
  size_t sample = kUploadSamples;
  if (staging_ && !graph_capturing()) {
    for (size_t i = 0; i < kUploadSamples; ++i) {
      UploadSample& u = upload_samples_[i];
      if (u.pending) continue;
      if (!u.start) u.start = device::event_create_timed();
      if (!u.end) u.end = device::event_create_timed();
      if (!u.start || !u.end) break;
      if (!device::event_record(u.start, staging_)) break;
      u.bytes = 0;
      sample = i;
      break;
    }
  }

  auto put = [this](const void* host, uint64_t handle, uint64_t bytes) {
    if (staging_) return device::staging_upload(staging_, host, handle, bytes);
    return device::upload(host, handle, bytes);
  };

  // Upload overlap. With it on and the caller deferring the wait, each miss
  // records a completion mark of its own on the copy stream and the kernel
  // waits for that mark just before using the expert, so residents compute
  // while the misses travel. A node whose marks could not all be recorded
  // falls back to waiting for every copy at the end. A graph capture keeps the
  // node-wide wait: the per-entry dependency spans two streams, which a
  // recording cannot express.
  bool overlapped = overlap_ && defer_wait && !graph_capturing();
  if (uint64_t(ids.size()) > event_handles_.size())
    event_handles_.resize(ids.size(), 0);
  entry_events_.resize(ids.size());
  std::fill(entry_events_.begin(), entry_events_.end(), uint64_t{0});
  // key -> mark, for an id selected twice in one node: the later entries are
  // hits on the slot an earlier entry uploaded, so they carry its mark.
  std::vector<std::pair<int64_t, uint64_t>> marks;
  marks.reserve(ids.size());
  // Protected-hot policy: keys hit in this node (distinct, not uploaded in
  // this node) earn a probation hit once the node is accounted below.
  std::vector<int64_t> hit_keys;
  std::vector<int64_t> uploaded_keys;
  if (protected_evict()) {
    hit_keys.reserve(needed.size());
    uploaded_keys.reserve(needed.size());
  }
  auto mark_for = [this](size_t j) -> uint64_t {
    if (event_handles_[j] == 0) event_handles_[j] = device::event_create();
    return event_handles_[j];
  };

  uint32_t node_hits = 0;
  for (size_t j = 0; j < ids.size(); ++j) {
    const int64_t key = int64_t(info.key_base) + ids[j];
    // A placement label of host compute: no slot, no copy, no eviction.
    if (ids[j] < int64_t(cpu_experts.size()) && cpu_experts[size_t(ids[j])]) {
      sel_host_[j] = -1;
      ++stats_.misses;
      ++stats_.cpu_misses;
      ++misses_since_boundary_;
      continue;
    }
    int32_t slot = slot_of_[key];
    if (slot >= 0) {
      ++stats_.hits;
      ++node_hits;
      // A slot this select found because prefetch() brought it in: count it
      // once, as used.
      if (prefetched_[size_t(key)] != 0) {
        prefetched_[size_t(key)] = 0;
        ++stats_.prefetch_hits;
      }
      if (protected_evict()) {
        const bool fresh_upload =
            std::find(uploaded_keys.begin(), uploaded_keys.end(), key) !=
            uploaded_keys.end();
        if (!fresh_upload &&
            std::find(hit_keys.begin(), hit_keys.end(), key) ==
                hit_keys.end())
          hit_keys.push_back(key);
      }
      // A repeated id: this entry is a hit on a slot an earlier entry of this
      // same node is still uploading, so it waits for that entry's mark.
      if (overlapped)
        for (const auto& m : marks)
          if (m.first == key) {
            entry_events_[j] = m.second;
            break;
          }
    } else {
      int32_t victim = -1;
      if (upload_misses) {
        victim = victim_for(needed);
        if (victim < 0)
          return std::unexpected(
              "expert pool: every slot is needed by one node");
        if (owner_[victim] >= 0) {
          slot_of_[owner_[victim]] = -1;
          note_evicted(owner_[victim]);
        }
      } else {
        // SONICBOOM_MOE_CPU_MISSES: fill an empty slot if there is one; a full
        // pool leaves the key to the host. Never evicts, so the pool's
        // contents stop changing once it is full.
        for (uint64_t s = 0; s < n_slots_; ++s) {
          if (owner_[s] < 0) {
            victim = int32_t(s);
            break;
          }
        }
        if (victim < 0) {
          sel_host_[j] = -1;
          ++stats_.misses;
          ++stats_.cpu_misses;
          ++misses_since_boundary_;
          continue;
        }
      }

      const quant::QuantizedTensor* role_tensors[3] = {gate_of_[key],
                                                       up_of_[key],
                                                       down_of_[key]};
      for (uint32_t role = 0; role < 3; ++role) {
        const quant::QuantizedTensor& t = *role_tensors[role];
        const uint64_t bytes = t.byte_size();
        const uint64_t base = handles_[role] + uint64_t(victim) * stride_[role];
        // A mapped expert's bytes are read through the ring and then dropped:
        // the resident set is the pool's working set, not the whole file. A
        // mapped page fault would do this anyway; preload lets the kernel read
        // ahead, and release keeps later nodes from paying for the copies a
        // previous one made.
        const bool advise =
            ring_advise_ && t.file_backed() && host_pin_ == HostPin::Ring;
        if (advise) (void)device::preload_mapped_pages(t.data().data(), bytes);
        if (!put(t.data().data(), base, bytes)) {
          owner_[victim] = -1;
          return std::unexpected(
              "expert pool: cannot copy an expert matrix to the device");
        }
        if (advise) (void)device::release_mapped_pages(t.data().data(), bytes);
        // Keep the kernel's read-ahead tail zero.
        const uint64_t tail = stride_[role] - bytes;
        if (tail > 0 && !put_zero_tail(put, base + bytes, tail)) {
          owner_[victim] = -1;
          return std::unexpected(
              "expert pool: cannot zero a slot's read-ahead tail");
        }
        stats_.bytes += bytes;
      }
      owner_[victim] = key;
      slot_of_[key] = victim;
      if (protected_evict()) {
        clear_protected(key);
        uploaded_keys.push_back(key);
      }
      ++stats_.misses;
      ++misses_since_boundary_;
      slot = victim;
      // The mark goes after the expert's last copy (the tail zeros included),
      // so waiting on it means the whole slot is readable.
      if (overlapped) {
        const uint64_t ev = mark_for(j);
        if (ev && device::event_record(ev, staging_)) {
          entry_events_[j] = ev;
          marks.emplace_back(key, ev);
        } else {
          overlapped = false;  // the end waits for every copy instead
        }
      }
    }
    sel_host_[j] = slot;
  }

  // Close this node's copy span. The end mark goes before the selection-buffer
  // write so the span and the bytes booked below cover the expert uploads only.
  if (sample < kUploadSamples) {
    UploadSample& u = upload_samples_[sample];
    if (device::event_record(u.end, staging_))
      u.pending = true;
    else
      sample = kUploadSamples;
  }

  // Stamp every slot this node uses, once, and count the use of its key. A key
  // the host computes has no slot and left the pool unchanged.
  for (int64_t key : needed) {
    const int32_t s = slot_of_[size_t(key)];
    if (s < 0) continue;
    stamp_[size_t(s)] = node;
    ++uses_[size_t(key)];
  }
  if (protected_evict()) {
    for (int64_t key : hit_keys) {
      const int32_t s = slot_of_[size_t(key)];
      if (s < 0 || pinned_[size_t(s)]) continue;
      if (protected_key_[size_t(key)]) continue;
      if (++prob_hits_[size_t(key)] >= expert_pool_policy::kPromoteHits)
        promote_protected(key, needed);
    }
  }

  if (!put(sel_host_.data(), sel_handle_,
           uint64_t(ids.size()) * sizeof(int32_t)))
    return std::unexpected(
        "expert pool: cannot write the selection buffer");
  // With overlap the kernel waits per entry, so the node-wide wait is skipped;
  // the selection buffer is not read by any kernel, so it needs no waiter.
  if (staging_ && !overlapped && !device::staging_commit(staging_))
    return std::unexpected(
        "expert pool: cannot commit the staged copies");
  // The gate's routing summary: this node's experts and how many of its
  // entries found theirs resident. Bookkeeping only; residency is unchanged.
  note_routing(blocks_[block], ids, node_hits, rows);
  if (placement_enabled_) note_placement(block, ids, rows);
  // Upload throughput, for the gate's byte term: only calls that moved bytes
  // are samples (a fully resident node says nothing about bandwidth). The bytes
  // go to the node's completion-timed sample, booked when a later select() sees
  // its end mark complete; the measured rate is the link's, not the issue
  // thread's. The synchronous fallback has no copy stream, so its host span is
  // the completion time.
  const uint64_t moved = stats_.bytes - bytes_before;
  if (moved > 0) {
    if (sample < kUploadSamples) {
      upload_samples_[sample].bytes = moved;
    } else if (!staging_ && !graph_capturing()) {
      const double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - select_t0)
                            .count();
      if (dt > 0.0) {
        const double bw = double(moved) / dt;
        upload_bw_ = upload_bw_ > 0.0 ? 0.75 * upload_bw_ + 0.25 * bw : bw;
      }
    }
  }
  return {};
}

int32_t ExpertPool::victim_for(const std::vector<int64_t>& needed) const {
  // Evict the least-used slot this node does not need; a tie goes to the older
  // stamp, then the lowest slot index. An empty slot has no key, so it counts
  // as unused and is taken first. A slot holding a pinned key is never a
  // victim: the pinned region moves only in rebalance().
  const auto needed_fn = [&needed](int64_t key) {
    return std::find(needed.begin(), needed.end(), key) != needed.end();
  };
  if (protected_evict()) {
    return expert_pool_policy::pick_victim_protected(
        n_slots_, [this](uint64_t s) { return owner_[s]; },
        [this](uint64_t s) {
          const int64_t k = owner_[s];
          return k >= 0 ? uses_[size_t(k)] : uint32_t{0};
        },
        [this](uint64_t s) { return stamp_[s]; },
        [this](uint64_t s) { return pinned_[size_t(s)] != 0; },
        [this](int64_t k) { return protected_key_[size_t(k)] != 0; },
        needed_fn);
  }
  int32_t victim = -1;
  uint64_t victim_use = 0, victim_stamp = 0;
  for (uint64_t s = 0; s < n_slots_; ++s) {
    if (pinned_[size_t(s)]) continue;
    if (owner_[s] >= 0 && needed_fn(owner_[s])) continue;
    const uint64_t use =
        owner_[s] >= 0 ? uses_[size_t(owner_[s])] : uint64_t{0};
    if (victim < 0 || use < victim_use ||
        (use == victim_use && stamp_[s] < victim_stamp)) {
      victim = int32_t(s);
      victim_use = use;
      victim_stamp = stamp_[s];
    }
  }
  return victim;
}

void ExpertPool::clear_protected(int64_t key) {
  if (protected_key_.empty() || key < 0 ||
      size_t(key) >= protected_key_.size())
    return;
  const size_t k = size_t(key);
  if (protected_key_[k]) {
    protected_key_[k] = 0;
    if (protected_count_ > 0) --protected_count_;
  }
  prob_hits_[k] = 0;
}

void ExpertPool::forget_protection() {
  std::fill(protected_key_.begin(), protected_key_.end(), 0);
  std::fill(prob_hits_.begin(), prob_hits_.end(), 0);
  protected_count_ = 0;
}

int32_t ExpertPool::protected_demotion(
    const std::vector<int64_t>& needed) const {
  return expert_pool_policy::pick_demotion_protected(
      n_slots_, [this](uint64_t s) { return owner_[s]; },
      [this](uint64_t s) {
        const int64_t k = owner_[s];
        return k >= 0 ? uses_[size_t(k)] : uint32_t{0};
      },
      [this](uint64_t s) { return stamp_[s]; },
      [this](uint64_t s) { return pinned_[size_t(s)] != 0; },
      [this](int64_t k) { return protected_key_[size_t(k)] != 0; },
      [&needed](int64_t k) {
        return std::find(needed.begin(), needed.end(), k) != needed.end();
      });
}

void ExpertPool::promote_protected(int64_t key,
                                   const std::vector<int64_t>& needed) {
  const uint64_t cap = protected_cap();
  if (cap == 0 || key < 0 || size_t(key) >= protected_key_.size()) return;
  if (protected_key_[size_t(key)]) return;
  if (protected_count_ >= cap) {
    const int32_t victim = protected_demotion(needed);
    if (victim < 0) return;
    const int64_t old = owner_[size_t(victim)];
    if (old < 0) return;
    clear_protected(old);
    if (protected_count_ >= cap) return;
  }
  protected_key_[size_t(key)] = 1;
  ++protected_count_;
  prob_hits_[size_t(key)] = 0;
}

void ExpertPool::enforce_protected_cap() {
  if (!protected_evict()) return;
  const std::vector<int64_t> none;
  while (protected_count_ > protected_cap()) {
    const int32_t victim = protected_demotion(none);
    if (victim < 0) break;
    const int64_t key = owner_[size_t(victim)];
    if (key < 0) break;
    clear_protected(key);
  }
}

void ExpertPool::note_evicted(int64_t key) {
  if (protected_evict()) clear_protected(key);
  if (prefetched_[size_t(key)] == 0) return;
  prefetched_[size_t(key)] = 0;
  stats_.prefetch_waste += gate_of_[size_t(key)]->byte_size() +
                           up_of_[size_t(key)]->byte_size() +
                           down_of_[size_t(key)]->byte_size();
}

std::expected<void, std::string> ExpertPool::prefetch(
    uint32_t block, std::span<const int64_t> ids) {
  std::lock_guard<std::mutex> lk(mutex_);
  if (!prefetch_staging_ || ids.empty()) return {};
  const BlockInfo& info = block < blocks_.size() ? blocks_[block] : BlockInfo{};
  if (info.experts == 0) return {};

  // The distinct predicted keys, in rank order; the needed set protects an
  // earlier admission of this call from a later one.
  std::vector<int64_t> needed;
  needed.reserve(ids.size());
  for (int64_t id : ids) {
    if (id < 0 || uint64_t(id) >= info.experts) continue;
    const int64_t key = int64_t(info.key_base) + id;
    if (std::find(needed.begin(), needed.end(), key) == needed.end())
      needed.push_back(key);
  }
  if (needed.empty()) return {};

  std::vector<int64_t> todo;
  todo.reserve(needed.size());
  for (int64_t key : needed)
    if (slot_of_[size_t(key)] < 0) todo.push_back(key);
  if (todo.empty()) return {};
  ++stats_.prefetch_nodes;

  // The copies wait for everything already launched on the compute stream, so
  // a slot this block's kernel still reads is not overwritten under it, and
  // run on the prefetch pipeline so nothing waits for them here.
  if (!device::staging_begin(prefetch_staging_)) {
    prefetch_ready_ = false;
    return std::unexpected(
        "expert pool: cannot start the prefetch pipeline");
  }

  auto fail = [this](const char* msg) -> std::expected<void, std::string> {
    // A partial copy leaves slot contents unknown. Forget every residency (the
    // arrays are fully rewritten by the next select), so a failed prefetch can
    // never turn a later hit into a stale read. The next select misses and
    // uploads everything, which is slower but identical. The copies already
    // queued are fenced first, so that select's copies and kernel are ordered
    // after them rather than racing them.
    std::fill(owner_.begin(), owner_.end(), -1);
    std::fill(slot_of_.begin(), slot_of_.end(), -1);
    std::fill(prefetched_.begin(), prefetched_.end(), 0);
    std::fill(pinned_.begin(), pinned_.end(), 0);
    forget_protection();
    prefetch_ready_ = device::staging_fence(prefetch_staging_);
    return std::unexpected(std::string("expert pool: ") + msg);
  };

  for (int64_t key : todo) {
    const int32_t slot = victim_for(needed);
    if (slot < 0) break;  // every slot holds a predicted expert: nothing to gain
    if (owner_[slot] >= 0) {
      slot_of_[size_t(owner_[slot])] = -1;
      note_evicted(owner_[slot]);
    }
    const quant::QuantizedTensor* role_tensors[3] = {gate_of_[size_t(key)],
                                                     up_of_[size_t(key)],
                                                     down_of_[size_t(key)]};
    for (uint32_t role = 0; role < 3; ++role) {
      const quant::QuantizedTensor& t = *role_tensors[role];
      const uint64_t bytes = t.byte_size();
      const uint64_t base = handles_[role] + uint64_t(slot) * stride_[role];
      // Read the mapped bytes ahead (this is the layer that predicts them) and
      // drop them again once the ring has them.
      const bool advise =
          ring_advise_ && t.file_backed() && host_pin_ == HostPin::Ring;
      if (advise) (void)device::preload_mapped_pages(t.data().data(), bytes);
      if (!device::staging_upload(prefetch_staging_, t.data().data(), base,
                                  bytes))
        return fail("cannot copy a predicted expert to the device");
      if (advise) (void)device::release_mapped_pages(t.data().data(), bytes);
      const uint64_t tail = stride_[role] - bytes;
      if (tail > 0) {
        auto stage_put = [this](const void* h, uint64_t a, uint64_t n) {
          return device::staging_upload(prefetch_staging_, h, a, n);
        };
        if (!put_zero_tail(stage_put, base + bytes, tail))
          return fail("cannot zero a slot's read-ahead tail");
      }
      stats_.prefetch_bytes += bytes;
      stats_.bytes += bytes;
    }
    owner_[slot] = key;
    slot_of_[size_t(key)] = slot;
    if (protected_evict()) clear_protected(key);
    stamp_[slot] = stats_.nodes;
    prefetched_[size_t(key)] = 1;
    ++stats_.prefetch_uploads;
    // A prefetched key is a key the working set needed brought in, whether the
    // copy happens here or in a later select(). The boundary growth test must
    // see it: with prefetch on, select() finds the slot resident, so a
    // misses-only signal stays under the growth threshold and the pool is
    // left at the floor while the prefetch pipeline thrashes it.
    ++misses_since_boundary_;
  }

  // Record the batch's completion on the copy stream; select() waits for it.
  if (!device::staging_fence(prefetch_staging_)) {
    prefetch_ready_ = false;
    return fail("cannot fence the prefetched copies");
  }
  prefetch_ready_ = true;
  return {};
}

std::expected<void, std::string> ExpertPool::grow_to(uint64_t slots) {
  if (slots <= n_slots_) return {};
  slots = std::min(slots, max_slots_);
  if (slots <= n_slots_) return {};
  uint64_t fresh[3] = {0, 0, 0};
  auto fail = [&]() -> std::expected<void, std::string> {
    for (uint64_t& h : fresh)
      if (h) device::release(h, 0);
    return std::unexpected(
        std::string("expert pool: cannot grow to ") + std::to_string(slots) +
        " slots");
  };
  device::PurposeScope purpose("expert-pool");
  for (uint32_t role = 0; role < 3; ++role) {
    fresh[role] = device::acquire(slots * stride_[role]);
    if (!fresh[role]) return fail();
  }
  // Zero the new arrays first (a slot's read-ahead tail relies on the zeros a
  // fill does not write), then move the resident slots across. The copies are
  // waited for before the old arrays go back to the pool, so nothing the
  // allocator hands out next can overwrite a slot still being copied.
  for (uint32_t role = 0; role < 3; ++role)
    if (!device::memset_device(fresh[role], 0, slots * stride_[role]))
      return fail();
  for (uint32_t role = 0; role < 3; ++role)
    if (!device::device_copy_wait(handles_[role], fresh[role],
                                  n_slots_ * stride_[role]))
      return fail();
  for (uint32_t role = 0; role < 3; ++role) {
    device::release(handles_[role], 0);
    handles_[role] = fresh[role];
    fresh[role] = 0;
  }
  n_slots_ = slots;
  owner_.resize(size_t(slots), -1);
  stamp_.resize(size_t(slots), 0);
  pinned_.resize(size_t(slots), 0);
  // The reserved region keeps its share of the larger pool.
  const uint64_t pin_cap = n_slots_ > max_experts_ ? n_slots_ - max_experts_ : 0;
  pin_slots_ =
      std::min<uint64_t>(uint64_t(double(n_slots_) * pin_frac_), pin_cap);
  enforce_protected_cap();
  if (stats_enabled())
    std::fprintf(stderr, "expert pool: grew to %llu slots\n",
                 static_cast<unsigned long long>(n_slots_));
  return {};
}

std::expected<void, std::string> ExpertPool::rebalance(uint64_t kv_reserve_bytes) {
  std::lock_guard<std::mutex> lk(mutex_);
  if (blocks_.empty()) return {};
  ++stats_.pin_calls;

  // SONICBOOM_MOE_PREFETCH=auto precision gate: a pure integer check at the
  // request boundary. If fewer than 90% of the entries the prediction
  // uploaded found a use, prefetch stays off from now on and the pipeline is
  // released; no timing enters the decision.
  if (prefetch_auto_ && prefetch_staging_ &&
      !prefetch_auto_precise(stats_.prefetch_hits, stats_.prefetch_uploads)) {
    device::staging_destroy(prefetch_staging_);
    prefetch_staging_ = nullptr;
    prefetch_ready_ = false;
    prefetch_auto_ = false;
    if (stats_enabled())
      std::fprintf(stderr,
                   "expert prefetch: auto disabled at boundary hits=%llu "
                   "uploads=%llu\n",
                   static_cast<unsigned long long>(stats_.prefetch_hits),
                   static_cast<unsigned long long>(stats_.prefetch_uploads));
  }

  // Storage pruning: grow toward the budget when the routing missed more than
  // a quarter of the entries it selected since the last boundary. The step is
  // every whole 64-slot block the card can spare at that boundary; a doubling
  // is the fallback when the free-memory figure is unavailable or the full
  // step does not fit. Both figures are entry counts, never timings: a given
  // routing history grows the pool the same way.
  //
  // The budget is also bounded by the memory the card can spare right now:
  // the free bytes less the 1024 MB margin and the next turn's predicted KV
  // growth. The arrays the pool already holds are not part of that spare:
  // grow_to allocates the new ones while the old ones are still live (the
  // copy needs both), so their release only lands after the step. A pool that
  // grew into the KV set's room would force that set to fail (or to page)
  // later; growth waits for a boundary where the memory is there.
  if (growable_ && n_slots_ < max_slots_ && misses_since_boundary_ > 0) {
    const uint64_t entries = entries_since_boundary_;
    if (entries == 0 || misses_since_boundary_ * 4 > entries) {
      const uint64_t step = std::min<uint64_t>(
          max_slots_,
          (std::max<uint64_t>(n_slots_ + 64, n_slots_ * 2) + 63) / 64 * 64);
      uint64_t want = step;
      const uint64_t slot_bytes =
          stride_[kGate] + stride_[kUp] + stride_[kDown];
      uint64_t free_mem = 0;
      if (slot_bytes > 0 && device::free_bytes(&free_mem)) {
        const uint64_t reserved = 1024ull * 1024ull * 1024ull;
        const uint64_t claim = reserved + kv_reserve_bytes;
        const uint64_t budget = free_mem > claim ? free_mem - claim : 0;
        const uint64_t cap = budget / slot_bytes / 64 * 64;
        // All the room the card can spare now, not one doubling: the miss
        // rate has just measured the working set as bigger than the pool, and
        // taking the space over several requests would spend each of them at
        // that bad hit rate. What bounds the step is memory, not time, so a
        // given routing history and device state grow the pool the same way.
        want = std::min(max_slots_, cap);
      }
      if (stats_enabled())
        std::fprintf(stderr,
                     "expert pool: boundary slots=%llu max=%llu misses=%llu "
                     "entries=%llu free=%llu kv_reserve=%llu want=%llu\n",
                     static_cast<unsigned long long>(n_slots_),
                     static_cast<unsigned long long>(max_slots_),
                     static_cast<unsigned long long>(misses_since_boundary_),
                     static_cast<unsigned long long>(entries),
                     static_cast<unsigned long long>(free_mem),
                     static_cast<unsigned long long>(kv_reserve_bytes),
                     static_cast<unsigned long long>(want));
      if (want >= n_slots_ + 64) {
        auto grown = grow_to(want);
        // A big jump asks for three large contiguous arrays; when that fails
        // the doubling step may still fit, and the next boundary tries again.
        if (!grown && want != step && step >= n_slots_ + 64)
          grown = grow_to(step);
        if (!grown && stats_enabled())
          std::fprintf(stderr, "expert pool: %s\n", grown.error().c_str());
      }
    }
  }
  entries_since_boundary_ = 0;
  misses_since_boundary_ = 0;
  if (placement_enabled_) solve_placement();
  enforce_protected_cap();
  if (pin_slots_ == 0) return {};

  // The pinned set. With the placement solver on, its Resident labels are the
  // set (the solver also set pin_slots_ to their count). Otherwise: each
  // block's hottest experts by aging use, up to that block's share of the
  // reserved slots (the remainder goes to the lowest blocks, so the split is
  // a fixed function of the pool shape). An expert never selected is not a
  // candidate, and ties go to the lower id.
  std::vector<int64_t> target;
  target.reserve(size_t(pin_slots_));
  if (placement_enabled_) {
    for (uint64_t key = 0; key < label_.size(); ++key)
      if (label_[size_t(key)] == uint8_t(Placement::Resident))
        target.push_back(int64_t(key));
    if (target.size() > pin_slots_) target.resize(size_t(pin_slots_));
  } else {
    const size_t nb = blocks_.size();
    const uint64_t share = pin_slots_ / nb;
    const uint64_t extra = pin_slots_ % nb;
    for (size_t b = 0; b < nb; ++b) {
      const BlockInfo& info = blocks_[b];
      if (info.experts == 0) continue;
      uint64_t quota = share + (b < extra ? 1 : 0);
      if (quota == 0) continue;
      std::vector<int64_t> ids(size_t(info.experts));
      for (uint32_t e = 0; e < info.experts; ++e) ids[e] = e;
      std::sort(ids.begin(), ids.end(), [&](int64_t x, int64_t y) {
        const uint32_t ux = uses_[size_t(info.key_base + x)];
        const uint32_t uy = uses_[size_t(info.key_base + y)];
        return ux != uy ? ux > uy : x < y;
      });
      for (int64_t id : ids) {
        if (quota == 0) break;
        if (uses_[size_t(info.key_base + id)] == 0) break;
        target.push_back(int64_t(info.key_base) + id);
        --quota;
      }
    }
  }
  std::vector<int64_t> lookup = target;
  std::sort(lookup.begin(), lookup.end());
  auto wanted = [&lookup](int64_t key) {
    return std::binary_search(lookup.begin(), lookup.end(), key);
  };

  // A reserved slot whose key fell out of the set is evicted now; one whose
  // key stayed keeps it. The rest of the reserved region is free for the
  // set's newcomers, in target order.
  std::vector<int64_t> free_slots;
  for (uint64_t s = 0; s < pin_slots_; ++s) {
    const int64_t key = owner_[s];
    if (key >= 0 && !wanted(key)) {
      slot_of_[size_t(key)] = -1;
      note_evicted(key);
      owner_[s] = -1;
      pinned_[size_t(s)] = 0;
    }
    if (owner_[s] >= 0)
      pinned_[size_t(s)] = 1;  // pass above left only wanted keys
    else
      free_slots.push_back(int64_t(s));
  }

  struct Placement {
    int64_t key;
    int32_t from;  // its present slot, or -1 when it is not resident
  };
  std::vector<Placement> pending;
  for (int64_t key : target) {
    const int32_t cur = slot_of_[size_t(key)];
    if (cur >= 0 && uint64_t(cur) < pin_slots_ && pinned_[size_t(cur)])
      continue;  // already pinned
    pending.push_back({key, cur});
  }
  if (pending.size() > free_slots.size())
    pending.resize(free_slots.size());  // target keys <= reserved slots
  if (pending.empty()) return {};

  // One staging batch, ordered behind the compute stream like a select()'s
  // copies (a request boundary normally has nothing in flight, but this keeps
  // a caller that reaches it mid-flight safe).
  if (staging_ && !device::staging_begin(staging_))
    return std::unexpected(
        "expert pool: cannot start the staging pipeline for rebalancing");
  auto put = [this](const void* host, uint64_t handle, uint64_t bytes) {
    if (staging_) return device::staging_upload(staging_, host, handle, bytes);
    return device::upload(host, handle, bytes);
  };
  for (const Placement& p : pending) {
    const uint64_t dst = uint64_t(free_slots.back());
    free_slots.pop_back();
    const quant::QuantizedTensor* roles[3] = {gate_of_[size_t(p.key)],
                                              up_of_[size_t(p.key)],
                                              down_of_[size_t(p.key)]};
    for (uint32_t role = 0; role < 3; ++role) {
      const quant::QuantizedTensor& t = *roles[role];
      const uint64_t bytes = t.byte_size();
      const uint64_t base = handles_[role] + dst * stride_[role];
      if (!put(t.data().data(), base, bytes))
        return std::unexpected(
            "expert pool: cannot copy a pinned expert to the device");
      const uint64_t tail = stride_[role] - bytes;
      if (tail > 0 && !put_zero_tail(put, base + bytes, tail))
        return std::unexpected(
            "expert pool: cannot zero a pinned slot's read-ahead tail");
      stats_.bytes += bytes;
      stats_.pin_bytes += bytes;
    }
    // A key resident in the cache region keeps one slot, the pinned one.
    if (p.from >= 0) {
      owner_[size_t(p.from)] = -1;
      pinned_[size_t(p.from)] = 0;
    }
    owner_[size_t(dst)] = p.key;
    slot_of_[size_t(p.key)] = int32_t(dst);
    pinned_[size_t(dst)] = 1;
    stamp_[size_t(dst)] = stats_.nodes;
  }
  if (staging_ && !device::staging_commit(staging_))
    return std::unexpected(
        "expert pool: cannot commit the rebalanced pinned copies");
  enforce_protected_cap();
  return {};
}

std::expected<uint64_t, std::string> ExpertPool::make_room(uint64_t need) {
  std::lock_guard<std::mutex> lk(mutex_);
  if (blocks_.empty() || need == 0) return uint64_t{0};
  uint64_t free_mem = 0;
  if (!device::free_bytes(&free_mem))
    return std::unexpected("expert pool: cannot read the free device memory");
  // Parked blocks are available too: acquire() hands them out directly, and
  // an allocation of another size returns them to the driver and retries, so
  // the bytes a just-released KV set is holding count here.
  const uint64_t parked = device::stats().retained_bytes;
  uint64_t deficit = need > free_mem + parked ? need - (free_mem + parked) : 0;
  if (deficit == 0) return uint64_t{0};
  const uint64_t slot_bytes = stride_[kGate] + stride_[kUp] + stride_[kDown];
  if (slot_bytes == 0) return uint64_t{0};
  const uint64_t per_block = 64 * slot_bytes;
  uint64_t freed = 0;
  // The floor and the pinned region are never yielded, and every step frees a
  // whole 64-slot block.
  const uint64_t lowest = std::max(floor_slots_, pin_slots_);
  while (deficit > 0 && n_slots_ >= lowest + 64) {
    uint64_t blocks = (deficit + per_block - 1) / per_block;
    blocks = std::min(blocks, (n_slots_ - lowest) / 64);
    if (blocks == 0) break;
    auto shrunk = shrink_blocks(blocks);
    if (!shrunk) return std::unexpected(shrunk.error());
    freed += blocks * per_block;
    deficit = deficit > blocks * per_block ? deficit - blocks * per_block : 0;
  }
  // Hand the extents the pool gave up to the driver now, so the allocation
  // that asked for them does not have to trigger the allocator's own retry.
  device::trim();
  if (freed && stats_enabled())
    std::fprintf(stderr,
                 "expert pool: yielded %llu bytes (%llu slots) for KV\n",
                 static_cast<unsigned long long>(freed),
                 static_cast<unsigned long long>(freed / slot_bytes));
  return freed;
}

std::expected<void, std::string> ExpertPool::shrink_blocks(uint64_t blocks) {
  const uint64_t n = n_slots_;
  const uint64_t lowest = std::max(floor_slots_, pin_slots_);
  if (blocks == 0 || blocks * 64 > n || n - blocks * 64 < lowest)
    return std::unexpected("expert pool: the trim would pass the floor");
  // Blocks are numbered from the end: block j is the 64 slots
  // [n - 64*(j+1), n - 64*j). The first `blocks` of them are the ones a
  // resize removes; the cache region behind them supplies the victims.
  const uint64_t nblocks = (n - lowest) / 64;
  if (nblocks < blocks)
    return std::unexpected("expert pool: the trim would pass the floor");
  const auto block_start = [n](uint64_t j) { return n - 64 * (j + 1); };
  const auto block_aging = [&](uint64_t j) {
    const uint64_t s = block_start(j);
    uint64_t sum = 0;
    for (uint64_t i = 0; i < 64; ++i) {
      const int64_t key = owner_[size_t(s + i)];
      if (key >= 0) sum += uses_[size_t(key)];
    }
    return sum;
  };
  struct Candidate {
    uint64_t block;
    uint64_t aging;
  };
  std::vector<Candidate> victims;
  victims.reserve(size_t(nblocks - blocks));
  for (uint64_t j = blocks; j < nblocks; ++j)
    victims.push_back({j, block_aging(j)});
  std::sort(victims.begin(), victims.end(), [](const Candidate& a,
                                               const Candidate& b) {
    return a.aging != b.aging ? a.aging < b.aging : a.block < b.block;
  });
  // A node may still be reading a slot an earlier one is about to move; the
  // boundary normally has nothing in flight, but order the moves behind it.
  device::synchronize();
  // Move each tail block's keys into a victim's slots and evict the victims'
  // own keys (the lowest aging counts). Moving where a matrix is found does
  // not change a result; the choice reads the routing history only. When the
  // trim takes more blocks than survive behind them, the extra tail blocks
  // have no destination and their keys are evicted below with the rest.
  const uint64_t moved = std::min<uint64_t>(blocks, victims.size());
  for (uint64_t j = 0; j < moved; ++j) {
    const uint64_t v = victims[size_t(j)].block;
    if (v == j) continue;
    const uint64_t dst = block_start(v);
    const uint64_t src = block_start(j);
    for (uint64_t i = 0; i < 64; ++i) {
      const uint64_t d = dst + i;
      const uint64_t s = src + i;
      const int64_t key = owner_[size_t(s)];
      const int64_t old = owner_[size_t(d)];
      if (old >= 0) {
        slot_of_[size_t(old)] = -1;
        note_evicted(old);
        owner_[size_t(d)] = -1;
      }
      if (key >= 0) {
        for (uint32_t r = 0; r < 3; ++r)
          if (!device::device_copy_wait(handles_[r] + s * stride_[r],
                                        handles_[r] + d * stride_[r],
                                        stride_[r]))
            return std::unexpected(
                "expert pool: cannot move a slot while trimming");
        owner_[size_t(d)] = key;
        slot_of_[size_t(key)] = int32_t(d);
        stamp_[size_t(d)] = stamp_[size_t(s)];
        pinned_[size_t(d)] = pinned_[size_t(s)];
      }
      owner_[size_t(s)] = -1;
      pinned_[size_t(s)] = 0;
    }
  }
  // Whatever the tail blocks still hold is the victims' old content.
  const uint64_t target = n - blocks * 64;
  for (uint64_t s = target; s < n; ++s) {
    const int64_t key = owner_[size_t(s)];
    if (key >= 0) {
      slot_of_[size_t(key)] = -1;
      note_evicted(key);
      owner_[size_t(s)] = -1;
      pinned_[size_t(s)] = 0;
    }
  }
  return resize_arrays(target);
}

std::expected<void, std::string> ExpertPool::resize_arrays(uint64_t target) {
  const uint64_t n = n_slots_;
  if (target >= n) return {};
  device::PurposeScope purpose("expert-pool");
  uint64_t old_bytes[3];
  uint64_t new_bytes[3];
  for (uint32_t r = 0; r < 3; ++r) {
    old_bytes[r] = n * stride_[r];
    new_bytes[r] = target * stride_[r];
  }
  auto commit = [this, target]() {
    n_slots_ = target;
    // A trim (make_room) can take a resident pool below one slot per key;
    // from then on a key without a slot streams again. The arithmetic is
    // unchanged -- the pool is a cache -- but it is no longer complete. The
    // resident LUT belongs to the complete layout and is dropped with it.
    if (target < total_keys_ && resident_) {
      resident_ = false;
      if (lut_handle_) device::release(lut_handle_, 0);
      lut_handle_ = 0;
    }
    owner_.resize(size_t(target));
    stamp_.resize(size_t(target));
    pinned_.resize(size_t(target));
    const uint64_t pin_cap =
        target > max_experts_ ? target - max_experts_ : 0;
    pin_slots_ = std::min<uint64_t>(uint64_t(double(target) * pin_frac_),
                                    pin_cap);
    for (uint64_t s = pin_slots_; s < target; ++s) pinned_[size_t(s)] = 0;
    enforce_protected_cap();
  };
  // Fast path: the smaller arrays fit beside the old ones; copy the surviving
  // prefix device-to-device and let the old arrays go afterwards. Ask the
  // device first: a doomed cudaMalloc attempt logs an OOM and the slow path
  // stages through host memory anyway, so skip the transient request when the
  // live arrays plus all three fresh ones cannot coexist.
  uint64_t fresh[3] = {0, 0, 0};
  bool all = true;
  uint64_t avail = 0;
  if (!device::available_bytes(&avail) ||
      avail < new_bytes[0] + new_bytes[1] + new_bytes[2]) {
    all = false;
  }
  for (uint32_t r = 0; all && r < 3; ++r) {
    fresh[r] = device::acquire(new_bytes[r]);
    if (!fresh[r]) {
      all = false;
      break;
    }
  }
  if (all) {
    bool copied = true;
    for (uint32_t r = 0; r < 3; ++r)
      if (!device::device_copy_wait(handles_[r], fresh[r], new_bytes[r]))
        copied = false;
    if (copied) {
      for (uint32_t r = 0; r < 3; ++r) {
        device::release(handles_[r], 0);
        handles_[r] = fresh[r];
        fresh[r] = 0;
      }
      commit();
      return {};
    }
  }
  for (uint32_t r = 0; r < 3; ++r)
    if (fresh[r]) {
      device::release(fresh[r], 0);
      fresh[r] = 0;
    }
  // Slow path: the card cannot hold both, so the surviving prefix travels
  // through host memory. Its bytes are what the smaller arrays need.
  std::vector<std::byte> stage[3];
  for (uint32_t r = 0; r < 3; ++r) {
    stage[r].resize(size_t(new_bytes[r]));
    if (!device::download(handles_[r], stage[r].data(), new_bytes[r]))
      return std::unexpected(
          "expert pool: cannot stage a slot array for trimming");
  }
  for (uint32_t r = 0; r < 3; ++r) {
    device::release(handles_[r], 0);
    handles_[r] = 0;
  }
  bool ok = true;
  for (uint32_t r = 0; r < 3; ++r) {
    fresh[r] = device::acquire(new_bytes[r]);
    if (!fresh[r]) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    // Restore: the old extents come back (the exact-size blocks are parked,
    // so acquire returns them) and the staged prefix returns to them.
    for (uint32_t r = 0; r < 3; ++r)
      if (fresh[r]) {
        device::release(fresh[r], 0);
        fresh[r] = 0;
      }
    bool intact = true;
    for (uint32_t r = 0; r < 3; ++r) {
      handles_[r] = device::acquire(old_bytes[r]);
      if (!handles_[r]) intact = false;
    }
    if (intact)
      for (uint32_t r = 0; r < 3; ++r)
        if (!device::upload(stage[r].data(), handles_[r], new_bytes[r]))
          intact = false;
    if (!intact)
      return std::unexpected(
          "expert pool: cannot restore the slot arrays after a failed trim");
    return std::unexpected(
        "expert pool: cannot allocate the smaller slot arrays");
  }
  bool restored = true;
  for (uint32_t r = 0; r < 3; ++r) {
    if (!device::upload(stage[r].data(), fresh[r], new_bytes[r]))
      restored = false;
    handles_[r] = fresh[r];
    fresh[r] = 0;
  }
  commit();
  if (!restored) {
    // The pool keeps every slot but loses what was resident; the next select
    // treats each key as a miss. Residency is a cache, never a result.
    std::fill(owner_.begin(), owner_.end(), -1);
    std::fill(stamp_.begin(), stamp_.end(), 0);
    std::fill(slot_of_.begin(), slot_of_.end(), -1);
    std::fill(pinned_.begin(), pinned_.end(), 0);
    forget_protection();
    return std::unexpected(
        "expert pool: cannot restore the surviving slots after trimming");
  }
  return {};
}

void ExpertPool::clear() {
  std::lock_guard<std::mutex> lk(mutex_);
  if (resident_ && lut_handle_) {
    device::release(lut_handle_, 0);
    lut_handle_ = 0;
    resident_ = false;
  }
  std::fill(owner_.begin(), owner_.end(), -1);
  std::fill(stamp_.begin(), stamp_.end(), 0);
  std::fill(slot_of_.begin(), slot_of_.end(), -1);
  std::fill(uses_.begin(), uses_.end(), 0);
  std::fill(prefetched_.begin(), prefetched_.end(), 0);
  std::fill(pinned_.begin(), pinned_.end(), 0);
  std::fill(entry_events_.begin(), entry_events_.end(), 0);
  forget_protection();
  prefetch_ready_ = false;
  stats_ = Stats{};
}

void add_expert_timing(const ExpertTiming& t) {
  TimingRegistry& tr = timing_registry();
  std::lock_guard<std::mutex> lk(tr.mutex);
  tr.timing.select_s += t.select_s;
  tr.timing.experts_s += t.experts_s;
  tr.timing.route_s += t.route_s;
  tr.timing.fetch_nodes += t.fetch_nodes;
  tr.timing.fetch_expected_s += t.fetch_expected_s;
}

std::expected<ExpertPool*, std::string> expert_pool_for(
    const model::Gemma4Weights& weights) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (r.pool && r.key != &weights) {
    if (stats_enabled()) snapshot_pool(r);
    r.pool.reset();
    r.key = nullptr;
    r.owner = 0;
  }
  if (!r.pool) {
    auto created = ExpertPool::create(weights);
    if (!created) return std::unexpected(created.error());
    r.pool = std::move(*created);
    r.key = &weights;
    r.owner = device::current_owner();
    if (stats_enabled()) std::atexit(print_stats_at_exit);
  }
  return r.pool.get();
}

ExpertPool* expert_pool_if_exists(const model::Gemma4Weights& weights) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  return r.pool && r.key == &weights ? r.pool.get() : nullptr;
}

void clear_expert_pool() {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (stats_enabled()) snapshot_pool(r);
  r.pool.reset();
  r.key = nullptr;
  r.owner = 0;
}

void clear_expert_pool_for_owner(uint64_t owner) {
  if (owner == 0) return;
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (r.owner != owner) return;
  if (stats_enabled()) snapshot_pool(r);
  r.pool.reset();
  r.key = nullptr;
  r.owner = 0;
}

void rebalance_expert_pool(const model::Gemma4Weights& weights,
                           uint64_t kv_reserve_bytes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (!r.pool || r.key != &weights) return;
  auto ok = r.pool->rebalance(kv_reserve_bytes);
  if (!ok && stats_enabled())
    std::fprintf(stderr, "expert pool: rebalance failed: %s\n",
                 ok.error().c_str());
}

void expert_pool_make_room(const model::Gemma4Weights& weights,
                           uint64_t bytes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (!r.pool || r.key != &weights) return;
  auto ok = r.pool->make_room(bytes);
  if (!ok && stats_enabled())
    std::fprintf(stderr, "expert pool: make_room failed: %s\n",
                 ok.error().c_str());
}

PoolRouting routing_for(const model::Gemma4Weights& weights) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lk(r.mutex);
  if (!r.pool || r.key != &weights) return {};
  PoolRouting out;
  out.valid = true;
  out.routing = r.pool->routing();
  out.expert_bytes = r.pool->slot_bytes(ExpertPool::kGate) +
                     r.pool->slot_bytes(ExpertPool::kUp) +
                     r.pool->slot_bytes(ExpertPool::kDown);
  return out;
}

} // namespace sonicboom::planner
