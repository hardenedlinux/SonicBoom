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

#include "device_pool.h"

#ifdef SONICBOOM_USE_CUDA
#include <cuda_runtime.h>
#include "../nn/cuda_stream.h"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string_view>
#include <new>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace sonicboom::planner::device {

namespace {

constexpr uint64_t kAlignment = 256;

uint64_t align_up(uint64_t n) {
  const uint64_t rem = n % kAlignment;
  return rem == 0 ? n : n + (kAlignment - rem);
}

// The host page size, for the page advice and the pinning spans. Used by both
// the device and the host-only builds (file-mapped expert pages are advised
// whether or not this process has a GPU).
uintptr_t page_size() {
  static const uintptr_t page = [] {
    const long v = ::sysconf(_SC_PAGESIZE);
    return v > 0 ? uintptr_t(v) : uintptr_t(4096);
  }();
  return page;
}

#ifdef SONICBOOM_USE_CUDA

std::mutex g_mutex;
bool g_checked = false;
bool g_available = false;
// Free buffers keyed by aligned size.
std::unordered_map<uint64_t, std::vector<uint64_t>> g_free;

// The purpose label an allocation carries when no PurposeScope is active. A
// static literal, so the ledger can key purposes by pointer.
constexpr const char* kUntagged = "untagged";
thread_local const char* t_purpose = kUntagged;

// One record per block the pool owns, live or parked in the free list. `size`
// is the aligned acquire-time size, so release() accounts a block exactly even
// when the caller passes a size that does not match the acquire (the executor
// has one release path that passes 0). `owner` and `purpose` are the owner and
// purpose active at acquire; reusing a free block retags it. `live`
// distinguishes held from retained and makes a second release of the same
// handle a no-op.
struct Block {
  uint64_t size = 0;
  uint64_t owner = 0;
  bool live = false;
  const char* purpose = kUntagged;
};
std::unordered_map<uint64_t, Block> g_blocks;
Stats g_stats;
// Live device bytes of cached model weights (external purpose "weights"),
// tracked whether or not the ledger is on: the session plan reserves only the
// weights that have not been uploaded yet.
uint64_t g_external_weights_live = 0;

// Pointer-ordered keys: purposes are static literals, so pointer identity is
// the purpose's identity.
struct PtrLess {
  bool operator()(const char* a, const char* b) const {
    return std::less<const char*>()(a, b);
  }
};

// SONICBOOM_MEM_LEDGER: every driver allocation the pool makes, by size class,
// so a report can say where the device footprint is (and what the pool holds
// when the process ends). The pool's own free-list accounting is g_stats; this
// ledger counts cudaMalloc/cudaFree, i.e. what the driver sees, and follows the
// pool's live blocks per purpose. Off unless the environment variable is set,
// so a normal run pays one branch per driver call.
struct MemLedger {
  bool on = false;
  bool armed = false;
  uint64_t allocs = 0;
  uint64_t frees = 0;
  uint64_t resident = 0;
  uint64_t peak = 0;
  struct Class {
    uint64_t allocs = 0;
    uint64_t frees = 0;
    uint64_t live = 0;
    uint64_t peak_live = 0;
    uint64_t bytes = 0;
  };
  std::map<uint64_t, Class> classes;
  // Pool bytes currently held (not retained) per purpose, and their peak.
  struct Purpose {
    uint64_t live = 0;
    uint64_t peak = 0;
    uint64_t blocks = 0;
  };
  std::map<const char*, Purpose, PtrLess> purposes;
  // Device memory the pool does not own, reported by its module (cached
  // weights, the cuBLAS workspace). Separate from `purposes` so the pool's
  // live total and the table's sum still agree.
  std::map<const char*, Purpose, PtrLess> external;
};
MemLedger g_ledger;

bool ledger_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_MEM_LEDGER");
    return e != nullptr && *e != '\0' && std::string_view(e) != "0";
  }();
  return v;
}

// The process's VmLck line (pinned host bytes), for the ledger's summary.
void ledger_vmlck(char* out, size_t n) {
  out[0] = '\0';
  std::FILE* f = std::fopen("/proc/self/status", "re");
  if (!f) return;
  char line[256];
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, "VmLck:", 6) != 0) continue;
    // Copy bounded, then trim the newline the kernel wrote.
    size_t len = std::strlen(line + 6);
    if (len >= n) len = n - 1;
    std::memcpy(out, line + 6, len);
    out[len] = '\0';
    while (len > 0 && (out[len - 1] == '\n' || out[len - 1] == ' ')) --len;
    out[len] = '\0';
    break;
  }
  std::fclose(f);
}

// Implemented after HostRange, which they read.
size_t ledger_host_range_count();
uint64_t ledger_host_pinned_bytes();

// Purpose accounting follows the pool's live blocks, not the driver: a block
// reused by a new purpose retags, so the report says where held bytes are now.
void ledger_note_live_locked(const char* purpose, uint64_t size, bool add) {
  if (!g_ledger.on) return;
  MemLedger::Purpose& p = g_ledger.purposes[purpose];
  if (add) {
    p.live += size;
    ++p.blocks;
    if (p.live > p.peak) p.peak = p.live;
  } else {
    p.live -= std::min(p.live, size);
    if (p.blocks > 0) --p.blocks;
  }
}

void ledger_dump_locked(const char* phase) {
  std::fprintf(stderr,
               "[mem-ledger] phase=%s driver_allocs=%llu driver_frees=%llu "
               "resident_bytes=%llu peak_resident_bytes=%llu\n",
               phase ? phase : "?", (unsigned long long)g_ledger.allocs,
               (unsigned long long)g_ledger.frees,
               (unsigned long long)g_ledger.resident,
               (unsigned long long)g_ledger.peak);
  std::fprintf(stderr, "[mem-ledger] purpose live_bytes peak_bytes blocks\n");
  for (const auto& [purpose, p] : g_ledger.purposes) {
    if (p.blocks == 0 && p.peak == 0) continue;
    std::fprintf(stderr, "[mem-ledger]   %-24s %12llu %12llu %6llu\n", purpose,
                 (unsigned long long)p.live, (unsigned long long)p.peak,
                 (unsigned long long)p.blocks);
  }
  std::fprintf(stderr, "[mem-ledger] external live_bytes peak_bytes blocks\n");
  for (const auto& [purpose, p] : g_ledger.external) {
    if (p.blocks == 0 && p.peak == 0) continue;
    std::fprintf(stderr, "[mem-ledger]   %-24s %12llu %12llu %6llu\n", purpose,
                 (unsigned long long)p.live, (unsigned long long)p.peak,
                 (unsigned long long)p.blocks);
  }
  std::fprintf(stderr, "[mem-ledger] size_bytes allocs frees live peak_live\n");
  for (const auto& [size, c] : g_ledger.classes) {
    if (c.allocs == 0) continue;
    std::fprintf(stderr, "[mem-ledger] %10llu %8llu %8llu %6llu %8llu\n",
                 (unsigned long long)size, (unsigned long long)c.allocs,
                 (unsigned long long)c.frees, (unsigned long long)c.live,
                 (unsigned long long)c.peak_live);
  }
  std::fprintf(stderr,
               "[mem-ledger] pool live_blocks=%llu live_bytes=%llu "
               "retained_blocks=%llu retained_bytes=%llu\n",
               (unsigned long long)g_stats.live_blocks,
               (unsigned long long)g_stats.live_bytes,
               (unsigned long long)g_stats.retained_blocks,
               (unsigned long long)g_stats.retained_bytes);
  char vmlck[128];
  ledger_vmlck(vmlck, sizeof vmlck);
  std::fprintf(stderr,
               "[mem-ledger] pinned_ranges=%zu pinned_bytes=%llu VmLck=%s\n",
               ledger_host_range_count(),
               (unsigned long long)ledger_host_pinned_bytes(),
               vmlck[0] ? vmlck : "?");
  // What the driver holds beyond the pool: weights and workspaces allocated by
  // the vendored c10 allocator, cuBLAS, and captured graphs.
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    const uint64_t used = uint64_t(total_b) - uint64_t(free_b);
    const uint64_t pool_live = g_stats.live_bytes;
    std::fprintf(stderr,
                 "[mem-ledger] driver used_bytes=%llu free_bytes=%llu "
                 "total_bytes=%llu extra_bytes=%llu\n",
                 (unsigned long long)used, (unsigned long long)free_b,
                 (unsigned long long)total_b,
                 (unsigned long long)(used > pool_live ? used - pool_live : 0));
  }
}

void ledger_dump_exit() {
  std::lock_guard<std::mutex> lk(g_mutex);
  ledger_dump_locked("exit");
}

// Called with g_mutex held by the driver-allocation paths.
void ledger_note_alloc(uint64_t size) {
  if (!g_ledger.on) return;
  ++g_ledger.allocs;
  g_ledger.resident += size;
  g_ledger.peak = std::max(g_ledger.peak, g_ledger.resident);
  MemLedger::Class& c = g_ledger.classes[size];
  ++c.allocs;
  c.bytes += size;
  ++c.live;
  if (c.live > c.peak_live) c.peak_live = c.live;
}

void ledger_note_free(uint64_t size) {
  if (!g_ledger.on) return;
  ++g_ledger.frees;
  g_ledger.resident -= std::min(g_ledger.resident, size);
  const auto it = g_ledger.classes.find(size);
  if (it == g_ledger.classes.end()) return;
  ++it->second.frees;
  if (it->second.live > 0) --it->second.live;
}

// Host byte ranges pinned in place for direct H2D copies (host_register_pages).
//
// One entry per driver registration. [begin, end) is page-aligned and lies
// inside the owning extent of the call that pinned it; `refs` counts the calls
// (registration requests) whose span intersects this one, so overlapping or
// nested requests share a registration and unregistering one caller leaves the
// rest pinned. Entries never overlap and are never merged: a merge would make
// the driver's own unregister range unrecoverable.
struct HostRange {
  uintptr_t end;
  uint64_t refs;
};
std::map<uintptr_t, HostRange> g_host_ranges;  // keyed by begin, disjoint
std::mutex g_host_mutex;

// The pages a registration of [p, p + bytes) may claim: the data's outward
// page rounding, clipped to the pages wholly inside the owning extent. False
// when the range has no provably owned page (empty, or every page it touches
// is an edge page of the extent).
bool owned_page_span(const void* p, uint64_t bytes, const void* extent,
                     uint64_t extent_bytes, uintptr_t& begin,
                     uintptr_t& end) {
  if (!p || bytes == 0) return false;
  const uintptr_t pg = page_size();
  const uintptr_t raw_begin = reinterpret_cast<uintptr_t>(p);
  const uintptr_t raw_end = raw_begin + bytes;
  begin = raw_begin & ~(pg - 1);
  end = (raw_end + pg - 1) & ~(pg - 1);
  if (extent && extent_bytes > 0) {
    const uintptr_t eb =
        (reinterpret_cast<uintptr_t>(extent) + pg - 1) & ~(pg - 1);
    const uintptr_t ee =
        (reinterpret_cast<uintptr_t>(extent) + extent_bytes) & ~(pg - 1);
    begin = std::max(begin, eb);
    end = std::min(end, ee);
  }
  return begin < end;
}

// g_host_mutex held. True when every page in [begin, end) is covered by the
// registry (adjacent registrations count as one covered run).
bool host_covered_locked(uintptr_t begin, uintptr_t end) {
  if (begin >= end) return false;
  uintptr_t cur = begin;
  auto it = g_host_ranges.upper_bound(begin);
  if (it != g_host_ranges.begin()) {
    auto prev = std::prev(it);
    if (prev->second.end > begin) it = prev;
  }
  for (; it != g_host_ranges.end() && cur < end; ++it) {
    if (it->second.end <= cur) continue;
    if (it->first > cur) return false;  // a gap before the next registration
    cur = it->second.end;
  }
  return cur >= end;
}

// Ledger counters (called from the atexit dump, under g_mutex).
size_t ledger_host_range_count() {
  std::lock_guard<std::mutex> lk(g_host_mutex);
  return g_host_ranges.size();
}
uint64_t ledger_host_pinned_bytes() {
  std::lock_guard<std::mutex> lk(g_host_mutex);
  uint64_t n = 0;
  for (const auto& [begin, r] : g_host_ranges) n += r.end - begin;
  return n;
}

// True when [p, p + bytes) intersects a registered range without lying wholly
// inside the covered run. upload() stages such a copy through ordinary memory:
// the driver refuses a pageable H2D copy whose source only partly overlaps
// pinned pages (cudaErrorInvalidValue). Called with no lock held.
bool host_partially_registered(const void* p, uint64_t bytes) noexcept {
  if (!p || bytes == 0) return false;
  const uintptr_t pg = page_size();
  const uintptr_t b = reinterpret_cast<uintptr_t>(p);
  const uintptr_t e = b + bytes;
  const uintptr_t begin = b & ~(pg - 1);
  const uintptr_t end = (e + pg - 1) & ~(pg - 1);
  try {
    std::lock_guard<std::mutex> lk(g_host_mutex);
    bool intersects = false;
    auto it = g_host_ranges.upper_bound(begin);
    if (it != g_host_ranges.begin()) {
      auto prev = std::prev(it);
      if (prev->second.end > begin) it = prev;
    }
    for (; it != g_host_ranges.end() && it->first < end; ++it)
      if (it->second.end > begin) intersects = true;
    return intersects && !host_covered_locked(begin, end);
  } catch (...) {
    return false;
  }
}

thread_local uint64_t t_owner = 0;
std::atomic<uint64_t> g_next_owner{1};
std::atomic<uint32_t> g_live_owners{0};

// Return the doomed blocks to the driver, first unhooking each from its free
// list. The caller holds g_mutex. Accounting follows the block's state: a live
// block leaves the live figures, a retained one the retained figures.
void free_blocks_locked(const std::unordered_set<uint64_t>& doomed) {
  if (doomed.empty()) return;
  for (auto& kv : g_free) {
    auto& v = kv.second;
    v.erase(std::remove_if(v.begin(), v.end(),
                           [&](uint64_t h) { return doomed.count(h) != 0; }),
            v.end());
  }
  for (uint64_t h : doomed) {
    auto it = g_blocks.find(h);
    if (it == g_blocks.end()) continue;
    const Block b = it->second;
    if (b.live) {
      ledger_note_live_locked(b.purpose, b.size, false);
      g_stats.live_blocks--;
      g_stats.live_bytes -= b.size;
    } else {
      g_stats.retained_blocks--;
      g_stats.retained_bytes -= b.size;
    }
    cudaFree(reinterpret_cast<void*>(h));
    ledger_note_free(b.size);
    g_blocks.erase(it);
  }
}

#endif

} // namespace

bool available() noexcept {
#ifdef SONICBOOM_USE_CUDA
  std::lock_guard<std::mutex> lk(g_mutex);
  if (!g_checked) {
    int n = 0;
    g_available = (cudaGetDeviceCount(&n) == cudaSuccess && n > 0);
    g_checked = true;
    if (g_available && ledger_enabled() && !g_ledger.armed) {
      g_ledger.on = true;
      g_ledger.armed = true;
      std::atexit(ledger_dump_exit);
    }
  }
  return g_available;
#else
  return false;
#endif
}

uint64_t acquire(uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (bytes == 0 || !available()) return 0;
  const uint64_t size = align_up(bytes);
  std::lock_guard<std::mutex> lk(g_mutex);
  auto it = g_free.find(size);
  if (it != g_free.end() && !it->second.empty()) {
    const uint64_t h = it->second.back();
    it->second.pop_back();
    g_stats.retained_blocks--;
    g_stats.retained_bytes -= size;
    g_stats.live_blocks++;
    g_stats.live_bytes += size;
    Block &b = g_blocks[h];
    b.size = size;
    b.owner = t_owner;  // reuse retags the block to the acquiring owner
    b.purpose = t_purpose;
    b.live = true;
    ledger_note_live_locked(t_purpose, size, true);
    return h;
  }
  void* p = nullptr;
  if (cudaMalloc(&p, size) != cudaSuccess) {
    // The parked blocks are dead weight to the driver until the next request
    // of their exact size. A request that does not fit is the moment to hand
    // them back and retry once: a session's later turns ask for new extent
    // classes while the earlier turns' buffers sit parked, and on a device
    // holding a full expert pool that growth is what exhausts it. Buffers the
    // runtime still holds are untouched, and a capture must not see cudaFree.
    if (!sonicboom::cuda::boom_capturing()) {
      std::unordered_set<uint64_t> parked;
      for (const auto& kv : g_blocks)
        if (!kv.second.live) parked.insert(kv.first);
      if (!parked.empty()) {
        free_blocks_locked(parked);
        if (cudaMalloc(&p, size) == cudaSuccess) {
          // The failed first attempt is still the runtime's last error;
          // success does not clear it, and an unrelated later launch check
          // would report it. Consume it here.
          (void)cudaGetLastError();
          const uint64_t h = reinterpret_cast<uint64_t>(p);
          g_blocks[h] = Block{size, t_owner, true, t_purpose};
          g_stats.live_blocks++;
          g_stats.live_bytes += size;
          ledger_note_alloc(size);
          ledger_note_live_locked(t_purpose, size, true);
          return h;
        }
      }
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "[device-pool] acquire %llu bytes failed: %s "
                         "(free %llu of %llu)\n",
                 (unsigned long long)size, cudaGetErrorString(cudaGetLastError()),
                 (unsigned long long)free_b, (unsigned long long)total_b);
    return 0;
  }
  const uint64_t h = reinterpret_cast<uint64_t>(p);
  g_blocks[h] = Block{size, t_owner, true, t_purpose};
  g_stats.live_blocks++;
  g_stats.live_bytes += size;
  ledger_note_alloc(size);
  ledger_note_live_locked(t_purpose, size, true);
  return h;
#else
  (void)bytes;
  return 0;
#endif
}

uint64_t acquire_fresh(uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (bytes == 0 || !available()) return 0;
  const uint64_t size = align_up(bytes);
  std::lock_guard<std::mutex> lk(g_mutex);
  void* p = nullptr;
  if (cudaMalloc(&p, size) != cudaSuccess) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "[device-pool] acquire_fresh %llu bytes failed: %s "
                         "(free %llu of %llu)\n",
                 (unsigned long long)size, cudaGetErrorString(cudaGetLastError()),
                 (unsigned long long)free_b, (unsigned long long)total_b);
    return 0;
  }
  const uint64_t h = reinterpret_cast<uint64_t>(p);
  g_blocks[h] = Block{size, t_owner, true, t_purpose};
  g_stats.live_blocks++;
  g_stats.live_bytes += size;
  ledger_note_alloc(size);
  ledger_note_live_locked(t_purpose, size, true);
  return h;
#else
  (void)bytes;
  return 0;
#endif
}

void release(uint64_t handle, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (handle == 0) return;
  std::lock_guard<std::mutex> lk(g_mutex);
  // The acquire-time size is authoritative: one executor path releases with 0.
  auto it = g_blocks.find(handle);
  if (it == g_blocks.end() || !it->second.live)
    return;  // unknown or already released
  const uint64_t size = it->second.size;
  (void)bytes;
  it->second.live = false;
  ledger_note_live_locked(it->second.purpose, size, false);
  g_free[size].push_back(handle);
  g_stats.live_blocks--;
  g_stats.live_bytes -= size;
  g_stats.retained_blocks++;
  g_stats.retained_bytes += size;
#else
  (void)handle;
  (void)bytes;
#endif
}

bool upload(const void* host, uint64_t handle, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (!host || handle == 0 || bytes == 0) return false;
  if (host_partially_registered(host, bytes)) {
    // A pageable copy whose source straddles the edge of a registered range
    // fails with cudaErrorInvalidValue (measured: the first bytes of the tensor
    // after an expert share the expert range's last pinned page). Reader tensors
    // are 32-byte aligned, so the tensors either side of a registered range
    // share a page with it by construction. Stage the bytes in ordinary memory
    // instead: this is a load-time weight upload, never a per-step copy.
    std::vector<std::byte> tmp(static_cast<size_t>(bytes));
    std::memcpy(tmp.data(), host, static_cast<size_t>(bytes));
    if (cudaMemcpy(reinterpret_cast<void*>(handle), tmp.data(), bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      (void)cudaGetLastError();  // reported by the return value
      return false;
    }
    return true;
  }
  if (cudaMemcpy(reinterpret_cast<void*>(handle), host, bytes,
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  (void)host; (void)handle; (void)bytes;
  return false;
#endif
}

bool download(uint64_t handle, void* host, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (!host || handle == 0 || bytes == 0) return false;
  // A synchronous cudaMemcpy cannot be recorded into a CUDA graph. Under
  // capture (see cuda::CaptureScope) skip the copy: the caller recovers the
  // result from a persistent device slot after replay, so the graph records
  // only the capturable device work.
  if (sonicboom::cuda::boom_capturing()) return true;
  return cudaMemcpy(host, reinterpret_cast<const void*>(handle), bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
#else
  (void)handle; (void)host; (void)bytes;
  return false;
#endif
}

bool device_copy(uint64_t src, uint64_t dst, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (src == 0 || dst == 0 || bytes == 0) return false;
  return cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                         reinterpret_cast<const void*>(src), bytes,
                         cudaMemcpyDeviceToDevice,
                         sonicboom::cuda::boom_current_stream()) == cudaSuccess;
#else
  (void)src; (void)dst; (void)bytes;
  return false;
#endif
}

bool device_copy_wait(uint64_t src, uint64_t dst, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (sonicboom::cuda::boom_capturing()) return false;
  if (!device_copy(src, dst, bytes)) return false;
  return cudaStreamSynchronize(sonicboom::cuda::boom_current_stream()) ==
         cudaSuccess;
#else
  (void)src;
  (void)dst;
  (void)bytes;
  return false;
#endif
}

bool host_register_pages(const void* p, uint64_t bytes, const void* extent,
                         uint64_t extent_bytes) {
#ifdef SONICBOOM_USE_CUDA
  uintptr_t b = 0, e = 0;
  // Only pages the owning extent covers end to end are candidates; the data's
  // edge pages fall to the staging path when they start or end mid-page.
  if (!owned_page_span(p, bytes, extent, extent_bytes, b, e)) return false;
  std::lock_guard<std::mutex> lk(g_host_mutex);
  std::vector<std::pair<uintptr_t, uintptr_t>> gaps{{b, e}};
  bool covered = false;
  auto it = g_host_ranges.upper_bound(b);
  if (it != g_host_ranges.begin()) {
    auto prev = std::prev(it);
    if (prev->second.end > b) it = prev;
  }
  // Existing registrations are shared, not duplicated: reference each one this
  // call intersects, and pin only the subranges no registration covers yet.
  for (; it != g_host_ranges.end() && it->first < e; ++it) {
    if (it->second.end <= b) continue;
    ++it->second.refs;
    covered = true;
    std::vector<std::pair<uintptr_t, uintptr_t>> next;
    next.reserve(gaps.size() + 1);
    for (const auto& g : gaps) {
      if (it->second.end <= g.first || it->first >= g.second) {
        next.push_back(g);
        continue;
      }
      if (g.first < it->first) next.emplace_back(g.first, it->first);
      if (it->second.end < g.second)
        next.emplace_back(it->second.end, g.second);
    }
    gaps.swap(next);
  }
  for (const auto& g : gaps) {
    if (cudaHostRegister(reinterpret_cast<void*>(g.first), g.second - g.first,
                         cudaHostRegisterDefault) != cudaSuccess) {
      // The refusal (e.g. a read-only mapping the driver will not pin) leaves
      // that run pageable. Clear the sticky error so an unrelated later
      // cudaGetLastError() does not report this refusal.
      (void)cudaGetLastError();
      continue;
    }
    g_host_ranges[g.first] = HostRange{g.second, 1};
    covered = true;
  }
  return covered;
#else
  (void)p; (void)bytes; (void)extent; (void)extent_bytes;
  return false;
#endif
}

bool host_is_registered(const void* p, uint64_t bytes) noexcept {
#ifdef SONICBOOM_USE_CUDA
  if (!p || bytes == 0) return false;
  try {
    const uintptr_t pg = page_size();
    const uintptr_t begin = reinterpret_cast<uintptr_t>(p) & ~(pg - 1);
    const uintptr_t end =
        (reinterpret_cast<uintptr_t>(p) + bytes + pg - 1) & ~(pg - 1);
    std::lock_guard<std::mutex> lk(g_host_mutex);
    return host_covered_locked(begin, end);
  } catch (...) {  // a noexcept query: never let the lock surface an error
    return false;
  }
#else
  (void)p; (void)bytes;
  return false;
#endif
}

void host_unregister_pages(const void* p, uint64_t bytes, const void* extent,
                           uint64_t extent_bytes) {
#ifdef SONICBOOM_USE_CUDA
  uintptr_t b = 0, e = 0;
  if (!owned_page_span(p, bytes, extent, extent_bytes, b, e)) return;
  std::lock_guard<std::mutex> lk(g_host_mutex);
  std::vector<uintptr_t> drop;
  auto it = g_host_ranges.upper_bound(b);
  if (it != g_host_ranges.begin()) {
    auto prev = std::prev(it);
    if (prev->second.end > b) it = prev;
  }
  for (; it != g_host_ranges.end() && it->first < e; ++it) {
    if (it->second.end <= b) continue;
    if (it->second.refs > 1)
      --it->second.refs;
    else
      drop.push_back(it->first);
  }
  // Unpin outside the walk: erase invalidates the iterator.
  for (uintptr_t begin : drop) {
    auto gone = g_host_ranges.find(begin);
    if (gone == g_host_ranges.end()) continue;
    g_host_ranges.erase(gone);
    if (cudaHostUnregister(reinterpret_cast<void*>(begin)) != cudaSuccess) {
      // Teardown: a refusal is not an error a later query should see.
      (void)cudaGetLastError();
    }
  }
#else
  (void)p; (void)bytes; (void)extent; (void)extent_bytes;
#endif
}

// The entirely-covered pages of [p, p + bytes): the outward edge pages are
// excluded because they may belong to a neighbouring allocation.
bool interior_page_span(const void* p, uint64_t bytes, uintptr_t& begin,
                        uintptr_t& end) {
  if (!p || bytes == 0) return false;
  const uintptr_t pg = page_size();
  const uintptr_t b = reinterpret_cast<uintptr_t>(p);
  begin = (b + pg - 1) & ~(pg - 1);
  end = (b + bytes) & ~(pg - 1);
  return end > begin;
}

bool preload_mapped_pages(const void* p, uint64_t bytes) noexcept {
#if defined(__linux__)
  uintptr_t b = 0, e = 0;
  if (!interior_page_span(p, bytes, b, e)) return false;
  return ::madvise(std::bit_cast<void*>(b), e - b, MADV_WILLNEED) == 0;
#else
  (void)p; (void)bytes;
  return false;
#endif
}

bool release_mapped_pages(const void* p, uint64_t bytes) noexcept {
#if defined(__linux__)
  uintptr_t b = 0, e = 0;
  if (!interior_page_span(p, bytes, b, e)) return false;
  return ::madvise(std::bit_cast<void*>(b), e - b, MADV_DONTNEED) == 0;
#else
  (void)p; (void)bytes;
  return false;
#endif
}

bool memset_device(uint64_t handle, int value, uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (handle == 0 || bytes == 0) return false;
  return cudaMemsetAsync(reinterpret_cast<void*>(handle), value, bytes,
                         sonicboom::cuda::boom_current_stream()) == cudaSuccess;
#else
  (void)handle; (void)value; (void)bytes;
  return false;
#endif
}

// --- pinned staging pipeline -------------------------------------------------

#ifdef SONICBOOM_USE_CUDA

struct Staging {
  unsigned char* pinned = nullptr;
  uint64_t half = 0;      // bytes per half; the two halves are contiguous
  uint64_t used = 0;      // bytes written in the current half
  int cur = 0;
  cudaStream_t copy = nullptr;
  cudaEvent_t ev[2] = {nullptr, nullptr};  // last copy issued out of each half
  bool pending[2] = {false, false};
  cudaEvent_t wake = nullptr;   // compute stream -> copy stream
  cudaEvent_t ready = nullptr;  // copy stream -> compute stream
};

#endif

Staging* staging_create(uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (!available()) return nullptr;
  // Two halves of 256-byte multiples; a very small request is still usable.
  uint64_t half = (bytes / 2) & ~uint64_t(kAlignment - 1);
  if (half < kAlignment) half = kAlignment;
  Staging* s = new (std::nothrow) Staging;
  if (!s) return nullptr;
  s->half = half;
  if (cudaMallocHost(reinterpret_cast<void**>(&s->pinned), 2 * half) !=
      cudaSuccess) {
    delete s;
    return nullptr;
  }
  if (cudaStreamCreateWithFlags(&s->copy, cudaStreamNonBlocking) !=
      cudaSuccess) {
    cudaFreeHost(s->pinned);
    delete s;
    return nullptr;
  }
  for (int i = 0; i < 2; ++i)
    cudaEventCreateWithFlags(&s->ev[i], cudaEventDisableTiming);
  cudaEventCreateWithFlags(&s->wake, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&s->ready, cudaEventDisableTiming);
  return s;
#else
  (void)bytes;
  return nullptr;
#endif
}

void staging_destroy(Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!s) return;
  cudaStreamSynchronize(s->copy);
  for (int i = 0; i < 2; ++i)
    if (s->ev[i]) cudaEventDestroy(s->ev[i]);
  if (s->wake) cudaEventDestroy(s->wake);
  if (s->ready) cudaEventDestroy(s->ready);
  if (s->copy) cudaStreamDestroy(s->copy);
  if (s->pinned) cudaFreeHost(s->pinned);
  delete s;
#else
  (void)s;
#endif
}

bool staging_begin(Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!s) return false;
  // Everything already launched on the compute stream has to be ordered before
  // the copies: a slot handed back by the LRU may still be read by an earlier
  // node's kernel. The synchronous cudaMemcpy this replaces got that ordering
  // implicitly; here it is an event.
  if (cudaEventRecord(s->wake, sonicboom::cuda::boom_current_stream()) !=
      cudaSuccess)
    return false;
  return cudaStreamWaitEvent(s->copy, s->wake, 0) == cudaSuccess;
#else
  (void)s;
  return false;
#endif
}

bool staging_upload(Staging* s, const void* host, uint64_t handle,
                    uint64_t bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (!s || (!host && bytes != 0) || handle == 0) return false;
  if (bytes == 0) return true;
  // Test hooks: SONICBOOM_EXPERT_UPLOAD_DELAY_US spaces the issued copies by a
  // fixed amount, and SONICBOOM_EXPERT_UPLOAD_JITTER_US=<seed>:<max_us> adds a
  // seeded random sleep of up to max_us to each. Both exist so a caller whose
  // result depends on upload timing fails visibly; an output must be
  // bit-identical with either (or both) on. Off unless set.
  static const uint64_t delay_us = [] {
    const char* env = std::getenv("SONICBOOM_EXPERT_UPLOAD_DELAY_US");
    if (!env || !*env) return uint64_t{0};
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env, &end, 10);
    return (end == env || *end != '\0') ? uint64_t{0} : uint64_t(v);
  }();
  struct Jitter {
    uint64_t max_us = 0;
    uint64_t state = 0x9E3779B97F4A7C15ull;
  };
  static Jitter jitter = [] {
    Jitter j;
    const char* env = std::getenv("SONICBOOM_EXPERT_UPLOAD_JITTER_US");
    if (!env || !*env) return j;
    char* end = nullptr;
    const unsigned long long seed = std::strtoull(env, &end, 10);
    if (end == env || *end != ':') return Jitter{};
    const unsigned long long max_us = std::strtoull(end + 1, &end, 10);
    if (*end != '\0') return Jitter{};
    j.max_us = uint64_t(max_us);
    j.state = uint64_t(seed) * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    if (j.state == 0) j.state = 1;
    return j;
  }();
  const auto sleep_after_copy = [] {
    if (jitter.max_us != 0) {
      jitter.state ^= jitter.state >> 12;
      jitter.state ^= jitter.state << 25;
      jitter.state ^= jitter.state >> 27;
      const uint64_t r = jitter.state * 0x2545F4914F6CDD1Dull;
      std::this_thread::sleep_for(
          std::chrono::microseconds(r % (jitter.max_us + 1)));
    }
    if (delay_us != 0)
      std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
  };
  const unsigned char* src = static_cast<const unsigned char*>(host);
  if (host_is_registered(src, bytes)) {
    // Direct DMA out of the registered host bytes: no host memcpy, no pinned
    // half. The event still marks the end of the copy on the copy stream, so
    // commit()/fence() order it against the compute stream as usual.
    if (cudaMemcpyAsync(reinterpret_cast<void*>(handle), src, bytes,
                        cudaMemcpyHostToDevice, s->copy) != cudaSuccess ||
        cudaEventRecord(s->ev[s->cur], s->copy) != cudaSuccess) {
      (void)cudaGetLastError();  // reported by the return value
      return false;
    }
    s->pending[s->cur] = true;
    sleep_after_copy();
    return true;
  }
  uint64_t off = 0;
  while (off < bytes) {
    if (s->used == s->half) {
      s->cur ^= 1;
      s->used = 0;
      if (s->pending[s->cur]) {
        // The half is about to be overwritten by the host. With the default
        // 16 MiB this is the reuse of the other half between nodes; a small
        // staging buffer (the tests use 64 KiB) reaches it mid-node.
        if (cudaEventSynchronize(s->ev[s->cur]) != cudaSuccess) {
          (void)cudaGetLastError();  // reported by the return value
          return false;
        }
        s->pending[s->cur] = false;
      }
    }
    const uint64_t chunk = std::min<uint64_t>(bytes - off, s->half - s->used);
    unsigned char* slot =
        s->pinned + static_cast<uint64_t>(s->cur) * s->half + s->used;
    std::memcpy(slot, src + off, static_cast<size_t>(chunk));
    if (cudaMemcpyAsync(reinterpret_cast<void*>(handle + off), slot, chunk,
                        cudaMemcpyHostToDevice, s->copy) != cudaSuccess ||
        cudaEventRecord(s->ev[s->cur], s->copy) != cudaSuccess) {
      (void)cudaGetLastError();  // reported by the return value
      return false;
    }
    s->pending[s->cur] = true;
    s->used += chunk;
    off += chunk;
    sleep_after_copy();
  }
  return true;
#else
  (void)s; (void)host; (void)handle; (void)bytes;
  return false;
#endif
}

bool staging_commit(Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!s) return false;
  if (cudaEventRecord(s->ready, s->copy) != cudaSuccess) return false;
  return cudaStreamWaitEvent(sonicboom::cuda::boom_current_stream(), s->ready,
                             0) == cudaSuccess;
#else
  (void)s;
  return false;
#endif
}

bool staging_fence(Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!s) return false;
  return cudaEventRecord(s->ready, s->copy) == cudaSuccess;
#else
  (void)s;
  return false;
#endif
}

bool staging_wait(Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!s) return false;
  return cudaStreamWaitEvent(sonicboom::cuda::boom_current_stream(), s->ready,
                             0) == cudaSuccess;
#else
  (void)s;
  return false;
#endif
}

bool staging_chain(Staging* s, Staging* after) {
#ifdef SONICBOOM_USE_CUDA
  if (!s || !after) return false;
  return cudaStreamWaitEvent(s->copy, after->ready, 0) == cudaSuccess;
#else
  (void)s; (void)after;
  return false;
#endif
}

uint64_t event_create() {
#ifdef SONICBOOM_USE_CUDA
  cudaEvent_t e = nullptr;
  if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<uint64_t>(e);
#else
  return 0;
#endif
}

void event_destroy(uint64_t ev) {
#ifdef SONICBOOM_USE_CUDA
  if (!ev) return;
  if (cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev)) != cudaSuccess)
    (void)cudaGetLastError();
#else
  (void)ev;
#endif
}

uint64_t event_create_timed() {
#ifdef SONICBOOM_USE_CUDA
  cudaEvent_t e = nullptr;
  // cudaEventDefault (not DisableTiming): elapsed time needs the timestamps.
  if (cudaEventCreateWithFlags(&e, cudaEventDefault) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<uint64_t>(e);
#else
  return 0;
#endif
}

bool event_elapsed_timed(uint64_t start, uint64_t end, double* seconds) {
#ifdef SONICBOOM_USE_CUDA
  if (!start || !end) return false;
  // Query first: only a completed end mark has a final timestamp. The not-ready
  // result is not sticky, so clear it before returning.
  if (cudaEventQuery(reinterpret_cast<cudaEvent_t>(end)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  float ms = 0.0f;
  if (cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(start),
                           reinterpret_cast<cudaEvent_t>(end)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (seconds) *seconds = double(ms) * 1e-3;
  return true;
#else
  (void)start; (void)end; (void)seconds;
  return false;
#endif
}

bool event_record(uint64_t ev, Staging* s) {
#ifdef SONICBOOM_USE_CUDA
  if (!ev || !s) return false;
  if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), s->copy) !=
      cudaSuccess) {
    (void)cudaGetLastError();  // reported by the return value; not sticky
    return false;
  }
  return true;
#else
  (void)ev; (void)s;
  return false;
#endif
}

bool synchronize() {
#ifdef SONICBOOM_USE_CUDA
  return cudaStreamSynchronize(0) == cudaSuccess;
#else
  return false;
#endif
}

bool free_bytes(uint64_t* bytes) {
#ifdef SONICBOOM_USE_CUDA
  if (!bytes || !available()) return false;
  size_t free_mem = 0;
  size_t total = 0;
  if (cudaMemGetInfo(&free_mem, &total) != cudaSuccess) return false;
  *bytes = static_cast<uint64_t>(free_mem);
  return true;
#else
  (void)bytes;
  return false;
#endif
}

bool available_bytes(uint64_t* bytes) {
#ifdef SONICBOOM_USE_CUDA
  uint64_t free_mem = 0;
  if (!free_bytes(&free_mem)) return false;
  const uint64_t parked = stats().retained_bytes;
  *bytes = free_mem + parked;
  return true;
#else
  (void)bytes;
  return false;
#endif
}

Stats stats() noexcept {
#ifdef SONICBOOM_USE_CUDA
  std::lock_guard<std::mutex> lk(g_mutex);
  return g_stats;
#else
  return Stats{};
#endif
}

void clear_all() { trim(); }

void trim() {
#ifdef SONICBOOM_USE_CUDA
  std::lock_guard<std::mutex> lk(g_mutex);
  std::unordered_set<uint64_t> doomed;
  for (const auto& kv : g_blocks)
    if (!kv.second.live) doomed.insert(kv.first);
  free_blocks_locked(doomed);
#endif
}

uint64_t create_owner() {
#ifdef SONICBOOM_USE_CUDA
  g_live_owners.fetch_add(1);
  return g_next_owner.fetch_add(1);
#else
  return 0;
#endif
}

uint64_t current_owner() noexcept {
#ifdef SONICBOOM_USE_CUDA
  return t_owner;
#else
  return 0;
#endif
}

uint64_t set_current_owner(uint64_t owner) noexcept {
#ifdef SONICBOOM_USE_CUDA
  const uint64_t prev = t_owner;
  t_owner = owner;
  return prev;
#else
  (void)owner;
  return 0;
#endif
}

uint32_t live_owners() noexcept {
#ifdef SONICBOOM_USE_CUDA
  return g_live_owners.load();
#else
  return 0;
#endif
}

OwnerScope::OwnerScope(uint64_t owner) noexcept : prev_(current_owner()) {
#ifdef SONICBOOM_USE_CUDA
  t_owner = owner;
#else
  (void)owner;
#endif
}

OwnerScope::~OwnerScope() {
#ifdef SONICBOOM_USE_CUDA
  t_owner = prev_;
#endif
}

PurposeScope::PurposeScope(const char* purpose) noexcept
#ifdef SONICBOOM_USE_CUDA
    : prev_(t_purpose) {
  t_purpose = purpose ? purpose : kUntagged;
}
#else
    : prev_(nullptr) {
  (void)purpose;
}
#endif

PurposeScope::~PurposeScope() {
#ifdef SONICBOOM_USE_CUDA
  t_purpose = prev_;
#endif
}

void ledger_report(const char* phase) {
#ifdef SONICBOOM_USE_CUDA
  std::lock_guard<std::mutex> lk(g_mutex);
  if (!g_ledger.on) return;
  ledger_dump_locked(phase);
#else
  (void)phase;
#endif
}

bool ledger_on() noexcept {
#ifdef SONICBOOM_USE_CUDA
  // available() arms the ledger on the first device query; the flag is written
  // once under its lock and only read afterwards.
  (void)available();
  return g_ledger.on;
#else
  return false;
#endif
}

void note_external(const char* purpose, uint64_t bytes, bool add) {
#ifdef SONICBOOM_USE_CUDA
  if (bytes == 0) return;
  (void)available();  // arms the ledger if this is the first call
  std::lock_guard<std::mutex> lk(g_mutex);
  if (purpose && std::strcmp(purpose, "weights") == 0) {
    if (add)
      g_external_weights_live += bytes;
    else
      g_external_weights_live -= std::min(g_external_weights_live, bytes);
  }
  if (!g_ledger.on) return;
  MemLedger::Purpose& p =
      g_ledger.external[purpose ? purpose : kUntagged];
  if (add) {
    p.live += bytes;
    ++p.blocks;
    if (p.live > p.peak) p.peak = p.live;
  } else {
    p.live -= std::min(p.live, bytes);
    if (p.blocks > 0) --p.blocks;
  }
#else
  (void)purpose;
  (void)bytes;
  (void)add;
#endif
}

uint64_t live_external_weights() noexcept {
#ifdef SONICBOOM_USE_CUDA
  std::lock_guard<std::mutex> lk(g_mutex);
  return g_external_weights_live;
#else
  return 0;
#endif
}

void release_owner(uint64_t owner) {
#ifdef SONICBOOM_USE_CUDA
  if (owner == 0) return;
  // The owner's runtime is gone, so nothing should be executing against its
  // blocks; synchronize anyway so a launch that outlived its handle cannot read
  // memory the driver is about to reuse.
  cudaDeviceSynchronize();
  std::lock_guard<std::mutex> lk(g_mutex);
  std::unordered_set<uint64_t> doomed;
  for (const auto& kv : g_blocks)
    if (kv.second.owner == owner) doomed.insert(kv.first);
  free_blocks_locked(doomed);
  g_live_owners.fetch_sub(1);
#else
  (void)owner;
#endif
}

} // namespace sonicboom::planner::device
