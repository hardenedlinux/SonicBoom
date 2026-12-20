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

// SonicBoom "GGML-inspired" chunked-prefill flash attention (`boom_fattn`).
//
// This is SonicBoom's own kernel and the prefill attention implementation:
// the algorithm was informed by the prefill path of the pinned llama.cpp
// commit (per-key f16 KV materialization, tiled MMA attention with an online
// softmax, GQA query grouping, cp.async staging, fp16 VKQ accumulation), but
// no ggml source is copied and the kernel does not call any ggml/llama.cpp
// code.
//
// boom_fattn is SonicBoom's own implementation and its only name: selection
// values, configuration switches, kernel symbols and trace strings all use it.
//
// Shapes without an instantiation decline (return false); there is no
// fallback backend. f32, f16 and q8 KV caches are all ingested through the
// gather into the f16 workspace. The d128/GQA-6 class is served by the
// strict-order path in boom_fattn_strict.cu by default; SONICBOOM_FATTN_G6=mma
// routes it to the regular tensor-core kernel at its own GQA unit count.
// Qwen3.6's d256/GQA-8 class is the same 16-query tile family with the GQA-8
// unit count (32 warps at NW=4).
//
// Structure, and where it differs from the llama.cpp prefill kernel:
//
//   1. The query-resident family's gather kernel materializes the KV span a
//      call needs once, as [kv_head][key][dim] f16 for K and [kv_head][dim][key]
//      f16 for V (transposed, so the PV B-fragments are contiguous key runs).
//      Reads of the f32 batch buffer and of the f32/f16 cache are vectorized,
//      and the transpose is done through one 32x64 shared-memory tile per
//      block. The row-owning (FlashAttention-2) family does not use it: it
//      stages K/V tiles directly from the cache/batch and reads V transposed
//      with ldmatrix.trans, and it reads Q from the f32 activation with the
//      qcast rounding (round 14, Part B).
//   2. The attention kernel derives the causal + sliding-window mask in
//      registers from the device start position, so there is no mask buffer
//      and no KV_max buffer, and the launch shape never depends on `start`
//      (CUDA-Graph capturable exactly like the native kernel).
//   3. Query tiles are 32 rows with all GQA heads of the KV head in one block
//      (ggml's prefill tiles are 16 queries), so the K/V traffic per key tile
//      is amortized over 32 query rows. A block is UNITS*NW = 32 warps (1024
//      threads); each unit is 16 query rows of one GQA group, split across NW
//      dim slices for the PV phase. Phase 1 (S and online softmax) runs on the
//      slice-0 warps and hands P (f16) and the per-sub-tile rescale factors
//      (f32) to the other slices through shared memory, as the native tiled
//      kernel does. This is the kernel selected by SONICBOOM_BOOM_FATTN_QREG=0;
//      its phase 1 is the serial part of the block, which is where ggml's
//      kernel won at long context. The d512 default instead uses the
//      query-resident variant below (mode 1), which splits phase 1 over the
//      unit's dim slices. The d256 default (the Gemma sliding-window head)
//      uses that variant too (SONICBOOM_BOOM_FATTN_D256=1): 16-key tiles
//      re-read Q twice as often as 32-key tiles, and phase 1 on 8 of 32 warps
//      was the prefill bottleneck. The variant is window-agnostic; the window
//      itself comes only from the per-layer metadata and may be 0 here.
//   4. K and V staging is cp.async double-buffered per key tile; the V tile is
//      padded to a 16-byte-aligned stride (BK+8 halves) so every cp.async is a
//      16-byte transfer.
//   5. For the query-resident family Q is materialized as f16 once per call (a
//      linear cast kernel) and read from there by phase 1: the same
//      __float2half_rn rounding as before, half the bytes, no per-tile
//      conversion. Measured +7.6% at pp4096 and +12% at pp8192 on top of the
//      f16-KV kernel. The row-owning family reads Q from the f32 activation
//      and rounds in the fragment load, with the same rounding.
//   6. The PV accumulation is fp16 (half2) by default, like ggml's prefill
//      kernel, and can be switched to fp32 with SONICBOOM_BOOM_FATTN_ACC=f32. The
//      fp32 variant halves the tile or widens the dim split to stay within the
//      64-register budget of a 1024-thread block.
//   7. A block's key loop stops at its own last query row, not at the end of
//      the chunk: causal prefill therefore does n^2/2 per chunk instead of n^2,
//      and a sliding-window block scans its window instead of the whole chunk.
//      Measured +5..8% end to end; the dropped tiles are fully masked.
//
// Batch invariance: key tiles are aligned to absolute multiples of BK, never
// to the chunk boundary, so a query's tile sequence (and therefore its
// softmax rescale order and bit pattern) is the same for any chunking of the
// same absolute positions.

#include "cuda_resident.h"

#include "cuda_scratch_epoch.h"
#include "cuda_stream.h"
#include "fattn_tune.h"

#include "../planner/mlir_autotune.h"  // per-device selection cache
#include "../planner/plan_hook.h"  // BOOM_NOTE_LAUNCH (plan record; no-op when off)

#include <sonicboom/runtime_features.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "boom_fattn_device.cuh"

namespace sonicboom::nn::cuda {
namespace {

// ---------------------------------------------------------------------------
// Host side: workspace, launch.
// ---------------------------------------------------------------------------

// KV workspace, reused across layers and grown on demand. The gather kernel
// writes every element of the current span, so no zeroing is needed on growth.
// Under CUDA-Graph capture a growth would need an illegal cudaMalloc: the call
// declines (capture happens after warm-up, so the workspace is already sized
// for the shapes the graph runs).
void* g_q16 = nullptr;
size_t g_q16_bytes = 0;
void* g_kv_k = nullptr;
size_t g_kv_k_bytes = 0;
void* g_kv_v = nullptr;
size_t g_kv_v_bytes = 0;
// Non-causal full-attention staging: f16 [batch][head][row][128] copies of Q,
// K and V, grown on demand and reused across layers and calls.
void* g_full_q16 = nullptr;
size_t g_full_q16_bytes = 0;
void* g_full_k16 = nullptr;
size_t g_full_k16_bytes = 0;
void* g_full_v16 = nullptr;
size_t g_full_v16_bytes = 0;

void* grow(void*& buf, size_t& have, size_t need) {
  if (have >= need) return buf;
  if (sonicboom::cuda::boom_capturing()) return nullptr;
  if (buf) cudaFree(buf);
  buf = nullptr;
  have = 0;
  if (cudaMalloc(&buf, need) != cudaSuccess) return nullptr;
  have = need;
  return buf;
}

void debug_check(const char* stage, cudaStream_t stream) {
  static const bool on = std::getenv("SONICBOOM_ATTN_DEBUG") != nullptr;
  if (!on) return;
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[boom_fattn] %s: %s\n", stage, cudaGetErrorString(e));
  }
}

// SONICBOOM_BOOM_FATTN_QREG selects the phase-1 variant (d512, f16
// accumulator):
//   1 (default) split QK^T across the NW dim slices, Q resident in registers
//   0           the previous kernel: BR=32 / 1024-thread block, phase 1 on the
//               slice-0 warps, Q re-read from global per key tile
//               (explicit fallback; the only mode that changes the query tile
//               and block shape, so it is kept as the revert path)
//   2           split QK^T only, Q still re-read from global per key tile
//               (control: isolates the register residency from the split)
//   3           the baseline kernel at BR=16 / 512 threads, no split
//               (control: isolates the split from the smaller query tile and
//               block, which modes 1 and 2 also change)
// Modes 0-3 apply to head_dim 512 with the default f16 accumulator only; the
// d256 configuration has its own variant and switch below, and the
// f32-accumulator configuration keeps its previous kernel regardless of this
// setting.
// Read per call so the variants can be benchmarked in one process.
int qreg_mode() {
  const char* e = std::getenv("SONICBOOM_BOOM_FATTN_QREG");
  if (e == nullptr) return 1;
  if (std::string_view(e) == "0") return 0;
  if (std::string_view(e) == "1") return 1;
  if (std::string_view(e) == "2") return 2;
  if (std::string_view(e) == "3") return 3;
  return 1;
}

// SONICBOOM_BOOM_FATTN_D256 selects the d256 head-width kernel (window-agnostic;
// the windowed traversal is driven by the per-layer window argument):
//   1 (default) query-resident, QK^T split over 4 dim slices, BR16/BK16,
//               512-thread block (the d512 mode-1 schedule at this head width)
//   0           the previous kernel: BR32/BK32, phase 1 on the slice-0 warps,
//               Q re-read from global per key tile (explicit fallback)
//   2           split QK^T only, Q still re-read per key tile (control)
//   3           BR16/BK16 without the split (control: isolates the geometry)
//   4           as 1 but split over 8 dim slices (1024-thread block; control)
// The d256 f32-accumulator configuration keeps its previous kernel regardless
// of this setting.
//
// SONICBOOM_BOOM_FATTN_D64 selects the query tile of the d64/GQA-7 class (f16
// accumulator):
//   1 (default) the candidate tuner at the reference family BR16/BK16/NW4
//   2           BR32/BK16/NW2: same 896-thread block, each warp covers a
//               32-dim QK^T slice, half as many query tiles per call
//   3           BR16/BK16/NW2 (control: isolates the warp split from the tile)
//   4           BR16/BK16/NW1 with phase 1b unsplit, 224-thread block
//               (control: one warp per 16-query/head unit, no QK^T split)
//   5           BR32/BK16/NW1, phase 1b unsplit, 448-thread block
//   6           BR64/BK16/NW1, phase 1b unsplit, 896-thread block
//   7           BR32/BK32/NW1, phase 1b unsplit (32-key key tiles)
int d64_mode() {
  const char* e = std::getenv("SONICBOOM_BOOM_FATTN_D64");
  if (e == nullptr) return 1;
  if (std::string_view(e) == "2") return 2;
  if (std::string_view(e) == "3") return 3;
  if (std::string_view(e) == "4") return 4;
  if (std::string_view(e) == "5") return 5;
  if (std::string_view(e) == "6") return 6;
  if (std::string_view(e) == "7") return 7;
  return 1;
}
// SONICBOOM_FATTN_G6 selects the d128/GQA-6 prefill kernel:
//   mma    the regular boom_fattn tensor-core kernel at this class's geometry
//          (BR16/BK16/NW4, the d128/GQA-7 family with the GQA-6 unit count)
//   strict the strict-order SIMT pair in boom_fattn_strict.cu (default)
int g6_mode() {
  const char* e = std::getenv("SONICBOOM_FATTN_G6");
  if (e != nullptr && std::string_view(e) == "mma") return 1;
  return 0;
}
int d256_mode() {
  const char* e = std::getenv("SONICBOOM_BOOM_FATTN_D256");
  if (e == nullptr) return 1;
  if (std::string_view(e) == "0") return 0;
  if (std::string_view(e) == "1") return 1;
  if (std::string_view(e) == "2") return 2;
  if (std::string_view(e) == "3") return 3;
  if (std::string_view(e) == "4") return 4;
  return 1;
}

// Stage this call's inputs: materialize the KV span the attention kernel scans
// as [kv_head][key][dim] f16 (K) and [kv_head][dim][key] f16 (V), and cast Q to
// f16 once. Used by the query-resident tuned path and the fixed legacy
// variants; the row-owning family reads its sources directly instead.
//
// Relative span bound. Windowed: the span starts at most window-1 keys below
// the first query, and the span base is aligned down by up to 31 keys; the last
// key tile stages up to BK-1 keys past the final key. Global: base is 0 and the
// largest span is n_slots-1+n. Rounding to 32 keeps the gather grid and the V
// rows 16-byte aligned.
template <int HEAD_DIM, int BK>
bool stage_kv(const float* q, const float* k_batch, const float* v_batch,
              const float* k_cache, const float* v_cache,
              const uint64_t* start, uint64_t n_slots, int n, int n_heads_q,
              int n_heads_kv, uint64_t window, bool kv_f16, bool kv_q8,
              __half** q16_out, __half** k_ws_out, __half** v_ws_out,
              int* ne_pad_out) {
  const uint64_t span =
      (window > 0 ? window - 1 + (uint64_t)n + 31 + (uint64_t)BK
                  : n_slots + (uint64_t)n + (uint64_t)BK);
  const int ne_pad = (int)((span + 31) / 32 * 32);
  const size_t need =
      (size_t)ne_pad * (size_t)n_heads_kv * (size_t)HEAD_DIM * sizeof(__half);
  __half* k_ws = static_cast<__half*>(grow(g_kv_k, g_kv_k_bytes, need));
  if (!k_ws) return false;
  __half* v_ws = static_cast<__half*>(grow(g_kv_v, g_kv_v_bytes, need));
  if (!v_ws) return false;

  cudaStream_t stream = sonicboom::cuda::boom_current_stream();

  // Both kernels derive the span base from the device start position. The
  // key dimension is a fixed lane count (not ne_pad): the launch geometry is
  // recorded in the prefill plan, whose body must not depend on the KV
  // capacity (n_ctx). Each lane walks its key tiles, so one launch covers any
  // span. 32 lanes keep every class above 32 blocks (d64: 1x32x2) while the
  // longest span only adds loop iterations.
  constexpr int kGatherKeyLanes = 32;
  const dim3 gather_grid(HEAD_DIM / 64, kGatherKeyLanes,
                         (unsigned)n_heads_kv);
  BOOM_NOTE_LAUNCH_TP("boom_fattn_gather_kernel",
                    kv_q8 ? "cache=q8" : kv_f16 ? "cache=f16" : "cache=f32",
                    gather_grid.x * gather_grid.y * gather_grid.z, 256, 0,
                    stream);
  if (kv_q8) {
    boom_fattn_gather_kernel<boom_q8_cache><<<gather_grid, 256, 0, stream>>>(
        k_batch, v_batch,
        reinterpret_cast<const boom_q8_cache*>(k_cache),
        reinterpret_cast<const boom_q8_cache*>(v_cache), start, n_slots, n,
        n_heads_kv, HEAD_DIM, ne_pad, window, k_ws, v_ws);
  } else if (kv_f16) {
    boom_fattn_gather_kernel<__half><<<gather_grid, 256, 0, stream>>>(
        k_batch, v_batch, reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache), start, n_slots, n, n_heads_kv,
        HEAD_DIM, ne_pad, window, k_ws, v_ws);
  } else {
    boom_fattn_gather_kernel<float><<<gather_grid, 256, 0, stream>>>(
        k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_kv,
        HEAD_DIM, ne_pad, window, k_ws, v_ws);
  }
  debug_check("gather", stream);

  const int q_elems = n * n_heads_q * HEAD_DIM;
  __half* q16 = static_cast<__half*>(
      grow(g_q16, g_q16_bytes, (size_t)q_elems * sizeof(__half)));
  if (!q16) return false;
  const int qcast_blocks = (q_elems / 8 + 255) / 256;
  BOOM_NOTE_LAUNCH(boom_fattn_qcast_kernel, qcast_blocks, 256, 0, stream);
  boom_fattn_qcast_kernel<<<qcast_blocks, 256, 0, stream>>>(q, q_elems, q16);
  debug_check("qcast", stream);

  *q16_out = q16;
  *k_ws_out = k_ws;
  *v_ws_out = v_ws;
  *ne_pad_out = ne_pad;
  return true;
}

// The fixed-geometry launch used by the legacy/experimental variants (the
// SONICBOOM_BOOM_FATTN_QREG / _D256 modes and the f32 accumulator). The default
// configuration goes through the candidate tuner instead (run_tuned below).
template <int HEAD_DIM, int GQA, int BR, int BK, int NW, bool F16ACC,
          bool QREG = false, bool QRES = true, int SPW = 2>
bool run_chunk(const float* q, const float* k_batch, const float* v_batch,
               const float* k_cache, const float* v_cache,
               const uint64_t* start, uint64_t n_slots, int n, int n_heads_q,
               int n_heads_kv, uint64_t window, float scale, float* out,
               bool kv_f16, bool kv_q8) {
  constexpr int UNITS = (BR / 16) * GQA;
  constexpr int WARPS = UNITS * NW;
  constexpr int BKP = QREG ? BK : BK + 8;
  // The QREG kernel pads its K tile rows (see its KSTRIDE); the baseline
  // kernel's layout is unchanged.
  constexpr int KSTRIDE = QREG ? HEAD_DIM + 8 : HEAD_DIM;
  constexpr int SUBS = BK / 16;
  constexpr size_t smem =
      (size_t)(2 * BK * KSTRIDE + (QREG ? 3 : 2) * HEAD_DIM * BKP +
                UNITS * 16 * BK) *
          sizeof(__half) +
      (size_t)(UNITS * SUBS * 16 + UNITS * 16) * sizeof(float) +
      (QREG ? (size_t)UNITS * NW * SUBS * 256 * sizeof(float) : 0);
  static_assert(WARPS <= 32,
                "boom_fattn launch geometry is at most a 1024-thread block");

  using KFn = void (*)(const __half*, const __half*, const __half*,
                       const uint64_t*, uint64_t, uint64_t, int, int, int,
                       int, float, float*);
  KFn kernel;
  if constexpr (QREG)
    kernel = boom_fattn_attn_qreg_kernel<HEAD_DIM, GQA, BR, BK, NW, F16ACC,
                                         QRES, 8, 0, SPW>;
  else
    kernel = boom_fattn_attn_kernel<HEAD_DIM, GQA, BR, BK, NW, F16ACC>;
  static bool attr_ok = false;
  if (!attr_ok) {
    if (cudaFuncSetAttribute(kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem) != cudaSuccess)
      return false;
    attr_ok = true;
  }

  __half* q16 = nullptr;
  __half* k_ws = nullptr;
  __half* v_ws = nullptr;
  int ne_pad = 0;
  if (!stage_kv<HEAD_DIM, BK>(q, k_batch, v_batch, k_cache, v_cache, start,
                              n_slots, n, n_heads_q, n_heads_kv, window,
                              kv_f16, kv_q8, &q16, &k_ws, &v_ws, &ne_pad))
    return false;

  cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const dim3 grid((unsigned)((n + BR - 1) / BR), (unsigned)n_heads_kv);
  if constexpr (QREG)
    BOOM_NOTE_LAUNCH(boom_fattn_attn_qreg_kernel, grid.x * grid.y, WARPS * 32, smem,
                   stream);
  else
    BOOM_NOTE_LAUNCH(boom_fattn_attn_kernel, grid.x * grid.y, WARPS * 32, smem, stream);
  kernel<<<grid, WARPS * 32, smem, stream>>>(
      q16, k_ws, v_ws, start, n_slots, window, n, n_heads_q, n_heads_kv, ne_pad,
      scale, out);
  debug_check("attention", stream);
  return cudaGetLastError() == cudaSuccess;
}

// The tuned path: let the candidate tuner select and launch (the selection is
// a map lookup after the first call for this shape class). SPANPAD is the key
// padding the staged workspace is sized for: 16 keys for the query-resident
// kernels' tiles, 32 for the row-owning family's 32-key tile, which may read a
// whole tile past its last query row. A row-owning call whose family gate
// passes is handed the direct sources and skips the gather/qcast staging; a
// row-owning call that falls back to the query-resident family stages the
// workspace as before.
template <int HEAD_DIM, int GQA, int SPANPAD = 16>
bool run_tuned(const float* q, const float* k_batch, const float* v_batch,
               const float* k_cache, const float* v_cache,
               const uint64_t* start, uint64_t n_slots, int n, int n_heads_q,
               int n_heads_kv, uint64_t window, float scale, float* out,
               bool kv_f16, bool kv_q8) {
  fattn_tune::Call call;
  call.start = start;
  call.n_slots = n_slots;
  call.window = window;
  call.n = n;
  call.n_heads_q = n_heads_q;
  call.n_heads_kv = n_heads_kv;
  call.scale = scale;
  call.out = out;
  call.head_dim = HEAD_DIM;
  call.gqa = GQA;
  // SPANPAD 32 is the row-owning family's geometry; every other class is
  // staged for the query-resident kernels.
  call.row_owning = SPANPAD == 32;
  if constexpr (SPANPAD == 32) {
    if (fattn_tune::family_for(call) == 1) {
      // Row-owning: the kernel reads the activation and cache sources itself,
      // so no gather/qcast workspace is materialized.
      call.q_f32 = q;
      call.k_batch = k_batch;
      call.v_batch = v_batch;
      call.k_cache = k_cache;
      call.v_cache = v_cache;
      call.kv_dtype = kv_q8 ? 2 : (kv_f16 ? 1 : 0);
      call.ne_pad = 0;
    } else {
      // The family gate failed (canonical numerics, FA2 off, no AOT image):
      // the call stays on the query-resident candidates and needs the staged
      // workspace, with the row-owning span padding.
      __half* q16 = nullptr;
      __half* k_ws = nullptr;
      __half* v_ws = nullptr;
      int ne_pad = 0;
      if (!stage_kv<HEAD_DIM, SPANPAD>(q, k_batch, v_batch, k_cache, v_cache,
                                       start, n_slots, n, n_heads_q,
                                       n_heads_kv, window, kv_f16, kv_q8, &q16,
                                       &k_ws, &v_ws, &ne_pad))
        return false;
      call.q16 = q16;
      call.k_ws = k_ws;
      call.v_ws = v_ws;
      call.ne_pad = ne_pad;
    }
  } else {
    __half* q16 = nullptr;
    __half* k_ws = nullptr;
    __half* v_ws = nullptr;
    int ne_pad = 0;
    if (!stage_kv<HEAD_DIM, SPANPAD>(q, k_batch, v_batch, k_cache, v_cache,
                                     start, n_slots, n, n_heads_q, n_heads_kv,
                                     window, kv_f16, kv_q8, &q16, &k_ws, &v_ws,
                                     &ne_pad))
      return false;
    call.q16 = q16;
    call.k_ws = k_ws;
    call.v_ws = v_ws;
    call.ne_pad = ne_pad;
  }
  if (fattn_tune::run(call)) return true;
  // The tuner already emitted its report; this line is the caller-visible
  // reason the call declines (there is no fallback backend). Once per message.
  static std::string last_reason;
  const std::string reason = fattn_tune::last_error();
  if (!reason.empty() && reason != last_reason) {
    std::fprintf(stderr, "[boom_fattn] candidate launch declined: %s\n",
                 reason.c_str());
    last_reason = reason;
  }
  return false;
}

// Read per call (not cached) so the mode can be switched between launches in
// one process; getenv is negligible next to an attention launch.
bool acc_f16() {
  const char* e = std::getenv("SONICBOOM_BOOM_FATTN_ACC");
  return !(e != nullptr && std::string_view(e) == "f32");
}

// Read per call for the same reason: the row-owning schedule is the default
// for the shapes that have it (head dim 128, GQA 7, global attention) in the
// prefill phase; the verify phase and SONICBOOM_FATTN_FA2=0 keep the
// query-resident family.
bool fa2_enabled() {
  const char* e = std::getenv("SONICBOOM_FATTN_FA2");
  return e == nullptr || std::string_view(e) == "1";
}

template <int HEAD_DIM, int GQA, int BR, int BK, int NW, bool F16ACC,
          bool QREG = false, bool QRES = true>
void describe(int* br, int* bk, int* block, size_t* smem) {
  constexpr int UNITS = (BR / 16) * GQA;
  constexpr int WARPS = UNITS * NW;
  constexpr int BKP = QREG ? BK : BK + 8;
  constexpr int KSTRIDE = QREG ? HEAD_DIM + 8 : HEAD_DIM;
  constexpr int SUBS = BK / 16;
  if (br) *br = BR;
  if (bk) *bk = BK;
  if (block) *block = WARPS * 32;
  if (smem)
    *smem = (size_t)(2 * BK * KSTRIDE + (QREG ? 3 : 2) * HEAD_DIM * BKP +
                     UNITS * 16 * BK) *
                sizeof(__half) +
            (size_t)(UNITS * SUBS * 16 + UNITS * 16) * sizeof(float) +
            (QREG ? (size_t)UNITS * NW * SUBS * 256 * sizeof(float) : 0);
}

}  // namespace

bool flash_attention_boom_fattn_chunk_dev_pos(
    const float* q, const float* k_batch, const float* v_batch,
    const float* k_cache, const float* v_cache, const uint64_t* start,
    uint64_t n_slots, int n, int n_heads_q, int n_heads_kv, int head_dim,
    uint64_t sliding_window, float scale, float* out, bool kv_f16,
    bool kv_q8, AttentionPhase phase) {
  if (!q || !k_batch || !v_batch || !k_cache || !v_cache || !start || !out)
    return false;
  if (n <= 0 || n_heads_q <= 0 || n_heads_kv <= 0 || n_slots == 0) return false;
  if (n_heads_q % n_heads_kv != 0) return false;
  const int gqa = n_heads_q / n_heads_kv;
  // Strict-order class: the DeepSeek d128/GQA-6 prefill geometry, served by
  // the scalar reference kernel and the byte-identical strict-order tiled
  // kernel (boom_fattn_strict.cu). Tensor cores cannot reproduce that FP
  // association, so it stays the default separate path inside boom_fattn;
  // SONICBOOM_FATTN_G6=mma selects the tensor-core path instead.
  if (head_dim == 128 && gqa == 6 && g6_mode() == 0)
    return flash_attention_boom_fattn_strict_chunk_dev_pos(
        q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
        n_heads_kv, head_dim, sliding_window, scale, out, kv_f16, kv_q8);
  // Instantiated tensor-core classes: the two Gemma head widths at GQA 4, the
  // Qwen3.6 d256 8:1 group ratio, the Qwen 7:1 group ratio at head dims 64 and
  // 128, and the DeepSeek 6:1 group ratio at d128.
  if (!((head_dim == 512 && gqa == 4) || (head_dim == 256 && gqa == 4) ||
        (head_dim == 256 && gqa == 8) || (head_dim == 128 && gqa == 7) ||
        (head_dim == 128 && gqa == 6) || (head_dim == 64 && gqa == 7)))
    return false;
  // A 1024-thread block caps ptxas at 64 registers/thread, so the per-warp PV
  // output slice is kept at <= 16 mma tiles (32 accumulator registers). The
  // fp32 accumulator doubles that per tile, which halves the query tile for
  // d512: BR16 x 8 dim slices instead of BR32 x 4.
  if (head_dim == 512) {
    if (acc_f16()) {
      const int mode = qreg_mode();
      // Mode 1 is the default and the candidate the tuner keeps as its
      // reference; the tuner selects among the layout/schedule variants of
      // this schedule and launches it.
      if (mode == 1)
        return run_tuned<512, 4>(q, k_batch, v_batch, k_cache, v_cache, start,
                                 n_slots, n, n_heads_q, n_heads_kv,
                                 sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 2)
        return run_chunk<512, 4, 16, 16, 4, true, true, false>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 3)
        return run_chunk<512, 4, 16, 16, 4, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      return run_chunk<512, 4, 32, 16, 4, true>(
          q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
          n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
    }
    return run_chunk<512, 4, 16, 16, 8, false>(
        q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
        n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
  }
  // The Qwen3.6 full-attention geometry. UNITS = (BR/16) * GQA is 8 at the
  // class's 16-query tile, so the 32-warp block holds the NW=4 family exactly;
  // there is no f32-accumulator variant at this unit count.
  if (head_dim == 256 && gqa == 8) {
    if (!acc_f16()) return false;
    return run_tuned<256, 8>(q, k_batch, v_batch, k_cache, v_cache, start,
                             n_slots, n, n_heads_q, n_heads_kv,
                             sliding_window, scale, out, kv_f16, kv_q8);
  }
  if (head_dim == 256) {
    if (acc_f16()) {
      const int mode = d256_mode();
      if (mode == 0)
        return run_chunk<256, 4, 32, 32, 4, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 2)
        return run_chunk<256, 4, 16, 16, 4, true, true, false>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 3)
        return run_chunk<256, 4, 16, 16, 4, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 4)
        return run_chunk<256, 4, 16, 16, 8, true, true, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      // Mode 1 (the default) is the tuner's reference at this head width.
      return run_tuned<256, 4>(q, k_batch, v_batch, k_cache, v_cache, start,
                               n_slots, n, n_heads_q, n_heads_kv,
                               sliding_window, scale, out, kv_f16, kv_q8);
    }
    return run_chunk<256, 4, 32, 32, 4, false>(
        q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
        n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
  }
  if (head_dim == 128) {  // gqa == 7, or gqa == 6 with SONICBOOM_FATTN_G6=mma
    // The row-owning schedule is a prefill-phase kernel. A verify call keeps
    // the query-resident family whatever its query count: the verify step's
    // rows must stay bit-identical to plain decode steps.
    const bool row_owning =
        phase == AttentionPhase::Prefill && fa2_enabled() && sliding_window == 0;
    if (gqa == 6) {
      if (acc_f16())
        return run_tuned<128, 6>(q, k_batch, v_batch, k_cache, v_cache, start,
                                 n_slots, n, n_heads_q, n_heads_kv,
                                 sliding_window, scale, out, kv_f16, kv_q8);
      return run_chunk<128, 6, 16, 16, 4, false>(
          q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
          n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
    }
    if (acc_f16()) {
      // Global d128/GQA-7 attention runs the row-owning schedule family when
      // opted in; its 32-key tile needs the wider span padding. The tuner and
      // this staging rule read the same switch.
      if (row_owning)
        return run_tuned<128, 7, 32>(q, k_batch, v_batch, k_cache, v_cache,
                                     start, n_slots, n, n_heads_q, n_heads_kv,
                                     sliding_window, scale, out, kv_f16, kv_q8);
      return run_tuned<128, 7>(q, k_batch, v_batch, k_cache, v_cache, start,
                               n_slots, n, n_heads_q, n_heads_kv,
                               sliding_window, scale, out, kv_f16, kv_q8);
    }
    // The f32 accumulator keeps the row-owning schedule when opted in: its
    // candidate set is the family's f32 pair.
    if (row_owning)
      return run_tuned<128, 7, 32>(q, k_batch, v_batch, k_cache, v_cache, start,
                                   n_slots, n, n_heads_q, n_heads_kv,
                                   sliding_window, scale, out, kv_f16, kv_q8);
    return run_chunk<128, 7, 16, 16, 4, false>(
        q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
        n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
  }
  if (head_dim == 64) {  // gqa == 7
    if (acc_f16()) {
      const int mode = d64_mode();
      if (mode == 2)
        return run_chunk<64, 7, 32, 16, 2, true, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 3)
        return run_chunk<64, 7, 16, 16, 2, true, true>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 4)
        return run_chunk<64, 7, 16, 16, 1, true, true, true, 1>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 5)
        return run_chunk<64, 7, 32, 16, 1, true, true, true, 1>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 6)
        return run_chunk<64, 7, 64, 16, 1, true, true, true, 1>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      if (mode == 7)
        return run_chunk<64, 7, 32, 32, 1, true, true, true, 1>(
            q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n,
            n_heads_q, n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
      return run_tuned<64, 7>(q, k_batch, v_batch, k_cache, v_cache, start,
                              n_slots, n, n_heads_q, n_heads_kv,
                              sliding_window, scale, out, kv_f16, kv_q8);
    }
    return run_chunk<64, 7, 16, 16, 4, false>(
        q, k_batch, v_batch, k_cache, v_cache, start, n_slots, n, n_heads_q,
        n_heads_kv, sliding_window, scale, out, kv_f16, kv_q8);
  }
  return false;
}

namespace {

// Fill the trace's launch geometry from the tuner's current selection.
bool describe_tuned(int head_dim, int gqa, int* br, int* bk, int* block,
                    size_t* smem) {
  fattn_tune::Geometry g;
  if (!fattn_tune::selected(head_dim, gqa, &g)) return false;
  if (br) *br = g.br;
  if (bk) *bk = g.bk;
  if (block) *block = g.block;
  if (smem) *smem = g.smem;
  return true;
}

}  // namespace

bool flash_attention_boom_fattn_config(int head_dim, int gqa, int* br, int* bk,
                                   int* block, size_t* smem) {
  if (head_dim == 128 && gqa == 6) {
    if (g6_mode() == 1) {
      if (acc_f16()) return describe_tuned(128, 6, br, bk, block, smem);
      describe<128, 6, 16, 16, 4, false>(br, bk, block, smem);
      return true;
    }
    // Strict-order path: kExactNQ query positions x 12 warps per block; the
    // scalar arm is one position per block with the same 32-key tiles.
    if (br) *br = 2;
    if (bk) *bk = 32;
    if (block) *block = 12 * 32;
    if (smem) *smem = (size_t)(2 * 32 * 128 + 2 * 12 * 32) * sizeof(float);
    return true;
  }
  if (head_dim == 64 && gqa == 7) {
    if (acc_f16()) {
      const int mode = d64_mode();
      if (mode == 2)
        describe<64, 7, 32, 16, 2, true, true>(br, bk, block, smem);
      else if (mode == 3)
        describe<64, 7, 16, 16, 2, true, true>(br, bk, block, smem);
      else if (mode == 4)
        describe<64, 7, 16, 16, 1, true, true>(br, bk, block, smem);
      else if (mode == 5)
        describe<64, 7, 32, 16, 1, true, true>(br, bk, block, smem);
      else if (mode == 6)
        describe<64, 7, 64, 16, 1, true, true>(br, bk, block, smem);
      else if (mode == 7)
        describe<64, 7, 32, 32, 1, true, true>(br, bk, block, smem);
      else
        return describe_tuned(64, 7, br, bk, block, smem);
      return true;
    }
    describe<64, 7, 16, 16, 4, false>(br, bk, block, smem);
    return true;
  }
  if (head_dim == 128 && gqa == 7) {
    if (acc_f16()) return describe_tuned(128, 7, br, bk, block, smem);
    if (fa2_enabled()) return describe_tuned(128, 7, br, bk, block, smem);
    describe<128, 7, 16, 16, 4, false>(br, bk, block, smem);
    return true;
  }
  if (gqa != 4) return false;
  if (head_dim == 512) {
    if (acc_f16()) {
      const int mode = qreg_mode();
      if (mode == 1)
        return describe_tuned(512, 4, br, bk, block, smem);
      else if (mode == 2)
        describe<512, 4, 16, 16, 4, true, true, false>(br, bk, block, smem);
      else if (mode == 3)
        describe<512, 4, 16, 16, 4, true>(br, bk, block, smem);
      else
        describe<512, 4, 32, 16, 4, true>(br, bk, block, smem);
    } else {
      describe<512, 4, 16, 16, 8, false>(br, bk, block, smem);
    }
    return true;
  }
  if (head_dim == 256 && gqa == 8)
    return describe_tuned(256, 8, br, bk, block, smem);
  if (head_dim == 256) {
    if (acc_f16()) {
      const int mode = d256_mode();
      if (mode == 0)
        describe<256, 4, 32, 32, 4, true>(br, bk, block, smem);
      else if (mode == 2)
        describe<256, 4, 16, 16, 4, true, true, false>(br, bk, block, smem);
      else if (mode == 3)
        describe<256, 4, 16, 16, 4, true>(br, bk, block, smem);
      else if (mode == 4)
        describe<256, 4, 16, 16, 8, true, true, true>(br, bk, block, smem);
      else
        return describe_tuned(256, 4, br, bk, block, smem);
    } else {
      describe<256, 4, 32, 32, 4, false>(br, bk, block, smem);
    }
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// The candidate table's AOT half (fattn_tune.h's registration hook). Each row
// is the QREG kernel at the class's geometry family (fattn_tune.cu's family():
// BR16/BK16/NW4, or BR64/BK16/NW1 for d64/GQA-7), f16 accumulator, Q resident,
// with the row's layout and schedule. A class with one dim slice runs phase 1b
// unsplit, so its candidate spw is capped to 1. A build only has an image for
// the architectures CMake compiled (CMake default: the build machine's); the
// tuner checks that at runtime and JITs the rest.
// ---------------------------------------------------------------------------
namespace {

template <int HEAD_DIM, int GQA, int BR, int BK, int NW, int KPAD, int VPAD,
          int SPW, bool PIPE>
void* qreg_aot() {
  return reinterpret_cast<void*>(
      &boom_fattn_attn_qreg_kernel<HEAD_DIM, GQA, BR, BK, NW, true, true, KPAD,
                                   VPAD, SPW, PIPE>);
}

// The row-owning (FlashAttention-2 order) kernel at head dim 128, GQA 7:
// candidates 8 (BR 16) and 9 (BR 32) are the f16-accumulator pair the tuner
// selects from; the f32-accumulator pair is instantiated for comparison only.
template <int BR, bool F16ACC, int MINB>
void* fa2_aot() {
  return reinterpret_cast<void*>(
      &boom_fattn_fa2_kernel<128, 7, BR, 32, F16ACC, MINB>);
}

__attribute__((used)) void* fa2_aot_all(int which) {
  switch (which) {
    case 0: return fa2_aot<16, true, 2>();
    case 1: return fa2_aot<32, true, 1>();
    case 2: return fa2_aot<16, false, 2>();
    case 3: return fa2_aot<32, false, 1>();
    default: return nullptr;
  }
}

template <int HEAD_DIM, int GQA, int BR, int BK, int NW>
void* qreg_aot_candidate(int candidate) {
  // Phase 1b's row-half split needs two dim slices.
  constexpr int SPLIT = NW >= 2 ? 2 : 1;
  switch (candidate) {
    case 1: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 0, SPLIT, true>();
    case 2: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 0, SPLIT, false>();
    case 3: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 0, 1, true>();
    case 4: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 0, 0, SPLIT, true>();
    case 5: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 8, SPLIT, false>();
    case 6: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 8, SPLIT, true>();
    case 7: return qreg_aot<HEAD_DIM, GQA, BR, BK, NW, 8, 4, SPLIT, false>();
    default: return nullptr;
  }
}

}  // namespace

void* fattn_tune::aot_kernel(int candidate, int head_dim, int gqa) {
  if (head_dim == 512 && gqa == 4)
    return qreg_aot_candidate<512, 4, 16, 16, 4>(candidate);
  if (head_dim == 256 && gqa == 4)
    return qreg_aot_candidate<256, 4, 16, 16, 4>(candidate);
  if (head_dim == 256 && gqa == 8)
    return qreg_aot_candidate<256, 8, 16, 16, 4>(candidate);
  if (head_dim == 128 && gqa == 7) {
    // The row-owning family: candidates 8 (BR 16, two blocks per SM) and 9
    // (BR 32, one block per SM), both f16 accumulator; candidates 10 and 11
    // are the same geometries with an f32 accumulator.
    if (candidate == 8) return fa2_aot<16, true, 2>();
    if (candidate == 9) return fa2_aot<32, true, 1>();
    if (candidate == 10) return fa2_aot<16, false, 2>();
    if (candidate == 11) return fa2_aot<32, false, 1>();
    return qreg_aot_candidate<128, 7, 16, 16, 4>(candidate);
  }
  if (head_dim == 128 && gqa == 6)
    return qreg_aot_candidate<128, 6, 16, 16, 4>(candidate);
  if (head_dim == 64 && gqa == 7)
    return qreg_aot_candidate<64, 7, 16, 16, 1>(candidate);
  return nullptr;
}

// ---------------------------------------------------------------------------
// Non-causal full attention (single-f16) per-device geometry tuning.
//
// The candidate axis is the launch geometry (query tile BR, key tile BC, min
// blocks per SM MINB). Every candidate is a compile-time instantiation of the
// same kernel template; a candidate is legal only when the current device's
// shared-memory and register-file limits can hold its block(s). The selection
// is keyed purely by hardware capability (cc/SM/shared-memory/register/thread
// limits), software (driver/runtime CUDA + registry revision) and workload
// (head_dim, q rows, kv rows, dtype) -- never by a product name -- and stored
// in the existing per-device AutotuneCache, whose records also carry the
// binary's build fingerprint.
// ---------------------------------------------------------------------------
namespace {

struct FullCand {
  const char* name;
  int br;
  int bc;
  int minb;
};

constexpr FullCand kFullCands[] = {
    {"br64_bc16_mb2", 64, 16, 2},  // reference / incumbent (previous fixed)
    {"br16_bc32_mb1", 16, 32, 1},
    {"br32_bc32_mb1", 32, 32, 1},
    {"br32_bc64_mb1", 32, 64, 1},
    {"br64_bc32_mb1", 64, 32, 1},
    {"br64_bc64_mb1", 64, 64, 1},
    {"br16_bc32_mb2", 16, 32, 2},
    {"br32_bc32_mb2", 32, 32, 2},
    {"br64_bc32_mb2", 64, 32, 2},
};
constexpr int kFullNumCands =
    int(sizeof(kFullCands) / sizeof(kFullCands[0]));
constexpr int kFullRefCand = 0;
constexpr int kFullRegistryVersion = 1;
constexpr double kFullMarginPct = 2.0;
constexpr double kFullMaxRelL2 = 1e-3;
constexpr int kFullRounds = 3;
constexpr double kFullTargetSampleMs = 0.5;

using FullAttnFn = void (*)(const __half*, const __half*, const __half*,
                            long long, long long, int, float, float*, int);

template <int BR, int BC, int MINB>
FullAttnFn full_attn_fn() {
  return &boom_fattn_full_attn_kernel<128, BR, BC, MINB, false>;
}

FullAttnFn full_kernel_fn(int cand) {
  switch (cand) {
    case 0: return full_attn_fn<64, 16, 2>();
    case 1: return full_attn_fn<16, 32, 1>();
    case 2: return full_attn_fn<32, 32, 1>();
    case 3: return full_attn_fn<32, 64, 1>();
    case 4: return full_attn_fn<64, 32, 1>();
    case 5: return full_attn_fn<64, 64, 1>();
    case 6: return full_attn_fn<16, 32, 2>();
    case 7: return full_attn_fn<32, 32, 2>();
    case 8: return full_attn_fn<64, 32, 2>();
    default: return nullptr;
  }
}

constexpr size_t full_smem_bytes(int bc) {
  return (size_t)(4 * bc * (128 + 8)) * sizeof(__half);
}

// Opt in to >48 KiB dynamic shared memory for the candidates that need it.
// The attribute is per function per device, so remember which device it was
// set on. Returns false when the driver rejects the size.
template <int BR, int BC, int MINB>
bool full_cand_attr() {
  constexpr size_t smem = full_smem_bytes(BC);
  if (smem <= 48u * 1024u) return true;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  static std::atomic<int> attr_dev{-1};
  if (attr_dev.load(std::memory_order_relaxed) == dev) return true;
  if (cudaFuncSetAttribute(
          reinterpret_cast<const void*>(full_attn_fn<BR, BC, MINB>()),
          cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) !=
      cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  attr_dev.store(dev, std::memory_order_relaxed);
  return true;
}

template <int BR, int BC, int MINB>
bool launch_full_one(const __half* q16, const __half* k16,
                     const __half* v16, long long q_rows, long long kv_rows,
                     int ch, float scale, float* out, int out_heads,
                     int batch, cudaStream_t stream) {
  if (!full_cand_attr<BR, BC, MINB>()) return false;
  constexpr int warps = BR / 16;
  constexpr size_t smem = full_smem_bytes(BC);
  const dim3 grid((unsigned)((q_rows + BR - 1) / BR), (unsigned)ch,
                  (unsigned)batch);
  full_attn_fn<BR, BC, MINB>()<<<grid, warps * 32, smem, stream>>>(
      q16, k16, v16, q_rows, kv_rows, ch, scale, out, out_heads);
  return cudaGetLastError() == cudaSuccess;
}

bool launch_full_cand(int cand, const __half* q16, const __half* k16,
                      const __half* v16, long long q_rows, long long kv_rows,
                      int ch, float scale, float* out, int out_heads,
                      int batch, cudaStream_t stream) {
  switch (cand) {
    case 0:
      return launch_full_one<64, 16, 2>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 1:
      return launch_full_one<16, 32, 1>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 2:
      return launch_full_one<32, 32, 1>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 3:
      return launch_full_one<32, 64, 1>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 4:
      return launch_full_one<64, 32, 1>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 5:
      return launch_full_one<64, 64, 1>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 6:
      return launch_full_one<16, 32, 2>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 7:
      return launch_full_one<32, 32, 2>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    case 8:
      return launch_full_one<64, 32, 2>(q16, k16, v16, q_rows, kv_rows, ch,
                                        scale, out, out_heads, batch, stream);
    default:
      return false;
  }
}

struct FullDevInfo {
  bool ok = false;
  cudaDeviceProp prop{};
  int cc = 0;
  int drv = -1;
  int rt = -1;
};

// Device facts are queried once per device index and cached for the process.
FullDevInfo probe_full_dev() {
  static std::mutex mu;
  static std::map<int, FullDevInfo> cache;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return {};
  }
  std::lock_guard<std::mutex> lock(mu);
  const auto it = cache.find(dev);
  if (it != cache.end()) return it->second;
  FullDevInfo d;
  if (cudaGetDeviceProperties(&d.prop, dev) == cudaSuccess) {
    d.ok = true;
    d.cc = d.prop.major * 10 + d.prop.minor;
    int v = 0;
    if (cudaDriverGetVersion(&v) == cudaSuccess) d.drv = v;
    else cudaGetLastError();
    v = 0;
    if (cudaRuntimeGetVersion(&v) == cudaSuccess) d.rt = v;
    else cudaGetLastError();
  } else {
    cudaGetLastError();
  }
  cache.emplace(dev, d);
  return d;
}

// Candidate legality: per-block and per-SM shared-memory/thread limits from the
// device properties, plus the compiled kernel's register count (MINB resident
// blocks must fit the SM register file).
bool full_cand_legal(int idx, const FullDevInfo& d) {
  if (!d.ok || idx < 0 || idx >= kFullNumCands) return false;
  const FullCand& c = kFullCands[idx];
  if (c.br <= 0 || c.br % 16 || c.bc <= 0 || c.bc % 16 || c.minb < 1)
    return false;
  const int threads = (c.br / 16) * 32;
  const size_t smem = full_smem_bytes(c.bc);
  const cudaDeviceProp& p = d.prop;
  if ((size_t)threads > (size_t)p.maxThreadsPerBlock) return false;
  if ((size_t)c.minb * (size_t)threads >
      (size_t)p.maxThreadsPerMultiProcessor)
    return false;
  if (smem > (size_t)p.sharedMemPerBlockOptin) return false;
  if ((size_t)c.minb * smem > (size_t)p.sharedMemPerMultiprocessor)
    return false;
  const void* fn = reinterpret_cast<const void*>(full_kernel_fn(idx));
  if (fn == nullptr) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.sharedSizeBytes + smem > (size_t)p.sharedMemPerBlockOptin)
    return false;
  if (attr.numRegs > 0 &&
      (size_t)attr.numRegs * (size_t)threads * (size_t)c.minb >
          (size_t)p.regsPerMultiprocessor)
    return false;
  return true;
}

std::string full_selection_key(const FullDevInfo& d, long long q_rows,
                               long long kv_rows) {
  char cap[192];
  std::snprintf(cap, sizeof(cap), "cc%d-sm%d-shm%zu:%zu-reg%d-thr%d:%d", d.cc,
                d.prop.multiProcessorCount, d.prop.sharedMemPerBlockOptin,
                d.prop.sharedMemPerMultiprocessor, d.prop.regsPerMultiprocessor,
                d.prop.maxThreadsPerBlock, d.prop.maxThreadsPerMultiProcessor);
  char sw[96];
  std::snprintf(sw, sizeof(sw), "drv%d-rt%d-full%d", d.drv, d.rt,
                kFullRegistryVersion);
  char wl[96];
  std::snprintf(wl, sizeof(wl), "hd128-q%lld-kv%lld-f16", q_rows, kv_rows);
  return std::string("f1/") + cap + "/" + sw + "/" + wl;
}

int find_full_cand(std::string_view name) {
  for (int i = 0; i < kFullNumCands; ++i)
    if (name == kFullCands[i].name) return i;
  return -1;
}

struct FullMemoEntry {
  int cand = kFullRefCand;
  int source = 0;
};

struct FullTuneState {
  std::mutex mu;
  std::map<std::string, FullMemoEntry> memo;
  std::string last_name;
  int last_source = 0;
  bool have_dev = false;
  FullDevInfo dev;
};

FullTuneState& full_state() {
  static FullTuneState s;
  return s;
}

void record_full_selection(int cand, int source) {
  FullTuneState& st = full_state();
  std::lock_guard<std::mutex> lock(st.mu);
  if (cand >= 0 && cand < kFullNumCands) st.last_name = kFullCands[cand].name;
  st.last_source = source;
}

double full_rel_l2(const std::vector<float>& got,
                   const std::vector<float>& ref) {
  double d2 = 0.0, r2 = 0.0;
  bool finite = true;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
    if (!std::isfinite(g)) finite = false;
    const double d = g - r;
    d2 += d * d;
    r2 += r * r;
  }
  if (!finite) return std::numeric_limits<double>::infinity();
  if (r2 > 0.0) return std::sqrt(d2 / r2);
  return std::sqrt(d2);
}

double median_of_three(double a, double b, double c) {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  return b;
}

// Warm up once, then take the median of kFullRounds CUDA-event timed samples.
// Each sample batches enough launches to last about kFullTargetSampleMs (one
// launch for large shapes). Returns -1 on failure.
double time_full_cand(int cand, const __half* q16, const __half* k16,
                      const __half* v16, long long q_rows, long long kv_rows,
                      int ch, float scale, float* dtmp, int batch,
                      cudaStream_t stream) {
  if (!launch_full_cand(cand, q16, k16, v16, q_rows, kv_rows, ch, scale, dtmp,
                        ch, batch, stream))
    return -1.0;
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaGetLastError();
    return -1.0;
  }
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess) {
    cudaGetLastError();
    return -1.0;
  }
  if (cudaEventCreate(&e1) != cudaSuccess) {
    cudaGetLastError();
    cudaEventDestroy(e0);
    return -1.0;
  }
  auto cleanup = [&]() {
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  };
  // Estimate one launch to pick the batch size.
  if (cudaEventRecord(e0, stream) != cudaSuccess) {
    cudaGetLastError();
    cleanup();
    return -1.0;
  }
  if (!launch_full_cand(cand, q16, k16, v16, q_rows, kv_rows, ch, scale, dtmp,
                        ch, batch, stream) ||
      cudaEventRecord(e1, stream) != cudaSuccess ||
      cudaEventSynchronize(e1) != cudaSuccess) {
    cudaGetLastError();
    cleanup();
    return -1.0;
  }
  float est_ms = 0.0f;
  if (cudaEventElapsedTime(&est_ms, e0, e1) != cudaSuccess) {
    cudaGetLastError();
    cleanup();
    return -1.0;
  }
  int iters = 1;
  if (est_ms > 1e-4f) {
    const double want = kFullTargetSampleMs / double(est_ms);
    iters = int(std::min(64.0, std::max(1.0, std::ceil(want))));
  } else {
    iters = 8;
  }
  double samples[kFullRounds];
  for (int r = 0; r < kFullRounds; ++r) {
    if (cudaEventRecord(e0, stream) != cudaSuccess) {
      cudaGetLastError();
      cleanup();
      return -1.0;
    }
    for (int i = 0; i < iters; ++i) {
      if (!launch_full_cand(cand, q16, k16, v16, q_rows, kv_rows, ch, scale,
                            dtmp, ch, batch, stream)) {
        cleanup();
        return -1.0;
      }
    }
    if (cudaEventRecord(e1, stream) != cudaSuccess ||
        cudaEventSynchronize(e1) != cudaSuccess) {
      cudaGetLastError();
      cleanup();
      return -1.0;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) {
      cudaGetLastError();
      cleanup();
      return -1.0;
    }
    samples[r] = double(ms) / double(iters);
  }
  cleanup();
  return median_of_three(samples[0], samples[1], samples[2]);
}

// Measure every legal candidate, validate each against the reference kernel's
// output (rel-L2 gate), and keep the fastest challenger that beats the
// reference incumbent by more than kFullMarginPct. Writes the selection to the
// per-device cache.
int tune_full_candidate(const FullDevInfo& d, const __half* q16,
                        const __half* k16, const __half* v16,
                        long long q_rows, long long kv_rows, int ch,
                        float scale, int batch, cudaStream_t stream,
                        const std::string& key, bool legal[]) {
  for (int i = 0; i < kFullNumCands; ++i)
    legal[i] = full_cand_legal(i, d);
  if (!legal[kFullRefCand]) return kFullRefCand;
  const size_t out_elems =
      (size_t)batch * (size_t)q_rows * (size_t)ch * (size_t)128;
  if (out_elems == 0 || out_elems > (size_t)-1 / sizeof(float) / 2)
    return kFullRefCand;
  float* dtmp = nullptr;
  if (cudaMalloc(&dtmp, out_elems * sizeof(float)) != cudaSuccess) {
    cudaGetLastError();
    return kFullRefCand;
  }
  bool ok = launch_full_cand(kFullRefCand, q16, k16, v16, q_rows, kv_rows, ch,
                             scale, dtmp, ch, batch, stream);
  if (!ok || cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaGetLastError();
    cudaFree(dtmp);
    return kFullRefCand;
  }
  std::vector<float> href(out_elems), hcand(out_elems);
  if (cudaMemcpy(href.data(), dtmp, out_elems * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    cudaGetLastError();
    cudaFree(dtmp);
    return kFullRefCand;
  }
  double med[kFullNumCands];
  bool passed[kFullNumCands];
  for (int i = 0; i < kFullNumCands; ++i) {
    med[i] = -1.0;
    passed[i] = false;
  }
  passed[kFullRefCand] = true;
  for (int i = 0; i < kFullNumCands; ++i) {
    if (i == kFullRefCand || !legal[i]) continue;
    if (!launch_full_cand(i, q16, k16, v16, q_rows, kv_rows, ch, scale, dtmp,
                          ch, batch, stream) ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    if (cudaMemcpy(hcand.data(), dtmp, out_elems * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      cudaGetLastError();
      continue;
    }
    const double rel = full_rel_l2(hcand, href);
    if (!(rel <= kFullMaxRelL2)) {
      std::fprintf(stderr,
                   "[boom_fattn_full] candidate %s rejected: rel_l2=%.3g\n",
                   kFullCands[i].name, rel);
      continue;
    }
    passed[i] = true;
  }
  // Time the reference and every candidate that passed validation.
  for (int i = 0; i < kFullNumCands; ++i) {
    if (!passed[i]) continue;
    med[i] = time_full_cand(i, q16, k16, v16, q_rows, kv_rows, ch, scale,
                            dtmp, batch, stream);
  }
  cudaFree(dtmp);

  int best = kFullRefCand;
  const double ref_ms = med[kFullRefCand];
  if (ref_ms > 0.0) {
    const double gate = ref_ms * (1.0 - kFullMarginPct / 100.0);
    double best_ms = ref_ms;
    for (int i = 0; i < kFullNumCands; ++i) {
      if (i == kFullRefCand || !passed[i] || med[i] < 0.0) continue;
      if (med[i] < gate && med[i] < best_ms) {
        best = i;
        best_ms = med[i];
      }
    }
  }
  int legal_count = 0;
  for (int i = 0; i < kFullNumCands; ++i)
    if (legal[i]) ++legal_count;
  std::fprintf(stderr,
               "[boom_fattn_full] autotune key=%s legal=%d selected=%s "
               "ref_ms=%.4f best_ms=%.4f timings:",
               key.c_str(), legal_count, kFullCands[best].name,
               ref_ms > 0.0 ? ref_ms : -1.0,
               med[best] > 0.0 ? med[best] : -1.0);
  for (int i = 0; i < kFullNumCands; ++i) {
    if (!legal[i]) continue;
    if (med[i] >= 0.0)
      std::fprintf(stderr, " %s=%.4f", kFullCands[i].name, med[i]);
    else if (passed[i])
      std::fprintf(stderr, " %s=timefail", kFullCands[i].name);
    else
      std::fprintf(stderr, " %s=rejected", kFullCands[i].name);
  }
  std::fprintf(stderr, "\n");
  const mlir_tune::TileConfig cfg{kFullCands[best].br, kFullCands[best].bc,
                                  kFullCands[best].minb, 1, 1};
  mlir_tune::AutotuneCache::instance().store("boom_fattn_full", key, cfg,
                                             kFullCands[best].name);
  return best;
}

// True when the full-attention tuner is disabled by the local or global gate.
bool full_tune_disabled() {
  if (const char* e = std::getenv("SONICBOOM_FATTN_FULL_AUTOTUNE");
      e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0))
    return true;
  if (const char* g = std::getenv("SONICBOOM_AUTOTUNE");
      g != nullptr && std::strcmp(g, "0") == 0)
    return true;
  return ::sonicboom::runtime::feature_disabled(
      ::sonicboom::runtime::Feature::Autotune);
}

// Resolve the geometry for one call. Side effects: memoizes the choice in the
// process, and on a measured miss stores the winner in the per-device cache.
// source_out: 1 default/off/capture, 2 persisted-cache hit, 3 measured,
// 4 env-forced, 0 unresolved/fallback.
int select_full_candidate(const __half* q16, const __half* k16,
                          const __half* v16, long long q_rows,
                          long long kv_rows, int ch, float scale, int batch,
                          cudaStream_t stream, int* source_out) {
  *source_out = 0;
  const FullDevInfo d = probe_full_dev();

  // 1. Deterministic explicit lock: SONICBOOM_FATTN_FULL_CAND=<name>.
  if (const char* force = std::getenv("SONICBOOM_FATTN_FULL_CAND");
      force != nullptr && force[0] != '\0') {
    const int idx = find_full_cand(force);
    if (idx >= 0 && full_cand_legal(idx, d)) {
      *source_out = 4;
      record_full_selection(idx, *source_out);
      return idx;
    }
    static std::string warned;
    if (warned != force) {
      std::fprintf(stderr,
                   "[boom_fattn_full] ignoring SONICBOOM_FATTN_FULL_CAND=%s "
                   "(unknown or illegal on this device)\n",
                   force);
      warned = force;
    }
    *source_out = 1;
    record_full_selection(kFullRefCand, *source_out);
    return kFullRefCand;
  }

  // 2. Local/global autotune off: the reference geometry.
  if (full_tune_disabled()) {
    *source_out = 1;
    record_full_selection(kFullRefCand, *source_out);
    return kFullRefCand;
  }

  if (!d.ok) {
    *source_out = 1;
    record_full_selection(kFullRefCand, *source_out);
    return kFullRefCand;
  }
  const std::string key = full_selection_key(d, q_rows, kv_rows);
  FullTuneState& st = full_state();
  {
    std::lock_guard<std::mutex> lock(st.mu);
    const auto it = st.memo.find(key);
    if (it != st.memo.end()) {
      *source_out = it->second.source;
      const int cand = it->second.cand;
      if (cand >= 0 && cand < kFullNumCands) st.last_name = kFullCands[cand].name;
      st.last_source = *source_out;
      return cand;
    }
  }

  // 3. Under CUDA-graph capture: never time or allocate. Use the process memo
  // (already checked) or a host-side cache hit; otherwise the reference.
  const bool capturing = sonicboom::cuda::boom_capturing();
  if (capturing) {
    // Reading the host cache is legal during capture (file I/O only). A
    // hit is deterministic and avoids retuning inside the graph.
    const auto found =
        mlir_tune::AutotuneCache::instance().lookup_ex("boom_fattn_full", key);
    if (found.status == mlir_tune::CacheStatus::Hit) {
      const int idx = find_full_cand(found.name);
      if (idx >= 0 && full_cand_legal(idx, d)) {
        {
          std::lock_guard<std::mutex> lock(st.mu);
          st.memo[key] = FullMemoEntry{idx, 2};
        }
        *source_out = 2;
        record_full_selection(idx, *source_out);
        return idx;
      }
    }
    *source_out = 1;
    record_full_selection(kFullRefCand, *source_out);
    return kFullRefCand;
  }

  // 4. Persistent per-device cache.
  {
    const auto found =
        mlir_tune::AutotuneCache::instance().lookup_ex("boom_fattn_full", key);
    if (found.status == mlir_tune::CacheStatus::Hit) {
      const int idx = find_full_cand(found.name);
      if (idx >= 0 && full_cand_legal(idx, d)) {
        {
          std::lock_guard<std::mutex> lock(st.mu);
          st.memo[key] = FullMemoEntry{idx, 2};
        }
        *source_out = 2;
        record_full_selection(idx, *source_out);
        return idx;
      }
    }
  }

  // 5. Cache miss: measure, validate, select, store.
  bool legal[kFullNumCands] = {};
  const int best = tune_full_candidate(d, q16, k16, v16, q_rows, kv_rows, ch,
                                       scale, batch, stream, key, legal);
  {
    std::lock_guard<std::mutex> lock(st.mu);
    st.memo[key] = FullMemoEntry{best, 3};
  }
  *source_out = 3;
  record_full_selection(best, *source_out);
  return best;
}

}  // namespace

// Non-causal full attention for DiT blocks: head_dim 128, GQA 1, layout
// q/k/v/out as [batch, rows, heads, head_dim] f32 (the Wan/MOSS DiT activation
// layout). Q/K/V are staged once into the persistent workspace as f16 planes,
// then the tensor-core kernel streams all key tiles with fp32 online softmax
// and fp32 output accumulation. SONICBOOM_FATTN_FULL_PREC selects the staging:
//   f16 (default)  one f16 plane per operand (x_hi = half(x)); one MMA per
//                  QK/PV tile, half the workspace and shared memory.
//   split          R38 two-plane refinement: x_lo = half(x - x_hi) alongside
//                  x_hi; the dot products add the hi*lo and lo*hi terms
//                  (3 MMAs per tile per operand).
// Deterministic in both modes: fixed reduction order, no atomics.
bool boom_fattn_full_f32_dev(const float* q, const float* k, const float* v,
                             long q_rows_long, long kv_rows_long, int heads,
                             int head_dim, float scale, float* out, int batch) {
  if (!q || !k || !v || !out) return false;
  if (q_rows_long <= 0) return true;
  if (kv_rows_long <= 0 || heads <= 0 || batch <= 0) return false;
  if (head_dim != 128) return false;
  const char* prec_env = std::getenv("SONICBOOM_FATTN_FULL_PREC");
  const bool split = prec_env != nullptr && std::string_view(prec_env) == "split";
  const long long q_rows = (long long)q_rows_long;
  const long long kv_rows = (long long)kv_rows_long;
  const size_t planes = split ? 2 : 1;
  // Bound the staged Q/K/V planes (f16 copies of the [batch, rows, heads, hd]
  // activation) to a fixed budget. Attention is independent per head, so run
  // head chunks through the same tensor-core kernel; this avoids ~1 GiB of
  // staging at long-video token counts on 8 GiB GPUs.
  constexpr size_t kStagingBudgetBytes = 96ull << 20;
  const size_t per_head_bytes =
      planes * sizeof(__half) * (size_t)batch * (size_t)head_dim *
      (size_t)(q_rows + 2 * kv_rows);
  int chunk_heads = int(kStagingBudgetBytes / std::max<size_t>(1, per_head_bytes));
  if (chunk_heads < 1) chunk_heads = 1;
  if (chunk_heads > heads) chunk_heads = heads;

  cudaStream_t stream = sonicboom::cuda::boom_current_stream();
  const long long vec = head_dim / 8;
  constexpr int kBR = 64;
  constexpr int kBC = 16;
  constexpr int kMinB = 2;
  constexpr int kWarps = kBR / 16;
  constexpr int kKS = 128 + 8;
  const size_t split_smem =
      (size_t)(8 * kBC * kKS) * sizeof(__half);
  int sel_cand = -1;
  for (int head_begin = 0; head_begin < heads; head_begin += chunk_heads) {
    const int ch = std::min(chunk_heads, heads - head_begin);
    const size_t q_elems =
        (size_t)batch * (size_t)ch * (size_t)q_rows * (size_t)head_dim;
    const size_t kv_elems =
        (size_t)batch * (size_t)ch * (size_t)kv_rows * (size_t)head_dim;
    __half* q16 = static_cast<__half*>(
        grow(g_full_q16, g_full_q16_bytes, planes * q_elems * sizeof(__half)));
    if (!q16) return false;
    __half* k16 = static_cast<__half*>(
        grow(g_full_k16, g_full_k16_bytes, planes * kv_elems * sizeof(__half)));
    if (!k16) return false;
    __half* v16 = static_cast<__half*>(
        grow(g_full_v16, g_full_v16_bytes, planes * kv_elems * sizeof(__half)));
    if (!v16) return false;

    const long long q_chunks = (long long)batch * ch * q_rows * vec;
    const long long kv_chunks = (long long)batch * ch * kv_rows * vec;
    const long long total_chunks = q_chunks + 2 * kv_chunks;
    const unsigned cast_blocks =
        (unsigned)((total_chunks + 255) / 256);  // at least 1 (q_rows > 0)
    if (split) {
      BOOM_NOTE_LAUNCH_TP("boom_fattn_full_cast_kernel", "split", cast_blocks,
                          256, 0, stream);
      boom_fattn_full_cast_kernel<true><<<cast_blocks, 256, 0, stream>>>(
          q, k, v, q16, k16, v16, q_rows, kv_rows, heads, ch, head_begin,
          head_dim, batch);
    } else {
      BOOM_NOTE_LAUNCH_TP("boom_fattn_full_cast_kernel", "f16", cast_blocks,
                          256, 0, stream);
      boom_fattn_full_cast_kernel<false><<<cast_blocks, 256, 0, stream>>>(
          q, k, v, q16, k16, v16, q_rows, kv_rows, heads, ch, head_begin,
          head_dim, batch);
    }

    float* out_chunk = out + (size_t)head_begin * (size_t)head_dim;
    if (split) {
      const dim3 grid((unsigned)((q_rows + kBR - 1) / kBR), (unsigned)ch,
                      (unsigned)batch);
      BOOM_NOTE_LAUNCH_TP("boom_fattn_full_attn_kernel",
                          "hd=128,br=64,bc=16,split", grid.x * grid.y * grid.z,
                          kWarps * 32, split_smem, stream);
      boom_fattn_full_attn_kernel<128, kBR, kBC, kMinB, true>
          <<<grid, kWarps * 32, split_smem, stream>>>(
              q16, k16, v16, q_rows, kv_rows, ch, scale, out_chunk, heads);
    } else {
      if (sel_cand < 0) {
        int source = 0;
        sel_cand = select_full_candidate(q16, k16, v16, q_rows, kv_rows, ch,
                                         scale, batch, stream, &source);
        if (sel_cand < 0 || sel_cand >= kFullNumCands)
          sel_cand = kFullRefCand;
      }
      const FullCand& fc = kFullCands[sel_cand];
      const int threads = (fc.br / 16) * 32;
      const size_t csmem = full_smem_bytes(fc.bc);
      const dim3 grid((unsigned)((q_rows + fc.br - 1) / fc.br), (unsigned)ch,
                      (unsigned)batch);
      char geom[64];
      std::snprintf(geom, sizeof(geom), "hd=128,br=%d,bc=%d,f16", fc.br,
                    fc.bc);
      BOOM_NOTE_LAUNCH_TP("boom_fattn_full_attn_kernel", geom,
                          grid.x * grid.y * grid.z, threads, csmem, stream);
      if (!launch_full_cand(sel_cand, q16, k16, v16, q_rows, kv_rows, ch,
                            scale, out_chunk, heads, batch, stream))
        return false;
    }
  }
  debug_check("full_attention", stream);
  return cudaGetLastError() == cudaSuccess;
}

// Free the KV/Q gather workspace. It is sized for the largest shape the last
// model ran, so it must go with that model rather than stay for the process. A
// no-op while a capture is live: its graph may have the pointers baked in.
void boom_fattn_release_workspace() {
  if (!sonicboom::cuda::scratch_may_free()) return;
  auto drop = [](void*& p, size_t& have) {
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
  };
  drop(g_q16, g_q16_bytes);
  drop(g_kv_k, g_kv_k_bytes);
  drop(g_kv_v, g_kv_v_bytes);
  drop(g_full_q16, g_full_q16_bytes);
  drop(g_full_k16, g_full_k16_bytes);
  drop(g_full_v16, g_full_v16_bytes);
}

// Introspection for the full-attention geometry tuner (tests and diagnostics).
int boom_fattn_full_candidate_count() { return kFullNumCands; }

const char* boom_fattn_full_candidate_name(int index) {
  if (index < 0 || index >= kFullNumCands) return nullptr;
  return kFullCands[index].name;
}

void boom_fattn_full_candidate_geometry(int index, int* br, int* bc,
                                        int* minb) {
  if (index < 0 || index >= kFullNumCands) return;
  if (br) *br = kFullCands[index].br;
  if (bc) *bc = kFullCands[index].bc;
  if (minb) *minb = kFullCands[index].minb;
}

bool boom_fattn_full_candidate_legal(int index) {
  const FullDevInfo d = probe_full_dev();
  return full_cand_legal(index, d);
}

const char* boom_fattn_full_selected_name() {
  FullTuneState& st = full_state();
  std::lock_guard<std::mutex> lock(st.mu);
  const int idx = find_full_cand(st.last_name);
  if (idx >= 0) return kFullCands[idx].name;
  return "";
}

int boom_fattn_full_selected_source() {
  FullTuneState& st = full_state();
  std::lock_guard<std::mutex> lock(st.mu);
  return st.last_source;
}

void boom_fattn_full_reset_for_test() {
  FullTuneState& st = full_state();
  std::lock_guard<std::mutex> lock(st.mu);
  st.memo.clear();
  st.last_name.clear();
  st.last_source = 0;
}

}  // namespace sonicboom::nn::cuda
