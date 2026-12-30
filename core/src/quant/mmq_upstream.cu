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
//
// This translation unit instantiates the imported ggml MMQ kernels (MIT, see
// the files under ggml_derived/mmq_upstream/ and NOTICE) and exposes them
// through plain-pointer entry points.  cuda_quant_matmul.cu runs the batch
// matmul and its activation quantize through these entry points.

#include "mmq_upstream.h"

#include "../nn/cuda_scratch_epoch.h"
#include "../nn/reduce_sum.cuh"
#include "../planner/autotune.h"
#include "../planner/reduce_mode.h"

#include "ggml_derived/mmq_upstream/mmq.cuh"
#include "ggml_derived/mmq_upstream/quantize_mmq_upstream.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::quant::cuda {

bool mmq_probe_alloc_impl(void ** ptr, size_t bytes) {
    *ptr = nullptr;
    const char * fail = std::getenv("SONICBOOM_MMQ_TUNE_ALLOC_FAIL");
    if (fail != nullptr && *fail != '\0' && std::strcmp(fail, "0") != 0) {
        return false;
    }
    if (cudaMalloc(ptr, bytes) == cudaSuccess) {
        return true;
    }
    *ptr = nullptr;
    // cudaMalloc records its failure in the last-error slot; clear it so the
    // caller's clean skip is not reported as the error of a later call.
    (void)cudaGetLastError();
    return false;
}

namespace {

// SonicBoom: map the public enum onto the upstream ggml type values.
ggml_type to_ggml_type(MmqUpType type) {
    switch (type) {
        case MmqUpType::Q3_K: return GGML_TYPE_Q3_K;
        case MmqUpType::Q4_K: return GGML_TYPE_Q4_K;
        case MmqUpType::Q5_K: return GGML_TYPE_Q5_K;
        case MmqUpType::Q6_K: return GGML_TYPE_Q6_K;
        case MmqUpType::Q5_0: return GGML_TYPE_Q5_0;
        case MmqUpType::Q8_0: return GGML_TYPE_Q8_0;
        case MmqUpType::Q4_0: return GGML_TYPE_Q4_0;
    }
    return GGML_TYPE_COUNT;
}

// SonicBoom: plain replacement for ggml_cuda_info().devices[id].  The
// properties are queried once per device: cudaGetDeviceProperties costs
// hundreds of microseconds, and a prefill calls the matmul thousands of times.
boom_cuda_props get_props() {
    static std::mutex mutex;
    static std::atomic<int> cached_device{-1};
    static boom_cuda_props cached{};

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (cached_device.load(std::memory_order_acquire) != device) {
        std::lock_guard<std::mutex> lock(mutex);
        if (cached_device.load(std::memory_order_relaxed) != device) {
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

            boom_cuda_props props;
            // Upstream encodes the compute capability as 100*major + 10*minor
            // (sm_86 -> 860); every GGML_CUDA_CC_* predicate expects that form.
            props.cc        = 100 * prop.major + 10 * prop.minor;
            props.nsm       = prop.multiProcessorCount;
            props.warp_size = prop.warpSize;
            props.smpbo     = static_cast<int>(prop.sharedMemPerBlockOptin);
            cached = props;
            cached_device.store(device, std::memory_order_release);
        }
    }
    return cached;
}

// SonicBoom: the same J selection as mul_mat_q_switch_J(), used here only to
// inspect the selected configuration before launching.  Returns 0 when no
// configuration fits.
int pick_J(ggml_type type, bool fallback, int64_t ncols_opt, const boom_cuda_props & props) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, props.cc);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(config, props.cc) > props.smpbo) {
            continue;
        }
        const int ntiles_x = (int)((ncols_opt + config.J - 1) / config.J);
        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

// SonicBoom: device buffer for split-K partials, [split_k][n][M] float.
// Grown on demand and reused.  The warm-up measures the split counts, so the
// buffer reaches its high-water size before any CUDA graph capture is built; a
// growth after a capture exists retains the old allocation (the capture keeps
// its baked pointer) and bumps the scratch epoch, as the shared scratch
// contract requires.
// The live split buffer and the ones a capture forced us to retain. The latter
// are freed by mmq_release_scratch() once no capture is live; freeing them at
// the growth point would pull memory out from under a recorded graph.
std::mutex g_split_mutex;
float * g_split_ptr = nullptr;
size_t g_split_capacity = 0;
std::vector<float *> g_split_retired;

float * split_scratch_get(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_split_mutex);
    if (bytes > g_split_capacity) {
        if (g_split_ptr != nullptr) {
            if (sonicboom::cuda::scratch_may_free() &&
                cudaFree(g_split_ptr) == cudaSuccess) {
                g_split_ptr = nullptr;
            } else {
                // A free that was not allowed, or that failed, leaves the
                // pointer live: retire it rather than lose the allocation.
                (void)cudaGetLastError();
                g_split_retired.push_back(g_split_ptr);
                g_split_ptr = nullptr;
            }
        }
        if (!mmq_probe_alloc(&g_split_ptr, bytes)) {
            // No scratch, no split path: the caller returns false instead of
            // launching a kernel whose partial buffer is null.
            g_split_capacity = 0;
            return nullptr;
        }
        g_split_capacity = bytes;
        sonicboom::cuda::scratch_epoch_bump();
    }
    return g_split_ptr;
}

// Free the split scratch and every retired buffer. Called at model teardown,
// when no capture is live (the caller checks scratch_may_free first).
void split_scratch_release() {
    std::lock_guard<std::mutex> lock(g_split_mutex);
    if (g_split_ptr != nullptr) {
        cudaFree(g_split_ptr);
        g_split_ptr = nullptr;
    }
    for (float * p : g_split_retired) {
        if (p != nullptr) cudaFree(p);
    }
    g_split_retired.clear();
    g_split_capacity = 0;
}

// SonicBoom: build the 2-D, non-MoE mmq_args mapping used by upstream
// ggml_cuda_mul_mat_q()'s non-ids branch:
//   nchannels_x = nchannels_y = nsamples_x = nsamples_y = 1,
//   ncols_x = K, nrows_x = M, ncols_dst = n, ncols_y = n, nrows_dst = M,
//   stride_row_x = K/qk, ncols_max = ncols_opt = n.
//
// split_k > 1 runs the K tiles in split_k contiguous slices over all n
// columns: one slice pass into the [split_k][n][M] partial buffer, then one
// reduce over its entries in slice order.  n does not change the decomposition.
template <ggml_type type>
bool run_mmq(const void * weights, const int32_t * y_q8, float * dst,
             int64_t M, int64_t K, int64_t n, cudaStream_t stream, int cfg,
             int split_k, const float * bias, const float * add) {
    const boom_cuda_props props = get_props();

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const bool fallback = M % 128 != 0;

    const ggml_type gtype = type;

    // SonicBoom: the configuration table disables stream-K (it splits K by the
    // total tile count, which depends on n); reject the launch if a config ever
    // selects it.
    const int J_best = pick_J(gtype, fallback, n, props);
    if (J_best == 0) {
        return false;
    }
    if (ggml_cuda_mmq_get_config(gtype, J_best, fallback, props.cc).stream_k) {
        return false;
    }

    float * scratch = nullptr;
    if (split_k > 1) {
        scratch = split_scratch_get(size_t(split_k) * size_t(M) * size_t(n) *
                                    sizeof(float));
        if (scratch == nullptr) {
            return false;  // no partial buffer: never launch the split path
        }
    }

    const mmq_args args = {
        (const char *) weights, gtype, (const int *) y_q8,
        nullptr, nullptr, dst, nullptr,
        K, M, n, K / qk, n, M,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        n, n,
        bias, add, nullptr};

    mul_mat_q_case<type>(props, args, stream, cfg, split_k, scratch);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// SonicBoom: row-gathered matmul.  The same tile body and launch as run_mmq,
// with each compact output row r reading weight row row_idx[r] (see the
// row-idx argument of the tile loader).  M is the compact row count; the last
// tile's padding rows read the last table entry and are not written.  The lm
// head this serves has no bias or residual, so the epilogue is not accepted.
template <ggml_type type>
bool run_mmq_gather(const void * weights, const int32_t * y_q8, float * dst,
                    int64_t M, int64_t K, int64_t n, const int * row_idx,
                    cudaStream_t stream, int cfg, int split_k) {
    const boom_cuda_props props = get_props();

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const bool fallback = M % 128 != 0;

    const ggml_type gtype = type;

    const int J_best = pick_J(gtype, fallback, n, props);
    if (J_best == 0) {
        return false;
    }
    if (ggml_cuda_mmq_get_config(gtype, J_best, fallback, props.cc).stream_k) {
        return false;
    }

    float * scratch = nullptr;
    if (split_k > 1) {
        scratch = split_scratch_get(size_t(split_k) * size_t(M) * size_t(n) *
                                    sizeof(float));
        if (scratch == nullptr) {
            return false;  // no partial buffer: never launch the split path
        }
    }

    const mmq_args args = {
        (const char *) weights, gtype, (const int *) y_q8,
        nullptr, nullptr, dst, nullptr,
        K, M, n, K / qk, n, M,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        n, n,
        nullptr, nullptr, row_idx};

    mul_mat_q_case<type>(props, args, stream, cfg, split_k, scratch);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// SonicBoom: token-grouped MoE matmul.  The imported mul_mat_q kernel's
// ids_dst/expert_bounds path consumes y_q8 columns sorted by expert and writes
// each column back to its original row through ids_dst.  Experts are channels
// of x addressed by a byte stride so a resident slot stride (256-byte aligned)
// need not be a multiple of the block size.
template <ggml_type type>
bool run_mmq_moe(const void * weights, const int32_t * y_q8, float * dst,
                 const int32_t * ids_dst, const int32_t * expert_bounds,
                 int64_t M, int64_t K, int64_t ncols_y, int64_t ncols_max,
                 int64_t ncols_opt, int64_t n_experts,
                 int64_t slot_stride_bytes, cudaStream_t stream, int cfg) {
    const boom_cuda_props props = get_props();

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const bool fallback = M % 128 != 0;
    const ggml_type gtype = type;

    const int J_best = pick_J(gtype, fallback, ncols_opt, props);
    if (J_best == 0) {
        return false;
    }
    if (ggml_cuda_mmq_get_config(gtype, J_best, fallback, props.cc).stream_k) {
        return false;
    }

    // The kernel's dimension fields are int-width.
    if (K / qk > INT32_MAX || M > INT32_MAX || ncols_y > INT32_MAX ||
        ncols_max > INT32_MAX || ncols_opt > INT32_MAX ||
        ncols_y > INT32_MAX || n_experts > INT32_MAX) {
        return false;
    }

    const mmq_args args = {
        (const char *) weights, gtype, (const int *) y_q8,
        ids_dst, expert_bounds, dst, nullptr,
        K, M, ncols_y, K / qk, ncols_y, M,
        n_experts, n_experts, 0, 0, 0,
        1, 1, 0, 0, 0,
        ncols_max, ncols_opt,
        nullptr, nullptr, nullptr,
        slot_stride_bytes};

    mul_mat_q_case<type>(props, args, stream, cfg, 1, nullptr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace

bool mmq_up_matmul(const void * weights, MmqUpType type, const int32_t * y_q8,
                   float * dst, int64_t M, int64_t K, int64_t n,
                   cudaStream_t stream, int cfg, int split_k,
                   const float * bias, const float * add) {
    if (weights == nullptr || y_q8 == nullptr || dst == nullptr) {
        return false;
    }
    if (M <= 0 || K <= 0 || n <= 0 || split_k <= 0 || K % 128 != 0) {
        return false;
    }
    const ggml_type gtype = to_ggml_type(type);
    switch (gtype) {
        case GGML_TYPE_Q3_K: return run_mmq<GGML_TYPE_Q3_K>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q4_K: return run_mmq<GGML_TYPE_Q4_K>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q5_K: return run_mmq<GGML_TYPE_Q5_K>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q6_K: return run_mmq<GGML_TYPE_Q6_K>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q5_0: return run_mmq<GGML_TYPE_Q5_0>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q8_0: return run_mmq<GGML_TYPE_Q8_0>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        case GGML_TYPE_Q4_0: return run_mmq<GGML_TYPE_Q4_0>(weights, y_q8, dst, M, K, n, stream, cfg, split_k, bias, add);
        default:             return false;
    }
}

bool mmq_up_matmul_gather(const void * weights, MmqUpType type,
                          const int32_t * y_q8, float * dst, int64_t M,
                          int64_t K, int64_t n, const int * row_idx,
                          cudaStream_t stream, int cfg, int split_k) {
    if (weights == nullptr || y_q8 == nullptr || dst == nullptr ||
        row_idx == nullptr) {
        return false;
    }
    if (M <= 0 || K <= 0 || n <= 0 || split_k <= 0 || K % 128 != 0) {
        return false;
    }
    const ggml_type gtype = to_ggml_type(type);
    switch (gtype) {
        case GGML_TYPE_Q3_K: return run_mmq_gather<GGML_TYPE_Q3_K>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q4_K: return run_mmq_gather<GGML_TYPE_Q4_K>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q5_K: return run_mmq_gather<GGML_TYPE_Q5_K>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q6_K: return run_mmq_gather<GGML_TYPE_Q6_K>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q5_0: return run_mmq_gather<GGML_TYPE_Q5_0>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q8_0: return run_mmq_gather<GGML_TYPE_Q8_0>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        case GGML_TYPE_Q4_0: return run_mmq_gather<GGML_TYPE_Q4_0>(weights, y_q8, dst, M, K, n, row_idx, stream, cfg, split_k);
        default:             return false;
    }
}

// ---------------------------------------------------------------------------
// SonicBoom: sibling-group matmul.  One launch carries every member's row
// tiles; see mul_mat_q_group in the imported kernel header.  The tuple of
// member formats is a template parameter, so only the tuples this build
// instantiates can be launched — every other group runs its members'
// separate matmuls.
// ---------------------------------------------------------------------------

namespace {

// Number of K tiles one member's tile body visits at this tile width.  K_vram
// comes from the member's host-side configuration; the block count divides it
// the same way the kernel's ITER_K does.
template <ggml_type type>
int group_k_tiles(int K_vram, int blocks_per_row) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_iter = K_vram / qk;
    return (blocks_per_row + blocks_per_iter - 1) / blocks_per_iter;
}

// Grant a kernel at least `bytes` of dynamic shared memory.  Every launch that
// asks for more than the 48 KiB default must have done this first; the grant
// is remembered per kernel so a launch pays for it once, whether or not the
// warm-up ran.  A failure is cleared and reported through the return value,
// never fatal.
bool ensure_dynamic_smem(const void * kernel, int bytes) {
    if (bytes <= 48 * 1024) {
        return true;
    }
    static std::mutex mutex;
    static std::unordered_map<const void *, int> granted;
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = granted.find(kernel);
    if (it != granted.end() && bytes <= it->second) {
        return true;
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    granted[kernel] = bytes;
    return true;
}

// Launch the group at one tile width.  split_k > 1 runs the group's K tiles in
// that many slices (capped at the smallest member tile count) and then reduces
// the shared partial buffer once over all members.
template <ggml_type T0, ggml_type T1, ggml_type T2, int J, int CFG = 0>
bool group_launch_j(const boom_cuda_props & props,
                    const sonicboom::quant::cuda::MmqGroupArgs & args,
                    const ggml_cuda_mmq_config & c0,
                    const ggml_cuda_mmq_config & c1,
                    const ggml_cuda_mmq_config & c2,
                    size_t nbs, int split_k, cudaStream_t stream) {
    int ntiles = group_k_tiles<T0>(c0.K_vram, args.m[0].blocks_per_row);
    ntiles = std::min(ntiles, group_k_tiles<T1>(c1.K_vram, args.m[0].blocks_per_row));
    if (args.n_members > 2) {
        ntiles = std::min(ntiles, group_k_tiles<T2>(c2.K_vram, args.m[0].blocks_per_row));
    }
    int split_eff = split_k > 1 ? std::min(split_k, ntiles) : 1;
    if (split_eff < 2) {
        split_eff = 1;
    }

    sonicboom::quant::cuda::MmqGroupArgs a = args;
    a.nsplit = split_eff;
    a.part = nullptr;
    if (split_eff > 1) {
        a.part = split_scratch_get(size_t(split_eff) * size_t(args.ncols_dst) *
                                   size_t(args.total_rows) * sizeof(float));
        if (a.part == nullptr) {
            return false;  // no partial buffer: never launch the split path
        }
    }

    const dim3 block(props.warp_size, c0.nthreads / props.warp_size, 1);
    const dim3 grid(unsigned(args.tile_prefix[args.n_members]),
                    unsigned((args.ncols_dst + J - 1) / J), unsigned(split_eff));
    // The grouped launch is one kernel for every member, so the record names it
    // once, the way the separate launches would name each member's matmul.
    BOOM_NOTE_LAUNCH_TP(
        "mul_mat_q_group",
        ::sonicboom::planner::plan_detail::tp_label(
            {{"t0", (long long)T0}, {"t1", (long long)T1},
             {"t2", (long long)T2}, {"J", J}}),
        grid, block, nbs, stream);
    // The launch itself is the one that needs the grant: a cached warm-up may
    // never have run, and the default limit is smaller than nbs here.
    if (!ensure_dynamic_smem(reinterpret_cast<const void *>(
                                 mul_mat_q_group<T0, T1, T2, J, CFG>),
                             int(nbs))) {
        return false;
    }
    mul_mat_q_group<T0, T1, T2, J, CFG><<<grid, block, nbs, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());

    if (split_eff > 1) {
        const int64_t n_elem = int64_t(args.ncols_dst) * int64_t(args.total_rows);
        const int     reduce_threads = 256;
        const int64_t reduce_blocks  = (n_elem + reduce_threads - 1) / reduce_threads;
        BOOM_NOTE_LAUNCH(mul_mat_q_group_split_k_reduce,
                       dim3((unsigned)reduce_blocks), dim3(reduce_threads), 0,
                       stream);
        mul_mat_q_group_split_k_reduce<<<(unsigned)reduce_blocks, reduce_threads,
                                         0, stream>>>(a.part, a);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

// The group's shared column count fixes the tile width: the same pick_J the
// imported launcher makes, which depends only on n.  A member whose table has
// no configuration at that width makes the group unlaunchable.
//
// `cfg` selects a SonicBoom small-n tile configuration (mmq_apply_cfg): at the
// minimum tile width, a narrower tile holds fewer output rows and runs with
// half the threads, so the row tiles spread over more blocks.  The applied
// configurations are uniform across the members by construction, and their
// per-output arithmetic is the table's (R1), so one may replace another; a
// configuration that cannot be launched falls back to the table.
template <ggml_type T0, ggml_type T1, ggml_type T2>
bool group_launch_typed(const boom_cuda_props & props,
                        const sonicboom::quant::cuda::MmqGroupArgs & args,
                        int split_k, cudaStream_t stream, int cfg = 0,
                        bool strict_cfg = false) {
    const int n = args.ncols_dst;
    if (n <= 0 || args.ncols_y <= 0) {
        return false;
    }
    const int J = pick_J(T0, false, n, props);
    if (J == 0 || pick_J(T1, false, n, props) != J ||
        (args.n_members > 2 && pick_J(T2, false, n, props) != J)) {
        return false;
    }
    const ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config<0>(T0, J, false, props.cc);
    const ggml_cuda_mmq_config c1 = ggml_cuda_mmq_get_config<0>(T1, J, false, props.cc);
    const ggml_cuda_mmq_config c2 = ggml_cuda_mmq_get_config<0>(T2, J, false, props.cc);
    if (c0.type == GGML_TYPE_COUNT || c1.type == GGML_TYPE_COUNT ||
        (args.n_members > 2 && c2.type == GGML_TYPE_COUNT)) {
        return false;
    }

    // The selectable configurations exist for the minimum tile widths only;
    // the same geometry rule the single matmul's launcher applies decides
    // whether one is launchable at all (every warp one rows_per_warp minitile).
    int cfg_eff = cfg;
    if (cfg_eff < 0 || cfg_eff >= MMQ_CFG_COUNT || (J != 8 && J != 16)) {
        cfg_eff = 0;
    }
    if (cfg_eff != 0) {
        const ggml_cuda_mmq_config d0 = mmq_apply_cfg(cfg_eff, c0);
        const ggml_cuda_mmq_config d1 = mmq_apply_cfg(cfg_eff, c1);
        const ggml_cuda_mmq_config d2 = mmq_apply_cfg(cfg_eff, c2);
        const int rows_per_warp = 16;
        if (d0.I * props.warp_size != d0.nthreads * rows_per_warp ||
            d0.I != d1.I || d0.nthreads != d1.nthreads ||
            (args.n_members > 2 && (d0.I != d2.I || d0.nthreads != d2.nthreads)) ||
            mmq_get_nbytes_shared(d0, props.cc) > size_t(props.smpbo) ||
            mmq_get_nbytes_shared(d1, props.cc) > size_t(props.smpbo) ||
            mmq_get_nbytes_shared(d2, props.cc) > size_t(props.smpbo)) {
            cfg_eff = 0;
        }
    }
    // A test may require one configuration; a fallback would silently make a
    // neutrality comparison vacuous, so the caller learns it never launched.
    if (strict_cfg && cfg != 0 && cfg_eff != cfg) {
        return false;
    }
    const ggml_cuda_mmq_config d0 = cfg_eff != 0 ? mmq_apply_cfg(cfg_eff, c0) : c0;
    const ggml_cuda_mmq_config d1 = cfg_eff != 0 ? mmq_apply_cfg(cfg_eff, c1) : c1;
    const ggml_cuda_mmq_config d2 = cfg_eff != 0 ? mmq_apply_cfg(cfg_eff, c2) : c2;
    if (cfg_eff == 0 &&
        (c0.nthreads != c1.nthreads ||
         (args.n_members > 2 && c0.nthreads != c2.nthreads) ||
         c0.I != c1.I || (args.n_members > 2 && c0.I != c2.I))) {
        return false;
    }
    const size_t nbs = std::max({mmq_get_nbytes_shared(d0, props.cc),
                                 mmq_get_nbytes_shared(d1, props.cc),
                                 mmq_get_nbytes_shared(d2, props.cc)});
    if (nbs > size_t(props.smpbo)) {
        return false;
    }

    sonicboom::quant::cuda::MmqGroupArgs a = args;
    int prefix = 0;
    int rows = 0;
    for (int k = 0; k < args.n_members; ++k) {
        auto & m = a.m[k];
        const ggml_cuda_mmq_config & ck = k == 0 ? d0 : (k == 1 ? d1 : d2);
        // The group's tile body runs without the out-of-bounds check and
        // writes every row of its last tile: the rows must fill whole tiles.
        if (m.nrows <= 0 || m.nrows % ck.I != 0 || m.blocks_per_row <= 0 ||
            m.stride_row_x != m.blocks_per_row ||
            m.stride_col_dst != m.nrows) {
            return false;
        }
        a.tile_prefix[k] = prefix;
        prefix += (m.nrows + ck.I - 1) / ck.I;
        a.rows_prefix[k] = rows;
        rows += m.nrows;
    }
    a.tile_prefix[args.n_members] = prefix;
    a.rows_prefix[args.n_members] = rows;
    a.total_rows = rows;

#define BOOM_GROUP_LAUNCH_CFG(J_)                                                    \
    switch (cfg_eff) {                                                               \
        case 1: return group_launch_j<T0, T1, T2, J_, 1>(props, a, d0, d1, d2, nbs, split_k, stream); \
        case 2: return group_launch_j<T0, T1, T2, J_, 2>(props, a, d0, d1, d2, nbs, split_k, stream); \
        case 3: return group_launch_j<T0, T1, T2, J_, 3>(props, a, d0, d1, d2, nbs, split_k, stream); \
        case 4: return group_launch_j<T0, T1, T2, J_, 4>(props, a, d0, d1, d2, nbs, split_k, stream); \
        case 5: return group_launch_j<T0, T1, T2, J_, 5>(props, a, d0, d1, d2, nbs, split_k, stream); \
        case 6: return group_launch_j<T0, T1, T2, J_, 6>(props, a, d0, d1, d2, nbs, split_k, stream); \
        default: return group_launch_j<T0, T1, T2, J_, 0>(props, a, d0, d1, d2, nbs, split_k, stream); \
    }

    switch (J) {
        case   8: { BOOM_GROUP_LAUNCH_CFG(  8); }
        case  16: { BOOM_GROUP_LAUNCH_CFG( 16); }
        case  24: return group_launch_j<T0, T1, T2,  24>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  32: return group_launch_j<T0, T1, T2,  32>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  40: return group_launch_j<T0, T1, T2,  40>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  48: return group_launch_j<T0, T1, T2,  48>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  56: return group_launch_j<T0, T1, T2,  56>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  64: return group_launch_j<T0, T1, T2,  64>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  72: return group_launch_j<T0, T1, T2,  72>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  80: return group_launch_j<T0, T1, T2,  80>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  88: return group_launch_j<T0, T1, T2,  88>(props, a, c0, c1, c2, nbs, split_k, stream);
        case  96: return group_launch_j<T0, T1, T2,  96>(props, a, c0, c1, c2, nbs, split_k, stream);
        case 104: return group_launch_j<T0, T1, T2, 104>(props, a, c0, c1, c2, nbs, split_k, stream);
        case 112: return group_launch_j<T0, T1, T2, 112>(props, a, c0, c1, c2, nbs, split_k, stream);
        case 120: return group_launch_j<T0, T1, T2, 120>(props, a, c0, c1, c2, nbs, split_k, stream);
        case 128: return group_launch_j<T0, T1, T2, 128>(props, a, c0, c1, c2, nbs, split_k, stream);
        default:  return false;
    }
#undef BOOM_GROUP_LAUNCH_CFG
}

// Raise one kernel's dynamic shared-memory limit.  A failure is cleared and
// reported, never fatal: the warm-up then returns a clean error and the caller
// keeps the untuned default instead of aborting the process.
template <typename Kernel>
bool set_group_smem(Kernel kernel, size_t nbs) {
    return ensure_dynamic_smem(reinterpret_cast<const void *>(kernel), int(nbs));
}

// Raise the shared-memory limit of the group kernel's selectable small-n
// configurations at one tile width.  A configuration the launcher would reject
// (geometry or shared-memory limit) is skipped, as the launcher skips it.
template <ggml_type T0, ggml_type T1, ggml_type T2, int J>
bool group_warm_cfg(const boom_cuda_props & props, int cfg,
                    const ggml_cuda_mmq_config & c0,
                    const ggml_cuda_mmq_config & c1,
                    const ggml_cuda_mmq_config & c2) {
    const ggml_cuda_mmq_config d0 = mmq_apply_cfg(cfg, c0);
    const ggml_cuda_mmq_config d1 = mmq_apply_cfg(cfg, c1);
    const ggml_cuda_mmq_config d2 = mmq_apply_cfg(cfg, c2);
    constexpr int rows_per_warp = 16;
    if (d0.I * props.warp_size != d0.nthreads * rows_per_warp ||
        d0.I != d1.I || d0.nthreads != d1.nthreads ||
        d0.I != d2.I || d0.nthreads != d2.nthreads) {
        return true;
    }
    const size_t nbs = std::max({mmq_get_nbytes_shared(d0, props.cc),
                                 mmq_get_nbytes_shared(d1, props.cc),
                                 mmq_get_nbytes_shared(d2, props.cc)});
    if (nbs > size_t(props.smpbo)) {
        return true;
    }
    switch (cfg) {
        case 1: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 1>, nbs);
        case 2: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 2>, nbs);
        case 3: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 3>, nbs);
        case 4: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 4>, nbs);
        case 5: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 5>, nbs);
        case 6: return set_group_smem(mul_mat_q_group<T0, T1, T2, J, 6>, nbs);
        default: return true;
    }
}

// Raise the shared-memory limit for every tile width the group kernel can be
// launched with.  Nothing is launched here; returns false when a limit could
// not be raised.
template <ggml_type T0, ggml_type T1, ggml_type T2>
bool group_warm_typed(const boom_cuda_props & props) {
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config<0>(T0, J, false, props.cc);
        const ggml_cuda_mmq_config c1 = ggml_cuda_mmq_get_config<0>(T1, J, false, props.cc);
        const ggml_cuda_mmq_config c2 = ggml_cuda_mmq_get_config<0>(T2, J, false, props.cc);
        if (c0.type == GGML_TYPE_COUNT || c1.type == GGML_TYPE_COUNT ||
            c2.type == GGML_TYPE_COUNT) {
            continue;
        }
        const size_t nbs = std::max({mmq_get_nbytes_shared(c0, props.cc),
                                     mmq_get_nbytes_shared(c1, props.cc),
                                     mmq_get_nbytes_shared(c2, props.cc)});
        if (nbs > size_t(props.smpbo)) {
            continue;
        }
        bool ok = true;
        switch (J) {
            case   8: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,   8>, nbs); break;
            case  16: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  16>, nbs); break;
            case  24: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  24>, nbs); break;
            case  32: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  32>, nbs); break;
            case  40: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  40>, nbs); break;
            case  48: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  48>, nbs); break;
            case  56: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  56>, nbs); break;
            case  64: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  64>, nbs); break;
            case  72: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  72>, nbs); break;
            case  80: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  80>, nbs); break;
            case  88: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  88>, nbs); break;
            case  96: ok = set_group_smem(mul_mat_q_group<T0, T1, T2,  96>, nbs); break;
            case 104: ok = set_group_smem(mul_mat_q_group<T0, T1, T2, 104>, nbs); break;
            case 112: ok = set_group_smem(mul_mat_q_group<T0, T1, T2, 112>, nbs); break;
            case 120: ok = set_group_smem(mul_mat_q_group<T0, T1, T2, 120>, nbs); break;
            case 128: ok = set_group_smem(mul_mat_q_group<T0, T1, T2, 128>, nbs); break;
            default:  break;
        }
        // The small-n configurations are launchable at the narrowest tile
        // widths; the deployed rule picks cfg 2 there (see group_cfg_for).
        switch (J) {
            case 8:  ok = ok && group_warm_cfg<T0, T1, T2,  8>(props, 2, c0, c1, c2); break;
            case 16: ok = ok && group_warm_cfg<T0, T1, T2, 16>(props, 2, c0, c1, c2); break;
            default: break;
        }
        if (!ok) {
            return false;
        }
    }
    return true;
}

// The tile configuration a grouped launch uses at the column count it is
// given.  A decode step launches a group at one column, where the default
// geometry spends most of its rows on a single output; the small-n
// configurations narrow the tile instead.  The arithmetic per output is
// unchanged (same quantized blocks, the same integer dots and the same scale
// multiply order), so the result is bit-identical to the default geometry.
// The environment override exists for the neutrality tests; the split
// autotune prices whatever this returns, so the deployed geometry is the one
// it measured.
int group_cfg_for(int64_t n) {
    const char * env = std::getenv("SONICBOOM_MMQ_GROUP_CFG");
    if (env != nullptr && *env != '\0') {
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end != env) {
            return (v >= 0 && v < MMQ_CFG_COUNT) ? int(v) : 0;
        }
    }
    return n <= 4 ? 2 : 0;
}

// The format tuples whose group kernels this build instantiates: the sibling
// projections the four reference models' decode and verify graphs carry.
bool group_dispatch(const boom_cuda_props & props,
                    const sonicboom::quant::cuda::MmqGroupArgs & args,
                    const MmqUpType * types, int split_k, cudaStream_t stream,
                    bool warm, int cfg = 0, bool strict_cfg = false) {
    const ggml_type t0 = to_ggml_type(types[0]);
    const ggml_type t1 = to_ggml_type(types[1]);
    const ggml_type t2 = args.n_members > 2 ? to_ggml_type(types[2]) : t1;
    if (t0 == GGML_TYPE_Q3_K && t1 == GGML_TYPE_Q3_K && t2 == GGML_TYPE_Q3_K) {
        if (warm) return group_warm_typed<GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, GGML_TYPE_Q3_K>(props);
        return group_launch_typed<GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, GGML_TYPE_Q3_K>(props, args, split_k, stream, cfg, strict_cfg);
    }
    if (t0 == GGML_TYPE_Q4_K && t1 == GGML_TYPE_Q4_K && t2 == GGML_TYPE_Q4_K) {
        if (warm) return group_warm_typed<GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K>(props);
        return group_launch_typed<GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K>(props, args, split_k, stream, cfg, strict_cfg);
    }
    if (t0 == GGML_TYPE_Q5_0 && t1 == GGML_TYPE_Q5_0 && t2 == GGML_TYPE_Q5_0) {
        if (warm) return group_warm_typed<GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0>(props);
        return group_launch_typed<GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0>(props, args, split_k, stream, cfg, strict_cfg);
    }
    if (t0 == GGML_TYPE_Q5_0 && t1 == GGML_TYPE_Q5_0 && t2 == GGML_TYPE_Q8_0) {
        if (warm) return group_warm_typed<GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0>(props);
        return group_launch_typed<GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0>(props, args, split_k, stream, cfg, strict_cfg);
    }
    return false;
}

// True when this build instantiates a group kernel for the tuple. A tuple
// without one has no group/separate choice: the sibling path runs its members
// separately whatever the policy says, so the group table has no entry for it
// and the warm-up must not spend a timing window (or record a miss) failing to
// launch a kernel that was never built.
bool group_tuple_supported(const MmqUpType * types, int n_members) {
    if (types == nullptr || n_members < 2 || n_members > 3) return false;
    const MmqUpType t0 = types[0], t1 = types[1];
    const MmqUpType t2 = n_members > 2 ? types[2] : t1;
    return (t0 == MmqUpType::Q3_K && t1 == MmqUpType::Q3_K &&
            t2 == MmqUpType::Q3_K) ||
           (t0 == MmqUpType::Q4_K && t1 == MmqUpType::Q4_K &&
            t2 == MmqUpType::Q4_K) ||
           (t0 == MmqUpType::Q5_0 && t1 == MmqUpType::Q5_0 &&
            t2 == MmqUpType::Q5_0) ||
           (t0 == MmqUpType::Q5_0 && t1 == MmqUpType::Q5_0 &&
            t2 == MmqUpType::Q8_0);
}

}  // namespace

bool mmq_up_group_matmul(const sonicboom::quant::cuda::MmqGroupArgs & args,
                         const MmqUpType * types, cudaStream_t stream) {
    if (types == nullptr || args.n_members < 2 || args.n_members > 3) {
        return false;
    }
    int64_t rows[3] = {};
    for (int k = 0; k < args.n_members; ++k) {
        const auto & m = args.m[k];
        if (m.x == nullptr || m.y == nullptr || m.dst == nullptr ||
            m.nrows <= 0 || m.blocks_per_row <= 0) {
            return false;
        }
        rows[k] = m.nrows;
    }
    // The members' shared column count, from the first member's block row
    // stride and its format's element count per block.
    const int qk = (types[0] == MmqUpType::Q5_0 || types[0] == MmqUpType::Q8_0 ||
                    types[0] == MmqUpType::Q4_0)
                       ? 32
                       : 256;
    const int64_t cols = int64_t(args.m[0].blocks_per_row) * qk;
    const int split_k = mmq_up_group_split_for(types, rows, args.n_members, cols);
    return group_dispatch(get_props(), args, types, split_k, stream, /*warm=*/false,
                          group_cfg_for(args.ncols_dst));
}

bool mmq_up_group_matmul_split(const sonicboom::quant::cuda::MmqGroupArgs & args,
                               const MmqUpType * types, int split_k,
                               cudaStream_t stream, int cfg, bool strict_cfg) {
    if (types == nullptr || args.n_members < 2 || args.n_members > 3 ||
        split_k < 1) {
        return false;
    }
    for (int k = 0; k < args.n_members; ++k) {
        const auto & m = args.m[k];
        if (m.x == nullptr || m.y == nullptr || m.dst == nullptr ||
            m.nrows <= 0 || m.blocks_per_row <= 0) {
            return false;
        }
    }
    return group_dispatch(get_props(), args, types, split_k, stream,
                          /*warm=*/false, cfg, strict_cfg);
}

bool mmq_up_group_warm(const MmqUpType * types, int n_members) {
    if (types == nullptr || n_members < 2 || n_members > 3) {
        return false;
    }
    sonicboom::quant::cuda::MmqGroupArgs args{};
    args.n_members = n_members;
    return group_dispatch(get_props(), args, types, 1, nullptr, /*warm=*/true);
}

bool mmq_up_quantize(const float * x, int32_t * y_q8, int64_t K, int64_t n,
                     MmqUpType type, cudaStream_t stream) {
    if (x == nullptr || y_q8 == nullptr) {
        return false;
    }
    if (K <= 0 || n <= 0 || K % 128 != 0) {
        return false;
    }

    const ggml_type gtype = to_ggml_type(type);
    if (gtype == GGML_TYPE_COUNT) {
        return false;
    }

    // x is [n][K] (row stride K); the output is [K/128][n] block_q8_1_mmq.
    quantize_mmq_q8_1_upstream(x, y_q8, gtype, K, /*s01=*/K, /*ne0=*/K,
                               /*ne1=*/static_cast<int>(n), stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool mmq_up_quantize_scatter(const float * x, int32_t * y_q8, int64_t K,
                             int64_t n_rows, int64_t n_dst, const int32_t * ids,
                             int64_t n_used, MmqUpType type,
                             cudaStream_t stream) {
    if (x == nullptr || y_q8 == nullptr || ids == nullptr) {
        return false;
    }
    if (K <= 0 || n_rows <= 0 || n_dst <= 0 || n_used <= 0 ||
        n_used > INT32_MAX || n_dst > INT32_MAX || K % 128 != 0) {
        return false;
    }
    const ggml_type gtype = to_ggml_type(type);
    if (gtype == GGML_TYPE_COUNT) {
        return false;
    }
    if (mmq_up_q8_blocks(K, n_dst) == 0) {
        return false;
    }
    // The kernel reads whole 256-value K iterations; an odd 128-value plane
    // count reads one plane past the quantizer's output.  Zero it so the
    // second half of the last iteration contributes zero regardless of what
    // the weight-side over-read returns (the dense path's zero_pad_planes).
    const int64_t used = K / 128;
    const int64_t planes = used + (used & 1);
    if (planes > used) {
        char * pad = reinterpret_cast<char *>(y_q8) +
                     size_t(used) * size_t(n_dst) * kMmqQ8BlockBytes;
        if (cudaMemsetAsync(pad, 0,
                            size_t(planes - used) * size_t(n_dst) *
                                kMmqQ8BlockBytes,
                            stream) != cudaSuccess) {
            return false;
        }
    }
    quantize_mmq_q8_1_scatter_upstream(x, ids, y_q8, gtype, K, /*s02=*/K, K,
                                       n_dst, n_rows, n_used, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool mmq_up_moe_matmul(const void * weights, MmqUpType type,
                       const int32_t * y_q8, float * dst,
                       const int32_t * ids_dst, const int32_t * expert_bounds,
                       int64_t M, int64_t K, int64_t ncols_y,
                       int64_t ncols_max, int64_t ncols_opt,
                       int64_t n_experts, int64_t slot_stride_bytes,
                       cudaStream_t stream, int cfg) {
    if (weights == nullptr || y_q8 == nullptr || dst == nullptr ||
        ids_dst == nullptr || expert_bounds == nullptr) {
        return false;
    }
    if (M <= 0 || K <= 0 || ncols_y <= 0 || ncols_max <= 0 || ncols_opt <= 0 ||
        n_experts <= 0 || slot_stride_bytes <= 0 || K % 128 != 0) {
        return false;
    }
    const ggml_type gtype = to_ggml_type(type);
    switch (gtype) {
        case GGML_TYPE_Q3_K: return run_mmq_moe<GGML_TYPE_Q3_K>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q4_K: return run_mmq_moe<GGML_TYPE_Q4_K>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q5_K: return run_mmq_moe<GGML_TYPE_Q5_K>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q6_K: return run_mmq_moe<GGML_TYPE_Q6_K>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q5_0: return run_mmq_moe<GGML_TYPE_Q5_0>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q8_0: return run_mmq_moe<GGML_TYPE_Q8_0>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        case GGML_TYPE_Q4_0: return run_mmq_moe<GGML_TYPE_Q4_0>(weights, y_q8, dst, ids_dst, expert_bounds, M, K, ncols_y, ncols_max, ncols_opt, n_experts, slot_stride_bytes, stream, cfg);
        default:             return false;
    }
}

// ---------------------------------------------------------------------------
// SonicBoom: CLO Level 2 batched MMQ mega-kernel.  One block owns one 128-row
// output tile of both projections: the tile body runs for gate into shared
// memory, then for up into shared memory, then one warp per token applies the
// activation and quantizes the 128-element block into block_q8_1_mmq.  The f32
// intermediates never leave shared memory.
// ---------------------------------------------------------------------------

namespace {

// Shared-memory layout of the fused kernel: 8 identity ids + the imported tile
// body's tile_y (PAD(8*36, 128) = 384 ints) + tile_x (64 * max_stride ints) +
// two f32 staging tiles of 8 tokens x 64 rows (one CFG = 2 tile of the 128-row
// quantization block).  ints, converted to bytes.
constexpr int kFusedActTileI = 64;
constexpr int kFusedActThreads = 128;
constexpr int kFusedActTileY = ((8 * 36 + kFusedActThreads - 1) /
                                kFusedActThreads) * kFusedActThreads;
constexpr int fused_gate_up_act_mmq_ints(int max_stride) {
    return 8 + kFusedActTileY + kFusedActTileI * max_stride +
           2 * 8 * kFusedActTileI;
}

struct FusedGateUpActMmqArgs {
    const char * gate_w;
    const char * up_w;
    ggml_type gate_type;
    ggml_type up_type;
    const int * y;
    int32_t * out;
    int K;
    int n;
    int max_stride;
    int is_gelu;
};

__device__ __forceinline__ float fused_act_half_roundtrip(float v) {
    return __half2float(__float2half_rn(v));
}

// Same constants and operation order as cuda_quant_matmul.cu's gelu_tanh_f32
// (and nn::cuda::gelu_tanh_f32), so the fused value is bit-identical to the
// unfused gelu_fp16_quantize path.
__device__ __forceinline__ float fused_act_gelu_tanh_f32(float x) {
    constexpr float sqrt_2_over_pi = 0.79788456080286535587989211986876f;
    constexpr float gelu_coef_a = 0.044715f;
    return 0.5f * x *
           (1.0f + tanhf(sqrt_2_over_pi * x * (1.0f + gelu_coef_a * x * x)));
}

__device__ __forceinline__ float fused_act_gelu_fp16(float v) {
    if (v <= -10.0f) return 0.0f;
    if (v >= 10.0f) return v;
    return fused_act_half_roundtrip(
        fused_act_gelu_tanh_f32(fused_act_half_roundtrip(v)));
}

// Bit-identical to the local quantize_mmq_q8_1_block in cuda_quant_matmul.cu
// for DS layouts D4 (DS == 0) and DS4 (DS == 1).
template <int DS>
__device__ __forceinline__ void fused_act_quantize_block(
    const float (&f)[4], int blk, int token, int n, int lane,
    bool valid, block_q8_1_mmq * __restrict__ y) {
    float amax = fabsf(f[0]);
    amax = fmaxf(amax, fabsf(f[1]));
    amax = fmaxf(amax, fabsf(f[2]));
    amax = fmaxf(amax, fabsf(f[3]));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));

    float sum = 0.0f;
    if constexpr (DS == 1) {
        sum = f[0] + f[1] + f[2] + f[3];
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
    }

    if (!valid) return;
    const float d_inv = 127.0f / amax;
    const float d = 1.0f / d_inv;
    char4 q;
    q.x = roundf(f[0] * d_inv);
    q.y = roundf(f[1] * d_inv);
    q.z = roundf(f[2] * d_inv);
    q.w = roundf(f[3] * d_inv);

    block_q8_1_mmq & yb = y[(size_t)blk * n + token];
    reinterpret_cast<char4 *>(yb.qs)[lane] = q;
    if (lane % 8 == 0) {
        const int sub = lane >> 3;
        if constexpr (DS == 1) yb.ds4[sub] = make_half2(d, sum);
        else                   yb.d4[sub] = d;
    }
}

// One projection's 64-row tile at tile width J = 8 and config CFG = 2 (the
// imported table's per-output arithmetic; cfg 2 is proven bit-neutral for every
// supported weight type).  The result is written to `stage` as [8][64] f32.
template <ggml_type type>
__device__ __forceinline__ void fused_act_mmq_tile(
    const char * __restrict__ w, const int * __restrict__ y,
    const int * __restrict__ ids, float * __restrict__ stage, int K, int n,
    int it) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int bpr = K / qk;
    mul_mat_q_process_tile<type, 8, false, false, GGML_PREC_Q8, 2>(
        w, it * kFusedActTileI * bpr, y, ids, stage, nullptr, nullptr, bpr, n,
        kFusedActTileI, kFusedActTileI - 1, n - 1, 0, bpr, nullptr, nullptr,
        nullptr, 0);
}

template <int DS>
__launch_bounds__(kFusedActThreads) static __global__ void fused_gate_up_act_mmq_kernel(
    FusedGateUpActMmqArgs args) {
    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < 8; j0 += kFusedActThreads) {
        const int j = j0 + int(threadIdx.y) * 32 + int(threadIdx.x);
        if (j >= 8) break;
        ids_dst_shared[j] = j;
    }
    __syncthreads();

    float * stage_gate = reinterpret_cast<float *>(
        ids_dst_shared + 8 + kFusedActTileY +
        kFusedActTileI * args.max_stride);
    float * stage_up = stage_gate + 8 * kFusedActTileI;
    const int it = int(blockIdx.x);
    const int K = args.K;
    const int n = args.n;

    switch (args.gate_type) {
        case GGML_TYPE_Q3_K:
            fused_act_mmq_tile<GGML_TYPE_Q3_K>(args.gate_w, args.y, ids_dst_shared,
                                               stage_gate, K, n, it);
            break;
        case GGML_TYPE_Q4_K:
            fused_act_mmq_tile<GGML_TYPE_Q4_K>(args.gate_w, args.y, ids_dst_shared,
                                               stage_gate, K, n, it);
            break;
        case GGML_TYPE_Q5_K:
            fused_act_mmq_tile<GGML_TYPE_Q5_K>(args.gate_w, args.y, ids_dst_shared,
                                               stage_gate, K, n, it);
            break;
        case GGML_TYPE_Q6_K:
            fused_act_mmq_tile<GGML_TYPE_Q6_K>(args.gate_w, args.y, ids_dst_shared,
                                               stage_gate, K, n, it);
            break;
        case GGML_TYPE_Q8_0:
            fused_act_mmq_tile<GGML_TYPE_Q8_0>(args.gate_w, args.y, ids_dst_shared,
                                               stage_gate, K, n, it);
            break;
        default:
            break;
    }
    __syncthreads();

    switch (args.up_type) {
        case GGML_TYPE_Q3_K:
            fused_act_mmq_tile<GGML_TYPE_Q3_K>(args.up_w, args.y, ids_dst_shared,
                                               stage_up, K, n, it);
            break;
        case GGML_TYPE_Q4_K:
            fused_act_mmq_tile<GGML_TYPE_Q4_K>(args.up_w, args.y, ids_dst_shared,
                                               stage_up, K, n, it);
            break;
        case GGML_TYPE_Q5_K:
            fused_act_mmq_tile<GGML_TYPE_Q5_K>(args.up_w, args.y, ids_dst_shared,
                                               stage_up, K, n, it);
            break;
        case GGML_TYPE_Q6_K:
            fused_act_mmq_tile<GGML_TYPE_Q6_K>(args.up_w, args.y, ids_dst_shared,
                                               stage_up, K, n, it);
            break;
        case GGML_TYPE_Q8_0:
            fused_act_mmq_tile<GGML_TYPE_Q8_0>(args.up_w, args.y, ids_dst_shared,
                                               stage_up, K, n, it);
            break;
        default:
            break;
    }
    __syncthreads();

    // A CFG = 2 tile covers one 64-row half of a 128-row quantization block.
    // Each warp (32 lanes) quantizes two tokens: lanes 0..15 own one token's
    // 64 values as two 32-value scale groups, lanes 16..31 the next token.
    // Shuffle reductions (xor 4/2/1) stay inside each 8-lane group.
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int token = warp * 2 + (lane >> 4);
    const int lane16 = lane & 15;
    const int lane_full = (it & 1) * 16 + lane16;
    const bool valid = token < n;
    const int trow = valid ? token : 0;
    const float * grow = stage_gate + trow * kFusedActTileI + lane16 * 4;
    const float * urow = stage_up + trow * kFusedActTileI + lane16 * 4;
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float g = grow[k];
        const float u = urow[k];
        f[k] = args.is_gelu ? fused_act_gelu_fp16(g) * u
                            : (g / (1.0f + expf(-g))) * u;
    }
    fused_act_quantize_block<DS>(f, it >> 1, token, n, lane_full, valid,
                                 reinterpret_cast<block_q8_1_mmq *>(args.out));
}

bool fused_act_type_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

// 1 = DS4 (Q4_K/Q5_K), 0 = D4 (every other supported type).
int fused_act_input_layout(ggml_type t) {
    return (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// SonicBoom: CLO Level 3 batched-MMQ projection + residual + rms_norm +
// q8_1_mmq quantize mega-kernel.  One block owns one 128-row output tile of
// the projection (the same tile body the imported kernel runs at J = 8, in
// the pinned CFG = 2 or CFG = 6 tile geometry), writes y = proj + bias +
// residual, and the last finishing block runs the norm reduction and output
// quantize over the complete y.
// ---------------------------------------------------------------------------

// Shared-memory layout of this kernel: 8 identity ids + the imported tile
// body's tile_y (PAD(8*36, nthreads) ints) + tile_x (I * max_stride ints).
// CFG 6 is I = 128 / 256 threads (tile_y 512 ints), CFG 2 is I = 64 / 128
// threads (tile_y 384 ints).  Unlike the gate/up mega-kernel there is no
// activation staging tile: the projection writes f32 directly to y.
constexpr int fused_proj_residual_norm_mmq_ints(int I, int nthreads,
                                                int max_stride) {
    const int tile_y = ((8 * 36 + nthreads - 1) / nthreads) * nthreads;
    return 8 + tile_y + I * max_stride;
}

struct FusedProjResidualNormMmqArgs {
    const char * w;
    const int * y;
    float * y_out;
    int32_t * yq_out;
    const float * bias;
    const float * residual;
    const float * norm_w;
    ggml_type type;
    int M;
    int K;
    int reduce;
    float eps;
    int smem_ints;
};

// Bit-identical to the local quantize_mmq_q8_1_block in cuda_quant_matmul.cu
// for all three block_q8_1_mmq scale layouts.
template <int DS>
__device__ __forceinline__ void fused_proj_quantize_block(
    const float (&f)[4], int blk, int token, int n, int lane,
    block_q8_1_mmq * __restrict__ y) {
    float amax = fabsf(f[0]);
    amax = fmaxf(amax, fabsf(f[1]));
    amax = fmaxf(amax, fabsf(f[2]));
    amax = fmaxf(amax, fabsf(f[3]));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));

    float sum = 0.0f;
    if constexpr (DS == 1) {
        sum = f[0] + f[1] + f[2] + f[3];
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
    }

    char4 q;
    float d;
    if constexpr (DS == 2) {
        d = amax / 127.0f;
        q.x = roundf(f[0] / d);
        q.y = roundf(f[1] / d);
        q.z = roundf(f[2] / d);
        q.w = roundf(f[3] / d);
    } else {
        const float d_inv = 127.0f / amax;
        d = 1.0f / d_inv;
        q.x = roundf(f[0] * d_inv);
        q.y = roundf(f[1] * d_inv);
        q.z = roundf(f[2] * d_inv);
        q.w = roundf(f[3] * d_inv);
    }

    block_q8_1_mmq & yb = y[(size_t)blk * n + token];
    reinterpret_cast<char4 *>(yb.qs)[lane] = q;
    if (lane % 8 == 0) {
        const int sub = lane >> 3;
        if constexpr (DS == 1) yb.ds4[sub] = make_half2(d, sum);
        else                   yb.d4[sub] = d;
    }
}

template <ggml_type type, int CFG>
__device__ __forceinline__ void fused_proj_mmq_tile(
    const char * __restrict__ w, const int * __restrict__ y,
    const int * __restrict__ ids, float * __restrict__ out,
    const float * __restrict__ bias, const float * __restrict__ residual,
    int M, int K, int it) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int I = ggml_cuda_mmq_get_I<CFG>(type, 8, false, GGML_PREC_Q8);
    const int bpr = K / qk;
    mul_mat_q_process_tile<type, 8, false, false, GGML_PREC_Q8, CFG>(
        w, it * I * bpr, y, ids, out + it * I, nullptr, nullptr, bpr,
        /*ncols_y=*/1, /*stride_col_dst=*/M, /*tile_x_max_i=*/I - 1,
        /*tile_y_max_j=*/0, /*kb0_start=*/0, /*kb0_stop=*/bpr,
        bias ? bias + it * I : nullptr,
        residual ? residual + it * I : nullptr,
        /*row_idx=*/nullptr, /*row_base=*/it * I);
}

// One 128-element quantization block's raw inputs: y (from shared if staged,
// else global) and the optional norm weight, loaded vectorized where aligned.
struct FusedProjRawBlock {
    float y[4];
    float w[4];
    bool has_w;
};

__device__ __forceinline__ void fused_proj_load_raw(
    const float * __restrict__ y, const float * __restrict__ ys,
    const float * __restrict__ norm_w, int blk, int lane,
    bool y_vec, bool w_vec, FusedProjRawBlock & r) {
    const int base = blk * 128 + lane * 4;
    if (ys != nullptr) {
        r.y[0] = ys[base];
        r.y[1] = ys[base + 1];
        r.y[2] = ys[base + 2];
        r.y[3] = ys[base + 3];
    } else if (y_vec) {
        const float4 t = *reinterpret_cast<const float4 *>(y + base);
        r.y[0] = t.x; r.y[1] = t.y; r.y[2] = t.z; r.y[3] = t.w;
    } else {
        r.y[0] = y[base];
        r.y[1] = y[base + 1];
        r.y[2] = y[base + 2];
        r.y[3] = y[base + 3];
    }
    r.has_w = norm_w != nullptr;
    if (norm_w != nullptr) {
        if (w_vec) {
            const float4 t = *reinterpret_cast<const float4 *>(norm_w + base);
            r.w[0] = t.x; r.w[1] = t.y; r.w[2] = t.z; r.w[3] = t.w;
        } else {
            r.w[0] = norm_w[base];
            r.w[1] = norm_w[base + 1];
            r.w[2] = norm_w[base + 2];
            r.w[3] = norm_w[base + 3];
        }
    }
}

__device__ __forceinline__ void fused_proj_apply_raw(
    const FusedProjRawBlock & r, float iv, float (&f)[4]) {
    if (r.has_w) {
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = r.y[k] * iv * r.w[k];
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = r.y[k] * iv;
    }
}

static __device__ __forceinline__ void fused_prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

// Last-block epilogue: the exact 256-thread reduction tree of
// block_sum_sq<R> (one 256-thread block in the unfused phase A) followed by
// one 128-element block per warp, matching scale_quantize_mmq_q8_1_kernel.
// Loads are issued in batches (4 per virtual lane) so the single-block
// epilogue is not latency-serialized, while every R::add_term still sees its
// terms in the exact ascending index order of block_sum_sq<R>.  The y vector
// is staged in the dead tile shared memory when it fits, so the quantize pass
// does not re-read DRAM.
template <int DS, typename R, int NT>
__device__ __forceinline__ void fused_proj_norm_quant_last(
    const float * __restrict__ y, const float * __restrict__ norm_w,
    int M, float eps, block_q8_1_mmq * __restrict__ yq,
    typename R::part_t * __restrict__ wp, volatile float * inv_s,
    int * __restrict__ smem, int smem_ints) {
    static_assert(NT == 128 || NT == 256);
    constexpr int nwarps = NT / 32;
    constexpr int nv = 256 / NT;
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int tid = warp * 32 + lane;
    float * ys = (M <= smem_ints) ? reinterpret_cast<float *>(smem) : nullptr;
    // When the vector fits the dead tile's shared memory and is 16-byte
    // aligned, copy it straight from global to shared with cp.async (no
    // register pressure) and run the reduction from shared memory.  Otherwise
    // the old register-batched global-load path is kept verbatim.
    const bool y_async = ys != nullptr &&
        (reinterpret_cast<uintptr_t>(y) & 15u) == 0 && (M & 3) == 0;
    if (y_async) {
        const int nvec = M >> 2;
        for (int v = tid; v < nvec; v += NT) {
            const unsigned saddr = static_cast<unsigned>(
                __cvta_generic_to_shared(ys + (v << 2)));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                         :: "r"(saddr), "l"(y + (v << 2)));
        }
        asm volatile("cp.async.commit_group;");
    }
    // The norm weight is cold after the weight stream; prefetch all lines into
    // L2 now so the quantize pass (after the reduction) hits L2.
    if (norm_w != nullptr) {
        const int norm_bytes = M * int(sizeof(float));
        for (int off = tid * 128; off < norm_bytes; off += NT * 128) {
            fused_prefetch_l2(reinterpret_cast<const char *>(norm_w) + off);
        }
    }
    typename R::acc_t s = R::zero();
    if constexpr (nv == 2) {
        typename R::acc_t s0 = R::zero();
        typename R::acc_t s1 = R::zero();
        constexpr int step = 4 * 256;
        if (y_async) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            int i0 = tid;
            int i1 = tid + 128;
            for (; i0 + 3 * 256 < M && i1 + 3 * 256 < M; i0 += step, i1 += step) {
                const float a0 = ys[i0], a1 = ys[i0 + 256];
                const float a2 = ys[i0 + 512], a3 = ys[i0 + 768];
                const float b0 = ys[i1], b1 = ys[i1 + 256];
                const float b2 = ys[i1 + 512], b3 = ys[i1 + 768];
                s0 = R::add_term(s0, __fmul_rn(a0, a0));
                s0 = R::add_term(s0, __fmul_rn(a1, a1));
                s0 = R::add_term(s0, __fmul_rn(a2, a2));
                s0 = R::add_term(s0, __fmul_rn(a3, a3));
                s1 = R::add_term(s1, __fmul_rn(b0, b0));
                s1 = R::add_term(s1, __fmul_rn(b1, b1));
                s1 = R::add_term(s1, __fmul_rn(b2, b2));
                s1 = R::add_term(s1, __fmul_rn(b3, b3));
            }
            for (; i0 < M; i0 += 256) {
                const float a = ys[i0];
                s0 = R::add_term(s0, __fmul_rn(a, a));
            }
            for (; i1 < M; i1 += 256) {
                const float b = ys[i1];
                s1 = R::add_term(s1, __fmul_rn(b, b));
            }
        } else {
            int i0 = tid;
            int i1 = tid + 128;
            for (; i0 + 3 * 256 < M && i1 + 3 * 256 < M; i0 += step, i1 += step) {
                const float a0 = y[i0], a1 = y[i0 + 256];
                const float a2 = y[i0 + 512], a3 = y[i0 + 768];
                const float b0 = y[i1], b1 = y[i1 + 256];
                const float b2 = y[i1 + 512], b3 = y[i1 + 768];
                if (ys != nullptr) {
                    ys[i0] = a0; ys[i0 + 256] = a1;
                    ys[i0 + 512] = a2; ys[i0 + 768] = a3;
                    ys[i1] = b0; ys[i1 + 256] = b1;
                    ys[i1 + 512] = b2; ys[i1 + 768] = b3;
                }
                s0 = R::add_term(s0, __fmul_rn(a0, a0));
                s0 = R::add_term(s0, __fmul_rn(a1, a1));
                s0 = R::add_term(s0, __fmul_rn(a2, a2));
                s0 = R::add_term(s0, __fmul_rn(a3, a3));
                s1 = R::add_term(s1, __fmul_rn(b0, b0));
                s1 = R::add_term(s1, __fmul_rn(b1, b1));
                s1 = R::add_term(s1, __fmul_rn(b2, b2));
                s1 = R::add_term(s1, __fmul_rn(b3, b3));
            }
            for (; i0 < M; i0 += 256) {
                const float a = y[i0];
                if (ys != nullptr) ys[i0] = a;
                s0 = R::add_term(s0, __fmul_rn(a, a));
            }
            for (; i1 < M; i1 += 256) {
                const float b = y[i1];
                if (ys != nullptr) ys[i1] = b;
                s1 = R::add_term(s1, __fmul_rn(b, b));
            }
        }
        s = s0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 = R::add(s0, R::shfl(s0, o));
            s1 = R::add(s1, R::shfl(s1, o));
        }
        if (lane == 0) {
            wp[warp] = R::to_part(s0);
            wp[nwarps + warp] = R::to_part(s1);
        }
    } else {
        constexpr int step = 4 * 256;
        if (y_async) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            for (int i = tid; i < M; i += step) {
                const float v0 = ys[i];
                s = R::add_term(s, __fmul_rn(v0, v0));
                if (i + 256 < M) {
                    const float v1 = ys[i + 256];
                    s = R::add_term(s, __fmul_rn(v1, v1));
                }
                if (i + 512 < M) {
                    const float v2 = ys[i + 512];
                    s = R::add_term(s, __fmul_rn(v2, v2));
                }
                if (i + 768 < M) {
                    const float v3 = ys[i + 768];
                    s = R::add_term(s, __fmul_rn(v3, v3));
                }
            }
        } else {
            for (int i = tid; i < M; i += step) {
                float v[4];
                v[0] = y[i];
                v[1] = (i + 256 < M) ? y[i + 256] : 0.0f;
                v[2] = (i + 512 < M) ? y[i + 512] : 0.0f;
                v[3] = (i + 768 < M) ? y[i + 768] : 0.0f;
                if (ys != nullptr) {
                    ys[i] = v[0];
                    if (i + 256 < M) ys[i + 256] = v[1];
                    if (i + 512 < M) ys[i + 512] = v[2];
                    if (i + 768 < M) ys[i + 768] = v[3];
                }
                s = R::add_term(s, __fmul_rn(v[0], v[0]));
                if (i + 256 < M) s = R::add_term(s, __fmul_rn(v[1], v[1]));
                if (i + 512 < M) s = R::add_term(s, __fmul_rn(v[2], v[2]));
                if (i + 768 < M) s = R::add_term(s, __fmul_rn(v[3], v[3]));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
        if (lane == 0) wp[warp] = R::to_part(s);
    }
    __syncthreads();
    if (warp == 0) {
        s = (lane < 8) ? R::from_part(wp[lane]) : R::zero();
        for (int o = 16; o > 0; o >>= 1) s = R::add(s, R::shfl(s, o));
    }
    if (tid == 0) *inv_s = 1.0f / sqrtf(R::mean_to_float(s, M) + eps);
    __syncthreads();
    const float iv = *inv_s;
    const int nblocks = M / 128;
    const bool y_vec =
        ys == nullptr && (reinterpret_cast<uintptr_t>(y) & 15u) == 0;
    const bool w_vec =
        norm_w != nullptr &&
        (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0;
    int blk = warp;
    if (blk < nblocks) {
        FusedProjRawBlock cur;
        fused_proj_load_raw(y, ys, norm_w, blk, lane, y_vec, w_vec, cur);
        while (true) {
            const int next = blk + nwarps;
            FusedProjRawBlock nxt;
            if (next < nblocks)
                fused_proj_load_raw(y, ys, norm_w, next, lane, y_vec, w_vec,
                                    nxt);
            float f[4];
            fused_proj_apply_raw(cur, iv, f);
            fused_proj_quantize_block<DS>(f, blk, 0, 1, lane, yq);
            if (next >= nblocks) break;
            cur = nxt;
            blk = next;
        }
    }
}

// Device completion counter for the fused MMQ epilogue kernel.  Zeroed by the
// module loader and reset by the last block of every launch, so a captured
// CUDA graph replays without any host-side memset.  The kernel references the
// symbol directly: taking its address from host code would hand the device a
// host-side shadow pointer instead of the device address.
__device__ int g_fused_proj_residual_norm_mmq_counter = 0;

template <int DS, int CFG>
__launch_bounds__(CFG == 2 ? 128 : 256, 1)
static __global__ void fused_proj_residual_norm_mmq_kernel(
    FusedProjResidualNormMmqArgs args) {
    constexpr int NT = CFG == 2 ? 128 : 256;
    static_assert(CFG == 2 || CFG == 6);
    extern __shared__ int ids_dst_shared[];
#pragma unroll
    for (int j0 = 0; j0 < 8; j0 += NT) {
        const int j = j0 + int(threadIdx.y) * 32 + int(threadIdx.x);
        if (j >= 8) break;
        ids_dst_shared[j] = j;
    }
    __syncthreads();

    const int it = int(blockIdx.x);
    const int M = args.M;
    const int K = args.K;
    switch (args.type) {
        case GGML_TYPE_Q3_K:
            fused_proj_mmq_tile<GGML_TYPE_Q3_K, CFG>(
                args.w, args.y, ids_dst_shared, args.y_out, args.bias,
                args.residual, M, K, it);
            break;
        case GGML_TYPE_Q4_K:
            fused_proj_mmq_tile<GGML_TYPE_Q4_K, CFG>(
                args.w, args.y, ids_dst_shared, args.y_out, args.bias,
                args.residual, M, K, it);
            break;
        case GGML_TYPE_Q5_K:
            fused_proj_mmq_tile<GGML_TYPE_Q5_K, CFG>(
                args.w, args.y, ids_dst_shared, args.y_out, args.bias,
                args.residual, M, K, it);
            break;
        case GGML_TYPE_Q6_K:
            fused_proj_mmq_tile<GGML_TYPE_Q6_K, CFG>(
                args.w, args.y, ids_dst_shared, args.y_out, args.bias,
                args.residual, M, K, it);
            break;
        case GGML_TYPE_Q8_0:
            fused_proj_mmq_tile<GGML_TYPE_Q8_0, CFG>(
                args.w, args.y, ids_dst_shared, args.y_out, args.bias,
                args.residual, M, K, it);
            break;
        default:
            break;
    }

    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    if (tid == 0) {
        const int old = atomicAdd(&g_fused_proj_residual_norm_mmq_counter, 1);
        is_last = (old == int(gridDim.x) - 1) ? 1 : 0;
        if (is_last) g_fused_proj_residual_norm_mmq_counter = 0;
    }
    __syncthreads();
    if (!is_last) return;

    __shared__ double wp_f64[32];
    __shared__ float2 wp_df32[32];
    __shared__ float wp_f32[32];
    __shared__ float inv_s;
    auto * yq = reinterpret_cast<block_q8_1_mmq *>(args.yq_out);
    switch (args.reduce) {
        case 1:
            fused_proj_norm_quant_last<DS, sonicboom::nn::cuda::SumDf32, NT>(
                args.y_out, args.norm_w, M, args.eps, yq, wp_df32, &inv_s,
                ids_dst_shared, args.smem_ints);
            break;
        case 2:
            fused_proj_norm_quant_last<DS, sonicboom::nn::cuda::SumF32, NT>(
                args.y_out, args.norm_w, M, args.eps, yq, wp_f32, &inv_s,
                ids_dst_shared, args.smem_ints);
            break;
        default:
            fused_proj_norm_quant_last<DS, sonicboom::nn::cuda::SumF64, NT>(
                args.y_out, args.norm_w, M, args.eps, yq, wp_f64, &inv_s,
                ids_dst_shared, args.smem_ints);
            break;
    }
}

}  // namespace

// Raise the fused kernels' dynamic shared-memory limit once at warm-up so a
// CUDA graph capture never calls cudaFuncSetAttribute mid-capture.  The larger
// of the two shared-memory sizes over the supported weight types is the Q3_K
// stride (84): 4 * (8 + 384 + 64*84 + 1024) = 27168 bytes.
void fused_gate_up_act_mmq_grant() {
    static constexpr int kGrantBytes =
        4 * fused_gate_up_act_mmq_ints(84);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(fused_gate_up_act_mmq_kernel<0>),
        kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(fused_gate_up_act_mmq_kernel<1>),
        kGrantBytes);
}

void fused_proj_residual_norm_mmq_grant() {
    static constexpr int kGrantBytes =
        4 * fused_proj_residual_norm_mmq_ints(128, 256, 84);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<0, 2>), kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<1, 2>), kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<2, 2>), kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<0, 6>), kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<1, 6>), kGrantBytes);
    (void)ensure_dynamic_smem(
        reinterpret_cast<const void *>(
            fused_proj_residual_norm_mmq_kernel<2, 6>), kGrantBytes);
}

bool mmq_up_fused_gate_up_act(const void * gate_weights, MmqUpType gate_type,
                              const void * up_weights, MmqUpType up_type,
                              const int32_t * y_q8, int32_t * y_out,
                              int64_t M, int64_t K, int64_t n, int ds,
                              bool gelu, cudaStream_t stream) {
    if (gate_weights == nullptr || up_weights == nullptr || y_q8 == nullptr ||
        y_out == nullptr) {
        return false;
    }
    if (M <= 0 || K <= 0 || n <= 0 || n > 8) return false;
    if (M % 128 != 0 || K % 256 != 0) return false;
    if (ds != 0 && ds != 1) return false;
    if (M > INT_MAX || K > INT_MAX) return false;
    // The tile loader's row offset is an int: M * (K / qk) must fit.
    if (M * (K / 32) > INT64_C(0x7fffffff)) return false;

    // The debug tile overrides force a different config/width through the
    // unfused launcher; the fused kernel is fixed at J = 8, CFG = 6, split 1.
    if (std::getenv("SONICBOOM_MMQ_CFG") != nullptr ||
        std::getenv("SONICBOOM_MMQ_J") != nullptr) {
        return false;
    }

    const ggml_type gtype = to_ggml_type(gate_type);
    const ggml_type utype = to_ggml_type(up_type);
    if (!fused_act_type_supported(gtype) ||
        !fused_act_type_supported(utype)) {
        return false;
    }
    // Both projections read the same activation blocks, so their weight types
    // must expect the same block_q8_1_mmq scale layout (D4 vs DS4).
    if (fused_act_input_layout(gtype) != fused_act_input_layout(utype)) {
        return false;
    }
    if (!mmq_up_cfg_neutral(gate_type, 2) ||
        !mmq_up_cfg_neutral(up_type, 2)) {
        return false;
    }

    const boom_cuda_props props = get_props();
    if (props.warp_size != 32) return false;
    if (pick_J(gtype, false, n, props) != 8 ||
        pick_J(utype, false, n, props) != 8) {
        return false;
    }

    const ggml_cuda_mmq_config base_g =
        ggml_cuda_mmq_get_config_base(gtype, 8, false, props.cc, GGML_PREC_Q8);
    const ggml_cuda_mmq_config base_u =
        ggml_cuda_mmq_get_config_base(utype, 8, false, props.cc, GGML_PREC_Q8);
    if (base_g.type == GGML_TYPE_COUNT || base_u.type == GGML_TYPE_COUNT) {
        return false;
    }
    const ggml_cuda_mmq_config cg = mmq_apply_cfg(2, base_g);
    const ggml_cuda_mmq_config cu = mmq_apply_cfg(2, base_u);
    if (cg.I != kFusedActTileI || cg.nthreads != kFusedActThreads ||
        cu.I != kFusedActTileI || cu.nthreads != kFusedActThreads) {
        return false;
    }
    if (cg.fallback || cu.fallback || cg.stream_k || cu.stream_k) {
        return false;
    }
    if (cg.K_vram <= 0 || cu.K_vram <= 0 ||
        K % cg.K_vram != 0 || K % cu.K_vram != 0) {
        return false;
    }

    // The unfused path runs the shape's pinned config and split-K.  The fused
    // kernel may replace it only when the pin is single-pass and its J = 8
    // configuration is bit-neutral for both weight types.
    const MmqUpPin pin_g = mmq_up_pin_for(gate_type, M, K);
    const MmqUpPin pin_u = mmq_up_pin_for(up_type, M, K);
    if (pin_g.split_k != 1 || pin_u.split_k != 1) return false;
    if (!mmq_up_cfg_neutral(gate_type, pin_g.cfg_j8) ||
        !mmq_up_cfg_neutral(up_type, pin_u.cfg_j8)) {
        return false;
    }

    const int stride_g = ggml_cuda_mmq_get_sram_stride(cg.sram_layout);
    const int stride_u = ggml_cuda_mmq_get_sram_stride(cu.sram_layout);
    const int max_stride = std::max(stride_g, stride_u);
    if (max_stride <= 0) return false;
    const int nbs = 4 * fused_gate_up_act_mmq_ints(max_stride);
    if (size_t(nbs) > size_t(props.smpbo)) return false;

    FusedGateUpActMmqArgs args;
    args.gate_w = static_cast<const char *>(gate_weights);
    args.up_w = static_cast<const char *>(up_weights);
    args.gate_type = gtype;
    args.up_type = utype;
    args.y = static_cast<const int *>(y_q8);
    args.out = y_out;
    args.K = int(K);
    args.n = int(n);
    args.max_stride = max_stride;
    args.is_gelu = gelu ? 1 : 0;

    const dim3 grid(unsigned((M / 128) * 2), 1, 1);
    const dim3 block(32, kFusedActThreads / 32, 1);
    if (ds == 1) {
        BOOM_NOTE_LAUNCH_TP(
            "fused_gate_up_act_mmq_q8_1_kernel",
            ::sonicboom::planner::plan_detail::tp_label(
                {{"ACT", gelu ? 1 : 0}, {"ds", 1}}),
            grid, block, nbs, stream);
        if (!ensure_dynamic_smem(
                reinterpret_cast<const void *>(fused_gate_up_act_mmq_kernel<1>),
                nbs)) {
            return false;
        }
        fused_gate_up_act_mmq_kernel<1><<<grid, block, nbs, stream>>>(args);
    } else {
        BOOM_NOTE_LAUNCH_TP(
            "fused_gate_up_act_mmq_q8_1_kernel",
            ::sonicboom::planner::plan_detail::tp_label(
                {{"ACT", gelu ? 1 : 0}, {"ds", 0}}),
            grid, block, nbs, stream);
        if (!ensure_dynamic_smem(
                reinterpret_cast<const void *>(fused_gate_up_act_mmq_kernel<0>),
                nbs)) {
            return false;
        }
        fused_gate_up_act_mmq_kernel<0><<<grid, block, nbs, stream>>>(args);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool mmq_up_fused_proj_residual_norm(
    const void * weights, MmqUpType type, const int32_t * y_q8,
    const float * bias, const float * residual, const float * norm_weight,
    int64_t M, int64_t K, float eps, int norm_ds, float * y_out,
    int32_t * yq_out, cudaStream_t stream) {
    if (weights == nullptr || y_q8 == nullptr || residual == nullptr ||
        y_out == nullptr || yq_out == nullptr) {
        return false;
    }
    if (M <= 0 || K <= 0 || M % 128 != 0 || K % 256 != 0) return false;
    if (norm_ds < 0 || norm_ds > 2) return false;
    if (M > INT_MAX || K > INT_MAX) return false;
    if (M * (K / 32) > INT64_C(0x7fffffff)) return false;
    if (std::getenv("SONICBOOM_MMQ_CFG") != nullptr ||
        std::getenv("SONICBOOM_MMQ_J") != nullptr) {
        return false;
    }
    const ggml_type gtype = to_ggml_type(type);
    if (!fused_act_type_supported(gtype)) return false;
    if (!mmq_up_cfg_neutral(type, 6)) return false;

    const boom_cuda_props props = get_props();
    if (props.warp_size != 32) return false;
    if (pick_J(gtype, false, 1, props) != 8) return false;

    // The unfused path runs the shape's pinned J = 8 config.  Honor it here:
    // CFG 2 (I = 64, 128 threads) and CFG 6 (I = 128, 256 threads) are tile
    // interchangeable bit for bit, and the autotuner pins most decode shapes
    // at CFG 2 (base CFG 0 has the same 128 x 256 geometry as CFG 6).
    const MmqUpPin pin = mmq_up_pin_for(type, M, K);
    if (pin.split_k != 1 || !mmq_up_cfg_neutral(type, pin.cfg_j8)) {
        return false;
    }
    const int tcfg = pin.cfg_j8 == 2 ? 2 : 6;
    if (!mmq_up_cfg_neutral(type, tcfg)) return false;

    const ggml_cuda_mmq_config base =
        ggml_cuda_mmq_get_config_base(gtype, 8, false, props.cc, GGML_PREC_Q8);
    if (base.type == GGML_TYPE_COUNT) return false;
    const ggml_cuda_mmq_config cg = mmq_apply_cfg(tcfg, base);
    if (tcfg == 2 ? (cg.I != 64 || cg.nthreads != 128)
                  : (cg.I != 128 || cg.nthreads != 256)) {
        return false;
    }
    if (cg.fallback || cg.stream_k) return false;
    if (cg.K_vram <= 0 || K % cg.K_vram != 0) return false;

    const int stride = ggml_cuda_mmq_get_sram_stride(cg.sram_layout);
    if (stride <= 0) return false;
    const int nbs =
        4 * fused_proj_residual_norm_mmq_ints(cg.I, cg.nthreads, stride);
    if (size_t(nbs) > size_t(props.smpbo)) return false;

    int reduce = 0;
    switch (sonicboom::planner::device_reduce_mode()) {
        case sonicboom::compiler::ReduceMode::Df32: reduce = 1; break;
        case sonicboom::compiler::ReduceMode::F32:  reduce = 2; break;
        default:                                    reduce = 0; break;
    }

    FusedProjResidualNormMmqArgs args;
    args.w = static_cast<const char *>(weights);
    args.y = static_cast<const int *>(y_q8);
    args.y_out = y_out;
    args.yq_out = yq_out;
    args.bias = bias;
    args.residual = residual;
    args.norm_w = norm_weight;
    args.type = gtype;
    args.M = int(M);
    args.K = int(K);
    args.reduce = reduce;
    args.eps = eps;
    args.smem_ints = nbs / 4;

    const dim3 grid(unsigned(M / cg.I), 1, 1);
    const dim3 block(32, unsigned(cg.nthreads / 32), 1);
#define BOOM_LAUNCH_FUSED_PROJ(DSV, CFGV)                                   \
    do {                                                                    \
        BOOM_NOTE_LAUNCH_TP(                                                \
            "fused_proj_residual_norm_mmq_q8_1_kernel",                     \
            ::sonicboom::planner::plan_detail::tp_label({{"ds", norm_ds}}), \
            grid, block, nbs, stream);                                      \
        if (!ensure_dynamic_smem(                                           \
                reinterpret_cast<const void *>(                             \
                    fused_proj_residual_norm_mmq_kernel<DSV, CFGV>),        \
                nbs)) {                                                     \
            return false;                                                   \
        }                                                                   \
        fused_proj_residual_norm_mmq_kernel<DSV, CFGV>                      \
            <<<grid, block, nbs, stream>>>(args);                           \
    } while (0)
    if (tcfg == 2) {
        if (norm_ds == 1) BOOM_LAUNCH_FUSED_PROJ(1, 2);
        else if (norm_ds == 2) BOOM_LAUNCH_FUSED_PROJ(2, 2);
        else BOOM_LAUNCH_FUSED_PROJ(0, 2);
    } else {
        if (norm_ds == 1) BOOM_LAUNCH_FUSED_PROJ(1, 6);
        else if (norm_ds == 2) BOOM_LAUNCH_FUSED_PROJ(2, 6);
        else BOOM_LAUNCH_FUSED_PROJ(0, 6);
    }
#undef BOOM_LAUNCH_FUSED_PROJ
    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool mmq_up_j_allowed(MmqUpType type, int64_t M, int J) {
    const ggml_type gtype = to_ggml_type(type);
    if (gtype == GGML_TYPE_COUNT || M <= 0) {
        return false;
    }
    if (J < 8 || J > 128 || J % 8 != 0) {
        return false;
    }
    const boom_cuda_props props = get_props();
    const bool fallback = M % 128 != 0;
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(gtype, J, fallback, props.cc);
    return config.type != GGML_TYPE_COUNT &&
           mmq_get_nbytes_shared(config, props.cc) <= size_t(props.smpbo);
}

int mmq_up_selected_j(MmqUpType type, int64_t M, int64_t n) {
    const ggml_type gtype = to_ggml_type(type);
    if (gtype == GGML_TYPE_COUNT || M <= 0 || n <= 0) {
        return 0;
    }
    return pick_J(gtype, M % 128 != 0, n, get_props());
}

int mmq_up_cfg_count() {
    return MMQ_CFG_COUNT;
}

bool mmq_up_cfg_neutral(MmqUpType type, int cfg) {
    // Filled from test_mmq_cfg_neutral: a candidate is listed only when it
    // reproduces the table's output bit for bit for this type at every tested
    // shape and n <= 16.  Config 2 (I = 64, 128 threads) passed for every
    // type; configs 1, 3, 4 and 5 do not match the MMA warp row mapping
    // (mmq_cfg_rows_fit), so they were never launched and are not listed.
    static const bool neutral[7][MMQ_CFG_COUNT] = {
        /* Q3_K */ {true, false, true, false, false, false, true},
        /* Q4_K */ {true, false, true, false, false, false, true},
        /* Q5_K */ {true, false, true, false, false, false, true},
        /* Q6_K */ {true, false, true, false, false, false, true},
        /* Q5_0 */ {true, false, true, false, false, false, true},
        /* Q8_0 */ {true, false, true, false, false, false, true},
        /* Q4_0 */ {true, false, false, false, false, false, false},
    };
    const int row = static_cast<int>(type);
    if (row < 0 || row >= 7 || cfg < 0 || cfg >= MMQ_CFG_COUNT) {
        return false;
    }
    return neutral[row][cfg];
}

// The MMA path maps one rows_per_warp-row minitile to each warp; with
// occupancy 1 the tile width must be exactly nthreads/warp_size minitiles,
// otherwise part of the tile is never computed (or the tile overruns the
// shared-memory buffer).  The same test the launcher applies.
static bool mmq_cfg_rows_fit(int I, int nthreads, int J, int warp_size) {
    if (warp_size <= 0) return false;
    const int rows_per_warp = (J >= 48 && J % 16 == 0) ? 32 : 16;
    return I * warp_size == nthreads * rows_per_warp;
}

bool mmq_up_cfg_allowed(MmqUpType type, int64_t M, int J, int cfg) {
    const ggml_type gtype = to_ggml_type(type);
    if (gtype == GGML_TYPE_COUNT || M <= 0 || J < 8 || J > 128 || J % 8 != 0) {
        return false;
    }
    if (cfg < 0 || cfg >= MMQ_CFG_COUNT || (cfg != 0 && J != 8 && J != 16)) {
        return false;
    }
    if (!mmq_up_cfg_neutral(type, cfg)) {
        return false;
    }
    const boom_cuda_props props = get_props();
    const bool fallback = M % 128 != 0;
    const ggml_cuda_mmq_config base = ggml_cuda_mmq_get_config_base(gtype, J, fallback, props.cc);
    if (base.type == GGML_TYPE_COUNT) {
        return false;
    }
    const ggml_cuda_mmq_config config = mmq_apply_cfg(cfg, base);
    return mmq_get_nbytes_shared(config, props.cc) <= size_t(props.smpbo) &&
           (cfg == 0 || mmq_cfg_rows_fit(config.I, config.nthreads, J,
                                         props.warp_size));
}

void mmq_up_cfg_dims(MmqUpType type, int64_t M, int J, int cfg, int * I, int * nthreads) {
    const ggml_type gtype = to_ggml_type(type);
    const boom_cuda_props props = get_props();
    const bool fallback = M % 128 != 0;
    const ggml_cuda_mmq_config config = mmq_apply_cfg(cfg, ggml_cuda_mmq_get_config_base(gtype, J, fallback, props.cc));
    if (I) *I = config.I;
    if (nthreads) *nthreads = config.nthreads;
}

namespace {

// ---------------------------------------------------------------------------
// Warm-up measurement of the small-n split-K count and tile configuration.
// ---------------------------------------------------------------------------

// The row count a verify step (n = k+1 <= 16) can carry that runs the wide
// tile: the narrow tile (J = 8) is measured at the decode row count, n = 1.
constexpr int kMmqTuneNarrowN = 1;
constexpr int kMmqTuneWideN   = 16;
// The split-count measurement probes n = 1, 8 and 512 on the same synthetic
// buffers, so they are sized for the widest probe.
constexpr int kMmqTuneMaxN = 512;
// (I, nthreads) = (64, 256) and (128, 256).
constexpr int kMmqTuneCfgsReduced[]   = {5, 6};
constexpr double kMmqTuneBudgetS = 1.5;
constexpr int kMmqTuneTimed = 7;
constexpr int kMmqTuneWarm  = 3;

// Byte size of one GGUF block and the element count it covers.
void mmq_block_meta(MmqUpType type, int * qk, int * bytes) {
    switch (type) {
        case MmqUpType::Q3_K: *qk = 256; *bytes = 110; break;
        case MmqUpType::Q4_K: *qk = 256; *bytes = 144; break;
        case MmqUpType::Q5_K: *qk = 256; *bytes = 176; break;
        case MmqUpType::Q6_K: *qk = 256; *bytes = 210; break;
        case MmqUpType::Q5_0: *qk = 32;  *bytes = 22;  break;
        case MmqUpType::Q8_0: *qk = 32;  *bytes = 34;  break;
        case MmqUpType::Q4_0: *qk = 32;  *bytes = 18;  break;
    }
}

const char * mmq_type_name(MmqUpType type) {
    switch (type) {
        case MmqUpType::Q3_K: return "q3_K";
        case MmqUpType::Q4_K: return "q4_K";
        case MmqUpType::Q5_K: return "q5_K";
        case MmqUpType::Q6_K: return "q6_K";
        case MmqUpType::Q5_0: return "q5_0";
        case MmqUpType::Q8_0: return "q8_0";
        case MmqUpType::Q4_0: return "q4_0";
    }
    return "unknown";
}

std::string mmq_pin_key(MmqUpType type, int64_t M, int64_t K) {
    return std::string(mmq_type_name(type)) + "|" + std::to_string(M) + "x" +
           std::to_string(K);
}

int mmq_build_hash(std::string_view build_id) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : build_id) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return int(static_cast<uint32_t>(h ^ (h >> 32)));
}

std::mutex g_mmq_pin_mutex;
std::map<std::string, MmqUpPin> g_mmq_pin;

struct MmqTuneShape {
    MmqUpType type;
    int64_t rows;
    int64_t cols;
};

struct MmqTuneBuffers {
    void * dw = nullptr;
    float * dx = nullptr;
    int32_t * dyq8 = nullptr;
    float * dout = nullptr;
};

void mmq_tune_free(MmqTuneBuffers & b) {
    if (b.dout) cudaFree(b.dout);
    if (b.dyq8) cudaFree(b.dyq8);
    if (b.dx) cudaFree(b.dx);
    if (b.dw) cudaFree(b.dw);
    b = {};
}

bool mmq_tune_alloc(const MmqTuneShape & s, MmqTuneBuffers & b) {
    int qk = 0, bytes = 0;
    mmq_block_meta(s.type, &qk, &bytes);
    const size_t wbytes = size_t(s.rows) * size_t(s.cols / qk) * size_t(bytes) +
                          kMmqWeightTailPad;
    const size_t xbytes = size_t(kMmqTuneMaxN) * size_t(s.cols) * sizeof(float);
    // Whole 256-value K-iterations: an odd 128-value plane count gets one
    // trailing (zeroed) plane, exactly as mmq_q8_blocks sizes the production
    // activation buffer. The trailing I blocks are the J_max over-read guard.
    const int64_t planes128 = s.cols / 128;
    const size_t planes = size_t(planes128 + (planes128 & 1));
    const size_t yblocks = planes * size_t(kMmqTuneMaxN) + 128;
    const size_t ybytes = yblocks * sizeof(int) * 36;  // block_q8_1_mmq
    const size_t obytes = size_t(s.rows) * size_t(kMmqTuneMaxN) * sizeof(float);
    if (!mmq_probe_alloc(&b.dw, wbytes)) return false;
    if (!mmq_probe_alloc(&b.dx, xbytes)) { mmq_tune_free(b); return false; }
    if (!mmq_probe_alloc(&b.dyq8, ybytes)) { mmq_tune_free(b); return false; }
    if (!mmq_probe_alloc(&b.dout, obytes)) { mmq_tune_free(b); return false; }
    cudaMemset(b.dw, 0, wbytes);  // includes the zeroed over-read tail
    cudaMemset(b.dx, 0, xbytes);
    cudaMemset(b.dyq8, 0, ybytes);
    return true;
}

// Median of the timed launches, after the untimed warm-ups.
double mmq_tune_time(const MmqTuneShape & s, const MmqTuneBuffers & b, int n,
                     int cfg, int split_k) {
    for (int i = 0; i < kMmqTuneWarm; ++i) {
        mmq_up_matmul(b.dw, s.type, b.dyq8, b.dout, s.rows, s.cols, n,
                      nullptr, cfg, split_k);
    }
    cudaEvent_t begin = nullptr, end = nullptr;
    if (cudaEventCreate(&begin) != cudaSuccess) return -1.0;
    if (cudaEventCreate(&end) != cudaSuccess) {
        cudaEventDestroy(begin);
        return -1.0;
    }
    double times[kMmqTuneTimed];
    int valid = 0;
    for (int i = 0; i < kMmqTuneTimed; ++i) {
        times[i] = 0.0;
        if (cudaEventRecord(begin, nullptr) != cudaSuccess) continue;
        const bool ok = mmq_up_matmul(b.dw, s.type, b.dyq8, b.dout, s.rows,
                                      s.cols, n, nullptr, cfg, split_k);
        if (cudaEventRecord(end, nullptr) != cudaSuccess) continue;
        if (cudaEventSynchronize(end) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        float ms = 0.0f;
        if (!ok || cudaEventElapsedTime(&ms, begin, end) != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        times[valid++] = double(ms);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    if (valid == 0) return -1.0;
    std::sort(times, times + valid);
    return ::sonicboom::tune::jitter_measured_ms(times[valid / 2]);
}

// One shape's sweep: the tile configuration priced at the decode row count
// (the narrow tile) and at the widest verify row count (the wide tile). The
// split count is pinned to 1 for every shape.
struct MmqTuneResult {
    double narrow[MMQ_CFG_COUNT] = {};
    double wide[MMQ_CFG_COUNT] = {};
    bool have_narrow[MMQ_CFG_COUNT] = {};
    bool have_wide[MMQ_CFG_COUNT] = {};
};

// The configurations worth timing for this shape: any that is neutral, fits
// the device, and has a table entry at the tile width it would be launched
// with.  The reduced set keeps the two (I, nthreads) pairs of the budget
// fallback.
int mmq_tune_cfgs(const MmqTuneShape & s, int J, bool reduced, int * out) {
    int count = 0;
    for (int c = 0; c < MMQ_CFG_COUNT; ++c) {
        if (reduced) {
            bool listed = false;
            for (int rc : kMmqTuneCfgsReduced) listed = listed || rc == c;
            if (!listed) continue;
        }
        if (mmq_up_cfg_allowed(s.type, s.rows, J, c)) out[count++] = c;
    }
    return count;
}

MmqTuneResult mmq_tune_sweep(const MmqTuneShape & s, const MmqTuneBuffers & b,
                             bool reduced) {
    MmqTuneResult r;
    int cfgs8[MMQ_CFG_COUNT], cfgs16[MMQ_CFG_COUNT];
    const int n8 = mmq_tune_cfgs(s, 8, reduced, cfgs8);
    const int n16 = mmq_tune_cfgs(s, 16, reduced, cfgs16);
    for (int ci = 0; ci < n8; ++ci) {
        const int cfg = cfgs8[ci];
        const double ms = mmq_tune_time(s, b, kMmqTuneNarrowN, cfg, 1);
        if (ms < 0.0) continue;
        r.narrow[cfg] = ms;
        r.have_narrow[cfg] = true;
    }
    for (int ci = 0; ci < n16; ++ci) {
        const int cfg = cfgs16[ci];
        const double ms = mmq_tune_time(s, b, kMmqTuneWideN, cfg, 1);
        if (ms < 0.0) continue;
        r.wide[cfg] = ms;
        r.have_wide[cfg] = true;
    }
    return r;
}

int mmq_pick_cfg(const MmqTuneResult & r, int J, const int * cfgs, int ncfgs) {
    int best = -1;
    double best_ms = 0.0;
    for (int ci = 0; ci < ncfgs; ++ci) {
        const int cfg = cfgs[ci];
        const bool have = J == 8 ? r.have_narrow[cfg] : r.have_wide[cfg];
        if (!have) continue;
        const double ms = J == 8 ? r.narrow[cfg] : r.wide[cfg];
        if (best < 0 || ms < best_ms) {
            best = cfg;
            best_ms = ms;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Split-K counts.  The candidates are 1 (single pass), 2 and 4; a candidate
// whose partial buffer at the widest measured column count would exceed 32 MB
// is not a candidate for that shape.  The choice minimizes the sum of the cost
// ratios at n = 1, 8 and 512; a candidate within 2% of the minimum keeps the
// smaller count.
// ---------------------------------------------------------------------------

constexpr int kMmqSplitCandidates[] = {1, 2, 4};
constexpr int kMmqSplitCandidateCount = 3;
constexpr int kMmqSplitProbeN[] = {1, 8, 512};
constexpr int kMmqSplitProbeCount = 3;
constexpr int64_t kMmqSplitMaxScratch = int64_t(32) << 20;
// A larger candidate must beat the incumbent by more than 2% to displace it.
constexpr double kMmqSplitMinGain = 0.98;

bool mmq_split_candidate(int64_t rows, int split_k) {
    return split_k <= 1 ||
           double(split_k) * double(kMmqSplitProbeN[2]) * double(rows) *
                   sizeof(float) <=
               double(kMmqSplitMaxScratch);
}

const char * mmq_split_name(int split_k) {
    return split_k == 1 ? "1" : (split_k == 2 ? "2" : (split_k == 4 ? "4" : "?"));
}

// The smallest candidate whose cost is within the tie window of the minimum.
int mmq_split_choose(const double * cost, const bool * have) {
    int chosen = 0;
    if (!have[0]) {
        return chosen;
    }
    double best = cost[0];
    for (int ci = 1; ci < kMmqSplitCandidateCount; ++ci) {
        if (!have[ci]) continue;
        if (cost[ci] < best * kMmqSplitMinGain) {
            best = cost[ci];
            chosen = ci;
        }
    }
    return chosen;
}

// The pinned choice for one shape: the tile configuration at n = 1 (J = 8) and
// at n = 16 (J = 16) from the configuration sweep, then the split count whose
// t(1) + t(8) + t(512) cost ratio sum is the minimum.  A candidate within 2% of
// the minimum keeps the smaller split count; candidates whose partial buffer at
// n = 512 would exceed 32 MB are not considered.
MmqUpPin mmq_pin_measure(const MmqTuneShape & s, const MmqTuneBuffers & b,
                         bool reduced) {
    int cfgs8[MMQ_CFG_COUNT], cfgs16[MMQ_CFG_COUNT];
    const int n8 = mmq_tune_cfgs(s, 8, reduced, cfgs8);
    const int n16 = mmq_tune_cfgs(s, 16, reduced, cfgs16);
    const MmqTuneResult r = mmq_tune_sweep(s, b, reduced);
    MmqUpPin pin;
    const int c8 = mmq_pick_cfg(r, 8, cfgs8, n8);
    if (c8 < 0) return pin;  // nothing measured: keep the defaults
    pin.cfg_j8 = c8;
    const int c16 = mmq_pick_cfg(r, 16, cfgs16, n16);
    pin.cfg_j16 = c16 >= 0 ? c16 : pin.cfg_j8;

    double t[kMmqSplitCandidateCount][kMmqSplitProbeCount] = {};
    bool have[kMmqSplitCandidateCount] = {};
    double cost[kMmqSplitCandidateCount] = {};
    for (int ci = 0; ci < kMmqSplitCandidateCount; ++ci) {
        const int S = kMmqSplitCandidates[ci];
        if (!mmq_split_candidate(s.rows, S)) continue;
        bool ok = true;
        for (int pi = 0; pi < kMmqSplitProbeCount && ok; ++pi) {
            const int nprobe = kMmqSplitProbeN[pi];
            const int cfg = nprobe <= 8 ? pin.cfg_j8 : pin.cfg_j16;
            t[ci][pi] = mmq_tune_time(s, b, nprobe, cfg, S);
            ok = t[ci][pi] >= 0.0;
        }
        have[ci] = ok;
        if (ok) {
            for (int pi = 0; pi < kMmqSplitProbeCount; ++pi) {
                if (t[0][pi] <= 0.0) {
                    have[ci] = false;
                    break;
                }
                cost[ci] += t[ci][pi] / t[0][pi];
            }
        }
    }
    pin.split_k = kMmqSplitCandidates[mmq_split_choose(cost, have)];
    if (std::getenv("SONICBOOM_MMQ_TUNE_VERBOSE") != nullptr) {
        std::fprintf(stderr,
                     "mmq-pick %s %lldx%lld S=%d cfg8=%d cfg16=%d "
                     "t1=%.4f t16=%.4f",
                     mmq_type_name(s.type), (long long)s.rows,
                     (long long)s.cols, pin.split_k, pin.cfg_j8, pin.cfg_j16,
                     r.narrow[pin.cfg_j8], r.wide[pin.cfg_j16]);
        for (int ci = 0; ci < kMmqSplitCandidateCount; ++ci) {
            if (!have[ci]) continue;
            std::fprintf(stderr, " S=%s:%.3f/%.3f/%.3f=>%.3f",
                         mmq_split_name(kMmqSplitCandidates[ci]), t[ci][0],
                         t[ci][1], t[ci][2], cost[ci]);
        }
        std::fprintf(stderr, "\n");
    }
    return pin;
}

// The numerics-neutral half of the pin: the tile configuration sweep only.
// Fixed-numerics mode uses it because the split count then comes from the
// shipped canonical table and must never be chosen by timing; only the
// configuration, whose every candidate writes the same bytes, may be timed.
MmqUpPin mmq_pin_measure_cfg(const MmqTuneShape & s, const MmqTuneBuffers & b,
                             bool reduced) {
    int cfgs8[MMQ_CFG_COUNT], cfgs16[MMQ_CFG_COUNT];
    const int n8 = mmq_tune_cfgs(s, 8, reduced, cfgs8);
    const int n16 = mmq_tune_cfgs(s, 16, reduced, cfgs16);
    const MmqTuneResult r = mmq_tune_sweep(s, b, reduced);
    MmqUpPin pin;
    const int c8 = mmq_pick_cfg(r, 8, cfgs8, n8);
    if (c8 < 0) return pin;  // nothing measured: keep the defaults
    pin.cfg_j8 = c8;
    const int c16 = mmq_pick_cfg(r, 16, cfgs16, n16);
    pin.cfg_j16 = c16 >= 0 ? c16 : pin.cfg_j8;
    return pin;
}

std::string mmq_splitk_key(const MmqTuneShape & s) {
    return "mmq-splitk|" + mmq_pin_key(s.type, s.rows, s.cols);
}

std::string mmq_cfg_key(const MmqTuneShape & s, int J) {
    return "mmq-cfg|" + mmq_pin_key(s.type, s.rows, s.cols) + "|J=" +
           std::to_string(J);
}

// A stored choice is usable only when all three records are present, carry
// this build's fingerprint, and still pass the neutrality/device filters.
bool mmq_pin_from_cache(const MmqTuneShape & s, int build_key, MmqUpPin * pin) {
    if (!tune::enabled() || build_key == 0) return false;
    const auto rec = tune::lookup("mmq-splitk", mmq_splitk_key(s), build_key,
                                  __builtin_FUNCTION());
    const auto si = rec.find("S");
    const auto ki = rec.find("k");
    if (si == rec.end() || ki == rec.end() || ki->second != build_key) {
        return false;
    }
    // Only the three candidates are valid split counts.
    const int S = si->second;
    if (S != 1 && S != 2 && S != 4) return false;
    int cfg[2] = {0, 0};
    for (int jj = 0; jj < 2; ++jj) {
        const int J = jj == 0 ? 8 : 16;
        const auto crec = tune::lookup("mmq-cfg", mmq_cfg_key(s, J), build_key,
                                       __builtin_FUNCTION());
        const auto ci = crec.find("cfg");
        const auto ck = crec.find("k");
        if (ci == crec.end() || ck == crec.end() || ck->second != build_key) {
            return false;
        }
        if (!mmq_up_cfg_allowed(s.type, s.rows, J, ci->second)) return false;
        cfg[jj] = ci->second;
    }
    pin->split_k = S;
    pin->cfg_j8 = cfg[0];
    pin->cfg_j16 = cfg[1];
    return true;
}

// The neutral half of the pin, read from this build's cache: the two tile
// configurations. Fixed-numerics mode reads only these (the split count comes
// from the shipped table), so a stale or foreign split record can never enter
// the decision.
bool mmq_cfg_from_cache(const MmqTuneShape & s, int build_key, MmqUpPin * pin) {
    if (!tune::enabled() || build_key == 0) return false;
    int cfg[2] = {0, 0};
    for (int jj = 0; jj < 2; ++jj) {
        const int J = jj == 0 ? 8 : 16;
        const auto crec = tune::lookup("mmq-cfg", mmq_cfg_key(s, J), build_key,
                                       __builtin_FUNCTION());
        const auto ci = crec.find("cfg");
        const auto ck = crec.find("k");
        if (ci == crec.end() || ck == crec.end() || ck->second != build_key) {
            return false;
        }
        if (!mmq_up_cfg_allowed(s.type, s.rows, J, ci->second)) return false;
        cfg[jj] = ci->second;
    }
    pin->cfg_j8 = cfg[0];
    pin->cfg_j16 = cfg[1];
    return true;
}

void mmq_pin_store(const MmqTuneShape & s, const MmqUpPin & pin,
                   int build_key) {
    if (!tune::enabled() || build_key == 0) return;
    tune::store("mmq-splitk", mmq_splitk_key(s),
                {{"S", pin.split_k}, {"k", build_key}});
    tune::store("mmq-cfg", mmq_cfg_key(s, 8),
                {{"cfg", pin.cfg_j8}, {"k", build_key}});
    tune::store("mmq-cfg", mmq_cfg_key(s, 16),
                {{"cfg", pin.cfg_j16}, {"k", build_key}});
}

// --- sibling groups --------------------------------------------------------

std::mutex g_mmq_group_pin_mutex;
std::map<std::string, int> g_mmq_group_pin;

std::string mmq_group_key(const MmqUpType * types, const int64_t * rows,
                          int n_members, int64_t cols) {
    std::string k;
    for (int i = 0; i < n_members; ++i) {
        if (i) k += ",";
        k += mmq_type_name(types[i]);
    }
    k += "|";
    for (int i = 0; i < n_members; ++i) {
        if (i) k += ",";
        k += std::to_string(rows[i]);
    }
    k += "x" + std::to_string(cols);
    return k;
}

std::string mmq_group_splitk_key(const MmqUpType * types, const int64_t * rows,
                                 int n_members, int64_t cols) {
    return "mmq-splitk|" + mmq_group_key(types, rows, n_members, cols);
}

// --- grouped vs separate dispatch ------------------------------------------
//
// One group launch replaces the members' separate launches. At some column
// counts the separate launches win: each member then runs its per-shape tile
// configuration and the smaller grids overlap better. The choice cannot change
// an output value: the separate path runs every member at the group's split
// count — the same contiguous K slices, summed in the same ascending order —
// so both paths write bit-identical columns. It is therefore timed once per
// build in two column-count buckets (n <= 16 for decode and verify, n > 16 for
// prefill) and read by the runtime afterwards.

constexpr int64_t kMmqGroupSmallMaxN = 16;
constexpr int kMmqGroupSmallProbe[] = {1, 8, 16};
constexpr int kMmqGroupSmallProbeCount = 3;
// One prefill microbatch: the column count the split-K probes already time.
constexpr int kMmqGroupLargeProbe = kMmqSplitProbeN[2];

std::mutex g_mmq_group_use_mutex;
std::map<std::string, bool> g_mmq_group_use;

std::string mmq_group_use_key(const MmqUpType * types, const int64_t * rows,
                              int n_members, int64_t cols, bool small) {
    return "mmq-group|" + mmq_group_key(types, rows, n_members, cols) + "|" +
           (small ? "small" : "large");
}

// The key patterns of the three tables above, for the build fingerprint. The
// shared split count and the group policy are numerics-neutral by their own
// comments; the per-shape split count is not.
[[maybe_unused]] const bool mmq_key_patterns_registered = [] {
    ::sonicboom::tune::register_key_pattern(
        {"mmq-splitk.json", "mmq-splitk|<type>|<rows>x<cols>", true});
    ::sonicboom::tune::register_key_pattern(
        {"mmq-cfg.json", "mmq-cfg|<type>|<rows>x<cols>|J=<8|16>", false});
    ::sonicboom::tune::register_key_pattern(
        {"mmq-group.json", "mmq-group|<types>|<rows>x<cols>|<small|large>",
         false});
    return true;
}();

// SONICBOOM_MMQ_GROUP: "0" runs the members separately, "1" runs the group,
// any other value (or no value) leaves the choice to the measured table.
int mmq_group_env() {
    const char * e = std::getenv("SONICBOOM_MMQ_GROUP");
    if (e == nullptr) return -1;
    if (std::strcmp(e, "0") == 0) return 0;
    if (std::strcmp(e, "1") == 0) return 1;
    return -1;
}


struct MmqGroupTuneBuffers {
    void *  dw[3] = {};
    float * dout[3] = {};
    int32_t * dyq8 = nullptr;
};

void mmq_group_tune_free(MmqGroupTuneBuffers & b) {
    for (int k = 0; k < 3; ++k) {
        if (b.dout[k]) cudaFree(b.dout[k]);
        if (b.dw[k]) cudaFree(b.dw[k]);
    }
    if (b.dyq8) cudaFree(b.dyq8);
    b = {};
}

bool mmq_group_tune_alloc(const MmqUpType * types, const int64_t * rows,
                          int n_members, int64_t cols,
                          MmqGroupTuneBuffers & b) {
    const int64_t planes = cols / 128 + ((cols / 128) & 1);
    const size_t yblocks = size_t(planes) * size_t(kMmqSplitProbeN[2]) + 128;
    const size_t ybytes = yblocks * sizeof(int) * 36;  // block_q8_1_mmq
    if (!mmq_probe_alloc(&b.dyq8, ybytes)) {
        mmq_group_tune_free(b);
        return false;
    }
    cudaMemset(b.dyq8, 0, ybytes);
    for (int k = 0; k < n_members; ++k) {
        int qk = 0, bytes = 0;
        mmq_block_meta(types[k], &qk, &bytes);
        const size_t wbytes = size_t(rows[k]) * size_t(cols / qk) * size_t(bytes) +
                              kMmqWeightTailPad;
        const size_t obytes = size_t(rows[k]) * size_t(kMmqSplitProbeN[2]) *
                              sizeof(float);
        if (!mmq_probe_alloc(&b.dw[k], wbytes) ||
            !mmq_probe_alloc(&b.dout[k], obytes)) {
            mmq_group_tune_free(b);
            return false;
        }
        cudaMemset(b.dw[k], 0, wbytes);  // includes the zeroed over-read tail
    }
    return true;
}

sonicboom::quant::cuda::MmqGroupArgs mmq_group_tune_args(
        const MmqGroupTuneBuffers & b, const MmqUpType * types,
        const int64_t * rows, int n_members, int64_t cols, int n) {
    sonicboom::quant::cuda::MmqGroupArgs a{};
    a.n_members = n_members;
    a.ncols_dst = n;
    a.ncols_y = n;
    for (int k = 0; k < n_members; ++k) {
        int qk = 0, bytes = 0;
        mmq_block_meta(types[k], &qk, &bytes);
        auto & m = a.m[k];
        m.x = b.dw[k];
        m.y = b.dyq8;
        m.dst = b.dout[k];
        m.bias = nullptr;
        m.add = nullptr;
        m.nrows = int(rows[k]);
        m.stride_col_dst = int(rows[k]);
        m.blocks_per_row = int(cols / qk);
        m.stride_row_x = m.blocks_per_row;
    }
    return a;
}

// Median of the members' separate launches at the group's split count, each at
// its own pinned tile configuration — the sequence the plan issues when the
// group is not used — timed as one unit (3 warm-ups, 7 repetitions).
double mmq_group_sep_time(const MmqUpType * types, const int64_t * rows,
                          const MmqGroupTuneBuffers & b, int n_members,
                          int64_t cols, int n, int split_k) {
    const auto launch = [&] {
        for (int k = 0; k < n_members; ++k) {
            const MmqUpPin pin = mmq_up_pin_for(types[k], rows[k], cols);
            const int cfg = n <= 8 ? pin.cfg_j8 : pin.cfg_j16;
            if (!mmq_up_matmul(b.dw[k], types[k], b.dyq8, b.dout[k], rows[k],
                               cols, n, nullptr, cfg, split_k)) {
                return false;
            }
        }
        return true;
    };
    for (int i = 0; i < kMmqTuneWarm; ++i) {
        (void)launch();
    }
    cudaEvent_t begin = nullptr, end = nullptr;
    if (cudaEventCreate(&begin) != cudaSuccess) return -1.0;
    if (cudaEventCreate(&end) != cudaSuccess) {
        cudaEventDestroy(begin);
        return -1.0;
    }
    double times[kMmqTuneTimed];
    int valid = 0;
    for (int i = 0; i < kMmqTuneTimed; ++i) {
        times[i] = 0.0;
        if (cudaEventRecord(begin, nullptr) != cudaSuccess) continue;
        const bool ok = launch();
        if (cudaEventRecord(end, nullptr) != cudaSuccess) continue;
        if (cudaEventSynchronize(end) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        float ms = 0.0f;
        if (!ok || cudaEventElapsedTime(&ms, begin, end) != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        times[valid++] = double(ms);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    if (valid == 0) return -1.0;
    std::sort(times, times + valid);
    return ::sonicboom::tune::jitter_measured_ms(times[valid / 2]);
}

// Median of the timed group launches (3 warm-ups, 7 timings).
double mmq_group_tune_time(const boom_cuda_props & props, const MmqUpType * types,
                           const MmqGroupTuneBuffers & b, const int64_t * rows,
                           int n_members, int64_t cols, int n, int split_k) {
    const auto args = mmq_group_tune_args(b, types, rows, n_members, cols, n);
    const int cfg = group_cfg_for(n);
    const auto launch = [&] {
        return group_dispatch(props, args, types, split_k, nullptr,
                              /*warm=*/false, cfg);
    };
    for (int i = 0; i < kMmqTuneWarm; ++i) {
        (void)launch();
    }
    cudaEvent_t begin = nullptr, end = nullptr;
    if (cudaEventCreate(&begin) != cudaSuccess) return -1.0;
    if (cudaEventCreate(&end) != cudaSuccess) {
        cudaEventDestroy(begin);
        return -1.0;
    }
    double times[kMmqTuneTimed];
    int valid = 0;
    for (int i = 0; i < kMmqTuneTimed; ++i) {
        times[i] = 0.0;
        if (cudaEventRecord(begin, nullptr) != cudaSuccess) continue;
        const bool ok = launch();
        if (cudaEventRecord(end, nullptr) != cudaSuccess) continue;
        if (cudaEventSynchronize(end) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        float ms = 0.0f;
        if (!ok || cudaEventElapsedTime(&ms, begin, end) != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        times[valid++] = double(ms);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    if (valid == 0) return -1.0;
    std::sort(times, times + valid);
    return ::sonicboom::tune::jitter_measured_ms(times[valid / 2]);
}

}  // namespace

MmqUpPin mmq_up_pin_for(MmqUpType type, int64_t M, int64_t K) {
    std::lock_guard<std::mutex> lock(g_mmq_pin_mutex);
    const auto it = g_mmq_pin.find(mmq_pin_key(type, M, K));
    return it != g_mmq_pin.end() ? it->second : MmqUpPin{};
}

void mmq_up_pin_set_for_test(MmqUpType type, int64_t M, int64_t K,
                             MmqUpPin pin) {
    std::lock_guard<std::mutex> lock(g_mmq_pin_mutex);
    g_mmq_pin[mmq_pin_key(type, M, K)] = pin;
}

void mmq_up_warm(const QuantizedTensor * const * weights, size_t count,
                 const char * build_id) {
    if (!weights || count == 0) return;
    // Grant the fused mega-kernels' shared-memory size before any graph
    // capture, even when the debug config skips the tuning below.
    fused_gate_up_act_mmq_grant();
    fused_proj_residual_norm_mmq_grant();
    // The debug pin fixes the configuration, so there is nothing to choose.
    if (std::getenv("SONICBOOM_MMQ_CFG") != nullptr) return;
    const int build_key =
        (build_id && *build_id) ? mmq_build_hash(build_id) : 0;

    // Distinct projection shapes, largest first: when the load budget runs
    // out, the shapes that dominate a decode step are the ones already
    // priced.  Shapes the matmul cannot take (K not a multiple of 128) are
    // not candidates.
    std::vector<MmqTuneShape> shapes;
    for (size_t i = 0; i < count; ++i) {
        const QuantizedTensor * w = weights[i];
        if (!w || !w->valid() || w->dims().size() != 2) continue;
        const int64_t cols = int64_t(w->dims()[0]);
        const int64_t rows = int64_t(w->dims()[1]);
        if (cols % 128 != 0 || rows <= 0) continue;
        const std::optional<MmqUpType> type = [&]() -> std::optional<MmqUpType> {
            switch (w->type()) {
                case QuantType::Q3_K: return MmqUpType::Q3_K;
                case QuantType::Q4_K: return MmqUpType::Q4_K;
                case QuantType::Q5_K: return MmqUpType::Q5_K;
                case QuantType::Q6_K: return MmqUpType::Q6_K;
                case QuantType::Q5_0: return MmqUpType::Q5_0;
                case QuantType::Q8_0: return MmqUpType::Q8_0;
                case QuantType::Q4_0: return MmqUpType::Q4_0;
                case QuantType::IQ3_XXS:
                case QuantType::IQ3_S:
                case QuantType::IQ2_S:
                case QuantType::IQ4_NL:
                    return std::nullopt;
            }
            return std::nullopt;
        }();
        if (!type) continue;
        bool seen = false;
        for (const MmqTuneShape & s : shapes) {
            if (s.type == *type && s.rows == rows && s.cols == cols) {
                seen = true;
                break;
            }
        }
        if (!seen) shapes.push_back({*type, rows, cols});
    }
    std::sort(shapes.begin(), shapes.end(),
              [](const MmqTuneShape & a, const MmqTuneShape & b) {
                  return a.rows * a.cols > b.rows * b.cols;
              });

    const auto t0 = std::chrono::steady_clock::now();
    const auto elapsed_s = [&t0] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t0)
            .count();
    };
    bool reduced_mode = false;
    for (const MmqTuneShape & s : shapes) {
        {
            // A shape this process already pinned (a second model load) is
            // resolved; the choice is never remeasured behind the first one.
            std::lock_guard<std::mutex> lock(g_mmq_pin_mutex);
            if (g_mmq_pin.count(mmq_pin_key(s.type, s.rows, s.cols)) != 0)
                continue;
        }
        MmqUpPin pin;
        if (tune::canonical()) {
            // Canonical numerics: one K pass (S = 1). The tile configuration
            // is numerics-neutral and still measured, but only its record is
            // written.
            if (!reduced_mode && elapsed_s() > kMmqTuneBudgetS) {
                reduced_mode = true;
                std::fprintf(stderr,
                             "mmq_up_warm: %.2fs load budget reached; "
                             "measuring the remaining shapes with the reduced "
                             "set (cfgs {5,6})\n",
                             elapsed_s());
            }
            tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 8),
                              std::to_string(build_key), __builtin_FUNCTION());
            tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 16),
                              std::to_string(build_key), __builtin_FUNCTION());
            MmqTuneBuffers b;
            if (mmq_tune_alloc(s, b)) {
                pin = mmq_pin_measure(s, b, reduced_mode);
                mmq_tune_free(b);
            }
            pin.split_k = 1;
            if (tune::enabled() && build_key != 0) {
                tune::store("mmq-cfg", mmq_cfg_key(s, 8),
                            {{"cfg", pin.cfg_j8}, {"k", build_key}});
                tune::store("mmq-cfg", mmq_cfg_key(s, 16),
                            {{"cfg", pin.cfg_j16}, {"k", build_key}});
            }
        } else if (tune::numerics_fixed()) {
            // Fixed numerics: the split count is the shipped table's answer
            // for (shape, arch), never a measurement of this process; with no
            // entry the one fixed fallback is a single K pass. Only the
            // numerics-neutral tile configuration is timed, and only when this
            // build has no record for it yet.
            int split = 1;
            if (std::map<std::string, int> rec;
                tune::canonical_record("mmq-splitk", mmq_splitk_key(s), rec)) {
                const auto si = rec.find("S");
                if (si != rec.end() &&
                    (si->second == 1 || si->second == 2 || si->second == 4))
                    split = si->second;
            }
            const bool have_cfg = mmq_cfg_from_cache(s, build_key, &pin);
            if (!have_cfg) {
                if (!reduced_mode && elapsed_s() > kMmqTuneBudgetS) {
                    reduced_mode = true;
                    std::fprintf(stderr,
                                 "mmq_up_warm: %.2fs load budget reached; "
                                 "measuring the remaining shapes with the "
                                 "reduced set (cfgs {5,6})\n",
                                 elapsed_s());
                }
                tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 8),
                                  std::to_string(build_key),
                                  __builtin_FUNCTION());
                tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 16),
                                  std::to_string(build_key),
                                  __builtin_FUNCTION());
                MmqTuneBuffers b;
                if (mmq_tune_alloc(s, b)) {
                    pin = mmq_pin_measure_cfg(s, b, reduced_mode);
                    mmq_tune_free(b);
                }
                if (tune::enabled() && build_key != 0) {
                    tune::store("mmq-cfg", mmq_cfg_key(s, 8),
                                {{"cfg", pin.cfg_j8}, {"k", build_key}});
                    tune::store("mmq-cfg", mmq_cfg_key(s, 16),
                                {{"cfg", pin.cfg_j16}, {"k", build_key}});
                }
            }
            pin.split_k = split;
        } else {
            // Offline mode: the only mode that may time the split candidates.
            // It writes the records the shipped table is generated from.
            const bool cached = mmq_pin_from_cache(s, build_key, &pin);
            if (!cached) {
                if (!reduced_mode && elapsed_s() > kMmqTuneBudgetS) {
                    reduced_mode = true;
                    std::fprintf(stderr,
                                 "mmq_up_warm: %.2fs load budget reached; "
                                 "measuring the remaining shapes with the "
                                 "reduced set (cfgs {5,6})\n",
                                 elapsed_s());
                }
                tune::trace_event("measure", "mmq-splitk", mmq_splitk_key(s),
                                  std::to_string(build_key),
                                  __builtin_FUNCTION());
                tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 8),
                                  std::to_string(build_key),
                                  __builtin_FUNCTION());
                tune::trace_event("measure", "mmq-cfg", mmq_cfg_key(s, 16),
                                  std::to_string(build_key),
                                  __builtin_FUNCTION());
                MmqTuneBuffers b;
                if (mmq_tune_alloc(s, b)) {
                    pin = mmq_pin_measure(s, b, reduced_mode);
                    mmq_tune_free(b);
                }
                // A shape whose probe buffers do not fit keeps the default
                // configuration; the resolution is recorded so the split is a
                // property of the build and not of this process's memory.
                mmq_pin_store(s, pin, build_key);
            }
        }
        std::lock_guard<std::mutex> lock(g_mmq_pin_mutex);
        g_mmq_pin[mmq_pin_key(s.type, s.rows, s.cols)] = pin;
    }
}

int mmq_up_group_split_for(const MmqUpType * types, const int64_t * rows,
                           int n_members, int64_t cols) {
    if (types == nullptr || rows == nullptr || n_members < 2 || n_members > 3) {
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_mmq_group_pin_mutex);
    const auto it = g_mmq_group_pin.find(mmq_group_key(types, rows, n_members, cols));
    return it != g_mmq_group_pin.end() ? it->second : 1;
}

void mmq_up_group_warm_split(const MmqUpType * types, const int64_t * rows,
                             int n_members, int64_t cols, const char * build_id) {
    if (types == nullptr || rows == nullptr || n_members < 2 || n_members > 3) {
        return;
    }
    if (std::getenv("SONICBOOM_MMQ_CFG") != nullptr) return;
    const std::string key = mmq_group_key(types, rows, n_members, cols);
    {
        std::lock_guard<std::mutex> lock(g_mmq_group_pin_mutex);
        if (g_mmq_group_pin.count(key) != 0) return;  // already warmed
    }
    if (tune::canonical() || tune::numerics_fixed()) {
        // Canonical numerics: one K pass (S = 1), no tune record. Fixed
        // numerics: the split count is the shipped table's answer for
        // (group shape, arch), with one K pass when it has none. Neither may
        // time the candidates. The group kernels' shared-memory opt-in is
        // host-side setup, not a choice: run it here as the measuring path
        // does, or the first grouped launch in the group-use resolution fails
        // with an invalid launch argument.
        int split = 1;
        if (!tune::canonical()) {
            if (std::map<std::string, int> rec;
                tune::canonical_record(
                    "mmq-splitk",
                    mmq_group_splitk_key(types, rows, n_members, cols), rec)) {
                const auto si = rec.find("S");
                if (si != rec.end() &&
                    (si->second == 1 || si->second == 2 || si->second == 4))
                    split = si->second;
            }
        }
        const boom_cuda_props props = get_props();
        sonicboom::quant::cuda::MmqGroupArgs warm{};
        warm.n_members = n_members;
        (void)group_dispatch(props, warm, types, split, nullptr, /*warm=*/true);
        std::lock_guard<std::mutex> lock(g_mmq_group_pin_mutex);
        g_mmq_group_pin[key] = split;
        return;
    }

    const int build_key =
        (build_id && *build_id) ? mmq_build_hash(build_id) : 0;
    int split = 1;
    bool cached = false;
    if (tune::enabled() && build_key != 0) {
        const auto rec = tune::lookup(
            "mmq-splitk", mmq_group_splitk_key(types, rows, n_members, cols),
            build_key, __builtin_FUNCTION());
        const auto si = rec.find("S");
        const auto ki = rec.find("k");
        if (si != rec.end() && ki != rec.end() && ki->second == build_key &&
            (si->second == 1 || si->second == 2 || si->second == 4)) {
            split = si->second;
            cached = true;
        }
    }

    if (!cached) {
        tune::trace_event("measure", "mmq-splitk",
                          mmq_group_splitk_key(types, rows, n_members, cols),
                          std::to_string(build_key), __builtin_FUNCTION());
        const boom_cuda_props props = get_props();
        // Raise the group kernels' shared-memory limits before the first timed
        // launch; only the attribute calls matter here.
        {
            sonicboom::quant::cuda::MmqGroupArgs warm{};
            warm.n_members = n_members;
            (void)group_dispatch(props, warm, types, 1, nullptr, /*warm=*/true);
        }
        int64_t total_rows = 0;
        for (int k = 0; k < n_members; ++k) total_rows += rows[k];

        MmqGroupTuneBuffers b;
        double t[kMmqSplitCandidateCount][kMmqSplitProbeCount] = {};
        bool have[kMmqSplitCandidateCount] = {};
        double cost[kMmqSplitCandidateCount] = {};
        if (mmq_group_tune_alloc(types, rows, n_members, cols, b)) {
            for (int ci = 0; ci < kMmqSplitCandidateCount; ++ci) {
                const int S = kMmqSplitCandidates[ci];
                if (!mmq_split_candidate(total_rows, S)) continue;
                bool ok = true;
                for (int pi = 0; pi < kMmqSplitProbeCount && ok; ++pi) {
                    t[ci][pi] = mmq_group_tune_time(props, types, b, rows,
                                                    n_members, cols,
                                                    kMmqSplitProbeN[pi], S);
                    ok = t[ci][pi] >= 0.0;
                }
                have[ci] = ok;
                if (ok) {
                    for (int pi = 0; pi < kMmqSplitProbeCount; ++pi) {
                        if (t[0][pi] <= 0.0) {
                            have[ci] = false;
                            break;
                        }
                        cost[ci] += t[ci][pi] / t[0][pi];
                    }
                }
            }
            mmq_group_tune_free(b);
        }
        split = kMmqSplitCandidates[mmq_split_choose(cost, have)];
        if (tune::enabled() && build_key != 0) {
            tune::store(
                "mmq-splitk", mmq_group_splitk_key(types, rows, n_members, cols),
                {{"S", split}, {"k", build_key}});
        }
        if (std::getenv("SONICBOOM_MMQ_TUNE_VERBOSE") != nullptr) {
            std::fprintf(stderr, "mmq-group-pick %s S=%d",
                         mmq_group_key(types, rows, n_members, cols).c_str(),
                         split);
            for (int ci = 0; ci < kMmqSplitCandidateCount; ++ci) {
                if (!have[ci]) continue;
                std::fprintf(stderr, " S=%s:%.3f/%.3f/%.3f=>%.3f",
                             mmq_split_name(kMmqSplitCandidates[ci]),
                             t[ci][0], t[ci][1], t[ci][2], cost[ci]);
            }
            std::fprintf(stderr, "\n");
        }
    }

    std::lock_guard<std::mutex> lock(g_mmq_group_pin_mutex);
    g_mmq_group_pin[key] = split;
}

bool mmq_up_group_use(const MmqUpType * types, const int64_t * rows,
                      int n_members, int64_t cols, int64_t n) {
    const int env = mmq_group_env();
    if (env >= 0) return env == 1;
    if (types == nullptr || rows == nullptr || n_members < 2 || n_members > 3) {
        return true;
    }
    // No group kernel for this tuple: the choice does not exist, and the
    // siblings' separate launches are what runs. Not a cache miss.
    if (!group_tuple_supported(types, n_members)) return true;
    const std::string key =
        mmq_group_use_key(types, rows, n_members, cols,
                          n <= kMmqGroupSmallMaxN);
    std::lock_guard<std::mutex> lock(g_mmq_group_use_mutex);
    const auto it = g_mmq_group_use.find(key);
    if (it != g_mmq_group_use.end()) return it->second;
    // The load-time resolution covers every group the plan can launch; a key
    // that arrives later keeps the grouped launch (the default) and is traced.
    tune::trace_event("miss", "mmq-group", key, "-", __builtin_FUNCTION());
    return true;
}

void mmq_up_group_warm_use(const MmqUpType * types, const int64_t * rows,
                           int n_members, int64_t cols, const char * build_id) {
    if (types == nullptr || rows == nullptr || n_members < 2 || n_members > 3) {
        return;
    }
    if (mmq_group_env() >= 0) return;  // the switch fixes the choice
    if (std::getenv("SONICBOOM_MMQ_CFG") != nullptr) return;
    // No group kernel for this tuple: there is nothing to time or record.
    // The members' separate launches are what the runtime takes.
    if (!group_tuple_supported(types, n_members)) return;
    const std::string base = mmq_group_key(types, rows, n_members, cols);
    {
        std::lock_guard<std::mutex> lock(g_mmq_group_use_mutex);
        if (g_mmq_group_use.count(
                mmq_group_use_key(types, rows, n_members, cols, true)) != 0 &&
            g_mmq_group_use.count(
                mmq_group_use_key(types, rows, n_members, cols, false)) != 0) {
            return;  // already resolved for this shape
        }
    }

    const int build_key =
        (build_id && *build_id) ? mmq_build_hash(build_id) : 0;
    const int split_k = mmq_up_group_split_for(types, rows, n_members, cols);

    bool use[2] = {true, true};
    MmqGroupTuneBuffers b;
    const bool allocated =
        mmq_group_tune_alloc(types, rows, n_members, cols, b);
    for (int bucket = 0; bucket < 2; ++bucket) {
        const bool small = bucket == 0;
        const std::string key = mmq_group_use_key(types, rows, n_members, cols,
                                                  small);
        if (tune::enabled() && build_key != 0) {
            const auto rec =
                tune::lookup("mmq-group", key, build_key, __builtin_FUNCTION());
            const auto gi = rec.find("g");
            const auto ki = rec.find("k");
            if (gi != rec.end() && ki != rec.end() && ki->second == build_key &&
                (gi->second == 0 || gi->second == 1)) {
                use[bucket] = gi->second == 1;
                continue;
            }
        }
        if (!allocated) continue;  // keep the grouped default
        tune::trace_event("measure", "mmq-group", key,
                          std::to_string(build_key), __builtin_FUNCTION());
        const boom_cuda_props props = get_props();
        double group_ms = 0.0, sep_ms = 0.0;
        double probe_g[3] = {0.0, 0.0, 0.0};
        double probe_s[3] = {0.0, 0.0, 0.0};
        bool ok = true;
        if (small) {
            for (int pi = 0; pi < kMmqGroupSmallProbeCount && ok; ++pi) {
                const int n = kMmqGroupSmallProbe[pi];
                const double g = mmq_group_tune_time(props, types, b, rows,
                                                     n_members, cols, n,
                                                     split_k);
                const double s = mmq_group_sep_time(types, rows, b, n_members,
                                                    cols, n, split_k);
                ok = g >= 0.0 && s >= 0.0;
                if (ok) {
                    group_ms += g;
                    sep_ms += s;
                    probe_g[pi] = g;
                    probe_s[pi] = s;
                }
            }
        } else {
            const double g =
                mmq_group_tune_time(props, types, b, rows, n_members, cols,
                                    kMmqGroupLargeProbe, split_k);
            const double s = mmq_group_sep_time(types, rows, b, n_members, cols,
                                                kMmqGroupLargeProbe, split_k);
            ok = g >= 0.0 && s >= 0.0;
            if (ok) {
                group_ms = g;
                sep_ms = s;
            }
        }
        if (!ok) continue;  // nothing timed: keep the grouped default
        use[bucket] = group_ms <= sep_ms;
        if (tune::enabled() && build_key != 0) {
            tune::store("mmq-group", key,
                        {{"g", use[bucket] ? 1 : 0}, {"k", build_key}});
        }
        if (std::getenv("SONICBOOM_MMQ_TUNE_VERBOSE") != nullptr) {
            std::fprintf(stderr,
                         "mmq-group-use %s|%s grouped=%d group_ms=%.4f "
                         "sep_ms=%.4f split=%d\n",
                         base.c_str(), small ? "small" : "large",
                         use[bucket] ? 1 : 0, group_ms, sep_ms, split_k);
            if (small) {
                for (int pi = 0; pi < kMmqGroupSmallProbeCount; ++pi)
                    std::fprintf(stderr,
                                 "mmq-group-probe %s|small n=%d group_ms=%.4f "
                                 "sep_ms=%.4f\n",
                                 base.c_str(), kMmqGroupSmallProbe[pi],
                                 probe_g[pi], probe_s[pi]);
            } else {
                std::fprintf(stderr,
                             "mmq-group-probe %s|large n=%d group_ms=%.4f "
                             "sep_ms=%.4f\n",
                             base.c_str(), kMmqGroupLargeProbe, group_ms,
                             sep_ms);
            }
        }
    }
    if (allocated) mmq_group_tune_free(b);

    std::lock_guard<std::mutex> lock(g_mmq_group_use_mutex);
    g_mmq_group_use[mmq_group_use_key(types, rows, n_members, cols, true)] =
        use[0];
    g_mmq_group_use[mmq_group_use_key(types, rows, n_members, cols, false)] =
        use[1];
}

// Free the imported MMQ split-K scratch (live and retired). The caller
// (clear_scratch) has already established that no capture is live.
void mmq_release_scratch() { split_scratch_release(); }

}  // namespace sonicboom::quant::cuda
