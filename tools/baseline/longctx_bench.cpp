// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// longctx_bench — decode tokens/sec at a fixed KV-cache depth, via the CUDA
// decode spine.
//
// The measured segment is timed directly, inside one run: a session cache is
// brought to `depth` (by decoding to it, or with --prefill by prefilling to it),
// warmed for a few steps, and then a cudaEvent is recorded before the first
// measured step and after the last. `RESULT` is `steps / elapsed`, so the
// prefill/decode that builds the depth never enters the number and nothing is
// subtracted across runs.
//
// `RESULT_legacy` keeps the previous estimate, `steps / (t_full - t_warm)`, from
// two separate runs that cancel `depth` decode steps in between. The subtraction
// is thermal-fragile at large depth (a ~0.4% drift between the two runs inflated
// a 2048-deep tail by ~12%), which is why the direct number is the one to use;
// the legacy line remains for continuity with older measurements. `--no-legacy`
// skips the two extra runs.
//
// --prefill reaches the depth with the chunked prefill path instead of decoding
// to it, which is what makes the 4K/16K/32K tiers affordable. This matches
// llama-bench `-d <depth>`, which also prefills the depth.
//
// --cpu runs the same depth/step measurement on the native CPU spine:
// prefill-to-depth through generate_prefill_spine, then wall-timed decode steps,
// reporting KV RAM (MiB), gkvgc counters and gc pause. It never touches CUDA.
//
// Usage: longctx_bench [--depth N] [--steps N] [--token id] [--n-ctx N]
//                      [--prefill] [--no-legacy] [--model PATH] [--cpu]
//                      [--cpu-per-token]
// Build: tools/baseline/build_longctx_bench.sh

#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/planner/kv_cache.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace sbgguf = sonicboom::gguf;
namespace sbmodel = sonicboom::model;
namespace sbplanner = sonicboom::planner;

int main(int argc, char** argv) {
  uint64_t depth = 512;
  uint64_t steps = 64;
  uint64_t seed = 2;
  // Headroom for what one decode step can append beyond the requested token: a
  // speculative verify writes up to draft-cap + 1 rows (the default draft
  // ceiling is 15, so 16 rows). No shared constant names this lookahead for a
  // tool; the value is the default verify batch.
  constexpr uint64_t kMaxLookahead = 16;
  uint64_t n_ctx = 0;  // 0 = default (depth + steps + kMaxLookahead)
  bool prefill_mode = false;
  bool legacy = true;
  bool kv_gc = false;
  bool cpu_mode = false;
  bool cpu_per_token = false;
  std::string model_path;
  uint64_t kv_gc_budget = 1024;
  uint64_t kv_gc_sink = 4;
  uint64_t kv_gc_young = 256;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--depth")) depth = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--steps")) steps = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--token")) seed = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--n-ctx")) n_ctx = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--prefill")) prefill_mode = true;
    else if (!strcmp(argv[i], "--no-legacy")) legacy = false;
    else if (!strcmp(argv[i], "--kv-gc")) kv_gc = true;
    else if (!strcmp(argv[i], "--kv-gc-budget")) kv_gc_budget = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--kv-gc-sink")) kv_gc_sink = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--kv-gc-young")) kv_gc_young = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--model")) model_path = argv[++i];
    else if (!strcmp(argv[i], "--cpu")) cpu_mode = true;
    else if (!strcmp(argv[i], "--cpu-per-token")) cpu_per_token = true;
  }
  if (kv_gc) {
    setenv("SONICBOOM_KV_GC", "1", 1);
    setenv("SONICBOOM_KV_GC_BUDGET", std::to_string(kv_gc_budget).c_str(), 1);
    setenv("SONICBOOM_KV_GC_SINK", std::to_string(kv_gc_sink).c_str(), 1);
    setenv("SONICBOOM_KV_GC_YOUNG", std::to_string(kv_gc_young).c_str(), 1);
  }

  std::string path = model_path;
  if (path.empty()) {
    if (const char* env = std::getenv("SONICBOOM_GEMMA_GGUF")) path = env;
  }
  if (path.empty()) {
    const char* root = std::getenv("SONICBOOM_ROOT");
    std::string base = root ? std::string(root) : std::string(".");
    path = base + "/models/gemma-4-E4B-it-Q5_K_M.gguf";
  }
  if (!std::filesystem::exists(path)) {
    fprintf(stderr, "model not found: %s\n", path.c_str());
    return 2;
  }

  auto r = sbgguf::Reader::map(path);
  if (!r) { fprintf(stderr, "failed to load GGUF\n"); return 1; }
  auto m = sbmodel::load_gemma4(*r);
  if (!m) { fprintf(stderr, "load_gemma4 error\n"); return 1; }

  // Pin n_ctx to the full decode length for BOTH runs (or an explicit --n-ctx).
  // Otherwise the warm run (n tokens) and the full run (n+steps tokens) size the
  // global-layer KV cache and the split-KV chunk (= n_ctx/40) differently, so
  // the first `depth` steps are not timing-identical and the subtraction
  // over/under-counts the tail. The default also carries the maximum lookahead
  // (kMaxLookahead slots), so the last measured step's verify batch fits even
  // when the step count is the whole budget. --n-ctx overrides to probe the
  // chunk-size dependence at a fixed depth (the n_ctx sensitivity sweep).
  const uint64_t ctx = n_ctx ? n_ctx : (depth + steps + kMaxLookahead);

  if (cpu_mode) {
    // Pure-CPU measurement: prefills the depth through the native CPU spine
    // (chunked under gkvgc, one pass in strict mode) and times the `steps`
    // decode tokens that follow. No CUDA API is touched on this path.
    sbplanner::KvGcConfig gc_cfg{};
    gc_cfg.enabled = kv_gc;
    gc_cfg.budget = kv_gc_budget;
    gc_cfg.n_sink = kv_gc_sink;
    gc_cfg.n_young = kv_gc_young;
    sbplanner::kv_gc_sanitize(gc_cfg);

    std::vector<uint64_t> prompt(depth);
    for (uint64_t i = 0; i < depth; ++i) prompt[i] = seed + (i % 500);
    std::vector<int64_t> toks(steps + 1, -1);
    sbmodel::CpuSpineReport rep;
    // The batched prefill graph materializes every intermediate [n, dim]
    // activation at once (~3 KB per (n, dim) element on the current planner),
    // so a large strict prompt (e.g. a 7B model at depth 2048) can exceed host
    // RAM. Fall back to the per-token reference prompt feed, which is documented
    // to produce the identical token stream with a one-token working set. gkvgc
    // already chunks its prefill below the GC budget.
    const uint64_t act_elems = depth * uint64_t(m->config.embedding_length);
    const bool use_prefill =
        kv_gc ? true : (!cpu_per_token && act_elems <= 4000000ull);
    const auto wall0 = std::chrono::steady_clock::now();
    const uint64_t got = sbmodel::generate_prefill_spine(
        *m, prompt, 0, toks, ctx, use_prefill, {}, nullptr, &gc_cfg, &rep);
    const auto wall1 = std::chrono::steady_clock::now();
    const double wall_ms =
        std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    if (got < steps + 1) {
      fprintf(stderr,
              "cpu decode completed %llu of %llu tokens at depth %llu "
              "(session capacity %llu)\n",
              (unsigned long long)got, (unsigned long long)(steps + 1),
              (unsigned long long)depth, (unsigned long long)ctx);
      return 1;
    }
    const uint64_t decoded = got - 1;
    const double decode_s = rep.decode_ms / 1000.0;
    const double tok_s = decode_s > 0.0 ? double(decoded) / decode_s : 0.0;
    const double ms_per_tok = decoded > 0 ? rep.decode_ms / double(decoded) : 0.0;
    const double kv_ram_mib =
        double(rep.kv_cache_bytes) / (1024.0 * 1024.0);

    // FNV-1a over the produced token ids, plus the raw ids so strict vs GC
    // streams can be compared outside the tool.
    uint64_t digest = 1469598103934665603ull;
    for (uint64_t i = 0; i < got; ++i) {
      const uint64_t v = static_cast<uint64_t>(toks[i]);
      digest ^= v;
      digest *= 1099511628211ull;
    }
    printf("longctx depth=%llu: %llu decode tokens in %.3f ms = %.3f tok/s "
           "(CPU, seed %llu, prefill %.3f ms, wall %.3f ms, %.3f ms/tok)\n",
           (unsigned long long)depth, (unsigned long long)decoded,
           rep.decode_ms, tok_s, (unsigned long long)seed, rep.prefill_ms,
           wall_ms, ms_per_tok);
    printf("RESULT longctx depth=%llu steps=%llu tok_s=%.3f mode=cpu%s "
           "kv_ram_mib=%.3f\n",
           (unsigned long long)depth, (unsigned long long)decoded, tok_s,
           kv_gc ? "_kv_gc" : "", kv_ram_mib);
    printf("cpu token_digest=%016llx tokens=",
           (unsigned long long)digest);
    for (uint64_t i = 0; i < got; ++i)
      printf("%s%lld", i ? "," : "", (long long)toks[i]);
    printf("\n");
    if (kv_gc) {
      printf("[gkvgc] cycles=%llu evicted=%llu kv_len=%llu logical_pos=%llu "
             "kv_ram_mib=%.3f gc_ms=%.3f\n",
             (unsigned long long)rep.kv_gc_stats.gc_cycles,
             (unsigned long long)rep.kv_gc_stats.evicted_tokens,
             (unsigned long long)rep.kv_len,
             (unsigned long long)rep.kv_gc_stats.logical_pos,
             kv_ram_mib, rep.kv_gc_ms);
    }
    return 0;
  }

  // Direct measurement: bring a session cache to `depth`, warm a few steps, then
  // time exactly `steps` decode steps with events on the stream boundary. The
  // depth-building work is outside the event pair, so it drops out without
  // subtraction.
  {
    sbplanner::KvCacheSession session;
    session.n_ctx = ctx;
    if (!sbmodel::kv_session_allocate(*m, session, ctx)) {
      fprintf(stderr, "session allocate failed at n_ctx %llu\n",
              (unsigned long long)ctx);
      return 1;
    }
    // Depth 0 is an empty context: the first measured step consumes the seed
    // token at position 0, so there is nothing to build and nothing to take
    // from a build vector.
    uint64_t pos = 0;
    uint64_t token = seed;
    if (prefill_mode && depth > 0) {
      std::vector<uint64_t> prompt(depth);
      for (uint64_t i = 0; i < depth; ++i) prompt[i] = seed + (i % 500);
      std::vector<int64_t> first(1, -1);
      if (sbmodel::generate_prefill_spine_cuda_prefix(*m, prompt, 0, first,
                                                      session, true) == 0) {
        fprintf(stderr, "prefill-to-depth failed at depth %llu\n",
                (unsigned long long)depth);
        return 1;
      }
      // The prefill consumed prompt positions 0..depth-1 and left the session
      // at position depth; first[0] is the token sampled there and is fed at
      // that same position, exactly as the decode-to-depth branch continues.
      pos = depth;
      token = uint64_t(first[0]);
    } else if (depth > 0) {
      std::vector<int64_t> build(depth, -1);
      const uint64_t built =
          sbmodel::generate_spine_cuda(*m, seed, 0, build, ctx, {}, &session);
      if (built != depth) {
        fprintf(stderr, "decode-to-depth failed at depth %llu (%llu steps)\n",
                (unsigned long long)depth, (unsigned long long)built);
        return 1;
      }
      pos = depth;
      token = uint64_t(build.back());
    }
    constexpr uint64_t kWarmSteps = 8;
    {
      std::vector<int64_t> warm(kWarmSteps, -1);
      const uint64_t done = sbmodel::generate_spine_cuda(*m, token, pos, warm,
                                                         ctx, {}, &session);
      if (done != kWarmSteps) {
        fprintf(stderr, "warm-up decode failed (%llu steps)\n",
                (unsigned long long)done);
        return 1;
      }
      pos += done;
      token = uint64_t(warm.back());
    }
    cudaEvent_t begin = nullptr, end = nullptr;
    if (cudaEventCreate(&begin) != cudaSuccess ||
        cudaEventCreate(&end) != cudaSuccess) {
      fprintf(stderr, "cudaEventCreate failed\n");
      return 1;
    }
    std::vector<int64_t> out(steps, -1);
    cudaEventRecord(begin);
    const uint64_t done = sbmodel::generate_spine_cuda(*m, token, pos, out, ctx,
                                                       {}, &session);
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, begin, end);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    // A shortfall is not a smaller measurement: the rate would be taken over
    // the steps that fit rather than the steps asked for. Report it and fail.
    if (done < steps) {
      fprintf(stderr,
              "measured decode completed %llu of %llu steps at depth %llu "
              "(session capacity %llu)\n",
              (unsigned long long)done, (unsigned long long)steps,
              (unsigned long long)depth, (unsigned long long)ctx);
      return 1;
    }
    const double secs = double(elapsed_ms) / 1000.0;
    const double rate = secs > 0.0 ? double(done) / secs : 0.0;
    printf("longctx depth=%llu: %llu decode tokens in %.3f ms = %.3f tok/s "
           "(CUDA, seed %llu, one-run%s)\n",
           (unsigned long long)depth, (unsigned long long)done,
           double(elapsed_ms), rate, (unsigned long long)seed,
           prefill_mode ? ", prefill-to-depth" : "");
    printf("RESULT longctx depth=%llu steps=%llu tok_s=%.3f%s\n",
           (unsigned long long)depth, (unsigned long long)done, rate,
           prefill_mode ? " mode=prefill" : "");
    if (kv_gc) {
      double kv_bytes = 0.0;
      if (session.caches)
        for (const auto& c : *session.caches)
          kv_bytes += double(2 * c.bytes);
      printf("[gkvgc] cycles=%llu evicted=%llu kv_len=%llu logical_pos=%llu "
             "kv_vram_mib=%.3f\n",
             (unsigned long long)session.kv_gc_stats.gc_cycles,
             (unsigned long long)session.kv_gc_stats.evicted_tokens,
             (unsigned long long)session.kv_len,
             (unsigned long long)session.kv_gc_stats.logical_pos,
             kv_bytes / (1024.0 * 1024.0));
    }
  }

  if (!legacy) return 0;

  if (prefill_mode) {
    // Chunked prefill to `depth`, then subtraction against a 1-decode-token
    // call. Fresh session per call: both calls perform the identical chunked
    // prefill of `depth` tokens, so their difference is exactly `steps-1`
    // steady decode steps at depth (the first sampled token comes from the
    // prefill itself).
    std::vector<uint64_t> prompt(depth);
    for (uint64_t i = 0; i < depth; ++i) prompt[i] = seed + (i % 500);
    // The warm call must be the exact timed call. A short prompt at the same
    // n_ctx does not absorb the one-time decode CUDA-graph capture: the capture
    // lands in the first call that reaches this depth, leaving it inside the
    // 1-token timing and making the subtraction negative (observed: -309 ms at
    // depth 512). Warm with `prompt` itself and discard the result.
    const std::vector<uint64_t>& warm_prompt = prompt;
    auto run = [&](const std::vector<uint64_t>& p, uint64_t ntok,
                   double* secs) -> uint64_t {
      std::vector<int64_t> toks(ntok, -1);
      sbplanner::KvCacheSession s;
      s.n_ctx = ctx;
      const auto t0 = std::chrono::steady_clock::now();
      const uint64_t done =
          sbmodel::generate_prefill_spine_cuda_prefix(*m, p, 0, toks, s,
                                                      true);
      const auto t1 = std::chrono::steady_clock::now();
      *secs = std::chrono::duration<double>(t1 - t0).count();
      return done;
    };
    double t_warm = 0.0, t_one = 0.0, t_all = 0.0;
    if (run(warm_prompt, 1, &t_warm) == 0 || run(prompt, 1, &t_one) == 0) {
      fprintf(stderr, "prefill-to-depth failed at depth %llu\n",
              (unsigned long long)depth);
      return 1;
    }
    const uint64_t done = run(prompt, steps, &t_all);
    if (done < steps) {
      fprintf(stderr,
              "measured decode completed %llu of %llu steps at depth %llu "
              "(session capacity %llu)\n",
              (unsigned long long)done, (unsigned long long)steps,
              (unsigned long long)depth, (unsigned long long)ctx);
      return 1;
    }
    const double tail = t_all - t_one;
    const uint64_t tail_toks = done > 1 ? done - 1 : 0;
    const double tok_per_sec = tail > 0.0 ? double(tail_toks) / tail : 0.0;
    printf("longctx depth=%llu: prefill-to-depth, %llu decode tokens in %.3f ms "
           "= %.3f tok/s (CUDA, seed %llu, prefill %.3f ms)\n",
           (unsigned long long)depth, (unsigned long long)tail_toks,
           tail * 1000.0, tok_per_sec, (unsigned long long)seed, t_one * 1000.0);
    printf("RESULT_legacy longctx depth=%llu steps=%llu tok_s=%.3f "
           "mode=prefill\n",
           (unsigned long long)depth, (unsigned long long)steps, tok_per_sec);
    return 0;
  }

  // Every call below starts at position 0. A recipe with recurrent state keeps
  // that state in the cached decode runtime, so a second call on the same
  // runtime would scan from a position its state has already passed. Such a
  // recipe runs each call on its own session — a fresh cache and a fresh state,
  // an empty prefix — exactly as the prefill subtraction above does. A recipe
  // without recurrent state keeps the one anonymous runtime the warm-up below
  // is written for.
  const bool recurrent =
      std::any_of(m->config.recurrent_layers.begin(),
                  m->config.recurrent_layers.end(), [](bool r) { return r; });
  auto fresh_session = [&](sbplanner::KvCacheSession* s) {
    if (!recurrent) return true;
    s->n_ctx = ctx;
    return sbmodel::kv_session_allocate(*m, *s, ctx);
  };

  // Warm up at the EXACT n_ctx the timed runs use. The decode runtime (greedy
  // graph + plan + CUDA-graph capture) is cached per (model, n_ctx); the
  // subtraction below cancels the shared `depth` decode steps but NOT a one-time
  // plan/capture triggered inside the timed region. Warming at n_ctx = 1 (a
  // different cache key) used to leave that ~130 ms cost in the tail, which is
  // exactly the depth-0 gap 52.6 -> 47.5 tok/s measured against the out-of-tree
  // test_generate.
  {
    std::vector<int64_t> warm(1, -1);
    sbplanner::KvCacheSession s;
    if (!fresh_session(&s)) {
      fprintf(stderr, "session allocate failed at n_ctx %llu\n",
              (unsigned long long)ctx);
      return 1;
    }
    sbmodel::generate_spine_cuda(*m, seed, 0, warm, ctx, {},
                                 recurrent ? &s : nullptr);
  }

  auto run_decode = [&](uint64_t n, double* secs) -> uint64_t {
    std::vector<int64_t> toks(n, -1);
    sbplanner::KvCacheSession s;
    if (!fresh_session(&s)) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t done =
        sbmodel::generate_spine_cuda(*m, seed, 0, toks, ctx, {},
                                     recurrent ? &s : nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    *secs = std::chrono::duration<double>(t1 - t0).count();
    return done;
  };

  double t_full = 0.0, t_warm = 0.0;
  const uint64_t done_full = run_decode(depth + steps, &t_full);
  const uint64_t done_warm = run_decode(depth, &t_warm);
  if (done_full < depth + steps || done_warm < depth) {
    fprintf(stderr,
            "measured decode completed %llu of %llu steps at depth %llu "
            "(session capacity %llu)\n",
            (unsigned long long)done_full, (unsigned long long)(depth + steps),
            (unsigned long long)depth, (unsigned long long)ctx);
    return 1;
  }

  const double tail_secs = t_full - t_warm;      // first `depth` steps cancel
  const uint64_t tail_toks = done_full > done_warm ? done_full - done_warm : 0;
  const double tok_per_sec = tail_secs > 0.0 ? double(tail_toks) / tail_secs : 0.0;

  printf("longctx depth=%llu: %llu decode tokens in %.3f ms = %.3f tok/s "
         "(CUDA, seed %llu)\n",
         (unsigned long long)depth, (unsigned long long)tail_toks,
         tail_secs * 1000.0, tok_per_sec, (unsigned long long)seed);
  // The previous estimate, kept for continuity: the tail of a full decode minus
  // a shorter one.
  printf("RESULT_legacy longctx depth=%llu steps=%llu tok_s=%.3f\n",
         (unsigned long long)depth, (unsigned long long)steps, tok_per_sec);
  return 0;
}
