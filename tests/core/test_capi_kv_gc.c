/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

/* test_capi_kv_gc.c — the generational KV cache GC (gkvgc) C ABI surface.
 *
 * Compiled as C to keep <sonicboom/capi.h> honest. It checks the boundary the
 * feature crosses:
 *
 *   1. argument validation: NULL session / config / stats-out are rejected with
 *      BOOM_ERR_INTERNAL, without touching any model;
 *   2. the CPU boundary: a CPU-backed session has no compacting cache, so
 *      boom_llm_session_set_kv_gc answers BOOM_ERR_UNSUPPORTED (the strict
 *      default stays bit-identical — no device cache to reconfigure) and
 *      boom_llm_session_kv_gc_stats reads the all-zero strict counters.
 *
 * The device half (a session actually opts in, runs a GC cycle and reports
 * non-zero stats) belongs to the CUDA/Vulkan suites, which the strict no-GPU
 * rule defers to their owners. This file skips (exit 77) without a model, so
 * the quick CPU gate stays green unconfigured.
 */

#include <sonicboom/capi.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void check(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "  FAIL: %s\n", what);
    ++g_failures;
  }
}

/* A session that exists, on the CPU path: model loads, a session is created,
 * and the gkvgc boundary is probed. The model half skips when the file is
 * absent, like every model-backed test. */
static void test_cpu_boundary(void) {
  const char *path = getenv("SONICBOOM_GEMMA_GGUF");
  FILE *f = path ? fopen(path, "rb") : NULL;
  if (!f) {
    printf("  (skipped: SONICBOOM_GEMMA_GGUF not set or unreadable)\n");
    exit(77);
  }
  fclose(f);

  boom_llm_model *model = NULL;
  boom_llm_session *session = NULL;
  boom_error *err = NULL;
  boom_kv_gc_config cfg;
  boom_kv_gc_stats stats;

  memset(&cfg, 0, sizeof cfg);
  memset(&stats, 0, sizeof stats);

  if (boom_llm_model_load(path, &model, &err) != BOOM_OK) {
    check(0, "kv_gc: model load succeeds");
    boom_error_free(err);
    return;
  }
  if (boom_llm_session_new(model, 512, &session, &err) != BOOM_OK) {
    check(0, "kv_gc: session created");
    boom_error_free(err);
    boom_llm_model_free(model);
    return;
  }

  /* Strict mode is the session default: a CPU session has no compacting cache
   * to configure, so opting in is refused at the boundary instead of silently
   * accepted. */
  cfg.enabled = 1;
  check(boom_llm_session_set_kv_gc(session, &cfg, &err) == BOOM_ERR_UNSUPPORTED,
        "kv_gc: CPU session refuses to opt in");
  check(err != NULL, "kv_gc: refusal carries an error");
  boom_error_free(err);
  err = NULL;

  /* And the stats are the strict all-zero snapshot: no cycles, nothing
   * evicted, no cache. */
  stats.gc_cycles = 1234;
  check(boom_llm_session_kv_gc_stats(session, &stats, &err) == BOOM_OK,
        "kv_gc: stats readable on a CPU session");
  check(stats.gc_cycles == 0 && stats.evicted_tokens == 0,
        "kv_gc: strict stats are all zero");
  boom_error_free(err);

  boom_llm_session_free(session);
  boom_llm_model_free(model);
}

/* The pure argument checks need no model or session: a NULL handle is a
 * malformed call and fails with BOOM_ERR_INTERNAL, never a crash. */
static void test_arg_validation(void) {
  boom_error *err = NULL;
  boom_kv_gc_config cfg;
  boom_kv_gc_stats stats;
  boom_llm_session *fake = (boom_llm_session *)(uintptr_t)0x1;

  memset(&cfg, 0, sizeof cfg);
  memset(&stats, 0, sizeof stats);

  check(boom_llm_session_set_kv_gc(NULL, &cfg, &err) == BOOM_ERR_INTERNAL,
        "kv_gc: NULL session is rejected");
  boom_error_free(err);
  err = NULL;

  check(boom_llm_session_set_kv_gc(fake, NULL, &err) == BOOM_ERR_INTERNAL,
        "kv_gc: NULL config is rejected");
  boom_error_free(err);
  err = NULL;

  check(boom_llm_session_kv_gc_stats(NULL, &stats, &err) == BOOM_ERR_INTERNAL,
        "kv_gc: NULL session on stats is rejected");
  boom_error_free(err);
  err = NULL;

  check(boom_llm_session_kv_gc_stats(fake, NULL, &err) == BOOM_ERR_INTERNAL,
        "kv_gc: NULL stats-out is rejected");
  boom_error_free(err);
  err = NULL;
}

int main(void) {
  test_arg_validation();
  test_cpu_boundary();

  if (g_failures == 0) {
    printf("test_capi_kv_gc OK (C ABI gkvgc boundary)\n");
    return 0;
  }
  fprintf(stderr, "test_capi_kv_gc FAILED: %d check(s)\n", g_failures);
  return 1;
}
