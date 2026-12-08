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

/* test_capi_unload_lifecycle.c — the per-task load/unload cycle a local
 * assistant (Khala) runs: load a model, create a session, prefill, decode,
 * free the session, unload the model — twice in a row — and check that the
 * process is back at its pre-load floor each time. It also pins the mechanism
 * guarantees the cycle relies on:
 *
 *   - unload-model is idempotent: a second unload of the same handle answers
 *     BOOM_OK and does not touch freed memory;
 *   - unload refuses while a session is live (BOOM_ERR_RUNTIME, the handle
 *     stays valid) instead of reporting success while the weights stay
 *     resident; after the session is freed the same call succeeds;
 *   - a cancelled decode (the token callback returns non-zero) can still free
 *     its session and unload, and the next cycle succeeds;
 *   - a call through a handle that has been unloaded fails with
 *     BOOM_ERR_INTERNAL ("model is freed") instead of crashing;
 *   - boom_llm_model_free is idempotent too.
 *
 * Memory is checked from /proc/self/status (VmRSS, the GGUF buffer) and
 * cudaMemGetInfo (the device). The GGUF buffer is anonymous host memory, so a
 * model that was not released shows up as tens of gigabytes of RSS; the
 * process-lifetime CUDA context, kernel images and allocator arenas stay, so
 * the comparison is against a pre-load floor with a fixed slack, not zero.
 *
 * Skips (exit 77) without a CUDA device, a model file or /proc/self/status.
 */

#include <sonicboom/capi.h>

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

/* The model buffer dominates the cycle; any leak large enough to OOM is tens
 * of GB. The slack absorbs the process floor that legitimately stays: the CUDA
 * primary context's host mappings and kernel images, allocator arenas and the
 * runtime's process-lifetime tables (~672 MiB measured). A model not released
 * would be ~24 GiB, so the bound is still decisive. */
#define RSS_FLOOR_SLACK_KB (1024L * 1024L)  /* 1 GiB vs the pre-load floor */
#define RSS_GROWTH_SLACK_KB (256L * 1024L)  /* per-cycle accumulation allowed */
#define VRAM_SLACK_MIB 256                  /* kernel images + arenas */
#define LOCK_SLACK_KB 1024L                 /* the expert pool's host pins */

static int g_failures = 0;

static void check(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "  FAIL: %s\n", what);
    ++g_failures;
  }
}

static void die(const char *what, boom_error *err) {
  fprintf(stderr, "%s: %s\n", what, err ? boom_error_message(err) : "(none)");
  if (err) boom_error_free(err);
  exit(1);
}

/* A kB field of /proc/self/status, or -1. */
static long proc_status_kb(const char *field) {
  FILE *f = fopen("/proc/self/status", "r");
  char line[256];
  long kb = -1;
  if (!f) return -1;
  while (fgets(line, sizeof line, f)) {
    char name[64];
    unsigned long v;
    if (sscanf(line, "%63[^:]: %lu kB", name, &v) == 2 &&
        strcmp(name, field) == 0) {
      kb = (long)v;
      break;
    }
  }
  fclose(f);
  return kb;
}

static int file_exists(const char *path) {
  struct stat st;
  return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static long free_vram_mib(void) {
  size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return -1;
  return (long)(free_bytes / (1024 * 1024));
}

static int count_cb(void *user, boom_token token) {
  (void)token;
  ++*(uint32_t *)user;
  return 0;
}

/* Stops the decode after `want` tokens: the cancellation contract. */
struct cancel_state {
  uint32_t want;
  uint32_t seen;
};

static int cancel_cb(void *user, boom_token token) {
  (void)token;
  struct cancel_state *s = (struct cancel_state *)user;
  return ++s->seen >= s->want ? 1 : 0;
}

static const char *const kPrompt = "The capital of France is";

/* Load PATH and prepare one ready session: prompt tokenized, prefill done. */
static void load_ready(const char *path, boom_llm_model **model_out,
                       boom_llm_session **session_out, boom_token *prompt,
                       size_t *n_prompt) {
  boom_error *err = NULL;
  uint64_t reused = 0;

  if (boom_llm_model_load(path, model_out, &err) != BOOM_OK)
    die("model_load", err);
  if (boom_llm_tokenize(*model_out, kPrompt, strlen(kPrompt), prompt, 64,
                        n_prompt, &err) != BOOM_OK)
    die("tokenize", err);
  if (*n_prompt == 0) die("tokenize: empty prompt", NULL);
  if (boom_llm_session_new(*model_out, 512, session_out, &err) != BOOM_OK)
    die("session_new", err);
  if (boom_llm_prefill(*session_out, prompt, *n_prompt, &reused, &err) != BOOM_OK)
    die("prefill", err);
}

static uint32_t decode_want(boom_llm_session *session, uint32_t want) {
  boom_error *err = NULL;
  boom_llm_sampling s;
  uint32_t counted = 0, n_out = 0;
  memset(&s, 0, sizeof s);
  s.struct_size = sizeof s;
  s.max_tokens = want;
  if (boom_llm_decode(session, &s, count_cb, &counted, &n_out, &err) != BOOM_OK)
    die("decode", err);
  check(n_out == counted, "decode: the callback count matches n_out");
  return n_out;
}

static void unload_ok(boom_llm_model *model, const char *what) {
  boom_error *err = NULL;
  const boom_status st = boom_llm_model_unload(model, &err);
  if (st != BOOM_OK) die(what, err);
}

int main(void) {
  char default_path[4096];
  const char *model_path = getenv("SONICBOOM_TEST_LLM");
  int ndev = 0;
  long rss0, lck0, vram0;
  long rss_after_cycle1 = -1;

  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    fprintf(stderr, "SKIP: no CUDA device\n");
    return 77;
  }
  if (model_path == NULL || *model_path == '\0')
    model_path = getenv("SONICBOOM_QWEN36_GGUF");
  if (model_path == NULL || *model_path == '\0') {
    snprintf(default_path, sizeof default_path,
             "%s/models/Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q5_K.gguf",
             SONICBOOM_SRC_DIR);
    if (!file_exists(default_path))
      snprintf(default_path, sizeof default_path,
               "%s/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", SONICBOOM_SRC_DIR);
    model_path = default_path;
  }
  if (!file_exists(model_path)) {
    fprintf(stderr, "SKIP: no %s\n", model_path);
    return 77;
  }

  /* Bring the CUDA primary context and this test's own view of it up before
   * the baseline; only what the model itself allocates should move. */
  (void)cudaFree(0);
  rss0 = proc_status_kb("VmRSS");
  lck0 = proc_status_kb("VmLck");
  vram0 = free_vram_mib();
  if (rss0 < 0 || lck0 < 0 || vram0 < 0) {
    fprintf(stderr, "SKIP: /proc/self/status or cudaMemGetInfo unavailable\n");
    return 77;
  }
  fprintf(stderr,
          "  floor: VmRSS %ld kB, VmLck %ld kB, free VRAM %ld MiB\n",
          rss0, lck0, vram0);

  /* --- cycle 1: a normal task, and a cancelled one on the same model ------ */
  {
    boom_llm_model *model = NULL;
    boom_llm_session *session = NULL;
    boom_token prompt[64];
    size_t n_prompt = 0;
    boom_error *err = NULL;
    boom_llm_sampling s;
    struct cancel_state cancel = {2, 0};
    uint32_t n_out = 0;

    load_ready(model_path, &model, &session, prompt, &n_prompt);
    check(decode_want(session, 4) == 4, "cycle 1: 4 tokens decoded");

    /* A cancelled task: the callback stops the decode, which is not an error,
     * and the session is still usable. */
    if (boom_llm_prefill(session, prompt, n_prompt, &(uint64_t){0}, &err) !=
        BOOM_OK)
      die("cycle 1: second prefill", err);
    memset(&s, 0, sizeof s);
    s.struct_size = sizeof s;
    s.max_tokens = 8;
    if (boom_llm_decode(session, &s, cancel_cb, &cancel, &n_out, &err) != BOOM_OK)
      die("cycle 1: cancelled decode", err);
    /* The token whose callback returns non-zero is delivered but not
     * reported: the count is the prefix before it. */
    check(n_out == 1, "cycle 1: the aborted token is not counted");
    check(cancel.seen == 2, "cycle 1: the callback saw the stop token");

    boom_llm_session_free(session);
    unload_ok(model, "cycle 1: unload");
  }
  {
    const long rss = proc_status_kb("VmRSS");
    const long lck = proc_status_kb("VmLck");
    const long vram = free_vram_mib();
    rss_after_cycle1 = rss;
    fprintf(stderr, "  cycle 1 after unload: VmRSS %ld kB (%+ld), VmLck %ld kB (%+ld), free VRAM %ld MiB (%+ld)\n",
            rss, rss - rss0, lck, lck - lck0, vram, vram - vram0);
    check(rss > 0 && rss - rss0 <= RSS_FLOOR_SLACK_KB,
          "cycle 1: the model's host buffer is returned");
    check(lck >= 0 && lck - lck0 <= LOCK_SLACK_KB,
          "cycle 1: the model's host pins are returned");
    check(vram >= 0 && vram0 - vram <= VRAM_SLACK_MIB,
          "cycle 1: the model's device memory is returned");
  }

  /* --- cycle 2: refused-while-live, then idempotent unload, stale handle --- */
  {
    boom_llm_model *model = NULL;
    boom_llm_session *session = NULL;
    boom_token prompt[64];
    size_t n_prompt = 0;
    boom_error *err = NULL;
    boom_status st;
    uintptr_t stale;

    load_ready(model_path, &model, &session, prompt, &n_prompt);
    check(decode_want(session, 4) == 4, "cycle 2: 4 tokens decoded");

    /* Unloading with a live session must fail, not silently defer. */
    st = boom_llm_model_unload(model, &err);
    check(st != BOOM_OK, "cycle 2: unload with a live session is refused");
    if (err) {
      check(strstr(boom_error_message(err), "session") != NULL,
            "cycle 2: the refusal names the live session");
      boom_error_free(err);
      err = NULL;
    }
    /* The handle stayed valid: the session still decodes. */
    check(decode_want(session, 1) == 1,
          "cycle 2: the session still decodes after a refused unload");

    boom_llm_session_free(session);
    unload_ok(model, "cycle 2: unload after the session is freed");

    /* Idempotent: the same (now dead) handle unloads again as a no-op. */
    stale = (uintptr_t)model;
    st = boom_llm_model_unload((boom_llm_model *)stale, &err);
    check(st == BOOM_OK, "cycle 2: a second unload is a no-op");
    if (err) {
      fprintf(stderr, "  second unload left an error: %s\n",
              boom_error_message(err));
      boom_error_free(err);
      err = NULL;
    }

    /* A call through the dead handle is refused, with nothing dereferenced. */
    {
      size_t len = 0;
      st = boom_llm_model_arch((const boom_llm_model *)stale, NULL, 0, &len,
                               &err);
      check(st == BOOM_ERR_INTERNAL, "cycle 2: a stale handle is refused");
      if (err) {
        check(strstr(boom_error_message(err), "model is freed") != NULL,
              "cycle 2: the stale-handle error says the model is freed");
        boom_error_free(err);
        err = NULL;
      }
    }
  }
  {
    const long rss = proc_status_kb("VmRSS");
    const long lck = proc_status_kb("VmLck");
    const long vram = free_vram_mib();
    fprintf(stderr, "  cycle 2 after unload: VmRSS %ld kB (%+ld), VmLck %ld kB (%+ld), free VRAM %ld MiB (%+ld)\n",
            rss, rss - rss0, lck, lck - lck0, vram, vram - vram0);
    check(rss > 0 && rss - rss0 <= RSS_FLOOR_SLACK_KB,
          "cycle 2: the model's host buffer is returned");
    check(rss_after_cycle1 > 0 &&
              rss - rss_after_cycle1 <= RSS_GROWTH_SLACK_KB,
          "cycle 2: no host memory accumulates across tasks");
    check(lck >= 0 && lck - lck0 <= LOCK_SLACK_KB,
          "cycle 2: no host pins accumulate across tasks");
    check(vram >= 0 && vram0 - vram <= VRAM_SLACK_MIB,
          "cycle 2: no device memory accumulates across tasks");
  }

  /* --- the garbage-collected path is idempotent too ----------------------- */
  {
    boom_error *err = NULL;
    boom_llm_model *model = NULL;
    if (boom_llm_model_load(model_path, &model, &err) != BOOM_OK)
      die("free path: model_load", err);
    boom_llm_model_free(model);
    boom_llm_model_free(model);  /* no-op, not a double free */
  }

  if (g_failures == 0) fprintf(stderr, "test_capi_unload_lifecycle: PASS\n");
  return g_failures == 0 ? 0 : 1;
}
