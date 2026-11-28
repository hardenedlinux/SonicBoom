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

/* test_capi_expert_unpin.c — a model's pinned memory leaves with the model.
 *
 * Loading a mixture-of-experts model pins its GGUF expert ranges in place
 * (cudaHostRegister) so the expert pool can DMA out of them directly. The pool
 * is process-scoped; on unload it must be dropped while the weights mapping is
 * still alive, or the registration outlives the memory it names. A serve model
 * switch goes through the same boom_llm_model_free path.
 *
 * The test loads Qwen3.6, decodes a few tokens (which creates the pool),
 * frees the model, and checks VmLck in /proc/self/status is back within 1 MiB
 * of its pre-load value; then it loads Qwen2.5-7B and decodes 16 tokens, so a
 * model switch after the unload still works.
 *
 * Skips (exit 77) without a CUDA device or either model file.
 */

#include <sonicboom/capi.h>

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

/* VmLck from /proc/self/status, in kB (the kernel's locked-page count; a
 * cudaHostRegister'd range is locked, an unregistered one is not). -1 when the
 * field cannot be read. */
static long vmlck_kb(void) {
  FILE *f = fopen("/proc/self/status", "r");
  char line[256];
  long kb = -1;
  if (!f) return -1;
  while (fgets(line, sizeof line, f)) {
    unsigned long v;
    if (sscanf(line, "VmLck: %lu kB", &v) == 1) {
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

static int count_cb(void *user, boom_token token) {
  (void)token;
  uint32_t *n = (uint32_t *)user;
  ++*n;
  return 0;
}

static const char *const kPrompt = "The capital of France is";

/* Load PATH, run one greedy turn of WANT tokens, and let the model go. Returns
 * the number of tokens decoded (or exits on a failed call). */
static uint32_t decode_and_free(const char *path, uint32_t want) {
  boom_error *err = NULL;
  boom_llm_model *model = NULL;
  boom_llm_session *session = NULL;
  boom_token prompt[64];
  size_t n_prompt = 0;
  uint64_t reused = 0;
  uint32_t n_out = 0;
  boom_llm_sampling s;

  if (boom_llm_model_load(path, &model, &err) != BOOM_OK)
    die("model_load", err);
  if (boom_llm_tokenize(model, kPrompt, strlen(kPrompt), prompt, 64, &n_prompt,
                        &err) != BOOM_OK)
    die("tokenize", err);
  if (n_prompt == 0) die("tokenize: empty prompt", NULL);
  if (boom_llm_session_new(model, 512, &session, &err) != BOOM_OK)
    die("session_new", err);
  if (boom_llm_prefill(session, prompt, n_prompt, &reused, &err) != BOOM_OK)
    die("prefill", err);

  memset(&s, 0, sizeof s);
  s.struct_size = sizeof s;
  s.max_tokens = want;
  uint32_t counted = 0;
  if (boom_llm_decode(session, &s, count_cb, &counted, &n_out, &err) != BOOM_OK)
    die("decode", err);
  check(n_out == counted, "decode: the callback count matches n_out");

  boom_llm_session_free(session);
  boom_llm_model_free(model);
  return n_out;
}

int main(void) {
  char path36[4096];
  char path7[4096];
  const char *qwen36 = getenv("SONICBOOM_QWEN36_GGUF");
  const char *qwen7b = getenv("SONICBOOM_QWEN7B_GGUF");
  int ndev = 0;

  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    fprintf(stderr, "SKIP: no CUDA device\n");
    return 77;
  }
  if (!qwen36 || !*qwen36) {
    snprintf(path36, sizeof path36,
             "%s/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", SONICBOOM_SRC_DIR);
    qwen36 = path36;
  }
  if (!file_exists(qwen36)) {
    fprintf(stderr, "SKIP: no %s\n", qwen36);
    return 77;
  }
  if (!qwen7b || !*qwen7b) {
    qwen7b = getenv("SONICBOOM_QWEN_GGUF");
  }
  if (!qwen7b || !*qwen7b) {
    snprintf(path7, sizeof path7,
             "%s/models/qwen2.5-7b-instruct-1m-q4_k_m.gguf", SONICBOOM_SRC_DIR);
    qwen7b = path7;
  }
  if (!file_exists(qwen7b)) {
    fprintf(stderr, "SKIP: no %s\n", qwen7b);
    return 77;
  }

  const long before = vmlck_kb();
  if (before < 0) {
    fprintf(stderr, "SKIP: /proc/self/status has no VmLck\n");
    return 77;
  }

  const uint32_t n36 = decode_and_free(qwen36, 8);
  check(n36 == 8, "Qwen3.6: 8 tokens decoded");
  const long after = vmlck_kb();
  fprintf(stderr, "  VmLck: %ld kB before, %ld kB after the unload (%+ld kB)\n",
          before, after, after - before);
  check(after >= 0, "VmLck is readable after the unload");
  if (after >= 0)
    check(after - before <= 1024,
          "the unloaded model's host pins are gone (VmLck within 1 MiB)");

  const uint32_t n7b = decode_and_free(qwen7b, 16);
  check(n7b == 16, "Qwen2.5-7B after the unload: 16 tokens decoded");

  if (g_failures == 0) fprintf(stderr, "test_capi_expert_unpin: PASS\n");
  return g_failures == 0 ? 0 : 1;
}
