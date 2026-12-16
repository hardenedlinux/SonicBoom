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

// C ABI sampled-decode regression test for a recurrent + MoE model
// (Qwen3.6-35B-A3B, qwen35moe, CUDA).
//
// Round 33 Part 2c: a nonzero-temperature turn must keep generating after the
// first token (the sampled runtime has to scan the same GDN state set the
// prefill advanced) and the same seed must reproduce the stream token for
// token. The greedy path must also stay deterministic.
//
// Skips (exit 77) when the model or a CUDA device is absent.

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

static int file_exists(const char *path) {
  struct stat st;
  return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

#define MAX_TOK 64

typedef struct {
  boom_token tokens[MAX_TOK];
  uint32_t n;
} run_result;

static int token_cb(void *user, boom_token token) {
  run_result *r = (run_result *)user;
  if (r->n < MAX_TOK) r->tokens[r->n++] = token;
  return 0;
}

static boom_llm_sampling sampling(float temperature, float min_p, uint64_t seed,
                                  uint32_t max_tokens) {
  boom_llm_sampling s;
  memset(&s, 0, sizeof s);
  s.struct_size = sizeof s;
  s.temperature = temperature;
  s.min_p = min_p;
  s.top_p = 0.95f;
  s.top_k = 0;
  s.seed = seed;
  s.max_tokens = max_tokens;
  s.repeat_penalty = 1.0f;
  s.repeat_last_n = 64;
  return s;
}

static run_result run_once(boom_llm_model *model, const boom_token *prompt,
                           size_t n_prompt, boom_llm_sampling s) {
  run_result r;
  memset(&r, 0, sizeof r);
  boom_error *err = NULL;
  boom_llm_session *session = NULL;
  if (boom_llm_session_new(model, 512, &session, &err) != BOOM_OK)
    die("session_new", err);
  uint64_t reused = 0;
  if (boom_llm_prefill(session, prompt, n_prompt, &reused, &err) != BOOM_OK)
    die("prefill", err);
  uint32_t n = 0;
  if (boom_llm_decode(session, &s, token_cb, &r, &n, &err) != BOOM_OK)
    die("decode", err);
  boom_llm_session_free(session);
  check(n == r.n, "decode: callback count matches n_out");
  return r;
}

static int same_tokens(const run_result *a, const run_result *b) {
  if (a->n != b->n) return 0;
  return a->n == 0 || memcmp(a->tokens, b->tokens,
                             a->n * sizeof(boom_token)) == 0;
}

int main(void) {
  char default_path[4096];
  const char *path = getenv("SONICBOOM_QWEN36_GGUF");
  int ndev = 0;

  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    fprintf(stderr, "SKIP: no CUDA device\n");
    return 77;
  }
  if (!path || !*path) {
    snprintf(default_path, sizeof default_path,
             "%s/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", SONICBOOM_SRC_DIR);
    path = default_path;
  }
  if (!file_exists(path)) {
    fprintf(stderr, "SKIP: no %s\n", path);
    return 77;
  }

  boom_error *err = NULL;
  boom_llm_model *model = NULL;
  if (boom_llm_model_load(path, &model, &err) != BOOM_OK)
    die("model_load", err);

  const char *text = "The capital of France is";
  boom_token prompt[128];
  size_t n_prompt = 0;
  if (boom_llm_tokenize(model, text, strlen(text), prompt, 128, &n_prompt,
                        &err) != BOOM_OK)
    die("tokenize", err);
  check(n_prompt > 0, "tokenize produced a prompt");

  // Nonzero temperature + min_p: the full 64-token budget must be emitted
  // (before the fix only the first prefill-sampled token came out).
  const boom_llm_sampling s = sampling(0.8f, 0.05f, 12345, MAX_TOK);
  const run_result a = run_once(model, prompt, n_prompt, s);
  const run_result b = run_once(model, prompt, n_prompt, s);
  fprintf(stderr, "  temp=0.8 min_p=0.05: %u tokens (first=%u)\n", a.n,
          a.n ? (unsigned)a.tokens[0] : 0u);
  check(a.n == MAX_TOK,
        "temp=0.8 min_p=0.05 emits the full 64-token budget");
  check(same_tokens(&a, &b),
        "same seed reproduces the sampled stream token for token");

  // Greedy stays deterministic on the same model.
  const boom_llm_sampling g = sampling(0.0f, 0.0f, 0, MAX_TOK);
  const run_result ga = run_once(model, prompt, n_prompt, g);
  const run_result gb = run_once(model, prompt, n_prompt, g);
  fprintf(stderr, "  temp=0 greedy: %u tokens\n", ga.n);
  check(ga.n == MAX_TOK, "greedy emits the full 64-token budget");
  check(same_tokens(&ga, &gb), "greedy stream is deterministic");

  boom_llm_model_free(model);
  if (g_failures == 0) fprintf(stderr, "test_capi_sampling_moe: PASS\n");
  return g_failures == 0 ? 0 : 1;
}
