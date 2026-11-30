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

/* test_capi_token_batch.c — batched token delivery matches per-token delivery.
 *
 * boom_llm_session_set_token_batch_callback lets a decode step hand its whole
 * run of tokens to one callback instead of entering a per-token callback once
 * per token. The delivered stream must be the same tokens, in the same order:
 *
 *  1. the same greedy prompt decoded with the per-token callback and with a
 *     batch callback registered produces identical token ids;
 *  2. the batch callback is entered, and its batches sum to the reply;
 *  3. a decode with a batch callback installed and a non-NULL per-token cb is
 *     BOOM_ERR_BINDING (one delivery channel per call);
 *  4. clearing the registration lets a per-token decode run again, with the
 *     same stream.
 *
 * Skips (exit 77) without the Qwen2.5-7B model or a CUDA device.
 */

#include <sonicboom/capi.h>

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOK 128

static int g_failures = 0;

static void check(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "  FAIL: %s\n", what);
    ++g_failures;
  }
}

static void check_status(boom_status st, boom_error *err, const char *what) {
  if (st != BOOM_OK) {
    fprintf(stderr, "%s: %s\n", what, err ? boom_error_message(err) : "(none)");
    if (err) boom_error_free(err);
    exit(1);
  }
}

typedef struct {
  boom_token tokens[MAX_TOK];
  int n;
  int calls;          // batch callback entries
  size_t max_batch;   // largest batch seen
  size_t summed;      // tokens over all batches
} run_state;

static int token_cb(void *user, boom_token token) {
  run_state *r = (run_state *)user;
  if (r->n < MAX_TOK) r->tokens[r->n++] = token;
  return 0;
}

static size_t batch_cb(void *user, const boom_token *tokens, size_t n) {
  run_state *r = (run_state *)user;
  ++r->calls;
  if (n > r->max_batch) r->max_batch = n;
  r->summed += n;
  for (size_t i = 0; i < n && r->n < MAX_TOK; ++i) r->tokens[r->n++] = tokens[i];
  return n;  // take the whole batch
}

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

int main(void) {
  char model_path[4096];
  snprintf(model_path, sizeof model_path, "%s/models/%s", SONICBOOM_SRC_DIR,
           "qwen2.5-7b-instruct-1m-q4_k_m.gguf");
  FILE *mf = fopen(model_path, "rb");
  if (!mf) {
    fprintf(stderr, "SKIP: %s absent\n", model_path);
    return 77;
  }
  fclose(mf);
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    fprintf(stderr, "SKIP: no CUDA device\n");
    return 77;
  }

  boom_error *err = NULL;
  boom_llm_model *model = NULL;
  check_status(boom_llm_model_load(model_path, &model, &err), err,
               "model_load");

  const char *text = "The capital of France is";
  boom_token prompt[256];
  size_t n_prompt = 0;
  check_status(boom_llm_tokenize(model, text, strlen(text), prompt, 256,
                                 &n_prompt, &err),
               err, "tokenize");

  boom_llm_sampling smp;
  memset(&smp, 0, sizeof smp);
  smp.struct_size = sizeof smp;
  smp.max_tokens = 32;  // greedy: temperature 0

  // The three runs differ only in how tokens are delivered.
  enum { RUN_PLAIN, RUN_BATCH, RUN_CLEARED, RUNS };
  run_state runs[RUNS];
  memset(runs, 0, sizeof runs);
  for (int k = 0; k < RUNS; ++k) {
    boom_llm_session *session = NULL;
    check_status(boom_llm_session_new(model, 1024, &session, &err), err,
                 "session_new");
    uint64_t reused = 0;
    check_status(boom_llm_prefill(session, prompt, n_prompt, &reused, &err),
                 err, "prefill");

    uint32_t produced = 0;
    if (k == RUN_BATCH) {
      check_status(boom_llm_session_set_token_batch_callback(
                       session, batch_cb, &runs[k], &err),
                   err, "set_token_batch_callback");
      // (3) one delivery channel per call: a per-token cb beside a batch
      // callback is a binding error, and nothing is decoded.
      boom_error *berr = NULL;
      const boom_status bad = boom_llm_decode(session, &smp, token_cb,
                                              &runs[k], &produced, &berr);
      check(bad == BOOM_ERR_BINDING,
            "(3) per-token cb beside a batch callback is BOOM_ERR_BINDING");
      check(produced == 0, "(3) the refused decode produced no token");
      if (berr) boom_error_free(berr);
      check_status(boom_llm_decode(session, &smp, NULL, NULL, &produced, &err),
                   err, "decode (batch)");
      check_status(boom_llm_session_set_token_batch_callback(session, NULL,
                                                             NULL, &err),
                   err, "clear_token_batch_callback");
    } else if (k == RUN_CLEARED) {
      // (4) a registration that is cleared leaves the per-token path working.
      check_status(boom_llm_session_set_token_batch_callback(
                       session, batch_cb, &runs[k], &err),
                   err, "set_token_batch_callback (clear test)");
      check_status(boom_llm_session_set_token_batch_callback(session, NULL,
                                                             NULL, &err),
                   err, "clear_token_batch_callback (clear test)");
      check_status(boom_llm_decode(session, &smp, token_cb, &runs[k],
                                   &produced, &err),
                   err, "decode (after clear)");
    } else {
      check_status(boom_llm_decode(session, &smp, token_cb, &runs[k],
                                   &produced, &err),
                   err, "decode (per-token)");
    }
    check(produced == smp.max_tokens, "decode produced max_tokens tokens");
    check(runs[k].n == (int)produced,
          "the callbacks saw every produced token");
    boom_llm_session_free(session);
  }

  // (1) identical tokens through both channels and again after a clear.
  check(runs[RUN_PLAIN].n == runs[RUN_BATCH].n,
        "(1) batch and per-token runs produced the same token count");
  check(memcmp(runs[RUN_PLAIN].tokens, runs[RUN_BATCH].tokens,
               sizeof(boom_token) * (size_t)runs[RUN_PLAIN].n) == 0,
        "(1) batch delivery produces the per-token stream");
  check(runs[RUN_CLEARED].n == runs[RUN_PLAIN].n &&
            memcmp(runs[RUN_PLAIN].tokens, runs[RUN_CLEARED].tokens,
                   sizeof(boom_token) * (size_t)runs[RUN_PLAIN].n) == 0,
        "(4) the stream is unchanged after the batch callback is cleared");

  // (2) the batch callback was used, and its batches partition the reply.
  check(runs[RUN_BATCH].calls > 0, "(2) the batch callback was entered");
  check(runs[RUN_BATCH].summed == (size_t)runs[RUN_BATCH].n,
        "(2) the batches sum to the delivered tokens");

  printf("test_capi_token_batch: %d tokens, %d batch calls, max batch %zu: %s\n",
         runs[RUN_BATCH].n, runs[RUN_BATCH].calls, runs[RUN_BATCH].max_batch,
         g_failures == 0 ? "PASS" : "FAIL");

  boom_llm_model_free(model);
  return g_failures == 0 ? 0 : 1;
}
