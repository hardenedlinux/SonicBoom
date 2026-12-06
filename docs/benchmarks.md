# Benchmarks: one harness per metric

Every published number has exactly one harness that produces it, and every
engine compared in a row is run through that same harness. A number from one
harness is never put in a ratio with a number from another, even when both are
called "code edit" or both report tok/s.

The reason is concrete: two harnesses that both loaded the same model
disagreed by up to 2x on the same workload (one measured a session of requests
with prefix reuse, the other a single request), and an engine comparison built
from different harnesses cannot separate the engine from the workload shape.

## The roles

| published metric | owning harness | engines it runs | what it fixes |
|---|---|---|---|
| code-edit rate | `tools/bench.sh --spec` (`codeedit-chat.scm` in-process on SonicBoom; `llama-codeedit.scm --chat` + `llama-server` on llama.cpp) | SonicBoom spec off / auto; llama.cpp no spec / ngram-mod | ten frozen edit requests, each one chat-templated user message, one generation length per turn; decode-only, the median of the turns' rates (pooled also printed) on both engines |
| code-edit and chat Output Decay, run-to-run floor | the Output Decay harness, through `tools/community-bench.sh --od` | SonicBoom spec off / default; llama.cpp no spec / ngram-mod; PolyStrata off / on | one frozen ten-turn prompt set, one rendered-bytes and token-id snapshot for every engine, OD by text bytes |
| chat rate | the same harness, chat prompt set | the same engines | the same, over ten fixed general prompts at a 512-token budget |
| decode at depth: `tg64`, d512, d4096, d16384, d32768 | `tools/community-bench.sh` (`longctx_bench`; `llama-bench` on the llama.cpp side) | SonicBoom, llama.cpp | one whole-call definition at each depth, speculation off |
| prefill whole-call: pp512, pp2048, pp8192 | `tools/community-bench.sh` (`prefill_bench`; `llama-bench -p n -n 0`) | SonicBoom, llama.cpp | `N / t_N` from position 0, the same definition as llama-bench `avg_ts` |
| agent multi-turn session trace | `workload_bench --workload codeedit` | SonicBoom | per-turn TTFT, decode and wall time over a sequence of edit requests in one session |
| spec regression headline (Qwen2.5-7B code edit) | `tools/bench/codeedit_bench`, spec off and auto | SonicBoom | the release gate's own floor; not a cross-engine row |
| server streamed code-edit rate | `tools/bench-serve.sh` | SonicBoom | the server path (HTTP + SSE), reported separately, never as a ratio against llama.cpp |
| constrained tool calls | `tools/bench-toolcall.sh` | SonicBoom, llama.cpp | JSON tool calls under a grammar, with pass/fail per call |

The code-edit row is the single-turn one: ten stateless edit requests, each
pasting one repository file and generating the file back. The agent multi-turn
trace is a different metric — a session of requests with prefix reuse between
them — and is not comparable to the code-edit rate. It used to print a
"code-edit trace" heading; it now prints "agent multi-turn trace" so the two
are not confused. The trace is engine-internal and is listed here so its
numbers are never mistaken for the cross-engine code-edit row.

## Test models

Every row is run on the fixed test set, and a number is only comparable when
the file behind it is the one below. The sizes are the local file sizes in
bytes; the sha256 values were computed from those local files.

| model | file | size | sha256 |
|---|---|---:|---|
| Gemma 4 E4B-it | `unsloth/gemma-4-e4b-it-GGUF` → `gemma-4-E4B-it-Q5_K_M.gguf` | 5,481,798,784 | `a5d6e634db151368d2caa4270fd32ab604d96c2d1291950586989f46d8e17d36` |
| Qwen2.5-7B-Instruct-1M | `ngxson/Qwen2.5-7B-Instruct-1M-Q4_K_M-GGUF` → `qwen2.5-7b-instruct-1m-q4_k_m.gguf` | 4,683,073,888 | `6dba997502a27b5f0c840346f45d9d62c0a04e6eb3cf72adc6c7ceb18804f380` |
| Qwen3.6-35B-A3B (MoE) | `ggml-org/Qwen3.6-35B-A3B-GGUF` → `Qwen3.6-35B-A3B-Q4_K_M.gguf` | 20,542,732,576 | `f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8` |

## Running a cross-engine row

The code-edit rate row is owned by `tools/bench.sh --spec`: SonicBoom runs
in-process through `codeedit-chat.scm` and the public C ABI (the Guile
binding's real backend, no HTTP), llama.cpp through `llama-server --chat`,
both on the same ten frozen requests rendered by the model's own chat template
and the same per-turn generation lengths. Decode time starts when prefill
returns, the definition llama-server reports as `predicted_ms`; the published
figure is the median of the ten turns' decode-only rates, and the pooled rate
over the ten turns is printed beside it.

The Output Decay harness owns the published Output Decay rows and the chat
rows. It lives with the engine runners, outside this tree, and
`community-bench.sh` drives it:

```sh
flock /tmp/sb-bench.lock tools/community-bench.sh MODEL LLAMA_BIN --od \
  --od-harness /path/to/output-decay/community.sh \
  --poly-strata /path/to/strata-poly
```

The harness takes the model and an output directory, starts every engine on
the same box, and writes `<out>/<tag>/od-report.txt`. It refuses to compute an
OD number unless every engine was shown to receive the same rendered prompt
bytes and the same prompt token ids; a reviewed exception is excluded from the
cross-engine numbers and reported on its own, never silently forgiven.

`--od` needs llama.cpp even when the row itself is SonicBoom: the canonical
prompt snapshot is rendered and tokenized by llama-server's own template, so it
is the authority every engine is checked against. PolyStrata is run when
`--poly-strata` or `SONICBOOM_POLYSTRATA_BIN` names its binary.

The `--spec` step that `community-bench.sh` already runs is the published
code-edit rate row, and it prints the SonicBoom arms' OD and floor from
`tools/output-decay` for the same prompt set. The `--od` step is the published
Output Decay record: it runs every engine through one rendered snapshot,
including llama.cpp's ngram-mod decay.

## Spec identity check

Speculative decoding is a path, not an arithmetic change: the same model and
prompt must produce the same tokens with `SONICBOOM_SPEC=off` and with
`SONICBOOM_SPEC=auto`. `tools/spec-identity-ab.sh` runs the release gate's own
code-edit harness (`tools/bench/codeedit_bench`) in both arms and compares every
turn's token hash:

```sh
tools/spec-identity-ab.sh                 # gemma4, qwen7b, qwen36
tools/spec-identity-ab.sh qwen36          # one model
tools/spec-identity-ab.sh --reps 3 gemma4
```

The config names are `gemma4` (`$SONICBOOM_GEMMA_GGUF`), `qwen7b`
(`$SONICBOOM_QWEN_GGUF`) and `qwen36` (`$SONICBOOM_QWEN36_GGUF`); the logs are
kept under `${SPEC_IDENTITY_WORK:-/tmp/spec-identity}`. It is a token check,
not a rate metric, and it takes `/tmp/sb-bench.lock` because both arms run on
the GPU. The autotuner's side of the same rule is described in
[tuning.md](tuning.md).

## Prompt sets and Output Decay

The metric's definition, the prompt sets and the snapshot rule are in
[output-decay.md](output-decay.md). The decode and prefill definitions are in
[benchmark.md](benchmark.md). Raw logs, exact commands and engine versions for
each release's comparison are kept with that release's measurement record; the
public tree carries the tools, not the recorded runs.
