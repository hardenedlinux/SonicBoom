# SonicBoom benchmark

How SonicBoom is measured, what its numbers mean, and the numbers current as of
this commit. The canonical harness is [`tools/bench.sh`](../tools/bench.sh); it
reprints every table below on any machine, and
[`tools/sb-report.sh`](../tools/sb-report.sh) prints the hardware and the exact
build that produced it. Which harness owns each published metric, and how the
cross-engine code-edit and chat rows are run, is in
[benchmarks.md](benchmarks.md).

## What is measured

The canonical metric set is fixed so that numbers from different sessions stay
comparable. All of it is the CUDA spine with the whole model resident on the GPU
(llama.cpp side: `-ngl 99`):

| metric | meaning |
|---|---|
| `tg64` | decode 64 tokens from position 0 |
| `d512` | decode 64 tokens at KV depth 512, speculation off |
| `d512-spec` | the same segment with speculation left to the startup probe |
| `pp512` | whole-call prefill of a 512-token prompt from position 0 (`N / t_N`, the same definition as llama-bench `avg_ts`) |
| `reuse` | 512-token prefix + 64-token continuation, first-token latency through the prefix cache |

The decode tools warm the exact `(model, n_ctx)` runtime before the timed
region, so graph/plan build and CUDA-graph capture are never counted. `pp512`
is the whole N-token prefill from position 0 (`pp_whole_tok_s`), the same
definition as llama-bench's `-p n -n 0` `avg_ts`; it is not the wall time of a
first cold prefill. The per-token marginal rate (`pp_marginal_tok_s`) remains in
`prefill_bench`'s `RESULT` line as a diagnostic.

### Prefill session lifecycle

A session owns its KV cache, and every execution runtime is bound to that cache
and keyed by its identity. What a prefill number means therefore depends on how
many sessions the run creates and where the one-time build is charged.
[`prefill_bench`](../tools/baseline/prefill_bench.cpp) separates the two
scenarios and never mixes them; both use the same code on every revision of the
library, so old and new measurements stay comparable.

- **reused** (`RESULT prefill ... session=reused`) is the canonical throughput.
  One session is created before measurement; its KV cache, decode runtime,
  prefill segment plans and captured full-chunk graph are built once
  (`first_prefill_ms`), then every repetition runs the same full prefill with
  only the logical prefill state reset (`filled_tokens` cleared — no KV
  reallocation and no runtime rebuild). The timed region contains prefill
  execution only.
  - `pp_whole_tok_s` = `N / t_N`, where `t_N` is the timed N-token prefill
    from position 0, median over the repetitions. This is the canonical
    throughput and llama-bench's `avg_ts` definition.
  - `pp_wall_tok_s` = `N / t_wall`, the device-walled steady-state throughput.
  - `pp_marginal_tok_s` = `(N - n0) / (t_N - t_n0)`, the per-token cost with
    the per-call constant removed; a diagnostic, not the table cell. All times
    are from that session. The cancellation baseline `n0` takes the *same
    execution path*:
    `n0 = n/2` for `n <= chunk` (both one uncaptured batched segment) and
    `n0 = n - chunk` for `n > chunk` (the delta is exactly one full chunk,
    with the final partial segment identical in both runs). A one-token call
    is never used: it takes the single-column kernels and skips the prefill
    segment/capture path, so it cancels costs that were never added.
- **fresh** (`RESULT prefill_fresh*`) reports session lifecycle cost, not
  throughput. Every repetition creates and destroys a session exactly as
  `boom_llm_session_new`/`boom_llm_session_free` do. `session_create_ms` is the KV
  allocation plus the session-bound runtime warm-up; `first_prefill_ms` is that
  session's first prefill (segment plan build, capture when `N > chunk`,
  execution); `e2e_ms` is their sum — what a server creating one session per
  request pays. Runtimes are released between repetitions, so the measurement
  does not accumulate sessions or device memory.
- An untimed warm-up session/prefill precedes both sections, so
  `first_prefill_ms` means the session's own build (segment plan, capture), not
  one process's first kernel load.

Compare numbers produced by the same mode. Reading a per-request measurement
(session creation inside the timed region) against a steady-state one is what
makes a session-ownership change look like a kernel regression; `tools/bench.sh`
uses the reused mode.

## Baselines

llama.cpp is the reference baseline, not an oracle: the same GGUF file, the same
machine, the same session, `llama-bench -ngl 99`. SonicBoom's correctness
reference is its own CPU path (and the committed goldens). A number without a
baseline row is a regression check, not a claim.

A routed-expert model does not fit an 8 GB card with every weight in VRAM.
`tools/bench.sh` reads `expert_count` from the GGUF key-value block; when it is
non-zero, every llama.cpp arm (llama-bench and llama-server alike) keeps the
experts of the first L layers on the host with `--n-cpu-moe L`. L is chosen by
probing from 0 upward in steps of 4 with llama-bench until the model loads: the
smallest count that allocates leaves the most weights on the GPU, so the
reference runs as fast as the card allows rather than at an arbitrary split.
A build without `--n-cpu-moe` uses `-ot '\.ffn_(up|down|gate)_exps\.=CPU'`
instead (no layer count is needed there); a build with neither skips the
llama.cpp column and says so. Dense models (no `expert_count` key) run the
exact commands they always did. The chosen arguments are printed in the run's
reproduction header.

## Run protocol

- Every metric is the **median of independent process runs** (`--runs`,
  default 3). Each underlying tool ends its output with one machine-readable
  `RESULT ...` line; the script parses that, never free text.
- Both runtimes use the same GGUF, on the same machine, in the same session.
- The GPU clock is pinned for the run (`nvidia-smi -lgc`, released on exit with
  `-rgc`); an unpinned clock drifts by more than the effects being compared.
  When pinning is impossible the run is not clock-homogeneous and the script
  reports the SM clock it actually ran at (min/median/max).
- Measurement jobs run alone on an idle GPU under `/tmp/sb-bench.lock`; a run
  that overlapped other load is re-measured rather than reported.

## Current numbers

Medians of 3 process runs, both runtimes on the same GGUF in the same session,
on the machine in [Conditions](#conditions). Every claim is bounded by that: one
GPU, one quant file.

The decode and prefill tables below cover two language models: Gemma 4 E4B
(d64 dense) and Qwen2.5-7B-Instruct-1M (d128 grouped-query attention, GQA-7).
The code-editing table covers Gemma 4 E4B and Qwen2.5-7B; Qwen3.6-35B-A3B
(routed experts) appears in the chat rows. The Gemma table
below was recorded with the Q3_K_M file; the file the tools default to, and the
model list in [Conditions](#conditions), name Q5_K_M. The prefill rows in these
two tables were recorded under the pre-round-14 per-token definition and are
labelled accordingly; `tools/bench.sh` now reports the whole-call rate.

**Gemma 4 E4B-it Q3_K_M** (RTX 3050 8 GB, sm_86)

| metric | SonicBoom | llama.cpp | ratio |
|---|---:|---:|---:|
| **Decode**, 64-step steady state | **53.3 tok/s** | 44.9 tok/s | **1.19×** |
| Decode at KV depth 512 | **52.7 tok/s** | 44.3 tok/s | **1.19×** |
| Prefill, 512-token prompt (marginal, pre-round-14 definition) | 2261.7 tok/s | 1998.7 tok/s | 1.13× |
| Prefix reuse, 512-token prefix + 64 new | 51.1 ms to first token | — | — |

**Qwen2.5-7B-Instruct-1M Q4_K_M** (d128/GQA-7, same machine)

| metric | SonicBoom | llama.cpp | ratio |
|---|---:|---:|---:|
| **Decode**, 64-step steady state | 41.0 tok/s | 43.5 tok/s | 0.94× |
| Decode at KV depth 512 | 40.6 tok/s | 43.2 tok/s | 0.94× |
| Prefill, 512-token prompt (marginal, pre-round-14 definition) | 1598.2 tok/s | 1589.9 tok/s | 1.01× |
| Prefix reuse, 512-token prefix + 64 new | 62.7 ms to first token | — | — |

Gemma decodes 1.19× ahead of llama.cpp at depth 0, and Qwen2.5-7B is 6%
behind at depths 0 and 512. Prefill is ahead on Gemma (1.13×, the converged
`boom_fattn` path) and level on Qwen2.5-7B at 512 tokens (1.01×); it falls
behind as the prompt grows (see [Long-context tiers](#long-context-tiers)).
Prefix reuse has no llama.cpp counterpart
(`llama-bench` cannot measure it), so it is reported as first-token latency
only; the exactness claim beside it is a test, not a benchmark — a reuse
continuation is token-identical to a full prefill (`test_guarantees` covers the
public contract; the exhaustive prefix-length sweep is an engine regression
suite maintained separately).

The doc here reports the latest published measurement of each model (Gemma 4
from v0.0.4; Qwen2.5-7B from the v0.0.6 run); the current release's code-edit
and chat rows are in [Code editing](#code-editing).

SM clock medians over the published runs: 1927 MHz (Gemma, v0.0.4), 1867 MHz
(Qwen2.5-7B, code-edit run) and 1882 MHz (Qwen2.5-7B, long-context run); the
script prints its own clock readings per run.

## Long-context tiers

The same model and session, `tools/bench.sh --long`: decode is 64 tokens at
the given KV depth, prefill is the whole prompt. Medians of 3 process runs;
both runtimes on the same GGUF in the same session.

**Qwen2.5-7B-Instruct-1M Q4_K_M** (d128/GQA-7)

| tier | SonicBoom | llama.cpp | ratio |
|---|---:|---:|---:|
| d4096 | 38.3 tok/s | 41.4 tok/s | 0.92× |
| d8192 | 36.6 tok/s | 39.6 tok/s | 0.93× |
| d16384 | 33.2 tok/s | 36.4 tok/s | 0.91× |
| d32768 | 28.5 tok/s | 31.3 tok/s | 0.91× |
| pp4096 | 1536.4 tok/s | 1540.6 tok/s | 1.00× |
| pp8192 | 1437.6 tok/s | 1443.0 tok/s | 1.00× |
| pp16384 | 1263.1 tok/s | 1278.5 tok/s | 0.99× |
| pp32768 | 1022.4 tok/s | 1045.8 tok/s | 0.98× |

Decode stays within 0.91–0.93× of llama.cpp out to 32K. With the row-owning
FA2 prefill kernel enabled by default, long-prompt prefill tracks llama.cpp at
0.98–1.00× all the way to 32K tokens (from `r21-part7/qwen7b/bench.log`).

## Code editing

The code-editing measurement is ten frozen edit requests in
[`tools/bench/codeedit`](../tools/bench/codeedit). `manifest.tsv` lists each
turn's index, source path, sha256 and `add_special` flag; `NN.instruction` is
the edit request and `NN.file` the pasted source. A turn is one user message —
the instruction text followed by the file text — rendered through the model's
own chat template exactly as the shipped server renders it, and its generation
length is the pasted file's own token count, so the reply has to return the
whole file.

`tools/bench/codeedit-chat.scm` runs the turns in-process through the Guile
binding's real backend (the public C ABI, no HTTP) on one session, greedy,
seed 1234: prefill the rendered prompt, then decode the file's token count.
Decode time starts when prefill returns, the definition llama-server reports
as `predicted_ms`, so the two engines are timed from the same point. The
speculative arm is chosen with `SONICBOOM_SPEC=off|auto`. Each turn prints its
prompt length, generation length, decode time and a cumulative token hash, and
each rep prints the pooled rate over the ten turns; the published figure is
the median of the ten turns' decode-only rates, which `bench.sh` computes for
every arm.

`tools/bench/llama-codeedit.scm --chat` runs the same turns through
llama-server:

```sh
llama-server -m GGUF -ngl 99 -fa on -np 1 --no-webui --seed 1234 \
             -c CTX --port PORT [--spec-type ngram-mod]
```

with every other speculative option at its server default. Each turn posts to
`/v1/chat/completions` with the turn as the sole user message, `temperature`
0, `top_k` 1, `top_p` 1.0, `min_p` 0.0, `repeat_penalty` 1.0, `seed` 1234,
`cache_prompt` true, the file's token count as `max_tokens`, and stops at the
turn-end token; `prompt_n`, `predicted_n` and `predicted_ms` are read from the
reply's `timings`. Before a turn is timed, the server renders the same message
through `/apply-template` and tokenizes it through `/tokenize`, so both engines
are shown to receive the same request. The context `tools/bench.sh --spec`
passes is `codeedit_bench --ctx-only`'s smallest raw context plus 128 tokens of
template margin.

The arms are SonicBoom spec off and spec auto and, unless `--no-llama`,
llama.cpp no spec and ngram-mod, each `--runs` times (ngram-mod starts a fresh
server per rep because the n-gram container is per server). Identity is per
turn: a SonicBoom auto rep is identical to the off arm when all ten token
hashes match, and a llama.cpp ngram-mod rep is identical when all ten generated
texts match the no-spec arm byte for byte. `tools/bench.sh MODEL --spec` runs
all four arms and prints the table.

The same table carries the SonicBoom arms' Output Decay. Each SonicBoom rep
writes every turn's generated text (`--out DIR`, one file per turn under
`DIR/repR/`), and [`tools/output-decay`](../tools/output-decay) compares the
spec-off and spec-auto rep 0 directories turn by turn over text bytes — the
[Output Decay](output-decay.md) definition, not a token-id surrogate. The row
next to the auto arm's rate is OD auto vs off (0% means the accelerated answer
is byte-for-byte the plain one), and the line under the table is the
run-to-run floor: the same comparison between two auto reps, the engine's own
reproducibility with no setting changed. `--runs 1` measures no floor; the
default `--runs 3` does. llama.cpp's arms are not given an OD column here: its
outputs are already compared against its own no-spec run by the identity
count.

`codeedit_bench` (the same turn set with the raw, unwrapped prompt) remains the
release gate's own instrument; its numbers are not a cross-engine row.

### Published numbers

The code-edit rows are `tools/bench.sh --spec`'s ([benchmarks.md](benchmarks.md)):
SonicBoom runs in-process through the Guile binding's real backend (the public
C ABI, no HTTP), llama.cpp through `llama-server --chat`, on the same ten
frozen turns, each one user message rendered through the model's own chat
template. Decode time starts when prefill returns, the definition llama-server
reports as `predicted_ms`; each cell is the median of the ten turns' decode-only
rates, and every arm ran three times (the pooled rate is printed beside it).

| model | SonicBoom spec off | SonicBoom default | llama.cpp no spec | llama.cpp ngram-mod |
|---|---:|---:|---:|---:|
| Gemma 4 E4B Q5_K_M | 46.3 | 657.3 | 45.5 | 471.3 |
| Qwen2.5-7B Q4_K_M | 38.8 | 518.6 | 41.6 | 376.2 |

SonicBoom's default arm is bit-identical to its own spec-off arm on all ten
turns for both models: Output Decay 0.0000%, run-to-run floor 0.0000%.
Speculation buys 13.4× on Qwen2.5-7B's decode (38.8 → 518.6 tok/s) and 14.2×
on Gemma 4 E4B's (46.3 → 657.3). Qwen3.6-35B-A3B's code-edit row predates this
basis and is not re-published; its chat row is below.

The chat rows are the Output Decay harness's: one rendered prompt snapshot
feeds every engine, each cell is the request-to-last-token aggregate with time
to first token included, and the budget is 512 tokens. The Qwen3.6 llama.cpp
cells use `--n-cpu-moe 30`, the split at which its rows through 16K context fit
this card.

| model | SonicBoom spec off | SonicBoom default | llama.cpp no spec | llama.cpp ngram-mod |
|---|---:|---:|---:|---:|
| Gemma 4 E4B Q5_K_M | 45.2 | 43.0 | 46.5 | 46.4 |
| Qwen2.5-7B Q4_K_M | 39.2 | 38.0 | 42.7 | 42.5 |
| Qwen3.6-35B-A3B Q4_K_M | 18.9 | 18.9 | 22.0 | 22.0 |

On chat, where drafting rarely pays, speculation costs a little.

llama.cpp's ngram-mod changes its own plain output: Gemma 11.93% mean /
12.30% pooled of reply bytes (turns 01 and 07; 13.26% / 13.44% excluding
prompt 03), Qwen2.5-7B 10.36% / 8.66% (turns 02 and 03; 7.59% / 5.94%
excluding 03 and 06), Qwen3.6 12.94% / 14.76% (turns 03 and 07; 14.38% /
16.76% excluding 06). The excluded prompts are the ones whose prompt token
ids differ between engines while the rendered bytes match (control-token
spelling); the harness reports them separately rather than silently.
llama.cpp's run-to-run floor is 0.0000% on every row, so that decay is the
speculation, not noise.

The numbers above are the published rows; `tools/bench.sh MODEL --spec` prints
the code-edit rows on your GPU, and the Output Decay harness prints the chat
and Output Decay rows.

## Server streaming

The server's rows are the same ten code-edit turns sent to SonicBoom's own
OpenAI-compatible server as ten separate streamed requests, so they measure the
request path (HTTP, chat template, SSE) as a client sees it, not the C ABI.
`tools/bench-serve.sh` is the command:

```sh
tools/bench-serve.sh models/qwen2.5-7b-instruct-1m-q4_k_m.gguf --runs 3
```

The tree's server serves `/v1/chat/completions` and no raw `/v1/completions`,
so each turn's prompt (the instruction followed by the file, as in the code
editing measurement) goes as the sole user message and the chat template owns
the special tokens. The request is greedy (`temperature` 0, `top_k` 1), streams
(`stream` true), and asks for usage (`stream_options.include_usage`): a turn's
generated-token count is the server's own `completion_tokens`, not a count of
chunks. Each turn's `max_tokens` is the pasted file's own token count, the
same per-turn budget the code-edit row uses.

The arms are SonicBoom spec off (`SONICBOOM_SPEC=off`) and default (unset, the
startup probe decides). Each arm runs `--runs` (default 3) fresh server
processes; a rep is one server start, one pass over the ten turns, one server
stop, with the process exit and the port release confirmed. The rate is total
generated tokens over the summed wall time from each request to its `[DONE]`;
the arm's number is the median over its reps. Identity is per turn: the off
arm's first rep is the reference, and a rep is identical when all ten turns'
texts hash the same.

The streaming rows are listed separately, not as a ratio against llama.cpp:
`tools/bench/llama-codeedit.scm` talks to llama-server's `/completion` with the
raw turn prompt, which is a different request path. The script's table says so
in its own heading.

`tools/community-bench.sh --serve` runs the same command as its fifth step into
the same log.

## Correctness gates

A performance number is only reported for a build that passes:

- the full test suite (`ctest --test-dir build`), CUDA on and off;
- the public guarantee check (`test_guarantees`): determinism, prefix-reuse
  identity, KV-capacity independence and speculative-decoding identity on the
  published models;
- the decode golden (engine regression suite): the committed llama.cpp
  multi-token stream is reproduced on the CPU path, and the CUDA path is
  compared per token (GPU lanes may diverge only at near-ties, with the first
  divergent step and top-1/top-2 margin recorded);
- the numerics gate for the active profile (`tools/sb-numerics`): strict is the
  historical f32-KV path; standard (f16 KV) must stay inside its acceptance
  gate — perplexity delta, KL, same-top, top-1 agreement, determinism and
  prefix-reuse identity.

SonicBoom guarantees exactly three properties: (1) determinism — same input,
same output, every run; (2) prefix-reuse identity — output does not depend on
whether, or where, a prefix was reused; (3) KV-capacity independence — output
does not depend on `n_ctx`. Prefill-vs-decode identity is **not** guaranteed:
a batched prefill and the same tokens fed one at a time may use different
arithmetic. Speculative decoding on/off is nevertheless **bit-identical**: the
verify step uses decode arithmetic for every row (`test_guarantees` compares
on/off on the public models).

## Conditions

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050, 8 GB, compute 8.6 |
| Driver / CUDA | 595.84 (CUDA 13.2 driver API); nvcc 13.0.48 (CUDA 13.0 build) |
| CPU | AMD Ryzen 5 5500 (6C/12T, Zen 3), PCIe 3.0 |
| RAM | 32 GB DDR4-2400, single channel |
| Host | Desktop, Ubuntu 24.04, Linux 6.8, x86-64, g++-13, build type Release |
| Gemma model | [`unsloth/gemma-4-e4b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-e4b-it-GGUF) → `gemma-4-E4B-it-Q5_K_M.gguf` (5,481,798,784 bytes, sha256 `a5d6e634db151368d2caa4270fd32ab604d96c2d1291950586989f46d8e17d36`) |
| Qwen2.5-7B model | [`ngxson/Qwen2.5-7B-Instruct-1M-Q4_K_M-GGUF`](https://huggingface.co/ngxson/Qwen2.5-7B-Instruct-1M-Q4_K_M-GGUF) → `qwen2.5-7b-instruct-1m-q4_k_m.gguf` (4,683,073,888 bytes, sha256 `6dba997502a27b5f0c840346f45d9d62c0a04e6eb3cf72adc6c7ceb18804f380`) |
| Qwen3.6-35B-A3B model | [`ggml-org/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) → `Qwen3.6-35B-A3B-Q4_K_M.gguf` (20,542,732,576 bytes, sha256 `f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8`) |
| llama.cpp | commit `43fe9c642`, CUDA 13.0 build (`build-cuda13`), `llama-bench -ngl 99` |
| SonicBoom build | `tools/sb-report.sh`: git commit, CUDA archs actually compiled, LLVM version |

The comparison is against llama.cpp at the commit above; newer versions may be
faster or slower. A greedy token stream agrees with llama.cpp except at
llama.cpp's own near-ties, where a different prefill batch geometry flips the
last-place logits (first divergent step and top-1/top-2 margin recorded by the
tests).

## Reproduce

```sh
# canonical table for one model (SonicBoom; set LLAMA_BIN to add the
# llama.cpp column and the ratios — llama-bench and llama-server are taken
# from that directory; --no-llama measures SonicBoom alone)
LLAMA_BIN=$LLAMA_ROOT/build-cuda13/bin \
  tools/bench.sh models/gemma-4-E4B-it-Q5_K_M.gguf

# one metric by hand, e.g. decode at depth 512 (model from SONICBOOM_GEMMA_GGUF)
SONICBOOM_GEMMA_GGUF=models/gemma-4-E4B-it-Q5_K_M.gguf \
  tools/baseline/longctx_bench --depth 512 --steps 64

# baseline (llama.cpp, same GGUF and machine)
$LLAMA_ROOT/build-cuda13/bin/llama-bench \
  -m models/gemma-4-E4B-it-Q5_K_M.gguf -p 512 -n 64 -ngl 99 -r 1

# extended-context tiers: decode at depth 4K/8K/16K/32K and prefill 4K–32K
LLAMA_BIN=$LLAMA_ROOT/build-cuda13/bin \
  tools/bench.sh models/gemma-4-E4B-it-Q5_K_M.gguf --long

# correctness
ctest --test-dir build
```

If the CUDA 13.0 toolkit is installed outside the dynamic-loader path (as on
the reference machine, under `$HOME/opt/cuda-13.0`), prefix the commands that
load CUDA with `LD_LIBRARY_PATH=$CUDA13/lib64:$LD_LIBRARY_PATH`, where
`$CUDA13` is that toolkit root; otherwise both llama.cpp's `libcudart.so.13`
and SonicBoom's `libsonicboom.so` fail to resolve their CUDA runtime. The
CTest suite sets the variable itself.

## Standard run

The standard run on Qwen2.5-7B-Instruct-1M, in three commands:

```sh
export CUDA_VISIBLE_DEVICES=0
MODEL=models/qwen2.5-7b-instruct-1m-q4_k_m.gguf
LLAMA=/path/to/llama.cpp/build/bin

# 1. What is being measured
tools/sb-report.sh --model "$MODEL" --no-bench
git -C /path/to/llama.cpp rev-parse --short HEAD

# 2. Code editing, speculation off and on, SonicBoom and llama.cpp
LLAMA_BIN="$LLAMA" tools/bench.sh "$MODEL" --runs 3 --spec

# 3. Plain decode and prefill, short and long context
LLAMA_BIN="$LLAMA" tools/bench.sh "$MODEL" --runs 3 --long
```

`LLAMA_BIN` names the llama.cpp build directory; `tools/bench.sh` takes both
`llama-bench` and `llama-server` from it (`LLAMA_BENCH` and `LLAMA_SERVER`
name the programs individually, and an explicit value wins). Without
`--no-llama` a missing program stops the run before anything is measured,
because a comparison table without its reference is not a result. The run
prints the command line, the environment it started with, the two paths and
their `--version` lines; when the commit is not `43fe9c642` — the one the
published ratios are measured against — it warns that the ratios are not
comparable with the README.

The optional export/import pair checks cross-machine identity of the code-edit
token streams:

```sh
tools/bench.sh "$MODEL" --no-llama --spec --tune-export qwen7b-tune.tar
tools/bench.sh "$MODEL" --runs 1 --no-llama --spec --tune-import qwen7b-tune.tar
```

## Community runs

Numbers from other people's hardware are collected in the README's *Community
results* section, as reported and marked not reproduced by us. The copy-paste
standard run — hardware/build record, canonical bench, extended-context tiers,
clock pinning and what to send — is
[README: Reproduce the table](../README.md#reproduce-the-table).

One command runs those steps in order and writes every line of their output to
one log:

```sh
tools/community-bench.sh <model.gguf> <llama.cpp/build/bin> [--runs N] [--no-llama] [--serve]
```

`--serve` adds the [server streaming](#server-streaming) step as a fifth step.

It calls the existing scripts unchanged and does no measurement of its own; a
step that fails stops the run. The manual steps are listed in the README
section above, and its log is what a submission is made from.

Earlier per-release results threads:

- 0.0.3: [#1](https://github.com/hardenedlinux/SonicBoom/issues/1),
  [#2](https://github.com/hardenedlinux/SonicBoom/issues/2)
- 0.0.4: [#3](https://github.com/hardenedlinux/SonicBoom/issues/3)
- 0.0.5: [#4](https://github.com/hardenedlinux/SonicBoom/issues/4)

A community submission follows the same protocol as the published numbers:

- both runtimes on the same GGUF, on the same machine, in the same session;
- medians of 3 independent process runs (`--runs 3`);
- one GPU at a time, idle, with no other measurement running;
- the SM clock either pinned or reported as min/median/max — `tools/bench.sh`
  samples it only inside each item's measurement window and prints min, median,
  max and the sample count per item, plus one summary over all the windows;
- the hardware, driver, SonicBoom build and llama.cpp commit included with the
  numbers — the harness prints the llama.cpp `--version` lines and commit. The
  published ratios are against commit `43fe9c642`; a run against another commit
  says so on its own output, and its ratios are not comparable with the
  README's.

A submission that omits the conditions is reported as a regression check, not
as a published ratio.
