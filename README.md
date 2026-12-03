# SonicBoom

<img src="assets/sonic-boom-logo.webp" height="600">

**A native tensor runtime. No Python. One `.so`.**

On a desktop RTX 3050, SonicBoom edits code at **657 tok/s with Gemma 4 E4B
and 519 tok/s with Qwen2.5-7B** — decode to decode, 1.39× and 1.38×
llama.cpp's fastest speculative mode. Its output is identical, bit for bit,
with speculation on or off; llama.cpp's differs from its own plain output on
2 of the 10 turns.

SonicBoom is written from the ground up in C++ and CUDA, exposed through a
stable C ABI, with GNU Guile as its first-class language. No Python
interpreter, pip or wheel tree is involved in inference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="SonicBoom: fast, exact and lean. The stack runs from Guile, C or an OpenAI-compatible server through one libsonicboom.so to the runtime, the Boom IR compiler, SonicBoom's own kernels and the GPU. Each speculative step drafts tokens, verifies them in one pass with every row bit-identical to a plain decode step, and commits them unchanged; kernel choices are tuned at load and sealed." src="assets/architecture.svg" width="100%">
</picture>

## Numbers

**Code editing, speculative decoding** ¹ on an RTX 3050 8 GB: the same GGUF on
both engines, ten frozen turns, each a single chat-templated user message. The
rate is decode-only, the median of the ten turns over three runs
(llama-server's `predicted_n / predicted_ms` definition).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/draft-spec-od-gemma-dark.svg">
  <img alt="Gemma 4 E4B code editing on an RTX 3050: SonicBoom decodes 657 tok/s speculative and llama.cpp 471 tok/s, 1.39×. Output decay 0.0000% for SonicBoom, 11.93% for llama.cpp." src="assets/draft-spec-od-gemma.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/draft-spec-od-dark.svg">
  <img alt="Qwen2.5-7B code editing on an RTX 3050: SonicBoom decodes 519 tok/s speculative and llama.cpp 376 tok/s, 1.38×. Output decay 0.0000% for SonicBoom, 10.36% for llama.cpp." src="assets/draft-spec-od.svg" width="100%">
</picture>

| Model | SonicBoom | llama.cpp | SonicBoom / llama.cpp | Identical to its plain output (SonicBoom / llama.cpp) |
|---|---:|---:|---:|---:|
| **Gemma 4 E4B Q5_K_M** | **657.3 tok/s** | 471.3 tok/s | **1.39×** | **10 of 10** / 8 of 10 |
| **Qwen2.5-7B-Instruct Q4_K_M** | **518.6 tok/s** | 376.2 tok/s | **1.38×** | **10 of 10** / 8 of 10 |

Speculation lifts SonicBoom's own decode 14.2× on Gemma 4 E4B (46.3 → 657.3
tok/s) and 13.4× on Qwen2.5-7B (38.8 → 518.6); llama.cpp's ngram-mod mode
lifts its own 10.4× (45.5 → 471.3) and 9.0× (41.6 → 376.2).

Output Decay is the share of reply text bytes that differ from the engine's own
plain run: SonicBoom is at 0.0000% on both models, the same as its run-to-run
floor; llama.cpp is at 11.93% on Gemma 4 E4B and 10.36% on Qwen2.5-7B.

**Qwen2.5-7B-Instruct Q4_K_M**, general inference, speculation off

| Workload | SonicBoom | llama.cpp | Ratio |
|---|---:|---:|---:|
| Decode, context 512 | 40.6 tok/s | 43.3 tok/s | 0.94× |
| Decode, context 4K | 38.3 tok/s | 41.4 tok/s | 0.92× |
| Prefill, 512-token prompt | 1600 tok/s | 1594 tok/s | 1.00× |
| Prefill, 8K-token prompt | 1008 tok/s | 1425 tok/s | 0.71× |

Both runtimes run the same GGUF on the same machine: RTX 3050 8 GB (sm_86),
Ryzen 5 5500, llama.cpp `43fe9c642` with `-ngl 99 -fa on`. Each figure is the
median of its harness's process runs. Prefill is wall-clock time for the whole
prompt.

¹ The code-editing workload is ten turns, each asking for an edit of a
100–300-line source file; generation is greedy, as long as the file. Each turn
is one user message, the instruction and the file, rendered through the model's
own chat template exactly as SonicBoom's server renders it. llama.cpp runs
`llama-server -ngl 99 -fa on -np 1 --spec-type ngram-mod`, its fastest of the
eight speculative modes on this workload, and receives the same rendered
message. Its identity count compares each speculative run with its
non-speculative run, turn by turn; it differs on 2 of the 10 turns for both
models.

Every row comes from the harness under [Reproduce the table](#reproduce-the-table)
that owns it: the code-edit, decode and prefill rows from `tools/bench.sh`
([docs/benchmarks.md](docs/benchmarks.md)); the cross-engine Output Decay
figures from the Output Decay harness. Model files, checksums and the
long-context tiers are in [docs/benchmark.md](docs/benchmark.md). Models under
2B parameters are no longer benchmarked, because they have little practical
use. Qwen3.6-35B-A3B runs as well.

## Reproducible

- **Same input, same output.** This holds with the same version, the same GPU
  and the same warm-up table.
- **Speculation doesn't change the result.** Turning speculative decoding on
  or off gives bit-identical token sequences. It is on by default.
- **Seeded sampling.** The same seed and configuration give the same output.

The warm-up table is measured on your own GPU when a model loads. You can
export it and import it elsewhere with `sb-tune`, which carries a run to
another machine with the same GPU. Batched execution is not covered yet.

Details: [docs/reproducibility.md](docs/reproducibility.md).

## What's new in v0.0.6

- Speculative decoding runs through every entry point: the C ABI, Guile and
  the OpenAI-compatible server, which makes one decode call per reply and
  streams verified tokens as they are accepted.
- `tools/bench.sh --spec` reproduces the code-editing comparison against
  llama-server on your own GPU, and `--tune-export` / `--tune-import` carry the
  warm-up table between machines.
- Speculative decoding is on by default and verifies up to 64 drafted tokens
  per step; a long-match drafter targets code and document edits.
- Grammar- and JSON-constrained decoding computes only the LM-head rows the
  grammar allows.

## Quick start

Requirements: Linux x86-64, g++-13, CMake, Ninja, CUDA 13.0 (12.0 is the
minimum supported toolkit), an NVIDIA GPU
(tested on sm_86), GNU Guile 3.0 with
[guile-json](https://github.com/aconchillo/guile-json) 4.7.3, and
[SonicCross](https://github.com/hardenedlinux/SonicCross) v0.0.2 at build
time. Full details are in [docs/build.md](docs/build.md).

```sh
git clone --recursive https://github.com/hardenedlinux/SonicBoom
cd SonicBoom
tools/mlir/build-mlir.sh                 # one-time: pinned LLVM/MLIR
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONICBOOM_USE_CUDA=ON
cmake --build build

mkdir -p models
curl -L -o models/qwen2.5-7b-instruct-1m-q4_k_m.gguf \
  https://huggingface.co/ngxson/Qwen2.5-7B-Instruct-1M-Q4_K_M-GGUF/resolve/main/qwen2.5-7b-instruct-1m-q4_k_m.gguf
LD_LIBRARY_PATH=build/core guile -L bindings/guile/scheme
```

```scheme
(use-modules (sonicboom inference))

(define model   (load-model "models/qwen2.5-7b-instruct-1m-q4_k_m.gguf"))
(define session (make-session model 4096))
(display (generate model session "The three laws of thermodynamics are" 64))
```

The same calls are available from C (`boom_llm_*` in
[`capi.h`](capi/include/sonicboom/capi.h)).

### Serve an OpenAI-compatible API

The server is a GNU Artanis app; its dependencies are listed in
[docs/serve-openai.md](docs/serve-openai.md#7-running).

```sh
LD_LIBRARY_PATH=build/core guile -L bindings/guile/scheme \
  bindings/guile/scheme/sonicboom/serve/app.scm \
  --model models/qwen2.5-7b-instruct-1m-q4_k_m.gguf --model-id qwen2.5-7b \
  --context-length 16384 --max-sessions 1 --port 8000
```

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "qwen2.5-7b", "stream": true,
       "messages": [{"role": "user", "content": "Write the opening paragraph of a mystery novel."}]}'
```

Any OpenAI client, or a writing tool that speaks the OpenAI API, can use
`http://127.0.0.1:8000/v1` as its base URL; no API key is checked. A
conversation reuses its shared prefix automatically, so asking for a revision
of a long chapter only prefills the new instruction. `--max-sessions 1` keeps
one KV cache on an 8 GB card; raise it on larger GPUs to serve several
conversations at once.

### Reproduce the table

```sh
tools/community-bench.sh models/qwen2.5-7b-instruct-1m-q4_k_m.gguf \
  /path/to/llama.cpp/build/bin
```

This runs the four steps below in order, writes every line of their output to
one log, `sonicboom-bench-<datetime>.log`, and prints the path at the end.
(`--serve` adds a fifth step, the server's streamed code-edit rate; `--od` adds
the Output Decay harness step that produces the cross-engine Output Decay and
chat rows. The code-edit rate is the `--spec` step's, measured in-process on
the same chat-templated turns llama-server receives. Which harness owns which
metric is in
[docs/benchmarks.md](docs/benchmarks.md).) Its first argument is the model
file; pass the Gemma 4 E4B GGUF from
[docs/benchmark.md](docs/benchmark.md) to reproduce the Gemma rows.
Run the same steps by hand to see or adjust them:

```sh
export CUDA_VISIBLE_DEVICES=0
MODEL=models/qwen2.5-7b-instruct-1m-q4_k_m.gguf
LLAMA=/path/to/llama.cpp/build/bin
tools/sb-report.sh --model "$MODEL" --no-bench
git -C "$LLAMA" rev-parse --short HEAD
LLAMA_BIN="$LLAMA" tools/bench.sh "$MODEL" --runs 3 --spec
LLAMA_BIN="$LLAMA" tools/bench.sh "$MODEL" --runs 3 --long
```

Both `llama-bench` and `llama-server` come from `LLAMA_BIN`; add `--no-llama`
to measure SonicBoom alone, in which case every llama.cpp cell reads
`skipped`. The script prints its own command line, the llama.cpp version and
commit, and the SM clock sampled inside each measurement window.

The `--long` run prints the decode and prefill rows for your GPU. The
code-editing rows are the `--spec` step's: SonicBoom runs in-process through
the Guile binding's real backend (the public C ABI, no HTTP), llama.cpp through
`llama-server --chat`, both on the same ten frozen turns, each one user message
rendered by the model's own chat template, and both decode-only from the end of
prefill. The printed rate is the median of the ten turns; the pooled rate is
beside it. That step also carries the SonicBoom arms' Output Decay — how much
of the plain answer speculative decoding changes, measured over the replies'
text bytes by [`tools/output-decay`](tools/output-decay) (0% is identical) —
with the run-to-run floor, the same comparison between two runs at one setting,
on the line below it. The chat rows and the cross-engine Output Decay are the
`--od` step's, which runs every engine through one rendered prompt snapshot.
The server's streamed code-edit rate is
`tools/bench-serve.sh MODEL --runs 3`; it is listed separately, not as a ratio
against llama.cpp. The protocols are described in
[docs/benchmarks.md](docs/benchmarks.md) and
[docs/benchmark.md](docs/benchmark.md#code-editing). Post your run in the
[v0.0.6 results issue]({{ISSUE_URL}}); earlier runs are in issues
[#1](https://github.com/hardenedlinux/SonicBoom/issues/1),
[#2](https://github.com/hardenedlinux/SonicBoom/issues/2) and
[#3](https://github.com/hardenedlinux/SonicBoom/issues/3).

### Build the documentation

```sh
cmake --build build --target docs-site     # writes build/site/sonicboom/
```

Open `build/site/sonicboom/index.html`, or serve the directory with
`python3 -m http.server` to use the search box. `ctest -L docs` checks the
Guile docstrings, the API reference and the generated site.

The published documentation is at
[hardenedvault.com/sonicboom](https://hardenedvault.com/sonicboom/).

### Thanks

Community runs keep these numbers honest beyond one card. Thanks to
[@svenha](https://github.com/svenha) for the RTX 4060 Ti report in issue #1,
and to [@mmssix](https://github.com/mmssix) for the four-GPU sweep in issue #2
(RTX 3090 Ti, RTX 3090, RTX 4090 Laptop and RTX PRO 6000 Blackwell), which
also surfaced the CUDA 12.9/13.x build and benchmark-harness fixes.

## What's inside

- **Runtime.** Each decode step is one CUDA Graph replay, with an on-device KV
  cache and exact prefix reuse: a continued prompt gives the same tokens as
  recomputing it from scratch.
- **Kernels.** SonicBoom's own attention kernels (`boom_fattn` for prefill,
  `boom_fdec` for decode and verification) and ggml-derived quantized
  matmuls. 8.8% of the engine's code is line-identical to llama.cpp (commit
  `43fe9c642`), almost all of it these matmuls (measured by
  [tools/provenance](tools/provenance/README.md)). The ggml code is
  MIT-attributed in [NOTICE](NOTICE) and is not linked as a dependency.
- **Compiler.** An MLIR dialect, Boom IR, that lowers fused glue kernels
  straight to PTX. Every pass has an on/off switch.
- **Beyond LLMs.** MOSS-Image text-to-image through the same C ABI, and a
  research route that traces Scheme models into graphs, with autograd and
  AdamW.

Architecture, scope and roadmap: [docs/architecture.md](docs/architecture.md),
[docs/scope.md](docs/scope.md), [docs/roadmap.md](docs/roadmap.md).

## How this is built

- Human architectured
- Agent: Claude Code
- Worker: Deepseek-flash-v4.1

## Commercial support

SonicBoom is developed by [HardenedVault](https://hardenedvault.com). We
offer consulting on private or air-gapped LLM inference, performance tuning on
your hardware, and hardened, auditable inference stacks. Contact
[consulting@hardenedvault.com](mailto:consulting@hardenedvault.com).

## License

GPL-3.0-or-later (see [`LICENSE`](LICENSE)). ggml/llama.cpp-derived code
keeps its MIT notice (see [`NOTICE`](NOTICE)).
