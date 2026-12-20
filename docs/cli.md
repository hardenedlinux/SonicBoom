# The `boom` command line

`boom` is SonicBoom's native command line. It runs on the Guile binding and
the stable C ABI and needs no Python at any step: the same executable prepares
data, fine-tunes, exports, quantizes, evaluates, chats and serves. It works on
any standard ChatML JSONL dataset and any model in the safetensors or GGUF
formats the runtime reads; nothing about a particular dataset or model is
built in.

The launcher resolves the Scheme modules and `libsonicboom.so` from its own
location — `<prefix>/share/guile/site/3.0` and `<prefix>/lib` when installed,
the source and build trees when run from a checkout — so it needs no
`GUILE_LOAD_PATH` and no `LD_LIBRARY_PATH`.

```
boom COMMAND [OPTIONS]
```

Run `boom --help` for the command list, `boom help COMMAND` or
`boom COMMAND --help` for a command's options.

| Command   | What it does |
|-----------|--------------|
| `chat`    | interactive chat with a GGUF model |
| `serve`   | OpenAI-compatible HTTP server |
| `image`   | generate an image from a diffusion model directory |
| `tts`     | synthesize speech from a TTS model directory |
| `prep`    | tokenize ChatML JSONL into training shards |
| `train`   | LoRA fine-tune, then export merged weights or an adapter |
| `export`  | merge a checkpoint into base weights or write an adapter |
| `prune`   | shrink the vocabulary to a corpus, losslessly |
| `eval`    | deterministic greedy evaluation over ChatML JSONL |
| `quant`   | quantize safetensors into a GGUF file |
| `tune`    | forward arguments to `sb-tune` |
| `version` | print the version and the library's build fingerprint |

## End to end, with no Python

```
boom prep  --data train.jsonl --val val.jsonl --tokenizer base.gguf --out shards
boom train --model model.safetensors --shards shards --epochs 3 \
           --export-merged merged --export-adapter adapter
boom quant --in merged --template base.gguf --type q4_k_m --out model-q4_k_m.gguf
boom chat  --model model-q4_k_m.gguf
```

`prep` also writes the shard manifest; `train` reads it and runs the epochs.
The merged export is a directory `quant` accepts directly, and the quantized
GGUF is what `chat`, `serve` and `eval` load.

## `boom prep`

Tokenizes ChatML JSONL rows — each row an object with a `messages` array of
`role`/`content` objects — into deterministic, length-bucketed binary shards
for `boom train`. System and user turns and padding are masked with -100; only
the assistant reply and the end-of-sequence token are labels. A row longer than
the largest bucket is left out whole and reported, never truncated.

| Option | Meaning |
|--------|---------|
| `--data FILE` | training JSONL (required) |
| `--val FILE` | validation JSONL, sharded as the `val` split |
| `--tokenizer GGUF` | model whose tokenizer is used (required) |
| `--out DIR` | shard directory (required) |
| `--buckets LIST` | comma-separated ascending lengths (default `160,256,384,576`) |
| `--emit-lm-ids FILE` | write the assistant target token ids and EOS ids as JSON |

Shard contents depend only on the input rows, the tokenizer and the bucket
list; the same inputs produce the same bytes.

## `boom train`

LoRA fine-tunes a Qwen2/Llama-layout safetensors model on shards from
`boom prep`. The base weights are frozen; q/k/v/o and gate/up/down receive a
low-rank adapter, and the embedding and tied output head are untouched. The
trainer is native: the step graph is compiled once and replayed, with
per-block activation checkpointing keeping the 0.5B case inside an 8 GB card.

| Option | Meaning |
|--------|---------|
| `--model PATH` | base `model.safetensors` or its directory (required) |
| `--shards DIR` | shard directory from `boom prep` (required) |
| `--def FILE` | model definition (`.def`) for architectures that need one |
| `--gguf FILE` | GGUF for hyper-parameters (default: a sibling `*.gguf`, then `config.json`) |
| `--lora r=16,alpha=32` | adapter rank and alpha |
| `--precision P` | `tf32` (default) or `strict` float32 |
| `--checkpoint[=auto\|all\|none]` | activation plan: `auto` (default) plans from free device memory, `all` recomputes every block, `none` keeps every block; a bare `--checkpoint` means `all` |
| `--epochs N` | epochs to plan (default 3) |
| `--steps N` | stop after N macro-steps in total |
| `--grad-accum K` | micro-batches per macro-batch (default 8) |
| `--lr X` / `--min-lr X` | peak and final cosine learning rates |
| `--warmup F` | linear warmup fraction of the plan |
| `--weight-decay X` / `--grad-clip X` | AdamW decay and gradient max-norm |
| `--seed N` | data-order seed (default 20261209) |
| `--save PATH` | final checkpoint |
| `--save-every-epoch DIR` | `DIR/epoch-N.ckpt` per epoch, `DIR/best.ckpt` at the lowest validation loss |
| `--save-every-steps N` | atomically write `<save dir>/latest.ckpt` every N steps |
| `--resume PATH` | continue from a checkpoint |
| `--export-merged DIR` | write merged weights after checking logits |
| `--export-adapter DIR` | write a PEFT adapter |
| `--dtype TYPE` | storage for `--export-merged`: default the base model's dtype, or `f32` / `bf16` |

A run stopped and resumed from its checkpoint continues byte-identically: the
checkpoint carries the optimizer state and the data-order position, and the
result of resuming is the same file an uninterrupted run produces.

## `boom export`

Merges a `boom train` checkpoint into the base weights, writes a PEFT adapter,
or both. At least one of `--merged` and `--adapter` is required.

| Option | Meaning |
|--------|---------|
| `--model PATH` | base `model.safetensors` or its directory (required) |
| `--ckpt FILE` | checkpoint from `boom train` (required) |
| `--merged DIR` | write `model.safetensors`, the description and the tokenizer files, after a logits check |
| `--adapter DIR` | write `adapter_model.safetensors` and `adapter_config.json` |
| `--lora r=N,alpha=M` | rank/alpha (default: the checkpoint's rank, alpha = 2·rank) |
| `--dtype TYPE` | storage for `--merged`: default the base model's dtype, or `f32` / `bf16` |

`--dtype bf16` stores the merged weights as BF16 with IEEE round-to-nearest-even
and sets `torch_dtype` in `config.json` to `bfloat16`. The merged export writes
`model.safetensors` as the single weight file (a stale `merged.safetensors` in
the directory becomes a relative symlink to it) and copies the base model's
Hugging Face tokenizer files next to it, including `chat_template.jinja` when
the base stores its template as a file.

Before writing, the export checks that the merged weights reproduce the LoRA
forward: the same traced forward runs with the adapter factors zeroed over the
merged weights, and with the live adapter over the base, and the two logits
must agree to within 1e-4. The check runs in the `strict` reference profile,
whose traced matmul accumulates the contraction in double; the fast profile's
folded TF32 GEMMs reassociate the same sum and are not the arithmetic this
check is about.

## `boom prune`

Shrinks a model's vocabulary to the tokens a ChatML JSONL corpus actually
uses. The retained set is the 256 byte-level base tokens, every special token,
every token the corpus produces, and every merge-tree ancestor of a kept
token; every merge whose operands and result all survive is kept in its
original priority order. New ids are the retained original ids in ascending
order, a bijection, so the embedding and an untied output head are sliced row
for row and the corpus still tokenizes to the same pieces under the new ids.

| Option | Meaning |
|--------|---------|
| `--model DIR` | merged model directory (`model.safetensors`, `config.json`) (required) |
| `--out DIR` | new directory for the pruned model; must not exist (required) |
| `--tokenizer GGUF` | template GGUF supplying the vocabulary (default: `DIR/tokenizer_source.txt`, then `DIR`'s only GGUF) |
| `--target-vocab N` | final size, rounded up to a multiple of 256 and to the required closure |
| `--dtype TYPE` | storage of `model.safetensors`: `bf16` (default) or `f32` |
| `CORPUS...` | one or more ChatML JSONL files |

`--out` receives `model.safetensors`, `config.json` with the new
`vocab_size`, the complete pruned Hugging Face tokenizer (`vocab.json`,
`merges.txt`, `tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json`) and `vocab_remap.json`, whose `new_to_old` array
maps every new id back to its original id. The command retokenizes every
corpus row and refuses to write if any id moved. The output is deterministic:
the same inputs produce the same bytes.

## `boom quant`

Quantizes a float32 safetensors model into a complete GGUF v3 file. `--in` is
a merged model directory (`model.safetensors` or `merged.safetensors`) or a
safetensors file; `--template` is a base GGUF of the same architecture, whose
metadata and tensor names the output follows. Every template tensor must map
to a checkpoint tensor — an unknown name is an error, not a guess.

When `--in` is a directory written by `boom prune`, the `vocab_remap.json`
beside the safetensors renumbers the template's tokenizer: `tokens`,
`token_type`, `scores` and the surviving `merges` are selected in the new
order, the special-token ids and any `*.vocab_size` value are rewritten, and
`token_embd.weight` / `output.weight` take the pruned vocabulary dimension.
The resulting GGUF carries the pruned vocabulary; no `--template` edit is
needed.

| Option | Meaning |
|--------|---------|
| `--in PATH` | safetensors file or merged model directory (required) |
| `--template FILE` | base GGUF whose metadata and naming the output follows (required) |
| `--type TYPE` | `q8_0`, `q4_0`, `q4_k_m` or `q5_k_m` (required) |
| `--out FILE` | output GGUF (required) |

The `q4_k_m` and `q5_k_m` mixed recipes keep the sensitive tensors at higher
precision: `q4_k_m` stores the majority of 2-D tensors as Q4_K and
attention-V, FFN-down, the token embedding and the output head as Q6_K;
`q5_k_m` stores Q5_K and keeps the embedding and head at Q8_0. Rows that are
not a multiple of 256 fall back to the 32-element formats (Q8_0 or Q5_0) in
the same way llama.cpp does, so widths like a 0.5B model's 896-element hidden
size produce a loadable file. 1-D tensors are copied as F32.

The output is deterministic: the same checkpoint, template and type produce
the same bytes, tensor to tensor, run to run.

## `boom image`

Generates an image from a diffusion model directory (MOSS-Image: `text_encoder/`,
`transformer/`, `vae/`, `tokenizer/`) through the Guile binding and the stable
C ABI (`boom_image_*`); no external tool is launched. The directory is
recognized from its metadata (see below), never from its name.

| Option | Meaning |
|--------|---------|
| `--model DIR` | image model directory (required) |
| `--prompt TEXT` | text prompt (default: empty) |
| `--negative TEXT` | negative prompt for classifier-free guidance (default: empty) |
| `--size WxH` | image size, both multiples of 16 (default `512x512`) |
| `--steps N` | denoising steps (default 20) |
| `--cfg X` | classifier-free guidance scale (default 3.0) |
| `--seed N` | noise seed (default 0) |
| `--quant F` | DiT body weight format: `q8_0` (default), `q4_k` or `q4_0` |
| `--step-cache T` | cross-step residual cache: `off` (default), `balanced` or `fast` |
| `--cache T` | alias for `--step-cache` |
| `--no-cfg-batch` | run the unconditional pass as its own forward |
| `--image PATH` | image-to-image input (`.png`, `.ppm` P6 or `.pgm` P5), bilinearly resized to `--size`; omit for text-to-image |
| `--strength F` | flow-matching SDEdit strength in `(0, 1]`, default 0.75 with `--image`; 1.0 is plain text-to-image |
| `--mask PATH` | inpainting mask (`.png` gray/RGB or `.pgm`/`.ppm`; white `>= 128` regenerates, black `< 128` is kept); requires `--image` |
| `--out PATH` | output image, `.png` or `.ppm` (required) |

```
boom image --model models/MOSS-Image-SFT --prompt "a red apple" \
           --size 512x512 --steps 20 --out apple.png
```

Image-to-image starts the sampler at
`start_step = clamp(round(steps * (1 - strength)), 0, steps - 1)` from
`(1 - t_start) * x0 + t_start * noise`, where `x0` is the deterministic VAE
encoding of the resized input and `noise` is the seeded latent. With
`--mask`, after every step update the kept region (`m = 0`) is reset toward
`(1 - t_next) * x0 + t_next * noise`, so at `t = 0` it equals `x0` exactly.
The output remains deterministic: the same request produces byte-identical
files.

`sb-moss` remains available as a low-level driver for development and
benchmarks; `boom image` is the user-facing entry.

### Model kind detection

Paths are classified from authoritative metadata, never from a file name:

| Path | Kind |
|------|------|
| directory with `model_index.json`, or both `transformer/` and `vae/` | `image` (architecture recognized through `boom_image_model_arch`) |
| directory whose `config.json` names `_class_name` `WanModel` with `model_type` `ti2v` and carries the DiT shard index, UMT5 encoder, VAE and tokenizer files | `video` |
| directory whose `configuration.json` records the `text-to-speech` task | `tts` |
| `.gguf` file | `llm` (its `general.architecture` header is read) |
| directory with `model.safetensors` and `config.json` | `llm-weights` |

Anything else is an explicit error. `boom image` requires `image`; `boom video`
requires `video`; `boom tts` requires `tts`; `boom serve` uses the same
detection to decide which endpoints to mount.

## `boom tts`

Synthesizes speech from a TTS model directory (CosyVoice3: `configuration.json`,
`flow.safetensors`, `hift.safetensors`, `llm.safetensors`, and the
`CosyVoice-BlankEN/` tokenizer) through the Guile binding and the stable C ABI
(`boom_tts_*`); no external tool is launched. The directory is recognized from
its metadata (see above), never from its name. The model definitions, the
builtin voice and the pipeline orchestration are embedded in the library.

| Option | Meaning |
|--------|---------|
| `--model DIR` | TTS model directory (required) |
| `--text TEXT` | text to speak (required) |
| `--out PATH` | output WAV file, 24 kHz mono PCM16 (required) |
| `--seed N` | sampling seed (default 0) |
| `--instruct TEXT` | CosyVoice3 instruction (tone, style, speed, language); wrapped in the official instruct2 form and tokenized as the LM prompt text |
| `--prompt-dir DIR` | speaker reference directory (default: builtin voice): `prompt_speech_tokens.i32` (or `prompt_tokens.i32`), `prompt_speech_feat.f32` (or `prompt_feat.f32`, 174x80 float32) and `spk_embedding.f32` (192 float32); optional `prompt_text.i32` or `prompt_text.txt` supplies the LM prompt text when `--instruct` is not given |

```
boom tts --model models/Fun-CosyVoice3-0.5B --text "你好，世界。" \
         --seed 0 --out hello.wav

boom tts --model models/Fun-CosyVoice3-0.5B \
         --text "时间，只为懂得停驻的人停留。" \
         --instruct "请用沉稳、低沉、从容、优雅的奢华广告女声，语速放慢，轻声娓娓道来。" \
         --out luxury.wav
```

The output is deterministic: the same text, seed and options produce
byte-identical WAV files. Synthesis runs on a CUDA device; a CPU-only library
reports the unsupported status.

## `boom video`

Generates a video from a Wan2.2-TI2V-5B model directory (`config.json`,
`diffusion_pytorch_model.safetensors.index.json`, its shards,
`models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.2_VAE.pth`, and
`google/umt5-xxl/`) through the Guile binding and the stable C ABI
(`boom_video_*`); no Python is involved. Without `--image` the request is
text-to-video; with `--image` it is image-to-video, and the image can be a
PNG written by `boom image` (or a binary PPM, `P6`). The directory is
recognized from its metadata (see above), never from its name.

| Option | Meaning |
|--------|---------|
| `--model DIR` | Wan2.2-TI2V-5B model directory (required) |
| `--prompt TEXT` | text prompt (default: empty) |
| `--negative TEXT` | negative prompt (default: the pipeline's reference negative prompt) |
| `--image PATH` | I2V input image, `.png` from `boom image` or `.ppm` (P6); omit for T2V |
| `--size WxH` | output size, both multiples of 32 (default `832x480`; alias `480p`) |
| `--frames N` | number of frames, 1 mod 4 (default 33; e.g. 17, 33, 49) |
| `--steps N` | denoising steps (default 20) |
| `--cfg X` | classifier-free guidance scale (default 5.0) |
| `--seed N` | noise seed (default 0) |
| `--quant Q` | DiT weight format: `q8_0` (default) or `q4_k` |
| `--lora PATH` | safetensors LoRA merged into the DiT F32 weights at load, before quantization (`W += scale * (alpha/rank) * (up @ down)`); zero runtime overhead |
| `--lora-scale F` | LoRA multiplier (default 1.0; requires `--lora`) |
| `--step-cache T` | cross-step residual cache: `off` (default), `balanced` or `fast` |
| `--fast` | shorthand for `--step-cache fast` |
| `--out PATH` | output directory of PNG frames (`frame_0000.png`, ...), or a `.mp4` file wrapped with ffmpeg (required) |

```
boom video --model models/wan22-ti2v-5b --prompt "a cat walking on the grass" \
           --size 832x480 --frames 33 --steps 20 --quant q4_k --out clip.mp4
```

For image-to-video, `--size` gives the maximum output pixel area and the
output geometry keeps the input aspect ratio in multiples of 32. The frames
are always produced by the core library as PNGs; when `--out` ends in
`.mp4`, ffmpeg (if installed) wraps them into an H.264 file. The same model,
prompt, image, geometry and seed produce byte-identical frames.

## `boom eval`

Answers every validation row greedily — there is no sampling and the row
order is fixed — and writes a JSONL of replies and parsed verdicts plus an
accuracy report.

| Option | Meaning |
|--------|---------|
| `--model PATH` | merged directory, safetensors file or GGUF (required) |
| `--val FILE` | validation JSONL (required) |
| `--out FILE` | predictions JSONL (required) |
| `--max-tokens N` | generated tokens per row (default 32) |
| `--tokenizer FILE` | GGUF supplying the tokenizer (default: a sibling `*.gguf`) |
| `--limit N` | evaluate only the first N rows |
| `--ckpt FILE` / `--base PATH` | spot-check base + adapter against the merged model |
| `--compare FILE` | tally token agreement with another predictions file |
| `--def FILE` / `--gguf FILE` | architecture and configuration overrides |
| `--engine MODE` | `engine` (default) or `graph` (see below) |

Both `eval` and `chat` decode through the LLM engine by default: its KV cache,
graph captures and speculative decode are what make a full validation sweep
fast. A GGUF model is loaded as is. A merged safetensors model is not, so the
engine route converts it once to a q8_0 GGUF — with the tokenizer GGUF (a full
model of the same architecture) supplying the metadata and tensor names — and
caches it under `$SONICBOOM_ENGINE_CACHE`, `$XDG_CACHE_HOME/sonicboom/engine`
or `~/.cache/sonicboom/engine`. The conversion is deterministic, so a cache hit
and a fresh conversion are the same bytes. `boom eval --engine graph` instead
runs the traced device graphs on the safetensors file itself; `chat` has no
traced path.

## `boom chat` and `boom serve`

`chat` is an interactive session against a model — a GGUF file, or a merged
safetensors directory decoded through the engine as above; the conversation is
re-rendered with the model family's chat template each turn, and `/exit` or
`/quit` ends it. `serve` runs the OpenAI-compatible HTTP server; `--model`
auto-detects the model kind from its metadata: a `.gguf` file mounts the chat
endpoints, an image model directory mounts the image endpoint
(`/v1/images/generations`, `/sonicboom/models`, ...) alone. `--image-model DIR`
still names an image model served alongside a chat model. The endpoints and
request format are described in [serve-openai.md](serve-openai.md).

| Option | `chat` | `serve` |
|--------|--------|---------|
| `--model PATH` | GGUF or merged directory (required) | GGUF file or image model directory (auto-detected) |
| `--image-model DIR` | — | image model served alongside a chat model |
| `--tokenizer FILE` | tokenizer GGUF for a merged model | — |
| `--n-ctx N` | default 2048 | default 16384 |
| `--temp X` / `--seed N` | sampling | — |
| `--max-tokens N` | per reply, default 512 | — |
| `--system TEXT` | system message | — |
| `--host ADDR` / `--port N` | — | default 127.0.0.1:8000 |
| `--model-id ID` | — | name clients ask for |
| `--backend NAME` | — | `real` (default) or `mock` |

## `boom tune` and `boom version`

`boom tune ARG...` runs `sb-tune` (found on `PATH`, normally beside `boom`)
with its arguments unchanged; `sb-tune --help` lists the autotuning options.

`boom tune --plan --model FILE [--n-ctx N] [--free-mib M]` prints the
runtime's own memory-budget plan for `FILE` on a device with `M` MiB free (the
live device when `--free-mib` is absent), at context length `N` (the file's
`context_length` when absent). The plan is the one the load and every request
boundary use — not an estimate of it — and prints one `[mem-plan]` line per
tier:

| Tier | Contents |
|------|----------|
| 1 | non-expert weights plus a 1 GiB safety margin |
| 2 | KV cache for the configured `n_ctx` plus the verify runtime's reserve |
| 3 | prefill chunk workspace, with the chunk auto-downgraded (4096 → 2048 → 1024 → 512) when memory is tight |
| 4 | the expert pool, in whole 64-slot blocks; `resident` when the device holds every expert |

The same lines are logged to stderr by the runtime when a model loads and when
a session replans at a request boundary. A `[mem-plan]` query is also
available to other bindings as `boom_llm_model_memory_plan` (see
[capi.md](capi.md)).

`boom version` prints the command line's version, the build fingerprint of the
loaded `libsonicboom.so` (commit, release type, LLVM, CUDA architectures and
toolkit) and the platform. The fingerprint identifies the library actually in
use, which is what matters when a prefix, a build tree and a package are all
present on one machine.

## Diagnostics

`SONICBOOM_THREADPOOL_PROF=1` makes the CPU thread pool print one
`[threadpool-prof]` line to stderr when the process exits: the number of calls
run inline and dispatched to the pool, the total time the callers spent waiting
for the workers to finish (handshake) and the summed worker slice time (work).
Unset, nothing is timed or printed.

### Routed experts

A mixture-of-experts model keeps its routed experts on the host and streams
the ones a node selects into a bounded device pool through a pinned,
double-buffered staging ring. A model loaded through the C API is
memory-mapped, not read whole: an expert's file pages are faulted in when a
miss copies it, and normal page reclaim returns them afterwards.

- `SONICBOOM_EXPERT_PIN=ring` (the default) leaves the expert bytes where the
  loader found them (unpinned file pages under the mapped reader) and streams
  every miss through the ring. `full` pins every expert's host bytes in place
  for one direct DMA per upload; the locked-memory charge then grows by the
  expert bytes, which matters on a small machine.
- `SONICBOOM_RING_ADVISE=1` makes ring mode `madvise` each mapped expert's
  pages in before a copy and out after it, so the resident set tracks the
  pool's working set rather than the file size. Off by default: the kernel
  faults the pages on first read anyway and the two syscalls per matrix cost
  more than they save on the reference machine.
- `SONICBOOM_STAGE_RING_MB=N` sizes the staging ring in MiB (default 128). The
  ring is allocated at pool creation; nothing is allocated per request.
- `SONICBOOM_MOE_PREFETCH=auto` uploads predicted experts ahead of their
  selection node only when the session-build pool holds at least 35% of the
  routed experts and not all of them, and turns itself off permanently at a
  request boundary if fewer than 90% of its predicted uploads were used (both
  pure integer rules, no timing; the default is off).

Neither switch can change a result: an expert's bytes are read from whichever
copy is resident, and the arithmetic, including the per-node summation order,
is unchanged.

`SONICBOOM_EXPERT_CPU` decides where a decode node's selected experts compute:
`off` (the default) keeps every expert in the device pool; `all` computes each
selected expert on the host instead of uploading it; `auto` follows the
placement solver's per-expert labels, which watch the tokens' activation rate
and compare the measured host q8_1 compute cost against the upload it would
replace (fixed machine constants: ~4.7 GB/s effective host throughput and
~6.2 GB/s PCIe upload on the reference machine); an expert computes on the
host only when that is cheaper at the observed miss rate. The host path uses
the same q8_1 activation quantization and the same per-expert dot-product
order as the device kernel, and within one node the host-computed experts and
the device ones mix; a stream therefore does not depend on where an expert
ran. The switch applies to decode only — prefill and the verify step stay
grouped on the device.
