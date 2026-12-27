# The `boom` command line

`boom` is SonicBoom's native command line. It runs on the Guile binding and
the stable C ABI and needs no Python at any step: the same executable prepares
data, fine-tunes, exports, quantizes, evaluates, chats and serves. It works on
any standard ChatML JSONL dataset and any model in the safetensors or GGUF
formats the runtime reads; nothing about a particular dataset or model is
built in.

The launcher resolves the Scheme modules and `libsonicboom.so` from its own
location - `<prefix>/share/guile/site/3.0` and `<prefix>/lib` when installed,
the source and build trees when run from a checkout - so it needs no
`GUILE_LOAD_PATH` and no `LD_LIBRARY_PATH`.

```
boom COMMAND [OPTIONS]
boom --remote URL COMMAND [OPTIONS]
```

Run `boom --help` for the command list, `boom help COMMAND` or
`boom COMMAND --help` for a command's options. The global `--remote URL`
switch sends `models`, `chat`, `image`, `tts`, `video`, `matte`, `foley` or
`classify` to a running `boom serve` server over plain HTTP/JSON; it never
loads the local library.

| Command   | What it does |
|-----------|--------------|
| `chat`    | interactive chat with a GGUF model |
| `serve`   | OpenAI-compatible HTTP server (single model or `--models-dir` gateway) |
| `image`   | generate an image from a diffusion model directory |
| `video`   | generate video frames with a Wan2.2 model directory |
| `tts`     | synthesize speech from a TTS model directory |
| `matte`   | remove image background with a BiRefNet model, writing RGBA PNG |
| `foley`   | synthesize Foley sound effects with an MMAudio model |
| `classify`| classify JSONL records with an XLM-R multi-head model |
| `prep`    | tokenize ChatML JSONL into training shards |
| `train`   | LoRA or QLoRA fine-tune, or train classification heads |
| `export`  | merge a checkpoint into base weights or write an adapter |
| `prune`   | shrink the vocabulary to a corpus, losslessly |
| `eval`    | deterministic greedy evaluation over ChatML JSONL |
| `quant`   | quantize safetensors into a GGUF file or classifier directory |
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

Tokenizes ChatML JSONL rows - each row an object with a `messages` array of
`role`/`content` objects - into deterministic, length-bucketed binary shards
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

Without `--task` (or with `--task lm`) it LoRA fine-tunes a Qwen2/Llama-layout
model on shards from `boom prep`. The base weights are frozen; q/k/v/o and
gate/up/down receive a low-rank adapter, and the embedding and tied output head
are untouched. The trainer is native: the step graph is compiled once and
replayed, with per-block activation checkpointing keeping the 0.5B case inside
an 8 GB card.

`--qlora` (automatic when `--model` is a `.gguf` file) keeps a quantized GGUF
base packed and trains F32 LoRA factors, gradients and AdamW state over it.
QLoRA defaults to `r=8,alpha=16` when `--lora` is omitted.

With `--task classify` it LoRA fine-tunes multi-head classification heads and
q/k/v/o adapters over a native XLM-R encoder (for example `BAAI/bge-m3`),
calibrates a per-head temperature on the held-out split and merges the
adapters offline into a self-contained directory for `boom classify`.

| Option | Meaning |
|--------|---------|
| `--task lm\|classify` | training task (default `lm`) |
| `--model PATH` | base `model.safetensors`, its directory, or (QLoRA) a `.gguf` file (required) |
| `--shards DIR` | shard directory from `boom prep` (required for `lm`) |
| `--def FILE` | model definition (`.def`) for architectures that need one |
| `--gguf FILE` | GGUF for hyper-parameters (default: a sibling `*.gguf`, then `config.json`) |
| `--lora r=16,alpha=32` | adapter rank and alpha; QLoRA defaults to `r=8,alpha=16` |
| `--qlora` | keep a quantized GGUF base packed; enabled automatically for `.gguf` |
| `--precision P` | `tf32` (default) or `strict` float32 |
| `--checkpoint MODE` | activation plan: `auto` (default) from free device memory, `all`, or `none`; a bare `--checkpoint` means `all` |
| `--no-checkpoint` | same as `--checkpoint none` |
| `--epochs N` | epochs to plan (default 3) |
| `--steps N` | stop after N macro-steps in total |
| `--grad-accum K` | micro-batches per macro-batch (`lm` default 8, `classify` default 4) |
| `--lr X` / `--min-lr X` | peak and final cosine learning rates |
| `--warmup F` | linear warmup fraction of the plan |
| `--weight-decay X` / `--grad-clip X` | AdamW decay and gradient max-norm |
| `--seed N` | data-order seed (default 20261209) |
| `--save PATH` | final checkpoint (default `./boom-final.ckpt`) |
| `--save-every-epoch DIR` | `DIR/epoch-N.ckpt` per epoch, `DIR/best.ckpt` at the lowest validation loss |
| `--save-every-steps N` | atomically write `<save dir>/latest.ckpt` every N steps |
| `--resume PATH` | continue from a checkpoint |
| `--export-merged DIR` | write merged weights after checking logits |
| `--export-adapter DIR` | write a PEFT adapter |
| `--dtype TYPE` | storage for `--export-merged`: default the base model's dtype, or `f32` / `bf16` |

Classification options:

| Option | Meaning |
|--------|---------|
| `--labels FILE` | `labels.scm` declaring heads, labels and temperatures (default `<model>/labels.scm`) |
| `--train-data FILE` | training JSONL records |
| `--calib-data FILE` | held-out calibration JSONL (default `--train-data`) |
| `--out DIR` | output model directory (required) |
| `--lora-rank N` / `--lora-alpha X` | LoRA rank and alpha (defaults 8 / 16) |
| `--batch N` | micro-batch size (default 4) |
| `--max-tokens N` | tokenizer truncation (default: `labels.scm` value) |
| `--device DEV` | `cuda` or `cpu` (default `cpu`) |

A run stopped and resumed from its checkpoint continues the planned schedule:
the checkpoint carries the adapter, optimizer moments, step counter, epoch and
data-order position. Training is seeded and reproducible in behavior, but it
is not required to be cross-run bit-exact; inference is the same-device
bit-identical contract (see [Training and fine-tuning](training.md)).

## `boom export`

Merges a `boom train` checkpoint into the base weights, writes a PEFT adapter,
or both. At least one of `--merged` and `--adapter` is required.

| Option | Meaning |
|--------|---------|
| `--model PATH` | base `model.safetensors` or its directory (required) |
| `--ckpt FILE` | checkpoint from `boom train` (required) |
| `--merged DIR` | write `model.safetensors`, the description and the tokenizer files, after a logits check |
| `--adapter DIR` | write `adapter_model.safetensors` and `adapter_config.json` |
| `--lora r=N,alpha=M` | rank/alpha (default: the checkpoint's rank, alpha = 2*rank) |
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
to a checkpoint tensor - an unknown name is an error, not a guess.

When `--in` is a directory written by `boom prune`, the `vocab_remap.json`
beside the safetensors renumbers the template's tokenizer: `tokens`,
`token_type`, `scores` and the surviving `merges` are selected in the new
order, the special-token ids and any `*.vocab_size` value are rewritten, and
`token_embd.weight` / `output.weight` take the pruned vocabulary dimension.
The resulting GGUF carries the pruned vocabulary; no `--template` edit is
needed.

Without `--template`, `--in` is a merged XLM-R multi-head classifier directory
(`config.json`, `labels.scm`, `model.safetensors`) and `--out` is an output
directory receiving `model.gguf` plus the companion config, labels and
tokenizer files. Only `q4_k_m` and `q5_k_m` are accepted: encoder linear
weights are quantized (Q4_K/Q6_K or Q5_K), while classifier heads, LayerNorm,
pooler, position/token-type embeddings and all biases stay F32. The word
embedding table is quantized unless `--no-quant-embed` is given.

| Option | Meaning |
|--------|---------|
| `--in PATH` | safetensors file, merged model directory, or (without `--template`) merged classifier directory (required) |
| `--template FILE` | base GGUF whose metadata and naming the output follows (required for LLM export; omitted for classifier export) |
| `--type TYPE` | `q8_0`, `q4_0`, `q4_k_m` or `q5_k_m` (required; classifier export accepts `q4_k_m` or `q5_k_m` only) |
| `--out PATH` | output GGUF file, or output directory for classifier export (required) |
| `--no-quant-embed` | keep the classifier word embedding table F32 (classifier export only) |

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
| `--prompts-file P` | batch mode: one prompt per non-empty line, each generated on the same resident model; `--out` gets `-NNNN` inserted before the extension and prompt `i` uses `seed + i` |
| `--negative TEXT` | negative prompt for classifier-free guidance (default: empty) |
| `--size WxH` | image size, both multiples of 16 (default `512x512`) |
| `--steps N` | denoising steps (default 20) |
| `--cfg X` | classifier-free guidance scale (default 3.0) |
| `--seed N` | noise seed (default 0) |
| `--quant F` | DiT body weight format: `q8_0` (default), `q4_k` or `q4_0` |
| `--lora PATH[:S]` | stack a LoRA adapter into the DiT at runtime (repeatable; default scale 1.0, scale 0 disables it) |
| `--step-cache T` | cross-step residual cache: `off` (default), `balanced` or `fast`; the library also accepts `liteca` and `liteca-fast` through `SONICBOOM_MOSS_STEP_CACHE` |
| `--cache T` | alias for `--step-cache` |
| `--no-cfg-batch` | run the unconditional pass as its own forward |
| `--image PATH` | image-to-image input (PNG, JPEG, WebP, PPM P6 or PGM P5), resized to `--size`; omit for text-to-image |
| `--strength F` | flow-matching SDEdit strength in `(0, 1]`, default 0.75 with `--image`; 1.0 is plain text-to-image |
| `--mask PATH` | inpainting mask (PNG gray/RGB, PGM or PPM; white `>= 128` regenerates, black `< 128` is kept); requires `--image` |
| `--out PATH` | output image, `.png` or `.ppm` (required) |

Input images are decoded natively by the library (PNG, baseline/progressive
JPEG, lossy/lossless WebP, binary PPM/PGM); no Python or external decoder is
involved. `--prompts-file` keeps the text encoder, DiT and VAE resident across
consecutive calls with bounded embedding caching.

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
| directory with `model_index.json`, or both `transformer/` and `vae/` | `image` (architecture recognized through `boom_image_model_arch`; must be `moss-image`) |
| directory recognized as a Wan2.2 model - TI2V-5B (`WanModel`/`ti2v` with DiT shard index, UMT5 encoder, VAE and tokenizer) or A14B (`high_noise_model/` and `low_noise_model/` naming `t2v`/`i2v`, `HighNoise/`/`LowNoise/` GGUF experts, `Wan2.1_VAE.pth` or `Wan2.2_VAE.pth`, UMT5 encoder and tokenizer) | `video` |
| directory whose `configuration.json` records the `text-to-speech` task | `tts` |
| `.gguf` file | `llm` (its `general.architecture` header is read) |
| directory with `model.safetensors` and `config.json` | `llm-weights` |

Anything else is an explicit error. `boom image` requires `image`; `boom video`
requires `video`; `boom tts` requires `tts`. `boom serve --models-dir` also
discovers matte (BiRefNet), foley (MMAudio) and classifier (XLM-R
`labels.scm`) directories in the same metadata-driven pass. A path is never
classified by its file name alone.

## `boom tts`

Synthesizes speech from a TTS model directory through the Guile binding and
the stable C ABI (`boom_tts_*`); no external tool is launched. The family is
recognized from its metadata (see above), never from its name:

- **CosyVoice3** (`configuration.json`, `flow.safetensors`, `hift.safetensors`,
  `llm.safetensors`, `CosyVoice-BlankEN/` tokenizer) - 24 kHz, `--prompt-dir`
  and `--instruct`;
- **Qwen3-TTS-12Hz-1.7B-CustomVoice** - 24 kHz mono, `--speaker`,
  `--language`, `--instruct`;
- **Ming-3.0-tts-0.5B** - 44.1 kHz mono, native C++ CAM++ speaker encoder,
  optional `--prompt-wav`, `--instruct`.

| Option | Meaning |
|--------|---------|
| `--model DIR` | TTS model directory (required) |
| `--text TEXT` | text to speak (or use `--segments-file`) |
| `--segments-file FILE` | JSON array of script segments; synthesized in order and concatenated into one WAV (Qwen3-TTS/Ming) |
| `--out PATH` | output WAV file, mono PCM16 (required) |
| `--seed N` | sampling seed (default 0) |
| `--speaker NAME` | built-in speaker name (Qwen3-TTS custom voice) |
| `--language NAME` | language name (Qwen3-TTS; e.g. `english`, `auto`) |
| `--instruct TEXT` | style/instruction control |
| `--prompt-dir DIR` | CosyVoice3 speaker reference directory: `prompt_speech_tokens.i32`, `prompt_speech_feat.f32` (174x80 float32) and `spk_embedding.f32` (192 float32), with optional `prompt_text` |
| `--prompt-wav PATH` | reference WAV for prompt-conditioned synthesis (Ming) |

```
boom tts --model models/Fun-CosyVoice3-0.5B --text "Hello, world." \
         --seed 0 --out hello.wav

boom tts --model models/Ming-3.0-tts-0.5B \
         --text "Lumen Arc brings warm light to every room." \
         --instruct "A warm, confident American female voice, calm and clear." \
         --prompt-wav reference.wav --seed 1895 --out narration.wav
```

The output is deterministic: the same text, seed and options produce
byte-identical WAV files. Synthesis runs on CUDA or Vulkan. Ming-3.0-tts-0.5B
and Qwen3-TTS-12Hz-1.7B-CustomVoice have both CUDA and Vulkan execution paths;
CosyVoice3 is CUDA-only. `SONICBOOM_BACKEND=auto|cuda|vulkan|cpu` selects the
backend, and a CPU backend has no TTS execution path and reports the
unsupported status.

## `boom video`

Generates a video from a Wan2.2 model directory (TI2V-5B, T2V-A14B or
I2V-A14B) through the Guile binding and the stable C ABI (`boom_video_*`); no
Python is involved. Without `--image` the request is text-to-video; with
`--image` it is image-to-video (TI2V-5B or I2V-A14B). `--refine-video` takes
a draft video, upscales frames in pixel space with Lanczos-3 to `--size`,
VAE-encodes at output size, re-noises at `--strength` and denoises with the
LowNoise expert only. The directory is recognized from its metadata (see
above), never from its name.

| Option | Meaning |
|--------|---------|
| `--model DIR` | Wan2.2-TI2V-5B, T2V-A14B or I2V-A14B model directory (required) |
| `--prompt TEXT` | text prompt (default: empty) |
| `--negative TEXT` | negative prompt (default: the pipeline's reference negative prompt) |
| `--image PATH` | I2V input image (PNG, JPEG, WebP, PPM P6 or PGM P5); omit for T2V |
| `--refine-video PATH` | pure-video refinement input decoded by ffmpeg: Lanczos-3 pixel upscale to `--size`, VAE encode, partial FlowMatch denoise; conflicts with `--image` |
| `--strength X` | refinement starting sigma in `(0, 1]` (default 0.45; recommended 0.40-0.60) |
| `--size WxH` | output size, both multiples of 32 (default `832x480`; alias `480p`) |
| `--frames N` | number of frames, 1 mod 4 (default 33; e.g. 17, 33, 49) |
| `--steps N` | denoising steps (default 20) |
| `--cfg X` | classifier-free guidance scale (default 5.0) |
| `--seed N` | noise seed (default 0) |
| `--quant Q` | DiT weight format: `q8_0` (default) or `q4_k` |
| `--lora PATH` | LoRA for Wan2.2: A14B runtime low-rank (a directory with high/low `.safetensors` is auto-paired; a single file serves both experts); TI2V-5B offline F32 merge |
| `--lora-high PATH` | A14B high-noise LoRA `.safetensors` (with `--lora-low`) |
| `--lora-low PATH` | A14B low-noise LoRA `.safetensors` (with `--lora-high`) |
| `--lora-scale F` | LoRA multiplier (default 1.0) |
| `--step-cache T` | cross-step residual cache: `off` (default), `balanced` or `fast` |
| `--fast` | shorthand for `--step-cache fast` |
| `--out PATH` | output directory of PNG frames (`frame_0000.png`, ...), or a `.mp4` file wrapped with ffmpeg (required) |

```
boom video --model models/wan22-i2v-a14b \
  --lora-high models/wan22-i2v-a14b/loras/high_noise_model.safetensors \
  --lora-low  models/wan22-i2v-a14b/loras/low_noise_model.safetensors \
  --prompt "a cat walking on the grass" \
  --size 832x480 --frames 33 --steps 4 --cfg 1.0 --quant q4_k --out clip.mp4
```

For image-to-video, `--size` gives the maximum output pixel area and the
output geometry keeps the input aspect ratio in multiples of 32. The frames
are always produced by the core library as PNGs; when `--out` ends in
`.mp4`, ffmpeg (if installed) wraps them into an H.264 file. The same model,
prompt, image, geometry and seed produce byte-identical frames.

## `boom matte`

Removes the background from an image with a native BiRefNet_lite model
(`model.safetensors` + `config.json`) through the C ABI (`boom_matte_*`) and
writes a 4-channel straight RGBA PNG.

| Option | Meaning |
|--------|---------|
| `--model DIR` | BiRefNet_lite model directory (required) |
| `--in PATH` | input image: PNG, JPEG, WebP, PPM/PGM (required) |
| `--out PATH` | output RGBA PNG (required) |
| `--threshold F` | soft alpha rescale threshold in `[0, 1)` (default 0 disables clipping) |

The same input and threshold produce byte-identical PNG output.

## `boom foley`

Synthesizes mono 44.1 kHz Foley sound effects with a native MMAudio
`medium_44k` model (`boom_foley_*`). With `--video` the audio is conditioned
on the video (video-to-audio, V2A); without it the prompt drives
text-to-audio (T2A). The internal schedule is 25 steps at CFG 4.5, and the
output is deterministic for a fixed seed and inputs.

| Option | Meaning |
|--------|---------|
| `--model DIR` | MMAudio model directory (required) |
| `--video PATH` | input video for V2A (decoded with ffmpeg/ffprobe) |
| `--prompt TEXT` | text prompt (default: empty) |
| `--negative-prompt TEXT` | CFG negative prompt (default `"speech, talking, vocals, singing, music"`; empty disables it) |
| `--duration S` | requested duration in seconds (default 8.0 for T2A, the full video duration for V2A) |
| `--seed N` | noise seed (default 42) |
| `--out-wav PATH` | output 16-bit PCM WAV (required) |
| `--mux-out PATH` | mux the audio into `--video`, copying the video stream (`ffmpeg -c:v copy`, V2A only) |

## `boom classify`

Classifies JSONL records with a multi-head XLM-R model directory (F32
safetensors or a quantized `model.gguf` directory). Each input line is
`{"id": "...", "text": "...", "context": "..."}` (other fields are ignored)
and produces one S-expression line in the same order:

```scheme
(item "id" (model NAME SCHEMA "BUILD") (head LABEL P 0.91) ...)
```

| Option | Meaning |
|--------|---------|
| `--model DIR` | classifier model directory (required) |
| `--labels FILE` | `labels.scm` override (default `<model>/labels.scm`) |
| `--input FILE` | input JSONL file (required) |
| `--output FILE` | S-expression output file (required) |
| `--embed FILE` | optional raw little-endian float32 embeddings (N x 1024 x 4 bytes) |
| `--batch N` | records per encoder batch (default 32) |
| `--device cuda\|cpu` | inference device (default `cuda` when available) |
| `--min-free-vram MB` | require at least MB MiB free CUDA memory before model load; exits 75 (`EX_TEMPFAIL`) without touching outputs |
| `--top-k K` | report the top K labels per head (default 1) |
| `--max-tokens N` | tokenizer truncation (default `labels.scm` value) |

Same-device repeated runs are byte-identical.

## `boom eval`

Answers every validation row greedily - there is no sampling and the row
order is fixed - and writes a JSONL of replies and parsed verdicts plus an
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
engine route converts it once to a q8_0 GGUF - with the tokenizer GGUF (a full
model of the same architecture) supplying the metadata and tensor names - and
caches it under `$SONICBOOM_ENGINE_CACHE`, `$XDG_CACHE_HOME/sonicboom/engine`
or `~/.cache/sonicboom/engine`. The conversion is deterministic, so a cache hit
and a fresh conversion are the same bytes. `boom eval --engine graph` instead
runs the traced device graphs on the safetensors file itself; `chat` has no
traced path.

## `boom chat` and `boom serve`

`chat` is an interactive session against a model - a GGUF file, or a merged
safetensors directory decoded through the engine as above; the conversation is
re-rendered with the model family's chat template each turn, and `/exit` or
`/quit` ends it. A reply ends at the model's declared EOS ids and at the
template's end-of-turn markers (Qwen's `<|im_end|>` and `<|endoftext|>`, Gemma's
`<turn|>` and `<eos>`); a Qwen2.5 EOS or `<|im_end|>` token stops the turn
cleanly with no trailing garbage. `serve` runs the OpenAI-compatible HTTP server; `--model`
auto-detects the model kind from its metadata: a `.gguf` file mounts the chat
endpoints, an image model directory mounts the image endpoint
(`/v1/images/generations`, `/sonicboom/models`, ...) alone. `--image-model DIR`
still names an image model served alongside a chat model. `--models-dir DIR`
discovers chat, image, video, TTS, matte, foley and classifier models under
`DIR` and serves them together with lazy VRAM residency. The endpoints and
request format are described in [serve-openai.md](serve-openai.md).

| Option | `chat` | `serve` |
|--------|--------|---------|
| `--model PATH` | GGUF or merged directory (required) | GGUF file or image model directory (auto-detected) |
| `--image-model DIR` | - | image model served alongside a chat model |
| `--models-dir DIR` | - | auto-discover all supported model kinds under `DIR` |
| `--tokenizer FILE` | tokenizer GGUF for a merged model | - |
| `--n-ctx N` | default 2048 | default 16384 |
| `--temp X` / `--seed N` | sampling | - |
| `--max-tokens N` | per reply, default 512 | - |
| `--system TEXT` | system message | - |
| `--host ADDR` / `--port N` | - | default 127.0.0.1:8000 |
| `--model-id ID` | - | name clients ask for (default: GGUF basename sans `.gguf`) |
| `--backend NAME` | - | `real` (default) or `mock` |

`boom --remote URL COMMAND` is the thin client for a running server. It needs
only Guile and speaks plain HTTP/JSON; the local library is never loaded.
Commands: `models`, `chat`, `image`, `tts`, `video`, `matte`, `foley` and
`classify`, with common `--model ID`, `--out PATH` and `--json` options.

## `boom tune` and `boom version`

`boom tune ARG...` runs `sb-tune` (found on `PATH`, normally beside `boom`)
with its arguments unchanged; `sb-tune --help` lists the autotuning options.

`boom tune --plan --model FILE [--n-ctx N] [--free-mib M]` prints the
runtime's own memory-budget plan for `FILE` on a device with `M` MiB free (the
live device when `--free-mib` is absent), at context length `N` (the file's
`context_length` when absent). The plan is the one the load and every request
boundary use - not an estimate of it - and prints one `[mem-plan]` line per
tier:

| Tier | Contents |
|------|----------|
| 1 | non-expert weights plus a 1 GiB safety margin |
| 2 | KV cache for the configured `n_ctx` plus the verify runtime's reserve |
| 3 | prefill chunk workspace, with the chunk auto-downgraded (4096 -> 2048 -> 1024 -> 512) when memory is tight |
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

### Backend selection and Vulkan runtime

`SONICBOOM_BACKEND` selects the backend for dense LLM sessions and native TTS
sessions. The value is trimmed, case-insensitive, and defaults to `auto`:

| value | behavior |
|---|---|
| `auto` | CUDA if built and available, else Vulkan if built and available, else CPU |
| `cuda` | require CUDA; fail with an error when this build or machine has no CUDA |
| `vulkan` | require Vulkan; fail with the Vulkan initialization reason when unavailable |
| `cpu` | use the CPU reference; LLM sessions run, TTS reports the unsupported status |

Any other value is an error naming the expected values. The Vulkan runtime is
configured by the `SONICBOOM_VK_*` variables below:

| variable | values | meaning |
|---|---|---|
| `SONICBOOM_VK_DEVICE` | physical device index | Select a Vulkan device by index; an out-of-range value reports the device count. |
| `SONICBOOM_VK_ALLOW_CPU` | `1` | Allow a CPU-type Vulkan device when no explicit index is given; CPU-type Vulkan devices are otherwise skipped. An explicit `SONICBOOM_VK_DEVICE` index also allows one. |
| `SONICBOOM_VK_UMA` | `auto`, `0`, `1` | Override UMA detection. `auto` marks the device UMA when the combined `DEVICE_LOCAL` and `HOST_VISIBLE` heap exceeds half of system RAM; `1` requires a `DEVICE_LOCAL`, `HOST_VISIBLE`, `HOST_COHERENT` memory type and enables zero-copy storage. Other values error. |
| `SONICBOOM_VK_WG_GEMV` | `32`, `64`, `128`, `256` | Workgroup size for GEMV shaders; default `128`. Invalid values warn and use 128. |
| `SONICBOOM_VK_BATCH_SUBMIT` | `0`, `1` | Batch shader dispatches into one command-buffer submit and enable the replay path; default `1`. Invalid values warn and use 1; `0` disables batching. |
| `SONICBOOM_VK_EXPERT_MODE` | `auto`, `device`, `host`, `stream` | MoE routed-expert placement; default `auto`. `device` keeps expert weights in device-local memory; `host` uses host-pinned mapped storage on discrete GPUs with enough RAM; `stream` copies each selected expert into a small per-slot device slab. Invalid values warn and fall back to `auto`. |
| `SONICBOOM_VK_PROFILE` | `1` | Enable timestamp-query profiling; prints `[vulkan-profile]` lines to stderr. A device without timestamp queries warns and disables profiling. |
| `SONICBOOM_VK_VALIDATION` | `1` | Enable `VK_LAYER_KHRONOS_validation` when installed; warns and continues without validation when it is missing. |
| `SONICBOOM_VK_CLO` | `auto`, `on`, `off` | Cross-backend CLO glue kernels compiled in-process from Boom IR to SPIR-V; default `auto` uses the MLIR SPIR-V kernels and falls back to the embedded GLSL on failure, `off` uses the embedded GLSL only, `on` requires the CLO kernels and reports each active one on stderr. |
| `SONICBOOM_VK_CAPS` | `auto`, `baseline`, `f16`, `coop` | Optional prefill capability tier; default `auto` picks the highest supported (`coop` > `f16` > `baseline`). `baseline` forces the portable Vulkan 1.2 path; `f16` uses the half-precision tiled prefill GEMM (requires `VK_KHR_16bit_storage` and `shaderFloat16`); `coop` uses the cooperative-matrix prefill GEMM (requires `VK_KHR_cooperative_matrix` 16x16x16 f16*f16+f32, `VK_KHR_16bit_storage`, `shaderFloat16` and `VulkanMemoryModel`). Forcing an unsupported tier errors loudly. |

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
ran. The switch applies to decode only - prefill and the verify step stay
grouped on the device.
