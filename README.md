# SonicBoom

<img src="assets/sonic-boom-logo.webp" height="600">

[![Quality Gate](https://github.com/hardenedlinux/SonicBoom/actions/workflows/quality.yml/badge.svg)](https://github.com/hardenedlinux/SonicBoom/actions/workflows/quality.yml)
[![Release](https://img.shields.io/github/v/release/hardenedlinux/SonicBoom?label=release)](https://github.com/hardenedlinux/SonicBoom/releases/latest)

**An optimized AI compiler. No Python. One `.so`.**

On a desktop RTX 3050, SonicBoom edits code at **657 tok/s with Gemma 4 E4B
and 519 tok/s with Qwen2.5-7B** — decode to decode, 1.39× and 1.38×
llama.cpp's fastest speculative mode. Its output is identical, bit for bit,
with speculation on or off; llama.cpp's differs from its own plain output on
2 of the 10 turns. It also runs Qwen3.6-35B-A3B — 35B parameters, 3B active,
20.5 GB of weights — on the same 8 GB card, streaming its experts from pinned
host memory.

SonicBoom is written from the ground up in C++ and CUDA, exposed through a
stable C ABI, with GNU Guile as its first-class language. The same single
`.so` on the same 8 GB card drives seven modalities — LLM, image, video, TTS,
matting, foley SFX and multi-head classification — and native deterministic
training.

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
| Decode, context 512 | 40.7 tok/s | 43.4 tok/s | 0.94× |
| Decode, context 4K | 38.3 tok/s | 41.5 tok/s | 0.92× |
| Prefill, 512-token prompt | 1575 tok/s | 1626 tok/s | 0.97× |
| Prefill, 8K-token prompt | 1438 tok/s | 1443 tok/s | 1.00× |
| Prefill, 32K-token prompt | 1022 tok/s | 1046 tok/s | 0.98× |

Both runtimes run the same GGUF on the same machine: RTX 3050 8 GB (sm_86),
Ryzen 5 5500, llama.cpp `43fe9c642` with `-ngl 99 -fa on`. Each figure in the
general-inference table is the median of its harness's process runs. Prefill is
wall-clock time for the whole prompt.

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
use. Qwen3.6-35B-A3B, a 35B-parameter routed-expert model, runs on the same
8 GB card with its experts streamed from host memory: 18.9 tok/s on the
512-token chat set against llama.cpp's 22.0.

## Models

| Modality | Shipped models |
|---|---|
| **LLM** | Gemma 4 E4B-it `Q5_K_M` · Qwen2.5-7B-Instruct-1M `Q4_K_M` · Qwen3.6-35B-A3B MoE (`Q4_K_M`, abliterated `Q5_K`) · Qwythos-9B `Q4_K_M` |
| **Image** | MOSS-Image-SFT — native PNG/JPEG/WebP I/O, runtime multi-LoRA (`--lora PATH[:SCALE]`), step cache (`balanced` / `fast`; `liteca`, `liteca-fast` via `SONICBOOM_MOSS_STEP_CACHE`) |
| **Video** | Wan2.2-I2V-A14B and Wan2.2-T2V-A14B — 16 fps, pixel-space Lanczos-3 `--refine-video`, VRAM-adaptive expert streaming |
| **TTS** | Ming-3.0-tts-0.5B (44.1 kHz, native C++ CAM++) · Qwen3-TTS-12Hz-1.7B-CustomVoice (24 kHz) · CosyVoice3 |
| **Matting** | BiRefNet_lite — `boom matte`, straight RGBA PNG |
| **Foley SFX** | MMAudio `medium_44k` — `boom foley`, 44.1 kHz V2A and T2A |
| **Encoder / classifier** | BAAI/bge-m3 (XLM-R) — multi-head classification, F32 and `Q4_K_M`/`Q5_K_M` GGUF |

Full file list, sizes and retired models: [docs/models.md](docs/models.md).

**Since Round 49**

- **Layer 1 is pure C++23.** No native-torch, no SonicCross: a cold CUDA build
  is 470 objects (25 CUDA).
- **One gateway.** `boom serve --models-dir DIR` discovers seven model kinds
  with lazy VRAM residency, serves an embedded Web UI at `/`, and talks to
  `boom --remote URL` thin clients over plain HTTP/JSON.
- **Training on 8 GB.** QLoRA on quantized 7B–9B GGUFs — Qwen2.5-7B `Q4_K_M`
  peaks at 4,774.6 MiB, Gemma-4-E4B `Q5_K_M` at 3,640.6 MiB — with `--resume`
  and `--export-adapter`.
- **Classification.** Frozen-encoder XLM-R with multi-head LoRA, held-out
  temperature calibration in `[0.25, 5.0]`, and template-free `Q4_K_M` /
  `Q5_K_M` GGUF export.

## Multimodal

Every sample below was generated locally on a single **RTX 3050 8 GB** through
the same `libsonicboom.so` and `boom` CLI.

<table>
  <tr>
    <th align="center">MOSS-Image-SFT · 1024×1024 · 12 steps</th>
    <th align="center">Wan2.2-A14B · 704×1280 · 81f · 2-step refine</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/moss-image-1024-12step.webp" alt="MOSS-Image-SFT 1024x1024 12-step portrait generated on RTX 3050 8 GB" width="380">
    </td>
    <td align="center">
      <a href="assets/wan22-a14b-720p-81f-refine.mp4">
        <img src="assets/wan22-a14b-720p-81f-refine.webp" alt="Wan2.2-A14B 704x1280 81-frame 2-step refined video generated on RTX 3050 8 GB" width="214">
      </a>
      <br><sub>Click for full 704×1280 MP4 (16 fps, 5.06 s, 480p → 720p 2-step refine)</sub>
    </td>
  </tr>
</table>

| Model | Workload (RTX 3050 8 GB) | Latency | Peak VRAM / Host |
|---|---|---:|---|
| **Wan2.2-T2V-A14B** (27B / 14B active, Q4_K_M, LightX2V 4-step LoRA, `cfg=1`) | `480×832`, 81f (5.06 s), 4 steps | **501 s** (8m 21s, **7.99×** vs 20-step 4,006 s) | 5,674 MiB / 10.7 GB RSS |
| **Wan2.2-T2V-A14B** (27B / 14B active, Q4_K_M, LightX2V 4-step LoRA, `cfg=1`) | `704×1280`, 61f (3.81 s), 4 steps | **1,120 s** (18m 40s) | 7,818 MiB / 11.1 GB RSS |
| **Wan2.2-A14B** (480p → 720p 2-step latent refine, `--refine-video`) | `704×1280`, 61f / 81f (5.06 s), 2 steps | **658 s** (**1.70×** vs direct) / **994 s** (16m 34s) | 6,509 / 7,589 MiB |
| **Wan2.2-I2V-A14B** (first-frame-locked I2V, 4-step LoRA, `cfg=1`) | `480×832`, 81f (5.06 s), 4 steps | **542 s** (9m 02s) | 5,857 MiB / 11.1 GB RSS |
| **MOSS-Image-SFT** (T2I, `boom_fattn_full` + AVX2 BF16 text encode) | `1024×1024`, 8 steps (warm / cold) | **41.1 s** / 61.4 s (text encode **5.1×**: 30.0 → 5.84 s, warm hit **0.0 ms**) | 6,875 MiB |
| **MOSS-Image-SFT** (I2I `--image --strength 0.6`, `--step-cache fast`) | `1024×1024`, 12 steps | **55.4 s** (45.3 dB PSNR vs off) | Zero OOM |
| **MOSS-Image-SFT** (Inpainting `--image --mask`) | `1024×1024`, keep-region fidelity | **42.49 dB** PSNR | Zero OOM |
| **CosyVoice3-0.5B**, **Qwen3-TTS-12Hz-1.7B**, **Ming-3.0-tts-0.5B** (TTS) | Native `--instruct` & `--prompt-dir` voice control | Local GPU | Zero OOM |

- **Generic VRAM-adaptive residency.** Zero GPU-name hardcoding: `Wan2.2-T2V-A14B` computes resident layers from free VRAM automatically (`8 GB → 0/40 stream`, `12 GB → 18/40 hybrid`, `16 GB → 37/40 hybrid`, `24/32 GB → 40/40 full`), paired with background pinned prefetch and capability-keyed `boom_fattn_full` per-device autotuning.
- **Warm resident image batching.** `boom image --prompts-file` keeps text encoder, DiT, and VAE resident across consecutive T2I/I2I calls with bounded embedding caching.
- **Bit-identical verification.** A14B 33f smoke runs match bit for bit; AVX2 BF16 text encoding matches scalar with `max_abs=0`.

```sh
# Text-to-image (also supports --prompts-file, --image, --mask, --step-cache)
build/bin/boom image --model models/MOSS-Image-SFT \
  --prompt "Luxury editorial portrait at golden hour" \
  --size 1024x1024 --steps 12 --seed 42 --out out.png

# Text-to-video (Wan2.2-T2V-A14B + 4-step LightX2V LoRA, native 16 fps)
build/bin/boom video --model models/wan22-a14b \
  --lora-high models/wan22-a14b/loras/wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors \
  --lora-low  models/wan22-a14b/loras/wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors \
  --prompt "Cinema close-up portrait in warm amber light" \
  --size 704x1280 --frames 61 --steps 4 --cfg 1.0 --quant q4_k --out out.mp4

# Text-to-speech with native voice instruction
build/bin/boom tts --model models/Fun-CosyVoice3-0.5B \
  --text "Welcome to SonicBoom." --instruct "Please speak slowly." --out out.wav
```

Community multimodal benchmarks live in a **separate script** so you can run
image, video, and TTS independently of the LLM text benchmark
(`tools/community-bench.sh`):

```sh
tools/community-multimodal-bench.sh \
  --image-model models/MOSS-Image-SFT \
  --video-model models/wan22-a14b --video-lora models/wan22-a14b/loras \
  --tts-model models/Fun-CosyVoice3-0.5B
```

## Training

End-to-end native training runs in C++ and CUDA through the same `boom` CLI.

- **Full pipeline:** `boom prep` (ChatML JSONL → shards) → `boom train` (LoRA or QLoRA on a quantized GGUF) → merge (`float32` / `bfloat16`) → `boom prune` (corpus vocabulary pruning) → `boom quant` (GGUF quantization).
- **QLoRA on 8 GB:** `--model model.gguf` keeps the quantized base packed and trains F32 LoRA adapters; `--resume` continues the schedule and `--export-adapter` writes a PEFT adapter.
- **Classification:** `boom train --task classify` trains XLM-R classification heads with LoRA, calibrates per-head temperatures on held-out data, merges offline, and `boom quant` exports `q4_k_m`/`q5_k_m` without a template GGUF.
- **Deterministic release gates:** `train determinism (chatml)` and `train determinism (lora)` are verified on every release gate run.
- **Details:** [docs/training.md](docs/training.md) and [docs/cli.md](docs/cli.md).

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

## Install

Linux x86-64 packages are published with every release; no build step and no
environment variables are needed. Pick the build for your GPU from
[v0.2.1](https://github.com/hardenedlinux/SonicBoom/releases/tag/v0.2.1) —
`sm86` (RTX 30-series), `sm89`, `sm120`, `all`, or `vulkan` (Zero CUDA).
Read the [v0.2.0 release announcement](https://hardenedvault.com/articles/sonicboom-v0-2-0.html).

```sh
# tarball: bin/, lib/, include/, share/guile/, INSTALL.md
tar xzf sonicboom-0.2.1-linux-x86_64-cuda13-sm86.tar.gz
sonicboom-0.2.1-linux-x86_64-cuda13-sm86/bin/boom version

# Debian package: /usr/bin/boom, /usr/lib/x86_64-linux-gnu/libsonicboom.so
sudo apt install ./sonicboom-sm86_0.2.1-1_amd64.deb
```

### Vulkan (Zero CUDA)

**Zero CUDA. Zero Python. Zero PyTorch.** End-to-end free-software runtime
and driver stack on Vulkan + Mesa (Intel / AMD), advancing toward a verifiable
**Libre SBOM**, individual sovereignty, and compute democracy.

```sh
# Debian package (Zero CUDA deps): /usr/bin/boom, libvulkan1
sudo apt install ./sonicboom-vulkan_0.2.1-1_amd64.deb

# Tarball
tar xzf sonicboom-0.2.1-linux-x86_64-vulkan.tar.gz
SONICBOOM_BACKEND=vulkan \
  sonicboom-0.2.1-linux-x86_64-vulkan/bin/boom chat --model /path/to/model.gguf
```

- **Scope.** Vulkan `v0.2.1` covers LLM inference (dense `Qwen2.5`,
  `Gemma-4`, and `Qwen3.6-35B-A3B` MoE + Gated DeltaNet),
  faster-than-real-time TTS, and QLoRA training (`boom train --qlora`) —
  Zero CUDA. The other modalities (image, video, matting, foley, classify)
  remain CUDA-first.
- **Verified.**
  - Faster-than-real-time Vulkan TTS: `Ming-3.0-tts-0.5B` RTF `0.467`
    (CUDA `0.365`), `Qwen3-TTS-12Hz-1.7B` RTF `0.634` (CUDA `0.490`);
    3/3 WAV byte-identical determinism.
  - RTX 3050 8 GB Vulkan LLM (greedy decode): `Qwen2.5-7B Q4_K_M`
    `38.4 tok/s` (75.0% BW, 91.9% of CUDA, 64/64 token match),
    `Gemma-4-E4B Q5_K_M` `48.4 tok/s` (66.5% BW),
    `Qwen3.6-35B-A3B Q5_K` `6.75 tok/s` in `host` mode on `2.2 GiB` VRAM.
  - ThinkPad Intel Arc MTL (`uma=1`, Mesa 25.2.8): `Qwen2.5-7B Q4_K_M`
    `10.5 tok/s`. `test_vulkan_ops`: `2,271 / 2,271` PASS on RTX 3050 and
    Intel Arc MTL.
- **Embeddable single `.so` & mobile/edge ready.** `14.18 MiB` stripped
  Vulkan-only `.so` (or `94 MiB` full-CUDA) with full MLIR + CLO retained.
  `SONICBOOM_BUILD_GUILE=OFF` + `SONICBOOM_EXPORT_CAPI_ONLY=ON` exports
  exactly **161 `boom_*` symbols** (Zero `mlir::`/`llvm::`/`sonicboom::`
  leaks), Zero Guile, Zero CUDA, with `capi.h` installed. Embed complete LLM
  inference — and 7-modality AI on CUDA — directly into any existing
  C/C++/Guile application: Zero Python, Zero PyTorch, Zero containers.
  Official binaries currently ship for `linux-x86_64`; portable Vulkan 1.2
  shaders (dynamic `gl_SubgroupSize`, no warp-32 lock-in, no 8/16-bit
  storage extensions) plus UMA zero-copy are designed to be linked or ported
  directly to Android/ARM64 mobile GPUs (Adreno/Mali).
- **Toward a fully free-software stack & Libre SBOM.** On Vulkan + Mesa
  (Intel / AMD), SonicBoom runs end-to-end on a 100% free-software runtime
  and driver stack toward a verifiable Libre SBOM, individual sovereignty,
  and compute democracy.

### Docker (GHCR)

```sh
docker run --rm --gpus all -p 8000:8000 \
  -v /path/to/models:/models \
  ghcr.io/hardenedlinux/sonicboom:v0.2.1-cuda13-all
```

Starts `boom serve --host 0.0.0.0 --port 8000 --models-dir /models` with the
Web UI at http://localhost:8000/. `:latest` tracks the current release.

The CUDA 13.0 runtime is not bundled. NVIDIA's apt packages under
`/usr/local/cuda-13.0` are found without configuration; the `.deb` depends on
them, and the tarball's `INSTALL.md` has the install commands. A current
driver providing `libcuda.so.1` is required.

`boom` is a Guile program, so GNU Guile 3.0.9+ and guile-json 4.7.3+ must be
installed. Guile comes from the Debian/Ubuntu archive:

```sh
sudo apt install guile-3.0
```

guile-json must be built from its upstream source,
[aconchillo/guile-json](https://github.com/aconchillo/guile-json); **do not
install the distribution's `guile-json` package**:

```sh
git clone --depth 1 --branch 4.7.3 https://github.com/aconchillo/guile-json.git
cd guile-json
autoreconf -i
./configure --prefix=/usr/local
make -j"$(nproc)"
sudo make install
```

### Server dependencies

`boom serve` is a GNU Artanis app. If you need the server, install GNU Artanis
following the installation section of the
[GNU Artanis manual](https://www.gnu.org/software/artanis/manual/manual.html#org2697439).
A SonicBoom-packaged Artanis is planned.

## Quick start

Requirements: Linux x86-64, g++-13, CMake, Ninja, CUDA 13.0 (12.0 is the
minimum supported toolkit), an NVIDIA GPU (tested on sm_86), GNU Guile 3.0 and
guile-json 4.7.3 as set up in [Install](#install). Full details are in
[docs/build.md](docs/build.md).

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

### Use the command line

`boom`, built at `build/bin/boom` and installed to `bin/boom`, needs no
environment variables. It chats, serves, and runs the training pipeline:

```sh
build/bin/boom chat --model models/qwen2.5-7b-instruct-1m-q4_k_m.gguf
build/bin/boom serve --model models/qwen2.5-7b-instruct-1m-q4_k_m.gguf --port 8000

build/bin/boom prep  --data train.jsonl --val val.jsonl \
  --tokenizer base.gguf --out shards
build/bin/boom train --model model.safetensors --shards shards \
  --export-merged merged
build/bin/boom prune --model merged --tokenizer base.gguf \
  --out pruned corpus.jsonl
build/bin/boom quant --in pruned --template base.gguf \
  --type q4_k_m --out model-q4_k_m.gguf
```

Every subcommand is documented in [docs/cli.md](docs/cli.md).

### Serve an OpenAI-compatible API

Start the server with `boom serve`; server dependencies and options are in
[Install](#install) and [docs/serve-openai.md](docs/serve-openai.md#7-running).

```sh
build/bin/boom serve --model models/qwen2.5-7b-instruct-1m-q4_k_m.gguf \
  --model-id qwen2.5-7b --n-ctx 16384 --port 8000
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
of a long chapter only prefills the new instruction. The real backend keeps
one session on an 8 GB card; see
[docs/serve-openai.md](docs/serve-openai.md#7-running) to serve several
conversations on larger GPUs.

For a multimodal gateway, point `--models-dir` at a directory of models:

```sh
build/bin/boom serve --models-dir models --port 8000
build/bin/boom --remote http://127.0.0.1:8000 models
```

It discovers chat, image, video, TTS, matte, foley and classifier models,
loads each lazily on first request, serves the embedded Web UI at `/`, and
exposes `/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`,
`/v1/audio/speech`, `/v1/videos/generations`, `/v1/images/matte`,
`/v1/audio/foley` and `/v1/classify`. `boom --remote URL` needs only Guile:
plain HTTP/JSON, no local library.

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

Both `llama-bench` and `llama-server` come from `LLAMA_BIN`; build them with
`cmake --build build -j --target llama-bench llama-server` (from your
llama.cpp checkout). Add `--no-llama` to measure SonicBoom alone, in which
case every llama.cpp cell reads `skipped`; use it when a third large model
does not fit alongside llama.cpp `-ngl 99` on your card (SonicBoom still runs
it with zero OOM). The script prints its own command line, the llama.cpp
version and commit, and the SM clock sampled inside each measurement window.
`[SonicBoom autotune]` detail lines are diverted to a temporary
`${TMPDIR:-/tmp}/sb-autotune-<pid>.log` (path printed at the end) unless
`--verbose-autotune` or `SONICBOOM_FATTN_REPORT=1` is set; the code-editing
summary is printed as a Markdown table.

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
[docs/benchmark.md](docs/benchmark.md#code-editing). Post your run under the
`benchmark` label in
[the issue tracker](https://github.com/hardenedlinux/SonicBoom/issues?q=is%3Aissue+label%3Abenchmark);
earlier runs are in issues
[#1](https://github.com/hardenedlinux/SonicBoom/issues/1),
[#2](https://github.com/hardenedlinux/SonicBoom/issues/2),
[#3](https://github.com/hardenedlinux/SonicBoom/issues/3),
[#4](https://github.com/hardenedlinux/SonicBoom/issues/4) and
[#5](https://github.com/hardenedlinux/SonicBoom/issues/5).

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

- **Runtime.** Pure C++23 Layer 1 with its own refcounted storage, operator
  registry and CPU/CUDA kernels. Each decode step is one CUDA Graph replay,
  with an on-device KV cache and exact prefix reuse.
- **Kernels.** SonicBoom's own attention kernels (`boom_fattn` for prefill,
  `boom_fdec` for decode and verification) and ggml-derived quantized matmuls,
  6.2% of the engine's code being line-identical to llama.cpp (commit
  `43fe9c642`), almost all of it these matmuls (measured by
  [tools/provenance](tools/provenance/README.md)), MIT-attributed in
  [NOTICE](NOTICE) and not linked as a dependency.
- **Compiler.** An MLIR dialect, Boom IR, that lowers fused glue kernels
  straight to PTX; every pass has an on/off switch.
- **Beyond LLMs.** Video, image, TTS, matting, foley SFX, multi-head
  classification and native deterministic training run through the same C ABI,
  alongside a Scheme research route with autograd and AdamW.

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

For closed-source commercial embedding (desktop, server, mobile/Android, or game
engines) without GPLv3 copyleft obligations, commercial dual licensing is
available from HardenedVault — contact
[consulting@hardenedvault.com](mailto:consulting@hardenedvault.com).
