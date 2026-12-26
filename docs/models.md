# Models tested

This page is the record of every model SonicBoom has been run on, across all
supported modalities, including models that have since been retired. A model
that was measured once stays listed here even when it leaves `models/`, so a
result quoted somewhere in the project can always be traced back to the file it
was measured on.

Model files are not part of the repository; `models/` is a local directory.
The reference files, their sizes and checksums are in
[Building SonicBoom](build.html) and in [Benchmarks](benchmark.html).

## Status

| status | meaning |
|---|---|
| **reference** | used by the committed tests, goldens and benchmark tables |
| **measured** | run through `tools/bench.sh` or an equivalent probe for a comparison or a decision; never used in tests, goldens or fixtures |
| **unsupported** | the SonicBoom loader refuses the architecture; any number quoted for it was produced by another runtime and is labelled with that runtime |
| **retired** | tested at some point, no longer part of the set |

Sizes are the local file sizes in bytes (payload totals for model directories).

## LLM (causal decoder)

| model | family | quant | size | status | backend |
|---|---|---|---:|---|---|
| `gemma-4-E4B-it-Q5_K_M.gguf` | Gemma 4 E4B-it | Q5_K_M | 5,481,798,784 | reference - tests, goldens, benchmarks, serving | CPU, CUDA, Vulkan |
| `qwen2.5-7b-instruct-1m-q4_k_m.gguf` | Qwen2.5-7B-Instruct-1M | Q4_K_M | 4,683,073,888 | reference - tests, goldens, benchmarks, serving | CPU, CUDA, Vulkan |
| `Qwen3.6-35B-A3B-Q4_K_M.gguf` | Qwen3.6-35B-A3B (MoE) | Q4_K_M | 20,542,732,576 | reference - benchmarks; expert-pool and long-context work | CUDA, Vulkan |
| `Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf` | Qwythos-9B (`qwen35` dense hybrid) | Q4_K_M | 5,629,108,896 | reference - Qwen3.5 hybrid bring-up, tests and benchmarks | CUDA |
| `Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q5_K.gguf` | Qwen3.6-35B-A3B (MoE), abliterated | Q5_K | 25,346,479,328 | measured - abliterated Q5_K against the official Q4_K_M | CUDA, Vulkan |
| `Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf` | Gemma 4 E4B (uncensored) | Q6_K_P | 6,249,794,528 | measured - recommended uncensored Gemma file | CUDA |
| `Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf` | Gemma 4 E4B (uncensored) | Q8_K_P | 8,133,226,464 | measured 2026-11, file not kept | CUDA |
| `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf` | DeepSeek-R1-Distill-Qwen-1.5B (dense) | Q4_K_M | 1,117,321,312 | measured - decode/prefill attention studies | CPU, CUDA |

The backend column lists verified execution paths. Vulkan LLM covers Qwen2.5,
Gemma 4 and Qwen3.6-35B-A3B MoE with Gated DeltaNet (GDN). Other modalities
and QLoRA training remain CUDA-first; see [Building SonicBoom](build.html) for
the backend build options.

`Q6_K_P` is the recommended uncensored Gemma file. It decodes 22% faster than
`Q8_K_P` (tg64 41.291 vs 33.901 tok/s, prefill 2768.4 vs 2727.4 tok/s) and is
1.9 GB smaller. On five prompts of 256 greedy tokens each (three Chinese
writing, two English), scoring the same token sequences under both files over
the full vocabulary gives a per-token KL(Q8||Q6) of 1.11e-2 mean and 3.38e-1
max, with top-1 agreement on 1302 of 1372 positions (94.9%): the quality
difference is negligible for writing, so only `Q6_K_P` is kept. The `Q8_K_P`
row stays for the record; measured 2026-11, the file was deleted. Their `K_P`
quantization places the per-layer projections in the quantized format, which
older SonicBoom loaders rejected; the current loader accepts it.

The Huihui file carries an extra block (40) for its MTP head; it is
measurement-only and never part of a test or golden.

Qwythos-9B is a 32-block dense hybrid (gated DeltaNet, full attention every
fourth block, dense SwiGLU FFN) with QK-norm and a 1M context. Its definition
is selected automatically from the `qwen35` architecture in the GGUF. CPU
parity is not available: the CPU backend has no Gated DeltaNet kernel.

## Image

| model | family | size | status | backend |
|---|---|---:|---|---|
| `MOSS-Image-SFT` (`OpenMOSS-Team/MOSS-Image-SFT`, safetensors) | MOSS-Image (text-to-image, image-to-image, inpainting) | 27,229,060,886 | reference - end-to-end image generation through the C ABI, Guile and the server | CUDA |

MOSS-Image's text encoder is a Qwen3.5-family 9B model in the checkpoint's own
safetensors; the DiT and VAE run through SonicBoom's image path. Inputs are
read natively as PNG, JPEG, WebP or PPM/PGM and outputs are written as PNG or
encoded video; no Python or PIL is involved.

Runtime features on this model:

- `--lora PATH[:SCALE]` (repeatable) stacks Low-Rank Adaptation weights into
  the DiT at runtime; `SCALE=0` is byte-identical to no LoRA.
- `--step-cache` exposes `off`, `balanced` and `fast`; the library's tier set
  also includes `liteca` and `liteca-fast`, selected through
  `SONICBOOM_MOSS_STEP_CACHE`. The `liteca*` tiers use a low-rank AdaLN gate
  feature cache per CFG branch with deterministic F64 KxK ridge TTC; cache
  size is about 122 MiB and peak VRAM is about 6.7 GiB.
- `--prompts-file` keeps the text encoder, DiT and VAE resident across
  consecutive T2I/I2I calls with bounded embedding caching.

Only the language models above appear in the README's benchmark tables.

## Video

| model | family | size | status | backend |
|---|---|---:|---|---|
| `wan22-i2v-a14b` (`Wan2.2-I2V-A14B`, standalone layout) | Wan2.2 I2V-A14B (HighNoise/LowNoise Q4_K_M GGUF + UMT5-XXL BF16 + Wan2.1 VAE + LoRAs) | 33,648,397,566 | measured - I2V A14B runtime low-rank and 480p -> 720p refine | CUDA |

The standalone `wan22-i2v-a14b/` layout holds `HighNoise/` and `LowNoise/`
Q4_K_M DiT experts (9,651,728,896 B each), `models_t5_umt5-xxl-enc-bf16.pth`
(11,361,920,418 B), `Wan2.1_VAE.pth` (507,609,880 B) and per-expert LoRA
safetensors (1,226,977,424 B each). `Wan2.2-T2V-A14B` (27B total / 14B active)
was also measured in the same family with the 4-step LightX2V LoRA and
`cfg=1.0`; both share the runtime low-rank and VRAM-adaptive streaming path.

`--refine-video` upscales the draft pixels to the target resolution in pixel
space with Lanczos-3 before VAE encode, then runs partial FlowMatch on the
LowNoise expert only (default `--strength 0.45`; 480p `480x832` -> 720p
`704x1280`). Frames are native 16 fps and 81-frame (5.06 s) output was
measured on the 8 GB card.

## TTS

| model | family | size | status | backend |
|---|---|---:|---|---|
| `Ming-3.0-tts-0.5B` | Ming-3.0-TTS (0.5B, 44.1 kHz, NATIVE C++ CAM++) | 3,003,322,101 | reference - native TTS path, deterministic tests and CLI | CUDA, Vulkan |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | Qwen3-TTS (1.7B BF16, 12 Hz speech decoder, 24 kHz) | 4,520,218,951 | reference - native TTS path, deterministic tests and CLI | CUDA, Vulkan |
| `Fun-CosyVoice3-0.5B` (CosyVoice3) | CosyVoice3 (0.5B) | - | measured - original native TTS backend; `configuration.json` layout | CUDA |

`Ming-3.0-tts-0.5B` and `Qwen3-TTS-12Hz-1.7B-CustomVoice` run on CUDA and
Vulkan (`SONICBOOM_BACKEND=vulkan`); CosyVoice3 is CUDA-only and has no CPU or
Vulkan execution path.

All three are detected automatically by `boom tts` from the model directory
(`configuration.json` or `config.json` plus the model weights):

- **Ming-3.0-tts-0.5B** - Qwen2.5-0.5B dense backbone, continuous-latent AR
  loop, 8-layer DiT flow matching (10 CFM steps, CFG 2.0), 8-layer aggregator,
  44.1 kHz Qwen2 decoder + ISTFT. Optional `--prompt-wav` speaker
  conditioning uses a native C++ CAM++ ONNX interpreter, resampler and fbank;
  zero Python at runtime. Deterministic splitmix64 seed.
- **Qwen3-TTS-12Hz-1.7B-CustomVoice** - BF16 Qwen3 discrete multi-codebook
  talker LM, 5-layer code predictor and a 12 Hz non-DiT speech decoder,
  24 kHz mono. Supports `--speaker`, `--language` and `--instruct`.
- **CosyVoice3** - the original native implementation, with `--instruct`
  style control and `--prompt-dir` voice cloning.

`--segments-file` drives multi-segment synthesis for Ming and Qwen3-TTS with
per-segment prompt/instruction/seed/pause settings. All paths produce 16-bit
mono PCM WAV and byte-identical output on a repeated run.

## Matting

| model | family | size | status | backend |
|---|---|---:|---|---|
| `matte` (`ZhengPeng7/BiRefNet_lite`, rev `2ae66b9b`, MIT) | BiRefNet_lite (Swin backbone + deformable decoder) | 177,735,663 | reference - native `boom matte`, deterministic test and CLI | CPU, CUDA |

`boom matte` loads the 4-file `matte/` directory (177,634,392 B safetensors
plus `config.json`, `birefnet.py`, `README.md`) and writes straight RGBA PNG.
Inputs are PNG, JPEG, WebP, PPM or PGM through the native image layer;
`--threshold` clips soft alpha in `[0, 1)` (default 0 disables clipping).
Weight memory is 169.0 MiB and peak device memory 1157.0 MiB on CUDA; CPU
versus CUDA 64x64 max difference is 9.6e-10.

## Foley SFX

| model | family | size | status | backend |
|---|---|---:|---|---|
| `mmaudio` (`mmaudio_medium_44k`, MMAudio medium 44 kHz) | MMAudio (V2A + T2A) | 9,277,948,908 | reference - native `boom foley`, deterministic test and CLI | CUDA |

The 9-file directory holds `weights/mmaudio_medium_44k.pth` (2,487,535,109 B),
`ext_weights/v1-44.pth` (1,221,942,998 B),
`ext_weights/synchformer_state_dict.pth` (950,058,171 B), CLIP ViT-H-14-384
(3,947,081,637 B), and the BigVGAN 44 kHz vocoder. Native CLIP, Synchformer,
flow DiT, VAE and BigVGAN run with a deterministic splitmix64 seed.

`boom foley` generates 44.1 kHz mono WAV from a prompt alone (T2A) or
video-plus-prompt (V2A); the internal schedule is 25 sampling steps at CFG
4.5. `--mux-out` on V2A copies the source video stream and muxes the
generated AAC audio without re-encoding video. MMAudio code is MIT; the HF
checkpoints are CC-BY-NC 4.0 (see the model manifest).

## Encoder / multi-head classifier

| model | family | size | status | backend |
|---|---|---:|---|---|
| `bge-m3` (`BAAI/bge-m3`, rev `5617a9f6`, MIT) | XLM-R bidirectional encoder + Unigram tokenizer | 2,297,415,056 | reference - native `boom classify` and `boom train --task classify` | CPU, CUDA |

The runtime core is 2,295,416,475 B in 19 files (config, FP32 weights and
`tokenizer.json`; the full payload adds `pytorch_model.bin`, sentencepiece and
ColBERT files). The encoder runs natively on CPU and CUDA in F32, F16 and BF16
with `max_tokens=512`; real bge-m3 embeddings have cosine 1.0 (F32/F16) and
0.999984/0.999981 (BF16) against the reference. Peak device memory is
2162 MiB (F32) or 1081 MiB (F16/BF16).

`boom train --task classify` adds any number of classification heads on top
of the frozen encoder with masked per-head loss and held-out temperature
calibration written to `labels.scm`. `boom quant` can then export the
classifier directory as a template-free GGUF (`q4_k_m` or `q5_k_m`, with
`--no-quant-embed` to keep the embedding matrix F32): encoder linear weights
become Q4_K/Q6_K or Q5_K, while heads, LayerNorm, pooler, embeddings and
biases remain F32. Measured sizes on bge-m3 are 432.68 MiB (`q4_k_m`),
490.69 MiB (`q5_k_m`) and 1208.98 MiB (`q4_k_m --no-quant-embed`); same-device
CPU/CUDA runs are byte-identical and Q4 top-1 agreement with F32 is 36/40
(topic) and 40/40 (sentiment) on CUDA.

## Models SonicBoom refuses

These were downloaded and tested for the record; SonicBoom has no loader for
the architecture, and every tool refuses at load. The measurements quoted for
them come from a llama.cpp build and say so.

| model | family | quant | size | status |
|---|---|---|---:|---|
| `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` | Inkling 2 Mini (MoE, looped core layers) | Q4_K | 16,525,559,776 | unsupported - measured in llama.cpp |
| `Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf` | Inkling 2 Mini (MoE, looped core layers) | IQ3_S | 13,340,510,176 | unsupported - measured in llama.cpp |
| `mmproj-Inkling-2-Mini-Uncensored-F16.gguf` | Inkling 2 Mini vision projector | F16 | 639,348,448 | unsupported - used by the llama.cpp vision CLI |

The measurements used llama.cpp b12651, the build carrying Inkling 2 support.
On the 8 GB card Q4_K runs only with host op-offload disabled (the op-offload
compute buffer alone exceeds the card); IQ3_S runs with op-offload on at
`-ngl 8`.

SonicBoom's refusal is clean: the loader fails with `load_gemma4 error`,
`tools/bench.sh` reports each metric empty, and no device memory is left
allocated.

## Retired / Historical

| model | quant | status |
|---|---|---|
| `gemma-4-E4B-it-Q3_K_M.gguf` | Q3_K_M | retired - the performance reference before Q5_K_M; replaced by Q5_K_M |
| `gemma-4-E4B-it-Q4_K_M.gguf` | Q4_K_M | retired - load-time quantization-fallback validation (2026-10-14); never the reference |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Q4_K_M | retired - not part of the test set; no longer tested |

## Evaluation policy

- Gemma 4 E4B is evaluated on **Q5_K_M**. Published Gemma numbers recorded
  before the switch were measured on Q3_K_M and say so where they are quoted.
- Qwen2.5-7B-Instruct-1M is evaluated on **Q4_K_M**; Qwen3.6-35B-A3B on
  **Q4_K_M**; Qwythos-9B on **Q4_K_M**.
- Uncensored, abliterated and vision-projector files are **measurement-only**
  by construction. They are never used in tests, goldens or fixtures, and no
  committed expectation depends on them.
- A model is listed here once it has been loaded by SonicBoom or, for an
  unsupported architecture, once SonicBoom has been asked to load it and
  refused it.
