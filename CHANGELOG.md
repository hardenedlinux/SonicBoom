# Changelog

All notable changes to SonicBoom are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] — 2026-12-27

### Added

- **Faster-than-real-time Vulkan TTS (Zero CUDA).** Vectorized
  `tts_gemv_bf16` and batched command submissions:
  - `Ming-3.0-tts-0.5B` (44.1 kHz): RTF `1.14 -> 0.467` (**2.44x**, CUDA
    `0.365`).
  - `Qwen3-TTS-12Hz-1.7B-CustomVoice` (24 kHz): RTF `1.40 -> 0.634`
    (**2.21x**, CUDA `0.490`).
  - 3/3 WAV byte-identical determinism.
- **Vulkan QLoRA training MVP (Zero CUDA).** `boom train --qlora` with
  `SONICBOOM_BACKEND=vulkan`, portable GLSL 450 backward + AdamW shaders
  (`gemm_quant_t`, `matmul_f32_grad`, `rmsnorm_bwd`, `rope_bwd`,
  `silu_mul_bwd`, `gelu_mul_bwd`, `attention_bwd`, `cross_entropy_bwd`,
  `adamw_update`). Verified on `Qwen2.5-7B Q4_K_M` and `Gemma-4-E4B Q5_K_M`
  with `--resume`, PEFT adapter export, ~0.5 GiB lower peak VRAM than CUDA,
  and bit-identical loss between CUDA+Vulkan and zero-CUDA builds.
- **Pure C ABI SDK & 161-symbol export hygiene.** `SONICBOOM_BUILD_GUILE=OFF`
  + `SONICBOOM_EXPORT_CAPI_ONLY=ON` (`-fvisibility=hidden` +
  `capi/sonicboom.map`) exports exact **161 `boom_*` symbols** (Zero
  `mlir::`/`llvm::`/`sonicboom::` leaks), `14.18 MiB` stripped
  `libsonicboom.so`, Zero Guile, Zero CUDA, `capi.h` installed.
- **Official Vulkan Debian package.** `tools/package.sh --vulkan` now builds
  `sonicboom-vulkan_0.2.1-1_amd64.deb` (Zero CUDA deps,
  `Depends: libvulkan1, guile-3.0, ...`).

### Changed

- **Vulkan LLM 2nd-pass tuning (RTX 3050).**
  - `Qwen2.5-7B Q4_K_M` decode `35.2 -> 38.4 tok/s` (75.0% BW, 91.9% of CUDA
    `41.8`, 64/64 token match with CUDA).
  - `Gemma-4-E4B Q5_K_M` decode `39.7 -> 48.4 tok/s` (66.5% BW).
  - 256/512-token prefill: `Qwen2.5` `60.8/59.5 -> 108.0/103.9 tok/s`
    (1.78x), `Gemma-4` `93.7/90.7 -> 148.7/141.5 tok/s` (1.59x).

### Fixed

- SiLU gate derivative bug in both host `qlora.cpp` and Vulkan backward
  (`a562f0e`).
- Missing `VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT ->
  VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT` barrier in
  `VkContext::Batch::submit()` on UMA GPUs (`93e0bc5`), eliminating
  non-deterministic cache coherency failures on Intel Arc (MTL) Mesa 25.2.8.
- Restored the portable `vec4` `k4` + `s_slot` `attention_decode` path
  (`93e0bc5`) after R57's subgroup fast path failed deterministically on
  Intel Arc (MTL) and `llvmpipe`.

### Verified

- `test_vulkan_ops`: **`2,271 / 2,271`** checks pass (Zero failures) on both
  NVIDIA RTX 3050 and ThinkPad Intel Arc MTL (Mesa 25.2.8, `uma=1`, 2/2
  consecutive runs).

## [0.2.0] — 2026-12-26

### Added

- **Initial cross-vendor Vulkan 1.2+ compute backend (LLM inference).**
  Dense `Qwen2.5` and `Gemma-4`, plus `Qwen3.6-35B-A3B` MoE + Gated
  DeltaNet, with dynamic `gl_SubgroupSize`, UMA zero-copy, discrete
  `host`/`stream` expert modes, embedded SPIR-V shaders (no runtime shader
  files), and same-device bit-identical determinism.
- **Block-level vectorized K-quant/Q8_0 GEMV** and compile-time
  format-specialized MoE shaders:
  - `Qwen2.5-7B`: `5.0 -> 35.2 tok/s` on RTX 3050, `3.95 -> 10.5 tok/s`
    on Intel Arc MTL (Mesa 25.2.8, UMA zero-copy).
  - `Gemma-4-E4B`: `6.5 -> 39.7 tok/s` on RTX 3050.
  - `Qwen3.6-35B-A3B`: `4.4 -> 6.75 tok/s` in `host` mode on 2.2 GiB VRAM.
- **Zero-CUDA Vulkan release tarball** (`linux-x86_64`).
- **`test_vulkan_ops`**: 1,094/1,094 checks passing on both NVIDIA RTX 3050
  and Intel Arc MTL (Mesa 25.2.8).

### Changed

- **Binary slimming with full MLIR + CLO retained**
  (`-ffunction-sections -fdata-sections -Wl,--gc-sections
  -Wl,--exclude-libs,ALL`): CUDA `libsonicboom.so` `131 -> 94 MiB` (-28%,
  dynamic symbols `105,171 -> 6,183`); Vulkan-only `libsonicboom.so`
  `14.5 MiB` (tarball `6.1 MiB`, Zero CUDA).

### Fixed

- Qwen2.5 `boom chat` EOS stop handling (`<|im_end|>` / `<|endoftext|>`).
  Zero trailing artifacts.

## [0.1.5] — 2026-12-25

### Added

- **Pure C++23 Layer 1.** Removed `third_party/native-torch/` (817K+ lines,
  409 MB `libaten_core.a`, 4 submodules) and SonicCross; objects `1200 → 470`
  (`.cu.o`: `258 → 25`).
- **Seven modalities in one engine:** LLM; `MOSS-Image-SFT` (native
  PNG/JPEG/WebP, multi-LoRA, LiteCa `step_cache`); `Wan2.2-I2V-A14B`
  (pixel-space Lanczos-3 `--refine-video`); TTS (`Ming-3.0-tts-0.5B`,
  `Qwen3-TTS-12Hz-1.7B-CustomVoice`, `CosyVoice3`); `BiRefNet_lite`
  (`boom matte`); `MMAudio` (`boom foley`); `BAAI/bge-m3` XLM-R
  (`boom classify`, BF16/FP16 Tensor Core training, template-free
  `Q4_K_M`/`Q5_K_M` export).
- **QLoRA 7B–9B on 8 GB VRAM:** `Gemma-4-E4B Q5_K_M` (`3640.6 MiB` peak),
  `Qwen2.5-7B Q4_K_M` (`4774.6 MiB` peak), `--resume`,
  `--export-adapter`.
- **Unified multimodal gateway:** `boom serve --models-dir /models`
  (auto-discovery, `/v1/audio/speech`, `/v1/videos/generations` +
  `/v1/jobs/<id>`, `/v1/images/matte`, `/v1/audio/foley`, `/v1/classify`),
  embedded Web UI at `/`, and `boom --remote`.
- **Docker image:** `ghcr.io/hardenedlinux/sonicboom:v0.1.5-cuda13-all`
  / `:latest` (GNU Artanis, `guile-json 4.7.3`, `ffmpeg`,
  `VOLUME /models`, default port `8000`).
- **Docs site refreshed;** stale references scrubbed.

## [0.1.4] — 2026-12-21

### Added

- **Video (`Wan2.2-T2V-A14B` & `Wan2.2-TI2V-5B`).** Two-expert MoE Q4_K_M
  streaming (`< 6 GiB` VRAM, `VmLck=0`), generic VRAM-adaptive residency
  (`8G/12G/16G/24G/32G`), background pinned prefetch, 16-channel tiled
  `Wan2.1_VAE`, runtime low-rank LightX2V 4-step/8-step LoRA (`cfg=1` fast
  path: 480p 81f `501 s` `7.99×`, 720p 61f `1,120 s`), native `16 fps` MP4
  output, and Tensor Core `boom_fattn_full` (`single-f16` plus per-device
  capability-keyed autotune).
- **Image (`MOSS-Image`).** Deterministic VAE encoder, SDEdit I2I
  (`--image --strength`), inpainting (`--mask`, `42.49 dB` keep-region PSNR),
  default `boom_fattn_full` plus autotune, AVX2 blocked BF16 multi-token
  matmul (`5.1×` text encode, bit-identical `max_abs=0`), warm resident batch
  mode (`--prompts-file`, bounded embedding cache, `41.1 s` warm 8-step
  `1024×1024` T2I), and `--step-cache {off|balanced|fast}`.
- **TTS (`CosyVoice3`).** Native `--instruct` and `--prompt-dir` voice
  control (`struct_size`-gated C API).
- **LLM (`Qwen4-35B-A3B`).** `pp512` `3.25×` speedup (`54.3 → 176.4 tok/s`),
  `tg128` `21.75 → 27.52 tok/s`, and declarative `blk.40.*` MTP with
  spill-aware `SONICBOOM_MTP=auto`.
- **Benchmarking & Docs.** Standalone `tools/community-multimodal-bench.sh`
  (separate from the LLM `tools/community-bench.sh`), Markdown code-editing
  summary tables and quiet autotune logs, README multimodal/training
  showcase, and a physical split of `gemma4_plan.cpp`.

### Quality

- R42 `round-gates.sh --final` 12/12 PASS, Quality CI 13/13 PASS (`109/109`
  tests/ASan+UBSan, 0 diagnostics), `compute-sanitizer` 0 errors.

## [0.1.3] — 2026-12-10

### Added

- **`boom`, a zero-environment command line.** One entry point for the whole
  pipeline: `chat`, `serve`, `prep`, `train`, `export`, `prune`, `quant`,
  `eval`, `tune`, `version`, `help`. The POSIX-sh launcher derives its prefix
  from its own path and exports `GUILE_LOAD_PATH`, `LD_LIBRARY_PATH` and
  `GUILE_AUTO_COMPILE` to the Guile child only, so an installed or extracted
  tree runs without setting any variable. `boom COMMAND --help` and
  `boom help COMMAND` work for every subcommand.
- **Python-free, reproducible LoRA fine-tuning.** A deterministic TF32
  training GEMM profile, per-block activation checkpointing (fine-tuning a
  rank-16 adapter at sequence length 576 on an 8 GB RTX 3050), masked
  cross-entropy with `ignore_index=-100`, token-weighted gradient
  accumulation, warmup/cosine/constant schedules, and byte-identical
  `--resume`. `boom export --merged DIR --dtype bf16` merges the adapter and
  rounds to BF16 with IEEE round-to-nearest-even, writing a single
  `model.safetensors` plus the complete Hugging Face tokenizer.
- **Lossless vocabulary pruning.** `boom prune` keeps the GPT-2 byte alphabet,
  every special token, every corpus token and every merge-tree ancestor,
  renumbers the retained ids and slices the embedding/tied head, so a corpus
  that uses a small corner of a 151,936-token vocabulary can ship a
  4,096-token model with identical tokenization. Deterministic; writes the
  pruned HF tokenizer and `vocab_remap.json`.
- **Native quantizers and a GGUF v3 writer.** Q8_0, Q4_0, Q5_0, Q4_K, Q5_K and
  Q6_K reference quantizers and a streaming GGUF writer, exposed as
  `boom_gguf_quantize`; `boom quant` converts safetensors to GGUF against a
  template tokenizer and, when `vocab_remap.json` is present, renumbers the
  tokenizer tables and slices the embedding/output rows to the pruned
  vocabulary. Byte-identical run to run.
- **qwen35 dense hybrids.** Model loading through model definitions, the Qwen
  chat family with the Qwen3.5 thinking-off template, and per-pair YaRN
  magnitude (`mscale`) for partial-RoPE configurations.
- **Synchronous strict model unload.** `boom_llm_model_unload` releases the
  GGUF buffer, host pins and device weights synchronously and refuses while a
  session is live, for callers that switch models per task.

### Fixed

- The `[threadpool-prof]` stderr line is gone.
- `boom eval` stops GGUF generations at EOS and detokenizes them; merged KV
  cache shapes and spot-adapter indexing are correct.
- The CLI reads text files to EOF, accepts optional integer options, reports a
  failing subcommand by name, and locates `libsonicboom.so` by file rather
  than directory; the build mirrors the Guile modules into the build tree so
  the smoke tests and the installed `bin/boom` load them.
- The shipped library searches NVIDIA's standard CUDA installation locations.
- The quantizer validates the source element size and covers every GGUF type
  in its switch.

## [0.1.2] — 2026-12-08

### Fixed

- **Out-of-bounds `cp.async` in the decode-attention kernel.** When the decode
  context held fewer slots than the kernel's key tile (`n_slots < KT`),
  `boom_fdec_kernel` wrapped its slot index past the end of the shared-memory
  key stage and issued `cp.async` for a tile outside it. The wrap now lands
  inside the stage being written. Found by `compute-sanitizer --tool memcheck`
  on the default path; `test_generate` and the new targeted kernel test report
  0 errors.
- **Sibling decode shapes could take different GEMM kernels.** A shape whose
  own record was absent asked the cached family map before the shipped
  family-group table, so a warm cache could answer with a different kernel than
  a cold one, and the choice could differ from the per-architecture table.
  Fixed numerics now resolves the decode family from the shipped table first
  and only then reads cached records, so every shape in a family group takes
  the same kernel.

## [0.1.1] — unreleased

### Known issues fixed

- **Numerical results depended on autotune timing and cache state**
  (community report: speculative decoding on/off was not bit-identical, and
  every prebuilt-release record said `cache=miss`). A choice that changes
  arithmetic may now depend only on the model, the shape and the GPU
  architecture. The decision is documented in [docs/tuning.md](docs/tuning.md).

### Fixed

- Every autotuner record is classified **neutral** (all candidates write
  byte-identical bytes, with a bytewise invariant test) or **affecting**
  (changes arithmetic or the plan). Affecting picks are resolved from a
  per-architecture table shipped inside the library (188 entries for sm_86),
  never from a timed race; neutral records may still be tuned at runtime.
  Timing affecting candidates is possible only in the explicit
  `SONICBOOM_TUNE=offline` mode that writes the shipped table, never at
  runtime. A cold cache, a warm cache, a read-only cache and
  `SONICBOOM_TUNE_JITTER=1` now produce the same token streams, with
  `SONICBOOM_SPEC=off` and `SONICBOOM_SPEC=auto`, on all three test models.
- The prebuilt release's permanent `cache=miss`: a timing record settled while
  the host was busy was discarded, so a never-quiet machine re-timed every
  neutral table in every process. A contended neutral record is now persisted
  (traced as `write-contended`), and a second process hits the cache.
- `backward!` no longer materialises the gradient of a frozen training
  operand. A fused matmul adjoint wrote both operand gradients and an embedding
  scatter built the whole vocabulary-sized table gradient even when the base
  weight was not a leaf; on a decoder fine-tune those dead buffers were most of
  the activation memory. The adjoint now emits only the halves the backward
  walk consumes.
- Speculative decoding changed the expert-pool budget: the verify runtime's
  one 64-slot pool block was taken only when spec ran, so the off and auto
  arms sized different pools (1856 slots for spec off against 1792 for spec
  auto in the round-27 gate, a 1.13% win for spec off that was provisioning,
  not decoding). The verify
  runtime's memory is now reserved before the pool is sized in both arms,
  so off and auto run with the same pool.

### Changed

- **Whole-model expert residency.** At load, if the free VRAM after the
  non-expert weights, the KV cache for the configured context and the
  runtime/workspace still holds every expert plus a 5% margin, the pool is
  created to hold the whole expert set, preloaded, with expert lookup as a
  direct table read and no streaming. Otherwise the growable streaming pool
  is kept. The decision and its numbers are logged. The result is
  bit-identical to streaming; `SONICBOOM_EXPERTS_RESIDENT=1|0` forces either
  arm.

### Added

- `docs/tuning.md`: the record-kind table, the fixed-numerics rule, cache
  persistence and the procedure that regenerates the shipped table.
- `docs/benchmarks.md` lists the three test models with their exact file
  sizes and SHA-256, and documents the spec identity check.
- `tools/gen-canonical-tune.py` (regenerates the shipped table from a
  validated tune archive) and `tools/spec-identity-ab.sh` (compares every
  code-edit turn's token hash between `SONICBOOM_SPEC=off` and
  `SONICBOOM_SPEC=auto`).
- **LoRA fine-tuning on the traced training pipeline.** `lora-linear` adds
  the adapter term to a frozen base weight; the base stays a plain tensor, so
  the training graph allocates no gradient or optimizer state for it. The
  adapter factors are ordinary leaves trained with the fused AdamW. See
  [docs/training.md](docs/training.md).
- Reverse-mode rules for `sin`, `cos`, `mish`, `pad`, `repeat_interleave`, the
  layer-norm primitive and `l2_normalize`; the finite-difference checks now
  cover them, and the `repeat_interleave` adjoint sums in ascending index
  order like the embedding scatter.
- `models_def/qwen2.5-0.5b-instruct/`: a dense Qwen2 `.def`, and support in
  the `.def` bridge for per-projection Q/K/V attention biases.

### Removed

- The runtime policy of timing arithmetic-changing picks. `SONICBOOM_TUNE=on`
  no longer measures affecting candidates; it reads the shipped table (or a
  deterministic fallback) like the default.
