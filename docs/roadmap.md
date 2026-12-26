# Roadmap

## Shipped baseline (after Round 57)

- **Runtime and compiler.** Pure C++23 Layer 1 with its own refcounted
  storage, operator registry and CPU/CUDA kernels behind the stable C ABI and
  `libsonicboom.so`. Boom IR, an MLIR dialect, lowers fused glue kernels to
  PTX; every pass has an on/off switch. GNU Guile 3.0.9+ is the first-class
  language binding, and `SONICBOOM_BUILD_GUILE=OFF` builds a zero-Guile C ABI
  SDK (`libsonicboom.so` plus `include/sonicboom/capi.h`). Release slimming
  keeps full MLIR and CLO support: about 15 MiB Vulkan-only or 94 MiB CUDA.
- **Vulkan 1.2+ compute backend.** Private under `core/src/vulkan/` behind
  Layer 2 and the C ABI: build-time embedded SPIR-V, dynamic `gl_SubgroupSize`
  reduction (no hardcoded warp size), UMA zero-copy storage, and discrete
  `device`/`host`/`stream` expert modes, with no required 8/16-bit storage,
  float16-int8 or cooperative-matrix extensions. Dense LLM inference covers
  Qwen2.5, Gemma 4 and Qwen3.6-35B-A3B MoE with Gated DeltaNet. Native TTS
  covers Ming-3.0-tts-0.5B and Qwen3-TTS-12Hz-1.7B-CustomVoice.
- **LLM inference.** Native K-quant inference for Gemma 4 E4B-it, Qwen2.5-7B,
  Qwen3.6-35B-A3B (routed-expert streaming from pinned host memory) and
  Qwythos-9B. Speculative decoding is on by default with bit-identical output
  to plain decoding; CUDA Graphs, on-device KV cache, exact prefix reuse and
  seeded sampling are in place. On RTX 3050, R57 Vulkan decode reaches
  38.4 tok/s on Qwen2.5-7B Q4_K_M and 48.4 tok/s on Gemma-4-E4B Q5_K_M, with
  256/512-token prefill about 1.6x the R56 Vulkan baseline; Qwen3.6-35B-A3B
  `host` mode holds 6.74 tok/s. Repeated runs are bit-identical by SHA-256.
- **Multimodal through one `.so`.** Seven modalities run through the same C
  ABI, Guile binding and `boom` CLI: image (MOSS-Image-SFT with native
  PNG/JPEG/WebP I/O, runtime multi-LoRA and step-cache tiers), video
  (Wan2.2-I2V-A14B and Wan2.2-T2V-A14B with VRAM-adaptive expert streaming and
  pixel-space Lanczos-3 `--refine-video`), TTS (Ming-3.0-tts-0.5B, Qwen3-TTS
  and CosyVoice3; Ming and Qwen3-TTS have CUDA and Vulkan paths), matting
  (BiRefNet_lite), foley SFX (MMAudio), and multi-head classification over the
  native XLM-R encoder (BAAI/bge-m3, F32 and `Q4_K_M`/`Q5_K_M` GGUFs). Image,
  video, matting, foley, classification and CosyVoice3 remain CUDA-first.
- **Serving.** `boom serve --models-dir DIR` discovers seven model kinds with
  lazy VRAM residency and one device queue; it exposes the OpenAI-compatible
  text, image, speech, video and job endpoints plus matte, foley and classify
  routes, and an embedded zero-dependency Web UI at `/`. `boom --remote URL`
  is a thin HTTP/JSON client needing no local library.
- **Training.** Native LoRA and QLoRA on quantized GGUF bases - 7B-9B models
  fit an 8 GB card with packed-base residency, activation recompute,
  checkpoints and `--resume` - plus `boom train --task classify` with masked
  per-head loss, held-out temperature calibration in `[0.25, 5.0]`, offline
  LoRA merge and template-free classifier quantization. Training remains
  CUDA-first. The full pipeline
  `boom prep` -> `train` -> `export` -> `prune` -> `quant` has no Python
  dependency.

## Post-R57 milestones

- **Vulkan QLoRA training on UMA laptops.** Bring the training step (LoRA
  forward/backward and paged optimizer) to the Vulkan runtime so a
  unified-memory laptop can fine-tune a quantized GGUF base with zero CUDA.
- **Android NDK `arm64-v8a` build.** Port the build and the portable Vulkan
  1.2 shader set (dynamic subgroup size, no 8/16-bit storage requirements) to
  Android NDK `arm64-v8a`, exercising UMA zero-copy on mobile GPUs.
- **Lightweight distilled mobile image generation.** Add a compact image model
  (distilled DiT/VAE plus step cache) that fits mobile and UMA memory budgets
  without the CUDA-first full MOSS-Image footprint.
- **Libre SBOM.** Ship a reproducible free-software runtime and driver stack
  with machine-readable SBOM and verification artifacts, continuing from the
  Vulkan + Mesa build.
- **Model format and signing.** Make the `.sbm` container mainline, add
  post-quantum signing (`ML-DSA-65`) for model artifacts, and continue custom
  quantization research.
- **Compiler IR.** Add compile-time reverse-mode automatic differentiation in
  the S-Expr IR and CLO support.
- **Ecosystem and coverage.** Integrate with the Khala ecosystem, add ComfyUI
  workflow compatibility and bring up additional model families.
