# Roadmap

## Shipped baseline (after Round 49)

- **Runtime and compiler.** Pure C++23 Layer 1 with its own refcounted
  storage, operator registry and CPU/CUDA kernels behind the stable C ABI and
  `libsonicboom.so`. Boom IR, an MLIR dialect, lowers fused glue kernels to
  PTX; every pass has an on/off switch. GNU Guile 3.0.9+ is the first-class
  language binding.
- **LLM inference.** Native K-quant inference for Gemma 4 E4B-it, Qwen2.5-7B,
  Qwen3.6-35B-A3B (routed-expert streaming from pinned host memory) and
  Qwythos-9B. Speculative decoding is on by default with bit-identical output
  to plain decoding; CUDA Graphs, on-device KV cache, exact prefix reuse and
  seeded sampling are in place. On the RTX 3050 8 GB reference card, decode is
  at or ahead of llama.cpp in speculative code editing and within 0.92× on
  Qwen2.5-7B at 4K plain decode.
- **Multimodal through one `.so`.** Seven modalities run through the same C
  ABI, Guile binding and `boom` CLI: image (MOSS-Image-SFT with native
  PNG/JPEG/WebP I/O, runtime multi-LoRA and step-cache tiers), video
  (Wan2.2-I2V-A14B and Wan2.2-T2V-A14B with VRAM-adaptive expert streaming and
  pixel-space Lanczos-3 `--refine-video`), TTS (Ming-3.0-tts-0.5B, Qwen3-TTS
  and CosyVoice3), matting (BiRefNet_lite), foley SFX (MMAudio), and multi-head
  classification over the native XLM-R encoder (BAAI/bge-m3, F32 and
  `Q4_K_M`/`Q5_K_M` GGUFs).
- **Serving.** `boom serve --models-dir DIR` discovers seven model kinds with
  lazy VRAM residency and one device queue; it exposes the OpenAI-compatible
  text, image, speech, video and job endpoints plus matte, foley and classify
  routes, and an embedded zero-dependency Web UI at `/`. `boom --remote URL`
  is a thin HTTP/JSON client needing no local library.
- **Training.** Native LoRA and QLoRA on quantized GGUF bases — 7B–9B models
  fit an 8 GB card with packed-base residency, activation recompute,
  checkpoints and `--resume` — plus `boom train --task classify` with masked
  per-head loss, held-out temperature calibration in `[0.25, 5.0]`, offline
  LoRA merge and template-free classifier quantization. The full pipeline
  `boom prep` → `train` → `export` → `prune` → `quant` has no Python
  dependency.

## Next milestones

- **Model format and signing.** Make the `.sbm` container mainline, add
  post-quantum signing (`ML-DSA-65`) for model artifacts, and continue custom
  quantization research.
- **Compiler IR.** Add compile-time reverse-mode automatic differentiation in
  the S-Expr IR and CLO support.
- **Ecosystem and coverage.** Integrate with the Khala ecosystem, add ComfyUI
  workflow compatibility and bring up additional model families.
