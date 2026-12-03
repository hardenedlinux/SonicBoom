# Roadmap

- **Formats and models:** Q6_K, Q8_0 and Q5_0 are native and three families are
  benchmarked (Gemma 4, Qwen2.5-7B-Instruct-1M, Qwen3.6-35B-A3B); next are
  further families (Llama, Mistral) and the quant formats they ship with
- **Speed:** decode is ahead of llama.cpp on the d64 family and within 0.92× on
  Qwen2.5-7B at 4K; prefill is ahead on Gemma 4 and behind on the d128
  families, most visibly on 8K+ prompts. Next are a batched d128 matmul path
  and the prefill work it enables
- **Speculative decoding:** shipped since v0.0.6 through the C ABI, Guile and
  the OpenAI-compatible server, on by default with a long-match drafter and
  bit-identical output; v0.1.0 prices each verify against the plain step it
  replaces; next is widening the verify envelope on more workloads
- **Compiler:** GPU code generation for fused elementwise and norm chains is
  shipped; next are GPU-independent targeting (compute capability discovered
  at run time, SPIR-V for a second vendor) and whole-model lowering for traced
  graphs
- **Research route:** connect the Guile tracer to the core and compile traced
  graphs through the C ABI
- **Usability:** sampling and constrained decoding shipped in v0.0.4; next are
  the remaining JSON-Schema keywords and chat templates for further families
- **Scale:** expert offload shipped in v0.1.0 — Qwen3.6-35B-A3B runs on an
  8 GB card with its experts streamed from pinned host memory; next are larger
  routed-expert models and more expert-cache policies
- **Beyond LLMs:** diffusion models, with a converter for existing ComfyUI
  workflows
- **Distribution:** Guix packaging, CPU first. A Vulkan backend is planned so
  that a fully free-software stack also gets GPU acceleration. The backend
  scaffold is already in the tree (`-DSONICBOOM_USE_VULKAN=ON`).
