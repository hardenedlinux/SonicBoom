# Qwen3.5-9B as an LLM `.def` model

A decoder written as data: `model.def` describes Qwen3.5-9B
(`general.architecture = qwen35`, e.g. Qwythos-9B) in the `llm-model` form of
`docs/model-definitions.md`, with its GGUF tensor mapping in `weights.map`. No
C++ code refers to this model; the architecture's per-layer structure lives in
these two text files.

The definition replaces the model **emitter**, not the runtime. The loader
expands it into the same recipe the C++ architecture code builds, and the
existing emitter writes the same Boom IR program, so KV cache, prefix reuse,
chunked/layer-major prefill, speculative verify and CUDA-graph capture are
unchanged.

## Files

| file | what it is |
| --- | --- |
| `model.def` | the decoder document: config, layer schedule, block forms, head |
| `weights.map` | GGUF tensor name → definition weight name (`{i}` = block index) |

## Enable it

A `qwen35` file selects this definition automatically — no environment variable
is needed. `SONICBOOM_MODEL_DEF=<file-or-dir>` overrides the selection, and
`SONICBOOM_MODEL_DEF=auto` re-runs the same automatic lookup.

## What the definition says

- 32 trunk blocks (the GGUF `qwen35.block_count`; a file with a
  multi-token-prediction tail has that many subtracted by the loader).
- Every fourth block is full attention; the rest are gated DeltaNet. The file
  may state this as an explicit `recurrent_layers` array or as
  `full_attention_interval`; the definition uses the interval, which derives
  the same schedule, and an explicit array takes precedence when present.
- Full-attention blocks: 16 Q heads / 4 KV heads × 256, partial RoPE over the
  leading 64 values (YaRN-scaled when the file asks for it, with the per-pair
  magnitude applied inside the rope kernels), per-head Q/K RMSNorm, and a gated
  output (the Q projection is twice as wide). The attention temperature is
  `1/sqrt(256)` computed in float32.
- Gated DeltaNet blocks: 16 key heads, 32 value heads, state size 128, conv
  kernel 4; the five projections, the convolution kernel, the dt bias, A and
  the per-key-head norm.
- Every block: a dense SwiGLU feed-forward of width 12288.
- Untied output head.
