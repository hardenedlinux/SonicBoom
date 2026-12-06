# Qwen3.6-35B-A3B as an LLM `.def` model

A decoder written as data: `model.def` describes Qwen3.6-35B-A3B
(`general.architecture = qwen35moe`) in the `llm-model` form of
`docs/model-definitions.md`, with its GGUF tensor mapping in `weights.map`. No
C++ code refers to this model; the architecture's per-layer structure lives in
these two text files.

The definition replaces the model **emitter**, not the runtime. `load_gemma4`
expands it into the same recipe the C++ architecture code builds, and the
existing emitter writes the same Boom IR program, so KV cache, prefix reuse,
chunked/layer-major prefill, speculative verify, CUDA-graph capture and the
expert pool are unchanged.

## Files

| file | what it is |
| --- | --- |
| `model.def` | the decoder document: config, layer schedule, block forms, head |
| `weights.map` | GGUF tensor name → definition weight name (`{i}` = block index) |

## Enable it

The C++ path is the default. To load this definition instead:

```sh
export SONICBOOM_MODEL_DEF=models_def/qwen3.6-35b-a3b   # or the model.def path
```

`auto` looks for `models_def/<normalized general.name>/model.def` from the
working directory upward.

## What the definition says

- 40 trunk blocks. The upstream GGUF may carry 41 (`block_count`) with the last
  block being the multi-token-prediction head (`nextn_predict_layers = 1`);
  only the trunk is executed, and `block-count` here is the trunk's 40.
- Every fourth block is full attention; the rest are gated DeltaNet. The file
  may state this as an explicit `recurrent_layers` array or as
  `full_attention_interval`; the definition uses the interval, which derives
  the same schedule, and an explicit array would take precedence when present.
- Full-attention blocks: 16 Q heads / 2 KV heads × 256, partial RoPE over 64
  values, per-head Q/K RMSNorm, and a gated output (the Q projection is twice
  as wide). The attention temperature is `1/sqrt(256)` computed in float32.
- Gated DeltaNet blocks: 16 key heads, 32 value heads, state size 128, conv
  kernel 4; the five projections, the convolution kernel, the dt bias, A and
  the per-key-head norm.
- Every block: 256 routed experts (top 8, width 512) plus one shared expert
  (width 512) with a dense gate.
- Untied output head.

The tokenizer and chat template are GGUF metadata, not graph weights; they stay
there and are not part of the definition.

## Weights

The definition is loadable against the Qwen3.6-35B-A3B GGUF builds the test
suite uses (for example `Qwen3.6-35B-A3B-Q4_K_M.gguf` and the MTP-carrying
Q5_K build); `weights.map` names the tensors those files carry. The checkpoint
is distributed by its upstream model publisher under that model's license; see
its model card. `models/` is a local store outside this repository.
