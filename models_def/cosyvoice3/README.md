# CosyVoice3 as `.def` models

This directory holds the first real user of the language-neutral model
definition format: the Flow (conditional flow-matching DiT), HiFT and LM
stages of **Fun-CosyVoice3-0.5B**, written as `flow.def`, `hift.def` and
`lm.def`. No C++ code in SonicBoom refers to these models; the topology
lives entirely in the `.def` text files.

- Upstream code: `FunAudioLLM/CosyVoice`, commit
  `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`
  (`cosyvoice/flow/DiT/`, `cosyvoice/flow/flow.py`,
  `cosyvoice/flow/flow_matching.py`, `cosyvoice/transformer/upsample_encoder.py`).
- Weights: Hugging Face `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`, revision
  `29e01c4e8d000f4bcd70751be16fa94bf3d85a18`. License: Apache-2.0 (the
  checkpoint and the upstream code).
- Reference outputs used to validate this definition were produced by the
  official code on CPU, running the 10-step Euler solver with the cosine
  schedule (`t_scheduler: cosine`, `inference_cfg_rate: 0.7`).

## Files

| file | what it is |
| --- | --- |
| `flow.def` | the canonical `.def` text, produced by `boom_model_def_canonicalize` |
| `hift.def` | the canonical HiFT vocoder `.def` text |
| `lm.def` | the canonical Qwen2 backbone + speech head `.def` text |
| `weights.map` | state-dict name → logical weight name, one per line (for `flow.def`) |
| `convert_flow_pt.py` | offline `flow.pt` → safetensors weight-store conversion |
| `convert_hift_pt.py` | offline `hift.pt` → safetensors weight-store conversion |
| `convert_llm_pt.py` | offline `llm.pt` → safetensors weight-store conversion |
| `tokenizer-specials.txt` | extra special tokens the CosyVoice tokenizer appends (one per line) |
| `voice/` | builtin voice `builtin-zh-01`: prompt text/speech tokens, prompt mel, speaker embedding, metadata |

`flow.def` is byte-for-byte what `boom_model_def_canonicalize` emits for this
model (validated by full expansion, including all 22 blocks), so its SHA-256
identifies the model. Do not hand-edit it; edit a comment-free draft, pass it
through the canonicalizer, and replace the file. `weights.map` maps each of
the 330 checkpoint tensors; the six `sb.*` constants the definition also needs
are synthetic and are not mapped (an unmapped logical name is used unchanged).

## Weight store

The official checkpoint stores the Flow module as a PyTorch `state_dict`.
SonicBoom reads weight bytes from a safetensors store keyed by the same names:

```sh
/home/alexon/Project/venv-cosyvoice/bin/python \
    models_def/cosyvoice3/convert_flow_pt.py \
    ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/flow.pt \
    flow.safetensors
```

Recorded hashes for this release:

```text
input   flow.pt         sha256 a6fab32a7825e5b0bc855ddd948f8db9370b0a786fbc249caa4595e95b608e4b  (330 tensors)
output  flow.safetensors sha256 c58cc5b03df5b3f9f7c16f732c02129c27e9619851ca0b0598d1e8ffd7836765  (336 tensors)
```

The tool copies every tensor unchanged (all are float32) and appends
`sb.time.emb` (the `SinusPositionEmbedding` table), `sb.t1000` (its scale),
`sb.attn.scale` (1/√64), `sb.one`, `sb.neg_one` and `sb.neg_slope` (−0.01,
the pre-lookahead leaky-ReLU slope, negated). The table is computed with the
same float32 expression as the module, so it matches the reference bit for
bit. SonicBoom itself never imports torch; the conversion is a one-time,
offline preparation step.

## What the definition computes

`flow.def` is **one estimator step**, not the whole solver. The caller owns the
10-step Euler loop and the classifier-free-guidance combination; the
definition computes `dphi/dt` for a batch of two rows.

Row 0 is the conditional pass and row 1 the unconditional one, folded into
the batch dimension `B = 2` (the official solver does exactly this by
duplicating `x` and zeroing `mu`/`spks`/`cond` in the second row). The
guidance combination and the time update happen on the host:
`dphi = 1.7*dphi[0] - 0.7*dphi[1]`, `x += dt*dphi`.

Inside the graph:

1. Token embedding `[B, NT, 80]`.
2. Pre-lookahead: transpose to `[B, 80, NT]`, right-pad 3, `conv1d` k=4
   (80→1024), leaky ReLU (slope 0.01), left-pad 2, `conv1d` k=3 (1024→80),
   transpose, residual add. The result is `mu`, repeated ×2 along time.
3. Prompt conditioning `cond`: the prompt mel in the first `P` frames, zeros
   after; padded to the bucket length `T`.
4. Speaker: L2-normalize the 192-d embedding, affine to 80, tile over `T`.
5. Concatenate `[x, cond, mu, spks]` → 320, project to 1024.
6. Causal convolution position embedding: two grouped `conv1d` k=31
   (1024 channels, 16 groups), 30-frame left pad each, Mish, plus residual.
7. Time embedding: `1000*t` × the sinus table, `sin`/`cos` concatenated (256),
   linear 256→1024, SiLU, linear 1024→1024.
8. 22 identical DiT blocks (`repeat`): AdaLN-Zero modulation (LayerNorm eps
   1e-6, shift/scale/gate), full attention with partial RoPE (64 of 1024 dims,
   GPT-J adjacent-pair layout, the checkpoint's own `inv_freq`), scale 1/8,
   gated residual, then a modulated 1024→2048→1024 GELU(tanh) MLP with its
   gate.
9. Final AdaLN (scale/shift), linear 1024→80, transpose to `[B, 80, T]`.

## Parameters, buckets, and the I/O contract

Default parameters: `B=2`, `T=384`, `NT=176`, `P=174`, `TP=32`, `TCP=210`.
`T` is the bucket length in frames, a multiple of 64 (`384 = 6×64`); `NT` is
the number of tokens after concatenating prompt and generated speech tokens,
`P` the prompt-mel frame count, `TP = T - 2*NT` the padding after the
doubled `mu`, and `TCP = T - P` the padding after the prompt mel. A host that
selects a different bucket passes `((T ...) (TP ...) (TCP ...))` as the
parameter override to `boom_model_def_expand`.

| input | dtype | shape | meaning |
| --- | --- | --- | --- |
| `tokens` | int32 | `[B, NT]` | prompt + generated speech tokens |
| `x` | float32 | `[B, T, 80]` | noised mel; both rows carry the same noise |
| `t` | float32 | `[B]` | this step's solver time in [0, 1] |
| `prompt_feat` | float32 | `[B, P, 80]` | prompt mel, same in both rows |
| `spk` | float32 | `[B, 192]` | speaker embedding (pre-normalization) |
| `cfg` | float32 | `[B, 1, 1]` | 1.0 for row 0, 0.0 for row 1: zeroes `mu`, `cond`, `spks` |
| `mask` | float32 | `[T]` | additive key mask: 0 on the first `2*NT` frames, −1e9 on bucket padding |
| `pos` | float32 | `[T]` | `arange(T)`, the RoPE positions |

The single output is `velocity`, float32 `[B, 80, T]`.

The mask is key-level and shared by both rows, which is what the official
non-streaming path does (it converts the all-valid mask to an all-True
attention mask; nothing is causal). Masked keys contribute exactly zero to
softmax, the position embedding is causal (left pad only), and every
remaining operator is row-wise or an ascending-k GEMM/BMM, so any frame at a
valid position is independent of the bucket tail. Two buckets that share the
same `NT`/`P` therefore produce bit-identical output on the valid region,
`x[:, :, P : T_true]`; only the padded tail differs.

The caller turns the final `x` into the mel with
`mel = x[:, :, P : T_true]` (`T_true = 2*NT`), matching the official
`feat[:, :, mel_len1:]`.

## Solver the caller runs

```text
t_span = linspace(0, 1, 11); t_span = 1 - cos(t_span * pi/2)   # f32
for step in 1..10:
    velocity = estimator(x rows [x, x], t rows [t, t], ...)
    dphi = 1.7*velocity[0] - 0.7*velocity[1]
    x += dt*dphi; t += dt
    dt = t_span[step+1] - t          # except after the last step
```

This is `solve_euler` in `cosyvoice/flow/flow_matching.py` with
`n_timesteps = 10`, `inference_cfg_rate = 0.7` and the cosine scheduler,
reproducing its float32 operation order.

## The LM stage

`lm.def` is one forward of the Qwen2 causal backbone (24 layers, 896 hidden,
14 heads, 2 KV heads, head dim 64, RoPE theta 1e6) with the speech-token
decoder head, written as a single bucket-parameterised graph. It is
byte-for-byte what `boom_model_def_canonicalize` emits; its SHA-256 is
`77c5c0e286d3c4de79c8ce01bf100ca66507a9d3297dfa8dda04e1bdced96b79`.

The weights are the `llm.pt` state dict copied unchanged (state-dict names are
the `.def` weight names, so no `weights.map` is needed), plus two scalar
constants used by the definition (`sb.neg_one` for the RoPE `rotate_half`
sign, `sb.attn.scale` = 1/8). The `llm.pt` checkpoint shares storage between
`embed_tokens.weight` and `lm_head.weight`; the converter clones every tensor
so the store holds both independently. The `lm_head` is kept though the
speech decoder uses only `llm_decoder.weight`.

```sh
/home/alexon/Project/venv-cosyvoice/bin/python \
    models_def/cosyvoice3/convert_llm_pt.py \
    ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/llm.pt \
    llm.safetensors
```

Recorded hashes for this release:

```text
input   llm.pt          sha256 69f43bd545131c30e98947fb360ea8b4dc9916d8e83dded7757c7ea4f5a24970  (293 tensors)
output  llm.safetensors sha256 27718be55e61c83e4796dd386d144c046df6269a94f4afa2d0fca8959bc97cc1  (295 tensors)
```

Inputs and output:

| input | dtype | shape | meaning |
| --- | --- | --- | --- |
| `hidden` | float32 | `[T, 896]` | input embeddings (sos + prompt-text embeddings + text embeddings + task id + prompt speech-token embeddings + generated speech embeddings), rows `0..L-1` valid |
| `mask` | float32 | `[T, T]` | additive causal mask (0 on `j <= i && j < L`, −1e9 otherwise) |
| `pos_cos`, `pos_sin` | float32 | `[T, 64]` | RoPE cos/sin, halves duplicated (`cat(freqs, freqs)`) |
| `select` | float32 | `[1, T]` | one-hot at row `L-1`: selects the last valid row |

The single output is `logits` float32 `[1, 6761]`, the speech decoder head at
the last valid position. `T` is a bucket parameter (default 64); the caller
selects a bucket with `((T N))` and grows the valid row count `L` one step at
a time. Because attention is causal and every other op is row-wise or an
ascending GEMM, any CPU/GPU row prefix is independent of the bucket tail.
The official LM loop (RAS sampling over `llm_decoder` logits, stop tokens
6561..6760, min/max length 2×/20× the text length) runs on the host around
this graph. Validated against the PyTorch CPU reference fixtures: the greedy
token stream matches all 89 tokens plus the stop token 6562 under the default
TF32 forward profile, and the first decoder row matches to 5e-6 relative L2
(strict) / 1e-3 (TF32) with matching argmax.

## Builtin voice and embedded TTS data

`voice/` holds the prompt side of the builtin voice `builtin-zh-01`, produced
once by the official frontend from `asset/zero_shot_prompt.wav` of the
CosyVoice repository (sha256
`c7b31d6dbe7cc6a716dded00550db5b50940bf209e424e4ad207b12e657c8ff6`), prompt
text `You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。`
(22 tokens), 87 prompt speech tokens, 174 prompt mel frames and a 192-d
speaker embedding. It is the same entry the reference fixtures call
`builtin-zh-01`.

| file | shape | sha256 |
| --- | --- | --- |
| `voice/prompt_text.i32` | (22,) | `50ceb58558280850236693fd18f432863d5f79b01b558bf3360392b144a18af1` |
| `voice/prompt_speech_tokens.i32` | (87,) | `2a404d932260f43f89cb1cef39093ec723b765b04a48030e34e8236dafcdf7a4` |
| `voice/prompt_speech_feat.f32` | (174, 80) | `2b942fba28fd46edc7e454f03e7ebca3d2a4be4e29b0be0f9fdadac16c114cac` |
| `voice/spk_embedding.f32` | (192,) | `661dec10603100646bc68c986b964da16801d17e2eb281defe4a789ea256abe9` |
| `voice/builtin-voice.json` | — | shapes and provenance metadata |

The C ABI's `boom_tts_*` surface runs the whole pipeline (LM, Flow solver,
HiFT) from a model directory. The three `.def` files, `weights.map`,
`tokenizer-specials.txt` and the `voice/` tensors are embedded into
`libsonicboom.so` by `cmake/EmbedTtsData.cmake` at build time; the caller
passes only the model directory (identified by its `configuration.json`
declaring `"task": "text-to-speech"`). The LM input follows the official
CosyVoice3 zero-shot voice mode: `sos`, prompt-text embeddings, target-text
embeddings, `task_id`, then the prompt speech-token embeddings; the Flow
prompt uses the same 87 prompt speech tokens and 174 prompt mel frames.
