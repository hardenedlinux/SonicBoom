# ACE-Music-V1-Flash as `.def` models

This directory defines all three stages of **ACE-Music-V1-Flash** as
language-neutral model definitions: the looped Qwen3.5-2B LM planner
(`lm.def`), the flow-matching DiT (`dit.def`) and the convolutional iSTFT
decoder (`decoder.def`). No C++ code in SonicBoom refers to this model; the
topology lives entirely in these `.def` text files plus `weights.map`.

- Weights: ACE-Music-V1-Flash bundle (`lm/`, `dit/`, `decoder/`,
  `decoder/config.json`, `dit/config.json`, `lm/config.json`).
- The reference implementation is the AceMusic PyTorch source tree; the
  numeric parity scripts and converters under this directory are offline
  tools only and are never a runtime dependency.

## Files

| file | what it is |
| --- | --- |
| `decoder.def` | the 48 kHz stereo iSTFT EAR_VAE2 decoder document |
| `lm.def` | the looped-transformer music-token planner (8 + 8×R + 8 layers) |
| `lm_prefill.def` | same body/outputs as `lm.def` without the LM head (9 state outputs only; prompt tokens use it) |
| `dit.def` | the flow-matching DiT: prompt/lyric towers + 24-layer backbone + flow head |
| `weights.map` | store tensor name → logical weight name, one per line (85 rows) |
| `convert_decoder.py` | offline `decoder/weights.safetensors` → store conversion |
| `convert_lm.py` | offline `lm/{model,loop/weights}.safetensors` → store conversion |
| `convert_dit.py` | offline `dit/weights.safetensors` → store conversion |
| `parity_decoder.py` | offline real-weight numerical parity test for `decoder.def` |

## Canonical definitions

Each `.def` file is the canonical text emitted by
`boom_model_def_canonicalize` (matching `tools/def_parser.py --canonical`),
so its SHA-256 identifies the model definition. Do not hand-edit them; edit
a draft, pass it through the canonicalizer and replace the file.

```text
decoder.def    bb920cc8ef5566cb1cc71102b520baa13f87613db59b47c73361762bc101a8f5
lm.def         b0f96ca8535faf29406b5f8e156ce0c9ca2772a13582f45ea41694a53b9a7551
lm_prefill.def 4e4e0434a96ea5b061ac565e3ba73f68b5c56ceb6ec581c6fcf8ebb6d0f084b9
dit.def        f0baca44a06f478ce9c6714b80387d98ae1b1d027e4cf76df2d79237d6949c41
```

Validation (offline, no weights needed):

```sh
python3 tools/def_parser.py --canonical models_def/ace-music-v1-flash/decoder.def
python3 tools/def_parser.py --canonical models_def/ace-music-v1-flash/lm.def
python3 tools/def_parser.py --canonical models_def/ace-music-v1-flash/lm_prefill.def
python3 tools/def_parser.py --canonical models_def/ace-music-v1-flash/dit.def
# and expansion through the C ABI: boom_model_def_expand(def, len,
# weights.map, overrides, &doc) must return 0 errors for all of them.
```

## Weight stores

The converters are offline tools; SonicBoom never imports torch. Run them
once with the model venv (paths are the local bundle):

```sh
MODEL=/home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash
PY=/home/alexon/Project/SonicBoom-models/.venv/bin/python

$PY models_def/ace-music-v1-flash/convert_decoder.py \
    $MODEL/decoder/weights.safetensors /tmp/r67/decoder.safetensors
$PY models_def/ace-music-v1-flash/convert_lm.py \
    $MODEL/lm /tmp/r67/lm.safetensors
$PY models_def/ace-music-v1-flash/convert_dit.py \
    $MODEL/dit/weights.safetensors /tmp/r67/dit.safetensors
```

Recorded hashes for this release:

```text
decoder.safetensors  sha256 a253dfd10cbb1d76fe64244d668d2ca8c22a5dd3caa6b937f456f200212809b2   (81 tensors)
lm.safetensors       sha256 d18a2b3d76bb541634cb7dd5f358422fb493854905b252bf4cfd8896fd995dda  (338 tensors)
dit.safetensors      sha256 72f960c30d17d8b19bec2dea13af81dbbd6950a11bb053a3d56028aae1a46809  (1007 tensors)
```

What the converters do (each docstring has the full list):

- **decoder**: permutes folded Conv2d/ConvTranspose2d kernels to SonicBoom's
  OIHW/IOHW order, reshapes 1×1 kernels, and appends the inverse-STFT
  constants (`sb.hann4096`, `sb.istft_cos`, `sb.istft_sin`, `sb.tail_corr`,
  `sb.zero`).
- **lm**: folds zero-centred RMSNorm weights (`w + 1` in f32), keeps norms /
  conv kernels / `A_log` / `dt_bias` in float32, and derives the loop
  injection constants from `lm/loop/weights.safetensors`:
  `loop.projection.weight`, `loop.scale` = softplus(`dt_bias`),
  `loop.decay` = exp(-softplus(`dt_bias`)·exp(`log_a`)), `loop.initial_state`
  = `randn(24576, 2048, generator seed 42) / sqrt(2048)`. Appends
  `sb.lm.*` constants (softplus coefficients, scales, eps).
- **dit**: folds zero-centred RMSNorm weights, keeps biases / conv1d / `A_log`
  / `dt_bias` / `linear_attn.norm` in float32, splits
  `model.proj_in.weight [2048, 8192, 1]` into `model.proj_in.weight.target`
  (`[:, :2048, 0]`) and `.static` (`[:, 2048:, 0]`), transposes
  `model.proj_out.weight [2048, 2048, 1]` to `[2048, 2048]`, packs the
  backbone refiner `refiner_key`/`refiner_value` `[16, 2048]` to float32
  `[heads, 16, dim]` (heads 8/dim 256 on attention layers 19, 23; heads
  16/dim 128 on GDN layers 18, 20, 21, 22), and appends `sb.dit.*` constants
  (attention and refiner scales).

`weights.map` translates the derived store names to the logical names the
definitions use: the six loop rows (`loop.* → sb.lm.*`) and the two proj_in
splits (`model.proj_in.weight.{target,static} → model.proj_in.{target,static}`).
All other logical names are the store names unchanged (an unmapped logical
name is used unchanged; decoder store names were mapped in an earlier round).

## Definition contracts

### `decoder.def`

- Params `(T 128) (L 245760)` — 128 latent channels, 245760 samples per
  channel (5.12 s at 48 kHz).
- Input `latent float32 (T 128)`; output `wav float32 (2 1 L)`.
- Validated by `parity_decoder.py` against the AceMusic PyTorch decoder on
  real weights (`max_abs_err < 1e-3` on both stereo channels).

### `lm.def`

- Params `(W 24576) (R 2)` — KV-cache width and loop depth R ∈ {1, 2, 3}
  (host overrides; default 2).
- 14 inputs / 10 outputs: one token, one position, partial-RoPE `cos`/`sin`
  (32 each for the 64-wide rotated slice), the causal `mask (W)`, and
  per-stage GDN state (`g` float32), conv state (`c`) and KV cache (`kv`)
  for the pre (layers 0..7), core (layers 8..15, per loop pass) and suffix
  (layers 16..23) sections. Outputs: `logits (1 280845)` plus the updated
  states/caches.
- The core section includes the loop injection: `projection.weight`
  (hidden→hidden), `scale`, `decay` and `initial_state` applied via
  softplus/exp decay (see `convert_lm.py`).

### `lm_prefill.def`

- Same params/inputs/transformer body as `lm.def`, dropping the final
  `rms_norm` + `embed_tokens` LM-head `gemm` and the `logits` output:
  14 inputs / 9 outputs (`g_pre_out` … `kv_suf_out`). Prompt tokens whose
  logits are discarded run this graph, skipping the `2.30 GB` FP32 LM head
  (embedding table stays BF16) and the `280,845`-logit copy.

### `dit.def`

- Params `(P 16) (L 16) (A 32) (TOT 66) (PFX 34)` with `TOT = P+L+2+A`
  and `PFX = P+L+2` — prompt length, lyric length, audio frame count, total
  sequence length and prefix width. The host overrides all five
  consistently.
- 17 inputs: `prompt_ids (P)`, `lyric_ids (L)`, causal attention masks
  `pmask (P P)`, `lmask (L L)`, partial-RoPE tables `pcos/psin (P 32)`,
  `lcos/lsin (L 32)`, `bcos/bsin (TOT 32)`, flow state `value (A 128)`,
  `source (A 128)`, `mask_ids (A)`, `marks (A)`, `codes (A)`, the timestep
  wave table `wave (1 256)`, and `rev_ids (TOT)` for the reverse-order GDN
  layers.
- Output `velocity float32 (A 128)`.
- Three 24-layer towers: prompt encoder and lyric encoder (hidden 1024,
  inter 3584, causal full attention at layers 3, 7, 11, 15, 19, 23, GDN
  elsewhere), and the hidden-2048/inter-6144 backbone (undirected attention,
  reverse-order GDN on odd layers 1, 5, 9, 13, 17, 21, refiner read on
  layers 18..23). Flow head: `model.final_norm → proj_out → flow_head`.

## Running the music CLI

The three stages are executed through `boom music`, which loads each
`.def` graph in turn (LM → DiT → decoder) and frees weights between stages.
`--model DIR` is a runtime model directory with the converted stores and
tokenizers at fixed relative paths:

```text
DIR/lm.safetensors        converted LM store (convert_lm.py output)
DIR/dit.safetensors       converted DiT store (convert_dit.py output)
DIR/decoder.safetensors   converted decoder store (convert_decoder.py output)
DIR/lm/tokenizer.json     LM tokenizer (from lm/tokenizer.json)
DIR/dit/tokenizer.json    DiT tokenizer (from dit/tokenizer/tokenizer.json)
```

For the local bundle, assemble it with symlinks:

```sh
mkdir -p /tmp/r67/music_model/lm /tmp/r67/music_model/dit
ln -sf /tmp/r67/{lm,dit,decoder}.safetensors /tmp/r67/music_model/
ln -sf $MODEL/lm/tokenizer.json /tmp/r67/music_model/lm/tokenizer.json
ln -sf $MODEL/dit/tokenizer/tokenizer.json /tmp/r67/music_model/dit/tokenizer.json
```

Then run:

```sh
boom music \
  --model /tmp/r67/music_model \
  --prompt "heavy industrial metal riffs with orchestral strings and an
            uplifting anthemic chorus, 128-138 BPM, studio mastered" \
  --lyrics "..." \
  --duration 72 --passes 2 --steps 16 --cfg 1.0 \
  --solver midpoint --seed 20261229 \
  --device cuda --out /tmp/r67/hardenedlinux.wav
```

`--passes R` selects the loop depth, `--steps N` the DiT ODE steps,
`--cfg S` the classifier-free guidance scale, `--solver midpoint|euler`.
`--synthetic-smoke` runs the same `.def` graphs with deterministic synthetic
weights (no model directory needed) for tests and timing.
