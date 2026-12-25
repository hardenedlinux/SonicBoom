# Training and fine-tuning

SonicBoom trains on the same runtime that serves the models: the native trainer
compiles a training step once and replays it, with no Python autograd engine,
no Python optimizer and no Python tokenizer in the loop. There are two
first-class training paths:

- **`boom train`** fine-tunes a language model with LoRA or QLoRA over
  quantized GGUF weights, including 7B–9B decoders on an 8 GB card;
- **`boom train --task classify`** LoRA fine-tunes a multi-head classifier on
  the native XLM-R encoder and merges the adapter offline.

The traced training API in the Guile binding (forward, `backward!`, optimizer
update as one graph) is the lower-level interface the native trainer uses.

## Reproducibility boundary

The contract is split by purpose:

- **Inference is same-device bit-identical.** A repeated inference run on the
  same device, model and inputs produces identical outputs (see
  [Reproducibility](reproducibility.md)).
- **Training prioritizes speed, low VRAM and stable convergence.** A run takes
  a fixed seed for data order and initialization, but training is not required
  to be cross-run bit-exact: tensor-core GEMMs, TF32, activation recompute and
  different device or library paths may reassociate arithmetic. Checkpoints and
  resume restore the adapter, optimizer moments, step, epoch and data
  position; they continue the same schedule rather than promising a bytewise
  copy of an uninterrupted run.

## The `boom train` command line

The `boom` command builds the Python-free end-to-end path — `prep`, `train`,
`export`, `prune`, `quant` — on the native trainer and adds the data, schedule
and checkpoint machinery a fine-tune needs. The option tables are in
[The `boom` command line](cli.md); the semantics are:

- `boom prep` tokenizes ChatML JSONL into length-bucketed shards. System and
  user turns and padding are masked with -100, so the loss is computed over
  the assistant reply and its end-of-sequence token alone. A row longer than
  the largest bucket is dropped whole, never truncated.
- `boom train` LoRA-fine-tunes a Qwen2/Llama-layout model with the step graph
  compiled once and replayed. Per-block activation checkpointing is planned
  from free device memory by default (`--checkpoint auto`); `--checkpoint all`
  checkpoints every block and `--checkpoint none` keeps them all. The plan
  keeps the 0.5B safetensors case (576-token sequences, rank 16) inside an
  8 GB card.
- Training GEMMs use TF32 (`--precision tf32`, the default) with a
  deterministic reduction order, or `--precision strict` for full float32. The
  strict profile keeps the traced node set (its matmul accumulates the
  contraction in double) and is the reference arithmetic the merged-export
  logits check runs in; the fast profile folds transposed operands into the
  GEMMs and is accepted on determinism plus the validation loss.
  The learning rate follows a linear warmup and a cosine decay to `--min-lr`
  across the planned steps; `--grad-accum` micro-batches make one macro-step.
  AdamW, global-norm gradient clipping, a data-order seed and periodic
  checkpoints (`--save-every-epoch`, `--save-every-steps`) are part of the
  command.
- A run stopped and resumed with `--resume` restores the adapter, optimizer
  moments, step counter, epoch and data-order position from the checkpoint and
  continues the planned schedule.
- `--export-adapter DIR` writes a PEFT adapter (`adapter_model.safetensors` and
  `adapter_config.json`) from the same command.
- `boom export --merged DIR` merges the adapter into the base weights and
  stores them in the base model's dtype (BF16 for a BF16 base, with IEEE
  round-to-nearest-even; `--dtype f32|bf16` overrides), as a single
  `model.safetensors`. An older `merged.safetensors` in the directory becomes a
  relative symlink to it, so the weights are stored once. The base model's
  Hugging Face tokenizer files are copied next to it.
- `boom prune` shrinks the vocabulary to the corpus losslessly; `boom quant`
  writes the GGUF. Both are deterministic and need no Python.

## QLoRA on quantized GGUF

`--qlora` (or passing a `.gguf` file as `--model`, which enables it
automatically) keeps the quantized GGUF base packed in its storage format and
trains F32 LoRA factors, gradients and AdamW state over it. The command takes
the same `boom prep` shards as the safetensors path. QLoRA defaults to
`r=8,alpha=16` when `--lora` is omitted, and its activation plan always
recomputes blocks during the backward pass — `--checkpoint none` is rejected.

The frozen packed base never receives a dequantized full copy; the trainable
state is the low-rank adapter and its optimizer state. Per-block checkpointing
keeps the step inside the 8 GB card for 7B–9B models:

| model | quant | adapter params | step time | peak VRAM | resume | adapter size |
|---|---|---:|---:|---:|---|---:|
| `Qwen2.5-7B-Instruct-1M` | Q4_K_M | 20.19M | ~6.4–6.6 s | 4774.6 MiB | verified | 78 MB |
| `Gemma-4-E4B-it` | Q5_K_M | 17.44M | ~10.9–11.2 s | 3640.6 MiB | verified | 67 MB |

Both runs finished without OOM on the 8 GB RTX 3050; the 8-step validation
losses were 11.123459 (Qwen2.5-7B) and 6.078619 (Gemma-4-E4B). A CPU one-step
smoke (395.7 s, loss 11.440175) used 0 MiB of device memory. `--resume` picks
up from a QLoRA checkpoint, and `--export-adapter DIR` writes the trained
adapter.

## Multi-head classification over XLM-R

`boom train --task classify` LoRA fine-tunes the encoder's q/k/v/o projections
plus one or more linear classification heads on a frozen native XLM-R encoder
(for example `BAAI/bge-m3`). Heads, labels and temperatures are declared in
`labels.scm`:

```scheme
(labels
  (name my-classifier)
  (schema 1)
  (build "2027.01")
  (max-tokens 512)
  (heads
    (head_a (lbl1 lbl2 lbl3) (temperature 1.0))
    (head_b (yes no)         (temperature 1.0))))
```

Training and calibration data are JSONL records; extra fields are ignored, and
`context` is optional:

```json
{"id":"r1","text":"...","context":"...","labels":{"head_a":"lbl1","head_b":"yes"}}
```

A head's label may be `null`, missing or an empty label, which masks that head
for the record. Loss is computed per head over the labelled records only, so a
head with no labels in a batch gets zero gradient and no AdamW update. The
classifier options are in [The `boom` command line](cli.md).

On CUDA, frozen base linear and batched attention projections run as BF16/FP16
Tensor Core GEMMs with F32 accumulation and F32 reductions, LoRA factors and
heads; the storage dtype is selected from the device's compute capability.
Per-layer activation caching is capped at 1536 MiB with a recompute fallback.
Measured on real bge-m3 weights with synthetic multi-head data (rank 8, alpha
16, `max_tokens=512`):

- batch 4: 20.601 steps/s, 82.405 samples/s, peak 2056.6 MiB;
- batch 8: 11.959 steps/s, 95.675 samples/s, peak 2353.4 MiB;
- F32 encoder inference peaks at 2162 MiB, F16/BF16 at 1081 MiB; BF16
  embeddings have cosine 0.999984/0.999981 against the reference, F32/F16
  cosine 1.0.

After training, each head's temperature is fitted on the held-out calibration
split (`--calib-data`, default `--train-data`) by minimizing NLL in log-space
and clamped to `[0.25, 5.0]`; the fitted values are written into the output
`labels.scm`. The LoRA adapter is then merged into the base weights offline and
`--out DIR` receives a self-contained classifier directory (`model.safetensors`,
`config.json`, `labels.scm` and tokenizer files) accepted by `boom classify`.

The merged directory can be exported without a template as a quantized GGUF
classifier with `boom quant --in DIR --type q4_k_m|q5_k_m --out DIR`:

- encoder linear weights become Q4_K/Q6_K or Q5_K; classifier heads,
  LayerNorm, pooler, position/token-type embeddings and biases stay F32;
- the word embedding table is quantized unless `--no-quant-embed` is given;
- measured on bge-m3: `q4_k_m` 432.68 MiB, `q5_k_m` 490.69 MiB,
  `q4_k_m --no-quant-embed` 1208.98 MiB; the merged F32 directory is
  2161.87 MiB;
- same-device CPU/CUDA inference is byte-identical run to run; on CUDA the Q4
  classifier agrees with F32 top-1 on 40/40 sentiment and 36/40 topic items
  (embedding cosine mean 0.990530), and Q5 on 38/40 and 33/40 (cosine mean
  0.984891).

## How a training step is built

The tracer records every operation performed on symbolic tensors. Inside a
traced function:

1. the model's forward pass is written with the ordinary tensor ops;
2. `backward!` walks the recording backwards from the loss and appends each
   op's adjoint to the same graph;
3. the optimizer update (`adamw-step!`) is appended as further nodes;
4. `trace-function` lowers the whole recording to one compiled segment.

The result is a function that, given the parameter leaves, the optimizer state
and the batch, runs forward, backward and the update in one replay. The
gradient of each parameter lands in the `.grad` slot of its leaf.

```scheme
(use-modules (sonicboom trace tensor) (sonicboom trace symbolic)
             (sonicboom trace tracer) (sonicboom trace fused)
             (sonicboom trace backward) (sonicboom trace device))

(define (train-step params ms vs t x-ids y-ids)
  (let ((loss (fused-cross-entropy (model params x-ids) y-ids)))
    (backward! loss)
    (for-each (lambda (p m1 m2)
                (adamw-step! p (leaf-grad p) m1 m2 t
                             #:lr 1e-3 #:weight-decay 0.01))
              params ms vs)
    loss))

(define step (trace-function train-step #:executor (device-executor)))
(step params moments variances counter ids targets)
```

A leaf is `(make-leaf value)`. Parameters, their moments and the step counter
are leaves because they change between steps and their new values are written
back after each replay. Data (token ids) is an ordinary input, not a leaf.

## Freezing the base weights

A tensor that is not a leaf is frozen: it has no `.grad` and no optimizer
state, and `backward!` skips its adjoint. Passing the base weights as plain
ctensors is what makes LoRA cheap — the graph computes only the adapter
gradients, and the device executor allocates no buffer for a frozen weight's
gradient.

`lora-linear` expresses the adapter form directly:

```scheme
(lora-linear x w a b (/ alpha rank)) ; x·W^T + scale·((x·A)·B)
```

`w` is the frozen base weight in nn.Linear's stored layout `[out, in]`; `a`
`[in, rank]` and `b` `[rank, out]` are adapter leaves. Initialise `b` to zero
so the adapted model starts as the base model exactly.

### One weight store per model

`boom train` opens the frozen base once — a `(sonicboom compile)` weight store
over the safetensors file or the packed GGUF base — and every device graph of
the model binds its frozen operands by name from that store
(`device-executor` `#:weights` and `#:weight-name`, backed by
`boom_executable_bind_input_weight`). The training step, the validation
forward and the export's logits check all read the same resident buffers; a
graph allocates no per-graph copy of the base weights and the cache-eviction
call is never needed between them, so validation runs beside the training
graphs.

The store keeps the frozen base in its **storage dtype** (BF16 or the GGUF
quantized blocks) and converts a tensor once, on first binding, into the
float32 compute form the training graph reads. The 0.5B decoder's base is
988 MiB on disk; the f32 compute form is the only copy that reaches the
device. No transposed copy is materialized either: the tied embedding head
reads `embed_tokens.weight` transposed through the GEMM's transposed-operand
form (`fold_gemm_transposes`), which changes shared-memory indexing, not the
FMA order, so the 544 MiB f32 transposed embedding of the early path no longer
exists.

In QLoRA the packed GGUF blocks stay packed in device memory and are consumed
by the quantized matmul kernels directly; only the F32 adapter factors and
their gradients and moments are trainable state. The XLM-R classifier keeps
the frozen encoder in the low-precision storage the CUDA GEMM selects
(BF16/FP16 with F32 accumulation) while LoRA and head parameters remain F32.

## Training graph fusions

Two compile-time rewrites remove the adapter's glue nodes, and the optimizer
runs over packed parameter groups:

- **LoRA epilogue.** The adapter branch `s · (x A) B` is added into the base
  projection by `fold_gemm_epilogue`: the GEMM's epilogue takes the branch's
  output as a beta-biased accumulator, so `y = x W + s·(x A) B` is written
  once instead of a GEMM plus an elementwise add.
- **Scaled VJP.** In the backward pass the adapter's gradient reaches the
  matmul-backward node as `dY = s · ∂L/∂y`. `fold_scaled_vjp` drops that
  elementwise multiply and carries its scalar as the matmul-backward's
  `alpha` attribute, which both the `dA = dY·Bᵀ` and `dB = Aᵀ·dY` products
  apply inside their kernels. The rewrite fires only when every live use of
  the multiply is the matmul-backward's `dY` input, so a value that anything
  else reads keeps its explicit node.
- **Packed AdamW.** The parameters, accumulators and both moment groups are
  each laid out in one contiguous device region
  (`state-store-pack!` on the training state store); the graph's parameter
  leaves become views into it. `adamw_packed` then runs three kernels per
  step — a `det_lane_reduce` gradient-norm reduction, the clip-scale, and one
  elementwise update over the packed region — instead of three launches per
  parameter. The arithmetic is the per-leaf AdamW's: fp32 moment updates with
  double bias-correction and decay factors, clip only above `max-norm`, and
  the elementwise kernel zeroes each gradient in the same pass that reads it.

Both rewrites apply in the training phase only; the inference phase keeps the
explicit nodes.

## One activation arena per model

All non-persistent device buffers — activations and workspace — of every graph
of one model are addressed inside a single `boom_activation_arena`
(`make-activation-arena`, `#:arena` on `device-executor`). The arena is sized
to the largest graph's need, not the sum: the training step, a checkpointed
recompute block and the validation forward run one at a time, so their scratch
may alias. Persistent state — the adapter parameters, their moments, the
evaluator's accumulators — stays outside the arena in the graphs' own resident
slots. Placement never changes arithmetic; the graphs emit exactly the nodes
and reduction orders they always did.

## Optimizer

`adamw-step!` is a graph op: fp32 master weights and moments, decoupled weight
decay, bias correction from the step counter, fixed accumulation order. It
rewrites the leaves it is given and returns the new values. The step counter
is a rank-0 integer leaf; `adamw-step!` does not advance it, so the driver
increments it after each replayed step (the first update runs with the counter
at 1).

`fused-clip-grad-norm` / `clip-grad-norm!` clip a gradient list by its global
L2 norm, and `sgd-update` / `adam-update` are pure-function alternatives to
the leaf-rewriting AdamW op.

## Activation checkpointing

A step that no longer fits the card can trade compute for memory: keep only
each block's input in the forward pass, and during the backward pass recompute
the block from that input before differentiating it. `backward!` and
`backward-seeded!` take a `#:stops` list of boundary tensors. A walk stops at
each boundary, returns the boundary's accumulated gradient, and leaves the
leaves it did not reach alone (without `#:stops`, unreached leaves are set to
zeros as before).

`boom train --checkpoint auto` (the default) chooses how many blocks to keep
from the device's free memory at step time. The budget is 95% of the free
VRAM, or `SONICBOOM_TRAIN_MEM_MB` when set. Per-block activation bytes are
estimated as `4 × (10·t·d + 2·t·ff + 2·q·t²)` (t sequence length, d hidden,
ff feed-forward, q query heads); persistent adapter state, the block-boundary
saved inputs and the frozen weights are subtracted, and the plan keeps the
largest number of whole blocks that fits, always the *last* blocks — their
kept intervals are the shortest, so the least memory is held across the
monolithic tail. The run logs the decision, for example:

```text
checkpoint plan: auto: keep K/N blocks (budget <MiB>, weights <MiB>,
block <MiB>, free <MiB>)
training step: planned keep/recompute (576 tokens, rank 16)
```

When nothing fits the checkpointed form is used (plan `all`); when everything
fits, the monolithic backward (plan `none`); in between, the kept blocks keep
their forward activations and the recomputed blocks run their forward again
during the backward. `--checkpoint all|none` overrides the plan. The
recomputed activation runs the same kernels on the same inputs — the
determinism harness asserts it bytewise on the device (`--recompute-check`).
QLoRA always takes the full-recompute form.

Write the checkpointed step as one traced function:

```scheme
(define (checkpointed-step params ...)
  (let* ((h0 (embed params ids))
         (h1 (block h0 w1))
         (h2 (block h1 w2))
         (loss (loss-of (head h2) targets))
         ;; Tail walk stops at the last block's output.
         (dh2 (car (backward! loss #:stops (list h2))))
         ;; Recompute block 2 from its saved input, differentiate it, and
         ;; hand h1's gradient to the next block.
         (dh1 (car (backward-seeded! (block h1 w2) dh2 #:stops (list h1))))
         (h1r (block h0 w1)))
    (backward-seeded! h1r dh1 #:stops (list h0))
    (optimizer-updates params ...)
    loss))
```

Each recomputed block appends a fresh copy of its nodes to the same
recording, so the planner's buffer reuse reclaims the first forward pass's
intermediates as soon as the block's output is consumed. Live activation
memory is the saved block inputs (24 × `[seq, hidden]` for a 24-block decoder)
plus one block's recompute, instead of every layer's saved activations at
once. The cost is one extra forward pass.

## Checkpoints and resume

`(sonicboom checkpoint)` stores named float32 tensors in one binary file
(`save-params!` / `load-params!`). A resumable training state is the adapter
leaves, their moments and the step counter, all named:

```scheme
(save-params! path
              (append adapter-names moment-names '("step"))
              (append adapters moments (list counter)))
```

After `load-params!`, bind the values as fresh leaves and call the same
compiled step. The checkpoint also carries the epoch and data-order position,
so `--resume` continues the same schedule.

## Determinism

The traced training graph is deterministic by construction on a fixed device
and code path:

- each output element has exactly one owner; there are no atomics and no
  split reductions in the backward kernels;
- reductions over repeated contributions (the embedding scatter, the
  `repeat_interleave` adjoint) sum in ascending index order;
- AdamW uses double-precision host math for the schedule and fp32 state;
- the CUDA-graph capture of the step (`SONICBOOM_TRAIN_GRAPH`) changes only
  launch mechanics, never the arithmetic.

Given the same parameters, data and step counter, the traced step produces
identical tensors on the same device. The seed fixes initialization and data
order. Cross-run bit-exact training across different devices, precisions or
library paths is not a contract — inference is where same-device bit identity
is required (see [Reproducibility](reproducibility.md)).

## Adapter export

A trained LoRA adapter can be written next to a model definition as a
`safetensors` file with peft-compatible names,
`layers.<i>.<projection>.lora_A.default.weight` and
`lora_B.default.weight`, plus the matching `adapter_config.json` (`r`,
`lora_alpha`, target modules). The base model stays unchanged; the `.def` and
its weights are read-only inputs. `boom train --export-adapter DIR` writes the
same form directly from a LoRA or QLoRA run.

## Limits

- **Precision.** Language-model LoRA compute is float32; training GEMMs may
  run as TF32 (`--precision tf32`) or strict float32; exported merged weights
  may be stored as BF16 (`--dtype bf16`) or F32. QLoRA keeps the base packed in
  its GGUF quantization and trains F32 LoRA factors, gradients and AdamW
  state. The XLM-R classifier uses BF16/FP16 Tensor Core GEMMs for frozen base
  projections on CUDA with F32 accumulation, LoRA and heads.
- **Activation checkpointing costs a second forward pass** for every
  recomputed block. The traced step expresses it explicitly (see above), so
  the whole thing remains one compiled segment.
- **Optimizers are per-op graph nodes.** There is no LR scheduler object at
  the traced level; `boom train` computes the warmup/cosine schedule and
  passes each step's learning rate. A traced caller delivers a schedule as a
  learning-rate tensor or by rebuilding the step with a new attribute.
- **`conv1d` has no backward yet.** It is a TTS-only forward op; decoder
  fine-tuning does not use it.

## A note on numerics

Gradients follow the same accumulation-order rules as the inference kernels
(see [Reproducibility](reproducibility.md)). The finite-difference checks in
the binding's trace tests compare every new gradient rule against central
differences; a rule that cannot meet that bar is not shipped.
