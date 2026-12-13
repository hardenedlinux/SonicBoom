# Training and fine-tuning

SonicBoom trains small models on the same runtime that serves them: a traced
training step is one graph, compiled once and replayed. The graph holds the
forward pass, the reverse pass and the optimizer update, so there is no Python
autograd engine in the loop and no eager per-op dispatch between steps.

This guide covers the traced training API in the Guile binding. It is the API
the binding's own training tests use; a complete LoRA fine-tune of a 0.5B
decoder runs with it on an 8 GB card.

## The `boom train` command line

The `boom` command builds the Python-free end-to-end path — `prep`, `train`,
`export`, `prune`, `quant` — on this API and adds the data, schedule and
checkpoint machinery a reproducible fine-tune needs. The option tables are in
[The `boom` command line](cli.md); the semantics are:

- `boom prep` tokenizes ChatML JSONL into length-bucketed shards. System and
  user turns and padding are masked with -100, so the loss is computed over
  the assistant reply and its end-of-sequence token alone. A row longer than
  the largest bucket is dropped whole, never truncated.
- `boom train` LoRA-fine-tunes a Qwen2/Llama-layout model with the step graph
  compiled once and replayed. Per-block activation checkpointing is planned
  from free device memory by default (`--checkpoint auto`); `--checkpoint all`
  checkpoints every block and `--checkpoint none` keeps them all. The plan
  keeps the 0.5B case (576-token sequences, rank 16) inside an 8 GB card.
  Training GEMMs use TF32 (`--precision tf32`, the default) with a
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
- A run stopped and resumed with `--resume` continues byte-identically: the
  checkpoint carries the optimizer state and the data-order position, and the
  result is the same file an uninterrupted run produces.
- `boom export --merged DIR` merges the adapter into the base weights and
  stores them in the base model's dtype (BF16 for a BF16 base, with IEEE
  round-to-nearest-even; `--dtype f32|bf16` overrides), as a single
  `model.safetensors`. An older `merged.safetensors` in the directory becomes a
  relative symlink to it, so the weights are stored once. The base model's
  Hugging Face tokenizer files are copied next to it.
- `boom prune` shrinks the vocabulary to the corpus losslessly; `boom quant`
  writes the GGUF. Both are deterministic and need no Python.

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
over the safetensors or GGUF file — and every device graph of the model binds
its frozen operands by name from that store (`device-executor` `#:weights` and
`#:weight-name`, backed by `boom_executable_bind_input_weight`). The training
step, the validation forward and the export's logits check all read the same
resident buffers; a graph allocates no per-graph copy of the base weights and
the cache-eviction call is never needed between them, so validation runs
beside the training graphs.

The store keeps the frozen base in its **storage dtype** (BF16 or the GGUF
quantized blocks) and converts a tensor once, on first binding, into the
float32 compute form the training graph reads. The 0.5B decoder's base is
988 MiB on disk; the f32 compute form is the only copy that reaches the
device. No transposed copy is materialized either: the tied embedding head
reads `embed_tokens.weight` transposed through the GEMM's transposed-operand
form (`fold_gemm_transposes`), which changes shared-memory indexing, not the
FMA order, so the 544 MiB f32 transposed embedding of the early path no longer
exists.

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
recomputed activation is bit-identical to the one a monolithic run keeps — the
same kernels on the same inputs — and the determinism harness asserts it
bytewise on the device (`--recompute-check`).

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

The parameter gradients are bit-identical to a monolithic step — the
recomputation runs the same kernels on the same values — so a checkpointed
and an uncheckpointed run make the same updates; the binding's checkpoint test
asserts exact equality on the GPU and in the interpreter.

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
compiled step. Because every kernel owns its output elements and sums in a
fixed order, a run that saves at step N and resumes to step M produces the
same tensors, byte for byte, as an uninterrupted run to M.

## Determinism

The training graph is deterministic by construction:

- each output element has exactly one owner; there are no atomics and no
  split reductions in the backward kernels;
- reductions over repeated contributions (the embedding scatter, the
  `repeat_interleave` adjoint) sum in ascending index order;
- AdamW uses double-precision host math for the schedule and fp32 state;
- the CUDA-graph capture of the step (`SONICBOOM_TRAIN_GRAPH`) changes only
  launch mechanics, never the arithmetic.

Given the same parameters, data and step counter, two runs produce identical
tensors. Randomness is the caller's: seed the initializer and the batch stream
yourself.

## Adapter export

A trained LoRA adapter can be written next to a model definition as a
`safetensors` file with peft-compatible names,
`layers.<i>.<projection>.lora_A.default.weight` and
`lora_B.default.weight`, plus the matching `adapter_config.json` (`r`,
`lora_alpha`, target modules). The base model stays unchanged; the `.def` and
its weights are read-only inputs.

## Limits

- **float32 compute.** The training tensors are float32; training GEMMs may
  run as TF32 (`--precision tf32`) or strict float32, and there is no bf16
  compute path. BF16 is a storage format for the exported merged weights only.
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
