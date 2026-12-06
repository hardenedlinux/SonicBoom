# Training and fine-tuning

SonicBoom trains small models on the same runtime that serves them: a traced
training step is one graph, compiled once and replayed. The graph holds the
forward pass, the reverse pass and the optimizer update, so there is no Python
autograd engine in the loop and no eager per-op dispatch between steps.

This guide covers the traced training API in the Guile binding. It is the API
the binding's own training tests use; a complete LoRA fine-tune of a 0.5B
decoder runs with it on an 8 GB card.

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

- **float32 only.** The training tensors are float32; there is no bf16
  compute path yet.
- **No activation checkpointing.** The whole graph's activations are live
  during the backward pass. Sequence length and microbatch size are the knobs
  that decide whether a job fits the card.
- **Optimizers are per-op graph nodes.** There is no LR scheduler object; a
  schedule is delivered as a learning-rate tensor or by rebuilding the step
  with a new attribute.
- **`conv1d` has no backward yet.** It is a TTS-only forward op; decoder
  fine-tuning does not use it.

## A note on numerics

Gradients follow the same accumulation-order rules as the inference kernels
(see [Reproducibility](reproducibility.md)). The finite-difference checks in
the binding's trace tests compare every new gradient rule against central
differences; a rule that cannot meet that bar is not shipped.
