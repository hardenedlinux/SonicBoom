# Changelog

All notable changes to SonicBoom are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] — 2026-12-08

### Fixed

- **Out-of-bounds `cp.async` in the decode-attention kernel.** When the decode
  context held fewer slots than the kernel's key tile (`n_slots < KT`),
  `boom_fdec_kernel` wrapped its slot index past the end of the shared-memory
  key stage and issued `cp.async` for a tile outside it. The wrap now lands
  inside the stage being written. Found by `compute-sanitizer --tool memcheck`
  on the default path; `test_generate` and the new targeted kernel test report
  0 errors.
- **Sibling decode shapes could take different GEMM kernels.** A shape whose
  own record was absent asked the cached family map before the shipped
  family-group table, so a warm cache could answer with a different kernel than
  a cold one, and the choice could differ from the per-architecture table.
  Fixed numerics now resolves the decode family from the shipped table first
  and only then reads cached records, so every shape in a family group takes
  the same kernel.

## [0.1.1] — unreleased

### Known issues fixed

- **Numerical results depended on autotune timing and cache state**
  (community report: speculative decoding on/off was not bit-identical, and
  every prebuilt-release record said `cache=miss`). A choice that changes
  arithmetic may now depend only on the model, the shape and the GPU
  architecture. The decision is documented in [docs/tuning.md](docs/tuning.md).

### Fixed

- Every autotuner record is classified **neutral** (all candidates write
  byte-identical bytes, with a bytewise invariant test) or **affecting**
  (changes arithmetic or the plan). Affecting picks are resolved from a
  per-architecture table shipped inside the library (188 entries for sm_86),
  never from a timed race; neutral records may still be tuned at runtime.
  Timing affecting candidates is possible only in the explicit
  `SONICBOOM_TUNE=offline` mode that writes the shipped table, never at
  runtime. A cold cache, a warm cache, a read-only cache and
  `SONICBOOM_TUNE_JITTER=1` now produce the same token streams, with
  `SONICBOOM_SPEC=off` and `SONICBOOM_SPEC=auto`, on all three test models.
- The prebuilt release's permanent `cache=miss`: a timing record settled while
  the host was busy was discarded, so a never-quiet machine re-timed every
  neutral table in every process. A contended neutral record is now persisted
  (traced as `write-contended`), and a second process hits the cache.
- `backward!` no longer materialises the gradient of a frozen training
  operand. A fused matmul adjoint wrote both operand gradients and an embedding
  scatter built the whole vocabulary-sized table gradient even when the base
  weight was not a leaf; on a decoder fine-tune those dead buffers were most of
  the activation memory. The adjoint now emits only the halves the backward
  walk consumes.
- Speculative decoding changed the expert-pool budget: the verify runtime's
  one 64-slot pool block was taken only when spec ran, so the off and auto
  arms sized different pools (1856 slots for spec off against 1792 for spec
  auto in the round-27 gate, a 1.13% win for spec off that was provisioning,
  not decoding). The verify
  runtime's memory is now reserved before the pool is sized in both arms,
  so off and auto run with the same pool.

### Changed

- **Whole-model expert residency.** At load, if the free VRAM after the
  non-expert weights, the KV cache for the configured context and the
  runtime/workspace still holds every expert plus a 5% margin, the pool is
  created to hold the whole expert set, preloaded, with expert lookup as a
  direct table read and no streaming. Otherwise the growable streaming pool
  is kept. The decision and its numbers are logged. The result is
  bit-identical to streaming; `SONICBOOM_EXPERTS_RESIDENT=1|0` forces either
  arm.

### Added

- `docs/tuning.md`: the record-kind table, the fixed-numerics rule, cache
  persistence and the procedure that regenerates the shipped table.
- `docs/benchmarks.md` lists the three test models with their exact file
  sizes and SHA-256, and documents the spec identity check.
- `tools/gen-canonical-tune.py` (regenerates the shipped table from a
  validated tune archive) and `tools/spec-identity-ab.sh` (compares every
  code-edit turn's token hash between `SONICBOOM_SPEC=off` and
  `SONICBOOM_SPEC=auto`).
- **LoRA fine-tuning on the traced training pipeline.** `lora-linear` adds
  the adapter term to a frozen base weight; the base stays a plain tensor, so
  the training graph allocates no gradient or optimizer state for it. The
  adapter factors are ordinary leaves trained with the fused AdamW. See
  [docs/training.md](docs/training.md).
- Reverse-mode rules for `sin`, `cos`, `mish`, `pad`, `repeat_interleave`, the
  layer-norm primitive and `l2_normalize`; the finite-difference checks now
  cover them, and the `repeat_interleave` adjoint sums in ascending index
  order like the embedding scatter.
- `models_def/qwen2.5-0.5b-instruct/`: a dense Qwen2 `.def`, and support in
  the `.def` bridge for per-projection Q/K/V attention biases.

### Removed

- The runtime policy of timing arithmetic-changing picks. `SONICBOOM_TUNE=on`
  no longer measures affecting candidates; it reads the shipped table (or a
  deterministic fallback) like the default.
