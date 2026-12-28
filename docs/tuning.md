# Autotuning and numerics

SonicBoom tunes some kernel choices per GPU. A tune record is a measurement
written once to a per-device JSON cache (`$SONICBOOM_TUNE_DIR`, default under
`$XDG_CACHE_HOME/sonicboom/tune/`), or a per-shape record in the JIT candidate
cache `autotune/sm_<NN>.bin`.

The rule this document defines:

> Numerics may depend on the model, the shapes and the GPU architecture. They
> never depend on timing, on the machine's load, or on which other process
> ran before.

That rule splits every tune record kind into two classes.

## Record kinds

`neutral` means every candidate produces the same bytes for the same inputs,
so timing can only pick a faster path. `affecting` means the candidates differ
arithmetically (a different reduction split, a different kernel, a different
implementation): the pick is numerics and may not be made from a runtime
measurement.

| Record (`tune/<op>.json` unless noted) | Class | What the pick selects | Why / test |
|---|---|---|---|
| `mmq-cfg` | neutral | tile config for one MMQ shape | candidates byte-identical (`mmq_up_cfg_neutral`), `test_mmq_cfg_neutral` |
| `mmq-group` | neutral | the shared group policy for a weight group | `test_mmq_group_neutral` |
| `verify-gemv-wp` | neutral | warps per row in the spec-verify GEMV | split of the same K order, `test_verify_gemv_wp` |
| `spec-length` | neutral | draft length prices | path selection only, `test_spec_invariance` |
| `decode-family` | affecting | which family of kernels a decode GEMV uses | candidates differ arithmetically |
| `mmq-splitk` | affecting | the per-shape K split count | a split changes the accumulation order |
| `decode-attn` | affecting | decode attention partition | accumulation order |
| `attention-decode` | affecting | decode attention chunk | accumulation order |
| `attention-full` | affecting (first use) | prefill attention tiling class | tiling class |
| `dense-gemm` | affecting (first use) | dense GEMM implementation | implementation pick |
| `dense-f32` | affecting (first use) | dense f32 implementation / algorithm | implementation pick |
| `mmq-j` | affecting (first use) | the MMQ decomposition (tiled / stream-k) | stream-k changes the reduction; the tiled J tile alone is neutral |
| `gemv` (JIT file) | neutral | launch geometry of a generated GEMV | every candidate is byte-gated against candidate 0 (`AutotuneRunner`) |
| `matmul_q8_tc` (JIT file) | neutral | launch/tile geometry of a generated matmul | same byte gate |
| `boom_fattn` (JIT file) | neutral | flash-attention candidate | only bit-identical candidates are timed |
| `spec_verify_ratio` (JIT file) | neutral | whether the generation loop speculates | path selection only, `test_spec_invariance` |

`affecting (first use)` tables resolve on the first prefill chunk rather than in
the model-load epoch; the runtime build locks the load-epoch tables (a late
miss or late write is a bug and fails `test_tune_quiet`).

## How a pick is made

The default is **fixed numerics**:

- An affecting pick is read from the shipped canonical table
  (`core/src/planner/canonical_tune_table.cpp`), keyed by `(SM arch, op,
  shape key)`. The table is generated offline by
  `tools/gen-canonical-tune.py` from a validated tuning archive. A key with no
  entry takes one fixed fallback, the same for every process.
- The shipped table is keyed by the SM architecture it was tuned on. On any
  other architecture it covers no key, and the fixed fallbacks are tuned for
  the table's device, not for every GPU; an uncovered architecture therefore
  keeps timing affecting candidates at runtime (the pre-table behavior) rather
  than forcing sm_86-tuned family/split-K choices onto it.
- On a covered architecture an affecting table is never written at runtime.
  `SONICBOOM_TUNE=offline` is the only mode that times affecting candidates; it
  is the mode that produces a new archive and a new canonical table, never a
  consumer run.
- Neutral tables keep their runtime tuning: they are timed on first use, the
  record is stored once per build, and every later process reuses it.
- `SONICBOOM_TUNE=canonical` ignores measurements entirely and uses each
  kernel's reference default. It exists as a debugging seam and is what the
  strict numeric golden tests run under.
- `SONICBOOM_AUTOTUNE=force` re-measures neutral tables (the explicit retune
  escape hatch). It never re-measures an affecting table.

The canonical table and all tune records are re-keyed by the build fingerprint
(library version + the digest of the registered key patterns). Changing a key
pattern or bumping the version therefore invalidates the archive; the release
procedure re-exports the archive under the new fingerprint instead of editing
records in place.

## Cache persistence

Neutral records measured while the machine is busy are still persisted and
traced as `write-contended`. Dropping them made a host that is never quiet
(a desktop, a container sharing a CPU) re-time every neutral table in every
process, which produced the v0.1.0 "every record is a cache miss" report. The
measurement conditions only affect the quality of a neutral pick, never its
result.

Affecting decisions no longer consult the cache at all, so the timing and cache
state of a machine cannot move them.

## Identity tests

The private suites (`sonicboom-private/tests`) check the rule:

- two fresh processes with an empty, unwritable tune cache produce the same
  token streams as each other and as a warm-cache process, for all three test
  models, under `SONICBOOM_SPEC=off` and `auto`;
- the same, with `SONICBOOM_TUNE_JITTER=1`, a test-only switch that multiplies
  every autotuner measurement by a pseudo-random factor in [0.9, 1.1), so a
  timing-dependent pick changes while numerics must not;
- `tools/spec-identity-ab.sh` runs the same model twice (spec off, spec auto)
  and compares the token streams.

## Regenerating the canonical table

```sh
SONICBOOM_TUNE=offline <build and validate a tuning archive>
python3 tools/gen-canonical-tune.py \
    --cache <archive device dir> --arch <SM number> \
    --out core/src/planner/canonical_tune_table.cpp
```

The generator keeps only the arithmetic-changing families and drops the
fingerprint and stamp fields. The output is a plain sorted table; regenerate it
rather than editing it by hand.
