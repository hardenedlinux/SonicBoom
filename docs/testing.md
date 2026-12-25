# Testing

The test suite is CTest over the build tree. Every test carries exactly one
cost label, so a run selects work by what it costs rather than by which
directory the source happened to land in.

| label   | meaning                                                    |
|---------|------------------------------------------------------------|
| `quick` | no large model, no oversized run; 163 tests, ~145 s        |
| `slow`  | focused attention suites that do not belong in `quick`     |
| `model` | loads a test model (a real GGUF, or the image model)       |
| `long`  | over five minutes                                           |
| `docs`  | documentation checks (docstrings, examples, map, site)     |

The labels are assigned at registration in
`tests/core/CMakeLists.txt`, the out-of-tree suites' CMake files and
`bindings/guile/CMakeLists.txt`; `boom_add_cpp_test` defaults a C++ test to
`quick` and the model and long suites override it where they are declared.
The `quick` suite was rebalanced to 163 tests (~145 s on the CUDA build).
Three focused attention suites carry `slow` when the out-of-tree attention
suite is configured: `test_decode_attention_mq`,
`test_attn_prefill_boom_fattn` and `test_fattn_fa2`. Four suites are `long`:
`test_spec_invariance`, `test_capi_spec_decode`,
`test_prefill_effects_identity` and `test_prefill_split_last`. Three
documentation checks are `quick;docs` (`test-docs-coverage`,
`test-docs-examples`, `test-docs-map`), while the site generator
(`test-docs-site`) is `docs` only so its extra build time stays out of
`quick`; `ctest -L docs` selects all four.

## Running

```sh
ctest --test-dir build -L quick -j1 --output-on-failure   # fast, per change
ctest --test-dir build -L slow -j1 --output-on-failure    # focused attention
ctest --test-dir build -L docs --output-on-failure        # documentation
ctest --test-dir build -L model -j1 --output-on-failure   # model-driven suites
ctest --test-dir build -L long -j1 --output-on-failure    # over five minutes
ctest --test-dir build -LE long -j1 --output-on-failure   # quick + model
```

Model tests locate their files through four environment variables and skip
(CTest return code 77) when a file is unset or absent:

```sh
export SONICBOOM_GEMMA_GGUF=/path/to/gemma-4-E4B-it-Q5_K_M.gguf
export SONICBOOM_QWEN_GGUF=/path/to/qwen2.5-7b-instruct-1m-q4_k_m.gguf
export SONICBOOM_QWEN7B_GGUF=/path/to/qwen2.5-7b-instruct-1m-q4_k_m.gguf
export SONICBOOM_QWEN36_GGUF=/path/to/Qwen3.6-35B-A3B-Q4_K_M.gguf
```

Each test also carries an execution label: `gpu` when it creates a CUDA
context (the same set that takes the `gpu_vram` CTest resource lock) and `cpu`
otherwise. Device work therefore stays serial even when ctest runs tests in
parallel. The CPU-only build registers 46 tests under `cpu` (`ctest -L cpu`
runs them in about 12 s), all against the pure C++23 Layer 1 with no
`native-torch` or SonicCross dependency. The `model` and `long` suites also
share a process-global tuning/compile cache that is only isolated within one
test process, so they run one at a time.

`test_spec_invariance` walks 441 verify-vs-decode cases and takes about an
hour. `SONICBOOM_SPEC_INVARIANCE_SAMPLE=N` runs only the cases whose
enumeration index modulo `N` is 0 — a deterministic 1/N subsample of the same
ordered (model, depth, k) walk, with no randomness. Unset (the default) runs
every case. The round driver's `--part` sets it to 10 and `--final` to 4; only
`--release` runs all 441 cases.

## Closing runs

The round driver is out of tree; it has two closing tiers.

`--final` is sized to finish in about three hours:

- the suite in three phases — the quick `cpu` tests with `-j6`, the quick
  `gpu` tests serially (so no device measurement runs beside the parallel
  phase), then every `model`/`long` test serially;
- `test_spec_invariance` at the 25% sample and the training determinism
  drivers at 20 macro-steps (save at 10, resume to 20, capture on/off);
- the numerics goldens, plan-ab, bench-ab and the headline, each serial and
  alone;
- one PASS/FAIL line and a wall time per item, and a time total at the end.

`--release` is the exhaustive tier: the full 441-case invariance walk, the
200-step LoRA determinism driver, the pool-identity and tune-identity arms,
the auto matrix and the quality CI. Run it before a release, not every round.

## Test economy

- During a change, run the `quick` label and the suites that cover the touched
  paths. Run the full suite once, at the end of the work, not after every edit.
- Timed runs (benchmarks, the full suite) hold `/tmp/sb-bench.lock`; never run
  two timed jobs at once. Untimed test runs need no lock.
- The full suite runs against a fresh copy of a frozen tuning snapshot
  (`SONICBOOM_TUNE_DIR=<copy>`, `SONICBOOM_TUNE_QUIET=off`) so a golden does not
  depend on live tuning. Records missing for kernels added later are tuned on
  first use and then live only in that run's copy.
- Archived performance baselines are measured once per toolchain and read, not
  rebuilt, by the tools that compare against them
  (`SONICBOOM_BASELINE_ARCHIVE` points at the archive directory). The tools
  refresh a baseline only when the driver or toolkit differs from the archive's
  recorded conditions, or the spec-off decode rate drifts more than 3% with no
  decode-path change.

## Out-of-tree suites

A build can add engine-internal suites from outside this repository by setting
`SONICBOOM_PRIVATE_TESTS_DIR` to a directory with its own `CMakeLists.txt`.
Those suites register into the same build and CTest run and reuse
`boom_add_cpp_test`. The round-level driver that selects tests from a diff,
reads the baseline archive and runs the closing benchmarks lives with those
out-of-tree suites; the public tree carries the tests and the labels, not the
private data they may read.

## Goldens

Numerics goldens — output bytes, token ids, logits, hashes — are recorded
reference behaviour and are never re-recorded, and a test is never changed to
make one pass. Structural goldens (graph and plan shape) may be updated only
alongside a stated structural change, and the diff must contain exactly that
change.

## Quality CI

`tools/quality/run.sh ci` runs the tests, the sanitizer builds and the static
checks, and prints one PASS/FAIL line per sub-check. A report quotes every
sub-check by name rather than a single overall result.
