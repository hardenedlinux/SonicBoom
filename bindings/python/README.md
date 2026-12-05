# Python proof of concept

This directory is **not a supported binding**. SonicBoom maintains **only the
Guile binding** (`bindings/guile/`); a binding for another language belongs in
a separate third-party repository.

What is here exists to demonstrate one property of the design: the `.def` model
format and the C ABI are language-neutral. `sonicboom_poc.py` is a single
stdlib-only file that loads `libsonicboom.so` with `ctypes` and runs a model
without any build step, any `setup.py`/`pyproject.toml`, or any third-party
package. The Guile binding and this file drive the same C entry points and the
same weight store, and `test_python_poc` proves they produce byte-identical
output.

## Running a model

```text
python3 bindings/python/sonicboom_poc.py \
    --def MODEL.def --weights STORE.safetensors \
    --input IN.f32 --output OUT.f32 [--backend cpu|device|auto]
```

Optional arguments: `--map weights.map` (state-dict to logical-name mapping),
`--params '((T 448))'` (parameter overrides, e.g. a bucket size), and `--lib`
(a specific `libsonicboom.so`; otherwise `$SONICBOOM_LIB`, then
`build/core/libsonicboom.so`). One `--input` file is given per graph input, in
document order; each is raw little-endian bytes, and the output is written the
same way (inputs beyond the first would be suffixed `.1`, and so on).

The `.def` is validated first by `tools/def_parser.py`, the independent
stdlib-only reference reader, and then expanded by `boom_model_def_expand`.
From there the path is the same as any C caller:

```text
.def -> boom_model_def_expand -> boom_compile | boom_compile_device_ex(..., 1)
     -> boom_weights_open -> boom_executable_bind_weights (device)
                          -> boom_bind_parameter (CPU interpreter)
     -> boom_run_multi -> raw float32 outputs
```

The CPU interpreter takes the store's host float32 copies through
`boom_bind_parameter`; a CUDA build binds the device inference graph once and
lets it run, with CUDA-graph capture on by default.

## Test

`test_python_poc` (ctest, `quick`) generates a small safetensors store and
input, runs a two-layer MLP through the Guile binding and through this proof of
concept on every backend the library has (the CPU interpreter, and the device
inference graph when built with CUDA), and requires `memcmp` agreement on the
float32 outputs. Neither side imports `torch`.
