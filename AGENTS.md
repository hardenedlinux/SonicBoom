# SonicBoom — Agent Instructions

SonicBoom is an optimized AI compiler. This file is the concise, tool-agnostic
reference for coding agents. The full guidance lives in `CLAUDE.md`; the two
files must stay in agreement.

## Identity and structure

- **Layer 1 implementation:** a pure C++23 SonicBoom runtime in `core/layer1/`
  — refcounted `Tensor` / `Storage`, operator registry and boxed invocation,
  native C++ CPU kernels, and native CUDA/cuBLAS kernels (including the VAE
  path) with SonicBoom's own CUDA allocator. No external tensor library and no
  code generator.
- **First-class binding:** Guile (**3.0.9+**).
- Fixed layout: `bindings/guile/`, `capi/`, `core/`, `docs/`, `tests/`,
  `tools/`, `third_party/llvm-project/` (pinned LLVM/MLIR source, build-time
  only). Do not redesign it or add top-level directories.

## Language and toolchain

- SonicBoom targets **C++23** with **g++-13**. Do not downgrade the standard
  for convenience or add older-standard compatibility constraints unless
  explicitly required. This holds for the whole tree, Layer 1 included.

## Architecture

```text
Layer 3    C ABI / Guile / AgentOS / bindings
Layer 2    SonicBoom stable runtime interface
Layer 1    pure C++23 runtime + adapter
Layer 0    CPU / CUDA / hardware
```

Dependency direction is strictly downward:

```text
Guile → C API → SonicBoom Core → Layer 1 → CPU / CUDA
```

Dependencies must not point upward. Guile and the C API must not depend
directly on Layer 1 internals. Layer 2 public headers must not expose Layer 1
implementation types.

## Layer boundaries

- **Layer 2** (`core/include/sonicboom/`): owned by SonicBoom. Must not expose
  raw tensor/storage implementation structs, intrusive pointers, CUDA runtime
  types, MLIR/LLVM types, or Guile values. All conversion to Layer 1 tensors
  lives behind this boundary.
- **Layer 1** (`core/layer1/`): pure C++23 runtime and adapter connecting
  Layer 2 abstractions to native CPU/CUDA kernels. Its implementation details
  must not leak into Layer 2.
- **C API** (`capi/`): the stable ABI. C-compatible, opaque handles, explicit
  status/error mechanisms. No C++ classes/templates/STL/implementation types.
  C++ ABI compatibility is not a requirement; the C API is the ABI target.
- **Guile** (`bindings/guile/`): binds through the C API only; must not reach
  into `core/layer1/` or `third_party/` directly.

## AgentOS

AgentOS is a potential downstream consumer. Integration is not yet defined —
do not invent or freeze it. Rule: AgentOS integration must not make SonicBoom's
Layer 2 or C API depend on AgentOS internals. Treat it as a future target, not
a current dependency.

## v0 scope

Included: `Tensor`, `Scalar`, `DType`, `Device`, `Layout`, `MemoryFormat`,
`Backend`, `Allocator`, `Value`, `ArgumentList`, `ResultList`, `OperatorHandle`,
`OperatorSchema`, `dispatch()`, boxed operator invocation, and
ExportedProgram-style runtime interpretation.

v0 is complete (Gemma 4 E4B runs end to end, CPU and CUDA). Deferred as v0
scope items unless proven unavoidable: Autograd, Training, SymInt/SymIntList,
Generator, quantized dtypes, float8, UInt16/32/64. Generic code generation is
lifted in v1 for performance work (see `CLAUDE.md`).

## Ownership and lifetime

- `Tensor` is opaque; the Layer 2 interface owns its lifetime contract. Do not
  expose refcounted implementation internals through Layer 2.
- Operators are registered at init with no normal deregistration; operator
  handles are valid for the lifetime of the registered runtime state. Do not
  invent a new ownership model without justification.

## Error handling, RTTI, ABI

- Public interfaces must not depend on implementation-specific exception
  semantics. The C API uses explicit status/error mechanisms; C++ exceptions may
  be used internally where appropriate, but must not become an implicit
  cross-layer ABI contract. Do not impose unnecessary restrictions on internal
  exception handling.
- No RTTI in the public Layer 2 contract. No reliance on C++ ABI stability.

## Python

Python is **not** a runtime dependency. It is not needed to build or run the
core library, the CLI, or the Guile binding. Offline tools may use Python
where convenient, but never inside the shipped runtime or the
`Guile → C API → SonicBoom Core → Layer 1` stack.

## No architecture drift

Do not replace Layer 2 with raw implementation types, expose Layer 1 / CUDA /
MLIR types through public APIs, make Guile or the C API depend on Layer 1
internals, move the C ABI into Layer 1, introduce Python as a runtime
dependency, invent an AgentOS integration architecture, or introduce unrelated
dependencies/refactoring. If a constraint conflicts with the architecture,
report the conflict instead of silently changing it.

## Working style

Small, explicit changes. No unrelated refactoring, no directory renames without
instruction, no convenience dependencies, no abstractions not required by the
architecture. Keep the Layer 2 interface small and deliberate.
