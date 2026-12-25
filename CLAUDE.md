# SonicBoom — Claude Code Project Guide

SonicBoom is an **optimized AI compiler**.

## Project identity

- **Layer 1 implementation:** a pure C++23 SonicBoom runtime in
  `core/layer1/`. It owns the adapter surface (refcounted `Tensor` / `Storage`,
  operator registry, boxed invocation), native C++ CPU kernels, and native
  CUDA/cuBLAS kernels (including the VAE path). There is no external tensor
  library and no code generator.
- **First-class language binding:** **Guile** (**3.0.9+**).
- **v0 shape (complete):** an inference/runtime system with a generic
  interpreter. The v0 ban on code generation existed only to get a correct
  end-to-end path first; it does not apply to v1 (see "v1 scope").

## Language and toolchain

SonicBoom's own C++ implementation targets **C++23** with **g++-13** as the
primary compiler/toolchain. Agent work should assume C++23 and g++-13 unless
explicitly instructed otherwise.

- Do not downgrade SonicBoom's language standard merely for convenience.
- Do not introduce compatibility constraints with older C++ standards unless
  explicitly required.
- The requirement applies to the whole tree: Layer 1 is SonicBoom-owned C++23
  as well.

## Repository structure

```text
SonicBoom/
├── bindings/guile/      official Guile binding
├── capi/                stable C ABI
├── core/                SonicBoom Layer 2 runtime + Layer 1 implementation
├── docs/                user-facing specs and architecture (S-Expr, C API, Boom IR, formats, benchmark methodology)
├── tests/               tests for SonicBoom
├── tools/               project tooling
└── third_party/llvm-project/   pinned LLVM/MLIR source (statically linked, build-time only)
```

This structure is fixed. Do not redesign it or add new top-level
architectural directories.

## Architecture (four layers)

```text
Layer 3    C ABI / Guile / AgentOS / other language bindings
Layer 2    SonicBoom stable runtime interface
Layer 1    pure C++23 runtime + adapter
Layer 0    CPU / CUDA / hardware
```

Dependency direction is strictly downward:

```text
Guile → C API → SonicBoom Core → Layer 1 → CPU / CUDA
```

Dependencies must not point upward. In particular:

- Guile **must not** depend directly on Layer 1 internals.
- The C API **must not** depend directly on Layer 1 internals.
- Layer 2 public headers **must not** expose Layer 1 implementation types.

## Layer boundaries

### Layer 2 (core/include/sonicboom/)

The Layer 2 API belongs to SonicBoom and is the stable runtime interface.
Public headers under `core/include/sonicboom/` must **not** expose:

```text
raw tensor/storage implementation structs, intrusive pointers
CUDA runtime types, __global__, cudaStream_t
MLIR / LLVM types
Guile / SCM values
```

or any equivalent implementation-specific type. All conversion between
SonicBoom Layer 2 types and Layer 1 tensors lives **behind** the Layer 2
boundary.

### Layer 1 (core/layer1/)

SonicBoom's own pure C++23 runtime implementation:

- **Adapter surface** (`core/layer1/adapter/`): refcounted `Tensor` / `Storage`
  types, operator/registration records, CPU kernel implementations, and native
  CUDA/cuBLAS kernels (including the VAE path).
- **Registration** (`core/layer1/registration/`): operator schema and kernel
  registration behind `OperatorHandle`.
- **CPU fallback:** native C++ kernels; no external tensor library.
- **CUDA:** native kernels and allocations; the CUDA allocator is SonicBoom's
  own.

Layer 1 implementation details must not leak into Layer 2.

### C API (capi/)

The long-term stable ABI. It uses C-compatible representations, opaque handles,
and explicit status/error mechanisms. It must **not** expose C++ classes, C++
templates, STL containers, or any Layer 1 / CUDA / MLIR implementation types.
The C API is the boundary used by language bindings such as Guile.

C++ ABI compatibility across compilers or standard libraries is **not** a
project requirement. The stable ABI target is the C API; C++ Layer 2
interfaces are source-level only.

### Guile binding (bindings/guile/)

The official first-class binding, targeting **Guile 3.0.9+**. Dependency path:

```text
Guile → SonicBoom C API → SonicBoom Core
```

The Guile binding must not reach into `core/layer1/` or `third_party/`
directly.

### AgentOS

AgentOS is a potential downstream consumer of SonicBoom. How AgentOS will
integrate with SonicBoom is **not currently defined**; do not invent or freeze
an AgentOS integration architecture. Possible future integration may use the C
API or other interfaces, but this is intentionally undecided.

The architectural rule:

> AgentOS integration must not cause SonicBoom's Layer 2 or C API boundaries
> to depend on AgentOS internals.

Treat AgentOS as a future downstream integration target, not a current
implementation dependency.

## Layer 2 core concepts (v0)

Types:

```text
Tensor, Scalar, DType, Device, Layout, MemoryFormat, Backend, Allocator
```

Runtime concepts:

```text
Value, ArgumentList, ResultList, OperatorHandle, OperatorSchema, dispatch()
```

Runtime graph execution uses **boxed invocation**:

```text
SonicBoom OperatorHandle + SonicBoom ArgumentList
        ↓ Layer 1 registration lookup
        ↓ Layer 1 dispatcher → native CPU / CUDA kernel
        ↓ Layer 1 result conversion
SonicBoom ResultList
```

The exact Layer 1 implementation is **not** part of the Layer 2 contract.

## Ownership and lifetime

- **Tensor ownership:** `Tensor` is an opaque Layer 2 abstraction. The Layer 2
  interface owns the abstraction and lifetime contract. The underlying Layer 1
  tensor/storage may be retained/released through Layer 1 mechanisms. Do not
  expose refcounted implementation internals through Layer 2.
- **Operator lifetime:** v0 registers operators during initialization and
  performs no normal deregistration. Operator handles may be treated as valid
  for the lifetime of the registered runtime state. Do not introduce a new
  ownership model without architectural justification.

## v0 scope

Included:

```text
Tensor, Scalar, DType, Device, Layout, MemoryFormat, Backend, Allocator
Value, ArgumentList, ResultList
OperatorHandle, OperatorSchema, dispatch()
boxed operator invocation
ExportedProgram-style runtime interpretation
```

Explicitly deferred (unless later evidence proves they are unavoidable
dependencies):

```text
Autograd, Training, SymInt / SymIntList, Generator
quantized dtypes, float8, UInt16, UInt32, UInt64
generic code generation   (lifted in v1, see "v1 scope")
```

v0 is a generic interpreter. **v0 is complete**: Gemma 4 E4B runs end to end
(CPU and CUDA), numerically checked against the llama.cpp baseline. The v0
restriction on code generation was a sequencing decision (correctness first),
not an architectural ban, and is lifted by the v1 scope below.

## v1 scope (current): performance

Goal: inference performance at or above the llama.cpp baseline on the same
hardware, then beyond it where SonicBoom's planner and runtime knowledge give
an advantage (resource-constrained execution, demand-driven specialization).

Permitted and expected:

- **Code generation where it serves performance.** In particular an MLIR GPU
  lowering path (linalg → gpu → nvvm → cubin), JIT-compiled and cached by
  shape signature, for fused glue kernels (norms, quantize, elementwise,
  residual adds, RoPE) between the hot kernels. Graph-level rewrites in the
  planner (fusion, dead-computation elimination, invariant hoisting) are in
  scope.
- **Kernel sourcing, in order of preference:**
  1. SonicBoom's own kernels where they fit (cuBLAS-backed dense GEMM and
     prefill attention, argmax/topk/sampling and other one-off ops, native
     CUDA/cuBLAS VAE);
  2. hand-written CUDA kernels where no general kernel fits (GGUF K-quant
     gemv/gemm, decode attention, `boom_fattn`);
  3. MLIR-generated kernels for fused glue regions.
  Hand-written fused kernels serve as the performance and numerical reference
  for any generated kernel.
- **CUDA Graphs** and other launch-overhead reduction on the decode path.

Rules:

- **Measure first.** Performance decisions are driven by data: nsys/ncu,
  effective GB/s for memory-bound kernels (not GFLOPS), and per-decode-step
  counts (kernel launches, memcpy by direction, memset) taken inside an NVTX
  decode-step window, never whole-run totals divided by step count.
- **"Do-not-retry" notes must record their conditions** (what was measured,
  on which code state, what was the bottleneck at the time). When those
  conditions change, the note is re-evaluated, not obeyed blindly.
- **GPU numerics need not be bit-identical to the CPU path.** The CPU path keeps
  its llama.cpp-CPU-matching semantics (q8_K activation quantization, fp16 GELU
  table); GPU kernels may use their own quantization (e.g. q8_1 + dp4a) and are
  accepted on tolerance plus greedy token-stream agreement, with any divergence
  reported (first divergent step, top-1/top-2 logit margin).
- All layer boundaries and the C ABI rules remain in force. Generated code and
  JIT machinery live behind Layer 2; no CUDA, MLIR, or Layer 1 implementation
  types in `core/include/sonicboom/`.
- **ggml / llama.cpp may be used as a reference.** Any code derived from them
  must live in clearly marked files (e.g. `core/src/quant/ggml_derived/`)
  carrying the original MIT copyright and permission notice, and must be listed
  in the NOTICE file. ggml is not linked as a runtime dependency.

## Error handling

- The public SonicBoom interfaces must not depend on implementation-specific
  exception semantics.
- The C API uses explicit status/error mechanisms.
- C++ exceptions may be used internally where appropriate, but exception
  behavior must not become an implicit cross-layer ABI contract.
- Do not impose unnecessary restrictions on internal C++ exception handling.

## RTTI and ABI

- Do not make RTTI part of the public Layer 2 contract.
- Do not rely on C++ ABI stability across compilers or standard libraries.
- The stable binary compatibility target is the C API.

## Build architecture (libsonicboom.so)

- `libsonicboom.so` is SonicBoom's **final published core library**. Layer 2 is
  a stable native runtime/library consumed through FFI (first Guile, possibly
  other languages later).
- The top-level `sonicboom` CMake target **must be SHARED**, producing
  `libsonicboom.so`; `libsonicboom.a` is never the final artifact.
- Internal implementation components (Layer 1, MLIR, LLVM) are built as
  **static libraries** and statically linked into `libsonicboom.so`.
- Any library statically linked into `libsonicboom.so` **must be built with
  position-independent code (PIC)**.
- Do **not** use a "STATIC core + SHARED wrapper" two-layer arrangement.
- Tests link against and load `libsonicboom.so` to exercise the shared library.

## Python

Python is **not** a runtime dependency of SonicBoom. It is not needed to build
or run the core library, the CLI, or the Guile binding. Offline tools may be
written in Python where convenient, but they never enter the shipped runtime
or the `Guile → C API → SonicBoom Core → Layer 1` stack.

## No architecture drift

Do **not**:

- replace the Layer 2 design with raw implementation types
- expose Layer 1 / CUDA / MLIR types through public SonicBoom APIs
- make Guile depend directly on Layer 1 internals
- make the C API depend directly on Layer 1 internals
- move the stable C ABI into the Layer 1 implementation
- introduce Python as a runtime dependency
- invent an AgentOS integration architecture
- introduce unrelated dependencies or perform unrelated refactoring

If an implementation constraint conflicts with the architecture, report the
conflict instead of silently changing the architecture.

## Coding style of agent work

- Prefer small, explicit changes.
- Do not perform unrelated refactoring.
- Do not rename or reorganize existing project directories without explicit
  instruction.
- Do not add dependencies merely for convenience.
- Do not introduce abstractions not required by the current architecture.
- Keep the Layer 2 interface small and deliberate.
