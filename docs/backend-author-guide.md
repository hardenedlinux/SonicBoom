# Backend author guide

Status: **accepted** (Step 3). This is the contract a third-party backend
author implements to add a new execution backend to SonicBoom. It reflects the
HAL as built in Steps 1-3; it is not the aspirational full design in
`backend-hal.md` (that document's section 2-section 3 describe the plugin/discovery layout
that Step 4 implements on top of what is described here).

## 1. What a backend is

A backend is a `Backend` subclass (`core/include/sonicboom/planner/backend.h`)
that executes compute tasks on one device. The runtime executor never touches a
device directly: it hands each task to the backend registered for that task's
`BackendTag` and reads back `TensorValue`s. The stable HAL surface a backend
implements is three small, device-neutral pieces:

| Surface | Where | What it abstracts |
|---|---|---|
| `Backend` | `core/include/sonicboom/planner/backend.h` | `kind()`, `execute()`, optional `record_step()` |
| `hal::Buffer` / `hal::Allocator` | `core/include/sonicboom/hal/buffer.h` | stable-address device memory + copies |
| `hal::StepProgram` | `core/include/sonicboom/hal/command.h` | a pre-recorded, re-playable step |

No CUDA / Vulkan / Layer 1 implementation type appears in any of these
headers - a backend's device-specific machinery lives entirely behind
`execute()` and `record_step()`.

### The `Backend` contract

```cpp
class Backend {
  virtual DeviceKind kind() const noexcept = 0;              // CPU | GPU | Accelerator
  virtual std::expected<std::vector<TensorValue>, RuntimeError> execute(
      const TaskDesc& task, const std::vector<TensorValue>& inputs) = 0;
  virtual std::unique_ptr<hal::StepProgram> record_step(
      std::function<bool()> step_fn) { return nullptr; }      // optional pre-record
};
```

- `execute()` runs one compute task. A host backend reads/writes `TensorValue::host`;
  a device backend reads/writes `TensorValue::device`. Return
  `std::unexpected(RuntimeError{...})` on any unsupported op, allocation, or
  kernel failure.
- `record_step()` is the pre-record/replay seam. A backend with launch overhead
  worth amortizing (CUDA graphs, Vulkan command buffers) captures one decode step
  and replays it; a backend without that need returns `nullptr` and the caller
  falls back to per-step `execute()`. The CPU backend's "record" keeps the step
  body and re-runs it sequentially - the same interface, no capture.

### How an op reaches a backend

`route_op(OpKind)` (`core/include/sonicboom/planner/partition.h`) is the single
routing seam: it maps an `OpKind` to a `BackendTag` (`Mlir`, `NativeTorch`,
`Sonic`). The executor holds a `std::map<BackendTag, Backend*>` and dispatches by
tag. The concrete backends today are:

| Backend | Tag | Device | Notes |
|---|---|---|---|
| `CpuBackend` | `Mlir` | CPU | whole-region Boom IR executor (`core/src/exec/cpu_executor.cpp`) |
| `SonicBackend` | `Sonic` | CPU | transformer ops (`nn::*`/`quant::*` CPU kernels) |
| `SonicCudaBackend` | `Sonic` (device) | GPU | transformer ops (`nn::cuda::*`/`quant::cuda::*` kernels) |
| `VulkanBackend` | session-selected | Accelerator | Vulkan 1.2+ compute runtime (`core/src/vulkan/`); dense LLM and TTS sessions drive it through the C API |

`NativeTorch` is a legacy tag retained for plan/IR spelling; the per-node CPU
kernel backend that served it was removed with the co-execution path, so
nothing registers for it.

A task whose tag has no registered backend fails with a `RuntimeError`; the
"fall back to CPU" behavior is realized by *not routing* an op to a backend that
does not support it (the planner places `Embedding`/`Softcap` on the CPU
`SonicBackend` because the CUDA backend has no `*_dev` kernel for them).

## 2. The reference template (Vulkan backend)

`core/src/planner/vulkan_backend.{h,cpp}` is the planner adapter for the real
Vulkan 1.2+ compute backend. The compute runtime lives in `core/src/vulkan/`:
portable GLSL compute shaders compiled to SPIR-V at build time and embedded in
the library (no runtime shader files), dynamic `gl_SubgroupSize` reduction (no
hardcoded warp size), UMA zero-copy storage where a
`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type exists, and discrete
GPU expert modes (`device`, pinned mapped `host`, and `stream` per-selection
slab) for MoE weights. The runtime requires Vulkan 1.2, a compute queue,
subgroup arithmetic support, and no optional 8/16-bit storage, float16-int8 or
cooperative-matrix extensions.

`VulkanBackend` keeps the minimal `Backend` shape: it reports
`DeviceKind::Accelerator` and registers no planner operator kernels, so a
planner task routed through `route_op` still fails with `BackendFailure` and
stays on the CPU reference. Dense LLM and native TTS sessions selected by
`SONICBOOM_BACKEND=auto|cuda|vulkan|cpu` drive `core/src/vulkan/` directly
through the C API:

```cpp
class VulkanBackend : public Backend {
  DeviceKind kind() const noexcept override { return DeviceKind::Accelerator; }
  std::expected<std::vector<TensorValue>, RuntimeError> execute(
      const TaskDesc&, const std::vector<TensorValue>&) override {
    return std::unexpected(RuntimeError{RuntimeErrorCode::BackendFailure,
        "Vulkan backend compute runtime is available, but no planner operator "
        "kernels are registered; route this task to the CPU reference instead",
        Phase::Execution});
  }
};
```

`SONICBOOM_USE_VULKAN` defaults to **OFF** and requires `libvulkan-dev` and
`glslc`; the runtime is private under `core/src/` behind Layer 2 and the C ABI,
not part of the public header tree. To add a planner-routed backend, copy this
template and fill in the parts below.

## 3. Authoring checklist

1. **Claim a `DeviceKind`.** `CPU` for host backends, `GPU` for the first-party
   device backends, `Accelerator` for a third-party accelerator or the Vulkan
   backend (`VulkanBackend` uses `Accelerator`).
2. **Advertise capability.** A device backend lists its supported `OpKind`s in
   `CpuResourceProvider::snapshot()` (`core/src/planner/resource.cpp`, the
   `gpu.capability.supported_ops` list). The planner routes an op to the device
   only when it appears there; anything absent stays on the CPU. The Vulkan
   runtime is selected through `vulkan_available()` and `SONICBOOM_BACKEND`;
   planner-level op registration is not wired yet.
3. **Register your kernels.** Dispatch each supported `OpKind` in `execute()` to
   your device kernels, reading weights/attributes from the task's `GraphNodeDesc`
   (the `(layer, slot)` attributes are how the Gemma 4 backend resolves weights
   without exposing them as graph tensors). Return an error for anything you do
   not implement.
4. **Own your memory.** Allocate through a `hal::Allocator` so buffers have a
   stable address for their lifetime (the property `record_step` replay relies
   on), and return device-resident `TensorValue`s so activations stay on the
   device between tasks. Emit H2D/D2H only at the host/device boundary.
5. **Implement `record_step()`** only if your backend has per-step launch
   overhead worth amortizing; return `nullptr` otherwise.
6. **Gate the build** behind a `SONICBOOM_USE_*` option (default OFF) in the root
   `CMakeLists.txt` and re-add the source in `core/CMakeLists.txt`, as the CUDA
   and Vulkan backends do.

## 4. The consistency suite

A backend is judged against the **CPU reference**: the `nn::*` / `quant::*` CPU
kernels (accumulating in `double` / `ggml_float`) and the `SonicBackend`/`sx`
interpreter. The op-level differential tests are the consistency suite:

| Test | Device surface vs CPU reference | Tolerance |
|---|---|---|
| `test_cuda_elementwise` (engine suite) | `nn::cuda::*` (rms_norm, gelu, mul/add/scale, cast_fp16, rope, matvec, flash attention) vs `nn::*` / `scaled_dot_product_attention` | 1e-3 relative |
| `test_cuda_quant` (engine suite) | `quant::cuda::matvec_f32`/`matmul_f32` vs `quant::matvec_f32` | 1e-3 (1e-1 for large-shape gemv: fp32 non-deterministic reduction order) |
| `test_cuda_gather` (engine suite) | `quant::cuda::gather_f32` vs `quant::dequantize_row_f32` | bit-exact |
| `test_vulkan_ops` (`tests/test_vulkan_ops.cpp`) | all embedded Vulkan compute shaders (K-quant GEMV, RMSNorm, RoPE, activations, KV, attention, argmax, GDN, MoE, TTS/vocoder ops) vs the SonicBoom CPU reference | 1e-5/1e-6 fp32; bit-exact for gather/copy/integer; every shader dispatched twice for bit-identical determinism |
| `tests/core/test_nn.cpp` | CPU reference self-consistency (no device) | exact |

The device differentials are engine-internal suites, maintained out of tree
(the private tests directory: configure with `SONICBOOM_PRIVATE_TESTS_DIR`).
These are the "CUDA must pass" gates: they run only in a
`SONICBOOM_USE_CUDA=ON` build and skip cleanly when no device is present.
`test_vulkan_ops` is in-tree and runs in any `SONICBOOM_USE_VULKAN=ON` build; it
skips (exit 77) when no Vulkan device is available. A new backend adds its own
differential test in the same shape: build synthetic inputs, run the device
kernel and the CPU reference, compare within a stated tolerance.

**Tolerance policy** (per the v1 rules): GPU numerics need not be bit-identical
to the CPU path. Device kernels that accumulate in fp32 against a CPU
double-accumulation reference are accepted on fp32 tolerance; kernels that are
architecturally bit-exact (gather dequantize, the single-pass rms_norm which
reproduces the CPU reduction order) are checked bit-exactly. The fused internal
q8_1 kernels (`quantize_q8_1`, `rms_norm_quantize_q8_1`, `gelu_mul_quantize_q8_1`
- T1/T3/T5) have **no public CPU q8_1 reference**, so they are validated
end-to-end by the engine suite's golden decode streams (bit-identical to the
pre-fusion baseline) rather than differentially.

## 5. Where this is going (Step 4)

The long-term layout is a plugin per optional backend:

```
libsonicboom.so                  # core: CPU backend + planner/executor + HAL
libsonicboom-backend-cuda.so     # CUDA plugin (dlopen'd at runtime)
```

Step 4 moves the CUDA backend (and its `.cu` sources) out of the core into
`libsonicboom-backend-cuda.so`, adds the dlopen discovery entry point, and makes
`SONICBOOM_USE_CUDA=OFF` build a core with no CUDA reference. The Vulkan 1.2+
runtime is not a plugin: `SONICBOOM_USE_VULKAN=ON` compiles it into
`libsonicboom.so` (private under `core/src/vulkan/`) and links
`libvulkan.so.1` only. Until then, the backends described here are compiled into
`libsonicboom.so` directly; the `Backend`/`hal::*` surface above is unchanged by
that move - a plugin implements the same interface and is discovered, not
compiled in.
