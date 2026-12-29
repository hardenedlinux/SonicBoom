# SonicBoom core — Layer 2 (nt::) public API + Layer 1 adapter.
#
# Layer boundaries:
#   - core/include/sonicboom/  — the public nt:: API. Contains no implementation
#     headers. This is the only include dir exposed PUBLICly.
#   - core/layer1/             — the pure C++23 adapter behind Layer 2.

file(GLOB_RECURSE SONICBOOM_ADAPTER_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/layer1/*.cpp)

# S-Expr v0.1 parser + IR (core/src/sx/). Pure SonicBoom C++: no MLIR, no
# Guile. It sits above Layer 2 and feeds the future MLIR lowering.
file(GLOB_RECURSE SONICBOOM_SX_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/sx/*.cpp)

# CPU Boom executor (core/src/exec/): the CPU peer of the device training graph
# executor. Blade -> Boom IR -> BufferReusePass -> planner::Graph, then host
# buffers and CPU kernels (SonicBoom nn::/training:: and inline data movement).
# It backs
# the MLIR-free sx::Executable facade in <sonicboom/sx/exec.h>.
file(GLOB_RECURSE SONICBOOM_EXEC_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/exec/*.cpp)

# Static execution planner (core/src/planner/). Pure SonicBoom C++ that
# consumes the sx IR and the sx::Executable facade; no MLIR/LLVM/ATen headers
# (the public facade in <sonicboom/sx/exec.h> is MLIR-free).
file(GLOB_RECURSE SONICBOOM_PLANNER_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/*.cpp)
# sonic_cuda_backend.cpp is host-only orchestration that depends on the CUDA
# _dev primitives (cuda_resident.h / quant/cuda_resident.h) and <cuda_runtime.h>,
# so like model/cuda_block.cpp it is compiled by g++ (C++23) only when
# SONICBOOM_USE_CUDA is ON. Exclude it from the unconditional planner glob; it is
# re-added in the CUDA block below.
list(REMOVE_ITEM SONICBOOM_PLANNER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/sonic_cuda_backend.cpp)
# gdn_state_dev.cpp is the device twin of gdn_state.cpp: it calls the CUDA scan
# kernel, so it is compiled only with SONICBOOM_USE_CUDA (re-added below).
list(REMOVE_ITEM SONICBOOM_PLANNER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/gdn_state_dev.cpp)

# vulkan_backend.cpp is the community-backend stub (zero kernels, no Vulkan
# loader). Excluded from the unconditional planner glob and re-added only when
# SONICBOOM_USE_VULKAN is ON, so the shipped core never carries the stub.
list(REMOVE_ITEM SONICBOOM_PLANNER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/vulkan_backend.cpp)

# Embedded runtime: the CUDA glue JIT includes the MLIR codegen headers and
# the compiler archive is not built. Nothing kept references its symbols.
if(SONICBOOM_EMBEDDED_RUNTIME)
  list(REMOVE_ITEM SONICBOOM_PLANNER_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/glue_jit.cpp)
endif()

# Minimal autograd (core/src/autograd/). Layer 2 only: it dispatches through
# the nt:: adapter, so it belongs to the same public library surface as the
# planner/sx code above.
file(GLOB_RECURSE SONICBOOM_AUTOGRAD_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/autograd/*.cpp)

# GGUF v3 reader (core/src/gguf/). Pure file-format reader: parses the header,
# KV metadata and tensor directory, and exposes raw (quantized) tensor bytes by
# offset + size. No ggml, llama.cpp, MLIR, or device backend — format constants
# only, re-declared by reference to the public GGUF v3 spec.
file(GLOB_RECURSE SONICBOOM_GGUF_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/gguf/*.cpp)

# safetensors reader (core/src/safetensors/). Pure file-format reader: parses
# the 8-byte header length and the JSON tensor directory, validates every byte
# range, and exposes tensor bytes as spans over a read-only mmap. No dtype
# conversion, no device backend, no dependency on the torch safetensors library.
file(GLOB_RECURSE SONICBOOM_SAFETENSORS_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/safetensors/*.cpp)

# Tokenizer vocabulary (core/src/vocab/). Layer 2 data layout + GGUF loading
# glue; the BPE/detokenize algorithms are header-only, MIT-derived from ggml
# (core/src/vocab/bpe_tokenizer.h). No ggml runtime dependency.
file(GLOB_RECURSE SONICBOOM_VOCAB_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/vocab/*.cpp)

# Quantized weight representation + reference dequantization (core/src/quant/).
# Backend-neutral storage semantics and the Q3_K/Q4_K/Q5_K scalar reference
# kernels. No ggml, llama.cpp, MLIR, or device backend; pure C++23.
file(GLOB_RECURSE SONICBOOM_QUANT_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/*.cpp)

# q8_1_cpu.cpp is the CPU mirror of the CUDA q8_1 gemv (mixed expert compute).
# It must stay bit-identical to the device kernel, whose contractions are
# written there as explicit std::fmaf calls; disabling fast-math and the host
# compiler's contraction keeps any accidental plain `a*b+c` from fusing or
# reordering behind our back.
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/q8_1_cpu.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")

# Transformer operator primitives (core/src/nn/). Pure C++23 float32 reference
# kernels (RMSNorm, SiLU/GELU, RoPE, attention, …) for the native inference
# path. No ggml, llama.cpp, MLIR, or device backend.
file(GLOB_RECURSE SONICBOOM_NN_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/*.cpp)
# fattn_jit.cpp is the host-side NVRTC JIT for boom_fattn. It includes
# <cuda_runtime.h> and the configure-time generated fattn_device_src.inc, so it
# is compiled only when SONICBOOM_USE_CUDA is ON. Exclude it from the
# unconditional nn glob; it is re-added in the CUDA block below.
list(REMOVE_ITEM SONICBOOM_NN_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/fattn_jit.cpp)

# Gemma 4 model subsystem (core/src/model/): the explicit model loader + config,
# weight binding, 42-layer plan, and the per-layer embedding / single-block
# reference execution path. Pure C++23, depends only on gguf + quant + nn.
file(GLOB_RECURSE SONICBOOM_MODEL_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/*.cpp)
# cuda_block.cpp and moss_dit_cuda.cpp are host-only orchestration (no device
# kernels) but depend on <cuda_runtime.h> and the CUDA _dev primitives, so they
# are compiled by g++ (C++23) instead of nvcc (C++20) and only built when
# SONICBOOM_USE_CUDA is ON. Exclude them from the unconditional model glob;
# they are re-added in the CUDA block.
# emit.cpp (the recipe -> Boom IR emitter) is compiled in sonicboom_compiler
# instead: tests that link the compiler archive alongside libsonicboom.so must
# emit and pass IR with the test's one MLIRContext/TypeID identity. The shared
# library still contains it through its private link of sonicboom_compiler.
list(REMOVE_ITEM SONICBOOM_MODEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/emit.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_block.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/xlmr_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/classify_train_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/moss_dit_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_dit_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_vae_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/qwen3_tts_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/ming_tts_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/looped_transformer_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_audio_cuda.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_dit_cuda.cpp)

# CPU thread pool (core/src/thread_pool.cpp): a process-wide, SonicBoom-owned
# data-parallel executor used by the quantized matmul (and later the elementwise
# primitives) to split row/element loops across workers. Pure C++23.
file(GLOB_RECURSE SONICBOOM_THREADPOOL_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/thread_pool.cpp)

# Training (core/src/training/): the AdamW host reference and the device/host
# Param storage. Pure C++23 here; the fused device kernel (adamw.cu) is added
# in the CUDA block below.
file(GLOB_RECURSE SONICBOOM_TRAINING_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/training/*.cpp)

# Device execution (core/src/device/): the compiled-graph executor (graph.cpp,
# training and inference modes; its device work is guarded by
# SONICBOOM_USE_CUDA and its kernels come from the CUDA block below) and the
# inference weight store.
file(GLOB_RECURSE SONICBOOM_DEVICE_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/device/*.cpp)

# Embedded runtime (no MLIR/LLVM): exclude the translation units that lower
# through Boom IR / emit device plans. Their entry points are implemented as
# clean BOOM_ERR_UNSUPPORTED stubs in src/embedded/embedded_stubs.cpp so the
# C ABI keeps its full boom_* symbol surface and links with zero MLIR.
if(SONICBOOM_EMBEDDED_RUNTIME)
  list(REMOVE_ITEM SONICBOOM_EXEC_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/exec/cpu_executor.cpp)
  list(REMOVE_ITEM SONICBOOM_DEVICE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/device/graph.cpp)
  list(REMOVE_ITEM SONICBOOM_MODEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/gemma4_plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_prefill.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_emit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_moe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_spec_draft.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_plan_spec_verify.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/moss_dit_plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_dit_plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/looped_transformer_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/looped_transformer_kernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_audio_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_audio_kernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_dit_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_dit_kernels.cu)
endif()

# libsonicboom.so is SonicBoom's final published core library (SHARED).
# MLIR is statically linked into it. The stable C ABI
# (sonicboom_capi object library) is folded in so its `extern "C"` symbols are
# exported from the one published library that FFI consumers load.
add_library(sonicboom SHARED
  ${SONICBOOM_ADAPTER_SOURCES}
  ${SONICBOOM_SX_SOURCES}
  ${SONICBOOM_EXEC_SOURCES}
  ${SONICBOOM_PLANNER_SOURCES}
  ${SONICBOOM_AUTOGRAD_SOURCES}
  ${SONICBOOM_GGUF_SOURCES}
  ${SONICBOOM_SAFETENSORS_SOURCES}
  ${SONICBOOM_VOCAB_SOURCES}
  ${SONICBOOM_QUANT_SOURCES}
  ${SONICBOOM_NN_SOURCES}
  ${SONICBOOM_MODEL_SOURCES}
  ${SONICBOOM_THREADPOOL_SOURCES}
  ${SONICBOOM_TRAINING_SOURCES}
  ${SONICBOOM_DEVICE_SOURCES}
  $<TARGET_OBJECTS:sonicboom_capi>)

if(SONICBOOM_EMBEDDED_RUNTIME)
  target_sources(sonicboom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/embedded/embedded_stubs.cpp)
  target_compile_definitions(sonicboom PRIVATE SONICBOOM_EMBEDDED_RUNTIME=1)
  # ReduceMode.h is header-only but lives under compiler/include.
  target_include_directories(sonicboom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include)
else()
  target_sources(sonicboom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mlir/smoke.cpp)
endif()

# SONICBOOM_SANITIZE: instrument SonicBoom's own runtime code. The MLIR static
# libraries linked below stay uninstrumented (root CMakeLists.txt explains why).
sonicboom_sanitize(sonicboom)

# SONICBOOM_EXPORT_CAPI_ONLY: hide SonicBoom's own non-ABI symbols and use the
# GNU ld version script to export exactly boom_* from the dynamic table. CUDA
# sources are excluded from the host visibility flags; the version script also
# localizes every non-boom_ symbol in the final link.
if(SONICBOOM_EXPORT_CAPI_ONLY)
  target_compile_options(sonicboom PRIVATE
    "$<$<COMPILE_LANGUAGE:C,CXX>:-fvisibility=hidden>"
    "$<$<COMPILE_LANGUAGE:C,CXX>:-fvisibility-inlines-hidden>")
  if(UNIX AND NOT APPLE)
    target_link_options(sonicboom PRIVATE
      -Wl,--version-script=${CMAKE_SOURCE_DIR}/capi/sonicboom.map)
  endif()
endif()

# Drop the static symbol table (and its string table) from the published
# library in Release builds. Dynamic linking reads .dynsym, which is kept, and
# the C ABI is exported there; the static table is a quarter of the file and
# nothing in the runtime reads it. A non-Release build keeps every symbol.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  # -s drops the static symbol table.
  target_link_options(sonicboom PRIVATE -Wl,-s)
endif()

# Release/RelWithDebInfo slimming: one section per function/data so the linker
# can discard unreferenced LLVM/MLIR backend code, and hide every static
# archive's symbols from the dynamic table. Boom's own objects (the C ABI and
# Layer 2 sonicboom::* surfaces) are unaffected; tests that need the compiler or
# MLIR link those archives directly. Debug and sanitizer builds keep the simple
# flags for clean debugging.
if((CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
   AND NOT SONICBOOM_SANITIZE)
  target_compile_options(sonicboom PRIVATE -ffunction-sections -fdata-sections)
  if(UNIX AND NOT APPLE)
    target_link_options(sonicboom PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
  endif()
endif()

target_include_directories(sonicboom
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
         ${CMAKE_SOURCE_DIR}/capi/include)
# Standard image codecs used by capi_image_io.cpp (PNG, JPEG, WebP).
if(SONICBOOM_USE_IMAGE_CODECS)
  target_link_libraries(sonicboom PRIVATE PNG::PNG JPEG::JPEG PkgConfig::WEBP)
endif()

# CUDA: define the adapter's build-time switch (guards cuda_available() and the
# CUDA tensor factory in core/layer1/adapter/tensor.cpp) and link the CUDA
# runtime, cuBLAS, cuFFT, and driver libraries directly.
if(SONICBOOM_USE_VULKAN)
  target_compile_definitions(sonicboom PRIVATE SONICBOOM_USE_VULKAN=1)
endif()

if(SONICBOOM_USE_CUDA)
  target_compile_definitions(sonicboom PRIVATE SONICBOOM_USE_CUDA=1)
  # cuda_driver: the glue JIT (src/planner/glue_jit.cpp) loads compiler-generated
  # PTX with cuModuleLoadData and launches it on the planner's stream.
  # NVTX is header-only in nvtx3: the shim provides inline implementations, so
  # there is no library to link. CUDA >= 12.9 no longer ships libnvtx with the
  # toolkit; an old /usr/include/nvToolsExt.h can still be present and hide the
  # missing symbol until link time, which is why the old nvToolsExt link target
  # is gone.
  target_link_libraries(sonicboom PRIVATE CUDA::cudart CUDA::cublas
                                       CUDA::cufft CUDA::cuda_driver)

  # The nvtx3 shim lives in the toolkit's include directory. On CUDA 13.x
  # CUDAToolkit_INCLUDE_DIRS is a LIST (e.g. ".../include;.../include/cccl"),
  # so it is searched entry by entry: appending "/nvtx3" to the quoted list
  # would produce one literal-';' path that never matches and leave the include
  # to chance. EXISTS is used rather than find_path because a find in a CUDA
  # language is re-rooted through CMAKE_FIND_ROOT_PATH (NO_DEFAULT_PATH does
  # not bypass that), and because an absent entry is not an error here: a shim
  # on the compiler's own default include path needs no extra flag.
  set(_boom_nvtx3_include "")
  foreach(_boom_cuda_include IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${_boom_cuda_include}/nvtx3/nvToolsExt.h")
      set(_boom_nvtx3_include "${_boom_cuda_include}")
      break()
    endif()
  endforeach()
  if(_boom_nvtx3_include)
    target_include_directories(sonicboom PRIVATE "${_boom_nvtx3_include}")
  endif()
  # SonicBoom-owned CUDA K-quant matvec kernel (dequantize-on-the-fly gemv).
  # Compiled with nvcc (enable_language(CUDA) + CMAKE_CUDA_ARCHITECTURES=86 are
  # set in the root CMakeLists), statically linked into libsonicboom.so like the
  # other core sources. Its public header exposes only Layer 2 types.
  target_sources(sonicboom PRIVATE
    # VAE decoder/encoder CUDA kernels and the cuBLAS conv/bmm wrappers
    # (shared by MOSS-Image VAE and Wan2.2 VAE attention).
    ${CMAKE_CURRENT_SOURCE_DIR}/layer1/adapter/aten_vae_kernels.cu
    # Dense CUDA elementwise kernels behind the Layer 1 built-in aten::add/sub/
    # mul operators (aten::add.Tensor etc. dispatch to them on CUDA tensors).
    ${CMAKE_CURRENT_SOURCE_DIR}/layer1/adapter/ops_aten_cuda.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/cuda_quant_matmul.cu
    # New, currently-unused entry point that instantiates the imported upstream
    # MMQ kernels (ggml_derived/mmq_upstream/). It is not wired into any
    # production dispatch; cuda_quant_matmul.cu is unchanged.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/mmq_upstream.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/cuda_elementwise.cu
    # Mixture-of-experts projections: the decode/verify per-(row, expert) gemv
    # and the prefill per-expert batched matmul (CUDA twins of nn/moe.cpp).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/cuda_moe.cu
    # Gated DeltaNet scan: the convolution/normalization/gates pass and the
    # sequential memory pass (CUDA twin of nn/gdn.cpp).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/cuda_gdn.cu
    # Qwen4 (qwen4exp) operator families: hyper-connections, the PLE
    # in-memory n-gram layer and the QSA indexer + selected attention
    # (CUDA twins of the CPU references in planner/sonic_backend.cpp).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/cuda_qwen4.cu
    # SonicBoom-owned prefill attention (boom_fattn), the prefill attention
    # implementation. Plain device code, no device lambdas, so it needs no
    # per-source flags.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/boom_fattn.cu
    # boom_fattn's strict-order path (d128/GQA 6): the scalar reference kernel
    # and the byte-identical strict-order tiled kernel it is gated against.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/boom_fattn_strict.cu
    # boom_fattn candidate selection and its runtime JIT (see src/nn/
    # fattn_tune.h). fattn_tune.cu is the autotuner, the per-device selection
    # cache and the startup report; fattn_jit.cpp compiles a candidate the AOT
    # cubin has no image for (other architectures) with NVRTC and caches the
    # PTX. Both are host-side: no device lambdas, no extra flags.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/fattn_tune.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn/fattn_jit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/training/adamw.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/training/backward_ops.cu
    # The training graph executor's forward + AdamW kernels (device_graph.cpp
    # dispatches them; the fused adjoints are backward_ops.cu above).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/training/device_graph_kernels.cu
    # QLoRA packed-weight device context: streams row chunks of a frozen
    # quantized GGUF weight through one fp16 scratch buffer into cuBLAS.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/training/qlora_cuda.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/cuda_block.cpp
    # MOSS-Image DiT: Q8_0 weights + a device-resident forward (M2). The host
    # orchestration is a .cpp (excluded from the unconditional model glob);
    # only the device code is a .cu.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/moss_dit_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/moss_dit_cuda.cu
    # Wan2.2 DiT: Q8_0/Q4_K weights + a device-resident forward. Same split:
    # host orchestration .cpp (excluded from the model glob) + kernel .cu.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_dit_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_dit_cuda.cu
    # Wan2.2 causal 3D VAE: fp16 im2col + cuBLAS GEMM host orchestration and
    # the device kernels (same split: host .cpp + kernel .cu).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_vae_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/wan_vae_kernels.cu
    # Qwen3-TTS-12Hz native backend: BF16 talker/code-predictor LM and the
    # non-DiT F32 speech-tokenizer decoder (host .cpp excluded from the model
    # glob + device kernels .cu).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/qwen3_tts_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/qwen3_tts_kernels.cu
    # Ming-3.0-TTS native backend: Qwen2-0.5B LLM, CFM/DiT flow head,
    # aggregator and 44.1 kHz decoder with cuFFT ISTFT (host .cpp + kernels).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/ming_tts_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/ming_tts_kernels.cu
    # Looped Transformer: host orchestration .cpp (excluded from the model
    # glob) + persistent-KV attention kernels .cu.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/looped_transformer_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/looped_transformer_kernels.cu
    # 48 kHz music decoder CUDA host orchestration (.cpp excluded from the
    # model glob) and device kernels (.cu).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_audio_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_audio_kernels.cu
    # Flow-Matching music DiT CUDA host orchestration (.cpp excluded from the
    # model glob) and bidirectional attention kernel (.cu).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_dit_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/music_dit_kernels.cu
    # BiRefNet_lite native matting: host loader/CPU reference in matte.cpp
    # (unconditional) + CUDA kernels for the GPU forward.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/matte_kernels.cu
    # MMAudio native Foley backend: host orchestration in mmaudio.cpp
    # (unconditional, CPU stub without CUDA) + device kernels for the CLIP /
    # Synchformer conditioning encoders, flow-matching DiT, 44 kHz VAE
    # decoder and BigVGAN v2 vocoder.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/mmaudio_kernels.cu
    # Native XLM-R bidirectional encoder: host orchestration in xlmr.cpp
    # (unconditional) + CUDA host .cpp (excluded from the model glob) and
    # device kernels for the GPU forward.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/xlmr_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/xlmr_kernels.cu
    # XLM-R multi-head classification LoRA training: host orchestration .cpp
    # (excluded from the model glob) + backward/elementwise kernels.
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/classify_train_cuda.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/classify_train_kernels.cu
    # The device-resident recurrent state: host orchestration over the CUDA scan
    # kernel (compiled by g++, C++23; only the kernel itself is a .cu).
    ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/gdn_state_dev.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/sonic_cuda_backend.cpp)
  # ggml-derived MMQ at upstream build parity (step 9): llama.cpp compiles
  # ggml-cuda/mmq.cu with -use_fast_math -extended-lambda. The arch already
  # matches (both trees emit sm_86 cubins) and the standard stays C++20 for
  # SonicBoom sources. Per-source options are the finest granularity available:
  # the derived MMQ kernels are header-only (mmq.cuh) and this TU
  # is the one that instantiates them, but it also carries SonicBoom's q8_1
  # quantization, rms_norm_quantize_q8_1, gemv and dense-GEMM code.
  #
  # -use_fast_math is NOT applied: step 8 measured it as codegen-neutral for
  # every Type/J here, and with it this TU's q8_1 scale/quantization math
  # changes low bits -- the out-of-tree test_cuda_quant's "q8_1 batched matches
  # integer CPU reference" (Q6_K, rel err 9.4e-4 / 2.9e-2), the out-of-tree
  # test_glue_codegen's
  # byte-identical rms_norm_quantize_q8_1 check against this TU's reference,
  # and the Qwen greedy streams versus their goldens all fail. The numerics
  # rule (tokens bit-identical) outranks flag parity. -extended-lambda has no
  # effect on this TU (no device lambdas in the derived tree) and is kept for
  # the upstream command line.
  #
  # The parity that matters is upstream's __launch_bounds__(256, 1), which
  # lets ptxas use 254 registers for Q3_K J=128 instead of 202 (exactly
  # llama.cpp's allocation; measured with cuobjdump). It lives in
  # mmq.cuh, next to the kernel it constrains.
  #
  # The new upstream-MMQ TU mirrors upstream's command line for the imported
  # kernels (-extended-lambda), but not -use_fast_math: this path is unused for
  # now, and fast math would change the quantization numerics relative to the
  # reference build in ways this step does not need to validate.
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/cuda_quant_matmul.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/quant/mmq_upstream.cu
    PROPERTIES COMPILE_OPTIONS "-extended-lambda")

  # boom_fattn's runtime JIT compiles the same device code the AOT translation
  # unit includes, so src/nn/boom_fattn_device.cuh is embedded verbatim as a
  # string here and handed to NVRTC. Reading it at configure time and listing it
  # as a configure dependency is what keeps the two from drifting: editing the
  # header regenerates the string on the next build.
  set(_boom_fattn_device
      "${CMAKE_CURRENT_SOURCE_DIR}/src/nn/boom_fattn_device.cuh")
  set(_boom_fattn_src_inc
      "${CMAKE_CURRENT_BINARY_DIR}/fattn_device_src.inc")
  file(READ "${_boom_fattn_device}" _boom_fattn_device_text)
  file(WRITE "${_boom_fattn_src_inc}"
       "// Generated from src/nn/boom_fattn_device.cuh by CMake. Do not edit.\n"
       "static const char kFattnDeviceSource[] = R\"BOOM_FATTN_SRC(\n")
  file(APPEND "${_boom_fattn_src_inc}" "${_boom_fattn_device_text}")
  file(APPEND "${_boom_fattn_src_inc}" ")BOOM_FATTN_SRC\";\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${_boom_fattn_device}")
  target_include_directories(sonicboom PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

  # NVRTC searches no system path: the CUDA headers (<cuda_fp16.h>) have to be
  # passed explicitly, and the directory is a property of the toolkit this
  # library was built against. The JIT also probes the usual locations at
  # runtime, so a program run against a differently installed toolkit still
  # finds them.
  set(_boom_fattn_cuda_includes "")
  foreach(_boom_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(_boom_inc)
      if(_boom_fattn_cuda_includes)
        string(APPEND _boom_fattn_cuda_includes ":${_boom_inc}")
      else()
        set(_boom_fattn_cuda_includes "${_boom_inc}")
      endif()
    endif()
  endforeach()
  target_compile_definitions(sonicboom PRIVATE
    SONICBOOM_VERSION_STRING="${PROJECT_VERSION}"
    FATTN_JIT_CUDA_INCLUDE="${_boom_fattn_cuda_includes}")
endif()

# Vulkan backend stub (Step 3): pure C++23, no Vulkan loader. OFF by default;
# building with SONICBOOM_USE_VULKAN=ON compiles the zero-kernel scaffold that
# backend authors use as a template (see docs/backend-author-guide.md).
if(SONICBOOM_USE_VULKAN)
  find_package(Vulkan REQUIRED)
  find_program(GLSLC_EXE glslc REQUIRED)

  set(SONICBOOM_VK_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders)
  file(GLOB SONICBOOM_VK_SHADERS CONFIGURE_DEPENDS
    ${SONICBOOM_VK_SHADER_DIR}/*.comp)
  file(GLOB SONICBOOM_VK_SHADER_INCLUDES CONFIGURE_DEPENDS
    ${SONICBOOM_VK_SHADER_DIR}/*.glsl)
  set(SONICBOOM_VK_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set(SONICBOOM_VK_SHADERS_HEADER
    ${SONICBOOM_VK_GEN_DIR}/vk_shaders_gen.h)
  set(SONICBOOM_VK_EMBED_SCRIPT
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_vulkan_shaders.cmake)

  add_custom_command(
    OUTPUT ${SONICBOOM_VK_SHADERS_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SONICBOOM_VK_GEN_DIR}
    COMMAND ${CMAKE_COMMAND}
      -DGLSLC_EXE=${GLSLC_EXE}
      -DSHADER_DIR=${SONICBOOM_VK_SHADER_DIR}
      -DOUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/vk_shaders
      -DOUTPUT_HEADER=${SONICBOOM_VK_SHADERS_HEADER}
      -P ${SONICBOOM_VK_EMBED_SCRIPT}
    DEPENDS ${SONICBOOM_VK_SHADERS} ${SONICBOOM_VK_SHADER_INCLUDES} ${SONICBOOM_VK_EMBED_SCRIPT}
    COMMENT "Compiling and embedding Vulkan GLSL compute shaders"
    VERBATIM)
  add_custom_target(sonicboom_vk_shaders DEPENDS ${SONICBOOM_VK_SHADERS_HEADER})

  file(GLOB SONICBOOM_VK_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/*.cpp)
  add_library(sonicboom_vulkan STATIC
    ${SONICBOOM_VK_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/planner/vulkan_backend.cpp
    ${SONICBOOM_VK_SHADERS_HEADER})
  add_dependencies(sonicboom_vulkan sonicboom_vk_shaders)
  set_target_properties(sonicboom_vulkan PROPERTIES POSITION_INDEPENDENT_CODE ON)
  sonicboom_sanitize(sonicboom_vulkan)
  target_compile_definitions(sonicboom_vulkan PRIVATE SONICBOOM_USE_VULKAN=1)
  if(SONICBOOM_EMBEDDED_RUNTIME)
    target_compile_definitions(sonicboom_vulkan PRIVATE
      SONICBOOM_EMBEDDED_RUNTIME=1)
  endif()
  target_include_directories(sonicboom_vulkan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan
    ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
    ${SONICBOOM_VK_GEN_DIR})
  target_link_libraries(sonicboom_vulkan PRIVATE Vulkan::Vulkan)
  target_link_libraries(sonicboom PRIVATE sonicboom_vulkan)
endif()

# The core itself now only touches MLIR through MLIRContext (the Blade → Boom
# and Boom → graph passes live in sonicboom_compiler, linked below with their
# own dialect/pass dependencies). MLIRIR provides MLIRContext and the builtin
# dialect; its transitive MLIRSupport/LLVMSupport come via the official
# dependency graph. Linked PRIVATE so MLIR types never leak into Layer 2 public
# headers.
#
# The installed MLIR targets export only INTERFACE_LINK_LIBRARIES (no
# INTERFACE_INCLUDE_DIRECTORIES), so the include path must be added explicitly
# (this mirrors mlir/examples/standalone, which uses ${MLIR_INCLUDE_DIRS}).
# ${MLIR_INCLUDE_DIRS} = <install-prefix>/include, covering both mlir/ and llvm/.
#
# MLIR is required (root CMakeLists.txt), so this is unconditional except for
# the embedded runtime, which has no host compiler at all.
if(NOT SONICBOOM_EMBEDDED_RUNTIME)
  target_link_libraries(sonicboom PRIVATE MLIRIR)
  target_include_directories(sonicboom PRIVATE ${MLIR_INCLUDE_DIRS})

  # The compiler library: the Boom MLIR dialect and the Boom IR passes
  # (core/compiler/). A separate static library, linked into the runtime because
  # the Boom IR rewrite pipeline is the runtime's only rewrite path
  # (<sonicboom/compiler/BoomPasses.h>, run by the plan emitter). PRIVATE, like
  # MLIR itself — the passes are
  # behind Layer 2, and no MLIR type reaches a public header.
  add_subdirectory(compiler)
  target_link_libraries(sonicboom PRIVATE sonicboom_compiler)
endif()

# The published artifact of `cmake --install': the shared library the Guile
# binding, the C API consumers and `boom' load.
install(TARGETS sonicboom LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
