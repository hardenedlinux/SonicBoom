# M2 Layer 2 boundary and published-contract tests (manifest M2 §tests). They
# include only <sonicboom/...> headers and link libsonicboom.so (the SHARED
# core library). The engine-internal regression suites (kernels, codegen,
# tuning/dispatch, planner internals, speculative decoding) live outside this
# repository; when a developer sets SONICBOOM_PRIVATE_TESTS_DIR they build and
# register into the same run (bottom of this file).
#
# Every suite is both built (add_executable) and registered with CTest so a
# single `ctest` run exercises the whole C++ suite next to the Guile suites.

# SONICBOOM_SANITIZE: every target in this directory (including the optional
# private suites added at the bottom) is SonicBoom-owned test code, so the whole
# directory takes the flags. Each executable must carry the sanitizer runtime:
# it loads the instrumented libsonicboom.so.
# Several suites express their checks with assert(); a Release configuration
# defines NDEBUG globally, which compiles every one of those checks away and
# leaves the suite passing without testing anything (the assert-only locals
# then draw -Wunused warnings). Test code keeps assertions in every
# configuration: target/directory compile options follow the global -DNDEBUG
# on the command line, so -UNDEBUG restores them.
add_compile_options(-UNDEBUG)

# Every suite that links the compiler archive also links libsonicboom.so ahead
# of it, and the library no longer re-exports the archive's symbols
# (--exclude-libs at the library link). An --as-needed link would therefore
# drop libsonicboom.so before the archive's references to it are seen; the
# suites also load the library at runtime, so it is always kept.
add_link_options(-Wl,--no-as-needed)

if(SONICBOOM_SANITIZE)
  # SONICBOOM_SANITIZE_COMPILE_EXTRA carries -fno-sanitize=vptr for the
  # address;undefined build (no RTTI in MLIR; root CMakeLists.txt explains).
  add_compile_options(${SONICBOOM_SANITIZE_FLAGS}
                      ${SONICBOOM_SANITIZE_COMPILE_EXTRA}
                      -fno-omit-frame-pointer)
  add_link_options(${SONICBOOM_SANITIZE_FLAGS})
endif()

# Test data (fixtures, goldens, bench inputs) lives with the private suites:
# SONICBOOM_PRIVATE_TESTS_DIR/data. The public tree carries none. Tests that
# read it take this definition and skip (exit 77) when it is unset or the file
# is absent, so a public-only checkout still configures and passes.
set(BOOM_PRIVATE_DATA_DIR "")
if(SONICBOOM_PRIVATE_TESTS_DIR)
  set(BOOM_PRIVATE_DATA_DIR "${SONICBOOM_PRIVATE_TESTS_DIR}/data")
endif()

# Register a C++ suite with CTest. The suites load libsonicboom.so at runtime,
# so the loader path must include its directory; the executable path is resolved
# through a generator expression so it stays valid across build configurations.
#
# A suite that links the CUDA runtime directly (test_fattn_fa2 launches the
# prefill kernel from a .cu translation unit) also needs libcudart.so.<major> at
# load time. In a toolkit-only CUDA install (nvcc named on the configure line,
# nothing on the system linker path) that library lives in the toolkit's own lib
# directory, which a command-line LD_LIBRARY_PATH would hide. It is therefore
# part of the loader path the test is launched with, from the test environment:
# the toolkit the build used, then the build's library directory, then anything
# the caller already had.
function(boom_add_cpp_test name)
  set(_boom_test_ld "$<TARGET_FILE_DIR:sonicboom>")
  if(SONICBOOM_USE_CUDA AND CUDAToolkit_LIBRARY_DIR)
    string(PREPEND _boom_test_ld "${CUDAToolkit_LIBRARY_DIR}:")
  endif()
  if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND _boom_test_ld ":$ENV{LD_LIBRARY_PATH}")
  endif()
  add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
  # Cost label, one per test (docs/testing.md): quick = no large model,
  # model = loads a test model, long = over five minutes. The model and long
  # suites override this below. Every test also carries the execution label
  # `cpu` by default; a suite that creates a CUDA context is moved to `gpu`
  # with boom_mark_gpu(). The closing gate runs all non-model/non-long `cpu`
  # tests in parallel and every `gpu` test serially.
  set_tests_properties(${name} PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${_boom_test_ld}" LABELS "quick;cpu")
endfunction()

# Move suites to the `gpu` execution label. Call it after the suite's cost
# label is final (LABELS replaces a test's whole label list, so the mark is
# appended instead of set). Every test that holds RESOURCE_LOCK gpu_vram is a
# gpu test by construction; a device suite that cannot take the lock keys its
# serialization on this label instead.
function(boom_mark_gpu)
  foreach(t IN LISTS ARGN)
    if(TEST ${t})
      set_property(TEST ${t} APPEND PROPERTY LABELS gpu)
      get_property(_l TEST ${t} PROPERTY LABELS)
      list(REMOVE_ITEM _l cpu)
      set_property(TEST ${t} PROPERTY LABELS "${_l}")
    endif()
  endforeach()
endfunction()

foreach(test_name IN ITEMS test_schema test_value test_operator test_backend test_tensor test_s_expr test_s_expr_exec test_native_ops test_autograd test_gguf test_dequant test_nn test_gemma4 test_qwen2_config test_vocab test_clip_grad_norm test_safetensors test_grammar test_sampling test_png test_image_io test_tune_fingerprint test_gated_attention test_gguf_quant)
  add_executable(${test_name} ${test_name}.cpp)
  target_link_libraries(${test_name} PRIVATE sonicboom)
  boom_add_cpp_test(${test_name})
endforeach()

# The `.def` conformance suite reads its corpus and the reference parser from
# the source tree and needs no model or GPU: a quick, CPU-only test.
# MoE staging-ring sizing policy (Round 33 Part 2a): env precedence, L3 sysfs
# parsing, clamp/alignment and fallback. Header-only policy, CPU-only.
add_executable(test_expert_stage_ring test_expert_stage_ring.cpp)
target_link_libraries(test_expert_stage_ring PRIVATE sonicboom)
boom_add_cpp_test(test_expert_stage_ring)

# Expert pool sizing policy (Round 34 Part 1a): INIT_FRAC parsing, 64-slot
# alignment and clamping. Header-only policy, CPU-only.
add_executable(test_expert_pool_policy test_expert_pool_policy.cpp)
target_link_libraries(test_expert_pool_policy PRIVATE sonicboom)
boom_add_cpp_test(test_expert_pool_policy)

# Device-memory budget planner: 24 GB / 17.28 GiB resident experts / pp32768
# headroom and chunk bounding (issue #8). CPU-only.
add_executable(test_memory_budget test_memory_budget.cpp)
target_link_libraries(test_memory_budget PRIVATE sonicboom)
boom_add_cpp_test(test_memory_budget)

add_executable(test_model_def test_model_def.cpp)
target_link_libraries(test_model_def PRIVATE sonicboom)
target_compile_definitions(test_model_def PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_model_def)

# Numeric checks for the generic conv2d, conv_transpose2d and gdn_recurrence
# `.def` operators: CPU via the C ABI, plus CUDA device-graph execution and
# BF16/F32 safetensors weight binding when the build has CUDA.
add_executable(test_model_def_ops test_model_def_ops.cpp)
target_link_libraries(test_model_def_ops PRIVATE sonicboom)
boom_add_cpp_test(test_model_def_ops)

# The LLM `.def` conformance suite (docs/model-definitions.md, "LLM model
# definitions"): the corpus under tests/data/def-conformance/llm always runs;
# the recipe-identity check against the C++ path runs when the Qwen3.6
# checkpoint is configured through the environment at run time, and the suite
# reports a skip otherwise.
add_executable(test_llm_def test_llm_def.cpp)
target_link_libraries(test_llm_def PRIVATE sonicboom)
target_compile_definitions(test_llm_def PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_llm_def)
set_tests_properties(test_llm_def PROPERTIES
  SKIP_RETURN_CODE 77 LABELS model)

# test_clip_grad_norm exercises the fused device kernels directly when the
# library was built with CUDA (the internal kernel header is CUDA-only).
if(SONICBOOM_USE_CUDA)
  target_compile_definitions(test_clip_grad_norm PRIVATE BOOM_TEST_CUDA=1)
  set_tests_properties(test_clip_grad_norm PROPERTIES RESOURCE_LOCK gpu_vram)
  # The same arrangement for test_nn: its sigmoid check also runs the internal
  # device kernel (core/src/nn/cuda_resident.h) when the build has CUDA.
  target_compile_definitions(test_nn PRIVATE BOOM_TEST_CUDA=1)
  target_link_libraries(test_nn PRIVATE CUDA::cudart)
  set_tests_properties(test_nn PROPERTIES RESOURCE_LOCK gpu_vram)
  target_compile_definitions(test_model_def_ops PRIVATE BOOM_TEST_CUDA=1)
  set_tests_properties(test_model_def_ops PROPERTIES RESOURCE_LOCK gpu_vram)
endif()

# The host-only tests that read a real GGUF (dequantization diff, model load,
# config header, tokenizer) are correctness goldens over a multi-GB file,
# several seconds each and skipped only when the GGUF is absent. They are
# `model` tests, as is test_gguf above. Each needs the repository root to
# locate models/.
foreach(test_name IN ITEMS test_dequant test_gemma4 test_qwen2_config test_vocab)
  target_compile_definitions(${test_name} PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
endforeach()
set_tests_properties(test_gguf test_dequant test_gemma4 test_qwen2_config
                     test_vocab
  PROPERTIES LABELS model)

# Gated DeltaNet backward host ops (conv1d_bwd, l2norm_bwd, gdn_recurrence_bwd)
# and a single-layer GDN block: finite-difference gradient checks on the CPU
# host references. Device-free, so it runs in every build.
add_executable(test_gdn_backward test_gdn_backward.cpp)
target_link_libraries(test_gdn_backward PRIVATE sonicboom)
boom_add_cpp_test(test_gdn_backward)

# Real GPU closed-loop test of the backward ops (matmul, softmax,
# cross-entropy): device kernels vs an independent fp64 reference, plus
# finite-difference gradient checks. Only built when the CUDA build is enabled;
# at runtime it skips cleanly (exit 0) when no CUDA device is present.
if(SONICBOOM_USE_CUDA)
  add_executable(test_backward_ops test_backward_ops.cpp)
  target_link_libraries(test_backward_ops PRIVATE sonicboom)
  boom_add_cpp_test(test_backward_ops)
  set_tests_properties(test_backward_ops PROPERTIES RESOURCE_LOCK gpu_vram)
endif()

# The d128/GQA-7 prefill attention must be a function of the K/V rows it may
# read: filling the cache tail, the batch-owned cache positions and the batch/Q
# pad with NaN or a large value must leave the output byte-identical. Runs both
# prefill families (row-owning FA2 and query-resident staged) over all three
# cache dtypes. Model-free; needs only a CUDA device.
if(SONICBOOM_USE_CUDA)
  add_executable(test_fattn_poison test_fattn_poison.cpp)
  target_link_libraries(test_fattn_poison PRIVATE sonicboom CUDA::cudart)
  boom_add_cpp_test(test_fattn_poison)
  set_tests_properties(test_fattn_poison PROPERTIES RESOURCE_LOCK gpu_vram)
endif()

# Static execution planner persistence test. It includes only
# <sonicboom/planner/...> + <sonicboom/sx/...> public headers.
add_executable(test_persistence test_persistence.cpp)
target_link_libraries(test_persistence PRIVATE sonicboom)
boom_add_cpp_test(test_persistence)

# test_e2e_load is the independent-inference half of the Guile → C++ loop. It
# takes a required <artifact-dir> argument and is driven by the `guile-cpp-e2e`
# orchestration (bindings/guile), so it is built but not registered as a
# standalone CTest entry.
add_executable(test_e2e_load test_e2e_load.cpp)
target_link_libraries(test_e2e_load PRIVATE sonicboom)

# Integration tests: parse the frozen ResNet-18 S-Expr v0.1 example document.
# They need the repository root to locate the example file at build/run time.
foreach(test_name IN ITEMS test_s_expr_resnet18 test_s_expr_resnet18_exec test_onnx_import_resnet18_exec)
  add_executable(${test_name} ${test_name}.cpp)
  target_link_libraries(${test_name} PRIVATE sonicboom)
  target_compile_definitions(${test_name} PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}"
    SONICBOOM_PRIVATE_DATA_DIR="${BOOM_PRIVATE_DATA_DIR}"
    SONICBOOM_IMPORT_DIR="${CMAKE_BINARY_DIR}/import")
  boom_add_cpp_test(${test_name})
endforeach()

# The two end-to-end ResNet-18 tests run over generated artifacts (the weight /
# input / reference sidecars and the importer's output, all under
# <build>/import/), none of which is committed or written into the source tree.
# A setup fixture generates them from models/resnet18.onnx before either test
# starts, so a fresh checkout passes under a plain `ctest`; the tests keep their
# exit-77 path for the case where the (external) model store is unavailable.
find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_EXECUTABLE)
  set(Python3_EXECUTABLE python3)
endif()

# SBOM generator/verifier unit test (stdlib-only Python; builds mock staged
# packages with the host C compiler; no model or GPU needed).
add_test(NAME test_sbom
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_sbom.py
                 --cc ${CMAKE_C_COMPILER} --readelf readelf)
set_tests_properties(test_sbom PROPERTIES LABELS "quick;cpu")
set(BOOM_RESNET18_PYTHON "${CMAKE_SOURCE_DIR}/models/.venv/bin/python")
if(NOT EXISTS "${BOOM_RESNET18_PYTHON}")
  set(BOOM_RESNET18_PYTHON "${Python3_EXECUTABLE}")
endif()
add_test(NAME resnet18_artifacts
         COMMAND ${CMAKE_COMMAND} -E env
                 "SONICBOOM_PRIVATE_DATA_DIR=${BOOM_PRIVATE_DATA_DIR}"
                 ${CMAKE_CURRENT_SOURCE_DIR}/gen_resnet18_artifacts.sh
                 "${CMAKE_SOURCE_DIR}" "${BOOM_RESNET18_PYTHON}"
                 "${CMAKE_BINARY_DIR}/import")
set_tests_properties(resnet18_artifacts PROPERTIES
  SKIP_RETURN_CODE 77 LABELS quick
  FIXTURES_SETUP resnet18_artifacts)
set_tests_properties(
  test_s_expr_resnet18_exec test_onnx_import_resnet18_exec
  PROPERTIES
    SKIP_RETURN_CODE 77
    FIXTURES_REQUIRED resnet18_artifacts)
# The parse-only test needs the private fixture but no generated sidecars.
set_tests_properties(test_s_expr_resnet18 PROPERTIES SKIP_RETURN_CODE 77)

# C ABI test, compiled as C to prove <sonicboom/capi.h> is a genuine C header
# and libsonicboom.so exports its entry points with C linkage. Links libm for
# fabsf.
add_executable(test_capi test_capi.c)
target_link_libraries(test_capi PRIVATE sonicboom m)
boom_add_cpp_test(test_capi)
set_tests_properties(test_capi PROPERTIES LABELS model)

# Multi-input / multi-output C ABI: one graph returning both a+b and a*b,
# driven through boom_run_multi and the per-index introspection.
add_executable(test_capi_multi test_capi_multi.c)
target_link_libraries(test_capi_multi PRIVATE sonicboom m)
boom_add_cpp_test(test_capi_multi)

add_executable(test_capi_parameter_view test_capi_parameter_view.c)
target_link_libraries(test_capi_parameter_view PRIVATE sonicboom)
boom_add_cpp_test(test_capi_parameter_view)

# Deferred (:bound) parameters: compile without bytes, the binding contract,
# per-executable binding state, and reuse through parameter views.
add_executable(test_capi_binding test_capi_binding.c)
target_link_libraries(test_capi_binding PRIVATE sonicboom)
boom_add_cpp_test(test_capi_binding)

# Seeded sampling through the C ABI (Qwen2.5-7B, CUDA): determinism, seed
# sensitivity, prefix-reuse identity, the greedy golden and grammar+sampling.
# Skips cleanly (exit 77) without the model, the golden or a CUDA device.
if(SONICBOOM_USE_CUDA)
  add_executable(test_capi_sampling test_capi_sampling.c)
  target_link_libraries(test_capi_sampling PRIVATE sonicboom m CUDA::cudart)
  target_compile_definitions(test_capi_sampling PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}"
    SONICBOOM_PRIVATE_DATA_DIR="${BOOM_PRIVATE_DATA_DIR}")
  boom_add_cpp_test(test_capi_sampling)
  # The token goldens are recorded under canonical numerics: the tuner's
  # arithmetic-bearing picks are fixed, so a rebuild (and an empty tune
  # directory) does not move the stream.
  set_tests_properties(test_capi_sampling PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model
    ENVIRONMENT "SONICBOOM_TUNE=canonical")

  # Batched token delivery (Qwen2.5-7B, CUDA): a session's token batch
  # callback receives the same tokens as the per-token callback, in the same
  # order; a per-token cb beside it is a binding error; clearing it restores
  # the per-token path. Skips (77) without the model or a CUDA device.
  add_executable(test_capi_token_batch test_capi_token_batch.c)
  target_link_libraries(test_capi_token_batch PRIVATE sonicboom m CUDA::cudart)
  target_compile_definitions(test_capi_token_batch PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_capi_token_batch)
  set_tests_properties(test_capi_token_batch PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# Image generation through the C ABI (MOSS-Image, CUDA, 512x512, 4 steps): the
# pixels match `sb-moss sample` under the same settings, the same request is
# deterministic, image 0 of a batch equals the single image, and a cancelling
# progress callback returns BOOM_ERR_CANCELLED. The sb-moss reference is the
# out-of-tree tool built by tools/build_sb_moss.sh; the test skips (77) when it
# or the model is absent.
if(SONICBOOM_USE_CUDA)
  add_executable(test_capi_image test_capi_image.c)
  target_link_libraries(test_capi_image PRIVATE sonicboom m CUDA::cudart)
  target_compile_definitions(test_capi_image PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}"
    BOOM_MOSS_BIN="${CMAKE_SOURCE_DIR}/tools/sb-moss")
  boom_add_cpp_test(test_capi_image)
  set_tests_properties(test_capi_image PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

  # Qwen3-TTS native backend (Qwen3-TTS-12Hz-1.7B-CustomVoice, CUDA): metadata
  # detection, load, deterministic 24 kHz WAV synthesis and segments-file
  # parity. Skips (77) without the model.
  add_executable(test_qwen3_tts test_qwen3_tts.cpp)
  target_link_libraries(test_qwen3_tts PRIVATE sonicboom)
  target_compile_definitions(test_qwen3_tts PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_qwen3_tts)
  set_tests_properties(test_qwen3_tts PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

  # Ming-3.0-TTS native backend (Ming-3.0-tts-0.5B, CUDA): metadata detection,
  # load, deterministic 44.1 kHz WAV synthesis and segments-file parity.
  # Skips (77) without the model.
  add_executable(test_ming_tts test_ming_tts.cpp)
  target_link_libraries(test_ming_tts PRIVATE sonicboom)
  target_compile_definitions(test_ming_tts PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_ming_tts)
  set_tests_properties(test_ming_tts PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# Unloading a model must return its pinned GGUF expert ranges: the expert pool
# that owns them is dropped before the weights mapping goes, so VmLck returns
# to its pre-load value and a following model still decodes. Loads Qwen3.6,
# decodes and unloads it, checks VmLck within 1 MiB, then decodes 16 tokens on
# Qwen2.5-7B. Skips (77) without a CUDA device or either model file.
if(SONICBOOM_USE_CUDA)
  add_executable(test_capi_expert_unpin test_capi_expert_unpin.c)
  target_link_libraries(test_capi_expert_unpin PRIVATE sonicboom m
                                                      CUDA::cudart)
  target_compile_definitions(test_capi_expert_unpin PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_capi_expert_unpin)
  set_tests_properties(test_capi_expert_unpin PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

  # Nonzero-temperature sampled decode on a recurrent + MoE model (Qwen3.6,
  # qwen35moe, CUDA): the full 64-token budget is emitted, the same seed
  # reproduces the stream token for token, and greedy stays deterministic.
  # Skips (77) without a CUDA device or the model file.
  add_executable(test_capi_sampling_moe test_capi_sampling_moe.c)
  target_link_libraries(test_capi_sampling_moe PRIVATE sonicboom m
                                                        CUDA::cudart)
  target_compile_definitions(test_capi_sampling_moe PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_capi_sampling_moe)
  set_tests_properties(test_capi_sampling_moe PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# The per-task cycle a local assistant (Khala) runs: load, session, prefill,
# decode, free-session, unload — twice — with VmRSS/VmLck/free-VRAM back at the
# pre-load floor after each unload. Also pins strict unload refusal with a live
# session, idempotent unload/free, the stale-handle error, and a cancelled
# decode followed by a new cycle. Skips (77) without a CUDA device or a model.
if(SONICBOOM_USE_CUDA)
  add_executable(test_capi_unload_lifecycle test_capi_unload_lifecycle.c)
  target_link_libraries(test_capi_unload_lifecycle PRIVATE sonicboom m
                                                          CUDA::cudart)
  target_compile_definitions(test_capi_unload_lifecycle PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_capi_unload_lifecycle)
  set_tests_properties(test_capi_unload_lifecycle PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# The published inference guarantees (determinism, prefix reuse, KV-capacity
# independence, speculative-decoding identity) on Qwen2.5-7B and Gemma 4 E4B,
# greedy, with the decode chunk pinned. Skips (77) without a CUDA device or the
# model GGUFs; one process per (model, check) keeps the device pools bounded.
if(SONICBOOM_USE_CUDA)
  add_executable(test_guarantees test_guarantees.cpp)
  target_link_libraries(test_guarantees PRIVATE sonicboom m CUDA::cudart)
  target_compile_definitions(test_guarantees PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_guarantees)
  # Its token goldens are canonical numerics (see test_capi_sampling).
  set_tests_properties(test_guarantees PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model
    ENVIRONMENT "SONICBOOM_TUNE=canonical")
endif()

# A 32768-token prefill on a session whose decode runtimes are already warm
# (Qwen2.5-7B, CUDA, default speculation mode). The load-time verify-set warm-up
# must leave enough device memory for the prefill's own segments; this was the
# pp32768 "out of memory under the embedding node" failure. Skips (77) without a
# CUDA device or the model GGUF.
if(SONICBOOM_USE_CUDA)
  add_executable(test_prefill_large_ctx test_prefill_large_ctx.cpp)
  target_link_libraries(test_prefill_large_ctx PRIVATE sonicboom m
                                                        CUDA::cudart)
  target_compile_definitions(test_prefill_large_ctx PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_prefill_large_ctx)
  set_tests_properties(test_prefill_large_ctx PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# Plan recording smoke: the four model/mode cases recorded twice each in one
# process are identical, and no CUDA error survives a recording. The
# recordings themselves (device lines, kernel geometry, dispatch decisions) and
# the pinned tune table they were recorded against are engine internals: their
# byte-exact goldens live in the private tree's test data, not here. Skips (77)
# without a CUDA device or the model GGUFs.
if(SONICBOOM_USE_CUDA)
  add_executable(test_plan_record_smoke test_plan_record_smoke.cpp)
  target_link_libraries(test_plan_record_smoke PRIVATE sonicboom m
                                                       CUDA::cudart)
  target_compile_definitions(test_plan_record_smoke PRIVATE
    SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  boom_add_cpp_test(test_plan_record_smoke)
  set_tests_properties(test_plan_record_smoke PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model
    ENVIRONMENT "SONICBOOM_TUNE=canonical")

  # Non-causal tensor-core full attention (head_dim 128): correctness vs the
  # scalar reference over square/cross shapes and tails, bitwise determinism,
  # and a microbenchmark table against the scalar kernel and full-attn class.
  add_executable(test_boom_fattn_full test_boom_fattn_full.cpp)
  target_link_libraries(test_boom_fattn_full PRIVATE sonicboom CUDA::cudart)
  boom_add_cpp_test(test_boom_fattn_full)
  set_tests_properties(test_boom_fattn_full PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

  # Wan2.2 DiT CUDA parity: synthetic F32 checkpoint; CPU reference vs CLO and
  # hand-written routes, Q8_0 and Q4_K, weight cache, device release.
  add_executable(test_wan_dit_cuda test_wan_dit_cuda.cpp)
  target_link_libraries(test_wan_dit_cuda PRIVATE sonicboom)
  boom_add_cpp_test(test_wan_dit_cuda)
  set_tests_properties(test_wan_dit_cuda PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

  # Wan2.2 causal 3D VAE CUDA parity: synthetic tiny weights, CPU reference
  # vs fp16 CUDA (untiled + tiled), encode parity, lifecycle, 480p/720p peak.
  add_executable(test_wan_vae_cuda test_wan_vae_cuda.cpp)
  target_link_libraries(test_wan_vae_cuda PRIVATE sonicboom)
  boom_add_cpp_test(test_wan_vae_cuda)
  set_tests_properties(test_wan_vae_cuda PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)
endif()

# R2: SonicBoomParam + fused AdamW through the C ABI, 10 steps against an
# independent double-precision reference (max-abs <= 1e-6).
add_executable(test_adamw test_adamw.cpp)
target_link_libraries(test_adamw PRIVATE sonicboom)
boom_add_cpp_test(test_adamw)

# R7: named parameter checkpoints through the C ABI. save → load is bit-exact
# and load order independent; malformed files and name/shape mismatches are
# rejected without touching any target.
add_executable(test_checkpoint test_checkpoint.cpp)
target_link_libraries(test_checkpoint PRIVATE sonicboom)
boom_add_cpp_test(test_checkpoint)

# Wan2.2 DiT CPU reference: synthetic F32 sharded checkpoint, forward output,
# context and first-block tokens against float64 goldens, determinism.
add_executable(test_wan_dit test_wan_dit.cpp)
target_link_libraries(test_wan_dit PRIVATE sonicboom)
boom_add_cpp_test(test_wan_dit)

add_executable(test_wan_lora test_wan_lora.cpp)
target_link_libraries(test_wan_lora PRIVATE sonicboom)
boom_add_cpp_test(test_wan_lora)
if(SONICBOOM_USE_CUDA)
  target_compile_definitions(test_wan_lora PRIVATE BOOM_TEST_CUDA=1)
endif()

add_executable(test_moss_lora test_moss_lora.cpp)
target_link_libraries(test_moss_lora PRIVATE sonicboom)
boom_add_cpp_test(test_moss_lora)
if(SONICBOOM_USE_CUDA)
  target_compile_definitions(test_moss_lora PRIVATE BOOM_TEST_CUDA=1)
endif()
set_tests_properties(test_moss_lora PROPERTIES RESOURCE_LOCK gpu_vram)

add_executable(test_moss_vae_encode test_moss_vae_encode.cpp)
target_link_libraries(test_moss_vae_encode PRIVATE sonicboom)
boom_add_cpp_test(test_moss_vae_encode)
set_tests_properties(test_moss_vae_encode PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

# Native BiRefNet_lite matting: CPU reference determinism, threshold
# semantics, CUDA/CPU agreement at 64x64 and the boom_matte_* C ABI.
add_executable(test_matte test_matte.cpp)
target_link_libraries(test_matte PRIVATE sonicboom)
target_compile_definitions(test_matte PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_matte)
set_tests_properties(test_matte PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

# Native MMAudio Foley synthesis: boom_foley_* C ABI contracts, deterministic
# T2A WAV output and a small synthetic V2A generation.
add_executable(test_foley test_foley.cpp)
target_link_libraries(test_foley PRIVATE sonicboom)
target_compile_definitions(test_foley PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_foley)
set_tests_properties(test_foley PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

# Native XLM-R bidirectional encoder + Unigram tokenizer (BAAI/bge-m3):
# tokenizer ids vs offline references, synthetic CPU/CUDA agreement, real
# Deterministic XLM-R classifier GGUF export without a template GGUF: tensor
# precision policy, fallbacks, companion files, repeat-export SHA-256 identity.
add_executable(test_gguf_classifier_quant test_gguf_classifier_quant.cpp)
target_link_libraries(test_gguf_classifier_quant PRIVATE sonicboom)
boom_add_cpp_test(test_gguf_classifier_quant)

# bge-m3 embeddings vs reference, repeat-run determinism.
# Quantized GGUF XLM-R classifier loading and native CPU/CUDA inference:
# q4_k_m/q5_k_m parity vs F32, repeat determinism, --no-quant-embed, VRAM
# release, and device-weight quantized matmul parity.
add_executable(test_xlmr_quant test_xlmr_quant.cpp)
target_link_libraries(test_xlmr_quant PRIVATE sonicboom)
if(SONICBOOM_USE_CUDA)
  target_compile_definitions(test_xlmr_quant PRIVATE SONICBOOM_USE_CUDA=1)
endif()
boom_add_cpp_test(test_xlmr_quant)
set_tests_properties(test_xlmr_quant PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

add_executable(test_xlmr_encoder test_xlmr_encoder.cpp)
target_link_libraries(test_xlmr_encoder PRIVATE sonicboom)
target_compile_definitions(test_xlmr_encoder PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_xlmr_encoder)
set_tests_properties(test_xlmr_encoder PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

# Multi-head XLM-R classification LoRA training: masked loss, calibration,
# offline merge, determinism, CUDA small model and bge-m3 512-token smoke.
add_executable(test_classify_train test_classify_train.cpp)
target_link_libraries(test_classify_train PRIVATE sonicboom)
target_compile_definitions(test_classify_train PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
if(SONICBOOM_USE_CUDA)
  target_compile_definitions(test_classify_train PRIVATE SONICBOOM_USE_CUDA=1)
endif()
boom_add_cpp_test(test_classify_train)
set_tests_properties(test_classify_train PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

# QLoRA fine-tuning of a quantized GGUF base model: tiny Q8_0 Qwen2 GGUF,
# forward/backward, loss trend, checkpoint determinism, resume and PEFT export.
add_executable(test_qlora test_qlora.cpp)
target_link_libraries(test_qlora PRIVATE sonicboom)
boom_add_cpp_test(test_qlora)
add_executable(test_liteca test_liteca.cpp)
target_link_libraries(test_liteca PRIVATE sonicboom)
boom_add_cpp_test(test_liteca)

# Generic multi-head XLM-R classification inference: CPU/CUDA tiny model
# format/top-k/embed/determinism and bge-m3 batch-32 smoke.
add_executable(test_classify test_classify.cpp)
target_link_libraries(test_classify PRIVATE sonicboom)
target_compile_definitions(test_classify PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_classify)
set_tests_properties(test_classify PROPERTIES
  SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram LABELS model)

add_executable(test_wan_vae test_wan_vae.cpp)
target_link_libraries(test_wan_vae PRIVATE sonicboom)
boom_add_cpp_test(test_wan_vae)

# Wan2.2-TI2V-5B pipeline: FlowUniPC schedule/solver properties, image
# preparation, and a synthetic DiT + VAE pipeline exercising sample/decode.
add_executable(test_wan_pipeline test_wan_pipeline.cpp)
target_link_libraries(test_wan_pipeline PRIVATE sonicboom)
boom_add_cpp_test(test_wan_pipeline)

# Boom IR dialect test: op registration against planner::OpKind, the generated
# assembly formats, the type verifiers. It links the compiler library
# (sonicboom_compiler), which is always built — MLIR is a required dependency
# (root CMakeLists.txt) — and it is a compiler-side test: nothing here runs Boom
# IR through the runtime.
# Round 63 Track 1: NVVM target PTX ISA version pinning per SM (sm_86 -> 7.8,
# sm_89/90 -> 8.0, sm_120 -> 8.7 LLVM 23 minimum) across the glue, dense GEMM,
# mmq_tc and attention code generators. CPU-only (no device needed).
add_executable(test_ptx_target test_ptx_target.cpp)
target_link_libraries(test_ptx_target PRIVATE sonicboom sonicboom_compiler
                                                  MLIRAsmParser)
boom_add_cpp_test(test_ptx_target)

# Round 63 Track 3: FuseGateUpActQuantPass (CLO Level 2) — the CLO pipeline
# fuses a gated FFN's shared projections with silu/gelu*up -> q8_1 quantize,
# with the ablation and pass-disable switches and the extra-reader guard.
# Compiler-side, CPU-only.
add_executable(test_fuse_gate_up_act_pass test_fuse_gate_up_act_pass.cpp)
target_link_libraries(test_fuse_gate_up_act_pass PRIVATE sonicboom
                      sonicboom_compiler MLIRAsmParser)
boom_add_cpp_test(test_fuse_gate_up_act_pass)

# Round 64 Track 2: FuseProjResidualNormPass (CLO Level 3) — the cross-layer
# projection + residual add + next RMS-norm + q8_1 quantize epilogue region,
# with the two-result wiring, excluded forms, ablation and pass-disable
# switches. Compiler-side, CPU-only.
add_executable(test_fuse_proj_residual_norm_pass
               test_fuse_proj_residual_norm_pass.cpp)
target_link_libraries(test_fuse_proj_residual_norm_pass PRIVATE sonicboom
                      sonicboom_compiler MLIRAsmParser)
boom_add_cpp_test(test_fuse_proj_residual_norm_pass)

# Round 64 Track 1: hardware CostModel decisions across 20/82/188-SM configs
# and the unified CodegenTarget over the PTX and SPIR-V glue generators.
add_executable(test_cost_model_codegen_target test_cost_model_codegen_target.cpp)
target_link_libraries(test_cost_model_codegen_target PRIVATE sonicboom
                      sonicboom_compiler MLIRAsmParser)
boom_add_cpp_test(test_cost_model_codegen_target)

# Round 63 Track 2/3 device kernels: the SM-aware WP=1/2/4 decode GEMV and the
# fused gate/up/activation/quantize mega-kernel against the unfused path.
if(SONICBOOM_USE_CUDA)
  add_executable(test_decode_gemv_wp test_decode_gemv_wp.cpp)
  target_link_libraries(test_decode_gemv_wp PRIVATE sonicboom CUDA::cudart)
  boom_add_cpp_test(test_decode_gemv_wp)
  set_tests_properties(test_decode_gemv_wp PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram)

  add_executable(test_soa128_gemv test_soa128_gemv.cpp)
  target_link_libraries(test_soa128_gemv PRIVATE sonicboom CUDA::cudart)
  boom_add_cpp_test(test_soa128_gemv)
  set_tests_properties(test_soa128_gemv PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram)

  add_executable(test_fuse_gate_up_act_cuda test_fuse_gate_up_act_cuda.cpp)
  target_link_libraries(test_fuse_gate_up_act_cuda PRIVATE sonicboom
                        CUDA::cudart)
  boom_add_cpp_test(test_fuse_gate_up_act_cuda)
  set_tests_properties(test_fuse_gate_up_act_cuda PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram)

  add_executable(test_fuse_proj_residual_norm_cuda
                 test_fuse_proj_residual_norm_cuda.cpp)
  target_link_libraries(test_fuse_proj_residual_norm_cuda PRIVATE sonicboom
                        CUDA::cudart)
  boom_add_cpp_test(test_fuse_proj_residual_norm_cuda)
  set_tests_properties(test_fuse_proj_residual_norm_cuda PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram)

  add_executable(test_decode_attn_coop_cuda test_decode_attn_coop_cuda.cpp)
  target_link_libraries(test_decode_attn_coop_cuda PRIVATE sonicboom
                        CUDA::cudart)
  boom_add_cpp_test(test_decode_attn_coop_cuda)
  set_tests_properties(test_decode_attn_coop_cuda PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu_vram)
endif()

add_executable(test_boom_dialect test_boom_dialect.cpp)
target_link_libraries(test_boom_dialect PRIVATE sonicboom sonicboom_compiler
                                             MLIRAsmParser)
boom_add_cpp_test(test_boom_dialect)

# Blade -> Boom IR lowering test (docs/boom-ir.md): the
# direct document lowering must build the same IR as
# graphToBoom(adapt_graph(doc)) for hand-written v0.1 documents, including
# parameters, external sidecars, every attribute kind and the q8_1 layout.
# Compiler-side and CPU-only: nothing here runs a plan.
add_executable(test_blade_to_boom test_blade_to_boom.cpp)
target_link_libraries(test_blade_to_boom PRIVATE sonicboom sonicboom_compiler
                                                    MLIRAsmParser)
boom_add_cpp_test(test_blade_to_boom)

# F2: the Boom data-flow analyses. Transfer functions on hand-checked
# intervals, the reduction-safety rows against the standard forward-error
# bounds, the dense-liveness comparison with the in-place marks, and the
# read-only gate. Compiler-side and CPU-only.
add_executable(test_boom_analysis test_boom_analysis.cpp)
target_link_libraries(test_boom_analysis PRIVATE sonicboom sonicboom_compiler
                                                     MLIRAsmParser)
boom_add_cpp_test(test_boom_analysis)

# Round 32 Part 1a: the unified CLO front half (demand pruning, demand/stage
# annotations, Training dead-node elimination) on a traced DeviceGraph-shaped
# unit, including the SONICBOOM_IR_PASS_DISABLE switch. Compiler-side, CPU-only.
add_executable(test_boom_clo_pipeline test_boom_clo_pipeline.cpp)
target_link_libraries(test_boom_clo_pipeline PRIVATE sonicboom sonicboom_compiler
                                                      MLIRAsmParser)
boom_add_cpp_test(test_boom_clo_pipeline)

# Round 33 Part 2b-1: ScheduleExpertOverlapPass moves the shared-expert chain
# between ExpertFetch and MoeExperts, preserves merge-Add operand order, and
# honours SONICBOOM_IR_PASS_DISABLE. Compiler-side, CPU-only.
add_executable(test_schedule_expert_overlap test_schedule_expert_overlap.cpp)
target_link_libraries(test_schedule_expert_overlap PRIVATE sonicboom
                                                            sonicboom_compiler
                                                            MLIRAsmParser)
boom_add_cpp_test(test_schedule_expert_overlap)

# Round 33 Part 3b-2: MOSS-Image DiT lowering into Boom IR (fused glue,
# shared QKV Quantize, BufferReusePass savings, pass-disable switches).
# Compiler-side, CPU-only.
add_executable(test_moss_dit_plan test_moss_dit_plan.cpp)
target_include_directories(test_moss_dit_plan PRIVATE
  ${CMAKE_SOURCE_DIR}/core/src/model)
target_link_libraries(test_moss_dit_plan PRIVATE sonicboom sonicboom_compiler
                                                   MLIRAsmParser)
boom_add_cpp_test(test_moss_dit_plan)

# Round 36 Part 2b: Wan2.2 DiT lowering into Boom IR (pre-fused Wan regions,
# shared QKV / context Quantize, buffer reuse, validation). CPU-only.
add_executable(test_wan_dit_plan test_wan_dit_plan.cpp)
target_include_directories(test_wan_dit_plan PRIVATE
  ${CMAKE_SOURCE_DIR}/core/src/model)
target_link_libraries(test_wan_dit_plan PRIVATE sonicboom sonicboom_compiler
                                                   MLIRAsmParser)
boom_add_cpp_test(test_wan_dit_plan)

# Graph -> Boom IR -> graph smoke test on the six model/mode cases: the
# emitter's graph comes back structurally identical (tensor table and every
# node field, in order), and therefore with the same model fingerprint. The
# conversion is a translation, not a transformation. Compiler-side and CPU-only;
# the byte-exact plan goldens live in the private tree's test data. Skips (77)
# when no model GGUF is found.
add_executable(test_boom_conversion_smoke test_boom_conversion_smoke.cpp)
target_link_libraries(test_boom_conversion_smoke PRIVATE sonicboom
                                                    sonicboom_compiler
                                                    MLIRAsmParser)
target_compile_definitions(test_boom_conversion_smoke PRIVATE
  SONICBOOM_SRC_DIR="${CMAKE_SOURCE_DIR}")
boom_add_cpp_test(test_boom_conversion_smoke)
# The graph's decode-attention geometry is a numerics-affecting choice: outside
# canonical mode, building a graph without a model-load resolution is reported
# as a [tune] BUG. The round trip is a structural property and takes the
# reference default.
set_tests_properties(test_boom_conversion_smoke PROPERTIES
  SKIP_RETURN_CODE 77 ENVIRONMENT "SONICBOOM_TUNE=canonical" LABELS model)

# The GPU tests run one at a time (RESOURCE_LOCK gpu_vram).
#
# The lock covers every test that allocates device memory. Two model tests at
# once do not fit on this device (8192 MiB): a test's peak allocation is sized
# against the memory that is free when it starts, and the second one's
# allocation then comes out of that, so whichever loses fails its own
# allocation. That is a nondeterministic failure no gate can live with, so the
# device tests are serialized. CPU-only tests stay parallel.
#
# Deliberately not locked: the tests that read a GGUF on the host without
# touching the device (test_gguf, test_dequant, test_gemma4, test_qwen2_config,
# test_vocab), and everything else in the suite.

# Vulkan compute shader parity and determinism tests (SONICBOOM_USE_VULKAN=ON).
# The suite links the static Vulkan runtime directly so it can drive each
# internally embedded shader, while CPU references come from libsonicboom.so.
# It skips (exit 77) when no Vulkan device is available.
add_executable(test_looped_transformer test_looped_transformer.cpp)
target_link_libraries(test_looped_transformer PRIVATE
  sonicboom sonicboom_compiler MLIRAsmParser)
boom_add_cpp_test(test_looped_transformer)
if(SONICBOOM_USE_CUDA OR SONICBOOM_USE_VULKAN)
  set_tests_properties(test_looped_transformer PROPERTIES
    RESOURCE_LOCK gpu_vram)
  boom_mark_gpu(test_looped_transformer)
endif()

add_executable(test_music_audio_decoder test_music_audio_decoder.cpp)
target_link_libraries(test_music_audio_decoder PRIVATE sonicboom)
boom_add_cpp_test(test_music_audio_decoder)
if(SONICBOOM_USE_CUDA OR SONICBOOM_USE_VULKAN)
  set_tests_properties(test_music_audio_decoder PROPERTIES
    RESOURCE_LOCK gpu_vram)
  boom_mark_gpu(test_music_audio_decoder)
endif()

add_executable(test_music_pipeline test_music_pipeline.cpp)
target_link_libraries(test_music_pipeline PRIVATE sonicboom)
boom_add_cpp_test(test_music_pipeline)
if(SONICBOOM_USE_CUDA OR SONICBOOM_USE_VULKAN)
  set_tests_properties(test_music_pipeline PROPERTIES
    RESOURCE_LOCK gpu_vram)
  boom_mark_gpu(test_music_pipeline)
endif()

if(SONICBOOM_USE_VULKAN)
  find_package(Vulkan REQUIRED)
  add_executable(test_vulkan_ops ${CMAKE_SOURCE_DIR}/tests/test_vulkan_ops.cpp)
  target_include_directories(test_vulkan_ops PRIVATE
    ${CMAKE_SOURCE_DIR}/core/src/vulkan
    ${CMAKE_SOURCE_DIR}/core/src
    ${CMAKE_BINARY_DIR}/core/generated)
  target_link_libraries(test_vulkan_ops PRIVATE sonicboom sonicboom_vulkan
                                                   sonicboom_compiler
                                                   Vulkan::Vulkan)
  boom_add_cpp_test(test_vulkan_ops)
  set_tests_properties(test_vulkan_ops PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "quick;gpu;vulkan"
    RESOURCE_LOCK gpu_vram)
endif()

# Out-of-tree suites (optional): engine-internal regression suites. The public
# build references no path outside this repository; when a developer sets
# SONICBOOM_PRIVATE_TESTS_DIR, that directory's CMakeLists.txt is added here,
# so its suites build and register into the same build and ctest run. It links
# the same targets and reuses boom_add_cpp_test above.
if(SONICBOOM_PRIVATE_TESTS_DIR)
  add_subdirectory("${SONICBOOM_PRIVATE_TESTS_DIR}" private_tests)
endif()

# Device suites registered here. The list is the RESOURCE_LOCK gpu_vram set:
# the `gpu` execution label is what the closing gate keys its serial phase on.
boom_mark_gpu(
  test_nn test_clip_grad_norm test_backward_ops test_fattn_poison
  test_capi_sampling test_capi_token_batch test_capi_image
  test_capi_expert_unpin test_capi_unload_lifecycle test_guarantees
  test_prefill_large_ctx test_plan_record_smoke test_wan_dit_cuda
  test_moss_vae_encode test_matte test_foley test_boom_fattn_full
  test_decode_gemv_wp test_soa128_gemv test_fuse_gate_up_act_cuda
  test_fuse_proj_residual_norm_cuda test_decode_attn_coop_cuda)
