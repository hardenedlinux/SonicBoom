# SonicBoom Guile binding — Scheme sources + tests.
#
# Two suites:
#   guile-tensor  — pure Scheme (tensor/parameter records); no native library.
#   guile-nn      — layer/model composition; runs forward passes through
#                   libsonicboom.so via the C ABI, so it needs the shared
#                   library on the dynamic-link search path.
# Run via CTest:
#
#   ctest -R guile
#
# or directly:
#
#   guile -L bindings/guile/scheme bindings/guile/tests/test-tensor.scm
#   LD_LIBRARY_PATH=build/core guile -L bindings/guile/scheme \
#       bindings/guile/tests/test-nn.scm

find_program(GUILE_EXECUTABLE guile)

if(GUILE_EXECUTABLE)
  # GUILE_AUTO_COMPILE=0 keeps test output clean (no .go cache noise).
  add_test(
    NAME guile-tensor
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-tensor.scm)

  # guile-bpe trains and round-trips a byte-level BPE tokenizer; pure Scheme,
  # no native library dependency.
  add_test(
    NAME guile-bpe
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/tokenizer/test-bpe.scm)

  # guile-vocab-prune checks the `boom prune' merge closure, the byte-level
  # alphabet and the multiple-of-256 fill on a synthetic vocabulary; pure
  # Scheme, no native library calls. The guile- prefix keeps it out of the
  # LeakSanitizer stage, whose filter selects the native `test_` suites only
  # (libguile is uninstrumented; see tools/quality/checks/sanitizers.sh).
  add_test(
    NAME guile-vocab-prune
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-vocab-prune.scm)
  set_tests_properties(guile-vocab-prune PROPERTIES LABELS quick)

  # guile-loader streams text/JSONL files into packed int32 batches; pure
  # Scheme, no native library dependency.
  add_test(
    NAME guile-loader
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/test-loader.scm)

  # guile-lr-schedule checks the warmup / cosine / constant learning-rate
  # schedules; pure Scheme, no native library dependency.
  add_test(
    NAME guile-lr-schedule
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/train/test-lr-schedule.scm)

  # The numerics profile binding, once per profile: the environment names the
  # profile the process must run under, and the test checks the latched value
  # rather than assuming a default.
  foreach(profile IN ITEMS strict standard)
    add_test(
      NAME guile-numerics-${profile}
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              SONICBOOM_NUMERICS=${profile}
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-numerics.scm)
  endforeach()

  # guile-nn loads libsonicboom.so (built by the `sonicboom` target), so put its
  # directory on LD_LIBRARY_PATH for the dynamic-link call.
  add_test(
    NAME guile-nn
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nn.scm)

  # guile-train drives the native autograd tape; same shared-library dependency
  # as guile-nn.
  add_test(
    NAME guile-train
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-train.scm)

  # guile-model checks make-model's parameter seeding: float32 parameters
  # cross as their own bytes, init-values still take the numeric override
  # path, and malformed overrides are still rejected; same shared-library
  # dependency as guile-nn.
  add_test(
    NAME guile-model
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-model.scm)

  # guile-checkpoint round-trips named float32 tensors (parameters and AdamW
  # moments) through (sonicboom checkpoint) → boom_save_params/boom_load_params,
  # including the error paths; same shared-library dependency as guile-nn.
  add_test(
    NAME guile-checkpoint
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-checkpoint.scm)

  # guile-explain reads the planner's decision registry through
  # boom_explain_table/boom_explain_json and checks both views; same shared-library
  # dependency as guile-nn. It tunes nothing, so it needs no device.
  add_test(
    NAME guile-explain
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-explain.scm)

  # guile-param replays tests/core/test_adamw.cpp's 10-step AdamW sequence
  # through the boom_param_* surface. When a CUDA device is present the parameter
  # buffers are device-resident, so it holds the device lock.
  add_test(
    NAME guile-param
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-param.scm)
  set_tests_properties(guile-param PROPERTIES RESOURCE_LOCK gpu_vram)

  # guile-executable compiles a graph once and runs it repeatedly through
  # libsonicboom.so, checking numerics, reuse and handle lifetime; same
  # shared-library dependency as guile-nn.
  add_test(
    NAME guile-executable
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-executable.scm)

  # guile-executable-parameters borrows compiled parameters as read-only
  # tensors and checks the view lifetime rules (bytes, read-only, copy,
  # free-executable!, cache eviction, multiple views, release/guardian).
  add_test(
    NAME guile-executable-parameters
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-executable-parameters.scm)

  # guile-executable-lifetime synchronizes free-executable! against every entry
  # point that dereferences the native handle: it holds the executable lock to
  # prove each one waits, races a free against each one from a barrier, and
  # checks the post-free error, concurrent free, view pinning and double-release
  # rules.
  add_test(
    NAME guile-executable-lifetime
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-executable-lifetime.scm)

  # guile-model-binding checks deferred (:bound) parameters and the per-model
  # executable identity: compile without bytes, bind by name, bind-once
  # semantics, and two same-structure models never sharing bound state.
  add_test(
    NAME guile-model-binding
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-model-binding.scm)

  # guile-model-concurrency races many threads into a model's first forward:
  # one single-flight compilation per (model, input shape), independent
  # entries for other models/shapes, and failures that reach every caller.
  add_test(
    NAME guile-model-concurrency
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-model-concurrency.scm)

  # guile-executable-cache pins the externally observable text-cache contracts:
  # :values graphs are shared, :bound graphs never are, :external graphs are
  # never reused across working directories or changed sidecars, and
  # free-executable! evicts the entry so a later lookup cannot return a
  # released handle.
  add_test(
    NAME guile-executable-cache
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-executable-cache.scm)

  # guile-compile exercises (sonicboom compile): tracing a forward function
  # into one inference graph whose weights are (data :bound ...) parameters,
  # binding them from a generated safetensors store, computing a known answer
  # on the CPU interpreter, and the diagnostics for a missing weight, a shape
  # mismatch, a non-f32 weight, a data-dependent branch and a freed handle.
  add_test(
    NAME guile-compile
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-compile.scm)

  # guile-trace-grad checks every gradient rule against central finite
  # differences in double precision, including the Transformer ops and the
  # LoRA adapter, and that the XOR training loop converges from one traced
  # graph. It is pure Scheme: no shared library, no device.
  add_test(
    NAME guile-trace-grad
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-trace-grad.scm)

  # guile-trace-lower lowers a traced forward graph onto the S-Expr v0.1
  # vocabulary and executes it through libsonicboom.so (`run-s-expr`); same
  # shared-library dependency as guile-nn.
  add_test(
    NAME guile-trace-lower
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-trace-lower.scm)

  # guile-train-tiny traces a whole tiny Transformer training step (forward,
  # `backward!`, fused AdamW), compiles it with boom_compile_device and runs it
  # on the GPU, checking every parameter gradient against the pure-Scheme
  # reference (1e-5) and that the loss falls. Same shared-library dependency
  # as guile-nn, plus the GPU.
  add_test(
    NAME guile-train-tiny
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-train-tiny.scm)
  # It is a correctness test whose time is dominated by the pure-Scheme
  # reference interpreter (about a minute), loads no model, and so is a
  # `quick` test (docs/testing.md). It still takes the GPU lock when it runs.
  set_tests_properties(guile-train-tiny PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # test_adamw_lr_input (D2) runs ten AdamW steps with a schedule delivered as
  # a learning-rate tensor, checks that all ten share one compiled segment (the
  # attribute form needs one per rate), compares the loss curve against the
  # attribute form and the interpreter, and exercises the
  # SONICBOOM_ADAMW_LR_ATTR=1 ablation switch. GPU-bound like guile-train-tiny.
  add_test(
    NAME test_adamw_lr_input
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-adamw-lr-input.scm)
  set_tests_properties(test_adamw_lr_input PROPERTIES RESOURCE_LOCK gpu_vram)

  # guile-grad-accum checks token-weighted gradient accumulation: a masked
  # macro-batch trained whole and as two gathered micro-batches reaches the
  # same parameters, on the GPU and in the interpreter.
  add_test(
    NAME guile-grad-accum
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-grad-accum.scm)
  set_tests_properties(guile-grad-accum PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # guile-lm-head-loss checks the fused chunked LM-head loss against the
  # gathered masked head: forward, hidden gradient and ignore-index handling
  # across chunk sizes on the interpreter and the device graph.
  add_test(
    NAME guile-lm-head-loss
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-lm-head-loss.scm)
  set_tests_properties(guile-lm-head-loss PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # guile-tf32-precision runs one matmul training step under the default,
  # 'strict and 'tf32 executors: the default must stay bit-identical to strict,
  # tf32 must stay close but not identical, and the two precisions compile
  # separate device segments.
  add_test(
    NAME guile-tf32-precision
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-tf32-precision.scm)
  set_tests_properties(guile-tf32-precision PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # guile-checkpoint trains a toy model two ways: one monolithic forward +
  # backward, and per-block forward traces plus per-block seeded-VJP traces
  # (`backward-seeded!`). The parameter gradients must be bit-identical on
  # the GPU and in the interpreter.
  add_test(
    NAME guile-activation-checkpoint
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-checkpoint.scm)
  set_tests_properties(guile-activation-checkpoint PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # guile-gdn-backward checks the Gated DeltaNet forward/backward vocabulary
  # (conv1d, l2-normalize, silu/sigmoid, gdn-recurrence, partial RoPE) against
  # central finite differences in the interpreter and, when CUDA is available,
  # on the device graph.
  add_test(
    NAME guile-gdn-backward
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/trace/test-gdn-backward.scm)
  set_tests_properties(guile-gdn-backward PROPERTIES
    LABELS quick
    RESOURCE_LOCK gpu_vram)

  # guile-nn-trace runs a `sequential` model through both
  # routes — the emitted-text forward pass and the traced/lowered one — and
  # checks that they agree; same shared-library dependency as guile-nn.
  add_test(
    NAME guile-nn-trace
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nn-trace.scm)

  # guile-inference drives the minimal LLM C ABI (boom_llm_*) through
  # (sonicboom inference): load-model / make-session / generate. It loads the
  # real Gemma 4 GGUF (skipping cleanly when absent) and checks the generated
  # token stream against the golden decode tokens.
  add_test(
    NAME guile-inference
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-inference.scm)
    # It runs the model on the GPU, so it takes the same device lock as the C++
    # model tests (tests/core/CMakeLists.txt): two of those at once do not fit
    # on this device, and this one fails beside one of them with "device buffer
    # allocation failed".
    # It loads the real GGUF and generates tokens, so it is a model-driven
    # golden like the C++ end-to-end suites: nightly/weekly, not per commit.
    set_tests_properties(guile-inference PROPERTIES
      RESOURCE_LOCK gpu_vram LABELS model)

  # guile-image drives the MOSS-Image C ABI (boom_image_*) through
  # (sonicboom image): load-image-model / generate-images / write-png. It
  # loads the real MOSS-Image model (skipping cleanly when absent or without a
  # CUDA device), so it is a model-driven golden like guile-inference and takes
  # the same device lock.
  add_test(
    NAME guile-image
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-image.scm)
  set_tests_properties(guile-image PROPERTIES
    RESOURCE_LOCK gpu_vram LABELS model)

  # guile-serve-http drives the OpenAI-compatible server (serve/app.scm) end to
  # end — plain JSON, SSE over a raw socket, a WebSocket — against the mock
  # backend (--backend mock), which needs no GGUF. This is the protocol-level
  # suite; tools/test-api-server.sh is the real-backend smoke test. It needs
  # GNU Artanis, so register it only when Artanis is importable.
  execute_process(COMMAND ${GUILE_EXECUTABLE} --no-auto-compile -c
                          "(use-modules (artanis env))"
                  RESULT_VARIABLE GUILE_ARTANIS_RESULT
                  OUTPUT_QUIET ERROR_QUIET)
  if(GUILE_ARTANIS_RESULT EQUAL 0)
    # The test spawns the server with a repository-relative path, so it must run
    # from the repository root.
    add_test(
      NAME guile-serve-http
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-serve-http.scm)
    set_tests_properties(guile-serve-http PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    # guile-serve-multimodal drives the multimodal HTTP gateway and the
    # `boom --remote URL COMMAND' client against the mock backend with
    # --models-dir models: discovery, TTS/video/matte/foley/classify,
    # /v1/completions, async jobs, the static Web UI and request validation.
    add_test(
      NAME guile-serve-multimodal
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-serve-multimodal.scm)
    set_tests_properties(guile-serve-multimodal PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    # guile-serve-images drives POST /v1/images/generations against the real
    # MOSS-Image model (the mock chat backend, so no GGUF is loaded beside it).
    # The script skips when the model or a CUDA device is absent; it generates
    # images, so it holds the device lock.
    add_test(
      NAME guile-serve-images
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-serve-images.scm)
    set_tests_properties(guile-serve-images PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      RESOURCE_LOCK gpu_vram LABELS model)

    # guile-serve-switch-vmlck drives the real chat model (Qwen3.6) and the
    # real image model through /v1 requests so the residency manager switches
    # twice: the chat model's unload must return the host pins its expert pool
    # took (VmLck in /proc/<pid>/status). The script skips when the models or
    # a CUDA device are absent; it loads a 35B model, so it holds the device
    # lock.
    add_test(
      NAME guile-serve-switch-vmlck
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-serve-switch-vmlck.scm)
    set_tests_properties(guile-serve-switch-vmlck PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      RESOURCE_LOCK gpu_vram LABELS model)
  else()
    message(STATUS "GNU Artanis not found; skipping the guile-serve-http test")
  endif()

  # guile-serve-units drives the serving layer below HTTP — chat templates, the
  # mock backend and its sampler, the session pool, the engine — with no GGUF
  # and no HTTP server. It needs guile-json but not Artanis, so it is registered
  # on its own (before this block it was only runnable by hand). guile-json is
  # not a distribution package here: it is built from its upstream source
  # (https://github.com/aconchillo/guile-json, tag 4.7.3) into a prefix, and the
  # probe below finds it when that prefix is on GUILE_LOAD_PATH.
  execute_process(COMMAND ${GUILE_EXECUTABLE} --no-auto-compile -c
                          "(use-modules (json))"
                  RESULT_VARIABLE GUILE_JSON_RESULT
                  OUTPUT_QUIET ERROR_QUIET)
  if(GUILE_JSON_RESULT EQUAL 0)
    add_test(
      NAME guile-serve-units
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-serve-units.scm)
    set_tests_properties(guile-serve-units PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    # guile-serve-bos renders a two-turn chat with every shipped test model's
    # own template and tokenizes it with the model's own tokenizer: the text
    # must spell no literal <bos> and the ids must carry at most one, first.
    # It loads each GGUF alone (skipping a model that is absent), so it is
    # model-driven: `model` label and the same device lock as guile-inference.
    add_test(
      NAME guile-serve-bos
      COMMAND ${CMAKE_COMMAND} -E env
              GUILE_AUTO_COMPILE=0
              LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
              SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
              ${GUILE_EXECUTABLE} --no-auto-compile
              -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/serve/test-chat-bos.scm)
    set_tests_properties(guile-serve-bos PROPERTIES
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      RESOURCE_LOCK gpu_vram LABELS model)
  else()
    message(STATUS
      "guile-json not found (build https://github.com/aconchillo/guile-json "
      "tag 4.7.3 into a prefix and add its share/guile/site/3.0 to "
      "GUILE_LOAD_PATH); skipping the guile-serve-units and guile-serve-bos "
      "tests")
  endif()

  # guile-cpp-e2e: the full training → export → independent C++ load loop. The
  # Guile exporter (train + boom_export_model) writes an artifact, then the C++
  # loader (test_e2e_load, built in tests/core) reloads it and checks its
  # forward outputs match the trained model's predictions.
  add_test(
    NAME guile-cpp-e2e
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/run-e2e.sh
            ${GUILE_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-e2e-export.scm
            $<TARGET_FILE:test_e2e_load>
            $<TARGET_FILE_DIR:sonicboom>)
  # The documentation tests (ctest -L docs) hold the docstrings, the PyTorch
  # cross-reference and the generated site to docs/site/CONVENTIONS.md. They
  # need no model and no GPU: test-docs-examples loads libsonicboom.so for the
  # arithmetic the examples do, and test-docs-site runs the site generator.
  add_test(
    NAME test-docs-coverage
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/docs/test-docs-coverage.scm)

  add_test(
    NAME test-docs-examples
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/docs/test-docs-examples.scm)

  add_test(
    NAME test-docs-map
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/docs/test-docs-map.scm)

  add_test(
    NAME test-docs-site
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/docs/test-docs-site.scm)

  set_tests_properties(
    test-docs-coverage test-docs-examples test-docs-map
    PROPERTIES LABELS "quick;docs" TIMEOUT 900)
  # The docs-site build is heavier than the other docs checks and is kept out
  # of the quick label; run it explicitly with `ctest -L docs` or by name.
  set_tests_properties(test-docs-site PROPERTIES LABELS "docs" TIMEOUT 900)

  # Cost labels, one per test (docs/testing.md): quick = no large model,
  # model = loads a real GGUF / image model, long = over five minutes. The
  # docs tests keep their historical `docs` label as a second label so
  # `ctest -L docs` still selects them.
  foreach(_quick_test IN ITEMS
      guile-tensor guile-bpe guile-loader guile-lr-schedule
      guile-numerics-strict guile-numerics-standard guile-nn guile-train
      guile-model guile-checkpoint guile-activation-checkpoint guile-explain
      guile-param
      guile-executable guile-executable-parameters guile-executable-lifetime
      guile-model-binding guile-model-concurrency guile-executable-cache
      guile-compile guile-trace-grad guile-trace-lower guile-train-tiny
      test_adamw_lr_input
      guile-nn-trace guile-serve-http guile-serve-multimodal
      guile-serve-units guile-cpp-e2e
      guile-cli-image guile-cli-video guile-cli-tts guile-cli-classify)
    if(TEST ${_quick_test})
      set_tests_properties(${_quick_test} PROPERTIES LABELS quick)
    endif()
  endforeach()

  # The per-example guard in test-docs-examples is a hang detector; the
  # instrumentation the sanitizer build adds multiplies an example's wall time
  # (the XOR training loop runs ~10.5 s under ASan+UBSan against ~1 s natively),
  # so that build widens the budget instead of failing on the guard.
  if(SONICBOOM_SANITIZE)
    set_tests_properties(test-docs-examples PROPERTIES
      ENVIRONMENT "SONICBOOM_DOCS_EXAMPLE_TIMEOUT=120")
  endif()

  # `boom' — the command line. The build tree gets build/bin/boom, which
  # resolves the Scheme modules and libsonicboom.so from its own location; the
  # install prefix gets bin/boom plus the modules under share/guile/site/3.0.
  # The modules are mirrored into <build>/share/guile/site/3.0 so the build
  # tree has the install layout whatever its depth (the quality gate builds
  # under .quality/build/), and boom-cli-smoke exercises the same resolution
  # path an installed boom uses.
  set(BOOM_CLI ${CMAKE_CURRENT_SOURCE_DIR}/bin/boom)
  set(BOOM_BUILD_BIN ${CMAKE_BINARY_DIR}/bin/boom)
  set(BOOM_BUILD_SCHEME ${CMAKE_BINARY_DIR}/share/guile/site/3.0)
  add_custom_command(
    OUTPUT ${BOOM_BUILD_BIN}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bin
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BOOM_CLI} ${BOOM_BUILD_BIN}
    COMMAND chmod +x ${BOOM_BUILD_BIN}
    DEPENDS ${BOOM_CLI}
    COMMENT "Placing boom in the build tree")
  add_custom_target(boom-scheme ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${BOOM_BUILD_SCHEME}
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/scheme/sonicboom
            ${BOOM_BUILD_SCHEME}/sonicboom
    COMMENT "Mirroring the Guile modules into the build tree")
  add_custom_target(boom-cli ALL DEPENDS ${BOOM_BUILD_BIN})
  add_dependencies(boom-cli boom-scheme)

  # boom-cli-smoke runs the build-tree command line the way a user does, with
  # no LD_LIBRARY_PATH and no GUILE_LOAD_PATH in the environment: the wrapper
  # resolves both from its own location.
  add_test(
    NAME boom-cli-smoke
    COMMAND ${BOOM_BUILD_BIN} version)
  # Derive the expected version from the project so a release bump does not
  # break the smoke test (the regex needs the dots escaped).
  string(REPLACE "." "\\." BOOM_VERSION_REGEX "${PROJECT_VERSION}")
  set_tests_properties(boom-cli-smoke PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "SonicBoom ${BOOM_VERSION_REGEX}"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # boom-multiarch-layout stages the .deb layout — bin/boom beside
  # lib/x86_64-linux-gnu/libsonicboom.so with a bare lib/ that exists too —
  # and checks the wrapper puts the directory that holds the library on the
  # child's LD_LIBRARY_PATH.
  add_test(
    NAME boom-multiarch-layout
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/test-boom-layout.sh
            ${BOOM_CLI} $<TARGET_FILE:sonicboom>
            ${CMAKE_CURRENT_SOURCE_DIR}/scheme)
  set_tests_properties(boom-multiarch-layout PROPERTIES LABELS quick)

  # guile-cli-image checks `boom image' help and detect-model-kind's
  # metadata-only paths (a synthetic GGUF, a safetensors + config.json
  # directory, the error exits); no model is loaded, no device is needed.
  add_test(
    NAME guile-cli-image
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-image.scm)
  set_tests_properties(guile-cli-image PROPERTIES LABELS quick)

  # boom-cli-image-help runs the build-tree `boom help image' the way a user
  # does; the same wrapper resolution as boom-cli-smoke.
  add_test(
    NAME boom-cli-image-help
    COMMAND ${BOOM_BUILD_BIN} help image)
  set_tests_properties(boom-cli-image-help PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "Usage: boom image"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:")

  add_test(
    NAME boom-cli-help-lists-image
    COMMAND ${BOOM_BUILD_BIN} --help)
  set_tests_properties(boom-cli-help-lists-image PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "image +generate images"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # guile-cli-video checks `boom video' help and detect-model-kind's
  # Wan2.2 metadata path (config.json WanModel/ti2v plus the component
  # files); no model is loaded, no device is needed.
  add_test(
    NAME guile-cli-video
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-video.scm)
  set_tests_properties(guile-cli-video PROPERTIES LABELS quick)

  # boom-cli-video-help runs the build-tree `boom help video' the way a user
  # does; the same wrapper resolution as boom-cli-smoke.
  add_test(
    NAME boom-cli-video-help
    COMMAND ${BOOM_BUILD_BIN} help video)
  set_tests_properties(boom-cli-video-help PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "Usage: boom video"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:")

  add_test(
    NAME boom-cli-help-lists-video
    COMMAND ${BOOM_BUILD_BIN} --help)
  set_tests_properties(boom-cli-help-lists-video PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "video +generate videos"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # guile-cli-tts checks `boom tts' help and detect-model-kind's TTS
  # metadata path (configuration.json task text-to-speech); no model is
  # loaded, no device is needed.
  add_test(
    NAME guile-cli-tts
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-tts.scm)
  set_tests_properties(guile-cli-tts PROPERTIES LABELS quick)

  # guile-cli-music checks `boom music' help and a synthetic-weights
  # end-to-end WAV generation through the C ABI (no model directory needed).
  add_test(
    NAME guile-cli-music
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-music.scm)
  set_tests_properties(guile-cli-music PROPERTIES LABELS quick)

  add_test(
    NAME boom-cli-music-help
    COMMAND ${BOOM_BUILD_BIN} help music)
  set_tests_properties(boom-cli-music-help PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "Usage: boom music"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  add_test(
    NAME boom-cli-help-lists-music
    COMMAND ${BOOM_BUILD_BIN} --help)
  set_tests_properties(boom-cli-help-lists-music PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "music +generate 48 kHz stereo music"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # guile-cli-classify checks `boom classify' help and argument validation;
  # no model is loaded, no device is needed.
  add_test(
    NAME guile-cli-classify
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-classify.scm)
  set_tests_properties(guile-cli-classify PROPERTIES LABELS quick)

  # boom-cli-classify-help runs the build-tree `boom help classify' the way a
  # user does; the same wrapper resolution as boom-cli-smoke.
  add_test(
    NAME boom-cli-classify-help
    COMMAND ${BOOM_BUILD_BIN} help classify)
  set_tests_properties(boom-cli-classify-help PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "Usage: boom classify"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:")

  add_test(
    NAME boom-cli-help-lists-classify
    COMMAND ${BOOM_BUILD_BIN} --help)
  set_tests_properties(boom-cli-help-lists-classify PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "classify +classify JSONL"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # guile-cli-classify-e2e builds a synthetic 1024-hidden classifier and runs
  # the real `boom classify' subprocess on CPU (and CUDA when available):
  # S-expr format/top-k/order/2-decimals, embed N*1024*4, repeat-run byte
  # identity, and --min-free-vram 999999 exiting 75 without writing output.
  add_test(
    NAME guile-cli-classify-e2e
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
            BOOM_BIN=${BOOM_BUILD_BIN}
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-classify-e2e.scm)
  set_tests_properties(guile-cli-classify-e2e PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    RESOURCE_LOCK gpu_vram LABELS model)

  # boom-cli-tts-help runs the build-tree `boom help tts' the way a user
  # does; the same wrapper resolution as boom-cli-smoke.
  add_test(
    NAME boom-cli-tts-help
    COMMAND ${BOOM_BUILD_BIN} help tts)
  set_tests_properties(boom-cli-tts-help PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "Usage: boom tts"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:")

  add_test(
    NAME boom-cli-help-lists-tts
    COMMAND ${BOOM_BUILD_BIN} --help)
  set_tests_properties(boom-cli-help-lists-tts PROPERTIES
    LABELS quick
    PASS_REGULAR_EXPRESSION "tts +synthesize speech"
    ENVIRONMENT_MODIFICATION
      "LD_LIBRARY_PATH=unset:;GUILE_LOAD_PATH=unset:;GUILE_LOAD_COMPILED_PATH=unset:")

  # guile-cli-image-smoke is the end-to-end `boom image' smoke against the
  # MOSS-Image directory: detect-model-kind reports 'image, a 4-step 512x512
  # run writes a non-empty 512x512 PNG and a repeated run is byte-identical.
  # Needs the model and a CUDA device, so it is a model test holding the device
  # lock; the script skips cleanly when either is absent.
  add_test(
    NAME guile-cli-image-smoke
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
            BOOM_BIN=${BOOM_BUILD_BIN}
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-image-smoke.scm)
  set_tests_properties(guile-cli-image-smoke PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    RESOURCE_LOCK gpu_vram LABELS model)

  # guile-cli-video-smoke is the end-to-end `boom video' smoke against the
  # Wan2.2-TI2V-5B directory: detect-model-kind reports 'video and a tiny
  # T2V run writes five non-empty 64x64 PNG frames that are not all equal.
  # Needs the model and a CUDA device, so it is a model test holding the
  # device lock; the script skips cleanly when either is absent.
  add_test(
    NAME guile-cli-video-smoke
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_SRC_DIR=${CMAKE_SOURCE_DIR}
            BOOM_BIN=${BOOM_BUILD_BIN}
            ${GUILE_EXECUTABLE} --no-auto-compile
            -L ${CMAKE_CURRENT_SOURCE_DIR}/scheme
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/test-cli-video-smoke.scm)
  set_tests_properties(guile-cli-video-smoke PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    RESOURCE_LOCK gpu_vram LABELS model)

  install(PROGRAMS ${BOOM_CLI} DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/scheme/sonicboom
          DESTINATION ${CMAKE_INSTALL_DATADIR}/guile/site/3.0
          FILES_MATCHING PATTERN "*.scm")

  # docs-site: generate the static documentation site. The generator reads the
  # Scheme sources in place and writes into <build>/site/sonicboom/.
  add_custom_target(docs-site
    COMMAND ${CMAKE_COMMAND} -E env GUILE_AUTO_COMPILE=0
            ${GUILE_EXECUTABLE} --no-auto-compile
            ${CMAKE_CURRENT_SOURCE_DIR}/../../docs/site/build.scm
            --out ${CMAKE_BINARY_DIR}/site
    COMMENT "Generating the documentation site"
    VERBATIM)

  # Device suites: anything that creates a CUDA context carries the `gpu`
  # execution label, so the closing gate runs it in the serial phase.
  boom_mark_gpu(guile-param guile-train-tiny test_adamw_lr_input
    guile-grad-accum guile-tf32-precision guile-activation-checkpoint
    guile-inference guile-image guile-serve-images guile-cli-image-smoke guile-cli-video-smoke
    guile-cli-classify-e2e guile-serve-switch-vmlck guile-serve-bos)

else()
  message(STATUS "Guile interpreter not found; skipping Guile binding tests")
endif()
