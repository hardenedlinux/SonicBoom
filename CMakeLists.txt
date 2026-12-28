# SonicBoom — optimized AI compiler
#
# Layer 3 (C ABI / Guile) → Layer 2 (SonicBoom) → Layer 1 (native C++23
# adapter) → Layer 0 (CPU / CUDA).

cmake_minimum_required(VERSION 3.24)

project(SonicBoom
  VERSION 0.2.1
  DESCRIPTION "Optimized AI compiler"
  LANGUAGES C CXX)

# Prefix layout for `cmake --install': bin/boom, lib/libsonicboom.so and the
# Guile modules under share/guile/site/3.0.
include(GNUInstallDirs)

# Performance is measured against llama.cpp on the same hardware, so a default
# configure must produce an optimized binary: an unset build type becomes
# Release (-O3 -DNDEBUG for the host; CMAKE_CUDA_FLAGS_RELEASE likewise for
# nvcc). Multiconfig generators choose their own configuration.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release = -O3)" FORCE)
endif()

# SonicBoom-owned code targets C++23 with g++-13.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable CTest up front so every subdirectory (tests/core, bindings/guile)
# registers its suites under a single `ctest` invocation.
enable_testing()

# libsonicboom.so is the final published core library; MLIR is statically
# linked into it, so all static libraries must be position-independent.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Backend selection. CPU is always on; CUDA is opt-in (SONICBOOM_USE_CUDA=ON),
# compiling the CUDA sources into libsonicboom.so and linking the CUDA runtime.
option(SONICBOOM_USE_CUDA "Enable CUDA support" OFF)

# Vulkan 1.2+ compute backend for the dense LLM path (portable GLSL compute
# shaders embedded as SPIR-V, no runtime shader files). OFF by default; the
# OFF build requires neither the Vulkan loader nor glslc.
option(SONICBOOM_USE_VULKAN "Enable the Vulkan 1.2+ compute backend" OFF)

# Guile Scheme binding (Layer 3) and the boom CLI. ON by default; OFF produces a
# zero-Guile C ABI build (libsonicboom.so + capi.h only, no Guile discovery).
option(SONICBOOM_BUILD_GUILE "Build Guile Scheme bindings and boom CLI" ON)

# Export only the boom_* C ABI from libsonicboom.so. OFF keeps the Layer 2
# C++ surface visible for source-level consumers; ON hides everything else
# with -fvisibility=hidden and a linker version script (capi/sonicboom.map).
option(SONICBOOM_EXPORT_CAPI_ONLY "Export only boom_* C ABI symbols from libsonicboom.so" OFF)

# Lightweight embedded runtime (mobile/Android cross builds): skips the host
# MLIR/LLVM compiler (Boom IR lowering and the MLIR→SPIR-V glue codegen) and
# the desktop-only tools/tests. MLIR-backed C ABI entry points stay in the
# symbol table and return BOOM_ERR_UNSUPPORTED; the Vulkan runtime uses its
# embedded pre-compiled GLSL→SPIR-V shaders. OFF by default: desktop builds
# keep MLIR, CLO codeglue and the full runtime.
option(SONICBOOM_EMBEDDED_RUNTIME "Build lightweight embedded runtime without the host MLIR compiler" OFF)

# PNG/JPEG/WebP codecs for capi_image_io (boom_image_read_file). ON by default;
# OFF keeps the full boom_* C ABI and returns BOOM_ERR_UNSUPPORTED from the
# codec-backed decoders (PNG/JPEG/WebP) while PPM/PGM and PNG writing remain.
option(SONICBOOM_USE_IMAGE_CODECS "Link PNG/JPEG/WebP image codecs for capi_image_io" ON)

# Optional out-of-tree test suites. Empty by default: the public build and its
# tests reference no path outside this repository. When a developer points this
# at an out-of-tree tests/ directory, that directory's suites are built and
# registered into the same build and ctest run (see tests/core/CMakeLists.txt).
set(SONICBOOM_PRIVATE_TESTS_DIR "" CACHE PATH
    "Out-of-tree private test suites directory (optional)")

# Sanitizer instrumentation for SonicBoom-owned code. Empty = a normal build.
# Accepted values are "address;undefined" (ASan + UBSan) and "thread" (TSan);
# both want a separate build directory because the sanitizer runtime must be
# linked into every executable that loads libsonicboom.so.
#
# Scope: only SonicBoom's own targets are instrumented (core, compiler, C ABI,
# tests). The installed MLIR/LLVM is NOT: it is an implementation dependency
# with its own upstream build constraints, and a report inside it is not
# SonicBoom's to triage. Instrumented code still calls into it, and ASan/TSan
# interceptors see the process-wide heap, so the runtime boundary is still
# observed.
set(SONICBOOM_SANITIZE "" CACHE STRING
    "Sanitizers for SonicBoom-owned targets (empty, 'address;undefined', or 'thread')")
set_property(CACHE SONICBOOM_SANITIZE PROPERTY STRINGS
             "" "address;undefined" "thread")
if(SONICBOOM_SANITIZE)
  if(NOT SONICBOOM_SANITIZE STREQUAL "address;undefined"
     AND NOT SONICBOOM_SANITIZE STREQUAL "thread")
    message(FATAL_ERROR
      "SONICBOOM_SANITIZE='${SONICBOOM_SANITIZE}' is not supported; use "
      "'address;undefined' or 'thread' (empty for a normal build).")
  endif()
  string(REPLACE ";" "," _boom_sanitize_list "${SONICBOOM_SANITIZE}")
  set(SONICBOOM_SANITIZE_FLAGS "-fsanitize=${_boom_sanitize_list}")

  # UBSan's vptr check has to be off. `-fsanitize=undefined` instruments every
  # virtual call and refers to `typeinfo` for the static type of the object,
  # but the installed MLIR/LLVM is built without RTTI, so there is no
  # `typeinfo for mlir::BuiltinDialect`, `llvm::raw_ostream`, ... The Boom
  # dialect and the plan emitter call into MLIR virtually throughout, and with
  # the check on libsonicboom.so leaves those references undefined and every
  # test that links it fails. None of the other UBSan checks depend on RTTI.
  set(SONICBOOM_SANITIZE_COMPILE_EXTRA "")
  if("undefined" IN_LIST SONICBOOM_SANITIZE)
    set(SONICBOOM_SANITIZE_COMPILE_EXTRA "-fno-sanitize=vptr")
  endif()

  # Mixed-instrumentation accommodation. llvm/Support/Compiler.h defines
  # LLVM_ADDRESS_SANITIZER_BUILD from the *including* translation unit's
  # __SANITIZE_ADDRESS__, and llvm::BumpPtrAllocatorImpl then poisons slabs it
  # hands out. SonicBoom passes MLIR contexts and attributes across the Layer 1
  # boundary to the uninstrumented MLIR libraries, which allocate from the same
  # bump allocator but have no unpoison calls; a slab first started by an
  # instrumented inline allocation turns every later uninstrumented MLIR
  # allocation into a use-after-poison report (observed in
  # test_blade_to_boom and guile-inference). Undefining the macro in
  # SonicBoom-owned TUs keeps LLVM's allocator inert there. ASan
  # instrumentation itself comes from -fsanitize, not from this macro, so
  # SonicBoom code remains fully instrumented.
  set(SONICBOOM_SANITIZE_INCL_EXTRA "")
  if("address" IN_LIST SONICBOOM_SANITIZE)
    set(SONICBOOM_SANITIZE_INCL_EXTRA "-U__SANITIZE_ADDRESS__")
  endif()
endif()

# Apply the sanitizer flags to one SonicBoom-owned target. Called from the
# subdirectory CMakeLists for every target whose code is ours.
#
# Host languages only: nvcc accepts neither -fsanitize=host-sanitizer form, and
# device code is not instrumented by the host toolchain anyway. The host TUs of
# a CUDA-enabled target are still instrumented, including the MOSS Q8_0 loader's
# std::thread workers.
function(sonicboom_sanitize target)
  if(NOT SONICBOOM_SANITIZE)
    return()
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:C,CXX>:${SONICBOOM_SANITIZE_FLAGS}>"
    "$<$<COMPILE_LANGUAGE:C,CXX>:${SONICBOOM_SANITIZE_COMPILE_EXTRA}>"
    "$<$<COMPILE_LANGUAGE:C,CXX>:${SONICBOOM_SANITIZE_INCL_EXTRA}>"
    "$<$<COMPILE_LANGUAGE:C,CXX>:-fno-omit-frame-pointer>")
  target_link_options(${target} PRIVATE ${SONICBOOM_SANITIZE_FLAGS})
endfunction()

if(SONICBOOM_USE_CUDA)
  # Default to the architecture of the GPU in this machine, compiled as SASS
  # only: the first card's compute capability ("8.6") becomes "86-real". An
  # explicit -DCMAKE_CUDA_ARCHITECTURES is kept as given — including a plain
  # "86", which CMake builds as SASS plus PTX. There is no silent fallback to
  # 'native': a build for a guessed architecture might not run on the host, so
  # an undetectable GPU stops the configure and asks for the value.
  #
  # Must be set before enable_language(CUDA), which otherwise adopts the
  # compiler default.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_boom_compute_cap_rc 1)
    find_program(_boom_nvidia_smi NAMES nvidia-smi)
    if(_boom_nvidia_smi)
      execute_process(
        COMMAND ${_boom_nvidia_smi} --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _boom_compute_caps
        ERROR_QUIET
        RESULT_VARIABLE _boom_compute_cap_rc)
    endif()
    string(REGEX REPLACE "\r?\n.*$" "" _boom_compute_cap "${_boom_compute_caps}")
    string(STRIP "${_boom_compute_cap}" _boom_compute_cap)
    if(NOT _boom_compute_cap_rc EQUAL 0 OR
       NOT _boom_compute_cap MATCHES "^[0-9]+\\.[0-9]+$")
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES is not set and the GPU of this build "
        "machine could not be detected (nvidia-smi --query-gpu=compute_cap). "
        "Pass the architecture explicitly, for example "
        "-DCMAKE_CUDA_ARCHITECTURES=86-real for SASS only, or 86 for SASS "
        "plus PTX.")
    endif()
    string(REPLACE "." "" _boom_compute_cap "${_boom_compute_cap}")
    message(STATUS "SonicBoom: CUDA architecture ${_boom_compute_cap}-real (host GPU)")
    set(CMAKE_CUDA_ARCHITECTURES "${_boom_compute_cap}-real" CACHE STRING
        "CUDA SM archs (default: the host GPU's, SASS only)")
  endif()

  # The default toolkit is 13.0, but 12.0 remains the minimum supported and
  # tops out at C++20 for the host compiler, so the CUDA standard stays at 20.
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # Locate nvcc before the language probe and refuse to configure without it.
  # Distributions do not agree on its location (Ubuntu's packaged CUDA puts it
  # in /usr/bin, NVIDIA's runfile in /usr/local/cuda/bin), so PATH is searched
  # rather than any one prefix. A missing compiler must stop the configure here,
  # named: quietly continuing leaves ninja on a stale build graph that fails
  # much later in an unrelated translation unit.
  if(NOT CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER NAMES nvcc nvcc.exe
                 DOC "CUDA compiler (nvcc)")
  endif()
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "SONICBOOM_USE_CUDA=ON but nvcc was not found on PATH.\n"
      "Install the CUDA toolkit, add its bin directory to PATH, or configure "
      "with -DCMAKE_CUDA_COMPILER=/path/to/nvcc.")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # Compress embedded SASS in every fatbin. The CUDA driver decompresses a
  # module when it is loaded (already a one-time cost before the first launch),
  # so kernel execution is unaffected while libsonicboom.so shrinks.
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin -compress-all")
endif()

# MLIR integration: link the official MLIR CMake targets into libsonicboom.so.
# MLIR/LLVM are a build-time input, not a runtime dependency.
#
# MLIR is REQUIRED. The Boom IR dialect and the rewrite pipeline that folds the
# emitter's graph into the plan are the only rewrite path there is: a build
# without the compiler library would run unfused graphs, so "no MLIR" is a
# configure-time error rather than a supported configuration.
#
# Two ways to point at an LLVM/MLIR installation:
#   1. -DMLIR_INSTALL_PREFIX=<prefix>  the prefix tools/mlir/build-mlir.sh
#      installs to (default: <source>/build/llvm-mlir-install);
#   2. -DMLIR_DIR=<dir> [-DLLVM_DIR=<dir>]  the CMake package directories of a
#      distribution or otherwise external LLVM/MLIR.
# Either way the third_party/llvm-project submodule is NOT needed: the
# submodule is only an input to tools/mlir/build-mlir.sh, which produces the
# install. A build with the submodule empty is the supported external case.
# Embedded runtime: no MLIR/LLVM is discovered or linked at all (the compiler
# lives outside the cross-compiled library). The discovery below is skipped.
if(NOT SONICBOOM_EMBEDDED_RUNTIME)

set(MLIR_INSTALL_PREFIX "${CMAKE_SOURCE_DIR}/build/llvm-mlir-install"
    CACHE PATH "Prefix where tools/mlir/build-mlir.sh installed LLVM/MLIR")

# A directory given with -DMLIR_DIR/-DLLVM_DIR is used as is, working or not:
# a path the user chose that does not contain the package is their error to
# see, named in the message below, not something to quietly replace. Only a
# path this file derived itself (recorded in the *_DERIVED markers) is
# re-derived, so changing MLIR_INSTALL_PREFIX takes effect on the next
# configure without a fresh build directory.
if(NOT DEFINED SONICBOOM_MLIR_DIR_DERIVED AND MLIR_DIR)
  set(_boom_mlir_dir_given TRUE)
endif()
if(NOT DEFINED SONICBOOM_LLVM_DIR_DERIVED AND LLVM_DIR)
  set(_boom_llvm_dir_given TRUE)
endif()
if(NOT MLIR_DIR OR (NOT _boom_mlir_dir_given AND NOT EXISTS "${MLIR_DIR}/MLIRConfig.cmake"))
  set(MLIR_DIR "${MLIR_INSTALL_PREFIX}/lib/cmake/mlir"
      CACHE PATH "MLIR CMake package directory" FORCE)
  set(SONICBOOM_MLIR_DIR_DERIVED TRUE CACHE INTERNAL "MLIR_DIR was derived from MLIR_INSTALL_PREFIX")
endif()
if(NOT LLVM_DIR OR (NOT _boom_llvm_dir_given AND NOT EXISTS "${LLVM_DIR}/LLVMConfig.cmake"))
  get_filename_component(_boom_mlir_cmake_dir "${MLIR_DIR}" DIRECTORY)
  if(EXISTS "${_boom_mlir_cmake_dir}/llvm/LLVMConfig.cmake")
    set(LLVM_DIR "${_boom_mlir_cmake_dir}/llvm"
        CACHE PATH "LLVM CMake package directory" FORCE)
  else()
    set(LLVM_DIR "${MLIR_INSTALL_PREFIX}/lib/cmake/llvm"
        CACHE PATH "LLVM CMake package directory" FORCE)
  endif()
  set(SONICBOOM_LLVM_DIR_DERIVED TRUE CACHE INTERNAL "LLVM_DIR was derived from MLIR_DIR")
endif()

if(NOT EXISTS "${MLIR_DIR}/MLIRConfig.cmake")
  message(FATAL_ERROR
    "MLIR is required but was not found at MLIR_DIR=${MLIR_DIR}.\n"
    "Build and install it from the submodule:\n"
    "  git submodule update --init third_party/llvm-project\n"
    "  tools/mlir/build-mlir.sh            # installs to ${MLIR_INSTALL_PREFIX}\n"
    "or point this build at an existing LLVM/MLIR with\n"
    "  -DMLIR_DIR=<prefix>/lib/cmake/mlir -DLLVM_DIR=<prefix>/lib/cmake/llvm\n"
    "(SonicBoom's MLIR path is tested with LLVM/MLIR 23.)")
endif()

find_package(MLIR CONFIG REQUIRED)

# The MLIR path is developed and tested against one LLVM major. A different
# one is a warning, not an error: the failure mode is a lowering that needs
# adjusting, not a binary that cannot be built.
if(LLVM_VERSION_MAJOR AND NOT LLVM_VERSION_MAJOR EQUAL 23)
  message(WARNING
    "SonicBoom's MLIR path is tested with LLVM/MLIR 23; this build uses "
    "${LLVM_PACKAGE_VERSION}. The lowering may need changes for this version; "
    "treat resulting compile/runtime failures as untriaged until it runs on 23.")
endif()

endif()  # NOT SONICBOOM_EMBEDDED_RUNTIME

# Standard image codecs for the C ABI image I/O surface (boom_image_read_file /
# boom_image_write_png_rgba). System libraries; installed by quality.yml.
if(SONICBOOM_USE_IMAGE_CODECS)
  find_package(PNG REQUIRED)
  find_package(JPEG REQUIRED)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
endif()

# Build info. Everything boom_build_info() reports is compiled into the library,
# so a benchmark result or a bug report can name the exact binary. See
# capi/include/sonicboom/capi.h.
#
# The revision (BOOM_BUILD_GIT / BOOM_BUILD_GIT_TAG) is resolved at BUILD time, not
# at configure time: a configure-time constant goes stale as soon as the next
# commit lands in a tree that is not re-configured. cmake/WriteBuildTag.cmake
# rewrites the generated header only when its content changes, so rebuilding
# after a no-op (or a build of an unchanged revision) neither recompiles capi.cpp
# nor relinks libsonicboom.so.
set(SONICBOOM_BUILD_TAG_HEADER "${CMAKE_BINARY_DIR}/generated/boom_build_tag.h")
set(SONICBOOM_BUILD_TAG_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/WriteBuildTag.cmake")
find_package(Git QUIET)

# What a new revision looks like to the build system: the ref HEAD points at
# (rewritten by a commit), HEAD itself (a detached checkout), the index (a
# commit or a staged change), and packed-refs (a branch packed by gc). The
# header is a custom-command output on these, so the build that follows a
# commit resolves the new revision in the same run — the objects that include
# the header recompile then, not one build later. Uncommitted worktree edits
# are not in this list; they are picked up by the next build or reconfigure.
set(SONICBOOM_BUILD_TAG_DEPS "${SONICBOOM_BUILD_TAG_SCRIPT}")
if(GIT_EXECUTABLE)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --absolute-git-dir
                  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                  OUTPUT_VARIABLE _boom_git_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET RESULT_VARIABLE _boom_git_dir_rc)
  if(_boom_git_dir_rc EQUAL 0 AND _boom_git_dir)
    list(APPEND SONICBOOM_BUILD_TAG_DEPS "${_boom_git_dir}/HEAD"
                "${_boom_git_dir}/index")
    # These two may legitimately not exist (a fully packed repository, a
    # packed-away branch); a dependency on a missing file would make the build
    # fail, so only real ones are listed.
    if(EXISTS "${_boom_git_dir}/packed-refs")
      list(APPEND SONICBOOM_BUILD_TAG_DEPS "${_boom_git_dir}/packed-refs")
    endif()
    execute_process(COMMAND ${GIT_EXECUTABLE} symbolic-ref -q HEAD
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                    OUTPUT_VARIABLE _boom_git_ref
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _boom_git_ref_rc)
    if(_boom_git_ref_rc EQUAL 0 AND _boom_git_ref AND
       EXISTS "${_boom_git_dir}/${_boom_git_ref}")
      list(APPEND SONICBOOM_BUILD_TAG_DEPS "${_boom_git_dir}/${_boom_git_ref}")
    endif()
  endif()
endif()

# Populate the header at configure time too, so the file exists before the
# first compile and is correct straight after configuring.
execute_process(COMMAND ${CMAKE_COMMAND}
                        -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
                        -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
                        -DOUTPUT=${SONICBOOM_BUILD_TAG_HEADER}
                        -P ${SONICBOOM_BUILD_TAG_SCRIPT}
                RESULT_VARIABLE _boom_tag_rc)
if(NOT _boom_tag_rc EQUAL 0)
  message(FATAL_ERROR "failed to write ${SONICBOOM_BUILD_TAG_HEADER}")
endif()
add_custom_command(OUTPUT ${SONICBOOM_BUILD_TAG_HEADER}
  COMMAND ${CMAKE_COMMAND}
          -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
          -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
          -DOUTPUT=${SONICBOOM_BUILD_TAG_HEADER}
          -P ${SONICBOOM_BUILD_TAG_SCRIPT}
  DEPENDS ${SONICBOOM_BUILD_TAG_DEPS}
  COMMENT "sonicboom: resolving build tag"
  VERBATIM)
add_custom_target(sonicboom_build_tag DEPENDS ${SONICBOOM_BUILD_TAG_HEADER})

# CPU architectures. CMAKE_CUDA_ARCHITECTURES may be a token ('native', 'all',
# 'all-major') that only nvcc resolves, and it resolves it per compilation — so
# resolve it here the same way, with a dry run, rather than report the token.
set(SONICBOOM_BUILD_CUDA_ARCHS "")
if(SONICBOOM_USE_CUDA AND CMAKE_CUDA_COMPILER)
  set(_boom_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_boom_archs MATCHES "^(native|all|all-major)$")
    set(_boom_arch_probe "${CMAKE_BINARY_DIR}/sb-arch-probe.cu")
    file(WRITE "${_boom_arch_probe}" "// SonicBoom build-info arch probe\n")
    execute_process(
      COMMAND ${CMAKE_CUDA_COMPILER} -arch=${_boom_archs} --dryrun -cubin
              -o ${CMAKE_BINARY_DIR}/sb-arch-probe.cubin "${_boom_arch_probe}"
      OUTPUT_VARIABLE _boom_arch_out ERROR_VARIABLE _boom_arch_err
      RESULT_VARIABLE _boom_arch_rc)
    file(REMOVE "${_boom_arch_probe}" "${CMAKE_BINARY_DIR}/sb-arch-probe.cubin")
    if(_boom_arch_rc EQUAL 0)
      # The dry run prints the resolved toolchain commands; the SM number is the
      # one cicc is invoked with (`-arch compute_86`), which is exactly what
      # ptxas then compiles for (`-arch=sm_86`).
      string(REGEX MATCHALL "compute_[0-9]+" _boom_arch_hits "${_boom_arch_out}${_boom_arch_err}")
      foreach(_hit IN LISTS _boom_arch_hits)
        string(REGEX REPLACE "compute_" "" _num "${_hit}")
        list(APPEND _boom_arch_nums "${_num}")
      endforeach()
      list(REMOVE_DUPLICATES _boom_arch_nums)
      list(JOIN _boom_arch_nums "," SONICBOOM_BUILD_CUDA_ARCHS)
    endif()
    if(NOT SONICBOOM_BUILD_CUDA_ARCHS)
      set(SONICBOOM_BUILD_CUDA_ARCHS "${_boom_archs}")  # unresolvable: report the token
    endif()
  else()
    # A plain list, e.g. "86" or "80;86"; CMake also allows '86-real'/'86-virtual'.
    foreach(_a IN LISTS _boom_archs)
      string(REGEX REPLACE "-(real|virtual)$" "" _num "${_a}")
      list(APPEND _boom_arch_nums "${_num}")
    endforeach()
    list(REMOVE_DUPLICATES _boom_arch_nums)
    list(JOIN _boom_arch_nums "," SONICBOOM_BUILD_CUDA_ARCHS)
  endif()
endif()

set(SONICBOOM_BUILD_CUDA_TOOLKIT "")
if(SONICBOOM_USE_CUDA AND CUDAToolkit_VERSION)
  set(SONICBOOM_BUILD_CUDA_TOOLKIT "${CUDAToolkit_VERSION}")
endif()

# MLIR is required, so these are always a real version/origin; the "none"
# defaults are kept only because boom_build_info() declares the fields and a
# CPU/toolchain-only reader should not have to know that.
set(SONICBOOM_BUILD_LLVM_VERSION "none")
set(SONICBOOM_BUILD_LLVM_MAJOR "0")
set(SONICBOOM_BUILD_LLVM_ORIGIN "none")
if(NOT SONICBOOM_EMBEDDED_RUNTIME)
  if(LLVM_PACKAGE_VERSION)
    set(SONICBOOM_BUILD_LLVM_VERSION "${LLVM_PACKAGE_VERSION}")
  else()
    set(SONICBOOM_BUILD_LLVM_VERSION "unknown")
  endif()
  if(LLVM_VERSION_MAJOR)
    set(SONICBOOM_BUILD_LLVM_MAJOR "${LLVM_VERSION_MAJOR}")
  endif()
  # 'bundled' = the install tools/mlir/build-mlir.sh produces inside this source
  # tree; anything else is an external LLVM/MLIR.
  string(FIND "${MLIR_INSTALL_PREFIX}" "${CMAKE_SOURCE_DIR}" _boom_prefix_in_src)
  if(_boom_prefix_in_src EQUAL 0)
    set(SONICBOOM_BUILD_LLVM_ORIGIN "bundled")
  else()
    set(SONICBOOM_BUILD_LLVM_ORIGIN "external")
  endif()
endif()

# SonicBoom stable C ABI (Layer 3). Built as an object library and linked into
# libsonicboom.so; added before core so its target is available there.
add_subdirectory(capi)

# SonicBoom core: Layer 2 public API (core/include/sonicboom/) + Layer 1 adapter
# (core/layer1/). Pure C++23; no external tensor library.
add_subdirectory(core)

# Desktop tools/tests are skipped in an embedded cross build: they link the
# MLIR compiler archive and target the host toolchain.
if(NOT SONICBOOM_EMBEDDED_RUNTIME)
  # Public benchmark tools (C ABI).
  add_subdirectory(tools/bench)
  add_subdirectory(tools/output-decay)

  # M2 Layer 2 boundary tests.
  add_subdirectory(tests/core)
endif()

# Guile binding (Layer 3): Scheme sources + tests. The binding targets Guile
# 3.0.9+. Skipped entirely when SONICBOOM_BUILD_GUILE is OFF.
if(SONICBOOM_BUILD_GUILE)
  add_subdirectory(bindings/guile)
endif()

# Python proof of concept (Layer 3): a stdlib-only ctypes client showing that
# the .def format and the C ABI are language-neutral. Not a supported binding.
if(NOT SONICBOOM_EMBEDDED_RUNTIME)
  add_subdirectory(bindings/python)
endif()
