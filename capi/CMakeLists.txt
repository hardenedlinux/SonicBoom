# SonicBoom stable C ABI (Layer 3).
#
# The C ABI is the long-term binary-compatibility boundary consumed by language
# bindings (first Guile) and other C callers. It is a thin facade over the
# SonicBoom core, compiled as an OBJECT library so its `extern "C"` symbols are
# linked into and exported from libsonicboom.so — the single published core
# library that FFI consumers load. This header/source pair exposes no C++,
# MLIR, LLVM, ATen, or c10 types across the boundary.

# The CosyVoice3 model definitions, flow weights map, tokenizer special-token
# list and builtin voice are embedded into the library from
# models_def/cosyvoice3/ (see cmake/EmbedTtsData.cmake), so boom_tts_* needs
# only the model directory at runtime.
set(SONICBOOM_TTS_DEF_DIR "${CMAKE_SOURCE_DIR}/models_def/cosyvoice3")
set(SONICBOOM_TTS_EMBEDDED_HEADER "${CMAKE_BINARY_DIR}/generated/tts_embedded.h")
add_custom_command(
  OUTPUT ${SONICBOOM_TTS_EMBEDDED_HEADER}
  COMMAND ${CMAKE_COMMAND}
    -DINPUT_DIR=${SONICBOOM_TTS_DEF_DIR}
    -DOUTPUT=${SONICBOOM_TTS_EMBEDDED_HEADER}
    -P ${CMAKE_SOURCE_DIR}/cmake/EmbedTtsData.cmake
  DEPENDS
    ${SONICBOOM_TTS_DEF_DIR}/flow.def
    ${SONICBOOM_TTS_DEF_DIR}/weights.map
    ${SONICBOOM_TTS_DEF_DIR}/hift.def
    ${SONICBOOM_TTS_DEF_DIR}/lm.def
    ${SONICBOOM_TTS_DEF_DIR}/tokenizer-specials.txt
    ${SONICBOOM_TTS_DEF_DIR}/voice/prompt_text.i32
    ${SONICBOOM_TTS_DEF_DIR}/voice/prompt_speech_tokens.i32
    ${SONICBOOM_TTS_DEF_DIR}/voice/prompt_speech_feat.f32
    ${SONICBOOM_TTS_DEF_DIR}/voice/spk_embedding.f32
    ${CMAKE_SOURCE_DIR}/cmake/EmbedTtsData.cmake
  COMMENT "Embedding CosyVoice3 model definitions and builtin voice"
  VERBATIM)
add_custom_target(tts_embedded DEPENDS ${SONICBOOM_TTS_EMBEDDED_HEADER})

# The ACE-Music-V1-Flash model definitions and weights map are embedded into
# the library from models_def/ace-music-v1-flash/ (see
# cmake/EmbedMusicData.cmake), so boom_music_* needs only the weight stores and
# tokenizers at runtime.
set(SONICBOOM_MUSIC_DEF_DIR "${CMAKE_SOURCE_DIR}/models_def/ace-music-v1-flash")
set(SONICBOOM_MUSIC_EMBEDDED_HEADER "${CMAKE_BINARY_DIR}/generated/music_embedded.h")
add_custom_command(
  OUTPUT ${SONICBOOM_MUSIC_EMBEDDED_HEADER}
  COMMAND ${CMAKE_COMMAND}
    -DINPUT_DIR=${SONICBOOM_MUSIC_DEF_DIR}
    -DOUTPUT=${SONICBOOM_MUSIC_EMBEDDED_HEADER}
    -P ${CMAKE_SOURCE_DIR}/cmake/EmbedMusicData.cmake
  DEPENDS
    ${SONICBOOM_MUSIC_DEF_DIR}/lm.def
    ${SONICBOOM_MUSIC_DEF_DIR}/lm_prefill.def
    ${SONICBOOM_MUSIC_DEF_DIR}/dit.def
    ${SONICBOOM_MUSIC_DEF_DIR}/decoder.def
    ${SONICBOOM_MUSIC_DEF_DIR}/weights.map
    ${SONICBOOM_MUSIC_DEF_DIR}/smoke/lm.def
    ${SONICBOOM_MUSIC_DEF_DIR}/smoke/dit.def
    ${SONICBOOM_MUSIC_DEF_DIR}/smoke/decoder.def
    ${CMAKE_SOURCE_DIR}/cmake/EmbedMusicData.cmake
  COMMENT "Embedding ACE-Music-V1-Flash model definitions"
  VERBATIM)
add_custom_target(music_embedded DEPENDS ${SONICBOOM_MUSIC_EMBEDDED_HEADER})

add_library(sonicboom_capi OBJECT src/capi.cpp src/capi_image.cpp src/capi_image_io.cpp src/capi_tts.cpp src/capi_video.cpp src/capi_matte.cpp src/capi_foley.cpp src/capi_classify_train.cpp src/capi_classify.cpp src/capi_qlora.cpp src/capi_music.cpp)

# SONICBOOM_SANITIZE: this is SonicBoom-owned code (the object library is
# folded into libsonicboom.so, whose link carries the same flags).
sonicboom_sanitize(sonicboom_capi)

# capi.h is the public header for C consumers; the sx:: core headers are a
# private implementation dependency (never re-exposed).
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/sonicboom/capi.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/sonicboom)
target_include_directories(sonicboom_capi
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  # core/src is private internal state (the decision registry, printed by
  # boom_explain_*), never re-exposed through capi.h.
  PRIVATE ${CMAKE_SOURCE_DIR}/core/include ${CMAKE_SOURCE_DIR}/core/src)

# Build info for boom_build_info(). The commit and tag come from the generated
# header written at build time by cmake/WriteBuildTag.cmake (rewritten only when
# the revision changes, so an unchanged build does not recompile this object);
# the CUDA architectures nvcc really compiles and the LLVM/MLIR that was linked
# are resolved in the top-level CMakeLists.txt and compiled in as string
# literals; see capi.h. The platform comes from the compiler's own target, so it
# follows a cross build rather than the builder's uname.
add_dependencies(sonicboom_capi sonicboom_build_tag tts_embedded music_embedded)
target_include_directories(sonicboom_capi PRIVATE
  ${CMAKE_BINARY_DIR}/generated)
if(CMAKE_SYSTEM_PROCESSOR)
  set(SONICBOOM_BUILD_PLATFORM "${CMAKE_SYSTEM_PROCESSOR}")
else()
  set(SONICBOOM_BUILD_PLATFORM "unknown")
endif()
target_compile_definitions(sonicboom_capi PRIVATE
  BOOM_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
  BOOM_BUILD_CUDA_ENABLED=$<IF:$<BOOL:${SONICBOOM_USE_CUDA}>,1,0>
  BOOM_BUILD_VULKAN_ENABLED=$<IF:$<BOOL:${SONICBOOM_USE_VULKAN}>,1,0>
  SONICBOOM_USE_VULKAN=$<IF:$<BOOL:${SONICBOOM_USE_VULKAN}>,1,0>
  SONICBOOM_USE_IMAGE_CODECS=$<IF:$<BOOL:${SONICBOOM_USE_IMAGE_CODECS}>,1,0>
  SONICBOOM_EMBEDDED_RUNTIME=$<IF:$<BOOL:${SONICBOOM_EMBEDDED_RUNTIME}>,1,0>
  BOOM_BUILD_CUDA_ARCHS="${SONICBOOM_BUILD_CUDA_ARCHS}"
  BOOM_BUILD_CUDA_TOOLKIT="${SONICBOOM_BUILD_CUDA_TOOLKIT}"
  BOOM_BUILD_LLVM_VERSION="${SONICBOOM_BUILD_LLVM_VERSION}"
  BOOM_BUILD_LLVM_MAJOR=${SONICBOOM_BUILD_LLVM_MAJOR}   # a number, not a literal
  BOOM_BUILD_LLVM_ORIGIN="${SONICBOOM_BUILD_LLVM_ORIGIN}"
  BOOM_BUILD_PLATFORM="${SONICBOOM_BUILD_PLATFORM}")
