# bindings/python — the proof-of-concept ctypes client.
#
# Python is not a runtime dependency of SonicBoom. This directory exists only
# to demonstrate that the .def format and the C ABI are language-neutral, and
# its one test needs Python 3, Guile (for the comparison) and libsonicboom.so.

find_package(Python3 COMPONENTS Interpreter QUIET)
find_program(GUILE_EXECUTABLE guile)

if(Python3_Interpreter_FOUND AND GUILE_EXECUTABLE)
  # test_python_poc runs the same two-layer MLP through (sonicboom compile) in
  # Guile and through bindings/python/sonicboom_poc.py, and requires the
  # float32 outputs to be byte-identical on every backend the library has.
  # Neither side imports torch. It touches the GPU when the build has CUDA, so
  # it takes the GPU resource lock like the other GPU tests.
  add_test(
    NAME test_python_poc
    COMMAND ${CMAKE_COMMAND} -E env
            GUILE_AUTO_COMPILE=0
            LD_LIBRARY_PATH=$<TARGET_FILE_DIR:sonicboom>
            SONICBOOM_LIB=$<TARGET_FILE:sonicboom>
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_poc.py
            --guile ${GUILE_EXECUTABLE}
            --scheme-dir ${CMAKE_SOURCE_DIR}/bindings/guile/scheme)
  set_tests_properties(test_python_poc PROPERTIES
    LABELS quick RESOURCE_LOCK gpu_vram TIMEOUT 300)
  boom_mark_gpu(test_python_poc)
else()
  message(STATUS "bindings/python: test_python_poc skipped (needs Python 3 and Guile)")
endif()
