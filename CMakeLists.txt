cmake_minimum_required(VERSION 3.25)

# Resolve the Xcode macOS SDK BEFORE project() probes compilers (never bare `xcrun --show-sdk-*`).
execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-path
    OUTPUT_VARIABLE _DYNAMO_PRE_SDK
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _DYNAMO_PRE_SDK_RC
)
if(_DYNAMO_PRE_SDK_RC EQUAL 0 AND EXISTS "${_DYNAMO_PRE_SDK}")
    set(CMAKE_OSX_SYSROOT "${_DYNAMO_PRE_SDK}" CACHE PATH "macOS SDK" FORCE)
else()
    message(FATAL_ERROR "Failed to locate macOS SDK via `xcrun --sdk macosx --show-sdk-path`.")
endif()
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Apple Silicon arm64" FORCE)

project(dynamo VERSION 2.0.0 LANGUAGES C CXX OBJCXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

option(DYNAMO_USE_HOMEBREW_DEPS "Use Homebrew simdjson/llhttp/fmt when installed" ON)
option(DYNAMO_BUILD_TESTS "Build unit tests under tests/" ON)
option(DYNAMO_WERROR "Treat compiler and Metal warnings as errors (CI gate)" OFF)
option(DYNAMO_GPU_TESTS "Register weight-dependent `--gpu` ctest variants (exit 77 when bundles absent)" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Metal4)
include(DynamoModules)
include(CTest)

# -----------------------------------------------------------------------------
# Common compiler flags & public headers
# -----------------------------------------------------------------------------
add_library(dynamo_compile_opts INTERFACE)
target_compile_options(dynamo_compile_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Wno-unused-parameter -fobjc-arc -fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,OBJCXX>>:-O3 -mcpu=native>
)
if(DYNAMO_WERROR)
    target_compile_options(dynamo_compile_opts INTERFACE $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-Werror>)
endif()

# Public, family-agnostic frozen contracts (include/dynamo/)
add_library(dynamo_headers INTERFACE)
target_include_directories(dynamo_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(dynamo_headers INTERFACE dynamo_compile_opts armature::headers)

# -----------------------------------------------------------------------------
# Optional Homebrew C/C++ dependencies (simdjson, llhttp, fmt)
# -----------------------------------------------------------------------------
function(_dynamo_find_brew_lib NAME PKG HEADER LIBNAME)
    if(NOT DYNAMO_USE_HOMEBREW_DEPS)
        return()
    endif()
    set(_prefix "/opt/homebrew/opt/${PKG}")
    if(EXISTS "${_prefix}/include/${HEADER}")
        find_library(_DYNAMO_LIB_${NAME} NAMES ${LIBNAME} PATHS "${_prefix}/lib" NO_DEFAULT_PATH)
        if(_DYNAMO_LIB_${NAME})
            add_library(dynamo::${NAME} INTERFACE IMPORTED)
            target_include_directories(dynamo::${NAME} INTERFACE "${_prefix}/include")
            target_link_libraries(dynamo::${NAME} INTERFACE "${_DYNAMO_LIB_${NAME}}")
            target_compile_definitions(dynamo::${NAME} INTERFACE DYNAMO_HAS_${NAME}=1)
            set(DYNAMO_HAS_${NAME} TRUE PARENT_SCOPE)
            message(STATUS "Dynamo dep ${NAME}: ${_prefix} (${_DYNAMO_LIB_${NAME}})")
        endif()
    endif()
endfunction()

_dynamo_find_brew_lib(SIMDJSON simdjson simdjson.h simdjson)
_dynamo_find_brew_lib(LLHTTP   llhttp   llhttp.h   llhttp)
_dynamo_find_brew_lib(FMT      fmt      fmt/core.h fmt)

# -----------------------------------------------------------------------------
# Shared pure-C++20 CPU runtime: third_party/armature (pinned git submodule).
#   - Reuses dynamo's simdjson/llhttp/fmt (pre-defines the `armature::{SIMDJSON,LLHTTP,FMT}` targets that
#     ArmatureDeps.cmake otherwise discovers itself; absent => armature's own system/FetchContent fallback).
#   - Armature targets never link `dynamo_compile_opts` / OBJCXX flags (-fobjc-arc, -mcpu=native stay Dynamo-only);
#     armature is built as plain C++20 with its own flags (`ARMATURE_WERROR` follows `DYNAMO_WERROR`).
# -----------------------------------------------------------------------------
foreach(_arm_dep IN ITEMS SIMDJSON LLHTTP FMT)
    if(TARGET dynamo::${_arm_dep} AND NOT TARGET armature::${_arm_dep})
        add_library(armature::${_arm_dep} INTERFACE IMPORTED GLOBAL)
        target_link_libraries(armature::${_arm_dep} INTERFACE dynamo::${_arm_dep})
        target_compile_definitions(armature::${_arm_dep} INTERFACE ARMATURE_HAS_${_arm_dep}=1)
    endif()
endforeach()
set(ARMATURE_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(ARMATURE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ARMATURE_WERROR ${DYNAMO_WERROR} CACHE BOOL "" FORCE)
set(_armature_default_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/armature")
if(NOT EXISTS "${_armature_default_dir}/include/armature/hash.hpp")
    foreach(_cand IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/../armature"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../armature")
        if(EXISTS "${_cand}/include/armature/hash.hpp")
            get_filename_component(_armature_default_dir "${_cand}" REALPATH)
            break()
        endif()
    endforeach()
endif()
set(ARMATURE_SOURCE_DIR "${_armature_default_dir}" CACHE PATH "Path to armature source tree")
if(NOT EXISTS "${ARMATURE_SOURCE_DIR}/include/armature/hash.hpp" AND EXISTS "${_armature_default_dir}/include/armature/hash.hpp")
    set(ARMATURE_SOURCE_DIR "${_armature_default_dir}" CACHE PATH "Path to armature source tree" FORCE)
endif()
add_subdirectory("${ARMATURE_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/armature")

# Metal 4 frameworks interface
add_library(dynamo_metal_frameworks INTERFACE)
target_link_libraries(dynamo_metal_frameworks INTERFACE
    "-framework Metal"
    "-framework Foundation"
)

# -----------------------------------------------------------------------------
# Offline Metal 4.0 shader compilation: one .metallib per family (roadmap §3.3)
#   <family>.metallib = shaders/common AIR (compiled once, air/common/) + shaders/<family> AIR (air/<family>/)
#   *{nax,prefill,screen}*.metal => -ffast-math; everything else IEEE-strict -fno-fast-math.
# -----------------------------------------------------------------------------
set(DYNAMO_METALLIB_DIR "${CMAKE_BINARY_DIR}/metallib")
set(DYNAMO_MODEL_FAMILIES inkling2 qwen4 muse_glimmer nemochonk)

file(GLOB _dyn_common_metal CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/*.metal")
dynamo_add_common_air(
    TARGET dynamo_air_common
    INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SOURCES ${_dyn_common_metal}
)

set(DYNAMO_METALLIB_TARGETS "")
foreach(_fam IN LISTS DYNAMO_MODEL_FAMILIES)
    file(GLOB _dyn_fam_metal CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_fam}/*.metal")
    if(NOT _dyn_fam_metal)
        continue()  # e.g. shaders/qwen4/ before M2: no dynamo_metallib_qwen4 target
    endif()
    dynamo_add_metallib(
        TARGET dynamo_metallib_${_fam}
        FAMILY ${_fam}
        OUTPUT "${DYNAMO_METALLIB_DIR}/${_fam}.metallib"
        INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common"
                     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_fam}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/include"
        SOURCES ${_dyn_fam_metal}
        COMMON_TARGET dynamo_air_common
    )
    if(TARGET dynamo_metallib_${_fam})
        list(APPEND DYNAMO_METALLIB_TARGETS dynamo_metallib_${_fam})
    endif()
endforeach()
message(STATUS "Dynamo metallibs:      ${DYNAMO_METALLIB_TARGETS} -> ${DYNAMO_METALLIB_DIR}")

# -----------------------------------------------------------------------------
# Modular static libraries (roadmap §3.2). Empty module dir => no target; missing deps are skipped.
# Layering: metal <- format, kernels_common, cache <- model_<family> <- models (registry) <- executables.
# -----------------------------------------------------------------------------
dynamo_add_module(dynamo_metal src/metal DEPS dynamo_metal_frameworks)
if(TARGET dynamo_metal)
    # M1 compat: v0.18.0 device.mm autoloads DYNAMO_DEFAULT_METALLIB when load_metallib("") is called.
    # Points at the Inkling2 family library so Inkling behaviour is unchanged (string only; no build dependency).
    target_compile_definitions(dynamo_metal PRIVATE
        DYNAMO_DEFAULT_METALLIB="${DYNAMO_METALLIB_DIR}/inkling2.metallib")
endif()

# `armature::format` (frozen DYNAMO01/STATOR01 header + FITQ container parsers) is PUBLIC: `dynamo/format.hpp`
# aliases its types and re-exports its out-of-line accessors (`dynamoq_meta`, `fitq_meta`), so every consumer of
# dynamo_format links it transitively (plain C++20 target; no Objective-C++ flags reach it).
dynamo_add_module(dynamo_format src/format
    DEPS dynamo_metal armature::format armature::platform
    PRIVATE_DEPS dynamo::SIMDJSON)

dynamo_add_module(dynamo_kernels_common src/kernels
    DEPS dynamo_metal
    DEFINITIONS DYNAMO_DEFAULT_METALLIB_DIR="${DYNAMO_METALLIB_DIR}")

dynamo_add_module(dynamo_cache src/cache DEPS dynamo_metal armature::cache armature::platform)

# Tokenizer module is provided directly by `armature::tokenizer` (third_party/armature); `src/tokenizer/` keeps
# only the thin `tokenizer_internal.hpp` re-export, so no Dynamo-side library is built.
add_library(dynamo_tokenizer INTERFACE)
target_link_libraries(dynamo_tokenizer INTERFACE dynamo_headers armature::tokenizer)

foreach(_fam IN LISTS DYNAMO_MODEL_FAMILIES)
    dynamo_add_module(dynamo_model_${_fam} src/models/${_fam} RECURSE
        DEPS dynamo_format dynamo_kernels_common dynamo_cache dynamo_tokenizer dynamo_metal)
endforeach()

# Registry: src/models/*.cpp only (NON-recursive; family sources belong to dynamo_model_<family>).
dynamo_add_module(dynamo_models src/models
    DEPS dynamo_model_inkling2 dynamo_model_qwen4 dynamo_model_muse_glimmer dynamo_model_nemochonk)

# Server depends on tokenizer + public engine/model_registry headers; it does NOT link model libraries.
# Server delegates HTTP/SSE/OpenAI/Prometheus to `armature::server` via the thin `dynamo_server_bridge.cpp`.
dynamo_add_module(dynamo_server src/server
    DEPS dynamo_tokenizer armature::server armature::cache armature::runtime dynamo::LLHTTP dynamo::FMT dynamo::SIMDJSON)

# -----------------------------------------------------------------------------
# Executables (link only targets that exist; depend on every family metallib)
# -----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_serve.cpp" AND TARGET dynamo_server)
    add_executable(dynamo-serve src/main_serve.cpp)
    target_link_libraries(dynamo-serve PRIVATE dynamo_headers dynamo_server
        $<TARGET_NAME_IF_EXISTS:dynamo_models>)
    target_include_directories(dynamo-serve PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(DYNAMO_METALLIB_TARGETS)
        add_dependencies(dynamo-serve ${DYNAMO_METALLIB_TARGETS})
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_bench.cpp")
    add_executable(dynamo-bench src/main_bench.cpp)
    if(TARGET dynamo_models)
        target_link_libraries(dynamo-bench PRIVATE dynamo_headers dynamo_models)
    else()
        target_link_libraries(dynamo-bench PRIVATE dynamo_headers
            $<TARGET_NAME_IF_EXISTS:dynamo_tokenizer>)
    endif()
    target_include_directories(dynamo-bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(DYNAMO_METALLIB_TARGETS)
        add_dependencies(dynamo-bench ${DYNAMO_METALLIB_TARGETS})
    endif()
endif()

# -----------------------------------------------------------------------------
# ctest suite (roadmap §3.4)
#   tests/test_*.{cpp,mm}          label `common`, link only the common libraries they need
#   tests/<family>/test_*.{cpp,mm} label `<family>`, link dynamo_model_<family>
# -----------------------------------------------------------------------------
if(DYNAMO_BUILD_TESTS)
    # Per-test link map for common suites (unknown new common tests fall back to all common libraries).
    set(DYNAMO_TEST_DEPS_test_metal_runtime   dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_format          dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_format_fitq     dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_kernels_common  dynamo_kernels_common dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_kernels_fitq       dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_fitq_p6v_dense_dec   dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_fitq_p6v_moe_dec     dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_fitq_p6v_moe_prefill dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_fitq_p6v_dense_nax   dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_kernels_dq         dynamo_kernels_common dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_cache           dynamo_cache dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_wave7_research  dynamo_cache dynamo_format dynamo_metal)
    set(DYNAMO_TEST_DEPS_test_tokenizer       dynamo_tokenizer)
    set(DYNAMO_TEST_DEPS_test_server_contract dynamo_server dynamo_tokenizer)
    set(DYNAMO_TEST_DEPS_test_registry        dynamo_models)
    set(DYNAMO_TEST_DEPS_test_model_forward   dynamo_models)

    dynamo_add_family_tests(
        FAMILY common
        DIR tests
        DEPS dynamo_metal dynamo_format dynamo_kernels_common dynamo_cache dynamo_tokenizer
        METALLIB_TARGETS ${DYNAMO_METALLIB_TARGETS}
    )
    if(TARGET test_tokenizer AND EXISTS "${ARMATURE_SOURCE_DIR}/src")
        target_include_directories(test_tokenizer PRIVATE "${ARMATURE_SOURCE_DIR}/src")
    endif()

    foreach(_fam IN LISTS DYNAMO_MODEL_FAMILIES)
        dynamo_add_family_tests(
            FAMILY ${_fam}
            DIR tests/${_fam}
            DEPS dynamo_model_${_fam}
            METALLIB_TARGETS dynamo_metallib_${_fam}
            GPU_TESTS test_model_forward test_${_fam}_forward test_${_fam}_dflash test_${_fam}_dynamoq test_${_fam}_nax_draft16
        )
    endforeach()
endif()
