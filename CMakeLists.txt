cmake_minimum_required(VERSION 3.25)

# Resolve Xcode macOS SDK before project() probes compilers.
execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-path
    OUTPUT_VARIABLE _DYNAMO_PRE_SDK
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _DYNAMO_PRE_SDK_RC
)
if(_DYNAMO_PRE_SDK_RC EQUAL 0 AND EXISTS "${_DYNAMO_PRE_SDK}")
    set(CMAKE_OSX_SYSROOT "${_DYNAMO_PRE_SDK}" CACHE PATH "macOS SDK" FORCE)
endif()
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Apple Silicon arm64" FORCE)

project(inkling-2-mini-dynamo VERSION 0.18.0 LANGUAGES C CXX OBJCXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Metal4)
include(CTest)

option(DYNAMO_USE_HOMEBREW_DEPS "Use Homebrew simdjson/llhttp/fmt when installed" ON)
option(DYNAMO_BUILD_TESTS "Build unit tests under tests/" ON)

# Common compiler flags
add_library(dynamo_compile_opts INTERFACE)
target_compile_options(dynamo_compile_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Wno-unused-parameter -fobjc-arc -fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX,OBJCXX>>:-O3 -mcpu=native>
)

# Public frozen Step-0 header interface
add_library(dynamo_headers INTERFACE)
target_include_directories(dynamo_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(dynamo_headers INTERFACE dynamo_compile_opts)

# Optional Homebrew C/C++ dependencies (simdjson, llhttp, fmt)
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

# Metal 4 frameworks interface
add_library(dynamo_metal_frameworks INTERFACE)
target_link_libraries(dynamo_metal_frameworks INTERFACE
    "-framework Metal"
    "-framework Foundation"
)

# -----------------------------------------------------------------------------
# Offline Metal 4.0 Shader Compilation (shaders/*.metal -> dynamo.metallib)
# Shaders named *nax*.metal or *prefill*.metal or *screen*.metal compile with
# -ffast-math; all rows-exact decode/verify/sampler kernels compile IEEE-strict.
# -----------------------------------------------------------------------------
file(GLOB _ALL_METAL_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")
set(_MTL_FAST "")
set(_MTL_STRICT "")
foreach(_s IN LISTS _ALL_METAL_SHADERS)
    get_filename_component(_fname "${_s}" NAME)
    if(_fname STREQUAL "common.metal")
        continue()
    elseif(_fname MATCHES "(nax|prefill|screen)")
        list(APPEND _MTL_FAST "${_s}")
    else()
        list(APPEND _MTL_STRICT "${_s}")
    endif()
endforeach()

set(DYNAMO_METALLIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/dynamo.metallib")
if(_MTL_FAST OR _MTL_STRICT)
    dynamo_add_metallib(
        TARGET dynamo_metallib
        OUTPUT "${DYNAMO_METALLIB_PATH}"
        INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${CMAKE_CURRENT_SOURCE_DIR}/include"
        FAST_MATH_SOURCES ${_MTL_FAST}
        IEEE_STRICT_SOURCES ${_MTL_STRICT}
    )
endif()

# -----------------------------------------------------------------------------
# Modular Phase 2 Libraries (auto-enabled as workers populate src/<module>/)
# Zero Phase 2 workers need to edit CMakeLists.txt!
# -----------------------------------------------------------------------------
function(_dynamo_add_module TARGET_NAME SRC_DIR)
    file(GLOB _srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.mm"
        "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_DIR}/*.c"
    )
    if(_srcs)
        add_library(${TARGET_NAME} STATIC ${_srcs})
        target_link_libraries(${TARGET_NAME} PUBLIC dynamo_headers ${ARGN})
        set(DYNAMO_HAS_MOD_${TARGET_NAME} TRUE PARENT_SCOPE)
    endif()
endfunction()

# Worker 1: Metal 4 runtime
_dynamo_add_module(dynamo_metal src/metal dynamo_metal_frameworks)
if(TARGET dynamo_metal AND TARGET dynamo_metallib)
    add_dependencies(dynamo_metal dynamo_metallib)
    target_compile_definitions(dynamo_metal PRIVATE DYNAMO_DEFAULT_METALLIB="${DYNAMO_METALLIB_PATH}")
endif()

# Workers 2 & 3: Kernel dispatch wrappers (MoE/GEMM + Attn/Loop)
set(_kernel_deps dynamo_metal_frameworks)
if(TARGET dynamo_metal)
    list(APPEND _kernel_deps dynamo_metal)
endif()
_dynamo_add_module(dynamo_kernels src/kernels ${_kernel_deps})

# Worker 5: KV pool, ring snapshots, SSD radix cache, scheduler
set(_cache_deps "")
if(TARGET dynamo_metal)
    list(APPEND _cache_deps dynamo_metal)
endif()
_dynamo_add_module(dynamo_cache src/cache ${_cache_deps})

# Worker 4: Inkling-2-Mini forward graph, weights mmap, DSpark drafter, sampler
set(_model_deps dynamo_metal_frameworks)
foreach(_m IN ITEMS dynamo_metal dynamo_kernels dynamo_cache)
    if(TARGET ${_m})
        list(APPEND _model_deps ${_m})
    endif()
endforeach()
_dynamo_add_module(dynamo_model src/model ${_model_deps})

# Worker 6a: Tokenizer, Inkling chat template, reasoning parser, JSON grammar
set(_tok_deps "")
if(TARGET dynamo::SIMDJSON)
    list(APPEND _tok_deps dynamo::SIMDJSON)
endif()
_dynamo_add_module(dynamo_tokenizer src/tokenizer ${_tok_deps})

# Worker 6b: Native HTTP/SSE OpenAI server & Prometheus /metrics
set(_srv_deps "")
foreach(_d IN ITEMS dynamo_tokenizer dynamo_model dynamo_cache dynamo_metal dynamo::SIMDJSON dynamo::LLHTTP dynamo::FMT)
    if(TARGET ${_d})
        list(APPEND _srv_deps ${_d})
    endif()
endforeach()
_dynamo_add_module(dynamo_server src/server ${_srv_deps})

# Executables
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_serve.cpp" AND TARGET dynamo_server)
    add_executable(dynamo-serve src/main_serve.cpp)
    target_link_libraries(dynamo-serve PRIVATE dynamo_server)
    if(TARGET dynamo_metallib)
        add_dependencies(dynamo-serve dynamo_metallib)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_bench.cpp" AND TARGET dynamo_model)
    add_executable(dynamo-bench src/main_bench.cpp)
    target_link_libraries(dynamo-bench PRIVATE dynamo_model)
    if(TARGET dynamo_tokenizer)
        target_link_libraries(dynamo-bench PRIVATE dynamo_tokenizer)
    endif()
    if(TARGET dynamo_metallib)
        add_dependencies(dynamo-bench dynamo_metallib)
    endif()
endif()

# -----------------------------------------------------------------------------
# Per-Module Unit Tests (tests/test_*.cpp and tests/test_*.mm)
# -----------------------------------------------------------------------------
if(DYNAMO_BUILD_TESTS)
    file(GLOB _test_srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.mm"
    )
    foreach(_ts IN LISTS _test_srcs)
        get_filename_component(_tname "${_ts}" NAME_WE)
        add_executable(${_tname} "${_ts}")
        target_link_libraries(${_tname} PRIVATE dynamo_headers dynamo_metal_frameworks)
        foreach(_m IN ITEMS dynamo_server dynamo_tokenizer dynamo_model dynamo_cache dynamo_kernels dynamo_metal dynamo::SIMDJSON dynamo::LLHTTP dynamo::FMT)
            if(TARGET ${_m})
                target_link_libraries(${_tname} PRIVATE ${_m})
            endif()
        endforeach()
        if(TARGET dynamo_metallib)
            add_dependencies(${_tname} dynamo_metallib)
        endif()
        add_test(NAME ${_tname} COMMAND ${_tname})
    endforeach()
endif()
