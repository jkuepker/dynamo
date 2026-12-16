# cmake/Metal4.cmake — macOS Xcode 27.2 / Metal 4.0 + NAX (mpp::tensor_ops) toolchain helper (roadmap §3.1, §3.3)
#
# CRITICAL: Always pass `--sdk macosx` to `xcrun`. Bare `xcrun --show-sdk-version` can resolve a stale
# CommandLineTools SDK outside Xcode.app.
#
# Provides:
#   dynamo_classify_metal_sources(<fast_var> <strict_var> <file.metal>...)
#   dynamo_add_common_air(TARGET <t> INCLUDE_DIRS <dir>... SOURCES <file.metal>...)
#   dynamo_add_metallib(TARGET <t> FAMILY <family> OUTPUT <file.metallib>
#                       [INCLUDE_DIRS <dir>...]
#                       [SOURCES <file.metal>...]              # auto-classified by file name
#                       [FAST_MATH_SOURCES <file.metal>...]    # explicit -ffast-math
#                       [IEEE_STRICT_SOURCES <file.metal>...]  # explicit -fno-fast-math
#                       [COMMON_TARGET <t>])                   # link shaders/common AIR from dynamo_add_common_air

if(NOT APPLE)
    message(FATAL_ERROR "dynamo requires macOS Apple Silicon with the Metal 4 SDK.")
endif()

execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-path
    OUTPUT_VARIABLE DYNAMO_MACOS_SDK
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _dyn_sdk_path_rc
)
if(NOT _dyn_sdk_path_rc EQUAL 0 OR NOT EXISTS "${DYNAMO_MACOS_SDK}")
    message(FATAL_ERROR "Failed to locate macOS SDK via `xcrun --sdk macosx --show-sdk-path`.")
endif()

execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-version
    OUTPUT_VARIABLE DYNAMO_MACOS_SDK_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _dyn_sdk_ver_rc
)
if(NOT _dyn_sdk_ver_rc EQUAL 0)
    message(FATAL_ERROR "Failed to query SDK version via `xcrun --sdk macosx --show-sdk-version`.")
endif()

execute_process(
    COMMAND xcrun --sdk macosx -f metal
    OUTPUT_VARIABLE DYNAMO_METAL_COMPILER
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _dyn_metal_rc
)
execute_process(
    COMMAND xcrun --sdk macosx -f metallib
    OUTPUT_VARIABLE DYNAMO_METALLIB_TOOL
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _dyn_metallib_rc
)
if(NOT _dyn_metal_rc EQUAL 0 OR NOT _dyn_metallib_rc EQUAL 0
   OR NOT EXISTS "${DYNAMO_METAL_COMPILER}" OR NOT EXISTS "${DYNAMO_METALLIB_TOOL}")
    message(FATAL_ERROR "Failed to locate Metal 4 compiler/metallib via `xcrun --sdk macosx -f metal|metallib`.")
endif()

set(CMAKE_OSX_SYSROOT "${DYNAMO_MACOS_SDK}" CACHE PATH "macOS SDK resolved via xcrun --sdk macosx" FORCE)
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target Apple Silicon arm64" FORCE)

message(STATUS "Dynamo macOS SDK:      ${DYNAMO_MACOS_SDK} (v${DYNAMO_MACOS_SDK_VERSION})")
message(STATUS "Dynamo Metal compiler: ${DYNAMO_METAL_COMPILER}")
message(STATUS "Dynamo metallib tool:  ${DYNAMO_METALLIB_TOOL}")

# Fixed Metal 4 flags shared by every shader (standard + math mode are appended per file).
set(DYNAMO_METAL_STD_41_SOURCES "dyn_nax_probe_i2.metal;dyn_dq_gemm_nax_i2.metal;qw4_dq_moe_prefill_nax_i2.metal" CACHE STRING "Optional Metal sources requiring -std=metal4.1 (e.g. *_i2*.metal)" FORCE)
set(DYNAMO_METAL_BASE_FLAGS -isysroot "${DYNAMO_MACOS_SDK}" -O3)
if(DYNAMO_WERROR)
    list(APPEND DYNAMO_METAL_BASE_FLAGS -Werror)
endif()

# Fast-math file-name rule (AGENTS.md §1.5): *{nax,prefill,screen}*.metal => -ffast-math, all else IEEE-strict.
set(DYNAMO_METAL_FAST_MATH_REGEX "(nax|prefill|screen)")

# dynamo_classify_metal_sources(<fast_var> <strict_var> <file.metal>...)
# Splits sources by the file-name rule. Headers (*.h, *.metalh) and legacy `common.metal` are never compiled
# standalone.
function(dynamo_classify_metal_sources FAST_VAR STRICT_VAR)
    set(_fast "")
    set(_strict "")
    foreach(_src IN LISTS ARGN)
        get_filename_component(_fname "${_src}" NAME)
        if(NOT _fname MATCHES "\\.metal$" OR _fname STREQUAL "common.metal")
            continue()
        elseif(_fname MATCHES "${DYNAMO_METAL_FAST_MATH_REGEX}")
            list(APPEND _fast "${_src}")
        else()
            list(APPEND _strict "${_src}")
        endif()
    endforeach()
    set(${FAST_VAR} "${_fast}" PARENT_SCOPE)
    set(${STRICT_VAR} "${_strict}" PARENT_SCOPE)
endfunction()

# Internal: header dependencies (*.h, *.metalh) of the given include directories.
function(_dynamo_metal_header_deps OUT_VAR)
    set(_hdrs_all "")
    foreach(_dir IN LISTS ARGN)
        file(GLOB _hdrs CONFIGURE_DEPENDS "${_dir}/*.h" "${_dir}/*.metalh")
        list(APPEND _hdrs_all ${_hdrs})
    endforeach()
    list(REMOVE_DUPLICATES _hdrs_all)
    set(${OUT_VAR} "${_hdrs_all}" PARENT_SCOPE)
endfunction()

# Internal: add one .metal -> .air custom command. Appends the .air path to AIR_LIST_VAR in the caller.
function(_dynamo_metal_compile_air SRC AIR_DIR MATH_FLAG MATH_LABEL INC_FLAGS_VAR HDR_DEPS_VAR AIR_LIST_VAR)
    get_filename_component(_abs_src "${SRC}" ABSOLUTE)
    get_filename_component(_stem "${_abs_src}" NAME_WE)
    get_filename_component(_src_name "${_abs_src}" NAME)
    get_filename_component(_air_leaf "${AIR_DIR}" NAME)
    set(_std_flag -std=metal4.0)
    set(_ver_label "4.0")
    if("${_abs_src}" IN_LIST DYNAMO_METAL_STD_41_SOURCES OR "${_src_name}" IN_LIST DYNAMO_METAL_STD_41_SOURCES)
        set(_std_flag -std=metal4.1)
        set(_ver_label "4.1")
    endif()
    set(_air "${AIR_DIR}/${_stem}.air")
    add_custom_command(
        OUTPUT "${_air}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${AIR_DIR}"
        COMMAND "${DYNAMO_METAL_COMPILER}"
                ${_std_flag}
                ${DYNAMO_METAL_BASE_FLAGS}
                ${MATH_FLAG}
                ${${INC_FLAGS_VAR}}
                -c "${_abs_src}"
                -o "${_air}"
        DEPENDS "${_abs_src}" ${${HDR_DEPS_VAR}}
        COMMENT "Metal ${_ver_label} (${MATH_LABEL}) ${_air_leaf}/${_stem}.metal -> air/${_air_leaf}/${_stem}.air"
        VERBATIM
    )
    set(_list ${${AIR_LIST_VAR}})
    list(APPEND _list "${_air}")
    set(${AIR_LIST_VAR} "${_list}" PARENT_SCOPE)
endfunction()

# dynamo_add_common_air(TARGET <t> INCLUDE_DIRS <dir>... SOURCES <file.metal>...)
# Compiles shared `shaders/common/*.metal` kernels ONCE into ${CMAKE_CURRENT_BINARY_DIR}/air/common/<stem>.air.
# Family metallibs link them via COMMON_TARGET (target-level dependency => no parallel duplicate rules).
# No sources => no target.
function(dynamo_add_common_air)
    cmake_parse_arguments(AIR "" "TARGET" "INCLUDE_DIRS;SOURCES" ${ARGN})
    if(NOT AIR_TARGET)
        message(FATAL_ERROR "dynamo_add_common_air: TARGET is required")
    endif()
    dynamo_classify_metal_sources(_fast _strict ${AIR_SOURCES})
    if(NOT _fast AND NOT _strict)
        return()
    endif()

    set(_inc_flags "")
    foreach(_dir IN LISTS AIR_INCLUDE_DIRS)
        list(APPEND _inc_flags "-I${_dir}")
    endforeach()
    _dynamo_metal_header_deps(_hdr_deps ${AIR_INCLUDE_DIRS})

    set(_air_dir "${CMAKE_CURRENT_BINARY_DIR}/air/common")
    set(_air_files "")
    foreach(_src IN LISTS _fast)
        _dynamo_metal_compile_air("${_src}" "${_air_dir}" -ffast-math "fast-math" _inc_flags _hdr_deps _air_files)
    endforeach()
    foreach(_src IN LISTS _strict)
        _dynamo_metal_compile_air("${_src}" "${_air_dir}" -fno-fast-math "IEEE-strict" _inc_flags _hdr_deps _air_files)
    endforeach()

    add_custom_target(${AIR_TARGET} DEPENDS ${_air_files})
    set_property(TARGET ${AIR_TARGET} PROPERTY DYNAMO_AIR_FILES "${_air_files}")
endfunction()

# dynamo_add_metallib(TARGET <t> FAMILY <family> OUTPUT <file> [INCLUDE_DIRS ...] [SOURCES ...]
#                     [FAST_MATH_SOURCES ...] [IEEE_STRICT_SOURCES ...] [COMMON_TARGET <t>])
# Family AIR goes to ${CMAKE_CURRENT_BINARY_DIR}/air/<family>/<stem>.air; the output metallib links
# common AIR (if any) + family AIR. No sources => no target.
function(dynamo_add_metallib)
    cmake_parse_arguments(MTL "" "TARGET;FAMILY;OUTPUT;COMMON_TARGET"
                          "INCLUDE_DIRS;SOURCES;FAST_MATH_SOURCES;IEEE_STRICT_SOURCES" ${ARGN})
    if(NOT MTL_TARGET OR NOT MTL_FAMILY OR NOT MTL_OUTPUT)
        message(FATAL_ERROR "dynamo_add_metallib: TARGET, FAMILY and OUTPUT are required")
    endif()
    if(MTL_FAMILY STREQUAL "common")
        message(FATAL_ERROR "dynamo_add_metallib: FAMILY 'common' is reserved for dynamo_add_common_air")
    endif()

    dynamo_classify_metal_sources(_auto_fast _auto_strict ${MTL_SOURCES})
    set(_fast ${MTL_FAST_MATH_SOURCES} ${_auto_fast})
    set(_strict ${MTL_IEEE_STRICT_SOURCES} ${_auto_strict})
    list(REMOVE_DUPLICATES _fast)
    list(REMOVE_DUPLICATES _strict)

    set(_common_air "")
    if(MTL_COMMON_TARGET AND TARGET ${MTL_COMMON_TARGET})
        get_property(_common_air TARGET ${MTL_COMMON_TARGET} PROPERTY DYNAMO_AIR_FILES)
    endif()
    if(NOT _fast AND NOT _strict AND NOT _common_air)
        return()
    endif()

    set(_inc_flags "")
    foreach(_dir IN LISTS MTL_INCLUDE_DIRS)
        list(APPEND _inc_flags "-I${_dir}")
    endforeach()
    _dynamo_metal_header_deps(_hdr_deps ${MTL_INCLUDE_DIRS})

    set(_air_dir "${CMAKE_CURRENT_BINARY_DIR}/air/${MTL_FAMILY}")
    set(_air_files "")
    foreach(_src IN LISTS _fast)
        _dynamo_metal_compile_air("${_src}" "${_air_dir}" -ffast-math "fast-math" _inc_flags _hdr_deps _air_files)
    endforeach()
    foreach(_src IN LISTS _strict)
        _dynamo_metal_compile_air("${_src}" "${_air_dir}" -fno-fast-math "IEEE-strict" _inc_flags _hdr_deps _air_files)
    endforeach()

    get_filename_component(_out_dir "${MTL_OUTPUT}" DIRECTORY)
    get_filename_component(_out_name "${MTL_OUTPUT}" NAME)
    add_custom_command(
        OUTPUT "${MTL_OUTPUT}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_out_dir}"
        COMMAND "${DYNAMO_METALLIB_TOOL}" ${_common_air} ${_air_files} -o "${MTL_OUTPUT}"
        DEPENDS ${_common_air} ${_air_files}
        COMMENT "Linking Metal 4.0 library ${_out_name} (${MTL_FAMILY})"
        VERBATIM
    )
    add_custom_target(${MTL_TARGET} ALL DEPENDS "${MTL_OUTPUT}")
    if(_common_air)
        add_dependencies(${MTL_TARGET} ${MTL_COMMON_TARGET})
    endif()
    set_property(TARGET ${MTL_TARGET} PROPERTY DYNAMO_METALLIB_FILE "${MTL_OUTPUT}")
    set_property(TARGET ${MTL_TARGET} PROPERTY DYNAMO_METAL_FAMILY "${MTL_FAMILY}")
endfunction()
