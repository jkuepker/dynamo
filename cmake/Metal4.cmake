# cmake/Metal4.cmake — macOS Xcode 27.2 / Metal 4.0 + NAX (mpp::tensor_ops) toolchain helper
#
# CRITICAL: Always pass `--sdk macosx` to `xcrun`. Bare `xcrun --show-sdk-version`
# can fail when xcrun_db defaults to a stale CommandLineTools SDK path outside Xcode.app.

if(NOT APPLE)
    message(FATAL_ERROR "inkling-2-mini-dynamo requires macOS Apple Silicon with Metal 4 SDK.")
endif()

execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-path
    OUTPUT_VARIABLE DYNAMO_MACOS_SDK
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _sdk_path_rc
)
if(NOT _sdk_path_rc EQUAL 0 OR NOT EXISTS "${DYNAMO_MACOS_SDK}")
    message(FATAL_ERROR "Failed to locate macOS SDK via `xcrun --sdk macosx --show-sdk-path`.")
endif()

execute_process(
    COMMAND xcrun --sdk macosx --show-sdk-version
    OUTPUT_VARIABLE DYNAMO_MACOS_SDK_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _sdk_ver_rc
)

execute_process(
    COMMAND xcrun --sdk macosx -f metal
    OUTPUT_VARIABLE DYNAMO_METAL_COMPILER
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _metal_rc
)
execute_process(
    COMMAND xcrun --sdk macosx -f metallib
    OUTPUT_VARIABLE DYNAMO_METALLIB_TOOL
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _metallib_rc
)

if(NOT _metal_rc EQUAL 0 OR NOT _metallib_rc EQUAL 0)
    message(FATAL_ERROR "Failed to locate Metal 4 compiler/metallib via `xcrun --sdk macosx -f metal|metallib`.")
endif()

set(CMAKE_OSX_SYSROOT "${DYNAMO_MACOS_SDK}" CACHE PATH "macOS SDK resolved via xcrun --sdk macosx" FORCE)
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target Apple Silicon arm64" FORCE)

message(STATUS "Dynamo macOS SDK:      ${DYNAMO_MACOS_SDK} (v${DYNAMO_MACOS_SDK_VERSION})")
message(STATUS "Dynamo Metal compiler: ${DYNAMO_METAL_COMPILER}")
message(STATUS "Dynamo metallib tool:  ${DYNAMO_METALLIB_TOOL}")

# dynamo_add_metallib(
#   TARGET <custom_target_name>
#   OUTPUT <path/to/dynamo.metallib>
#   [INCLUDE_DIRS <dir1> ...]
#   [FAST_MATH_SOURCES <file1.metal> ...]
#   [IEEE_STRICT_SOURCES <file2.metal> ...]
# )
function(dynamo_add_metallib)
    set(options)
    set(oneValueArgs TARGET OUTPUT)
    set(multiValueArgs INCLUDE_DIRS FAST_MATH_SOURCES IEEE_STRICT_SOURCES)
    cmake_parse_arguments(MTL "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(_air_files "")
    set(_inc_flags "")
    foreach(_dir IN LISTS MTL_INCLUDE_DIRS)
        list(APPEND _inc_flags "-I${_dir}")
    endforeach()

    # Collect common header dependencies so shader edits trigger rebuilds.
    set(_shader_headers "")
    foreach(_dir IN LISTS MTL_INCLUDE_DIRS)
        file(GLOB _hdrs CONFIGURE_DEPENDS "${_dir}/*.h" "${_dir}/*.metalh" "${_dir}/common.metal")
        list(APPEND _shader_headers ${_hdrs})
    endforeach()

    set(_air_dir "${CMAKE_CURRENT_BINARY_DIR}/air_${MTL_TARGET}")
    file(MAKE_DIRECTORY "${_air_dir}")

    foreach(_src IN LISTS MTL_FAST_MATH_SOURCES)
        get_filename_component(_abs_src "${_src}" ABSOLUTE)
        get_filename_component(_stem "${_abs_src}" NAME_WE)
        set(_air "${_air_dir}/${_stem}.air")
        add_custom_command(
            OUTPUT "${_air}"
            COMMAND "${DYNAMO_METAL_COMPILER}"
                    -std=metal4.0
                    -isysroot "${DYNAMO_MACOS_SDK}"
                    -O3
                    -ffast-math
                    ${_inc_flags}
                    -c "${_abs_src}"
                    -o "${_air}"
            DEPENDS "${_abs_src}" ${_shader_headers}
            COMMENT "Metal 4.0 (fast-math) ${_stem}.metal -> ${_stem}.air"
            VERBATIM
        )
        list(APPEND _air_files "${_air}")
    endforeach()

    foreach(_src IN LISTS MTL_IEEE_STRICT_SOURCES)
        get_filename_component(_abs_src "${_src}" ABSOLUTE)
        get_filename_component(_stem "${_abs_src}" NAME_WE)
        set(_air "${_air_dir}/${_stem}.air")
        add_custom_command(
            OUTPUT "${_air}"
            COMMAND "${DYNAMO_METAL_COMPILER}"
                    -std=metal4.0
                    -isysroot "${DYNAMO_MACOS_SDK}"
                    -O3
                    -fno-fast-math
                    ${_inc_flags}
                    -c "${_abs_src}"
                    -o "${_air}"
            DEPENDS "${_abs_src}" ${_shader_headers}
            COMMENT "Metal 4.0 (IEEE-strict) ${_stem}.metal -> ${_stem}.air"
            VERBATIM
        )
        list(APPEND _air_files "${_air}")
    endforeach()

    if(_air_files)
        get_filename_component(_out_dir "${MTL_OUTPUT}" DIRECTORY)
        file(MAKE_DIRECTORY "${_out_dir}")
        add_custom_command(
            OUTPUT "${MTL_OUTPUT}"
            COMMAND "${DYNAMO_METALLIB_TOOL}" ${_air_files} -o "${MTL_OUTPUT}"
            DEPENDS ${_air_files}
            COMMENT "Linking Metal 4.0 library ${MTL_OUTPUT}"
            VERBATIM
        )
        add_custom_target(${MTL_TARGET} ALL DEPENDS "${MTL_OUTPUT}")
    endif()
endfunction()
