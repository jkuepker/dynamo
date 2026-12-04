# cmake/DynamoModules.cmake — module & test auto-discovery helpers (roadmap §3.2, §3.4)
#
# Lanes never edit CMake: sources are discovered per module directory with CONFIGURE_DEPENDS globs.
#
#   dynamo_add_module(<target> <src_dir> [RECURSE]
#                     [DEPS <dep>...] [PRIVATE_DEPS <dep>...] [DEFINITIONS <def>...])
#       STATIC library from <src_dir>/*.{cpp,mm,c} (recursively with RECURSE). An empty or missing directory
#       yields NO target (empty-module tolerance). Deps that do not (yet) exist are skipped at generate time via
#       $<TARGET_NAME_IF_EXISTS:...>, so definition order never matters.
#
#   dynamo_add_family_tests(FAMILY <common|inkling2|qwen4|...> DIR <tests_dir>
#                           [DEPS <dep>...] [METALLIB_TARGETS <t>...] [GPU_TESTS <name>...])
#       One executable + ctest per <DIR>/test_*.{cpp,mm} (non-recursive), labelled <FAMILY>.
#       - Links `DYNAMO_TEST_DEPS_<name>` when that variable is set (per-test map), else DEPS.
#       - Every test gets DYNAMO_METALLIB_DIR in its environment and SKIP_RETURN_CODE 77.
#       - GPU_TESTS listed here additionally register `<name>_gpu` (`--gpu`, labels <FAMILY>;gpu) when
#         DYNAMO_GPU_TESTS=ON; weight-dependent suites exit 77 when bundles are absent.
#       - Binaries land in ${CMAKE_BINARY_DIR} (common) or ${CMAKE_BINARY_DIR}/tests/<FAMILY> (families).

include_guard(GLOBAL)

# Internal: wrap each dep in $<TARGET_NAME_IF_EXISTS:...>.
function(_dynamo_optional_deps OUT_VAR)
    set(_out "")
    foreach(_d IN LISTS ARGN)
        list(APPEND _out "$<TARGET_NAME_IF_EXISTS:${_d}>")
    endforeach()
    set(${OUT_VAR} "${_out}" PARENT_SCOPE)
endfunction()

function(dynamo_add_module TARGET_NAME SRC_DIR)
    cmake_parse_arguments(MOD "RECURSE" "" "DEPS;PRIVATE_DEPS;DEFINITIONS" ${ARGN})
    set(_abs_dir "${PROJECT_SOURCE_DIR}/${SRC_DIR}")
    if(NOT IS_DIRECTORY "${_abs_dir}")
        return()
    endif()
    set(_patterns "${_abs_dir}/*.cpp" "${_abs_dir}/*.mm" "${_abs_dir}/*.c")
    if(MOD_RECURSE)
        file(GLOB_RECURSE _srcs CONFIGURE_DEPENDS ${_patterns})
    else()
        file(GLOB _srcs CONFIGURE_DEPENDS ${_patterns})
    endif()
    if(NOT _srcs)
        return()
    endif()
    list(SORT _srcs)

    add_library(${TARGET_NAME} STATIC ${_srcs})
    _dynamo_optional_deps(_pub ${MOD_DEPS})
    _dynamo_optional_deps(_priv ${MOD_PRIVATE_DEPS})
    target_link_libraries(${TARGET_NAME} PUBLIC dynamo_headers ${_pub})
    if(_priv)
        target_link_libraries(${TARGET_NAME} PRIVATE ${_priv})
    endif()
    target_include_directories(${TARGET_NAME} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if(MOD_DEFINITIONS)
        target_compile_definitions(${TARGET_NAME} PRIVATE ${MOD_DEFINITIONS})
    endif()
endfunction()

function(dynamo_add_family_tests)
    cmake_parse_arguments(T "" "FAMILY;DIR" "DEPS;METALLIB_TARGETS;GPU_TESTS" ${ARGN})
    if(NOT T_FAMILY OR NOT T_DIR)
        message(FATAL_ERROR "dynamo_add_family_tests: FAMILY and DIR are required")
    endif()
    set(_abs_dir "${PROJECT_SOURCE_DIR}/${T_DIR}")
    if(NOT IS_DIRECTORY "${_abs_dir}")
        return()
    endif()
    file(GLOB _tests CONFIGURE_DEPENDS "${_abs_dir}/test_*.cpp" "${_abs_dir}/test_*.mm")
    list(SORT _tests)

    if(T_FAMILY STREQUAL "common")
        set(_out_dir "${CMAKE_BINARY_DIR}")
    else()
        set(_out_dir "${CMAKE_BINARY_DIR}/tests/${T_FAMILY}")
    endif()

    foreach(_src IN LISTS _tests)
        get_filename_component(_name "${_src}" NAME_WE)
        set(_target "${_name}")
        if(TARGET ${_target})
            set(_target "${T_FAMILY}_${_name}")
        endif()

        add_executable(${_target} "${_src}")
        set_target_properties(${_target} PROPERTIES
            OUTPUT_NAME "${_name}"
            RUNTIME_OUTPUT_DIRECTORY "${_out_dir}")

        if(DEFINED DYNAMO_TEST_DEPS_${_name})
            set(_deps ${DYNAMO_TEST_DEPS_${_name}})
        else()
            set(_deps ${T_DEPS})
        endif()
        _dynamo_optional_deps(_link ${_deps})
        target_link_libraries(${_target} PRIVATE dynamo_headers dynamo_metal_frameworks ${_link})
        target_include_directories(${_target} PRIVATE "${PROJECT_SOURCE_DIR}/src")

        foreach(_mt IN LISTS T_METALLIB_TARGETS)
            if(TARGET ${_mt})
                add_dependencies(${_target} ${_mt})
            endif()
        endforeach()

        set(_test_name "${_name}")
        if(NOT T_FAMILY STREQUAL "common")
            set(_test_name "${T_FAMILY}/${_name}")
        endif()
        add_test(NAME ${_test_name} COMMAND ${_target})
        set_tests_properties(${_test_name} PROPERTIES
            LABELS "${T_FAMILY}"
            ENVIRONMENT "DYNAMO_METALLIB_DIR=${DYNAMO_METALLIB_DIR}"
            SKIP_RETURN_CODE 77)

        if(DYNAMO_GPU_TESTS AND _name IN_LIST T_GPU_TESTS)
            add_test(NAME ${_test_name}_gpu COMMAND ${_target} --gpu)
            set_tests_properties(${_test_name}_gpu PROPERTIES
                LABELS "${T_FAMILY};gpu"
                ENVIRONMENT "DYNAMO_METALLIB_DIR=${DYNAMO_METALLIB_DIR}"
                SKIP_RETURN_CODE 77)
        endif()
    endforeach()
endfunction()
