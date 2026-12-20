cmake_minimum_required(VERSION 3.20)
project(TorchFEA LANGUAGES C CXX)

include(cmake/find_libtorch.cmake)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND IS_DIRECTORY "${TORCH_INSTALL_PREFIX}/../torch.libs")
    list(APPEND CMAKE_BUILD_RPATH "${TORCH_INSTALL_PREFIX}/../torch.libs")
    add_link_options("LINKER:-rpath-link,${TORCH_INSTALL_PREFIX}/../torch.libs")
endif()

add_subdirectory(thirdparty EXCLUDE_FROM_ALL)

add_library(
    torchfea_kernel STATIC
    src/kernel/logging.cpp
    src/kernel/component.cpp
    src/kernel/controller.cpp
    src/kernel/assembly/work_condition.cpp
    src/kernel/serialization/archive.cpp
    src/kernel/solver/static/result.cpp
    src/kernel/energy_provider.cpp
    src/kernel/part/part.cpp
    src/kernel/part/surface/surface.cpp
    src/kernel/part/elements/materials/base.cpp
    src/kernel/part/elements/materials/linear_elastic.cpp
    src/kernel/part/elements/materials/neo_hookean.cpp
    src/kernel/part/elements/materials/invariant_hyperelastic.cpp
    src/kernel/part/elements/materials/neo_hookean_lnj.cpp
    src/kernel/part/elements/materials/mooney_rivlin.cpp
    src/kernel/part/elements/materials/yeoh.cpp
    src/kernel/part/elements/materials/gent.cpp
    src/kernel/part/elements/materials/arruda_boyce.cpp
    src/kernel/part/elements/materials/ogden.cpp
    src/kernel/inp/inp.cpp
    src/kernel/inp/import.cpp
    src/kernel/inp/export.cpp
    src/kernel/inp/material.cpp
    src/kernel/inp/mesh.cpp
    src/kernel/inp/parse.cpp
    src/kernel/inp/records.cpp
    src/kernel/inp/text.cpp
    src/kernel/part/elements/base.cpp
    src/kernel/part/elements/dimension3/element_3d.cpp
    src/kernel/part/elements/dimension3/element_energy.cpp
    src/kernel/part/elements/dimension3/c3d4.cpp
    src/kernel/part/elements/dimension3/c3d6.cpp
    src/kernel/part/elements/dimension3/c3d8.cpp
    src/kernel/part/elements/dimension3/c3d10.cpp
    src/kernel/part/elements/dimension3/c3d15.cpp
    src/kernel/part/elements/dimension3/c3d20.cpp
    src/kernel/part/surface/surfaces.cpp
    src/kernel/part/surface/base_surface.cpp
    src/kernel/part/surface/t3.cpp
    src/kernel/part/surface/t6.cpp
    src/kernel/part/surface/q4.cpp
    src/kernel/part/surface/q8.cpp
    src/kernel/assembly/reference_point.cpp
    src/kernel/assembly/constraints/base.cpp
    src/kernel/assembly/constraints/couple.cpp
    src/kernel/utils/rotation.cpp
    src/kernel/assembly/assembly.cpp
    src/kernel/assembly/instance.cpp
    src/kernel/assembly/loads/base.cpp
    src/kernel/assembly/loads/concentrate_force.cpp
    src/kernel/assembly/loads/moment.cpp
    src/kernel/assembly/loads/body_force.cpp
    src/kernel/assembly/loads/penalty_dof.cpp
    src/kernel/assembly/loads/spring_rp_rp.cpp
    src/kernel/assembly/loads/spring_rp_point.cpp
    src/kernel/assembly/loads/penalty_joint.cpp
    src/kernel/assembly/loads/single_dof_joint.cpp
    src/kernel/assembly/loads/spherical_joint.cpp
    src/kernel/assembly/loads/contact_base.cpp
    src/kernel/assembly/loads/contact.cpp
    src/kernel/assembly/loads/contact_self.cpp
    thirdparty/ckdtree/build.cxx
    thirdparty/ckdtree/query_pairs.cxx
    thirdparty/ckdtree/sparse_distances.cxx
    src/kernel/assembly/loads/pressure.cpp
    src/kernel/assembly/boundarys/base.cpp
    src/kernel/assembly/boundarys/boundary_condition_rp.cpp
    src/kernel/assembly/boundarys/boundary_condition.cpp
    src/kernel/solver/sparse_solver.cpp
    src/kernel/solver/task_scheduler.cpp
    src/kernel/solver/static/solver.cpp)
target_precompile_headers(torchfea_kernel PRIVATE <torch/types.h>)
set_source_files_properties(src/kernel/logging.cpp thirdparty/ckdtree/build.cxx thirdparty/ckdtree/query_pairs.cxx
                            thirdparty/ckdtree/sparse_distances.cxx PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
set_source_files_properties(src/kernel/assembly/loads/contact_base.cpp
                            PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ckdtree")
target_compile_features(torchfea_kernel PUBLIC cxx_std_20)
target_include_directories(torchfea_kernel PUBLIC src/include)
target_include_directories(torchfea_kernel SYSTEM PRIVATE thirdparty/eigen)
find_package(Threads REQUIRED)
target_link_libraries(
    torchfea_kernel
    PUBLIC torch Threads::Threads
    PRIVATE zip torchfea_zlib ${CMAKE_DL_LIBS})
set_target_properties(torchfea_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Link every kernel object into final binaries so each component's static registration runs.
# Intermediate static libraries forward these objects to their consumers.
target_sources(
    torchfea_kernel
    INTERFACE
        "$<$<IN_LIST:$<TARGET_PROPERTY:TYPE>,EXECUTABLE;SHARED_LIBRARY;MODULE_LIBRARY>:$<TARGET_OBJECTS:torchfea_kernel>>"
)
if(MSVC)
    target_compile_options(torchfea_kernel PRIVATE /utf-8 /bigobj)
    # MSBuild parallelizes projects. Ninja already schedules individual source
    # files.
    if(CMAKE_GENERATOR MATCHES "^Visual Studio" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_compile_options(torchfea_kernel PRIVATE /MP2)
    endif()
endif()

option(TORCHFEA_ENABLE_SENSITIVITY "Enable static sensitivities and load Jacobians" ON)
if(TORCHFEA_ENABLE_SENSITIVITY)
    add_subdirectory(modules/sensitivity)
endif()

option(TORCHFEA_BUILD_CAPI "Build the public C99 shared library" ON)
if(TORCHFEA_BUILD_CAPI)
    include(GNUInstallDirs)
    add_library(
        torchfea_capi SHARED
        src/api/common.cpp
        src/api/tensor.cpp
        src/api/inp.cpp
        src/api/cad.cpp
        src/api/materials.cpp
        src/api/topology.cpp
        src/api/elements.cpp
        src/api/part.cpp
        src/api/assembly.cpp
        src/api/loads.cpp
        src/api/controller.cpp
        src/api/solver.cpp
        src/api/sensitivity.cpp)
    target_precompile_headers(torchfea_capi PRIVATE "src/api/common.h")
    add_library(TorchFEA::capi ALIAS torchfea_capi)
    target_link_libraries(torchfea_capi PRIVATE torchfea_kernel)
    if(TORCHFEA_ENABLE_SENSITIVITY)
        target_link_libraries(torchfea_capi PRIVATE torchfea_sensitivity)
        target_compile_definitions(torchfea_capi PUBLIC TORCHFEA_ENABLE_SENSITIVITY)
    endif()
    target_include_directories(torchfea_capi PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                                                    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
    target_compile_definitions(torchfea_capi PRIVATE TORCHFEA_BUILDING_CAPI)
    set_target_properties(
        torchfea_capi
        PROPERTIES OUTPUT_NAME torchfea
                   EXPORT_NAME capi
                   CXX_VISIBILITY_PRESET hidden
                   VISIBILITY_INLINES_HIDDEN YES)
    if(MSVC)
        target_compile_options(torchfea_capi PRIVATE /utf-8 /bigobj)
    endif()

    # Windows exports the public functions through TORCHFEA_API in torchfea.h.
    if(APPLE)
        target_link_options(torchfea_capi PRIVATE "LINKER:-exported_symbol,_torchfea_*")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(torchfea_export_map "${CMAKE_CURRENT_BINARY_DIR}/torchfea.map")
        file(
            GENERATE
            OUTPUT "${torchfea_export_map}"
            CONTENT "{ global: torchfea_*; local: *; };\n")
        target_link_options(torchfea_capi PRIVATE "LINKER:--version-script=${torchfea_export_map}")
        set_property(
            TARGET torchfea_capi
            APPEND
            PROPERTY LINK_DEPENDS "${torchfea_export_map}")
    endif()

    add_library(torchfea_cpp INTERFACE)
    add_library(TorchFEA::cpp ALIAS torchfea_cpp)
    target_compile_features(torchfea_cpp INTERFACE cxx_std_20)
    target_link_libraries(torchfea_cpp INTERFACE TorchFEA::capi)
    set_target_properties(torchfea_cpp PROPERTIES EXPORT_NAME cpp)
    if(MSVC)
        target_compile_options(torchfea_cpp INTERFACE /utf-8 /EHsc)
    endif()

    # The ctypes package loads the runtime next to its Python entry point.
    set(runtime_destinations)
    if(TORCHFEA_PYTHON_PACKAGE)
        # Keep the DLL next to the ctypes package and install its import library for C++ consumers.
        set(runtime_destinations RUNTIME DESTINATION . LIBRARY DESTINATION . ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    endif()
    install(TARGETS torchfea_capi torchfea_cpp EXPORT TorchFEACapiTargets ${runtime_destinations})
    install(FILES include/torchfea.h include/torchfea.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(DIRECTORY include/torchfea DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" FILES_MATCHING PATTERN "*.hpp")
    install(
        EXPORT TorchFEACapiTargets
        FILE TorchFEAConfig.cmake
        NAMESPACE TorchFEA::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TorchFEA")
endif()

option(TORCHFEA_BUILD_EXAMPLES "Build the kernel, C and C++ API examples" ON)
if(TORCHFEA_BUILD_EXAMPLES)
    add_library(torchfea_example_output STATIC example/kernel/output.cpp)
    target_link_libraries(torchfea_example_output PUBLIC torchfea_kernel)
    if(TORCHFEA_BUILD_CAPI)
        add_executable(example_torchfea_cpp example/cpp/basic.cpp)
        target_link_libraries(example_torchfea_cpp PRIVATE TorchFEA::cpp)
        add_library(torchfea_example_c STATIC example/c/model.c example/c/output.c)
        target_link_libraries(torchfea_example_c PUBLIC TorchFEA::capi)
        set_target_properties(
            torchfea_example_c
            PROPERTIES C_STANDARD 99
                       C_STANDARD_REQUIRED YES
                       C_EXTENSIONS OFF)
    endif()
    foreach(example IN ITEMS pressure_test contact_test self_contact_test element_test surface_test)
        add_executable(${example} example/kernel/${example}.cpp)
        target_link_libraries(${example} PRIVATE torchfea_example_output)
        if(TORCHFEA_ENABLE_SENSITIVITY AND example STREQUAL "pressure_test")
            target_link_libraries(pressure_test PRIVATE torchfea_sensitivity)
        endif()
        if(TORCHFEA_BUILD_CAPI)
            add_executable(${example}_c example/c/${example}.c)
            set_target_properties(
                ${example}_c
                PROPERTIES C_STANDARD 99
                           C_STANDARD_REQUIRED YES
                           C_EXTENSIONS OFF)
            target_link_libraries(${example}_c PRIVATE torchfea_example_c)
        endif()
    endforeach()
endif()

include(CTest)
option(TORCHFEA_BUILD_CLI "Build and install the TorchFEA command-line solver" ON)
if(TORCHFEA_BUILD_CLI)
    add_subdirectory(applications/torchfea)
endif()
option(TORCHFEA_BUILD_PYTHON "Package the ctypes bindings with the C API" ON)
if(TORCHFEA_BUILD_CAPI AND TORCHFEA_BUILD_PYTHON)
    add_subdirectory(python)
endif()
if(BUILD_TESTING)
    if(TORCHFEA_BUILD_CAPI)
        set(torchfea_cpp_tests api tensor)
        if(TORCHFEA_ENABLE_SENSITIVITY)
            list(APPEND torchfea_cpp_tests sensitivity)
        endif()
        foreach(name IN LISTS torchfea_cpp_tests)
            add_executable(test_torchfea_cpp_${name} tests/cpp_api/test_${name}.cpp)
            target_link_libraries(test_torchfea_cpp_${name} PRIVATE TorchFEA::cpp)
            add_test(NAME torchfea_cpp_${name} COMMAND test_torchfea_cpp_${name})
            set_tests_properties(torchfea_cpp_${name} PROPERTIES LABELS cpp_api ENVIRONMENT "OMP_NUM_THREADS=1")
        endforeach()

        add_executable(test_capi tests/c/test_capi.c)
        set_target_properties(
            test_capi
            PROPERTIES C_STANDARD 99
                       C_STANDARD_REQUIRED YES
                       C_EXTENSIONS OFF)
        target_link_libraries(test_capi PRIVATE TorchFEA::capi)
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/capi")
        add_test(NAME capi COMMAND test_capi)
        set_tests_properties(capi PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" WORKING_DIRECTORY
                                             "${CMAKE_CURRENT_BINARY_DIR}/tests/capi")
        if(torch_package AND Python3_Interpreter_FOUND)
            add_test(NAME capi_graph
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_capi_graph.py"
                             "$<TARGET_FILE:torchfea_capi>")
            set_tests_properties(capi_graph PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
    foreach(
        test_name IN
        ITEMS static_kernel
              solid_elements
              solid_hessian
              surfaces
              couple
              component_parameters
              neo_hookean
              inp
              archive
              loads)
        add_executable(test_${test_name} tests/cpp/test_${test_name}.cpp)
        target_link_libraries(test_${test_name} PRIVATE torchfea_kernel)
        if(TORCHFEA_ENABLE_SENSITIVITY AND test_name MATCHES "^(static_kernel|inp|loads)$")
            target_link_libraries(test_${test_name} PRIVATE torchfea_sensitivity)
        endif()
        if(test_name STREQUAL "inp")
            add_test(NAME ${test_name} COMMAND test_${test_name} "${CMAKE_CURRENT_BINARY_DIR}/tests/inp"
                                               "${CMAKE_CURRENT_SOURCE_DIR}/example/models/pressure_c3d4.inp")
        elseif(test_name STREQUAL "archive" OR test_name STREQUAL "loads")
            add_test(NAME ${test_name} COMMAND test_${test_name} "${CMAKE_CURRENT_BINARY_DIR}/tests/${test_name}")
        else()
            add_test(NAME ${test_name} COMMAND test_${test_name})
        endif()
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
    set_tests_properties(static_kernel PROPERTIES TIMEOUT 120)
    if(TARGET torchfea_cli)
        add_test(NAME cli_version COMMAND torchfea_cli --version)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            set_tests_properties(archive PROPERTIES FIXTURES_SETUP archive_model)
            add_test(
                NAME cli
                COMMAND
                    "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/cli/check_solver.py"
                    "$<TARGET_FILE:torchfea_cli>" "${PROJECT_SOURCE_DIR}/example/models/beam.tfea"
                    "${PROJECT_BINARY_DIR}/tests/archive/model.tfea")
            set_tests_properties(cli PROPERTIES FIXTURES_REQUIRED archive_model ENVIRONMENT "OMP_NUM_THREADS=1")
            if(TARGET torchfea_python AND torch_package)
                set_property(
                    TEST cli
                    APPEND
                    PROPERTY ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/python"
                             "TORCHFEA_LIBRARY=$<TARGET_FILE:torchfea_capi>")
            endif()
        endif()
    endif()
endif()

option(TORCHFEA_ENABLE_COMPAT "Import legacy TorchFEA NPZ models" ON)
if(TORCHFEA_ENABLE_COMPAT)
    add_subdirectory(modules/compat)
endif()

option(TORCHFEA_ENABLE_TOPOLOGY "Enable pointwise material weighting and void stabilization" ON)
if(TORCHFEA_ENABLE_TOPOLOGY)
    add_subdirectory(modules/topology)
endif()

option(TORCHFEA_ENABLE_CAD "Enable CAD modeling and meshing through Gmsh" ON)
if(TORCHFEA_ENABLE_CAD)
    add_subdirectory(modules/cad)
endif()
