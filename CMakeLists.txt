cmake_minimum_required(VERSION 3.20)
project(TorchFEA LANGUAGES C CXX)

include(cmake/find_libtorch.cmake)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND IS_DIRECTORY "${TORCH_INSTALL_PREFIX}/../torch.libs")
    list(APPEND CMAKE_BUILD_RPATH "${TORCH_INSTALL_PREFIX}/../torch.libs")
    add_link_options("LINKER:-rpath-link,${TORCH_INSTALL_PREFIX}/../torch.libs")
endif()

add_subdirectory(thirdparty EXCLUDE_FROM_ALL)

add_library(torchfea_kernel STATIC
    src/kernel/logging.cpp
    src/kernel/controller.cpp
    src/kernel/serialization/archive.cpp
    src/kernel/serialization/definition.cpp
    src/kernel/serialization/load.cpp
    src/kernel/solver/static/result.cpp
    src/kernel/energy_provider.cpp
    src/kernel/part/part.cpp
    src/kernel/part/elements/materials/linear_elastic.cpp
    src/kernel/part/elements/materials/neo_hookean.cpp
    src/kernel/inp/inp.cpp
    src/kernel/inp/import.cpp
    src/kernel/inp/export.cpp
    src/kernel/inp/mesh.cpp
    src/kernel/inp/parse.cpp
    src/kernel/inp/records.cpp
    src/kernel/inp/text.cpp
    src/kernel/part/elements/base.cpp
    src/kernel/part/elements/dimension3/element_3d.cpp
    src/kernel/part/elements/dimension3/c3d4.cpp
    src/kernel/part/elements/dimension3/c3d6.cpp
    src/kernel/part/elements/dimension3/c3d8.cpp
    src/kernel/part/elements/dimension3/c3d10.cpp
    src/kernel/part/elements/dimension3/c3d15.cpp
    src/kernel/part/elements/dimension3/c3d20.cpp
    src/kernel/part/elements/dimension3/surfaces/surfaces.cpp
    src/kernel/part/elements/dimension3/surfaces/base_surface.cpp
    src/kernel/part/elements/dimension3/surfaces/t3.cpp
    src/kernel/part/elements/dimension3/surfaces/t6.cpp
    src/kernel/part/elements/dimension3/surfaces/q4.cpp
    src/kernel/part/elements/dimension3/surfaces/q8.cpp
    src/kernel/assembly/reference_point.cpp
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
    src/kernel/solver/static/sensitivity_analyzer.cpp
    src/kernel/solver/static/solver.cpp)
set_source_files_properties(src/kernel/assembly/loads/contact_base.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ckdtree")
target_compile_features(torchfea_kernel PUBLIC cxx_std_20)
target_include_directories(torchfea_kernel PUBLIC src/include)
target_include_directories(torchfea_kernel SYSTEM PRIVATE thirdparty/eigen)
find_package(Threads REQUIRED)
target_link_libraries(torchfea_kernel PUBLIC torch Threads::Threads PRIVATE zip torchfea_zlib ${CMAKE_DL_LIBS})
set_target_properties(torchfea_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(torchfea_kernel PRIVATE /utf-8 /bigobj)
endif()

option(TORCHFEA_BUILD_EXAMPLES "Build native kernel examples" ON)
if(TORCHFEA_BUILD_EXAMPLES)
    add_executable(pressure_test example/kernel/pressure_test.cpp)
    target_link_libraries(pressure_test PRIVATE torchfea_kernel)
    target_compile_definitions(pressure_test PRIVATE
        TORCHFEA_EXAMPLE_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/example/pressure")
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(test_name IN ITEMS static_kernel solid_elements surfaces couple component_parameters neo_hookean inp archive loads)
        add_executable(test_${test_name} tests/cpp/test_${test_name}.cpp)
        target_link_libraries(test_${test_name} PRIVATE torchfea_kernel)
        if(test_name STREQUAL "inp")
            add_test(NAME ${test_name} COMMAND test_${test_name}
                "${CMAKE_CURRENT_BINARY_DIR}/tests/inp" "${CMAKE_CURRENT_SOURCE_DIR}/example/models/C3D4.inp")
        elseif(test_name STREQUAL "archive" OR test_name STREQUAL "loads")
            add_test(NAME ${test_name} COMMAND test_${test_name} "${CMAKE_CURRENT_BINARY_DIR}/tests/${test_name}")
        else()
            add_test(NAME ${test_name} COMMAND test_${test_name})
        endif()
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
endif()
