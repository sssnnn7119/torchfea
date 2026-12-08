cmake_minimum_required(VERSION 3.20)
project(TorchFEA LANGUAGES C CXX)

find_package(Torch CONFIG REQUIRED)
add_subdirectory(thirdparty EXCLUDE_FROM_ALL)

include(cmake/model_sources.cmake)

add_library(torchfea_kernel STATIC
    src/kernel/inp/records.cpp
    src/kernel/inp/parse.cpp
    src/kernel/inp/inp.cpp
    src/kernel/controller.cpp
    src/kernel/interfaces.cpp
    src/kernel/model_hash.cpp
    src/kernel/detail/numpy_archive.cpp
    src/kernel/converters/inp.cpp
    src/kernel/converters/export.cpp
    src/kernel/model/assembly.cpp
    src/kernel/model/boundarys/base.cpp
    src/kernel/model/boundarys/boundary_condition.cpp
    src/kernel/model/boundarys/boundary_condition_rp.cpp
    src/kernel/model/constraints/base.cpp
    src/kernel/model/constraints/couple.cpp
    src/kernel/model/elements/base.cpp
    src/kernel/model/elements/dimension3/c3d10.cpp
    src/kernel/model/elements/dimension3/c3d15.cpp
    src/kernel/model/elements/dimension3/c3d20.cpp
    src/kernel/model/elements/dimension3/c3d4.cpp
    src/kernel/model/elements/dimension3/c3d6.cpp
    src/kernel/model/elements/dimension3/c3d8.cpp
    src/kernel/model/elements/dimension3/element_3d.cpp
    src/kernel/model/elements/dimension3/surfaces/base_surface.cpp
    src/kernel/model/elements/dimension3/surfaces/q4.cpp
    src/kernel/model/elements/dimension3/surfaces/q8.cpp
    src/kernel/model/elements/dimension3/surfaces/surfaces.cpp
    src/kernel/model/elements/dimension3/surfaces/t3.cpp
    src/kernel/model/elements/dimension3/surfaces/t6.cpp
    src/kernel/model/elements/elements.cpp
    src/kernel/model/elements/materials/arruda_boyce.cpp
    src/kernel/model/elements/materials/gent.cpp
    src/kernel/model/elements/materials/invariant_hyperelastic.cpp
    src/kernel/model/elements/materials/linear_elastic.cpp
    src/kernel/model/elements/materials/materials.cpp
    src/kernel/model/elements/materials/mooney_rivlin.cpp
    src/kernel/model/elements/materials/neo_hookean.cpp
    src/kernel/model/elements/materials/neo_hookean_lnj.cpp
    src/kernel/model/elements/materials/ogden.cpp
    src/kernel/model/elements/materials/yeoh.cpp
    src/kernel/model/instance.cpp
    src/kernel/model/loads/base.cpp
    src/kernel/model/loads/body_force.cpp
    src/kernel/model/loads/concentrate_force.cpp
    src/kernel/model/loads/contact.cpp
    src/kernel/model/loads/contact_base.cpp
    src/kernel/model/loads/contact_self.cpp
    src/kernel/model/loads/continuous_load.cpp
    src/kernel/model/loads/moment.cpp
    src/kernel/model/loads/penalty_dof.cpp
    src/kernel/model/loads/penalty_joint.cpp
    src/kernel/model/loads/pressure.cpp
    src/kernel/model/loads/single_dof_joint.cpp
    src/kernel/model/loads/spherical_joint.cpp
    src/kernel/model/loads/spring.cpp
    src/kernel/model/loads/spring_rp_point.cpp
    src/kernel/model/loads/spring_rp_rp.cpp
    src/kernel/model/obj_base.cpp
    src/kernel/model/part.cpp
    src/kernel/model/part_mesh.cpp
    src/kernel/model/reference_point.cpp
    src/kernel/model/surfaces.cpp
    src/kernel/model/work_condition.cpp
    src/kernel/solver/base_solver.cpp
    src/kernel/solver/sparse_solver.cpp
    src/kernel/solver/static/result.cpp
    src/kernel/solver/static/sensitivity.cpp
    src/kernel/solver/static/solver.cpp
    thirdparty/ckdtree/build.cxx
    thirdparty/ckdtree/query_pairs.cxx
    thirdparty/ckdtree/sparse_distances.cxx
    src/kernel/utils/rotation.cpp
)
set_source_files_properties(src/kernel/model/loads/contact_base.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ckdtree")
target_compile_features(torchfea_kernel PUBLIC cxx_std_20)
target_include_directories(torchfea_kernel PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/include>"
)
target_include_directories(torchfea_kernel PRIVATE "${model_source_dir}")
if(MSVC)
    target_compile_options(torchfea_kernel PRIVATE /utf-8 /bigobj)
endif()
target_include_directories(torchfea_kernel SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/eigen")
target_link_libraries(torchfea_kernel PUBLIC torch PRIVATE superlu zip torchfea_zlib)
option(TORCHFEA_ENABLE_PARDISO "Try the native PARDISO runtime on x86 before SuperLU" ON)
if(TORCHFEA_ENABLE_PARDISO)
    target_compile_definitions(torchfea_kernel PRIVATE TORCHFEA_ENABLE_PARDISO)
    target_link_libraries(torchfea_kernel PRIVATE ${CMAKE_DL_LIBS})
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_inp tests/cpp/test_inp.cpp)
    target_link_libraries(test_inp PRIVATE torchfea_kernel)
    add_test(NAME inp COMMAND test_inp)
    set_tests_properties(inp PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

    add_executable(test_static_assembly tests/cpp/test_static_assembly.cpp)
    target_link_libraries(test_static_assembly PRIVATE torchfea_kernel)
    add_test(NAME static_assembly COMMAND test_static_assembly)
    set_tests_properties(static_assembly PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

    add_executable(test_contact tests/cpp/test_contact.cpp)
    target_link_libraries(test_contact PRIVATE torchfea_kernel)
    add_test(NAME contact COMMAND test_contact)
    set_tests_properties(contact PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

    add_executable(test_loads tests/cpp/test_loads.cpp)
    target_link_libraries(test_loads PRIVATE torchfea_kernel)
    add_test(NAME loads COMMAND test_loads)
    set_tests_properties(loads PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

    option(TORCHFEA_TEST_PYTHON_REFERENCE "Compare static solver, solid and surface outputs with the pinned Python source" OFF)
    if(TORCHFEA_TEST_PYTHON_REFERENCE)
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        add_executable(test_persistence tests/cpp/test_persistence.cpp)
        target_link_libraries(test_persistence PRIVATE torchfea_kernel)
        add_test(NAME persistence_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/persistence.py"
                    "$<TARGET_FILE:test_persistence>")
        set_tests_properties(persistence_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_executable(test_joint_chain tests/cpp/test_joint_chain.cpp)
        target_link_libraries(test_joint_chain PRIVATE torchfea_kernel)
        add_test(NAME joint_chain_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/joint_chain.py"
                    "$<TARGET_FILE:test_joint_chain>")
        set_tests_properties(joint_chain_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_executable(test_export tests/cpp/test_export.cpp)
        target_link_libraries(test_export PRIVATE torchfea_kernel)
        add_test(NAME abaqus_export_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/abaqus_export.py"
                    "$<TARGET_FILE:test_export>")
        set_tests_properties(abaqus_export_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_test(NAME inp_roundtrip_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/inp.py"
                    "$<TARGET_FILE:test_inp>")
        set_tests_properties(inp_roundtrip_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_executable(test_part_mesh tests/cpp/test_part_mesh.cpp)
        target_link_libraries(test_part_mesh PRIVATE torchfea_kernel)
        add_test(NAME part_mesh_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/part_mesh.py"
                    "$<TARGET_FILE:test_part_mesh>")
        set_tests_properties(part_mesh_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_test(NAME contact_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/contact.py"
                    "$<TARGET_FILE:test_contact>")
        set_tests_properties(contact_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_test(NAME loads_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/loads.py"
                    "$<TARGET_FILE:test_loads>")
        set_tests_properties(loads_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_test(NAME static_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/static_assembly.py"
                    "$<TARGET_FILE:test_static_assembly>")
        set_tests_properties(static_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        add_executable(test_solid_reference tests/cpp/test_solid_reference.cpp)
        target_link_libraries(test_solid_reference PRIVATE torchfea_kernel)
        add_test(NAME solid_python_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/solid_elements.py"
                    "$<TARGET_FILE:test_solid_reference>")
        set_tests_properties(solid_python_reference PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()

    add_executable(test_solid_elements tests/cpp/test_solid_elements.cpp)
    target_link_libraries(test_solid_elements PRIVATE torchfea_kernel)
    add_test(NAME solid_elements COMMAND test_solid_elements)
    set_tests_properties(solid_elements PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    add_executable(test_materials tests/cpp/test_materials.cpp)
    target_link_libraries(test_materials PRIVATE torchfea_kernel)
    add_test(NAME materials COMMAND test_materials)
    add_executable(test_rotation tests/cpp/test_rotation.cpp)
    target_link_libraries(test_rotation PRIVATE torchfea_kernel)
    add_test(NAME rotation COMMAND test_rotation)
    add_executable(test_sparse_solver tests/cpp/test_sparse_solver.cpp)
    target_link_libraries(test_sparse_solver PRIVATE torchfea_kernel)
    add_test(NAME sparse_solver COMMAND test_sparse_solver)
    add_test(NAME sparse_solver_missing_pardiso COMMAND test_sparse_solver missing-pardiso)
    set_tests_properties(sparse_solver_missing_pardiso PROPERTIES
        ENVIRONMENT "PYPARDISO_MKL_RT=${CMAKE_CURRENT_BINARY_DIR}/missing-mkl-runtime")
    set_tests_properties(sparse_solver PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
