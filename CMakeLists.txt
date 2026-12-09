cmake_minimum_required(VERSION 3.20)
project(TorchFEA LANGUAGES C CXX)

include(cmake/find_libtorch.cmake)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND IS_DIRECTORY "${TORCH_INSTALL_PREFIX}/../torch.libs")
    # Also resolve the OpenBLAS/Fortran dependencies bundled by Linux Torch wheels.
    list(APPEND CMAKE_BUILD_RPATH "${TORCH_INSTALL_PREFIX}/../torch.libs")
    add_link_options("LINKER:-rpath-link,${TORCH_INSTALL_PREFIX}/../torch.libs")
endif()
add_subdirectory(thirdparty EXCLUDE_FROM_ALL)

add_library(torchfea_kernel STATIC
    src/kernel/inp/records.cpp
    src/kernel/inp/parse.cpp
    src/kernel/inp/inp.cpp
    src/kernel/controller.cpp
    src/kernel/logging.cpp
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
set_target_properties(torchfea_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(torchfea_kernel PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/include>"
)
if(MSVC)
    target_compile_options(torchfea_kernel PRIVATE /utf-8 /bigobj)
endif()
target_include_directories(torchfea_kernel SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/eigen")
target_link_libraries(torchfea_kernel PUBLIC torch PRIVATE zip torchfea_zlib ${CMAKE_DL_LIBS})

include(cmake/find_cad.cmake)
if(TARGET torchfea_cad_sdk)
    target_sources(torchfea_kernel PRIVATE
        src/kernel/cad/operations.cpp src/kernel/cad/history.cpp src/kernel/cad/brep.cpp
        src/kernel/cad/meshing.cpp src/kernel/cad/topology.cpp src/kernel/cad/archive.cpp)
    target_compile_definitions(torchfea_kernel PUBLIC TORCHFEA_HAS_CAD=1)
    target_link_libraries(torchfea_kernel PUBLIC torchfea_cad_sdk)
endif()

option(TORCHFEA_BUILD_EXAMPLES "Build the kernel and C API pressure examples" ON)
option(TORCHFEA_BUILD_CAPI "Build the C99-compatible shared library" ON)
option(TORCHFEA_BUILD_CPP "Build the C++ wrapper over the public C API" ON)
option(TORCHFEA_BUILD_PYTHON "Build the Python wrapper over the public C API" OFF)
if(TORCHFEA_BUILD_CAPI)
    add_library(torchfea SHARED src/torchfea.cpp)
    target_compile_features(torchfea PRIVATE cxx_std_20)
    target_compile_definitions(torchfea PRIVATE TORCHFEA_BUILD_SHARED)
    target_include_directories(torchfea PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>")
    target_link_libraries(torchfea PRIVATE torchfea_kernel)
    set_target_properties(torchfea PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES
        VERSION 1.0.0
        SOVERSION 1)
    if(MSVC)
        target_compile_options(torchfea PRIVATE /utf-8 /bigobj)
    endif()
    if(TORCHFEA_BUILD_EXAMPLES)
        add_executable(pressure_test_c example/c/pressure_test.c)
        set_target_properties(pressure_test_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
        target_link_libraries(pressure_test_c PRIVATE torchfea)
    endif()
    include(GNUInstallDirs)
    install(TARGETS torchfea EXPORT TorchFEATargets
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES include/torchfea.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    if(TORCHFEA_BUILD_CPP)
        add_subdirectory(cpp)
    endif()
    if(TORCHFEA_BUILD_PYTHON)
        add_subdirectory(python)
    endif()
    include(CMakePackageConfigHelpers)
    configure_package_config_file(cmake/TorchFEAConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/TorchFEAConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TorchFEA")
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/TorchFEAConfigVersion.cmake"
        VERSION 1.1.7 COMPATIBILITY SameMajorVersion)
    install(EXPORT TorchFEATargets NAMESPACE TorchFEA::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TorchFEA")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/TorchFEAConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/TorchFEAConfigVersion.cmake" cmake/find_libtorch.cmake
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TorchFEA")
endif()

if(TORCHFEA_BUILD_PYTHON AND NOT TORCHFEA_BUILD_CAPI)
    message(FATAL_ERROR "The Python wrapper requires TORCHFEA_BUILD_CAPI=ON")
endif()

if(TORCHFEA_BUILD_EXAMPLES)
    add_subdirectory(example/kernel)
    if(TARGET torchfea_cpp)
        add_subdirectory(example/cpp)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    if(TARGET torchfea_cpp)
        add_executable(test_cpp_wrapper tests/cpp/test_cpp_wrapper.cpp)
        target_link_libraries(test_cpp_wrapper PRIVATE torchfea_cpp)
        add_test(NAME cpp_wrapper COMMAND test_cpp_wrapper)
        set_tests_properties(cpp_wrapper PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
    if(TORCHFEA_BUILD_PYTHON)
        add_test(NAME python_wrapper COMMAND "${TORCHFEA_PYTHON_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_bindings.py")
        set_tests_properties(python_wrapper PROPERTIES
            ENVIRONMENT "OMP_NUM_THREADS=1;PYTHONPATH=${TORCHFEA_PYTHON_PACKAGE_ROOT}")
        if(TORCHFEA_BUILD_EXAMPLES AND TARGET torchfea_cpp)
            add_test(NAME examples_agree COMMAND "${TORCHFEA_PYTHON_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_examples.py"
                "$<TARGET_FILE:pressure_test_kernel>" "$<TARGET_FILE:pressure_test_c>"
                "$<TARGET_FILE:pressure_test_cpp>"
                "${CMAKE_CURRENT_SOURCE_DIR}/example/python/pressure_test.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/pressure.inp")
            set_tests_properties(examples_agree PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "OMP_NUM_THREADS=1;PYTHONPATH=${TORCHFEA_PYTHON_PACKAGE_ROOT}")
        endif()
    endif()
    if(TORCHFEA_BUILD_CAPI)
        add_executable(test_capi tests/cpp/test_capi.c)
        set_target_properties(test_capi PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
        target_link_libraries(test_capi PRIVATE torchfea)
        if(UNIX)
            target_link_libraries(test_capi PRIVATE m)
        endif()
        add_test(NAME capi COMMAND test_capi
            "${CMAKE_CURRENT_BINARY_DIR}/capi-model.npz"
            "${CMAKE_CURRENT_BINARY_DIR}/capi-result.npz")

        add_executable(test_capi_autograd tests/cpp/test_capi_autograd.cpp)
        target_link_libraries(test_capi_autograd PRIVATE torchfea torchfea_kernel)
        add_test(NAME capi_autograd COMMAND test_capi_autograd)

        add_executable(test_capi_loader tests/cpp/test_capi_loader.c)
        set_target_properties(test_capi_loader PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
        target_include_directories(test_capi_loader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(test_capi_loader PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(test_capi_loader torchfea)
        add_test(NAME capi_loader COMMAND test_capi_loader "$<TARGET_FILE:torchfea>")
        set_tests_properties(capi capi_autograd capi_loader PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()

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

    add_executable(test_model_hash tests/cpp/test_model_hash.cpp)
    target_link_libraries(test_model_hash PRIVATE torchfea_kernel)
    add_test(NAME model_hash COMMAND test_model_hash
        "${CMAKE_CURRENT_BINARY_DIR}/hash-model.npz"
        "${CMAKE_CURRENT_BINARY_DIR}/hash-result.npz")
    set_tests_properties(model_hash PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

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
