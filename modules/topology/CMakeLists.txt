# Keep the registration objects in applications that only read topology archives.
add_library(torchfea_topology OBJECT weighted_material.cpp fskew_penalty.cpp)
target_link_libraries(torchfea_topology PUBLIC torchfea_kernel)
target_include_directories(torchfea_topology PUBLIC "${PROJECT_SOURCE_DIR}/modules")
set_target_properties(torchfea_topology PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(torchfea_topology PRIVATE /utf-8 /bigobj)
endif()
if(TARGET torchfea_capi)
    target_link_libraries(torchfea_capi PRIVATE torchfea_topology)
    target_compile_definitions(torchfea_capi PRIVATE TORCHFEA_ENABLE_TOPOLOGY)
endif()
if(TARGET torchfea_cli)
    target_link_libraries(torchfea_cli PRIVATE torchfea_topology)
endif()

if(TORCHFEA_BUILD_EXAMPLES)
    add_executable(topology_test example/topology_test.cpp)
    target_link_libraries(topology_test PRIVATE torchfea_topology)
    if(TORCHFEA_ENABLE_SENSITIVITY)
        target_link_libraries(topology_test PRIVATE torchfea_sensitivity)
    endif()
endif()

if(BUILD_TESTING)
    set(topology_tests weighted_material fskew)
    if(TORCHFEA_ENABLE_SENSITIVITY)
        list(APPEND topology_tests topology_sensitivity)
    endif()
    foreach(test_name IN LISTS topology_tests)
        add_executable(test_${test_name} tests/test_${test_name}.cpp)
        target_include_directories(test_${test_name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpp")
        target_link_libraries(test_${test_name} PRIVATE torchfea_topology)
        add_test(NAME ${test_name} COMMAND test_${test_name})
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
    if(TORCHFEA_ENABLE_SENSITIVITY)
        target_link_libraries(test_topology_sensitivity PRIVATE torchfea_sensitivity)
    endif()
    if(TARGET torchfea_capi)
        add_executable(test_topology_capi tests/test_topology_capi.c)
        set_target_properties(
            test_topology_capi
            PROPERTIES C_STANDARD 99
                       C_STANDARD_REQUIRED YES
                       C_EXTENSIONS OFF)
        target_link_libraries(test_topology_capi PRIVATE TorchFEA::capi)
        if(WIN32)
            set_target_properties(test_topology_capi PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
        endif()
        add_test(NAME topology_capi COMMAND test_topology_capi)
    endif()
    if(TARGET torchfea_python
       AND torch_package
       AND Python3_Interpreter_FOUND)
        add_test(NAME topology_python COMMAND "${Python3_EXECUTABLE}"
                                              "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_topology_bindings.py")
        set_tests_properties(
            topology_python
            PROPERTIES
                ENVIRONMENT
                "PYTHONPATH=${PROJECT_SOURCE_DIR}/python;TORCHFEA_LIBRARY=$<TARGET_FILE:torchfea_capi>;OMP_NUM_THREADS=1"
        )
    endif()
    if(TARGET test_topology_sensitivity AND TARGET torchfea_cli AND Python3_Interpreter_FOUND)
        set_tests_properties(topology_sensitivity PROPERTIES FIXTURES_SETUP topology_model)
        add_test(NAME topology_cli
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_topology_cli.py"
                         "$<TARGET_FILE:torchfea_cli>" "${CMAKE_CURRENT_BINARY_DIR}/topology.tfea")
        set_tests_properties(topology_cli PROPERTIES FIXTURES_REQUIRED topology_model ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
endif()
