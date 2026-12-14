add_library(torchfea_topology_objects OBJECT weighted_material.cpp fskew_penalty.cpp)
set_target_properties(
    torchfea_topology_objects
    PROPERTIES POSITION_INDEPENDENT_CODE ON
               CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN YES)
target_link_libraries(torchfea_topology_objects PRIVATE torchfea_kernel)
if(MSVC)
    target_compile_options(torchfea_topology_objects PRIVATE /utf-8 /bigobj)
endif()

add_library(torchfea_topology STATIC $<TARGET_OBJECTS:torchfea_topology_objects>)
# Link the registration units even when the executable only reads a model.
target_sources(torchfea_topology INTERFACE $<TARGET_OBJECTS:torchfea_topology_objects>)
target_include_directories(torchfea_topology PUBLIC "${PROJECT_SOURCE_DIR}/modules")
target_link_libraries(torchfea_topology PUBLIC torchfea_kernel)

if(TORCHFEA_BUILD_EXAMPLES)
    add_executable(topology_test example/topology_test.cpp)
    target_link_libraries(topology_test PRIVATE torchfea_topology)
endif()

if(BUILD_TESTING)
    foreach(test_name IN ITEMS weighted_material fskew topology_sensitivity)
        add_executable(test_${test_name} tests/test_${test_name}.cpp)
        target_include_directories(test_${test_name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpp")
        target_link_libraries(test_${test_name} PRIVATE torchfea_topology)
        add_test(NAME ${test_name} COMMAND test_${test_name})
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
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
    if(TARGET torchfea_cli AND Python3_Interpreter_FOUND)
        set_tests_properties(topology_sensitivity PROPERTIES FIXTURES_SETUP topology_model)
        add_test(NAME topology_cli
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_topology_cli.py"
                         "$<TARGET_FILE:torchfea_cli>" "${CMAKE_CURRENT_BINARY_DIR}/topology.tfea")
        set_tests_properties(topology_cli PROPERTIES FIXTURES_REQUIRED topology_model ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
endif()
