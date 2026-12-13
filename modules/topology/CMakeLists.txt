add_library(torchfea_topology_objects OBJECT
    weighted_material.cpp
    fskew_penalty.cpp)
set_target_properties(torchfea_topology_objects PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_link_libraries(torchfea_topology_objects PRIVATE torchfea_kernel)
if(MSVC)
    target_compile_options(torchfea_topology_objects PRIVATE /utf-8 /bigobj)
endif()

add_library(torchfea_topology STATIC $<TARGET_OBJECTS:torchfea_topology_objects>)
target_include_directories(torchfea_topology PUBLIC "${PROJECT_SOURCE_DIR}/modules")
target_link_libraries(torchfea_topology PUBLIC torchfea_kernel)

if(BUILD_TESTING)
    foreach(test_name IN ITEMS weighted_material fskew topology_sensitivity)
        add_executable(test_${test_name} tests/test_${test_name}.cpp)
        target_include_directories(test_${test_name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpp")
        target_link_libraries(test_${test_name} PRIVATE torchfea_topology)
        add_test(NAME ${test_name} COMMAND test_${test_name})
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
endif()
