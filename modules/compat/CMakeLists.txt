add_library(torchfea_compat STATIC numpy_archive.cpp legacy_model.cpp mesh.cpp loads.cpp)
target_include_directories(torchfea_compat PUBLIC "${PROJECT_SOURCE_DIR}/modules")
target_link_libraries(torchfea_compat PUBLIC torchfea_kernel PRIVATE zip)
set_target_properties(torchfea_compat PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(torchfea_compat PRIVATE /utf-8 /bigobj)
endif()

add_executable(torchfea_convert convert.cpp)
target_link_libraries(torchfea_convert PRIVATE torchfea_compat)

if(BUILD_TESTING)
    add_executable(test_compat tests/test_compat.cpp)
    target_link_libraries(test_compat PRIVATE torchfea_compat)
    add_test(NAME compat COMMAND test_compat "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        "${PROJECT_BINARY_DIR}/tests/compat")
    set_tests_properties(compat PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
