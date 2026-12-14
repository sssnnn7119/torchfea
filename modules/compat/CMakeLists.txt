add_library(torchfea_compat STATIC numpy_archive.cpp legacy_model.cpp mesh.cpp loads.cpp)
target_include_directories(torchfea_compat PUBLIC "${PROJECT_SOURCE_DIR}/modules")
target_link_libraries(torchfea_compat PUBLIC torchfea_kernel PRIVATE zip)
set_target_properties(torchfea_compat PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(torchfea_compat PRIVATE /utf-8 /bigobj)
endif()

if(TARGET torchfea_cli)
    target_link_libraries(torchfea_cli PRIVATE torchfea_compat)
    target_compile_definitions(torchfea_cli PRIVATE TORCHFEA_ENABLE_COMPAT)
endif()

if(BUILD_TESTING)
    add_executable(test_compat tests/test_compat.cpp)
    target_link_libraries(test_compat PRIVATE torchfea_compat)
    add_test(NAME compat COMMAND test_compat "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        "${PROJECT_BINARY_DIR}/tests/compat")
    set_tests_properties(compat PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    if(TARGET torchfea_cli AND Python3_Interpreter_FOUND)
        add_test(NAME compat_cli COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_compat_cli.py" "$<TARGET_FILE:torchfea_cli>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi-model.npz")
        set_tests_properties(compat_cli PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
endif()
