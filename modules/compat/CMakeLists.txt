add_library(torchfea_compat STATIC numpy_archive.cpp legacy_model.cpp mesh.cpp loads.cpp)
target_include_directories(torchfea_compat PUBLIC "${PROJECT_SOURCE_DIR}/modules")
target_link_libraries(
    torchfea_compat
    PUBLIC torchfea_kernel
    PRIVATE zip)
set_target_properties(torchfea_compat PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(torchfea_compat PRIVATE /utf-8 /bigobj)
endif()

foreach(target IN ITEMS torchfea_cli torchfea_capi)
    if(TARGET ${target})
        target_link_libraries(${target} PRIVATE torchfea_compat)
        target_compile_definitions(${target} PRIVATE TORCHFEA_ENABLE_COMPAT)
    endif()
endforeach()

if(BUILD_TESTING)
    add_executable(test_compat tests/test_compat.cpp)
    target_link_libraries(test_compat PRIVATE torchfea_compat)
    add_test(NAME compat COMMAND test_compat "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${PROJECT_BINARY_DIR}/tests/compat")
    set_tests_properties(compat PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    if(TARGET torchfea_capi)
        add_executable(test_compat_capi tests/test_compat_capi.c)
        set_target_properties(
            test_compat_capi
            PROPERTIES C_STANDARD 99
                       C_STANDARD_REQUIRED YES
                       C_EXTENSIONS OFF)
        target_link_libraries(test_compat_capi PRIVATE TorchFEA::capi)
        if(WIN32)
            set_target_properties(test_compat_capi PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
        endif()
        add_test(NAME compat_capi COMMAND test_compat_capi "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi-model.npz")
    endif()
    if(TARGET torchfea_python
       AND torch_package
       AND Python3_Interpreter_FOUND)
        add_test(NAME compat_python
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compat_bindings.py"
                         "${PROJECT_BINARY_DIR}/tests/compat/python")
        set_tests_properties(
            compat_python
            PROPERTIES
                ENVIRONMENT
                "PYTHONPATH=${PROJECT_SOURCE_DIR}/python;TORCHFEA_LIBRARY=$<TARGET_FILE:torchfea_capi>;OMP_NUM_THREADS=1"
        )
    endif()
    if(TARGET torchfea_cli AND Python3_Interpreter_FOUND)
        add_test(NAME compat_cli
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_compat_cli.py"
                         "$<TARGET_FILE:torchfea_cli>" "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi-model.npz")
        set_tests_properties(compat_cli PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
endif()
