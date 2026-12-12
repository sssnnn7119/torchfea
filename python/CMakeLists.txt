set(TORCHFEA_PYTHON_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/torchfea" CACHE PATH
    "Destination for the Python package and native library")
file(GLOB python_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/*.pyi"
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/py.typed")
add_custom_target(torchfea_python ALL
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:torchfea_capi>"
            "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}"
    DEPENDS torchfea_capi VERBATIM)
if(NOT TORCHFEA_PYTHON_OUTPUT_DIRECTORY STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/torchfea")
    add_custom_command(TARGET torchfea_python POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${python_sources}
                "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}" VERBATIM)
endif()

if(BUILD_TESTING AND torch_package AND Python3_Interpreter_FOUND)
    add_test(NAME python_signatures COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/generate_signatures.py" --check)
    foreach(test_name IN ITEMS bindings pardiso)
        add_test(NAME python_${test_name} COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python/test_${test_name}.py")
        set_tests_properties(python_${test_name} PROPERTIES ENVIRONMENT
            "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR};TORCHFEA_LIBRARY=$<TARGET_FILE:torchfea_capi>;OMP_NUM_THREADS=1")
    endforeach()
endif()
