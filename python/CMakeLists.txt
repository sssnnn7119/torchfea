find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(TORCHFEA_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" PARENT_SCOPE)
set(TORCHFEA_PYTHON_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/torchfea" CACHE PATH
    "Directory receiving the ctypes Python package and C API runtime")
file(MAKE_DIRECTORY "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}")
get_filename_component(torchfea_python_root "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}" DIRECTORY)
set(TORCHFEA_PYTHON_PACKAGE_ROOT "${torchfea_python_root}" PARENT_SCOPE)
file(GLOB torchfea_python_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/*.pyi"
    "${CMAKE_CURRENT_SOURCE_DIR}/torchfea/py.typed")
add_custom_target(torchfea_python ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${torchfea_python_sources}
        "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}"
    DEPENDS torchfea
    COMMENT "Copying the ctypes Python facade and its C API runtime")
if(WIN32)
    add_custom_command(TARGET torchfea_python POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:torchfea>" "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}/$<TARGET_FILE_NAME:torchfea>")
else()
    add_custom_command(TARGET torchfea_python POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:torchfea>" "${TORCHFEA_PYTHON_OUTPUT_DIRECTORY}/$<TARGET_SONAME_FILE_NAME:torchfea>")
endif()
set(TORCHFEA_PYTHON_INSTALL_DIRECTORY
    "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/torchfea"
    CACHE STRING "Python package installation directory")
install(TARGETS torchfea LIBRARY DESTINATION "${TORCHFEA_PYTHON_INSTALL_DIRECTORY}"
    RUNTIME DESTINATION "${TORCHFEA_PYTHON_INSTALL_DIRECTORY}")
install(FILES ${torchfea_python_sources} DESTINATION "${TORCHFEA_PYTHON_INSTALL_DIRECTORY}")
