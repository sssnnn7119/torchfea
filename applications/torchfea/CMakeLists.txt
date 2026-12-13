include(GNUInstallDirs)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/pyproject.toml")
file(STRINGS "${PROJECT_SOURCE_DIR}/pyproject.toml" version_line REGEX "^version = ")
string(REGEX REPLACE "^version = \"([^\"]+)\".*" "\\1" cli_version "${version_line}")

add_executable(torchfea_cli main.cpp arguments.cpp application.cpp vtu.cpp)
target_link_libraries(torchfea_cli PRIVATE torchfea_kernel)
target_compile_definitions(torchfea_cli PRIVATE TORCHFEA_VERSION="${cli_version}")
set_target_properties(torchfea_cli PROPERTIES OUTPUT_NAME torchfea
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
if(MSVC)
    target_compile_options(torchfea_cli PRIVATE /utf-8 /bigobj)
endif()
install(TARGETS torchfea_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT cli)
