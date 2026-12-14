include(GNUInstallDirs)
set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/pyproject.toml")
file(STRINGS "${PROJECT_SOURCE_DIR}/pyproject.toml" version_line REGEX "^version = ")
string(REGEX REPLACE "^version = \"([^\"]+)\".*" "\\1" cli_version "${version_line}")

if(NOT Torch_VERSION)
    message(FATAL_ERROR "The CLI filename requires the selected LibTorch version.")
endif()
string(TOLOWER "${CMAKE_SYSTEM_NAME}" cli_platform)
set(cli_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE)
    set(cli_platform macos)
    if(CMAKE_OSX_ARCHITECTURES)
        list(JOIN CMAKE_OSX_ARCHITECTURES "_" cli_arch)
    endif()
elseif(MSVC AND MSVC_CXX_ARCHITECTURE_ID)
    set(cli_arch "${MSVC_CXX_ARCHITECTURE_ID}")
endif()
string(TOLOWER "${cli_arch}" cli_arch)
if(cli_arch MATCHES "^(amd64|x64)$")
    set(cli_arch x86_64)
endif()
set(cli_name "torchfea-${cli_version}-${cli_platform}-${cli_arch}-torch${Torch_VERSION}")

add_executable(torchfea_cli main.cpp arguments.cpp application.cpp vtu.cpp)
target_link_libraries(torchfea_cli PRIVATE torchfea_kernel)
target_compile_definitions(torchfea_cli PRIVATE TORCHFEA_VERSION="${cli_version}"
                                                TORCHFEA_CLI_NAME="${cli_name}${CMAKE_EXECUTABLE_SUFFIX}")
set_target_properties(torchfea_cli PROPERTIES OUTPUT_NAME "${cli_name}" RUNTIME_OUTPUT_DIRECTORY
                                                                        "${PROJECT_BINARY_DIR}/bin")
if(MSVC)
    target_compile_options(torchfea_cli PRIVATE /utf-8 /bigobj)
endif()
install(TARGETS torchfea_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT cli)
