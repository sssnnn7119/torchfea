include(sources.cmake)
add_library(torchfea_cpp STATIC
    src/handle.cpp
    src/options.cpp
    ${TORCHFEA_CPP_GENERATED_SOURCES}
    src/arrays.cpp
    src/sensitivity.cpp)
target_compile_features(torchfea_cpp PUBLIC cxx_std_20)
set_target_properties(torchfea_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(torchfea_cpp PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
target_link_libraries(torchfea_cpp PUBLIC torchfea torch)
if(MSVC)
    target_compile_options(torchfea_cpp PRIVATE /utf-8 /bigobj)
endif()
install(TARGETS torchfea_cpp EXPORT TorchFEATargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/torchfea DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
