find_package(ZLIB QUIET)
if(ZLIB_FOUND)
    return()
endif()

option(TORCHFEA_FETCH_ZLIB "Download and build zlib when no installed development library is found" ON)
if(NOT TORCHFEA_FETCH_ZLIB)
    find_package(ZLIB REQUIRED)
    return()
endif()

message(STATUS "zlib development files not found; downloading zlib 1.4")
enable_language(C)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# Keep the upstream options local to this dependency.
function(add_fetched_zlib)
    set(ZLIB_BUILD_SHARED OFF)
    set(ZLIB_BUILD_STATIC ON)
    set(ZLIB_BUILD_TESTING OFF)
    set(ZLIB_INSTALL OFF)
    FetchContent_Declare(torchfea_zlib
        URL https://zlib.net/zlib-1.4.tar.gz https://zlib.net/fossils/zlib-1.4.tar.gz
        URL_HASH SHA256=02dd159783677a749c04adbdd02b55b8a2bcc7e054f51b76b549199a916ad584)
    FetchContent_MakeAvailable(torchfea_zlib)
    set(torchfea_zlib_SOURCE_DIR "${torchfea_zlib_SOURCE_DIR}" PARENT_SCOPE)
endfunction()
add_fetched_zlib()
set_target_properties(zlibstatic PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
add_library(ZLIB::ZLIB ALIAS zlibstatic)
# Let the bundled libzip's own find_package(ZLIB) reuse this target.
set(ZLIB_LIBRARY ZLIB::ZLIB)
set(ZLIB_INCLUDE_DIR "${torchfea_zlib_SOURCE_DIR}")
find_package(ZLIB REQUIRED)
install(FILES "${torchfea_zlib_SOURCE_DIR}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/torchfea/zlib")
