# AUTO keeps solver-only installations usable. ON requires both development SDKs.
set(TORCHFEA_BUILD_CAD AUTO CACHE STRING "Open CASCADE geometry and Gmsh volume meshing (AUTO, ON, OFF)")
set_property(CACHE TORCHFEA_BUILD_CAD PROPERTY STRINGS AUTO ON OFF)
if(TORCHFEA_BUILD_CAD STREQUAL "OFF")
    return()
endif()
if(NOT TORCHFEA_BUILD_CAD MATCHES "^(ON|AUTO)$")
    message(FATAL_ERROR "TORCHFEA_BUILD_CAD must be AUTO, ON or OFF")
endif()

function(torchfea_find_cad)
    find_package(OpenCASCADE CONFIG QUIET)
    find_path(GMSH_INCLUDE_DIR gmsh.h_cwrap HINTS "${Gmsh_ROOT}" ENV Gmsh_ROOT PATH_SUFFIXES include)
    find_library(GMSH_LIBRARY NAMES gmsh HINTS "${Gmsh_ROOT}" ENV Gmsh_ROOT PATH_SUFFIXES lib)
    if((NOT OpenCASCADE_FOUND OR NOT GMSH_INCLUDE_DIR OR NOT GMSH_LIBRARY) AND NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            # A Python wheel may ship only a versioned library, without the linker symlink.
            execute_process(COMMAND "${Python3_EXECUTABLE}" -c [=[
from importlib import metadata
from pathlib import Path
import sys, sysconfig, site
roots = [Path(sys.prefix), Path(sys.prefix)/"Library", Path(sysconfig.get_path("data")), Path(site.getuserbase())]
headers, libraries, configs = [], [], []
for name in ("gmsh", "cadquery-ocp", "ocp", "pythonocc-core", "occt"):
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        continue
    for entry in dist.files or ():
        n = entry.name.lower()
        if n == "gmsh.h_cwrap" or n == "opencascadeconfig.cmake" or n == "gmsh.lib" or (n.startswith("libgmsh") and (".so" in n or n.endswith(".dylib"))):
            path = Path(dist.locate_file(entry)).resolve()
            if path.is_file():
                (headers if n == "gmsh.h_cwrap" else configs if n == "opencascadeconfig.cmake" else libraries).append(path)
print(";".join(map(str, roots + [p.parent for p in configs])))
print(";".join(map(str, (p.parent for p in headers))))
print(";".join(map(str, libraries)))
]=] RESULT_VARIABLE sdk_status OUTPUT_VARIABLE sdk_paths)
            if(sdk_status EQUAL 0)
                string(REPLACE "\r" "" sdk_paths "${sdk_paths}")
                string(REPLACE ";" "|" sdk_paths "${sdk_paths}")
                string(REPLACE "\n" ";" sdk_paths "${sdk_paths}")
                list(GET sdk_paths 0 prefixes)
                list(GET sdk_paths 1 headers)
                list(GET sdk_paths 2 libraries)
                foreach(var prefixes headers libraries)
                    string(REPLACE "|" ";" ${var} "${${var}}")
                endforeach()
                if(NOT OpenCASCADE_FOUND)
                    find_package(OpenCASCADE CONFIG QUIET HINTS ${prefixes})
                endif()
                find_path(GMSH_INCLUDE_DIR gmsh.h_cwrap HINTS ${headers} ${prefixes} PATH_SUFFIXES include)
                find_library(GMSH_LIBRARY NAMES gmsh HINTS ${prefixes} PATH_SUFFIXES lib)
                if(NOT GMSH_LIBRARY AND libraries)
                    list(GET libraries 0 GMSH_LIBRARY)
                endif()
            endif()
        endif()
    endif()
    if(OpenCASCADE_FOUND AND GMSH_INCLUDE_DIR AND GMSH_LIBRARY)
        if(TARGET TKDESTEP)
            set(step TKDESTEP)
        else()
            set(step TKSTEP)
        endif()
        add_library(torchfea_cad_sdk INTERFACE)
        target_include_directories(torchfea_cad_sdk SYSTEM INTERFACE "${OpenCASCADE_INCLUDE_DIR}" "${GMSH_INCLUDE_DIR}")
        target_link_libraries(torchfea_cad_sdk INTERFACE TKernel TKMath TKG3d TKBRep TKGeomBase TKGeomAlgo TKTopAlgo TKPrim TKBO TKBool TKShHealing TKMesh TKXSBase ${step} "${GMSH_LIBRARY}")
        message(STATUS "CAD SDKs: Open CASCADE ${OpenCASCADE_INCLUDE_DIR}, Gmsh ${GMSH_LIBRARY}")
    elseif(TORCHFEA_BUILD_CAD STREQUAL "ON")
        message(FATAL_ERROR "CAD requires the Open CASCADE and Gmsh development SDKs. Set OpenCASCADE_DIR and GMSH_INCLUDE_DIR/GMSH_LIBRARY or select a Python environment containing the SDKs.")
    else()
        message(STATUS "CAD disabled: Open CASCADE or Gmsh development SDK missing")
    endif()
endfunction()
torchfea_find_cad()
