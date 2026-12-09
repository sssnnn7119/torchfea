# An explicit SDK or cross-compilation toolchain controls target library discovery.
if(CMAKE_CROSSCOMPILING OR Torch_DIR OR DEFINED ENV{Torch_DIR})
    find_package(Torch CONFIG REQUIRED)
    return()
endif()
if(CMAKE_PREFIX_PATH OR DEFINED ENV{CMAKE_PREFIX_PATH})
    find_package(Torch CONFIG QUIET)
    if(Torch_FOUND)
        return()
    endif()
endif()

# A PyTorch installation also ships the LibTorch headers and libraries.
if(Python3_EXECUTABLE MATCHES "\\$\\{")
    message(FATAL_ERROR
        "Python3_EXECUTABLE contains an unresolved variable: ${Python3_EXECUTABLE}\n"
        "In VS Code, run the Python selection pre-configure task. "
        "On the command line, pass -DPython3_EXECUTABLE=/absolute/path/to/python.")
endif()
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent.as_posix()); print(int(torch.compiled_with_cxx11_abi()))"
        RESULT_VARIABLE torch_python_status OUTPUT_VARIABLE torch_python_info
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_VARIABLE torch_python_error)
    if(torch_python_status EQUAL 0)
        string(REPLACE "\n" ";" torch_python_info "${torch_python_info}")
        list(GET torch_python_info 0 torch_package)
        message(STATUS "Using PyTorch from ${torch_package} (Python: ${Python3_EXECUTABLE})")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${torch_package}/lib/libtorch_cuda.so")
            # This kernel compiles C++ only. Link the wheel's prebuilt CUDA backend
            # without enabling the CUDA compiler required by its TorchConfig.cmake.
            set(TORCH_INSTALL_PREFIX "${torch_package}")
            list(GET torch_python_info 1 torch_cxx11_abi)
            add_library(torch SHARED IMPORTED)
            set_target_properties(torch PROPERTIES
                IMPORTED_LOCATION "${torch_package}/lib/libtorch.so"
                INTERFACE_INCLUDE_DIRECTORIES "${torch_package}/include;${torch_package}/include/torch/csrc/api/include"
                INTERFACE_COMPILE_DEFINITIONS "_GLIBCXX_USE_CXX11_ABI=${torch_cxx11_abi}")
            # Keep the CUDA operator registrations even for CPU-only entry points.
            target_link_libraries(torch INTERFACE "-Wl,--push-state,--no-as-needed"
                "${torch_package}/lib/libtorch_cuda.so" "${torch_package}/lib/libtorch_cpu.so"
                "-Wl,--pop-state" "${torch_package}/lib/libc10.so")
            return()
        endif()
        set(Torch_DIR "${torch_package}/share/cmake/Torch")
    else()
        message(STATUS "PyTorch import failed with ${Python3_EXECUTABLE}:\n${torch_python_error}")
    endif()
endif()
find_package(Torch CONFIG REQUIRED)
