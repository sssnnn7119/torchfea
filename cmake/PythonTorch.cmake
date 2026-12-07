# Prefer an explicit interpreter, then an active environment, the project's
# unactivated uv/venv environment, and finally the system Python.
find_program(Python3_EXECUTABLE NAMES python python3 NAMES_PER_DIR
    HINTS "$ENV{VIRTUAL_ENV}" "$ENV{CONDA_PREFIX}" "${PROJECT_SOURCE_DIR}/.venv"
    PATH_SUFFIXES Scripts bin "" NO_DEFAULT_PATH NO_CACHE)
if(NOT Python3_EXECUTABLE)
    find_program(Python3_EXECUTABLE NAMES python python3 NAMES_PER_DIR
        PATHS ENV PATH NO_DEFAULT_PATH NO_CACHE)
endif()
if(NOT Python3_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter QUIET)
endif()

if(Python3_EXECUTABLE)
    execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/python_environment.py"
        RESULT_VARIABLE python_result OUTPUT_VARIABLE python_environment
        ERROR_VARIABLE python_error OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(python_result STREQUAL "0")
        string(JSON python_prefix GET "${python_environment}" prefix)
        string(JSON python_torch_root GET "${python_environment}" torch_root)
        string(JSON python_torch_abi GET "${python_environment}" torch_abi)
        string(JSON python_torch_error GET "${python_environment}" torch_error)
        string(JSON python_mkl_dir GET "${python_environment}" mkl_dir)
        # Conda places native dependencies in Library/ on Windows.
        list(APPEND CMAKE_PREFIX_PATH "${python_prefix}" "${python_prefix}/Library")
        message(STATUS "TorchFEA Python: ${Python3_EXECUTABLE}")
    else()
        message(STATUS "Cannot query Python ${Python3_EXECUTABLE}: ${python_error}")
    endif()
endif()

# Manual SDK settings override Python discovery. Keep automatic paths out of
# the cache so another environment can reuse the same build directory.
set(TORCHFEA_TORCH_ROOT "" CACHE PATH "LibTorch prefix for CPU component linking")
set(torch_root "${TORCHFEA_TORCH_ROOT}")
if(NOT torch_root AND NOT Torch_DIR)
    set(torch_root "${python_torch_root}")
endif()
if(torch_root)
    if(NOT EXISTS "${torch_root}/include/ATen/ATen.h")
        message(FATAL_ERROR "LibTorch headers are missing from ${torch_root}/include")
    endif()
    # Only link CPU components: a CUDA-enabled PyTorch wheel does not need nvcc.
    find_library(torchfea_torch_cpu NAMES torch_cpu PATHS "${torch_root}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(torchfea_c10 NAMES c10 PATHS "${torch_root}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
    set(TORCH_LIBRARIES ${torchfea_torch_cpu} ${torchfea_c10})
    set(TORCH_INCLUDE_DIRS "${torch_root}/include" "${torch_root}/include/torch/csrc/api/include")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        if(torch_root STREQUAL python_torch_root)
            set(TORCH_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=${python_torch_abi}")
        elseif(EXISTS "${torch_root}/share/cmake/Torch/TorchConfig.cmake")
            file(STRINGS "${torch_root}/share/cmake/Torch/TorchConfig.cmake" torch_abi_line
                REGEX "_GLIBCXX_USE_CXX11_ABI=[01]")
            if(torch_abi_line MATCHES "_GLIBCXX_USE_CXX11_ABI=[01]")
                set(TORCH_CXX_FLAGS "-D${CMAKE_MATCH_0}")
            endif()
        endif()
    endif()
    message(STATUS "TorchFEA LibTorch: ${torch_root}")
else()
    set(torch_dir_hint "${Torch_DIR}")
    find_package(Torch CONFIG QUIET)
    if(NOT Torch_FOUND)
        message(FATAL_ERROR
            "Torch was not found. Install PyTorch into the project .venv, activate a conda/venv environment, "
            "or set Python3_EXECUTABLE to its Python. For a standalone SDK, set TORCHFEA_TORCH_ROOT.\n"
            "Selected Python: ${Python3_EXECUTABLE}\n${python_torch_error}")
    endif()
    if(NOT torch_dir_hint)
        unset(Torch_DIR CACHE)
    endif()
endif()
