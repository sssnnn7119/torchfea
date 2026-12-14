# CMake Tools always loads this tracked entry point, including on a fresh clone.
# The pre-configure task writes the machine-specific interpreter outside this file.
set(torchfea_vscode_python "${CMAKE_CURRENT_LIST_DIR}/../build/vscode-python.cmake")
if(NOT EXISTS "${torchfea_vscode_python}")
    message(
        FATAL_ERROR
            "VS Code's Python selection task did not create build/vscode-python.cmake.\n"
            "Automatic configuration requires CMake Tools 1.24 or newer. Update the extension, "
            "reload VS Code, select a Python environment containing PyTorch with "
            "Python: Select Interpreter, then click CMake: Build.\n"
            "With older CMake Tools, run Tasks: Run Task -> TorchFEA: Select Python for CMake "
            "before CMake: Configure or CMake: Build.")
endif()
include("${torchfea_vscode_python}")
unset(torchfea_vscode_python)
