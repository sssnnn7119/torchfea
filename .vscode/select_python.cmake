cmake_minimum_required(VERSION 3.20)

# tasks.json resolves the CMake command and workspace before Python's command;
# Python's interpreter command uses that workspace context to select the
# environment.
string(REGEX REPLACE "^\"(.*)\"$" "\\1" python "${TORCHFEA_SELECTED_PYTHON}")
if(NOT IS_ABSOLUTE "${python}"
   OR NOT EXISTS "${python}"
   OR NOT TORCHFEA_PYTHON_CACHE)
    message(FATAL_ERROR "Select a Python interpreter with Python: Select Interpreter before configuring CMake.\n"
                        "Received interpreter: ${TORCHFEA_SELECTED_PYTHON}")
endif()

# Start the selected interpreter directly; do not depend on Code.exe's Node
# mode. UTF-8 also preserves non-ASCII Windows paths when Python writes to a
# pipe.
execute_process(
    COMMAND "${python}" -X utf8 -c "import pathlib, sys; print(pathlib.Path(sys.executable).as_posix())"
    RESULT_VARIABLE python_status
    OUTPUT_VARIABLE python_path
    ERROR_VARIABLE python_error
    OUTPUT_STRIP_TRAILING_WHITESPACE ENCODING UTF-8
    TIMEOUT 30)
if(NOT python_status STREQUAL "0")
    message(FATAL_ERROR "Cannot run selected Python: ${python}\n${python_status}\n${python_error}")
endif()

# Bracket arguments preserve paths literally, including quotes and CMake
# separators.
set(equals "==")
string(FIND "${python_path}" "]${equals}]" closing_bracket)
while(NOT closing_bracket EQUAL -1)
    string(APPEND equals "=")
    string(FIND "${python_path}" "]${equals}]" closing_bracket)
endwhile()
get_filename_component(cache_directory "${TORCHFEA_PYTHON_CACHE}" DIRECTORY)
file(MAKE_DIRECTORY "${cache_directory}")
file(WRITE "${TORCHFEA_PYTHON_CACHE}.tmp"
     "# Generated from VS Code's selected Python.\n" "set(Python3_EXECUTABLE [${equals}[${python_path}]${equals}] "
     "CACHE FILEPATH \"Python selected in VS Code\" FORCE)\n")
file(RENAME "${TORCHFEA_PYTHON_CACHE}.tmp" "${TORCHFEA_PYTHON_CACHE}")
message(STATUS "CMake Python: ${python_path}")
