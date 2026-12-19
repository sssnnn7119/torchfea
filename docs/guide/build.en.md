# Building TorchFEA

[Project](../../README.md) · [Command-line solver](cli.en.md) · [简体中文](build.md)

Use CMake to debug the kernel, run the C and C++ examples, or install the SDK for another application. Run the commands below from the repository root.

## Requirements

| Dependency           | Details                                                                                                                                         |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Toolchain            | CMake ≥ 3.20, C99, and C++20. GCC, Clang, and MSVC are supported                                                                                |
| LibTorch             | Use the libraries bundled with PyTorch or a standalone SDK. The Python bindings require PyTorch 2.9.1                                           |
| Python bindings      | Python ≥ 3.12 and NumPy ≥ 2. You can disable Python packaging for a native build                                                                |
| Gmsh 4.15 | pip installs Gmsh on Linux x86-64, Windows x64 and macOS. See [CAD runtime requirements](cad.en.md) for other platforms and native builds. |
| Bundled dependencies | The repository includes [Eigen, ckdtree, libzip, and zlib](../../thirdparty/README.md)                                                          |
| Sparse direct solver | On x86, TorchFEA tries MKL PARDISO first and falls back to Eigen SparseLU if the runtime is unavailable. Other architectures use Eigen SparseLU |

The [CI workflow](../../.github/workflows/release.yml) covers Linux and Windows on x86-64 and ARM64, plus macOS on Apple Silicon.

## Compile and test

Activate the environment containing PyTorch. If you have multiple Python installations, append `-DPython3_EXECUTABLE=/path/to/python` to the first command.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel 4
ctest --test-dir build/native -C Release --output-on-failure
```

For a standalone LibTorch SDK, replace the first command with the one below. Use a fresh build directory when switching SDKs, Python environments, or compilers.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch -DTORCHFEA_BUILD_PYTHON=OFF
```

| Target                                       | Output                                                                                                                                                                   | CMake option (on by default) |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------- |
| `torchfea_kernel`                            | Static C++ library with headers in [src/include](../../src/include)                                                                                                      | Always built                 |
| `torchfea_sensitivity`                       | [Static sensitivity module](../../modules/sensitivity) for analysis of in-memory and saved results, linked to the kernel                                                 | `TORCHFEA_ENABLE_SENSITIVITY` |
| `torchfea_topology`                          | [Topology module](materials.md#拓扑优化组件) for Gauss-point material weights and FSkew void stabilization · [Example](../../modules/topology/example/topology_test.cpp) | `TORCHFEA_ENABLE_TOPOLOGY`   |
| `torchfea_cad` | [CAD modeling and meshing](cad.en.md) through Gmsh | `TORCHFEA_ENABLE_CAD` |
| `torchfea_compat`                            | [Legacy model conversion](compat.md) for the CLI and C API                                                                                                               | `TORCHFEA_ENABLE_COMPAT`     |
| `torchfea_cli`                               | Standalone [command-line solver](cli.en.md) in `bin/`                                                                                                                    | `TORCHFEA_BUILD_CLI`         |
| `torchfea_capi`                              | Shared library with a C99 API and [torchfea.h](../../include/torchfea.h)                                                                                                 | `TORCHFEA_BUILD_CAPI`        |
| `torchfea_python`                            | Python package with the shared library and type hints. Requires the C API                                                                                                | `TORCHFEA_BUILD_PYTHON`      |
| `surface_test`, `surface_test_c`, and others | Native C++ and C examples                                                                                                                                                | `TORCHFEA_BUILD_EXAMPLES`    |
| `test_*`                                     | Kernel and API regression tests                                                                                                                                          | `BUILD_TESTING`              |

Use `-DTORCHFEA_ENABLE_SENSITIVITY=OFF` to omit static sensitivity analysis, load Jacobians and their derivatives. Static solves and model and result I/O remain available. In Python, check the loaded library with `torchfea.sensitivity.is_available()`.

Pass `-DTORCHFEA_ENABLE_CAD=OFF` to CMake to skip the CAD module. The C API keeps its entry points and reports how to enable CAD when called. The switch leaves Python package dependencies unchanged.

To build just the C API and its dependencies, run `cmake --build build/native --config Release --target torchfea_capi --parallel 4`. To use the Python package built by CMake without installing it, add `build/native/python` to `PYTHONPATH`.

## Standalone command-line solver

The following configuration builds the CLI and its native dependencies. Add `-DCMAKE_PREFIX_PATH=/path/to/libtorch` to select a standalone LibTorch SDK.

```sh
cmake -S . -B build/cli -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_CAPI=OFF -DTORCHFEA_BUILD_PYTHON=OFF -DTORCHFEA_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build build/cli --config Release --target torchfea_cli --parallel 4
cmake --install build/cli --config Release --component cli --prefix build/install
```

The `cli` component installs the executable under `build/install/bin/`. Its name includes the release, platform, architecture and LibTorch version. See [Running the solver](cli.en.md) for Linux and Windows examples.

## C and C++ applications

Install the C API once. When you change your application code, you only need to rebuild the application.

```sh
cmake --install build/native --config Release --prefix ./build/native/sdk
```

Add the imported target to your application’s CMake project. When configuring the project, set `CMAKE_PREFIX_PATH` to the absolute path of the installed SDK.

```cmake
find_package(TorchFEA CONFIG REQUIRED)
add_executable(my_analysis main.cpp)
target_link_libraries(my_analysis PRIVATE TorchFEA::capi)
```

Include `<torchfea.h>`. The SDK supplies the shared library, header, and CMake configuration. The [C API guide](c-api.md) covers handles and callbacks.

## Runtime libraries

The executable and the C API require the same LibTorch version, CPU or CUDA variant and C++ ABI as the build. For a standalone SDK, add its library directory to the system loader search path. To use PyTorch's bundled libraries, run the command for the target platform in the matching Python environment.

```sh
# Linux
export LD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# macOS
export DYLD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

```powershell
# Windows PowerShell
$torchLib = python -c "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')"
$env:PATH = "$torchLib;$env:PATH"
```

On x86, the solver searches the active Conda environment for MKL. Set `PYPARDISO_MKL_RT` to a specific runtime library to override its discovery. The `backend` field in `summary.json` identifies the selected linear solver.

## Command-line regression tests

Run these tests in a build configured with `BUILD_TESTING=ON`. The [test driver](../../tests/cli/check_solver.py) exercises step selection, initial displacements, convergence status and exported files.

```sh
ctest --test-dir build/native -C Release -R "^cli" --output-on-failure
```

## Troubleshooting

| Problem                                                              | What to check                                                                                                                                                                                              |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CMake selects the wrong PyTorch installation or cannot find LibTorch | Check the `Using PyTorch from` message. Set `-DPython3_EXECUTABLE=...` or `-DTorch_DIR=.../share/cmake/Torch` to select an installation                                                                    |
| Python reports a missing shared library or undefined symbol          | Check the package path with `python -c "import torchfea; print(torchfea.__file__)"`. If you set `TORCHFEA_LIBRARY`, make sure it points to a library built from the same source revision                   |
| The solver uses SparseLU on x86                                      | Run `python -c "import torchfea as fe; print(fe.solver.SparseSolver.pardiso_diagnostic())"`. For native applications, set `PYPARDISO_MKL_RT` to the absolute path of the MKL runtime library before launch |
| A Windows Debug build fails to link                                  | Use `RelWithDebInfo` or `Release` with a Release build of PyTorch. Debug requires a matching Debug LibTorch SDK                                                                                            |
| VS Code still links to the previous Python environment               | Run `Python: Select Interpreter`, then `CMake: Delete Cache and Reconfigure`, and rebuild the target                                                                                                       |
