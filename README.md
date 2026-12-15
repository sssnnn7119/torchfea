# TorchFEA

**English** · [简体中文](README.zh-CN.md)

**A differentiable finite element solver for 3D static analysis, built on LibTorch** · C++20 · C99 · Python · CPU / CUDA

TorchFEA computes displacements, reaction forces, and stresses, along with their derivatives with respect to design variables. The [soft actuator example](example/python/pressure_test.py) uses the change in equilibrium tip rotation between two pressure levels as its objective. Adjoint analysis gives the gradient with respect to the initial nodal coordinates and material parameters.

[Quick start](#quick-start) · [Shape gradients](#compute-a-shape-gradient) · [Build from source](#build-from-source) · [Examples](#examples) · [User manual (Chinese)](docs/README.md) · [Class reference](docs/reference/README.md)

## Capabilities

| Task                                    | Features                                                                                                                 | Examples and interfaces                                        |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| Analyze large deformations              | Linear elastic and hyperelastic solids, follower pressure, body forces, concentrated forces, and moments                 | [Plate under pressure](example/python/surface_test.py)         |
| Model assemblies                        | Multiple instances of a part, reference points, rigid coupling, springs, joints, contact, and self-contact               | [Contact example](example/python/contact_test.py)              |
| Compare loading paths                   | Independent root steps, branching load histories, per-root initial conditions, and concurrent CPU and CUDA workers       | [Multi-step pressure example](example/python/pressure_test.py) |
| Optimize shapes and material properties | Adjoint sensitivities with respect to nodal coordinates and material parameters, load Jacobians, and their sensitivities | [Python sensitivity API](docs/design/PYTHON.md#灵敏度)         |
| Embed the solver in an application      | Python exchanges PyTorch tensors through ctypes. C and C++ applications can link against the shared library              | [C API](docs/design/CAPI.md)                                   |

The kernel supports static analysis of 3D solids. Build a model in code or import a part or assembly from an Abaqus INP file. After importing, configure the solver and load steps in your application. See the [INP guide](docs/design/INP.md) for supported keywords and export limitations.

## Quick start

### Run a model from the command line

The [command-line solver](docs/design/cli/README.md) reads the model and all load steps from one `.tfea` file and writes a `.tres` result for each converged load step. It requires a matching external LibTorch runtime. After [building from source](#build-from-source), run the [two-step beam](example/models/beam.tfea) from the repository root.

This example uses Linux x86-64 and LibTorch 2.9.1. Set `solver` to the executable built in `build/native/bin/`.

```sh
solver=build/native/bin/torchfea-2.0.1-linux-x86_64-torch2.9.1
"$solver" example/models/beam.tfea --check
"$solver" example/models/beam.tfea -o results --export vtu
```

Check `results/summary.json` for convergence and open `results/bend.vtu` in ParaView.

### Get the source

The commands below use the source and examples from the `develop` branch. If you already have a checkout, run the installation commands from the repository root. For C or C++, skip to [Build from source](#build-from-source).

```sh
git clone --branch develop https://github.com/sssnnn7119/torchfea.git
cd torchfea
```

### Install the Python package

Use a dedicated Python 3.12 environment. Installing from source compiles the kernel, so you need a C compiler and a C++20 compiler. On Windows, use the Visual Studio 2022 Developer Command Prompt.

```sh
python -m pip install "setuptools>=64" wheel "cmake>=3.20" "numpy>=2" "torch==2.9.1"
python -m pip install --no-build-isolation -e .
python -c "import torch, torchfea; print(torch.__version__, torchfea.__file__)"
```

The build uses the LibTorch libraries bundled with PyTorch in your active environment. You can keep an existing CPU or CUDA build of PyTorch 2.9.1. The editable install picks up changes to Python files directly. After editing C++ code, rerun the second command and restart Python.

### Static analysis of a plate under pressure (CPU)

```sh
python example/python/surface_test.py
```

The example reads the bundled [C3D8 model](example/models/surface_c3d8.inp), fixes one end of the plate, and applies pressure to a selected surface. The maximum nodal displacement in the X direction for instance `Part-2` (`Part-2 max Ux`) is approximately **20.18** in the model’s length units.

The example writes its results to `build/example/output/surface_test/`. To view the deformed mesh and displacement field, install PyVista and run the viewer.

```sh
python -m pip install pyvista
python example/python/view_result.py build/example/output/surface_test/surface.tfea
```

The viewer reads `surface_displacements.csv` from the same directory as the model. Append `build/surface.png` to the last command to save an image.

## Compute a shape gradient

This example uses just the plate from the previous model. The objective is the **mean X displacement of the nodes on the loaded surface**. We will differentiate it with respect to every original nodal coordinate. Run both Python blocks in order in the same session.

### 1. Define the model and solve for equilibrium

`PartDefinition` stores the mesh and materials. `AssemblyDefinition` places instances and specifies where to apply constraints and loads. The pressure magnitude belongs to a `WorkCondition`, so you can reuse the same model at different pressures.

```python
import torchfea as fe

part = fe.FeaInp.from_inp("example/models/surface_c3d8.inp").to_part("Part-2")
assembly = fe.AssemblyDefinition()
assembly.add_part(part, "plate")
assembly.add_instance(fe.InstanceDefinition("plate"), "plate-1")
assembly.add_boundary(fe.boundarys.BoundaryConditionDefinition("plate-1", "fix"))
assembly.add_load(fe.loads.PressureDefinition("plate-1", "surfacepressure"), "pressure")

controller = fe.FEAController(assembly)
step = fe.WorkCondition("bend", {"pressure": fe.loads.PressureParameters(0.0005)})
controller.solver.add_step(step)
result = controller.solve()[0]
print(result.converged, result.backend)
```

`result.converged` is true when the solver reaches equilibrium at the target load. Sensitivity analysis requires a converged result.

### 2. Specify the design variables and objective

The analyzer accepts an assembly definition and converged results. `apply_design` connects the solved nodal coordinates to the design graph on a local definition. The analyzer rebuilds the CPU assembly, numbers the coordinates and applies each recorded load. You can also analyze a saved `.tfea` model and its `.tres` results directly.

The objective calls `gc_to_rgc(state.gc)` to recover the full displacement vector, including constrained components, then extracts the plate’s nodal displacements.

```python
def apply_design(definition, nodes):
    definition.get_part("plate").parameters = fe.PartParameters(nodes)


def objective(states):
    state = states["bend"]
    assembly = state.apply()
    start, end = assembly.get_rgc_slice("plate-1")
    u = assembly.gc_to_rgc(state.gc)[start:end].reshape(-1, 3)
    return u[part.node_sets["surfacepressure"], 0].mean()


analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])
gradient = analyzer.get_sensitivity(
    "bend", part.parameters.nodes, apply_design, objective
)
print(gradient.shape)
```

The gradient has shape `torch.Size([3813, 3])`. Each row corresponds to an original node, and the columns correspond to X, Y, and Z. For example, `gradient[i, 2]` is the partial derivative of the mean X displacement on the loaded surface with respect to node `i`’s initial Z coordinate. The solver forms the adjoint equations at equilibrium, avoiding a separate solve for each coordinate perturbation.

For an objective that spans several load steps, read multiple states in the same callback. If it also depends on a load Jacobian, use `get_jacobian_sensitivity()`. See [Design variables and adjoint sensitivities](docs/design/ARCHITECTURE.md#6-设计变量与伴随灵敏度) for the derivation and implementation.

<a id="build"></a>

## Build from source

Use CMake to debug the kernel, run the C and C++ examples, or install the SDK for another application. Run the commands below from the repository root.

### Requirements

| Dependency           | Details                                                                                                                                         |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Toolchain            | CMake ≥ 3.20, C99, and C++20. GCC, Clang, and MSVC are supported                                                                                |
| LibTorch             | Use the libraries bundled with PyTorch or a standalone SDK. The Python bindings require PyTorch 2.9.1                                           |
| Python bindings      | Python ≥ 3.12 and NumPy ≥ 2. You can disable Python packaging for a native build                                                                |
| Bundled dependencies | The repository includes [Eigen, ckdtree, libzip, and zlib](thirdparty/README.md)                                                                |
| Sparse direct solver | On x86, TorchFEA tries MKL PARDISO first and falls back to Eigen SparseLU if the runtime is unavailable. Other architectures use Eigen SparseLU |

The [CI workflow](.github/workflows/release.yml) covers Linux and Windows on x86-64 and ARM64, plus macOS on Apple Silicon.

### Compile and test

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

| Target                                       | Output                                                                                                                                                           | CMake option (on by default) |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `torchfea_kernel`                            | Static C++ library with headers in [src/include](src/include)                                                                                                    | Always built                 |
| `torchfea_sensitivity`                       | [Static sensitivity module](modules/sensitivity) for analysis of in-memory and saved results, linked to the kernel                                               | Always built                 |
| `torchfea_topology`                          | [Topology module](docs/design/TOPOLOGY.md) for Gauss-point material weights and FSkew void stabilization · [Example](modules/topology/example/topology_test.cpp) | `TORCHFEA_ENABLE_TOPOLOGY`   |
| `torchfea_cli`                               | Standalone [command-line solver](docs/design/cli/README.md) in `bin/`                                                                                            | `TORCHFEA_BUILD_CLI`         |
| `torchfea_capi`                              | Shared library with a C99 API and [torchfea.h](include/torchfea.h)                                                                                               | `TORCHFEA_BUILD_CAPI`        |
| `torchfea_python`                            | Python package with the shared library and type hints. Requires the C API                                                                                        | `TORCHFEA_BUILD_PYTHON`      |
| `surface_test`, `surface_test_c`, and others | Native C++ and C examples                                                                                                                                        | `TORCHFEA_BUILD_EXAMPLES`    |
| `test_*`                                     | Kernel and API regression tests                                                                                                                                  | `BUILD_TESTING`              |

To build just the C API and its dependencies, run `cmake --build build/native --config Release --target torchfea_capi --parallel 4`. To use the Python package built by CMake without installing it, add `build/native/python` to `PYTHONPATH`.

### Link an external C or C++ project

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

Include `<torchfea.h>` in your source files. The SDK provides the shared library, header, and CMake configuration. The matching LibTorch shared libraries must also be discoverable when you build and run your application. On Linux with a PyTorch installation, you can set the library search path as follows.

```sh
export LD_LIBRARY_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

See [SDK installation and library search paths](docs/design/CAPI.md#构建与安装) for other platforms.

## Examples

All examples except the cantilever beam have [Python](example/python), [C++](example/kernel), and [C99](example/c) versions that share the same [INP models](example/models). C++ executables use the Python script name without `.py`. C executables add the suffix `_c`.

| Example                                                  | What it computes                                                                                                             | Default device  |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------- |
| [surface_test](example/python/surface_test.py)           | Plate deformation under pressure applied to quadrilateral faces of C3D8 elements                                             | CPU             |
| [cantilever_beam](example/python/cantilever_beam.py)     | Tip displacement of a steel beam built from CAD, with automatic conversion to quadratic elements and a concentrated end load | CPU             |
| [element_test](example/python/element_test.py)           | Responses of six solid element types under the same body force                                                               | CPU             |
| [contact_test](example/python/contact_test.py)           | Contact between an inflatable actuator and a rotated solid                                                                   | CPU             |
| [self_contact_test](example/python/self_contact_test.py) | Self-contact across four groups of surfaces on an inflatable actuator                                                        | CPU             |
| [pressure_test](example/python/pressure_test.py)         | Sensitivities of the rotation increment to nodal coordinates and material parameters over two pressure steps                 | One CUDA worker |

Run the native examples from the repository root, passing the input file, output directory, and device. Multi-configuration generators such as Visual Studio typically put the executables in `build/native/Release/`.

```sh
build/native/surface_test example/models/surface_c3d8.inp build/cpp-surface cpu
build/native/surface_test_c example/models/surface_c3d8.inp build/c-surface cpu
```

### Build a cantilever beam from CAD

Install the separate [torchfea_cad](https://github.com/sssnnn7119/torchfea_cad) package to start from geometry without an INP file. The commands below assume that the CAD and TorchFEA repositories are in the same parent directory.

```sh
python -m pip install -e ../torchfea_cad
python example/python/cantilever_beam.py
```

Gmsh meshes a 100 × 10 × 10 mm steel beam. TorchFEA converts the linear C3D4 elements to quadratic C3D10 elements. The left end is fixed. The right end face is coupled to a reference point at its center, where a 100 N force acts in the negative Z direction. The expected tip displacement is approximately **−0.1903 mm**. See the [cantilever walkthrough](docs/design/PYTHON.md#从-cad-创建悬臂梁) for the modeling steps.

### Run multiple load steps with CPU and CUDA workers

The pressure example uses 20,723 nodes and 94,240 C3D4 elements. Each loading path reaches equilibrium at 0.04 kPa and then at 0.06 kPa. The objective is the change in equilibrium rotation of reference point `RP1` about the Y axis on the first path, `J = Ry(0.06 kPa) − Ry(0.04 kPa)`. One call to `get_sensitivity()` computes the derivatives of `J` with respect to all initial nodal coordinates and two `NeoHookean` parameters, the initial shear modulus `mu` and bulk modulus `kappa`.

Pass `cpu` as the third argument to run both steps on the CPU.

```sh
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/pressure-cpu cpu
```

The Python example defaults to one CUDA worker. The C and C++ examples run four paths with two CPU and two CUDA workers by default. Check availability with `python -c "import torch; print(torch.cuda.is_available())"`. CUDA supports tensor operations, assembly, and conjugate gradient solves. Direct factorization runs on the CPU.

`solver.add_step(step)` creates an independent root step. `solver.add_step(step, parent="preload")` creates a child that starts from the equilibrium solution of `preload`. Set the initial displacement of the root step `preload` with `controller.solver.set_initial_guess({"preload": initial_gc})`. Other roots start from zero. Each call to `controller.solve()` reuses this configuration and returns results in registration order. Call `controller.solver.set_initial_guess({})` to clear the initial guesses.

### View and reuse results

Examples write to `build/example/output/<example_name>/` by default. You can specify a different directory on the command line.

| File                                        | Contents and usage                                                                                                                       |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `.tfea`                                     | Assembly definition and solver settings, including the full step tree and load targets. Read with `fe.load_model(path, devices="cpu")`   |
| `.tres`                                     | Loads, generalized coordinates, and solver details for one converged step. Read with `fe.solver.StaticResult.load(path)`                 |
| `*_displacements.csv`                       | Reference coordinates and all three displacement components at each node, used by [view_result.py](example/python/view_result.py)        |
| `pressure_preload.tres` and `pressure.tres` | Equilibria at 0.04 kPa and 0.06 kPa on the first path, respectively. `pressure_displacements.csv` contains the final nodal displacements |
| `pressure_sensitivity.csv`                  | Derivatives of `J` with respect to each node’s initial coordinates in columns `dJ_dx`, `dJ_dy`, and `dJ_dz`                              |
| `pressure_material_sensitivity.csv`         | Parameters of `material_0` in the `C3D4` block and their corresponding derivatives `dJ_dmu` and `dJ_dkappa`                              |
| `.log`                                      | Iteration residuals, load increments, and timings. Multi-worker runs also record the step, worker, and device                            |

TorchFEA saves models and results separately. Archives omit autograd graphs, runtime caches, and stiffness matrix factorizations. After loading a model, call `initialize()` to prepare runtime data or `solve()` to run the analysis again.

## Supported elements, materials, and outputs

-   **Solids and surfaces** include C3D4, C3D6, C3D8, C3D10, C3D15, C3D20, T3, T6, Q4, and Q8. TorchFEA collects faces that occur only once into the `part_extern` surface. You can query face topology and triangulated surface meshes.
-   **Materials** include LinearElastic, NeoHookean, NeoHookeanLnJ, MooneyRivlin, Yeoh, Gent, ArrudaBoyce, and Ogden. You can assign materials to subsets of elements or superpose material responses. See the [material mapping limits](docs/design/INP.md#材料与单元) for INP export.
-   **Postprocessing** provides forces and stiffness in the full coordinate system, integration point coordinates and weights, shape functions, deformation gradients, strain energy density, and first Piola–Kirchhoff stress.

## Troubleshooting

| Problem                                                              | What to check                                                                                                                                                                                              |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CMake selects the wrong PyTorch installation or cannot find LibTorch | Check the `Using PyTorch from` message. Set `-DPython3_EXECUTABLE=...` or `-DTorch_DIR=.../share/cmake/Torch` to select an installation                                                                    |
| Python reports a missing shared library or undefined symbol          | Check the package path with `python -c "import torchfea; print(torchfea.__file__)"`. If you set `TORCHFEA_LIBRARY`, make sure it points to a library built from the same source revision                   |
| The solver uses SparseLU on x86                                      | Run `python -c "import torchfea as fe; print(fe.solver.SparseSolver.pardiso_diagnostic())"`. For native applications, set `PYPARDISO_MKL_RT` to the absolute path of the MKL runtime library before launch |
| A Windows Debug build fails to link                                  | Use `RelWithDebInfo` or `Release` with a Release build of PyTorch. Debug requires a matching Debug LibTorch SDK                                                                                            |
| VS Code still links to the previous Python environment               | Run `Python: Select Interpreter`, then `CMake: Delete Cache and Reconfigure`, and rebuild the target                                                                                                       |

## Documentation

[Command-line solver](docs/design/cli/README.md) · [User manual (Chinese)](docs/README.md) · [Design notes](docs/design/README.md) · [CLI build and dependencies (Chinese)](docs/design/cli/BUILD.md)

[Python API](docs/design/PYTHON.md) · [C API](docs/design/CAPI.md) · [INP conversion](docs/design/INP.md) · [Kernel architecture](docs/design/ARCHITECTURE.md) · [Coding conventions](docs/design/CODING_RULES.md)

Developed by Zenan Song
