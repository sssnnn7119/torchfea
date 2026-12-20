# TorchFEA

**English** · [简体中文](README.zh-CN.md)

**A differentiable finite element solver for 3D static analysis, built on LibTorch** · C++20 · C99 · Python · CPU / CUDA

TorchFEA computes displacements, reaction forces, and stresses, along with their derivatives with respect to design variables. The [soft actuator example](example/python/pressure_test.py) uses the change in equilibrium tip rotation between two pressure levels as its objective. Adjoint analysis gives the gradient with respect to the initial nodal coordinates and material parameters.

[Quick start](#quick-start) · [Shape gradients](#compute-a-shape-gradient) · [Build from source](docs/guide/build.en.md) · [Examples](#examples) · [User manual (Chinese)](docs/README.md) · [Class reference](docs/reference/README.md)

## Capabilities

| Task                                    | Features                                                                                                                 | Examples and interfaces                                        |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| Analyze large deformations              | Linear elastic and hyperelastic solids, follower pressure, body forces, concentrated forces, and moments                 | [Plate under pressure](example/python/surface_test.py)         |
| Model assemblies                        | Multiple instances of a part, reference points, rigid coupling, springs, joints, contact, and self-contact               | [Contact example](example/python/contact_test.py)              |
| Compare loading paths                   | Independent root steps, branching load histories, per-root initial conditions, and concurrent CPU and CUDA workers       | [Multi-step pressure example](example/python/pressure_test.py) |
| Optimize shapes and material properties | Adjoint sensitivities with respect to nodal coordinates and material parameters, load Jacobians, and their sensitivities | [Python sensitivity API](docs/guide/sensitivity.md)            |
| Embed the solver in an application      | Python exchanges PyTorch tensors through ctypes. C and C++ applications can link against the shared library              | [C++20](docs/cpp_api.md) · [C API](docs/guide/c-api.md)                                   |

The kernel supports static analysis of 3D solids. Build a model in code or import a part or assembly from an Abaqus INP file. After importing, configure the solver and load steps in your application. See the [INP guide](docs/guide/inp.md) for supported keywords and export limitations.

## Quick start

### Run a model from the command line

After [building the CLI](docs/guide/build.en.md), run the [two-step beam](example/models/beam.tfea) from the repository root. Use the executable name from your build.

```sh
build/native/bin/torchfea-2.0.2-linux-x86_64-torch2.9.1 example/models/beam.tfea -o build/example/beam --export vtu
```

Check `build/example/beam/summary.json` for convergence and open `bend.vtu` in ParaView. The [CLI guide](docs/guide/cli.en.md) covers model checks, [step selection and initial displacements](docs/guide/cli.en.md#step-selection-and-initial-displacements), worker devices, and exit codes.

### Get the source

The commands below use the source and examples from the `develop` branch. If you already have a checkout, run the installation commands from the repository root. For C or C++, skip to [Build from source](docs/guide/build.en.md).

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

The build uses the LibTorch libraries bundled with PyTorch in your active environment. You can keep an existing CPU or CUDA build of PyTorch 2.9.1. The editable install picks up changes to Python files directly. After editing C++ code, [rebuild the shared library](docs/guide/interfaces.md#本地动态库与增量开发) and restart Python.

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

For an objective that spans several load steps, read multiple states in the same callback. If it also depends on a load Jacobian, use `get_jacobian_sensitivity()`. See [Design variables and adjoint sensitivities](docs/design/sensitivity.md) for the derivation and implementation.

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

Installing TorchFEA with pip also installs Gmsh 4.15 on Linux x86-64, Windows x64 and macOS. On Linux and Windows ARM64, set `TORCHFEA_GMSH_LIBRARY` to a local Gmsh library for CAD. See [CAD from C++ and Python](docs/guide/cad.en.md).

```sh
python -m pip install -e .
python example/python/cantilever_beam.py
```

Gmsh meshes a 100 × 10 × 10 mm steel beam. TorchFEA converts the linear C3D4 elements to quadratic C3D10 elements. The left end is fixed. The right end face is coupled to a reference point at its center, where a 100 N force acts in the negative Z direction. The expected tip displacement is approximately **−0.1903 mm**. See the [cantilever source](example/python/cantilever_beam.py) for the modeling steps.

Outputs are saved under `build/example/output/cantilever_beam/`. To view the tip displacement field, run `python example/python/view_result.py build/example/output/cantilever_beam/cantilever.tfea`.

### Run multiple load steps with CPU and CUDA workers

The [pressure example](example/python/pressure_test.py) differentiates the change in tip rotation between two equilibria with respect to all nodal coordinates and the two Neo-Hookean moduli. See the [design vector and output columns](docs/guide/sensitivity.md#两工况转角增量对节点坐标和材料参数的导数).

Pass `cpu` as the third argument to run both steps on the CPU.

```sh
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/pressure-cpu cpu
```

The Python example defaults to one CUDA worker. The C and C++ examples run four paths with two CPU and two CUDA workers by default. Check availability with `python -c "import torch; print(torch.cuda.is_available())"`. CUDA supports tensor operations, assembly, and conjugate gradient solves. Direct factorization runs on the CPU.

Each example writes its model, results, log and displacement tables to `build/example/output/<example_name>/` by default. See [model and result files](docs/guide/io.md) for loading a saved solution.

## Supported elements, materials, and outputs

-   **Solids and surfaces** include C3D4, C3D6, C3D8, C3D10, C3D15, C3D20, T3, T6, Q4, and Q8. TorchFEA collects faces that occur only once into the `part_extern` surface. You can query face topology and triangulated surface meshes.
-   **Materials** include LinearElastic, NeoHookean, NeoHookeanLnJ, MooneyRivlin, Yeoh, Gent, ArrudaBoyce, and Ogden. You can assign materials to subsets of elements or superpose material responses. See the [material mapping limits](docs/guide/inp.md#材料与单元) for INP export.
-   **Postprocessing** provides forces and stiffness in the full coordinate system, integration point coordinates and weights, shape functions, deformation gradients, strain energy density, and first Piola–Kirchhoff stress.

## Documentation

[Build and dependencies](docs/guide/build.en.md) · [CLI](docs/guide/cli.en.md) · [Programming interfaces](docs/guide/interfaces.md) · [Kernel architecture](docs/design/architecture.md) · [Coding conventions](docs/design/coding-rules.md)

Developed by Zenan Song
