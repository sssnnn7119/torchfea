# TorchFEA — A PyTorch Finite-Element Analysis Framework

**Developed by Zenan Song**

TorchFEA is a research-oriented finite-element framework built on PyTorch. It
provides a single object model for parts, assemblies, materials, loads,
constraints, solvers, and results, with automatic differentiation available
through the same tensor-based formulation. Models can be authored from Python,
imported from Abaqus-style `.inp` files, or built interactively in the
Gmsh/OCC-based CAE interface.

## Features

- Nonlinear three-dimensional solid mechanics with PyTorch tensors and
  float64 arithmetic
- Static implicit Newton–Raphson solving with line search, PARDISO or SuperLU
  sparse direct solves, and conjugate gradients
- Dynamic implicit (Newmark-β) and dynamic explicit (central-difference)
  solvers
- Neo-Hookean, Mooney–Rivlin, Yeoh, Gent, Arruda–Boyce, Ogden, and
  Saint Venant–Kirchhoff/linear-elastic material models
- Pressure, body force, concentrated force, moment, springs, penalty degrees
  of freedom, self-contact, and body-to-body contact
- Reference points, node coupling, displacement boundaries, named node/element
  sets, and surface sets
- PyTorch automatic differentiation for Jacobians, sensitivities, and
  optimization workflows
- Native Gmsh OCC CAD histories with boxes, wedges, cylinders, spheres, cones,
  tori, STEP import, transforms, and Boolean operations
- Abaqus-style CAE preprocessing and postprocessing UI with BREP/mesh views,
  selection, contour plots, deformation-gradient, stress, strain, and result
  export
- Native `.npz` model/result serialization with model check codes for result
  validation
- Complete Abaqus/Standard static job export through
  `controller.export_inp("model.inp")`; see
  [supported mappings and limitations](docs/abaqus_export.md)

## Installation

TorchFEA requires Python ≥ 3.12 and uses PyTorch **float64** tensors.
The macOS target is Apple Silicon with the default CPU device. PyTorch's
MPS backend lacks float64 tensor support. On CUDA systems, select the GPU
through PyTorch's normal device settings.

Install a released package:

```bash
pip install torchfea
```

Install the current checkout while developing:

```bash
pip install -e .
```

TorchFEA installs PyPardiso automatically on x86-64 Linux and Windows.
The Python solver prefers PARDISO whenever its runtime is available. If it
cannot load, factorize, or solve a matrix, the Python solver uses SciPy SuperLU.

On an Apple Silicon Mac, install this checkout with native arm64 Python 3.12.
To reproduce the macOS 15 test environment with uv, run these commands from
the repository root. The example solves a gravity-loaded joint chain.

```bash
uv sync --locked --python 3.12
uv run python examples/joint_chain_test/joint_chain_gravity.py
```

The GUI entry point is installed with the package:

```bash
torchfea-ui
```

When running directly from the source tree, use:

```bash
python -m torchfea.ui
```

## Building the C++ static kernel

Build with a C99 compiler, a C++20 compiler and CMake 3.20 or later. Activate
the Conda environment or virtualenv containing PyTorch before configuring.
CMake uses that interpreter's LibTorch headers and libraries. In VS Code,
select the environment with **Python: Select Interpreter**. For a standalone
LibTorch SDK, pass `-DCMAKE_PREFIX_PATH=/path/to/libtorch` instead. Use a fresh
build directory when switching between SDKs or Python environments. On Linux
the C++ kernel can link a CUDA-enabled PyTorch package using its prebuilt
shared libraries, including on a build machine without `nvcc`.
CMake builds libzip and zlib from `thirdparty/` and uses the Eigen and cKDTree
sources in the same directory. For x86 targets, all compilers build support for
the optional Intel MKL runtime. The native direct solver prefers PARDISO for
float64 matrices and falls back to `Eigen::SparseLU` if PARDISO is unavailable
or fails. On x86, a process started in an activated Conda environment also
searches that environment for the MKL runtime. Other target architectures use
`Eigen::SparseLU` directly. [Vendored sources and versions](thirdparty/README.md)

```sh
cmake -S . -B build/native
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

### Debugging the C++ pressure example

The `pressure_test` target runs the Python pressure benchmark. Select the
C3D4 or C3D10 mesh by editing the `input` path in `example/cpp/pressure_test.cpp`
and rebuilding the target. The example uses CPU float64, applies a
pressure of 0.06 to `surface_1_All`, fixes `surface_0_Bottom`, and couples
`surface_0_Head` to the reference point at (0, 0, 80).

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug --config Debug --target pressure_test
```

In VS Code, select the **Debug** build configuration and choose `pressure_test`
as the CMake launch target. Set a breakpoint on `fe->solve()`, then use
**CMake: Debug** to step into the kernel. The working directory is the repository
root. Each run writes the model and result NPZ files beside the input mesh in
`example/cpp/models/`. As in the Python benchmark, the terminal displays the
Newton iteration table and INFO-level solver messages. The mesh's `.log` file
also receives one DEBUG record per iteration with energy, residual and timings.
[Example source](example/cpp/pressure_test.cpp)

## Quick start: INP model and static solve

The following is the same construction pattern used by the pressure examples:

```python
from pathlib import Path

import torch
import torchfea

torch.set_default_dtype(torch.float64)

inp = torchfea.FEA_INP()
inp.read_inp(Path("examples/models/C3D4.inp"))

fe = torchfea.from_inp(inp)
fe.solver = torchfea.solver.StaticImplicitSolver(tol_error=1e-8)

fe.assembly.add_load(
    torchfea.loads.Pressure(
        instance_name="final_model",
        surface_set="surface_1_All",
        pressure=0.06,
    ),
    name="pressure-1",
)
fe.assembly.add_boundary(
    torchfea.boundarys.Boundary_Condition(
        instance_name="final_model",
        set_nodes_name="surface_0_Bottom",
        indexDoF=[0, 1, 2],
    ),
    name="fixed-bottom",
)

result = fe.solve()
print(result.converged, result.GC.shape)

fe.save_model("model.npz")
result.save("result.npz")
```

The same `Assembly` API is used for reference points, coupling constraints,
springs, contact, additional instances, materials, and boundary conditions.
See [`docs/usage.md`](docs/usage.md) for complete examples.

## CAD construction from Python

CAD is represented as a serializable feature history owned by
`FEAController.cad`. The history is replayable and independent of the UI:

```python
from torchfea import FEAController
from torchfea.cad import Box, Cylinder, Cut

fe = FEAController()
history = fe.cad.add_part("Part-1")

history.add(Box("Box-1", dx=20, dy=10, dz=5))
history.add(Cylinder("Cylinder-1", x=10, y=5, radius=2, dz=5))
history.add(Cut("Cut-1", object_id="Box-1", tool_id="Cylinder-1"))

# Generate a C3D4 Part with one global mesh size.
part = fe.cad.mesh_part("Part-1", mesh_size=1.5)
```

Every feature is an explicit serializable class with a discoverable Python
signature. The available operations are `Box`, `Wedge`, `Cylinder`, `Sphere`,
`Cone`, `Torus`, `StepImport`, `Fuse`, `Cut`, `Intersect`, `Fragment`,
`Translate`, `Rotate`, `Dilate`, and `Mirror`. `CADHistory` also provides typed
convenience methods such as `add_box`, `cut`, and `rotate`.
After meshing, attach the returned native `Part` to an `Assembly`, assign
materials and density to its element blocks, add an `Instance`, and define the
analysis conditions through the normal model API. The CAE UI performs these
same kernel operations and saves the history through `FEAController.save_model`.

## CAE workflow

The graphical preprocessor and postprocessor are launched with
`torchfea-ui`. The preprocessor supports:

1. Gmsh/OCC geometry histories and Boolean features
2. Part materials, density, node sets, element sets, and surfaces
3. Reference points, instances, boundaries, couplings, and loads
4. One project-wide mesh size and FE mesh generation
5. Part/assembly geometry and mesh views with BREP picking
6. Native model save, INP export, and STEP import/export

The postprocessor can inspect all instances or one instance, display
displacement, deformation-gradient, Green–Lagrange strain, Cauchy stress,
Mises values, volume ratio, and strain energy, and export `.npz` or `.csv`
results. Both CAD and mesh views provide standard camera views and section
clipping.

An `.npz` created from an INP model is treated as a discrete-mesh model: it
retains the existing nodes, elements, sets, materials, loads, and constraints
without inventing a CAD history or remeshing it. A CAD-created model retains
its OCC history and can be rebuilt in the UI.

See [`docs/cae_ui.md`](docs/cae_ui.md) for the complete CAE workflow and
[`docs/materials.md`](docs/materials.md) for constitutive equations and
small-strain parameter matching.

## Persistence and result validation

Use the controller serializer for a complete native model:

```python
import torchfea

model = torchfea.load_model("model.npz")
result = model.solve()
```

`FEAController.save_model` stores the assembly, discrete parts, CAD histories,
materials, sets, loads, constraints, boundaries, and solver settings in the
native torchfea representation. `StaticResult.save/load` and
`DynamicResult.save/load` store solver results separately. Model and result
archives carry a compact model check code; the UI rejects a result whose code
or degree-of-freedom layout does not match the loaded model.

## Repository layout

```text
src/torchfea/
├── controller.py       # model construction, solve, and serialization
├── inp.py              # typed INP model and lossless parsing/writing
├── converters/         # mappings between native and external models
├── cad/                # Gmsh OCC history and meshing
├── model/              # Assembly, Part, elements, materials, loads, BCs
├── solver/             # static and dynamic solvers/results
└── ui/                 # PySide6 + VTK CAE interface

docs/                   # usage, architecture, solver, loads, and CAE guides
examples/              # element, pressure, contact, dynamics, and sensitivity cases
```

Useful references:

- [`docs/usage.md`](docs/usage.md) — Python model definition and solving
- [`docs/cae_ui.md`](docs/cae_ui.md) — CAE pre/postprocessor workflow
- [`docs/structure.md`](docs/structure.md) — package architecture and data flow
- [`docs/solver.md`](docs/solver.md) — nonlinear and dynamic solver details
- [`docs/loads.md`](docs/loads.md) — load interface and examples
- [`docs/contact_performance.md`](docs/contact_performance.md) — contact memory optimization and time/memory benchmarks
- [`docs/materials.md`](docs/materials.md) — material models, theory, and parameters
- [`docs/elements/elements_types_CHN.md`](docs/elements/elements_types_CHN.md) — element formulas and integration rules
- [`docs/elements/isoparametric_and_quadrature_CHN.md`](docs/elements/isoparametric_and_quadrature_CHN.md) — mapping and quadrature details

## License and scope

TorchFEA is research software. For production or safety-critical engineering
use, validate the formulation, material parameters, mesh convergence, and
solver settings for the target problem before relying on the results.
