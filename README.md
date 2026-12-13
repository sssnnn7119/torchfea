# TorchFEA — C++ Static Finite-Element Kernel

**Developed by Zenan Song**

TorchFEA builds nonlinear solid models with LibTorch tensors and computes static
equilibrium and adjoint design sensitivities. The `rebuildcpp` branch organizes
components into Definition, Parameters and Runtime. Parameters store Tensor
inputs; prepared runtimes perform the calculations and retain the input graphs.
The refactor preserves the existing numerical algorithms.

The controller owns the definition tree and the Assembly. Each model references its
definition and owns its child models through shared pointers. Parent definitions
retain read-only child definitions through shared pointers. Initial parameters are detached
copies. Explicit parameter updates retain the design graph. On each device, a
parent runtime and the corresponding child model share the same child runtime.

See the [architecture](docs/ARCHITECTURE.md), [coding rules](docs/CODING_RULES.md)
and [INP interface](docs/INP.md) for the component and ownership contracts.

## Python

The [ctypes package](docs/PYTHON.md) uses the C API for computation and exchanges
PyTorch tensors with the kernel, including their autograd history. It provides
typed definitions, working components, parameters, device runtimes and solver
callbacks. From a Python 3.12+ environment with PyTorch 2.9.1, CMake, setuptools
and wheel installed, run

```sh
python -m pip install --no-build-isolation -e .
python example/python/pressure_test.py example/models/pressure_c3d4.inp build/c3d4-python cpu
```

An existing CMake build also provides a ready-to-import package in
`build/native/python` via the `torchfea_python` target. Set `PYTHONPATH` to that
directory to use it without installation. Pass `-DTORCHFEA_BUILD_PYTHON=OFF`
for a native-only build.

## Build

Use CMake 3.20 or later, C and C++20 compilers and an external LibTorch installation.
The build uses the bundled zlib and libzip sources for model and result archives.
Activate a Python environment containing PyTorch to use its bundled C++ headers
and libraries:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel 4
ctest --test-dir build/native -C Release --output-on-failure
```

CMake discovers PyTorch through the selected interpreter. Select one explicitly
with `-DPython3_EXECUTABLE=/path/to/python`, or select a standalone LibTorch SDK
with `-DCMAKE_PREFIX_PATH=/path/to/libtorch`. These are local configure options;
project files contain no machine-specific LibTorch paths. Use a fresh build
directory after switching installations.

The kernel precompiles `<torch/types.h>` by default. Pass
`-DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON` to check a build without it.
CI uses Ninja for native tests and wheel builds. To reproduce this locally,
install Ninja and add `-G Ninja` to the configure command in a fresh build directory.
On Windows, run that command from a Visual Studio developer shell for the target architecture.

In VS Code, select the environment with **Python: Select Interpreter**, then run
**CMake: Configure** and **CMake: Build**. The pre-configure task saves the resolved
interpreter under `build/`. After changing environments, use
**CMake: Delete Cache and Reconfigure**. Choose the `pressure_test` launch target
and use **CMake: Debug** to enter the example. On Windows with a release PyTorch
wheel, choose **RelWithDebInfo** or **Release**.

The `torchfea_kernel` target is a static library. Applications link this target
and include the native headers from `src/include/`.

## Contact and element examples

Run the examples from the repository root. The C++ executables use the example
names below. Append `_c` for the C99 target or run the corresponding Python script.
All three versions import parts from [example/models](example/models) and build
the assembly and work condition explicitly.

| Example | Input | Calculation |
| --- | --- | --- |
| [contact_test](example/python/contact_test.py) | `contact_c3d4_c3d8.inp` | Inflate a C3D4 actuator at 0.02 against a rotated C3D8 block. |
| [self_contact_test](example/python/self_contact_test.py) | `self_contact_c3d4.inp` | Apply 0.06 pressure with separate self-contact on four surfaces. |
| [element_test](example/python/element_test.py) | `element_c3d*.inp` | Compare C3D4, C3D6, C3D8, C3D10, C3D15 and C3D20 under a body force density of 9.8e-6 along X. |
| [surface_test](example/python/surface_test.py) | `surface_c3d8.inp` | Translate the block by 40 along X and apply 0.0005 pressure to its quadrilateral surface. |

```sh
build/native/contact_test
build/native/self_contact_test_c
python example/python/element_test.py
python example/python/surface_test.py
```

These four examples default to CPU. The optional positional arguments are the
input file (the models directory for `element_test`), output directory and device.
For example, `python example/python/element_test.py example/models build/elements cuda`
runs the six meshes on CUDA.

Each example writes a log, model archive, static result and displacement CSV under
`build/example/output/<example>/`. The element comparison also writes the six
head translations and rotations to `element_results.csv`. Use separate output
directories when comparing languages.

To inspect a deformed mesh, install PyVista and pass the model file to the viewer.
It reads the matching displacement CSV from the same directory. An optional second
argument saves a PNG without opening a window.

```sh
python example/python/view_result.py build/example/output/contact_test/contact.tfea
python example/python/view_result.py build/example/output/element_test/element_c3d20.tfea build/c3d20.png
```

## Python cantilever from CAD

[cantilever_beam.py](example/python/cantilever_beam.py) builds a 100 × 10 × 10 mm
steel beam with `torchfea_cad`, meshes it with Gmsh and promotes the mesh to C3D10.
The left face is clamped. A reference point coupled to the right face carries a
100 N load in the negative Z direction. The expected tip displacement is about
−0.19 mm.

With TorchFEA installed and the `torchfea_cad` checkout beside this repository, run

```sh
python -m pip install -e ../torchfea_cad
python example/python/cantilever_beam.py
python example/python/view_result.py build/example/output/cantilever_beam/cantilever.tfea
```

The last command requires PyVista. The example saves the CAD history, model,
static result, displacement CSV and log in `build/example/output/cantilever_beam/`.
Optional arguments select the output directory and device, for example
`python example/python/cantilever_beam.py build/beam cuda`.

## C3D4 pressure and shape sensitivity example

The [Python example](example/python/pressure_test.py), [C99 example](example/c/pressure_test.c) and [native C++ example](example/kernel/pressure_test.cpp) run the same
[C3D4 input deck](example/models/pressure_c3d4.inp) with one Part, 20,723 nodes and 94,240
tetrahedral elements:

- Import only `final_model` using `FeaInp.to_part`, including its mesh, materials, sets and surfaces. Create the assembly and its conditions in the example.
- Fix `surface_0_Bottom` and couple `surface_0_Head` to a reference point at `(0,0,80)`.
- Register four independent pressure paths on `surface_1_All`. Each path starts at zero and solves two absolute targets, 0.04 and 0.06 kPa, for eight tasks in total.
- Export the final equilibrium and sensitivity of the first path, `route_1_0.06kPa`.
- Compute the derivative of the reference point's y rotation with respect to
  every Part node coordinate, producing a `[20723,3]` gradient.

```sh
cmake --build build/native --config Release --target pressure_test_c --parallel 4
build/native/pressure_test_c
```

Run from the repository root to use the default input `example/models/pressure_c3d4.inp`.
Workers 1 and 2 use CPU. Workers 3 and 4 default to separate streams on the same CUDA device. Pass `cpu` as the third argument for four CPU workers.
The native target is `pressure_test`. All three accept the same arguments and use the same output filenames.
For a multiconfiguration generator, use `build/native/Release/pressure_test_c`.
Optional arguments are the input INP, output directory and device for workers 3 and 4.

```sh
build/native/pressure_test_c example/models/pressure_c3d4.inp build/c3d4-c cpu
build/native/pressure_test example/models/pressure_c3d4.inp build/c3d4-cpp cpu
```

Default outputs are under `build/example/output/pressure_test/`:

| File | Contents |
| --- | --- |
| `pressure.tfea` | Model definitions, solver options and all four two-step paths |
| `pressure.tres` | Pressure target and accepted static state |
| `pressure_displacements.csv` | Part name, zero-based node index, reference coordinates and full nodal displacements |
| `pressure_test.log` | Task names, worker numbers, devices, iteration details and busy time per worker |
| `pressure_sensitivity.csv` | `part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz` |

The CPU run converges at full pressure with a head y rotation of approximately
`1.67711225 rad`. The example obtains the rotation through the reference point's
full-coordinate slice, keeping the objective independent of reduced-coordinate
ordering. The static solve runs with gradient recording disabled.
`controller.get_sensitivity_analyzer()` applies differentiable design inputs
to a separate assembly and builds its runtimes before evaluating the objective.
See the [multi-step sensitivity example](docs/ARCHITECTURE.md#6-设计变量与伴随灵敏度).

## Implemented interfaces

| Area | Current support |
| --- | --- |
| Solid interpolation | C3D4, C3D6, C3D8, C3D10, C3D15, C3D20 |
| Surface interpolation | T3, T6, Q4, Q8 with [face topology, automatic `part_extern` and triangle meshes](docs/PYTHON.md#面拓扑与三角网格) |
| Materials | LinearElastic, NeoHookean, NeoHookeanLnJ, MooneyRivlin, Yeoh, Gent, ArrudaBoyce, Ogden |
| Assembly | Shared-part instances, reference points, rigid coupling, zero node and reference-point boundaries |
| Applied loads | Follower pressure, reference-point force and moment, volume force, scalar coordinate penalty |
| Mechanical interactions | Reference-point and fixed-point springs, spherical and single-DoF joints, surface contact and self-contact |
| Static solver | Named work-condition tree with per-root initial displacements, Newton iteration, line search and load cutback |
| Postprocessing | Reference Gauss points, shape functions, integration weights, deformation gradients, strain energy density, first Piola stress, GC to RGC indices |
| Sensitivity | Load Jacobians and adjoint gradients of scalar objectives combining displacements and Jacobians across selected work conditions |
| INP | Part and assembly import, static job export, springs, scalar penalties, opt-in ideal joint connectors and frictionless hard contact |

See the [load definitions and parameter order](docs/ARCHITECTURE.md#载荷与相互作用)
and the [load tests](tests/cpp/test_loads.cpp) for examples of mixed work conditions.

Given a root work condition `root`, configure the worker devices and register the step before transferring the solver to the controller:

```cpp
torchfea::StaticOptions options;
options.m_worker_devices = {torch::Device("cpu"), torch::Device("cpu"), torch::Device("cuda:0")};
auto solver = std::make_unique<torchfea::StaticImplicitSolver>(options);
solver->add_step(root);
controller->set_solver(std::move(solver));
```

Each call to `add_step(step)` creates an independent root. Use `add_step(step, parent_name)` to continue a previous equilibrium. Siblings become eligible together
after the parent converges. Workers on the same device share geometry and maintain
independent loads. Results follow registration order. Displacements are stored on CPU, and
`m_execution_device` identifies the runtime used for each solved step. An empty device list runs one worker on CPU.

## Model and result archives

`solver.get_step(name)` returns the input work condition. Use `solver.get_result(name)`
for the latest accepted state and `solver.get_results()` for all steps in registration order.
Each `StaticResult` owns a snapshot of its target in `m_work_condition`.
Check `m_converged` before treating `m_gc` as a solution at full load. For a partial
step, `m_factor` gives the accepted load fraction. Skipped steps have undefined `m_gc`.

```cpp
controller->save_model("model.tfea");
auto model = torchfea::FEAController::load_model("model.tfea", {torch::kCPU});
const auto results = model->solve();
results.front().save("root.tres");
const auto root = torchfea::StaticResult::load("root.tres");
```

The model archive stores the definition tree, initial parameters, solver options
and work-condition tree. Omit the device argument to keep the saved workers.
Loading a model leaves construction of the assembly and runtimes to `initialize()`
or `solve()`. Each result file stores one step independently. You can pass
`root.m_gc` to `model->solve()` as an initial guess for a matching model.

Both files are versioned ZIP archives for built-in components. Tensors load on
CPU with their original shape and dtype. Autograd graphs, runtime caches and
solver factorizations are excluded. Previous archive formats are unsupported.

## Numerical execution

The sparse direct solver discovers MKL PARDISO dynamically and falls back to
Eigen SparseLU. CPU Newton steps use a direct solve. On CUDA, Newton uses CG until the scaled
residual is below 0.01 or the small-step counter exceeds five. Direct
factorization runs on CPU, including when assembly tensors use a CUDA device.
The full bundled example has been verified on CPU and CUDA.

Call `set_parameters()` to save new model inputs. `solver.solve(assembly)` prepares the element and assembly
runtimes once per requested device before the workers start. Runtime methods read
prepared calculation data. Work conditions update load runtimes through
`AssemblyRuntime::apply()`.

## C API

The default build provides a C99 shared library and a standalone
[public header](include/torchfea.h). Install with
`cmake --install build/native --config Release --prefix /path/to/sdk`.
Consumers can use `find_package(TorchFEA CONFIG REQUIRED)` and link
`TorchFEA::capi` without compiling the kernel. The matching LibTorch shared
libraries must be discoverable at runtime. See the [C API guide](docs/CAPI.md)
and [C99 integration test](tests/c/test_capi.c) for direct construction of a model,
assembly of COO systems, load replay and differentiation. The optional
[Python graph test](tests/python/test_capi_graph.py) passes tensor ownership
across the ABI using a matching PyTorch installation.

## Next interfaces

INP conversion imports Parts and supported assembly definitions. The caller configures
the Solver and work conditions after import, as shown in the example. `FeaInp` exposes
`from_controller`, `to_controller`, `to_part`, `from_inp` and `to_inp`.
The following modules remain to be migrated:

- Model identity checks and automatic restart from saved results.
- Work-condition state restoration and integration-point postprocessing.
- Additional constitutive laws and Abaqus interaction mappings beyond the [supported subset](docs/INP.md).
- C++ facade.

See the [C3D4 capability review](docs/ARCHITECTURE.md#原-c3d4-算例所需能力)
for the remaining work around the full example.

## Tests and layout

CTest covers the C99 interface and nine native groups including static assembly and branched solving, solid rules,
surface integration, rigid coupling, parameter/runtime isolation, NeoHookean
constitutive derivatives, INP round trips and model conversion, native archives, and load and interaction derivatives. The imported
small pressure model verifies the reference-point rotation and load Jacobian
sensitivities against coordinate differences for linear and quadratic tetrahedra.
The static tests also compare a two-step, two-load objective with independent
perturbed solves. Load tests check force against the energy gradient, tangent action
against central differences, and joint and contact response against Python reference values.
Generated test data stays under the build directory.

```text
include/torchfea.h       # Public C99 interface
src/torchfea.cpp         # C ABI implementation
src/include/             # Native declarations
  part/                  # Part, solid elements, surfaces and materials
  assembly/              # Assembly, runtimes, instances and conditions
  solver/                # Sparse and static solvers and results
  inp/                   # INP records, parsing, writing and solid-part import
src/kernel/              # Matching implementations
  serialization/         # Native archive format and definition tree encoding
example/kernel/          # Native C++ examples
example/c/               # C99 examples through torchfea.h
example/python/          # Python examples and optional PyVista viewer
example/models/          # Shared input decks
tests/c/                 # C99 integration test
tests/cpp/               # Native numerical and interface tests
cmake/                   # External LibTorch discovery
thirdparty/              # Native dependencies
docs/                   # Architecture and development rules
```

Set `-DTORCHFEA_BUILD_CAPI=OFF` to omit the shared library,
`-DBUILD_TESTING=OFF` to omit tests, or
`-DTORCHFEA_BUILD_EXAMPLES=OFF` to omit the examples.
