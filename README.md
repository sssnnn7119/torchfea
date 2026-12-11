# TorchFEA — C++ Static Finite-Element Kernel

**Developed by Zenan Song**

On the `rebuildcpp` branch the native kernel is being rewritten. The current executable example builds a C3D4 pressure problem from mesh and problem definitions and solves it on the CPU. `FEAController` retains named parts and owns the assembly and static solver; the assembly owns its definition and single `AssemblyRuntime`.

See the [new kernel architecture](docs/ARCHITECTURE.md) for component responsibilities, runtime ownership, solve and sensitivity flows, and the next design decisions.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

CMake discovers an external LibTorch SDK or PyTorch in the selected Python environment. The example target is `pressure_test`. The tests cover solid quadrature, rigid coupling, force and tangent assembly, branched static steps and adjoint sensitivities. The C and Python wrappers, INP conversion, persistence and the full material and load libraries described below belong to the previous implementation.

## Previous implementation

- Nonlinear three-dimensional solid mechanics using LibTorch tensors and
  float64 analysis coordinates
- Solid elements: C3D4, C3D10, C3D6, C3D15, C3D8 and C3D20; surface elements:
  T3, T6, Q4 and Q8
- LinearElastic, NeoHookean, NeoHookeanLnJ, MooneyRivlin, Yeoh, Gent,
  ArrudaBoyce and Ogden materials, with whole-block or subset assignments
- Parts, shared-part instances, reference points, named node/element sets,
  surface sets, displacement boundaries and kinematic coupling
- Pressure, body force, concentrated force, moment, springs, penalty degrees
  of freedom, penalty joints, self-contact and body-to-body contact
- Static Newton iteration with backtracking line search and load-increment
  cutback
- Sparse direct solves with optional PARDISO and Eigen SparseLU, plus
  LibTorch conjugate gradients
- Displacement/load Jacobians, adjoint design sensitivities, and single-state
  and multistate Jacobian sensitivities
- Abaqus-style INP parsing/writing, solid-mesh import and static job export
- NPZ model/result persistence, model identities and
  registered native subclasses

## Build

Use a C99 compiler, a C++20 compiler and CMake 3.20 or later. The target platforms
are Linux x86_64, Windows AMD64 and macOS arm64.

LibTorch is supplied externally. To use a standalone LibTorch SDK, pass its
location when configuring:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

Alternatively, activate a Conda environment or virtualenv containing PyTorch;
CMake can discover the LibTorch headers and libraries bundled with that
installation. Select an interpreter explicitly with
`-DPython3_EXECUTABLE=/path/to/python` if needed. Use a fresh build directory
when switching LibTorch installations.

In VS Code, install the recommended Python, CMake Tools and C/C++ extensions.
**CMake Tools 1.24 or newer is required for automatic Python selection.** Use
**Python: Select Interpreter** to select the environment containing PyTorch, then
click **CMake: Build**. A pre-configure task resolves Python in the task's workspace
context and writes the selection to `build/vscode-python.cmake`. The tracked
`.vscode/python.cmake` entry point loads it on every configure and reports how to
repair a missing selection. The task uses CMake script mode to start the selected
Python directly; Node and VS Code's Electron executable are not needed.
If CMake is not on `PATH`, set **CMake: Cmake Path** (`cmake.cmakePath`) to the
absolute path of the installed CMake executable in VS Code's user settings.
With older CMake Tools, first use **Tasks: Run Task → TorchFEA: Select Python for
CMake**; rerun this task after changing interpreters. See the
[CMake Tools 1.24 release notes](https://github.com/microsoft/vscode-cmake-tools/blob/main/CHANGELOG.md#124)
for the `preConfigureTask` requirement.
After changing the compiler or Python environment, run **CMake: Delete Cache and
Reconfigure**. Activating an environment in the integrated terminal does not
select the Python interpreter for CMake Tools.

The `torchfea_kernel` target is a static library. Native applications link it
and include headers from `src/include/`; the bundled example demonstrates this
in [example/kernel/CMakeLists.txt](example/kernel/CMakeLists.txt).

The shared C API also has a [C++ facade](cpp/README.md) in `cpp/` and a
[Python ctypes facade](python/README.md) in `python/`. C++ applications link
`torchfea_cpp` and include `<torchfea/torchfea.h>`. For the Python development
package, configure with `-DTORCHFEA_BUILD_PYTHON=ON` and build `torchfea_python`;
import it with `PYTHONPATH=build/native/python`. Both facades call the public
C API and preserve live Tensor graphs.

CMake builds libzip and zlib from `thirdparty/` and uses the vendored Eigen and
cKDTree sources. See [dependency sources, versions and licenses](thirdparty/README.md).
On Linux and Windows, CMake links the prebuilt libraries of a CUDA-enabled Python
PyTorch installation without requiring a CUDA toolkit or `nvcc` on the build machine.
On Windows, use MSVC or clang-cl and select **RelWithDebInfo** (the VS Code default)
or **Release** with a release PyTorch wheel. A true Debug build requires a matching
Debug LibTorch SDK; see [PyTorch's ABI requirements](https://docs.pytorch.org/cppdocs/installing.html).
CUDA execution
requires a compatible GPU and runtime. Use CPU float64 on macOS arm64.

### Sparse solver backends

| Selector | Behavior |
| --- | --- |
| `auto` | On x86, prefer PARDISO for float64 matrices; fall back to Eigen SparseLU if unavailable or unsuccessful. Other architectures and dtypes use Eigen SparseLU. |
| `pardiso` | Require a supported platform, float64 matrix and working MKL runtime; report failures to the caller. |
| `scipy` | Use Eigen SparseLU. |
| `cg` | Use LibTorch CSR operations on the right-hand side device with a squared relative residual stopping criterion. |

Direct solves run on CPU, sum duplicate COO entries and reuse a factorization
for vector or multiple-column right-hand sides. Solutions for floating Tensor
right-hand sides return to their original device and dtype. PARDISO support is
compiled for x86 with GCC, Clang and MSVC. Python installations on Windows/Linux
x86_64 install the MKL runtime dependency automatically. The loader uses the active
pip, uv or Conda environment, including pip user installations; no PyPardiso package
is required. ARM targets continue to use Eigen SparseLU.

PARDISO defaults to MKL's TBB threading layer, retaining parallel factorization
without loading another Intel OpenMP runtime alongside PyTorch. An explicit
`MKL_THREADING_LAYER` set before starting the process is respected. The selected
layer is included in `pardiso_diagnostic()`. See
[MKL threading layers](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-0/mkl-set-threading-layer.html).

After updating TorchFEA, an existing environment can install the runtime with
`python -m pip install mkl`. Restart Python and use float64 before constructing
the model:

```python
import torch
import torchfea as fe

fe.set_default_dtype(torch.float64)
print(fe.SparseSolver.pardiso_diagnostic())
# After creating and factorizing a sparse solver:
# print(solver.backend)  # pardiso, sparselu or cg
```

The Newton iteration table reports the actual backend in its `backend` column.
For a static solver, `solver.linear_solver_backend` returns the most recent Newton
linear backend, or `not_run` before a linear solve. The Python pressure example
also prints the Python executable, loaded TorchFEA library and MKL diagnostic.
Automatic fallback reports its first runtime or factorization failure even when
TorchFEA logging has not been enabled.

Native C++ applications can provide MKL through `VIRTUAL_ENV`, `CONDA_PREFIX`,
`MKLROOT`, the Windows `PATH`, or the system loader. `PYPARDISO_MKL_RT` explicitly
selects one runtime file and must be set before the first sparse factorization.
An invalid explicit path reports its loader error when PARDISO is requested;
`auto` still falls back to SparseLU. Float32 and complex matrices also use SparseLU.

For an older installation reporting Windows `OMP: Error #15`, select TBB before
starting Python, then update TorchFEA for the automatic default:

```powershell
$env:MKL_THREADING_LAYER = "TBB"
python example/python/pressure_test.py
```

The separate PyTorch warning `No module named 'numpy'` can be resolved with
`python -m pip install numpy` in the same environment.

## Quick start: INP model and static solve

Run from the repository root. This CPU example uses the bundled C3D4 model:

```cpp
#include "controller.h"
#include "inp/inp.h"
#include "assembly/boundarys/boundary_condition.h"
#include "assembly/loads/pressure.h"
#include "solver/static/solver.h"

#include <cstdlib>
#include <memory>

int main()
{
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));

    const auto deck = torchfea::inp::FeaInp::from_inp("example/models/C3D4.inp");
    const auto fe = deck.to_controller();
    fe->m_solver = std::make_shared<torchfea::StaticImplicitSolver>(10000, 1e-8);

    fe->m_assembly->add_load(
        std::make_shared<torchfea::Pressure>("final_model", "surface_1_All", 0.06),
        "pressure-1");
    fe->m_assembly->add_boundary(
        std::make_shared<torchfea::BoundaryCondition>("final_model", "surface_0_Bottom"),
        "fixed-bottom");

    fe->save_model("build/model.npz");
    const auto result = fe->solve();
    result->save("build/result.npz");
    return result->m_converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

`FeaInp::to_controller()` imports solid parts, material assignments, sets and surfaces, and
by default creates one identity-transform instance per part. Define analysis
loads, boundaries and constraints through the native assembly API. Static job
export uses `fe->export_inp("build/model.inp")`; unsupported mappings raise errors.

Use `FeaInp::from_inp(path)` to open a deck and `deck.to_controller()` to import it.
Use `FeaInp::from_controller(controller)` to create a static job and `deck.to_inp(path)` to write it.

### Pressure benchmark and debugging

The kernel example [pressure_test.cpp](example/kernel/pressure_test.cpp) directly
links `torchfea_kernel` and additionally
couples `surface_0_Head` to a reference point at (0, 0, 80). It applies pressure
0.06 to `surface_1_All` and fixes `surface_0_Bottom`. After solving, it computes
the derivative of the reference point's y rotation (`GC[-2]`) with respect to
all coordinates of `final_model.nodes` and writes the `[node, 3]` gradient to CSV.
The single part is placed through an instance with explicit zero translation
and zero rotation.

The example defaults to CPU float64. Its positional arguments are the input
mesh, optional result NPZ path, sensitivity CSV path (default
`build/pressure_sensitivity.csv`), and device (default `cpu`). Pass `cuda:0` as the
fourth argument to use the first GPU. Both device paths initialize on CPU,
transfer the model tensors, then solve with the existing layout.

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug --config Debug --target pressure_test_kernel
build/debug/example/kernel/pressure_test_kernel example/models/C3D4.inp build/result.npz build/sensitivity.csv cpu
```

Run `build/debug/example/kernel/pressure_test_kernel` from the repository root with a
single-configuration generator. With a multiconfiguration generator, use the
executable in the `Debug` configuration subdirectory.

When using LibTorch from a PyTorch installation, activate its Conda environment
or virtualenv before starting VS Code with `code .` from the repository root.
CMake discovers LibTorch from that environment without machine-specific paths
in the project settings. If VS Code is already running, close it first so the
new process inherits the activated environment. After changing environments,
run **CMake: Delete Cache and Reconfigure**.

Choose the **Debug** CMake configuration and the `pressure_test_kernel` launch target,
then use **CMake: Debug**. The checked-in settings use the repository root as
the working directory. Set a breakpoint on `controller->solve()` to enter the kernel.

The terminal displays the Newton iteration table, convergence, the reference
point's y rotation and the CSV output path. The CSV contains
`part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz`, with zero-based node indices.
Results are saved only when an NPZ path is supplied.

## Architecture and persistence

`FEAController` retains the named part registry and owns an `Assembly` and a
`StaticImplicitSolver`. The assembly owns its input definition and one
`AssemblyRuntime`. The controller prepares the assembly and passes its runtime to the solver, which returns
`StaticResult` objects. Parts own mesh and element data; instances share parts while
retaining their own transforms and coordinate mappings.

Use `controller.get_part(name)` to access a registered part,
`controller.get_assembly().get_runtime()` to access the runtime and
`controller.get_assembly().update()` to refresh it after changing model inputs.
An assembly can also be constructed and updated independently, then passed to a
solver through `assembly.get_runtime()`.

Parameter records store model inputs. Runtime preparation copies the required
tensors while preserving their autograd graphs; energy, force and tangent
evaluations use those runtime values. Call `update()` after `set_parameters()`;
standalone materials also require an initial `update()`. Work conditions update
load runtime values while retaining the load's model parameter record.

`AssemblyRuntime` maps reduced free coordinates (`GC`) to full redundant generalized
coordinates (`RGC`) using its masks, indices and constraint order. The solver retains
the accepted `GC` for each work condition and uses the parent condition or a supplied
initial guess for the next solve. Constraints reconstruct coordinates in dependency
order and merge residual/tangent contributions in reverse order. Boundaries mask
prescribed degrees of freedom. Elements and loads provide the energy, force and
sparse tangent contributions.

`TensorTraversable` in `interfaces.h` defines the common tensor-traversal
interface used by models, surfaces and results. Their `detach_tensor_attributes`
overrides enumerate retained tensors and child objects; `TensorGraph` applies
graph cleanup or device transfer while tracking visited objects.

`FEAController::save_model` and `load_model` persist and restore native models;
`StaticResult::save/load` handle results separately. Archives store model
attributes and inheritance-based type identifiers. Models and results share one
model hash, which identifies geometry, topology, materials, sets and object
associations. Load parameter tensors, enabled flags and the entire solver
(settings, `GC`, `RGC` and caches) do not participate. Restore a result's
`work_conditions` with `set_work_conditions()` before rebuilding its coordinate
layout or evaluating it. Custom native types register with
`Serializable::register_subclass<T, Base>`; see the
[persistence tests](tests/cpp/test_persistence.cpp) for registration examples.

## Tests

The default CTest suite covers INP, static assembly, loads, contact, solids,
materials, rotations and sparse solvers, including missing-PARDISO fallback.

```sh
ctest --test-dir build/native -C Release --output-on-failure
```

Tests are enabled by default through CMake's `BUILD_TESTING` option. Set
`-DBUILD_TESTING=OFF` to build only the library and examples, or
`-DTORCHFEA_BUILD_EXAMPLES=OFF` to omit the pressure example.

## Repository layout and development rules

```text
src/include/             # C++ declarations and shared component/energy protocols
  part/                  # Part, elements, surfaces and materials
  assembly/              # Assembly, runtime, instances and conditions
  solver/                # Sparse solver and static solve/result/sensitivity paths
  utils/                 # Shared numerical utilities
src/kernel/              # Implementations matching the header layout
example/kernel/          # C++ example calling the kernel directly
example/c/               # C example calling the public C API
example/cpp/             # C++ facade example over the public C API
example/python/          # Python ctypes example over the public C API
example/models/          # Shared input meshes
cpp/                     # C++ facade headers, sources and binding generator
python/                  # Python ctypes package and packaging adapter
tests/cpp/               # C++ tests
cmake/                   # LibTorch discovery
thirdparty/              # Vendored native dependencies
docs/                    # Development documentation
```

See [CODING_RULES.md](docs/CODING_RULES.md) for C++ development conventions.
Parameters use `p_`, members use `m_`, and access to the current object's nonstatic members
uses `this->`. Preserve Tensor shapes, dtype, device, storage aliases, in-place
updates and autograd lifetimes when modifying code.
